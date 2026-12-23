"""express_checks_rank_target.py — Rank target held strictly to its unconditional gradient rules.

    check(answer, budget, reads, build_rank) -> list[str]     what breaks the rules in one answer; [] when nothing

The rules (where X is the rank being built):

1. X is the ceiling — nothing in the read is coarser than X.
2. Finer when the room allows — leftover room goes to more resolution, newest first: the read stops only where no
   opening the rules allow next (a block with no newer block at its level or coarser that could be opened instead)
   fits within the size asked.
3. A gradient, never a step — from the newest end back, each block is the same level or one level coarser; the
   newest end is the finest. Where the data or the window forces otherwise it is not a fault: a block finer than the
   one in front of it whose block at that level reaches outside the window or is not complete in the store (a
   missing summary stepped around), the oldest edge stepping up into the grid where the stretch starts off it, a block left coarser because it cannot be opened, a step of more than one level
   whose coarser side cannot be opened or would not fit.
4. It fills the room as well as it can — the cover tiles the whole stretch asked (the exchanges the store does not
   hold aside) and is never over the size asked, counted by the answer and by the text whole.
5. If it does not fit, it is cut to size — the answer is cut only where the stretch at X does not fit, keeps the
   newest, and then carries one warning, "Output truncated, increase token count to N to fit", N the tokens the whole
   stretch needs at X (a warning, not an error).

Nothing else is held here: not Recent's word-for-word part, not Uniform's levels, not the calculator's shape. Run by
`express_checks.check` for Rank target. The blocks are read through `reads`
(`express.Reads` on the same Datalake Service), never taken from the answer's word for them.
"""
from __future__ import annotations

import re

import express

FANIN = express.FANIN


def start_of(rank: int, index: int) -> int:
    return index * rank if rank else index


def width(rank: int) -> int:
    return rank or 1


def lv(rank: int) -> int:
    return express.level(rank)


def _complete(found: express.Blocks, key) -> bool:
    found.get([key])
    row = found.rows.get(key)
    return row is not None and row["state"] == "complete"


def _forced_finer(older: dict, newer_rank: int, found: express.Blocks, hs: int, he: int) -> bool:
    """An older block finer than the newer one in front of it is forced where its block at the newer's level reaches
    outside the stretch or is not complete in the store."""
    if not newer_rank:
        return False
    a = start_of(older["rank"], older["index"]) // newer_rank
    lo, hi = a * newer_rank, (a + 1) * newer_rank
    return lo < hs or hi > he or not _complete(found, (newer_rank, a))


def _ramp(rows: list[dict], k: int, newer_rank: int, hs: int) -> bool:
    """`rows[k]` is on the oldest edge's ramp: the stretch starts off the newer block's grid, so the read must step up
    into it a level at a time (rule 3 forbids the step); from the oldest block to `rows[k]` the levels only rise."""
    if not newer_rank or hs % newer_rank == 0:
        return False
    return all(lv(rows[j]["rank"]) <= lv(rows[j + 1]["rank"]) for j in range(k))


def _open_cost(block: dict, found: express.Blocks) -> int | None:
    """What opening a block into its children adds, in tokens (None: a child's span has no complete cover)."""
    kids = express.children(block["rank"], block["index"])
    covers = found.complete_cover(kids)
    if any(covers.get(c) is None for c in kids):
        return None
    rows = [r for c in kids for r in covers[c]]
    return express.total_tokens([r["_tok"] for r in rows]) - block["_tok"]


def ceiling_lay(top: int, s: int, e: int) -> list[tuple[int, int]]:
    """The stretch [s, e) at its coarsest allowed: aligned blocks no coarser than `top` from the oldest end, a step
    of more than one level opened on its coarser side (rule 3 at the ragged ends)."""
    laid, pos = [], s
    while pos < e:
        r = top
        while r and not (pos % r == 0 and pos + r <= e):
            r = 0 if r <= FANIN else r // FANIN
        laid.append((r, pos // r) if r else (0, pos))
        pos += r or 1
    k = 0
    while k < len(laid) - 1:
        (ra, ia), (rb, ib) = laid[k], laid[k + 1]
        if abs(lv(ra) - lv(rb)) > 1:
            j = k if ra > rb else k + 1
            laid[j:j + 1] = express.children(*laid[j])
            k = max(0, k - 1)
            continue
        k += 1
    return laid


def check(a: dict, budget: int, reads: express.Reads, build_rank: int) -> list[str]:
    bad: list[str] = []
    X = int(build_rank)
    cover, text = a.get("cover") or [], a.get("text") or ""
    ws, we = a["window"]
    hs, he = a.get("held") or (ws, we)
    truncated = bool(a.get("truncated"))
    if not cover:
        return [] if he <= hs else ["(4) the answer has no blocks"]
    found = express.Blocks(lambda wanted: reads.run_blocks(run=a["run"], blocks=wanted)[1] if wanted else {})
    found.get([(b["rank"], b["index"]) for b in cover])
    rows = []
    for b in cover:
        row = found.rows.get((b["rank"], b["index"]))
        if row is None:
            return bad + [f"(4) r{b['rank']}#{b['index']} is in the cover but the store does not hold it"]
        rows.append(row)

    # ---- 1. X is the ceiling ---------------------------------------------------------------------------------
    over = [b for b in cover if b["rank"] > X]
    if over:
        bad.append(f"(1) {len(over)} block(s) coarser than the r{X} being built, the first r{over[0]['rank']}"
                   f"#{over[0]['index']}")

    # ---- 3. a gradient, never a step ------------------------------------------------------------------------
    for k in range(len(rows) - 1, 0, -1):
        newer, older = rows[k], rows[k - 1]
        d = lv(older["rank"]) - lv(newer["rank"])
        if d < 0 and not _forced_finer(older, newer["rank"], found, hs, he) and not _ramp(rows, k - 1, newer["rank"], hs) \
                and _open_cost(newer, found) is not None:
            bad.append(f"(3) finer going back: r{older['rank']}#{older['index']} behind r{newer['rank']}"
                       f"#{newer['index']}, which could be opened")
            break
        if d > 1 and not truncated:
            cost = _open_cost(older, found)
            if cost is not None and a["tokens_returned"] + cost <= budget:
                bad.append(f"(3) a step: r{older['rank']}#{older['index']} behind r{newer['rank']}#{newer['index']},"
                           f" and the coarser opens within the size asked")
                break
    newest = rows[-1]
    finer = [r for j, r in enumerate(rows[:-1]) if lv(r["rank"]) < lv(newest["rank"])
             and not _forced_finer(r, newest["rank"], found, hs, he) and not _ramp(rows, j, newest["rank"], hs)]
    if finer and _open_cost(newest, found) is not None:
        bad.append(f"(3) the newest end is r{newest['rank']}, not the finest in the read (r{finer[0]['rank']} at "
                   f"exchange {start_of(finer[0]['rank'], finer[0]['index'])})")

    # ---- 4. the whole stretch, never over the size asked -------------------------------------------------------
    if a["tokens_returned"] > budget:
        bad.append(f"(4) {a['tokens_returned']:,} tokens returned for {budget:,} asked")
    if text and express.tokens(text) > budget:
        bad.append(f"(4) the text counted whole is {express.tokens(text):,} tokens, more than the {budget:,} asked")
    gaps = [(lo, hi + 1) for lo, hi in a.get("unavailable", [])]
    segs = sorted([(start_of(b["rank"], b["index"]), start_of(b["rank"], b["index"]) + width(b["rank"]), b)
                   for b in cover] + [(lo, hi, None) for lo, hi in gaps], key=lambda x: x[0])
    if truncated:
        first = start_of(cover[0]["rank"], cover[0]["index"])
        segs = [x for x in segs if x[0] >= first]
    pos = segs[0][0] if truncated else ws
    for lo, hi, b in segs:
        if b is not None and b["rank"] and (lo % b["rank"] or lo < ws or hi > we):
            bad.append(f"(4) r{b['rank']}#{b['index']} is not an aligned block inside the stretch [{ws}, {we})")
        if lo != pos:
            bad.append(f"(4) the cover jumps from {pos} to {lo}: the stretch is not covered whole")
            break
        pos = hi
    if pos != we and not (a.get("cut_to_size") and pos <= we):
        bad.append(f"(4) the cover ends at {pos}, the stretch at {we}")
    starts = [b["start"] for b in cover] + [len(text) + len(express.SEP)]
    for k, b in enumerate(cover):
        part = text[starts[k]:starts[k + 1] - len(express.SEP)]
        stored = "" if rows[k]["state"] == "missed" else rows[k]["text"]
        if part != stored and not (b.get("cut") and stored.startswith(part)):
            bad.append(f"(4) r{b['rank']}#{b['index']}'s text is not the block as the store holds it")
            break

    # ---- 2. finer when the room allows (an uncut read) -----------------------------------------------------------
    if not truncated:
        returned, best = a["tokens_returned"], -1
        for k in range(len(rows) - 1, -1, -1):
            r = rows[k]
            if not r["rank"]:
                continue
            cost = _open_cost(r, found)
            if cost is None or lv(r["rank"]) <= best:
                continue
            best = lv(r["rank"])
            # it takes each coarser neighbour behind it down too where it would leave a step (rule 3), in a chain
            j, now = k - 1, lv(r["rank"]) - 1
            while cost is not None and j >= 0 and lv(rows[j]["rank"]) - now > 1:
                more = _open_cost(rows[j], found)
                cost = None if more is None else cost + more
                j, now = j - 1, lv(rows[j]["rank"]) - 1
            if cost is not None and returned + cost <= budget:
                bad.append(f"(2) it stops short of the room: r{r['rank']}#{r['index']} opens within it "
                           f"({returned:,} + {cost:,} of {budget:,} tokens)")
                break

    # ---- 5. cut to size only where it does not fit, with the warnings ----------------------------------------
    warnings = a.get("warnings")
    if "error" in a:
        bad.append("(5) the answer carries an error; a read that does not fit is a warning (owner, 1 Dec)")
    if truncated:
        if not warnings or not any(w.startswith("Output truncated, increase token count to ") for w in warnings):
            bad.append("(5) the read was cut but carries no warning that it was cut")
        elif len(warnings) != 1:
            bad.append(f"(5) a cut read carries one short warning, not {len(warnings)}: {warnings}")
        if rows[-1]["rank"] > X or (start_of(cover[-1]["rank"], cover[-1]["index"]) + width(cover[-1]["rank"]) < he
                                    and not a.get("cut_to_size")):
            bad.append("(5) the cut did not keep the newest end")
        if not a.get("cut_to_size"):
            ceiling = ceiling_lay(X, hs, he)
            covers = found.complete_cover(ceiling)
            got = [r for c in ceiling for r in (covers.get(c) or [])]
            total = express.total_tokens([r["_tok"] for r in got])
            if total <= budget:
                bad.append(f"(5) the read was cut, but the stretch at r{X} is {total:,} tokens, within the "
                           f"{budget:,} asked")
            elif not any(re.fullmatch(r"Output truncated, increase token count to \d{1,3}(,\d{3})* to fit", w)
                         for w in warnings or []):
                bad.append(f"(5) the stretch is over the token max at r{X}, and the answer does not warn of it")
    elif warnings:
        bad.append(f"(5) an uncut read carries warnings: {warnings}")
    return bad
