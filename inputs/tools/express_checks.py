"""express_checks.py — invariant checks that hold express to the read rules.

    check(answer, budget, mode, reads, build_rank=None) -> list[str]   what is wrong with one answer; [] when nothing
    matrix(ask, reads, sessions, budgets, forms, ranges) -> dict       every size x form x window, and the checks
                                                                       across sizes (a read always comes back; Recent's
                                                                       word-for-word part never shrinks as size grows)

`reads` is an `express.Reads` on the same Datalake Service; the checks read the blocks themselves through it, never
the answer's word for them. `ask(session, budget, mode, build_rank, start, end)` returns one answer (a dict) or raises.

What each check verifies:

* **the text and its parts** — the cover tiles the window exactly, each block aligned and inside it (a read cut to
  the size asked, `truncated`, may leave its oldest part out); each block's `start` points at its own text and its
  `tokens` are that text's count by the one counter (with the blank line before it); the per-block tokens add up to
  `tokens_returned`; the text is the cover's blocks as the store holds them, joined (a cut block: the start of its
  text);
* **(i) never more than asked** — `tokens_returned` and the text counted whole are at most the size asked,
  always;
* **missing summaries** — no missed, partial or unbuilt block is in the answer where complete finer blocks
  cover its span; each block `stepped_around` is not complete and is covered by complete blocks;
* **(iii) a gradient** — neighbouring blocks differ by at most one level, unless the coarser of the two
  cannot be opened (a child's span has no complete cover) or opening it would pass the size asked;
* **(iv) Uniform** (`uniform_one_level_levels`) — its base level
  (the calculator's for the skeleton's slots) across, except one run of blocks one level finer ending at the newest
  beat; nothing coarser than the base, and nothing more than one level below it, except where the window's edges, the
  ragged newest stretch or a block that is not complete force it — each finer block by its own reason (a base
  block opened to keep the gradient beside a forced finer block is forced too, iii); the fill
  stops only where the newest base block left cannot be opened within the size asked (or none is left). The levels
  are held on a cut answer too (`truncated`); only the stopping rule needs an uncut one;
* **Recent** — going back from the newest, levels never get finer (except where the data forces
  it); Recent keeps at least f of the skeleton's slots as word-for-word exchanges at the newest end; the fill stops
  only where no block it could open next fits the size asked;
* **(v) the skeleton is the calculator's** — the first skeleton, laid with the estimated block size the read
  started from (`express.estimate_for(mode)`: Uniform 428, Recent 750; the answer must say it as
  `block_estimate`), is the calculator's shape
  (`dofm.linear_history` / `nonlinear_history`) for the same size
  and window, laid on the real exchanges; where the estimate was raised, the answer says to what;
* **(vi) a read always comes back** — an answer with text for every conversation that has exchanges (in `matrix`);
* **(viii) Uniform is not Recent** (`same_as_recent`, in `matrix`) — on the same window and size,
  Uniform and Recent do not come back with the same summary blocks where Uniform's base level could have been finer;
* **Rank target** is held unconditionally by `express_checks_rank_target.check`.
"""
from __future__ import annotations

import dofm
import express

BUDGETS = (3000, 8000, 20000, 40000, 80000)
MODES = ("uniform", "recent")
#: Every form the service answers, as (mode, build_rank).
READS = (("uniform", None), ("recent", None), ("rank_target", 4), ("rank_target", 16), ("rank_target", 64))
#: The sizes the read is checked at on real conversations: every size from 1,500 to 40,000, densest where the shape
#: changes fastest.
SIZES = (1500, 2000, 2500, 3000, 4000, 5000, 6000, 6750, 8000, 10000, 12000, 15000, 20000, 25000, 30000, 40000)
#: Rank target's aperture and shutter, matching how narration lays its history (f=0.25, g=0.20).
F_TARGET, G_TARGET = 0.25, 0.20


def step(rank: int) -> int:
    """How many levels above a beat: beat 0, r4 1, r16 2, …"""
    s = 0
    while rank > 1:
        rank //= dofm.FANIN
        s += 1
    return s


def start_of(rank: int, index: int) -> int:
    return index if rank == 0 else index * rank


def width(rank: int) -> int:
    return 1 if rank == 0 else rank


def raw_tail(blocks) -> int:
    """How many word-for-word exchanges end the cover."""
    k = 0
    for b in reversed(list(blocks)):
        if (b["rank"] if isinstance(b, dict) else b[0]):
            break
        k += 1
    return k


def ancestor(rank: int, index: int, at: int) -> tuple[int, int]:
    """The block of rank `at` (coarser or equal) whose span holds block (rank, index)."""
    return (at, start_of(rank, index) // at) if at else (0, start_of(rank, index))


def forced(blocks: list[tuple[int, int]], at: int, found: express.Blocks, ws: int, we: int) -> bool:
    """Whether the window or the data forces finer blocks to stand where blocks of rank `at` could: for EVERY one of
    them, the rank-`at` block over it reaches outside the window or is not complete (it is stepped around). Each
    finer block needs its own reason: one forced block (a missed r64, the ragged newest stretch) never excuses an
    older one beside it that was opened by choice."""
    over = {ancestor(r, i, at) for r, i in blocks}
    found.get(list(over))
    for a in over:
        lo = start_of(*a)
        if lo < ws or lo + width(a[0]) > we:
            continue
        row = found.rows.get(a)
        if row is None or row["state"] != "complete":
            continue
        return False
    return True


def opening(block: dict, found: express.Blocks) -> list[dict] | None:
    """What opening this block puts in its place: its children's complete covers (stepping around a missed,
    partial or unbuilt child); None when a child's span has no complete cover."""
    if block["rank"] == 0:
        return None
    kids = express.children(block["rank"], block["index"])
    covers = found.complete_cover(kids)
    if any(covers[c] is None for c in kids):
        return None
    return [r for c in kids for r in covers[c]]


def opening_delta(block: dict, rows: list[dict]) -> int:
    return (sum(express.tokens(r["text"]) for r in rows) + express.sep_tokens() * (len(rows) - 1)
            - express.tokens(block["text"]))


def fits(block: dict, found: express.Blocks, total: int, budget: int) -> bool:
    """Whether opening this block alone stays within the size asked."""
    rows = opening(block, found)
    return rows is not None and total + opening_delta(block, rows) <= budget


def calculator_shape(mode: str, span: int, slots: int, build_rank: int | None) -> list[int]:
    if mode == "uniform":
        return dofm.linear_history(span, slots)
    if mode == "recent":
        return dofm.nonlinear_history(span, slots)
    return dofm.rank_target_history(span, slots, build_rank, f=F_TARGET, g=G_TARGET)


def calculator_laid(mode: str, ws: int, we: int, slots: int, build_rank: int | None) -> list[tuple[int, int]]:
    """The calculator's shape for these inputs laid on the real exchanges: Uniform from the oldest end (coarse old,
    the newest end opened), Recent and Rank target from the newest end back (Recent's raw head kept)."""
    shape = calculator_shape(mode, we - ws, slots, build_rank)
    if mode == "uniform":
        return express.uniform_rules().lay(shape, ws, we)
    head = dofm.recent_head(we - ws, slots) if mode == "recent" else 0
    return dofm._lay_cover_newest_first(shape, ws, we, head)


def calculator_first(mode: str, ws: int, we: int, budget: int, build_rank: int | None, est: int) -> list:
    """The first skeleton the block-model calculator gives, run at the estimate the read used (not 750): its slots are
    size // estimate; Recent's word-for-word head stays f of the slots at 750."""
    if we <= ws:
        return []
    slots = max(1, budget // est)
    if mode == "recent":
        return dofm._lay_cover_newest_first(calculator_shape(mode, we - ws, slots, None), ws, we,
                                            dofm.recent_head(we - ws, max(1, budget // dofm.BLOCK_EST)))
    return calculator_laid(mode, ws, we, slots, build_rank)


def uniform_base(span: int, slots: int) -> int:
    """The calculator's base level for Uniform (`dofm.linear_history`): the finest whose blocks cover the span in at
    most `slots`."""
    ranks = dofm.ranks_for(span)
    base = ranks[-1]
    for rk in ranks:
        base = rk
        if dofm.ntiles(span, rk) <= slots:
            break
    return base


def even_cost(reads: express.Reads, run: str, rank: int, ws: int, we: int) -> int | None:
    """The tokens of the window laid at one level (`rank`) as the store holds it: the aligned blocks of that rank
    inside the window, the ragged edges by the coarsest aligned blocks that exist, a block that is not complete by its
    complete children. None where no complete cover exists."""
    planned = dofm._lay_cover([rank] * dofm.ntiles(we - ws, rank), ws, we) if rank else [(0, i) for i in range(ws, we)]
    found = express.Blocks(lambda wanted: reads.run_blocks(run=run, blocks=wanted)[1] if wanted else {})
    covers = found.complete_cover(planned)
    if any(c is None for c in covers.values()):
        return None
    return express.total_tokens([r["_tok"] for b in planned for r in covers[b]])


def same_as_recent(u: dict, r: dict, budget: int, reads: express.Reads) -> str | None:
    """(viii) Guard against Uniform collapsing into Recent's shape (e.g. Uniform returning a multi-level
    pyramid like r1024 · r64×3 · r16×2 · r4×5 when a finer uniform base fits). Fires only where all of these hold,
    so it cannot trigger where the two legitimately converge:
      - neither answer was cut to the size asked (`truncated`): a cut answer's shape is the cut's, not the form's;
      - Uniform and Recent have the same summary blocks (the same rank and index, in order; Recent's word-for-word
        exchanges at the newest end and Uniform's newest blocks of four or exchanges set aside), with at least two
        summary levels — one level alone is both forms' answer when the window is short;
      - Uniform's base level (its coarsest block) is coarser than the size allows: the whole window laid one level
        finer, as the store holds it (the ragged edges by the blocks that exist), is within the size asked. Where that
        passes the size, Uniform is at the finest level that fits and Recent's coarsest block is the same of
        necessity.
    Returns what is wrong, or None."""
    if u.get("truncated") or r.get("truncated") or not u.get("cover") or not r.get("cover"):
        return None
    su = [(b["rank"], b["index"]) for b in u["cover"] if b["rank"] > dofm.FANIN]
    sr = [(b["rank"], b["index"]) for b in r["cover"] if b["rank"] > dofm.FANIN]
    if su != sr or len({x for x, _ in su}) < 2:
        return None
    top = max(x for x, _ in su)
    hs, he = u.get("held") or u["window"]
    cost = even_cost(reads, u["run"], top // dofm.FANIN, hs, he)
    if cost is None or cost > budget:
        return None
    return (f"(viii) Uniform came back with Recent's summary blocks (base r{top}) though the window laid at "
            f"r{top // dofm.FANIN} is {cost:,} tokens, within the {budget:,} asked")


def uniform_one_level_levels(a: dict, cover: list, rows: list, found, hs: int, he: int, budget: int, returned: int,
                             truncated: bool) -> list[str]:
    """(iv) Uniform one-level rules: the base level across, one run of blocks one level finer at the newest end,
    nothing coarser than the base nor more than one level below it unless forced.
    The shape holds whether or not the text was cut to the size asked: a cut Uniform answer (even its coarsest
    cover passed the size) keeps its blocks, each cut by the same share, so its levels are still Uniform's. Only
    "it stops short" needs an answer that was not cut."""
    bad: list[str] = []
    tried = (a.get("skeleton") or {}).get("tried") or []
    slots = tried[-1]["slots"] if tried else a.get("slots", 1)
    base = uniform_base(he - hs, slots) if he > hs else 0
    if (a.get("skeleton") or {}).get("base") != base:
        bad.append(f"(iv) the answer says base r{(a.get('skeleton') or {}).get('base')}, the calculator's at "
                   f"{slots} slots is r{base}")
    one = base // dofm.FANIN if base > dofm.FANIN else 0
    if any(b["rank"] > base for b in cover):
        bad.append(f"(iv) a block is coarser than the base level r{base}")
    k = len(cover)
    while k > 0 and cover[k - 1]["rank"] < base:      # the newest run: the blocks finer than the base at the end
        k -= 1
    def keeps_gradient(b) -> bool:
        # its base block was opened because, closed, it would stand next to a block the window or the data
        # forces two or more levels finer (iii: the fill opens the coarser side of such a step)
        a = ancestor(*b, base)
        lo, hi = start_of(*a), start_of(*a) + width(base)
        inside = [j for j, c in enumerate(cover) if lo <= start_of(c["rank"], c["index"]) < hi]
        for j in (inside[0] - 1, inside[-1] + 1):
            if 0 <= j < len(cover) and step(base) - step(cover[j]["rank"]) > 1 and \
                    forced([(cover[j]["rank"], cover[j]["index"])], base, found, hs, he):
                return True
        return False
    outside = [(b["rank"], b["index"]) for b in cover[:k] if b["rank"] != base]
    loose = [b for b in outside if not forced([b], base, found, hs, he) and not keeps_gradient(b)]
    if loose:
        bad.append(f"(iv) outside the newest run, r{loose[0][0]}#{loose[0][1]} is finer than the base "
                   f"r{base}, and neither the window, the data nor the gradient forces it")
    deep = [(b["rank"], b["index"]) for b in cover if b["rank"] < one]
    loose = [b for b in deep if not forced([b], one, found, hs, he)] if base else []
    if loose:
        bad.append(f"(iv) r{loose[0][0]}#{loose[0][1]} is more than one level below the base r{base}, and neither "
                   f"the window nor the data forces it (the expansion further down is Recent's only)")
    level = [r for r in rows if r["rank"] == base and base]
    if not truncated and level and fits(level[-1], found, returned, budget):
        bad.append(f"(iv) it stops short of the ask: the newest base block r{base}#{level[-1]['index']} opens "
                   f"within it ({returned:,} of {budget:,} tokens)")
    return bad


def check(a: dict, budget: int, mode: str, reads: express.Reads, build_rank: int | None = None) -> list[str]:
    bad: list[str] = []
    n, (ws, we) = a["n"], a["window"]
    cover, text = a["cover"], a["text"]
    m = {"recent": "recent", "nonlinear": "recent", "uniform": "uniform", "linear": "uniform",
         "rank_target": "rank_target"}[mode]
    if m == "rank_target":
        import express_checks_rank_target
        return express_checks_rank_target.check(a, budget, reads, build_rank)
    truncated = bool(a.get("truncated"))
    if not cover:
        return [] if we <= ws else ["the answer has no blocks"]

    # ---- the text and its parts ------------------------------------------------------------------------------
    # the cover and the exchanges left out (`unavailable`: the store does not hold them) tile the window
    gaps = [(lo, hi) for lo, hi in a.get("unavailable", [])]
    segs = sorted([(start_of(b["rank"], b["index"]), start_of(b["rank"], b["index"]) + width(b["rank"]), b)
                   for b in cover] + [(lo, hi + 1, None) for lo, hi in gaps], key=lambda x: x[0])
    if truncated:                                          # the oldest left out to fit: the cover's own start
        segs = [x for x in segs if x[2] is not None or x[0] >= start_of(cover[0]["rank"], cover[0]["index"])]
    pos = segs[0][0] if truncated else ws
    if pos < ws:
        bad.append(f"the cover starts at {pos}, before the window's {ws}")
    for lo, hi, b in segs:
        if b is not None:
            r, i = b["rank"], b["index"]
            if r and (start_of(r, i) % r or (i + 1) * r > we):
                bad.append(f"block r{r}#{i} is not an aligned, complete block inside the window")
        if lo != pos:
            bad.append(f"{'block r%d#%d' % (b['rank'], b['index']) if b else 'a span left out'} starts at {lo}, "
                       f"the cover had reached {pos}")
        pos = hi
    if pos != we and not (a.get("cut_to_size") and pos < we):    # a read cut at its end to fit may stop short
                                                                   # of the window's end
        bad.append(f"the cover ends at {pos}, the window at {we}")
    if [start_of(b["rank"], b["index"]) for b in cover] != sorted(start_of(b["rank"], b["index"]) for b in cover):
        bad.append("the cover is not in time order")
    if gaps:                                               # what is left out, the store does not hold
        _, held = reads.run_blocks(run=a["run"], blocks=[(0, p) for lo, hi in gaps for p in range(lo, hi + 1)])
        if held:
            bad.append(f"{len(held)} exchange(s) are left out as unavailable, though the store holds them")
    hs, he = a.get("held") or (ws, we)
    starts = [b["start"] for b in cover] + [len(text) + len(express.SEP)]
    total = 0
    parts = []
    for k, b in enumerate(cover):
        part = text[starts[k]:starts[k + 1] - len(express.SEP)]
        parts.append(part)
        if k and text[starts[k] - len(express.SEP):starts[k]] != express.SEP:
            bad.append(f"block {k}'s place does not follow a blank line")
        want = express.tokens(part) + (express.sep_tokens() if k else 0)
        if b["tokens"] != want:
            bad.append(f"block {k} (r{b['rank']}#{b['index']}) says {b['tokens']} tokens, its part of the text is {want}")
        total += b["tokens"]
    # a read cut at its very end to the size asked says the text's whole count (the blocks' counts need not add up
    # to it: the counter is not additive across the blank lines)
    if total != a["tokens_returned"] and not (a.get("cut_to_size") and a["tokens_returned"] == express.tokens(text)):
        bad.append(f"the blocks' tokens add up to {total}, the answer says {a['tokens_returned']}")

    # ---- (i) never more than asked ---------------------------------------------------------------------------
    whole = express.tokens(text) if text else 0
    if a["tokens_returned"] > budget:
        bad.append(f"(i) {a['tokens_returned']:,} tokens returned for an ask of {budget:,}")
    if whole > budget:
        bad.append(f"(i) the text counted whole is {whole:,} tokens, more than the {budget:,} asked")

    # the blocks as the store holds them, read here
    found = express.Blocks(lambda wanted: reads.run_blocks(run=a["run"], blocks=wanted)[1] if wanted else {})
    found.get([(b["rank"], b["index"]) for b in cover])
    rows = []
    for k, b in enumerate(cover):
        row = found.rows.get((b["rank"], b["index"]))
        if row is None:
            bad.append(f"block r{b['rank']}#{b['index']} is in the cover but the store does not hold it")
            return bad
        stored = "" if row["state"] == "missed" else row["text"]
        if b.get("cut") and truncated:
            if not stored.startswith(parts[k]):
                bad.append(f"block r{b['rank']}#{b['index']} is cut, but its text is not the start of the stored one")
        elif parts[k] != stored:
            bad.append(f"block r{b['rank']}#{b['index']}'s text is not the block as the store holds it")
        rows.append(dict(row, text=stored))

    # ---- missing summaries: stepped around -------------------------------------------------------------------
    kept = [r for r in rows if r["state"] != "complete"]
    if kept:
        covers = found.complete_cover([(r["rank"], r["index"]) for r in kept])
        for r in kept:
            if covers[(r["rank"], r["index"])] is not None:
                bad.append(f"r{r['rank']}#{r['index']} is {r['state']} in the answer, though complete finer blocks "
                           f"cover its span")
    for x in a.get("stepped_around", []):
        found.get([(x["rank"], x["index"])] + [tuple(c) for c in x["covered_by"]])
        row = found.rows.get((x["rank"], x["index"]))
        if row is not None and row["state"] == "complete":
            bad.append(f"r{x['rank']}#{x['index']} was stepped around although it is complete")
        if any(found.rows.get(tuple(c), {}).get("state") != "complete" for c in x["covered_by"]):
            bad.append(f"r{x['rank']}#{x['index']} was stepped around into a block that is not complete")

    returned = a["tokens_returned"]
    # ---- (iii) a gradient ------------------------------------------------------------------------------------
    if not truncated:
        for older, newer in zip(rows, rows[1:]):
            if abs(step(older["rank"]) - step(newer["rank"])) > 1:
                coarse = older if older["rank"] > newer["rank"] else newer
                # Uniform opens only its base level: a step at a finer block is the ragged stretch's
                if m == "uniform" and coarse["rank"] != (a.get("skeleton") or {}).get("base"):
                    continue
                if fits(coarse, found, returned, budget):
                    bad.append(f"(iii) a step, not a gradient: r{older['rank']}#{older['index']} next to "
                               f"r{newer['rank']}#{newer['index']}, and the coarser could be opened within the ask")
                    break

    # ---- (iv) Uniform: one-level rules -------------------------------------------------------------------------
    if m == "uniform":
        bad += uniform_one_level_levels(a, cover, rows, found, hs, he, budget, returned, truncated)

    # ---- Recent and Rank target ------------------------------------------------------------------------------
    if m in ("recent", "rank_target") and not truncated:
        top = max(b["rank"] for b in cover)
        lo_edge = -(-ws // top) * top if top else ws        # a window that starts off the grid steps up into it
        for older, newer in zip(rows, rows[1:]):
            if start_of(older["rank"], older["index"]) < lo_edge:
                continue
            # the same exceptions as (iii) and (iv): finer older blocks the data forces (the block of the newer's
            # level over them reaches outside the window or is not complete), or a newer block whose opening would
            # pass the size asked
            if (newer["rank"] > older["rank"] and opening(newer, found) is not None
                    and not forced([(older["rank"], older["index"])], newer["rank"], found, hs, he)
                    and fits(newer, found, returned, budget)):
                bad.append(f"levels get finer going back: r{older['rank']}#{older['index']} before "
                           f"r{newer['rank']}#{newer['index']}, and finer complete blocks cover the newer")
                break
        # the fill stops only where no block it could open next fits: a block coarser than the one in front of it
        # (the newest block: than the present) whose opening alone keeps the levels a gradient. Recent opens a
        # summary of four into exchanges only once no coarser block can be opened at all
        coarse_left = m == "recent" and any(r["rank"] > dofm.FANIN and opening(r, found) is not None for r in rows)
        for k, r in enumerate(rows):
            if not r["rank"] or (coarse_left and r["rank"] == dofm.FANIN):
                continue
            newer_rank = rows[k + 1]["rank"] if k + 1 < len(rows) else 0
            older_rank = rows[k - 1]["rank"] if k else None
            if newer_rank >= r["rank"] or (older_rank is not None and older_rank > r["rank"]):
                continue
            if fits(r, found, returned, budget):
                bad.append(f"it stops short of the ask: r{r['rank']}#{r['index']} opens within it "
                           f"({returned:,} of {budget:,} tokens)")
                break
    if m == "recent" and not truncated:
        head = a.get("head") or 0
        if raw_tail(cover) < head:
            bad.append(f"the answer keeps {raw_tail(cover)} word-for-word exchanges at the newest end; the skeleton "
                       f"asks for {head} (f of its slots)")

    # ---- (v) the skeleton is the calculator's ----------------------------------------------------------------
    sk = a.get("skeleton")
    if not sk:
        bad.append("(v) the answer does not say its skeleton")
    else:
        est0 = express.estimate_for(m)
        est = a.get("block_estimate")
        if est != est0 or (sk.get("estimates") and sk["estimates"][0] != est):
            bad.append(f"(v) the read started from an estimate of {est} (tried {sk.get('estimates')}), not the "
                       f"form's {est0}")
        slots0 = max(1, budget // (est or est0))
        want = calculator_first(m, hs, he, budget, build_rank, est or est0)
        if [tuple(b) for b in sk["first"]] != want:
            bad.append(f"(v) the first skeleton ({len(sk['first'])} blocks) is not the calculator's shape laid on the "
                       f"exchanges ({len(want)} blocks) at {slots0} slots (estimate {est})")

    # ---- (vii) Rank target: the newest part finer than the rank being built ----------------------------------
    if m == "rank_target":
        if a.get("build_rank") != build_rank:
            bad.append(f"(vii) the answer says build_rank {a.get('build_rank')}, the ask was {build_rank}")
        if cover[-1]["rank"] >= build_rank:
            bad.append(f"(vii) the newest block is r{cover[-1]['rank']}, not finer than the r{build_rank} being built")
        # the protected newest part counted in exchanges, from the size asked (not from the answer's word): f of the
        # slots at 750, at least one block, each block one level below the rank being built. Counting in blocks
        # instead of exchanges fails when the window ends off the grid: a single word-for-word exchange could stand
        # for the entire protected tail while leaving a coarser block behind it un-expanded.
        slots0 = max(1, budget // dofm.BLOCK_EST)
        fu = max(1, dofm.child_rank(build_rank))
        head0 = max(1, min(int(F_TARGET * slots0), -(-(he - hs) // fu)))
        edge = he - min(he - hs, head0 * fu)
        for b in cover:
            if start_of(b["rank"], b["index"]) + width(b["rank"]) > edge and b["rank"] >= build_rank:
                bad.append(f"(vii) r{b['rank']}#{b['index']} reaches into the protected newest part (exchanges "
                           f"{edge}–{he - 1}) and is not finer than the r{build_rank} being built")
                break
    return bad


def matrix(ask, reads: express.Reads, sessions: list[str], budgets=SIZES, forms=READS, ranges=True,
           range_budgets=None) -> dict:
    """Every conversation at every size and form, over the whole conversation and (`ranges`) its middle half (at
    `range_budgets`, all sizes if not given); each answer held to `check`, and across sizes: a read always comes back
    (vi), and Recent's word-for-word exchanges at the newest end never fewer at a bigger size (ii)."""
    lines, across = [], []
    for s in sessions:
        pairs: dict = {}
        info, _ = reads.run_blocks(session=s)
        n = info["n"]
        windows = [(None, None, budgets)]
        if ranges and n >= 8:
            windows.append((n // 4, (3 * n) // 4, range_budgets or budgets))
        for start, end, sizes in windows:
            for mode, br in forms:
                raw_by_size = []
                for budget in sizes:
                    line = {"session": s, "n": n, "budget": budget, "mode": mode, "build_rank": br,
                            "start": start, "end": end}
                    try:
                        a = ask(s, budget, mode, br, start, end)
                    except Exception as e:                                  # noqa: BLE001
                        line.update(ok=False, bad=[f"(vi) no read came back: {type(e).__name__}: {str(e)[:300]}"])
                        lines.append(line)
                        continue
                    try:
                        bad = check(a, budget, mode, reads, br)
                    except Exception as e:                                  # noqa: BLE001
                        bad = [f"the check could not read the answer: {type(e).__name__}: {str(e)[:300]}"]
                    if n and not a.get("text"):
                        bad.append("(vi) the read came back with no text")
                    sk = a.get("skeleton") or {}
                    cov = a.get("cover", [])
                    line.update(ok=not bad, bad=bad, tokens_returned=a.get("tokens_returned"), blocks=len(cov),
                                raw=raw_tail(cov), ranks=[b["rank"] for b in cov],
                                estimate=(sk.get("estimates") or [None])[-1], truncated=bool(a.get("truncated")),
                                gradient=all(abs(step(x["rank"]) - step(y["rank"])) <= 1 for x, y in zip(cov, cov[1:])))
                    lines.append(line)
                    raw_by_size.append((budget, line["raw"]))
                    if mode in ("uniform", "recent"):
                        pairs.setdefault((start, end, budget), {})[mode] = a
                if mode == "recent":
                    worse = [(b0, r0, b1, r1) for (b0, r0), (b1, r1) in zip(raw_by_size, raw_by_size[1:]) if r1 < r0]
                    across.append({"session": s, "mode": mode, "start": start, "end": end, "check": "(ii)",
                                   "ok": not worse, "raw_by_size": raw_by_size,
                                   "bad": [f"(ii) {r1} word for word at {b1:,}, fewer than {r0} at {b0:,}"
                                           for b0, r0, b1, r1 in worse]})
        for (start, end, budget), p in pairs.items():
            if len(p) == 2:
                why = same_as_recent(p["uniform"], p["recent"], budget, reads)
                across.append({"session": s, "mode": "uniform", "start": start, "end": end, "check": "(viii)",
                               "budget": budget, "ok": why is None, "bad": [why] if why else []})
    return {"lines": lines, "across": across}


def http_ask(base: str):
    """`ask` through a Datalake Service's `POST /express`."""
    import json
    import urllib.error
    import urllib.request

    def ask(session, budget, mode, build_rank, start, end):
        body = {"session": session, "budget": budget, "mode": mode}
        if build_rank is not None:
            body["build_rank"] = build_rank
        if start is not None:
            body["start"], body["end"] = start, end
        req = urllib.request.Request(base.rstrip("/") + "/express", method="POST", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{e.code}: {e.read()[:300]!r}") from None
    return ask


def run(base: str, sessions: list[str], budgets=BUDGETS) -> list[dict]:
    """Every conversation at every size and form, through `base`'s `POST /express`, held to `check`; the checks
    across sizes as lines of their own (`budget` None)."""
    out = matrix(http_ask(base), express.Reads(base), sessions, budgets, READS, ranges=True)
    return out["lines"] + [dict(x, budget=None, blocks=None, tokens_returned=None) for x in out["across"]]


if __name__ == "__main__":
    import argparse
    import json
    import sys
    ap = argparse.ArgumentParser(description="express's checks on a store, through its Datalake Service")
    ap.add_argument("--base", required=True)
    ap.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
    ap.add_argument("sessions", nargs="+")
    args = ap.parse_args()
    lines = run(args.base, args.sessions, tuple(int(b) for b in args.budgets.split(",")))
    print(json.dumps(lines))
    sys.exit(0 if all(x["ok"] for x in lines) else 1)
