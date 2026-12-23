"""express.py — reading a conversation back at a size asked for, worked out in the Memory Builder Service.

This module implements the express read rules.
It never opens a table: everything it reads it asks the Datalake Service for, at `POST /run/blocks` (a run, its
conversation and beat count, and the blocks asked for with their text and state).

    express(reads, run=..., session=..., budget=..., mode=..., start=None, end=None, build_rank=None) -> dict
    cover(n, budget, mode, start=None, end=None, build_rank=None) -> dict      the skeleton only, no store read
    tokens(text) -> int                                                        the one counter

THE FORMS: `uniform` (linear) — the whole window at one even level, as fine as fits;
`recent` (nonlinear) — the newest part word for word, fading back; `rank_target` with `build_rank` (4, 16, 64, 256, …)
— Recent's fade with the newest part one level below the rank being built, finer when room allows. Every form takes
a range (`start`, `end`).

THE READ, IN TWO STEPS. Uniform uses `UniformOneLevel` (`uniform_rules()`: 428 estimate, base level laid
across, one-level newest-first fill). Rank target uses `RankTargetGradient` (`rank_target_rules()`: X the rank being
built is the ceiling; a gradient from the newest end, finer when the room allows; cut to size with a warning).
1. The skeleton. The size asked becomes slots with an estimated block size (`estimate_for`: Uniform's
   `BLOCK_ESTIMATE`, 428 tokens — see below; Recent keeps `dofm.BLOCK_EST`, 750); the calculator
   gives the form's shape (`dofm.linear_history`, `nonlinear_history`) and it is laid on the
   real exchanges (Uniform: its base level across, the blocks the shape opened as one run back from the newest end;
   Recent from the newest end back). Before the blocks
   are joined, their token counts are added up; if the total is over the size asked, the estimate is raised by the
   same proportion (fewer slots) and the skeleton laid again, until it fits or one slot is left. A block that is
   missed, partial or not built is covered by the complete blocks under it (`stepped_around`); an exchange the store
   does not hold is left out and named (`unavailable`), never an error.
2. The fill. Blocks are opened into their four children while the text stays within the size asked, counted in
   real tokens. Uniform expands remaining space only one rank down from its base (multi-level expansion is Recent's
   alone): it opens only blocks of its base
   level — the finest level whose blocks cover the window within the slots — newest first, each into the level one
   below, stopping at the first that does not fit; it never opens anything finer, so no block of it is more than one
   level below its base except where the ragged newest stretch (or a block that is not complete) forces it.
   Recent and Rank target: neighbouring blocks never differ by more than one level: a step left by the layout or the
   data is opened first, and an opening that would leave one takes the coarser neighbour down with it (one opening,
   its whole cost counted). Recent opens the most compressed block closest to the present: from the newest end, the first summary of
   summaries coarser than the block in front of it (e.g. `[256] [64] [16] [4][4][4] raw raw` → the 16 opens, then
   the 64); summaries of four are opened into exchanges only once nothing coarser opens. Rank target opens from the
   newest end, its protected newest part first (expanding further down when token budgets allow).
3. Never more than asked. If even the one-slot skeleton passes the size asked, the text is cut to it:
   Recent and Rank target leave out the oldest blocks and cut the oldest one kept; Uniform cuts every block by the
   same share, so the whole window stays covered. The answer says `truncated`. Last of all, the finished text is
   counted whole; where joining the blocks made it pass the size asked (the counter is not additive across the
   blank lines), its end is cut to fit, `tokens_returned` is the whole count, and the answer says `truncated` and
   `cut_to_size`.

HOW TOKENS ARE COUNTED. A block's tokens are its text's count by the one counter, plus the blank line before it
(every block but the first); the answer's `tokens_returned` is their sum. The store holds no token count of its own:
each block is counted once, as it is read for this express.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.ipc as ipc

import dofm
import narrate

FANIN = dofm.FANIN
SEP = "\n\n"
TIMEOUT_S = 600

MODES = {"recent": "recent", "nonlinear": "recent", "uniform": "uniform", "linear": "uniform",
         "rank_target": "rank_target", "rank-target": "rank_target"}
#: Rank target's aperture and shutter, matching how narration lays its history (f=0.25, g=0.20).
F_TARGET, G_TARGET = 0.25, 0.20
#: Starting estimated average block size for Uniform and Rank target reads. Typical average stored block sizes by
#: level are ~118 tokens (rank 4), ~373 (rank 16), ~427 (rank 64), and ~361 (rank 256), with ~88 per exchange.
#: 428 is the ceiling of the largest summary average, so the skeleton errs on undershooting and the fill expands
#: using real tokens; where planned blocks still exceed the budget, the estimate is raised for that read only.
#: Separate from `dofm.BLOCK_EST` (750), which sizes narration's own covers. Recent's word-for-word head stays f of
#: the slots at 750 so more room never shows less of the newest part.
BLOCK_ESTIMATE = 428


def estimate_for(m: str) -> int:
    """The estimated block size a read of form `m` starts from: Uniform uses `BLOCK_ESTIMATE` (428), Recent 750."""
    return uniform_rules().estimate if m == "uniform" else dofm.BLOCK_EST


#: How many of the newest positions are asked for at once when looking for the last exchange the store holds.
TAIL_PROBE = 64


class Refused(Exception):
    """An ask that is answered with an error: `status`, `code`, plain words and detail, as the Datalake Service's
    errors are shaped. Only a malformed ask is refused; the state of the memory never is."""

    def __init__(self, status: int, code: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.detail = status, code, message, detail or {}

    def body(self) -> dict:
        return {"error": self.code, "message": self.message, **self.detail}


def tokens(text: str) -> int:
    """The one counter."""
    return narrate._tok(text)


_SEP_TOKENS: int | None = None


def sep_tokens() -> int:
    global _SEP_TOKENS
    if _SEP_TOKENS is None:
        _SEP_TOKENS = tokens(SEP)
    return _SEP_TOKENS


def total_tokens(counts: list[int]) -> int:
    """The tokens of blocks joined by blank lines: each block's count, and a blank line's between them."""
    return sum(counts) + sep_tokens() * max(0, len(counts) - 1)


# ---- the reads, asked of the Datalake Service ------------------------------------------------------------------

class Reads:
    """The Datalake Service's `POST /run/blocks`, the one read express makes."""

    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def run_blocks(self, *, run: str = "", session: str = "", blocks=()) -> tuple[dict, dict]:
        """`({"run", "session", "n"}, {(rank, index): row})`; a block the store does not hold is absent."""
        body = json.dumps({"run": run, "session": session, "blocks": [[int(r), int(i)] for r, i in blocks]}).encode()
        req = urllib.request.Request(self.base + "/run/blocks", data=body, method="POST",
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                raw, headers = r.read(), {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read())
            except Exception:                                   # noqa: BLE001
                err = {}
            raise Refused(e.code, err.get("error", "store"), err.get("message", f"the Datalake Service answered {e.code}"),
                          {k: v for k, v in err.items() if k not in ("error", "message")})
        except OSError as e:
            raise Refused(503, "datalake_down", f"the Datalake Service at {self.base} did not answer: {e}")
        run_info = {"run": headers.get("x-run", run), "session": headers.get("x-session", ""),
                    "n": int(headers.get("x-n", "0"))}
        rows = ipc.open_stream(pa.BufferReader(raw)).read_all().to_pylist()
        return run_info, {(r["rank"], r["index"]): r for r in rows}


# ---- the ask ---------------------------------------------------------------------------------------------------

def _window(n: int, start, end) -> tuple[int, int]:
    """A window given with only one end runs from the first beat, or to the last."""
    if start is None and end is None:
        s, e = 0, n
    else:
        s, e = (0 if start is None else int(start)), (n if end is None else int(end))
    if not (0 <= s < e <= n):
        raise Refused(400, "bad_window", f"the window [{s}, {e}) is out of range for {n} beats",
                      {"start": s, "end": e, "n": n})
    return s, e


def _mode(mode: str | None) -> str:
    m = MODES.get(mode or "recent")
    if m is None:
        raise Refused(400, "invalid", f"mode {mode!r} is not uniform, recent or rank_target")
    return m


def _build_rank(m: str, build_rank) -> int | None:
    """Rank target's rank being built: a summary rank, 4, 16, 64, 256, … (the other forms take none)."""
    if m != "rank_target":
        return None
    try:
        br = int(build_rank)
    except (TypeError, ValueError):
        raise Refused(400, "invalid", "rank_target needs build_rank: the rank being built (4, 16, 64, 256, …)")
    r = FANIN
    while r < br:
        r *= FANIN
    if r != br:
        raise Refused(400, "invalid", f"build_rank {br} is not a summary rank (4, 16, 64, 256, …)")
    return br


def tile_id(run: str, rank: int, index: int) -> str:
    """A tile's store id."""
    return "tile:" + hashlib.sha256(f"{run}/R{rank}/{index}".encode()).hexdigest()[:24]


def lo_hi(rank: int, index: int, n: int) -> tuple[int, int]:
    """The first and last beat a block covers in an n-beat run (as the express answer has always said them)."""
    if rank == 0:
        return index, index
    return index * rank, min((index + 1) * rank, n) - 1


def children(rank: int, index: int) -> list[tuple[int, int]]:
    """A block's four children, in text order: a rank-4 tile's beats, a coarser tile's tiles one rank down."""
    if rank == 0:
        return []
    child = 0 if rank == FANIN else rank // FANIN
    return [(child, index * FANIN + j) for j in range(FANIN)]


def level(rank: int) -> int:
    """A rank's level above a beat: beat 0, r4 1, r16 2, … (`dofm.rank_step`)."""
    return dofm.rank_step(rank)


# ---- step 1: the skeleton --------------------------------------------------------------------------------------

def shape_of(m: str, span: int, slots: int, build_rank: int | None) -> list[int]:
    """The calculator's shape for the form: ranks, coarse (oldest) to fine (newest)."""
    if m == "uniform":
        return dofm.linear_history(span, slots)
    if m == "recent":
        return dofm.nonlinear_history(span, slots)
    return dofm.rank_target_history(span, slots, build_rank, f=F_TARGET, g=G_TARGET)


def uniform_base(span: int, slots: int) -> int:
    """Uniform's base level: the calculator's (`dofm.linear_history`, the linear history) — the finest level
    whose blocks (the last one ragged) cover the window in at most `slots`."""
    ranks = dofm.ranks_for(span)
    base = ranks[-1]
    for rk in ranks:
        base = rk
        if dofm.ntiles(span, rk) <= slots:
            break
    return base


def head_of(m: str, span: int, slots: int, build_rank: int | None) -> int:
    """How many blocks the shape protects at the newest end: Recent's word-for-word exchanges (f of the slots),
    Rank target's blocks one level below the rank being built; Uniform none."""
    if m == "recent":
        return dofm.recent_head(span, slots)
    if m == "rank_target":
        fu = max(1, dofm.child_rank(build_rank))
        return min(int(F_TARGET * slots), math.ceil(span / fu))
    return 0


def lay(m: str, shape: list[int], s: int, e: int, head: int) -> list[tuple[int, int]]:
    """The shape laid on the real exchanges of [s, e): Uniform coarsest first from the oldest end (the calculator's
    newest-end opening lands at the newest end); Recent and Rank target from the newest end back, Recent's `head`
    word-for-word exchanges first, so a shape that plans more exchanges than the window holds loses its overshoot at
    the oldest end, never its newest part."""
    if m == "uniform":
        return uniform_rules().lay(shape, s, e)
    return dofm._lay_cover_newest_first(shape, s, e, head if m == "recent" else 0)


def lay_uniform(shape: list[int], s: int, e: int) -> list[tuple[int, int]]:
    """Uniform's shape laid on the real exchanges of [s, e): its base level (the shape's coarsest) across the window,
    the edges by the coarsest aligned blocks no coarser than the base that fit (the window forces them), then as many of the newest whole base
    blocks opened one level down as the calculator opened — one unbroken run back from the newest end, the ragged
    newest stretch (the blocks after the last whole base block) counted as the first (the calculator opens its newest,
    partial block first). Laying the shape coarse-first from the oldest end instead puts the opened blocks wherever
    the shape runs out — on off-grid windows, before closed newer base blocks (for example, laying finer blocks in the
    middle while leaving newer base blocks closed, or overshooting the base at the window's end)."""
    if not shape:
        return []
    base = max(shape)
    if base == 0:
        return [(0, i) for i in range(s, e)]
    opens = dofm.ntiles(e - s, base) - shape.count(base)        # each opening took one base block out of the shape
    laid: list[tuple[int, int]] = []
    pos = s
    while pos < e:                                            # never coarser than the base, even past an edge
        r = base
        while r and not (pos % r == 0 and pos + r <= e):
            r = dofm.child_rank(r)
        laid.append((r, pos // r) if r else (0, pos))
        pos += r or 1
    k = len(laid) - 1
    if opens > 0 and laid[k][0] != base:                      # the ragged newest stretch: the first opening
        opens -= 1
        while k >= 0 and laid[k][0] != base:
            k -= 1
    while opens > 0 and k >= 0:
        r, i = laid[k]
        if r != base:                                         # the oldest edge: nothing further back to open
            break
        laid[k:k + 1] = children(r, i)
        opens -= 1
        k -= 1
    return laid


# ---- Uniform's rules ---------------------------------------------------------------------------------------------
#
# `UniformOneLevel` — the skeleton at 428 a block (`BLOCK_ESTIMATE`), its base level laid across the window with the
# opened blocks one run back from the newest end (`lay_uniform`), the fill opening only base-level blocks, newest
# first, one level down, then stopping; the answer records `block_estimate` and Uniform's `skeleton.base`.
class UniformOneLevel:
    """Uniform expanding one level below its base only, newest first, then stopping."""
    estimate = BLOCK_ESTIMATE

    @staticmethod
    def base(span: int, slots: int) -> int:
        return uniform_base(span, slots)

    @staticmethod
    def lay(shape: list[int], s: int, e: int) -> list[tuple[int, int]]:
        return lay_uniform(shape, s, e)

    @staticmethod
    def candidates(blocks: list[dict], base: int):
        """A step of more than one level only where its coarser side is of the base level (nothing is opened below
        the level one under the base); then the newest block of the base level, and only that (a miss ends the
        fill)."""
        for j in steps(blocks):
            if blocks[j]["rank"] == base:
                yield j, False
        at = [k for k, b in enumerate(blocks) if b["rank"] == base and base]
        if at:
            yield at[-1], True

    @staticmethod
    def answer_fields(estimate: int) -> dict:
        return {"block_estimate": estimate}

    @staticmethod
    def skeleton_fields(m: str, base: int) -> dict:
        return {"base": base} if m == "uniform" else {}


def uniform_rules() -> type[UniformOneLevel]:
    """Uniform's active rule set (unconditional)."""
    return UniformOneLevel


def protected(build_rank: int, head: int, span: int) -> int:
    """Rank target's protected newest part, in exchanges: `head` blocks one level below the rank being built (at
    least one), never more than the window. Counted in exchanges, not blocks: a window that ends off the grid ends
    on a few exchanges word for word, and those alone must not stand for the protected part."""
    return min(span, max(1, head) * max(1, dofm.child_rank(build_rank)))


def under_build_rank(blocks: list[tuple[int, int]], build_rank: int, edge: int) -> list[tuple[int, int]]:
    """Rank target rule: the head of the history must never outrank the tile rank being built (e.g. a rank-64 build
    never has a rank-64 block shaping its newest part). Every block that reaches into the protected newest part — the
    exchanges from `edge` on — is opened until it is finer than the rank being built, regardless of slots."""
    out = list(blocks)
    k = len(out) - 1
    while k >= 0:
        r, i = out[k]
        hi = (i + 1) * r if r else i + 1
        if hi <= edge:
            break
        if r >= build_rank:
            out[k:k + 1] = children(r, i)
            k += FANIN - 1
            continue
        k -= 1
    return out


class Blocks:
    """The blocks read so far for one express, asked of the Datalake Service only once each; each counted once."""

    def __init__(self, fetch):
        self.fetch, self.rows, self.asked = fetch, {}, set()

    def get(self, wanted) -> None:
        need = [b for b in dict.fromkeys(wanted) if b not in self.asked]
        if need:
            got = self.fetch(need)
            self.asked.update(need)
            for b, row in got.items():
                row.setdefault("_tok", tokens(row["text"]))
                self.rows[b] = row

    def complete_cover(self, roots) -> dict:
        """For each block: the finest-needed complete cover of its span — itself when it is complete, else its
        children's, rank by rank down to raw beats — as rows in text order; None when no complete cover exists
        (a missed beat, or one not built). Never a missed, partial or unbuilt block."""
        tree: dict = {}
        pending = list(roots)
        while pending:
            self.get(pending)
            nxt = []
            for b in pending:
                if b in tree:
                    continue
                row = self.rows.get(b)
                if row is not None and row["state"] == "complete":
                    tree[b] = True
                elif b[0] == 0:
                    tree[b] = None
                else:
                    tree[b] = children(*b)
                    nxt.extend(tree[b])
            pending = nxt

        def build(b):
            t = tree[b]
            if t is True:
                return [self.rows[b]]
            if t is None:
                return None
            parts = [build(c) for c in t]
            return None if any(x is None for x in parts) else [r for x in parts for r in x]
        return {r: build(r) for r in roots}


def stepped(block: tuple[int, int], rows: list[dict], state: str) -> dict:
    """What `stepped_around` says of a block covered by finer complete blocks instead."""
    return {"rank": block[0], "index": block[1], "state": state,
            "covered_by": [[r["rank"], r["index"]] for r in rows if r["state"] == "complete"]}


def place(planned: list[tuple[int, int]], found: Blocks, smooth: bool) -> tuple[list[dict], list, list]:
    """The skeleton's blocks as the store holds them. A block that is not complete is covered by its children, the
    same way, down to the exchanges (noted in the stepped-around list); an exchange the store holds but has no
    content for stays with no text; one it does not hold is left out (the unavailable list). `smooth` (Recent and
    Rank target): a block coarser than the one before it is opened too, so levels never get finer going back."""
    out: list[dict] = []
    around: list = []
    gone: list = []
    found.get(planned)

    def resolve(b, floor):
        row = found.rows.get(b)
        if row is not None and row["state"] == "complete" and (not smooth or b[0] <= floor):
            out.append(row)
            return b[0]
        if b[0] == 0:
            if row is None:
                gone.append(b)
                return floor
            r = dict(row)
            if r["state"] == "missed":
                r["text"], r["_tok"] = "", tokens("")
            out.append(r)
            return 0
        kids = children(*b)
        found.get(kids)
        mark = len(out)
        for c in kids:
            floor = resolve(c, floor)
        if row is None or row["state"] != "complete":
            around.append(stepped(b, out[mark:], row["state"] if row else "not built"))
        return floor

    floor = 1 << 62
    for b in planned:
        floor = resolve(b, floor)
    return [dict(r) for r in out], around, gone


def skeleton(budget: int, m: str, s: int, e: int, build_rank: int | None, found: Blocks | None):
    """Step 1: the skeleton laid with the estimate, checked against the blocks' token counts and laid again
    with a raised estimate until it fits (or one slot is left). Returns (planned, placed rows, stepped around,
    unavailable, how); with no `found`, only the first skeleton (`cover`)."""
    span = e - s
    est = estimate_for(m)
    slots = max(1, budget // est)
    # Recent's word-for-word head is f of the slots at 750 (`dofm.BLOCK_EST`), whatever the estimate: raising the
    # estimate takes blocks from the fade behind it, never from it, so more room never shows less of the newest part.
    # Rank target's protected part is likewise the one 750 gives, at least one block, held in exchanges.
    head0 = head_of(m, span, max(1, budget // dofm.BLOCK_EST), build_rank)
    if m == "rank_target":
        head0 = max(head0, 1)
    tried: list[dict] = []
    first = None
    while True:
        head = head0 if m != "uniform" else 0
        planned = lay(m, shape_of(m, span, slots, build_rank), s, e, head)
        if first is None:
            first = planned
        if m == "rank_target":
            planned = under_build_rank(planned, build_rank, e - protected(build_rank, head0, span))
        if found is None:
            return planned, None, None, None, {"slots": slots, "head": head, "first": first, "tried": tried,
                                               "estimate": estimate_for(m), "base": uniform_rules().base(span, slots)}
        rows, around, gone = place(planned, found, smooth=m != "uniform")
        total = total_tokens([r["_tok"] for r in rows])
        tried.append({"estimate": est, "slots": slots, "blocks": len(planned), "tokens": total})
        if total <= budget or slots == 1:
            return planned, rows, around, gone, {"slots": slots, "head": head, "first": first, "tried": tried,
                                                 "estimate": estimate_for(m), "base": uniform_rules().base(span, slots)}
        est = math.ceil(est * total / budget)                    # raised by the overflow's proportion
        slots = max(1, min(slots - 1, budget // est))            # fewer blocks, never the same count again


# ---- step 2: the fill ------------------------------------------------------------------------------------------

def _key(b: dict) -> tuple[int, int]:
    return b["rank"], b["index"]


def _at(blocks: list[dict], key: tuple[int, int]) -> int | None:
    return next((k for k, b in enumerate(blocks) if _key(b) == key), None)


def opening(p: dict, found: Blocks) -> tuple[list[dict] | None, list[dict]]:
    """What opening a block puts in its place (None: a child's span has no complete cover), and the children
    stepped around."""
    kids = children(p["rank"], p["index"])
    covers = found.complete_cover(kids)
    rows, around = [], []
    for c in kids:
        cov = covers.get(c)
        if cov is None:
            return None, []
        if len(cov) != 1 or _key(cov[0]) != c:
            row = found.rows.get(c)
            around.append(stepped(c, cov, row["state"] if row else "not built"))
        rows.extend(dict(r) for r in cov)
    return rows, around


def unit(blocks: list[dict], k: int, found: Blocks):
    """One opening: `blocks[k]` into its children, and every coarser neighbour a step more than one level from them
    taken down too, so the levels stay a gradient. Returns (blocks after, tokens added, stepped around, opened);
    None when `blocks[k]` cannot be opened. A neighbour that cannot be opened stays (the data forces it)."""
    nb = list(blocks)
    delta, steps, keys = 0, [], []
    queue = [_key(blocks[k])]
    while queue:
        key = queue.pop(0)
        j = _at(nb, key)
        if j is None or nb[j]["rank"] == 0:
            continue
        rows, st = opening(nb[j], found)
        if rows is None:
            if not keys:
                return None
            continue
        delta += total_tokens([r["_tok"] for r in rows]) - nb[j]["_tok"]   # the blank line before it stays
        nb[j:j + 1] = rows
        keys.append(key)
        steps.extend(st)
        lo, hi = j, j + len(rows) - 1
        if lo > 0 and level(nb[lo - 1]["rank"]) - level(nb[lo]["rank"]) > 1:
            queue.append(_key(nb[lo - 1]))
        if hi + 1 < len(nb) and level(nb[hi + 1]["rank"]) - level(nb[hi]["rank"]) > 1:
            queue.append(_key(nb[hi + 1]))
    return nb, delta, steps, keys


def steps(blocks: list[dict]):
    """Each step of more than one level between neighbours, newest first: the index of its coarser side."""
    for k in range(len(blocks) - 2, -1, -1):
        a, b = blocks[k], blocks[k + 1]
        if abs(level(a["rank"]) - level(b["rank"])) > 1:
            yield k if a["rank"] > b["rank"] else k + 1


def candidates(blocks: list[dict], m: str, found: Blocks, base: int = 0):
    """The blocks the fill tries to open next, in order, each with whether a miss ends the fill. Uniform's are its
    rules' (`uniform_rules().candidates`). Recent and Rank target: first any step of more than one level (its coarser
    side, newest first); then the form's order."""
    if m == "uniform":
        yield from uniform_rules().candidates(blocks, base)
        return
    for j in steps(blocks):
        yield j, False
    trans = [k for k in range(len(blocks) - 1, -1, -1) if blocks[k]["rank"]
             and (blocks[k + 1]["rank"] if k + 1 < len(blocks) else 0) < blocks[k]["rank"]]
    if m == "recent":
        # the most compressed block closest to the present: summaries of summaries; a summary of four is
        # opened into exchanges only once nothing coarser can be opened at all — the word-for-word part then grows
        # only with the room, never shrinks as the size asked grows
        coarse = [k for k in trans if blocks[k]["rank"] > FANIN]
        if any(blocks[k]["rank"] > FANIN and opening(blocks[k], found)[0] is not None for k in range(len(blocks))):
            trans = coarse
        else:
            trans = [k for k in trans if blocks[k]["rank"] == FANIN]
    for k in trans:
        yield k, False


def fill(blocks: list[dict], budget: int, m: str, found: Blocks, around: list, base: int = 0) -> tuple[list[dict], list]:
    """Step 2: open blocks while the text stays within the size asked, in the form's order (Uniform: its
    rules', opening only its `base` level's blocks, each one level down)."""
    total = total_tokens([b["_tok"] for b in blocks])
    opened: list = []
    while True:
        found.get([c for b in blocks if b["rank"] for c in children(b["rank"], b["index"])])
        accepted = False
        for k, stop in candidates(blocks, m, found, base):
            res = unit(blocks, k, found)
            if res is not None and total + res[1] <= budget:
                blocks, total = res[0], total + res[1]
                around.extend(res[2])
                opened.extend(res[3])
                accepted = True
                break
            if stop:
                break
        if not accepted:
            return blocks, opened


# ---- Rank target's rules -----------------------------------------------------------------------------------------
#
# `RankTargetGradient`, where X is the rank being built:
#   1. X is the ceiling: nothing in the read is coarser than X.
#   2. Finer when the room allows: leftover room goes to more resolution, newest first.
#   3. A gradient, never a step: from the newest end back, each block the same level or one coarser, up to X;
#      the newest end is the finest.
#   4. It fills the room as well as it can: the whole stretch asked, never over the size asked.
#   5. If it does not fit, it is cut to size, and the answer carries one short warning, N the tokens the whole
#      stretch needs at X: "Output truncated, increase token count to 9,614 to fit".
# The skeleton starts from `BLOCK_ESTIMATE` (428) to compute slots; the finest level no coarser than X whose blocks
# cover the stretch within them is laid across it (`rt_lay`); the planned blocks' real token counts are added up and,
# if over, the estimate is raised and a coarser level laid, up to X. Then `rt_fill` opens the coarsest level first,
# newest block first, one level down; a block that cannot be opened is passed over without stopping the rest. Missing
# summaries are stepped around as for every form.


def rt_lay(top: int, s: int, e: int) -> list[tuple[int, int]]:
    """[s, e) covered by the coarsest aligned blocks no coarser than `top`, from the oldest end; then every step of
    more than one level opened on its coarser side, so the ragged ends are a gradient (the oldest edge steps up into
    the grid as the window forces; the newest end steps down to the window's end)."""
    laid: list[tuple[int, int]] = []
    pos = s
    while pos < e:
        r = top
        while r and not (pos % r == 0 and pos + r <= e):
            r = dofm.child_rank(r)
        laid.append((r, pos // r) if r else (0, pos))
        pos += r or 1
    k = 0
    while k < len(laid) - 1:
        a, b = laid[k], laid[k + 1]
        if abs(level(a[0]) - level(b[0])) > 1:
            j = k if a[0] > b[0] else k + 1
            laid[j:j + 1] = children(*laid[j])
            k = max(0, k - 1)
            continue
        k += 1
    return laid


def rt_base(slots: int, s: int, e: int, top: int) -> int:
    """The finest level no coarser than `top` whose blocks (`rt_lay`) cover [s, e) within `slots`; `top` if none."""
    base, r = top, top
    while True:
        if len(rt_lay(r, s, e)) > slots:
            break
        base = r
        if r == 0:
            break
        r = dofm.child_rank(r)
    return base


def rt_skeleton(budget: int, s: int, e: int, top: int, found: Blocks | None):
    """Step 1 under its rules: laid with the estimate, the planned blocks' real token counts checked,
    the estimate raised and a coarser level laid while over, never coarser than `top`."""
    est = BLOCK_ESTIMATE
    slots = max(1, budget // est)
    base = rt_base(slots, s, e, top)
    first = rt_lay(base, s, e)
    tried: list[dict] = []
    while True:
        planned = rt_lay(base, s, e)
        how = {"slots": slots, "head": 0, "first": first, "tried": tried, "estimate": BLOCK_ESTIMATE, "base": base}
        if found is None:
            return planned, None, None, None, how
        rows, around, gone = place(planned, found, smooth=False)
        total = total_tokens([r["_tok"] for r in rows])
        tried.append({"estimate": est, "slots": slots, "blocks": len(planned), "tokens": total, "base": base})
        if total <= budget or base == top:
            how["ceiling_tokens"] = total if base == top else None
            return planned, rows, around, gone, how
        est = math.ceil(est * total / budget)                    # raised by the overflow's proportion
        slots = max(1, min(slots - 1, budget // est))
        coarser = FANIN if base == 0 else base * FANIN
        base = min(top, max(rt_base(slots, s, e, top), coarser))  # always at least a level coarser: it ends at top


def rt_candidates(blocks: list[dict], openable) -> list[int]:
    """The openings rule 2 and 3 allow next: a block may be opened only when no newer block at its level or coarser
    could be opened instead (the newest first; a block that cannot be opened is passed over); the coarsest level
    first, then the newest."""
    out, best = [], -1
    for k in range(len(blocks) - 1, -1, -1):
        r = blocks[k]["rank"]
        if not r or not openable(k):
            continue
        if level(r) > best:
            out.append(k)
            best = level(r)
    return sorted(out, key=lambda k: (-level(blocks[k]["rank"]), -k))


def rt_fill(blocks: list[dict], budget: int, found: Blocks, around: list) -> tuple[list[dict], list]:
    """Step 2 under its rules: open while the text stays within the size asked, in `rt_candidates`' order,
    each opening taking a coarser neighbour down with it where it would leave a step (`unit`)."""
    total = total_tokens([b["_tok"] for b in blocks])
    opened: list = []
    can: dict = {}

    def openable(k):
        key = _key(blocks[k])
        if key not in can:
            can[key] = opening(blocks[k], found)[0] is not None
        return can[key]

    while True:
        found.get([c for b in blocks if b["rank"] for c in children(b["rank"], b["index"])])
        accepted = False
        for k in rt_candidates(blocks, openable):
            res = unit(blocks, k, found)
            if res is not None and total + res[1] <= budget:
                blocks, total = res[0], total + res[1]
                around.extend(res[2])
                opened.extend(res[3])
                accepted = True
                break
        if not accepted:
            return blocks, opened


class RankTargetGradient:
    """Rank target under its unconditional gradient rules."""

    @staticmethod
    def cover(budget: int, s: int, e: int, br: int):
        planned, _, _, _, how = rt_skeleton(budget, s, e, br, None)
        return planned, how

    @staticmethod
    def read(budget: int, s: int, e: int, br: int, found: Blocks):
        planned, blocks, around, gone, how = rt_skeleton(budget, s, e, br, found)
        before_fill = [[b["rank"], b["index"]] for b in blocks]
        blocks, opened = rt_fill(blocks, budget, found, around) if blocks else (blocks, [])
        blocks, truncated = truncate(blocks, budget, "rank_target")   # rule 5: the newest kept, the oldest left out
        how = dict(how, window=[s, e], budget=budget, build_rank=br)
        return planned, before_fill, blocks, around, gone, opened, truncated, how

    @staticmethod
    def finish(answer: dict, how: dict) -> dict:
        """The answer's own fields: the estimate it started from, the skeleton's level, and rule 5's warnings."""
        answer["block_estimate"] = how["estimate"]
        answer["skeleton"]["base"] = how["base"]
        warnings = []
        if answer["truncated"]:   # one short truncation warning
            over = how.get("ceiling_tokens") is not None and how["ceiling_tokens"] > how["budget"]
            warnings.append("Output truncated, increase token count to "
                            + (f"{how['ceiling_tokens']:,} " if over else "") + "to fit")
        answer["warnings"] = warnings
        return answer


def rank_target_rules() -> type[RankTargetGradient]:
    """Rank target's active rule set (unconditional)."""
    return RankTargetGradient


# ---- never more than asked -------------------------------------------------------------------------------------

def cut(text: str, limit: int) -> str:
    """The longest start of `text` the one counter puts at `limit` tokens or fewer."""
    if limit <= 0:
        return ""
    if tokens(text) <= limit:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tokens(text[:mid]) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def _cut_row(b: dict, limit: int) -> dict:
    text = cut(b["text"], limit)
    return dict(b, text=text, _tok=tokens(text), cut=True)


def truncate(blocks: list[dict], budget: int, m: str) -> tuple[list[dict], bool]:
    """If all else fails, cut the output to the requested budget rather than exceeding it."""
    if total_tokens([b["_tok"] for b in blocks]) <= budget:
        return blocks, False
    if m == "uniform":                                      # every block by the same share: the whole window kept
        total = total_tokens([b["_tok"] for b in blocks])
        room = max(0, budget - sep_tokens() * (len(blocks) - 1))
        share = room / max(1, total - sep_tokens() * (len(blocks) - 1))
        while True:
            out = [_cut_row(b, int(b["_tok"] * share)) for b in blocks]
            if total_tokens([b["_tok"] for b in out]) <= budget or share <= 0:
                break
            share *= 0.9
        if total_tokens([b["_tok"] for b in out]) <= budget:
            return out, True
        blocks = out                                        # the blank lines alone pass it: the oldest go below
    out: list[dict] = []                                    # the newest kept whole, the oldest left out
    for b in reversed(blocks):
        room = budget - total_tokens([x["_tok"] for x in out]) - (sep_tokens() if out else 0)
        if b["_tok"] <= room:
            out.insert(0, b)
            continue
        part = _cut_row(b, room)
        if part["text"]:
            out.insert(0, part)
        break
    return out, True


def _cut_to_size(text: str, parts: list[str], cover: list[dict], budget: int) -> tuple[str, list[dict], bool]:
    """Final safeguard: count the finished text whole with the one counter. Because tokenization is not
    strictly additive across blank-line separators, the joined text can exceed the budget by a few tokens;
    when that happens, truncate the tail to fit, mark the newest kept block `cut`, and drop any block left
    empty along with its preceding separator."""
    if not text or tokens(text) <= budget:
        return text, cover, False
    text = cut(text, budget)
    out = [dict(c) for c in cover if c["start"] < len(text)]
    while out:
        k = len(out) - 1
        part = text[out[k]["start"]:out[k]["start"] + len(parts[k])]
        if part:
            break
        out.pop()                                           # no text of it left: it goes, its blank line with it
        text = text[:max(0, out[-1]["start"] + len(parts[k - 1]))] if out else ""
    if out:
        k = len(out) - 1
        text = text[:out[k]["start"] + len(part)]
        if part != parts[k]:
            out[k]["cut"] = True
        out[k]["tokens"] = tokens(part) + (sep_tokens() if k else 0)
    return text, out, True


# ---- the express -----------------------------------------------------------------------------------------------

def _tail_end(fetch, s: int, e: int) -> int:
    """The end of the window as the store holds it: the newest exchanges it does not hold yet (a conversation still
    being narrated) are left out of the read and named, so the read's newest part is what it holds."""
    end = e
    while end > s:
        probe = [(0, i) for i in range(max(s, end - TAIL_PROBE), end)]
        rows = fetch(probe)
        held = [i for (_, i) in rows]
        if held:
            return max(held) + 1
        end = probe[0][1]
    return e


def _spans(gone: list[tuple[int, int]]) -> list[list[int]]:
    """Positions left out, as [first, last] runs."""
    pos = sorted(i for _, i in gone)
    out: list[list[int]] = []
    for p in pos:
        if out and out[-1][1] == p - 1:
            out[-1][1] = p
        else:
            out.append([p, p])
    return out


def cover(n: int, budget: int, mode: str = "recent", start=None, end=None, build_rank=None) -> dict:
    """The skeleton a size would give at the form's estimate (`estimate_for`), with no store read."""
    m = _mode(mode)
    br = _build_rank(m, build_rank)
    s, e = _window(n, start, end)
    if m == "rank_target":
        planned, how = rank_target_rules().cover(int(budget), s, e, br)
    else:
        planned, _, _, _, how = skeleton(int(budget), m, s, e, br, None)
    return {"n": n, "slots": how["slots"], **uniform_rules().answer_fields(how["estimate"]), "window": [s, e], "mode": m, "build_rank": br, "head": how["head"],
            "cover": [{"rank": r, "index": i, "lo": lo_hi(r, i, n)[0], "hi": lo_hi(r, i, n)[1]} for r, i in planned]}


def express(reads: Reads, *, run: str = "", session: str = "", budget: int, mode: str | None = None,
            start=None, end=None, build_rank=None) -> dict:
    """The answer `POST /express` gives: `run`, `session`, `n`, `window`, `mode`, `build_rank`, `slots`, `cover`
    (each block's rank, index, lo, hi, id, tokens, state, start in `text`, and `cut` where it was cut), `text`,
    `tokens_asked`, `tokens_returned`, `block_estimate` (the estimated block size the read started from), `planned`
    (the skeleton that fitted), `skeleton` (the first one, laid with the estimate, and each estimate tried with its
    slots and tokens; Uniform's `base` level), `before_fill`, `stepped_around`, `unavailable`
    (exchanges the store does not hold, as [first, last] runs), `opened`, `head`, `truncated`."""
    t0 = time.time()
    m = _mode(mode)
    br = _build_rank(m, build_rank)
    if not run and not session:
        raise Refused(400, "invalid", "a run or a session is required")
    budget = int(budget)
    if budget <= 0:
        raise Refused(400, "invalid", f"the size asked must be at least one token, not {budget}")
    info, _ = reads.run_blocks(run=run, session=session)
    n = info["n"]

    def fetch(wanted):
        return reads.run_blocks(run=info["run"], blocks=wanted)[1] if wanted else {}

    base = {"run": info["run"], "session": info["session"], "n": n, "mode": m, "build_rank": br,
            "tokens_asked": budget, "served_from": "store"}
    if n == 0:                                               # nothing narrated yet: an empty read, not an error
        return {**base, "window": [0, 0], "slots": 0, **uniform_rules().answer_fields(estimate_for(m)), "cover": [], "text": "", "tokens_returned": 0, "planned": [],
                "skeleton": {"first": [], "tried": [], "estimates": []}, "before_fill": [], "stepped_around": [],
                "unavailable": [], "held": [0, 0],
                "opened": 0, "head": 0, "truncated": False, "cut_to_size": False, "shape_slots": 0, "fallback": False,
                "ms": int((time.time() - t0) * 1000)}
    s, e = _window(n, start, end)
    found = Blocks(fetch)
    held_end = _tail_end(fetch, s, e)
    gone_tail = [(0, i) for i in range(held_end, e)]
    if held_end <= s:
        planned, blocks, around, gone, how = [], [], [], [], {"slots": 0, "head": 0, "first": [], "tried": [],
                                                              "estimate": estimate_for(m), "base": 0}
    elif m == "rank_target":
        planned, before_fill, blocks, around, gone, opened, truncated, how = \
            rank_target_rules().read(budget, s, held_end, br, found)
    else:
        planned, blocks, around, gone, how = skeleton(budget, m, s, held_end, br, found)
    if held_end <= s or m != "rank_target":
        before_fill = [[b["rank"], b["index"]] for b in blocks]
        blocks, opened = fill(blocks, budget, m, found, around, how["base"]) if blocks else (blocks, [])
        blocks, truncated = truncate(blocks, budget, m)

    text_parts, out_cover, pos = [], [], 0
    for k, b in enumerate(blocks):
        if k:
            pos += len(SEP)
        lo, hi = lo_hi(b["rank"], b["index"], n)
        c = {"rank": b["rank"], "index": b["index"], "lo": lo, "hi": hi, "id": b["id"],
             "tokens": b["_tok"] + (sep_tokens() if k else 0), "state": b["state"], "start": pos}
        if b.get("cut"):
            c["cut"] = True
        out_cover.append(c)
        text_parts.append(b["text"])
        pos += len(b["text"])
    text, tokens_returned = SEP.join(text_parts), sum(c["tokens"] for c in out_cover)
    text, out_cover, cut_to_size = _cut_to_size(text, text_parts, out_cover, budget)
    if cut_to_size:
        truncated, tokens_returned = True, tokens(text)
    answer = {
        **base, "window": [s, e], "slots": how["slots"], **uniform_rules().answer_fields(how["estimate"]), "cover": out_cover, "text": text,
        "tokens_returned": tokens_returned, "cut_to_size": cut_to_size,
        "planned": [{"rank": r, "index": i, "lo": lo_hi(r, i, n)[0], "hi": lo_hi(r, i, n)[1],
                     "id": (found.rows.get((r, i)) or {}).get("id", "")} for r, i in planned],
        "skeleton": {"first": [list(b) for b in how["first"]], "tried": how["tried"],
                     "estimates": [t["estimate"] for t in how["tried"]],
                     **uniform_rules().skeleton_fields(m, how["base"])},
        "before_fill": before_fill, "stepped_around": around, "unavailable": _spans(list(gone) + gone_tail),
        "held": [s, held_end], "opened": len(opened), "head": how["head"], "truncated": truncated,
        "shape_slots": how["slots"], "fallback": False, "ms": int((time.time() - t0) * 1000),
    }
    if m == "rank_target" and held_end > s:
        answer = rank_target_rules().finish(answer, how)
    return answer
