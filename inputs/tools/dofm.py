# =====================================================================================================
# STANDING PROCEDURE — the Hot Buffer, the flush and data handling: raise any inconsistency or block
# explicitly, with evidence; investigate read-only; make no change to them without discussion and approval
# first. Missing data is not necessarily broken: find why before filling it. Judge by the state of the data,
# not by error types.
# =====================================================================================================

"""dofm.py — Depth-of-Field Memory: express(session, X) over aligned powers-of-four LOD tiles.

Matches the validated block-model calculator (`docs/site/dofm-calc.html`), which is the reference for
how history is composed; this module implements its three methods (parity-tested) and maps the covers
onto the real tile grid + build/store machinery.

BLOCK MODEL. A block (tile) is one summary costing ~one block-unit (BLOCK_EST tok) FLAT,
whatever its rank. A block's RANK is only how many beats it covers, on the aligned
powers-of-four grid: raw=1, r4=4, r16=16, r64=64, r256=256, r1024=1024, …  A rank-R tile at
index i covers beats [i*R, (i+1)*R). A token budget is therefore a COUNT OF BLOCKS (slots =
budget // BLOCK_EST) to stack.

DESIGN INVARIANT — block ORDER is the model, not block size. This module's job is the
ARRANGEMENT of blocks (which ranks, in what order, coarse-old -> fine-recent); that ordering is
what maximizes the compression math and keeps the stack RECOMPOSABLE at any budget. It works in a
COUNT of blocks (slots). What a block WEIGHS in tokens — raw beat vs summary tile, raw-tip sizing,
tight-budget counts — is the FILL / DISTILLATION step, NOT this algorithm's concern. Do NOT
"optimize this algorithm for token size": trading block order for token accounting is a backwards
anti-pattern that breaks the model. Token sizing is deferred to distillation, on purpose.

TWO KNOBS ON ONE LENS (the DOF/camera metaphor):
  f = APERTURE — protects the NEWEST: a floor of most-recent blocks kept at the floor rank.
  g = SHUTTER  — smears the OLDEST into coarse blocks and hands the freed budget to the finest
                 ramp band; g grows that band linearly (a smooth dial), over a banded staircase
                 that never skips a rank.

THREE HISTORY METHODS (all in `_dof_history` / `_linear_history`, slot units):
  linear      — uniform grounding: the finest single rank that tiles the whole span within
                budget, then expand one rank down recent-first.
  nonlinear   — the EXPRESS read: DOF ramp with a RAW floor (floor_rank = 0). The consumer path.
  rank-target — the BUILD grounding: DOF ramp whose floor is rank-1 (the child rank) of the tile
                being built, so an r64 build is grounded by an r16 head. nonlinear is the r4-build
                special case (r4's child is raw).

    uv run --with lancedb python dofm.py digest-run <session> [--run <id>] --top   # narrator + summarizer
    uv run --with lancedb python dofm.py express <run_id> <X>                        # pure read
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import random
import re
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

import embed
import hot_buffer as hb
import narrate
import narration
import rollup
import store
from narration import GAP, INTERRUPTED, NO_OUTPUT
from schema import DigestRun, NarrativeRun, NarrativeSummary, NodeEmbedding, ParseError, SessionCache

FANIN = 4                          # aligned powers of four: raw(1), r4, r16, r64, r256, r1024, …
BLOCK_EST = 750                    # a block's nominal flat cost (~500-1000). One block-unit = one slot.
BUILD_WINDOW = 64_000              # build window a tile is summarized in (content + history)
MARGIN = 2_000
MIN_HIST = 8_000                   # reserve at least this much window for history when content is large
#   GAP, the marker a failed beat or tile holds, is imported from `narration` (one of the three texts a
#   block holds when it produced nothing). A failed block is a hole in the history and should be ignored; it is
#   marked with a gap notation so the summarizer knows that part is unintelligible. Deliberately
#   bracketed and explicit rather than prose, so a summary above it reads an ABSENCE rather than content.
#   Used for a failed beat and a failed tile alike. A gap is never embedded: a vector for it would make
#   the marker itself findable by meaning.
GAP_RETRY_CAP = 3                  # how many recorded failures before a gap is left alone.
#   A marker is NOT a summary, so a resume must not treat it as done — otherwise one outage leaves a
#   session permanently full of markers that read as fully distilled. It is retried instead. The cap
#   stops a beat that can never succeed from costing a model call on every run for ever; the count
#   comes from the `beat_failed` rows already recorded against that beat's id.
#   The marker a failed beat carries. It is a real row with a deterministic id, so the pyramid above
#   still builds and a later pass can rebuild exactly the beats the error table names.
HISTORY_BLOCK_CAP = 10_000         # a RAW block entering the history is squashed to this.
#   Any single raw block over 10k tokens entering background history is disproportionately large noise
#   and risks blowing the model context window. Capping it applies only when used as background — the
#   same exchange is still summarised in full when it is the primary target being summarised.

# f/g defaults — capability knobs (aperture/shutter). Exposed as constants so they are easy to tune.
F_READ, G_READ = 0.25, 1.0         # express READ (nonlinear, raw floor): quarter raw tip, strong recent DOF
F_BUILD, G_BUILD = 0.25, 0.8       # build grounding (rank-target): protect recent at rank-1, strong old smear

# rank-gated reasoning cap (thinking_token_budget). Thinking ON everywhere; the cap scales with how much
# the block must PRIORITISE. r4 is play-by-play (cheap); coarse blocks earn cause/effect modelling.
THINK_BUDGET = {4: 300, 16: 500, 64: 1000}
THINK_DEFAULT = 2000
COMBINE_MAX_TOKENS = 4000          # total output cap; max - thinking >= ~2000 so the answer never starves

# rank-gated OUTPUT SIZE — a length instruction appended to the build call. The model ignores token-count
# requests but tracks a WORD count and copies the single-paragraph FORM of the recipe's few-shot examples,
# which is what tamed the multi-paragraph runaways. r4 stays terse play-by-play; r16+ gets ~200 words.
# Lives here (code), like THINK_BUDGET — the calibration prose + examples live in the recipe prompt (DB).
SIZE_INSTR = {4: "in 2-3 sentences"}
SIZE_DEFAULT = "in approximately 200 words"
ANSWER_HEADROOM = 1200             # answer room ON TOP of the thinking budget (max = tb + this); caps runaway

# ---- Complete-only tile building ---------------------------------------------------------------
# A tile position exists only where EVERY child of its span exists. The last, half-full span of each
# rank simply has no tile and no vector, so a tile is written once and never rebuilt, and a reader
# takes the beats below it instead (the cover builder never names a span that is not full).
TILES_COMPLETE_ONLY = True
# Each finished block is written as ONE instance in the Hot Buffer — its node, its vector, its
# beat or tile row and its `next` / `parent_of` links — written ready, one write per block, at once.
# The pass writes no home block table; the Rust flush is the only writer to home tables.
WRITER = "dofm.py digest-run"
HOME_BLOCK_TABLES = ("session_cache", "narrative_summary", "node_embedding", "nodes", "edges")
BUILT_CHUNK = 2048                 # ids per `hb.live_nodes` question when asking what is built
EMBED_FAILED = "embed_failed"      # the failure-log kind of a block written not ready: its vector failed
EMBEDDING = "embedder"             # the embedding task type whose column a block's node defaults to


def get_token_len(in_txt: str) -> int:
    """Token count. One implementation, in `narrate._tok`; this is the name the rest of the code uses."""
    return narrate._tok(in_txt)


# ---- what one pass cost: model calls and store writes, counted where they happen ---------------
# Read off the run, not assumed: `digest_forward` prints this line at the end of every pass, so a
# measurement of "the writes it commits per table" is the distiller's own count.
class Cost:
    """Counters for one forward pass. Thread-safe: the scheduler builds up to `concurrency` at once."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.model_calls = 0                 # every call that reaches the endpoint (beats, tiles, retries)
        self.writes: Counter = Counter()     # write CALLS per table (an append of 400 rows is one)
        self.rows: Counter = Counter()       # rows those writes carried
        self.deleted = 0                     # stale tiles removed that the pass does not rebuild
        self.reads: Counter = Counter()      # TEXT queries per table (the resume decision makes none)
        self.read_rows: Counter = Counter()  # rows of text those queries carried — the pass's CONTENT cost
        self.live_asks = 0                   # `hb.live_nodes` queries asking what is built
        self.live_ids = 0                    # ids those questions named
        self.live_found = 0                  # of them, the blocks that are built

    def called(self, n: int = 1) -> None:
        with self.lock:
            self.model_calls += n

    def read(self, table: str, rows: int) -> None:
        with self.lock:
            self.reads[table] += 1
            self.read_rows[table] += rows

    def wrote(self, table: str, rows: int) -> None:
        with self.lock:
            self.writes[table] += 1
            self.rows[table] += rows

    def asked_live(self, ids: int, found: int) -> None:
        with self.lock:
            self.live_asks += 1
            self.live_ids += ids
            self.live_found += found

    def deleted_tiles(self, n: int) -> None:
        with self.lock:
            self.deleted += n

    def line(self) -> str:
        w = ", ".join(f"{t} {self.writes[t]} write{'' if self.writes[t] == 1 else 's'} "
                      f"({self.rows[t]} row{'' if self.rows[t] == 1 else 's'})"
                      for t in sorted(self.writes))
        r = ", ".join(f"{t} {self.reads[t]} read{'' if self.reads[t] == 1 else 's'} "
                      f"({self.read_rows[t]} row{'' if self.read_rows[t] == 1 else 's'})"
                      for t in sorted(self.reads))
        home = sorted(t for t in self.writes if t.split(" ")[0] in HOME_BLOCK_TABLES)
        return (f"model calls {self.model_calls}; tiles removed {self.deleted}; "
                f"what is built: {self.live_ids} ids asked live in {self.live_asks} "
                f"quer{'y' if self.live_asks == 1 else 'ies'}, {self.live_found} built; "
                f"text loaded: {r or '(none)'}; writes: {w or '(none)'}; "
                f"home block tables written: {', '.join(home) or 'none'}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsround(x: float) -> int:
    """Match JS Math.round (half up) so composition is byte-identical to the calculator."""
    return math.floor(x + 0.5)


# ============================================================================================
# COMPOSITION — ported verbatim from docs/site/dofm-calc.html (slot units; returns rank lists,
# coarse[old] -> fine[recent]). Parity-tested against the calculator.
# ============================================================================================
def ranks_for(n: int) -> list[int]:
    """[0, 4, 16, 64, …] up to the coarsest rank < n (never a single super-root over the span)."""
    out, r = [0], FANIN
    while r < n:
        out.append(r); r *= FANIN
    return out


def ntiles(span: int, rank: int) -> int:
    return span if rank == 0 else math.ceil(span / rank)


def child_rank(build_rank: int) -> int:
    """rank-1: r4->raw(0), r16->r4, r64->r16, r256->r64, …"""
    return 0 if build_rank <= FANIN else build_rank // FANIN


def banded_cover(span: int, slots: int, min_rank: int) -> list[int]:
    """A banded staircase covering `span` with `slots`, from `min_rank` up to the coarsest rank that
    fits. Every rank keeps a fair band (~equal tiles, floored at >=1 so no rank is skipped); the
    coarsest absorbs the coverage gap; leftover slots deepen the finest band. Coarse(old)->fine(recent)."""
    if span <= 0 or slots <= 0:
        return []
    real = [r for r in ranks_for(span) if r > 0]            # [4,16,...< span] — no super-root over the span
    if not real:
        return []                                           # span < 4: nothing to tile at rank>=4 (caller raw-fills)
    capped = not any(r >= min_rank for r in real)          # min_rank coarser than the whole span
    avail = [real[-1]] if capped else [r for r in real if r >= min_rank]  # cap at coarsest real (no super-root)
    coarsest = avail[-1]
    for X in avail:
        if ntiles(span, X) <= slots:
            coarsest = X; break                             # finest uniform that fits
    R = []
    r = avail[0]                                            # effective floor (== min_rank, or coarsest real if capped)
    while r <= coarsest:
        R.append(r); r *= FANIN
    m = len(R); sum_r = sum(R)
    t = max(1, _jsround(span / sum_r))                      # equal tiles per rank
    tiles = [t] * m
    covered = sum(tiles[i] * R[i] for i in range(m))
    if covered < span:
        tiles[m - 1] += math.ceil((span - covered) / coarsest)   # coarsest absorbs the gap
    tot = sum(tiles)
    for i in range(m - 1):
        if tot <= slots:
            break
        while tiles[i] > 1 and tot > slots:                # keep >=1 -> no skipped rank
            tiles[i] -= 1; tot -= 1
    if not capped:
        tiles[0] += max(0, slots - tot)                    # leftover -> finest band (skip on a degenerate tiny span)
    out: list[int] = []
    for k in range(m - 1, -1, -1):
        out.extend([R[k]] * tiles[k])
    return out                                             # coarse(old) -> fine(recent)


def _dof_history(session: int, num_slots: int, f: float, g: float, floor_rank: int) -> list[int]:
    """DOF ramp. f protects the NEWEST at `floor_rank`; g grows the finest band (one rank above the
    floor) linearly from its even-staircase baseline to the budget max, smearing the old remainder.
    floor_rank=0 -> Nonlinear (raw floor); floor_rank=X/4 -> Rank-target for a rank-X build."""
    fu = 1 if floor_rank == 0 else floor_rank                        # beats per protected (head) block
    prot_blocks = min(int(f * num_slots), math.ceil(session / fu))
    prot_beats = min(session, prot_blocks * fu)
    head = [floor_rank] * prot_blocks
    S = session - prot_beats                                         # old span
    M = num_slots - prot_blocks                                      # ramp slots
    if S <= 0 or M <= 0:
        return head
    band = FANIN if floor_rank == 0 else floor_rank * FANIN          # finest ramp band (= build rank)
    ranks = [r for r in ranks_for(S) if r >= band]
    Cmax = ranks[-1] if ranks else band
    if Cmax <= band:
        return [band] * min(M, ntiles(S, band)) + head
    C0 = Cmax
    for X in ranks:
        if ntiles(S, X) <= M:
            C0 = X; break
    R0 = []
    r = band
    while r <= C0:
        R0.append(r); r *= FANIN
    base_n = max(1, _jsround(S / sum(R0)))                           # even-staircase baseline band count
    max_n = (M * Cmax - S) // (Cmax - band)                         # x + ceil((S-band*x)/Cmax) <= M
    max_n = max(base_n, min(max_n, S // band))
    band_n = max(0, _jsround(base_n + g * (max_n - base_n)))         # SMOOTH in g
    older = banded_cover(S - min(S, band * band_n), M - band_n, band * FANIN)
    while len(older) + band_n > M and band_n > 0:                   # fit the budget
        band_n -= 1
        older = banded_cover(S - band * band_n, M - band_n, band * FANIN)
    return older + [band] * band_n + head                          # coarse-old -> band -> floor-newest


def nonlinear_history(session: int, num_slots: int, f: float = F_READ, g: float = G_READ) -> list[int]:
    """The EXPRESS read: DOF ramp with a raw floor."""
    return _dof_history(session, num_slots, f, g, 0)


def rank_target_history(session: int, num_slots: int, build_rank: int,
                        f: float = F_BUILD, g: float = G_BUILD) -> list[int]:
    """The BUILD grounding: DOF ramp whose floor is rank-1 of the tile being built."""
    return _dof_history(session, num_slots, f, g, child_rank(build_rank))


def linear_history(session: int, num_slots: int) -> list[int]:
    """Uniform grounding: finest single rank that fully tiles within budget, then expand ONE rank down
    recent-first (coarse blocks end at the OLD end; the recent end gets the extra detail)."""
    ranks = ranks_for(session)
    base = ranks[-1]
    for rk in ranks:
        base = rk
        if ntiles(session, rk) <= num_slots:
            break
    cover = [[base, i] for i in range(ntiles(session, base))]
    child = 0 if base == FANIN else (None if base == 0 else base // FANIN)
    if child is not None:
        while True:
            k = -1
            for i in range(len(cover) - 1, -1, -1):
                if cover[i][0] == base:
                    k = i; break
            if k < 0:
                break
            idx = cover[k][1]
            step = 1 if child == 0 else child
            kids = [[child, 4 * idx + j] for j in range(FANIN) if (4 * idx + j) * step < session]
            if len(cover) - 1 + len(kids) <= num_slots:
                cover[k:k + 1] = kids
            else:
                break
    return [c[0] for c in cover]


# ============================================================================================
# GRID MAPPING — turn a rank shape (coarse[old] -> fine[recent]) into aligned (rank, index) blocks
# tiling [0, span) with no gaps, overlaps, or overhang. The ONE materializer for both build (grounding)
# and read (express) paths is `_materialize_cover` below; the old leaky `index_cover` is retired.
# ============================================================================================
def _start(b: tuple[int, int]) -> int:
    """Start position of a block: raw (rank 0) sits at its index; a rank-R tile at index*R."""
    return b[1] if b[0] == 0 else b[1] * b[0]


def _fill_maximal(cover: list[tuple[int, int]], pos: int, upto: int) -> int:
    """Tile [pos, upto) with the COARSEST aligned block that fits at each step (coarse->fine), appending
    to `cover`. O(log4(upto)) blocks, never O(span). Every placed block is aligned and <= upto, so no
    leak; returns the new pos (== upto). Raw (single position) is the always-fits floor."""
    ranks_desc = sorted((r for r in ranks_for(upto) if r > 0), reverse=True)
    while pos < upto:
        for R in ranks_desc:
            if pos % R == 0 and pos + R <= upto:
                cover.append((R, pos // R)); pos += R
                break
        else:
            cover.append((0, pos)); pos += 1               # remainder finer than r4 -> raw
    return pos


def _budget_tiling(start: int, end: int, slots: int) -> list[tuple[int, int]]:
    """COVERAGE-SAFE fallback that GUARANTEES the three invariants for any window/budget: an exact,
    leak-free tiling of [start, end) in <= `slots` blocks, coarse[old] -> fine[recent]. Build a maximal
    coarse backbone, then refine RECENT-FIRST — repeatedly split the highest-start tile into its FANIN
    children (each fully inside its parent, so still leak-free) while the budget allows — so detail piles
    up at the newest (end) edge. Used only when a shape UNDERSHOOTS its span (a coverage defect in the
    shape functions) and the literal shape-walk would overflow the budget."""
    cover: list[tuple[int, int]] = []
    _fill_maximal(cover, start, end)                       # minimal coarse backbone (<= ~2*log4 blocks)
    while len(cover) + (FANIN - 1) <= slots:               # each split adds FANIN-1 blocks
        best = -1
        best_start = -1
        for k, (R, i) in enumerate(cover):
            if R > 0 and i * R > best_start:               # finest recent first == highest start
                best, best_start = k, i * R
        if best < 0:
            break                                          # nothing left to split (all raw)
        R, i = cover[best]
        cr = child_rank(R)
        kids = ([(0, i * R + j) for j in range(FANIN)] if cr == 0
                else [(cr, FANIN * i + j) for j in range(FANIN)])
        cover[best:best + 1] = kids                        # 1 tile -> FANIN children, all within [start,end)
    cover.sort(key=_start)
    return cover


def _materialize_cover(shape: list[int], start: int, end: int, slots: int) -> list[tuple[int, int]]:
    """Lay a rank shape (coarse[old] -> fine[recent]) onto the ABSOLUTE aligned grid as (rank, index)
    blocks tiling the window [start, end) with ZERO overhang on EITHER side — no block reaching before
    `start`, none past `end` — the LEAK-SAFE materializer that `index_cover` is NOT — within `slots`.
    (start=0, end=n is the whole-session read; a narrower window is the "find a detail" range read.)

    The shape is a MULTISET of block ranks whose semantic is coarse[old] -> fine[recent]; we lay it
    coarsest-first (sort descending). Walking from `pos = start`, `pos` never precedes `start`, so no
    block covers before the window; the guard `pos + R <= end` stops any block reaching past it. Blocks
    are ABSOLUTE-grid tiles, so a coarse rank is placed only where `pos % R == 0` (aligned to the real
    grid the build already tiled); at the window EDGES, where `start`/`end` don't land on a coarse
    boundary, ranks step down (child_rank) to the largest tile that fits fully inside — finer at the
    edges, coarse in the middle. Any remainder is completed with COARSEST-aligned blocks (not raw
    singletons) so a shape that UNDERSHOOTS its span cannot explode the count; if it still overflows the
    budget, fall back to `_budget_tiling`, an exact leak-free tiling of [start, end) within `slots`."""
    out = _lay_cover(shape, start, end)
    if len(out) > slots:                                   # shape undershot even at full budget -> safe fallback
        return _budget_tiling(start, end, slots)
    return out


def _lay_cover(shape: list[int], start: int, end: int) -> list[tuple[int, int]]:
    """The layout half of `_materialize_cover`: the shape laid on the aligned grid over [start, end), the
    remainder completed coarsely, with no check against a budget. Shared by the build's covers (through
    `_materialize_cover`, unchanged) and the read cover (`compose_cover`, which asks for a smaller shape on
    overflow)."""
    out: list[tuple[int, int]] = []
    pos = start
    for rk in sorted(shape, reverse=True):                 # coarse(old) -> fine(recent): keeps pos aligned
        if pos >= end:
            break
        R = rk
        while R > 0 and not (pos % R == 0 and pos + R <= end):
            R = child_rank(R)                              # step finer until it fits; raw always fits
        if R == 0:
            out.append((0, pos)); pos += 1                 # raw beat: one aligned position in [start,end)
        else:
            out.append((R, pos // R)); pos += R            # aligned tile fully inside [start, end)
    _fill_maximal(out, pos, end)                           # complete undershoot coarsely, not O(span) raw
    return out


def ground_slots(window: int = BUILD_WINDOW, reserve: int = MARGIN) -> int:
    """Bounded block budget for a grounding cover: how many block-units fit in the window after reserve."""
    return max(1, (window - reserve) // BLOCK_EST)


def grounding_cover(upto: int, mode: str = "beat", build_rank: int = FANIN,
                    window: int = BUILD_WINDOW, reserve: int = MARGIN) -> list[tuple[int, int]]:
    """The BACKGROUND (grounding) cover handed to a summary of the conversation up to position `upto`
    (exclusive): coarse[old] -> fine[recent] aligned (rank, index) blocks tiling [0, upto) with NO
    future-leak — every block with rank R>0 satisfies (i+1)*R <= upto; raw blocks are single positions
    < upto. Built from a DOF *shape* (reused verbatim from the calculator ports) materialized onto the
    aligned grid by the leak-safe `_materialize_cover`.

    Modes:
      beat  — grounding for a BEAT / express read: RAW floor (rank 0).
              shape = nonlinear_history(upto, slots, f=0.05, g=0.10).
      tile  — grounding for BUILDING a rank-`build_rank` tile: floor = child_rank(build_rank).
              shape = rank_target_history(upto, slots, build_rank, f=0.25, g=0.20).

    slots = ground_slots(window, reserve) = max(1, (window - reserve) // BLOCK_EST) — a bounded budget."""
    if upto <= 0:
        return []
    slots = ground_slots(window, reserve)
    if mode == "beat":
        shape = nonlinear_history(upto, slots, f=0.05, g=0.10)
    elif mode == "tile":
        shape = rank_target_history(upto, slots, build_rank, f=0.25, g=0.20)
    else:
        raise ValueError(f"grounding_cover: unknown mode {mode!r} (want 'beat' or 'tile')")
    return _materialize_cover(shape, 0, upto, slots)


# ============================================================================================
# PROOF — ground-verify: exhaustively check grounding_cover for LEAK / COVERAGE / BOUNDED. No model.
# ============================================================================================
def _min_tiling_len(start: int, end: int) -> int:
    """Block count of the MINIMAL leak-free tiling of [start, end) (the coarsest maximal-aligned backbone)
    — O(log4) blocks. No leak-free cover of the window can use fewer, so this is the hard floor a 'bounded'
    check must allow even when the token budget asks for fewer slots than the window can physically hold."""
    backbone: list[tuple[int, int]] = []
    _fill_maximal(backbone, start, end)
    return len(backbone)


def _check_cover(cover: list[tuple[int, int]], start: int, end: int, slots: int) -> list[tuple[str, tuple]]:
    """Return a list of (kind, block) failures for one cover of the window [start, end). Empty == all
    invariants hold. LEAK is windowed: a block may not reach before `start` nor past `end`. BOUNDED is
    'does not EXPLODE': count within max(slots, minimal-leak-free-tiling) — never the O(span) raw blow-up
    the old index_cover produced; when the budget is below the physical tiling floor, the minimal backbone
    is the correct, non-exploding answer."""
    fails: list[tuple[str, tuple]] = []
    # 1) LEAK: every block sits FULLY within [start, end) — no overhang on either side.
    for (R, i) in cover:
        if R > 0:
            if i * R < start or (i + 1) * R > end:
                fails.append(("LEAK", (R, i)))
        else:
            if i < start or i >= end:                       # raw beat must be a single position in [start,end)
                fails.append(("LEAK", (0, i)))
    # 2) COVERAGE: blocks tile [start, end) exactly — sorted by start, contiguous, no gap/overlap.
    def bstart(b): return b[1] if b[0] == 0 else b[1] * b[0]
    def width(b): return 1 if b[0] == 0 else b[0]
    ordered = sorted(cover, key=bstart)
    pos = start
    for b in ordered:
        s = bstart(b)
        if s != pos:
            fails.append(("GAP/OVERLAP", (b[0], b[1])))     # first non-contiguous block
            break
        pos = s + width(b)
    else:
        if pos != end:
            fails.append(("SHORT/OVER", (pos, end)))        # coverage endpoint != end
    # 3) BOUNDED: block count does not explode — within max(slots, minimal leak-free tiling).
    cap = max(slots, _min_tiling_len(start, end))
    if len(cover) > cap:
        fails.append(("BOUNDED", (len(cover), cap)))
    return fails


def _sweep_positions(N: int) -> list[int]:
    """Dense position sweep of [1, N]: every position for small N, a fine stride + all rank-boundary
    neighborhoods + the tail for large N (rank boundaries are where overhang bites)."""
    if N <= 2000:
        return list(range(1, N + 1))
    pts = set(range(1, N + 1, 7))                          # fine stride
    p = FANIN
    while p <= N:                                          # powers of four: the alignment edges
        for d in (-1, 0, 1):
            if 1 <= p + d <= N:
                pts.add(p + d)
        p *= FANIN
    for t in range(max(1, N - 5), N + 1):                 # the tail
        pts.add(t)
    return sorted(pts)


def _read_cover(start: int, end: int, X: int, mode: str) -> tuple[list[tuple[int, int]], int]:
    """The READ cover `compose`/`express` build over the window [start, end) at token budget X — rebuilt
    here (no DB, no Builder) so it can be verified with ZERO model calls; IDENTICAL logic to Builder.compose.
    Same leak-safe materializer as the build path. Returns (cover, slots)."""
    return compose_cover(end, X, mode, start, end), max(1, X // BLOCK_EST)


def _report_failures(failures: list[tuple[int, str, str, tuple]], what: str, max_show: int = 12) -> None:
    print(f"\n*** {what}: {len(failures)} FAILURE(S) — future-leak / coverage / bound break ***")
    print("Showing first failures as (span, mode, kind, block):")
    for (span, label, kind, block) in failures[:max_show]:
        print(f"   span={span:<6d} mode={label:<10s} {kind:<12s} block={block}")
    leaks = [f for f in failures if f[2] == "LEAK"]
    if leaks:
        s, label, _, blk = leaks[0]
        print(f"\n!!! OVERHANG/LEAK PRESENT — e.g. span={s} mode={label} block(R,i)={blk} "
              f"reaches past the span end. This is the forbidden bug.")


def ground_verify(N_real: int) -> bool:
    """Exhaustive proof, ZERO model calls. Two sections:

    BUILD — the grounding cover for a summary of [0, upto): for synthetic N in {50,500,1554,5000} (and the
      real N), sweep upto over [1,N] and, for both modes (beat; tile@{4,16,64,256}), assert LEAK / COVERAGE
      / BOUNDED against the grounding slot budget.
    READ  — the express/compose cover over the whole session [0, n): for each N, sweep token budget X in
      {2000..64000} for both read modes (nonlinear default, linear), asserting no block overhangs n, the
      cover tiles [0, n) exactly, and the block count does NOT explode (<= X//BLOCK_EST). This is the check
      that would have caught the old index_cover read-path explosion.

    Prints PASS/FAIL for each section and returns True iff everything passes."""
    g_slots = ground_slots()
    Ns = sorted({N_real, 50, 500, 1554, 5000})
    build_modes: list[tuple[str, int]] = [("beat", 0), ("tile", 4), ("tile", 16), ("tile", 64), ("tile", 256)]
    read_budgets = [2000, 4000, 8000, 16000, 32000, 64000]
    read_modes = ["nonlinear", "linear"]

    # ---------------- BUILD section (grounding cover) ----------------
    print("=" * 60)
    print("BUILD section — grounding cover for a summary of [0, upto)")
    print(f"grounding slot budget = {g_slots} (window {BUILD_WINDOW} - reserve {MARGIN}) / {BLOCK_EST})")
    print(f"Ns: {Ns}   modes: beat, tile@[4,16,64,256]\n")
    build_fail: list[tuple[int, str, str, tuple]] = []
    build_covers = 0
    for N in Ns:
        positions = _sweep_positions(N)
        before = len(build_fail)
        for upto in positions:
            for (mode, br) in build_modes:
                label = "beat" if mode == "beat" else f"tile@{br}"
                cover = grounding_cover(upto, mode=mode, build_rank=br) if mode == "tile" \
                    else grounding_cover(upto, mode="beat")
                build_covers += 1
                for (kind, block) in _check_cover(cover, 0, upto, g_slots):
                    if len(build_fail) < 5000:
                        build_fail.append((upto, label, kind, block))
        n = len(build_fail) - before
        print(f"  N={N:<5d}  positions={len(positions):<5d}  covers={len(positions)*len(build_modes):<6d}  "
              f"{'OK' if n == 0 else str(n) + ' FAILURE(S)'}")
    print(f"\nBUILD covers checked: {build_covers}   "
          f"{'ALL PASS' if not build_fail else str(len(build_fail)) + ' FAILURE(S)'}")
    if build_fail:
        _report_failures(build_fail, "BUILD")

    # ---------------- READ section (express / compose cover) ----------------
    print("\n" + "=" * 60)
    print("READ section — express/compose cover over the whole session [0, n)")
    print(f"budgets X: {read_budgets}   modes: {read_modes}\n")
    read_fail: list[tuple[int, str, str, tuple]] = []
    read_covers = 0
    for N in Ns:
        before = len(read_fail)
        biggest = 0
        for X in read_budgets:
            for mode in read_modes:
                cover, slots = _read_cover(0, N, X, mode)
                read_covers += 1
                biggest = max(biggest, len(cover))
                label = f"{mode}@{X}"
                for (kind, block) in _check_cover(cover, 0, N, slots):
                    if len(read_fail) < 5000:
                        read_fail.append((N, label, kind, block))
        n = len(read_fail) - before
        print(f"  n={N:<5d}  covers={len(read_budgets)*len(read_modes):<3d}  max_blocks={biggest:<4d}  "
              f"{'OK' if n == 0 else str(n) + ' FAILURE(S)'}")
    print(f"\nREAD covers checked: {read_covers}   "
          f"{'ALL PASS' if not read_fail else str(len(read_fail)) + ' FAILURE(S)'}")
    if read_fail:
        _report_failures(read_fail, "READ")

    # ---------------- RANGE section (windowed express/compose cover) ----------------
    print("\n" + "=" * 60)
    print("RANGE section — windowed express cover over [a, b) (the 'find a detail' read)")
    range_fail, range_covers, worst = _range_check(Ns, read_budgets, read_modes)
    print(f"\nRANGE covers checked: {range_covers}   max_blocks_seen={worst}   "
          f"{'ALL PASS' if not range_fail else str(len(range_fail)) + ' FAILURE(S)'}")
    if range_fail:
        _report_failures([(f"[{a},{b})", lbl, k, blk) for (a, b, lbl, k, blk) in range_fail], "RANGE")

    # ---------------- verdict ----------------
    print("\n" + "=" * 60)
    if not build_fail and not read_fail and not range_fail:
        print("ALL PASS — BUILD, READ and RANGE: zero overhang/leaks, exact coverage, bounded (no explosion).")
        return True
    print("FAILURES PRESENT — see sections above.")
    return False


def _range_check(Ns, read_budgets, read_modes, seed: int = 20260907):
    """RANGE proof, ZERO model calls: for each session length n in `Ns`, many RANDOM windows [a, b) at
    every budget X and both read modes, assert every block sits fully inside [a, b) (no overhang either
    side), the cover tiles [a, b) exactly, and it does not explode. Includes edge windows (touching 0, n,
    aligned and unaligned boundaries, tiny and full spans). Returns (failures, covers_checked, max_blocks)."""
    rng = random.Random(seed)
    failures: list[tuple[int, int, str, str, tuple]] = []
    covers = 0
    worst = 0
    for n in Ns:
        if n < 2:
            continue
        windows: set[tuple[int, int]] = set()
        for _ in range(60):                                 # random windows
            a = rng.randrange(0, n - 1)
            b = rng.randrange(a + 1, n + 1)
            windows.add((a, b))
        # deterministic edge windows: touch 0 / n, cross aligned boundaries, tiny & full spans
        for R in (r for r in ranks_for(n) if r > 0):
            for base in (R, 2 * R):
                if base < n:
                    windows.add((max(0, base - 1), min(n, base + 1)))   # straddle an aligned edge
                    windows.add((base, min(n, base + R)))               # aligned-start window
        windows.update({(0, n), (0, 1), (n - 1, n), (0, min(n, 2)), (max(0, n - 2), n)})
        for (a, b) in sorted(windows):
            for X in read_budgets:
                for mode in read_modes:
                    cover, slots = _read_cover(a, b, X, mode)
                    covers += 1
                    worst = max(worst, len(cover))
                    label = f"{mode}@{X}"
                    for (kind, block) in _check_cover(cover, a, b, slots):
                        if len(failures) < 5000:
                            failures.append((a, b, label, kind, block))
    return failures, covers, worst


def range_verify(N_real: int) -> bool:
    """Standalone RANGE proof — ZERO model calls. For the real session length and synthetic Ns, sweep many
    random + edge windows [a, b) at budgets X in {2000..64000}, both read modes, and assert each windowed
    cover: every block fully inside [a, b) (no overhang either side), exact tiling of [a, b), bounded (no
    explosion). Prints per-N PASS/FAIL and the exact (a, b, X, mode) of any leak/explosion."""
    Ns = sorted({N_real, 50, 500, 1554, 5000})
    read_budgets = [2000, 4000, 8000, 16000, 32000, 64000]
    read_modes = ["nonlinear", "linear"]
    print("=" * 60)
    print("RANGE-VERIFY — windowed express cover over [a, b) (the 'find a detail' read)")
    print(f"Ns: {Ns}   budgets X: {read_budgets}   modes: {read_modes}\n")
    all_fail: list[tuple[int, int, str, str, tuple]] = []
    total = 0
    biggest = 0
    for n in Ns:
        fails, covers, worst = _range_check([n], read_budgets, read_modes)
        total += covers
        biggest = max(biggest, worst)
        all_fail.extend(fails)
        print(f"  n={n:<5d}  windows*budgets*modes covers={covers:<5d}  max_blocks={worst:<4d}  "
              f"{'OK' if not fails else str(len(fails)) + ' FAILURE(S)'}")
    print(f"\nRANGE covers checked: {total}   max_blocks_seen={biggest}")
    if not all_fail:
        print("\nALL PASS — every window [a,b): zero overhang (either side), exact tiling, bounded.")
        return True
    _report_failures([(f"[{a},{b})", lbl, k, blk) for (a, b, lbl, k, blk) in all_fail], "RANGE")
    lk = [f for f in all_fail if f[3] == "LEAK"]
    if lk:
        a, b, lbl, _, blk = lk[0]
        print(f"\n!!! WINDOW LEAK — window [{a},{b}) mode={lbl} block(R,i)={blk} overhangs. Forbidden.")
    return False


class Builder:
    def __init__(self, db, session: str, narration_fp: str, rollup_fp: str):
        self.db, self.session, self.nfp, self.rfp = db, session, narration_fp, rollup_fp
        recipe = narrate.get_recipe(db, rollup_fp)
        if recipe.get("role") != "rollup":
            raise SystemExit(f"recipe {rollup_fp} is role={recipe.get('role')!r}, not 'rollup'")
        self.prompt = recipe["prompt"]
        self.cfg = dict(narrate.MODES[recipe["mode"]], model=recipe["model"], temp=recipe["temp"])
        self.embed_fp = rollup.ensure_embed_recipe(db)
        for name, model in (("narrative_summary", NarrativeSummary), ("node_embedding", NodeEmbedding)):
            if name not in store.table_names(db):
                store.write_table(db, name, model, [])
        beats = (db.open_table("session_cache").search()
                 .where(f"session = '{session}' AND fingerprint = '{narration_fp}'")
                 .limit(2_000_000).to_arrow().to_pylist())
        beats.sort(key=lambda r: r["seq"])
        self.beat_id = [r["id"] for r in beats]
        self.beat_text = [r["text"] for r in beats]
        self.beat_tok = [get_token_len(t) for t in self.beat_text]
        self.n = len(beats)
        self.tiles: dict[tuple[int, int], dict] = {}
        for r in (db.open_table("narrative_summary").search()
                  .where(f"session = '{session}' AND narration_fp = '{narration_fp}' AND rollup_fp = '{rollup_fp}'")
                  .limit(2_000_000).to_arrow().to_pylist()):
            self.tiles[(r["rank"], r["seq"])] = r
        self.built = 0

    # ---- grid geometry ----
    def _range(self, rank: int, index: int) -> tuple[int, int]:
        lo = index * rank
        hi = min((index + 1) * rank, self.n) - 1
        return lo, hi

    def _children(self, rank: int, index: int) -> list[tuple[int, int]]:
        """Aligned children of a tile: r4 -> its (<=4) raw beats; coarser -> its (<=4) tiles of rank/4."""
        crank = child_rank(rank)
        if crank == 0:
            return [(0, index * FANIN + j) for j in range(FANIN) if index * FANIN + j < self.n]
        return [(crank, FANIN * index + j) for j in range(FANIN) if (FANIN * index + j) * crank < self.n]

    def _seg_tok(self, rank: int, index: int) -> int:
        if rank == 0:
            return self.beat_tok[index]
        hit = self.tiles.get((rank, index))
        return get_token_len(hit["text"]) if hit else BLOCK_EST

    def _tid(self, rank: int, index: int) -> str:
        return f"narr:{self.session}/{self.nfp}/{self.rfp}/R{rank}/{index:07d}"

    # ---- read one tile (pure read; building is the forward pass's job) ----
    def _seg_text(self, rank: int, index: int) -> str:
        """Pure READ of one segment: a raw beat's text, or a built tile's text. Raises on a missing tile
        — a truthful "the block stack can't serve this resolution yet". Populating the pyramid (bottom-up,
        deps-first) is the forward pass's job, not an on-demand recursion here."""
        if rank == 0:
            return self.beat_text[index]
        hit = self.tiles.get((rank, index))
        if hit:
            return hit["text"]
        raise KeyError(f"R{rank}#{index} not built — the block stack can't serve this resolution yet.")

    def _persist_tile(self, rank: int, index: int, content: str, history: str,
                      child_ids: list[str]) -> str:
        """Distill ONE tile from already-composed content + history and persist it (narrative_summary row
        + node_embedding vector). The reusable model-call + WRITE tail: the forward pass composes the
        content/history (rank-target grounding) and calls this. Rank-gated thinking; the answer can't
        starve. Returns the tile text."""
        lo, hi = self._range(rank, index)
        hist_tok = get_token_len(history) if history else 0
        user = (f"THE STORY SO FAR:\n{history or '(this is the start of the session)'}\n\n"
                f"THIS STRETCH:\n{content}\n\nWrite the coarse summary of THIS STRETCH.")
        # ---- rank-gated thinking: thinking ON, reasoning capped by rank; the answer can't starve ----
        tb = THINK_BUDGET.get(rank, THINK_DEFAULT)
        cfg = dict(self.cfg, max=COMBINE_MAX_TOKENS, extra={"thinking_token_budget": tb})
        text = narrate._call(user, self.prompt, cfg) or "(no output)"
        tid = self._tid(rank, index)
        row = {"id": tid, "session": self.session, "narration_fp": self.nfp, "rollup_fp": self.rfp,
               "rank": rank, "seq": index, "lo": lo, "hi": hi, "text": text,
               "children": child_ids, "ts": _now()}
        store.append_rows(self.db, "narrative_summary", [row])
        store.append_rows(self.db, "node_embedding", [{
            "id": f"emb:{tid}/{self.embed_fp}", "node_id": tid, "embed_fp": self.embed_fp,
            "vector": embed.embed([text])[0], "ts": _now()}])
        self.tiles[(rank, index)] = row
        self.built += 1
        print(f"  built R{rank}#{index} beats {lo}-{hi} (think {tb}, content~{get_token_len(content)}tok, "
              f"hist~{hist_tok}tok)  [{self.built}]  {' '.join(text.split())[:56]}")
        return text

    # ---- express: compose the read cover, then read each tile (pure read) ----
    def compose(self, X: int, mode: str = "nonlinear",
                start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
        """The READ cover over the WINDOW [start, end) at token budget X — see `compose_cover`."""
        return compose_cover(self.n, X, mode, start, end)

    def express(self, X: int, mode: str = "nonlinear",
                start: int = 0, end: int | None = None) -> str:
        """Render the window [start, end) at token budget X — a PURE READ. Raises on a missing block (a
        truthful "the stack can't serve this resolution yet"); populating the pyramid is the forward
        pass's job. Range reads just select the absolute-grid blocks that tile the window."""
        cover = self.compose(X, mode, start, end)
        return "\n\n".join(self._seg_text(r, i) for r, i in cover)


def compose_cover(n: int, X: int, mode: str = "nonlinear",
                  start: int = 0, end: int | None = None, smaller_shapes: bool = True) -> list[tuple[int, int]]:
    """The READ cover over the WINDOW [start, end) of an n-beat session at token budget X (default
    [0, n) = whole session). Callable with JUST `n` — no Builder, no DB — so a lightweight read can
    compose without preloading the session. A narrower window is the "find a detail" read: same budget
    over fewer beats => finer blocks. The DOF shape is for the window span (end - start); the same
    leak-safe layout tiles [start, end) with absolute-grid blocks — no block before start, none
    past end, exact, bounded (never the old `index_cover` overhang/explosion).

    OVERFLOW HANDLING. A shape can plan more than the window holds — a ragged end, or `banded_cover`
    keeping one tile per rank on few slots — and then lay out to more blocks than the budget. Falling
    straight to `_budget_tiling` drops the shape and puts every spare block in raw beats at the end.
    Instead, the shape is requested again on one slot fewer, down to one, and the first that lays out
    within the budget becomes the cover; `_budget_tiling` is reserved for a window whose smallest tiling
    alone exceeds the budget. A recent read is laid from the newest end with its raw head kept
    (`compose_read_cover`). `smaller_shapes=False` disables retrying smaller shapes for comparison
    checks. Build grounding covers (`grounding_cover`) do not use this function."""
    return compose_read_cover(n, X, mode, start, end, smaller_shapes)[0]


def compose_read_cover(n: int, X: int, mode: str = "nonlinear", start: int = 0, end: int | None = None,
                       smaller_shapes: bool = True) -> tuple[list[tuple[int, int]], dict]:
    """`compose_cover`, with how the cover was reached: `{"slots", "shape_slots", "fallback"}` — the slots the
    budget buys, the slots the shape that was laid out was asked on (fewer than `slots` when the overflow fix
    asked again), and whether the budget tiling was the cover."""
    end = n if end is None else end
    if not (0 <= start < end <= n):
        raise ValueError(f"compose_cover: window [{start}, {end}) out of range for {n} beats")
    slots = max(1, X // BLOCK_EST)
    span = end - start
    if not smaller_shapes:                                 # the read as it was, kept only to name what changed
        shape = linear_history(span, slots) if mode == "linear" else nonlinear_history(span, slots)
        out = _lay_cover(shape, start, end)
        if len(out) <= slots:
            return out, {"slots": slots, "shape_slots": slots, "fallback": False, "head": 0}
        return _budget_tiling(start, end, slots), {"slots": slots, "shape_slots": None, "fallback": True, "head": 0}
    if mode == "linear":
        for s in range(slots, 0, -1):
            out = _lay_cover(linear_history(span, s), start, end)
            if len(out) <= slots:
                return _spread_refinement(out, start, end), {"slots": slots, "shape_slots": s, "fallback": False,
                                                             "head": 0}
        return _budget_tiling(start, end, slots), {"slots": slots, "shape_slots": None, "fallback": True, "head": 0}
    # Recent read: reserve a rank-0 raw head up to F_READ of the budget's slots (bounded by the window) at the
    # newest beats, then fill the remaining context behind it from the newest end back with as smooth a rank
    # transition as possible, so any overshoot coarsens at the oldest end rather than shrinking the raw head.
    head = recent_head(span, slots)
    first = None                                           # the largest shape that fits; a smooth one is preferred
    for s in range(slots, 0, -1):
        out = _lay_cover_newest_first(nonlinear_history(span, s), start, end, head)
        if len(out) <= slots:
            out = _smooth(out, slots)
            if first is None:
                first = (out, s)
            if not _jumps(out):
                return out, {"slots": slots, "shape_slots": s, "fallback": False, "head": head}
    if first is not None:
        return first[0], {"slots": slots, "shape_slots": first[1], "fallback": False, "head": head}
    rest = _budget_tiling(start, end - head, max(1, slots - head)) if end - head > start else []
    return rest + [(0, i) for i in range(end - head, end)], {"slots": slots, "shape_slots": None, "fallback": True,
                                                             "head": head}


def spread_order(m: int) -> list[int]:
    """0..m-1 in an order whose every prefix is spread as evenly as it can be over the range (the van der Corput
    sequence, base 2), starting from the oldest (0): the first k taken are k evenly spaced ones. The oldest first
    because the newest end is already the finer one wherever the window's ragged end forces finer blocks there."""
    out: list[int] = []
    seen: set[int] = set()
    k = 0
    while len(out) < m:
        x, f, v = k, 0.5, 0.0
        while x:
            v += f * (x & 1)
            x >>= 1
            f /= 2
        i = min(m - 1, int(v * m))
        if i not in seen:
            seen.add(i)
            out.append(i)
        k += 1
        if k > 4 * m + 64:                                  # whatever the sequence has not reached, in order
            out.extend(j for j in range(m) if j not in seen)
            break
    return out


def _spread_refinement(cover: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    """The uniform read's layout of its one rank of refinement, dividing space as evenly as possible.
    `linear_history` says how many base blocks are opened one rank down; laid coarsest first they all
    sit at the newest end. Here the same number of base places are opened, spread evenly over the window's full
    base places, with the same blocks at the window's ragged edges. The block count is unchanged. A cover that is
    not one base rank with whole groups of four children is returned as it is."""
    base = max((r for r, _ in cover), default=0)
    if base < FANIN:
        return cover
    child = child_rank(base)
    first, last = -(-start // base), end // base              # the full base places [first, last)
    if last <= first:
        return cover
    lo, hi = first * base, last * base
    inner = [b for b in cover if lo <= _start(b) < hi]
    whole: set[int] = {i for r, i in inner if r == base}
    groups: dict[int, int] = {}
    for r, i in inner:
        if r == base:
            continue
        if r != child:
            return cover
        groups[_start((r, i)) // base] = groups.get(_start((r, i)) // base, 0) + 1
    if any(n != FANIN for n in groups.values()) or len(whole) + len(groups) != last - first:
        return cover
    places = list(range(first, last))
    opened = {places[j] for j in spread_order(len(places))[:len(groups)]}
    mid: list[tuple[int, int]] = []
    for k in places:
        if k in opened:
            mid.extend((child, k * base + j) if child == 0 else (child, k * FANIN + j) for j in range(FANIN))
        else:
            mid.append((base, k))
    return [b for b in cover if _start(b) < lo] + mid + [b for b in cover if _start(b) >= hi]


def rank_step(rank: int) -> int:
    """A rank's step above a beat: beat 0, r4 1, r16 2, …"""
    k = 0
    while rank > 1:
        rank //= FANIN
        k += 1
    return k


def _smooth(cover: list[tuple[int, int]], slots: int) -> list[tuple[int, int]]:
    """Smooth the recent read's transitions one rank at a time where slots allow:
    where a block is more than one rank coarser than the newer block after it, it is
    opened into its four children (complete, inside its span), newest such block first, while the cover stays
    within the slots."""
    out = list(cover)
    while len(out) + FANIN - 1 <= slots:
        k = next((k for k in range(len(out) - 2, -1, -1)
                  if out[k][0] > 0 and rank_step(out[k][0]) - rank_step(out[k + 1][0]) > 1), None)
        if k is None:
            break
        r, i = out[k]
        child = child_rank(r)
        out[k:k + 1] = [(child, i * r + j) if child == 0 else (child, i * FANIN + j) for j in range(FANIN)]
    return out


def _jumps(cover: list[tuple[int, int]]) -> bool:
    """Whether a block is more than one rank coarser than the newer block after it."""
    return any(rank_step(a[0]) - rank_step(b[0]) > 1 for a, b in zip(cover, cover[1:]))


def recent_head(span: int, slots: int) -> int:
    """The beats a recent read keeps raw at its newest end: F_READ of the slots, bounded by the window."""
    return min(int(F_READ * slots), span)


def _lay_cover_newest_first(shape: list[int], start: int, end: int, head: int) -> list[tuple[int, int]]:
    """The recent read's layout: `head` raw beats (or the shape's own, if more) at the newest end of [start, end),
    then the shape's other blocks finest first, back from there, each the largest aligned block of at most its rank
    that ends where the cover has reached and starts inside the window; whatever is left at the oldest end is tiled
    coarsest-aligned, never finer than the block after it. Returned old -> new."""
    raw = min(max(head, shape.count(0)), end - start)
    back: list[tuple[int, int]] = [(0, i) for i in range(end - 1, end - 1 - raw, -1)]
    pos = end - raw
    for rk in sorted(r for r in shape if r > 0):
        if pos <= start:
            break
        R = rk
        while R > 0 and not (pos % R == 0 and pos - R >= start):
            R = child_rank(R)
        if R == 0:
            back.append((0, pos - 1)); pos -= 1
        else:
            back.append((R, pos // R - 1)); pos -= R
    # the oldest end: what the shape left is tiled coarsest-aligned; where that tiling would end finer than the
    # oldest block laid back (the grid forbids the coarser block there), that block joins the old end's tiling,
    # so the ranks never get finer going back. The raw head is never taken back.
    while True:
        out: list[tuple[int, int]] = []
        _fill_maximal(out, start, pos)
        if not out or len(back) <= raw or out[-1][0] >= back[-1][0]:
            return out + back[::-1]
        r, _ = back.pop()
        pos += r if r else 1


def _sql_in(ids: list[str]) -> str:
    """A SQL `IN (...)` value list for LanceDB `.where`. Block ids are `narr:.../digits` — no quotes to
    escape — but reject anything unexpected so a malformed id can never inject into the filter."""
    for x in ids:
        if "'" in x or '"' in x:
            raise ValueError(f"unexpected quote in block id {x!r}")
    return "(" + ",".join(f"'{x}'" for x in ids) + ")"


class Reader:
    """Interactive read client (`dofm.py express`): delegates to `express` against the Datalake Service
    named by `DT_STORE_SERVICE`, producing the same answer as the Memory Builder Service — the planner
    with overflow handling, the fill, and the shared token counter. Never opens tables directly; reads
    via `POST /run/blocks`. `db` is accepted for caller compatibility and is not read."""

    def __init__(self, db, run_id: str, base: str | None = None):
        import express
        import storesvc
        base = base or storesvc.base()
        if not base:
            raise RuntimeError("Reader: no Datalake Service named (DT_STORE_SERVICE); a read never opens a table")
        self.run_id, self.reads = run_id, express.Reads(base)
        try:
            info, _ = self.reads.run_blocks(run=run_id)
        except express.Refused as e:
            if e.code == "no_run":
                raise KeyError(f"no run {run_id!r} in digest_run") from e
            raise
        self.session, self.n = info["session"], info["n"]

    def answer(self, X: int, mode: str = "nonlinear", start: int = 0, end: int | None = None) -> dict:
        """The whole express answer (`express.express`)."""
        import express
        try:
            return express.express(self.reads, run=self.run_id, budget=X, mode=mode, start=start, end=end)
        except express.Refused as e:
            if e.code == "not_built":
                raise KeyError(f"{e.detail.get('missing')} not built — the block stack can't serve this resolution yet.") from e
            if e.code == "bad_window":
                raise ValueError(e.message) from e
            raise

    def express(self, X: int, mode: str = "nonlinear",
                start: int = 0, end: int | None = None) -> str:
        """The text of the window [start, end) at budget X."""
        return self.answer(X, mode, start, end)["text"]


# ============================================================================================
# THE UNIFIED FORWARD PASS — ONE walk over a session that narrates beats AND builds tiles together,
# async, bottom-up, dependency-first. The block graph (blocks + deps + order) is a PURE function of the
# exchange count N (no DB, no model) so it can be proven with a stubbed `call`. The build of one block
# (model call + persist) lives on `Digest`; the async scheduler (`_run_schedule`) is shared by the real
# run and the dry proof.
# ============================================================================================
def _block_hi(block: tuple[int, int], N: int) -> int:
    """A block's RIGHT EDGE (exclusive) on the beat axis — the key that makes (hi, rank) a valid
    dependency-first order: a beat i ends at i+1; a rank-R tile at index k ends at min((k+1)*R, N)."""
    R, i = block
    return i + 1 if R == 0 else min((i + 1) * R, N)


def pyramid_blocks(N: int, complete_only: bool = TILES_COMPLETE_ONLY) -> list[tuple[int, int]]:
    """Every block in the pyramid for N exchanges, in dependency-first (hi, rank) ascending order:
    the N beats (rank 0) + the aligned tiles r4/r16/r64/… (rank>0), **N//R per rank — only the spans
    that are FULL**. Sorting by (hi, rank) puts every content child and every strictly-older grounding
    tile no later than the block that needs it (ties broken by rank so a child precedes its parent).

    **`complete_only` is the choice between the two paces**, and it is per pass, not per build.

      * `True` — the realtime pace. Only full spans are built, so a new exchange never causes a tile
        to be thrown away and remade: the measured cost was 5 tiles deleted and rebuilt for
        ONE new beat. Nothing above the last full span exists, which is right when a message must
        cost as little as possible. This is what a live path wants.
      * `False` — the batch pace. The boundary tile of every rank is built over its partial span too,
        so the pyramid has a top that reaches the present. It IS thrown away and remade as the span
        fills — once per pass, which is once an hour, not once per message. This is what the hourly
        cycle wants, because it is what makes the top of the pyramid current.

    Nothing else changes between them: `existing_blocks` already excludes a tile whose stored `hi` is
    not what its position must cover at the current N, and `purge_tiles` deletes it before the rebuild
    so one id never holds two rows. That machinery was written for tiles from an earlier rule and is
    exactly what a grown partial tile needs.

    Leaving the boundary unbuilt costs a READER nothing either way: `_materialize_cover` only places a
    tile that fits wholly inside the window, so no cover names a half-full span; it takes the beats
    below it.

    Every position here is closed under its dependencies: for a full span (k+1)*R <= N, each of its
    four children (4k+j at rank R/4) ends at (4k+j+1)*R/4 <= (k+1)*R <= N, so it is full too."""
    blocks: list[tuple[int, int]] = [(0, i) for i in range(N)]
    for R in ranks_for(N):
        if R == 0:
            continue
        for k in range(N // R if complete_only else ntiles(N, R)):
            blocks.append((R, k))
    blocks.sort(key=lambda b: (_block_hi(b, N), b[0]))
    return blocks


def _content_children(block: tuple[int, int], N: int) -> list[tuple[int, int]]:
    """A tile's CONTENT children (what it summarizes): r4 -> its (<=4) raw-beat units 4k..4k+3;
    coarser -> its (<=4) sub-tiles of rank/4. Matches Builder._children. Beats have no children."""
    R, i = block
    if R == 0:
        return []
    cr = child_rank(R)
    if cr == 0:
        return [(0, R * i + j) for j in range(FANIN) if R * i + j < N]
    return [(cr, FANIN * i + j) for j in range(FANIN) if (FANIN * i + j) * cr < N]


def block_deps(block: tuple[int, int], N: int) -> list[tuple[int, int]]:
    """The blocks that MUST already exist before `block` can build (rank-0 grounding = raw exchanges,
    always present, is NOT a dep):
      beat i     -> the rank>=4 tiles in grounding_cover(i, 'beat').
      tile (R,k) -> its CONTENT children AND the rank>=4 tiles in grounding_cover(k*R, 'tile', R).
    Pure in N (the same covers the build materializes), so the scheduler + proof need no DB/model."""
    R, i = block
    if R == 0:
        cover = grounding_cover(i, mode="beat")
        deps = [(r, j) for (r, j) in cover if r > 0]
    else:
        cover = grounding_cover(i * R, mode="tile", build_rank=R)
        deps = _content_children(block, N) + [(r, j) for (r, j) in cover if r > 0]
    return list(dict.fromkeys(deps))                       # de-dup, keep order


def raw_deps(block: tuple[int, int]) -> list[int]:
    """The RAW EXCHANGES a block's build reads — the other half of its read set, beside `block_deps`.

    `_ground_text` materializes a cover's rank-0 blocks from the raw exchange text (never a beat
    summary: that raw floor is what keeps a beat independent of its neighbours), and a beat also reads
    its OWN exchange as the thing being narrated. Pure in the block, like `block_deps`, and from the same
    covers the build materializes — so the pass can fetch exactly these spans up front."""
    R, i = block
    if R == 0:
        cover = grounding_cover(i, mode="beat")
        return list(dict.fromkeys([i] + [j for (r, j) in cover if r == 0]))
    cover = grounding_cover(i * R, mode="tile", build_rank=R)
    return list(dict.fromkeys(j for (r, j) in cover if r == 0))


def _run_schedule(blocks, deps_of, existing, run_one, concurrency=16, on_launch=None):
    """The async scheduler — ONE walk, bottom-up, dependency-gated, concurrency-capped. Shared by the
    real forward pass and the dry proof.

      • `done` starts as `existing` (resume: already-built blocks are treated as complete and skipped).
      • A block is ELIGIBLE only when EVERY dep is in `done` (i.e. has COMPLETED, not merely launched) —
        this is the gate: a build launches strictly after its deps finish.
      • Up to `concurrency` builds run at once (ThreadPoolExecutor(max_workers=concurrency) + an
        in-flight count checked before each submit) — beats (few old-tile deps) go early and in parallel;
        tiles wait for their children + grounding tiles.
      • As builds COMPLETE, their block enters `done`, making dependents newly eligible; the loop relaunches.

    `on_launch(block, done)` (optional) is called on the main thread just before submit — the dry proof
    uses it to assert deps ⊆ done at the launch instant. Returns (done, peak_in_flight).

    Scheduling is indegree-driven (an unmet-dependency count + reverse edges), so eligibility is O(V+E)
    total, not an O(V²) rescan: `ready` is a heap keyed by each block's position in the (hi, rank) order,
    so launches still happen bottom-up/dependency-first while completions cheaply unblock dependents."""
    done = set(existing)
    order = {b: k for k, b in enumerate(blocks)}
    todo = [b for b in blocks if b not in existing]
    deps = {b: deps_of(b) for b in todo}
    dependents: dict = defaultdict(list)
    unmet: dict = {}
    for b in todo:
        u = 0
        for d in deps[b]:
            if d not in done:                              # a done dep (resume) never blocks
                u += 1
                dependents[d].append(b)
        unmet[b] = u
    ready = [order[b] for b in todo if unmet[b] == 0]      # dependency-free blocks, in (hi, rank) order
    heapq.heapify(ready)
    in_flight: dict = {}
    peak = 0
    live = 0
    lock = threading.Lock()

    def wrapped(b):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)                          # true simultaneous-execution count
        try:
            return run_one(b)
        finally:
            with lock:
                live -= 1

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        while ready or in_flight:
            while ready and len(in_flight) < concurrency:  # launch eligible, cap in-flight at concurrency
                b = blocks[heapq.heappop(ready)]
                if on_launch:
                    on_launch(b, done)                     # deps ⊆ done holds by construction; proof re-checks
                in_flight[ex.submit(wrapped, b)] = b
            if not in_flight:
                raise RuntimeError(f"scheduler deadlock: {len(ready)} ready / {len(unmet)} total, none "
                                   f"eligible (dependency graph is not satisfiable)")
            completed, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for fut in completed:
                b = in_flight.pop(fut)
                fut.result()                                # propagate any build exception
                done.add(b)                                 # COMPLETED -> unblocks dependents
                for dep_b in dependents.get(b, ()):        # decrement dependents' unmet counts
                    unmet[dep_b] -= 1
                    if unmet[dep_b] == 0:
                        heapq.heappush(ready, order[dep_b])
    return done, peak


# ============================================================================================
# WHOLE-BLOCK ASSEMBLY — pure helpers for ids, links, and Hot Buffer instances.
# No read, no call. `Digest.write_block` embeds, calls these, and writes the instance.
# ============================================================================================
def beat_id(session: str, seq: int) -> str:
    """A beat's id by task type and position: `narration:<session>/<seq, six digits>`."""
    return f"narration:{session}/{int(seq):06d}"


def block_node_id(block_id: str) -> str:
    """A block's node id: `object:<block id>`."""
    return f"object:{block_id}"


def _rank(block: hb.BeatRecord | hb.TileRecord) -> int:
    return 0 if isinstance(block, hb.BeatRecord) else block.rank


def _cos(a: list[float] | None, b: list[float] | None) -> float:
    """The cosine of two vectors; 0.0 when either is missing or has no length."""
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def immediate_edges(block: hb.BeatRecord | hb.TileRecord, *, before: str | None, children: list[str],
                    vectors: dict[str, list[float]], session: str, run_id: str) -> list[hb.EdgeRecord]:
    """`next` from the block before it at its rank (its block id, or None for the first) to this block, and,
    for a tile, `parent_of` from it to each child (block ids). `vectors` holds the block ids' vectors known."""
    rank = _rank(block)
    source =f"{session}|{run_id}/R{rank}"

    def edge(src_block: str, relation: str, dst_block: str) -> hb.EdgeRecord:
        s, d = block_node_id(src_block), block_node_id(dst_block)
        return hb.EdgeRecord(id=f"{s}|{relation}|{d}", src=s, dst=d, relation=relation, valence=1.0, hot=1.0,
                             central=_cos(vectors.get(src_block), vectors.get(dst_block)), ts=block.ts,
                             source_session=source)

    out: list[hb.EdgeRecord] = []
    if before is not None:
        out.append(edge(before, "next", block.id))
    if rank > 0:
        for child in dict.fromkeys(children):
            out.append(edge(block.id, "parent_of", child))
    return out


def _meta_and_title(block: hb.BeatRecord | hb.TileRecord) -> tuple[str, str]:
    """`meta` and `title` as `reader.build_objects` writes them, less `run` (the node carries `run_id`)."""
    if isinstance(block, hb.BeatRecord):
        meta = {"rank": 0, "seq": block.seq, "lo": block.seq, "hi": block.seq, "first_seq": block.first_seq,
                "last_seq": block.last_seq, "recipe": block.fingerprint}
        return json.dumps(meta), f"beat {block.seq}"
    meta = {"rank": block.rank, "seq": block.seq, "lo": block.lo, "hi": block.hi, "recipe": block.rollup_fp}
    return json.dumps(meta), f"r{block.rank} tile {block.seq} (beats {block.lo}–{block.hi})"


def block_instance(block: hb.BeatRecord | hb.TileRecord, *, run_id: str, status: str, reason: str | None,
                   vector: list[float] | None, embedder_setup: str | None, edges: list[hb.EdgeRecord],
                   provenance: hb.Provenance) -> hb.Instance:
    """The whole block as one instance, ready: its node, its vector (passing only), its row, its links,
    its status and reason. A passing block whose vector could not be made (`vector` None) is not
    complete, so it is written NOT ready: no read sees it until its vector is filled in."""
    if status == hb.PASSING:
        if reason is not None:
            raise ValueError(f"block_instance: the passing block {block.id!r} has a reason; only a missed one has")
        vectors = {EMBEDDING: hb.Embedding(list(vector), embedder_setup, hb.CURRENT)} if vector is not None else {}
    elif status == hb.MISSED:
        if not (reason or "").strip():
            raise ValueError(f"block_instance: the missed block {block.id!r} has no reason")
        if vector is not None:
            raise ValueError(f"block_instance: the missed block {block.id!r} carries a vector; a missed block has none")
        vectors = {}
    else:
        raise ValueError(f"block_instance: the status {status!r} is neither passing nor missed")
    meta, title = _meta_and_title(block)
    node = hb.NodeRecord(id=block_node_id(block.id), category="object", modality="text", text=block.text,
                         title=title, asset_ref="", project=block.session, ts_first=block.ts, ts_last=block.ts,
                         meta=meta, run_id=run_id, read_by=None, block_id=block.id, default_embedding=EMBEDDING,
                         x=0.0, y=0.0, x3=0.0, y3=0.0, z3=0.0)
    return hb.Instance(node=node, object_kind="beat" if isinstance(block, hb.BeatRecord) else "tile",
                       vectors=vectors, block=block, edges=list(edges), status=status, reason=reason,
                       ready=status == hb.MISSED or vector is not None, provenance=provenance)


# the four reasons a block is missed; the status is decided where the block is built
REASON_INTERRUPTED = "interrupted — nothing to narrate"
REASON_EMPTY = "empty model answer"

EMPTY_OUTPUT_TRIES = 3


def mem_resilience_on() -> bool:
    """Fresh feature flag (`DT_FLAG_MEM_RESILIENCE`): vectorise-last placement + empty-output retries."""
    import os
    return os.environ.get("DT_FLAG_MEM_RESILIENCE", "").strip().lower() in ("1", "true", "on", "yes")


def reason_failed(e: BaseException) -> str:
    """A failed call's reason: the exception's name and message, the first 800 characters of it, as the
    `parse_error` row beside it records them."""
    return "model call failed: " + f"{type(e).__name__}: {e}"[:800]


def reason_leak(signal: str) -> str:
    return f"leak survived its rebuilds: {signal}"


def reason_no_vector(e: BaseException) -> str:
    """Why a passing block was written not ready: its vector failed. Recorded in the failure log (a
    passing instance carries no reason)."""
    return "no vector: embedder error: " + f"{type(e).__name__}: {e}"[:800]


class Digest:
    """State + per-block build for the unified forward pass. Holds a VIEW of the raw exchanges (beat
    content AND the rank-0 GROUNDING floor — `narrate.Exchanges`, which knows the count from metadata
    and renders a span only when a build asks for it), the built beat summaries, and the built tiles.
    `call` is injected (the dry run stubs it); default is the real narrate/rollup `_call`. The scheduler
    drives build_beat / build_tile; grounding is always materialized by grounding_cover + this class's
    leak-safe rule: a rank-0 grounding block -> the RAW EXCHANGE text (never a beat summary), a rank>=4
    block -> the built TILE text. That raw floor keeps every beat independent of its neighbours."""

    def __init__(self, db, session: str, run_id: str | None = None, call=None):
        # The narrator narrates beats and the summarizer builds tiles: task types, whatever model fulfils
        # them now (`narrate.llm`, bound in llm-roles.toml). Each setup's provenance record is written
        # before anything else (`Llm.record`); a beat's `fingerprint` and a tile's `rollup_fp` are its key.
        # The summarizer's rank-4 setting is its own setup (`[summarizer.rank.4]`), so its own record.
        # `run_id` None -> mint a NEW run (a fresh chain, coexists with any prior); a value -> RESUME it.
        self.db, self.session = db, session
        self._init_buffers()                   # the cost counters and the write buffers (rule 4)
        _base_call = call or narrate._call

        def _counted(user: str, system: str, cfg: dict) -> str:
            """Every model call of this pass goes through here — beats, tiles, leak verdicts and
            retries — so `cost.model_calls` is the count, not an estimate from the block count."""
            self.cost.called()
            return _base_call(user, system, cfg)

        self.call = _counted
        for name, model in (("narrative_run", NarrativeRun),):
            if name not in store.table_names(db):
                store.write_table(db, name, model, [])
        recorded = {r["fingerprint"] for r in db.open_table("narrative_run").search().select(["fingerprint"])
                    .limit(100_000).to_arrow().to_pylist()}
        self.narrator = narrate.llm("narrator")
        self.nfp = self.narrator.record(db)
        self.nprompt = self.narrator.prompt
        self.ncfg = self.narrator.cfg()
        # the summarizer per rank: rank 4 has its own setting; every other rank the section's own
        self.summarizers: dict = {4: narrate.llm("summarizer", rank=4), "default": narrate.llm("summarizer")}
        self.rollups = {k: v.record(db) for k, v in self.summarizers.items()}
        self.rprompt: dict[str, str] = {self.rollups[k]: v.prompt for k, v in self.summarizers.items()}
        self.rcfg: dict[str, dict] = {self.rollups[k]: v.cfg() for k, v in self.summarizers.items()}
        # the embedder makes a finished block's vector: a task type like the other two, counted and
        # capped, its setup recorded in `narrative_run` beside theirs. Under DT_FLAG_MEM_RESILIENCE=1
        # Stage 1 places text without requiring an embedder binding; Stage 2 vectorizes before flush.
        self.resilient = mem_resilience_on()
        if self.resilient:
            self.embedder = None
            self.embed_setup = ""
            setup_fps = {self.nfp, *self.rollups.values()}
        else:
            self.embedder = narrate.llm(EMBEDDING)
            self.embed_setup = self.embedder.record(db)
            setup_fps = {self.nfp, self.embed_setup, *self.rollups.values()}
        for fp in setup_fps - recorded:
            self.cost.wrote("narrative_run", 1)            # a setup record written for the first time
        # the block tables are home tables the flush alone writes; the pass creates none of them
        for name, model in (("digest_run", DigestRun), ("parse_error", ParseError)):
            if name not in store.table_names(db):
                store.write_table(db, name, model, [])
        # raw exchanges: beat content + the rank-0 grounding floor (view decides tool-call visibility).
        # `Exchanges` settles the COUNT from metadata and renders a span only when it is asked for one,
        # so N costs no raw text and a pass that narrates nothing never touches the session's history.
        tools = self.narrator.view == "signal"
        self.exch = narrate.Exchanges(db, session, tools)
        self.N = len(self.exch)
        # run identity: mint a new run row, or resume an existing one.
        # PROVENANCE INVARIANT (`digest_run.narration_fp`):
        # `digest_run.narration_fp` is the initial run-creation stamp ONLY. DO NOT filter, group, or
        # split active runs by this field — long-lived resumed runs legitimately span multiple models
        # after a model switch. Always read per-item provenance (`session_cache.fingerprint` for beats,
        # `narrative_summary.{narration_fp,rollup_fp}` for tiles) joined to `narrative_run` for model
        # attribution, analytics, or Model Tournaments.
        self.run_id = run_id or ("run_" + uuid.uuid4().hex[:12])
        if run_id is None:
            store.append_rows(db, "digest_run", [{"run_id": self.run_id, "session": session,
                                                  "narration_fp": self.nfp, "created": _now()}])
            self.cost.wrote("digest_run", 1)
        # resume: beats are SHARED (keyed by position, never run-scoped); tiles are this run's.
        #
        # WHAT IS BUILT IS READ LIVE. One `hb.live_nodes` query, for the id of every position
        # below N and every place of the run's pyramid, answers which blocks exist, with their block row
        # (a tile's `hi`), their status and their text: the buffer's ready instances over home, so a block
        # written by an earlier pass is built the moment it is ready, before any flush. The text it brings
        # is held aside and taken into the pass only for the blocks a build touches (`load_text`).
        self.guard: Counter = Counter()                    # leak guard outcomes for this build: raised/cleared/confirmed/rebuilt/kept_bad
        self.beats: dict[int, str] = {}                    # TEXT CACHE (built here, or fetched on demand)
        self.tiles: dict[tuple[int, int], str] = {}        # TEXT CACHE (built here, or fetched on demand)
        self.beat_ids: dict[int, str] = {}                 # the id of the beat FILLING each position, once known
        self.tile_hi: dict[tuple[int, int], int] = {}     # which tiles EXIST + their stored coverage (STALE test)
        self._gaps: set[tuple[int, int]] | None = None    # stored blocks holding the GAP marker (computed once)
        # Which positions are BUILT: any beat there, whatever made it and whatever its status. Nothing
        # built is narrated again — a narrator switch never re-narrates a session. Filled below.
        self.beat_seq: set[int] = set()
        self.beat_span: dict[int, tuple[int, int]] = {}   # position -> the raw span (first_seq, last_seq) it was narrated from
        # how many times each position or tile has already failed, so a gap is retried but not for ever:
        # a beat's failures are counted by POSITION, whatever made them; a tile's by its id.
        self.beat_failures: Counter = Counter()
        self.gap_failures: Counter = Counter()
        if "parse_error" in store.table_names(db):
            for r in (db.open_table("parse_error").search()
                      .where(f"session = '{session}' AND kind IN ('beat_failed', 'tile_failed')")
                      .select(["tile_id", "kind", "rank", "seq", "hi", "text"]).limit(1_000_000)
                      .to_arrow().to_pylist()):
                if r["kind"] == "beat_failed":
                    self.beat_failures[r["seq"]] += 1
                else:
                    self.gap_failures[r["tile_id"]] += 1
        # A block written not ready (its text exists, its vector failed) is learned from the buffer itself
        # (`hb.pending_nodes`), not from the failure log: the `embed_failed` row stays as diagnostic detail.
        built = self.built()
        self._take_built(built, [] if self.resilient else self.pending())
        self._reconcile_drifted_bounds()

    def _reconcile_drifted_bounds(self) -> None:
        """Detect historical turn-boundary drift (e.g. role backfill shrinking exchange starts below
        already-narrated beat positions) and re-anchor `self.exch` without re-narrating old beats.

        Zero extra queries on normal aligned sessions."""
        drifted = False
        if self.beat_span:
            last_k = max(self.beat_span)
            if last_k < len(self.exch.bounds) and self.exch.bounds[last_k]["first_seq"] != self.beat_span[last_k][0]:
                drifted = True
            elif last_k == self.N - 1 and self.exch.bounds[last_k]["last_seq"] > self.beat_span[last_k][1]:
                probe = hb.live_nodes([block_node_id(beat_id(self.session, self.N))], include_placed=self.resilient)
                if probe:
                    drifted = True
        elif self.N == 0:
            probe = hb.live_nodes([block_node_id(beat_id(self.session, 0))], include_placed=self.resilient)
            if probe:
                drifted = True
        if not drifted:
            return
        all_beats = hb.live_blocks(session=self.session, beats=True, tiles=False, include_placed=self.resilient)
        all_spans = {
            b.block.seq: (b.block.first_seq, b.block.last_seq)
            for b in all_beats
            if isinstance(b.block, hb.BeatRecord)
        }
        if not all_spans:
            return
        old_n = self.N
        if not self.exch.reanchor(all_spans):
            return
        self.N = len(self.exch)
        max_pos = max(all_spans)
        narrated_to = max(ls for _, ls in all_spans.values())
        self.beat_seq.clear()
        self.beat_span.clear()
        self.beat_ids.clear()
        self.tile_hi.clear()
        self.status.clear()
        self.held.clear()
        self._gaps = None
        built = self.built()
        self._take_built(built, [] if self.resilient else self.pending())
        print(
            f"digest_forward: turn-boundary drift on {self.session} "
            f"(raw starts={old_n}, existing beats={max_pos + 1}); "
            f"anchored 0..{max_pos} and appended {self.N - (max_pos + 1)} exchange(s) past seq {narrated_to}",
            flush=True,
        )

    def _recipe_for(self, rank: int) -> str:
        """The rollup recipe fingerprint that builds rank `rank` — the per-rank size split."""
        return self.rollups.get(rank, self.rollups["default"])

    # ---- what is built, read live ----
    def _built_ids(self) -> tuple[dict[str, tuple[int, int]], list[str]]:
        """The node id of every position below N and every place of the run's pyramid (at either pace),
        mapped to its (rank, index)."""
        where: dict[str, tuple[int, int]] = {}
        for i in range(self.N):
            where[block_node_id(beat_id(self.session, i))] = (0, i)
        for R in ranks_for(self.N):
            if R > 0:
                for k in range(ntiles(self.N, R)):
                    where[block_node_id(self._tile_id(R, k))] = (R, k)
        return where, list(where)

    def built(self) -> dict[tuple[int, int], hb.LiveNode]:
        """What is already built for this session and run, by (rank, index), through `hb.live_nodes`."""
        where, ids = self._built_ids()
        out: dict[tuple[int, int], hb.LiveNode] = {}
        for c in range(0, len(ids), BUILT_CHUNK):
            chunk = ids[c:c + BUILT_CHUNK]
            got = hb.live_nodes(chunk, include_placed=self.resilient)
            self.cost.asked_live(len(chunk), len(got))
            for n in got:
                out[where[n.node.id]] = n
        return out

    def pending(self) -> list[hb.Pending]:
        """The blocks of this session and run the buffer holds not ready (written, their vector missing):
        one `hb.pending_nodes` question for the same ids `built` asks, in chunks."""
        _, ids = self._built_ids()
        out: list[hb.Pending] = []
        for c in range(0, len(ids), BUILT_CHUNK):
            out.extend(hb.pending_nodes(ids[c:c + BUILT_CHUNK]))
        return out

    # Standing procedure: this decides what counts as built. Do not change it, or any Hot Buffer or
    # completeness behaviour, without discussion and approval first. See the procedure at the top.
    def _take_built(self, live: dict[tuple[int, int], hb.LiveNode], pending: list[hb.Pending]) -> None:
        """The pass's view of what is built: positions and tiles (with `hi`), each block's status, and its
        id and text held aside until a build touches it. A block the buffer holds not ready (its vector
        failed) is built too — its text exists — unless the live reads answer for it."""
        for (R, k), n in live.items():
            if R == 0:
                self.beat_seq.add(k)
                self.beat_ids[k] = n.node.block_id or beat_id(self.session, k)
                if isinstance(n.block, hb.BeatRecord):
                    self.beat_span[k] = (n.block.first_seq, n.block.last_seq)
            elif isinstance(n.block, hb.TileRecord):
                self.tile_hi[(R, k)] = n.block.hi
            else:
                continue                                   # a tile node without its row: not built
            self.status[(R, k)] = n.status
            text = n.block.text if n.block is not None else n.node.text
            self.held[(R, k)] = (n.node.block_id or "", text, n.status)
        for p in pending:
            b = p.block
            if isinstance(b, hb.BeatRecord):
                R, k = 0, b.seq
            elif isinstance(b, hb.TileRecord):
                R, k = b.rank, b.seq
            else:
                continue
            if (R, k) in live or (R, k) in self.held:
                continue
            if R == 0 and b.id == beat_id(self.session, k) and k < self.N:
                self.beat_seq.add(k)
                self.beat_ids[k] = b.id
                self.beat_span[k] = (b.first_seq, b.last_seq)
            elif R > 0 and b.id == self._tile_id(R, k):
                self.tile_hi[(R, k)] = b.hi
            else:
                continue
            self.status[(R, k)] = hb.PASSING
            self.held[(R, k)] = (b.id, b.text, hb.PASSING)

    # ---- block TEXT: taken from what is built, for the blocks a build touches ----
    def _fetch_beats(self, seqs: list[int]) -> dict[int, dict]:
        """The beats at these positions, from what is built (read live). With `_fetch_text` for tiles,
        THE only place this class takes stored block text into the pass, so `cost.read_rows` is the
        whole content a pass uses."""
        if not seqs:
            return {}
        got = {i: {"id": self.held[(0, i)][0], "text": self.held[(0, i)][1], "status": self.held[(0, i)][2]}
               for i in seqs if (0, i) in self.held}
        self.cost.read("session_cache", len(got))
        return got

    def _fetch_text(self, table: str, ids: list[str]) -> dict[str, str]:
        """Tiles by id -> text, from what is built (read live). `table` names the kind of block."""
        if not ids:
            return {}
        by_id = {self._tile_id(R, k): v[1] for (R, k), v in self.held.items() if R > 0}
        out = {i: by_id[i] for i in ids if i in by_id}
        self.cost.read(table, len(out))
        return out

    def load_text(self, blocks) -> None:
        """Fetch these STORED blocks' text into memory, one query per table. Anything already in memory
        (built this pass, or loaded earlier) and anything not in the store is skipped."""
        want_b = sorted({i for (r, i) in blocks if r == 0 and i not in self.beats and i in self.beat_seq})
        want_t = {self._tile_id(R, k): (R, k) for (R, k) in blocks
                  if R > 0 and (R, k) not in self.tiles and (R, k) in self.tile_hi}
        for i, b in self._fetch_beats(want_b).items():
            self.beats[i] = b["text"]
            self.beat_ids[i] = b["id"]
            self.status[(0, i)] = b.get("status") or self.status.get((0, i), hb.PASSING)
        for tid, text in self._fetch_text("narrative_summary", sorted(want_t)).items():
            self.tiles[want_t[tid]] = text

    def beat_text(self, i: int) -> str:
        """Beat `i`'s text. In memory if this pass built it or preloaded it; otherwise fetched now."""
        if i not in self.beats:
            self.load_text([(0, i)])
        return self.beats[i]

    def tile_text(self, R: int, k: int) -> str:
        """Tile (R,k)'s text. In memory if this pass built it or preloaded it; otherwise fetched now."""
        if (R, k) not in self.tiles:
            self.load_text([(R, k)])
        return self.tiles[(R, k)]

    def input_text(self, R: int, k: int) -> str:
        """A block's text as a tile's input takes it (its content, or a tile in its background): a missed
        block is given as the gap text, whatever its row holds. Decided by the status, never by the text."""
        text = self.beat_text(k) if R == 0 else self.tile_text(R, k)
        return GAP if self.status.get((R, k)) == hb.MISSED else text

    def preload_for(self, todo) -> None:
        """The text the pass will genuinely read, batched into one query per table before the walk.

        `block_deps` IS the STORED read set: a tile reads its content children and the rank>=4 tiles of
        its grounding cover, a beat reads the rank>=4 tiles of its cover. Everything a build reads that
        this pass also builds is in memory by then — the scheduler runs a block only after its deps
        COMPLETE — so what must come from the store is exactly the RESUMED blocks those covers name.

        `raw_deps` is the other half: the rank-0 floor of those same covers, which is the RAW exchange
        text, never a stored beat. Those spans are fetched here too, in one query — so the raw rows a
        pass reads are the ones its own new beats are narrated from and grounded on, not the session.

        A pass that builds nothing names nothing and reads nothing, of either kind. `beat_text` /
        `tile_text` / `self.exch[i]` still fetch on a miss, so this is a batching step, not the
        correctness rule."""
        todo = set(todo)
        need: set[tuple[int, int]] = set()
        raw: set[int] = set()
        for b in todo:
            need.update(block_deps(b, self.N))
            raw.update(raw_deps(b))
        self.load_text(need - todo)
        self.exch.load(raw)                    # the RAW spans those builds ground from — one query

    # ---- resume / clean ----
    def _gap_blocks(self) -> set[tuple[int, int]]:
        """Which stored blocks hold the GAP marker rather than a summary — the one thing the resume rule
        needs from a block's content, answered without reading the session.

        GAP is written in exactly two places (`build_beat`, `build_tile`) and each writes a
        `beat_failed` / `tile_failed` row against the same id in the same breath, so only a block NAMED
        in `parse_error` can be holding one. A block already at GAP_RETRY_CAP is left alone whatever its
        text, so it is not fetched either. What is left is the still-retryable failures — normally none,
        and never more than the error table names — fetched by id."""
        if self._gaps is None:
            gaps: set[tuple[int, int]] = set()
            # a position: its resolved beat is the marker, and fewer than the cap failures are recorded
            # there, whatever made them
            seqs = sorted(i for i, n in self.beat_failures.items()
                          if 0 < n < GAP_RETRY_CAP and i in self.beat_seq)
            for i, b in self._fetch_beats(seqs).items():
                if b["text"] == GAP:
                    gaps.add((0, i))
            retryable = {tid for tid, n in self.gap_failures.items() if 0 < n < GAP_RETRY_CAP}
            tile_of = {self._tile_id(R, k): (R, k) for (R, k) in self.tile_hi}
            for tid, text in self._fetch_text("narrative_summary", sorted(retryable & set(tile_of))).items():
                if text == GAP:
                    gaps.add(tile_of[tid])
            self._gaps = gaps
        return self._gaps

    def existing_blocks(self) -> set[tuple[int, int]]:
        """The resume set — blocks that are DONE and can be skipped. Beats are always done (append-only).
        A tile is done ONLY if it still covers its full current range: its stored `hi` is what its position
        must cover at this N.

        Under `TILES_COMPLETE_ONLY` a tile written by this code covers a full span, so its `hi` is
        (k+1)*R-1 whatever N becomes and it is never excluded here — a grown session rebuilds nothing.
        The check still earns its place for tiles written by the EARLIER rule, over a half-full span:
        their `hi` is not what the position must cover, they are excluded here, and `purge_tiles` deletes
        them once (their id is the id the complete tile at that position will have, so leaving them would
        put two rows under one id).

        Costs METADATA ONLY: which blocks exist (`beat_seq`, `tile_hi`), what each tile stores as its
        `hi`, and how many recorded failures each id carries. The one content question — is this block
        the GAP marker — is answered by `_gap_blocks`, which fetches only the ids `parse_error` names
        as still-retryable failures, so a pass that builds nothing reads no text at all."""
        gaps = self._gap_blocks()
        done: set[tuple[int, int]] = {
            (0, i) for i in self.beat_seq
            if (0, i) not in gaps or self.beat_failures[i] >= GAP_RETRY_CAP
        }
        for (R, k) in self.tile_hi:
            correct_hi = min((k + 1) * R, self.N) - 1      # what this position must cover at the CURRENT N
            if self.tile_hi.get((R, k)) != correct_hi:     # stale boundary -> rebuild
                continue
            if (R, k) in gaps and self.gap_failures[self._tile_id(R, k)] < GAP_RETRY_CAP:
                continue                                   # a gap is not a summary: retry it, up to the cap
            done.add((R, k))
        return done

    def purge_tiles(self, blocks: set) -> None:
        """Remove these tiles: one `hb.delete_nodes` of their nodes, a ready, deleted instance each,
        and drop them from memory. Every read stops seeing them at once; the flush removes them at home.
        Used for a stale tile the pass does not rebuild. (A stale tile it does rebuild is not removed: the
        rebuild is a new instance under the same node id, which every read takes as the newest.)"""
        tiles = sorted(b for b in blocks if b[0] > 0)
        if not tiles:
            return
        with self.wlock:
            hb.delete_nodes([block_node_id(self._tile_id(R, k)) for (R, k) in tiles],
                            hb.Provenance("summarizer", None, WRITER))
        self.cost.deleted_tiles(len(tiles))
        self.cost.wrote(f"{hb.HOT_BUFFER} (removal)", len(tiles))
        for b in tiles:
            self.forget(b)

    def grown_beats(self) -> list[dict]:
        """The beats whose exchange grew after they were narrated: each as
        `narrate.grown` gives it — position, the last raw row it was narrated to and the one its exchange runs
        to now, and whether it grew only before the cutoff timestamp (`old`).

        Its span now (`self.exch.bounds`, which the pass reads anyway) is compared with the span each beat
        recorded, and the rows between are rendered as the narrator would see them: a response, thinking or a
        tool call is growth; a bookkeeping line (cost, mode, the last prompt), a tool result or anything else the
        narrator never sees is not. One read of those rows only — nothing scans the store."""
        spans = {i: self.beat_span[i] for i in self.beat_seq if i < self.N and i in self.beat_span}
        return narrate.grown(self.db, self.session, spans, self.exch.bounds[:self.N], self.exch.tools)

    def redo(self, i: int, blocks: list, existing: set) -> list[tuple[int, int]]:
        """Beat `i` and the tiles over it, taken out of what this pass counts as done, so the pass builds
        them again: each is written as a new version under the same id through the Hot Buffer.
        Nothing is deleted — the old version is read until the new
        one is written, and the flush overwrites the home copy. Returns the blocks redone."""
        over = [b for b in blocks if b[0] > 0 and b[1] == i // b[0]]
        redone = [(0, i)] + [b for b in over if b in existing]
        for b in redone:
            existing.discard(b)
        self.beats.pop(i, None)
        self.held.pop((0, i), None)
        self.status.pop((0, i), None)
        for b in redone[1:]:
            self.forget(b)
        return redone

    def forget(self, block: tuple[int, int]) -> None:
        """Drop a tile from the pass's view of what is built: it will be rebuilt, or it is removed."""
        self.tiles.pop(block, None)
        self.tile_hi.pop(block, None)
        self.held.pop(block, None)
        self.status.pop(block, None)

    def clean(self) -> None:
        """Remove THIS RUN's tiles via `purge_tiles`. Beats are NEVER touched — they're shared
        across runs (keyed by position), so a rebuild reuses them. NOT called unless clean=True was
        explicitly asked."""
        self.purge_tiles(set(self.tile_hi) | set(self.tiles))
        self._gaps = None

    # ---- a block, whole: one instance per block, written ready at once ----
    def _init_buffers(self) -> None:
        """The pass's counters and what it holds in memory of the blocks it has written: each block's
        status and vector, for the links and inputs of the blocks above and after it. Nothing waits here to
        be written — a block is written the moment it is done. Split out so a test can drive a bare
        `Digest`, with no store and no model."""
        self.cost = Cost()
        self.made: Counter = Counter()                     # beats and tiles written, blocks embedded
        self.plan: dict = {}                               # what this run counted to make when it started
        self.wlock = threading.Lock()
        self.status: dict[tuple[int, int], str] = {}      # (rank, index) -> passing | missed, as written or read
        self.vectors: dict[str, list[float]] = {}         # block id -> its vector, once known
        self.building: set[str] = set()                   # block ids this pass will write and has not yet
        self.no_vector: set[str] = set()                  # block ids the live reads gave no vector for
        self.held: dict = {}                              # built blocks not yet taken into the pass

    def _known_vectors(self, block_ids: list[str]) -> dict[str, list[float]]:
        """The vectors of these blocks that are known: in memory when this pass wrote them; otherwise read
        through `hb.live_vectors`, once, for the blocks built before this pass. A block this pass is still
        building has none yet, and a missed block has none."""
        with self.wlock:
            known = {b: self.vectors[b] for b in block_ids if b in self.vectors}
            ask = [b for b in dict.fromkeys(block_ids)
                   if b not in self.vectors and b not in self.building and b not in self.no_vector]
        if ask:
            for v in hb.live_vectors([block_node_id(b) for b in ask]):
                e = v.vectors.get(EMBEDDING)
                if e is not None:
                    b = v.node_id[len("object:"):]
                    known[b] = e.vector
                    with self.wlock:
                        self.vectors[b] = e.vector
            with self.wlock:
                self.no_vector.update(b for b in ask if b not in known)
        return known

    def write_block(self, block: hb.BeatRecord | hb.TileRecord, status: str, reason: str | None) -> hb.Written:
        """Build a block's links and instance and write it with one `hb.write_instances`.

        Under `DT_FLAG_MEM_RESILIENCE=1`, passing blocks are placed directly (`vectors={}`, `ready=False`,
        placeholder `central=0.0`) without calling the embedder; Stage 2 vectorizes them before flush.
        Missed blocks continue writing `ready=True`."""
        rank = _rank(block)
        vector, embed_error = None, None
        if status == hb.PASSING and not self.resilient:
            self.cost.called()
            try:
                [vector] = self.embedder.embed([block.text])
            except Exception as e:                        # the cap (a BaseException) still stops the pass
                embed_error = e                           # the text is good; the block is written not ready
        if rank == 0:
            before = (self.beat_ids.get(block.seq - 1) or beat_id(self.session, block.seq - 1)) if block.seq > 0 else None
            children: list[str] = []
            task_type, setup = "narrator", block.fingerprint
        else:
            before = self._tile_id(rank, block.seq - 1) if block.seq > 0 else None
            children = list(block.children)
            task_type, setup = "summarizer", block.rollup_fp
        vectors = {} if self.resilient else self._known_vectors(([before] if before else []) + children)
        if vector is not None:
            vectors[block.id] = vector
        edges = immediate_edges(block, before=before, children=children, vectors=vectors,
                                session=self.session, run_id=self.run_id)
        inst = block_instance(block, run_id=self.run_id, status=status, reason=reason, vector=vector,
                              embedder_setup=self.embed_setup if vector is not None else None, edges=edges,
                              provenance=hb.Provenance(task_type, setup, WRITER))
        with self.wlock:                                   # one append per block; serialized in-process
            written = hb.write_instances([inst])
            self.made["beats" if rank == 0 else "tiles"] += 1
            if vector is not None:
                self.made["embedded"] += 1
            self.status[(rank, block.seq)] = status
            if vector is not None:
                self.vectors[block.id] = vector
            else:
                self.no_vector.add(block.id)
            self.building.discard(block.id)
        self.cost.wrote(hb.HOT_BUFFER, 1)
        if embed_error is not None:
            lo, hi = (block.first_seq, block.last_seq) if rank == 0 else (block.lo, block.hi)
            self._record_error(
                kind=EMBED_FAILED, stage="build", session=self.session, run_id=self.run_id,
                narration_fp=self.nfp, rollup_fp="" if rank == 0 else block.rollup_fp, model=self.embedder.model,
                rank=rank, seq=block.seq, lo=lo, hi=hi, tile_id=block.id, children=children, attempt=0,
                thinking_budget=0, max_tokens=0, signal=reason_no_vector(embed_error), verdict="",
                text=block.text, outcome="not_ready")
            print(f"  {block.id}: no vector ({type(embed_error).__name__}) — written not ready, run continues",
                  flush=True)
        return written

    def _record_error(self, **row) -> None:
        """One `parse_error` row, as today, counted in the pass's cost line."""
        record_parse_error(self.db, **row)
        self.cost.wrote("parse_error", 1)

    # ---- ids ----

    def _tile_id(self, rank: int, index: int) -> str:
        # OPAQUE, but DETERMINISTIC from (run_id, rank, seq) — so a reader can reconstruct it from the run
        # id + a cover position without storing a map, and children (below) reference exact rows by it.
        return "tile:" + hashlib.sha256(f"{self.run_id}/R{rank}/{index}".encode()).hexdigest()[:24]

    def _child_id(self, child: tuple[int, int]) -> str:
        """A tile's child, named exactly: a rank-0 child is the id of the beat FILLING that position when
        the tile is built — the one this pass wrote, or the stored one the position reads resolved."""
        R, j = child
        if R > 0:
            return self._tile_id(R, j)
        if j not in self.beat_ids:
            self.load_text([(0, j)])
        return self.beat_ids[j]

    # ---- grounding: materialize the cover's TEXT by the KEY RULE ----
    def _ground_text(self, cover: list[tuple[int, int]], cuts: list | None = None) -> str:
        """rank-0 block j -> RAW EXCHANGE j text (NOT a beat summary); rank>=4 block (r,j) -> built tile.

        A raw block is capped at HISTORY_BLOCK_CAP on the way in: as background, a long exchange has
        already spent its detail, and five of them stacked is what puts a request past the model. The
        block is untouched where it is the thing being summarised — only its use as history is trimmed.
        """
        parts = []
        for (r, j) in cover:
            if r != 0:
                parts.append(self.input_text(r, j))    # in memory if built/preloaded; fetched on a miss;
                continue                               # a missed tile is given as the gap text
            text, cut = narrate._squash(self.exch[j]["text"], HISTORY_BLOCK_CAP)
            if cut is not None:
                cut["block"] = j
                if cuts is not None:
                    cuts.append(cut)
            parts.append(text)
        return "\n\n".join(parts)

    # ---- build ONE beat (rank 0): narrate raw exchange i with a raw-floored grounding ----
    def build_beat(self, i: int) -> str:
        ex = self.exch[i]
        content = ex["text"]
        for cut in ex.get("squashed") or ():          # a raw message too big to send: kept, and recorded
            self._record_error(
                kind="oversize_input", stage="build", session=self.session, run_id=self.run_id,
                narration_fp=self.nfp, rollup_fp="", model=self.ncfg.get("model", ""), rank=0, seq=i,
                lo=ex["first_seq"], hi=ex["last_seq"], tile_id=beat_id(self.session, i), children=[],
                attempt=0, thinking_budget=0, max_tokens=self.ncfg.get("max", 0),
                signal=f"raw message at seq {cut.get('seq')} was {cut['before_tok']:,} tokens, over the "
                       f"{narrate.MAX_INPUT_TOK:,} limit; squashed to {cut['after_tok']:,}",
                verdict="", text="", outcome="squashed")
        status, reason = hb.PASSING, None                  # decided here, never read back from the text
        if narrate._bare_interrupt(content):               # nothing to narrate — handled in code, no model call
            text, status, reason = INTERRUPTED, hb.MISSED, REASON_INTERRUPTED
        else:
            hcuts: list = []
            hist = self._ground_text(grounding_cover(i, mode="beat"), hcuts)
            for cut in hcuts:                          # a block too big to use as background: trimmed, recorded
                self._record_error(
                    kind="oversize_history", stage="build", session=self.session, run_id=self.run_id,
                    narration_fp=self.nfp, rollup_fp="", model=self.ncfg.get("model", ""), rank=0, seq=i,
                    lo=ex["first_seq"], hi=ex["last_seq"], tile_id=beat_id(self.session, i), children=[],
                    attempt=0, thinking_budget=0, max_tokens=self.ncfg.get("max", 0),
                    signal=f"history block {cut['block']} was {cut['before_tok']:,} tokens, over the "
                           f"{HISTORY_BLOCK_CAP:,} background cap; trimmed to {cut['after_tok']:,}",
                    verdict="", text="", outcome="squashed")
            user = (f"THE STORY SO FAR:\n{hist or '(this is the start of the session)'}\n\n"
                    f"THIS EXCHANGE:\n{content}\n\nNarrate THIS EXCHANGE in the past tense.")
            try:
                if self.resilient:
                    text = ""
                    for attempt in range(EMPTY_OUTPUT_TRIES):
                        raw_text = self.call(user, self.nprompt, self.ncfg)
                        if (raw_text or "").strip():
                            text = raw_text
                            break
                        self._record_error(
                            kind="empty_output", stage="build", session=self.session, run_id=self.run_id,
                            narration_fp=self.nfp, rollup_fp="", model=self.ncfg.get("model", ""), rank=0, seq=i,
                            lo=ex["first_seq"], hi=ex["last_seq"], tile_id=beat_id(self.session, i), children=[],
                            attempt=attempt, thinking_budget=0, max_tokens=self.ncfg.get("max", 0),
                            signal="empty model reply", verdict="", text=raw_text or "",
                            outcome="retry" if attempt + 1 < EMPTY_OUTPUT_TRIES else "missed")
                    if not (text or "").strip():
                        text, status, reason = NO_OUTPUT, hb.MISSED, REASON_EMPTY
                else:
                    text = self.call(user, self.nprompt, self.ncfg)
                    if not text:
                        text, status, reason = NO_OUTPUT, hb.MISSED, REASON_EMPTY
            except Exception as e:                     # 7a: ONE beat's failure must not end the run
                # The run saves what it built and then dies at the same beat on every retry, so
                # everything after it is unreachable for ever. Catch it here: the beat gets a marker so
                # the pyramid above it still builds, the failure is recorded in `parse_error` with the
                # exception verbatim, and the pass carries on. The beat id is deterministic, so a later
                # pass can rebuild exactly these from the recorded rows.
                text, status, reason = GAP, hb.MISSED, reason_failed(e)
                self._record_error(
                    kind="beat_failed", stage="build", session=self.session, run_id=self.run_id,
                    narration_fp=self.nfp, rollup_fp="", model=self.ncfg.get("model", ""), rank=0, seq=i,
                    lo=ex["first_seq"], hi=ex["last_seq"], tile_id=beat_id(self.session, i), children=[],
                    attempt=0, thinking_budget=0, max_tokens=self.ncfg.get("max", 0),
                    signal=f"{type(e).__name__}: {e}"[:800], verdict="", text="", outcome="skipped")
                print(f"  beat {i}: FAILED ({type(e).__name__}) — recorded, run continues", flush=True)
        beat = hb.BeatRecord(id=beat_id(self.session, i), session=self.session, fingerprint=self.nfp, seq=i,
                             text=text, ts=ex.get("ts") or "", first_seq=ex["first_seq"],
                             last_seq=ex["last_seq"], run_id=self.run_id)
        self.beats[i] = text                               # in memory first: a dependent reads it here
        self.beat_ids[i] = beat.id                         # the beat now filling this position
        self.beat_seq.add(i)                               # and the metadata view stays true to what is built
        self.write_block(beat, status, reason)             # the block, whole, in one write, at once
        return text

    # ---- build ONE tile (rank R): summarize its children with a rank-target grounding ----
    def build_tile(self, R: int, k: int) -> str:
        kids = _content_children((R, k), self.N)
        child_txt = [self.input_text(cr, j) for (cr, j) in kids]   # a missed child: the gap text
        content = "\n\n".join(child_txt)
        hist = self._ground_text(grounding_cover(k * R, mode="tile", build_rank=R))
        tb = THINK_BUDGET.get(R, THINK_DEFAULT)
        instr = SIZE_INSTR.get(R, SIZE_DEFAULT)             # rank-gated length target (the recipe carries form)
        rfp = self._recipe_for(R)                           # per-rank recipe (terse for r4, paragraph above)
        user = (f"BACKGROUND:\n{hist or '(this is the start of the session)'}\n\n"
                f"SUMMARIZE THIS:\n{content}\n\nWrite the summary now, {instr}.")
        cfg = dict(self.rcfg[rfp], max=tb + ANSWER_HEADROOM, extra={"thinking_token_budget": tb})
        status, reason = hb.PASSING, None                  # decided here, never read back from the text
        try:
            if self.resilient:
                text = ""
                lo0, hi0 = k * R, min((k + 1) * R, self.N) - 1
                kid_ids = [self._child_id(c) for c in kids]
                for attempt in range(EMPTY_OUTPUT_TRIES):
                    attempt_cfg = (cfg if attempt == 0 else dict(
                        self.rcfg[rfp],
                        max=tb + ANSWER_HEADROOM * (attempt + 1),
                        extra={"thinking_token_budget": tb},
                    ))
                    raw_text = self.call(user, self.rprompt[rfp], attempt_cfg)
                    if (raw_text or "").strip():
                        text = raw_text
                        break
                    self._record_error(
                        kind="empty_output", stage="build", session=self.session, run_id=self.run_id,
                        narration_fp=self.nfp, rollup_fp=rfp, model=self.rcfg[rfp].get("model", ""), rank=R, seq=k,
                        lo=lo0, hi=hi0, tile_id=self._tile_id(R, k), children=kid_ids,
                        attempt=attempt, thinking_budget=tb, max_tokens=attempt_cfg["max"],
                        signal="empty model reply", verdict="", text=raw_text or "",
                        outcome="retry" if attempt + 1 < EMPTY_OUTPUT_TRIES else "missed")
                if not (text or "").strip():
                    text, status, reason = NO_OUTPUT, hb.MISSED, REASON_EMPTY
            else:
                text = self.call(user, self.rprompt[rfp], cfg)
                if not text:
                    text, status, reason = NO_OUTPUT, hb.MISSED, REASON_EMPTY
        except Exception as e:                             # every model call of this tile is inside this try
            text, status, reason = GAP, hb.MISSED, reason_failed(e)
            self._record_error(
                kind="tile_failed", stage="build", session=self.session, run_id=self.run_id,
                narration_fp=self.nfp, rollup_fp=rfp, model=self.rcfg[rfp].get("model", ""), rank=R, seq=k,
                lo=k * R, hi=min((k + 1) * R, self.N) - 1, tile_id=self._tile_id(R, k),
                children=[self._child_id(c) for c in kids], attempt=0, thinking_budget=tb,
                max_tokens=cfg["max"], signal=f"{type(e).__name__}: {e}"[:800], verdict="",
                text="", outcome="skipped")
            print(f"  tile R{R}#{k}: FAILED ({type(e).__name__}) — recorded as a gap, run continues", flush=True)
        # cheap deterministic check -> model verifies -> rebuild only a CONFIRMED leak (up to 2 tries, more room)
        why = tile_leak(text, R)
        if why:
            self.guard["raised"] += 1
            if not verify_leak(text, self.rcfg[rfp], self.call):
                self.guard["cleared"] += 1                   # the cheap check was wrong; keep the tile — and log the miss
                self._record_error(stage="build", session=self.session, run_id=self.run_id,
                                   narration_fp=self.nfp, rollup_fp=rfp, model=self.rcfg[rfp]["model"],
                                   rank=R, seq=k, lo=k * R, hi=min((k + 1) * R, self.N) - 1, tile_id=self._tile_id(R, k),
                                   children=[self._child_id(c) for c in kids], attempt=0, thinking_budget=tb,
                                   max_tokens=cfg["max"], signal=why, verdict=getattr(verify_leak, "last_verdict", ""),
                                   text=text, outcome="cleared")
            else:
                self.guard["confirmed"] += 1
                lo0, hi0 = k * R, min((k + 1) * R, self.N) - 1
                kid_ids = [self._child_id(c) for c in kids]
                failed = [(0, tb, cfg["max"], why, getattr(verify_leak, "last_verdict", ""), text)]
                fixed = False
                for attempt, mult in ((1, 2), (2, 4)):
                    cfg2 = dict(self.rcfg[rfp], max=mult * tb + ANSWER_HEADROOM,
                                extra={"thinking_token_budget": mult * tb})
                    text2 = self.call(user, self.rprompt[rfp], cfg2) or NO_OUTPUT
                    why2 = tile_leak(text2, R)
                    if why2 is None or not verify_leak(text2, self.rcfg[rfp], self.call):
                        text, fixed = text2, True
                        status, reason = ((hb.MISSED, REASON_EMPTY) if text2 == NO_OUTPUT
                                          else (hb.PASSING, None))
                        break
                    failed.append((attempt, mult * tb, cfg2["max"], why2, getattr(verify_leak, "last_verdict", ""), text2))
                outcome = "rebuilt" if fixed else "kept_bad"
                for (att, tb_used, mx, sig, verdict, bad_text) in failed:
                    self._record_error(stage="build", session=self.session, run_id=self.run_id,
                                       narration_fp=self.nfp, rollup_fp=rfp, model=self.rcfg[rfp]["model"],
                                       rank=R, seq=k, lo=lo0, hi=hi0, tile_id=self._tile_id(R, k), children=kid_ids,
                                       attempt=att, thinking_budget=tb_used, max_tokens=mx, signal=sig,
                                       verdict=verdict, text=bad_text, outcome=outcome)
                if fixed:
                    self.guard["rebuilt"] += 1
                else:
                    self.guard["kept_bad"] += 1
                    status, reason = hb.MISSED, reason_leak(why)   # today's text kept, as today
                    print(f"  R{R}#{k}: confirmed leak survived 2 rebuilds ({why}); kept — see `dofm.py lint`")
        lo, hi = k * R, min((k + 1) * R, self.N) - 1
        tid = self._tile_id(R, k)
        tile = hb.TileRecord(id=tid, session=self.session, narration_fp="", rollup_fp=rfp, rank=R, seq=k,
                             lo=lo, hi=hi, text=text, children=[self._child_id(c) for c in kids], ts=_now(),
                             run_id=self.run_id)
        self.tiles[(R, k)] = text                          # in memory first: the parent reads it here
        self.tile_hi[(R, k)] = hi                          # and the metadata view stays true to what is built
        self.write_block(tile, status, reason)             # the block, whole, in one write, at once
        return text

    def build_block(self, block: tuple[int, int]) -> None:
        R, idx = block
        if R == 0:
            self.build_beat(idx)
        else:
            self.build_tile(R, idx)


#: The run in progress: what it planned and made, for the report of a run stopped as a loop.
CURRENT: list = [None]


def loop_report() -> str:
    """What a run stopped as a loop made, and the calls that made nothing (per task type: its calls past what it
    made: a beat per narrator call, a tile per summarizer call, a vector per embedder call)."""
    dg = CURRENT[0]
    made = dg.made if dg is not None else Counter()
    plan = dg.plan if dg is not None else {}
    calls = narrate.CALLS
    nothing = {"narrator": max(0, calls.get("narrator", 0) - made["beats"]),
               "summarizer": max(0, calls.get("summarizer", 0) - made["tiles"]),
               "embedder": max(0, calls.get("embedder", 0) - made["embedded"])}
    return (f"it planned {plan.get('beats', '?')} beat(s), {plan.get('tiles', '?')} tile(s), "
            f"{plan.get('embeds', '?')} vector(s); it made {made['beats']} beat(s), {made['tiles']} tile(s), "
            f"{made['embedded']} vector(s); calls that made nothing: "
            + ", ".join(f"{t} {n}" for t, n in nothing.items()))


def digest_forward(session: str, run_id: str | None = None,
                   clean: bool = False, concurrency: int = 16, call=None, db=None,
                   limit: int | None = None,
                   complete_only: bool = TILES_COMPLETE_ONLY) -> "Digest":
    """THE unified forward pass. ONE async, bottom-up, dependency-first walk over the session that
    NARRATES beats (the `narrator` task type, only at positions no beat fills) and BUILDS this RUN's
    tiles (the `summarizer`) together. `run_id` None mints a NEW run (coexists with any
    prior); a value RESUMES that run. Blocks walked in (hi, rank) order; each launches only after its deps
    COMPLETE, up to `concurrency`=16 in flight. `call` is injected so the dry run can stub the model."""
    db = db or store.connect()
    dg = Digest(db, session, run_id=run_id, call=call)
    if clean:
        dg.clean()
    if limit:
        dg.N = min(dg.N, limit)          # slice: treat the session as `limit` exchanges — caps CONTENT too,
        #                                  so build_tile clips a boundary tile's children to the limit
    blocks = pyramid_blocks(dg.N, complete_only)
    existing = dg.existing_blocks()
    # An exchange may have grown since its beat was narrated (hourly runs often narrate a conversation
    # mid-exchange). When that happens, the beat and any tiles over it are narrated again as new versions
    # under the same ids. Every beat is checked (not only the last) so loose-ends findings are repaired on
    # the next pass. A beat that grew only before the cutoff timestamp is left as-is unless
    # DT_RENARRATE_OLD is set.
    held = []
    for g in dg.grown_beats():
        if g["old"] and not narrate.renarrate_old():
            held.append(g["beat"])
            continue
        redone = dg.redo(g["beat"], blocks, existing)
        print(f"digest_forward: beat {g['beat']} grew (raw rows to {g['now']}, narrated to {g['was']}): narrating "
              f"it again with the {len(redone) - 1} tile(s) over it, as new versions under the same ids", flush=True)
    if held:
        print(f"digest_forward: {len(held)} beat(s) grew before the cause was stopped ({narrate.A_LIVE}) and are left "
              f"as they are unless DT_RENARRATE_OLD=yes: {held[:12]}{' ...' if len(held) > 12 else ''}",
              flush=True)
    # A tile written under TILES_COMPLETE_ONLY covers a full span and never goes stale, so an extend
    # deletes nothing and rebuilds nothing. What can still turn up is a tile the EARLIER rule wrote
    # over a half-full span: its id is the id the complete tile at that position will have, so it is
    # deleted once, here, and the position is rebuilt only if that span is now full.
    stale = set(dg.tile_hi) - {b for b in existing if b[0] > 0}
    # **A pass that can see no exchanges deletes nothing.** With N == 0 every tile's stored `hi`
    # mismatches what its position "must cover", so every tile of the run looks stale and the purge
    # below would delete the lot. That is never right: a session with no beats is a session that has not
    # arrived, a mistyped id, or a read that came back empty — not a run whose tiles are wrong.
    if dg.N == 0 and stale:
        raise SystemExit(
            f"digest_forward: {session} has no exchanges, but run {dg.run_id} holds "
            f"{len(stale)} tile(s). Refusing to treat them as stale — check the session id. "
            f"Nothing was deleted.")
    if stale:
        # A stale tile this pass rebuilds is written again as a new instance under the same node id;
        # one it does not rebuild is removed (`hb.delete_nodes`). Neither is deleted from a home table.
        rebuilt = stale & set(blocks)
        print(f"digest_forward: {len(stale)} stale tile(s) — no longer covering their place at N={dg.N}: "
              f"rebuilding {sorted(rebuilt)}, removing {sorted(stale - rebuilt)}")
        for b in rebuilt:
            dg.forget(b)
        dg.purge_tiles(stale - rebuilt)
    todo = [b for b in blocks if b not in existing]
    # Per-run call limit derived from planned work (exchanges to narrate, tiles to build including partial
    # boundary tiles under `--top`, and blocks to embed), allowing up to 4 attempts per planned call.
    # Every call counts equally regardless of task type; exceeding the limit stops the run as a loop.
    beats = sum(1 for R, _ in todo if R == 0)
    tiles = len(todo) - beats
    boundary = sum(1 for R, k in todo if R and (k + 1) * R > dg.N)
    if dg.resilient:
        dg.plan = {"beats": beats, "tiles": tiles, "boundary": boundary, "embeds": 0,
                   "calls": beats + tiles}
        why = (f"4 × ({beats} exchange(s) to narrate + {tiles} tile(s) to build, {boundary} at the unfilled end)")
    else:
        dg.plan = {"beats": beats, "tiles": tiles, "boundary": boundary, "embeds": len(todo),
                   "calls": beats + tiles + len(todo)}
        why = (f"4 × ({beats} exchange(s) to narrate + {tiles} tile(s) to build, {boundary} at the unfilled end, "
               f"+ {len(todo)} block(s) to embed)")
    narrate.clear_job_limit()
    narrate.set_job_limit(4 * dg.plan["calls"], why)
    CURRENT[0] = dg
    print(f"digest_forward: the limit for this run — {why} = {4 * dg.plan['calls']:,} calls", flush=True)
    # the blocks this pass writes: none of them has a vector to read before it is written
    dg.building = {beat_id(dg.session, k) if R == 0 else dg._tile_id(R, k) for (R, k) in todo}
    # Only NOW is any block's text read, and only the text the builds below will actually use: the
    # resumed blocks their content covers and groundings name. A pass with nothing to build reads none.
    dg.preload_for(todo)
    # every block is written whole the moment it is done (`write_block`): nothing is held to flush
    try:
        done, peak = _run_schedule(blocks, lambda b: block_deps(b, dg.N), existing, dg.build_block, concurrency)
    finally:
        narrate.end_job_limit()
    b = dg.exch.bounds_cost
    print(f"digest_forward: cost — {dg.cost.line()}; "
          f"raw rows narrated from {dg.exch.rows_read} in {dg.exch.queries} "
          f"quer{'y' if dg.exch.queries == 1 else 'ies'} "
          f"(boundaries: {b.get('seq_rows', 0)} seqs + {b.get('start_rows', 0)} user turns)")
    print(f"digest_forward: made — {dg.made['beats']} beat(s), {dg.made['tiles']} tile(s), "
          f"{dg.made['embedded']} vector(s); planned {dg.plan.get('beats', 0)} beat(s), {dg.plan.get('tiles', 0)} "
          f"tile(s), {dg.plan.get('embeds', 0)} vector(s)")
    print(f"digest_forward: run {dg.run_id} — {dg.N} exchanges -> {len(blocks)} blocks "
          f"({len(existing & set(blocks))} resumed, {len(done) - len(existing)} built), "
          f"peak concurrency {peak}")
    embed_desc = (f"{dg.embedder.model} at {dg.embedder.endpoint} ({dg.embed_setup})"
                  if dg.embedder is not None else "deferred (Stage 2)")
    print(f"digest_forward: the task types — narrator {dg.narrator.model} at {dg.narrator.endpoint} "
          f"({dg.nfp}); summarizer {dg.summarizers['default'].model} at {dg.summarizers['default'].endpoint} "
          f"({dg.rollups['default']}, rank 4 {dg.rollups[4]}); embedder {embed_desc}")
    if dg.guard:
        g = dg.guard
        print(f"digest_forward: leak guard — raised {g['raised']}, cleared by model {g['cleared']}, "
              f"confirmed {g['confirmed']}, rebuilt {g['rebuilt']}, kept bad {g['kept_bad']}")
    return dg


# ============================================================================================
# DRY PROOF — run the full forward pass with a STUB `call` (no endpoint, no DB writes) over the real
# session's exchange count and synthetic Ns; assert the 5 orchestration invariants. ZERO real model calls.
# ============================================================================================
def _digest_dry_one(N: int, concurrency: int = 16) -> dict:
    """One dry pass over N synthetic exchanges with a stub build. Returns per-check results."""
    blocks = pyramid_blocks(N)
    deps_of = lambda b: block_deps(b, N)                    # noqa: E731 (local alias)
    block_set = set(blocks)

    pyramid: dict[tuple[int, int], str] = {}               # the in-memory model of the built pyramid
    build_count: Counter = Counter()
    launch_violations: list[tuple] = []
    pyramid_lock = threading.Lock()

    def on_launch(b, done):
        missing = [d for d in deps_of(b) if d not in done]
        if missing:
            launch_violations.append((b, missing))

    def stub_build(b):
        time.sleep(0.001)                                  # tiny: lets builds overlap so peak-in-flight is real
        with pyramid_lock:
            pyramid[b] = f"<stub {b}>"
            build_count[b] += 1

    done, peak = _run_schedule(blocks, deps_of, set(), stub_build, concurrency, on_launch=on_launch)

    # (1) DEP-ORDER — every launch had all deps already done.
    dep_ok = not launch_violations
    # (2) GROUNDING LEAK-FREE — every grounding cover used is leak-free / bounded.
    g_slots = ground_slots()
    ground_fails: list[tuple] = []
    for (R, idx) in blocks:
        upto = idx if R == 0 else idx * R
        cover = grounding_cover(upto, mode="beat") if R == 0 \
            else grounding_cover(upto, mode="tile", build_rank=R)
        for (kind, blk) in _check_cover(cover, 0, upto, g_slots):
            ground_fails.append(((R, idx), upto, kind, blk))
    ground_ok = not ground_fails
    # (3) COMPLETE + ONCE — every block built exactly once; none missed, none duplicated.
    dupes = [b for b, c in build_count.items() if c != 1]
    missed = block_set - set(pyramid)
    extra = set(pyramid) - block_set
    complete_ok = not dupes and not missed and not extra and len(pyramid) == len(blocks)
    # (4) RESUME — a second pass over the SAME built state builds nothing.
    resume_launched = 0

    def resume_build(b):
        nonlocal resume_launched
        resume_launched += 1
    _run_schedule(blocks, deps_of, set(pyramid), resume_build, concurrency)
    resume_ok = resume_launched == 0
    # (5) CONCURRENCY — never more than `concurrency` in flight.
    conc_ok = peak <= concurrency

    return {"N": N, "blocks": len(blocks), "peak": peak,
            "dep": (dep_ok, launch_violations), "ground": (ground_ok, ground_fails),
            "complete": (complete_ok, (dupes, missed, extra)),
            "resume": (resume_ok, resume_launched), "conc": (conc_ok, peak, concurrency)}


def digest_dry(session: str, nfp: str, rfp: str, extra_N: int | None = None,
               db=None, concurrency: int = 16) -> bool:
    """Dry-run proof of the forward-pass ORCHESTRATION — ZERO real model calls, ZERO production DB writes.
    Runs the full scheduler with a stub `call` over the REAL session's exchange count (read-only) plus
    synthetic Ns, and asserts + prints the 5 invariants. Returns True iff all pass for every N."""
    real_N = None
    try:
        db = db or store.connect()
        rows = (db.open_table("session_cache").search()
                .where(f"session = '{session}' AND fingerprint = '{nfp}'")
                .limit(2_000_000).to_arrow().to_pylist())
        real_N = len(rows)
    except Exception as e:                                  # fully offline fallback — proof needs only N
        print(f"(could not read real exchange count: {e}; synthetic Ns only)")
    Ns = sorted({n for n in (real_N, 50, 500, 1554, 5000, extra_N) if n})

    print("=" * 68)
    print("DIGEST DRY-RUN — unified forward pass, STUBBED model (zero real calls, zero DB writes)")
    print(f"session={session[:44]}…  nfp={nfp}  rfp={rfp}")
    print(f"real exchange count N={real_N}   Ns proven: {Ns}   concurrency cap={concurrency}")
    print("=" * 68)

    results = [_digest_dry_one(N, concurrency) for N in Ns]

    agg = {"DEP-ORDER": True, "GROUNDING LEAK-FREE": True,
           "COMPLETE + ONCE": True, "RESUME (2nd pass builds nothing)": True,
           "CONCURRENCY (<= cap)": True}
    for r in results:
        print(f"\nN={r['N']:<6d} blocks={r['blocks']:<7d} peak-in-flight={r['peak']}")
        dep_ok, viol = r["dep"]
        print(f"  1. DEP-ORDER          : {'PASS' if dep_ok else 'FAIL'}"
              + ("" if dep_ok else f"  first violation: block {viol[0][0]} missing {viol[0][1]}"))
        g_ok, gf = r["ground"]
        print(f"  2. GROUNDING LEAK-FREE: {'PASS' if g_ok else 'FAIL'}"
              + ("" if g_ok else f"  {len(gf)} fail(s), e.g. block {gf[0][0]} upto={gf[0][1]} "
                                 f"{gf[0][2]} {gf[0][3]}"))
        c_ok, (dupes, missed, extra) = r["complete"]
        print(f"  3. COMPLETE + ONCE    : {'PASS' if c_ok else 'FAIL'}"
              + ("" if c_ok else f"  dupes={list(dupes)[:3]} missed={list(missed)[:3]} extra={list(extra)[:3]}"))
        res_ok, relaunched = r["resume"]
        print(f"  4. RESUME             : {'PASS' if res_ok else 'FAIL'}"
              + ("" if res_ok else f"  2nd pass launched {relaunched} builds (expected 0)"))
        cc_ok, peak, cap = r["conc"]
        print(f"  5. CONCURRENCY        : {'PASS' if cc_ok else 'FAIL'}  peak {peak} <= cap {cap}")
        agg["DEP-ORDER"] &= dep_ok
        agg["GROUNDING LEAK-FREE"] &= g_ok
        agg["COMPLETE + ONCE"] &= c_ok
        agg["RESUME (2nd pass builds nothing)"] &= res_ok
        agg["CONCURRENCY (<= cap)"] &= cc_ok

    print("\n" + "=" * 68)
    all_ok = all(agg.values())
    for name, ok in agg.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("=" * 68)
    print("ALL CHECKS PASS — orchestration verified with zero real model calls / zero DB writes."
          if all_ok else "FAILURES PRESENT — see per-N sections above.")
    return all_ok


def _fmt_cover(cover: list[tuple[int, int]]) -> str:
    """Human summary of a cover: rank-count breakdown, coarse->fine."""
    counts: dict[int, int] = {}
    for r, _ in cover:
        counts[r] = counts.get(r, 0) + 1
    return " · ".join(f"{counts[r]}× {'raw' if r == 0 else 'r' + str(r)}"
                      for r in sorted(counts, reverse=True))


# ============================================================================================
# TILE LEAK CHECK — a tile whose text is the model's drafting, not a summary. Mechanism (seen on
# ~1.3% of tiles, r4 worst): the reasoning overruns `thinking_token_budget` and spills into the answer
# channel, so the stored text is the TAIL of the reasoning plus one or more drafts ("Need ensure 2-3
# sentences. That's 3. Good. ... Final."). Cheap deterministic signals, no model; the same check runs
# at build time (retry with more thinking room) and as `dofm.py lint` over the store.
# ============================================================================================
_LEAK_MID = re.compile(r"^\s*[a-z,;:.)\]\-–—]")                     # starts mid-sentence: the front was cut
_LEAK_PLAN = re.compile(r"^\s*(Need|Needs|Maybe|Could|Ensure|Check|Count|Draft|Final\b|Let'?s|"
                        r"This is \d+ sentences|Good\.|Now write|Word count|Words:)", re.M)   # planning voice
_LEAK_CAP = {4: 1500}; _LEAK_CAP_DEFAULT = 3000                       # 2-3x the recipe's asked length


def tile_leak(text: str, rank: int) -> str | None:
    """Reason string if `text` reads as leaked drafting rather than a summary, else None."""
    if _LEAK_MID.match(text):
        return "starts mid-sentence"
    plan = len(_LEAK_PLAN.findall(text))
    if plan >= 2:
        return f"planning voice x{plan}"
    if len(text) > _LEAK_CAP.get(rank, _LEAK_CAP_DEFAULT) and plan >= 1:
        return f"over-long ({len(text)} chars) with planning voice"
    return None


_VERIFY_SYSTEM = ("You check the output of a summarizer. Answer with exactly one word: SUMMARY if the text is a "
                  "finished third-person summary of a work session, or DRAFTING if it contains the writer's own planning "
                  "notes, instructions to itself, word/sentence counting, more than one draft of the same summary, or "
                  "starts mid-sentence as if the beginning were cut off.")


def verify_leak(text: str, cfg: dict, call=None) -> bool:
    """The validating half: the cheap check raised — ask the model whether it really is drafting.
    True = confirmed leak. Thinking off, a few tokens out; the tile text is the whole input."""
    vcfg = dict(cfg, **narrate.MODES["nothink"])          # the same task type, model and endpoint
    vcfg.update(temp=0.0, max=8)
    verdict = (call or narrate._call)(text, _VERIFY_SYSTEM, vcfg) or ""
    verify_leak.last_verdict = verdict                      # raw answer, for the parse_error row
    return "DRAFT" in verdict.upper()


def record_parse_error(db, *, stage: str, session: str, run_id: str, narration_fp: str, rollup_fp: str,
                       model: str, rank: int, seq: int, lo: int, hi: int, tile_id: str, children: list[str],
                       attempt: int, thinking_budget: int, max_tokens: int, signal: str, verdict: str,
                       text: str, outcome: str, kind: str = "tile_leak") -> None:
    """One `parse_error` row per confirmed bad output — the basis for later error identification/refinement."""
    ts = _now()
    store.append_rows(db, "parse_error", [{
        "id": f"err:{tile_id}/{attempt}/{ts}", "ts": ts, "kind": kind, "stage": stage,
        "session": session, "run_id": run_id, "narration_fp": narration_fp, "rollup_fp": rollup_fp,
        "model": model, "rank": rank, "seq": seq, "lo": lo, "hi": hi, "tile_id": tile_id,
        "children": children, "attempt": attempt, "thinking_budget": thinking_budget, "max_tokens": max_tokens,
        "signal": signal, "verdict": verdict, "text": text, "outcome": outcome,
        "code_version": getattr(narrate, "CODE_VERSION", "")}])


def lint(db, purge: bool = False) -> list[dict]:
    """Report (and with purge=True, remove) tiles that fail `tile_leak`, so the next digest-run /
    batch resume rebuilds them. Never touches beats.

    On a table bucket the tiles are read live and a purge writes removals through the Hot Buffer
    (`hb.delete_nodes`, one per confirmed tile's node): the flush takes the node, its vector, its tile row
    and its edges home. No home row is deleted here."""
    live = isinstance(db, store.PathDB)
    if live:
        rows = [dict(vars(t.block)) for t in hb.live_blocks(beats=False)]
    else:
        rows = (db.open_table("narrative_summary").search()
                .select(["id", "run_id", "session", "rank", "seq", "lo", "hi", "text", "rollup_fp", "narration_fp", "children"])
                .limit(5_000_000).to_arrow().to_pylist())
    if "parse_error" not in store.table_names(db):
        store.write_table(db, "parse_error", ParseError, [])
    raised = [(r, why) for r in rows if (why := tile_leak(r["text"], r["rank"]))]
    fps = {r["rollup_fp"] for r in rows} if rows and "rollup_fp" in rows[0] else set()
    summarizer = narrate.llm("summarizer")
    model = summarizer.model
    bad, verdicts = [], {}
    for r, why in raised:
        confirmed = verify_leak(r["text"], summarizer.cfg())
        verdicts[r["id"]] = getattr(verify_leak, "last_verdict", "")
        if confirmed:
            bad.append((r, why))
        else:                                            # the cheap check's false positive — logged, tile untouched
            record_parse_error(db, stage="lint", session=r["session"], run_id=r["run_id"] or "", narration_fp=r.get("narration_fp") or "",
                               rollup_fp=r.get("rollup_fp") or "", model=model, rank=r["rank"], seq=r["seq"], lo=r["lo"], hi=r["hi"],
                               tile_id=r["id"], children=list(r.get("children") or []), attempt=0, thinking_budget=0, max_tokens=0,
                               signal=why, verdict=verdicts[r["id"]], text=r["text"], outcome="cleared")
    cleared = len(raised) - len(bad)
    by_run = Counter((r["run_id"] or "(legacy)") for r, _ in bad)
    print(f"lint: cheap check raised {len(raised)} of {len(rows)} tiles; model confirmed {len(bad)}, cleared {cleared}; "
          f"by run: {dict(by_run)}; by rank: {dict(sorted(Counter(r['rank'] for r, _ in bad).items()))}")
    for r, why in bad[:40]:
        print(f"  {(r['run_id'] or '(legacy)')[:16]:16} R{r['rank']:<4} beats {r['lo']:>5}-{r['hi']:<5} {why:34} :: {' '.join(r['text'].split())[:70]!r}")
    for r, why in bad:                                  # every confirmed leak becomes a parse_error row
        record_parse_error(db, stage="lint", session=r["session"], run_id=r["run_id"] or "", narration_fp=r.get("narration_fp") or "",
                           rollup_fp=r.get("rollup_fp") or "", model=model, rank=r["rank"], seq=r["seq"], lo=r["lo"], hi=r["hi"],
                           tile_id=r["id"], children=list(r.get("children") or []), attempt=0, thinking_budget=0, max_tokens=0,
                           signal=why, verdict=verdicts.get(r["id"], ""), text=r["text"], outcome="purged" if purge else "recorded")
    if purge and bad and live:                          # removals through the buffer; the flush lands them
        ids = [r["id"] for r, _ in bad]
        hb.delete_nodes([block_node_id(i) for i in ids], hb.Provenance("lint", None, "dofm.py lint --purge"))
        print(f"lint: {len(ids)} confirmed tiles written as removals to the Hot Buffer — the next flush takes "
              f"them home; resume their runs to rebuild")
    elif purge and bad:                                 # only CONFIRMED leaks are ever purged
        ids = [r["id"] for r, _ in bad]
        for i in range(0, len(ids), 500):
            chunk = "(" + ",".join(f"'{x}'" for x in ids[i:i + 500]) + ")"
            db.open_table("node_embedding").delete(f"node_id IN {chunk}")
            db.open_table("narrative_summary").delete(f"id IN {chunk}")
        print(f"lint: purged {len(ids)} confirmed tiles (+ vectors) — resume their runs to rebuild")
    return [r for r, _ in bad]


# ============================================================================================
# SWEEP — the derived tables notice when `raw` changed underneath them (in-flux 1g clean-up).
# Two deterministic checks, no model calls: ORPHAN (session gone from raw) and STALE (a beat's stored
# raw span no longer matches the exchange at that position — the boundaries moved, e.g. a normalization
# change re-tagged turns). Either invalidates the session's beats, and every run/tile/vector built over
# them. The tiles already had this rule for growth (`existing_blocks`); this extends it one level down.
# ============================================================================================
def sweep_plan(raw_sessions: set[str], spans: dict[str, list[tuple[int, int]]],
               beats: list[dict], runs: list[dict], tiles: list[dict]) -> dict:
    """Pure planner. `spans[session]` = the CURRENT (first_seq, last_seq) per exchange, in order (only
    needed for sessions that have beats). Two kinds of mismatch, told apart on purpose:
      * SHIFTED — a beat's exchange now STARTS somewhere else (or the beat is past the end): the
        session's boundaries moved (normalization changed) -> the whole session is stale.
      * EXTENDED — same start, the exchange just got LONGER: the beat was narrated while it was the
        live tail and the log kept appending to it (growth) -> re-narrate THAT beat and rebuild the
        tiles over it; nothing else on the session is touched.
    Returns: sessions {session: "orphan"|"stale"}, extended [(session, seq)], and the rows to delete —
    beat_ids, run_ids, tile_ids (tiles carry lo/hi so coverage of an extended beat is exact)."""
    why: dict[str, str] = {}
    extended: list[tuple[str, int]] = []
    for b in beats:
        s = b["session"]
        if why.get(s):
            continue
        if s not in raw_sessions:
            why[s] = "orphan"
            continue
        cur = spans.get(s) or []
        if b["seq"] >= len(cur) or cur[b["seq"]][0] != b["first_seq"]:
            why[s] = "stale"
        elif cur[b["seq"]][1] != b["last_seq"]:
            extended.append((s, b["seq"]))
    for r in runs:                                   # a run over a vanished session (no beats left) is still an orphan
        if r["session"] not in raw_sessions:
            why.setdefault(r["session"], "orphan")
    for t in tiles:
        if t["session"] not in raw_sessions:
            why.setdefault(t["session"], "orphan")
    gone = set(why)
    extended = [(s, q) for (s, q) in extended if s not in gone]
    ext_by_session: dict[str, set[int]] = defaultdict(set)
    for s, q in extended:
        ext_by_session[s].add(q)

    def covers_extended(t: dict) -> bool:
        qs = ext_by_session.get(t["session"])
        return bool(qs) and any(t.get("lo", -1) <= q <= t.get("hi", -1) for q in qs)

    return {"sessions": why, "extended": extended,
            "beat_ids": [b["id"] for b in beats
                         if b["session"] in gone or (b["session"], b["seq"]) in set(extended)],
            "run_ids": [r["run_id"] for r in runs if r["session"] in gone],
            "tile_ids": [t["id"] for t in tiles if t["session"] in gone or covers_extended(t)]}


def sweep(db, apply: bool = False) -> dict:
    """Plan (and with apply=True, execute) the sweep against the live store. Dry-run by default: prints
    the plan and deletes nothing. Returns the plan.

    On a table bucket the beats and tiles are read live and an apply writes their removals through
    the Hot Buffer (`hb.delete_nodes`): the flush takes each node, its vector, its block and its edges
    home. The `digest_run` rows of vanished sessions are deleted by path directly."""
    live = isinstance(db, store.PathDB)
    raw = db.open_table("raw").search().select(["session"]).limit(5_000_000).to_arrow()
    raw_sessions = set(raw["session"].to_pylist())
    if live:
        blocks = hb.live_blocks()
        beats = [dict(vars(b.block)) for b in blocks if isinstance(b.block, hb.BeatRecord)]
        tiles = [dict(vars(b.block)) for b in blocks if isinstance(b.block, hb.TileRecord)]
    else:
        beats = (db.open_table("session_cache").search()
                 .select(["id", "session", "fingerprint", "seq", "first_seq", "last_seq"]).limit(5_000_000).to_arrow().to_pylist())
        tiles = (db.open_table("narrative_summary").search()
                 .select(["id", "session", "run_id", "lo", "hi"]).limit(5_000_000).to_arrow().to_pylist())
    runs = db.open_table("digest_run").search().select(["run_id", "session"]).limit(1_000_000).to_arrow().to_pylist()
    spans: dict[str, list[tuple[int, int]]] = {}
    for s in {b["session"] for b in beats} & raw_sessions:
        ex = narrate._exchanges(narrate._session_rows(db, s), True)     # tool visibility does not move boundaries
        spans[s] = [(e["first_seq"], e["last_seq"]) for e in ex]
    plan = sweep_plan(raw_sessions, spans, beats, runs, tiles)
    by = Counter(plan["sessions"].values())
    print(f"sweep: {len(plan['sessions'])} sessions to drop ({by.get('orphan', 0)} orphan, {by.get('stale', 0)} stale), "
          f"{len(plan['extended'])} extended beats to re-narrate -> {len(plan['beat_ids'])} beats, "
          f"{len(plan['run_ids'])} runs, {len(plan['tile_ids'])} tiles (+ their vectors)")
    for s, q in plan["extended"]:
        n_t = sum(1 for t in tiles if t["session"] == s and t["lo"] <= q <= t["hi"])
        print(f"  grew   beat={q:5} tiles={n_t:4} {s[:72]}")
    for s, w in sorted(plan["sessions"].items(), key=lambda kv: kv[1]):
        n_b = sum(1 for b in beats if b["session"] == s); n_t = sum(1 for t in tiles if t["session"] == s)
        print(f"  {w:6} beats={n_b:5} tiles={n_t:4} {s[:72]}")
    if not apply:
        print("dry run — nothing deleted (pass --apply to execute)")
        return plan
    def _in(ids):
        return "(" + ",".join("'" + i.replace("'", "''") + "'" for i in ids) + ")"
    if live:
        gone = [block_node_id(i) for i in plan["tile_ids"] + plan["beat_ids"]]
        if gone:
            hb.delete_nodes(gone, hb.Provenance("sweep", None, "dofm.py sweep --apply"))
        if plan["run_ids"]:
            db.open_table("digest_run").delete(f"run_id IN {_in(plan['run_ids'])}")
        print(f"sweep: applied — {len(gone)} removals written to the Hot Buffer (the next flush takes them "
              f"home), {len(plan['run_ids'])} runs deleted")
        return plan
    for chunk_start in range(0, len(plan["tile_ids"]), 500):
        ids = plan["tile_ids"][chunk_start:chunk_start + 500]
        db.open_table("node_embedding").delete(f"node_id IN {_in(ids)}")
        db.open_table("narrative_summary").delete(f"id IN {_in(ids)}")
    for chunk_start in range(0, len(plan["beat_ids"]), 500):
        db.open_table("session_cache").delete(f"id IN {_in(plan['beat_ids'][chunk_start:chunk_start + 500])}")
    if plan["run_ids"]:
        db.open_table("digest_run").delete(f"run_id IN {_in(plan['run_ids'])}")
    print("sweep: applied")
    return plan


def main() -> None:
    argv = sys.argv[1:]
    db = store.connect()
    if argv and argv[0] == "sweep":
        sweep(db, apply="--apply" in argv)
    elif argv and argv[0] == "lint":
        lint(db, purge="--purge" in argv)
    elif argv and argv[0] == "add-recipe":
        raise SystemExit("add-recipe is gone: what fulfils each task type is a section of "
                         f"{narrate.roles_file()}, and its provenance record is written on first use")
    elif len(argv) >= 3 and argv[0] == "express":
        run_id, X = argv[1], int(argv[2])                  # read targets a RUN (resolves session + narration)
        opts = argv[3:]
        mode = "linear" if "--linear" in opts else "nonlinear"
        start = int(opts[opts.index("--start") + 1]) if "--start" in opts else 0
        r = Reader(db, run_id)                              # through the Datalake Service: never opens a table
        end = int(opts[opts.index("--end") + 1]) if "--end" in opts else r.n
        print(f"express(run={run_id}, X={X}, {mode}, window=[{start}, {end}) of {r.n} beats)\n")
        out = r.express(X, mode, start, end)
        print(f"\n=== express @ {X} tok, [{start},{end}) ({get_token_len(out)} actual) ===\n{out}")
    elif len(argv) >= 2 and argv[0] == "digest-run":
        session = argv[1]
        if "--rollup" in argv or (len(argv) >= 3 and not argv[2].startswith("--")):
            raise SystemExit("digest-run takes no fingerprint and no --rollup: it narrates with the `narrator` "
                             f"and builds tiles with the `summarizer` bound in {narrate.roles_file()}.\n"
                             "usage: dofm.py digest-run <session> [--run <id>] [--top] [--concurrency N]")
        run_id = argv[argv.index("--run") + 1] if "--run" in argv else None
        clean = "--clean" in argv
        conc = int(argv[argv.index("--concurrency") + 1]) if "--concurrency" in argv else 16
        limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None
        # The pace. `--top` builds the boundary tile of every rank over its partial span, so the top
        # of the pyramid reaches the present; it is remade as the span fills, which is once per pass.
        # That is the hourly batch. Without it only full spans are built and nothing above the last
        # full one exists, which is the realtime pace: a new exchange never remakes a tile.
        complete_only = "--top" not in argv
        try:
            digest_forward(session, run_id=run_id, clean=clean, concurrency=conc, db=db,
                           limit=limit, complete_only=complete_only)
        except narrate.LoopStopped as e:
            # past the run's own limit the run is looping: stopped, and reported as a loop (exit 4)
            print(f"digest-run: STOPPED AS A LOOP — {e}. {loop_report()}. What was built is written.", flush=True)
            print(narrate.call_report(), flush=True)
            sys.exit(4)
        except narrate.CallCapReached as e:               # DT_MODEL_CALL_CAP no longer applies to a run
            print(f"digest-run: STOPPED AT THE CAP — {e}. What was built is written; the rest is left "
                  f"for the next pass.", flush=True)
            print(narrate.call_report(), flush=True)
            sys.exit(3)
        print(narrate.call_report(), flush=True)
    elif len(argv) >= 4 and argv[0] == "digest-dry":
        session, nfp, rfp = argv[1], argv[2], argv[3]
        extra_N = int(argv[4]) if len(argv) > 4 and argv[4].isdigit() else None
        sys.exit(0 if digest_dry(session, nfp, rfp, extra_N, db=db) else 1)
    elif len(argv) >= 4 and argv[0] == "ground-verify":
        session, nfp = argv[1], argv[2]                    # rfp (argv[3]) accepted for CLI parity; unused for N
        rows = (db.open_table("session_cache").search()
                .where(f"session = '{session}' AND fingerprint = '{nfp}'")
                .limit(2_000_000).to_arrow().to_pylist())
        N = len(rows)
        print(f"real session beat count N = {N}  (session={session[:40]}…)\n")
        ok = ground_verify(N)
        sys.exit(0 if ok else 1)
    elif len(argv) >= 4 and argv[0] == "range-verify":
        session, nfp = argv[1], argv[2]                    # rfp (argv[3]) accepted for CLI parity; unused for N
        rows = (db.open_table("session_cache").search()
                .where(f"session = '{session}' AND fingerprint = '{nfp}'")
                .limit(2_000_000).to_arrow().to_pylist())
        N = len(rows)
        print(f"real session beat count N = {N}  (session={session[:40]}…)\n")
        sys.exit(0 if range_verify(N) else 1)
    else:
        raise SystemExit("usage: dofm.py add-recipe   (combine prompt on stdin)\n"
                         "       dofm.py express <run_id> <X> [--start A] [--end B] [--linear]\n"
                         "       dofm.py ground-verify <session> <narration_fp> <rollup_fp>\n"
                         "       dofm.py range-verify <session> <narration_fp> <rollup_fp>\n"
                         "       dofm.py digest-run <session> "
                         "[--top] "
                         "[--run <id>] [--clean] [--concurrency N] [--limit N]\n"
                         "       dofm.py digest-dry <session> <narration_fp> <rollup_fp> [N]")


if __name__ == "__main__":
    main()
