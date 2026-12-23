"""Express in the Memory Builder Service, held to the read rules: the skeleton
and its raised estimate, the fill's orders, never more than asked, missing summaries, Rank target, the calls it answers
beside a job in hand, and — live, on a real store — `express_checks`.

Offline, no store and no model: the Datalake Service is a stand-in HTTP server answering `POST /run/blocks` from a
pyramid held in memory (texts of known sizes), on a local port.

    cd inputs/tools && uv run --offline --no-project --with lancedb==0.37.1 --with pylance==10.0.0 \\
        --with pyarrow==25.0.1 --with tiktoken==0.13.0 --with pytest==9.1.1 python -m pytest test_express.py -q

Live (`DT_EXPRESS_LIVE` = a Datalake Service whose `/express` reaches a Memory Builder Service of this code;
`DT_EXPRESS_SESSIONS` = conversations narrated by the real narrator, comma-separated): every conversation at budgets
3,000, 8,000, 20,000, 40,000 and 80,000, every form, through the Datalake Service's `/express`, held to
`express_checks.check`. Never production's or the test store's port.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pyarrow as pa
import pyarrow.ipc as ipc
import pytest
import tiktoken  # require tiktoken so narrate._tok does not fall back to character estimation

import dofm
import express
import express_checks

RUN, SESSION = "run_test", "s-test"


# ---- the stand-in Datalake Service ------------------------------------------------------------------------------

def pyramid(n: int, beat_words: int = 30, tile_words: int = 120, missed=(), partial=()) -> dict:
    """Every complete block of an n-beat run, with texts of known size: `{(rank, index): row}`."""
    rows = {}
    for i in range(n):
        rows[(0, i)] = {"rank": 0, "index": i, "id": f"narr:{SESSION}/{i:06d}", "lo": i, "hi": i,
                        "text": " ".join(f"b{i}w{w}" for w in range(beat_words)), "state": "complete"}
    r = dofm.FANIN
    while r <= n:
        for k in range(n // r):
            rows[(r, k)] = {"rank": r, "index": k, "id": express.tile_id(RUN, r, k), "lo": k * r, "hi": (k + 1) * r - 1,
                            "text": " ".join(f"r{r}k{k}w{w}" for w in range(tile_words)), "state": "complete"}
        r *= dofm.FANIN
    for b in missed:
        rows[b]["state"], rows[b]["text"] = "missed", "(no output)"
    for b in partial:
        rows[b]["state"] = "partial"
    return rows


class Datalake:
    """`POST /run/blocks` over a pyramid; counts the asks."""

    def __init__(self, rows: dict, n: int):
        self.rows, self.n, self.asks = rows, n, 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                ask = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.asks += 1
                if ask.get("run") not in ("", RUN) or (not ask.get("run") and ask.get("session") != SESSION):
                    body = json.dumps({"error": "no_run", "message": "no run with that id"}).encode()
                    self.send_response(404)
                    self.send_header("content-type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                got = [outer.rows[(r, i)] for r, i in ask.get("blocks", []) if (r, i) in outer.rows]
                table = pa.Table.from_pylist(got, schema=pa.schema([
                    ("rank", pa.int64()), ("index", pa.int64()), ("id", pa.string()), ("lo", pa.int64()),
                    ("hi", pa.int64()), ("text", pa.string()), ("state", pa.string())]))
                sink = pa.BufferOutputStream()
                with ipc.new_stream(sink, table.schema) as w:
                    w.write_table(table)
                body = sink.getvalue().to_pybytes()
                self.send_response(200)
                self.send_header("content-type", "application/vnd.apache.arrow.stream")
                for k, v in (("x-run", RUN), ("x-session", SESSION), ("x-n", str(outer.n))):
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reads(self) -> express.Reads:
        return express.Reads(self.base)

    def stop(self):
        self.server.shutdown()


@pytest.fixture
def lake():
    made = []

    def make(n, **kw):
        d = Datalake(pyramid(n, **kw), n)
        made.append(d)
        return d

    yield make
    for d in made:
        d.stop()


# ---- Uniform and Rank target rules are unconditional (retired legacy fallbacks) ----------------------------------

def test_uniform_one_level_is_unconditional(monkeypatch):
    for val in (None, "", "0", "false"):
        if val is None:
            monkeypatch.delenv("DT_FLAG_UNIFORM_ONE_LEVEL", raising=False)
        else:
            monkeypatch.setenv("DT_FLAG_UNIFORM_ONE_LEVEL", val)
        assert express.uniform_rules() is express.UniformOneLevel
        assert express.estimate_for("uniform") == express.BLOCK_ESTIMATE
    assert not hasattr(express, "UniformBefore")


# ---- the build covers narration uses do not change ---------------------------------------------------------------

def test_the_build_covers_do_not_change():
    for upto in (5, 64, 129, 1259, 1733):
        slots = dofm.ground_slots()
        shape = dofm.nonlinear_history(upto, slots, f=0.05, g=0.10)
        laid = dofm._lay_cover(shape, 0, upto)
        want = laid if len(laid) <= slots else dofm._budget_tiling(0, upto, slots)
        assert dofm.grounding_cover(upto, "beat") == want


# ---- step 1: the skeleton ---------------------------------------------------------------------------------------

def keys(blocks):
    return [(b["rank"], b["index"]) for b in blocks]


@pytest.mark.parametrize("mode,br", (("uniform", None), ("recent", None)))
def test_the_first_skeleton_is_the_calculators_shape_laid_on_the_exchanges(lake, mode, br):
    d = lake(576)
    for budget in (3000, 8000, 20000):
        a = express.express(d.reads(), session=SESSION, budget=budget, mode=mode, build_rank=br)
        want = express_checks.calculator_first(mode, 0, 576, budget, br, express.estimate_for(mode))
        assert [tuple(b) for b in a["skeleton"]["first"]] == want
        assert a["skeleton"]["estimates"][0] == express.estimate_for(mode)
        assert a["block_estimate"] == express.estimate_for(mode)
        assert a["block_estimate"] == (express.BLOCK_ESTIMATE if mode == "uniform" else dofm.BLOCK_EST)


def test_uniforms_level_comes_from_the_block_count_not_from_tokens(lake):
    # the calculator's level (from block count, not raw token counts) defines the skeleton
    d = lake(576)
    a = express.express(d.reads(), session=SESSION, budget=8000, mode="uniform")
    slots = 8000 // express.BLOCK_ESTIMATE
    assert [r for r, _ in a["skeleton"]["first"]] == dofm.linear_history(576, slots) == [64] * 6 + [16] * 12


def test_the_estimate_is_raised_in_proportion_until_the_skeleton_fits(lake):
    d = lake(576, tile_words=900)                             # summaries far bigger than 750 tokens
    a = express.express(d.reads(), session=SESSION, budget=8000, mode="uniform")
    tried = a["skeleton"]["tried"]
    assert len(tried) >= 2 and tried[0]["tokens"] > 8000
    assert all(t1["estimate"] > t0["estimate"] and t1["slots"] < t0["slots"] for t0, t1 in zip(tried, tried[1:]))
    assert tried[-1]["tokens"] <= 8000 or tried[-1]["slots"] == 1
    assert express_checks.check(a, 8000, "uniform", d.reads()) == []


# ---- step 2: the fill -------------------------------------------------------------------------------------------

def rows_of(d, blocks):
    out = [dict(d.rows[b]) for b in blocks]
    for r in out:
        r["_tok"] = express.tokens(r["text"])
    return out


def fetch_of(d):
    return lambda wanted: {b: dict(d.rows[b]) for b in wanted if b in d.rows}


def fill(d, blocks, budget, mode, around=None, base=0):
    return express.fill(rows_of(d, blocks), budget, mode, express.Blocks(fetch_of(d)), [] if around is None else around,
                        base)


def t(bs):
    return express.total_tokens([express.tokens(b["text"]) for b in bs])


def test_recent_opens_the_most_compressed_block_closest_to_the_present(lake):
    # [256] [64] [16] [4][4][4] raw raw — the 16 opens first, then the 64, never leaving a step of two levels
    d = lake(512, beat_words=80)
    before = [(256, 0), (64, 4), (64, 5), (64, 6), (16, 28), (16, 29), (16, 30), (4, 124), (4, 125), (0, 504),
              (0, 505), (0, 506), (0, 507), (0, 508), (0, 509), (0, 510), (0, 511)]
    # room for one r16 opened into its r4s, and nothing more
    one = t(rows_of(d, before)) + t(rows_of(d, [(4, k) for k in range(120, 124)])) - express.tokens(d.rows[(16, 30)]["text"])
    out, opened = fill(d, before, one, "recent")
    assert opened == [(16, 30)], opened
    assert all(abs(express.level(a["rank"]) - express.level(b["rank"])) <= 1 for a, b in zip(out, out[1:]))


def test_recent_takes_the_coarser_neighbour_down_rather_than_leave_a_step(lake):
    d = lake(512, beat_words=10)
    before = [(256, 0), (64, 4), (64, 5), (64, 6), (16, 28), (16, 29), (16, 30), (16, 31)]
    out, opened = fill(d, before, 10_000_000, "recent")
    assert [b["rank"] for b in out] == [0] * 512
    out, opened = fill(d, [(64, 6), (16, 28), (4, 116), (4, 117), (4, 118), (4, 119)], 10_000_000, "recent")
    assert all(abs(express.level(a["rank"]) - express.level(b["rank"])) <= 1 for a, b in zip(out, out[1:]))


def test_recent_opens_summaries_of_four_into_exchanges_only_once_nothing_coarser_opens(lake):
    d = lake(64, beat_words=80)
    before = [(16, 0), (16, 1), (16, 2), (4, 12), (4, 13), (4, 14), (0, 60), (0, 61), (0, 62), (0, 63)]
    out, opened = fill(d, before, 10_000_000, "recent")
    first_r4 = next(k for k, b in enumerate(opened) if b[0] == 4)
    assert all(b[0] == 16 for b in opened[:first_r4]) and {b for b in opened if b[0] == 16} == {(16, 0), (16, 1), (16, 2)}
    assert [b["rank"] for b in out] == [0] * 64


def test_uniform_opens_one_run_back_from_the_newest_end_and_stops_at_the_first_that_does_not_fit(lake):
    d = lake(1024, beat_words=80)
    blocks = [(64, k) for k in range(16)]
    room = t(rows_of(d, blocks)) + 4 * (t(rows_of(d, [(16, k) for k in range(4)])) - express.tokens(d.rows[(64, 0)]["text"]))
    out, opened = fill(d, blocks, room, "uniform", base=64)
    # the rule, not the exact blocks: one unbroken run of opened blocks ending at the newest, and the next block back
    # does not fit in what is left
    run = sorted(i for r, i in opened if r == 64)
    assert run and run == list(range(run[0], 16)), run
    left = room - t(out)
    nxt = run[0] - 1
    if nxt >= 0:
        cost = t(rows_of(d, express.children(64, nxt))) - express.tokens(d.rows[(64, nxt)]["text"])
        assert cost > left, f"r64#{nxt} would open in the {left} tokens left"
    a = express.express(d.reads(), session=SESSION, budget=room, mode="uniform")
    assert express_checks.check(a, room, "uniform", d.reads()) == []
    d2 = lake(32, beat_words=80)
    for k in (4, 5, 6, 7):                                    # the newer r16's children are large
        d2.rows[(4, k)]["text"] = " ".join(["big"] * 2000)
    small = t(rows_of(d2, [(4, 0), (4, 1), (4, 2), (4, 3), (16, 1)]))
    _, opened = fill(d2, [(16, 0), (16, 1)], small, "uniform", base=16)
    assert opened == [], "nothing older is opened past a newer one that did not fit"


def test_recent_goes_down_a_level_once_the_level_above_is_done(lake):
    d = lake(64)
    out, opened = fill(d, [(64, 0)], 10_000_000, "recent")
    assert [b["rank"] for b in out] == [0] * 64 and (64, 0) in opened


def test_uniform_expands_one_level_below_its_base_and_stops(lake):
    # Uniform expands remaining space only one rank down from its base; multi-level expansion applies only to Recent
    d = lake(64)
    out, opened = fill(d, [(64, 0)], 10_000_000, "uniform", base=64)
    assert [b["rank"] for b in out] == [16] * 4 and opened == [(64, 0)]
    d = lake(1760, tile_words=40)
    for budget in (3000, 8000, 20000, 80000):
        a = express.express(d.reads(), session=SESSION, budget=budget, mode="uniform")
        base = a["skeleton"]["base"]
        one = base // dofm.FANIN if base > dofm.FANIN else 0
        # the ragged newest stretch (past the last whole block of the level one below the base) is the data's
        ragged = (1760 // max(1, one)) * max(1, one) if one else 1760
        assert all(b["rank"] >= one for b in a["cover"] if b["lo"] < ragged), (budget, base)
        assert express_checks.check(a, budget, "uniform", d.reads()) == []


def summary_runs(a):
    out = []
    for b in a["cover"]:
        if out and out[-1][0] == b["rank"]:
            out[-1][1] += 1
        else:
            out.append([b["rank"], 1])
    return " · ".join(f"r{r}x{k}" for r, k in out)


def test_a_long_conversation_at_3000_reads_uniform_at_one_even_level_not_recents_shape(lake, capsys):
    # Regression: 1,760 exchanges at 3,000 previously collapsed to r1024 · r64×3 · r16×2 · r4×5 (Recent's shape)
    # when slots were computed at 750/block (4 slots, forcing r1024). With typical summary (~240 tok) and exchange
    # (~60 tok) sizes, Uniform starts from BLOCK_ESTIMATE (7 slots) and stays at an even r256 level.
    d = lake(1760, tile_words=40, beat_words=10)
    u = express.express(d.reads(), session=SESSION, budget=3000, mode="uniform")
    r = express.express(d.reads(), session=SESSION, budget=3000, mode="recent")
    with capsys.disabled():
        print(f"\n  1,760 at 3,000 — uniform: {summary_runs(u)} ({u['tokens_returned']:,} tokens, estimates "
              f"{u['skeleton']['estimates']}); recent: {summary_runs(r)} ({r['tokens_returned']:,})")
    assert u["block_estimate"] == express.BLOCK_ESTIMATE and u["skeleton"]["base"] == 256
    assert not any(b["rank"] > 256 for b in u["cover"]), "no r1024"
    assert [b["rank"] for b in u["cover"]][:6] == [256] * 6     # one even level, then the newest stretch
    assert [(b["rank"], b["lo"]) for b in u["cover"][6:]] == [(64, 1536), (64, 1600), (64, 1664), (16, 1728),
                                                               (16, 1744)]
    assert express_checks.check(u, 3000, "uniform", d.reads()) == []
    assert express_checks.check(r, 3000, "recent", d.reads()) == []
    assert not u["truncated"] and not r["truncated"]
    assert keys(u["cover"]) != keys(r["cover"]) and summary_runs(u) != summary_runs(r)
    assert express_checks.same_as_recent(u, r, 3000, d.reads()) is None


def test_check_viii_catches_uniform_come_back_as_recent(lake):
    # the old answer's shape, given as Uniform: r1024 then Recent's ramp; the window one level finer (r256) fits
    d = lake(1760, tile_words=40, beat_words=10)
    r = express.express(d.reads(), session=SESSION, budget=3000, mode="recent")
    old = express.express(d.reads(), session=SESSION, budget=3000, mode="recent")
    old["cover"] = [c for c in r["cover"] if c["rank"]]          # Recent's summary blocks, its exchanges set aside
    assert len({c["rank"] for c in old["cover"] if c["rank"] > 4}) >= 2
    if express_checks.even_cost(d.reads(), r["run"], max(c["rank"] for c in old["cover"]) // 4, 0, 1760) <= 3000:
        assert express_checks.same_as_recent(old, r, 3000, d.reads())
    # never where either was cut to the size asked
    assert express_checks.same_as_recent(dict(old, truncated=True), r, 3000, d.reads()) is None


# ---- a realistic long conversation with a missed block and partial ragged end -----------------------------------

#: Synthetic fixture modeled on a 1,733-exchange conversation: representative token counts where they decide the
#: read; r64#25 (1600-1663) is missed in the store; the ragged end's r1024#1, r256#6, r64#27, r16#108 and r4#433
#: are partial. Blocks not listed carry typical sizes.
DOFM_N = 1733
DOFM_TOKENS = {
    (1024, 0): 282, **{(256, k): v for k, v in enumerate((336, 415, 319, 349, 276, 284))},
    **{(64, k): v for k, v in enumerate((287, 308, 296, 372, 316, 744, 282, 484, 292, 297, 293, 277, 289, 260, 303, 179,
                                         333, 312, 351, 256, 1170, 315, 313, 341, 323, 3, 241))},
    **{(16, 96 + k): v for k, v in enumerate((440, 412, 395, 453, 315, 411, 420, 423, 328, 317, 534, 402))},
    **{(4, 416 + k): v for k, v in enumerate((112, 114, 88, 121, 112, 84, 118, 110, 110, 151, 157, 120, 102, 98, 118,
                                              139, 92))},
    **{(0, 1724 + k): v for k, v in enumerate((138, 65, 162, 259, 220, 108, 93, 108, 81))},
}
DOFM_TYPICAL = {0: 120, 4: 115, 16: 400, 64: 300, 256: 350, 1024: 300}


def dofm_shaped(lake):
    d = lake(DOFM_N, missed=[(64, 25)])
    for (r, i), row in d.rows.items():
        row["text"] = " ".join(["tok"] * DOFM_TOKENS.get((r, i), DOFM_TYPICAL[r]))
    for r, i in ((1024, 1), (256, 6), (64, 27), (16, 108), (4, 433)):     # the ragged end, partial as in the store
        lo = i * r
        d.rows[(r, i)] = {"rank": r, "index": i, "id": express.tile_id(RUN, r, i), "lo": lo, "hi": DOFM_N - 1,
                          "text": " ".join(["tok"] * 300), "state": "partial"}
    return d


def base_run(a):
    """The base-level blocks of the window as the answer stands: for each, whether it was opened (finer blocks stand
    in its place) — only those whose span is whole inside the held window and complete in the store, so a block the
    data forces open is not counted as opened."""
    base = a["skeleton"]["base"]
    hs, he = a["held"]
    stepped = {(x["rank"], x["index"]) for x in a["stepped_around"]}
    cover = a["cover"]

    def forced_edge(c):                                       # the window's edge or a stepped-around block lays it
        k = express_checks.start_of(c["rank"], c["index"]) // base
        return k * base < hs or (k + 1) * base > he or (base, k) in stepped

    out, gradient = {}, set()
    for j, c in enumerate(cover):
        r, i = c["rank"], c["index"]
        k = express_checks.start_of(r, i) // base
        out.setdefault(k, False)
        if r < base:
            out[k] = True
            # opened to keep the gradient beside a forced block two levels finer (iii), not by the newest-first fill
            for nb in (cover[j - 1] if j else None, cover[j + 1] if j + 1 < len(cover) else None):
                if nb is not None and express_checks.start_of(nb["rank"], nb["index"]) // base != k and \
                        express.level(base) - express.level(nb["rank"]) > 1 and forced_edge(nb):
                    gradient.add(k)
    return base, [(k, out[k]) for k in sorted(out)
                  if k * base >= hs and (k + 1) * base <= he and (base, k) not in stepped and k not in gradient]


@pytest.mark.parametrize("window", ((None, None), (445, 1335), (451, 1353), (100, 1700)))
@pytest.mark.parametrize("budget", (3000, 3500, 4000, 4500, 6000, 8000, 10000, 12000, 15000, 20000, 40000))
def test_uniform_on_the_dofm_rollup_chat_opens_newest_first_keeps_a_gradient_and_stays_within_the_size(lake, budget,
                                                                                                        window):
    # Regression across whole-chat and off-grid windows: at 3,000 the coarsest cover (r1024 base) is already past the
    # budget so it is truncated rather than filled, while missed r64#25 is stepped around via its complete r16s.
    # On off-grid windows like [445, 1335) at 12,000, coarse-first layout must not leave older blocks expanded past
    # closed newer base blocks.
    d = dofm_shaped(lake)
    s, e = window
    a = express.express(d.reads(), session=SESSION, budget=budget, mode="uniform", start=s, end=e)
    # never more than asked
    assert a["tokens_returned"] <= budget and express.tokens(a["text"]) <= budget
    # a block finer than one level under the base stands only where the data or the ragged end forces it
    base = a["skeleton"]["base"]
    one = base // dofm.FANIN if base > dofm.FANIN else 0
    stepped = {(x["rank"], x["index"]) for x in a["stepped_around"]}
    for c in a["cover"]:
        if c["rank"] < one:
            over = express_checks.ancestor(c["rank"], c["index"], one)
            ws, we = a["held"]
            assert over in stepped or over[1] * one < ws or (over[1] + 1) * one > we, (budget, c["rank"], c["index"])
    # newest first: the base blocks opened are one unbroken run ending at the newest whole base block
    _, run = base_run(a)
    flags = [o for _, o in run]
    if True in flags:
        first = flags.index(True)
        assert all(flags[first:]), (budget, run)
    # a gradient: a step of two levels stands only at the ragged stretch (its coarser side finer than the base) or
    # where opening its coarser side would pass the size asked
    found = express.Blocks(fetch_of(d))
    for x, y in zip(a["cover"], a["cover"][1:]):
        if abs(express.level(x["rank"]) - express.level(y["rank"])) > 1:
            coarse = dict(x if x["rank"] > y["rank"] else y)
            coarse["text"] = d.rows[(coarse["rank"], coarse["index"])]["text"]
            assert coarse["rank"] != base or not express_checks.fits(coarse, found, a["tokens_returned"], budget), \
                (budget, x, y)
    assert express_checks.check(a, budget, "uniform", d.reads()) == []
    if budget == 3000 and s is None:
        assert a["truncated"] and a["opened"] == 0 and base == 1024
        assert (64, 25) in stepped


def as_answer(d, blocks, base, slots):
    """An answer laid by hand from these blocks, whole (for the checks to judge its levels)."""
    rows = rows_of(d, blocks)
    text = express.SEP.join(r["text"] for r in rows)
    pos, cover = 0, []
    for k, r in enumerate(rows):
        lo, hi = express.lo_hi(r["rank"], r["index"], d.n)
        cover.append({"rank": r["rank"], "index": r["index"], "lo": lo, "hi": hi, "id": r["id"], "state": r["state"],
                      "tokens": r["_tok"] + (express.sep_tokens() if k else 0), "start": pos})
        pos += len(r["text"]) + len(express.SEP)
    return {"n": d.n, "window": [0, d.n], "held": [0, d.n], "cover": cover, "text": text, "run": RUN, "mode": "uniform",
            "tokens_returned": sum(c["tokens"] for c in cover), "stepped_around": [], "truncated": False,
            "block_estimate": express.BLOCK_ESTIMATE, "slots": slots,
            "skeleton": {"base": base, "first": [], "estimates": [], "tried": [{"slots": slots}]}}


def test_checks_iv_catch_an_older_base_block_opened_past_a_newer_one_and_a_deep_block_beside_a_forced_one(lake):
    d = dofm_shaped(lake)
    tail = [(64, 24), (16, 100), (16, 101), (16, 102), (16, 103), (64, 26), (4, 432), (0, 1732)]
    # base r256 (7 slots), as the read lays it: the six whole r256s, then the newest stretch the store forces
    good = as_answer(d, [(256, k) for k in range(6)] + tail, 256, 7)
    assert not [x for x in express_checks.check(good, 4400, "uniform", d.reads()) if x.startswith("(iv)")]
    # r256#4 opened while the newer r256#5 stays closed: not newest first
    skip = as_answer(d, [(256, k) for k in range(4)] + [(64, k) for k in range(16, 20)] + [(256, 5)] + tail, 256, 7)
    assert any(x.startswith("(iv)") and "r64#16" in x for x in express_checks.check(skip, 100000, "uniform", d.reads()))
    # r64#24 opened into r16s by choice, two levels under the base, beside the r16s the missed r64#25 forces: the
    # forced one never excuses it (each finer block needs its own reason)
    deep = as_answer(d, [(256, k) for k in range(6)] + [(16, k) for k in range(96, 100)] + tail[1:], 256, 7)
    assert any(x.startswith("(iv)") and "more than one level below" in x
               for x in express_checks.check(deep, 100000, "uniform", d.reads()))
    # and on an answer cut to the size asked the levels are still held
    assert any(x.startswith("(iv)") for x in express_checks.check(dict(skip, truncated=True), 100000, "uniform",
                                                                   d.reads()))


# ---- missing summaries ------------------------------------------------------------------------------------------

def test_a_missed_partial_or_unbuilt_child_is_stepped_around(lake):
    d = lake(64, missed=[(4, 1)], partial=[(4, 6)])
    del d.rows[(4, 11)]
    around: list = []
    out, opened = fill(d, [(16, 0), (16, 1), (16, 2), (16, 3)], 10_000_000, "recent", around)
    assert {(16, 0), (16, 1), (16, 2), (16, 3)} <= set(opened)
    assert all(b["state"] == "complete" for b in out) and [b["rank"] for b in out] == [0] * 64
    assert {(x["rank"], x["index"], x["state"]) for x in around} >= {(4, 1, "missed"), (4, 6, "partial"),
                                                                     (4, 11, "not built")}


@pytest.mark.parametrize("mode,br", express_checks.READS)
def test_a_missed_r64_under_an_r256_is_covered_finer(lake, mode, br):
    d = lake(1024, missed=[(64, 2), (64, 3), (64, 10)])
    a = express.express(d.reads(), session=SESSION, budget=20000, mode=mode, build_rank=br)
    assert not {(64, 2), (64, 3), (64, 10)} & set(keys(a["cover"])), "a missed block is never named"
    assert all(b["state"] == "complete" for b in a["cover"])
    assert express_checks.check(a, 20000, mode, d.reads(), br) == []


@pytest.mark.parametrize("mode,br", express_checks.READS)
def test_a_read_comes_back_when_the_newest_exchanges_and_their_summary_are_not_held(lake, mode, br):
    # 72 exchanges where r4#17 was never written and the newest exchanges (65-71) are not held in the store
    d = lake(72)
    for b in [(4, 17)] + [(0, i) for i in range(65, 72)]:
        del d.rows[b]
    for budget in (1500, 3000, 8000, 40000):
        a = express.express(d.reads(), session=SESSION, budget=budget, mode=mode, build_rank=br)
        assert a["text"] and a["unavailable"] == [[65, 71]] and a["tokens_returned"] <= budget
        assert express_checks.check(a, budget, mode, d.reads(), br) == []


# ---- never more than asked --------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode,br", express_checks.READS)
def test_never_more_than_asked_even_where_the_smallest_skeleton_passes_it(lake, mode, br):
    d = lake(1681, beat_words=900, tile_words=900)
    for budget in (200, 750, 1500, 3000):
        a = express.express(d.reads(), session=SESSION, budget=budget, mode=mode, build_rank=br)
        assert a["tokens_returned"] <= budget and express.tokens(a["text"]) <= budget
        assert a["truncated"] and a["text"]
        assert express_checks.check(a, budget, mode, d.reads(), br) == []


@pytest.mark.parametrize("mode,br", express_checks.READS)
def test_the_whole_finished_text_is_never_more_than_asked_where_joining_adds_tokens(lake, mode, br):
    # the counter is not additive: "x\n  \n" + "\n\n" + "\n  \ny" counts one more than its parts. Blocks shaped so
    # every join adds a token: the parts fit the size exactly, the joined text passes it, and the read cuts its end
    d = lake(16, beat_words=1, tile_words=1)
    for key, row in d.rows.items():
        row["text"] = f"\n  \n{key[0]}k{key[1]}\n  \n"
    parts = [express.tokens(d.rows[(0, i)]["text"]) for i in range(16)]
    assert express.tokens(express.SEP.join(d.rows[(0, i)]["text"] for i in range(16))) > express.total_tokens(parts)
    cut_any = False
    for budget in (express.total_tokens(parts), express.total_tokens(parts[:5]) + 1, 40):
        a = express.express(d.reads(), session=SESSION, budget=budget, mode=mode, build_rank=br)
        assert express.tokens(a["text"]) <= budget and a["tokens_returned"] <= budget, (budget, a["tokens_returned"])
        assert express_checks.check(a, budget, mode, d.reads(), br) == []
        if a["cut_to_size"]:
            cut_any = True
            assert a["truncated"] and a["tokens_returned"] == express.tokens(a["text"])
    assert cut_any, "the size where the parts fit exactly and the joined text does not is cut at its end"


# ---- the answer -------------------------------------------------------------------------------------------------

def test_the_answer_keeps_todays_fields_and_adds_tokens_state_and_place(lake):
    d = lake(1259)
    a = express.express(d.reads(), session=SESSION, budget=20001, mode="uniform")
    for f in ("run", "session", "n", "window", "slots", "cover", "text", "served_from", "ms"):
        assert f in a
    for f in ("tokens_asked", "tokens_returned", "planned", "skeleton", "before_fill", "stepped_around",
              "unavailable", "opened", "truncated", "head", "mode", "build_rank"):
        assert f in a
    for b in a["cover"]:
        assert {"rank", "index", "lo", "hi", "id", "tokens", "state", "start"} <= set(b)
    assert a["tokens_asked"] == 20001 and a["tokens_returned"] <= 20001
    assert sum(b["tokens"] for b in a["cover"]) == a["tokens_returned"]
    assert express.tokens(a["text"]) <= a["tokens_returned"]
    for b in a["cover"]:
        assert a["text"][b["start"]:].startswith(d.rows[(b["rank"], b["index"])]["text"])
    assert express_checks.check(a, 20001, "uniform", d.reads()) == []


@pytest.mark.parametrize("budget", (1500, 3000, 8000, 20000, 40000))
@pytest.mark.parametrize("mode,br", express_checks.READS)
@pytest.mark.parametrize("n", [1, 3, 5, 12, 63, 430, 733, 1259, 1681])
def test_the_checks_hold_on_a_pyramid(lake, n, budget, mode, br):
    d = lake(n)
    a = express.express(d.reads(), session=SESSION, budget=budget, mode=mode, build_rank=br)
    assert express_checks.check(a, budget, mode, d.reads(), br) == []


@pytest.mark.parametrize("mode,br", express_checks.READS)
def test_every_form_takes_a_range(lake, mode, br):
    d = lake(430)
    for start, end in ((64, 128), (70, 333), (0, 5), (429, 430)):
        a = express.express(d.reads(), session=SESSION, budget=3000, mode=mode, build_rank=br, start=start, end=end)
        assert a["window"] == [start, end] and a["cover"][0]["lo"] >= start and a["cover"][-1]["hi"] < end
        assert express_checks.check(a, 3000, mode, d.reads(), br) == []


def test_recent_never_shows_less_of_the_newest_part_at_a_bigger_size(lake):
    d = lake(733, beat_words=60)
    out = express_checks.matrix(lambda s, b, m, br, st, en: express.express(d.reads(), session=s, budget=b, mode=m,
                                                                             build_rank=br, start=st, end=en),
                                d.reads(), [SESSION], express_checks.SIZES, (("recent", None),), ranges=True)
    assert all(x["ok"] for x in out["across"]), out["across"]
    assert all(x["ok"] for x in out["lines"]), [x for x in out["lines"] if not x["ok"]][:3]


def test_the_checks_catch_what_the_rules_forbid(lake):
    d = lake(430)
    a = express.express(d.reads(), session=SESSION, budget=20000, mode="recent")
    assert express_checks.check(a, 20000, "recent", d.reads()) == []
    assert any(x.startswith("(i)") for x in express_checks.check(a, a["tokens_returned"] - 1, "recent", d.reads()))
    short = express.express(d.reads(), session=SESSION, budget=8000, mode="recent")
    assert not short["truncated"]
    assert any("stops short" in x for x in express_checks.check(short, 20000, "recent", d.reads()))
    rt = express.express(d.reads(), session=SESSION, budget=8000, mode="rank_target", build_rank=4)
    assert express_checks.check(rt, 8000, "rank_target", d.reads(), 4) == []
    d512 = lake(512)                                          # uniform at 1,500 uses coarser blocks than r4 ceiling
    coarse = dict(express.express(d512.reads(), session=SESSION, budget=1500, mode="uniform"), build_rank=4, warnings=[])
    assert any(x.startswith("(1)") for x in express_checks.check(coarse, 1500, "rank_target", d512.reads(), 4))
    # a step of two levels where the coarser could be opened: r64 then r4s
    rows = rows_of(d, [(64, k) for k in range(6)] + [(4, k) for k in range(96, 107)] + [(0, 428), (0, 429)])
    text = express.SEP.join(r["text"] for r in rows)
    pos, cover = 0, []
    for k, r in enumerate(rows):
        cover.append({"rank": r["rank"], "index": r["index"], "tokens": r["_tok"] + (express.sep_tokens() if k else 0),
                      "start": pos, "state": "complete"})
        pos += len(r["text"]) + len(express.SEP)
    fake = {"n": 430, "window": [0, 430], "cover": cover, "text": text, "run": RUN,
            "tokens_returned": sum(c["tokens"] for c in cover), "stepped_around": [], "head": 2}
    assert any(x.startswith("(iii)") for x in express_checks.check(fake, 40000, "recent", d.reads()))
    worse = express_checks.matrix(lambda s, b, m, br, st, en: dict(express.express(d.reads(), session=s, budget=b, mode=m)),
                                  d.reads(), [SESSION], (40000, 3000), (("recent", None),), ranges=False)
    assert not worse["across"][0]["ok"], "(ii): fewer word for word at a bigger size is caught"


def test_errors_are_named_and_the_memorys_state_never_refuses(lake):
    d = lake(64)
    with pytest.raises(express.Refused) as e:
        express.express(d.reads(), run="run_nope", budget=3000)
    assert (e.value.status, e.value.code) == (404, "no_run")
    with pytest.raises(express.Refused) as e:
        express.express(d.reads(), session=SESSION, budget=3000, start=60, end=99)
    assert (e.value.status, e.value.code) == (400, "bad_window")
    for bad in ({"mode": "sideways"}, {"mode": "rank_target"}, {"mode": "rank_target", "build_rank": 10},
                {"budget": 0}):
        with pytest.raises(express.Refused) as e:
            express.express(d.reads(), session=SESSION, **{"budget": 3000, **bad})
        assert e.value.code == "invalid", bad
    for b in ((16, 3), (4, 15), (0, 63)):                     # nothing finer and complete covers beat 63
        del d.rows[b]
    a = express.express(d.reads(), session=SESSION, budget=3000, mode="uniform")
    assert a["text"] and a["unavailable"] == [[63, 63]]


def test_an_empty_conversation_reads_back_empty(lake):
    d = lake(0)
    a = express.express(d.reads(), session=SESSION, budget=3000, mode="recent")
    assert a["n"] == 0 and a["text"] == "" and a["cover"] == [] and a["tokens_returned"] == 0


# ---- its own calls, answered beside the job in hand -------------------------------------------------------------

def post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_express_cover_and_tokens_are_answered_while_a_job_holds_the_worker(lake):
    import distillation_service as ds
    d = lake(1259)
    health = ds.Health(d.base)

    class Busy:                                               # a job in hand that does not end
        connected, current, done_count, store = True, {"id": "job:x", "stage": "narrate"}, 0, d.base
    health.svc = Busy()
    held = threading.Event()
    threading.Thread(target=held.wait, daemon=True).start()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = ds.serve_health(health, port)
    base = f"http://127.0.0.1:{port}"
    try:
        t0 = time.time()
        status, a = post(base, "/express", {"session": SESSION, "budget": 20000, "mode": "recent"})
        assert status == 200 and a["tokens_returned"] <= 20000 and time.time() - t0 < 20
        status, r = post(base, "/express", {"session": SESSION, "budget": 8000, "mode": "rank_target", "build_rank": 64,
                                            "start": 100, "end": 900})
        assert status == 200 and r["build_rank"] == 64 and r["window"] == [100, 900] and r["cover"][-1]["rank"] < 64
        status, c = post(base, "/cover", {"n": 1259, "budget": 20001, "mode": "uniform"})
        assert status == 200 and c["slots"] == 20001 // express.estimate_for("uniform")
        assert c.get("block_estimate") == express.BLOCK_ESTIMATE
        status, c2 = post(base, "/cover", {"session": SESSION, "budget": 20001, "mode": "uniform"})
        assert status == 200 and c2["cover"] == c["cover"]
        status, t_ = post(base, "/tokens", {"texts": ["one two three", ""]})
        assert status == 200 and t_["tokens"] == [express.tokens("one two three"), express.tokens("")]
        status, e = post(base, "/express", {"run": "run_nope", "budget": 3000})
        assert (status, e["error"]) == (404, "no_run")
    finally:
        held.set()
        server.shutdown()


# ---- live: outcomes 1–3 on a real store -------------------------------------------------------------------------

LIVE = os.environ.get("DT_EXPRESS_LIVE", "").rstrip("/")
SESSIONS = [s for s in os.environ.get("DT_EXPRESS_SESSIONS", "").split(",") if s]


@pytest.mark.skipif(not LIVE or not SESSIONS, reason="DT_EXPRESS_LIVE and DT_EXPRESS_SESSIONS name a store to read")
@pytest.mark.parametrize("session", SESSIONS)
def test_outcomes_on_a_real_store(session):
    assert os.environ.get("DT_EXPRESS_LIVE_OK") == "1", "set DT_EXPRESS_LIVE_OK=1 to run against a live store"
    reads = express.Reads(LIVE)
    failures = {}
    for budget in express_checks.BUDGETS:
        for mode, br in express_checks.READS:
            status, a = post(LIVE, "/express", {"session": session, "budget": budget, "mode": mode, "build_rank": br})
            assert status == 200, a
            bad = express_checks.check(a, budget, mode, reads, br)
            if bad:
                failures[(budget, mode, br)] = bad
    assert not failures, failures


