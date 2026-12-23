"""Rank target under its unconditional gradient rules, held by its own checker,
`express_checks_rank_target.check`, and by nothing of Recent's or Uniform's.

Offline: the stand-in Datalake Service of test_express.py over conversations shaped like real ones — blocks
sized around typical stored averages (an exchange about 88 tokens, a summary of four 118, of sixteen 373, of sixty-four
427, of 256 361, each varying), the newest summaries not built yet, summaries missing or partial in the middle, a
missed exchange, and very short ones — read at builds 4, 16 and 64, sizes 1,500 to 40,000, whole and over a range.

    cd inputs/tools && uv run --offline --no-project --with lancedb==0.37.1 --with pylance==10.0.0 \\
        --with pyarrow==25.0.1 --with tiktoken==0.13.0 --with pytest==9.1.1 python -m pytest test_rank_target.py -q
"""
from __future__ import annotations

import random
import re

import pytest

import dofm
import express
import express_checks
import express_checks_rank_target as rt
from test_express import RUN, SESSION, Datalake

SIZES = (1500, 3000, 7000, 12000, 20000, 40000)
BUILDS = (4, 16, 64)
#: Typical average tokens of a stored block by rank (see express.BLOCK_ESTIMATE).
AVERAGE = {0: 88, 4: 118, 16: 373, 64: 427, 256: 361, 1024: 361}
WORDS = ("store read rank block gradient summary exchange window room level newest oldest the a of to and in "
         "viewer service flag release test build skeleton fill estimate token cover stretch").split()


def conversation(n: int, seed: int = 7, not_built_newest: bool = True, missing=(), partial=(), missed=()) -> dict:
    """An n-exchange run shaped like a real one: `{(rank, index): row}`. `not_built_newest`: the newest summary of
    each rank above 16 is not built yet (narration is behind); `missing` blocks are not built at all."""
    rnd = random.Random(seed)

    def text(rank):
        k = max(3, int(AVERAGE[rank] * rnd.uniform(0.5, 1.5)))
        return " ".join(rnd.choice(WORDS) for _ in range(k))
    rows = {}
    for i in range(n):
        rows[(0, i)] = {"rank": 0, "index": i, "id": f"narr:{SESSION}/{i:06d}", "lo": i, "hi": i, "text": text(0),
                        "state": "complete"}
    r = dofm.FANIN
    while r <= n:
        last = n // r - 1
        for k in range(n // r):
            if not_built_newest and r > 16 and k == last:
                continue
            rows[(r, k)] = {"rank": r, "index": k, "id": express.tile_id(RUN, r, k), "lo": k * r,
                            "hi": (k + 1) * r - 1, "text": text(r), "state": "complete"}
        r *= dofm.FANIN
    for b in missing:
        rows.pop(b, None)
    for b in partial:
        rows[b]["state"] = "partial"
    for b in missed:
        rows[b]["state"], rows[b]["text"] = "missed", "(no output)"
    return rows


#: The conversations: a long synthetic session (1,883 exchanges), one with gaps (summaries missing and
#: partial, a missed exchange under a missing summary of four), a missed exchange under a complete summary, and very
#: short ones.
CONVERSATIONS = {
    "long": (1883, {}),
    "gaps": (1733, {"missing": [(64, 5), (16, 40), (16, 41), (4, 300), (256, 2)], "partial": [(64, 12), (16, 90)],
                    "missed": [(0, 1201)]}),
    "missed": (900, {"missed": [(0, 850), (0, 851)], "missing": [(4, 212)]}),
    "short": (48, {}),
    "tiny": (3, {}),
}


@pytest.fixture(scope="module")
def lakes():
    made = {name: Datalake(conversation(n, **kw), n) for name, (n, kw) in CONVERSATIONS.items()}
    yield made
    for d in made.values():
        d.stop()


def seq(a) -> list[int]:
    return [c["rank"] for c in a["cover"]]


@pytest.mark.parametrize("name", list(CONVERSATIONS))
@pytest.mark.parametrize("br", BUILDS)
@pytest.mark.parametrize("ranged", [False, True])
def test_every_read_keeps_the_five_rules(lakes, name, br, ranged):
    d = lakes[name]
    n = d.n
    kw = {"start": n // 4, "end": 3 * n // 4} if ranged and n >= 8 else {}
    for budget in SIZES:
        a = express.express(d.reads(), session=SESSION, budget=budget, mode="rank_target", build_rank=br, **kw)
        assert rt.check(a, budget, d.reads(), br) == [], (name, br, kw, budget, seq(a))
        # and express_checks routes Rank target to its own checker with the flag on
        assert express_checks.check(a, budget, "rank_target", d.reads(), br) == []
        assert max(seq(a)) <= br


def test_ux_supervisor_shaped_r64_at_7000_is_a_gradient_under_the_ceiling(lakes):
    d = lakes["long"]
    a = express.express(d.reads(), session=SESSION, budget=7000, mode="rank_target", build_rank=64)
    ranks = seq(a)
    assert max(ranks) <= 64 and ranks[-1] == 0                    # nothing above 64; the newest end the finest
    lv = [express.level(r) for r in ranks]
    assert all(o - nw in (0, 1) for o, nw in zip(lv, lv[1:]))     # from the newest back: same or one coarser
    assert a["tokens_returned"] <= 7000


def test_builds_4_16_64_differ(lakes):
    d = lakes["long"]
    got = {br: seq(express.express(d.reads(), session=SESSION, budget=20000, mode="rank_target", build_rank=br))
           for br in BUILDS}
    assert got[4] != got[16] != got[64] and max(got[4]) <= 4 and max(got[16]) <= 16


def test_a_range_is_not_collapsed_to_exchanges(lakes):
    d = lakes["long"]
    a = express.express(d.reads(), session=SESSION, budget=7000, mode="rank_target", build_rank=64, start=470,
                        end=1412)
    assert rt.check(a, 7000, d.reads(), 64) == []
    assert sum(1 for r in seq(a) if r == 0) < 20 and max(seq(a)) == 64


def test_more_room_goes_to_more_resolution(lakes):
    d = lakes["missed"]
    small = express.express(d.reads(), session=SESSION, budget=12000, mode="rank_target", build_rank=64)
    big = express.express(d.reads(), session=SESSION, budget=40000, mode="rank_target", build_rank=64)
    assert len(big["cover"]) > len(small["cover"]) and not big["truncated"]
    assert rt.check(big, 40000, d.reads(), 64) == []


def test_a_block_that_cannot_be_opened_does_not_stop_the_fill(lakes):
    d = lakes["missed"]                                           # the r4 over exchanges 848-851 has missed children
    a = express.express(d.reads(), session=SESSION, budget=40000, mode="rank_target", build_rank=16)
    assert (4, 212) not in [(c["rank"], c["index"]) for c in a["cover"]]
    assert sum(1 for r in seq(a) if r == 0) > 8                   # older exchanges were opened past it
    assert rt.check(a, 40000, d.reads(), 16) == []


def test_missing_summaries_are_stepped_around(lakes):
    d = lakes["gaps"]
    a = express.express(d.reads(), session=SESSION, budget=7000, mode="rank_target", build_rank=64)
    keys = [(c["rank"], c["index"]) for c in a["cover"]]
    assert (64, 5) not in keys and (64, 12) not in keys
    assert any(x["rank"] == 64 and x["index"] in (5, 12) for x in a["stepped_around"])
    assert rt.check(a, 7000, d.reads(), 64) == []


def test_a_read_that_does_not_fit_is_cut_with_a_warning_not_an_error(lakes):
    d = lakes["long"]
    a = express.express(d.reads(), session=SESSION, budget=1500, mode="rank_target", build_rank=4)
    assert a["truncated"] and "error" not in a
    assert len(a["warnings"]) == 1 and re.fullmatch(r"Output truncated, increase token count to \d{1,3}(,\d{3})+ to fit",
                                                    a["warnings"][0]), a["warnings"]
    assert a["tokens_returned"] <= 1500 and a["cover"][-1]["hi"] == d.n - 1   # the newest kept
    assert rt.check(a, 1500, d.reads(), 4) == []


def test_a_read_that_fits_has_no_warning(lakes):
    d = lakes["short"]
    a = express.express(d.reads(), session=SESSION, budget=40000, mode="rank_target", build_rank=64)
    assert not a["truncated"] and a["warnings"] == []
    assert seq(a) == [0] * 48                                    # all the room: every exchange word for word


def test_the_cover_call_goes_through_the_seam():
    c = express.cover(1883, 7000, "rank_target", build_rank=64)
    assert max(b["rank"] for b in c["cover"]) <= 64


# ---- the checker catches what the rules forbid -------------------------------------------------------------------

def _answer(d, br, budget):
    return express.express(d.reads(), session=SESSION, budget=budget, mode="rank_target", build_rank=br)


def _rebuild(d, a, blocks):
    """An answer laid as `blocks` (rank, index), its text and counts as express would give them."""
    found = express.Blocks(lambda w: d.reads().run_blocks(run=RUN, blocks=w)[1] if w else {})
    found.get(blocks)
    rows = [found.rows[b] for b in blocks]
    cover, pos, parts = [], 0, []
    for k, r in enumerate(rows):
        if k:
            pos += len(express.SEP)
        lo, hi = express.lo_hi(r["rank"], r["index"], d.n)
        cover.append({"rank": r["rank"], "index": r["index"], "lo": lo, "hi": hi, "id": r["id"], "state": r["state"],
                      "tokens": r["_tok"] + (express.sep_tokens() if k else 0), "start": pos})
        parts.append(r["text"])
        pos += len(r["text"])
    return dict(a, cover=cover, text=express.SEP.join(parts), tokens_returned=sum(c["tokens"] for c in cover),
                truncated=False, cut_to_size=False, warnings=[])


def test_the_checker_catches_a_block_above_the_ceiling_and_a_step(lakes):
    d = lakes["short"]                                           # 48 exchanges, no r64
    a = _answer(d, 4, 40000)
    wrong = _rebuild(d, a, [(16, 0), (16, 1)] + [(0, i) for i in range(32, 48)])
    bad = rt.check(wrong, 40000, d.reads(), 4)
    assert any(x.startswith("(1)") for x in bad) and any(x.startswith("(3)") for x in bad)


def test_the_checker_catches_finer_going_back_and_stopping_short(lakes):
    d = lakes["short"]
    a = _answer(d, 16, 40000)
    wrong = _rebuild(d, a, [(0, i) for i in range(16)] + [(16, 1), (16, 2)])
    bad = rt.check(wrong, 40000, d.reads(), 16)
    assert any(x.startswith("(3)") for x in bad) and any(x.startswith("(2)") for x in bad)


def test_the_checker_catches_a_hole_and_a_cut_without_warning(lakes):
    d = lakes["short"]
    a = _answer(d, 16, 40000)
    holed = _rebuild(d, a, [(16, 0), (16, 2)])
    assert any(x.startswith("(4)") for x in rt.check(holed, 40000, d.reads(), 16))
    cut = dict(_rebuild(d, a, [(16, 1), (16, 2)]), truncated=True)
    bad = rt.check(cut, 40000, d.reads(), 16)
    assert any("no warning" in x for x in bad) and any("within the" in x for x in bad)


def test_rank_target_runs_gradient_rules_unconditionally(lakes, monkeypatch):
    for val in (None, "", "0", "false"):
        if val is None:
            monkeypatch.delenv("DT_FLAG_RANK_TARGET_RULES", raising=False)
        else:
            monkeypatch.setenv("DT_FLAG_RANK_TARGET_RULES", val)
        assert express.rank_target_rules() is express.RankTargetGradient
        a = _answer(lakes["long"], 64, 7000)
        assert isinstance(a["warnings"], list)
        assert "base" in a["skeleton"]
        assert max(seq(a)) <= 64
        assert rt.check(a, 7000, lakes["long"].reads(), 64) == []
    assert not hasattr(express, "RankTargetBefore")


def test_tight_budget_r4_213_beats_never_exceeds_build_rank_and_warns():
    # Regression matching a 213-beat session with build_rank=4 and tight budget=7500:
    # must never place r16/r64 blocks above the r4 ceiling or collapse half the session to raw.
    rows = conversation(213, seed=19, not_built_newest=False)
    for k, row in rows.items():
        if k[0] == 4:
            row["text"] = " ".join(["summary"] * 220)   # 53 r4 tiles * ~220 tok > 7500 ceiling
    d = Datalake(rows, 213)
    try:
        a = express.express(d.reads(), session=SESSION, budget=7500, mode="rank_target", build_rank=4)
        ranks = seq(a)
        assert ranks and max(ranks) <= 4, ranks
        assert a["tokens_returned"] <= 7500
        assert a["truncated"] is True
        assert isinstance(a["warnings"], list) and len(a["warnings"]) == 1
        assert "base" in a["skeleton"] and a["skeleton"]["base"] == 4
        assert a["cover"][-1]["hi"] == 212
        assert rt.check(a, 7500, d.reads(), 4) == []
    finally:
        d.stop()
