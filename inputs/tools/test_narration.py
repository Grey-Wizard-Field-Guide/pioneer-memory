"""The narrator's pull functions: one beat per position, whatever made it.

Offline: a LOCAL LanceDB directory, rows written by hand. No S3, no model.

    cd inputs/tools && uv run --with lancedb==0.37.1 --with pytest==9.1.1 python -m pytest test_narration.py -q
"""
from __future__ import annotations

import lancedb
import pytest

import narration as N
from schema import DigestRun, NarrativeRun, NarrativeSummary, SessionCache

S = "sess-a"
QWEN, DEEP, ORPHAN = "eaec5623e8c89337", "60e85f432c9c74dd", "ffffffffffffffff"
MADE = {QWEN: "2026-09-10T00:00:00+00:00", DEEP: "2026-09-26T00:00:00+00:00"}


def beat(fp: str, seq: int, text: str, session: str = S, last_seq: int | None = None) -> dict:
    return {"id": f"narr:{session}/{fp}/{seq:06d}", "session": session, "fingerprint": fp, "seq": seq,
            "text": text, "ts": "", "first_seq": seq * 2,
            "last_seq": seq * 2 + 1 if last_seq is None else last_seq}


def recipe(fp: str, created: str, role: str = "narrate") -> dict:
    return {"fingerprint": fp, "role": role, "model": "m", "mode": "lowthink", "temp": 0.0, "view": "signal",
            "prompt": "p", "code_version": "1", "created": created}


def tile(run: str, rank: int, seq: int, text: str, tid: str | None = None) -> dict:
    return {"id": tid or f"tile:{run}/{rank}/{seq}", "session": S, "run_id": run, "narration_fp": "",
            "rollup_fp": "r", "rank": rank, "seq": seq, "lo": seq * rank, "hi": (seq + 1) * rank - 1,
            "text": text, "children": [], "ts": ""}


# ---- status -----------------------------------------------------------------------------------
@pytest.mark.parametrize("text,want", [
    ("", N.MISSED), ("   \n", N.MISSED), ("(no output)", N.MISSED), ("  (no output)\n", N.MISSED),
    ("(interrupted — nothing to narrate)", N.MISSED), (N.GAP, N.MISSED),
    ("The user asked.", N.PASSING), ("(no output) and more", N.PASSING), ("(interrupted)", N.PASSING),
])
def test_status_is_decided_from_the_text_alone(text, want):
    assert N.status(text) == want


# ---- one position -----------------------------------------------------------------------------
def test_qwen_passing_and_deepseek_passing_gives_deepseeks():
    got = N.resolve([beat(QWEN, 5, "old"), beat(DEEP, 5, "new")], MADE)
    assert got["fingerprint"] == DEEP and got["status"] == N.PASSING and got["text"] == "new"


def test_qwen_passing_and_deepseek_missed_gives_qwens():
    got = N.resolve([beat(QWEN, 5, "old"), beat(DEEP, 5, "(no output)")], MADE)
    assert got["fingerprint"] == QWEN and got["status"] == N.PASSING


def test_both_missed_gives_deepseeks_marked_missed():
    got = N.resolve([beat(QWEN, 5, "(interrupted — nothing to narrate)"), beat(DEEP, 5, "")], MADE)
    assert got["fingerprint"] == DEEP and got["status"] == N.MISSED


def test_the_order_of_the_rows_does_not_matter():
    a, b = beat(QWEN, 5, "old"), beat(DEEP, 5, "new")
    assert N.resolve([a, b], MADE)["id"] == N.resolve([b, a], MADE)["id"]


def test_a_fingerprint_with_no_record_counts_as_oldest():
    got = N.resolve([beat(ORPHAN, 5, "orphan"), beat(QWEN, 5, "old")], MADE)
    assert got["fingerprint"] == QWEN


def test_equal_created_goes_to_the_greater_fingerprint():
    tie = {QWEN: "2026-09-10", DEEP: "2026-09-10"}
    assert N.resolve([beat(DEEP, 5, "a"), beat(QWEN, 5, "b")], tie)["fingerprint"] == max(QWEN, DEEP)
    # two orphans: both oldest, so the greater fingerprint
    assert N.resolve([beat("0000", 5, "a"), beat("ffff", 5, "b")], {})["fingerprint"] == "ffff"


def test_rows_are_made_one_per_id_first_and_the_last_read_wins():
    got = N.resolve([beat(QWEN, 5, "first"), beat(QWEN, 5, "second")], MADE)
    assert got["text"] == "second"
    # a later missed row at the same id replaces a passing one: the position is then missed
    got = N.resolve([beat(QWEN, 5, "first"), beat(QWEN, 5, "(no output)")], MADE)
    assert got["status"] == N.MISSED


def test_no_rows_is_none():
    assert N.resolve([], MADE) is None


def test_the_row_comes_back_untouched_with_status_added():
    row = beat(QWEN, 5, "  text with its spaces  ")
    got = N.resolve([row], MADE)
    assert {k: v for k, v in got.items() if k != "status"} == row


# ---- the store side ---------------------------------------------------------------------------
@pytest.fixture
def db(tmp_path):
    d = lancedb.connect(str(tmp_path / "lance"))
    d.create_table("narrative_run", schema=NarrativeRun).add(
        [recipe(QWEN, MADE[QWEN]), recipe(DEEP, MADE[DEEP], role="narrator")])
    rows = [beat(QWEN, i, f"qwen {i}") for i in range(10)]
    rows[3]["text"] = "(interrupted — nothing to narrate)"
    rows += [beat(DEEP, 7, "deep 7"), beat(DEEP, 8, "(no output)"), beat(DEEP, 10, "deep 10", last_seq=40)]
    rows += [beat(QWEN, 0, "other session", session="sess-b")]
    d.create_table("session_cache", schema=SessionCache).add(rows)
    d.create_table("digest_run", schema=DigestRun).add([
        {"run_id": "run_old", "session": S, "narration_fp": QWEN, "created": "2026-09-01"},
        {"run_id": "run_new", "session": S, "narration_fp": DEEP, "created": "2026-09-20"},
        {"run_id": "run_b", "session": "sess-b", "narration_fp": QWEN, "created": "2026-09-05"}])
    d.create_table("narrative_summary", schema=NarrativeSummary).add([
        tile("run_new", 4, 0, "t0"), tile("run_new", 4, 1, "(no output)"), tile("run_new", 16, 0, "t16"),
        tile("run_old", 4, 0, "old t0")])
    N._ORDER.clear()
    return d


def test_beats_over_gives_one_beat_per_position_in_order(db):
    got = N.beats_over(db, S, 0, 11)
    assert [b["seq"] for b in got] == list(range(11))
    by = {b["seq"]: b for b in got}
    assert by[7]["fingerprint"] == DEEP and by[7]["text"] == "deep 7"
    assert by[8]["fingerprint"] == QWEN and by[8]["status"] == N.PASSING     # deepseek missed there
    assert by[3]["status"] == N.MISSED
    assert by[10]["fingerprint"] == DEEP
    assert all(b["session"] == S for b in got)


def test_beats_over_is_half_open(db):
    assert [b["seq"] for b in N.beats_over(db, S, 7, 9)] == [7, 8]


def test_beats_at_and_beat_at(db):
    got = N.beats_at(db, S, [0, 7, 99])
    assert set(got) == {0, 7} and got[7]["fingerprint"] == DEEP
    assert N.beat_at(db, S, 99) is None
    assert N.beat_at(db, S, 8)["text"] == "qwen 8"


def test_beats_over_recipe_filters_by_provenance_then_the_same_rule(db):
    got = N.beats_over_recipe(db, S, DEEP, 0, 20)
    assert [(b["seq"], b["status"]) for b in got] == [(7, N.PASSING), (8, N.MISSED), (10, N.PASSING)]
    assert [b["seq"] for b in N.beats_over_recipe(db, S, QWEN, 0, 20)] == list(range(10))


def test_positions_and_extent_count_every_position_whatever_made_it(db):
    assert N.positions(db, S) == set(range(11))
    assert N.extent(db, S) == {"positions": 11, "satisfied": 10, "narrated_to": 40}
    assert N.extent(db, "nobody") == {"positions": 0, "satisfied": 0, "narrated_to": -1}


def test_a_new_provenance_record_is_read_when_a_row_names_it(db):
    assert N.beat_at(db, S, 7)["fingerprint"] == DEEP
    newer = "aaaaaaaaaaaaaaaa"
    db.open_table("narrative_run").add([recipe(newer, "2026-09-30T00:00:00+00:00", role="narrator")])
    db.open_table("session_cache").add([beat(newer, 7, "newest 7")])
    assert N.beat_at(db, S, 7)["fingerprint"] == newer


def test_tiles_are_found_by_run_rank_and_index(db):
    assert N.tile_at(db, "run_new", 4, 0)["text"] == "t0"
    assert N.tile_at(db, "run_new", 4, 1)["status"] == N.MISSED
    assert N.tile_at(db, "run_new", 4, 9) is None
    got = N.tiles_at(db, "run_new", [(4, 0), (16, 0), (64, 0)])
    assert set(got) == {(4, 0), (16, 0)} and got[(16, 0)]["status"] == N.PASSING
    assert N.tile_at(db, "run_old", 4, 0)["text"] == "old t0"


def test_newest_run_is_the_latest_created_whatever_began_it(db):
    assert N.newest_run(db, S)["run_id"] == "run_new"
    assert N.newest_run(db, "sess-b")["run_id"] == "run_b"
    assert N.newest_run(db, "nobody") is None


def test_a_quote_is_refused_at_the_door(db):
    with pytest.raises(ValueError):
        N.beats_over(db, "x' OR '1'='1", 0, 5)


def test_an_empty_store_answers_empty(tmp_path):
    d = lancedb.connect(str(tmp_path / "empty"))
    assert N.beats_over(d, S, 0, 5) == [] and N.positions(d, S) == set()
    assert N.tiles_at(d, "r", [(4, 0)]) == {} and N.newest_run(d, S) is None
