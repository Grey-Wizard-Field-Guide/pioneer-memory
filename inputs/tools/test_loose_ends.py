"""The loose-ends checks' rules, offline: no store, no model.

    cd inputs/tools && uv run --offline --no-project --with lancedb==0.37.1 --with pylance==10.0.0 \\
        --with pyarrow==25.0.1 --with tiktoken==0.13.0 --with pytest==9.1.1 python -m pytest test_loose_ends.py -q

The end-to-end proof (four loose ends found by the next run and put right through the Hot Buffer) is
`checks/loose_ends.py`; this is the rules it stands on.
"""
from __future__ import annotations

import json
import pathlib

import loose_ends as le
import narrate
import title_generator as tg

FIXTURE = pathlib.Path(__file__).resolve().parent / "fixtures" / "narratable.json"


def test_narratable_is_what_render_gives_a_line_on_the_shared_fixture():
    # the store's count (store::narratable, Rust) is tested on the same file: one rule, two sides
    for row in json.loads(FIXTURE.read_text()):
        assert narrate.narratable(row, tools=True) is row["narratable"], row


def test_a_tool_call_counts_only_in_the_signal_view():
    assert narrate.narratable({"role": "assistant", "kind": "tool_call", "text": "x"}, tools=True)
    assert not narrate.narratable({"role": "assistant", "kind": "tool_call", "text": "x"}, tools=False)


def test_growth_before_the_cause_was_stopped_is_old_and_after_is_not():
    assert narrate.is_old("2026-10-12T21:00:00Z")
    assert narrate.is_old("2026-10-13T02:56:59+00:00")
    assert not narrate.is_old("2026-10-13T02:57:01Z")
    assert narrate.is_old(None), "a row with no clock is shown, not billed"
    assert narrate.is_old("not a time")


TOP = {"newest": "narration:s/000004", "text": "the cover text", "rank": 4, "run_id": "r", "blocks": 2}


def test_a_title_is_stale_when_its_block_moved_or_its_text_changed():
    made = {"top_tile_id": TOP["newest"], "top_text_hash": tg.text_hash(TOP["text"]), "created": "2026-10-13T05:00:00Z"}
    assert tg.stale(made, TOP, "2026-10-13T06:00:00Z") is None
    assert "moved" in tg.stale({**made, "top_tile_id": "narration:s/000003"}, TOP, None)
    assert "changed" in tg.stale(made, {**TOP, "text": "redone under the same id"}, None)
    assert tg.stale(None, TOP, None) == "no title yet"


def test_a_title_from_before_the_hash_is_remade_only_if_it_moved_since_the_cause_was_stopped():
    old = {"top_tile_id": TOP["newest"], "top_text_hash": None, "created": "2026-10-10T05:00:00Z"}
    assert tg.stale(old, TOP, "2026-10-11T00:00:00Z") is None, "moved, but before A went live: kept, hash recorded"
    assert tg.stale(old, TOP, "2026-10-13T08:00:00Z"), "moved after A went live: a block may have been redone"
    later = {**old, "created": "2026-10-13T09:00:00Z"}
    assert tg.stale(later, TOP, "2026-10-13T08:00:00Z") is None, "made after it last moved"


class FakeService(le.Service):
    def __init__(self, jobs=None):
        super().__init__("http://fake")
        self.asked, self._jobs = [], jobs or {}

    def ask(self, stage, session):
        self.asked.append((stage, session))
        if session == "refused-one":
            return {"state": "refused", "reason": "refused-one is sub-agent (no-distil): stored raw, not processed"}
        return {"state": "queued", "job": f"job:{stage}-{session}"}

    def job(self, job_id):
        return self._jobs.get(job_id, {})


def test_findings_become_the_usual_jobs_once_per_conversation_and_stage_and_old_ones_are_held(monkeypatch):
    monkeypatch.delenv("DT_RENARRATE_OLD", raising=False)
    svc = FakeService()
    f = [{"session": "a", "kind": le.GROWN, "old": False, "detail": ""},
         {"session": "a", "kind": le.NOT_NARRATED, "old": False, "detail": ""},
         {"session": "b", "kind": le.GROWN, "old": True, "detail": ""},
         {"session": "c", "kind": le.STALE_TITLE, "detail": ""},
         {"session": "d", "kind": le.UNREAD, "detail": ""},
         {"session": "refused-one", "kind": le.NOT_NARRATED, "detail": ""}]
    le.act(svc, f, find_only=False, defer_reads=True)
    assert svc.asked == [("narrate", "a"), ("title", "c"), ("narrate", "refused-one")]
    assert f[0]["job"] == f[1]["job"] == "job:narrate-a"
    assert f[2]["state"] == "held" and f[2]["reason"] == le.HELD
    assert f[4]["state"] == "queued" and f[4]["reason"] == "the next hourly read"
    assert f[5]["state"] == "refused"


def test_the_owners_yes_lifts_the_hold(monkeypatch):
    monkeypatch.setenv("DT_RENARRATE_OLD", "yes")
    svc = FakeService()
    f = [{"session": "b", "kind": le.GROWN, "old": True, "detail": ""}]
    le.act(svc, f, find_only=False, defer_reads=True)
    assert svc.asked == [("narrate", "b")] and f[0]["state"] == "queued"


def test_an_old_title_out_of_date_only_by_a_later_rule_is_held_with_its_own_reason(monkeypatch):
    monkeypatch.delenv("DT_RENARRATE_OLD", raising=False)
    svc = FakeService()
    f = [{"session": "t", "kind": le.STALE_TITLE, "old": True, "why_held": le.HELD_TITLE, "detail": ""}]
    le.act(svc, f, find_only=False, defer_reads=True)
    assert not svc.asked and f[0]["state"] == "held" and f[0]["reason"] == le.HELD_TITLE


def test_find_only_queues_nothing():
    svc = FakeService()
    f = [{"session": "a", "kind": le.NOT_NARRATED, "detail": ""}]
    le.act(svc, f, find_only=True, defer_reads=True)
    assert not svc.asked and f[0]["state"] == "found"


def test_the_open_list_clears_what_is_not_found_again_and_says_why_what_is_found_again_did_not_clear(tmp_path):
    svc = FakeService(jobs={"job:narrate-a": {"status": "done", "detail": "nothing written"}})
    first = [{"session": "a", "kind": le.NOT_NARRATED, "detail": "3 messages", "action": "narrate", "state": "queued",
              "job": "job:narrate-a"},
             {"session": "b", "kind": le.STALE_TITLE, "detail": "moved", "action": "title", "state": "queued",
              "job": "job:title-b"}]
    le.ledger(tmp_path, svc, ["a", "b"], first, "2026-10-13T03:00:00Z")
    again = [{"session": "a", "kind": le.NOT_NARRATED, "detail": "3 messages", "action": "narrate", "state": "queued",
              "job": "job:narrate-a2"}]
    out = le.ledger(tmp_path, svc, ["a", "b"], again, "2026-10-14T03:00:00Z")
    book = json.loads((tmp_path / "loose_ends" / "open.json").read_text())
    assert out == {"open": 1, "cleared": 1}
    e = book[f"a|{le.NOT_NARRATED}"]
    assert e["times"] == 2 and e["state"] == "not clearing" and "job:narrate-a ended done: nothing written" in e["reason"]
    assert again[0]["state"] == "not clearing"
    assert le.waiting_reads(tmp_path) == []


def test_a_conversation_not_checked_keeps_its_open_findings(tmp_path):
    svc = FakeService()
    le.ledger(tmp_path, svc, ["a"], [{"session": "a", "kind": le.UNREAD, "detail": "", "state": "queued"}], "t1")
    le.ledger(tmp_path, svc, ["z"], [], "t2")
    assert le.waiting_reads(tmp_path) == ["a"]
