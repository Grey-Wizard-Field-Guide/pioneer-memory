"""Unit tests for DT_FLAG_MEM_RESILIENCE Stage 1 & Stage 3 Python rules (hot_buffer.py + dofm.py)."""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path
from unittest import mock

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import dofm  # noqa: E402
import hot_buffer as hb  # noqa: E402


def _buf_row(
    *,
    iid: str,
    node_id: str = "object:narration:s/000000",
    ready: bool = False,
    deleted: bool = False,
    status: str = hb.PASSING,
    reason: str | None = None,
    text: str = "valid beat text",
    category: str = "object",
    object_kind: str | None = "beat",
    block_id: str | None = "narration:s/000000",
    beat: dict | None = None,
) -> dict:
    if beat is None and object_kind == "beat":
        beat = {
            "id": block_id,
            "session": "s",
            "fingerprint": "fp",
            "seq": 0,
            "text": text,
            "ts": "2026-12-01T00:00:00Z",
            "first_seq": 0,
            "last_seq": 1,
            "run_id": "r1",
        }
    return {
        "instance_id": iid,
        "node_id": node_id,
        "ready": ready,
        "deleted": deleted,
        "status": status,
        "reason": reason,
        "category": category,
        "object_kind": object_kind,
        "block_id": block_id,
        "text": text,
        "beat": beat,
        "tile": None,
    }


def test_winner_ready_only_ignores_unready_rows():
    unready = _buf_row(iid="01900000-0000-7000-8000-000000000002", ready=False, text="placed only")
    assert hb.winner([unready], include_placed=False) is None
    assert hb.winner([unready], include_placed=True)["instance_id"] == unready["instance_id"]


def test_winner_include_placed_newer_deleted_beats_older_placed_passing():
    placed = _buf_row(iid="01900000-0000-7000-8000-000000000001", ready=False, status=hb.PASSING)
    deleted = _buf_row(iid="01900000-0000-7000-8000-000000000002", ready=True, deleted=True, status=hb.PASSING)
    w = hb.winner([placed, deleted], include_placed=True)
    assert w is not None and w["deleted"] is True and w["instance_id"] == deleted["instance_id"]


def test_winner_include_placed_newer_placed_passing_beats_older_ready_missed():
    missed = _buf_row(
        iid="01900000-0000-7000-8000-000000000001",
        ready=True,
        status=hb.MISSED,
        reason=dofm.REASON_EMPTY,
        text=dofm.NO_OUTPUT,
    )
    placed = _buf_row(
        iid="01900000-0000-7000-8000-000000000002",
        ready=False,
        status=hb.PASSING,
        text="recovered narration",
    )
    assert hb.winner([missed, placed], include_placed=False)["instance_id"] == missed["instance_id"]
    w = hb.winner([missed, placed], include_placed=True)
    assert w is not None and w["status"] == hb.PASSING and w["instance_id"] == placed["instance_id"]


def test_winner_include_placed_skips_malformed_unready_row():
    malformed_empty = _buf_row(iid="01900000-0000-7000-8000-000000000002", ready=False, text="   ")
    malformed_reason = _buf_row(
        iid="01900000-0000-7000-8000-000000000003", ready=False, text="ok", reason="bad"
    )
    malformed_block = _buf_row(
        iid="01900000-0000-7000-8000-000000000004",
        ready=False,
        text="ok",
        beat={"id": "mismatch", "text": "ok"},
    )
    assert not hb.is_placed_complete(malformed_empty)
    assert not hb.is_placed_complete(malformed_reason)
    assert not hb.is_placed_complete(malformed_block)
    assert hb.winner([malformed_empty, malformed_reason, malformed_block], include_placed=True) is None


class _FakeExchanges:
    def __init__(self, exchanges: list[dict]):
        self._items = exchanges

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict:
        return self._items[idx]


def _bare_digest(*, resilient: bool, replies: list[str]) -> tuple[dofm.Digest, list[hb.Instance], list[dict], list[dict]]:
    """Build a minimal Digest instance without hitting LanceDB or real LLMs."""
    dg = object.__new__(dofm.Digest)
    dg.db = None
    dg.session = "sess-1"
    dg.run_id = "run_test123"
    dg.resilient = resilient
    dg.nfp = "nfp1"
    dg.nprompt = "sys"
    dg.ncfg = {"model": "test-narrator", "max": 512}
    dg.rollups = {4: "rfp4", "default": "rfpdef"}
    dg.rprompt = {"rfp4": "rsys4", "rfpdef": "rsysdef"}
    dg.rcfg = {"rfp4": {"model": "test-sum", "max": 512}, "rfpdef": {"model": "test-sum", "max": 512}}
    dg.embedder = None
    dg.embed_setup = ""
    dg.exch = _FakeExchanges(
        [{"text": f"User: question {i}\nAssistant: answer {i}", "first_seq": i * 2, "last_seq": i * 2 + 1, "ts": "2026-12-01T00:00:00Z"} for i in range(4)]
    )
    dg.N = 4
    dg.guard = Counter()
    dg.beats = {}
    dg.tiles = {}
    dg.beat_ids = {}
    dg.beat_seq = set()
    dg.beat_span = {}
    dg.tile_hi = {}
    dg.status = {}
    dg.held = {}
    dg.vectors = {}
    dg.no_vector = set()
    dg.building = set()
    dg.made = Counter()
    dg.cost = dofm.Cost()
    dg.wlock = mock.MagicMock()
    dg.wlock.__enter__ = mock.MagicMock(return_value=None)
    dg.wlock.__exit__ = mock.MagicMock(return_value=False)

    written_instances: list[hb.Instance] = []
    recorded_errors: list[dict] = []
    call_cfgs: list[dict] = []
    it = iter(replies)

    def _call(_user: str, _system: str, cfg: dict) -> str:
        dg.cost.called()
        call_cfgs.append(dict(cfg))
        return next(it)

    dg.call = _call
    dg._record_error = lambda **row: recorded_errors.append(row)
    return dg, written_instances, recorded_errors, call_cfgs


def test_dofm_resilient_places_without_embedder_and_retries_empty_beat():
    # Empty x 2 then valid -> Passing, 0 embedder calls, ready=False, 2 parse_error rows.
    dg, written, errors, _ = _bare_digest(resilient=True, replies=["", "   \n", "Concrete summary of exchange 0."])
    with mock.patch.object(hb, "write_instances", side_effect=lambda insts: written.extend(insts)):
        out = dg.build_beat(0)

    assert out == "Concrete summary of exchange 0."
    assert len(written) == 1
    inst = written[0]
    assert inst.status == hb.PASSING
    assert inst.ready is False
    assert inst.vectors == {}
    assert len(errors) == 2
    assert all(e["kind"] == "empty_output" and e["outcome"] == "retry" for e in errors)


def test_dofm_resilient_empty_beat_three_times_marks_missed_ready_true():
    dg, written, errors, _ = _bare_digest(resilient=True, replies=["", " ", "\t"])
    with mock.patch.object(hb, "write_instances", side_effect=lambda insts: written.extend(insts)):
        out = dg.build_beat(0)

    assert out == dofm.NO_OUTPUT
    assert len(written) == 1
    inst = written[0]
    assert inst.status == hb.MISSED
    assert inst.reason == dofm.REASON_EMPTY
    assert inst.ready is True
    assert len(errors) == 3
    assert [e["outcome"] for e in errors] == ["retry", "retry", "missed"]


def test_dofm_resilient_empty_tile_retries_with_growing_headroom():
    dg, written, errors, cfgs = _bare_digest(resilient=True, replies=["", "  ", "Clean rank-4 summary."])
    for i in range(4):
        dg.beats[i] = f"beat {i}"
        dg.beat_ids[i] = dofm.beat_id(dg.session, i)
        dg.beat_seq.add(i)
        dg.status[(0, i)] = hb.PASSING

    with mock.patch.object(hb, "write_instances", side_effect=lambda insts: written.extend(insts)):
        out = dg.build_tile(4, 0)

    assert out == "Clean rank-4 summary."
    assert len(cfgs) == 3
    assert cfgs[0]["max"] < cfgs[1]["max"] < cfgs[2]["max"]
    assert len(errors) == 2
    assert written[0].ready is False
    assert written[0].vectors == {}
    # Placeholder central=0.0 on parent_of edges when Stage 1 places without embedder.
    assert all(e.central == 0.0 for e in written[0].edges)


def test_dofm_flag_off_does_not_retry_empty_beat():
    dg, written, errors, cfgs = _bare_digest(resilient=False, replies=[""])
    with mock.patch.object(hb, "write_instances", side_effect=lambda insts: written.extend(insts)):
        out = dg.build_beat(0)

    assert out == dofm.NO_OUTPUT
    assert len(cfgs) == 1
    assert errors == []
    assert written[0].status == hb.MISSED
    assert written[0].ready is True


def test_builder_http_guards_and_health_session_strip(monkeypatch):
    import http.client
    import json
    import types
    import distillation_service as ds

    h = ds.Health("http://127.0.0.1:1")
    h.svc = types.SimpleNamespace(
        connected=True,
        store="http://127.0.0.1:1",
        current={"id": "job:abc123", "stage": "narrate", "session": "private-session-id", "since": "2026-01-01T00:00:00+00:00"},
        done_count=2,
    )
    monkeypatch.setattr(ds, "models_health", lambda: {})
    srv = ds.serve_health(h, 0, "127.0.0.1")
    port = srv.server_port

    def raw_req(method: str, path: str, headers: dict[str, str], body: bytes = b"") -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest(method, path, skip_host=True)
            for k, v in headers.items():
                conn.putheader(k, v)
            if body or method == "POST":
                conn.putheader("Content-Length", str(len(body)))
            conn.endheaders(body)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, (json.loads(data) if data else {})
        finally:
            conn.close()

    try:
        # 1. GET /health with valid loopback Host returns 200 and omits "session" from current.
        st, body = raw_req("GET", "/health", {"Host": f"127.0.0.1:{port}"})
        assert st == 200 and body["ok"] is True
        assert body["current"]["id"] == "job:abc123"
        assert body["current"]["stage"] == "narrate"
        assert "session" not in body["current"]

        # 2. Spoofed Host (DNS rebinding) rejected on both GET and POST.
        st, body = raw_req("GET", "/health", {"Host": f"evil.example:{port}"})
        assert st == 403 and body["error"] == "forbidden_host"
        st, body = raw_req(
            "POST",
            "/tokens",
            {"Host": f"evil.example:{port}", "Content-Type": "application/json"},
            b'{"text":"hi"}',
        )
        assert st == 403 and body["error"] == "forbidden_host"

        # 3. Cross-site Sec-Fetch-Site and cross-origin Origin rejected on POST.
        st, body = raw_req(
            "POST",
            "/tokens",
            {"Host": f"127.0.0.1:{port}", "Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"},
            b'{"text":"hi"}',
        )
        assert st == 403 and body["error"] == "cross_site_request"

        st, body = raw_req(
            "POST",
            "/tokens",
            {"Host": f"127.0.0.1:{port}", "Origin": "https://evil.example", "Content-Type": "application/json"},
            b'{"text":"hi"}',
        )
        assert st == 403 and body["error"] == "forbidden_origin"

        # 4. Non-JSON Content-Type rejected on POST (415).
        st, body = raw_req(
            "POST",
            "/tokens",
            {"Host": f"127.0.0.1:{port}", "Content-Type": "text/plain"},
            b'{"text":"hi"}',
        )
        assert st == 415 and body["error"] == "unsupported_content_type"

        # 5. Oversized body rejected on POST (413).
        monkeypatch.setenv("DT_BUILDER_MAX_BODY_BYTES", "32")
        st, body = raw_req(
            "POST",
            "/tokens",
            {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
            b'{"text":"' + b"a" * 64 + b'"}',
        )
        assert st == 413 and body["error"] == "payload_too_large"
        monkeypatch.delenv("DT_BUILDER_MAX_BODY_BYTES", raising=False)

        # 6. Valid loopback JSON POST succeeds (200).
        st, body = raw_req(
            "POST",
            "/tokens",
            {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
            b'{"text":"hello world"}',
        )
        assert st == 200 and isinstance(body.get("tokens"), int) and body["tokens"] >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_builder_harden_process_disables_dumpable():
    import ctypes
    import sys
    if not sys.platform.startswith("linux"):
        return
    import distillation_service as ds

    ds.harden_process()
    libc = ctypes.CDLL(None)
    assert libc.prctl(3, 0, 0, 0, 0) == 0, "PR_GET_DUMPABLE must be 0 after harden_process()"
