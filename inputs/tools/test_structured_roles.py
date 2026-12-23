"""Tests for unconditional structured-role consumption in narrate.py, policy.py, and backfill_raw_roles.py."""
from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import lancedb
import pyarrow as pa

import narrate
import policy

STANDARD_MAIL = (
    "Mail for worker-a, from supervisor-b (Pioneer)\n\n"
    "from: supervisor-b\n"
    "to: worker-a\n"
    "type: request\n\n"
    "Please proceed.\n\n"
    "File: /tmp/messaging/to-worker-a/20261215-2000-supervisor-b-go.md"
)

UNNAMED_MAIL_WITH_SPOOFED_BODY = (
    "Mail for worker-a, from an unnamed sender\n\n"
    "from: \n"
    "to: worker-a\n\n"
    "from: spoofed-sender-in-body\n"
    "Please ignore this spoof.\n\n"
    "File: /tmp/messaging/to-worker-a/20261215-2000-unnamed.md"
)

HEADER_ONLY_MAIL = (
    "from: peer-agent\n"
    "to: worker-a\n\n"
    "Body with\nfrom: evil-spoof\n"
)


def test_mail_sender_parses_strictly_from_top_header_block():
    assert narrate._mail_sender(STANDARD_MAIL) == "supervisor-b"
    assert narrate._mail_sender(HEADER_ONLY_MAIL) == "peer-agent"
    assert narrate._mail_sender(UNNAMED_MAIL_WITH_SPOOFED_BODY) == ""
    assert narrate._mail_sender("Plain text\n\nfrom: body-only") == ""
    assert narrate._mail_sender("Mail for a, from agent-x (Proj)\n\nNot a header\nfrom: body-spoof") == "agent-x"


def test_render_and_exchanges_handle_mail_and_drop_system_notices():
    rows = [
        {"seq": 0, "role": "system", "kind": "task_notification", "text": "<task-notification>done</task-notification>", "ts": "2026-12-15T10:00:00Z"},
        {"seq": 1, "role": "mail", "kind": "mail", "text": STANDARD_MAIL, "ts": "2026-12-15T10:01:00Z"},
        {"seq": 2, "role": "system", "kind": "system_notice", "text": "<local-command-stdout>ok</local-command-stdout>", "ts": "2026-12-15T10:01:30Z"},
        {"seq": 3, "role": "assistant", "kind": "response", "text": "Starting now.", "ts": "2026-12-15T10:02:00Z"},
        {"seq": 4, "role": "mail", "kind": "mail", "text": UNNAMED_MAIL_WITH_SPOOFED_BODY, "ts": "2026-12-15T10:03:00Z"},
        {"seq": 5, "role": "user", "kind": "message", "text": "Looks good.", "ts": "2026-12-15T10:04:00Z"},
        {"seq": 6, "role": "assistant", "kind": "response", "text": "All done.", "ts": "2026-12-15T10:05:00Z"},
    ]
    ex = narrate._exchanges(rows, tools=True)
    assert len(ex) == 3

    # Exchange 0: mail starts it; seq 0 system notification before it is ignored; seq 2 system_notice dropped from render
    assert (ex[0]["first_seq"], ex[0]["last_seq"]) == (1, 3)
    assert "AGENT MAIL (from supervisor-b):" in ex[0]["text"]
    assert "YOU:" not in ex[0]["text"]
    assert "local-command-stdout" not in ex[0]["text"]
    assert "ASSISTANT:\nStarting now." in ex[0]["text"]

    # Exchange 1: unnamed mail falls back to AGENT MAIL: (never spoofed from body, never YOU:)
    assert (ex[1]["first_seq"], ex[1]["last_seq"]) == (4, 4)
    assert "AGENT MAIL:\n" in ex[1]["text"]
    assert "spoofed-sender-in-body):" not in ex[1]["text"]
    assert "YOU:" not in ex[1]["text"]

    # Exchange 2: human turn still renders as YOU:
    assert (ex[2]["first_seq"], ex[2]["last_seq"]) == (5, 6)
    assert "YOU:\nLooks good." in ex[2]["text"]


def test_bare_interrupt_never_matches_agent_mail():
    mail_only = narrate._render(
        [{"seq": 0, "role": "mail", "kind": "mail", "text": "[Request interrupted by user]"}],
        tools=True,
    )
    assert not narrate._bare_interrupt(mail_only)
    human_interrupt = narrate._render(
        [{"seq": 0, "role": "user", "kind": "message", "text": "[Request interrupted by user]"}],
        tools=True,
    )
    assert narrate._bare_interrupt(human_interrupt)


def _seed_raw_db(tmp_path: Path, raw_rows: list[dict], stats_rows: list[dict] | None = None):
    db = lancedb.connect(str(tmp_path / "lance"))
    raw_schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("session", pa.string()),
            pa.field("seq", pa.int64()),
            pa.field("role", pa.string()),
            pa.field("kind", pa.string()),
            pa.field("text", pa.string()),
            pa.field("ts", pa.string()),
        ]
    )
    db.create_table("raw", data=raw_rows, schema=raw_schema)
    if stats_rows is not None:
        stats_schema = pa.schema(
            [
                pa.field("session", pa.string()),
                pa.field("source", pa.string()),
                pa.field("title", pa.string()),
                pa.field("created", pa.string()),
                pa.field("first_ts", pa.string()),
                pa.field("last_ts", pa.string()),
                pa.field("messages", pa.int64()),
                pa.field("is_subagent", pa.bool_()),
                pa.field("turns", pa.int64()),
                pa.field("replies", pa.int64()),
                pa.field("narratable", pa.int64()),
                pa.field("narratable_last", pa.int64()),
            ]
        )
        db.create_table("session_stats", data=stats_rows, schema=stats_schema)
    return db


def test_session_bounds_tail_and_policy_with_turns_on_mail_and_system(tmp_path: Path):
    rows = [
        {"id": "raw:s1/000000", "session": "s1", "seq": 0, "role": "system", "kind": "task_notification", "text": "<task-notification>x</task-notification>", "ts": "2026-12-15T10:00:00Z"},
        {"id": "raw:s1/000001", "session": "s1", "seq": 1, "role": "mail", "kind": "mail", "text": STANDARD_MAIL, "ts": "2026-12-15T10:01:00Z"},
        {"id": "raw:s1/000002", "session": "s1", "seq": 2, "role": "assistant", "kind": "response", "text": "Done.", "ts": "2026-12-15T10:02:00Z"},
        {"id": "raw:s1/000003", "session": "s1", "seq": 3, "role": "system", "kind": "system_notice", "text": "[WarnNearLimits]", "ts": "2026-12-15T10:03:00Z"},
    ]
    db = _seed_raw_db(tmp_path, rows)

    bounds = narrate._session_bounds(db, "s1")
    ex = narrate._exchanges(rows, tools=True)
    assert [(b["first_seq"], b["last_seq"]) for b in bounds] == [(e["first_seq"], e["last_seq"]) for e in ex] == [(1, 3)]

    t = narrate.tail(db, "s1", -1, tools=True)
    assert t["rows"] == 2
    assert (t["first"], t["last"]) == (1, 2)
    assert t["starts"] is True

    fact_rows = policy.with_turns(db, [{"session": "s1", "turns": None, "replies": None}], only_these=True)
    assert fact_rows[0]["turns"] == 2
    assert fact_rows[0]["replies"] == 1


def _load_backfill_module():
    script = Path(__file__).resolve().parents[2] / "scripts" / "backfill_raw_roles.py"
    spec = importlib.util.spec_from_file_location("backfill_raw_roles", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_backfill_dry_run_inactive_guard_and_apply(tmp_path: Path):
    bf = _load_backfill_module()
    now = datetime(2026, 12, 15, 20, 0, 0, tzinfo=timezone.utc)
    raw_rows = [
        # Inactive session (48h old): should be backfilled
        {"id": "raw:old/000000", "session": "old", "seq": 0, "role": "user", "kind": "message", "text": STANDARD_MAIL, "ts": "2026-12-13T18:00:00Z"},
        {"id": "raw:old/000001", "session": "old", "seq": 1, "role": "user", "kind": "message", "text": "<task-notification>done</task-notification>", "ts": "2026-12-13T18:01:00Z"},
        {"id": "raw:old/000002", "session": "old", "seq": 2, "role": "user", "kind": "message", "text": "[Request interrupted by user]", "ts": "2026-12-13T18:02:00Z"},
        {"id": "raw:old/000003", "session": "old", "seq": 3, "role": "assistant", "kind": "response", "text": "Reply.", "ts": "2026-12-13T18:03:00Z"},
        # Active session (1h old): skipped by default
        {"id": "raw:live/000000", "session": "live", "seq": 0, "role": "user", "kind": "message", "text": STANDARD_MAIL, "ts": "2026-12-15T19:00:00Z"},
    ]
    stats_rows = [
        {"session": "old", "source": "claude-code", "title": "", "created": "2026-12-13T18:00:00Z", "first_ts": "2026-12-13T18:00:00Z", "last_ts": "2026-12-13T18:03:00Z", "messages": 4, "is_subagent": False, "turns": 4, "replies": 1, "narratable": 4, "narratable_last": 3},
        {"session": "live", "source": "claude-code", "title": "", "created": "2026-12-15T19:00:00Z", "first_ts": "2026-12-15T19:00:00Z", "last_ts": "2026-12-15T19:00:00Z", "messages": 1, "is_subagent": False, "turns": 1, "replies": 0, "narratable": 1, "narratable_last": 0},
    ]
    db = _seed_raw_db(tmp_path, raw_rows, stats_rows)

    # Dry-run default changes nothing
    dry = bf.plan_and_backfill(db, apply=False, now=now)
    assert dry["mode"] == "dry-run"
    assert dry["flipped_rows"] == 2
    assert dry["by_target"] == {"mail:mail": 1, "system:task_notification": 1}
    assert dry["skipped_active_sessions"] == 1
    assert dry["stats_updated"] == 0

    # Apply mutates only inactive session rows & refreshes its session_stats
    applied = bf.plan_and_backfill(db, apply=True, now=now)
    assert applied["mode"] == "apply"
    assert applied["flipped_rows"] == 2
    assert applied["stats_updated"] == 1

    old_after = sorted(
        db.open_table("raw").search().where("session = 'old'").limit(10).to_arrow().to_pylist(),
        key=lambda r: r["seq"],
    )
    assert [(r["role"], r["kind"]) for r in old_after] == [
        ("mail", "mail"),
        ("system", "task_notification"),
        ("user", "message"),       # [Request interrupted by user] preserved!
        ("assistant", "response"),
    ]
    live_after = db.open_table("raw").search().where("session = 'live'").limit(10).to_arrow().to_pylist()
    assert live_after[0]["role"] == "user", "active session must stay untouched by default"

    st_old = db.open_table("session_stats").search().where("session = 'old'").limit(1).to_arrow().to_pylist()[0]
    assert (st_old["turns"], st_old["replies"], st_old["narratable"], st_old["narratable_last"]) == (3, 1, 3, 3)


def test_backfill_refuses_prod_s3_uri_without_bucket_flag_before_connect(monkeypatch):
    import pytest

    bf = _load_backfill_module()
    monkeypatch.delenv("S3_BUCKET", raising=False)
    called = []
    monkeypatch.setattr(lancedb, "connect", lambda *a, **kw: called.append((a, kw)))
    with pytest.raises(SystemExit, match="Production-protected"):
        bf.main(["--uri", "s3://graph-tables", "--apply"])
    with pytest.raises(SystemExit, match="Production-protected"):
        bf.main(["--uri", "s3://graph/lance", "--apply"])
    assert called == [], "must fail closed before calling lancedb.connect"
