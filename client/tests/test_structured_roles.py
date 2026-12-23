"""Shared positive/negative test vector matrix and writer gating tests for structured non-human roles.

Covers:
- Unconditional `dt.models.Role` acceptance of `"mail"` and `"system"` (flag OFF or ON)
- `dt.hosts.pioneer` passthrough of `"mail"` and `"system"`
- Strict full-envelope fallback classification (`dt.classify.classify_unmarked_user_text`)
- `DT_FLAG_STRUCTURED_ROLES` gating in `claude_code.py` and `codex.py` (OFF = 100% legacy parity)
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dt.classify import classify_unmarked_user_text
from dt.hosts import claude_code, codex, pioneer
from dt.models import FLAG_STRUCTURED_ROLES, Row, structured_roles

STANDARD_MAIL = (
    "Mail for worker-a, from supervisor-b (Pioneer)\n\n"
    "from: supervisor-b\n"
    "to: worker-a\n"
    "type: request\n"
    "re: -\n"
    "needs-reply: yes\n"
    "touches: memory-service\n\n"
    "Please run the verification suite.\n\n"
    "File: /tmp/messaging/to-worker-a/20261215-2000-supervisor-b-verify.md"
)

MAIL_WITH_MAILBOX_TRAILER = (
    STANDARD_MAIL
    + "\n\nYou hold the mailbox `worker-a`: reply by writing a file into the sender's folder."
)

MAIL_WITH_SIGNED_MAILBOX_TRAILER = (
    STANDARD_MAIL
    + "\n\nYou hold the mailbox `worker-a`: put `from: worker-a` on every mail you write."
)

WARN_NEAR_LIMITS_URGENT = (
    "[WarnNearLimits]\n"
    "URGENT: Configured run limits are approaching.\n"
    "- Tool calls: 18/20\n"
    "Complete the current task efficiently and avoid unnecessary tool calls."
)

WARN_NEAR_LIMITS_CRITICAL = (
    "[WarnNearLimits]\n"
    "CRITICAL: Configured run limits are nearly exhausted.\n"
    "- Token usage: 95%\n"
    "Wrap up immediately."
)

LIMIT_WARNER_URGENT = (
    "[LimitWarner]\n"
    "URGENT: Approaching step limit.\n"
    "Finish up cleanly."
)

MAIL_WITH_LEADING_HUMAN_PROSE = "Look at this message I got:\n\n" + STANDARD_MAIL
MAIL_WITH_TRAILING_HUMAN_PROSE = STANDARD_MAIL + "\n\nCan you explain why this arrived?"
MAIL_WITH_TRAILING_AFTER_TRAILER = MAIL_WITH_MAILBOX_TRAILER + "\n\nWait, what does this mean?"
MAIL_MISSING_TO_HEADER = (
    "Mail for worker-a, from supervisor-b\n\n"
    "from: supervisor-b\n"
    "type: info\n\n"
    "Hello.\n\n"
    "File: /tmp/messaging/mail.md"
)
MAIL_MISSING_FILE_FOOTER = (
    "Mail for worker-a, from supervisor-b\n\n"
    "from: supervisor-b\n"
    "to: worker-a\n\n"
    "Hello."
)

SINGLE_TASK_NOTIF = (
    "<task-notification>\n"
    "<task-id>bg-42</task-id>\n"
    "<status>completed</status>\n"
    "<summary>Command finished with exit code 0</summary>\n"
    "</task-notification>"
)
MULTI_TASK_NOTIF = SINGLE_TASK_NOTIF + "\n\n" + SINGLE_TASK_NOTIF


@pytest.mark.parametrize(
    "text,expected",
    [
        # Positive: Pioneer mail envelopes
        (STANDARD_MAIL, ("mail", "mail")),
        (STANDARD_MAIL + "\n", ("mail", "mail")),
        (STANDARD_MAIL.replace("\n", "\r\n"), ("mail", "mail")),
        (MAIL_WITH_MAILBOX_TRAILER, ("mail", "mail")),
        (MAIL_WITH_SIGNED_MAILBOX_TRAILER, ("mail", "mail")),
        # Positive: Automated <task-notification>
        (SINGLE_TASK_NOTIF, ("system", "task_notification")),
        (f"  \n{SINGLE_TASK_NOTIF}\n  ", ("system", "task_notification")),
        (MULTI_TASK_NOTIF, ("system", "task_notification")),
        # Positive: 5 strict CLI/harness wrappers + [WarnNearLimits] / [LimitWarner]
        ("<local-command-stdout>all tests passed</local-command-stdout>", ("system", "system_notice")),
        ("<local-command-stderr>warning: unused var</local-command-stderr>", ("system", "system_notice")),
        ("<command-message>clear</command-message>", ("system", "system_notice")),
        ("<system-reminder>Check AGENTS.md before editing.</system-reminder>", ("system", "system_notice")),
        ("<fork-boilerplate>Forked from earlier session.</fork-boilerplate>", ("system", "system_notice")),
        ("[WarnNearLimits]", ("system", "system_notice")),
        ("[WarnNearLimits: context at 90%]", ("system", "system_notice")),
        ("[LimitWarner]", ("system", "system_notice")),
        (WARN_NEAR_LIMITS_URGENT, ("system", "system_notice")),
        (WARN_NEAR_LIMITS_CRITICAL, ("system", "system_notice")),
        (LIMIT_WARNER_URGENT, ("system", "system_notice")),
        (
            "<command-message>status</command-message>\n<local-command-stdout>clean</local-command-stdout>",
            ("system", "system_notice"),
        ),
        # Negative: Human prose quoting or wrapping mail / XML tags MUST stay ("user", "message")
        (MAIL_WITH_LEADING_HUMAN_PROSE, ("user", "message")),
        (MAIL_WITH_TRAILING_HUMAN_PROSE, ("user", "message")),
        (MAIL_WITH_TRAILING_AFTER_TRAILER, ("user", "message")),
        (MAIL_MISSING_TO_HEADER, ("user", "message")),
        (MAIL_MISSING_FILE_FOOTER, ("user", "message")),
        (f"Why did I get this?\n{SINGLE_TASK_NOTIF}", ("user", "message")),
        (f"{SINGLE_TASK_NOTIF}\nPlease look at this.", ("user", "message")),
        ("<task-notification>unclosed", ("user", "message")),
        ("Here is a <system-reminder>quoted inside human prose</system-reminder>.", ("user", "message")),
        ("Check [WarnNearLimits] in the logs please.", ("user", "message")),
        ("[WarnNearLimits]\nHey can you explain why this fired?", ("user", "message")),
        # Negative: Human-originated markers that MUST stay ("user", "message")
        ("[Request interrupted by user]", ("user", "message")),
        ("[Request interrupted by user for tool use]", ("user", "message")),
        ("<image>screenshot.png</image>", ("user", "message")),
        ("[image1]", ("user", "message")),
        ("<send_user_message_question_reply>Option A</send_user_message_question_reply>", ("user", "message")),
        ("<pasted_content>some pasted log</pasted_content>", ("user", "message")),
        ("Plain human question.", ("user", "message")),
        ("", ("user", "message")),
    ],
)
def test_shared_classification_matrix(text: str, expected: tuple[str, str]):
    assert classify_unmarked_user_text(text) == expected


def test_models_accept_mail_and_system_unconditionally(monkeypatch):
    monkeypatch.delenv(FLAG_STRUCTURED_ROLES, raising=False)
    assert structured_roles()
    for off_val in ("0", "false", "no", "off"):
        monkeypatch.setenv(FLAG_STRUCTURED_ROLES, off_val)
        assert not structured_roles()
    r_mail = Row(seq=0, role="mail", kind="mail", text=STANDARD_MAIL)
    r_tn = Row(seq=1, role="system", kind="task_notification", text=SINGLE_TASK_NOTIF)
    r_sn = Row(seq=2, role="system", kind="system_notice", text="[WarnNearLimits]")
    assert (r_mail.role, r_mail.kind) == ("mail", "mail")
    assert (r_tn.role, r_tn.kind) == ("system", "task_notification")
    assert (r_sn.role, r_sn.kind) == ("system", "system_notice")


def test_pioneer_spool_passes_mail_and_system_unconditionally(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(FLAG_STRUCTURED_ROLES, raising=False)
    spool = tmp_path / "session.json"
    spool.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "mail", "kind": "mail", "text": STANDARD_MAIL, "ts": "2026-12-15T20:00:00Z"},
                    {"role": "system", "kind": "task_notification", "text": SINGLE_TASK_NOTIF, "ts": "2026-12-15T20:01:00Z"},
                    {"role": "system", "kind": "system_notice", "text": "Wake prompt", "ts": "2026-12-15T20:02:00Z"},
                    {"role": "user", "kind": "message", "text": "Human message", "ts": "2026-12-15T20:03:00Z"},
                    {"role": "assistant", "kind": "response", "text": "Reply", "ts": "2026-12-15T20:04:00Z"},
                ]
            }
        ),
        encoding="utf-8",
    )
    rows = pioneer.rows(spool)
    assert [(r.role, r.kind) for r in rows] == [
        ("mail", "mail"),
        ("system", "task_notification"),
        ("system", "system_notice"),
        ("user", "message"),
        ("assistant", "response"),
    ]


def _write_jsonl(path: Path, events: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")


def test_claude_code_writer_gating(tmp_path: Path, monkeypatch):
    transcript = tmp_path / "cc.jsonl"
    _write_jsonl(
        transcript,
        [
            {"type": "user", "uuid": "u1", "parentUuid": None, "timestamp": "t1", "message": {"content": STANDARD_MAIL}},
            {"type": "user", "uuid": "u2", "parentUuid": "u1", "timestamp": "t2", "message": {"content": SINGLE_TASK_NOTIF}},
            {"type": "user", "uuid": "u3", "parentUuid": "u2", "timestamp": "t3", "message": {"content": [{"type": "text", "text": "<local-command-stdout>ok</local-command-stdout>"}]}},
            {"type": "user", "uuid": "u4", "parentUuid": "u3", "timestamp": "t4", "message": {"content": "[Request interrupted by user]"}},
            {"type": "user", "uuid": "u5", "parentUuid": "u4", "timestamp": "t5", "message": {"content": "Real human message"}},
            {"type": "assistant", "uuid": "a1", "parentUuid": "u5", "timestamp": "t6", "message": {"content": [{"type": "text", "text": "Done."}]}},
        ],
    )

    monkeypatch.setenv(FLAG_STRUCTURED_ROLES, "0")
    off_rows = claude_code.rows(transcript)
    assert [(r.role, r.kind) for r in off_rows] == [
        ("user", "message"),
        ("user", "message"),
        ("user", "message"),
        ("user", "message"),
        ("user", "message"),
        ("assistant", "response"),
    ]

    monkeypatch.delenv(FLAG_STRUCTURED_ROLES, raising=False)
    on_rows = claude_code.rows(transcript)
    assert [(r.role, r.kind) for r in on_rows] == [
        ("mail", "mail"),
        ("system", "task_notification"),
        ("system", "system_notice"),
        ("user", "message"),
        ("user", "message"),
        ("assistant", "response"),
    ]


def test_codex_writer_gating(tmp_path: Path, monkeypatch):
    transcript = tmp_path / "codex.jsonl"
    _write_jsonl(
        transcript,
        [
            {"type": "session_meta", "timestamp": "t0", "payload": {"id": "s1"}},
            {"type": "response_item", "timestamp": "t1", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": MAIL_WITH_MAILBOX_TRAILER}]}},
            {"type": "response_item", "timestamp": "t2", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": SINGLE_TASK_NOTIF}]}},
            {"type": "response_item", "timestamp": "t3", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<send_user_message_question_reply>Yes</send_user_message_question_reply>"}]}},
            {"type": "response_item", "timestamp": "t4", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<image>img</image>"}]}},
            {"type": "response_item", "timestamp": "t5", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Acknowledged."}]}},
        ],
    )

    monkeypatch.setenv(FLAG_STRUCTURED_ROLES, "0")
    off_rows = codex.rows(transcript)
    assert [(r.role, r.kind) for r in off_rows] == [
        ("user", "message"),
        ("user", "message"),
        ("user", "message"),
        ("user", "message"),
        ("assistant", "response"),
    ]

    monkeypatch.delenv(FLAG_STRUCTURED_ROLES, raising=False)
    on_rows = codex.rows(transcript)
    assert [(r.role, r.kind) for r in on_rows] == [
        ("mail", "mail"),
        ("system", "task_notification"),
        ("user", "message"),
        ("user", "message"),
        ("assistant", "response"),
    ]
