import pytest

from dt.hosts.codex import rows


def event(payload, typ="response_item"):
    return dict(type=typ, payload=payload, timestamp="timestamp")


def message(text):
    return event(dict(type="message", role="user", content=text))


def test_parity(parity):
    parity("codex", rows)


def test_mirror_dropped(log):
    result = rows(log([message("hello"), event(dict(type="user_message", message="hello"), "event_msg")]))
    assert [r.text for r in result] == ["hello"]


def test_empty_reasoning(log):
    r = rows(log([event(dict(type="reasoning", summary=[]))]))[0]
    assert (r.role, r.kind, r.text, r.ts) == ("assistant", "thinking", "", "timestamp")


@pytest.mark.parametrize("tag", ["environment_context", "turn_aborted", "codex_internal_context", "subagent_notification", "recommended_plugins", "permissions_instructions", "user_instructions"])
def test_injected_tag_and_boundary(log, tag):
    result = rows(log([message(f"<{tag}>context"), message(f"<{tag} x='y'>context"), message(f"<{tag}_not>speech")]))
    assert [r.role for r in result] == ["system", "system", "user"]


def test_agents_instructions(log):
    assert rows(log([message("# AGENTS.md instructions\ncontext")]))[0].kind == "injected_context"


def test_shell_command(log):
    assert rows(log([message("<user_shell_command>ls")]))[0].kind == "command"


@pytest.mark.parametrize("source", ["guardian", {"subagent": "guardian"}, {"subagent": {"guardian": {}}}])
def test_guardian(log, source):
    assert rows(log([event(dict(source=source), "session_meta"), message("replayed")])) == []


def test_image_and_full_tool_output(log):
    result = rows(log([event(dict(type="message", role="user", content=[dict(type="input_image")])),
                       event(dict(type="function_call_output", output="x" * 5000))]))
    assert [r.text for r in result] == ["", "x" * 5000]


def test_unknown_payload(log):
    assert rows(log([event(dict(type="new", x=1))]))[0].text == '{"type": "new", "x": 1}'


def test_structured_tool_output_kept_whole(log):
    parts = [dict(type="input_text", text="header\n"), dict(type="input_text", text="é" * 5000 + "\n")]
    result = rows(log([event(dict(type="custom_tool_call_output", output=parts))]))
    assert result[0].text == "header\n\né" + "é" * 4999 + "\n"
