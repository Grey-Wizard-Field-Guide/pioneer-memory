import json

from dt.hosts.claude_code import rows


def user(uid, parent, content, **extra):
    return dict(type="user", uuid=uid, parentUuid=parent, message={"content": content}, **extra)


def test_parity(parity):
    parity("claude-code", rows)


def test_repeated_uuid(log):
    assert [r.text for r in rows(log([user("a", None, "first"), user("a", None, "second")]))] == ["first"]


def test_edited_prompt_subtree(log):
    events = [user("root", None, "root"), user("old", "root", "old"),
              user("desc", "old", "descendant"), user("new", "root", "new"),
              {"type": "progress", "parentUuid": "old"}]
    assert [r.text for r in rows(log(events))][:2] == ["root", "new"]
    assert rows(log(events))[-1].kind == "progress"


def test_tool_siblings_not_pruned(log):
    events = [user("root", None, "root"),
              dict(type="assistant", uuid="call", parentUuid="root", message={"content": [dict(type="tool_use", name="read", input={})]}),
              user("result", "root", [dict(type="tool_result", content="result")])]
    assert [r.kind for r in rows(log(events))] == ["message", "tool_call", "result"]


def test_missing_parent_not_a_branch(log):
    assert len(rows(log([user("a", "missing", "one"), user("b", "missing", "two")]))) == 2


def test_meta(log):
    result = rows(log([user("a", None, "context", isMeta=True), user("b", None, [dict(type="text", text="part")], isMeta=True)]))
    assert [(r.role, r.kind) for r in result] == [("system", "injected_context")] * 2


def test_compact_summary(log):
    result = rows(log([user("a", None, "summary", isCompactSummary=True), dict(type="system", subtype="compact_boundary")]))
    assert [r.kind for r in result] == ["compaction_summary"] * 2
    assert result[1].text == "Conversation compacted"


def test_unknown_event(log):
    event = dict(type="new_event", value="é" * 4100)
    r = rows(log([event]))[0]
    assert (r.role, r.kind, r.text) == ("meta", "new_event", json.dumps(event, ensure_ascii=False)[:4000])


def test_content_rendering_and_empty(log):
    result = rows(log([user("a", None, [dict(type="image"), dict(type="text", text="  "),
                    dict(type="tool_result", content=[dict(type="text", text=" full "), dict(type="other", x=1)])])]))
    assert [r.text for r in result] == ["", ' full \n{"type": "other", "x": 1}']
    assert [r.seq for r in result] == [0, 1]
