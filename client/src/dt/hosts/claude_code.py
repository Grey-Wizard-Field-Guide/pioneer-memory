"""Claude Code event-tree normalization, in append order."""
import json
from pathlib import Path

from ..classify import classify_unmarked_user_text
from ..models import Row, structured_roles
from ._parts import Parts, read_events


def rows(transcript: Path) -> list[Row]:
    renderer = Parts()
    byte_marker, dump = renderer.byte_marker, renderer.dump

    def text(value):
        marker = byte_marker(value)
        if marker is not None:
            return marker
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "\n".join(text(p) for p in value)
        if isinstance(value, dict) and value.get("type") == "text":
            return text(value.get("text", ""))
        return "" if value is None else dump(value)

    output = []

    def emit(role, kind, value, ts, allow_empty=False):
        value = text(value)
        assets = renderer.take(value)
        if value.strip() or allow_empty:
            output.append(Row(seq=len(output), role=role, kind=kind, text=value, ts=ts, assets=assets))

    events, seen = [], set()
    for event in read_events(transcript):
        uid = event.get("uuid")
        if uid is not None:
            if uid in seen:
                continue
            seen.add(uid)
        events.append(event)

    children, prompts = {}, {}
    for e in events:
        uid, parent = e.get("uuid"), e.get("parentUuid")
        if uid is None:
            continue
        children.setdefault(parent, []).append(uid)
        content = e.get("message", {}).get("content")
        if (parent in seen and e.get("type") == "user" and not e.get("isMeta")
                and isinstance(content, str) and content and not content.startswith("<command-name>")):
            prompts.setdefault(parent, []).append(uid)
    abandoned = set()
    pending = [uid for siblings in prompts.values() for uid in siblings[:-1]]
    while pending:
        uid = pending.pop()
        if uid not in abandoned:
            abandoned.add(uid)
            pending.extend(children.get(uid, []))

    for e in events:
        if e.get("uuid") is not None and e["uuid"] in abandoned:
            continue
        typ, ts = e.get("type", "unknown"), e.get("timestamp", "")
        content = e.get("message", {}).get("content", "")
        if typ in ("ai-title", "custom-title"):
            continue
        if typ == "user" and isinstance(content, str):
            role, kind = "user", "message"
            if content.startswith("<command-name>"):
                role, kind = "meta", "command"
            if e.get("isMeta"):
                role, kind = "system", "injected_context"
            if e.get("isCompactSummary"):
                role, kind = "system", "compaction_summary"
            if role == "user" and kind == "message" and structured_roles():
                role, kind = classify_unmarked_user_text(content)
            emit(role, kind, content, ts)
        elif typ in ("user", "assistant"):
            for p in content:
                if isinstance(p, str):
                    if typ == "user":
                        role, kind = classify_unmarked_user_text(p) if structured_roles() else ("user", "message")
                        emit(role, kind, p, ts)
                    else:
                        emit(typ, "response", p, ts)
                    continue
                pt = p.get("type", "unknown")
                marker = byte_marker(p)
                if typ == "user" and pt == "text":
                    if e.get("isMeta"):
                        emit("system", "injected_context", marker if marker is not None else p.get("text", ""), ts)
                    elif marker is not None:
                        emit("user", "message", marker, ts)
                    else:
                        val = p.get("text", "")
                        role, kind = classify_unmarked_user_text(val) if structured_roles() else ("user", "message")
                        emit(role, kind, val, ts)
                elif typ == "user" and pt == "tool_result":
                    emit("tool", "result", marker if marker is not None else p.get("content", ""), ts)
                elif typ == "user" and pt == "image":
                    emit("user", "message", marker or "", ts, True)
                elif typ == "assistant" and pt in ("thinking", "text"):
                    emit("assistant", "thinking" if pt == "thinking" else "response", marker if marker is not None else p.get(pt, ""), ts)
                elif typ == "assistant" and pt == "tool_use":
                    emit("assistant", "tool_call", marker if marker is not None else f'{p.get("name", "")}: {dump(p.get("input", {}))}', ts)
                else:
                    emit("meta", pt, marker if marker is not None else dump(p), ts)
        elif typ == "system":
            subtype = e.get("subtype", "system")
            role, kind = {"compact_boundary": ("system", "compaction_summary"),
                          "memory_saved": ("system", "memory"),
                          "local_command": ("meta", "command")}.get(subtype, ("meta", subtype))
            value = e.get("content", e.get("text", ""))
            if subtype == "compact_boundary" and not value:
                value = "Conversation compacted"
            emit(role, kind, value, ts)
        elif typ == "attachment":
            emit("system", "injected_context", e.get("attachment", {}).get("content", ""), ts)
        else:
            emit("meta", typ, dump(e)[:4000], ts)
    return output
