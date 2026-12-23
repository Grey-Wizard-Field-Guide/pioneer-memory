"""Codex ground-truth response stream, not its display mirror."""
import json
import re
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
        if isinstance(value, dict):
            return text(value["text"]) if "text" in value else dump(value)
        return "" if value is None else dump(value)

    output = []

    def emit(role, kind, value, ts, allow_empty=False):
        value = text(value)
        assets = renderer.take(value)
        if value.strip() or allow_empty:
            output.append(Row(seq=len(output), role=role, kind=kind, text=value, ts=ts, assets=assets))

    events = read_events(transcript)
    first_meta = next((e["payload"] for e in events if e.get("type") == "session_meta"), {})
    from . import is_guardian      # one marker check for the reader and the envelope (B4 D3)
    if is_guardian(first_meta):
        return []
    injected = re.compile(r"^<(environment_context|turn_aborted|codex_internal_context|subagent_notification|recommended_plugins|permissions_instructions|user_instructions)(?=\s|>)")
    for e in events:
        typ, p, ts = e.get("type", "unknown"), e.get("payload", {}), e.get("timestamp", "")
        if typ == "event_msg":
            continue
        if typ == "session_meta":
            emit("system", "injected_context", p.get("base_instructions", ""), ts)
        elif typ == "compacted":
            emit("system", "compaction_summary", p.get("message", ""), ts)
        elif typ == "turn_context":
            emit("meta", "turn_context", f'cwd={p.get("cwd", "")} date={p.get("current_date", "")} sandbox={p.get("sandbox_policy", {}).get("type", "")}', ts)
        elif typ != "response_item":
            emit("meta", typ, dump(p)[:4000], ts)
        else:
            pt = p.get("type", "unknown")
            if pt == "message":
                role, content = p.get("role", ""), p.get("content", [])
                if role == "user":
                    parts = [{"type": "input_text", "text": content}] if isinstance(content, str) else content
                    for part in parts:
                        value = text(part)
                        if isinstance(part, dict) and part.get("type") == "input_image":
                            emit("user", "message", value if "sha256:" in value else "", ts, True)
                        elif injected.match(value) or value.startswith("# AGENTS.md instructions"):
                            emit("system", "injected_context", value, ts)
                        elif value.startswith("<user_shell_command"):
                            emit("meta", "command", value, ts)
                        else:
                            r_role, r_kind = classify_unmarked_user_text(value) if structured_roles() else ("user", "message")
                            emit(r_role, r_kind, value, ts)
                else:
                    rr, kind = {"assistant": ("assistant", "response"), "developer": ("system", "injected_context")}.get(role, ("meta", f"message:{role}"))
                    emit(rr, kind, content, ts)
            elif pt == "reasoning":
                emit("assistant", "thinking", p.get("summary", []), ts, True)
            elif pt in ("function_call", "custom_tool_call"):
                args = p.get("arguments", p.get("input"))
                value = p.get("name", "")
                if args is not None and args != "":
                    value += ": " + (text(args) if isinstance(args, str) else dump(args))
                emit("assistant", "tool_call", value, ts)
            elif pt in ("function_call_output", "custom_tool_call_output"):
                value = p.get("output", "")
                emit("tool", "result", value, ts)
            elif pt in ("web_search_call", "tool_search_call"):
                queries = p.get("action", {}).get("queries")
                value = dump(queries) if queries is not None else p.get("arguments", "")
                emit("assistant", "tool_call", value if isinstance(value, str) else dump(value), ts)
            elif pt == "tool_search_output":
                emit("tool", "result", dump(p.get("tools", []))[:4000], ts)
            elif pt == "agent_message":
                emit("meta", pt, p.get("content", ""), ts)
            else:
                emit("meta", pt, dump(p)[:4000], ts)
    return output
