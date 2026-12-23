"""Printed hook registrations and event-envelope validation. Never installs."""
import json
from pathlib import Path
import tomllib

#: B4 (D1, D2; capture rules P6): post at the end of each turn, a sub-agent's end and a compaction; check
#: once per session start. Never per prompt or per tool call. No hook line names the store: the address is
#: in the one settings file (config.py).
EVENTS = ("SessionStart", "Stop", "SubagentStop", "PreCompact")
_CODEX_EVENTS = EVENTS
_CODEX_COMMAND = "dt post --host codex --from-event"


def command(host: str, event: str) -> str:
    if event == "SessionStart":
        return f"dt check --host {host} --from-event"
    return f"dt post --host {host} --from-event"


def _local_path(path: str | Path) -> Path:
    return Path(path).absolute()


def _event(event: dict) -> Path:
    if not isinstance(event, dict):
        raise ValueError("hook event must be a JSON object")
    path = event.get("transcript_path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("hook event has no transcript path; nothing posted")
    # Host paths define identity, so retain their names rather than resolve symlinks.
    return Path(path).absolute()


def _blocks(host: str) -> tuple[dict, dict]:
    if host not in ("codex", "claude-code"):
        raise ValueError(f"hook registration not implemented for {host}")
    hooks = {}
    for event in EVENTS:
        group = {"hooks": [{"type": "command", "command": command(host, event),
                            "timeout": 30 if event == "SessionStart" else 60}]}
        if event == "PreCompact":
            group["matcher"] = "manual|auto"
        hooks[event] = [group]
    if host == "codex":
        return {"hooks": hooks}, {"mcp_servers": {"dt": {"command": "dt", "args": ["mcp"]}}}
    return {"hooks": hooks}, {"mcpServers": {"dt": {"command": "dt", "args": ["mcp"]}}}


def registration(host: str) -> str:
    settings, mcp = _blocks(host)
    if host == "codex":
        tables = "\n\n".join(
            f'[[hooks.{event}]]\n' + (f'matcher = "manual|auto"\n' if event == "PreCompact" else "")
            + f'\n[[hooks.{event}.hooks]]\ntype = "command"\ncommand = "{command("codex", event)}"\n'
            + f'timeout = {30 if event == "SessionStart" else 60}'
            for event in EVENTS
        )
        return (
            "WARNING: Codex hook sources are additive; registering an event in both fires it twice.\n"
            "Install ONE hook form: recommended .codex/hooks.json OR the alternative .codex/config.toml tables, not both.\n\n"
            ".codex/hooks.json (recommended hook source)\n" + json.dumps(settings, indent=2)
            + "\n\n.codex/config.toml (alternative hook tables; do not also install the JSON hooks)\n" + tables
            + '\n\n.codex/config.toml (MCP server; use with either hook form)\n'
            + '[mcp_servers.dt]\ncommand = "dt"\nargs = ["mcp"]'
        )
    return (".claude/settings.json\n" + json.dumps(settings, indent=2) + "\n\n"
            + ".mcp.json\n" + json.dumps(mcp, indent=2))


def _contains(actual, expected) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and _contains(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        if not all(isinstance(item, dict) for item in expected):
            return actual == expected  # Argument vectors are ordered and exact.
        return isinstance(actual, list) and all(any(_contains(a, e) for a in actual) for e in expected)
    return actual == expected


def _has_codex_hook(config: dict) -> bool:
    return any(hook.get("command", "").startswith("dt ") and "--host codex" in hook.get("command", "")
               for groups in config.get("hooks", {}).values()
               for group in groups for hook in group.get("hooks", []))


def check(host: str, settings: Path, mcp_config: Path) -> bool:
    expected_settings, expected_mcp = _blocks(host)
    settings_path, mcp_path = _local_path(settings), _local_path(mcp_config)
    actual = []
    for path in (settings_path, mcp_path):
        text = path.read_text(encoding="utf-8")
        actual.append(tomllib.loads(text) if host == "codex" and path.suffix == ".toml" else json.loads(text))
    actual_settings, actual_mcp = actual
    if not (_contains(actual_settings, expected_settings) and _contains(actual_mcp, expected_mcp)):
        return False
    if host == "codex" and settings_path != mcp_path and _has_codex_hook(actual_mcp):
        return False
    return True
