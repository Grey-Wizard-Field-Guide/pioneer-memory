"""One settings file names the store and the folders (B4 D5). No hook line carries an address.

    ~/.config/dt/config.toml          (or the file $DT_CONFIG names)

        service = "http://127.0.0.1:8701"           # the store's address: the one place it is written
        # claude_projects = "~/.claude/projects"     # where Claude Code keeps transcripts (the default)
        # codex_sessions  = "~/.codex/sessions"      # where Codex keeps them (the default)
        # state           = "~/.local/state/dt"      # the client's own records (the default)

The client's records — the cursor and chain it last reached for each piece, per store, and its log —
live under `state`, one folder per store address, never in the folder a hook happens to run in. A new
address is a new, empty folder, so the next session-start check finds everything that store lacks.

`DT_SERVICE` in the environment overrides `service` for a test or a one-off command; the hooks never set it.
"""
from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

DEFAULTS = {
    "claude_projects": "~/.claude/projects",
    "codex_sessions": "~/.codex/sessions",
    "state": "~/.local/state/dt",
}


def path() -> Path:
    return Path(os.environ.get("DT_CONFIG") or "~/.config/dt/config.toml").expanduser()


def settings() -> dict:
    try:
        data = tomllib.loads(path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = {}
    return {**DEFAULTS, **data}


def address() -> str:
    found = (os.environ.get("DT_SERVICE") or settings().get("service") or "").strip().rstrip("/")
    if not found:
        raise ValueError(f"set DT_SERVICE to the service's address, or `service` in {path()}")
    return found


def folder(key: str) -> Path:
    return Path(settings()[key]).expanduser()


def state_root() -> Path:
    return Path(os.environ.get("DT_STATE_DIR") or settings()["state"]).expanduser()


def store_key(addr: str) -> str:
    """A folder name for one store address: `http://127.0.0.1:8701` -> `127.0.0.1_8701`."""
    return re.sub(r"[^A-Za-z0-9.-]+", "_", re.sub(r"^https?://", "", addr)).strip("_") or "store"
