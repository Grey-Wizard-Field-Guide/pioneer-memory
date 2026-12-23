"""A file's store id and a chat's name, as public commands.

Behind DT_FLAG_PUBLIC_ID_NAME (feature flag; on by default; set to 0/false/no/off to disable), read from the environment of the
process that runs this client (such as the Gateway Service). Off, `dt id` and `dt name` do not exist
(argparse refuses them with exit 2) and every other command is exactly as before.

    dt id --host <label> <path>                       {"id", "host", "path"}: the id the client gives the file.
                                                      No network, nothing written (not even the client's log).
    dt name --name <name> --session <id>              one post through the intake door at the store's own
    dt name --name <name> --host <label> <path>       position, with the name and no messages:
                                                      {"ok", "id", "count", "error"}

These commands provide a public interface for deriving a session id and naming a session without reaching into
private helpers. The id of a sub-agent's file is found from its own path even when its chat file is gone
(via `Piece.id`).
"""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

from . import disk, service
from .models import agent_label, flag_default_on

FLAG_PUBLIC_ID_NAME = "DT_FLAG_PUBLIC_ID_NAME"


def on() -> bool:
    """Whether DT_FLAG_PUBLIC_ID_NAME is on (read on every call; on by default)."""
    return flag_default_on(FLAG_PUBLIC_ID_NAME)


def file_id(host: str, path: Path) -> str:
    """The id the client gives `path` read under `host` (claude-code, codex, or a spool label)."""
    agent_label(host)
    return disk.Piece(host, path).id


def name(given: str, *, session: str | None = None, host: str | None = None, path: Path | None = None) -> dict:
    """Give a chat a name: its store id is `session`, or the id the client gives the agent's file."""
    title = given.strip()
    sid = session or file_id(host, path)
    out = {"ok": False, "id": sid, "count": None, "error": ""}
    for _ in range(2):
        try:
            cur = service._call("GET", f"/sessions/{quote(sid, safe='')}/cursor")
            body = {"writer": "pioneer", "session": sid, "title": title,
                    "cursor": {"count": cur["count"], "hash": cur["hash"]}, "from": cur["count"], "messages": [],
                    "after": cur["hash"]}
            service._call("POST", "/intake/session", body)
            out.update(ok=True, count=cur["count"], error="")
            break
        except service.CursorMismatch as exc:      # a post of messages moved the store's position: ask once more
            out["error"] = f"{exc.error}: {exc.message}"
        except Exception as exc:
            out["error"] = f"{getattr(exc, 'error', type(exc).__name__)}: {exc}"
            break
    return out
