"""Kept cursors and logs. All state I/O lives here.

Since B4 (D5) the records live in one place: `<state>/<store>/` (config.py), one file per piece with the
cursor and chain the client last reached in that store, the piece's file signature (size, mtime) when it
did, and whether the chain was confirmed by the store (`verified`) or only adopted from a count (a piece
the store already held when this client first met it). The log is `<state>/log`.

A test sets `_DIRECTORY` to a folder of its own; then the records and the log are both there.
"""
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .models import Cursor

_DIRECTORY: Path | None = None


def _exact() -> Path | None:
    """A folder that holds everything, records and log alike: a test's (`_DIRECTORY`, or `DT_STATE_FOLDER`
    for a test's subprocess). Never set by the hooks."""
    if _DIRECTORY is not None:
        return Path(_DIRECTORY)
    folder = os.environ.get("DT_STATE_FOLDER")
    return Path(folder) if folder else None


def _dir() -> Path:
    return _exact() or config.state_root() / config.store_key(config.address())


def shared() -> Path:
    """Records that belong to no one store (the Codex marker index)."""
    return _exact() or config.state_root()


def _log_path() -> Path:
    return (_exact() or config.state_root()) / "log"


def _path(session: str) -> Path:
    return _dir() / (session.replace("/", "__") + ".json")


def read(session: str) -> dict | None:
    try:
        data = json.loads(_path(session).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    cursor = Cursor.model_validate(data)
    hashes = data["chain"]
    if (data["session"] != session or cursor.count < 0 or not isinstance(hashes, list)
            or len(hashes) != cursor.count + 1 or hashes[-1] != cursor.hash
            or any(not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for h in hashes)):
        raise ValueError(f"invalid kept state for {session}")
    return data


def write(session: str, host: str, cursor: Cursor, hashes: list[str], *,
          signature: list[int] | None = None, verified: bool = True) -> None:
    data = {"session": session, "host": host, **cursor.model_dump(), "chain": hashes,
            "signature": signature, "verified": verified,
            "updated": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}
    directory = _dir()
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, _path(session))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def folder() -> Path:
    """This store's records folder (made on demand)."""
    directory = _dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def log(command: str, host: str, session: str, outcome: str) -> None:
    path = _log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
              "subcommand": command, "host": host, "session": session, "outcome": outcome}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
