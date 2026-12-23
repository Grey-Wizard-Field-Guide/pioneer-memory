"""Side files: the files Claude Code keeps beside a transcript, stored raw (B4; capture rules C-09, N11).

    <project>/<uuid>/tool-results/**     spilled tool output
    <project>/<uuid>/session-memory/**   session memory
    <project>/<uuid>/workflows/**        a workflow's file and scripts
    <project>/memory/**                  the project's memory notes

A side file is one piece of kind `side-file`: its id is its path below the projects root, `/` as `__`,
its name kept whole (`<project>__<uuid>__tool-results__toolu_x.txt`); its parent is the session it sits
under (`<project>__<uuid>`), or none for the project's notes. Its rows are its text, exactly, in pieces of
at most CHUNK characters, each `meta` / `side_file`; a file that is not UTF-8 text is sent as an asset by
content address, with one row naming it. It is stored, never processed (decisions.toml, `side-file`).
"""
import hashlib
import mimetypes
from datetime import datetime, timezone
from pathlib import Path

from ..models import Asset, Row

FOLDERS = ("tool-results", "session-memory", "workflows")
CHUNK = 200_000


def place(path: Path) -> tuple[Path, Path | None] | None:
    """(project folder, session folder or None) for a side file, or None when the path is not one."""
    for ancestor in path.parents:
        if ancestor.name in FOLDERS and ancestor.parent.name != "subagents":
            session = ancestor.parent
            return session.parent, session
        if ancestor.name == "memory":
            return ancestor.parent, None
    return None


def ids(path: Path) -> tuple[str, str]:
    found = place(path)
    if found is None:
        raise ValueError(f"not a side file: {path}")
    project, session = found
    sid = project.name + "__" + "__".join(path.relative_to(project).parts)
    parent = f"{project.name}__{session.name}" if session is not None else ""
    return sid, parent


def rows(path: Path) -> list[Row]:
    data = path.read_bytes()
    ts = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        marker = f"[side_file sha256:{hashlib.sha256(data).hexdigest()} {mime} {len(data)} bytes {path.name}]"
        return [Row(seq=0, role="meta", kind="side_file", text=marker, ts=ts,
                    assets=[Asset(data, "side_file", mime, marker)])]
    pieces = [text[i:i + CHUNK] for i in range(0, len(text), CHUNK)] or [""]
    return [Row(seq=i, role="meta", kind="side_file", text=p, ts=ts) for i, p in enumerate(pieces)]


def load(path: Path, session: str | None = None) -> tuple[list, dict, bool]:
    sid, parent = ids(path)
    normalized = rows(path)
    envelope = dict(writer="claude-code", source="claude-code", session=session or sid, title=path.name, project="",
                    created=normalized[0].ts, is_subagent=False, kind="side-file", parent=parent)
    return normalized, envelope, False
