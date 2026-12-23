"""What is on disk (B4 D1, D2; capture rules P6: what is on disk is the truth).

A piece is one thing the store keeps as a session: a transcript (a conversation, a sub-agent of any kind,
a spawned thread, an SDK run, a session where nothing was said) or a side file. This module finds them by
walking the real folders — it never takes a hook message's word for what exists.

  family(host, path)   the session a hook names, found from any file of it: its transcript, every child
                       under `<uuid>/subagents/**` (workflows included), its side files; for Codex, the
                       session and every spawned thread whose parent it is (guardians never)
  everything()         every piece on this machine, for the session-start check
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import config
from .hosts import _claude_session_folder, _session_id, codex_meta, is_guardian, side, spawned_parent


@dataclass(frozen=True)
class Piece:
    host: str          # claude-code | codex | side
    path: Path

    @property
    def parent_path(self) -> Path | None:
        """A Claude Code child's session transcript (which may be gone from disk; the id needs only its name)."""
        if self.host == "claude-code":
            folder = _claude_session_folder(self.path)
            if folder is not None:
                return folder.with_suffix(".jsonl")
        return None

    @property
    def id(self) -> str:
        if self.host == "side":
            return side.ids(self.path)[0]
        return _session_id(self.host, self.path, self.parent_path)

    def signature(self) -> list[int]:
        st = self.path.stat()
        return [st.st_size, st.st_mtime_ns]

    def rough_kind(self) -> str:
        """What the piece is, from its path alone (for counting, without reading the file)."""
        if self.host == "side":
            return "side-file"
        if self.host == "codex":
            return "codex session or spawned thread"
        if _claude_session_folder(self.path) is not None:
            from .hosts import claude_child_kind
            return claude_child_kind(self.path)
        return "conversation"


def _files(folder: Path, pattern: str):
    return sorted(p for p in folder.glob(pattern) if p.is_file()) if folder.is_dir() else []


# ---- Claude Code ----------------------------------------------------------------------------------

def claude_main(path: Path) -> Path:
    """The session transcript a Claude Code file belongs to."""
    folder = _claude_session_folder(path)
    if folder is not None:
        return folder.with_suffix(".jsonl")
    if place := side.place(path):
        project, session = place
        if session is not None:
            return session.with_suffix(".jsonl")
    return path


def claude_family(main: Path) -> list[Piece]:
    folder = main.with_suffix("")
    out = [Piece("claude-code", main)] if main.is_file() else []
    out += [Piece("claude-code", p) for p in _files(folder / "subagents", "**/*.jsonl")]
    for name in side.FOLDERS:
        out += [Piece("side", p) for p in _files(folder / name, "**/*")]
    return out


def claude_everything(root: Path) -> list[Piece]:
    out: list[Piece] = []
    if not root.is_dir():
        return out
    for project in sorted(p for p in root.iterdir() if p.is_dir()):
        mains = {p.stem for p in project.glob("*.jsonl")}
        for main in sorted(project.glob("*.jsonl")):
            out += claude_family(main)
        # a session folder whose transcript is gone still has children and side files on disk
        for folder in sorted(p for p in project.iterdir() if p.is_dir() and p.name not in mains and p.name != "memory"):
            out += claude_family(folder.with_suffix(".jsonl"))
        out += [Piece("side", p) for p in _files(project / "memory", "**/*")]
    return out


def claude_kept(root: Path) -> list[Piece]:
    """What no chat file in `root` (a projects root) leads to: every session folder whose chat file is gone, with its
    children and side files, and every project's memory files. `dt behind`'s folder entry (DT_FLAG_BEHIND_LIST)."""
    out: list[Piece] = []
    if not root.is_dir():
        return out
    for project in sorted(p for p in root.iterdir() if p.is_dir()):
        mains = {p.stem for p in project.glob("*.jsonl")}
        for folder in sorted(p for p in project.iterdir() if p.is_dir() and p.name not in mains and p.name != "memory"):
            out += claude_family(folder.with_suffix(".jsonl"))
        out += [Piece("side", p) for p in _files(project / "memory", "**/*")]
    return out


# ---- Codex ----------------------------------------------------------------------------------------

def _codex_index(root: Path) -> dict[str, dict]:
    """Every Codex transcript's marker, by path: {"thread": id, "parent": parent thread or None,
    "guardian": bool}. The first line of each file is read once and remembered by its signature."""
    from . import state
    cache_path = state.shared() / "codex-index.json"
    try:
        cache = json.loads(cache_path.read_text())
    except (FileNotFoundError, ValueError):
        cache = {}
    out, changed = {}, False
    for p in _files(root, "**/*.jsonl"):
        st = p.stat()
        sig = [st.st_size, st.st_mtime_ns]
        hit = cache.get(str(p))
        if hit and hit.get("sig") == sig:
            out[str(p)] = hit
            continue
        try:
            meta = codex_meta(p)
        except (OSError, ValueError):
            meta = {}
        out[str(p)] = {"sig": sig, "thread": meta.get("id", ""), "parent": spawned_parent(meta),
                       "guardian": is_guardian(meta)}
        changed = True
    if changed or len(out) != len(cache):
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(out))
        except OSError:
            pass
    return out


def codex_family(path: Path) -> list[Piece]:
    root = next((p for p in path.parents if p.name == "sessions"), None)
    if root is None:
        return [Piece("codex", path)]
    index = _codex_index(root)
    me = index.get(str(path)) or {}
    main = path
    if me.get("parent"):
        found = [Path(k) for k, v in index.items() if v.get("thread") == me["parent"]]
        main = found[0] if found else path
    thread = (index.get(str(main)) or {}).get("thread")
    out = [] if (index.get(str(main)) or {}).get("guardian") else [Piece("codex", main)]
    out += [Piece("codex", Path(k)) for k, v in sorted(index.items())
            if thread and v.get("parent") == thread and not v.get("guardian") and Path(k) != main]
    if path != main and not me.get("guardian") and Piece("codex", path) not in out:
        out.append(Piece("codex", path))
    return out


def codex_everything(root: Path) -> list[Piece]:
    return [Piece("codex", Path(k)) for k, v in sorted(_codex_index(root).items()) if not v.get("guardian")]


# ---- both ------------------------------------------------------------------------------------------

def family(host: str, path: Path) -> list[Piece]:
    if host == "claude-code":
        return claude_family(claude_main(path))
    if host == "codex":
        return codex_family(path)
    return [Piece(host, path)]


def everything() -> list[Piece]:
    return claude_everything(config.folder("claude_projects")) + codex_everything(config.folder("codex_sessions"))
