"""Host readers and private envelope extraction; no cursor or service knowledge.

Each piece carries what it is and where it came from. Ids, kinds and parents follow the capture rules
read from the host transcript folders:

  Claude Code  <project>/<uuid>.jsonl                          conversation | sdk-run | nothing-said
               <project>/<uuid>/subagents/**/agent-*.jsonl     sub-agent | compaction | side-question | workflow
               <project>/<uuid>/{tool-results,session-memory,workflows}/**, <project>/memory/**   side-file
  Codex        sessions/YYYY/MM/DD/rollout-*.jsonl             conversation | nothing-said | spawned-thread | sdk-run
                                                               (a guardian thread is never a piece; a scripted
                                                               run, `codex exec`, is an sdk-run)

An id is the path below the host's root with `/` as `__` and the `.jsonl` dropped (a side file keeps its
whole name). A child's parent is the session whose folder it is in; a Codex spawned thread's parent is
the session whose file name ends in its `parent_thread_id`.
"""
import json
from pathlib import Path

from . import claude_code, codex, pioneer, side
from ..models import read_as

_READERS = {"claude-code": claude_code.rows, "codex": codex.rows, "pioneer": pioneer.rows}
SIDE_FOLDERS = ("tool-results", "session-memory", "workflows")
KINDS = ("conversation", "sub-agent", "compaction", "side-question", "workflow", "spawned-thread", "sdk-run",
         "side-file", "nothing-said")


def _claude_session_folder(transcript: Path) -> Path | None:
    """The `<uuid>` folder a Claude Code child sits under (the parent of its nearest `subagents`)."""
    for ancestor in transcript.parents:
        if ancestor.name == "subagents":
            return ancestor.parent
    return None


def _session_id(host: str, transcript: Path, parent: Path | None = None) -> str:
    if host == "claude-code":
        folder = _claude_session_folder(transcript)
        if folder is not None:
            main = parent if parent is not None else folder.with_suffix(".jsonl")
            if parent is None and not main.exists():
                raise ValueError("sub-agent transcript needs its parent transcript path")
            rel = transcript.relative_to(main.with_suffix("")).with_suffix("")
            return _session_id(host, main) + "__" + "__".join(rel.parts)
        return transcript.parent.name + "__" + transcript.stem
    if host == "codex":
        sessions = next((p for p in transcript.parents if p.name == "sessions"), None)
        if sessions is None:
            raise ValueError("Codex transcript needs an ancestor named sessions or explicit --session")
        return "__".join(transcript.relative_to(sessions).with_suffix("").parts)
    return json.loads(transcript.read_text(encoding="utf-8"))["id"]


def codex_meta(transcript: Path) -> dict:
    """The first `session_meta` payload of a Codex transcript (its first line, in practice)."""
    with transcript.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                event = json.loads(line)
                if event.get("type") == "session_meta":
                    return event.get("payload") or {}
    return {}


def _mentions_guardian(value) -> bool:
    if value == "guardian":
        return True
    if isinstance(value, dict):
        return any(k == "guardian" or _mentions_guardian(v) for k, v in value.items())
    return False


def is_guardian(meta: dict) -> bool:
    """A Codex guardian thread: `source` = "guardian", or a sub-agent source naming it anywhere — the real
    marker is {"subagent": {"other": "guardian"}} — or `thread_source` "guardian_review"."""
    return _mentions_guardian(meta.get("source")) or meta.get("thread_source") == "guardian_review"


def is_scripted(meta: dict) -> bool:
    """A Codex run started by a program, not a person: `codex exec` writes `originator` "codex_exec" and `source`
    "exec" on its first `session_meta`. Classified as an `sdk-run` like an Agent SDK run so it is never narrated."""
    return meta.get("originator") == "codex_exec" or meta.get("source") == "exec"


def spawned_parent(meta: dict) -> str | None:
    """A spawned thread's parent thread id, or None when it is not a spawned thread."""
    source = meta.get("source")
    marker = source.get("subagent") if isinstance(source, dict) else None
    if isinstance(marker, dict) and isinstance(marker.get("thread_spawn"), dict):
        return marker["thread_spawn"].get("parent_thread_id") or meta.get("parent_thread_id") or ""
    return None


def claude_child_kind(transcript: Path) -> str:
    folder = _claude_session_folder(transcript)
    if folder is not None and "workflows" in transcript.relative_to(folder).parts:
        return "workflow"
    if transcript.name.startswith("agent-acompact-"):
        return "compaction"
    if transcript.name.startswith("agent-aside_question-"):
        return "side-question"
    return "sub-agent"


def _claude_entrypoint(transcript: Path) -> str:
    with transcript.open(encoding="utf-8") as stream:
        for line in stream:
            if '"entrypoint"' in line:
                try:
                    found = json.loads(line).get("entrypoint")
                except json.JSONDecodeError:
                    continue
                if found:
                    return found
    return ""


def _codex_completed(transcript: Path) -> bool:
    with transcript.open(encoding="utf-8") as stream:
        return any('"task_complete"' in line for line in stream)


def _codex_parent_id(transcript: Path, thread: str) -> str:
    sessions = next((p for p in transcript.parents if p.name == "sessions"), None)
    if not thread or sessions is None:
        return ""
    found = sorted(sessions.rglob(f"rollout-*-{thread}.jsonl"))
    return _session_id("codex", found[0]) if found else ""


def _load(host: str, transcript: Path, session: str | None = None,
          *, parent: Path | None = None) -> tuple[list, dict, bool]:
    if host == "side":
        return side.load(transcript, session)
    guardian = False
    kind, parent_id, forked_from = "", "", ""
    subagent = False
    if host == "codex":
        meta = codex_meta(transcript)
        guardian = is_guardian(meta)
        thread = spawned_parent(meta)
        normalized = [] if guardian else _READERS[read_as(host)](transcript)
        if thread is not None:
            subagent, kind, parent_id = True, "spawned-thread", _codex_parent_id(transcript, thread)
        elif is_scripted(meta):
            kind = "sdk-run"
        else:
            kind = "conversation" if _codex_completed(transcript) else "nothing-said"
        if thread is None and meta.get("forked_from_id"):
            # A user-initiated fork names the conversation it was forked from; the store checks its
            # fingerprint's finding against it (a cross-check only, never how forks are found)
            forked_from = _codex_parent_id(transcript, meta["forked_from_id"])
    else:
        normalized = _READERS[read_as(host)](transcript)
    inferred = _session_id(host, transcript, parent) if session is None else session
    title = project = ""
    if read_as(host) == "pioneer":
        spool = json.loads(transcript.read_text(encoding="utf-8"))
        inferred = spool["id"]
        title, project = spool.get("title", ""), spool.get("project", "")
        # The spool's own answers: what the piece is, the session it was
        # started in, and whether it is a child, as the Claude Code and Codex readers answer them.
        kind = spool.get("kind", "") or ""
        parent_id = spool.get("parent", "") or ""
        subagent = bool(spool.get("is_subagent", False))
    elif host == "claude-code":
        folder = _claude_session_folder(transcript)
        if folder is not None:
            main = parent if parent is not None else folder.with_suffix(".jsonl")
            subagent, kind, parent_id = True, claude_child_kind(transcript), _session_id(host, main)
        elif _claude_entrypoint(transcript) in ("sdk-py", "sdk-cli"):
            kind = "sdk-run"
        else:
            kind = "conversation" if any(r.role == "assistant" for r in normalized) else "nothing-said"
    session = session if session is not None else inferred
    if not isinstance(session, str) or not session or '"' in session or "'" in session:
        raise ValueError("session id must be non-empty and carry no quote character")
    envelope = dict(writer=host, source=host, session=session, title=title, project=project,
                    created=min((r.ts for r in normalized if r.ts), default=""), is_subagent=bool(subagent),
                    kind=kind, parent=parent_id)
    if forked_from:
        envelope["forked_from"] = forked_from
    return normalized, envelope, guardian
