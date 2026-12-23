"""Check and sync over an explicit conversation list.

Behind DT_FLAG_BEHIND_LIST (feature flag; on by default; set to 0/false/no/off to disable), read from the environment of the
process that runs this client (such as the Gateway Service). Off, `dt behind` and `dt sync --pieces` do not exist
(argparse refuses them with exit 2) and every other command is exactly as before.

    dt behind [FILE]            FILE (or `-`, the default: stdin) holds {"conversations": [{"host", "path"}, ...]};
                                stdout: a warning (when there is one: `dt check`'s, worded for a list that sends
                                nothing), then one JSON object
                                {"pieces": [{"id", "host", "path", "store_count", "rows", ...}], "total", ...}
    dt sync --pieces FILE       FILE (or `-`) holds that object, or {"pieces": [...]} with any part of its list

An entry is a document and the label to read it under: `claude-code` (a Claude chat file), `codex` (a Codex rollout
file), or a spool label (`pioneer`, and with DT_FLAG_OPEN_AGENT_LABEL on any agent's: `antigravity`, ...) for a
Gateway spool document. The client expands each into its pieces, as a turn's capture does (disk.family): a Claude
chat's sub-agents and side files, a Codex session's spawned threads (never a guardian). A spool document is one piece.

An entry whose path is a folder, under `claude-code`, is the folder the agent keeps its conversations in (its
projects root, `~/.claude/projects` or an agent folder's): it reaches what no chat file leads to, the session folders
whose chat file is gone and every project's memory files (`<project>/memory/**`). The chat files in it are not
taken from the folder; they come as their own entries.

Each piece is compared with the store in one read-only call (`POST /sessions/cursors`). A piece is lacking when the
store holds fewer rows than this client reads from it now: `missing` (the store holds none), `lost` (fewer than this
client once sent), `behind`. Its rows are counted with the client's own reader, and only when the file changed since
it last reached this store (its signature, size and time); a piece the store holds row for row is not listed. A piece
known to differ is not listed again until its file changes, as in `dt check`. Nothing is sent, nothing is
written to the store, no list is left for a background sync; `dt sync --pieces` sends what it is handed.
"""
from __future__ import annotations

import collections
import fcntl
import json
import os
import sys
from pathlib import Path

from . import capture, disk, service, state
from .hosts import _load
from .models import agent_label, flag_default_on

FLAG_BEHIND_LIST = "DT_FLAG_BEHIND_LIST"


def on() -> bool:
    """Whether DT_FLAG_BEHIND_LIST is on (read on every call; on by default)."""
    return flag_default_on(FLAG_BEHIND_LIST)


def _read(source: str):
    text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except ValueError as exc:
        raise ValueError(f"the list is not JSON: {exc}") from exc


def _pieces(conversations: list) -> tuple[list[tuple[disk.Piece, str]], list[dict]]:
    """Every piece of every listed conversation, each with the listed path it came from; and the entries refused."""
    out, refused = [], []
    for entry in conversations:
        host, path = (entry.get("host"), entry.get("path")) if isinstance(entry, dict) else (None, None)
        if not isinstance(host, str) or not isinstance(path, str) or not path:
            refused.append({"host": host, "path": path, "why": "an entry is {\"host\": <label>, \"path\": <document>}"})
            continue
        try:
            agent_label(host)
        except ValueError as exc:
            refused.append({"host": host, "path": path, "why": str(exc)})
            continue
        document = Path(path)
        try:
            if document.is_dir():
                if host != "claude-code":
                    refused.append({"host": host, "path": path,
                                    "why": "a folder is read only under claude-code (orphan session folders, "
                                           "project memory files)"})
                    continue
                found = disk.claude_kept(document)
            elif not document.is_file():
                refused.append({"host": host, "path": path, "why": "no such file"})
                continue
            else:
                found = disk.family(host, document)
        except Exception as exc:          # one entry must never stop the rest
            refused.append({"host": host, "path": path, "why": f"{type(exc).__name__}: {exc}"})
            continue
        out += [(piece, path) for piece in found]
    return out, refused


def check(conversations: list) -> dict:
    """Return the pieces the store lacks among the listed conversations, with their ids and the store's counts."""
    if not isinstance(conversations, list):
        raise ValueError('the list is {"conversations": [{"host": <label>, "path": <document>}, ...]}')
    found, refused = _pieces(conversations)
    ids: dict[str, tuple[disk.Piece, str]] = {}
    unreadable = []
    for piece, conversation in found:
        try:
            sid = piece.id
        except (OSError, ValueError, KeyError) as exc:
            unreadable.append({"id": "", "host": piece.host, "path": str(piece.path), "store_count": None,
                               "why": f"no id: {type(exc).__name__}: {exc}"})
            continue
        ids.setdefault(sid, (piece, conversation))
    counts = service.cursors(sorted(ids)) if ids else {}
    lacking, differs = [], 0
    for sid, (piece, conversation) in ids.items():
        have = counts.get(sid, 0)
        try:
            sig = piece.signature()
        except OSError:
            continue                    # gone since the listing
        try:
            kept = state.read(sid)
        except ValueError:
            kept = None
        why, rows, kind = "", None, piece.rough_kind()
        if kept and have < kept["count"]:
            why, rows = "lost", kept["count"]
        elif kept and kept.get("signature") == sig:
            continue                    # unchanged since it reached this store, which holds it
        else:
            known = capture.read_differs(sid)
            if known and known.get("signature") == sig and known.get("store_count") == have:
                differs += 1
                continue
            try:
                read, envelope, guardian = _load(piece.host, piece.path, parent=piece.parent_path)
            except Exception as exc:
                unreadable.append({"id": sid, "host": piece.host, "path": str(piece.path), "store_count": have,
                                   "why": f"{type(exc).__name__}: {exc}"})
                continue
            if guardian:
                continue
            rows, kind = len(read), envelope.get("kind") or kind
            if rows <= have:
                continue
            why = "missing" if have == 0 else "behind"
        lacking.append({"id": sid, "host": piece.host, "path": str(piece.path), "store_count": have, "rows": rows,
                        "kind": kind, "why": why, "conversation": conversation})
    by_why = collections.Counter(p["why"] for p in lacking)
    report = {"pieces": lacking, "total": len(ids),
              "missing": by_why["missing"], "lost": by_why["lost"], "behind": by_why["behind"],
              "differs_known": differs, "unreadable": unreadable, "refused": refused,
              "missing_by_kind": dict(collections.Counter(p["kind"] for p in lacking if p["why"] != "behind")),
              "maintenance": dict(service.last_maintenance) if ids else {}}
    report["warning"] = warning(report)
    return report


def warning(report: dict) -> str:
    """`dt check`'s warning, the counts and kinds alike, saying only that the pieces are missing: `dt behind` sends
    nothing (the Gateway does), so it never says they are being sent. The maintenance sentence is `dt check`'s."""
    stalled = capture.maintenance_warning(report.get("maintenance") or {})
    gone = report["missing"] + report["lost"]
    lacking = ""
    if gone:
        kinds = ", ".join(f"{n} {k}" for k, n in sorted(report["missing_by_kind"].items(), key=lambda kv: -kv[1]))
        lacking = (f"Memory capture: {gone} piece(s) on this machine are missing from the memory store ({kinds}). "
                   f"Tell the user this at the start of your reply, in one sentence, so they know the store has a "
                   f"gap.")
    return " ".join(x for x in (lacking, stalled) if x)


def check_from(source: str) -> dict:
    given = _read(source)
    if not isinstance(given, dict) or "conversations" not in given:
        raise ValueError('the list is {"conversations": [{"host": <label>, "path": <document>}, ...]}')
    return check(given["conversations"])


def sync(pieces: list) -> dict:
    """Send the pieces handed in (`dt behind`'s, or part of them), one at a time, each past the store's
    cursor; under the client's one sync lock, as `dt sync`. Every piece leaves its outcome (capture's list)."""
    if not isinstance(pieces, list):
        raise ValueError('the pieces are {"pieces": [{"id", "host", "path", "store_count"}, ...]}')
    for item in pieces:
        if not (isinstance(item, dict) and isinstance(item.get("id"), str) and isinstance(item.get("path"), str)
                and isinstance(item.get("host"), str) and isinstance(item.get("store_count"), int)):
            raise ValueError(f"not a piece of the check's answer: {item!r}")
        if item["host"] != "side":
            agent_label(item["host"])
    lock = open(state.folder() / "sync.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return {"skipped": "another sync is running", "done": {}, "pieces": []}
    try:
        done, outcomes = collections.Counter(), []
        for item in pieces:
            piece = disk.Piece(item["host"], Path(item["path"]))
            outcome, detail, kind = capture.send(piece, store_count=item["store_count"])
            done[outcome] += 1
            capture.record(piece, item["id"], kind, outcome, detail)
            state.log("sync", item["host"], item["id"], f"{outcome}: {detail}" if detail else outcome)
            outcomes.append({"id": item["id"], "outcome": outcome, "detail": detail})
        return {"done": dict(done), "pieces": outcomes}
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def sync_from(source: str) -> dict:
    given = _read(source)
    pieces = given.get("pieces") if isinstance(given, dict) else given
    return sync(pieces)
