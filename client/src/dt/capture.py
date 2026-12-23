"""Capture: send whatever the store lacks, found on disk, never trusting a hook message.

  on_turn(host, path)    at Stop, SubagentStop, PreCompact: the session the message names — found
                         from whichever of its files it names — with all its children and side files.
                         A piece whose file has not changed since it last reached this store is skipped
                         without a request; every other is sent past the store's cursor.
  check(host)            at SessionStart: every piece on this machine against the store in ONE call
                         (`POST /sessions/cursors`); what the store lacks or is behind on is written to a
                         list and sent by a `dt sync` started in the background; if the store lacked
                         anything, a short warning for the agent's context is returned.
  sync()                 sends that list, one piece at a time; one sync at a time (a lock).

Every piece a turn or a sync handles leaves one line in `<state>/<store>/outcomes.jsonl`: its id, host, kind,
the outcome and, for anything but a plain send, the reason (a record of every post and refusal):

  sent        rows were posted past the store's cursor
  held        the store already holds this piece, row for row (recorded without sending)
  unchanged   the file has not changed since it last reached this store (no request)
  differs     the store holds this piece, but rows that differ from what the file reads now (another
              writer's, an older reader's). Nothing is sent and nothing is cut; recorded with the
              store's count and the file's, and not tried again until the file changes
  guardian    a Codex guardian thread: never sent
  failed      not sent, with the reason: a file that cannot be read (named line), a refusal, a service
              error. One piece failing never stops the others; it is tried again at the next check
"""
from __future__ import annotations

import collections
import fcntl
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import disk, service, state
from ._runner import run
from .hosts import _load


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def record(piece: disk.Piece, sid: str, kind: str, outcome: str, detail: str = "") -> None:
    try:
        with (state.folder() / "outcomes.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps({"time": _now(), "id": sid, "host": piece.host, "path": str(piece.path),
                                  "kind": kind, "outcome": outcome, "detail": detail}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _label_path(sid: str) -> Path:
    return state.folder() / "labels" / (sid.replace("/", "__") + ".json")


def _label_sent(sid: str) -> tuple[str, str] | None:
    try:
        data = json.loads(_label_path(sid).read_text())
        return data["kind"], data.get("parent", "")
    except (FileNotFoundError, ValueError, KeyError):
        return None


def _keep_label(sid: str, kind: str, parent: str) -> None:
    try:
        _label_path(sid).parent.mkdir(parents=True, exist_ok=True)
        _label_path(sid).write_text(json.dumps({"kind": kind, "parent": parent, "time": _now()}))
    except OSError:
        pass


def _label_follows(sid: str, kind: str, parent: str, outcome: str) -> str:
    """Keep the store's label equal to the client's. A piece whose messages were sent
    carried its label; one whose file changed with no new message ("held") sends its label on its own when
    it differs from the one last sent. Returns a note for the record, empty when nothing was sent."""
    if not kind:
        return ""
    if outcome == "sent":
        _keep_label(sid, kind, parent)
        return ""
    if outcome != "held" or _label_sent(sid) == (kind, parent):
        return ""
    try:
        answer = service.label(sid, kind, parent)
    except Exception as exc:          # the label is retried at the next change or check
        return f"; label {kind!r} not sent: {type(exc).__name__}: {exc}"
    _keep_label(sid, kind, parent)
    return f"; label {answer.get('was')!r} -> {kind!r}" if answer.get("changed") else ""


def _differs_path(sid: str) -> Path:
    return state.folder() / "differs" / (sid.replace("/", "__") + ".json")


def read_differs(sid: str) -> dict | None:
    try:
        return json.loads(_differs_path(sid).read_text())
    except (FileNotFoundError, ValueError):
        return None


def send(piece: disk.Piece, *, store_count: int | None = None, force: bool = False,
         session: str | None = None) -> tuple[str, str, str]:
    """One piece. Returns (outcome, detail, kind); see the module's list. Never raises for one piece."""
    kind = piece.rough_kind()
    sid = session or piece.id
    try:
        sig = piece.signature()
        kept = state.read(sid)
        if not force and kept and kept.get("signature") == sig and (store_count is None or store_count >= kept["count"]):
            return "unchanged", "", kind
        rows, envelope, guardian = _load(piece.host, piece.path, session, parent=piece.parent_path)
        kind = envelope.get("kind") or kind
        parent = envelope.get("parent") or ""
        if guardian:
            return "guardian", "never sent", kind
        result = run(rows, envelope, signature=sig, store_count=store_count)
    except service.Diverged as exc:
        held = (exc.detail.get("service_cursor") or {}).get("count")
        disk_rows = exc.detail.get("rows")
        try:
            _differs_path(sid).parent.mkdir(parents=True, exist_ok=True)
            _differs_path(sid).write_text(json.dumps({"signature": piece.signature(), "store_count": held,
                                                      "disk_rows": disk_rows, "time": _now()}))
        except OSError:
            pass
        return "differs", f"the store holds {held} rows that differ from the {disk_rows} the file reads now; kept as stored", kind
    except Exception as exc:     # one piece must never stop the rest: recorded with its reason
        return "failed", f"{type(exc).__name__}: {exc}", kind
    if getattr(result, "reset_reason", "") == "adopted":
        return "held", f"{result.cursor.count} rows, recorded without a request" + _label_follows(sid, kind, parent, "held"), kind
    if result.accepted:
        sent = sum(a.received for a in result.accepted)
        _label_follows(sid, kind, parent, "sent")
        return "sent", f"{sent} rows from {result.accepted[0].from_}; the store holds {result.cursor.count}", kind
    return "held", f"{result.cursor.count} rows, the store's cursor is this file's" + _label_follows(sid, kind, parent, "held"), kind


def on_turn(host: str, path: Path, session: str | None = None, *, skip: Path | None = None) -> list[str]:
    lines = []
    try:
        family = disk.family(host, path)
    except Exception as exc:
        return [f"{path}: the session could not be found on disk: {type(exc).__name__}: {exc}"]
    for piece in family:
        if skip is not None and piece.path == skip:
            continue                    # the file the message named, already sent by the caller
        override = session if (session and piece.path == path) else None
        try:
            sid = override or piece.id
        except ValueError as exc:
            record(piece, str(piece.path), piece.rough_kind(), "failed", f"no id: {exc}")
            continue
        outcome, detail, kind = send(piece, session=override)
        record(piece, sid, kind, outcome, detail)
        lines.append(f"{sid}: {outcome}{' — ' + detail if detail else ''}")
    return lines


def _pending_path() -> Path:
    return state.folder() / "pending.json"


def check(host: str = "", *, start_sync: bool = True) -> dict:
    """One request to the store; what it lacks is listed and sent in the background."""
    pieces = disk.everything()
    ids, no_id = {}, []
    for p in pieces:
        try:
            ids[p.id] = p
        except ValueError as exc:
            no_id.append(f"{p.path}: {exc}")
    counts = service.cursors(sorted(ids))
    missing, lost, behind, differs = [], [], [], 0
    for sid, piece in ids.items():
        have = counts.get(sid, 0)
        try:
            sig = piece.signature()
        except OSError:
            continue                    # gone since the walk
        try:
            kept = state.read(sid)
        except ValueError:
            kept = None
        if have == 0:
            missing.append(sid)
        elif kept and have < kept["count"]:
            lost.append(sid)
        elif kept and kept.get("signature") == sig:
            continue
        else:
            d = read_differs(sid)
            if d and d.get("signature") == sig and d.get("store_count") == have:
                differs += 1
                continue
            behind.append(sid)
    todo = [{"id": s, "host": ids[s].host, "path": str(ids[s].path), "store_count": counts.get(s, 0)}
            for s in missing + lost + behind]
    report = {"pieces": len(ids), "missing": len(missing), "lost": len(lost), "to_check": len(behind),
              "differs_known": differs, "no_id": no_id,
              "missing_by_kind": dict(collections.Counter(ids[s].rough_kind() for s in missing + lost))}
    if todo:
        _pending_path().write_text(json.dumps({"report": report, "pieces": todo}))
        if start_sync:
            _start_sync()
    report["maintenance"] = dict(service.last_maintenance)
    report["warning"] = warning(report)
    return report


#: How long the store's maintenance may go without finishing a job before the agent is told.
MAINTENANCE_QUIET_HOURS = 24


def maintenance_warning(m: dict, now: datetime | None = None) -> str:
    """A sentence for the agent when the store's maintenance has stopped: no job finished in a day."""
    if not m or not m.get("known"):
        return ""
    at = m.get("last_finished")
    now = now or datetime.now(timezone.utc)
    if at:
        try:
            when = datetime.fromisoformat(at[:19] + "+00:00")     # whole seconds, UTC
        except ValueError:
            when = None
        if when is not None and (now - when).total_seconds() < MAINTENANCE_QUIET_HOURS * 3600:
            return ""
        since = f"since {at[:16].replace('T', ' ')} UTC"
    else:
        since = "ever"
    return (f"Memory store: its maintenance (compaction, index updates, old-version cleanup) has not finished a "
            f"job {since}. The store slows down until it does. Tell the user this at the start of your reply, "
            f"in one sentence.")


def warning(report: dict) -> str:
    stalled = maintenance_warning(report.get("maintenance") or {})
    capture = _capture_warning(report)
    return " ".join(x for x in (capture, stalled) if x)


def _capture_warning(report: dict) -> str:
    gone = report["missing"] + report["lost"]
    if not gone:
        return ""
    kinds = ", ".join(f"{n} {k}" for k, n in sorted(report["missing_by_kind"].items(), key=lambda kv: -kv[1]))
    return (f"Memory capture: {gone} piece(s) on this machine were missing from the memory store ({kinds}). "
            f"They are being sent now, in the background. Tell the user this at the start of your reply, in "
            f"one sentence, so they know the store had a gap.")


def _start_sync() -> None:
    log = state.folder() / "sync.log"
    exe = Path(sys.executable).parent / "dt"
    argv = [str(exe), "sync"] if exe.exists() else [sys.executable, "-m", "dt.cli", "sync"]
    with open(log, "a") as out:
        subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True,
                         env=os.environ.copy())


def sync() -> dict:
    """Send the list the last check wrote. One at a time: a second sync finds the lock held and stops."""
    lock = open(state.folder() / "sync.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return {"skipped": "another sync is running"}
    try:
        path = _pending_path()
        if not path.exists():
            return {"sent": 0}
        todo = json.loads(path.read_text())["pieces"]
        done = collections.Counter()
        for item in todo:
            piece = disk.Piece(item["host"], Path(item["path"]))
            outcome, detail, kind = send(piece, store_count=item["store_count"])
            done[outcome] += 1
            record(piece, item["id"], kind, outcome, detail)
            state.log("sync", item["host"], item["id"], f"{outcome}: {detail}" if detail else outcome)
        path.unlink(missing_ok=True)
        return dict(done)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
