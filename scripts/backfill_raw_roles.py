#!/usr/bin/env python3
"""backfill_raw_roles.py — Opt-in historical backfill for structured non-human `raw` roles.

Safety guards:
  - `--dry-run` is the DEFAULT; requires explicit `--apply` to mutate `raw` or `session_stats`.
  - Targets INACTIVE/completed sessions only by default (`--inactive-hours 24`) to avoid
    `dt/post.py` `Diverged` errors on live sessions unless `--include-active` is explicitly passed.
  - Refuses Production `graph-tables` unless `--allow-prod` is explicitly passed.
  - Leaves `session_cache`, tiles, and vectors untouched.
  - Uses the exact same `dt.classify.classify_unmarked_user_text` classifier as live writers.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_MEMORY_DIR = _SCRIPT_DIR.parent


def _resolve_classify_path() -> Path:
    """Locate `dt/classify.py` in either the standalone `memory/` export or a monorepo checkout."""
    standalone = _MEMORY_DIR / "client" / "src" / "dt" / "classify.py"
    if standalone.is_file():
        return standalone
    if len(_SCRIPT_DIR.parents) > 3:
        monorepo = _SCRIPT_DIR.parents[3] / "spikes" / "the-plugin" / "harness" / "src" / "dt" / "classify.py"
        if monorepo.is_file():
            return monorepo
    return standalone


_CLASSIFY_PATH = _resolve_classify_path()


def _load_classifier():
    """Load `dt/classify.py` directly (pure stdlib) without importing `dt/__init__.py` (which pulls `httpx`)."""
    spec = importlib.util.spec_from_file_location("dt_classify", _CLASSIFY_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load classifier from {_CLASSIFY_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.classify_unmarked_user_text


classify_unmarked_user_text = _load_classifier()

PROD_PROTECTED_BUCKETS = frozenset({"graph", "graph-tables"})


def _uri_bucket(uri: str) -> str:
    low = uri.lower()
    for prefix in ("s3://", "s3a://"):
        if low.startswith(prefix):
            return uri[len(prefix):].split("/", 1)[0]
    return ""


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _narratable_row(role: str, kind: str, text: str) -> bool:
    said = bool((text or "").strip())
    if kind == "message":
        return role == "user" and said
    if kind == "mail":
        return role == "mail" and said
    if kind in ("response", "thinking"):
        return said
    if kind == "tool_call":
        return True
    return False


def _sql_quote(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def plan_and_backfill(
    db,
    *,
    apply: bool = False,
    sessions: list[str] | None = None,
    inactive_hours: float = 24.0,
    include_active: bool = False,
    now: datetime | None = None,
) -> dict:
    """Scan `raw` `("user", "message")` rows, classify with the shared envelope matcher, and optionally apply."""
    now_utc = now or datetime.now(timezone.utc)
    cutoff = now_utc - timedelta(hours=inactive_hours)

    raw_tbl = db.open_table("raw")
    has_stats = "session_stats" in (
        db.list_tables().tables if hasattr(db, "list_tables") else db.table_names()
    )
    stats_by_session: dict[str, dict] = {}
    if has_stats:
        stats_tbl = db.open_table("session_stats")
        for r in stats_tbl.search().limit(2_000_000).to_arrow().to_pylist():
            stats_by_session[r["session"]] = r

    where = "role = 'user' AND kind = 'message'"
    if sessions:
        in_list = ", ".join(_sql_quote(s) for s in sessions)
        where += f" AND session IN ({in_list})"

    user_rows = raw_tbl.search().where(where).limit(5_000_000).to_arrow().to_pylist()

    # Determine per-session last_ts to enforce inactive-only default guard.
    session_last_ts: dict[str, datetime | None] = {}
    for sid, st in stats_by_session.items():
        session_last_ts[sid] = _parse_ts(st.get("last_ts")) or _parse_ts(st.get("created"))
    for r in user_rows:
        sid = r["session"]
        ts = _parse_ts(r.get("ts"))
        if ts is not None and (session_last_ts.get(sid) is None or ts > session_last_ts[sid]):
            session_last_ts[sid] = ts

    flips: list[dict] = []
    skipped_active_sessions: set[str] = set()
    by_target: Counter = Counter()
    touched_sessions: set[str] = set()

    for r in user_rows:
        sid = r["session"]
        if not include_active:
            last_t = session_last_ts.get(sid)
            if last_t is not None and last_t > cutoff:
                skipped_active_sessions.add(sid)
                continue
        new_role, new_kind = classify_unmarked_user_text(r.get("text") or "")
        if (new_role, new_kind) != ("user", "message"):
            updated = dict(r)
            updated["role"] = new_role
            updated["kind"] = new_kind
            flips.append(updated)
            by_target[f"{new_role}:{new_kind}"] += 1
            touched_sessions.add(sid)

    stats_updated = 0
    if apply and flips:
        # Upsert flipped rows on primary key `id` (leaves session_cache, tiles, and vectors untouched).
        raw_tbl.merge_insert("id").when_matched_update_all().execute(flips)

        if has_stats and touched_sessions:
            stats_tbl = db.open_table("session_stats")
            updated_stats: list[dict] = []
            for sid in sorted(touched_sessions):
                st = stats_by_session.get(sid)
                if st is None:
                    continue
                s_rows = (
                    raw_tbl.search()
                    .where(f"session = {_sql_quote(sid)}")
                    .select(["seq", "role", "kind", "text"])
                    .limit(2_000_000)
                    .to_arrow()
                    .to_pylist()
                )
                turns = sum(1 for x in s_rows if x["role"] in ("user", "mail", "assistant"))
                replies = sum(1 for x in s_rows if x["role"] == "assistant")
                narr_seqs = [
                    x["seq"]
                    for x in s_rows
                    if _narratable_row(x["role"], x["kind"], x.get("text") or "")
                ]
                new_st = dict(st)
                new_st["turns"] = turns
                new_st["replies"] = replies
                new_st["narratable"] = len(narr_seqs)
                new_st["narratable_last"] = max(narr_seqs) if narr_seqs else -1
                updated_stats.append(new_st)
            if updated_stats:
                stats_tbl.merge_insert("session").when_matched_update_all().execute(updated_stats)
                stats_updated = len(updated_stats)

    return {
        "mode": "apply" if apply else "dry-run",
        "scanned_user_rows": len(user_rows),
        "flipped_rows": len(flips),
        "by_target": dict(by_target),
        "touched_sessions": len(touched_sessions),
        "skipped_active_sessions": len(skipped_active_sessions),
        "stats_updated": stats_updated,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uri", required=True, help="Local LanceDB directory or S3 bucket URI.")
    ap.add_argument("--bucket", default="", help="Bucket name (used for Prod safety check).")
    ap.add_argument("--session", action="append", default=[], help="Restrict to specific session id(s).")
    ap.add_argument("--inactive-hours", type=float, default=24.0, help="Skip sessions active within N hours (default: 24).")
    ap.add_argument("--include-active", action="store_true", help="Include recently active sessions (risks dt Diverged on live writers).")
    ap.add_argument("--apply", action="store_true", help="Apply updates to raw and session_stats (default is dry-run).")
    ap.add_argument("--allow-prod", action="store_true", help="Required alongside --apply when targeting Prod graph-tables.")
    args = ap.parse_args(argv)

    candidates = {args.bucket, os.environ.get("S3_BUCKET", ""), _uri_bucket(args.uri)}
    protected_hits = sorted(b for b in candidates if b in PROD_PROTECTED_BUCKETS)
    if args.apply and protected_hits and not args.allow_prod:
        sys.exit(
            f"refused: bucket {protected_hits[0]!r} is Production-protected; "
            f"pass --allow-prod only with explicit owner approval"
        )

    import lancedb
    db = lancedb.connect(args.uri)
    report = plan_and_backfill(
        db,
        apply=args.apply,
        sessions=args.session or None,
        inactive_hours=args.inactive_hours,
        include_active=args.include_active,
    )
    import json
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
