"""readlog.py — an opt-in log of every table read the tools make.

Off unless `DT_READ_LOG` names a folder; then each process appends one JSON line per read to
`<folder>/py-<pid>.jsonl` (one file per process, so lines from parallel jobs never interleave).
Off, `wrap` hands back the dataset untouched: nothing is added to any read.

It sits at the two places the tools open a table — `store.PathDB.open_table` and `hot_buffer._open`
(and `maintain.py`'s own opens) — so no caller changes. Each line carries:

    table, version, op (open / to_table / count_rows / take / scan / nearest), the filter and columns
    asked, rows and bytes returned, bytes and requests actually read from storage (the dataset's own
    IO counters), milliseconds, the part (program and job), and the caller: the innermost function
    of ours that asked, and the chain above it — the reason the read happened.

Storage bytes come from `io_stats_incremental`, which counts per open dataset; two threads reading
one dataset at the same moment can each see part of the other's bytes. The total stays right.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time

_DIR = os.environ.get("DT_READ_LOG") or ""
_LOCK = threading.Lock()
_FILE = None
_HERE = os.path.dirname(os.path.abspath(__file__))
_SKIP = {os.path.join(_HERE, "readlog.py"), os.path.join(_HERE, "store.py")}
_IN = re.compile(r"IN \(([^()]*)\)")
#: Plumbing in hot_buffer.py that only opens or chunks a read for its caller: the caller is the reason.
_PLUMBING = {"_open", "_home", "_read", "_where_in", "_in_chunks"}


def on() -> bool:
    return bool(_DIR)


def _part() -> str:
    argv = [os.path.basename(a) for a in sys.argv[:3]]
    stage = os.environ.get("JOB_STAGE")
    return (stage + ": " if stage else "") + " ".join(argv)


def _caller() -> tuple[str, str]:
    """The innermost function of ours that asked (file:function:line), and the chain of ours above it."""
    f = sys._getframe(1)
    chain = []
    while f is not None and len(chain) < 6:
        path = f.f_code.co_filename
        if path.startswith(_HERE) and path not in _SKIP and f.f_code.co_name not in _PLUMBING:
            chain.append(f"{os.path.basename(path)}:{f.f_code.co_name}:{f.f_lineno}")
        f = f.f_back
    return (chain[0] if chain else "?"), " < ".join(chain[1:])


def _short(where) -> str | None:
    if where is None:
        return None
    s = _IN.sub(lambda m: f"IN ({m.group(1).count(',') + 1} values)", str(where))
    return s[:200]


def _write(rec: dict) -> None:
    global _FILE
    with _LOCK:
        if _FILE is None:
            os.makedirs(_DIR, exist_ok=True)
            _FILE = open(os.path.join(_DIR, f"py-{os.getpid()}.jsonl"), "a", buffering=1)
        _FILE.write(json.dumps(rec, separators=(",", ":")) + "\n")


def _log(ds, table: str, op: str, t0: float, result=None, **asked) -> None:
    try:
        io = ds.io_stats_incremental()
        io_bytes, io_reqs = io.read_bytes, io.read_iops
    except Exception:
        io_bytes = io_reqs = None
    rows = nbytes = None
    if result is not None:
        if isinstance(result, int):
            rows = result
        else:
            rows, nbytes = getattr(result, "num_rows", None), getattr(result, "nbytes", None)
    caller, why = _caller()
    rec = {"t": round(t0, 3), "pid": os.getpid(), "part": _part(), "job": os.environ.get("JOB_ID"),
           "session": os.environ.get("JOB_SESSION"), "table": table, "op": op,
           "version": getattr(ds, "version", None), "rows": rows, "bytes": nbytes,
           "io_bytes": io_bytes, "io_reqs": io_reqs, "ms": round((time.time() - t0) * 1000, 1),
           "caller": caller, "why": why}
    for k, v in asked.items():
        if v is not None:
            rec[k] = _short(v) if k == "filter" else v
    _write(rec)


class _Scanner:
    def __init__(self, ds, sc, table, asked):
        self._ds, self._sc, self._table, self._asked = ds, sc, table, asked

    def to_table(self):
        t0 = time.time()
        out = self._sc.to_table()
        _log(self._ds, self._table, self._asked.pop("_op", "scan"), t0, out, **self._asked)
        return out

    def count_rows(self):
        t0 = time.time()
        out = self._sc.count_rows()
        _log(self._ds, self._table, "count_rows", t0, out, **self._asked)
        return out

    def __getattr__(self, name):
        return getattr(self._sc, name)


class Logged:
    """A dataset whose reads are logged. Everything else passes straight through."""

    def __init__(self, ds, table: str):
        self._ds, self._table = ds, table

    def __getattr__(self, name):
        return getattr(self._ds, name)

    def to_table(self, *a, **kw):
        t0 = time.time()
        out = self._ds.to_table(*a, **kw)
        _log(self._ds, self._table, "nearest" if kw.get("nearest") else "to_table", t0, out,
             filter=kw.get("filter"), columns=kw.get("columns"), limit=kw.get("limit"))
        return out

    def count_rows(self, *a, **kw):
        t0 = time.time()
        out = self._ds.count_rows(*a, **kw)
        _log(self._ds, self._table, "count_rows", t0, out, filter=(a[0] if a else kw.get("filter")))
        return out

    def take(self, indices, *a, **kw):
        t0 = time.time()
        out = self._ds.take(indices, *a, **kw)
        _log(self._ds, self._table, "take", t0, out, columns=kw.get("columns"))
        return out

    def scanner(self, *a, **kw):
        asked = {"filter": kw.get("filter"), "columns": kw.get("columns"), "limit": kw.get("limit"),
                 "_op": "nearest" if kw.get("nearest") else "scan"}
        return _Scanner(self._ds, self._ds.scanner(*a, **kw), self._table, asked)


def wrap(ds, table: str, opened_at: float | None = None):
    """The dataset, logged when `DT_READ_LOG` is set; untouched otherwise. Logs the open itself too: an
    open reads the table's manifest from storage, and a program per conversation pays it every time."""
    if not _DIR:
        return ds
    _log(ds, table, "open", opened_at or time.time())
    return Logged(ds, table)
