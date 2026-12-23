"""storesvc.py — the reads the store service answers from memory.

The tools used to read the Hot Buffer and search the vector map themselves, and each did it by reading the
table from storage: a lookup of a few items read a large share of the buffer, and every nearest-point search
read about 145 MB of the map. The store service now keeps both ready — the buffer in memory, kept exact by
its version; the map's index loaded — and these calls ask it.

On only where `DT_STORE_SERVICE` names the service (it sets it for every program it starts; the hourly script
sets it from its `--base`) and the call is about the environment's own store. Off, the tools read the tables
as before, which is what the tests do.

    buffer_version() -> int
    buffer_query(filter=None, columns=None, limit=None) -> pyarrow.Table
    map_nearest(column, vector, filter, columns, k, minimum_nprobes=20, version=None) -> pyarrow.Table
"""
from __future__ import annotations

import json
import os
import urllib.request

import pyarrow as pa
import pyarrow.ipc as ipc

#: How long a read may take before it is asked again; a slow answer is not a failure.
TIMEOUT_S = 600


def base() -> str:
    return (os.environ.get("DT_STORE_SERVICE") or "").rstrip("/")


def on() -> bool:
    return bool(base())


def _post(path: str, body: dict) -> tuple[bytes, dict]:
    req = urllib.request.Request(base() + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return r.read(), dict(r.headers)


def _table(raw: bytes) -> pa.Table:
    return ipc.open_stream(pa.BufferReader(raw)).read_all()


def buffer_version() -> int:
    with urllib.request.urlopen(base() + "/buffer/version", timeout=TIMEOUT_S) as r:
        return int(json.loads(r.read())["version"])


def buffer_query(filter: str | None = None, columns: list[str] | None = None,
                 limit: int | None = None) -> tuple[pa.Table, int]:
    """The buffer's rows matching `filter` (Lance's SQL), with `columns` when named; and the version answered at."""
    raw, headers = _post("/buffer/query", {"filter": filter, "columns": list(columns) if columns else None,
                                           "limit": limit})
    version = int({k.lower(): v for k, v in headers.items()}.get("x-buffer-version", -1))
    return _table(raw), version


def map_nearest(column: str, vector, filter: str | None, columns: list[str], k: int,
                minimum_nprobes: int = 20, version: int | None = None) -> pa.Table:
    """The `k` map rows nearest `vector` by cosine, `filter` a prefilter, at `version` (the last flush's)."""
    raw, _ = _post("/map/nearest", {"column": column, "vector": [float(x) for x in vector], "filter": filter,
                                    "columns": list(columns), "k": int(k), "minimum_nprobes": minimum_nprobes,
                                    "version": version})
    return _table(raw)


class ServiceBuffer:
    """The Hot Buffer as the tools use a Lance dataset, its reads answered by the store service from memory.
    A write (an update, a delete) goes to the table itself, opened only then; the service sees it by the
    table's version at the next read."""

    def __init__(self, open_real):
        self._open_real = open_real
        self._real = None
        self._schema = None

    def _ds(self):
        if self._real is None:
            self._real = self._open_real()
        return self._real

    @property
    def version(self) -> int:
        return buffer_version()

    @property
    def schema(self) -> pa.Schema:
        if self._schema is None:
            self._schema = buffer_query(filter="false", limit=0)[0].schema
        return self._schema

    def to_table(self, columns=None, filter=None, limit=None, **kw):
        if kw:                                  # anything else (a vector search, an offset) as before
            return self._ds().to_table(columns=columns, filter=filter, limit=limit, **kw)
        return buffer_query(filter=filter, columns=columns, limit=limit)[0]

    def count_rows(self, filter=None, **kw):
        if kw:
            return self._ds().count_rows(filter, **kw)
        return buffer_query(filter=filter, columns=["instance_id"])[0].num_rows

    def __getattr__(self, name):
        return getattr(self._ds(), name)
