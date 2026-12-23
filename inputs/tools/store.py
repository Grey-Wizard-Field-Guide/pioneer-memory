"""LanceDB store access — the ONE home of the graph (docs/in-flux.md §1).

There is **no JSON handoff**. The pipeline stages import this and write straight to the
store on object storage (SeaweedFS local → S3 cloud via the `S3_*` env seam); `layout.py`
reads vectors back from the store and writes positions back as columns. Nothing downstream
reads a `.json` data file — the api reads the store, the viz reads the api.

    docker compose -f infra/docker-compose.yml up -d
    set -a; . infra/.env; set +a
    uv run --with lancedb python database/store.py verify   # read-back check
"""
from __future__ import annotations

import os
import sys
import time

import lancedb


def storage_options() -> dict:
    """S3 connection from the env seam (infra/.env). The one thing that differs local↔cloud."""
    return {
        "endpoint": os.environ["S3_ENDPOINT"],
        "region": os.environ.get("S3_REGION", "us-east-1"),
        "allow_http": os.environ.get("S3_ALLOW_HTTP", "true"),
        "aws_access_key_id": os.environ["S3_ACCESS_KEY"],
        "aws_secret_access_key": os.environ["S3_SECRET_KEY"],
    }


def connect():
    """The store. With `S3_NAMESPACE` set, the namespace of a table bucket, whose tables are found only by
    their path (`PathDB`); otherwise the LanceDB database at `s3://<S3_BUCKET>/lance`, as before."""
    ns = os.environ.get("S3_NAMESPACE")
    if ns:
        return PathDB(f"s3://{os.environ['S3_BUCKET']}/{ns}", storage_options())
    return lancedb.connect(f"s3://{os.environ['S3_BUCKET']}/lance", storage_options=storage_options())


def table_names(db) -> list[str]:
    """`list_tables()` returns a paginated result object, not a plain list — pull the names."""
    if isinstance(db, PathDB):
        return db.table_names()
    res = db.list_tables()
    return list(getattr(res, "tables", res))


# ---- a table bucket's namespace: every table opened by its path --------------------------------------
#
# A table in a table bucket is found only by its path, `s3://<S3_BUCKET>/<S3_NAMESPACE>/<name>` with no
# `.lance` suffix, as `hot_buffer.location()` opens `hot_buffer` and the store crate's `open_table` opens
# any table. pylance opens it (`lance.dataset`); the classes below give the tools the part of LanceDB's
# table API they use on it, so no caller changes. A table is declared through the catalog (the
# demonstration's `setup`), never created here.

class PathDB:
    def __init__(self, base: str, options: dict) -> None:
        self.base, self.options = base, options

    def uri(self, name: str) -> str:
        return f"{self.base}/{name}"

    def open_table(self, name: str) -> "PathTable":
        import lance
        import readlog
        try:
            t0 = time.time()
            ds = readlog.wrap(lance.dataset(self.uri(name), storage_options=self.options), name, t0)
            return PathTable(self, name, ds)
        except ValueError as e:
            if "was not found" in str(e):
                raise ValueError(f"Table '{name}' was not found at {self.uri(name)}") from None
            raise

    def exists(self, name: str) -> bool:
        try:
            self.open_table(name)
            return True
        except ValueError:
            return False

    def table_names(self) -> "_Present":
        return _Present(self)

    def create_table(self, name: str, *args, **kwargs):
        raise SystemExit(f"store: {self.uri(name)} is in a table bucket: a table there is declared through "
                         f"its catalog (the demonstration's setup), never created by the tools")


#: The tables a store holds (matching the store crate's `store_layouts`): what iterating a table bucket's
#: `table_names` walks, each opened by its path, since a table bucket lists nothing without its catalog.
KNOWN_TABLES = ("nodes", "edges", "node_embedding", "session_cache", "narrative_summary", "digest_run",
                "session_summary", "narrative_run", "hot_buffer", "flush_log", "raw", "jobs", "session_stats",
                "assets", "parse_error", "edge_removals")   # restore points tag every table


class _Present(list):
    """What `table_names` gives for a table bucket: a table bucket lists nothing without its catalog, so
    `name in table_names(db)` is answered by opening the table by its path, and iterating it gives the
    known tables (`KNOWN_TABLES`) the namespace holds (used by `maintain.py tag`)."""

    def __init__(self, db: PathDB) -> None:
        super().__init__()
        self.db = db

    def __contains__(self, name) -> bool:
        return self.db.exists(name)

    def __iter__(self):
        return iter([t for t in KNOWN_TABLES if self.db.exists(t)])

    def __len__(self) -> int:
        return sum(1 for _ in self)


class PathTable:
    def __init__(self, db: PathDB, name: str, ds) -> None:
        self.db, self.name, self.ds = db, name, ds

    @property
    def schema(self):
        return self.ds.schema

    @property
    def version(self) -> int:
        return self.ds.version

    @property
    def tags(self):
        """The table's tags (a restore point is one): used by `maintain.py tag` on a table bucket."""
        return self.ds.tags

    def search(self) -> "_PathQuery":
        return _PathQuery(self.ds)

    def count_rows(self, filter: str | None = None) -> int:
        return self.ds.count_rows(filter)

    def to_arrow(self):
        return self.ds.to_table()

    def add(self, rows: list[dict]) -> None:
        import lance
        import pyarrow as pa
        if rows:
            lance.write_dataset(pa.Table.from_pylist(rows, schema=self.ds.schema), self.db.uri(self.name),
                                mode="append", storage_options=self.db.options)

    def delete(self, where: str) -> None:
        self.ds.delete(where)

    def add_columns(self, transforms: dict) -> None:
        """New columns from SQL expressions, in one commit (e.g., `session_summary.top_text_hash`)."""
        self.ds.add_columns(transforms)

    def merge_insert(self, key: str) -> "_PathMerge":
        """A merge-insert on `key`, as LanceDB's table gives it (used by `upsert_rows` on a table bucket)."""
        return _PathMerge(self, key)


class _PathMerge:
    def __init__(self, table: PathTable, key: str) -> None:
        self.table, self.b = table, table.ds.merge_insert(key)

    def when_matched_update_all(self) -> "_PathMerge":
        self.b = self.b.when_matched_update_all()
        return self

    def when_not_matched_insert_all(self) -> "_PathMerge":
        self.b = self.b.when_not_matched_insert_all()
        return self

    def execute(self, rows: list[dict]) -> None:
        import pyarrow as pa
        self.b.execute(pa.Table.from_pylist(rows, schema=self.table.ds.schema))


class _PathQuery:
    def __init__(self, ds) -> None:
        self.ds, self._where, self._columns, self._limit = ds, None, None, None

    def where(self, predicate: str) -> "_PathQuery":
        self._where = predicate
        return self

    def select(self, columns: list[str]) -> "_PathQuery":
        self._columns = list(columns)
        return self

    def limit(self, n: int) -> "_PathQuery":
        self._limit = n
        return self

    def to_arrow(self):
        return self.ds.to_table(filter=self._where, columns=self._columns, limit=self._limit)

    def to_list(self) -> list[dict]:
        return self.to_arrow().to_pylist()


def write_table(db, name: str, model, rows: list[dict]):
    """Overwrite a table from rows (a new immutable version; prior versions are kept)."""
    t = db.create_table(name, schema=model, mode="overwrite")
    if rows:
        t.add(rows)
    return t


def append_rows(db, name: str, rows: list[dict]):
    """Append rows to an existing table (a new version that KEEPS current rows — unlike
    write_table's overwrite). For incremental writes, e.g. narration flushing beats as it goes."""
    if rows:
        db.open_table(name).add(rows)


def read_rows(db, name: str) -> list[dict]:
    """Every row of a table as dicts (all columns, vectors included)."""
    return db.open_table(name).to_arrow().to_pylist()


def verify() -> None:
    """Read-back proof: counts, positions present, a sample vector search."""
    db = connect()
    names = table_names(db)
    print(f"tables: {names}")
    for name in names:
        print(f"  {name}: {db.open_table(name).count_rows()} rows")
    nodes = db.open_table("nodes")
    n0 = nodes.search().limit(1).to_arrow().to_pylist()[0]
    near = nodes.search(n0["vector"]).limit(3).to_arrow().column("id").to_pylist()
    has_pos = any(abs(n0[k]) > 1e-9 for k in ("x3", "y3", "z3"))
    print(f"sample node {n0['id']!r} has 3D position: {has_pos}")
    print(f"vector search from it -> {near}")
    print("OK" if has_pos and near else "INCOMPLETE")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify()
    else:
        print("store.py is a library now; run a pipeline stage to write, or `store.py verify`.")

def upsert_rows(db, name: str, model, rows: list[dict], key: str = "id") -> None:
    """Merge-insert by `key`: rows whose key exists are replaced, the rest are inserted — ONE new
    version, atomic. The table never passes through empty (write_table's overwrite does: it recreates
    the table, then adds, so readers see zero rows in between — the viz blinked empty on every reader
    pass). Use this for any table that is read live."""
    if name not in table_names(db):
        db.create_table(name, schema=model)
    if rows:
        (db.open_table(name).merge_insert(key)
         .when_matched_update_all().when_not_matched_insert_all().execute(rows))


def delete_rows(db, name: str, where: str) -> None:
    """Delete rows matching a SQL filter — one new version, atomic; a no-op if the table is absent."""
    if name in table_names(db):
        db.open_table(name).delete(where)


def sql_in(values) -> str:
    """A SQL `IN (...)` list of quoted strings."""
    return "(" + ", ".join("'" + str(v).replace("'", "''") + "'" for v in values) + ")"


def delete_ids(db, name: str, col: str, ids, chunk: int = 500) -> None:
    """Delete rows whose `col` is in `ids`, in chunks so the filter stays a sane size."""
    ids = list(ids)
    for i in range(0, len(ids), chunk):
        delete_rows(db, name, f"{col} IN {sql_in(ids[i:i + chunk])}")
