"""maintain.py — the store's upkeep, as six separate things that never do each other's work.

    set -a; . infra/.env; set +a
    uv run --with lancedb --with boto3 python database/maintain.py measure          # bucket bytes per table
    uv run --with lancedb --with boto3 python database/maintain.py tag <name>       # tag every table's current version
    uv run --with lancedb --with boto3 --with pylance python database/maintain.py compact <table>
    uv run --with lancedb --with boto3 --with pylance python database/maintain.py index <table>
    uv run --with lancedb --with boto3 --with pylance python database/maintain.py prune [--keep-days 1] [tables]
    uv run --with lancedb --with boto3 --with pylance python database/maintain.py collect [--age-days 1] [--apply] [tables]
    uv run --with lancedb --with boto3 --with pylance python database/maintain.py optimize <table>   # the one call

**Compaction and pruning are separate, and compaction never prunes.** Earlier combined `optimize`
calls compacted and then dropped older versions, forcing workarounds around Lance's refusal to clean
up tagged versions. Keeping them separate avoids that coupling:

  `compact <table>`  merges one named table's small files and drops nothing. Every older version and
                     its manifest survive; a table that is already compact commits nothing at all.
                     One table per call, because the queue runs it one at a time and never beside a
                     write to that table.

                     It uses the lance compactor, NOT lancedb's `optimize()`. `optimize()` is
                     documented as compaction AND prune, and passing no cleanup window does not turn
                     the prune off — it falls back to dropping everything older than seven days.
                     Measured, the hard way: the first real pass refused to compact `assets` with
                     "Cleanup error: 2 tagged version(s) have been marked for cleanup", a pruning
                     failure raised by what was supposed to be a compaction. `compact_files` has no
                     cleanup path at all, so no version is ever dropped and no tag can block it.
  `index <table>`    makes one named table's indexes current: builds the ones the plan says it
                     should have and does not have, then folds in what has been written since the
                     last fold and merges the delta back, so the index stays in one piece. It
                     drops nothing and it never prunes. See INDEX_PLAN for which table gets what
                     and why. One table per call, like `compact`, and for the same reason: the
                     queue runs it one at a time, triggered by whoever wrote that table.
  `prune`            drops versions older than the keep window (one day by default) and NEVER
                     touches a tagged restore point. Lance's own `optimize(cleanup_older_than=)`
                     cannot do this: it refuses outright when a tagged version falls in the window
                     and exposes no override, which is why the old code deleted the tag. The lance
                     dataset API underneath takes `error_if_tagged_old_versions=False`, which skips
                     tagged versions instead of failing, so the restore point is left alone.
                     That call is the one thing here that needs `pylance` as well as `lancedb`.

Run compaction whenever; run the prune when nothing is mid-write.
"""
from __future__ import annotations

import collections
import os
import sys
import time
from datetime import timedelta

import store

#: How much history a prune keeps beyond the newest version, unless `--keep-days` says otherwise.
KEEP_DAYS = 1


def measure() -> dict[str, int]:
    import boto3
    s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"], aws_access_key_id=os.environ.get("S3_ACCESS_KEY"),
                      aws_secret_access_key=os.environ.get("S3_SECRET_KEY"), region_name=os.environ.get("S3_REGION"))
    size: dict[str, int] = collections.Counter()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=os.environ["S3_BUCKET"]):
        for o in page.get("Contents", []):
            parts = o["Key"].split("/")
            size[(parts[1] if parts[0] == "lance" and len(parts) > 1 else parts[0]).replace(".lance", "")] += o["Size"]
    return dict(size)


def report(size: dict[str, int]) -> None:
    for t, b in sorted(size.items(), key=lambda kv: -kv[1]):
        print(f"  {t:20} {b / 1e9:8.2f} GB")
    print(f"  {'TOTAL':20} {sum(size.values()) / 1e9:8.2f} GB")


def tag(db, name: str) -> None:
    for t in sorted(store.table_names(db)):
        tb = db.open_table(t)
        tb.tags.create(name, tb.version)
        print(f"  tagged {t} v{tb.version} as {name}")


def fragments(tb) -> int:
    """How many fragments the CURRENT version is made of: the number a compaction brings down.

    `stats()` comes back as a dataclass on some builds and a plain dict on others, so both are read.
    """
    try:
        st = tb.stats()
        fs = st["fragment_stats"] if isinstance(st, dict) else st.fragment_stats
        return fs["num_fragments"] if isinstance(fs, dict) else fs.num_fragments
    except Exception:
        return -1


COMPACT_TRIES = 5                  # a compaction on a busy table is preempted; see `compact`.
COMPACT_MIN_FRAGMENTS = 8          # below this, a compaction is skipped: there is nothing to merge.
#   Compacting after every job amplifies storage: a compaction rewrites the table into fresh files
#   and abandons the old ones, so merging a two-fragment table copies the entire table for no gain
#   and the abandoned files cannot be reclaimed until the keep window expires. Skipping tables with
#   fewer than 8 fragments avoids unnecessary full-table rewrites while still compacting fragmented tables.


def compact(db, name: str) -> bool:
    """Merge one table's small files, IF there are enough to be worth it. Drops nothing: every older
    version is still there after. Returns whether it did any work.

    An already-compact table does not commit a new version — but that is a statement about the
    manifest, not about the bytes. The compactor still reads and rewrites the data before deciding
    there is nothing to commit, and those rewritten files stay in the bucket until a prune a day
    later. That is why this is NOT safe to run after every job, and why it now checks first.
    """
    if name not in store.table_names(db):
        raise SystemExit(f"compact: no table named {name}")
    tb = db.open_table(name)
    v_before, frag_before = tb.version, fragments(tb)
    if frag_before < COMPACT_MIN_FRAGMENTS:
        print(f"  compact {name}: {frag_before} fragment{'' if frag_before == 1 else 's'}, "
              f"under {COMPACT_MIN_FRAGMENTS} — skipped, nothing to merge", flush=True)
        return False
    t0 = time.time()
    # The lance compactor, not lancedb's optimize(): see the note at the top of this file. optimize()
    # prunes as well, and with no cleanup window it still drops everything older than seven days.
    #
    # **Retried, because a busy table will preempt it.** A compaction is a Rewrite transaction. On a
    # table something else is writing — `jobs` above all, which the queue writes three times for
    # every job of every stage — it can lose the commit race with a "Retryable commit conflict ...
    # preempted by concurrent transaction Update" error. Backing off and trying again handles
    # transient write contention instead of leaving busy tables fragmented.
    stats = None
    for attempt in range(1, COMPACT_TRIES + 1):
        try:
            stats = tb.to_lance().optimize.compact_files()
            break
        except OSError as e:
            if "Retryable commit conflict" not in str(e) or attempt == COMPACT_TRIES:
                raise
            wait = attempt * 2
            print(f"  compact {name}: preempted by a concurrent write (attempt {attempt} of "
                  f"{COMPACT_TRIES}); {wait}s and again", flush=True)
            time.sleep(wait)
            tb.checkout_latest()
    secs = time.time() - t0
    tb.checkout_latest()
    print(f"  compact {name}: v{v_before} -> v{tb.version}, {secs:.1f}s, "
          f"fragments {frag_before} -> {fragments(tb)}, "
          f"files removed {stats.files_removed} added {stats.files_added}, "
          f"fragments removed {stats.fragments_removed} added {stats.fragments_added}, "
          f"rows {tb.count_rows()}", flush=True)
    if tb.version == v_before:
        print(f"  compact {name}: already compact — nothing committed", flush=True)
    return True


# ---- the indexes -----------------------------------------------------------------------------
#
# **Index maintenance.** The Rust store service does not call `create_index` or `optimize_indices`,
# so without external index maintenance every vector search and `express` read falls back to a
# full-table scan and new rows in `node_embedding` stay unindexed. This command builds and folds
# table indexes.
#
# **What a fold does with the delta it makes**, and why `num_indices_to_merge` is not optional:
# `optimize_indices()` does not add rows to the existing index — it builds a separate delta index
# over the new rows and leaves it beside the old one. Left at its default it merges none, so every
# pass adds a segment and every search must consult them all, severely degrading query latency and
# inflating index size. Merging the delta back into the index it came from keeps a frequently
# written store at a single segment, and repairs an already-fragmented index.
MERGE_INDICES = 1

#: Maximum partitions for an IVF index (matching `reader.NPROBES` so searches cover all partitions).
#: Smaller tables use about sqrt(rows), since k-means needs enough rows per partition.
MAX_PARTITIONS = 256


class Vector:
    """An IVF_SQ index over a vector column.

    **The metric is not a preference, it is a key.** Lance will not use an index whose distance type
    is not the one the query asks for; it silently brute-forces instead. Measured on the test store
    against `nodes`'s cosine index, 73,199 rows: a cosine query costs 54 ms and the same query asked
    as l2 costs 513 ms. So each entry below names the metric ITS OWN readers ask for, and changing
    one without changing them turns the index off.

    IVF_SQ, not IVF_PQ: SQ keeps a byte per dimension instead of a product code, so its ranking is
    accurate enough for the reader to ask for 25 candidates rather than 500.
    """

    def __init__(self, column: str, metric: str, why: str):
        self.column, self.metric, self.why = column, metric, why

    @property
    def name(self) -> str:
        return f"{self.column}_idx"

    def build(self, tb, rows: int) -> str:
        from lancedb.index import IvfSq
        parts = max(1, min(MAX_PARTITIONS, int(rows ** 0.5)))
        # The unified API, not `create_index(metric=…, vector_column_name=…)`: that one is
        # deprecated and prints a paragraph of warning into the job's log on every build.
        tb.create_index(self.column, config=IvfSq(distance_type=self.metric, num_partitions=parts))
        return f"IVF_SQ/{self.metric}, {parts} partitions over {rows} rows"


class Scalar:
    """A scalar index over a column the readers filter on. BITMAP for a handful of distinct values,
    BTREE for a column with as many values as rows."""

    def __init__(self, column: str, kind: str, why: str):
        self.column, self.kind, self.why = column, kind, why

    @property
    def name(self) -> str:
        return f"{self.column}_idx"

    def build(self, tb, rows: int) -> str:
        from lancedb.index import Bitmap, BTree
        tb.create_index(self.column, config={"BITMAP": Bitmap, "BTREE": BTree}[self.kind]())
        return f"{self.kind} over {rows} rows"


#: **Which indexes a table should have, and why — from what is actually queried, not from theory.**
#: A table that is not here is one this tool has no opinion about, and `index` refuses it rather
#: than guessing. Every entry below is a filter or a search that exists in `store/src/reads.rs`,
#: `service/src/search.rs` or `reader.py` today; nothing is here for a query nobody writes.
#:
#: Typical latency comparison (unindexed vs indexed, same query in the same process):
#:
#:   | what asks it                                       | table            | no index | indexed |
#:   |----------------------------------------------------|------------------|---------:|--------:|
#:   | `nearest_blocks` — the whole of search and express  | `node_embedding` |   487 ms |   64 ms |
#:   | `edges_from` / `edges_from_many` (`src = ?`)        | `edges`          |    58 ms |   20 ms |
#:   | `edges_to` (`dst = ?`)                              | `edges`          |    43 ms |   20 ms |
#:   | `edges_at` / `edges_at_many` (`ts = ?`)             | `edges`          |    47 ms |   12 ms |
#:   | `edge_count_from` (`src = ?`, counted)              | `edges`          |    13 ms |  0.5 ms |
#:
#: What they cost to hold: 118 MB for `node_embedding` (SQ is a byte a dimension), 19 MB for the
#: three btrees on `edges`, 152 MB for `nodes`.
#:
#: **What is deliberately NOT here.**
#:   * No vector index on `edges` — an edge has no vector column. Nothing to build.
#:   * No index on `nodes.id` or `node_embedding.node_id`: both are read as `id IN (…)` in chunks,
#:     and measured they already cost 20 ms for 1,000 ids and 17 ms for 500. An index nobody needs
#:     is a thing every fold then has to maintain.
#:   * No index on `edges.source_session`, which only `reader.py`'s own delete step filters on, once
#:     a pass, for 59 ms. Worth adding the day that shows up in a cost line, not before.
#:   * No index on `nodes.meta`: the reader asks it with `LIKE '%…%'`, which no scalar index serves.
INDEX_PLAN: dict[str, list] = {
    "nodes": [
        Vector("vector", "cosine",
               "reader.nearest_points: the match, one search a span, distance_type('cosine')"),
        Scalar("category", "BITMAP",
               "the prefilter on every one of those searches (`category IN (…)`), and "
               "store::reads::documents (`category = 'object'`). Measured: 76 ms of the 84 a "
               "search cost before it existed"),
    ],
    "node_embedding": [
        Vector("vector", "l2",
               "store::reads::nearest_blocks — the narration half of every search and every "
               "express. l2 because that is what `nearest_to()` asks for with no distance type "
               "set, which is how the service asks it"),
        Scalar("embed_fp", "BITMAP",
               "the prefilter on that same search (`embed_fp = …`): one value today, a second the "
               "day the embedder changes, which is exactly what a bitmap is for"),
    ],
    "edges": [
        Scalar("src", "BTREE",
               "store::reads::edges_from / edges_from_many / edge_count_from — a page of blocks "
               "asks this for every block it shows"),
        Scalar("dst", "BTREE",
               "store::reads::edges_to — what points at a node, asked whenever one is opened"),
        Scalar("ts", "BTREE",
               "store::reads::edges_at / edges_at_many — the readings written at one clock"),
    ],
}


def index_state(tb, names: list[str]) -> tuple[int, int]:
    """(rows waiting outside the index, how many segments the index is in) over the named indexes.

    `num_indices` is the segment count: 1 after a fold that merged its delta, 378 on the test store
    after a sweep whose folds did not. Some builds hand back a dataclass and some a dict, and a
    scalar index may not report it at all, so both shapes are read and a miss is 1.
    """
    waiting = segments = 0
    for n in names:
        st = tb.index_stats(n)
        get = st.get if isinstance(st, dict) else lambda k, d=None, s=st: getattr(s, k, d)
        # The MAX, not the sum: each index reports the same rows, so a table with two indexes and
        # 200 rows written since the last fold has 200 waiting, not 400.
        waiting = max(waiting, int(get("num_unindexed_rows", 0) or 0))
        segments = max(segments, int(get("num_indices", 1) or 1))
    return waiting, max(1, segments)


def index(db, name: str) -> bool:
    """Make one table's indexes current. Returns whether it did any work.

    Three rules it keeps:

      * **it never prunes.** The fold is `pylance`'s `optimize.optimize_indices`, never lancedb's
        `table.optimize()`, which is documented as compaction AND a prune AND the index, and whose
        prune cannot be turned off — see the note at the top of this file for the scars.
      * **running it twice is cheap and changes nothing.** The second pass sees no unindexed rows
        and one segment, says so, and returns without opening the index at all.
      * **an empty table, or one already current, is not a failure.** It reports and returns, so
        the queue records a job that had nothing to do as done.
    """
    if name not in INDEX_PLAN:
        raise SystemExit(f"index: no opinion about {name} — this tool indexes "
                         f"{', '.join(sorted(INDEX_PLAN))} and refuses to guess at anything else")
    if name not in store.table_names(db):
        raise SystemExit(f"index: no table named {name}")
    tb = db.open_table(name)
    rows = tb.count_rows()
    if rows == 0:
        print(f"  index {name}: empty — nothing to index", flush=True)
        return False

    v_before = tb.version
    have = {getattr(i, "name", None) for i in tb.list_indices()}
    missing = [spec for spec in INDEX_PLAN[name] if spec.name not in have]
    t0 = time.time()
    for spec in missing:
        s0 = time.time()
        what = spec.build(tb, rows)
        print(f"  index {name}: built {spec.name} — {what}, {time.time() - s0:.1f}s "
              f"({spec.why})", flush=True)
    tb.checkout_latest()

    names = sorted({getattr(i, "name", None) for i in tb.list_indices()} - {None})
    waiting, segments = index_state(tb, names)
    if missing:
        print(f"  index {name}: v{v_before} -> v{tb.version}, {time.time() - t0:.1f}s, "
              f"{len(names)} index{'' if len(names) == 1 else 'es'} ({', '.join(names)}), "
              f"{waiting} unindexed rows, {segments} segment{'' if segments == 1 else 's'}, "
              f"rows {rows}", flush=True)
        return True
    if not waiting and segments <= 1:
        print(f"  index {name}: already current — {len(names)} index"
              f"{'' if len(names) == 1 else 'es'} ({', '.join(names)}), 0 unindexed rows, "
              f"1 segment, rows {rows}; nothing done", flush=True)
        return False

    # Merge the delta AND whatever earlier folds left lying about, so a store that was let fragment
    # is repaired by this pass rather than staying slow for ever.
    merge = max(MERGE_INDICES, segments)
    tb.to_lance().optimize.optimize_indices(num_indices_to_merge=merge)
    tb.checkout_latest()
    now_waiting, now_segments = index_state(tb, names)
    print(f"  index {name}: v{v_before} -> v{tb.version}, {time.time() - t0:.1f}s, folded "
          f"{waiting} unindexed rows into {len(names)} index{'' if len(names) == 1 else 'es'} "
          f"({', '.join(names)}), merged {segments} -> {now_segments} segment"
          f"{'' if now_segments == 1 else 's'}, {now_waiting} left unindexed, rows {rows}",
          flush=True)
    return True


def prune(db, tables: list[str], keep_days: int = KEEP_DAYS, unverified: bool = False) -> None:
    """Drop versions older than the keep window, and never touch a tagged restore point.

    `error_if_tagged_old_versions=False` makes Lance SKIP a tagged version rather than refuse the
    whole call; the tag, and the version it names, are left exactly as they were.

    `unverified` passes Lance's own `delete_unverified`. Lance leaves alone any file it cannot tie to
    a committed version — it may belong to a transaction still in flight — unless that file is a week
    old. An index written by a fold can be left behind this way, leaving gigabytes of stale index
    blobs untouched by a standard prune. Lance's own warning states the condition for using this:
    nothing else may be writing to the dataset. The queue can guarantee that — pause the stages that
    write, let the running job finish, and let posts pile up on the spool meanwhile — so this is set
    deliberately in that window and is never the stage's default.
    """
    older_than = timedelta(days=keep_days)
    for name in tables:
        tb = db.open_table(name)
        tags = dict(tb.tags.list())
        t0 = time.time()
        try:
            stats = tb.to_lance().cleanup_old_versions(
                older_than=older_than, delete_unverified=unverified, error_if_tagged_old_versions=False)
        except Exception as e:                       # one table's failure is not the pass's
            print(f"  prune {name}: FAILED after {time.time() - t0:.1f}s: {e}", flush=True)
            continue
        secs = time.time() - t0
        tb.checkout_latest()
        left = dict(tb.tags.list())
        kept = "none" if not left else ", ".join(f"{k} v{v['version']}" for k, v in sorted(left.items()))
        print(f"  prune {name}: {secs:.1f}s, {stats.old_versions} old versions dropped, "
              f"{stats.bytes_removed / 1e6:.1f} MB, manifests removed {stats.transaction_files_removed}, "
              f"data files removed {stats.data_files_removed}; restore points kept: {kept}", flush=True)
        if set(left) != set(tags):
            raise SystemExit(f"prune {name}: a restore point was lost: {sorted(set(tags) - set(left))}")



# ---- the collector ---------------------------------------------------------------------------
#
# **What the prune cannot do.** A compaction rewrites a table into fresh files and abandons the old
# ones. When the versions that referenced them are dropped, Lance may still leave unreferenced data
# and index files behind in object storage even after `cleanup_old_versions` (with or without
# `delete_unverified`). Without orphan collection, abandoned files accumulate continuously on disk.
#
# **Why it is safe.** The live set is asked of Lance itself — every remaining version of the table
# plus every tagged restore point — and a file is deleted only when it is in none of them AND has
# not been modified for `age_days`. Versions are never dropped here; that is the prune's job and
# this does not do it. Nothing outside `data/`, `_deletions/` and `_indices/` is ever touched, so
# manifests and transaction files are left exactly as they are.
#
# **Memory.** Versions are walked one at a time and only file names are retained; opening every
# version simultaneously causes a multi-gigabyte memory spike.

COLLECT_AGE_DAYS = 1               # never touch a file younger than this, whatever the manifests say


def live_files(uri: str, storage_options: dict) -> tuple[set, set]:
    """Every data file and index uuid that ANY remaining version of this table references, including
    the versions the restore points name. One version at a time; names only."""
    import gc
    import lance
    import readlog
    name = uri.rstrip("/").rsplit("/", 1)[-1]
    ds = readlog.wrap(lance.dataset(uri, storage_options=storage_options), name)
    versions = sorted({v["version"] for v in ds.versions()}
                      | {v["version"] for v in dict(ds.tags.list()).values()})
    data: set = set()
    idx: set = set()
    for n, v in enumerate(versions, 1):
        try:
            d = readlog.wrap(lance.dataset(uri, version=v, storage_options=storage_options), name)
        except Exception as e:                      # a version that will not open is not evidence of
            raise SystemExit(                       # anything being dead; refuse rather than guess
                f"collect: {uri} v{v} would not open ({type(e).__name__}) — refusing to collect")
        data |= {f.path().rsplit("/", 1)[-1] for fr in d.get_fragments() for f in fr.data_files()}
        # a version's deletion files are live too (a `_deletions` file no version names is an orphan)
        for fr in d.get_fragments():
            df = getattr(fr.metadata, "deletion_file", None)
            if df is not None:
                try:
                    data.add(df.path(fr.fragment_id).rsplit("/", 1)[-1])
                except Exception:
                    raise SystemExit(f"collect: {uri} v{v}: a deletion file cannot be named — refusing to collect")
        try:
            idx |= {str(i["uuid"]) for i in d.list_indices()}
        except Exception:                           # a table with no index has no opinion
            pass
        del d
        if n % 200 == 0:
            gc.collect()
    gc.collect()
    return data, idx


def collect(db, tables: list[str], age_days: int = COLLECT_AGE_DAYS, apply: bool = False) -> None:
    """Delete the files no remaining version references. Reports and changes nothing unless `apply`."""
    import boto3
    from datetime import datetime, timezone
    so = store.storage_options()
    bucket = os.environ["S3_BUCKET"]
    s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"],
                      aws_access_key_id=os.environ.get("S3_ACCESS_KEY"),
                      aws_secret_access_key=os.environ.get("S3_SECRET_KEY"),
                      region_name=os.environ.get("S3_REGION"))
    now = datetime.now(timezone.utc)
    total_n = total_b = 0
    for name in tables:
        uri = f"s3://{bucket}/lance/{name}.lance"
        t0 = time.time()
        data, idx = live_files(uri, so)
        dead: list[str] = []
        dead_b = young = kept = 0
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"lance/{name}.lance/"):
            for o in page.get("Contents", []):
                parts = o["Key"].split("/")
                if len(parts) < 4:
                    continue
                kind = parts[2]
                if kind in ("data", "_deletions"):
                    alive = parts[-1] in data
                elif kind == "_indices":
                    alive = parts[3] in idx
                else:
                    continue                        # manifests, transactions, deletions: not ours
                if alive:
                    kept += 1
                elif (now - o["LastModified"]).days < age_days:
                    young += 1                      # unreferenced but recent: leave it for next time
                else:
                    dead.append(o["Key"]); dead_b += o["Size"]
        verb = "deleted" if apply else "would delete"
        if apply and dead:
            errs = 0
            for i in range(0, len(dead), 1000):
                chunk = dead[i:i + 1000]
                r = s3.delete_objects(Bucket=bucket,
                                      Delete={"Objects": [{"Key": k} for k in chunk], "Quiet": True})
                errs += len(r.get("Errors", []))
            if errs:
                print(f"  collect {name}: {errs} deletes FAILED", flush=True)
        print(f"  collect {name}: {time.time() - t0:.1f}s, {len(data)} live files + {len(idx)} live "
              f"indexes across every remaining version; kept {kept}, held back {young} under "
              f"{age_days}d, {verb} {len(dead)} files {dead_b / 1e9:.2f} GB", flush=True)
        total_n += len(dead); total_b += dead_b
    print(f"  collect: {total_n} files, {total_b / 1e9:.2f} GB {'deleted' if apply else 'collectable'}",
          flush=True)
    if apply:
        # verify every remaining version and restore point still opens and reads afterwards
        for name in tables:
            uri = f"s3://{bucket}/lance/{name}.lance"
            ds = lance_mod().dataset(uri, storage_options=so)
            vs = sorted({v["version"] for v in ds.versions()} | {v["version"] for v in dict(ds.tags.list()).values()})
            for v in vs:
                lance_mod().dataset(uri, version=v, storage_options=so).count_rows()
            print(f"  collect {name}: after, {len(vs)} versions and restore points open and read", flush=True)


def lance_mod():
    import lance
    return lance


def bucket_bytes() -> tuple[int, int]:
    """(files, bytes) of the whole bucket under `lance/`, from the listing."""
    import boto3
    s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"], aws_access_key_id=os.environ.get("S3_ACCESS_KEY"),
                      aws_secret_access_key=os.environ.get("S3_SECRET_KEY"), region_name=os.environ.get("S3_REGION"))
    n = b = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=os.environ["S3_BUCKET"], Prefix="lance/"):
        for o in page.get("Contents", []):
            n += 1; b += o["Size"]
    return n, b



# ---- the one call ----------------------------------------------------------------------------
#
# **Upkeep is one thing, asked for once.** `compact`, `index` and `collect` are the three pieces it
# is made of, and they exist as separate commands so each can be run and read on its own. Nothing in
# the running system may call them separately: the reader does not fold its own index, the queue does
# not chain a compaction onto a finished job, and the cycle asks for `optimize` and nothing else.
# Partial upkeep scattered through the pipeline is what produced 625 compactions in two hours and 982
# index copies in two days.
#
# **This is not lancedb's `optimize()`.** That call always prunes — passing no window does not turn
# the prune off, it falls back to dropping everything older than seven days — and it refuses the whole
# call when a tagged version falls inside that window (`Cleanup error: ... tagged version(s) have been
# marked for cleanup`). This command merges files, updates indexes, and collects unreferenced orphans
# without ever dropping versions or touching tags.


def optimize(db, name: str, age_days: int = COLLECT_AGE_DAYS, collect_too: bool = True) -> None:
    """One table, made tidy: merge, index, free. No version is dropped and no tag is touched."""
    t0 = time.time()
    print(f"  optimize {name}: start", flush=True)
    compact(db, name)
    try:
        index(db, name)
    except SystemExit as e:                      # a table with no index plan has no indexes to make
        print(f"  optimize {name}: no index plan ({e})", flush=True)
    if collect_too:
        collect(db, [name], age_days=age_days, apply=True)
    print(f"  optimize {name}: done in {time.time() - t0:.1f}s", flush=True)


#: Operations SeaweedFS's background worker owns on a table bucket: compaction, index folding, and
#: old-version cleanup. Refused here on a table bucket so two keepers never contend on the same table.
WORKERS_JOB = ("compact", "index", "prune", "optimize")


def main() -> None:
    argv = sys.argv[1:]
    db = store.connect()
    if argv[:1] and argv[0] in WORKERS_JOB and isinstance(db, store.PathDB):
        raise SystemExit(f"maintain.py {argv[0]}: refused — this store is a table bucket, which its worker keeps "
                         f"(compaction, the index fold and version cleanup, F3-a); `tag`, `measure` and "
                         f"`collect` are what this tool does there")
    if argv[:1] == ["measure"]:
        report(measure())
    elif argv[:1] == ["tag"] and len(argv) == 2:
        tag(db, argv[1])
    elif argv[:1] == ["compact"] and len(argv) == 2:
        compact(db, argv[1])
    elif argv[:1] == ["index"] and len(argv) == 2:
        index(db, argv[1])
    elif argv[:1] == ["prune"]:
        keep = KEEP_DAYS
        rest = argv[1:]
        if "--keep-days" in rest:
            i = rest.index("--keep-days")
            keep = int(rest[i + 1])
            rest = rest[:i] + rest[i + 2:]
        unver = "--delete-unverified" in rest
        rest = [a for a in rest if a != "--delete-unverified"]
        prune(db, rest or sorted(store.table_names(db)), keep_days=keep, unverified=unver)
    elif argv[:1] == ["optimize"] and len(argv) >= 2:
        rest = argv[1:]
        age = COLLECT_AGE_DAYS
        if "--age-days" in rest:
            i = rest.index("--age-days")
            age = int(rest[i + 1])
            rest = rest[:i] + rest[i + 2:]
        no_collect = "--no-collect" in rest
        rest = [a for a in rest if a != "--no-collect"]
        for t in (rest or sorted(store.table_names(db))):
            optimize(db, t, age_days=age, collect_too=not no_collect)
    elif argv[:1] == ["collect"]:
        rest = argv[1:]
        age = COLLECT_AGE_DAYS
        if "--age-days" in rest:
            i = rest.index("--age-days")
            age = int(rest[i + 1])
            rest = rest[:i] + rest[i + 2:]
        apply = "--apply" in rest
        rest = [a for a in rest if a != "--apply"]
        n0, b0 = bucket_bytes()
        print(f"  the bucket before: {n0} files, {b0 / 1e9:.3f} GB", flush=True)
        collect(db, rest or sorted(store.table_names(db)), age_days=age, apply=apply)
        n1, b1 = bucket_bytes()
        print(f"  the bucket after: {n1} files, {b1 / 1e9:.3f} GB ({(b0 - b1) / 1e9:.3f} GB freed)", flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
