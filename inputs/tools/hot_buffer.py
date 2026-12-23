# =====================================================================================================
# STANDING PROCEDURE — the Hot Buffer, the flush and data handling: raise any inconsistency or block
# explicitly, with evidence; investigate read-only; make no change to them without discussion and approval
# first. Missing data is not necessarily broken: find why before filling it. Judge by the state of the data,
# not by error types.
# =====================================================================================================

"""The Hot Buffer from the tools: the three writes, on the store crate's layout.

The store crate owns the layout (`buffer_layouts`, `prepare`); this module never declares a table. It
opens `hot_buffer` by its path in the store's table bucket with pylance, takes the columns from the table
itself, and holds the same rules as the Rust writes, with the same messages:

    write_instances(instances) -> Written    append one row per instance, each with a new UUIDv7
    mark_ready(ids) -> Written               set `ready` on the instances the buffer holds
    delete_nodes(node_ids, provenance) -> Written   append a ready, deleted instance per node

Nothing here writes a home table; only the flush (Rust) does. The store is taken from the same `S3_*`
settings the tools already read (`store.storage_options()`), and the namespace from `S3_NAMESPACE`.

Written by narrate and read by every tool on a table bucket — narrate,
summarize, the session reader, lint and sweep — through the live reads below
(`pending_nodes`, `live_blocks`, `live_nodes_where`). Tests: `test_hot_buffer.py`, offline, on a local
directory.

Multi-project store support:

  - Every write and live read takes `store=StoreAt(...)`, the table bucket it works on, and only on it;
    without one, the environment's store is used.
  - Link details: `EdgeRecord.meta` (JSON text or None), written into the buffer and read back
    where the table has the column (a project bucket's); a table without it reads None.
  - Files by hash: `write_assets` and `read_assets` on the store's `assets` table
    and `table_rows`, each table's rows now, read only. Tests: `test_real_store.py`, offline.
"""
from __future__ import annotations

import contextvars
import functools
import hashlib
import os
import secrets
import threading
import time
from dataclasses import dataclass, field

import lance
import readlog
import storesvc
import pyarrow as pa

HOT_BUFFER = "hot_buffer"
FLUSH_LOG = "flush_log"
NODES = "nodes"
SESSION_CACHE = "session_cache"
NARRATIVE_SUMMARY = "narrative_summary"
RANKS = (4, 16, 64, 256, 1024)

PASSING, MISSED = "passing", "missed"
CURRENT, NOT_CURRENT = "current", "not_current"


class Refused(Exception):
    """A write refused before anything was written, naming the instance and the rule."""


# ---- the records, with the Rust types' fields and names --------------------------------------------

@dataclass
class NodeRecord:
    id: str
    category: str
    modality: str = "text"
    text: str = ""
    title: str = ""
    asset_ref: str = ""
    project: str = ""
    ts_first: str = ""
    ts_last: str = ""
    meta: str = "{}"
    run_id: str | None = None
    read_by: str | None = None
    block_id: str | None = None
    default_embedding: str = "embedder"
    x: float = 0.0
    y: float = 0.0
    x3: float = 0.0
    y3: float = 0.0
    z3: float = 0.0


@dataclass
class Embedding:
    vector: list[float]
    setup: str | None = None
    status: str = CURRENT


@dataclass
class BeatRecord:
    """A beat as `session_cache` holds it. `id` is `narration:<session>/<seq, six digits>`."""
    id: str
    session: str
    fingerprint: str
    seq: int
    text: str
    ts: str
    first_seq: int
    last_seq: int
    run_id: str | None = None


@dataclass
class TileRecord:
    """A tile as `narrative_summary` holds it."""
    id: str
    session: str
    narration_fp: str
    rollup_fp: str
    rank: int
    seq: int
    lo: int
    hi: int
    text: str
    children: list[str]
    ts: str
    run_id: str


@dataclass
class EdgeRecord:
    id: str
    src: str
    dst: str
    relation: str
    valence: float = 0.0
    hot: float = 0.0
    central: float = 0.0
    ts: str = ""
    source_session: str = ""
    meta: str | None = None   # link metadata as JSON text (e.g. source, timestamp, details); None where absent


@dataclass
class Provenance:
    """Who made an instance. Recorded on the row; no read decides anything by it."""
    task_type: str
    setup: str | None = None
    writer: str = ""


@dataclass
class Instance:
    """One version of one node, with everything that belongs to it. `block` is the Rust `Block`: a
    BeatRecord, a TileRecord, or None; `status` is `passing` or `missed`; `object_kind` `beat`, `tile`,
    `document` or None."""
    node: NodeRecord
    object_kind: str | None = None
    vectors: dict[str, Embedding] = field(default_factory=dict)
    block: BeatRecord | TileRecord | None = None
    edges: list[EdgeRecord] = field(default_factory=list)
    status: str = PASSING
    reason: str | None = None
    ready: bool = False
    provenance: Provenance = field(default_factory=lambda: Provenance("tool"))


@dataclass(frozen=True, order=True)
class AncestorSignal:
    """A tile above a block that turned ready, by position: queue it for rebuild."""
    session: str
    rank: int
    index: int


@dataclass
class Written:
    instances: list[str]
    signals: list[AncestorSignal]
    not_found: list[str]
    version: int


# ---- where the store is ------------------------------------------------------------------------------

def location() -> tuple[str, dict | None]:
    """The base URI tables sit under, and the storage options: `s3://<S3_BUCKET>/<S3_NAMESPACE>` with the
    tools' own S3 options. The tests replace this with a local directory."""
    import store  # the tools' store module: the one reader of the S3_* settings
    return f"s3://{os.environ['S3_BUCKET']}/{os.environ.get('S3_NAMESPACE', 'lance')}", store.storage_options()


@dataclass(frozen=True)
class StoreAt:
    """Which store a call works on: a table bucket, its namespace, and the storage options
    (`endpoint`, `region`, `allow_http` and the key, as `store.storage_options()` gives them). `bucket` may
    also be a local directory (`base` then is that directory), which is how the tests use it."""
    bucket: str
    namespace: str
    storage_options: dict | None = None

    @property
    def base(self) -> str:
        if self.bucket.startswith("/") or self.bucket.startswith("file://"):
            return f"{self.bucket.rstrip('/')}/{self.namespace}"
        return f"s3://{self.bucket}/{self.namespace}"


#: The store the current call works on; None is the environment's store (`location()`).
_AT: contextvars.ContextVar[StoreAt | None] = contextvars.ContextVar("hot_buffer_store_at", default=None)


def _base() -> tuple[str, dict | None]:
    at = _AT.get()
    if at is None:
        return location()
    return at.base, at.storage_options


def _on_store(fn):
    """A public read or write that takes `store=`: the call, and every read it makes inside, works on that
    store and only on it. Without `store=` (or with None) it works on whatever store the caller is on: the
    environment's at the top, the outer call's inside another."""
    @functools.wraps(fn)
    def run(*args, store: StoreAt | None = None, **kwargs):
        if store is None:
            return fn(*args, **kwargs)
        if not isinstance(store, StoreAt):
            raise Refused(f"{fn.__name__}: store must be a StoreAt, not {type(store).__name__}")
        token = _AT.set(store)
        try:
            return fn(*args, **kwargs)
        finally:
            _AT.reset(token)
    return run


def _open(name: str, version: int | None = None) -> lance.LanceDataset:
    base, opts = _base()

    def real():
        t0 = time.time()
        return readlog.wrap(lance.dataset(f"{base}/{name}", version=version, storage_options=opts), name, t0)

    # the buffer's reads are answered by the store service from memory, when it runs this program
    # and the read is about its own store (no `store=` given)
    if name == HOT_BUFFER and version is None and _AT.get() is None and storesvc.on():
        return storesvc.ServiceBuffer(real)
    return real()


def _uri(name: str) -> tuple[str, dict | None]:
    base, opts = _base()
    return f"{base}/{name}", opts


# ---- ids -------------------------------------------------------------------------------------------

_LAST = [0]
_LOCK = threading.Lock()


def uuid7() -> str:
    """A UUIDv7 as lower-case text: 48 bits of Unix milliseconds, version 7, the variant, random bits;
    greater than every id this process gave before (one past the last when the clock would give less)."""
    ms = time.time_ns() // 1_000_000
    n = (ms & ((1 << 48) - 1)) << 80
    n |= 0x7 << 76
    n |= secrets.randbits(12) << 64
    n |= 0b10 << 62
    n |= secrets.randbits(62)
    with _LOCK:
        if n <= _LAST[0]:
            n = _LAST[0] + 1
        _LAST[0] = n
    h = f"{n:032x}"
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _now() -> str:
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1e6):06d}+00:00"


def _sql_in(values: list[str]) -> str:
    for v in values:
        if "'" in v or '"' in v:
            raise Refused(f"unexpected quote in {v!r}")
    return "(" + ",".join(f"'{v}'" for v in values) + ")"


# ---- the rules -------------------------------------------------------------------------------------

def missing_part(i: Instance) -> str | None:
    """The part a complete instance lacks, or None: a passing one needs a vector in its node's
    `default_embedding` column; a beat or tile node, its block; a missed one, its reason."""
    if i.status == PASSING:
        if i.node.default_embedding not in i.vectors:
            return f"no vector in {i.node.default_embedding}"
    elif not (i.reason or "").strip():
        return "no reason for the missed block"
    if i.object_kind == "beat" and not isinstance(i.block, BeatRecord):
        return "no block: its beat"
    if i.object_kind == "tile" and not isinstance(i.block, TileRecord):
        return "no block: its tile"
    return None


def _check_one(i: Instance, columns: dict[str, int]) -> str | None:
    node = i.node
    if not node.id.strip():
        return "the node id is empty"
    if not node.category.strip():
        return "the node's category is empty"
    if i.object_kind is not None and node.category != "object":
        return f"object_kind {i.object_kind} on a node of category {node.category!r}; only an `object` has a kind"
    if isinstance(i.block, BeatRecord):
        if i.object_kind != "beat":
            return f"a beat block on a node whose object_kind is {i.object_kind or 'none'}, not beat"
        if node.block_id != i.block.id:
            return f"the beat's id {i.block.id!r} is not the node's block_id {node.block_id!r}"
    if isinstance(i.block, TileRecord):
        if i.object_kind != "tile":
            return f"a tile block on a node whose object_kind is {i.object_kind or 'none'}, not tile"
        if node.block_id != i.block.id:
            return f"the tile's id {i.block.id!r} is not the node's block_id {node.block_id!r}"
    for label, e in i.vectors.items():
        if label not in columns:
            has = ", ".join(f"{l} ({w} wide)" for l, w in sorted(columns.items()))
            return f"the buffer has no vector column {label!r}; its vector columns are: {has}"
        if len(e.vector) != columns[label]:
            return f"a vector of {len(e.vector)} values for {label}; the column is {columns[label]} wide"
    if i.status == MISSED:
        if i.vectors:
            return f"a missed instance carries a vector ({', '.join(sorted(i.vectors))}); a missed block has none"
        if not (i.reason or "").strip():
            return "a missed instance without a reason"
    elif i.status == PASSING:
        if i.reason is not None:
            return "a reason on a passing instance; only a missed one has a reason"
    else:
        return f"the status {i.status!r} is neither passing nor missed"
    for e in i.edges:
        if e.src != node.id and e.dst != node.id:
            return f"the edge {e.id!r} has neither end at the node ({e.src} -> {e.dst})"
    if i.ready:
        part = missing_part(i)
        if part:
            return f"written ready but not complete: {part}"
    return None


def check_instances(instances: list[Instance], columns: dict[str, int]) -> None:
    """Every refusal `write_instances` makes, before anything is written."""
    for n, i in enumerate(instances):
        rule = _check_one(i, columns)
        if rule:
            raise Refused(f"write_instances: instance {n} (node {i.node.id!r}): {rule}")


def beat_signals(session: str, seq: int) -> list[AncestorSignal]:
    return [AncestorSignal(session, r, seq // r) for r in RANKS]


def tile_signals(session: str, rank: int, index: int) -> list[AncestorSignal]:
    return [AncestorSignal(session, r, (index * rank) // r) for r in RANKS if r > rank]


def block_signals(b: BeatRecord | TileRecord) -> list[AncestorSignal]:
    if isinstance(b, BeatRecord):
        return beat_signals(b.session, b.seq)
    return tile_signals(b.session, b.rank, b.seq)


def _ordered(signals) -> list[AncestorSignal]:
    return sorted(set(signals))


# ---- a row in and out ------------------------------------------------------------------------------

def vector_columns(schema: pa.Schema) -> dict[str, int]:
    """The buffer's vector columns, label -> width, as its schema has them."""
    return {f.name: f.type.list_size for f in schema
            if pa.types.is_fixed_size_list(f.type) and pa.types.is_float32(f.type.value_type)}


_NODE = ("category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta",
         "run_id", "read_by", "block_id", "default_embedding", "x", "y", "x3", "y3", "z3")


def edge_fields(schema: pa.Schema) -> list[str]:
    """The fields of one link in the buffer's `edges` column, as its schema has them: project buckets
    carry `meta`, while default memory stores may omit it."""
    return [f.name for f in schema.field("edges").type.value_type]


def _row(iid: str, i: Instance | None, node_id: str, provenance: Provenance, ready: bool, deleted: bool,
         at: str, labels: list[str], links: list[str] | None = None) -> dict:
    r = {"instance_id": iid, "node_id": node_id, "status": (i.status if i else PASSING), "ready": ready,
         "deleted": deleted, "reason": (i.reason if i else None), "object_kind": (i.object_kind if i else None),
         "beat": None, "tile": None, "edges": [], "task_type": provenance.task_type, "setup": provenance.setup,
         "writer": provenance.writer, "written_at": at}
    for c in _NODE:
        r[c] = getattr(i.node, c) if i else None
    for l in labels:
        e = i.vectors.get(l) if i else None
        r[l] = [float(x) for x in e.vector] if e else None
        r[f"{l}_setup"] = e.setup if e else None
        r[f"{l}_status"] = e.status if e else None
    if i:
        if isinstance(i.block, BeatRecord):
            r["beat"] = dict(i.block.__dict__)
        elif isinstance(i.block, TileRecord):
            r["tile"] = dict(i.block.__dict__)
        r["edges"] = [{k: v for k, v in e.__dict__.items() if links is None or k in links} for e in i.edges]
    return r


def _append(ds_name: str, schema: pa.Schema, rows: list[dict]) -> int:
    uri, opts = _uri(ds_name)
    table = pa.Table.from_pylist(rows, schema=schema)
    ds = lance.write_dataset(table, uri, mode="append", storage_options=opts)
    return ds.version


def _complete_row(r: dict, labels: list[str]) -> str | None:
    """`missing_part` of a stored row."""
    if r["status"] == PASSING:
        d = r.get("default_embedding")
        if d not in labels or r.get(d) is None:
            return f"no vector in {d}"
    elif not (r.get("reason") or "").strip():
        return "no reason for the missed block"
    if r.get("object_kind") == "beat" and r.get("beat") is None:
        return "no block: its beat"
    if r.get("object_kind") == "tile" and r.get("tile") is None:
        return "no block: its tile"
    return None


def _row_signals(r: dict) -> list[AncestorSignal]:
    if r.get("beat"):
        return beat_signals(r["beat"]["session"], r["beat"]["seq"])
    if r.get("tile"):
        t = r["tile"]
        return tile_signals(t["session"], t["rank"], t["seq"])
    return []


# ---- the three writes --------------------------------------------------------------------------------

@_on_store
def write_instances(instances: list[Instance]) -> Written:
    """Append one row per instance, each with a new instance id, in one commit. Writes the buffer only.
    Refuses the whole call, before writing anything, naming the instance and the rule."""
    ds = _open(HOT_BUFFER)
    columns = vector_columns(ds.schema)
    check_instances(instances, columns)
    if not instances:
        return Written([], [], [], ds.version)
    links = edge_fields(ds.schema)
    if "meta" not in links:
        for n, i in enumerate(instances):
            for e in i.edges:
                if e.meta is not None:
                    raise Refused(f"write_instances: instance {n} (node {i.node.id!r}): the edge {e.id!r} carries "
                                  f"details (meta), and this store's links have no meta column")
    at = _now()
    ids = [uuid7() for _ in instances]
    rows = [_row(iid, i, i.node.id, i.provenance, i.ready, False, at, list(columns), links)
            for iid, i in zip(ids, instances)]
    version = _append(HOT_BUFFER, ds.schema, rows)
    signals = _ordered(s for i in instances if i.ready and i.block is not None for s in block_signals(i.block))
    return Written(ids, signals, [], version)


@_on_store
def mark_ready(ids: list[str]) -> Written:
    """Set `ready` on each instance the buffer holds, in one commit; an id it does not hold comes back in
    `not_found`. Refuses, before changing anything, an instance that is not complete, naming the part.
    An instance already ready is left as it is and signals nothing."""
    asked = list(dict.fromkeys(ids))
    ds = _open(HOT_BUFFER)
    labels = list(vector_columns(ds.schema))
    held: dict[str, dict] = {}
    for k in range(0, len(asked), 256):
        chunk = asked[k:k + 256]
        for r in ds.to_table(filter=f"instance_id IN {_sql_in(chunk)}").to_pylist():
            held[r["instance_id"]] = r
    turning = []
    for iid in asked:
        r = held.get(iid)
        if r is None or r["ready"]:
            continue
        if not r["deleted"]:
            part = _complete_row(r, labels)
            if part:
                raise Refused(f"mark_ready: the instance {iid} (node {r['node_id']!r}) is not complete: {part}")
        turning.append(r)
    version = ds.version
    if turning:
        ds.update({"ready": "true"}, where=f"instance_id IN {_sql_in([r['instance_id'] for r in turning])}")
        version = _open(HOT_BUFFER).version
    return Written([i for i in asked if i in held], _ordered(s for r in turning for s in _row_signals(r)),
                   [i for i in asked if i not in held], version)


def _pinned() -> dict[str, int] | None:
    """The home tables' version the newest flush-log row recorded; None before the first flush."""
    import json
    rows = _open(FLUSH_LOG).to_table(columns=["flush_id", "version"]).to_pylist()
    if not rows:
        return None
    return json.loads(max(rows, key=lambda r: r["flush_id"])["version"])


#: Home tables opened at a pinned version, shared by every read in this process: a version never changes,
#: so one open (and the search index it loads, about 1 GB for the map) serves all of them. Opening per
#: read put one index copy per concurrent search in memory: 16 searches at once held ~19 GB.
_HOME_OPEN: dict[tuple, lance.LanceDataset] = {}
_HOME_OPEN_MAX = 8
_HOME_LOCK = threading.Lock()


def _home(name: str, pin: dict[str, int] | None) -> lance.LanceDataset:
    version = (pin or {}).get(name)
    if version is None:                                 # no pin: the latest, which moves; never shared
        return _open(name)
    key = (_base()[0], name, version)
    with _HOME_LOCK:
        ds = _HOME_OPEN.pop(key, None)
        if ds is None:
            ds = _open(name, version=version)
        _HOME_OPEN[key] = ds                            # newest last; the oldest goes past the cap
        while len(_HOME_OPEN) > _HOME_OPEN_MAX:
            _HOME_OPEN.pop(next(iter(_HOME_OPEN)))
        return ds


def _blocks_of(node_ids: list[str], buffer: lance.LanceDataset) -> list[AncestorSignal]:
    """The signals of each removed node that is a beat or a tile: from its newest buffered instance
    carrying a block, or else from home at the pin (the node's `block_id`, then that row)."""
    out: list[AncestorSignal] = []
    rows = buffer.to_table(filter=f"node_id IN {_sql_in(node_ids)}").to_pylist() if node_ids else []
    found: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: r["instance_id"]):
        if r.get("beat") or r.get("tile"):
            found[r["node_id"]] = r
    for r in found.values():
        out.extend(_row_signals(r))
    rest = [n for n in node_ids if n not in found]
    if rest:
        pin = _pinned()
        nodes = _home(NODES, pin).to_table(columns=["id", "block_id"], filter=f"id IN {_sql_in(rest)}").to_pylist()
        blocks = [n["block_id"] for n in nodes if n["block_id"]]
        if blocks:
            for b in _home(SESSION_CACHE, pin).to_table(columns=["session", "seq"], filter=f"id IN {_sql_in(blocks)}").to_pylist():
                out.extend(beat_signals(b["session"], b["seq"]))
            for t in _home(NARRATIVE_SUMMARY, pin).to_table(columns=["session", "rank", "seq"], filter=f"id IN {_sql_in(blocks)}").to_pylist():
                out.extend(tile_signals(t["session"], t["rank"], t["seq"]))
    return out


@_on_store
def delete_nodes(node_ids: list[str], provenance: Provenance) -> Written:
    """Append, per node id, one instance that is ready and deleted, carrying the node id and provenance and
    nothing else, in one commit. A beat's or tile's removal signals its ancestors. Refuses an empty node id
    and a node id given twice."""
    seen = set()
    for n in node_ids:
        if not n.strip():
            raise Refused("delete_nodes: a node id is empty")
        if n in seen:
            raise Refused(f"delete_nodes: the node id {n!r} is given twice")
        seen.add(n)
    ds = _open(HOT_BUFFER)
    if not node_ids:
        return Written([], [], [], ds.version)
    signals = _ordered(_blocks_of(list(node_ids), ds))
    at = _now()
    labels = list(vector_columns(ds.schema))
    ids = [uuid7() for _ in node_ids]
    rows = [_row(iid, None, n, provenance, True, True, at, labels) for iid, n in zip(ids, node_ids)]
    return Written(ids, signals, [], _append(HOT_BUFFER, ds.schema, rows))


# ---- the live reads -----------------------------------------------------------------------------
#
# What every search and lookup sees now: home at the version the last flush recorded (at its newest
# before the first flush), the buffer's ready instances laid over it, joined on node id, the winner of
# each node deciding what shows. The same rules as the store crate's `live_*`, in the same order.

@dataclass(frozen=True)
class Source:
    """Where a live answer came from: `home`, or `buffer` with the instance's id."""
    kind: str
    instance: str | None = None

    def __str__(self) -> str:
        return "home" if self.kind == "home" else f"buffer {self.instance}"


HOME = Source("home")


@dataclass
class LiveNode:
    node: NodeRecord
    object_kind: str | None
    status: str
    block: BeatRecord | TileRecord | None
    source: Source


@dataclass
class MapHit:
    node_id: str
    category: str
    object_kind: str | None
    modality: str
    distance: float


@dataclass
class LiveHit:
    hit: MapHit
    source: Source


@dataclass
class VectorRecord:
    node_id: str
    category: str
    object_kind: str | None
    modality: str
    vectors: dict[str, Embedding]


@dataclass
class MapFilter:
    """What a search keeps. An empty list means any."""
    categories: list[str] = field(default_factory=list)
    object_kinds: list[str] = field(default_factory=list)
    modalities: list[str] = field(default_factory=list)


@_on_store
def last_flush() -> dict[str, int] | None:
    """The home tables' version the last finished flush recorded; None before the first. Changes nothing."""
    return _pinned()


def is_placed_complete(row: dict) -> bool:
    """Every completeness rule of `check_one` except primary vector presence (Stage 3 parity)."""
    if row.get("deleted") or row.get("status") != PASSING:
        return False
    if row.get("reason") is not None:
        return False
    if not (row.get("node_id") or "").strip():
        return False
    category = (row.get("category") or "").strip()
    if not category:
        return False
    if not (row.get("text") or "").strip():
        return False
    obj_kind = row.get("object_kind")
    if obj_kind is not None and category != "object":
        return False
    if obj_kind == "beat":
        beat = row.get("beat")
        if not beat or row.get("block_id") != beat.get("id") or not (beat.get("text") or "").strip():
            return False
    elif obj_kind == "tile":
        tile = row.get("tile")
        if not tile or row.get("block_id") != tile.get("id") or not (tile.get("text") or "").strip():
            return False
    return True


def winner(rows: list[dict], *, include_placed: bool = False) -> dict | None:
    """Among eligible instances (`ready=True`, plus `is_placed_complete` unready rows when `include_placed=True`):
    the greatest id that is passing or deleted; failing that, the missed one with the greatest id."""
    if include_placed:
        eligible = [r for r in rows if r["ready"] or is_placed_complete(r)]
    else:
        eligible = [r for r in rows if r["ready"]]
    decisive = [r for r in eligible if r["deleted"] or r["status"] == PASSING]
    pool = decisive or [r for r in eligible if r["status"] == MISSED]
    return max(pool, key=lambda r: r["instance_id"]) if pool else None


def winners(rows: list[dict], *, include_placed: bool = False) -> dict[str, dict]:
    by_node: dict[str, list[dict]] = {}
    for r in rows:
        by_node.setdefault(r["node_id"], []).append(r)
    return {n: w for n, rs in by_node.items() if (w := winner(rs, include_placed=include_placed)) is not None}


def resolve(w: dict | None, home_status: str | None) -> str:
    """The rule of `live_nodes` for one node: `buffer`, `home` or `nothing`."""
    if w is not None and w["deleted"]:
        return "nothing"
    if w is not None and w["status"] == PASSING:
        return "buffer"
    if w is not None:
        return "home" if home_status == PASSING else "buffer"
    return "home" if home_status is not None else "nothing"


def _dedupe(ids: list[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def _where_in(key: str, values: list[str]):
    for k in range(0, len(values), 256):
        yield f"{key} IN {_sql_in(values[k:k + 256])}"


def _read(ds: lance.LanceDataset, key: str, values: list[str], columns=None) -> list[dict]:
    out: list[dict] = []
    for w in _where_in(key, values):
        out.extend(ds.to_table(filter=w, columns=columns).to_pylist())
    return out


def _ready_rows() -> list[dict]:
    return _open(HOT_BUFFER).to_table(filter="ready = true").to_pylist()


#: The buffer's ready winners, cached per store by buffer version. Re-reading the full buffer on
#: every lookup becomes expensive after large narrations, while checking the buffer version is cheap.
#: Any write advances the version so the next lookup refreshes. Bounded to the newest version per store.
_WINNERS: dict[str, tuple[int, dict]] = {}
_WINNERS_LOCK = threading.Lock()


def _ready_winners() -> dict[str, dict]:
    ds = _open(HOT_BUFFER)
    key, version = _base()[0], ds.version
    with _WINNERS_LOCK:                     # held through the read: lookups running at once wait for one read
        got = _WINNERS.get(key)
        if got is not None and got[0] == version:
            return got[1]
        wins = winners(ds.to_table(filter="ready = true").to_pylist())
        _WINNERS[key] = (version, wins)
        while len(_WINNERS) > 4:
            _WINNERS.pop(next(iter(_WINNERS)))
        return wins


def _block_status(r: dict) -> str:
    from narration import status as status_of  # the tools' copy of the rule
    s = r.get("status")
    return s if s in (PASSING, MISSED) else status_of(r["text"])


def _beat(r: dict) -> BeatRecord:
    return BeatRecord(**{k: r[k] for k in BeatRecord.__dataclass_fields__})


def _tile(r: dict) -> TileRecord:
    t = TileRecord(**{k: r[k] for k in TileRecord.__dataclass_fields__})
    t.children = list(t.children or [])
    return t


def _node(r: dict) -> NodeRecord:
    return NodeRecord(**{k: r[k] for k in NodeRecord.__dataclass_fields__})


def _home_nodes(pin: dict | None, ids: list[str]) -> dict[str, tuple[NodeRecord, str | None, str, object]]:
    """The home nodes among `ids`, at the pin: node, object kind, status, block. A node naming a block home
    does not hold is not passing; a node with no block is."""
    if not ids:
        return {}
    nodes = [_node(r) for r in _read(_home(NODES, pin), "id", ids)]
    try:
        map_tbl = _home("node_embedding", pin)
    except Exception as e:
        if "not found" in str(e).lower():
            kinds = {}
        else:
            raise
    else:
        kinds = {r["node_id"]: r["object_kind"] for r in _read(map_tbl, "node_id", ids, ["node_id", "object_kind"])}
    block_ids = [n.block_id for n in nodes if n.block_id]
    blocks: dict[str, tuple[object, str]] = {}
    if block_ids:
        for r in _read(_home(SESSION_CACHE, pin), "id", block_ids):
            blocks[r["id"]] = (_beat(r), _block_status(r))
        for r in _read(_home(NARRATIVE_SUMMARY, pin), "id", block_ids):
            blocks[r["id"]] = (_tile(r), _block_status(r))
    out = {}
    for n in nodes:
        if n.block_id is None:
            block, status = None, PASSING
        elif n.block_id in blocks:
            block, status = blocks[n.block_id]
        else:
            block, status = None, MISSED
        out[n.id] = (n, kinds.get(n.id), status, block)
    return out


def _row_block(r: dict):
    if r.get("beat"):
        return _beat(r["beat"])
    if r.get("tile"):
        return _tile(r["tile"])
    return None


def _row_node(r: dict) -> NodeRecord:
    return NodeRecord(id=r["node_id"], **{k: r[k] for k in NodeRecord.__dataclass_fields__ if k != "id"})


@_on_store
def live_nodes(ids: list[str], *, include_placed: bool = False) -> list[LiveNode]:
    """Each id asked, once, in the order asked, as every read sees it now."""
    ids = _dedupe(ids)
    rows = _read(_open(HOT_BUFFER), "node_id", ids) if ids else []
    wins = winners(rows, include_placed=include_placed)
    home = _home_nodes(_pinned(), ids)
    out = []
    for i in ids:
        w, h = wins.get(i), home.get(i)
        how = resolve(w, h[2] if h else None)
        if how == "buffer":
            out.append(LiveNode(_row_node(w), w["object_kind"], w["status"], _row_block(w), Source("buffer", w["instance_id"])))
        elif how == "home":
            out.append(LiveNode(h[0], h[1], h[2], h[3], HOME))
    return out


def _map_record(r: dict, labels: list[str]) -> VectorRecord:
    vectors = {}
    for l in labels:
        if r.get(l) is not None:
            vectors[l] = Embedding([float(x) for x in r[l]], r.get(f"{l}_setup"),
                                   CURRENT if r.get(f"{l}_status") == CURRENT else NOT_CURRENT)
    return VectorRecord(r["node_id"], r["category"], r["object_kind"], r["modality"], vectors)


@_on_store
def live_vectors(ids: list[str]) -> list[VectorRecord]:
    """For each id `live_nodes` would return: the winner's vectors over home's, label by label; home's alone
    when home is the source; none for a missed instance."""
    live = live_nodes(ids)
    pin = _pinned()
    mp = _home("node_embedding", pin)
    labels = list(vector_columns(mp.schema))
    wanted = [n.node.id for n in live if not (n.status == MISSED and n.source.kind == "buffer")]
    home = {r["node_id"]: _map_record(r, labels) for r in _read(mp, "node_id", wanted)} if wanted else {}
    inst = [n.source.instance for n in live if n.source.kind == "buffer"]
    bodies = {r["instance_id"]: r for r in _read(_open(HOT_BUFFER), "instance_id", inst)} if inst else {}
    out = []
    for n in live:
        if n.source.kind == "home":
            if n.node.id in home:
                out.append(home[n.node.id])
            continue
        if n.status == MISSED or n.source.instance not in bodies:
            continue
        b = bodies[n.source.instance]
        vectors = dict(home[n.node.id].vectors) if n.node.id in home else {}
        for l in vector_columns(_open(HOT_BUFFER).schema):
            if b.get(l) is not None:
                vectors[l] = Embedding([float(x) for x in b[l]], b.get(f"{l}_setup"),
                                       CURRENT if b.get(f"{l}_status") == CURRENT else NOT_CURRENT)
        out.append(VectorRecord(n.node.id, b["category"], b["object_kind"], b["modality"], vectors))
    return out


def _edge(e: dict) -> EdgeRecord:
    return EdgeRecord(**{k: e.get(k) if k == "meta" else e[k] for k in EdgeRecord.__dataclass_fields__})


@_on_store
def live_edges(node_ids: list[str]) -> list[EdgeRecord]:
    """Every edge with an end among `node_ids`, home's and the ready winners' together, each id once, the
    buffer's copy winning; none with an end whose node is deleted. Ordered by id."""
    ids = _dedupe(node_ids)
    wanted = set(ids)
    wins = _ready_winners()
    deleted = {n for n, w in wins.items() if w["deleted"]}
    edges: dict[str, tuple[str | None, EdgeRecord]] = {}
    if ids:
        et = _home("edges", _pinned())
        for k in range(0, len(ids), 256):
            lst = _sql_in(ids[k:k + 256])
            for e in et.to_table(filter=f"src IN {lst} OR dst IN {lst}").to_pylist():
                edges[e["id"]] = (None, _edge(e))
    for w in wins.values():
        if w["deleted"]:
            continue
        for e in w["edges"] or []:
            if e["src"] not in wanted and e["dst"] not in wanted:
                continue
            have = edges.get(e["id"])
            if have is None or have[0] is None or w["instance_id"] > have[0]:
                edges[e["id"]] = (w["instance_id"], _edge(e))
    removals = _removals()                              # an edge removed through the buffer is hidden
    return [e for _, (c, e) in sorted(edges.items())
            if not _removed(removals, e.id, c) and e.src not in deleted and e.dst not in deleted]


def _f32(x: float) -> float:
    import struct
    return struct.unpack("f", struct.pack("f", x))[0]


def cosine_distance(a: list[float], b: list[float]) -> float:
    """1 - cos, summed in order in double precision and returned as a float32, as the store crate does."""
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        x, y = float(_f32(x)), float(_f32(y))
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 1.0
    import math
    return _f32(1.0 - dot / (math.sqrt(na) * math.sqrt(nb)))


def _keeps(f: MapFilter, category: str, kind: str | None, modality: str) -> bool:
    return ((not f.categories or category in f.categories)
            and (not f.object_kinds or (kind is not None and kind in f.object_kinds))
            and (not f.modalities or modality in f.modalities))


def filter_sql(label: str, f: MapFilter) -> str:
    # No `<label> IS NOT NULL`: a vector search never returns a row without a vector, and using it
    # as a prefilter forces every search to scan the entire vector column.
    parts = [f"{label}_status = 'current'"]
    if f.categories:
        parts.append(f"category IN {_sql_in(f.categories)}")
    if f.object_kinds:
        parts.append(f"object_kind IN {_sql_in(f.object_kinds)}")
    if f.modalities:
        parts.append(f"modality IN {_sql_in(f.modalities)}")
    return " AND ".join(parts)


@_on_store
def live_nearest(embedding_type: str, query: list[float], filter: MapFilter, k: int) -> list[LiveHit]:
    """The `k` live nodes nearest `query` in the `embedding_type` column, nearest first. Refuses an unknown
    type or a query of the wrong length before searching, naming what the map has."""
    pin = _pinned()
    mp = _home("node_embedding", pin)
    columns = vector_columns(mp.schema)
    if embedding_type not in columns:
        has = ", ".join(f"{l} ({w} wide)" for l, w in sorted(columns.items()))
        raise Refused(f"live_nearest: the map has no column for the embedding task type {embedding_type!r}; "
                      f"its vector columns are: {has}")
    if len(query) != columns[embedding_type]:
        raise Refused(f"live_nearest: the query has {len(query)} values; the map's {embedding_type} column is "
                      f"{columns[embedding_type]} wide")
    predicate = filter_sql(embedding_type, filter)
    if k == 0:
        return []
    wins = _ready_winners()
    overridden = {n for n, w in wins.items() if w["deleted"] or w["status"] == PASSING}
    buffer_hits = []
    for n, w in wins.items():
        if w["deleted"] or w["status"] != PASSING or w.get(embedding_type) is None:
            continue
        if w.get(f"{embedding_type}_status") != CURRENT or not _keeps(filter, w["category"], w["object_kind"], w["modality"]):
            continue
        buffer_hits.append(LiveHit(MapHit(n, w["category"], w["object_kind"], w["modality"],
                                          cosine_distance(query, w[embedding_type])), Source("buffer", w["instance_id"])))
    import pyarrow as _pa
    q = _pa.array([_f32(x) for x in query], type=_pa.float32())
    if _AT.get() is None and storesvc.on():
        # the store service keeps the map open at this version with its index loaded
        got = storesvc.map_nearest(embedding_type, q.to_pylist(), predicate,
                                   ["node_id", "category", "object_kind", "modality"], k + len(overridden),
                                   minimum_nprobes=20, version=(pin or {}).get("node_embedding")).to_pylist()
    else:
        got = mp.to_table(columns=["node_id", "category", "object_kind", "modality"], filter=predicate, prefilter=True,
                          nearest={"column": embedding_type, "q": q, "k": k + len(overridden), "metric": "cosine",
                                   "minimum_nprobes": 20}).to_pylist()
    home_hits = [LiveHit(MapHit(r["node_id"], r["category"], r["object_kind"], r["modality"], r["_distance"]), HOME)
                 for r in got if r["node_id"] not in overridden]
    hits = sorted(buffer_hits + home_hits, key=lambda h: (h.hit.distance, h.hit.node_id))
    return hits[:k]


# ---- additional live reads -----------------------------------------------------------------------------
#
# Same merge rule as above (home at the last flush's version, the ready winners over it, `resolve`
# deciding), matching the store crate's `pending_nodes`, `live_blocks` and `live_nodes_where`:
#
#   pending_nodes(ids) -> [Pending]      the buffer's not-ready instances of those nodes, with the part each
#                                        lacks (how narrate learns of a block whose vector failed)
#   live_blocks(...) -> [LiveBlock]      the beats of a session and the tiles of a run (or of some ids), live
#   live_nodes_where(predicate, keep)    the live nodes a condition on `nodes`' own columns picks

NOT_MARKED_READY = "complete, not yet marked ready"


@dataclass
class Pending:
    """A not-ready instance in the buffer: written, not yet complete (or never marked ready)."""
    node_id: str
    instance: str
    node: NodeRecord
    object_kind: str | None
    block: BeatRecord | TileRecord | None
    status: str
    reason: str


def block_node_id(block_id: str) -> str:
    """A block's node id: `object:` and the block id."""
    return f"object:{block_id}"


@_on_store
def pending_nodes(ids: list[str]) -> list[Pending]:
    """The buffer's not-ready instances of `ids`, each node at most once, in the order asked, with the
    reason each is not ready: its newest not-ready instance, when no ready instance of it is newer. A
    removal is never pending. No read of home."""
    ids = _dedupe(ids)
    if not ids:
        return []
    buf = _open(HOT_BUFFER)
    labels = list(vector_columns(buf.schema))
    by: dict[str, list[dict]] = {}
    for r in _read(buf, "node_id", ids):
        by.setdefault(r["node_id"], []).append(r)
    out = []
    for i in ids:
        rs = by.get(i) or []
        ready = [r["instance_id"] for r in rs if r["ready"]]
        waiting = [r for r in rs if not r["ready"] and not r["deleted"]]
        if not waiting:
            continue
        p = max(waiting, key=lambda r: r["instance_id"])
        if ready and max(ready) > p["instance_id"]:
            continue
        out.append(Pending(p["node_id"], p["instance_id"], _row_node(p), p["object_kind"], _row_block(p),
                           p["status"], _complete_row(p, labels) or NOT_MARKED_READY))
    return out


@dataclass
class LiveBlock:
    """A beat or a tile as every read sees it now."""
    node_id: str
    block: BeatRecord | TileRecord
    status: str
    source: Source


def _lit(value: str) -> str:
    """One SQL string literal, quotes refused as `_sql_in` refuses them."""
    return _sql_in([value])[1:-1]


def _block_keeps(b, *, session, run_id, ids) -> bool:
    if ids is not None and b.id not in ids:
        return False
    if session is not None and b.session != session:
        return False
    if run_id is not None and isinstance(b, TileRecord) and b.run_id != run_id:
        return False
    return True


@_on_store
def live_blocks(*, session: str | None = None, run_id: str | None = None, ids: list[str] | None = None,
                beats: bool = True, tiles: bool = True, include_placed: bool = False) -> list[LiveBlock]:
    """The live beats and tiles the conditions pick, every condition given applying: `session` (beats and
    tiles), `run_id` (tiles only: a beat is shared by every run over its session), `ids` (block ids). Home's
    rows at the last flush's version with the buffer's ready winners over them (or placed-complete winners
    when `include_placed=True`), node by node, as `live_nodes` resolves. Ordered beats first, then by
    session or run, rank and position."""
    if ids is not None:
        ids = _dedupe(ids)
        if not ids:
            return []
    wins = winners(_open(HOT_BUFFER).to_table().to_pylist(), include_placed=True) if include_placed else _ready_winners()
    pin = _pinned()
    home: list[tuple[object, str]] = []

    def scan(table: str, conds: list[str], make) -> None:
        ds = _home(table, pin)
        where = " AND ".join(conds) or None
        if ids is not None:
            for w in _where_in("id", ids):
                for r in ds.to_table(filter=f"{where} AND {w}" if where else w).to_pylist():
                    home.append((make(r), _block_status(r)))
        else:
            for r in ds.to_table(filter=where).to_pylist():
                home.append((make(r), _block_status(r)))

    if beats:
        scan(SESSION_CACHE, [f"session = {_lit(session)}"] if session is not None else [], _beat)
    if tiles:
        conds = []
        if session is not None:
            conds.append(f"session = {_lit(session)}")
        if run_id is not None:
            conds.append(f"run_id = {_lit(run_id)}")
        scan(NARRATIVE_SUMMARY, conds, _tile)
    want = set(ids) if ids is not None else None

    def keeps(b) -> bool:
        if isinstance(b, BeatRecord) and not beats or isinstance(b, TileRecord) and not tiles:
            return False
        return _block_keeps(b, session=session, run_id=run_id, ids=want)

    out: list[LiveBlock] = []
    seen: set[str] = set()
    for b, st in home:
        nid = block_node_id(b.id)
        if nid in seen:
            continue
        seen.add(nid)
        w = wins.get(nid)
        how = resolve(w, st)
        if how == "buffer":
            wb = _row_block(w)
            if wb is not None and keeps(wb):
                out.append(LiveBlock(nid, wb, w["status"], Source("buffer", w["instance_id"])))
        elif how == "home":
            out.append(LiveBlock(nid, b, st, HOME))
    for nid, w in wins.items():
        if nid in seen or w["deleted"]:
            continue
        wb = _row_block(w)
        if wb is not None and keeps(wb) and resolve(w, None) == "buffer":
            out.append(LiveBlock(nid, wb, w["status"], Source("buffer", w["instance_id"])))

    def order(x: LiveBlock):
        b = x.block
        return (0, b.session, 0, b.seq, b.id) if isinstance(b, BeatRecord) else (1, b.run_id, b.rank, b.seq, b.id)
    return sorted(out, key=order)


@_on_store
def live_nodes_where(predicate: str | None, keep) -> list[LiveNode]:
    """The live nodes a condition on `nodes`' own columns picks (`predicate`, SQL, or None for every node),
    as `live_nodes` gives them. `keep(NodeRecord) -> bool` is the same condition on a record: it decides
    for the buffer's winners, and for a home node a winner replaces."""
    wins = _ready_winners()
    pin = _pinned()
    ids = [r["id"] for r in _home(NODES, pin).to_table(columns=["id"], filter=predicate).to_pylist()]
    ids = _dedupe(ids)
    extra = [n for n, w in wins.items() if n not in set(ids) and not w["deleted"] and keep(_row_node(w))]
    home = _home_nodes(pin, ids + extra)
    out = []
    for i in ids:
        w, h = wins.get(i), home.get(i)
        how = resolve(w, h[2] if h else None)
        if how == "buffer" and keep(_row_node(w)):
            out.append(LiveNode(_row_node(w), w["object_kind"], w["status"], _row_block(w), Source("buffer", w["instance_id"])))
        elif how == "home":
            out.append(LiveNode(h[0], h[1], h[2], h[3], HOME))
    for i in extra:
        w, h = wins[i], home.get(i)
        if resolve(w, h[2] if h else None) == "buffer":
            out.append(LiveNode(_row_node(w), w["object_kind"], w["status"], _row_block(w), Source("buffer", w["instance_id"])))
    return out


# ---- edge removals through the buffer ------------------------------------------------------------------
#
# The same table and rule as the store crate's `remove_edges`: one row per edge id in `edge_removals`, ready at
# once; a live read hides an edge whose newest removal is newer than the copy it would show; the flush (Rust)
# takes the removals home in the same land of `edges`.

EDGE_REMOVALS = "edge_removals"


def _removals() -> dict[str, str]:
    """The newest removal id of each removed edge; {} when the store has no removals table."""
    try:
        rows = _open(EDGE_REMOVALS).to_table(columns=["removal_id", "edge_id"]).to_pylist()
    except (ValueError, OSError, FileNotFoundError):
        return {}
    out: dict[str, str] = {}
    for r in rows:
        if r["removal_id"] > out.get(r["edge_id"], ""):
            out[r["edge_id"]] = r["removal_id"]
    return out


def _removed(removals: dict[str, str], edge_id: str, copy: str | None) -> bool:
    r = removals.get(edge_id)
    return r is not None and (copy is None or r > copy)


@_on_store
def remove_edges(edge_ids: list[str], provenance: Provenance) -> list[str]:
    """Remove these edges through the buffer: one row each, in one commit; refuses an empty id and an id
    given twice, before writing. Returns the removals' ids."""
    seen = set()
    for e in edge_ids:
        if not e.strip():
            raise Refused("remove_edges: an edge id is empty")
        if e in seen:
            raise Refused(f"remove_edges: the edge id {e!r} is given twice")
        seen.add(e)
    if not edge_ids:
        return []
    ds = _open(EDGE_REMOVALS)
    at = _now()
    ids = [uuid7() for _ in edge_ids]
    rows = [{"removal_id": i, "edge_id": e, "task_type": provenance.task_type, "setup": provenance.setup,
             "writer": provenance.writer, "written_at": at} for i, e in zip(ids, edge_ids)]
    _append(EDGE_REMOVALS, ds.schema, rows)
    return ids


@_on_store
def live_edges_where(predicate: str, keep) -> list[EdgeRecord]:
    """The live edges a condition on `edges`' own columns picks (`predicate`, SQL); `keep(EdgeRecord)` is the
    same condition on a record, for the buffer's edges. Each id once, the buffer's copy winning; none with a
    deleted end, none removed. Ordered by id."""
    wins = _ready_winners()
    deleted = {n for n, w in wins.items() if w["deleted"]}
    removals = _removals()
    edges: dict[str, tuple[str | None, EdgeRecord]] = {}
    for e in _home("edges", _pinned()).to_table(filter=predicate).to_pylist():
        edges[e["id"]] = (None, _edge(e))
    for w in wins.values():
        if w["deleted"]:
            continue
        for e in w["edges"] or []:
            rec = _edge(e)
            if not keep(rec):
                continue
            have = edges.get(e["id"])
            if have is None or have[0] is None or w["instance_id"] > have[0]:
                edges[e["id"]] = (w["instance_id"], rec)
    return [e for _, (c, e) in sorted(edges.items())
            if not _removed(removals, e.id, c) and e.src not in deleted and e.dst not in deleted]


# ---- files by hash, and the rows of each table --------------------------------------------------------
#
# The store's `assets` table, written directly, one commit per
# call; a hash the table holds is skipped. `table_rows` counts each table's rows now, reading only.

ASSETS = "assets"


@dataclass
class AssetRecord:
    sha256: str
    kind: str
    mime: str
    byte_len: int
    data: bytes | None = None     # None when read without the bytes


@_on_store
def write_assets(rows: list[AssetRecord]) -> int:
    """Add, in one commit, the rows whose hash the table does not hold; a hash it holds, or one given twice,
    is written once. Returns how many rows were added. Refuses the whole call, before writing, a row with no
    bytes, a `byte_len` that is not the bytes' length, or a `sha256` that is not the bytes' hash."""
    for n, r in enumerate(rows):
        if r.data is None:
            raise Refused(f"write_assets: row {n} ({r.sha256}): no bytes")
        if r.byte_len != len(r.data):
            raise Refused(f"write_assets: row {n} ({r.sha256}): byte_len {r.byte_len}, the bytes are {len(r.data)}")
        if hashlib.sha256(r.data).hexdigest() != r.sha256:
            raise Refused(f"write_assets: row {n}: {r.sha256} is not the sha256 of its bytes")
    ds = _open(ASSETS)
    wanted = list(dict.fromkeys(r.sha256 for r in rows))
    held = {x["sha256"] for x in _read(ds, "sha256", wanted, ["sha256"])} if wanted else set()
    new, seen = [], set()
    for r in rows:
        if r.sha256 in held or r.sha256 in seen:
            continue
        seen.add(r.sha256)
        new.append({"sha256": r.sha256, "kind": r.kind, "mime": r.mime, "data": r.data, "byte_len": r.byte_len})
    if new:
        _append(ASSETS, ds.schema, new)
    return len(new)


@_on_store
def read_assets(hashes: list[str], *, with_data: bool = True) -> list[AssetRecord]:
    """Each hash asked that the table holds, once, in the order asked; with its bytes unless `with_data` is
    False."""
    hashes = _dedupe(hashes)
    if not hashes:
        return []
    cols = ["sha256", "kind", "mime", "byte_len"] + (["data"] if with_data else [])
    got = {}
    for r in _read(_open(ASSETS), "sha256", hashes, cols):
        got.setdefault(r["sha256"], r)
    return [AssetRecord(h, got[h]["kind"], got[h]["mime"], got[h]["byte_len"], got[h].get("data") if with_data else None)
            for h in hashes if h in got]


@_on_store
def table_rows(names: list[str]) -> dict[str, int]:
    """Each named table's rows now (its newest version), reading only."""
    return {n: _open(n).count_rows() for n in names}


# ---- the command form ------------------------------------------------------------------------------
#
#   python hot_buffer.py live <node id>...
#   python hot_buffer.py search "<words>" [--k N] [--kind beat|tile|document] [--category C]
#
# Prints what the Rust demonstration's `demo live` and `demo search` print for the same question, line for
# line (less the demo's own lines about home and the store). The guard runs first: every store URL is
# 127.0.0.1 on a port the file named by HOT_BUFFER_PORTS lists and never a port on the never-address list;
# the embedder is reached only at the task-type file's [embedder] endpoint, through the tools' capped call.

NEVER = {8333, 8888, 9333, 8110, 8111, 8112, 8080, 9101, 23646, 18080, 18333, 18888, 19333, 19101, 33646}


def _guard() -> None:
    from urllib.parse import urlparse
    path = os.environ.get("HOT_BUFFER_PORTS")
    if not path:
        raise SystemExit("guard: refused: set HOT_BUFFER_PORTS to the ports file the store's endpoints must be on")
    ports = set()
    for line in open(path):
        if "=" in line and not line.lstrip().startswith("#"):
            ports.add(int(line.split("=", 1)[1].split()[0]))
    for key in ("S3_ENDPOINT", "S3_CATALOG", "AWS_ENDPOINT"):
        url = os.environ.get(key)
        if url is None:
            continue
        u = urlparse(url)
        if u.scheme != "http" or u.hostname != "127.0.0.1":
            raise SystemExit(f"guard: refused {url}: {key} must be http://127.0.0.1:<port>")
        if u.port in NEVER:
            raise SystemExit(f"guard: refused {url}: port {u.port} is never addressed (part 6)")
        if u.port not in ports:
            raise SystemExit(f"guard: refused {url}: port {u.port} is not listed in {path}")


def _short(s: str, n: int) -> str:
    one = " ".join(s.split())
    return one if len(one) <= n else one[:n] + "…"


def _id_word(i: str) -> str:
    return i if len(i) <= 60 else i[:24] + "…" + i[-30:]


def _block_word(b) -> str:
    if isinstance(b, BeatRecord):
        return f"beat #{b.seq}"
    if isinstance(b, TileRecord):
        return f"tile rank {b.rank} index {b.seq} hi {b.hi}"
    return "no block"


def _cmd_live(ids: list[str]) -> None:
    nodes = {n.node.id: n for n in live_nodes(ids)}
    vectors = {v.node_id: v for v in live_vectors(ids)}
    edges = live_edges(ids)
    for i in ids:
        print(i)
        n = nodes.get(i)
        if n:
            print(f"  live    {n.source}  {n.status}  {_block_word(n.block)}  \"{_short(n.node.text, 70)}\"")
        else:
            print("  live    nothing (deleted, or nowhere)")
        v = vectors.get(i)
        if v and v.vectors:
            for label, e in sorted(v.vectors.items()):
                print(f"  vector  {label}: {len(e.vector)} values, {e.status}, setup {e.setup or '-'}, first {e.vector[0]:.4f}")
        else:
            print("  vector  none")
        mine = [e for e in edges if i in (e.src, e.dst)]
        print(f"  edges   {len(mine)} live")
        for e in mine[:6]:
            arrow, end = ("-> ", e.dst) if e.src == i else ("<- ", e.src)
            print(f"          {e.relation} {arrow}{_id_word(end)}")


def _flag(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None


def _cmd_search(args: list[str]) -> None:
    import tomllib
    import narrate
    words = args[0]
    k = int(_flag(args, "--k") or 10)
    f = MapFilter(categories=[c] if (c := _flag(args, "--category")) else [],
                  object_kinds=[o] if (o := _flag(args, "--kind")) else [])
    roles = tomllib.load(open(narrate.roles_file(), "rb"))
    label = next(l for l, s in roles.items() if isinstance(s, dict) and s.get("kind") == "embedding")
    e = narrate.llm(label)
    if e.endpoint != roles[label]["endpoint"]:
        raise SystemExit(f"guard: refused {e.endpoint}: the embedder is reached only at the [{label}] endpoint")
    [q] = e.embed([words])
    hits = live_nearest(label, q, f, k)
    texts = {n.node.id: n.node.text for n in live_nodes([h.hit.node_id for h in hits])}
    print(f"live_nearest \"{_short(words, 60)}\" (k {k}, filter {f}): {len(hits)} hits")
    for n, h in enumerate(hits, 1):
        kind = h.hit.object_kind or h.hit.category
        src = "home" if h.source.kind == "home" else "buffer"
        print(f"  {n:>2}. {h.hit.distance:.4f}  {src:<7} {kind:<8} {_id_word(h.hit.node_id)}  \"{_short(texts.get(h.hit.node_id, ''), 50)}\"")
    print(narrate.call_report())


if __name__ == "__main__":
    import sys
    _guard()
    if len(sys.argv) >= 3 and sys.argv[1] == "live":
        _cmd_live(sys.argv[2:])
    elif len(sys.argv) >= 3 and sys.argv[1] == "search":
        _cmd_search(sys.argv[2:])
    else:
        raise SystemExit('usage: python hot_buffer.py live <node id>... | search "<words>" [--k N] [--kind K] [--category C]')
