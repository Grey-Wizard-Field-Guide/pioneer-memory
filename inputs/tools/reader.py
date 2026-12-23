"""reader.py — the session reader stage tool (stage `read`).

Part 1 (the `objects` step): a DOFM run's narrated dialectic enters the graph. Every beat (rank 0) and
every tile (r4, r16, …) becomes an `object` node (text modality) — stored text that exists; its kind is
not a category, it lives in the id and the structure:

  * id keeps the natural key behind a prefix, so prefix filters work the way `object:src/%` does
    for files: beat -> `object:narr:<session>/<recipe>/<seq>` (its session_cache id), tile ->
    `object:tile:<hash>` (its narrative_summary id). `project` carries the session.
  * `parent_of` (same-kind, object -> object) is the pyramid: tile -> its children; r4 -> its beats.
  * `next` (Structural, sequence within a source) chains consecutive same-rank objects.
  * `meta` carries the position (run, rank, seq, lo, hi, raw span) — never queried, read by the api.

Vectors: tiles already have one (node_embedding, written on build); beats are embedded here on first
materialization and cached into node_embedding under the same recipe.

Part 2 (the reading itself — spans, stance, links, resolution) lands under the same module.

    cd inputs/tools && set -a; . ../../../.env; set +a
    uv run --with lancedb==0.37.1 --with 'gliner2[local]==2.0.0' --with torch==2.9.1 \
           --with transformers==4.57.1 --with scikit-learn==1.8.0 --with numpy==2.3.5 \
           python reader.py session <session_id>

**The queue passes a session, not a run** (`{session}`), so `session` is the stage's entry point: it
resolves the session's newest run exactly as the service does (`narration.newest_run`, the
`digest_run` row of that session with the latest `created`, whatever narrated its first beats),
materializes that run's objects, reads what is new and applies. The run's beats are the narration
beats over the session's positions (`narration.beats_over`), one per position whatever made it. The run-id
commands (`objects`, `read`, `read-many`) are unchanged and still work by hand.

**A pass reads only what is new.** The queue extends the same run on every flush (the service adds
`--run <newest>` to the narrate command), so re-reading every
object of a 1,200-beat run per flush is unaffordable. An object is skipped when the store already shows
this run's reading edges leaving it — `edges.source_session = "<session>|<run_id>"`, which is exactly the
tag the apply step writes and deletes — or when its own node carries this run's read receipt
(`meta.read == run_id`), which is what marks an object the reader read and found nothing in (8.6% of
them, measured over 120 reader reports). Both signals live in the store, so `objects` and `read` remain
separable and a killed pass resumes.

**An object that no longer exists takes its edges with it.** `materialize` deletes the session's
narration objects whose underlying row (a `session_cache` beat, a `narrative_summary` tile) is gone,
together with every edge touching them, so a session never accumulates the readings of a tile that was
purged and not rebuilt.

**A pass costs what the session brought, not what the store holds.** Three whole-store reads are
avoided on every pass:

  * the node table is never loaded whole into memory: spans are matched through the store —
    `nearest_points` asks the vector index for the nearest candidates to each span, and the exact
    cosine check and 0.72 threshold run on what comes back.
  * the vocabulary corpus is cached (`state/vocab_corpus.json`, rebuilt when stale) instead of
    reading every tile of every run and refitting TF-IDF on every pass; each pass scores its own
    tiles against the cached corpus.
  * sessions with nothing new exit immediately: `pending` checks ids, text, and read receipts
    with small selects before touching the model or any vector.

**Pass cost scales with the session even for large sessions.** `CANDIDATES` is 25, the vector index
uses IVF_SQ merged into a single segment (`MERGE_INDICES`), and `nodes.category` carries a bitmap
index so the category prefilter avoids full-column scans per query. Exact cosine on the real vectors
still makes the final resolution decision.

What a pass minted is NOT folded into the vector index by the pass. A fold writes a whole new copy of
the index, and doing that per pass creates large numbers of abandoned index copies. The fold belongs
to the upkeep call, `maintain.py optimize <table>`, run once per cycle after the work. A span can
still match a point minted a moment ago: `nearest_points` is served rows the index has not caught up
with, which is why nothing here depends on the fold having happened.

**Every step says when it started and how long it took** (`phase`), and stdout is line-buffered, so a
pass that is killed leaves a log whose last line names the step it was in.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import embed
import hot_buffer as hb
import narrate
import narration
import rollup
import store
from schema import Edge, Node

# **A killed pass must say where it stopped.** Python block-buffers stdout when piped (as under the
# job runner), which can hide recent output if a pass is terminated mid-flight. Line buffering ensures
# every log line is flushed immediately, and the phase markers below identify the active step.
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:                                   # a stdout that cannot be reconfigured is not fatal
    pass


def say(msg: str) -> None:
    """One line of the pass's log, in the tools' voice, on the wire immediately."""
    print(f"reader: {msg}", flush=True)


class phase:
    """**One named step of a pass, which announces itself.** Entering prints the step and what it is
    about to do; leaving prints how long it took, or that it failed and with what. A pass that is
    killed therefore leaves a log whose last line names the step it was in and when that step began.

        with phase("match", f"{n} spans") as p:
            ...
            p.note(f"{hits} resolved")
    """

    def __init__(self, name: str, detail: str = ""):
        self.name, self.detail, self.t0 = name, detail, time.time()

    def __enter__(self) -> phase:
        self.t0 = time.time()
        say(f"{self.name} — start{f' ({self.detail})' if self.detail else ''}")
        self.detail = ""
        return self

    def note(self, detail: str) -> None:
        """What the step turned out to be; printed on the way out, beside the elapsed time."""
        self.detail = detail

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0

    def __exit__(self, exc_type, exc, tb) -> bool:
        how = "done" if exc_type is None else f"FAILED ({exc_type.__name__}: {str(exc)[:120]})"
        say(f"{self.name} — {how} in {self.elapsed:.1f}s{f' — {self.detail}' if self.detail else ''}")
        return False


NARR_PREFIX = "object:narr:"
TILE_PREFIX = "object:tile:"

#: Where the pass's report and the read-many log are written: `DT_READER_OUT` where it is set (a store running from
#: a release folder, which is never written to: the development protocol), else `out/` beside this file, as before.
OUT = pathlib.Path(os.environ.get("DT_READER_OUT") or pathlib.Path(__file__).resolve().parent / "out")

#: Where an object's read receipt lives in its `meta` JSON: `{"read": "<run_id>"}`.
READ_KEY = "read"

#: And where a minted point records the run that minted it: `{"minted_by": "<run_id>"}`.
MINTED_KEY = "minted_by"

#: Where the vocabulary's corpus half is cached (see `corpus_df`).
STATE = pathlib.Path(os.environ.get("DT_READER_STATE") or pathlib.Path(__file__).resolve().parent / "state")

#: Write CALLS per table, for the one cost line the queue reads to know what to compact (5.2:
#: `tables_written` scans the log for a line holding "cost" and "writes:").
WRITES: Counter = Counter()
ROWS: Counter = Counter()


def _wrote(table: str, rows: int) -> None:
    WRITES[table] += 1
    ROWS[table] += rows


def cost_line(head: str) -> str:
    w = ", ".join(f"{t} {WRITES[t]} write{'' if WRITES[t] == 1 else 's'} "
                  f"({ROWS[t]} row{'' if ROWS[t] == 1 else 's'})" for t in sorted(WRITES))
    return f"reader: cost — {head}; writes: {w or '(none)'}"


def object_id(row_id: str) -> str:
    """`narr:...` / `tile:...` -> the object node id (natural key kept behind the prefix)."""
    return "object:" + row_id


def row_id(node_id: str) -> str:
    """The inverse: an object node id -> the `session_cache` / `narrative_summary` row id behind it."""
    return node_id.split(":", 1)[1]


def is_narration_object(node_id: str) -> bool:
    return node_id.startswith(NARR_PREFIX) or node_id.startswith(TILE_PREFIX)


def _q(s: str) -> str:
    """One value, quoted for a SQL filter."""
    return "'" + str(s).replace("'", "''") + "'"


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _meta(row: dict) -> dict:
    try:
        return json.loads(row.get("meta") or "{}")
    except Exception:
        return {}


# ---- asking the store in small pieces --------------------------------------------------------
#: How many workers share the round trips. Every read below is a request to object storage, so the
#: cost is latency, not work: 48 span searches take 0.27 s sixteen at a time and 2.8 s one at a time.
WORKERS = 16
#: How many span searches run concurrently against the shared map (`DT_READER_SEARCHES`, default 4).
#: Default 4 balances latency against memory usage (~2.4 GB); higher concurrency increases tail latency and RAM.
SEARCHES = int(os.environ.get("DT_READER_SEARCHES") or 4)


def _in_chunks(db, table: str, col: str, values, cols: list[str], chunk: int = 250,
               workers: int = 8) -> list[dict]:
    """`col IN (...)` over a list too long for one filter: chunked, several chunks at a time."""
    values = list(values)
    if not values:
        return []
    parts = [values[i:i + chunk] for i in range(0, len(values), chunk)]

    def one(part):
        return (db.open_table(table).search().where(f"{col} IN {store.sql_in(part)}")
                .select(list(cols)).limit(len(part)).to_arrow().to_pylist())

    if len(parts) == 1 or workers <= 1:
        return [r for p in parts for r in one(p)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(workers, len(parts))) as ex:
        return [r for got in ex.map(one, parts) for r in got]


#: How many embedding batches are in flight at once. `embed.embed` posts sixteen texts per request and
#: walks the list one request at a time, which is right for a handful of spans and wrong for thousands:
#: 4,462 spans are 280 round trips to the embedding server, and serially that measured 70.0 s. The endpoint
#: serves them concurrently, so the batches are sent several at a time here — 6, which is where the
#: measured gain flattens and well inside what one embedding server should be asked to hold.
EMBED_WORKERS = 6


def embed_many(texts: list[str], workers: int = EMBED_WORKERS) -> list[list[float]]:
    """`embed.embed`, with its batches in flight together. Same batching, same order out."""
    texts = list(texts)
    if len(texts) <= embed.BATCH or workers <= 1:
        return embed.embed(texts)
    parts = [texts[i:i + embed.BATCH] for i in range(0, len(texts), embed.BATCH)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(workers, len(parts))) as ex:
        return [v for got in ex.map(embed.embed, parts) for v in got]


def vectors_by_id(db, ids) -> dict[str, list[float]]:
    """The vectors of these nodes and no others — what `central` needs on the edges a pass writes."""
    return {r["id"]: r["vector"] for r in _in_chunks(db, "nodes", "id", ids, ["id", "vector"])}


def nodes_present(db, ids, drop_minted_by: str | None = None) -> set[str]:
    """Which of these node ids the store already holds — the question `node_ids` used to answer by
    holding the whole table. `drop_minted_by` counts a node THIS run minted as absent, which is what
    a whole-run pass needs: it drops and re-mints its own points."""
    rows = _in_chunks(db, "nodes", "id", ids, ["id", "meta"])
    return {r["id"] for r in rows if not (drop_minted_by and _meta(r).get(MINTED_KEY) == drop_minted_by)}


def minted_by(db, run_id: str) -> list[str]:
    """The nodes this run minted — `meta.minted_by == run_id`. `meta` is a JSON string, so the store
    is asked with a LIKE over that one column (0.03 s over 70,153 rows) and every row it returns is
    confirmed by parsing, never trusted to the pattern."""
    like = _q(f'%"{MINTED_KEY}": "{run_id}"%')          # how json.dumps writes it, space included
    rows = (db.open_table("nodes").search().where(f"meta LIKE {like}")
            .select(["id", "meta"]).limit(2_000_000).to_arrow().to_pylist())
    return [r["id"] for r in rows if _meta(r).get(MINTED_KEY) == run_id]


#: **What a fold does with the delta it makes.** `optimize_indices()` does not add rows to the existing
#: index: it builds a separate delta index over the new rows beside the old one, and
#: `num_indices_to_merge` controls how many existing segments it merges that delta into. Leaving it at
#: its default merges none, so every pass adds a segment and every search must consult them all,
#: severely degrading search latency. Setting this to 1 merges the delta back into the existing index
#: so a store stays at one segment, and repairs an index that has already fragmented.
MERGE_INDICES = 1


def index_segments(tbl) -> int:
    """How many segments the vector index is in — one after a healthy fold, 378 after 377 unhealthy
    ones. Asked of `pylance`'s statistics, which name them; 0 when it cannot be asked."""
    try:
        return int(tbl.to_lance().stats.index_stats("vector_idx").get("num_indices") or 0)
    except Exception:
        return 0


def fold_index(db, table: str = "nodes") -> None:
    """Fold the rows this pass wrote into the vector index, so what the reader minted is findable by
    the next pass's search at index speed. Instant for a small delta (measured: 70,153 rows indexed in
    28 s from cold; 50 new rows folded into a 3,000-row index in 0.1 s, proven against the test store).

    It is NOT `lancedb`'s `table.optimize()`: that combines compaction, pruning, and index updates,
    and pruning cannot be disabled — no prune may run beside a sweep (see `maintain.py`). `pylance`'s
    `optimize_indices` does index folding only, which is why `pylance` is required alongside `lancedb`.

    **And it merges the delta back in** (`MERGE_INDICES`), which the first version of this did not:
    a fold that leaves its delta standing makes the index one segment longer every pass, and a search
    pays for all of them.

    A failure here is reported and swallowed: LanceDB serves rows that are not in the index (measured:
    a row added after the build came back as the top hit), so the index is a speed device and never a
    correctness dependency. A pass that folded nothing in is still a correct pass."""
    try:
        tbl = db.open_table(table)
        names = [getattr(i, "name", None) for i in tbl.list_indices()]
        names = [n for n in names if n]
        if not names:
            say(f"{table} has no vector index; nothing to fold in")
            return
        waiting = sum(int(tbl.index_stats(n).num_unindexed_rows or 0) for n in names)
        was = index_segments(tbl)
        if not waiting and was <= 1:
            say(f"{table}'s index already covers every row, in {was or 1} segment")
            return
        # Merge the delta AND whatever earlier folds left lying about, so a store that was let
        # fragment is repaired by the next pass rather than staying slow for ever.
        merge = max(MERGE_INDICES, was)
        with phase("fold the index", f"{waiting} unindexed rows, {was} segment{'' if was == 1 else 's'}") as p:
            tbl.to_lance().optimize.optimize_indices(num_indices_to_merge=merge)
            now = index_segments(tbl)
            p.note(f"{table}'s index now in {now or 1} segment(s)")
    except Exception as e:                              # never fail a good pass over the index
        say(f"WARNING the index on {table} was not folded in "
            f"({type(e).__name__}: {str(e)[:200]}); the pass stands — the index is a speed device")


def build_objects(session: str, run_id: str, beats: list[dict], tiles: list[dict],
                  vectors: dict[str, list[float]]) -> tuple[list[dict], list[dict]]:
    """Pure builder: beat + tile rows (+ their vectors, keyed by row id) -> object nodes and the
    `parent_of` / `next` edges. Ordered by (rank, seq)."""
    nodes: list[dict] = []
    edges: list[dict] = []
    rows: list[tuple[int, int, dict]] = [(0, b["seq"], b) for b in beats] + [(t["rank"], t["seq"], t) for t in tiles]
    rows.sort(key=lambda x: (x[0], x[1]))

    def node_for(rank: int, r: dict) -> dict:
        oid = object_id(r["id"])
        if rank == 0:
            meta = {"run": run_id, "rank": 0, "seq": r["seq"], "lo": r["seq"], "hi": r["seq"],
                    "first_seq": r.get("first_seq"), "last_seq": r.get("last_seq"), "recipe": r.get("fingerprint")}
            title = f"beat {r['seq']}"
        else:
            meta = {"run": run_id, "rank": rank, "seq": r["seq"], "lo": r["lo"], "hi": r["hi"],
                    "recipe": r.get("rollup_fp")}
            title = f"r{rank} tile {r['seq']} (beats {r['lo']}–{r['hi']})"
        ts = r.get("ts") or ""
        return {"id": oid, "category": "object", "modality": "text", "vector": vectors[r["id"]],
                "text": r["text"], "title": title, "asset_ref": "", "project": session,
                "ts_first": ts, "ts_last": ts, "meta": json.dumps(meta),
                "x": 0.0, "y": 0.0, "x3": 0.0, "y3": 0.0, "z3": 0.0}   # placed by layout.py

    by_id = {}
    for rank, _, r in rows:
        n = node_for(rank, r); nodes.append(n); by_id[r["id"]] = (rank, r, n)

    def edge(src_row: dict, rel: str, dst_row: dict, rank: int) -> dict:
        s, d = object_id(src_row["id"]), object_id(dst_row["id"])
        return {"id": f"{s}|{rel}|{d}", "src": s, "dst": d, "relation": rel, "valence": 1.0, "hot": 1.0,
                "central": _cos(vectors[src_row["id"]], vectors[dst_row["id"]]),
                "ts": dst_row.get("ts") or src_row.get("ts") or "",
                "source_session": f"{session}|{run_id}/R{rank}"}

    # next: consecutive same-rank
    prev: dict[int, dict] = {}
    for rank, _, r in rows:
        if rank in prev:
            edges.append(edge(prev[rank], "next", r, rank))
        prev[rank] = r
    # parent_of: tile -> each child that exists
    for rank, _, r in rows:
        if rank == 0:
            continue
        for cid in r.get("children") or []:
            if cid in by_id:
                edges.append(edge(r, "parent_of", by_id[cid][1], rank))
    return nodes, edges


# ============================================================================================
# Part 2 — the reading. A small zero-shot reader (GLiNER2, GPU) over every object of a run, configured
# from the graph: the rulebook's conceptual categories as labels, the run's counted vocabulary as examples,
# plain verbs for relations. It writes RAW READINGS only: one `grounds` edge per mention, born at the
# object that read it (its clock, the stance as valence); a span matching nothing mints a bare point.
# Physical-looking spans are dropped — the physical spine stays mechanical. No aggregation here.
# ============================================================================================
import re  # noqa: E402

# What a span may RESOLVE to. Named external tools/libraries are modelled as foreign `system` nodes
# rather than a separate `technology` category. `system` is included here so spans naming existing
# system nodes resolve onto them, while staying absent from CATEGORY_LABELS so prose never mints new
# `system` nodes (physical systems enter via manifests; a library merely discussed mints a `concept`
# and project-scoped `keyword`).
CONCEPTUAL = ("goal", "concept", "constraint", "rule", "finding", "feature", "system")
CATEGORY_LABELS = {                      # the rulebook's words (distillation-rules.md), examples appended per run
    "goal": "an outcome the work wants to reach",
    "concept": "an idea, framing, design decision, or architectural pattern",
    "constraint": "a requirement or limit that drives the design",
    "rule": "a standing principle or correction",
    "finding": "a concrete measurement, test result or discovery",
    "feature": "a user-nameable capability",
}
VERBS = {                                # plain verbs the reader responds to; the mapping to edges is map_relation()
    "rejected": "someone rejected, overturned or refused an approach, framing or proposal",
    "approved": "someone approved, settled, confirmed or pinned a choice",
    "replaced_by": "an older approach, value or design was replaced by a newer one",
    "proposed": "someone proposed or suggested an idea or design",
    "acted_on": "someone built, changed, ran, fixed or otherwise acted on a thing",
}
#: Who the sovereign is: "user" / "the user", and the install's own person by name (`DT_PERSON_NAME`, one name or
#: several separated by commas; unset or empty adds nothing). Only the sovereign's stance is valence.
SOVEREIGN = ("user", "the user") + tuple(
    n for n in (re.sub(r"\s+", " ", x.strip()).lower() for x in (os.environ.get("DT_PERSON_NAME") or "").split(","))
    if n)

#: The relations one reading pass writes — what an apply replaces, per object.
READING_RELATIONS = ("grounds", "mentions", "supersedes", "proposed_by", "operates_on")
#: The relations `materialize` owns and rewrites on every pass.
STRUCTURAL_RELATIONS = ("next", "parent_of")

_PHYS = re.compile(r"[/\\`<>()]|\.(py|md|rs|svelte|toml|json|db|txt|html|css|js|ts|gl|yml|yaml|jsonl)\b"
                   r"|^run_[0-9a-f]+$|^[a-z0-9]+_[a-z0-9_]+$|^\w+\.\w+\(?$|^r\d+$|^\d+[kKmM]?$")


#: **How many candidates a span retrieves from the vector index.**
#:
#: With an **IVF_SQ** index (one byte per dimension instead of coarse product quantization) merged into
#: a single segment (`MERGE_INDICES`) and searched across all partitions (`NPROBES`), the approximate
#: ranking is accurate enough that the true nearest point reliably appears within the top 25 candidates.
#: Scalar quantization can still reorder near-ties, so step 2 fetches the union of candidates and
#: computes exact cosine against the full vectors before applying the 0.72 threshold. Keeping k=25
#: instead of a much larger value keeps the fetched candidate union small and fast.
CANDIDATES = 25

#: **How many of the index's partitions a search looks in.** An IVF index sorts its rows into
#: partitions and, by default, a search opens twenty of them; the winner living in the twenty-first is
#: how an approximate index misses. 256 is every partition the index is built with, so the candidate
#: step is exhaustive over the rows the category filter leaves and there is no recall to argue about —
#: measured, the true nearest of all 4,306 spans is in what comes back. It is affordable because of
#: what it scans: one byte per dimension (SQ), over the fifth of the table the `category` bitmap index
#: picks out. Measured on the test store: 20 probes 1.9 ms a span, 256 probes 1.5 ms — the probes are
#: not what the search costs.
NPROBES = 256

#: How many candidate ids are asked for in one `id IN (…)` round trip, and how many such trips are in
#: flight. Bigger than the 250/8 of `_in_chunks`: this read carries 2,048-wide vectors, so what it
#: costs is the number of scans, not the size of each filter.
UNION_CHUNK = 1000
UNION_WORKERS = 16


def nearest_points(db, vectors: list, categories=(), k: int = CANDIDATES,
                   drop_minted_by: str | None = None, workers: int = SEARCHES) -> list[list[tuple]]:
    """**The match, through the store.** For each span vector, its `k` nearest `nodes` rows inside
    `categories`, each carrying the EXACT cosine — the shape the service already matches with
    (`store::reads::nearest_points`: `nearest_to(vector)`, `only_if(filter)`, `limit(k)`).

    Two steps, and the second is what makes the check exact:

      1. the store names the candidates. One search per span, sixteen in flight, asking only for ids —
         the index is allowed to be approximate here, because nothing is decided yet. The category
         filter is a PREfilter (lancedb's default), so the k that come back are k rows of those
         categories and not the k nearest overall thinned afterwards.
      2. the reader scores them. The union of everyone's candidates is fetched once, by id, and the
         cosine is the real dot product against the real vectors — so the number the 0.72 threshold
         is applied to is exact, whatever the index thought.

    **One search per span is kept.** lancedb 0.37 has no batched query: `Table.search` takes one
    vector, and loading every conceptual vector into memory to multiply locally scales with the whole
    store rather than the session. Keeping per-span queries fast relies on three things:

      * `CANDIDATES = 25`, keeping the candidate union compact;
      * a single-segment IVF_SQ index (`fold_index`, `MERGE_INDICES`);
      * a bitmap index on `nodes.category` so the category prefilter avoids full-column scans.

    Returns one list per input vector, best first: `[(id, category, cos), …]`."""
    if not vectors:
        return []
    import numpy as np
    cats = "(" + ", ".join(_q(c) for c in categories) + ")"
    tbl = db.open_table("nodes")

    def names(v) -> list[str]:
        q = (tbl.search(list(v)).distance_type("cosine")
             .where(f"category IN {cats}").limit(k).select(["id"]))
        try:
            q = q.nprobes(NPROBES)                  # every partition; see NPROBES
        except Exception:                           # a store with no vector index does not take it
            pass
        return [r["id"] for r in q.to_arrow().to_pylist()]

    t0 = time.time()
    if workers <= 1 or len(vectors) == 1:
        per_span = [names(v) for v in vectors]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(workers, len(vectors))) as ex:
            per_span = list(ex.map(names, vectors))
    t_search = time.time() - t0

    union = sorted({i for cand in per_span for i in cand})
    t0 = time.time()
    rows = _in_chunks(db, "nodes", "id", union, ["id", "category", "meta", "vector"],
                      chunk=UNION_CHUNK, workers=UNION_WORKERS)
    rows = [r for r in rows if not (drop_minted_by and _meta(r).get(MINTED_KEY) == drop_minted_by)]
    t_fetch = time.time() - t0

    # The exact scoring, in one matrix multiply rather than one per span: the union's vectors are
    # normalized once, every span is scored against every one of them (BLAS, seconds for thousands),
    # and each span then keeps only the candidates the store gave IT. Scoring against the union and
    # then restricting is the same answer as scoring the candidates one span at a time — it is the
    # same dot products — and it is what turns a Python loop over millions of gathers into one call.
    t0 = time.time()
    at = {r["id"]: i for i, r in enumerate(rows)}
    M = np.array([r["vector"] for r in rows], dtype=np.float32) if rows else np.zeros((0, 1), np.float32)
    M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    Q = np.asarray(vectors, dtype=np.float32).reshape(len(vectors), -1)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
    out: list[list[tuple]] = []
    for lo in range(0, len(vectors), 512):                       # bounded memory, whatever the pass brings
        block = (Q[lo:lo + 512] @ M.T) if len(rows) else None
        for j, cand in enumerate(per_span[lo:lo + 512]):
            idx = [at[i] for i in cand if i in at]
            if not idx:
                out.append([])
                continue
            cos = block[j, idx]
            order = np.argsort(-cos)
            out.append([(rows[idx[o]]["id"], rows[idx[o]]["category"], float(cos[o])) for o in order])
    say(f"match — {len(vectors)} searches {t_search:.1f}s, {len(union)} candidate points fetched "
        f"{t_fetch:.1f}s, exact scoring {time.time() - t0:.1f}s")
    return out


def object_names(db, drop_minted_by: str | None = None) -> tuple[dict, dict, set]:
    """The exact-name index a PHYSICAL span resolves through: the non-narration `object` nodes by
    title, and by the tail of their id.

    This half has no vector shortcut and must not have one — the rulebook's rule zero is that a thing
    that exists is FOUND, by name, never decided by meaning, so `reader.py` may not be allowed to
    match `dofm.py` to `dofm_run.py` because they are close. What keeps it honest is that it takes
    three columns and no vector: measured 0.08 s over 70,153 rows, against 4.4 s for the same rows
    with their vectors, and it is the only read left in a pass that is proportional to the store.

    The rows are used in the order the store returns them (a table scan, as before), so where two
    objects share a title or a tail the same one wins as when this was built from `read_rows`."""
    rows = (db.open_table("nodes").search().where("category = 'object'")
            .select(["id", "title", "meta"]).limit(2_000_000).to_arrow().to_pylist())
    by_title: dict[str, str] = {}
    by_tail: dict[str, str] = {}
    ids: set[str] = set()
    for r in rows:
        if is_narration_object(r["id"]) or (drop_minted_by and _meta(r).get(MINTED_KEY) == drop_minted_by):
            continue
        ids.add(r["id"])
        by_title[normalize_span(r.get("title") or "")] = r["id"]
        by_tail[r["id"].split(":", 1)[1].rsplit("/", 1)[-1].lower()] = r["id"]
    return by_title, by_tail, ids


def physical_like(span: str) -> bool:
    """A span whose CATEGORY is certain from its form — a file, table, code identifier, rank or size.
    The rulebook's point is that the model never gets to call `dofm.py` a technology; it is not that the
    conversation may not point at files. So these are not dropped: they become `object`s the beat
    points at (see read_run). All-caps words (DOFM, GPU, LLM) and model names (qwen3.8-27b) are NOT
    physical — they keep the reader's category."""
    s = span.strip()
    return bool(_PHYS.search(s)) or not re.search(r"[a-zA-Z]", s)


def normalize_span(span: str) -> str:
    return re.sub(r"\s+", " ", span.strip()).lower()


def point_id(category: str, span: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", normalize_span(span)).strip("-")
    return f"{category}:{slug}"


def map_relation(name: str, head: str, tail: str, conf: float):
    """The four-line mapping. Stance verbs sign the thing (no link); the others are links with direction."""
    h = normalize_span(head)
    if name in ("rejected", "approved"):
        if h not in SOVEREIGN:
            return None
        return ("stance", tail, -conf if name == "rejected" else conf)
    if name == "replaced_by":
        return ("supersedes", tail, head)              # newer -> older
    if name == "proposed":
        return ("proposed_by", tail, head)             # idea -> author
    if name == "acted_on":
        return ("operates_on", head, tail)             # operator -> operated-on
    return None


def reading_edges(obj: dict, run_id: str, stance_by_point: dict[str, float],
                  vectors: dict[str, list[float]]) -> list[dict]:
    """One `grounds` edge per (object, point): born at the object, its clock, the stance as valence."""
    out = []
    for pid, val in stance_by_point.items():
        out.append({"id": f"{obj['id']}|grounds|{pid}", "src": obj["id"], "dst": pid, "relation": "grounds",
                    "valence": float(val), "hot": 1.0, "central": _cos(vectors[obj["id"]], vectors[pid]),
                    "ts": obj.get("ts_first") or "", "source_session": f"{obj.get('project', '')}|{run_id}"})
    return out


# ---- the run a session is read under ---------------------------------------------------------
def newest_run(db, session: str) -> str | None:
    """The session's newest run — the run a narrate job extends, so the run the reader must read —
    whatever narrated its first beats (`narration.newest_run`, the service's `Store::newest_run`)."""
    row = narration.newest_run(db, session)
    return row["run_id"] if row else None


def run_row(db, run_id: str) -> dict:
    """The run's own `digest_run` row — one row, by key."""
    runs = db.open_table("digest_run").search().where(f"run_id = {_q(run_id)}").limit(1).to_arrow().to_pylist()
    if not runs:
        raise SystemExit(f"no run {run_id}")
    return runs[0]


def run_session(db, run_id: str) -> str:
    return run_row(db, run_id)["session"]


def one_per_id(rows: list[dict], what: str) -> list[dict]:
    """**One row per id, the last one, in the order they came.**

    A table's `id` is meant to be its key and the reader treats it as one — an object node is its
    beat, a receipt is written per object. Because the storage layer does not enforce uniqueness,
    duplicate rows for the same id can otherwise cause a merge-insert to fail with
    `Ambiguous merge inserts are prohibited`.

    Last wins, which is not a new rule: `pending`'s `want` and `present_objects` are dicts built in
    the same order, so the row the rest of a pass compares against is already the last one. This makes
    what is READ agree with what is compared. The duplication itself is upstream of the reader — a
    narrate that flushed the same beat twice — and this only stops it from poisoning a pass."""
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        say(f"WARNING {len(rows) - len(by_id)} of {len(rows)} {what} rows are duplicate ids; "
            f"reading the last row of each — the duplication is upstream, in the table itself")
    return list(by_id.values())


def narration_rows(db, run_id: str) -> tuple[str, list[dict], list[dict]]:
    session = run_row(db, run_id)["session"]
    # One narration beat per position, whatever made it: the rows as stored, with a `status` key.
    beats = narration.beats_over(db, session, 0, 2**31 - 1)
    beats = one_per_id(beats, "beat")
    tiles = (db.open_table("narrative_summary").search()
             .where(f"run_id = {_q(run_id)}").limit(2_000_000).to_arrow().to_pylist())
    tiles.sort(key=lambda r: (r["rank"], r["seq"]))
    tiles = one_per_id(tiles, "tile")
    return session, beats, tiles


def vectors_for(db, beats: list[dict], tiles: list[dict]) -> dict[str, list[float]]:
    """Tile vectors from node_embedding; beat vectors embedded on first need and cached there too."""
    fp = rollup.ensure_embed_recipe(db)
    ne = db.open_table("node_embedding")
    wanted = [r["id"] for r in beats + tiles]
    have: dict[str, list[float]] = {}
    for i in range(0, len(wanted), 500):                       # only this run's ids, not every vector in the table
        chunk = wanted[i:i + 500]
        rows = (ne.search().where(f"embed_fp = '{fp}' AND node_id IN {store.sql_in(chunk)}")
                .select(["node_id", "vector"]).limit(len(chunk)).to_arrow().to_pylist())
        have.update({r["node_id"]: r["vector"] for r in rows})
    vec = {r["id"]: have[r["id"]] for r in beats + tiles if r["id"] in have}
    missing = [r for r in beats + tiles if r["id"] not in vec]
    if missing:
        say(f"embedding {len(missing)} beats/tiles that have no vector yet")
        vs = embed.embed([r["text"] for r in missing])
        now = datetime.now(timezone.utc).isoformat()
        store.append_rows(db, "node_embedding", [{"id": f"emb:{r['id']}/{fp}", "node_id": r["id"], "embed_fp": fp,
                                                  "vector": v, "ts": now} for r, v in zip(missing, vs)])
        _wrote("node_embedding", len(missing))
        vec.update({r["id"]: v for r, v in zip(missing, vs)})
    return vec


# ---- what the store already says about this session's objects --------------------------------
def present_objects(db, session: str) -> dict[str, dict]:
    """The session's narration object nodes as they stand: id -> {"id", "text", "meta"}.

    ONE small select — three columns, this session's objects, no vectors — rather than the node
    table. This is what tells a pass what is new, what was rebuilt and what has already been read."""
    rows = (db.open_table("nodes").search()
            .where(f"project = {_q(session)} AND category = 'object'")
            .select(["id", "text", "meta"]).limit(2_000_000).to_arrow().to_pylist())
    return {r["id"]: r for r in rows if is_narration_object(r["id"])}


def rows_that_exist(db, table: str, ids: list[str]) -> set[str]:
    """Which of these row ids the table still holds — chunked, one column."""
    out: set[str] = set()
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        rows = (db.open_table(table).search().where(f"id IN {store.sql_in(chunk)}")
                .select(["id"]).limit(len(chunk)).to_arrow().to_pylist())
        out.update(r["id"] for r in rows)
    return out


def vanished_objects(db, present: dict[str, dict], keep: set[str]) -> list[str]:
    """The session's object nodes, other than the ones this pass is writing, whose underlying row is
    GONE — a beat no longer in `session_cache`, a tile no longer in `narrative_summary` (purged as
    stale and not rebuilt, or cleaned off its run). Their node and every edge touching them has to go,
    or the session keeps the readings of text that is no longer there.

    An object whose row still EXISTS is left alone even when it is not part of this run: several runs
    over one session coexist by design (database-structure.md §5b), and a tile of an older chain is
    still a real tile."""
    orphans = [i for i in present if i not in keep]
    tiles = [i for i in orphans if i.startswith(TILE_PREFIX)]
    beats = [i for i in orphans if i.startswith(NARR_PREFIX)]
    alive = set()
    if tiles:
        alive |= {object_id(r) for r in rows_that_exist(db, "narrative_summary", [row_id(i) for i in tiles])}
    if beats:
        alive |= {object_id(r) for r in rows_that_exist(db, "session_cache", [row_id(i) for i in beats])}
    return [i for i in orphans if i not in alive]


def drop_objects(db, ids: list[str]) -> None:
    """Delete these object nodes and every edge touching them, in either direction."""
    if not ids:
        return
    store.delete_ids(db, "edges", "src", ids)
    store.delete_ids(db, "edges", "dst", ids)
    store.delete_ids(db, "nodes", "id", ids)
    _wrote("edges (delete)", len(ids))
    _wrote("nodes (delete)", len(ids))


def pending(db, run_id: str) -> dict:
    """**The cheap question, asked before anything expensive.** What a pass over this run would have
    to do, decided from ids, text and read receipts alone — the beat and tile rows of the run, the
    session's object nodes in three columns, and one existence check per orphan. No vector is fetched,
    no model is loaded, and nothing is written.

    A sweep over thousands of sessions pays this and nothing else for the clean ones. Measured on the
    test store, on a session with nothing new: 0.05 s, against 4.80 s before — the node table had to
    be in memory before a pass could discover there was nothing to do with it.

      * `fresh` — a beat or tile with no object node yet.
      * `changed` — an object whose text no longer matches its row; its readings are void.
      * `gone` — an object whose underlying row has vanished (`vanished_objects`).
      * `no_receipt` — an object of this run that does not carry this run's read receipt. Every pass
        writes a receipt for every object it read, so this is the whole answer for anything the
        current reader touched; the edge signal (`edges_read`) is what covers objects read before
        receipts existed, and it costs a query, so it is only asked for when this list is not empty.
    """
    session, beats, tiles = narration_rows(db, run_id)
    present = present_objects(db, session)
    want = {object_id(r["id"]): r["text"] for r in beats + tiles}
    return {
        "session": session, "beats": beats, "tiles": tiles, "present": present, "want": want,
        "fresh": [i for i in want if i not in present],
        "changed": [i for i in want if i in present and present[i]["text"] != want[i]],
        "gone": vanished_objects(db, present, set(want)),
        "no_receipt": [i for i in want if i in present and _meta(present[i]).get(READ_KEY) != run_id],
    }


def unread_objects(db, run_id: str, pend: dict) -> list[str]:
    """The objects of this run that nothing in the store accounts for as read — `pending`'s cheap
    answer, then the edge signal for whatever it could not settle. Empty means a pass has no work."""
    must = set(pend["fresh"]) | set(pend["changed"])     # new text, or text that changed under its id
    maybe = set(pend["no_receipt"]) - must               # no receipt: the edges may still account for it
    if maybe:                                            # only now is the edge query worth a round trip
        maybe -= edges_read(db, pend["session"], run_id)
    return sorted(must | maybe)


def materialize(db, run_id: str, force: bool = False, pend: dict | None = None) -> tuple[int, int]:
    """Write a run's beats + tiles into `nodes`/`edges` as objects. `pend` is `pending`'s answer when
    the caller has already asked it, so the pass asks the store once and not twice.

    Four things it is careful about, all of them so a pass can be cheap and repeatable:

      * **Nothing new, nothing written.** When every beat and tile of the run is already an object with
        the same text, and nothing has vanished, the step commits nothing at all — no node upsert, no
        edge rewrite, no new version of either table. `force` (the `objects` command, and `--all`)
        rewrites regardless, which is how a hand-damaged structural edge is repaired.
      * **A read receipt survives an unchanged object.** The node row is rebuilt from the beat/tile row
        every pass, so the `meta.read` marker the reader wrote would be erased and every object read
        again. It is carried forward wherever the object's text is byte-identical.
      * **It only deletes the edges it owns.** It used to delete EVERY edge touching the objects it
        writes, which threw away the readings of the whole run on every flush. It now clears only
        `next`/`parent_of` (the edges it rewrites), plus every edge of an object whose text CHANGED —
        a stale reading of text that is no longer there, and the signal that the object must be read
        again.
      * **An object whose row is gone takes its edges with it** (`vanished_objects`).
    """
    # What this pass would change, decided from ids and text alone — before a vector is fetched.
    p = pend if pend is not None else pending(db, run_id)
    session, beats, tiles, present, want = p["session"], p["beats"], p["tiles"], p["present"], p["want"]
    fresh, changed, gone = p["fresh"], p["changed"], p["gone"]
    if not (fresh or changed or gone or force):
        say(f"objects: run {run_id} -> {len(want)} objects already materialized "
            f"({len(beats)} beats + {len(tiles)} tiles); nothing new, nothing written")
        return 0, 0

    vec = vectors_for(db, beats, tiles)
    new_nodes, new_edges = build_objects(session, run_id, beats, tiles, vec)
    new_by_id = {n["id"]: n for n in new_nodes}
    kept_read = 0
    for oid, n in new_by_id.items():
        was = present.get(oid)
        if was is None or oid in changed:
            continue
        receipt = _meta(was).get(READ_KEY)                  # carry the read receipt over the rebuild
        if receipt:
            m = json.loads(n["meta"]); m[READ_KEY] = receipt; n["meta"] = json.dumps(m)
            kept_read += 1

    for n in new_nodes:                       # validate BEFORE any write
        Node(**n)
    for e in new_edges:
        Edge(**e)
    new_ids = list(new_by_id)

    drop_objects(db, gone)

    # Atomic, in place (store.upsert_rows): no overwrite, the table never passes through empty.
    store.delete_rows(db, "nodes", "category = 'turn'")                       # retired turn nodes (once)
    store.delete_rows(db, "edges", "relation = 'next' AND src LIKE 'turn:%'")
    rel_in = "(" + ", ".join(_q(r) for r in STRUCTURAL_RELATIONS) + ")"
    for i in range(0, len(new_ids), 500):                                     # the edges THIS step owns
        chunk = store.sql_in(new_ids[i:i + 500])
        store.delete_rows(db, "edges", f"relation IN {rel_in} AND src IN {chunk}")
        store.delete_rows(db, "edges", f"relation IN {rel_in} AND dst IN {chunk}")
    if changed:                                                               # a rebuilt object: readings void
        store.delete_ids(db, "edges", "src", changed)
        store.delete_ids(db, "edges", "dst", changed)
        _wrote("edges (delete)", len(changed))
    store.upsert_rows(db, "nodes", Node, new_nodes)
    store.upsert_rows(db, "edges", Edge, new_edges)
    _wrote("nodes", len(new_nodes))
    _wrote("edges", len(new_edges))
    n_nodes = db.open_table("nodes").count_rows()
    say(f"objects: run {run_id} -> {len(new_nodes)} objects ({len(beats)} beats + {len(tiles)} tiles), "
        f"{len(new_edges)} edges (next + parent_of); {len(fresh)} new, {len(changed)} rebuilt, "
        f"{len(gone)} vanished dropped, {kept_read} read receipts kept; store now {n_nodes} nodes / "
        f"{db.open_table('edges').count_rows()} edges")
    return len(new_nodes), len(new_edges)


# ============================================================================================
# The reader on a table bucket. On a store opened by its path (`store.PathDB`)
# every read below is live — home at the last flush with the Hot Buffer's ready instances over it — and
# every write is an instance: the reader writes its points, its readings and its read receipts into the
# buffer with ONE `hb.write_instances`, and the flush alone takes them home. It no longer mints block
# nodes or embeds beats: narrate writes each block whole, with its node, its vector and its links.
# A missed block has nothing to read and is passed over. A span is embedded through the `[embedder]` task
# type (counted and capped like every call), never through a named model.
#
# A plain store is read and written as before: that is the way back.
# ============================================================================================
#: The embedding task type a span, an author and a block are embedded with: the node's own column.
EMBEDDING = "embedder"
#: Who writes the reader's instances: no task type makes a reading, so the tool's own name.
PROVENANCE = hb.Provenance("reader", None, "reader.py")
#: The relations one link between two points carries; the edge rides on one end's instance.
LINK_RELATIONS = ("supersedes", "proposed_by", "operates_on")


def is_live(db) -> bool:
    """Whether this store is a table bucket, read live and written through the Hot Buffer."""
    return isinstance(db, store.PathDB)


def live_run_objects(db, run_id: str, session: str) -> list[dict]:
    """The run's objects, live: the session's beats and this run's tiles that pass, each as the dict the
    reading takes (`id` the block's node, `text`, `project`, `ts_first`, `_meta` with the position and the
    read receipt, `_live` the node as the live reads give it). No vectors: `live_vectors` fetches them for
    the objects a pass reads. Ordered (rank, seq)."""
    blocks = [b for b in hb.live_blocks(session=session, run_id=run_id) if b.status == hb.PASSING]
    nodes = {n.node.id: n for n in hb.live_nodes([b.node_id for b in blocks])} if blocks else {}
    out = []
    for b in blocks:
        n = nodes.get(b.node_id)
        if n is None or n.status != hb.PASSING:
            continue                                   # a block with no node yet: not an object to read
        k = b.block
        if isinstance(k, hb.BeatRecord):
            meta = {"run": run_id, "rank": 0, "seq": k.seq, "lo": k.seq, "hi": k.seq}
        else:
            meta = {"run": run_id, "rank": k.rank, "seq": k.seq, "lo": k.lo, "hi": k.hi}
        if n.node.read_by:
            meta[READ_KEY] = n.node.read_by
        out.append({"id": b.node_id, "text": k.text, "project": session, "ts_first": n.node.ts_first,
                    "_meta": meta, "_live": n})
    out.sort(key=lambda o: (o["_meta"]["rank"], o["_meta"]["seq"]))
    return out


def live_already_read(session: str, run_id: str, objs: list[dict]) -> set[str]:
    """The objects of this run the store already shows as read, live: the read receipt on the node
    (`read_by` = the run). Only the receipt: on a table bucket a block narrate rewrites is a new instance of
    its node with no receipt, so a changed object is read again (today's `changed`); the edge signal would
    count it read. The move gives a receipt to every object this run's reading edges leave, so the objects
    read before receipts existed are not read again."""
    return {o["id"] for o in objs if o["_meta"].get(READ_KEY) == run_id}


def live_vectors(ids) -> dict[str, list[float]]:
    """The `[embedder]` vector of each of these nodes, live; a node with none is absent."""
    ids = list(dict.fromkeys(ids))
    if not ids:
        return {}
    return {v.node_id: v.vectors[EMBEDDING].vector for v in hb.live_vectors(ids) if EMBEDDING in v.vectors}


def live_nodes_present(ids, drop_minted_by: str | None = None) -> set[str]:
    """Which of these node ids the store holds now; with `drop_minted_by`, a node that run minted counts
    as absent (its `run_id` column)."""
    ids = list(dict.fromkeys(ids))
    if not ids:
        return set()
    return {n.node.id for n in hb.live_nodes(ids)
            if not (drop_minted_by and n.node.run_id == drop_minted_by and n.node.block_id is None)}


def live_object_names(drop_minted_by: str | None = None) -> tuple[dict, dict, set]:
    """`object_names`, live: the objects that are not blocks, by title and by the tail of their id."""
    keep = lambda n: n.category == "object" and n.block_id is None          # noqa: E731
    got = hb.live_nodes_where("category = 'object' AND block_id IS NULL", keep)
    by_title: dict[str, str] = {}
    by_tail: dict[str, str] = {}
    ids: set[str] = set()
    for n in got:
        if drop_minted_by and n.node.run_id == drop_minted_by:
            continue
        ids.add(n.node.id)
        by_title[normalize_span(n.node.title or "")] = n.node.id
        by_tail[n.node.id.split(":", 1)[1].rsplit("/", 1)[-1].lower()] = n.node.id
    return by_title, by_tail, ids


def embedder():
    """The `[embedder]` task type as it is bound now: asked at each use, so a change of the store's setting
    `models.embedder` applies from the next call in a program that keeps running."""
    return narrate.llm(EMBEDDING)


def live_embed_many(texts: list[str], workers: int = EMBED_WORKERS) -> list[list[float]]:
    """Every text through the `[embedder]` task type, sixteen to a request and several requests in flight;
    each request counted under DT_MODEL_CALL_CAP. Same order out."""
    texts = list(texts)
    if not texts:
        return []
    e = embedder()
    parts = [texts[i:i + embed.BATCH] for i in range(0, len(texts), embed.BATCH)]
    if len(parts) == 1 or workers <= 1:
        return [v for p in parts for v in e.embed(p)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(workers, len(parts))) as ex:
        return [v for got in ex.map(e.embed, parts) for v in got]


def live_nearest_points(vectors: list, categories=(), k: int = CANDIDATES, drop_minted_by: str | None = None,
                        workers: int = SEARCHES) -> list[list[tuple]]:
    """`nearest_points`, live: the map names each span's `k` candidates in `categories` through
    `hb.live_nearest` (the buffer's points found as soon as they are written), and the reader scores the
    union with the exact cosine of the real vectors, as before. `[(id, category, cos), …]` per span."""
    if not vectors:
        return []
    import numpy as np
    f = hb.MapFilter(categories=list(categories))

    def names(v) -> list[str]:
        return [h.hit.node_id for h in hb.live_nearest(EMBEDDING, [float(x) for x in v], f, k)]

    t0 = time.time()
    if workers <= 1 or len(vectors) == 1:
        per_span = [names(v) for v in vectors]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(workers, len(vectors))) as ex:
            per_span = list(ex.map(names, vectors))
    t_search = time.time() - t0
    union = sorted({i for cand in per_span for i in cand})
    t0 = time.time()
    nodes = {n.node.id: n.node for n in hb.live_nodes(union)} if union else {}
    vecs = live_vectors(union)
    rows = [{"id": i, "category": nodes[i].category, "vector": vecs[i]} for i in union
            if i in nodes and i in vecs and not (drop_minted_by and nodes[i].run_id == drop_minted_by)]
    t_fetch = time.time() - t0
    t0 = time.time()
    at = {r["id"]: i for i, r in enumerate(rows)}
    M = np.array([r["vector"] for r in rows], dtype=np.float32) if rows else np.zeros((0, 1), np.float32)
    M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    Q = np.asarray(vectors, dtype=np.float32).reshape(len(vectors), -1)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
    out: list[list[tuple]] = []
    for lo in range(0, len(vectors), 512):
        block = (Q[lo:lo + 512] @ M.T) if len(rows) else None
        for j, cand in enumerate(per_span[lo:lo + 512]):
            idx = [at[i] for i in cand if i in at]
            if not idx:
                out.append([])
                continue
            cos = block[j, idx]
            order = np.argsort(-cos)
            out.append([(rows[idx[o]]["id"], rows[idx[o]]["category"], float(cos[o])) for o in order])
    say(f"match — {len(vectors)} live searches {t_search:.1f}s, {len(union)} candidate points fetched "
        f"{t_fetch:.1f}s, exact scoring {time.time() - t0:.1f}s")
    return out


def _edge_record(e: dict) -> hb.EdgeRecord:
    return hb.EdgeRecord(id=e["id"], src=e["src"], dst=e["dst"], relation=e["relation"], valence=float(e["valence"]),
                         hot=float(e["hot"]), central=float(e["central"]), ts=e["ts"] or "",
                         source_session=e["source_session"])


def live_apply(db, run_id: str, session: str, objs: list[dict], new_nodes: dict[str, dict],
               edges: dict[str, dict], incremental: bool) -> hb.Written:
    """A pass's writes, as instances, in ONE `hb.write_instances`:

      * each point it mints (and each author), whole: its node (`run_id` the run that minted it), its
        `[embedder]` vector, ready;
      * each object it read, again, whole: its node with the read receipt (`read_by` the run), its vector,
        its block, and its edges — the ones it had, less this run's earlier readings of it, and this pass's
        readings from it (`grounds`, `mentions`);
      * a link between two points (`supersedes`, `proposed_by`, `operates_on`) rides on one end's instance:
        a point this pass mints, else the end that is not an author, whose instance is written again whole,
        with every edge it had.

    A whole-run pass (`incremental` false) also removes the points this run minted before and does not
    mint again (`hb.delete_nodes`). Nothing here writes a home table."""
    emb = embedder()
    setup = emb.record(db)                              # the embedder's setup record, as narrate writes it
    tag = f"{session}|{run_id}"
    instances: list[hb.Instance] = []
    carried: dict[str, list[dict]] = {}                  # node id -> the new edges its instance carries
    links = [e for e in edges.values() if e["relation"] in LINK_RELATIONS]
    readings = [e for e in edges.values() if e["relation"] not in LINK_RELATIONS]
    read_ids = {o["id"] for o in objs}
    for e in readings:
        carried.setdefault(e["src"], []).append(e)
    # which end of each link carries it; existing ends are looked up once
    ends = sorted({x for e in links for x in (e["src"], e["dst"])} - set(new_nodes) - read_ids)
    live_ends = {n.node.id: n for n in hb.live_nodes(ends)} if ends else {}
    end_vecs = {v.node_id: v for v in hb.live_vectors(ends)} if ends else {}

    def usable(x: str) -> bool:
        if x in new_nodes or x in read_ids:
            return True
        n = live_ends.get(x)
        return n is not None and n.status == hb.PASSING and n.node.default_embedding in (end_vecs.get(x).vectors if end_vecs.get(x) else {})

    dropped = 0
    for e in links:
        order = [x for x in (e["src"], e["dst"]) if x in new_nodes] + \
                [x for x in (e["src"], e["dst"]) if not x.startswith("author:")] + [e["src"], e["dst"]]
        where = next((x for x in order if usable(x)), None)
        if where is None:
            dropped += 1
            continue
        carried.setdefault(where, []).append(e)
    if dropped:
        say(f"WARNING {dropped} links had no end whose instance could carry them; not written")

    for pid, n in new_nodes.items():
        meta = json.loads(n.get("meta") or "{}")
        meta.pop(MINTED_KEY, None)                     # the run that minted it is the `run_id` column now
        node = hb.NodeRecord(id=pid, category=n["category"], modality="text", text=n["text"], title=n["title"],
                             asset_ref="", project=n["project"], ts_first=n["ts_first"], ts_last=n["ts_last"],
                             meta=json.dumps(meta), run_id=run_id, read_by=None, block_id=None,
                             default_embedding=EMBEDDING)
        instances.append(hb.Instance(node=node, object_kind=None,
                                     vectors={EMBEDDING: hb.Embedding([float(x) for x in n["vector"]], setup, hb.CURRENT)},
                                     block=None, edges=[_edge_record(e) for e in carried.get(pid, [])],
                                     status=hb.PASSING, reason=None, ready=True, provenance=PROVENANCE))
    rewrite = [o["_live"] for o in objs] + [live_ends[x] for x in sorted(carried) if x in live_ends and x not in read_ids]
    ids = [n.node.id for n in rewrite]
    vecs = {v.node_id: v.vectors for v in hb.live_vectors(ids)} if ids else {}
    had: dict[str, list[hb.EdgeRecord]] = {}
    idset = set(ids)
    for e in (hb.live_edges(ids) if ids else []):
        for x in (e.src, e.dst):
            if x in idset:
                had.setdefault(x, []).append(e)
    for n in rewrite:
        nid = n.node.id
        node = hb.NodeRecord(**{**vars(n.node), "read_by": run_id}) if nid in read_ids else n.node
        new = {e["id"]: _edge_record(e) for e in carried.get(nid, [])}
        keep = [e for e in had.get(nid, []) if e.id not in new
                and not (nid in read_ids and e.src == nid and e.source_session == tag and e.relation in READING_RELATIONS)]
        instances.append(hb.Instance(node=node, object_kind=n.object_kind, vectors=vecs.get(nid, {}), block=n.block,
                                     edges=keep + list(new.values()), status=n.status, reason=None, ready=True,
                                     provenance=PROVENANCE))
    # stale readings: this run's prior readings of the objects being updated (or all readings of this run
    # in a whole-run pass) that are not rewritten here — removed through the buffer so none remain home
    rel_in = "(" + ", ".join(_q(r) for r in READING_RELATIONS) + ")"
    pred = f"source_session = {_q(tag)} AND relation IN {rel_in}"
    stale_keep = lambda e: e.source_session == tag and e.relation in READING_RELATIONS   # noqa: E731
    stale = [e.id for e in hb.live_edges_where(pred, stale_keep)
             if e.id not in edges and (not incremental or e.src in read_ids)]
    if stale:
        hb.remove_edges(stale, PROVENANCE)
        _wrote("edge_removals", len(stale))
    removed = []
    if not incremental:
        keep_min = lambda x: x.run_id == run_id and x.block_id is None           # noqa: E731
        removed = [n.node.id for n in hb.live_nodes_where(f"run_id = {_q(run_id)} AND block_id IS NULL", keep_min)
                   if n.node.id not in new_nodes]
        if removed:
            hb.delete_nodes(removed, PROVENANCE)
            _wrote("hot_buffer (removals)", len(removed))
    w = hb.write_instances(instances)
    _wrote("hot_buffer", len(instances))
    say(f"apply — {len(new_nodes)} points minted, {len(read_ids)} objects receipted, "
        f"{len(instances) - len(new_nodes) - len(read_ids)} points carrying a link, {len(edges) - dropped} edges, "
        f"{len(removed)} removals, {len(stale)} stale readings removed: {len(instances)} instances in one write to the "
        f"Hot Buffer (version {w.version})")
    return w


# ---- the driver: read a run ------------------------------------------------------------------
RESOLVE_THRESHOLD = 0.72          # cosine at/above which a span IS an existing point (measured: true matches ≥0.75,
                                  # wrong neighbours ≤0.67, unrelated ≤0.47 — calibrate on corrections later)
VOCAB_TERMS = 30
LONG_WORDS = 350                  # the reader's window is ~500 tokens; longer objects are read in chunks


#: Where the corpus half of the vocabulary is cached, and when it is rebuilt.
VOCAB_CACHE = STATE / "vocab_corpus.json"
VOCAB_MAX_AGE_S = 24 * 3600         # a day old is stale
VOCAB_MAX_DRIFT = 0.10              # or a tenth more tiles than it was built on
VOCAB_MIN_DF = 2                    # terms seen in one run only are not stored: see `corpus_df`


def _vocab_analyzer():
    """The one tokenizer both halves use. Taken from sklearn's own vectorizer rather than written out,
    so the terms are exactly the terms the whole-corpus fit produced: lowercasing, the English stop
    list applied BEFORE the bigrams are formed, and this project's token pattern (it keeps `gpt-4o`,
    `ltx-2.3`, `cost-basis` in one piece)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english", sublinear_tf=True,
                           token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_./-]{2,}\b").build_analyzer()


def corpus_df(db, force: bool = False) -> dict:
    """**The corpus half of the vocabulary, cached.** How many runs there are, which ones, and in how
    many of them each term appears — everything the scoring needs about every run OTHER than the one
    being read.

    It used to be re-derived on every pass: `narrative_summary` read whole, grouped by run, and a
    TF-IDF matrix fitted over all 681 documents. 2.7–4.1 s, and growing with every run ever made, to
    produce thirty words.

    Refreshed when the file is missing, when it is older than `VOCAB_MAX_AGE_S`, or when the tile
    count has drifted more than `VOCAB_MAX_DRIFT` from what it was built on (one `count_rows`). A run
    that is not in the cached corpus is scored as one extra document, so the newest run — the case
    that matters — is right even against a cache built before it existed.

    Terms appearing in only one run are NOT stored (`VOCAB_MIN_DF`): they are the bulk of the
    vocabulary (496,075 terms, of which 89,289 appear twice or more) and their document frequency is
    recoverable — a term of the run being scored that the cache does not hold appears in that run and
    nowhere else, so its frequency is 1 either way. That is what keeps the file at 1.9 MB instead of
    ~11 MB, and it changes no score."""
    rows = db.open_table("narrative_summary").count_rows()
    if not force and VOCAB_CACHE.exists():
        try:
            have = json.loads(VOCAB_CACHE.read_text())
            age = time.time() - float(have.get("built_at", 0))
            base = max(1, int(have.get("rows", 0)))
            if age < VOCAB_MAX_AGE_S and abs(rows - base) / base <= VOCAB_MAX_DRIFT:
                return have
            say(f"vocabulary cache stale ({age / 3600:.1f}h old, {base} tiles then, {rows} now)")
        except Exception as e:
            say(f"vocabulary cache unreadable ({type(e).__name__}); rebuilding")
    t0 = time.time()
    by: dict[str, list[str]] = {}
    if is_live(db):                                   # every tile, live
        for t in hb.live_blocks(beats=False):
            by.setdefault(t.block.run_id, []).append(t.block.text)
    else:
        tbl = db.open_table("narrative_summary").search().select(["run_id", "text"]).limit(5_000_000).to_arrow()
        for rid, text in zip(tbl.column("run_id").to_pylist(), tbl.column("text").to_pylist()):   # two columns, no row dicts
            by.setdefault(rid, []).append(text)
    an = _vocab_analyzer()
    df: Counter = Counter()
    for texts in by.values():
        df.update(set(an("\n".join(texts))))              # one document per run, presence not count
    have = {"built_at": time.time(), "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": rows, "runs": sorted(by), "min_df": VOCAB_MIN_DF,
            "df": {t: c for t, c in df.items() if c >= VOCAB_MIN_DF}}
    VOCAB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_CACHE.write_text(json.dumps(have))
    say(f"vocabulary corpus rebuilt in {time.time() - t0:.1f}s — {len(by)} runs, "
        f"{len(have['df'])} terms of df>={VOCAB_MIN_DF} -> {VOCAB_CACHE}")
    return have


def run_vocabulary(db, run_id: str, k: int = VOCAB_TERMS, tile_texts: list[str] | None = None) -> list[str]:
    """The run's distinctive terms (c-TF-IDF style: each run's tiles = one document, scored against
    every other run). Deterministic, no model. These are the examples that make the category labels
    project-aware.

    The scoring is sklearn's, written out: `(1 + ln tf) * (ln((1 + N) / (1 + df)) + 1)`, which is
    `TfidfVectorizer(sublinear_tf=True)`'s row up to the L2 norm — and a norm is one positive factor
    across the row, so it cannot change the order. Ties break the way `sorted(zip(row, terms),
    reverse=True)` broke them, on the term descending, or the thirty words would differ from the
    whole-corpus fit by their tail. Verified identical to the old path on five runs.

    `tile_texts` is the run's tiles when the caller already has them (a pass does: they are its own
    objects), which makes the whole vocabulary step free of store reads bar one `count_rows`.

    One knowing difference from the old path: it scored the run against the whole corpus vocabulary,
    so a run with fewer than `k` terms of its own was padded out with zero-scoring terms from other
    runs. This scores the run's own terms and stops, so such a run gets a shorter list — which is
    what it should have had."""
    corpus = corpus_df(db)
    if tile_texts is None:
        rows = (db.open_table("narrative_summary").search().where(f"run_id = {_q(run_id)}")
                .select(["text"]).limit(2_000_000).to_arrow().to_pylist())
        tile_texts = [r["text"] for r in rows]
    runs = corpus.get("runs") or []
    if not tile_texts or len(runs) < 2:
        return []
    extra = 0 if run_id in set(runs) else 1               # a run the cache predates is one more document
    n_docs = len(runs) + extra
    df = corpus.get("df") or {}
    tf = Counter(_vocab_analyzer()("\n".join(tile_texts)))
    scored = []
    for t, c in tf.items():
        seen_in = max(1, df.get(t, 0) + extra)           # it is in THIS run, so never fewer than one
        scored.append(((1.0 + math.log(c)) * (math.log((1 + n_docs) / (1 + seen_in)) + 1.0), t))
    top = [t for _, t in sorted(scored, reverse=True) if not physical_like(t)]
    return top[:k]


def run_objects(db, run_id: str, session: str | None = None) -> list[dict]:
    """The run's beats + tiles as they stand in `nodes` (text, clock, vector), ordered (rank, seq).

    One select of this SESSION's object nodes, not the node table: the vectors of ~1,500 objects, not
    of 70,153 nodes. `session` is the run's session when the caller knows it (a pass does)."""
    session = session or run_session(db, run_id)
    rows = (db.open_table("nodes").search()
            .where(f"project = {_q(session)} AND category = 'object'")
            .limit(2_000_000).to_arrow().to_pylist())
    out = []
    for n in rows:
        if not is_narration_object(n["id"]):
            continue
        m = _meta(n)
        if m.get("run") == run_id:
            n["_meta"] = m
            out.append(n)
    out = one_per_id(out, "object node")      # a duplicated id would be read twice and receipted twice
    out.sort(key=lambda n: (n["_meta"]["rank"], n["_meta"]["seq"]))
    return out


def edges_read(db, session: str, run_id: str) -> set[str]:
    """The objects this run's reading edges are born at — one select of one column by the tag the
    apply step writes and deletes by (`source_session = "<session>|<run_id>"`)."""
    rows = (db.open_table("edges").search().where(f"source_session = {_q(f'{session}|{run_id}')}")
            .select(["src"]).limit(5_000_000).to_arrow().to_pylist())
    return {r["src"] for r in rows if is_narration_object(r["src"])}


def already_read(db, session: str, run_id: str, objs: list[dict]) -> set[str]:
    """The objects of this run the store already shows as read, by the two signals the reader itself
    writes, verified against the store before being relied on:

      * **its reading edges.** Every edge a reading writes carries
        `source_session = "<session>|<run_id>"` — exactly the tag the apply step deletes by. Measured
        over the test store's 404,785 edges: 702 distinct `source_session` values on `grounds`/`mentions`,
        every one of them either `"<session>|run_…"` or `user:docs` (the document pipeline), and NONE
        with a `/R<rank>` suffix — that suffix belongs to `next`/`parent_of`, which `materialize` writes.
        So the tag names the run exactly, and an edge's `src` names the object it was born at. The edge
        `ts` is the object's clock, not the run's, and `meta.minted_by` is on a minted POINT, not on an
        edge, so neither can do this job.
      * **its read receipt**, `meta.read == run_id` on the object node. An object the reader found
        nothing in has no edges at all (8.6% of objects, over 120 reader reports), so the edges alone
        would re-read those on every flush for ever. The receipt is what closes that gap.
    """
    out = edges_read(db, session, run_id)
    out |= {o["id"] for o in objs if o["_meta"].get(READ_KEY) == run_id}
    return out


#: Loaded reader model cache, keyed by device, retained for the life of the process.
#: The long-lived distillation service loads the model once across jobs.
_LOADED: dict = {}
#: How many times the model was loaded in this program: what the end-to-end test checks is 1.
LOADS = 0
#: The Node Miner's task type: `[node_miner]` in the roles file (the local model it loads), `models.node_miner` in
#: the store's settings (a model service it calls instead).
NODE_MINER = "node_miner"
GLINER2_API = "gliner2-api"


def node_miner_model() -> str:
    """The local model the roles file's `[node_miner]` names."""
    import tomllib
    sec = tomllib.loads(narrate.roles_file().read_text()).get(NODE_MINER) or {}
    if not sec.get("model"):
        raise SystemExit(f"reader: [{NODE_MINER}] in {narrate.roles_file()} names no model")
    return sec["model"]


def local_model_available() -> tuple[bool, str]:
    """Whether the Node Miner's local model can run here: the local-models add-on installed (torch and transformers
    importable) and the roles file's `[node_miner]` model on this machine (a folder, or in the Hugging Face cache).
    Detected each time, never assumed: `(True, what)` or `(False, why not)`."""
    import importlib.util
    import tomllib
    for m in ("torch", "transformers"):
        if importlib.util.find_spec(m) is None:
            return False, f"the local-models add-on is not installed ({m} is not importable)"
    sec = tomllib.loads(narrate.roles_file().read_text()).get(NODE_MINER) or {}
    name = (sec.get("model") or "").strip()
    if not name:
        return False, f"[{NODE_MINER}] in {narrate.roles_file()} names no local model"
    if pathlib.Path(name).expanduser().is_dir():
        return True, f"the local model at {name}"
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    snaps = pathlib.Path(hub) / f"models--{name.replace('/', '--')}" / "snapshots"
    if snaps.is_dir() and any(d.is_dir() and any(d.iterdir()) for d in snaps.iterdir()):
        return True, f"the local model {name}"
    return False, f"the local model {name} is not on this machine"


def from_api(url: str, key: str, model: str = ""):
    """The Node Miner's `gliner2-api` call (node_miner_client.py: the standard library only, no torch): the key passed
    explicitly, every call vetted, pinned, never redirected and counted under the job's cap."""
    import node_miner_client
    return node_miner_client.NodeMiner(url, key, model)


def load_reader(device: str = "cuda:0"):
    """The Node Miner: its `gliner2-api` call when `models.node_miner` names a `gliner2-api` model service (the
    key named by its `key_env`, passed explicitly; "" when it names none), else the roles file's local model,
    loaded once per device. A change of the setting applies from the next job."""
    global LOADS
    bound, why = narrate.binding(NODE_MINER)
    if bound is None and why and "not set" not in why:
        raise narrate.NotConnected(f"reader: {why}")      # set, but refused: never the local model in its place
    if bound:
        if bound.get("protocol") != GLINER2_API:
            raise narrate.NotConnected(f"reader: models.{NODE_MINER} is a {bound.get('protocol')!r} model service; "
                                       f"the Node Miner calls {GLINER2_API!r} (not connected)")
        key_env = bound.get("key_env") or ""
        import model_bindings
        if not model_bindings.key_name_allowed(key_env):
            raise narrate.NotConnected(f"reader: {model_bindings.KEY_RULE}")
        key = ""
        if key_env:
            key = os.environ.get(key_env) or ""
            if not key:
                raise narrate.NotConnected(f"reader: the key {key_env} is not set on this machine (not connected)")
        # vetted now (and again at every call it makes): a refused address is not connected before anything is sent
        try:
            model_bindings.vet(bound["url"])
        except model_bindings.Refused as e:
            raise narrate.NotConnected(f"reader: {e}") from None
        return from_api(bound["url"], key, bound.get("model") or "")
    # unset (or no settings in this process): the local model, only where the local-models add-on is installed
    if device in _LOADED:
        return _LOADED[device]
    ok, why_local = local_model_available()
    if not ok:
        raise narrate.NotConnected(f"reader: models.{NODE_MINER} is not set and {why_local} (not connected)")
    from gliner2 import AutoExtractor
    model = AutoExtractor.from_pretrained(node_miner_model())
    where = choose_device(device)
    if where != "cpu":
        try:
            model.to(where)
        except Exception as e:                          # noqa: BLE001  out of GPU memory, or no GPU after all
            print(f"reader: the model could not go on {where} ({type(e).__name__}); the processor instead",
                  file=sys.stderr)
            where = to_cpu(model)
    else:
        where = to_cpu(model)
    global _NEED_AT
    _NEED_AT = _need_path()                             # the job's state folder: unload_reader runs after the job
    LOADS += 1
    held = Held(model, where)
    _LOADED[device] = held
    return held


#: What the local model took on the GPU the last time it ran (MiB, this program's whole use just before release),
#: kept beside the store's other state; the check before the next load compares the GPU's free memory with it.
GPU_NEED_FILE = "node_miner_gpu.json"
_NEED_AT: pathlib.Path | None = None


def _need_path() -> pathlib.Path:
    return pathlib.Path(os.environ.get("STATE_DIR") or os.path.expanduser("~/.local/state/dt")) / GPU_NEED_FILE


def _gpu_used_by_me() -> int | None:
    """This program's GPU memory in MiB (nvidia-smi), or None when it cannot be read."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:                                   # noqa: BLE001
        return None
    for line in out.splitlines():
        pid, _, mib = line.partition(",")
        if pid.strip() == str(os.getpid()):
            return int(mib.strip())
    return None


def _gpu_free(device: str) -> int | None:
    """The GPU's free memory in MiB, read without starting CUDA in this program (nvidia-smi); None when unknown."""
    import subprocess
    idx = device.partition(":")[2] or "0"
    try:
        out = subprocess.run(["nvidia-smi", f"--id={idx}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:                                   # noqa: BLE001
        return None


def choose_device(device: str) -> str:
    """The GPU asked for when it has room for the model, else the processor. Room is the GPU's free memory against
    what the model took last time; with no record yet, the GPU is tried (and left for the processor if it fails)."""
    if not device.startswith("cuda"):
        return "cpu"
    import torch
    if not torch.cuda.is_available():
        print("reader: no GPU here; the processor", file=sys.stderr)
        return "cpu"
    try:
        need = int(json.loads(_need_path().read_text()).get("mib") or 0)
    except Exception:                                   # noqa: BLE001  no record yet
        need = 0
    already = _gpu_used_by_me() or 0                    # what this program holds already counts as room
    free = _gpu_free(device)
    if need and free is not None and free + already < need:
        print(f"reader: the GPU has {free} MiB free and the model took {need} MiB last time; the processor",
              file=sys.stderr)
        return "cpu"
    return device


def cpu_threads() -> int:
    """The processor's share for the local model: `cpu_threads` in the roles file's `[node_miner]`, 4 by default."""
    import tomllib
    sec = tomllib.loads(narrate.roles_file().read_text()).get(NODE_MINER) or {}
    try:
        return max(1, int(sec.get("cpu_threads") or 4))
    except (TypeError, ValueError):
        return 4


def to_cpu(model) -> str:
    """Put the model on the processor, its threads held to `cpu_threads()`."""
    import torch
    n = cpu_threads()
    torch.set_num_threads(n)
    model.to("cpu")
    print(f"reader: the model on the processor, {n} threads", file=sys.stderr)
    return "cpu"


def _out_of_memory(e: BaseException) -> bool:
    return "out of memory" in str(e).lower()


class Held:
    """The loaded local model and where it runs. A call that runs out of GPU memory moves the model to the processor
    (its threads held) and is made again there; every other attribute is the model's own."""

    def __init__(self, model, where: str):
        self.model, self.where = model, where

    def __getattr__(self, name):
        attr = getattr(self.model, name)
        if not callable(attr) or not name.startswith("extract"):
            return attr

        def call(*a, **kw):
            try:
                return getattr(self.model, name)(*a, **kw)
            except Exception as e:                      # noqa: BLE001
                if self.where == "cpu" or not _out_of_memory(e):
                    raise
                print(f"reader: out of GPU memory in {name}; the processor from here", file=sys.stderr)
                import torch
                torch.cuda.empty_cache()
                self.where = to_cpu(self.model)
                torch.cuda.empty_cache()
                return getattr(self.model, name)(*a, **kw)
        return call


def unload_reader() -> bool:
    """Release the local model, and the GPU memory torch keeps cached for it, at the end of a stretch of work: held
    while jobs come back to back, never between passes. What it took on the GPU is recorded first, for the check
    before the next load. True when a model was released."""
    if not _LOADED:
        return False
    on_gpu = any(getattr(h, "where", "cpu") != "cpu" for h in _LOADED.values())
    if on_gpu:
        used = _gpu_used_by_me()
        if used:
            try:
                path = _NEED_AT or _need_path()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"mib": used, "at": datetime.now(timezone.utc).isoformat()}))
            except OSError:
                pass
    _LOADED.clear()
    import gc
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return True


def read_object(model, text: str, labels: dict, threshold: float = 0.5) -> tuple[list[dict], list[dict]]:
    """One object -> (entity hits, relation hits). Long texts are chunked by the reader."""
    if len(text.split()) > LONG_WORDS:
        ents = model.extract_entities_long(text, labels, chunk_size=384, chunk_overlap=64, include_confidence=True, threshold=threshold)
    else:
        ents = model.extract_entities(text, labels, include_confidence=True, threshold=threshold)
    hits = [{"category": lab, "span": h["text"], "conf": float(h["confidence"])}
            for lab, hs in ents.get("entities", {}).items() for h in hs]
    rel = model.extract_relations(text[:4000], VERBS, include_confidence=True)
    rels = [{"verb": v, "head": p["head"]["text"], "tail": p["tail"]["text"], "conf": float(p["head"]["confidence"])}
            for v, ps in rel.get("relation_extraction", {}).items() for p in ps]
    return hits, rels


def _readings_for_report(hits, by_point, resolved, new_nodes, nearest, cat_of):
    """One row per point read from this object: the entity hits, plus stance-only points (a verb's tail
    that was never an entity hit) so the report shows every reading the edges carry."""
    rows, seen = [], set()
    for h in hits:
        sp = normalize_span(h["span"])
        if sp not in resolved:
            continue
        pid = resolved[sp]; seen.add(pid)
        rows.append({"span": h["span"], "category": h["category"], "conf": round(h["conf"], 2), "point": pid,
                     "existing": pid not in new_nodes, "nearest": nearest.get(sp, ("", 0.0)),
                     "stance": round(by_point.get(pid, 0.0), 2)})
    for pid, v in by_point.items():
        if pid in seen:
            continue
        sp = pid.split(":", 1)[1].replace("-", " ")
        rows.append({"span": sp, "category": pid.split(":", 1)[0], "conf": None, "point": pid,
                     "existing": pid not in new_nodes, "nearest": ("", 0.0), "stance": round(v, 2), "stance_only": True})
    return rows


def read_run(db, run_id: str, apply: bool = False, limit: int | None = None, device: str = "cuda:0",
             threshold: float = RESOLVE_THRESHOLD, model=None, session: str | None = None,
             incremental: bool = True) -> dict:
    """Read the objects of a run that have not been read yet; resolve spans against existing points by
    vector; mint the rest; write the raw readings as edges (apply) or a report (dry). Returns the report.

    `incremental` (the default) reads only what `already_read` does not account for — new beats and
    rebuilt tiles — and leaves every earlier reading of this run standing. `incremental=False` is the
    original whole-run pass: this run's own minted points and readings are dropped first and rebuilt, so
    a re-read replaces rather than stacks.

    `model` lets a long-lived driver (`read-many`) reuse the loaded reader across runs. There is no
    node cache any more, and no need of one: a span is matched by asking the store (`nearest_points`),
    and the store serves rows that are not yet in the vector index — a point minted by the run before
    this one comes back as a candidate whether or not the index has caught up."""
    import numpy as np
    live = is_live(db)
    with phase("gather the run's objects", run_id) as p:
        if live:
            session = session or run_session(db, run_id)
            objs = live_run_objects(db, run_id, session)
        else:
            objs = run_objects(db, run_id, session)
        if not objs:
            # A run that was minted and never distilled has no beats and no tiles. That is a normal store
            # state rather than an error of this pass — nothing to read is a clean no-op.
            say(f"run {run_id} — no objects; nothing was distilled under it, so nothing to read")
            return nothing_to_do(session or "", run_id, 0, threshold)
        session = objs[0]["project"]
        n_all = len(objs)
        tile_texts = [o["text"] for o in objs if o["_meta"].get("rank")]  # this run's tiles, for the vocabulary
        skipped = 0
        if incremental:
            seen = live_already_read(session, run_id, objs) if live else already_read(db, session, run_id, objs)
            objs = [o for o in objs if o["id"] not in seen]
            skipped = n_all - len(objs)
        if limit:
            objs = objs[:limit]
        if live:                                        # the vectors of what is read, and nothing else
            vecs = live_vectors([o["id"] for o in objs])
            unready = [o["id"] for o in objs if o["id"] not in vecs]
            objs = [dict(o, vector=vecs[o["id"]]) for o in objs if o["id"] in vecs]
            if unready:
                say(f"{len(unready)} objects have no {EMBEDDING} vector yet; left for a later pass")
        p.note(f"{n_all} objects, {skipped} already read, {len(objs)} to read")
    if not objs:
        say(f"run {run_id} — {n_all} objects, all read already; nothing new")
        return nothing_to_do(session, run_id, skipped, threshold)
    with phase("score the run's vocabulary") as p:
        vocab = run_vocabulary(db, run_id, tile_texts=tile_texts)
        p.note(f"{len(vocab)} terms")
    labels = {c: f"{d}. Project vocabulary: {', '.join(vocab)}" if vocab else d for c, d in CATEGORY_LABELS.items()}
    if model is None:
        with phase("load the reader model", device):
            model = load_reader(device)

    # 1) read
    per_obj: list[dict] = []
    with phase("read the objects", f"{len(objs)} objects") as p:
        for i, o in enumerate(objs):
            hits, rels = read_object(model, o["text"], labels)
            per_obj.append({"obj": o, "hits": hits, "rels": rels})
            if (i + 1) % 200 == 0:
                done, rate = i + 1, (i + 1) / max(p.elapsed, 1e-9)
                print(f"  read {done}/{len(objs)} ({p.elapsed:.0f}s, {rate:.1f}/s, "
                      f"~{(len(objs) - done) / max(rate, 1e-9):.0f}s left)", flush=True)
        p.note(f"{sum(len(r['hits']) for r in per_obj)} entity hits, "
               f"{sum(len(r['rels']) for r in per_obj)} relation hits")

    # 2) spans -> candidate points (category by majority per normalized span), physical dropped
    span_cat: dict[str, Counter] = {}
    dropped: Counter = Counter()
    ACTORS = set(SOVEREIGN) | {"assistant", "the assistant"}      # actors are author nodes, never minted points
    physical: Counter = Counter()                                 # spans whose category is certain by form -> objects
    for r in per_obj:
        for h in r["hits"]:
            sp = normalize_span(h["span"])
            if sp in ACTORS or sp.isdigit():
                continue
            if physical_like(h["span"]):                          # the conversation points at a file/table/identifier
                physical[sp] += 1
                span_cat.setdefault(sp, Counter())["object"] += 10 ** 6   # category is certain: object, not the reader's call
            else:
                span_cat.setdefault(sp, Counter())[h["category"]] += 1
        for rl in r["rels"]:
            for side in ("head", "tail"):
                sp = normalize_span(rl[side])
                if sp in ACTORS or sp.isdigit() or not re.search(r"[a-zA-Z]", sp):
                    continue
                if physical_like(rl[side]):
                    physical[sp] += 1
                    span_cat.setdefault(sp, Counter())["object"] += 10 ** 6
                else:
                    span_cat.setdefault(sp, Counter())["concept"] += 0   # a bare mention; category only if also an entity hit
    spans = sorted(span_cat)
    cat_of = {sp: (c.most_common(1)[0][0] if c and c.most_common(1)[0][1] > 0 else "concept") for sp, c in span_cat.items()}

    # 3) resolve — each span against the points the STORE offers as its nearest candidates.
    #
    # This used to pull all 70,153 nodes into memory and multiply a span matrix against the 14,675
    # conceptual ones (4.4 s, whatever the size of the job). Now each span vector asks the store for
    # its `CANDIDATES` nearest rows in the categories a span may be matched to, and the exact cosine
    # check and the 0.72 threshold are kept — on the candidates, which come back exactly scored
    # (`nearest_points`, and the note on CANDIDATES for why k is 25).
    #
    # `drop` is what resolution may NOT land on. On a whole-run pass that is this run's own points:
    # they are dropped and re-minted, so they must not be targets. On an incremental pass the points
    # earlier passes of this run minted STAY — they are real points with live edges, and a span that
    # means one of them must land on it, not beside it.
    drop = None if incremental else run_id
    with phase("index the objects by name") as p:
        obj_by_title, obj_by_tail, object_ids = (live_object_names(drop) if live
                                                  else object_names(db, drop_minted_by=drop))
        p.note(f"{len(object_ids)} named objects")
    conceptual = [i for i, sp in enumerate(spans) if cat_of[sp] != "object"]
    with phase("embed the spans", f"{len(spans)} unique spans, {len(conceptual)} conceptual"):
        V = (np.array(live_embed_many(spans) if live else embed_many(spans), dtype=np.float32) if spans
             else np.zeros((0, 0), dtype=np.float32))
        Vn = (V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)) if len(spans) else V
    with phase("match the spans against the space",
               f"{len(conceptual)} spans, {CANDIDATES} candidates each") as p:
        cands = (live_nearest_points([Vn[i] for i in conceptual], categories=CONCEPTUAL, drop_minted_by=drop) if live
                 else nearest_points(db, [Vn[i] for i in conceptual], categories=CONCEPTUAL, drop_minted_by=drop))
        by_span = dict(zip(conceptual, cands))
        p.note(f"{sum(1 for c in cands if c and c[0][2] >= threshold)} of {len(conceptual)} "
               f"landed on a point the space already holds")
    resolved: dict[str, str] = {}; nearest: dict[str, tuple[str, float]] = {}
    known: set[str] = set()                     # ids the store just handed back: they exist, don't ask again
    for i, sp in enumerate(spans):
        if cat_of[sp] == "object":                             # a file/table/identifier: exact name only, never by meaning
            tail = sp.strip("`").rsplit("/", 1)[-1]
            exact = f"object:{sp}" if f"object:{sp}" in object_ids else None
            hit = obj_by_title.get(sp) or obj_by_tail.get(tail) or exact
            nearest[sp] = (hit or "", 1.0 if hit else 0.0)
            resolved[sp] = hit or point_id("object", tail)
            if hit:
                known.add(hit)
            continue
        best = by_span.get(i) or []
        known.update(c[0] for c in best)
        nid, cos = (best[0][0], best[0][2]) if best else ("", 0.0)
        nearest[sp] = (nid, cos)
        resolved[sp] = nid if cos >= threshold else point_id(cat_of[sp], sp)
    vec_of = {sp: V[i].tolist() for i, sp in enumerate(spans)}

    # 4) rows: new points, authors, and the readings
    authors = {"user": "author:user", "assistant": "author:assistant"}
    # Which resolved ids the store already holds. A candidate it returned plainly exists; the rest are
    # the ids MINTING would use (`point_id`) and the two authors, and they are asked for by id — the
    # question the whole node table used to be held in memory to answer.
    t_rows = time.time()
    say(f"build the points and the readings — start ({len(resolved)} resolved spans)")
    ask = sorted((set(resolved.values()) | set(authors.values())) - known)
    node_ids = known | (live_nodes_present(ask, drop) if live else nodes_present(db, ask, drop_minted_by=drop))
    new_nodes: dict[str, dict] = {}
    for sp in spans:
        pid = resolved[sp]
        if pid in node_ids or pid in new_nodes:
            continue
        new_nodes[pid] = {"id": pid, "category": cat_of[sp], "modality": "text", "vector": vec_of[sp], "text": sp,
                          "title": sp, "asset_ref": "", "project": session, "ts_first": "", "ts_last": "",
                          "meta": json.dumps({"minted_by": run_id, "span": sp}), "x": 0.0, "y": 0.0, "x3": 0.0, "y3": 0.0, "z3": 0.0}
    for who, aid in authors.items():
        if aid not in node_ids and aid not in new_nodes:
            new_nodes[aid] = {"id": aid, "category": "author", "modality": "text",
                              "vector": (live_embed_many if live else embed.embed)([f"the {who}"])[0],
                              "text": f"the {who} — an originator of ideas in the sessions", "title": who, "asset_ref": "",
                              "project": "", "ts_first": "", "ts_last": "", "meta": json.dumps({"minted_by": run_id}),
                              "x": 0.0, "y": 0.0, "x3": 0.0, "y3": 0.0, "z3": 0.0}
    # The vectors `central` needs on the edges about to be written: the points a span actually landed
    # on, fetched by id, rather than every vector in the store held in memory on the chance one is used.
    pvec = (live_vectors if live else (lambda ids: vectors_by_id(db, ids)))(sorted(set(resolved.values()) & node_ids))
    pvec.update({k: v["vector"] for k, v in new_nodes.items()})
    edges: dict[str, dict] = {}
    report_rows = []
    for r in per_obj:
        o = r["obj"]; ovec = {o["id"]: o["vector"]}
        stance: dict[str, float] = {}
        links: list[tuple[str, str, str]] = []
        for rl in r["rels"]:
            m = map_relation(rl["verb"], rl["head"], rl["tail"], rl["conf"])
            if not m:
                continue
            if m[0] == "stance":
                sp = normalize_span(m[1])
                if sp in resolved:                       # approved minus rejected, per (object, point): the direct
                    pid = resolved[sp]                   # signed reading; several verbs on one point sum, clipped
                    stance[pid] = max(-1.0, min(1.0, stance.get(pid, 0.0) + m[2]))
            else:
                rel, a, b = m
                a_id = authors.get(normalize_span(a).replace("the ", ""), resolved.get(normalize_span(a)))
                b_id = authors.get(normalize_span(b).replace("the ", ""), resolved.get(normalize_span(b)))
                if a_id and b_id and a_id != b_id:
                    links.append((rel, a_id, b_id))
        mentioned = {resolved[normalize_span(h["span"])]: h for h in r["hits"] if normalize_span(h["span"]) in resolved}
        by_point = {pid: stance.get(pid, 0.0) for pid in mentioned}
        for pid, v in stance.items():
            by_point.setdefault(pid, v)
        for e in reading_edges(o, run_id, by_point, {**ovec, **pvec}):
            if e["dst"].startswith("object:"):                    # a file/table/identifier named in this beat
                e["relation"] = "mentions"; e["id"] = f"{e['src']}|mentions|{e['dst']}"
            edges[e["id"]] = e
        for rel, a, b in links:
            eid = f"{a}|{rel}|{b}"
            edges[eid] = {"id": eid, "src": a, "dst": b, "relation": rel, "valence": 1.0, "hot": 1.0,
                          "central": _cos(pvec.get(a, ovec.get(a, [0.0])), pvec.get(b, [0.0])) if a in pvec and b in pvec else -2.0,
                          "ts": o.get("ts_first") or "", "source_session": f"{session}|{run_id}"}
        for pid, v in by_point.items():
            if pid in new_nodes:
                n = new_nodes[pid]; ts = o.get("ts_first") or ""
                n["ts_first"] = min(filter(None, [n["ts_first"], ts]), default=ts); n["ts_last"] = max(n["ts_last"], ts)
        report_rows.append({"id": o["id"], "rank": o["_meta"]["rank"], "seq": o["_meta"]["seq"], "lo": o["_meta"]["lo"],
                            "hi": o["_meta"]["hi"], "text": o["text"],
                            "readings": _readings_for_report(r["hits"], by_point, resolved, new_nodes, nearest, cat_of),
                            "links": [{"rel": rel, "a": a, "b": b} for rel, a, b in links],
                            "dropped": []})
    say(f"build the points and the readings — done in {time.time() - t_rows:.1f}s — "
        f"{len(new_nodes)} points to mint, {len(edges)} edges")
    n_exist = sum(1 for sp in spans if resolved[sp] not in new_nodes)
    summary = {"run": run_id, "session": session, "objects": len(objs), "skipped": skipped,
               "unique_spans": len(spans),
               "resolved_to_existing": n_exist, "new_points": len([k for k in new_nodes if not k.startswith("author:")]),
               "reading_edges": sum(1 for e in edges.values() if e["relation"] == "grounds"),
               "links": Counter(e["relation"] for e in edges.values() if e["relation"] != "grounds"),
               "stanced_edges": sum(1 for e in edges.values() if e["relation"] == "grounds" and e["valence"] != 0.0),
               "physical_objects": len(physical), "vocabulary": vocab, "threshold": threshold}
    say(str({k: (dict(v) if isinstance(v, Counter) else v) for k, v in summary.items() if k != "vocabulary"}))
    report = {"summary": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in summary.items()}, "objects": report_rows,
              "dropped": [], "physical": physical.most_common(60),
              # The edges this pass WOULD write, so a dry pass can be compared against the edges a
              # previous pass already wrote without touching them. `central` is left out: it is a
              # cosine between two vectors, not a decision.
              "edges": sorted(({"id": e["id"], "src": e["src"], "dst": e["dst"], "relation": e["relation"],
                                "valence": e["valence"]} for e in edges.values()), key=lambda e: e["id"])}
    out = OUT / f"reader_{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, indent=1))
    say(f"report -> {out}")
    if not apply:
        say("dry run — nothing written to nodes/edges (pass --apply)")
        return report
    t_apply = time.time()
    say(f"apply — start ({len(new_nodes)} points, {len(edges)} edges, {len(objs)} receipts)")
    for n in new_nodes.values():
        if not live:                                  # today's node shape (its vector column); a table
            Node(**n)                                 # bucket's node has none: the instance is checked
    for e in edges.values():
        Edge(**e)
    tag = f"{session}|{run_id}"
    # Nothing is written until every endpoint is accounted for. What this pass knows to exist is what
    # the store handed back plus what it is about to mint; anything else — an object of this run, a
    # point resolved some other way — is asked for by id, and a whole-run pass counts its own doomed
    # points as absent, because they are about to be deleted.
    final_ids = node_ids | set(new_nodes) | {o["id"] for o in objs}
    unknown = sorted({e[k] for e in edges.values() for k in ("src", "dst")} - final_ids)
    final_ids |= live_nodes_present(unknown, drop) if live else nodes_present(db, unknown, drop_minted_by=drop)
    dangling = [e for e in edges.values() if e["src"] not in final_ids or e["dst"] not in final_ids]
    if dangling:
        raise SystemExit(f"reader: refusing to write — {len(dangling)} edges would dangle, e.g. {dangling[0]['id']}")
    if live:
        live_apply(db, run_id, session, objs, new_nodes, edges, incremental)
        say(f"apply — done in {time.time() - t_apply:.1f}s; the flush takes it home")
        return report
    # Atomic, in place (store.upsert_rows): drop what this pass is replacing, then merge the new.
    read_ids = [o["id"] for o in objs]
    rel_in = "(" + ", ".join(_q(r) for r in READING_RELATIONS) + ")"
    if incremental:
        minted: list[str] = []            # nothing this run minted is dropped: nothing it read is re-read
        for i in range(0, len(read_ids), 500):        # only the objects THIS pass read lose their readings
            store.delete_rows(db, "edges",
                              f"source_session = {_q(tag)} AND relation IN {rel_in} "
                              f"AND src IN {store.sql_in(read_ids[i:i + 500])}")
    else:
        minted = [i for i in minted_by(db, run_id) if i not in new_nodes]
        store.delete_ids(db, "nodes", "id", minted)
        store.delete_rows(db, "edges", f"source_session = {_q(tag)} AND relation IN {rel_in}")
    store.upsert_rows(db, "nodes", Node, list(new_nodes.values()))
    store.upsert_rows(db, "edges", Edge, list(edges.values()))
    _wrote("nodes", len(new_nodes))
    _wrote("edges", len(edges))
    # The read receipt: what this pass read, so an object the reader found NOTHING in is not read again.
    receipts = []
    for o in objs:
        row = {k: v for k, v in o.items() if k != "_meta"}
        m = dict(o["_meta"]); m[READ_KEY] = run_id
        row["meta"] = json.dumps(m)
        Node(**row)
        receipts.append(row)
    store.upsert_rows(db, "nodes", Node, receipts)
    _wrote("nodes", len(receipts))
    say(f"apply — done in {time.time() - t_apply:.1f}s — +{len(new_nodes)} nodes, +{len(edges)} edges, "
        f"{len(receipts)} read receipts; store {db.open_table('nodes').count_rows()} nodes / "
        f"{db.open_table('edges').count_rows()} edges")
    return report


# ---- the stage entry point: one session, whole job -------------------------------------------
def nothing_to_do(session: str, run_id: str, skipped: int, threshold: float) -> dict:
    """The report of a pass that found the session already read."""
    return {"summary": {"run": run_id, "session": session, "objects": 0, "skipped": skipped,
                        "unique_spans": 0, "resolved_to_existing": 0, "new_points": 0,
                        "reading_edges": 0, "links": {}, "stanced_edges": 0, "physical_objects": 0,
                        "threshold": threshold}, "objects": [], "dropped": [], "physical": [], "edges": []}


def session_pass(session: str, device: str = "cuda:0",
                 threshold: float = RESOLVE_THRESHOLD, incremental: bool = True, db=None) -> dict:
    """The whole job for one session, which is what the queue passes (`{session}`): resolve its newest
    run, ask whether there is anything to do, and only then materialize the
    run's objects, read what is new and apply.

    **The cheap question comes first.** A sweep runs this over thousands of sessions and most of them
    have nothing new. `pending` + `unread_objects` answer that from four small selects — no model, no
    vectors, nothing written. Measured on a session with nothing new: 0.05 s, against 4.80 s before,
    which was the node table being loaded to find out it was not needed."""
    t0 = time.time()
    WRITES.clear(); ROWS.clear()                # this job's writes, counted from zero
    say(f"pass start — session {session}, pid {os.getpid()}, "
        f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    db = db or store.connect()
    if is_live(db):
        return live_session_pass(db, session, t0, device=device, threshold=threshold, incremental=incremental)
    with phase("the cheap check", session) as p:
        run_id = newest_run(db, session)
        if not run_id:
            raise SystemExit(f"reader: no run for session {session}")
        pend = pending(db, run_id)
        unread = unread_objects(db, run_id, pend) if incremental else []
        p.note(f"run {run_id}, {len(pend['want'])} objects, {len(unread)} unread, "
               f"{len(pend['gone'])} vanished")
    if incremental and not (unread or pend["gone"]):
        say(f"session {session} — nothing unread and nothing vanished; done in "
            f"{time.time() - t0:.1f}s without loading the model")
        print(cost_line(f"session {session}; run {run_id}; nothing to do; {time.time() - t0:.1f}s"), flush=True)
        return nothing_to_do(session, run_id, len(pend["want"]), threshold)
    with phase("materialize the run's objects", run_id):
        materialize(db, run_id, force=not incremental, pend=pend)
    report = read_run(db, run_id, apply=True, device=device, threshold=threshold, session=session,
                      incremental=incremental)
    # The index is NOT folded here. A fold writes a whole new copy of the index, so folding per pass
    # produced 982 copies in two days, and the only thing that could free them was a human deleting
    # files. Upkeep is one call, made once per cycle, after the work: `maintain.py optimize <table>`.
    # A span still matches a point minted moments ago — `nearest_points` is served rows that are not
    # yet in the index — so nothing about a read depends on the fold having happened.
    s = report["summary"]
    say(f"pass done — session {session} in {time.time() - t0:.0f}s")
    print(cost_line(f"session {session}; run {run_id}; objects read {s['objects']}, "
                    f"skipped {s.get('skipped', 0)}; {time.time() - t0:.0f}s"), flush=True)
    return report


def live_session_pass(db, session: str, t0: float, device: str = "cuda:0", threshold: float = RESOLVE_THRESHOLD,
                      incremental: bool = True) -> dict:
    """`session_pass` on a table bucket: no objects to materialize (narrate writes each block whole), so
    the cheap check is the run's live objects and what already reads as read, and the pass reads the rest."""
    with phase("the cheap check", session) as p:
        run_id = newest_run(db, session)
        if not run_id:
            raise SystemExit(f"reader: no run for session {session}")
        objs = live_run_objects(db, run_id, session)
        unread = [o for o in objs if o["id"] not in live_already_read(session, run_id, objs)] if incremental else objs
        p.note(f"run {run_id}, {len(objs)} objects, {len(unread)} unread")
    if not unread:
        say(f"session {session} — nothing unread; done in {time.time() - t0:.1f}s without loading the model")
        print(cost_line(f"session {session}; run {run_id}; nothing to do; {time.time() - t0:.1f}s"), flush=True)
        return nothing_to_do(session, run_id, len(objs), threshold)
    report = read_run(db, run_id, apply=True, device=device, threshold=threshold, session=session,
                      incremental=incremental)
    s = report["summary"]
    say(f"pass done — session {session} in {time.time() - t0:.0f}s")
    print(cost_line(f"session {session}; run {run_id}; objects read {s['objects']}, "
                    f"skipped {s.get('skipped', 0)}; {time.time() - t0:.0f}s"), flush=True)
    print(narrate.call_report(), flush=True)
    return report


def read_many(list_path: str, device: str = "cuda:0", threshold: float = RESOLVE_THRESHOLD,
              incremental: bool = True) -> None:
    """One process for a whole list of runs: the model loaded once, and per run exactly what the
    two-step path does — objects, read, one atomic apply, one report file. Progress goes to
    out/read_many.log, one line per run; a run that fails is logged and the next one starts.

    It no longer carries the node table between runs. It does not need to: a run resolves through the
    store, and the store serves rows that are not yet in the vector index, so the points the previous
    run minted are candidates for this one the moment they are written. The index is folded in once at
    the end, not per run."""
    import traceback
    db = store.connect()
    runs = [l.strip() for l in pathlib.Path(list_path).read_text().splitlines() if l.strip()]
    log = OUT / "read_many.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    def note(msg: str) -> None:
        line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with log.open("a") as f:
            f.write(line + "\n")
    batch_writes: Counter = Counter()
    batch_rows: Counter = Counter()
    note(f"READ MANY START: {len(runs)} runs, device {device}, pid {os.getpid()}")
    t0 = time.time()
    model = load_reader(device)
    note(f"model loaded in {time.time() - t0:.0f}s")
    wrote = False
    for i, run_id in enumerate(runs, 1):
        t1 = time.time()
        try:
            WRITES.clear(); ROWS.clear()
            if not is_live(db):                   # on a table bucket narrate wrote the objects whole
                materialize(db, run_id, force=not incremental)
            read_run(db, run_id, apply=True, device=device, threshold=threshold, model=model,
                     incremental=incremental)
            wrote = wrote or bool(WRITES)
            for t, n in WRITES.items():           # what the WHOLE batch wrote, accumulated
                batch_writes[t] += n
                batch_rows[t] += ROWS[t]
            note(f"[{i}/{len(runs)}] OK {run_id} {time.time() - t1:.0f}s")
        except SystemExit as e:
            note(f"[{i}/{len(runs)}] FAIL {run_id} {time.time() - t1:.0f}s: {e}")
        except Exception as e:
            note(f"[{i}/{len(runs)}] FAIL {run_id} {time.time() - t1:.0f}s: {type(e).__name__}: {str(e)[:200]}")
            traceback.print_exc()
    # Print one aggregated cost line for the batch as a whole so the job runner parses the total writes.
    WRITES.clear(); ROWS.clear()
    WRITES.update(batch_writes); ROWS.update(batch_rows)
    print(cost_line(f"read-many; {len(runs)} runs; {time.time() - t0:.0f}s"), flush=True)
    note(f"READ MANY DONE — the index is left to `maintain.py optimize`, which the cycle runs after "
         f"this{'' if wrote else '; this batch wrote nothing'}")


def main() -> None:
    argv = sys.argv[1:]
    dev = argv[argv.index("--device") + 1] if "--device" in argv else "cuda:0"
    thr = float(argv[argv.index("--threshold") + 1]) if "--threshold" in argv else RESOLVE_THRESHOLD
    inc = "--all" not in argv                       # --all: the whole-run pass, ignoring what was read
    if len(argv) >= 2 and argv[0] == "session":
        if len(argv) >= 3 and not argv[2].startswith("--"):
            raise SystemExit(f"reader.py session: the narration fingerprint argument ({argv[2]!r}) is gone. "
                             f"A session is read by position, whatever narrated it: "
                             f"reader.py session <session_id>")
        session_pass(argv[1], device=dev, threshold=thr, incremental=inc)
    elif len(argv) >= 2 and argv[0] == "read-many":
        read_many(argv[1], device=dev, threshold=thr, incremental=inc)
    elif len(argv) >= 2 and argv[0] == "objects":
        materialize(store.connect(), argv[1], force=True)     # asked for by hand: rewrite regardless
    elif len(argv) >= 2 and argv[0] == "read":
        limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None
        read_run(store.connect(), argv[1], apply="--apply" in argv, limit=limit, device=dev, threshold=thr,
                 incremental=inc)
    else:
        raise SystemExit("usage: reader.py session <session_id> [--all] [--threshold T] [--device D]\n"
                         "       reader.py objects <run_id>\n"
                         "       reader.py read <run_id> [--apply] [--all] [--limit N] [--threshold T] [--device D]\n"
                         "       reader.py read-many <list-file> [--all] [--device D] [--threshold T]")


if __name__ == "__main__":
    main()
