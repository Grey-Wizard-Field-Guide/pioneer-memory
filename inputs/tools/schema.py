"""LanceDB schema for the dialectic space — the graph stores (nodes, edges, assets), the
`raw` source corpus, and the session-cache tier (session_cache, narrative_run).

Matches docs/database-structure.md. The node `vector` is the concept-space MEANING
embedding (Qwen3-VL-Embedding-2B, 2048-d); node-space axes ride on the edges. Optional
fields are stored as "" / 0.0 rather than null so LanceDB stays simple (the domain
meaning of "absent" is carried explicitly).
"""
from __future__ import annotations

from typing import Optional

from lancedb.pydantic import LanceModel, Vector

QWEN_VL_DIM = 2048

# node categories (the schema) — the generalized spine + conceptual layer, per
# docs/distillation-rules.md. `object` (any concrete entity; medium rides on `modality`)
# replaces the old file/image split; `system` replaces `component`; `feature` (the liminal
# aperture) and `author` (the active-noun originator) are new. `keyword` is emergent (enrich.py).
CATEGORIES = (
    "project", "goal", "concept", "rule", "constraint", "technology", "finding",
    "feature", "system", "object", "function", "author", "keyword",
    "turn",  # a conversation turn: point N of a trace (context-as-of-turn-N), text = the composed embed input
)
# edge relations — a flat typed graph; the family grouping is a sort, never enforced here.
# Families (per distillation-rules.md): structural / evidential / dialectic / ownership /
# operational / cross-link. `parent_of` = same-kind hierarchy (vs cross-kind `contains`);
# `proposed_by` = ownership; `operates_on` = the one operational (directed-action) edge.
RELATIONS = (
    "contains", "parent_of", "implements",                 # structural
    "depicts", "renders", "evidence_for",                  # evidential
    "grounds", "serves", "supersedes", "corrected_by",     # dialectic
    "proposed_by",                                         # ownership
    "operates_on",                                         # operational
    "mentions",                                            # lexical: a project-scoped keyword -> a node its term appears in
    "shared_with",                                         # cross-link
    "next",                                                # sequence: turn N-1 -> turn N along a conversation trace
)


class Node(LanceModel):
    id: str                       # concept:<ulid> | feature:<ulid> | system:<name> |
                                  #   object:<repo-rel-path> (text) | object:<sha256> (image) |
                                  #   function:<object>::<name> | author:<slug>
    category: str                 # one of CATEGORIES
    modality: str                 # "text" | "image" | … (an object's medium; "text" for meaning-only nodes)
    vector: Vector(QWEN_VL_DIM)   # MEANING embedding (concept space); claim / purpose / pixels
    text: str                     # FTS handle: the claim / purpose / caption
    title: str                    # short label ("" if none)
    asset_ref: str                # -> assets.sha256 for a raw-backed node (any object); "" if none
    project: str                  # soft grouping ("" if none)
    ts_first: str                 # ISO
    ts_last: str                  # ISO
    meta: str                     # JSON string of provenance / source ids (never queried)
    # Layout coords (concept-space projection; written by layout.py). 2-D (x,y) for the
    # Semantic view, 3-D (x3,y3,z3) for the orbit view. A column on the node now, not a
    # separate JSON — the viz reads positions straight from the store.
    x: float = 0.0
    y: float = 0.0
    x3: float = 0.0
    y3: float = 0.0
    z3: float = 0.0


class Edge(LanceModel):
    id: str
    src: str                      # -> Node.id
    dst: str                      # -> Node.id
    relation: str                 # one of RELATIONS
    valence: float                # -1..+1  (user's stance; born +/- from status)
    hot: float                    # 0..1    (recency)
    central: float                # cosine(src, dst) precached; -2.0 means "not computable yet"
    ts: str                       # source content-clock (ISO)
    source_session: str           # provenance (here: "user:docs")


class Asset(LanceModel):
    sha256: str                   # content address = id
    kind: str                     # image | file | audio | video | pdf | …
    mime: str
    data: bytes                   # raw bytes (Blob v2 external-on-S3 when large; inline <16KiB here)
    byte_len: int


class Raw(LanceModel):
    """Ground-truth source conversations — the corpus (docs/in-flux.md §4). It is *source,
    never derived*: `traces.py` composes from it and the graph is rebuilt from it, but a graph
    rebuild never touches it. NOT embedded (no vector, no coords) — that's what distinguishes it
    from the turn-*nodes*, which are the embedded, positioned composition of these turns.
    One row per turn."""
    id: str                       # raw:<session>/<seq>  (zero-padded) — merge_insert key
    session: str                  # conversation id                     (BITMAP grouping)
    seq: int                      # turn index within the conversation
    role: str                     # user | assistant | tool | system | meta
    text: str                     # the message text, verbatim
    source: str                   # claude-code | chatgpt | codex | claude-web   (BITMAP)
    title: str                    # session title (denormalized; label for the picker)
    # full-fidelity corpus fields (from corpus/normalized; default "" so the older
    # dialogue-only ingest.py still validates):
    kind: str = ""                # message | response | thinking | tool_call | result | …
    ts: str = ""                  # message timestamp (ISO; content clock)
    project: str = ""             # conversation project (path), if derivable
    created: str = ""             # conversation created (ISO) — the real conversation clock
    is_subagent: bool = False     # a child thread (codex thread_spawn / claude-code sidecar), not the
    #                               user's own session — from the adapter's provenance (in-flux 1g)


class SessionCache(LanceModel):
    """A cached narrative BEAT — the expensive-intermediate tier between `raw` and the graph
    (docs/database-structure.md §5a, docs/in-flux.md §4). One row per beat (== per exchange).
    Non-graph, source-adjacent like `raw`: no vector, no coords, no edges — a graph rebuild never
    touches it. Composed from `raw`; read by the graph-build step instead of a signal.txt/times.json
    file pair. `text` + `ts` share a row (the old positional desync is gone), and (first_seq,last_seq)
    materializes the exchange boundary once. Invalidated by rebuild-on-mutation (a `raw` re-ingest or a
    recipe change), never by a graph experiment."""
    id: str                       # narr:<session>/<fingerprint>/<seq>  (zero-padded) — merge_insert key
    session: str                  # conversation id                                    (BITMAP)
    fingerprint: str              # the recipe that produced this beat — FK -> NarrativeRun (BITMAP)
    seq: int                      # beat index (== exchange index), ordering
    text: str                     # the play-by-play beat: past-tense account of this ONE exchange
    ts: str                       # the exchange's real wall-clock — carried here, so text + ts share a row
    first_seq: int                # the raw (session,seq) span this exchange covers — its boundary,
    last_seq: int                 #   materialized: the graph-build step finds this exchange's tool-call rows here


class NarrativeRun(LanceModel):
    """The RECIPE that produced a run's beats — one row per recipe (docs/database-structure.md §5a).
    `fingerprint` (a hash of every determining input) is the cache key and the FK the beats point at, so
    changing any knob caches a new run ALONGSIDE the old — automatic, complete invalidation, no
    hand-bumped version. The recipe is stored legibly and the `prompt` VERBATIM, so debugging a bad
    narrative is a lookup, not archaeology. Non-graph like `raw`."""
    fingerprint: str              # hash(model, mode, temp, prompt, view) — the RECIPE; BTREE key.
    #                               role & code_version are NOT in it (the distinct prompt separates
    #                               narrate vs rollup; code is provenance) — see in-flux.md §4.
    role: str = "narrate"         # narrate | rollup (DOFM combine prompt, §5b)          (BITMAP)
    model: str                    # e.g. qwen3.8-27b                                    (BITMAP)
    mode: str                     # lowthink | nothink | think                          (BITMAP)
    temp: float                   # sampling temperature
    view: str                     # signal | chat-light (narration only; "" for rollup) (BITMAP)
    prompt: str                   # the VERBATIM SYSTEM prompt used — the DB is the home of the prompt
    code_version: str             # provenance stamp (manual CODE_VERSION), NOT in the fingerprint
    created: str                  # when this recipe first ran (ISO)
    settings: Optional[str] = ""  # the task type's other settings as JSON, sorted keys, no spaces
    #                               ({"normalize":false,"width":2048} for the embedder); "" where there are
    #                               none. Joined onto the key only when not empty, so older keys are unchanged.
    #                               Nullable so a writer that predates it (add_recipe) still appends.


class Jobs(LanceModel):
    """A unit of pipeline work — narration / ingest / distill — recorded so the Graph Manager tab can
    show what's being processed and what's finished (docs/in-flux.md §4 · 1c-3). Non-graph, source-
    adjacent like `raw`. One row per run; the op that does the work writes it (running → done/failed)."""
    id: str                       # job:<uuid>                                       — merge_insert key
    kind: str                     # narrate | ingest | distill | …  (the pipeline step)   (BITMAP)
    session: str                  # the session it operates on ("" if N/A)                (BITMAP)
    fingerprint: str              # the recipe (narration), else ""                       (BITMAP)
    status: str                   # pending | running | done | failed                     (BITMAP)
    detail: str                   # progress / result ("55 beats") or an error message
    started: str                  # ISO
    finished: str                 # ISO ("" while pending/running)
    # Liveness handle — so `running` can be VERIFIED, not trusted. A killed worker can't write its own
    # `failed`, so a reader checks whether the worker still exists instead of believing the flag. `host`
    # scopes the pid (a pid means nothing off its own machine); `token` (a per-run stamp) defeats pid
    # reuse — the same recycled pid on a new run gets a new token. The concrete id model is swappable
    # (in-flux §4 → Concurrency); PID is just today's cheapest checkable id.
    host: str = ""                # worker hostname (where the pid lives)
    pid: int = 0                  # worker OS process id (0 = not recorded)
    token: str = ""               # per-run stamp (reuse guard); "" = not recorded


# ---- DOFM: the depth-of-field memory pyramid (dofm.md; docs/database-structure.md §5b/§5c) ----
class DigestRun(LanceModel):           # one row per RUN — a distinct chain of analysis of a conversation
    """A run is an identity, nothing more: which conversation, over which rank0 narration, when. It does
    NOT carry the rollup recipe — that varies per tile and each tile owns its own `rollup_fp`. The run
    exists so a whole pyramid is one thing you can reference (`WHERE run_id = …`) and so different chains
    of analysis over the same beats coexist. See docs/in-flux.md §4 (runs + tile identity)."""
    run_id: str        # unique id for this build/chain (BTREE) — merge_insert key; tiles FK to it
    session: str       # the conversation this run analyzes                         (BITMAP)
    narration_fp: str  # the specific rank0 narration this chain sits on — proxy for its beat set (BITMAP)
    #                    (resolves in session_cache: WHERE session AND fingerprint=narration_fp)
    created: str       # ISO


class NarrativeSummary(LanceModel):    # one row per LOD TILE (rank >= 1; rank 0 == session_cache beats)
    id: str            # OPAQUE hash of (run_id, rank, seq) (BTREE) — merge_insert key; not parsed, just
    #                    looked up. Recipe is NOT in the id — a tile is addressed by its position in a run.
    session: str       # conversation id                                          (BITMAP)
    run_id: str        # the run this tile belongs to — FK -> digest_run           (BITMAP)
    narration_fp: str  # legacy/back-compat (old stacks embed it in the id); "" on run-scoped rows (BITMAP)
    rollup_fp: str     # the ONE combine recipe that built THIS tile — FK -> narrative_run; varies by rank
    #                    within a run (the per-rank size split lives here, not in a profile)   (BITMAP)
    rank: int          # LOD tier — beats/tile: 4 | 16 | 64 | 256 | …             (BITMAP)
    seq: int           # tile index within its rank (aligned: covers beats [seq*rank, (seq+1)*rank))
    lo: int            # first beat (session_cache seq) this tile covers
    hi: int            # last beat covered — the tile's range
    text: str          # the tile's summary (built WITH history — dofm.md v2)
    children: list[str]  # exact child ids this tile was built from — the LINK is the structure (read by
    #                      drill-down; positions are also derivable, but a position can hold >1 run's row)
    ts: str            # when built (ISO)


class EmbedRun(LanceModel):            # one row per EMBEDDING recipe — which embedder/config made a vector
    embed_fp: str      # hash(model, dim, max_model_len, normalize, version)  (BTREE) — key
    model: str         # e.g. Qwen/Qwen3-VL-Embedding-2B (llm2vec = a different recipe)  (BITMAP)
    dim: int           # vector dimension (2048 for Qwen3-VL)
    max_model_len: int # served context at embed time (131072 now; was 16384) — part of the identity
    normalize: bool    # L2-normalized vectors?
    endpoint: str      # host:port served from (e.g. 127.0.0.1:8706) — provenance, not identity
    version: str       # manual bump if the embedding / preprocessing code changes
    created: str       # ISO


class NodeEmbedding(LanceModel):       # one row per (node, embed recipe) — vectors coexist across embedders
    id: str            # emb:<node_id>/<embed_fp>   (BTREE) — merge_insert key
    node_id: str       # the beat / summary node embedded (FK -> session_cache | narrative_summary) (BITMAP)
    embed_fp: str      # which embed recipe produced this vector — FK -> embed_run  (BITMAP)
    vector: Vector(QWEN_VL_DIM)  # the embedding (dim fixed per this table's recipe family; Qwen3-VL=2048)
    ts: str            # ISO


class ParseError(LanceModel):          # one row per CONFIRMED bad model output — the basis for later error study
    """A model output the pipeline judged unusable (today: a tile that is the model's drafting, not a
    summary — `dofm.tile_leak` raised and the verify call confirmed). Everything needed to reconstruct
    the call is on the row: the recipe (`rollup_fp` -> `narrative_run` has the verbatim prompt + knobs),
    the position (`run_id`/`rank`/`seq`/`lo`/`hi`, `children`), the sampling knobs actually used on that
    attempt, the cheap signal and the model's verdict, and the offending text verbatim."""
    id: str            # err:<tile_id>/<attempt>/<ts>
    ts: str            # when recorded (ISO)
    kind: str          # what kind of parse error — "tile_leak" today            (BITMAP)
    stage: str         # where it was caught — "build" | "lint"                  (BITMAP)
    session: str       # conversation id                                          (BITMAP)
    run_id: str        # the run the tile belongs to — FK -> digest_run           (BITMAP)
    narration_fp: str  # the beat recipe under the run
    rollup_fp: str     # the tile recipe that produced this output — FK -> narrative_run (BITMAP)
    model: str
    rank: int
    seq: int
    lo: int
    hi: int
    tile_id: str       # the narrative_summary id this output was / would have been stored under
    children: list[str]  # exact child ids the call summarized (content); history is the run's grounding cover
    attempt: int       # 0 = the original call, 1.. = rebuild attempts
    thinking_budget: int
    max_tokens: int
    signal: str        # the cheap check's reason
    verdict: str       # the verify call's raw answer
    text: str          # the offending output, verbatim
    outcome: str       # "cleared" (cheap check raised, model said SUMMARY — the check's false positive; tile kept)
                       #   | "rebuilt" (a later attempt passed) | "kept_bad" (all attempts failed; last one stored)
                       #   | "recorded" (lint, left in place) | "purged" (lint --purge)
    code_version: str


class SessionSummary(LanceModel):      # one row per SESSION — a title + one sentence, made lazily from the
    """top of the pyramid. Keyed by the top tile it was made from: when the digester writes or rebuilds the
    highest-rank tile the stored `top_tile_id` no longer matches and the next `summarize` regenerates.
    Consumers (api /sessions, reports, the viz session list) show these instead of the session id."""
    session: str       # conversation id — merge_insert key                          (BTREE)
    run_id: str        # the run whose top tile this was made from
    title: str         # a few words
    sentence: str      # one sentence
    top_tile_id: str   # narrative_summary.id of the tile summarized ("beat:<seq>" when no tile exists yet)
    top_rank: int      # that tile's rank (0 when made from a beat)
    model: str         # which model wrote it
    created: str       # ISO
    top_text_hash: Optional[str] = None   # hash of the text it was made from (title_generator.text_hash)
