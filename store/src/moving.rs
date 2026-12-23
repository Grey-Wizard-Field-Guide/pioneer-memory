//! Store migration: moves a plain-bucket store's tables into a table-bucket store in the
//! vector-map schema.
//!
//! The block tables — `nodes`, `edges`, `node_embedding`, `session_cache`, `narrative_summary` — go through
//! the Hot Buffer: [`load`] writes every node of the old store as one ready instance (its vector, its block,
//! the edges it carries), and one flush lands them home. The other tables are copied once, row for
//! row, by [`copy`]. [`count`] says what will move before anything moves; [`create_indexes`] creates the
//! table indexes once; [`check`] reads the result at the flush's version; [`carry_back`] is the way back.
//!
//! Row-by-row migration rules:
//! - one beat per position, the narration rule's choice; `narr:<session>/<fp>/<seq>` becomes
//!   `narration:<session>/<seq>`, and every id naming a beat (children, nodes, edges, summaries' top ids,
//!   `parse_error`) is renamed alike; a summary's made-up `beat:<n>` names the beat at `n`, or is named in
//!   the report and left, never guessed;
//! - `run`, `read`, `minted_by` out of `meta` into `run_id` and `read_by`; an object this run's reading
//!   edges leave gets the run's read receipt too (the live reader reads the receipt only);
//! - one map row per node: a block's vector from its `node_embedding` row, any other node's own; carried
//!   vectors are `current`;
//! - a block's status from its text; a missed block carries the canonical failure reason for its case and
//!   no vector (any prior vector is dropped); a passing block with no vector gets one from the embedding task type;
//! - a block with no node gets its node, as narrate makes it; a block with no structural link gets the
//!   links narrate gives it (`next` from the block before at its rank, `parent_of` to a tile's children);
//! - an edge repeating another (by its ends and relation, or by its id) is written once;
//! - `embed_run`'s row goes into `narrative_run` as a setup record; a run naming nothing is dropped.
//!
//! The old store is only read. Nothing here names a model, a width tied to a model, or a fingerprint.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int64Array, ListArray, RecordBatch,
    RecordBatchIterator, RecordBatchReader, StringArray,
};
use arrow_schema::{DataType, SchemaRef};
use futures::future::BoxFuture;
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use serde_json::{json, Map, Value};

use crate::hot_buffer::{
    write_instances, BeatRecord, Block, EdgeRecord, Instance, Provenance, TileRecord, FLUSH_LOG,
};
use crate::reads::{Ints, Strs};
use crate::{
    open_table, resolve, status_of, store_err, BeatRow, Embedding, Error, Modality, NodeRecord, ObjectKind, Status,
    Store, StoreVersion, VectorStatus, NARRATIVE_SUMMARY, NODES, NODE_EMBEDDING, SESSION_CACHE,
};

// ---- the interface -------------------------------------------------------------------------------

/// How a load runs.
#[derive(Clone, Debug)]
pub struct MoveOptions {
    /// Instances per `write_instances` call.
    pub chunk: usize,
    /// The most texts the embedder may be asked for.
    pub embed_cap: usize,
    /// The embedding task type's label: the map's column, every node's `default_embedding`.
    pub label: String,
    /// The key of the embedding task type's setup now: a vector made on the way records it.
    pub embedder_setup: String,
    /// Who writes: the provenance of every instance.
    pub writer: String,
}

/// The embedding task type, as the caller reaches it: vectors for texts, in order, counted by the caller.
pub trait TextEmbedder: Send + Sync {
    fn embed(&self, texts: Vec<String>) -> BoxFuture<'_, Result<Vec<Vec<f32>>, String>>;
}

/// What [`count`] finds.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct MoveCount {
    /// Rows per old table.
    pub rows: BTreeMap<String, u64>,
    pub beats_passing: u64,
    pub beats_missed: u64,
    pub tiles_passing: u64,
    pub tiles_missed: u64,
    /// Missed blocks by their reason.
    pub missed_reasons: BTreeMap<String, u64>,
    /// Positions holding more than one beat: the rows the narration rule does not choose.
    pub beats_not_chosen: u64,
    /// Passing beats and tiles with no vector: the embedder calls (texts) `load` will make.
    pub beats_without_vector: u64,
    pub tiles_without_vector: u64,
    /// Missed blocks that carry a vector today (dropped).
    pub missed_with_vector: u64,
    /// Blocks with no node today (their node is made).
    pub beats_without_node: u64,
    pub tiles_without_node: u64,
    /// Nodes naming a block the store no longer holds (dropped, with their edges).
    pub nodes_without_block: Vec<String>,
    /// Ids to map: beat ids in today's shape, children naming them, summaries' `beat:<n>` and `narr:` top ids.
    pub beat_ids_to_map: u64,
    pub children_to_map: u64,
    pub top_ids_to_map: u64,
    /// Summaries' top ids that name no beat or tile, each named, left as they are.
    pub top_ids_unmappable: Vec<String>,
    /// Edges written once: repeats by ends and relation, and repeats of an id.
    pub edges_repeated: u64,
    pub edge_ids_repeated: u64,
    /// Repeated statements: edges the source store holds in more than one row, and their row count.
    pub repeated_statements: u64,
    pub repeated_rows: u64,
    /// Their rows whose conversation's block (at the row's time) is found: exactly a beat, exactly a tile,
    /// by a beat's span; and not found (each named).
    pub mentions_at_a_beat: u64,
    pub mentions_at_a_tile: u64,
    pub mentions_by_span: u64,
    pub mentions_without_block: Vec<String>,
    /// Rows whose source is itself a block: the block is the mention.
    pub mentions_from_a_block: u64,
    /// Distinct (conversation, statement) mentions; the block links already there; the grounds links made.
    pub mentions_distinct: u64,
    pub mention_links_kept: u64,
    pub mention_links_made: u64,
    /// Edges with an end that is no node (left out, each named).
    pub edges_dangling: Vec<String>,
    /// Structural links narrate would have written and today's store lacks (made).
    pub links_to_make: u64,
    /// Read receipts given from this run's reading edges.
    pub receipts_from_edges: u64,
    /// Runs that name nothing (no beat of their session, no tile of their own): dropped.
    pub empty_runs: Vec<String>,
    /// The instances `load` writes, and the edges they carry.
    pub instances: u64,
    pub edges_carried: u64,
    /// The embedder texts `load` will send.
    pub embed_texts: u64,
}

/// What [`load`] did.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct LoadReport {
    pub count: MoveCount,
    pub instances_written: u64,
    pub writes: u64,
    pub embedded: u64,
    pub embed_requests: u64,
    pub buffer_version: u64,
}

/// What [`copy`] or [`carry_back`] did, per table: rows read, rows written, and what was left out and why.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CopyReport {
    pub tables: BTreeMap<String, (u64, u64)>,
    pub left_out: Vec<String>,
}

/// What [`check`] counts, at a version: every count 0 when the move is whole.
#[derive(Clone, Debug, Default, serde::Serialize, PartialEq, Eq)]
pub struct MoveCheck {
    pub block_nodes_without_node_row: u64,
    pub passing_blocks_without_vector: u64,
    pub missed_blocks_with_vector: u64,
    pub missed_blocks_without_reason: u64,
    pub blocks_missing_a_link: u64,
    pub ids_holding_a_fingerprint: u64,
    /// For the report: the rows per table at the version.
    pub rows: BTreeMap<String, u64>,
}

impl MoveCheck {
    pub fn whole(&self) -> bool {
        self.block_nodes_without_node_row == 0
            && self.passing_blocks_without_vector == 0
            && self.missed_blocks_with_vector == 0
            && self.missed_blocks_without_reason == 0
            && self.blocks_missing_a_link == 0
            && self.ids_holding_a_fingerprint == 0
    }
}

// ---- reading the old store (plain; only read) ------------------------------------------------------

async fn scan(store: &Store, table: &str, columns: Option<&[&str]>, mut each: impl FnMut(&RecordBatch)) -> Result<(), Error> {
    let tbl = store.open_read(table).await?;
    let mut q = tbl.query().limit(i32::MAX as usize);
    if let Some(c) = columns {
        q = q.select(Select::Columns(c.iter().map(|s| s.to_string()).collect()));
    }
    let mut stream = q.execute().await.map_err(|e| Error::Store(format!("{table}: {e}")))?;
    while let Some(b) = stream.try_next().await.map_err(|e| Error::Store(format!("{table}: {e}")))? {
        each(&b);
    }
    Ok(())
}

fn floats(b: &RecordBatch, name: &str) -> Vec<Option<Vec<f32>>> {
    let Some(c) = b.column_by_name(name).and_then(|c| c.as_any().downcast_ref::<FixedSizeListArray>().cloned()) else {
        return vec![None; b.num_rows()];
    };
    (0..b.num_rows())
        .map(|i| {
            (!c.is_null(i)).then(|| c.value(i).as_any().downcast_ref::<Float32Array>().map(|a| a.values().to_vec()).unwrap_or_default())
        })
        .collect()
}

fn f64s(b: &RecordBatch, name: &str) -> impl Fn(usize) -> f64 {
    let c = b.column_by_name(name).and_then(|c| c.as_any().downcast_ref::<Float64Array>().cloned());
    move |i| c.as_ref().map(|c| if c.is_null(i) { 0.0 } else { c.value(i) }).unwrap_or(0.0)
}

fn lists(b: &RecordBatch, name: &str) -> Vec<Vec<String>> {
    let Some(c) = b.column_by_name(name).and_then(|c| c.as_any().downcast_ref::<ListArray>().cloned()) else {
        return vec![Vec::new(); b.num_rows()];
    };
    (0..b.num_rows())
        .map(|i| {
            if c.is_null(i) {
                return Vec::new();
            }
            let v = c.value(i);
            let a = v.as_any().downcast_ref::<StringArray>().cloned();
            a.map(|a| (0..a.len()).map(|j| a.value(j).to_string()).collect()).unwrap_or_default()
        })
        .collect()
}

#[derive(Clone, Debug)]
struct OldNode {
    id: String,
    category: String,
    modality: String,
    text: String,
    title: String,
    asset_ref: String,
    project: String,
    ts_first: String,
    ts_last: String,
    meta: String,
    xyz: [f64; 5],
}

#[derive(Clone, Debug)]
struct OldTile {
    row: crate::TileRow,
    children: Vec<String>,
}

/// Everything the load reads of the old store. Vectors are read with it.
struct Old {
    rows: BTreeMap<String, u64>,
    made_at: HashMap<String, String>,
    runs: Vec<(String, String, String, String)>,
    beats: Vec<BeatRow>,
    tiles: Vec<OldTile>,
    nodes: Vec<OldNode>,
    node_vectors: HashMap<String, Vec<f32>>,
    map: HashMap<String, Vec<f32>>,
    edges: Vec<EdgeRecord>,
    /// (tile_id, kind, outcome, signal)
    parse_errors: Vec<(String, String, String, String)>,
    /// session -> top_tile_id
    tops: Vec<(String, String)>,
    embed_fp: Option<String>,
}

async fn read_old(old: &Store, with_vectors: bool) -> Result<Old, Error> {
    let mut rows = BTreeMap::new();
    for t in [
        "nodes", "edges", "node_embedding", "session_cache", "narrative_summary", "digest_run", "session_summary",
        "narrative_run", "embed_run", "raw", "jobs", "session_stats", "assets", "parse_error",
    ] {
        let n = match old.open_read(t).await {
            Ok(tbl) => tbl.count_rows(None).await.map_err(store_err)? as u64,
            Err(_) => 0,
        };
        rows.insert(t.to_string(), n);
    }
    let mut made_at = HashMap::new();
    scan(old, "narrative_run", Some(&["fingerprint", "created"]), |b| {
        let (f, c) = (Strs::of(b, "fingerprint"), Strs::of(b, "created"));
        for i in 0..b.num_rows() {
            made_at.insert(f.get(i).to_string(), c.get(i).to_string());
        }
    })
    .await?;
    let mut embed_fp = None;
    if rows["embed_run"] > 0 {
        scan(old, "embed_run", Some(&["embed_fp", "created"]), |b| {
            let f = Strs::of(b, "embed_fp");
            for i in 0..b.num_rows() {
                embed_fp = Some(f.get(i).to_string());
            }
        })
        .await?;
    }
    let mut runs = Vec::new();
    scan(old, "digest_run", None, |b| {
        let s = |n| Strs::of(b, n);
        for i in 0..b.num_rows() {
            runs.push((s("run_id").get(i).into(), s("session").get(i).into(), s("narration_fp").get(i).into(), s("created").get(i).into()));
        }
    })
    .await?;
    let mut beats = Vec::new();
    scan(old, SESSION_CACHE, None, |b| {
        let s = |n| Strs::of(b, n);
        let n = |c| Ints::of(b, c);
        for i in 0..b.num_rows() {
            beats.push(BeatRow {
                id: s("id").get(i).into(),
                session: s("session").get(i).into(),
                fingerprint: s("fingerprint").get(i).into(),
                seq: n("seq").get(i),
                text: s("text").get(i).into(),
                ts: s("ts").get(i).into(),
                first_seq: n("first_seq").get(i),
                last_seq: n("last_seq").get(i),
            });
        }
    })
    .await?;
    let mut tiles = Vec::new();
    scan(old, NARRATIVE_SUMMARY, None, |b| {
        let s = |n| Strs::of(b, n);
        let n = |c| Ints::of(b, c);
        let kids = lists(b, "children");
        for i in 0..b.num_rows() {
            tiles.push(OldTile {
                row: crate::TileRow {
                    id: s("id").get(i).into(),
                    session: s("session").get(i).into(),
                    run_id: s("run_id").get(i).into(),
                    narration_fp: s("narration_fp").get(i).into(),
                    rollup_fp: s("rollup_fp").get(i).into(),
                    rank: n("rank").get(i),
                    seq: n("seq").get(i),
                    lo: n("lo").get(i),
                    hi: n("hi").get(i),
                    text: s("text").get(i).into(),
                    ts: s("ts").get(i).into(),
                },
                children: kids[i].clone(),
            });
        }
    })
    .await?;
    let mut nodes = Vec::new();
    let mut node_vectors = HashMap::new();
    let cols: Vec<&str> = if with_vectors {
        vec!["id", "category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta", "x", "y", "x3", "y3", "z3", "vector"]
    } else {
        vec!["id", "category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta", "x", "y", "x3", "y3", "z3"]
    };
    let mut null_vectors: HashSet<String> = HashSet::new();
    scan(old, NODES, Some(&cols), |b| {
        let s = |n| Strs::of(b, n);
        let v = if with_vectors { floats(b, "vector") } else { vec![None; b.num_rows()] };
        let (x, y, x3, y3, z3) = (f64s(b, "x"), f64s(b, "y"), f64s(b, "x3"), f64s(b, "y3"), f64s(b, "z3"));
        for i in 0..b.num_rows() {
            let id = s("id").get(i).to_string();
            if let Some(vec) = &v[i] {
                node_vectors.insert(id.clone(), vec.clone());
            }
            nodes.push(OldNode {
                id,
                category: s("category").get(i).into(),
                modality: s("modality").get(i).into(),
                text: s("text").get(i).into(),
                title: s("title").get(i).into(),
                asset_ref: s("asset_ref").get(i).into(),
                project: s("project").get(i).into(),
                ts_first: s("ts_first").get(i).into(),
                ts_last: s("ts_last").get(i).into(),
                meta: s("meta").get(i).into(),
                xyz: [x(i), y(i), x3(i), y3(i), z3(i)],
            });
        }
    })
    .await?;
    if !with_vectors {
        // which nodes have no vector: counted without reading the vectors
        let tbl = old.open_read(NODES).await?;
        let b: Vec<RecordBatch> = tbl
            .query()
            .only_if("vector IS NULL")
            .select(Select::Columns(vec!["id".into()]))
            .limit(i32::MAX as usize)
            .execute()
            .await
            .map_err(store_err)?
            .try_collect()
            .await
            .map_err(store_err)?;
        for b in &b {
            let id = Strs::of(b, "id");
            for i in 0..b.num_rows() {
                null_vectors.insert(id.get(i).to_string());
            }
        }
        for n in &nodes {
            if !null_vectors.contains(&n.id) {
                node_vectors.insert(n.id.clone(), Vec::new()); // present; not read
            }
        }
    }
    let mut map = HashMap::new();
    let fp_now = embed_fp.clone();
    let mcols: Vec<&str> = if with_vectors { vec!["node_id", "embed_fp", "vector"] } else { vec!["node_id", "embed_fp"] };
    scan(old, NODE_EMBEDDING, Some(&mcols), |b| {
        let (n, f) = (Strs::of(b, "node_id"), Strs::of(b, "embed_fp"));
        let v = if with_vectors { floats(b, "vector") } else { vec![Some(Vec::new()); b.num_rows()] };
        for i in 0..b.num_rows() {
            // the vector made under today's recipe; a store with no embed_run takes any
            if fp_now.as_deref().map(|fp| fp == f.get(i)).unwrap_or(true) {
                if let Some(vec) = &v[i] {
                    map.insert(n.get(i).to_string(), vec.clone());
                }
            }
        }
    })
    .await?;
    let mut edges = Vec::new();
    scan(old, "edges", None, |b| {
        let s = |n| Strs::of(b, n);
        let (va, ho, ce) = (f64s(b, "valence"), f64s(b, "hot"), f64s(b, "central"));
        for i in 0..b.num_rows() {
            edges.push(EdgeRecord {
                id: s("id").get(i).into(),
                src: s("src").get(i).into(),
                dst: s("dst").get(i).into(),
                relation: s("relation").get(i).into(),
                valence: va(i),
                hot: ho(i),
                central: ce(i),
                ts: s("ts").get(i).into(),
                source_session: s("source_session").get(i).into(),
                meta: None,
            });
        }
    })
    .await?;
    let mut parse_errors = Vec::new();
    if rows["parse_error"] > 0 {
        scan(old, "parse_error", Some(&["tile_id", "kind", "outcome", "signal"]), |b| {
            let s = |n| Strs::of(b, n);
            for i in 0..b.num_rows() {
                parse_errors.push((s("tile_id").get(i).into(), s("kind").get(i).into(), s("outcome").get(i).into(), s("signal").get(i).into()));
            }
        })
        .await?;
    }
    let mut tops = Vec::new();
    scan(old, "session_summary", Some(&["session", "top_tile_id"]), |b| {
        let (s, t) = (Strs::of(b, "session"), Strs::of(b, "top_tile_id"));
        for i in 0..b.num_rows() {
            tops.push((s.get(i).to_string(), t.get(i).to_string()));
        }
    })
    .await?;
    Ok(Old { rows, made_at, runs, beats, tiles, nodes, node_vectors, map, edges, parse_errors, tops, embed_fp })
}

// ---- ids ------------------------------------------------------------------------------------------

/// Today's beat id `narr:<session>/<fingerprint>/<seq>`, read from the right.
fn parse_beat(id: &str) -> Option<(String, String, i64)> {
    let rest = id.strip_prefix("narr:")?;
    let (head, seq) = rest.rsplit_once('/')?;
    let (session, fp) = head.rsplit_once('/')?;
    Some((session.to_string(), fp.to_string(), seq.parse().ok()?))
}

pub fn beat_id(session: &str, seq: i64) -> String {
    format!("narration:{session}/{seq:06}")
}

/// A beat id in today's shape rewritten to the new; any other id unchanged.
pub fn rename_block(id: &str) -> String {
    match parse_beat(id) {
        Some((s, _, n)) => beat_id(&s, n),
        None => id.to_string(),
    }
}

/// A node id naming a beat rewritten as the block is.
pub fn rename_node(id: &str) -> String {
    match id.strip_prefix("object:") {
        Some(b) if b.starts_with("narr:") => format!("object:{}", rename_block(b)),
        _ => id.to_string(),
    }
}

/// A missed block's canonical failure reason; `None` for a passing block.
fn reason_for(text: &str, errors: &[&(String, String, String, String)]) -> (Status, Option<String>) {
    let leak = errors.iter().filter(|e| e.1 == "tile_leak" && e.2 == "kept_bad").map(|e| e.3.clone()).next();
    if let Some(signal) = leak {
        return (Status::Missed, Some(format!("leak survived its rebuilds: {signal}")));
    }
    if status_of(text) == Status::Passing {
        return (Status::Passing, None);
    }
    let t = text.trim();
    let reason = if t == crate::INTERRUPTED {
        "interrupted — nothing to narrate".to_string()
    } else if t == crate::GAP {
        let signal = errors.iter().filter(|e| e.1 == "beat_failed" || e.1 == "tile_failed").map(|e| e.3.clone()).next();
        format!("model call failed: {}", signal.unwrap_or_else(|| "not recorded".into()))
    } else {
        "empty model answer".to_string()
    };
    (Status::Missed, Some(reason))
}

fn cosine(a: Option<&Vec<f32>>, b: Option<&Vec<f32>>) -> f64 {
    let (Some(a), Some(b)) = (a, b) else { return 0.0 };
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += *x as f64 * *y as f64;
        na += *x as f64 * *x as f64;
        nb += *y as f64 * *y as f64;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        d / (na.sqrt() * nb.sqrt())
    }
}

// ---- the plan: today's rows in the new shape, as instances ------------------------------------------

struct Plan {
    count: MoveCount,
    instances: Vec<Instance>,
    /// instance index -> the text to embed, for a passing block with no vector
    to_embed: Vec<(usize, String)>,
}

fn plan(old: Old, opts: &MoveOptions) -> Plan {
    let mut c = MoveCount { rows: old.rows.clone(), ..Default::default() };
    let label = opts.label.clone();

    // Runs: the newest of a session, matching by fingerprint first
    let mut runs_of: HashMap<String, Vec<&(String, String, String, String)>> = HashMap::new();
    for r in &old.runs {
        runs_of.entry(r.1.clone()).or_default().push(r);
    }
    let newest = |rs: &[&(String, String, String, String)]| rs.iter().max_by_key(|r| r.3.clone()).map(|r| r.0.clone());

    // beats: one per position
    let mut by_pos: BTreeMap<(String, i64), Vec<BeatRow>> = BTreeMap::new();
    for b in old.beats {
        if b.id.starts_with("narr:") {
            c.beat_ids_to_map += 1;
        }
        by_pos.entry((b.session.clone(), b.seq)).or_default().push(b);
    }
    let mut errors_of: HashMap<String, Vec<&(String, String, String, String)>> = HashMap::new();
    for e in &old.parse_errors {
        errors_of.entry(rename_block(&e.0)).or_default().push(e);
    }
    struct B {
        old_id: String,
        rec: Block,
        status: Status,
        reason: Option<String>,
        run: Option<String>,
        session: String,
        rank: i64,
        seq: i64,
        ts: String,
    }
    let mut blocks: Vec<B> = Vec::new();
    for ((session, seq), rows) in by_pos {
        c.beats_not_chosen += rows.len() as u64 - 1;
        let pick = resolve(rows, &old.made_at).expect("a position with rows").row;
        let session_runs = runs_of.get(&session).cloned().unwrap_or_default();
        let by_fp: Vec<&(String, String, String, String)> = session_runs.iter().copied().filter(|r| r.2 == pick.fingerprint).collect();
        let run = if by_fp.is_empty() { newest(&session_runs) } else { newest(&by_fp) };
        let id = beat_id(&session, seq);
        let errs = errors_of.get(&id).cloned().unwrap_or_default();
        let (status, reason) = reason_for(&pick.text, &errs);
        blocks.push(B {
            old_id: pick.id.clone(),
            rec: Block::Beat(BeatRecord {
                id,
                session: session.clone(),
                fingerprint: pick.fingerprint.clone(),
                seq,
                text: pick.text.clone(),
                ts: pick.ts.clone(),
                first_seq: pick.first_seq,
                last_seq: pick.last_seq,
                run_id: run.clone(),
            }),
            status,
            reason,
            run,
            session,
            rank: 0,
            seq,
            ts: pick.ts,
        });
    }
    let mut seen_tile = HashSet::new();
    for t in old.tiles {
        if !seen_tile.insert(t.row.id.clone()) {
            continue;
        }
        let kids: Vec<String> = {
            let mut seen = HashSet::new();
            t.children
                .iter()
                .map(|k| {
                    if k.starts_with("narr:") {
                        c.children_to_map += 1;
                    }
                    rename_block(k)
                })
                .filter(|k| seen.insert(k.clone()))
                .collect()
        };
        let errs = errors_of.get(&t.row.id).cloned().unwrap_or_default();
        let (status, reason) = reason_for(&t.row.text, &errs);
        blocks.push(B {
            old_id: t.row.id.clone(),
            rec: Block::Tile(TileRecord {
                id: t.row.id.clone(),
                session: t.row.session.clone(),
                narration_fp: t.row.narration_fp.clone(),
                rollup_fp: t.row.rollup_fp.clone(),
                rank: t.row.rank,
                seq: t.row.seq,
                lo: t.row.lo,
                hi: t.row.hi,
                text: t.row.text.clone(),
                children: kids,
                ts: t.row.ts.clone(),
                run_id: t.row.run_id.clone(),
            }),
            status,
            reason,
            run: Some(t.row.run_id.clone()),
            session: t.row.session.clone(),
            rank: t.row.rank,
            seq: t.row.seq,
            ts: t.row.ts,
        });
    }
    for b in &blocks {
        let beat = b.rank == 0;
        match (b.status, beat) {
            (Status::Passing, true) => c.beats_passing += 1,
            (Status::Missed, true) => c.beats_missed += 1,
            (Status::Passing, false) => c.tiles_passing += 1,
            (Status::Missed, false) => c.tiles_missed += 1,
        }
        if let Some(r) = &b.reason {
            let key = r.split(':').next().unwrap_or(r).to_string();
            *c.missed_reasons.entry(key).or_insert(0) += 1;
        }
    }
    let block_ids: HashMap<String, usize> = blocks.iter().enumerate().map(|(i, b)| (block_id_of(&b.rec).to_string(), i)).collect();
    let chosen_old: HashSet<String> = blocks.iter().map(|b| b.old_id.clone()).collect();

    // summaries' top ids
    for (session, top) in &old.tops {
        let new = match top.strip_prefix("beat:").and_then(|n| n.parse::<i64>().ok()) {
            Some(n) => {
                c.top_ids_to_map += 1;
                beat_id(session, n)
            }
            None => {
                if top.starts_with("narr:") {
                    c.top_ids_to_map += 1;
                }
                rename_block(top)
            }
        };
        if !block_ids.contains_key(&new) {
            c.top_ids_unmappable.push(format!("{session}: {top} (no beat or tile {new})"));
        }
    }
    // runs naming nothing
    let sessions_with_beats: HashSet<&str> = blocks.iter().filter(|b| b.rank == 0).map(|b| b.session.as_str()).collect();
    let runs_with_tiles: HashSet<&str> = blocks.iter().filter(|b| b.rank > 0).filter_map(|b| b.run.as_deref()).collect();
    for r in &old.runs {
        if !sessions_with_beats.contains(r.1.as_str()) && !runs_with_tiles.contains(r.0.as_str()) {
            c.empty_runs.push(r.0.clone());
        }
    }

    // nodes
    let mut out: Vec<Instance> = Vec::new();
    let mut node_at: HashMap<String, usize> = HashMap::new();
    let mut vec_of: HashMap<String, Vec<f32>> = HashMap::new();
    let mut block_has_node: HashSet<String> = HashSet::new();
    let mut to_embed = Vec::new();
    for n in old.nodes {
        let block_old = n.id.strip_prefix("object:").filter(|b| b.starts_with("narr:") || b.starts_with("tile:")).map(str::to_string);
        if let Some(b) = &block_old {
            if b.starts_with("narr:") && !chosen_old.contains(b) {
                c.nodes_without_block.push(n.id.clone());
                continue;
            }
            if !block_ids.contains_key(&rename_block(b)) {
                c.nodes_without_block.push(n.id.clone());
                continue;
            }
        }
        let mut meta: Map<String, Value> = serde_json::from_str(&n.meta).unwrap_or_default();
        let take = |m: &mut Map<String, Value>, k: &str| m.remove(k).and_then(|v| v.as_str().map(str::to_string));
        let is_block = block_old.is_some();
        let run_id = if is_block { take(&mut meta, "run") } else { take(&mut meta, "minted_by") };
        let read_by = take(&mut meta, "read");
        let meta_text = serde_json::to_string(&meta).unwrap_or_else(|_| n.meta.clone());
        let id = rename_node(&n.id);
        let block_id = block_old.as_deref().map(rename_block);
        let modality = Modality::parse(&n.modality).unwrap_or(Modality::Text);
        let object_kind = match &block_old {
            Some(b) if b.starts_with("narr:") => Some(ObjectKind::Beat),
            Some(_) => Some(ObjectKind::Tile),
            None if n.category == "object" && !n.asset_ref.is_empty() => Some(ObjectKind::Document),
            None => None,
        };
        let (block, status, reason, run_id) = match &block_id {
            Some(bid) => {
                let b = &blocks[block_ids[bid]];
                block_has_node.insert(bid.clone());
                (Some(b.rec.clone()), b.status, b.reason.clone(), run_id.or_else(|| b.run.clone()))
            }
            None => (None, Status::Passing, None, run_id),
        };
        let vector = match &block_old {
            Some(b) => old.map.get(b).cloned().or_else(|| old.node_vectors.get(&n.id).cloned()),
            None => old.node_vectors.get(&n.id).cloned(),
        };
        let setup = match &block_old {
            Some(b) if old.map.contains_key(b) => old.embed_fp.clone(),
            _ => None,
        };
        let mut vectors = BTreeMap::new();
        if status == Status::Missed {
            if vector.is_some() {
                c.missed_with_vector += 1;
            }
        } else if let Some(v) = vector {
            vec_of.insert(id.clone(), v.clone());
            vectors.insert(label.clone(), Embedding { vector: v, setup, status: VectorStatus::Current });
        }
        let node = NodeRecord {
            id: id.clone(),
            category: n.category.clone(),
            modality,
            text: n.text,
            title: n.title,
            asset_ref: n.asset_ref,
            project: n.project,
            ts_first: n.ts_first,
            ts_last: n.ts_last,
            meta: meta_text,
            run_id,
            read_by,
            block_id,
            default_embedding: label.clone(),
            x: n.xyz[0],
            y: n.xyz[1],
            x3: n.xyz[2],
            y3: n.xyz[3],
            z3: n.xyz[4],
        };
        if status == Status::Passing && vectors.is_empty() {
            match &block {
                Some(Block::Beat(bb)) => {
                    c.beats_without_vector += 1;
                    to_embed.push((out.len(), bb.text.clone()));
                }
                Some(Block::Tile(tt)) => {
                    c.tiles_without_vector += 1;
                    to_embed.push((out.len(), tt.text.clone()));
                }
                None => {}
            }
        }
        node_at.insert(id.clone(), out.len());
        out.push(Instance {
            node,
            object_kind,
            vectors,
            block,
            edges: vec![],
            status,
            reason,
            ready: true,
            provenance: Provenance { task_type: "move".into(), setup: None, writer: opts.writer.clone() },
        });
    }
    // blocks with no node: their node, as narrate makes it
    for b in &blocks {
        let bid = block_id_of(&b.rec).to_string();
        if block_has_node.contains(&bid) {
            continue;
        }
        let (title, meta, kind, text) = match &b.rec {
            Block::Beat(x) => {
                c.beats_without_node += 1;
                let meta = json!({"rank": 0, "seq": x.seq, "lo": x.seq, "hi": x.seq, "first_seq": x.first_seq,
                                  "last_seq": x.last_seq, "recipe": x.fingerprint});
                (format!("beat {}", x.seq), meta, ObjectKind::Beat, x.text.clone())
            }
            Block::Tile(x) => {
                c.tiles_without_node += 1;
                let meta = json!({"rank": x.rank, "seq": x.seq, "lo": x.lo, "hi": x.hi, "recipe": x.rollup_fp});
                (format!("r{} tile {} (beats {}–{})", x.rank, x.seq, x.lo, x.hi), meta, ObjectKind::Tile, x.text.clone())
            }
        };
        let id = format!("object:{bid}");
        let mut vectors = BTreeMap::new();
        if b.status == Status::Passing {
            match old.map.get(&b.old_id) {
                Some(v) => {
                    vec_of.insert(id.clone(), v.clone());
                    vectors.insert(label.clone(), Embedding { vector: v.clone(), setup: old.embed_fp.clone(), status: VectorStatus::Current });
                }
                None => {
                    if b.rank == 0 {
                        c.beats_without_vector += 1;
                    } else {
                        c.tiles_without_vector += 1;
                    }
                    to_embed.push((out.len(), text.clone()));
                }
            }
        } else if old.map.contains_key(&b.old_id) {
            c.missed_with_vector += 1;
        }
        node_at.insert(id.clone(), out.len());
        out.push(Instance {
            node: NodeRecord {
                id,
                category: "object".into(),
                modality: Modality::Text,
                text,
                title,
                asset_ref: String::new(),
                project: b.session.clone(),
                ts_first: b.ts.clone(),
                ts_last: b.ts.clone(),
                meta: meta.to_string(),
                run_id: b.run.clone(),
                read_by: None,
                block_id: Some(bid),
                default_embedding: label.clone(),
                x: 0.0,
                y: 0.0,
                x3: 0.0,
                y3: 0.0,
                z3: 0.0,
            },
            object_kind: Some(kind),
            vectors,
            block: Some(b.rec.clone()),
            edges: vec![],
            status: b.status,
            reason: b.reason.clone(),
            ready: true,
            provenance: Provenance { task_type: "move".into(), setup: None, writer: opts.writer.clone() },
        });
    }

    // edges: ends renamed; one per (ends, relation) and one per id
    let mut seen: HashSet<(String, String, String)> = HashSet::new();
    let mut by_id: BTreeMap<String, EdgeRecord> = BTreeMap::new();
    // Every row of a statement, before repeats are deduplicated into one edge
    let mut statement_rows: HashMap<(String, String, String), Vec<(String, String)>> = HashMap::new();
    for e in &old.edges {
        statement_rows
            .entry((rename_node(&e.src), e.relation.clone(), rename_node(&e.dst)))
            .or_default()
            .push((e.ts.clone(), e.source_session.clone()));
    }
    for mut e in old.edges {
        let (src0, dst0) = (e.src.clone(), e.dst.clone());
        e.src = rename_node(&src0);
        e.dst = rename_node(&dst0);
        if e.id == format!("{src0}|{}|{dst0}", e.relation) && (e.src != src0 || e.dst != dst0) {
            e.id = format!("{}|{}|{}", e.src, e.relation, e.dst);
        }
        if !seen.insert((e.src.clone(), e.relation.clone(), e.dst.clone())) {
            c.edges_repeated += 1;
            continue;
        }
        match by_id.get(&e.id) {
            Some(have) => {
                c.edge_ids_repeated += 1;
                if e.ts > have.ts {
                    by_id.insert(e.id.clone(), e);
                }
            }
            None => {
                by_id.insert(e.id.clone(), e);
            }
        }
    }
    // the structural links narrate gives a block, where today's store lacks them
    let mut have_link: HashSet<(String, String, String)> = by_id.values().map(|e| (e.src.clone(), e.relation.clone(), e.dst.clone())).collect();
    let mut rows_of: BTreeMap<(String, i64), Vec<&B>> = BTreeMap::new();
    for b in &blocks {
        let key = if b.rank == 0 { b.session.clone() } else { b.run.clone().unwrap_or_default() };
        rows_of.entry((key, b.rank)).or_default().push(b);
    }
    let mut made: Vec<EdgeRecord> = Vec::new();
    let link = |src: &B, rel: &str, dst_id: &str, at: &B, vec_of: &HashMap<String, Vec<f32>>| -> EdgeRecord {
        let s = format!("object:{}", block_id_of(&src.rec));
        let d = format!("object:{dst_id}");
        EdgeRecord {
            id: format!("{s}|{rel}|{d}"),
            central: cosine(vec_of.get(&s), vec_of.get(&d)),
            src: s,
            dst: d,
            relation: rel.into(),
            valence: 1.0,
            hot: 1.0,
            ts: at.ts.clone(),
            source_session: format!("{}|{}/R{}", at.session, at.run.clone().unwrap_or_default(), at.rank),
            meta: None,
        }
    };
    for (_, mut rs) in rows_of {
        rs.sort_by_key(|b| b.seq);
        for w in rs.windows(2) {
            let (prev, cur) = (w[0], w[1]);
            let e = link(prev, "next", block_id_of(&cur.rec), cur, &vec_of);
            if have_link.insert((e.src.clone(), e.relation.clone(), e.dst.clone())) {
                made.push(e);
            }
        }
        for b in &rs {
            if let Block::Tile(t) = &b.rec {
                for k in &t.children {
                    if !block_ids.contains_key(k) {
                        continue;
                    }
                    let e = link(b, "parent_of", k, b, &vec_of);
                    if have_link.insert((e.src.clone(), e.relation.clone(), e.dst.clone())) {
                        made.push(e);
                    }
                }
            }
        }
    }
    c.links_to_make = made.len() as u64;
    for e in made {
        by_id.insert(e.id.clone(), e);
    }
    // A statement is written once; every mention becomes a link: each row of a repeated statement
    // is a mention by its conversation at its time, kept as a `grounds` link from that conversation's block
    // at that time to the statement's node (its source, or its target when the source is an author).
    let beat_at: HashMap<(&str, &str), String> = blocks
        .iter()
        .filter(|b| b.rank == 0)
        .map(|b| ((b.session.as_str(), b.ts.as_str()), format!("object:{}", block_id_of(&b.rec))))
        .collect();
    let tile_at: HashMap<(&str, &str), String> = blocks
        .iter()
        .filter(|b| b.rank > 0)
        .filter_map(|b| b.run.as_deref().map(|r| ((r, b.ts.as_str()), format!("object:{}", block_id_of(&b.rec)))))
        .collect();
    let mut beats_of: HashMap<&str, Vec<(&str, String)>> = HashMap::new();
    for b in blocks.iter().filter(|b| b.rank == 0) {
        beats_of.entry(b.session.as_str()).or_default().push((b.ts.as_str(), format!("object:{}", block_id_of(&b.rec))));
    }
    for v in beats_of.values_mut() {
        v.sort();
    }
    let linked: HashSet<(String, String)> = by_id
        .values()
        .filter(|e| e.relation == "grounds" || e.relation == "mentions")
        .map(|e| (e.src.clone(), e.dst.clone()))
        .collect();
    let is_block = |n: &str| n.starts_with("object:narration:") || n.starts_with("object:tile:");
    let mut mentions: HashSet<(String, String)> = HashSet::new();
    let mut kept: HashSet<(String, String)> = HashSet::new();
    let mut mention_links: BTreeMap<String, EdgeRecord> = BTreeMap::new();
    let mut groups: Vec<(&(String, String, String), &Vec<(String, String)>)> = statement_rows.iter().filter(|(_, v)| v.len() > 1).collect();
    groups.sort();
    for ((src, _rel, dst), rows) in groups {
        c.repeated_statements += 1;
        c.repeated_rows += rows.len() as u64;
        if is_block(src) {
            c.mentions_from_a_block += rows.len() as u64;
            continue;
        }
        let stmt = if src.starts_with("author:") { dst } else { src };
        for (ts, ss) in rows {
            let (conv, run) = ss.split_once('|').unwrap_or((ss.as_str(), ""));
            mentions.insert((conv.to_string(), stmt.clone()));
            let block = if let Some(b) = beat_at.get(&(conv, ts.as_str())) {
                c.mentions_at_a_beat += 1;
                b.clone()
            } else if let Some(b) = tile_at.get(&(run, ts.as_str())) {
                c.mentions_at_a_tile += 1;
                b.clone()
            } else {
                let bs = beats_of.get(conv).cloned().unwrap_or_default();
                match bs.iter().rev().find(|(t, _)| *t <= ts.as_str()) {
                    Some((_, b)) => {
                        c.mentions_by_span += 1;
                        b.clone()
                    }
                    None => {
                        c.mentions_without_block.push(format!("{src}|{_rel}|{dst} at {ts} ({ss})"));
                        continue;
                    }
                }
            };
            if !node_at.contains_key(&block) || !node_at.contains_key(stmt) {
                c.mentions_without_block.push(format!("{src}|{_rel}|{dst} at {ts}: {block} or {stmt} is no node"));
                continue;
            }
            if linked.contains(&(block.clone(), stmt.clone())) {
                kept.insert((block, stmt.clone()));
                continue;
            }
            let id = format!("{block}|grounds|{stmt}");
            mention_links.entry(id.clone()).or_insert_with(|| EdgeRecord {
                id,
                central: cosine(vec_of.get(&block), vec_of.get(stmt)),
                src: block.clone(),
                dst: stmt.clone(),
                relation: "grounds".into(),
                valence: 0.0,
                hot: 1.0,
                ts: ts.clone(),
                source_session: ss.clone(),
                meta: None,
            });
        }
    }
    c.mentions_distinct = mentions.len() as u64;
    c.mention_links_kept = kept.len() as u64;
    c.mention_links_made = mention_links.len() as u64;
    for (id, e) in mention_links {
        by_id.entry(id).or_insert(e);
    }
    // read receipts from this run's reading edges (the live reader reads the receipt only)
    const READING: [&str; 5] = ["grounds", "mentions", "supersedes", "proposed_by", "operates_on"];
    let mut read_edge: HashSet<(String, String)> = HashSet::new();
    for e in by_id.values() {
        if READING.contains(&e.relation.as_str()) {
            if let Some((_, run)) = e.source_session.split_once('|') {
                read_edge.insert((e.src.clone(), run.to_string()));
            }
        }
    }
    for i in out.iter_mut() {
        if i.block.is_some() && i.node.read_by.is_none() {
            if let Some(run) = &i.node.run_id {
                if read_edge.contains(&(i.node.id.clone(), run.clone())) {
                    i.node.read_by = Some(run.clone());
                    c.receipts_from_edges += 1;
                }
            }
        }
    }
    // each edge rides on its source's instance, else its target's
    for e in by_id.into_values() {
        let at = node_at.get(&e.src).or_else(|| node_at.get(&e.dst)).copied();
        match (at, node_at.contains_key(&e.src) && node_at.contains_key(&e.dst)) {
            (Some(i), true) => {
                c.edges_carried += 1;
                out[i].edges.push(e);
            }
            _ => c.edges_dangling.push(e.id),
        }
    }
    c.instances = out.len() as u64;
    c.embed_texts = to_embed.len() as u64;
    Plan { count: c, instances: out, to_embed }
}

fn block_id_of(b: &Block) -> &str {
    match b {
        Block::Beat(x) => &x.id,
        Block::Tile(x) => &x.id,
    }
}

// ---- count, load ----------------------------------------------------------------------------------

/// What will move, read from the old store only; the vectors are not read.
pub async fn count(old: &Store) -> Result<MoveCount, Error> {
    let o = read_old(old, false).await?;
    let opts = MoveOptions { chunk: 1, embed_cap: 0, label: "embedding".into(), embedder_setup: String::new(), writer: "count".into() };
    Ok(plan(o, &opts).count)
}

/// Every node of the old store as one ready instance in the new store's buffer (see the module's rules).
/// The embedder is asked only for a passing block with no vector, 16 texts a request, never past
/// `opts.embed_cap` texts: past it the load stops before writing anything. The old store is only read.
pub async fn load(old: &Store, new: &Store, opts: &MoveOptions, embedder: &dyn TextEmbedder) -> Result<LoadReport, Error> {
    let o = read_old(old, true).await?;
    let mut p = plan(o, opts);
    if p.to_embed.len() > opts.embed_cap {
        return Err(Error::Config(format!(
            "load: {} texts to embed, over the cap of {}; nothing written",
            p.to_embed.len(),
            opts.embed_cap
        )));
    }
    let mut rep = LoadReport { count: p.count.clone(), ..Default::default() };
    for chunk in p.to_embed.chunks(16) {
        let texts: Vec<String> = chunk.iter().map(|(_, t)| t.clone()).collect();
        let got = embedder.embed(texts).await.map_err(|e| Error::Store(format!("load: the embedder: {e}")))?;
        rep.embed_requests += 1;
        if got.len() != chunk.len() {
            return Err(Error::Store(format!("load: asked {} vectors, got {}", chunk.len(), got.len())));
        }
        for ((i, _), v) in chunk.iter().zip(got) {
            p.instances[*i].vectors.insert(
                opts.label.clone(),
                Embedding { vector: v, setup: Some(opts.embedder_setup.clone()), status: VectorStatus::Current },
            );
            rep.embedded += 1;
        }
    }
    for chunk in p.instances.chunks(opts.chunk.max(1)) {
        let w = write_instances(new, chunk).await?;
        rep.instances_written += chunk.len() as u64;
        rep.writes += 1;
        rep.buffer_version = w.version;
    }
    Ok(rep)
}

// ---- copy -----------------------------------------------------------------------------------------

/// The tables copied once directly: `raw`, `jobs`, `session_stats`, `assets`, and `parse_error`
/// row for row (`parse_error`'s beat ids renamed); `digest_run` excluding empty runs;
/// `session_summary` with its top ids mapped; and `narrative_run` with its `settings` and `embed_run`'s row.
pub const COPIED: [&str; 8] =
    ["raw", "jobs", "session_stats", "assets", "parse_error", "digest_run", "session_summary", "narrative_run"];

/// Rows per `add` of a big table.
const COPY_BATCH: usize = 200_000;

/// The named tables' rows into their newly declared tables (declared before, empty). Rows are appended;
/// a table already holding rows is refused, so a copy runs once. `embedder` is the setup record of the
/// embedding task type now, added to `narrative_run` when not there: (key, model, settings).
pub async fn copy(
    old: &Store,
    new: &Store,
    tables: &[&str],
    embedder: Option<(&str, &str, &str)>,
    now: &str,
) -> Result<CopyReport, Error> {
    let mut rep = CopyReport::default();
    let o = read_old(old, false).await?;
    let c = plan(o, &MoveOptions { chunk: 1, embed_cap: 0, label: "x".into(), embedder_setup: String::new(), writer: String::new() }).count;
    let empty: HashSet<String> = c.empty_runs.iter().cloned().collect();
    let beats_known: HashSet<(String, i64)> = {
        let mut s = HashSet::new();
        scan(old, SESSION_CACHE, Some(&["session", "seq"]), |b| {
            let (a, q) = (Strs::of(b, "session"), Ints::of(b, "seq"));
            for i in 0..b.num_rows() {
                s.insert((a.get(i).to_string(), q.get(i)));
            }
        })
        .await?;
        s
    };
    for t in tables {
        let dst = open_table(new, t).await?;
        if dst.count_rows(None).await.map_err(store_err)? > 0 {
            return Err(Error::Store(format!("copy {t}: the new table holds rows already; a copy runs once")));
        }
        let schema = dst.schema().await.map_err(store_err)?;
        let (mut read, mut wrote) = (0u64, 0u64);
        let mut pending: Vec<RecordBatch> = Vec::new();
        let mut pending_rows = 0usize;
        let src = match old.open_read(t).await {
            Ok(s) => s,
            Err(_) if *t == "session_stats" || *t == "assets" || *t == "parse_error" => {
                rep.left_out.push(format!("{t}: not in the old store"));
                continue;
            }
            Err(e) => return Err(e),
        };
        let mut stream = src.query().limit(i32::MAX as usize).execute().await.map_err(|e| Error::Store(format!("{t}: {e}")))?;
        while let Some(b) = stream.try_next().await.map_err(|e| Error::Store(format!("{t}: {e}")))? {
            read += b.num_rows() as u64;
            let b = reshape(t, &b, &schema, &empty, &beats_known, &mut rep)?;
            pending_rows += b.num_rows();
            pending.push(b);
            if pending_rows >= COPY_BATCH {
                wrote += append(&dst, &schema, std::mem::take(&mut pending)).await?;
                pending_rows = 0;
            }
        }
        if *t == "narrative_run" {
            let mut extra = Vec::new();
            if let Ok(er) = old.open_read("embed_run").await {
                let b: Vec<RecordBatch> =
                    er.query().execute().await.map_err(store_err)?.try_collect().await.map_err(store_err)?;
                for b in &b {
                    let s = |n| Strs::of(b, n);
                    let n = |c| Ints::of(b, c);
                    let norm = crate::reads::bools(b, "normalize");
                    for i in 0..b.num_rows() {
                        let settings = json!({"max_model_len": n("max_model_len").get(i), "normalize": norm(i),
                                              "version": s("version").get(i), "width": n("dim").get(i)});
                        extra.push(json!({"fingerprint": s("embed_fp").get(i), "role": "embedder", "model": s("model").get(i),
                            "mode": "", "temp": 0.0, "view": "", "prompt": "", "code_version": s("version").get(i),
                            "created": s("created").get(i), "settings": settings.to_string()}));
                    }
                }
            }
            if let Some((key, model, settings)) = embedder {
                extra.push(json!({"fingerprint": key, "role": "embedder", "model": model, "mode": "", "temp": 0.0,
                    "view": "", "prompt": "", "code_version": "1", "created": now, "settings": settings}));
            }
            // a setup key already there keeps its row
            let have: HashSet<String> = pending
                .iter()
                .flat_map(|b| {
                    let f = Strs::of(b, "fingerprint");
                    (0..b.num_rows()).map(move |i| f.get(i).to_string()).collect::<Vec<_>>()
                })
                .collect();
            let extra: Vec<Value> = extra.into_iter().filter(|r| !have.contains(r["fingerprint"].as_str().unwrap_or(""))).collect();
            if !extra.is_empty() {
                let mut dec = arrow_json::ReaderBuilder::new(schema.clone()).build_decoder().map_err(store_err)?;
                dec.serialize(&extra).map_err(store_err)?;
                if let Some(b) = dec.flush().map_err(store_err)? {
                    pending.push(b);
                }
            }
        }
        if !pending.is_empty() {
            wrote += append(&dst, &schema, pending).await?;
        }
        rep.tables.insert(t.to_string(), (read, wrote));
    }
    Ok(rep)
}

async fn append(dst: &lancedb::Table, schema: &SchemaRef, batches: Vec<RecordBatch>) -> Result<u64, Error> {
    let n: usize = batches.iter().map(|b| b.num_rows()).sum();
    if n == 0 {
        return Ok(0);
    }
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone()));
    dst.add(reader).execute().await.map_err(|e| Error::Store(format!("copy: {e}")))?;
    Ok(n as u64)
}

/// One old batch in the new table's columns, by name, cast where the type differs; a column the old
/// table lacks is filled with its type's empty value; the renames and drops of the table's rule applied.
fn reshape(
    table: &str,
    b: &RecordBatch,
    schema: &SchemaRef,
    empty_runs: &HashSet<String>,
    beats: &HashSet<(String, i64)>,
    rep: &mut CopyReport,
) -> Result<RecordBatch, Error> {
    let n = b.num_rows();
    let mut keep = vec![true; n];
    let mut replace: HashMap<&str, ArrayRef> = HashMap::new();
    match table {
        "digest_run" => {
            let r = Strs::of(b, "run_id");
            for i in 0..n {
                if empty_runs.contains(r.get(i)) {
                    keep[i] = false;
                    rep.left_out.push(format!("digest_run {}: names nothing (no beat of its session, no tile)", r.get(i)));
                }
            }
        }
        "session_summary" => {
            let (s, t) = (Strs::of(b, "session"), Strs::of(b, "top_tile_id"));
            let v: Vec<String> = (0..n)
                .map(|i| {
                    let top = t.get(i);
                    match top.strip_prefix("beat:").and_then(|x| x.parse::<i64>().ok()) {
                        Some(k) if beats.contains(&(s.get(i).to_string(), k)) => beat_id(s.get(i), k),
                        Some(_) => {
                            rep.left_out.push(format!("session_summary {}: top id {top} names no beat; left as it is", s.get(i)));
                            top.to_string()
                        }
                        None => rename_block(top),
                    }
                })
                .collect();
            replace.insert("top_tile_id", Arc::new(StringArray::from(v)));
        }
        "parse_error" => {
            let t = Strs::of(b, "tile_id");
            replace.insert("tile_id", Arc::new(StringArray::from((0..n).map(|i| rename_block(t.get(i))).collect::<Vec<_>>())));
            let kids = lists(b, "children");
            let mut lb = arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
            for k in kids {
                for x in k {
                    lb.values().append_value(rename_block(&x));
                }
                lb.append(true);
            }
            replace.insert("children", Arc::new(lb.finish()));
        }
        _ => {}
    }
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for f in schema.fields() {
        let col: ArrayRef = match replace.get(f.name().as_str()).cloned().or_else(|| b.column_by_name(f.name()).cloned()) {
            Some(c) if c.data_type() == f.data_type() => c,
            Some(c) => datafusion::arrow::compute::cast(&c, f.data_type()).map_err(|e| Error::Store(format!("{table}.{}: {e}", f.name())))?,
            None => empty_column(f.data_type(), n)?,
        };
        // a column the new table requires, holding nulls: the empty value
        let col = if !f.is_nullable() && col.null_count() > 0 { fill_nulls(&col, f.data_type())? } else { col };
        cols.push(col);
    }
    let out = RecordBatch::try_new(schema.clone(), cols).map_err(|e| Error::Store(format!("{table}: {e}")))?;
    datafusion::arrow::compute::filter_record_batch(&out, &BooleanArray::from(keep)).map_err(|e| Error::Store(format!("{table}: {e}")))
}

fn empty_column(t: &DataType, n: usize) -> Result<ArrayRef, Error> {
    Ok(match t {
        DataType::Utf8 => Arc::new(StringArray::from(vec![""; n])),
        DataType::Int64 => Arc::new(Int64Array::from(vec![0i64; n])),
        DataType::Float64 => Arc::new(Float64Array::from(vec![0f64; n])),
        DataType::Boolean => Arc::new(BooleanArray::from(vec![false; n])),
        other => arrow_array::new_null_array(other, n),
    })
}

fn fill_nulls(c: &ArrayRef, t: &DataType) -> Result<ArrayRef, Error> {
    let n = c.len();
    Ok(match t {
        DataType::Utf8 => {
            let a = c.as_any().downcast_ref::<StringArray>().ok_or_else(|| Error::Store("not text".into()))?;
            Arc::new(StringArray::from((0..n).map(|i| if a.is_null(i) { "" } else { a.value(i) }).collect::<Vec<_>>()))
        }
        DataType::Int64 => {
            let a = c.as_any().downcast_ref::<Int64Array>().ok_or_else(|| Error::Store("not int".into()))?;
            Arc::new(Int64Array::from((0..n).map(|i| if a.is_null(i) { 0 } else { a.value(i) }).collect::<Vec<_>>()))
        }
        DataType::Float64 => {
            let a = c.as_any().downcast_ref::<Float64Array>().ok_or_else(|| Error::Store("not float".into()))?;
            Arc::new(Float64Array::from((0..n).map(|i| if a.is_null(i) { 0.0 } else { a.value(i) }).collect::<Vec<_>>()))
        }
        _ => c.clone(),
    })
}

// ---- indexes --------------------------------------------------------------------------------------

/// Creates the vector-map and graph indexes once, skipping any that already exist. Returns one summary line per index.
pub async fn create_indexes(new: &Store, label: &str) -> Result<Vec<String>, Error> {
    use lancedb::index::scalar::{BTreeIndexBuilder, BitmapIndexBuilder};
    use lancedb::index::vector::IvfFlatIndexBuilder;
    use lancedb::index::Index;
    let plan: Vec<(&str, &str, &str)> = vec![
        (NODE_EMBEDDING, label, "vector"),
        (NODE_EMBEDDING, "category", "bitmap"),
        (NODE_EMBEDDING, "object_kind", "bitmap"),
        (NODE_EMBEDDING, "modality", "bitmap"),
        (NODE_EMBEDDING, "node_id", "btree"),
        (NODES, "id", "btree"),
        ("edges", "src", "btree"),
        ("edges", "dst", "btree"),
    ];
    let mut out = Vec::new();
    for (table, col, kind) in plan {
        let tbl = open_table(new, table).await?;
        let have = tbl.list_indices().await.map_err(store_err)?;
        if have.iter().any(|ix| ix.columns == [col.to_string()]) {
            out.push(format!("{table}.{col} {kind}: already there"));
            continue;
        }
        let index = match kind {
            "vector" => {
                // partitions about the square root of the rows, as lance advises; at least 1
                let rows = tbl.count_rows(Some(format!("{col} IS NOT NULL"))).await.map_err(store_err)?;
                let parts = ((rows as f64).sqrt().round() as u32).clamp(1, 1024);
                Index::IvfFlat(IvfFlatIndexBuilder::default().distance_type(lancedb::DistanceType::Cosine).num_partitions(parts))
            }
            "bitmap" => Index::Bitmap(BitmapIndexBuilder::default()),
            _ => Index::BTree(BTreeIndexBuilder::default()),
        };
        let t0 = std::time::Instant::now();
        tbl.create_index(&[col], index).execute().await.map_err(|e| Error::Store(format!("index {table}.{col}: {e}")))?;
        out.push(format!("{table}.{col} {kind}: created in {:.1} s (version {})", t0.elapsed().as_secs_f64(), tbl.version().await.map_err(store_err)?));
    }
    Ok(out)
}

// ---- check ----------------------------------------------------------------------------------------

async fn at_version(store: &Store, table: &str, at: &StoreVersion) -> Result<lancedb::Table, Error> {
    let t = open_table(store, table).await?;
    if let Some(v) = at.0.get(table) {
        t.checkout(*v).await.map_err(|e| Error::Store(format!("{table} at {v}: {e}")))?;
    }
    Ok(t)
}

async fn cols_at(store: &Store, table: &str, at: &StoreVersion, cols: &[&str], filter: Option<&str>) -> Result<Vec<RecordBatch>, Error> {
    let t = at_version(store, table, at).await?;
    let mut q = t.query().select(Select::Columns(cols.iter().map(|c| c.to_string()).collect())).limit(i32::MAX as usize);
    if let Some(f) = filter {
        q = q.only_if(f.to_string());
    }
    q.execute().await.map_err(store_err)?.try_collect().await.map_err(store_err)
}

/// The counts at `at` (the flush's version): block nodes with no node row, passing blocks with no vector,
/// missed blocks with a vector or no reason (a missed block's reason is in `flush_log`), blocks missing a
/// link (`next` from the block before at their rank, the first excepted; a tile's `parent_of` to each
/// child the store holds), ids holding a fingerprint. Reads only.
pub async fn check(new: &Store, at: &StoreVersion, label: &str) -> Result<MoveCheck, Error> {
    let mut c = MoveCheck::default();
    for t in at.0.keys() {
        c.rows.insert(t.clone(), at_version(new, t, at).await?.count_rows(None).await.map_err(store_err)? as u64);
    }
    // blocks
    struct Bk {
        id: String,
        key: String,
        rank: i64,
        seq: i64,
        status: String,
        children: Vec<String>,
    }
    let mut blocks: Vec<Bk> = Vec::new();
    for b in cols_at(new, SESSION_CACHE, at, &["id", "session", "seq", "status"], None).await? {
        let (id, s, q, st) = (Strs::of(&b, "id"), Strs::of(&b, "session"), Ints::of(&b, "seq"), Strs::of(&b, "status"));
        for i in 0..b.num_rows() {
            blocks.push(Bk { id: id.get(i).into(), key: s.get(i).into(), rank: 0, seq: q.get(i), status: st.get(i).into(), children: vec![] });
        }
    }
    for b in cols_at(new, NARRATIVE_SUMMARY, at, &["id", "run_id", "rank", "seq", "status", "children"], None).await? {
        let (id, r, k, q, st) = (Strs::of(&b, "id"), Strs::of(&b, "run_id"), Ints::of(&b, "rank"), Ints::of(&b, "seq"), Strs::of(&b, "status"));
        let kids = lists(&b, "children");
        for i in 0..b.num_rows() {
            blocks.push(Bk { id: id.get(i).into(), key: r.get(i).into(), rank: k.get(i), seq: q.get(i), status: st.get(i).into(), children: kids[i].clone() });
        }
    }
    let mut nodes: HashSet<String> = HashSet::new();
    for b in cols_at(new, NODES, at, &["id"], None).await? {
        let id = Strs::of(&b, "id");
        for i in 0..b.num_rows() {
            let v = id.get(i);
            if v.contains("narr:") {
                c.ids_holding_a_fingerprint += 1;
            }
            nodes.insert(v.to_string());
        }
    }
    let mut with_vector: HashSet<String> = HashSet::new();
    for b in cols_at(new, NODE_EMBEDDING, at, &["node_id"], Some(&format!("{label} IS NOT NULL"))).await? {
        let id = Strs::of(&b, "node_id");
        for i in 0..b.num_rows() {
            with_vector.insert(id.get(i).to_string());
        }
    }
    let mut reasons: HashSet<String> = HashSet::new();
    for b in cols_at(new, FLUSH_LOG, &StoreVersion(BTreeMap::new()), &["missed"], None).await? {
        let m = Strs::of(&b, "missed");
        for i in 0..b.num_rows() {
            if let Ok(Value::Array(a)) = serde_json::from_str::<Value>(m.get(i)) {
                for x in a {
                    if x["reason"].as_str().is_some_and(|r| !r.trim().is_empty()) {
                        if let Some(n) = x["node_id"].as_str() {
                            reasons.insert(n.to_string());
                        }
                    }
                }
            }
        }
    }
    let mut links: HashSet<(String, String, String)> = HashSet::new();
    for b in cols_at(new, "edges", at, &["src", "relation", "dst"], Some("relation IN ('next', 'parent_of')")).await? {
        let (s, r, d) = (Strs::of(&b, "src"), Strs::of(&b, "relation"), Strs::of(&b, "dst"));
        for i in 0..b.num_rows() {
            let (sv, dv) = (s.get(i), d.get(i));
            if sv.contains("narr:") || dv.contains("narr:") {
                c.ids_holding_a_fingerprint += 1;
            }
            links.insert((sv.to_string(), r.get(i).to_string(), dv.to_string()));
        }
    }
    let ids: HashSet<String> = blocks.iter().map(|b| b.id.clone()).collect();
    let mut by: BTreeMap<(String, i64), Vec<&Bk>> = BTreeMap::new();
    for b in &blocks {
        if b.id.contains("narr:") || b.children.iter().any(|k| k.contains("narr:")) {
            c.ids_holding_a_fingerprint += 1;
        }
        let node = format!("object:{}", b.id);
        if !nodes.contains(&node) {
            c.block_nodes_without_node_row += 1;
        }
        let missed = b.status == "missed";
        if !missed && !with_vector.contains(&node) {
            c.passing_blocks_without_vector += 1;
        }
        if missed && with_vector.contains(&node) {
            c.missed_blocks_with_vector += 1;
        }
        if missed && !reasons.contains(&node) {
            c.missed_blocks_without_reason += 1;
        }
        by.entry((b.key.clone(), b.rank)).or_default().push(b);
        for k in &b.children {
            if ids.contains(k) && !links.contains(&(node.clone(), "parent_of".into(), format!("object:{k}"))) {
                c.blocks_missing_a_link += 1;
            }
        }
    }
    for (_, mut rs) in by {
        rs.sort_by_key(|b| b.seq);
        for w in rs.windows(2) {
            if !links.contains(&(format!("object:{}", w[0].id), "next".into(), format!("object:{}", w[1].id))) {
                c.blocks_missing_a_link += 1;
            }
        }
    }
    Ok(c)
}

// ---- the way back ---------------------------------------------------------------------------------

/// Every row written to the new store after `since` that the old shape can hold, written back to the old
/// store, keyed as the old store keys it: the service's direct tables row for row (`raw`, `jobs`,
/// `session_stats`, `assets`, `parse_error`, `digest_run`, `session_summary`, `narrative_run` less
/// `settings`), and the block tables in today's shape (a beat back under `narr:<session>/<fp>/<seq>`, its
/// node's id and every edge end alike; a point's vector back on its node; a block's vector in
/// `node_embedding` under the store's `embed_run` recipe). A row the new store removed after `since` is
/// named in the report, never deleted from the old store. Reads the new store; writes the old.
pub async fn carry_back(new: &Store, old: &Store, since: &StoreVersion, label: &str) -> Result<CopyReport, Error> {
    let mut rep = CopyReport::default();
    let embed_fp = {
        let mut fp = String::new();
        scan(old, "embed_run", Some(&["embed_fp"]), |b| {
            let f = Strs::of(b, "embed_fp");
            for i in 0..b.num_rows() {
                fp = f.get(i).to_string();
            }
        })
        .await?;
        fp
    };
    // the direct tables: every row whose key is new or changed since `since`
    for (table, key) in [
        ("raw", "id"),
        ("jobs", "id"),
        ("session_stats", "session"),
        ("assets", "sha256"),
        ("parse_error", "id"),
        ("digest_run", "run_id"),
        ("session_summary", "session"),
        ("narrative_run", "fingerprint"),
    ] {
        let changed = changed_rows(new, table, key, since.0.get(table).copied()).await?;
        let n = changed.iter().map(|b| b.num_rows()).sum::<usize>() as u64;
        if n == 0 {
            rep.tables.insert(table.into(), (0, 0));
            continue;
        }
        let dst = old.open_write(table).await?;
        let schema = dst.schema().await.map_err(store_err)?;
        let mut batches = Vec::new();
        for b in &changed {
            let mut cols = Vec::new();
            for f in schema.fields() {
                let col = match b.column_by_name(f.name()) {
                    Some(c) if c.data_type() == f.data_type() => c.clone(),
                    Some(c) => datafusion::arrow::compute::cast(c, f.data_type()).map_err(|e| Error::Store(format!("{table}.{}: {e}", f.name())))?,
                    None => empty_column(f.data_type(), b.num_rows())?,
                };
                cols.push(col);
            }
            batches.push(RecordBatch::try_new(schema.clone(), cols).map_err(|e| Error::Store(format!("{table}: {e}")))?);
        }
        let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone()));
        let mut m = dst.merge_insert(&[key]);
        m.when_matched_update_all(None).when_not_matched_insert_all();
        m.execute(reader).await.map_err(|e| Error::Store(format!("carry back {table}: {e}")))?;
        rep.tables.insert(table.into(), (n, n));
    }
    // the block tables, in today's shape
    let fp_of = |b: &RecordBatch, i: usize| Strs::of(b, "fingerprint").get(i).to_string();
    let beats = changed_rows(new, SESSION_CACHE, "id", since.0.get(SESSION_CACHE).copied()).await?;
    let mut old_beat_id: HashMap<String, String> = HashMap::new();
    let mut beat_rows: Vec<Value> = Vec::new();
    for b in &beats {
        let (id, s, q) = (Strs::of(b, "id"), Strs::of(b, "session"), Ints::of(b, "seq"));
        let st = |c| Strs::of(b, c);
        for i in 0..b.num_rows() {
            let oid = format!("narr:{}/{}/{:06}", s.get(i), fp_of(b, i), q.get(i));
            old_beat_id.insert(id.get(i).to_string(), oid.clone());
            beat_rows.push(json!({"id": oid, "session": s.get(i), "fingerprint": fp_of(b, i), "seq": q.get(i),
                "text": st("text").get(i), "ts": st("ts").get(i), "first_seq": Ints::of(b, "first_seq").get(i),
                "last_seq": Ints::of(b, "last_seq").get(i)}));
        }
    }
    // every beat id the new store names, for the renames back (its fingerprint from the new beat row)
    let mut all_beats: HashMap<String, String> = old_beat_id.clone();
    for b in cols_at(new, SESSION_CACHE, &StoreVersion(BTreeMap::new()), &["id", "session", "fingerprint", "seq"], None).await? {
        let (id, s, f, q) = (Strs::of(&b, "id"), Strs::of(&b, "session"), Strs::of(&b, "fingerprint"), Ints::of(&b, "seq"));
        for i in 0..b.num_rows() {
            all_beats.entry(id.get(i).to_string()).or_insert_with(|| format!("narr:{}/{}/{:06}", s.get(i), f.get(i), q.get(i)));
        }
    }
    let back_block = |id: &str| all_beats.get(id).cloned().unwrap_or_else(|| id.to_string());
    let back_node = |id: &str| match id.strip_prefix("object:") {
        Some(b) if b.starts_with("narration:") => format!("object:{}", back_block(b)),
        _ => id.to_string(),
    };
    upsert_json(old, SESSION_CACHE, "id", beat_rows, &mut rep).await?;
    let tiles = changed_rows(new, NARRATIVE_SUMMARY, "id", since.0.get(NARRATIVE_SUMMARY).copied()).await?;
    let mut tile_rows = Vec::new();
    for b in &tiles {
        let st = |c| Strs::of(b, c);
        let n = |c| Ints::of(b, c);
        let kids = lists(b, "children");
        for i in 0..b.num_rows() {
            tile_rows.push(json!({"id": st("id").get(i), "session": st("session").get(i), "narration_fp": st("narration_fp").get(i),
                "rollup_fp": st("rollup_fp").get(i), "rank": n("rank").get(i), "seq": n("seq").get(i), "lo": n("lo").get(i),
                "hi": n("hi").get(i), "text": st("text").get(i), "children": kids[i].iter().map(|k| back_block(k)).collect::<Vec<_>>(),
                "ts": st("ts").get(i), "run_id": st("run_id").get(i)}));
        }
    }
    upsert_json(old, NARRATIVE_SUMMARY, "id", tile_rows, &mut rep).await?;
    // nodes: the map's vector back on a point; a block's into node_embedding
    let nodes = changed_rows(new, NODES, "id", since.0.get(NODES).copied()).await?;
    let map_changed = changed_rows(new, NODE_EMBEDDING, "node_id", since.0.get(NODE_EMBEDDING).copied()).await?;
    let mut ids: BTreeSet<String> = BTreeSet::new();
    for b in nodes.iter().chain(map_changed.iter()) {
        let k = if b.column_by_name("id").is_some() { Strs::of(b, "id") } else { Strs::of(b, "node_id") };
        for i in 0..b.num_rows() {
            ids.insert(k.get(i).to_string());
        }
    }
    let ids: Vec<String> = ids.into_iter().collect();
    let mut vecs: HashMap<String, Vec<f32>> = HashMap::new();
    for chunk in ids.chunks(256) {
        let f = format!("node_id IN {}", crate::sql_in(chunk)?);
        for b in cols_at(new, NODE_EMBEDDING, &StoreVersion(BTreeMap::new()), &["node_id", label], Some(&f)).await? {
            let id = Strs::of(&b, "node_id");
            let v = floats(&b, label);
            for i in 0..b.num_rows() {
                if let Some(v) = &v[i] {
                    vecs.insert(id.get(i).to_string(), v.clone());
                }
            }
        }
    }
    let mut node_rows = Vec::new();
    let mut emb_rows = Vec::new();
    let now = crate::hot_buffer::now_iso();
    // the old `nodes.vector` width, from the old table itself: a carry of missed blocks alone has no vector to
    // take it from (found by group F's dry pass: an interrupted session's two beats, 0 elements against 2,048)
    let old_width = {
        let schema = old.open_read(NODES).await?.schema().await.map_err(store_err)?;
        match schema.field_with_name("vector").map(|f| f.data_type().clone()) {
            Ok(arrow_schema::DataType::FixedSizeList(_, n)) => n as usize,
            _ => width_of(&vecs),
        }
    };
    for chunk in ids.chunks(256) {
        let f = format!("id IN {}", crate::sql_in(chunk)?);
        for b in cols_at(new, NODES, &StoreVersion(BTreeMap::new()), &[
            "id", "category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta", "run_id",
            "read_by", "block_id", "x", "y", "x3", "y3", "z3",
        ], Some(&f)).await?
        {
            let st = |c| Strs::of(&b, c);
            let (x, y, x3, y3, z3) = (f64s(&b, "x"), f64s(&b, "y"), f64s(&b, "x3"), f64s(&b, "y3"), f64s(&b, "z3"));
            for i in 0..b.num_rows() {
                let id = st("id").get(i).to_string();
                let block = st("block_id").get(i);
                let mut meta: Map<String, Value> = serde_json::from_str(st("meta").get(i)).unwrap_or_default();
                let run = st("run_id").get(i);
                if !run.is_empty() {
                    meta.insert(if block.is_empty() { "minted_by" } else { "run" }.into(), json!(run));
                }
                if !st("read_by").get(i).is_empty() {
                    meta.insert("read".into(), json!(st("read_by").get(i)));
                }
                let v = vecs.get(&id).cloned();
                let oid = back_node(&id);
                if !block.is_empty() {
                    if let Some(v) = &v {
                        emb_rows.push(json!({"id": format!("emb:{}/{embed_fp}", back_block(block)), "node_id": back_block(block),
                            "embed_fp": embed_fp, "vector": v, "ts": now}));
                    }
                }
                // today's `nodes.vector` is required: a node with no vector (a missed block) keeps a zero one
                let vector = v.unwrap_or_else(|| vec![0.0; old_width]);
                node_rows.push(json!({"id": oid, "category": st("category").get(i), "modality": st("modality").get(i),
                    "vector": vector, "text": st("text").get(i), "title": st("title").get(i), "asset_ref": st("asset_ref").get(i),
                    "project": st("project").get(i), "ts_first": st("ts_first").get(i), "ts_last": st("ts_last").get(i),
                    "meta": Value::Object(meta).to_string(), "x": x(i), "y": y(i), "x3": x3(i), "y3": y3(i), "z3": z3(i)}));
            }
        }
    }
    upsert_json(old, NODES, "id", node_rows, &mut rep).await?;
    upsert_json(old, NODE_EMBEDDING, "id", emb_rows, &mut rep).await?;
    let edges = changed_rows(new, "edges", "id", since.0.get("edges").copied()).await?;
    let mut edge_rows = Vec::new();
    for b in &edges {
        let st = |c| Strs::of(b, c);
        let (va, ho, ce) = (f64s(b, "valence"), f64s(b, "hot"), f64s(b, "central"));
        for i in 0..b.num_rows() {
            let (s, d, r) = (back_node(st("src").get(i)), back_node(st("dst").get(i)), st("relation").get(i));
            let id0 = st("id").get(i);
            let id = if id0 == format!("{}|{r}|{}", st("src").get(i), st("dst").get(i)) { format!("{s}|{r}|{d}") } else { id0.to_string() };
            edge_rows.push(json!({"id": id, "src": s, "dst": d, "relation": r, "valence": va(i), "hot": ho(i), "central": ce(i),
                "ts": st("ts").get(i), "source_session": st("source_session").get(i)}));
        }
    }
    upsert_json(old, "edges", "id", edge_rows, &mut rep).await?;
    // what the new store removed since: named, never deleted from the old
    for (table, key) in [(NODES, "id"), ("edges", "id"), (SESSION_CACHE, "id"), (NARRATIVE_SUMMARY, "id")] {
        if let Some(v) = since.0.get(table) {
            let then = key_set(new, table, key, Some(*v)).await?;
            let now = key_set(new, table, key, None).await?;
            let gone = then.difference(&now).count();
            if gone > 0 {
                rep.left_out.push(format!("{table}: {gone} rows removed in the new store since the switch; not removed from the old"));
            }
        }
    }
    Ok(rep)
}

fn width_of(vecs: &HashMap<String, Vec<f32>>) -> usize {
    vecs.values().next().map(|v| v.len()).unwrap_or(0)
}

async fn key_set(store: &Store, table: &str, key: &str, version: Option<u64>) -> Result<HashSet<String>, Error> {
    let at = StoreVersion(version.map(|v| BTreeMap::from([(table.to_string(), v)])).unwrap_or_default());
    let mut out = HashSet::new();
    for b in cols_at(store, table, &at, &[key], None).await? {
        let k = Strs::of(&b, key);
        for i in 0..b.num_rows() {
            out.insert(k.get(i).to_string());
        }
    }
    Ok(out)
}

/// The rows of `table` now whose key is new since `version`, or whose row differs from its row then.
async fn changed_rows(store: &Store, table: &str, key: &str, version: Option<u64>) -> Result<Vec<RecordBatch>, Error> {
    let now_t = match open_table(store, table).await {
        Ok(t) => t,
        Err(_) => return Ok(vec![]),
    };
    let now: Vec<RecordBatch> = now_t.query().limit(i32::MAX as usize).execute().await.map_err(store_err)?.try_collect().await.map_err(store_err)?;
    let Some(v) = version else { return last_per_key(now, key) };
    if now_t.version().await.map_err(store_err)? == v {
        return Ok(vec![]);
    }
    let then_t = open_table(store, table).await?;
    then_t.checkout(v).await.map_err(|e| Error::Store(format!("{table} at {v}: {e}")))?;
    let then: Vec<RecordBatch> = then_t.query().limit(i32::MAX as usize).execute().await.map_err(store_err)?.try_collect().await.map_err(store_err)?;
    let mut was: HashMap<String, String> = HashMap::new();
    for b in &then {
        let rows = crate::reads::batches_to_json(std::slice::from_ref(b))?;
        for r in rows {
            was.insert(r[key].as_str().unwrap_or("").to_string(), r.to_string());
        }
    }
    let mut out = Vec::new();
    for b in &now {
        let rows = crate::reads::batches_to_json(std::slice::from_ref(b))?;
        let keep: Vec<bool> = rows.iter().map(|r| was.get(r[key].as_str().unwrap_or("")) != Some(&r.to_string())).collect();
        out.push(datafusion::arrow::compute::filter_record_batch(b, &BooleanArray::from(keep)).map_err(store_err)?);
    }
    last_per_key(out, key)
}

/// One row per key, the last one read: a table today's store holds a key twice in (`jobs`) is merged back
/// once per key, as a merge-insert requires.
fn last_per_key(batches: Vec<RecordBatch>, key: &str) -> Result<Vec<RecordBatch>, Error> {
    let mut last: HashMap<String, (usize, usize)> = HashMap::new();
    for (bi, b) in batches.iter().enumerate() {
        let k = Strs::of(b, key);
        for i in 0..b.num_rows() {
            last.insert(k.get(i).to_string(), (bi, i));
        }
    }
    let mut out = Vec::new();
    for (bi, b) in batches.iter().enumerate() {
        let k = Strs::of(b, key);
        let keep: Vec<bool> = (0..b.num_rows()).map(|i| last.get(k.get(i)) == Some(&(bi, i))).collect();
        out.push(datafusion::arrow::compute::filter_record_batch(b, &BooleanArray::from(keep)).map_err(store_err)?);
    }
    Ok(out)
}

async fn upsert_json(store: &Store, table: &str, key: &str, rows: Vec<Value>, rep: &mut CopyReport) -> Result<(), Error> {
    let n = rows.len() as u64;
    if n == 0 {
        rep.tables.insert(table.into(), (0, 0));
        return Ok(());
    }
    let dst = store.open_write(table).await?;
    let schema = dst.schema().await.map_err(store_err)?;
    let mut dec = arrow_json::ReaderBuilder::new(schema.clone()).build_decoder().map_err(store_err)?;
    dec.serialize(&rows).map_err(|e| Error::Store(format!("carry back {table}: {e}")))?;
    let mut batches = Vec::new();
    while let Some(b) = dec.flush().map_err(store_err)? {
        batches.push(b);
    }
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone()));
    let mut m = dst.merge_insert(&[key]);
    m.when_matched_update_all(None).when_not_matched_insert_all();
    m.execute(reader).await.map_err(|e| Error::Store(format!("carry back {table}: {e}")))?;
    rep.tables.insert(table.into(), (n, n));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_renamed_by_task_type_and_position() {
        assert_eq!(rename_block("narr:s-1/abcd/000042"), "narration:s-1/000042");
        assert_eq!(rename_block("tile:xyz"), "tile:xyz");
        assert_eq!(rename_node("object:narr:a/b/c/fp/000001"), "object:narration:a/b/c/000001");
        assert_eq!(rename_node("concept:x"), "concept:x");
    }

    #[test]
    fn a_missed_block_carries_s4s_reason_for_its_case() {
        assert_eq!(reason_for("(interrupted — nothing to narrate)", &[]), (Status::Missed, Some("interrupted — nothing to narrate".into())));
        assert_eq!(reason_for("(no output)", &[]), (Status::Missed, Some("empty model answer".into())));
        assert_eq!(reason_for("", &[]), (Status::Missed, Some("empty model answer".into())));
        let g = crate::GAP;
        assert_eq!(reason_for(g, &[]), (Status::Missed, Some("model call failed: not recorded".into())));
        let e = ("t".to_string(), "tile_failed".to_string(), "skipped".to_string(), "Timeout: x".to_string());
        assert_eq!(reason_for(g, &[&e]), (Status::Missed, Some("model call failed: Timeout: x".into())));
        let k = ("t".to_string(), "tile_leak".to_string(), "kept_bad".to_string(), "drafting".to_string());
        assert_eq!(reason_for("Need ensure", &[&k]), (Status::Missed, Some("leak survived its rebuilds: drafting".into())));
        assert_eq!(reason_for("The user asked.", &[]), (Status::Passing, None));
    }
}
