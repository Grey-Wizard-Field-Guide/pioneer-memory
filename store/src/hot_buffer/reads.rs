//! The live reads: what every search and lookup sees now. Home is read at the version the last flush
//! recorded (at its newest before the first flush), the buffer's ready instances are laid over it,
//! joined on node id, and the winner of each node decides what shows.

use std::collections::{BTreeMap, HashMap, HashSet};

use arrow_array::{Array, FixedSizeListArray, Float32Array, Float64Array, Int64Array, ListArray, RecordBatch, StringArray};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};

use crate::{
    open_table, sql_in, status_of, store_err, Embedding, Error, MapFilter, MapHit, Modality, NodeRecord, ObjectKind,
    Status, Store, StoreVersion, VectorRecord, VectorStatus,
};

use super::layout::vector_columns;
use super::rows::{decode, Row};
use super::writes::{home_at, pinned, read_rows, select_in, Tables};
use super::{BeatRecord, Block, EdgeRecord, InstanceId, TileRecord};

/// Where a live answer came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Home,
    Buffer(InstanceId),
}

/// A node as every read sees it now.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveNode {
    pub node: NodeRecord,
    pub object_kind: Option<ObjectKind>,
    pub status: Status,
    pub block: Option<Block>,
    pub source: Source,
}

/// One node a live search found.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveHit {
    pub hit: MapHit,
    pub source: Source,
}

// ---- the winner and the resolution (no store) ----------------------------------------------------

/// Which Hot Buffer rows a read considers.
///
/// `ReadyOnly` (the default for search, flush, and concept reading) sees only `ready == true` instances.
/// `IncludePlaced` (opted into explicitly by content-only readers under `DT_FLAG_MEM_RESILIENCE`) also
/// surfaces placed `ready == false` passing instances that pass `is_placed_complete`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    ReadyOnly,
    IncludePlaced,
}

/// Among a node's ready instances: the greatest id that is passing or deleted; failing that, the
/// missed one with the greatest id. Instances not ready count for nothing.
#[cfg(test)]
pub(crate) fn winner<'a>(rows: impl IntoIterator<Item = &'a Row>) -> Option<&'a Row> {
    winner_with_visibility(rows, Visibility::ReadyOnly)
}

/// Winner selection under `vis`: under `IncludePlaced`, eligible rows are all `ready == true` rows
/// UNION `ready == false` rows where `!deleted` and `is_placed_complete(body)`. Precedence matches
/// `winner` identically: greatest `instance_id` with `deleted || status == Passing` wins first
/// (so newer deletes always win over older placed rows, and newer placed rows beat older missed rows);
/// failing that, greatest `Missed`.
pub(crate) fn winner_with_visibility<'a>(rows: impl IntoIterator<Item = &'a Row>, vis: Visibility) -> Option<&'a Row> {
    let eligible: Vec<&Row> = rows
        .into_iter()
        .filter(|r| match vis {
            Visibility::ReadyOnly => r.ready,
            Visibility::IncludePlaced => {
                r.ready || (!r.deleted && r.body.as_ref().is_some_and(super::rules::is_placed_complete))
            }
        })
        .collect();
    let decisive = eligible.iter().filter(|r| r.deleted || r.status() == Status::Passing).max_by(|a, b| a.id.cmp(&b.id));
    decisive.or_else(|| eligible.iter().filter(|r| r.status() == Status::Missed).max_by(|a, b| a.id.cmp(&b.id))).copied()
}

/// The winner of every node among `rows` (ready instances only).
pub(crate) fn winners(rows: &[Row]) -> BTreeMap<String, &Row> {
    winners_with_visibility(rows, Visibility::ReadyOnly)
}

/// The winner of every node among `rows` under `vis`.
pub(crate) fn winners_with_visibility(rows: &[Row], vis: Visibility) -> BTreeMap<String, &Row> {
    let mut by_node: BTreeMap<String, Vec<&Row>> = BTreeMap::new();
    for r in rows {
        by_node.entry(r.node_id.clone()).or_default().push(r);
    }
    by_node.into_iter().filter_map(|(n, rs)| winner_with_visibility(rs, vis).map(|w| (n, w))).collect()
}

/// What a node resolves to, given its winner and whether home holds it and as what.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Resolved<'a> {
    /// The winner shows: passing, or missed where home does not hold the node passing.
    Buffer(&'a Row),
    /// Home's row shows.
    Home,
    /// Deleted, or nowhere.
    Nothing,
}

/// The rule of `live_nodes`, for one node. `home` is `None` when home does not hold the node, else its
/// status.
pub(crate) fn resolve<'a>(winner: Option<&'a Row>, home: Option<Status>) -> Resolved<'a> {
    match winner {
        Some(w) if w.deleted => Resolved::Nothing,
        Some(w) if w.status() == Status::Passing => Resolved::Buffer(w),
        Some(w) => match home {
            Some(Status::Passing) => Resolved::Home,
            _ => Resolved::Buffer(w),
        },
        None if home.is_some() => Resolved::Home,
        None => Resolved::Nothing,
    }
}

/// A search hit's candidates, merged: the buffer's hits and home's hits not overridden, nearest first,
/// `k` of them.
pub(crate) fn merge_hits(mut buffer: Vec<LiveHit>, home: Vec<LiveHit>, overridden: &HashSet<String>, k: usize) -> Vec<LiveHit> {
    buffer.extend(home.into_iter().filter(|h| !overridden.contains(&h.hit.node_id)));
    buffer.sort_by(|a, b| a.hit.distance.total_cmp(&b.hit.distance).then_with(|| a.hit.node_id.cmp(&b.hit.node_id)));
    buffer.truncate(k);
    buffer
}

/// Cosine distance, as the map's search measures it: 1 - cos.
pub(crate) fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += *x as f64 * *y as f64;
        na += *x as f64 * *x as f64;
        nb += *y as f64 * *y as f64;
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    (1.0 - dot / (na.sqrt() * nb.sqrt())) as f32
}

fn keeps(filter: &MapFilter, category: &str, kind: Option<ObjectKind>, modality: Modality) -> bool {
    (filter.categories.is_empty() || filter.categories.iter().any(|c| c == category))
        && (filter.object_kinds.is_empty() || kind.map(|k| filter.object_kinds.contains(&k)).unwrap_or(false))
        && (filter.modalities.is_empty() || filter.modalities.contains(&modality))
}

// ---- home at the pin -----------------------------------------------------------------------------

/// A home node with what the live reads need of it.
#[derive(Clone, Debug)]
pub(crate) struct HomeNode {
    pub node: NodeRecord,
    pub object_kind: Option<ObjectKind>,
    pub status: Status,
    pub block: Option<Block>,
}

fn col<'a, T: 'static>(b: &'a RecordBatch, table: &str, name: &str) -> Result<&'a T, Error> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<T>())
        .ok_or_else(|| Error::Store(format!("{table}.{name} is missing or not the expected type")))
}

fn opt(a: &StringArray, i: usize) -> Option<String> {
    (!a.is_null(i)).then(|| a.value(i).to_string())
}

fn text(a: &StringArray, i: usize) -> String {
    opt(a, i).unwrap_or_default()
}

fn decode_nodes(b: &RecordBatch, t: &str) -> Result<Vec<NodeRecord>, Error> {
    let s = |n: &str| col::<StringArray>(b, t, n);
    let f = |n: &str| col::<Float64Array>(b, t, n);
    let (id, cat, modality, txt, title, asset, project) =
        (s("id")?, s("category")?, s("modality")?, s("text")?, s("title")?, s("asset_ref")?, s("project")?);
    let (first, last, meta, run, read, block, dflt) =
        (s("ts_first")?, s("ts_last")?, s("meta")?, s("run_id")?, s("read_by")?, s("block_id")?, s("default_embedding")?);
    let (x, y, x3, y3, z3) = (f("x")?, f("y")?, f("x3")?, f("y3")?, f("z3")?);
    let mut out = Vec::with_capacity(b.num_rows());
    for i in 0..b.num_rows() {
        let m = text(modality, i);
        out.push(NodeRecord {
            id: text(id, i),
            category: text(cat, i),
            modality: Modality::parse(&m).ok_or_else(|| Error::Store(format!("{t}: modality {m:?}")))?,
            text: text(txt, i),
            title: text(title, i),
            asset_ref: text(asset, i),
            project: text(project, i),
            ts_first: text(first, i),
            ts_last: text(last, i),
            meta: text(meta, i),
            run_id: opt(run, i),
            read_by: opt(read, i),
            block_id: opt(block, i),
            default_embedding: text(dflt, i),
            x: x.value(i),
            y: y.value(i),
            x3: x3.value(i),
            y3: y3.value(i),
            z3: z3.value(i),
        });
    }
    Ok(out)
}

/// The block's status as home keeps it: its `status` column, or `status_of(text)` where there is none.
fn status_at(b: &RecordBatch, t: &str, i: usize) -> Result<Status, Error> {
    let from_text = || -> Result<Status, Error> { Ok(status_of(col::<StringArray>(b, t, "text")?.value(i))) };
    match b.column_by_name("status").and_then(|c| c.as_any().downcast_ref::<StringArray>()) {
        Some(s) if !s.is_null(i) => match s.value(i) {
            "missed" => Ok(Status::Missed),
            "passing" => Ok(Status::Passing),
            _ => from_text(),
        },
        _ => from_text(),
    }
}

fn decode_beats(b: &RecordBatch, t: &str) -> Result<Vec<(BeatRecord, Status)>, Error> {
    let s = |n: &str| col::<StringArray>(b, t, n);
    let n = |c: &str| col::<Int64Array>(b, t, c);
    let mut out = Vec::new();
    for i in 0..b.num_rows() {
        out.push((
            BeatRecord {
                id: text(s("id")?, i),
                session: text(s("session")?, i),
                fingerprint: text(s("fingerprint")?, i),
                seq: n("seq")?.value(i),
                text: text(s("text")?, i),
                ts: text(s("ts")?, i),
                first_seq: n("first_seq")?.value(i),
                last_seq: n("last_seq")?.value(i),
                run_id: opt(s("run_id")?, i),
            },
            status_at(b, t, i)?,
        ));
    }
    Ok(out)
}

fn decode_tiles(b: &RecordBatch, t: &str) -> Result<Vec<(TileRecord, Status)>, Error> {
    let s = |n: &str| col::<StringArray>(b, t, n);
    let n = |c: &str| col::<Int64Array>(b, t, c);
    let kids = col::<ListArray>(b, t, "children")?;
    let mut out = Vec::new();
    for i in 0..b.num_rows() {
        let children = if kids.is_null(i) {
            Vec::new()
        } else {
            let v = kids.value(i);
            let a = v.as_any().downcast_ref::<StringArray>().ok_or_else(|| Error::Store(format!("{t}.children is not text")))?;
            (0..a.len()).map(|j| a.value(j).to_string()).collect()
        };
        out.push((
            TileRecord {
                id: text(s("id")?, i),
                session: text(s("session")?, i),
                narration_fp: text(s("narration_fp")?, i),
                rollup_fp: text(s("rollup_fp")?, i),
                rank: n("rank")?.value(i),
                seq: n("seq")?.value(i),
                lo: n("lo")?.value(i),
                hi: n("hi")?.value(i),
                text: text(s("text")?, i),
                children,
                ts: text(s("ts")?, i),
                run_id: text(s("run_id")?, i),
            },
            status_at(b, t, i)?,
        ));
    }
    Ok(out)
}

pub(crate) fn decode_edges(b: &RecordBatch, t: &str) -> Result<Vec<EdgeRecord>, Error> {
    let s = |n: &str| col::<StringArray>(b, t, n);
    let f = |n: &str| col::<Float64Array>(b, t, n);
    // A2 (stage 3.5): a project bucket's `edges` has `meta`; the store's own has not, and reads None
    let meta = b.column_by_name("meta").and_then(|c| c.as_any().downcast_ref::<StringArray>());
    let mut out = Vec::new();
    for i in 0..b.num_rows() {
        out.push(EdgeRecord {
            id: text(s("id")?, i),
            src: text(s("src")?, i),
            dst: text(s("dst")?, i),
            relation: text(s("relation")?, i),
            valence: f("valence")?.value(i),
            hot: f("hot")?.value(i),
            central: f("central")?.value(i),
            ts: text(s("ts")?, i),
            source_session: text(s("source_session")?, i),
            meta: meta.and_then(|m| (!m.is_null(i)).then(|| m.value(i).to_string())),
        });
    }
    Ok(out)
}

/// Map rows as vector records: label by label, a label whose vector is null left out.
pub(crate) fn decode_map(b: &RecordBatch, t: &str) -> Result<Vec<VectorRecord>, Error> {
    let schema = b.schema();
    let labels = vector_columns(&schema);
    let (id, cat, kind, modality) =
        (col::<StringArray>(b, t, "node_id")?, col::<StringArray>(b, t, "category")?, col::<StringArray>(b, t, "object_kind")?, col::<StringArray>(b, t, "modality")?);
    let mut per = Vec::new();
    for l in labels.keys() {
        per.push((
            l.clone(),
            col::<FixedSizeListArray>(b, t, l)?,
            col::<StringArray>(b, t, &format!("{l}_setup"))?,
            col::<StringArray>(b, t, &format!("{l}_status"))?,
        ));
    }
    let mut out = Vec::new();
    for i in 0..b.num_rows() {
        let mut vectors = BTreeMap::new();
        for (l, v, s, st) in &per {
            if v.is_null(i) {
                continue;
            }
            let a = v.value(i);
            let values = a.as_any().downcast_ref::<Float32Array>().ok_or_else(|| Error::Store(format!("{t}.{l} is not float32")))?;
            let status = match opt(st, i).as_deref() {
                Some("current") => VectorStatus::Current,
                _ => VectorStatus::NotCurrent,
            };
            vectors.insert(l.clone(), Embedding { vector: values.values().to_vec(), setup: opt(s, i), status });
        }
        let m = text(modality, i);
        out.push(VectorRecord {
            node_id: text(id, i),
            category: text(cat, i),
            object_kind: opt(kind, i).and_then(|k| ObjectKind::parse(&k)),
            modality: Modality::parse(&m).ok_or_else(|| Error::Store(format!("{t}: modality {m:?}")))?,
            vectors,
        });
    }
    Ok(out)
}

/// The home nodes among `ids`, at the pin, with their kind, block and status.
pub(crate) async fn home_nodes(store: &Store, t: &Tables, pin: &Option<StoreVersion>, ids: &[String]) -> Result<HashMap<String, HomeNode>, Error> {
    let mut out = HashMap::new();
    if ids.is_empty() {
        return Ok(out);
    }
    let nodes = home_at(store, &t.nodes, pin).await?;
    let mut found = Vec::new();
    for b in select_in(&nodes, &t.nodes, "id", ids, &NODE_COLUMNS).await? {
        found.extend(decode_nodes(&b, &t.nodes)?);
    }
    let mut kinds: HashMap<String, Option<ObjectKind>> = HashMap::new();
    match home_at(store, &t.map, pin).await {
        Ok(map) => {
            for b in select_in(&map, &t.map, "node_id", ids, &["node_id", "object_kind"]).await? {
                let (id, kind) = (col::<StringArray>(&b, &t.map, "node_id")?, col::<StringArray>(&b, &t.map, "object_kind")?);
                for i in 0..b.num_rows() {
                    kinds.insert(text(id, i), opt(kind, i).and_then(|k| ObjectKind::parse(&k)));
                }
            }
        }
        Err(Error::Store(m)) if m.starts_with("no table ") || m.contains("was not found") => {}
        Err(e) => return Err(e),
    }
    let block_ids: Vec<String> = found.iter().filter_map(|n| n.block_id.clone()).collect();
    let mut blocks: HashMap<String, (Block, Status)> = HashMap::new();
    if !block_ids.is_empty() {
        let beats = home_at(store, &t.beats, pin).await?;
        for b in read_all_in(&beats, &t.beats, "id", &block_ids).await? {
            for (r, s) in decode_beats(&b, &t.beats)? {
                blocks.insert(r.id.clone(), (Block::Beat(r), s));
            }
        }
        let tiles = home_at(store, &t.tiles, pin).await?;
        for b in read_all_in(&tiles, &t.tiles, "id", &block_ids).await? {
            for (r, s) in decode_tiles(&b, &t.tiles)? {
                blocks.insert(r.id.clone(), (Block::Tile(r), s));
            }
        }
    }
    for node in found {
        // a node naming a block home does not hold is not passing: its block is absent
        let (block, status) = match node.block_id.as_ref().map(|b| blocks.get(b)) {
            Some(Some((b, s))) => (Some(b.clone()), *s),
            Some(None) => (None, Status::Missed),
            None => (None, Status::Passing),
        };
        let object_kind = kinds.get(&node.id).copied().flatten();
        out.insert(node.id.clone(), HomeNode { node, object_kind, status, block });
    }
    Ok(out)
}

const NODE_COLUMNS: [&str; 19] = [
    "id", "category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta", "run_id",
    "read_by", "block_id", "default_embedding", "x", "y", "x3", "y3", "z3",
];

/// Every column of the rows whose `key` is one of `values`.
pub(crate) async fn read_all_in(tbl: &lancedb::Table, table: &str, key: &str, values: &[String]) -> Result<Vec<RecordBatch>, Error> {
    let mut out = Vec::new();
    for chunk in values.chunks(256) {
        let t0 = std::time::Instant::now();
        let mut got: Vec<RecordBatch> = tbl
            .query()
            .only_if(format!("{key} IN {}", sql_in(chunk)?))
            .execute()
            .await
            .map_err(|e| Error::Store(format!("{table}: {e}")))?
            .try_collect()
            .await
            .map_err(|e| Error::Store(format!("{table}: {e}")))?;
        crate::readlog::batches(table, "query in", t0, &got, Some(key));
        out.append(&mut got);
    }
    Ok(out)
}

/// Decoded buffer rows whose `key` matches one of `values`: served from the in-memory cache for
/// the standard buffer, or scanned from the table otherwise.
pub(crate) async fn buffer_rows(store: &Store, t: &Tables, key: &str, values: &[String]) -> Result<Vec<Row>, Error> {
    if !store.buffer_cached(&t.buffer) {
        let buffer = open_table(store, &t.buffer).await?;
        return read_rows(&buffer, &t.buffer, key, values).await;
    }
    if values.is_empty() {
        return Ok(Vec::new());
    }
    let filter = format!("{key} IN {}", sql_in(values)?);
    let (_, _, batches) = store.buffer_cache().query(store, Some(&filter), None, None).await?;
    let mut out = Vec::new();
    for b in &batches {
        out.extend(decode(b)?);
    }
    Ok(out)
}

/// Every row of the buffer (ready and not-ready), decoded.
pub(crate) async fn all_buffer_rows(store: &Store, t: &Tables) -> Result<Vec<Row>, Error> {
    if store.buffer_cached(&t.buffer) {
        let (_, _, batches) = store.buffer_cache().query(store, None, None, None).await?;
        let mut out = Vec::new();
        for b in &batches {
            out.extend(decode(b)?);
        }
        return Ok(out);
    }
    let tbl = open_table(store, &t.buffer).await?;
    let batches: Vec<RecordBatch> = tbl
        .query()
        .limit(i32::MAX as usize)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.buffer)))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.buffer)))?;
    let mut out = Vec::new();
    for b in &batches {
        out.extend(decode(b)?);
    }
    Ok(out)
}

/// Read-only snapshot of every row currently in `hot_buffer` (bypassing cache when `fresh` is true so
/// Stage 2's pre-commit compare-and-skip always observes the newest Lance commit).
pub async fn hot_buffer_rows(store: &Store, fresh: bool) -> Result<Vec<Row>, Error> {
    let t = Tables::standard();
    if !fresh {
        return all_buffer_rows(store, &t).await;
    }
    let tbl = open_table(store, &t.buffer).await?;
    let batches: Vec<RecordBatch> = tbl
        .query()
        .limit(i32::MAX as usize)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.buffer)))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.buffer)))?;
    let mut out = Vec::new();
    for b in &batches {
        out.extend(decode(b)?);
    }
    Ok(out)
}

/// Read-only fresh lookup of `hot_buffer` rows for a specific set of `node_id`s (for compare-and-skip).
pub async fn hot_buffer_rows_for(store: &Store, node_ids: &[String]) -> Result<Vec<Row>, Error> {
    if node_ids.is_empty() {
        return Ok(Vec::new());
    }
    let t = Tables::standard();
    let tbl = open_table(store, &t.buffer).await?;
    read_rows(&tbl, &t.buffer, "node_id", node_ids).await
}

/// Every ready row of the buffer, decoded.
pub(crate) async fn ready_rows(store: &Store, t: &Tables) -> Result<Vec<Row>, Error> {
    if store.buffer_cached(&t.buffer) {
        let (_, _, batches) = store.buffer_cache().query(store, Some("ready = true"), None, None).await?;
        let mut out = Vec::new();
        for b in &batches {
            out.extend(decode(b)?);
        }
        return Ok(out);
    }
    let tbl = open_table(store, &t.buffer).await?;
    let batches: Vec<RecordBatch> = tbl
        .query()
        .only_if("ready = true")
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.buffer)))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.buffer)))?;
    let mut out = Vec::new();
    for b in &batches {
        out.extend(decode(b)?);
    }
    Ok(out)
}

fn dedupe(ids: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    ids.iter().filter(|i| seen.insert(i.as_str())).cloned().collect()
}

// ---- the five reads ------------------------------------------------------------------------------

/// Each id asked, once, in the order asked, as every read sees it now (the promise of part 5).
pub async fn live_nodes(store: &Store, ids: &[String]) -> Result<Vec<LiveNode>, Error> {
    live_nodes_in_vis(store, &Tables::standard(), ids, Visibility::ReadyOnly).await
}

/// Like [`live_nodes`], with explicit [`Visibility`].
pub async fn live_nodes_with_visibility(store: &Store, ids: &[String], vis: Visibility) -> Result<Vec<LiveNode>, Error> {
    live_nodes_in_vis(store, &Tables::standard(), ids, vis).await
}

pub(crate) async fn live_nodes_in(store: &Store, t: &Tables, ids: &[String]) -> Result<Vec<LiveNode>, Error> {
    live_nodes_in_vis(store, t, ids, Visibility::ReadyOnly).await
}

pub(crate) async fn live_nodes_in_vis(store: &Store, t: &Tables, ids: &[String], vis: Visibility) -> Result<Vec<LiveNode>, Error> {
    let ids = dedupe(ids);
    let rows = buffer_rows(store, t, "node_id", &ids).await?;
    let wins = winners_with_visibility(&rows, vis);
    let pin = pinned(store, t).await?;
    let home = home_nodes(store, t, &pin, &ids).await?;
    let mut out = Vec::new();
    for id in &ids {
        let h = home.get(id);
        match resolve(wins.get(id).copied(), h.map(|h| h.status)) {
            Resolved::Buffer(w) => {
                let b = w.body.as_ref().expect("a passing or missed row has a body");
                out.push(LiveNode {
                    node: b.node.clone(),
                    object_kind: b.object_kind,
                    status: b.status,
                    block: b.block.clone(),
                    source: Source::Buffer(w.id.clone()),
                });
            }
            Resolved::Home => {
                let h = h.expect("resolved to home");
                out.push(LiveNode {
                    node: h.node.clone(),
                    object_kind: h.object_kind,
                    status: h.status,
                    block: h.block.clone(),
                    source: Source::Home,
                });
            }
            Resolved::Nothing => {}
        }
    }
    Ok(out)
}

/// For each id `live_nodes` would return: the winner's vectors over home's, label by label; home's alone
/// when home is the source; none for a missed instance.
pub async fn live_vectors(store: &Store, ids: &[String]) -> Result<Vec<VectorRecord>, Error> {
    live_vectors_in(store, &Tables::standard(), ids).await
}

pub(crate) async fn live_vectors_in(store: &Store, t: &Tables, ids: &[String]) -> Result<Vec<VectorRecord>, Error> {
    let live = live_nodes_in(store, t, ids).await?;
    let wanted: Vec<String> = live.iter().filter(|n| !(n.status == Status::Missed && n.source != Source::Home)).map(|n| n.node.id.clone()).collect();
    let pin = pinned(store, t).await?;
    let mut home: HashMap<String, VectorRecord> = HashMap::new();
    match home_at(store, &t.map, &pin).await {
        Ok(map) => {
            for b in read_all_in(&map, &t.map, "node_id", &wanted).await? {
                for r in decode_map(&b, &t.map)? {
                    home.insert(r.node_id.clone(), r);
                }
            }
        }
        Err(Error::Store(m)) if m.starts_with("no table ") || m.contains("was not found") => {}
        Err(e) => return Err(e),
    }
    let ids_of: Vec<String> = live
        .iter()
        .filter_map(|n| match &n.source {
            Source::Buffer(i) => Some(i.0.clone()),
            Source::Home => None,
        })
        .collect();
    let bodies: HashMap<String, Row> =
        buffer_rows(store, t, "instance_id", &ids_of).await?.into_iter().map(|r| (r.id.0.clone(), r)).collect();
    let mut out = Vec::new();
    for n in &live {
        match &n.source {
            Source::Home => {
                if let Some(r) = home.get(&n.node.id) {
                    out.push(r.clone());
                }
            }
            Source::Buffer(i) => {
                if n.status == Status::Missed {
                    continue;
                }
                let Some(body) = bodies.get(&i.0).and_then(|r| r.body.as_ref()) else { continue };
                let mut vectors = home.get(&n.node.id).map(|r| r.vectors.clone()).unwrap_or_default();
                for (l, e) in &body.vectors {
                    vectors.insert(l.clone(), e.clone());
                }
                out.push(VectorRecord {
                    node_id: n.node.id.clone(),
                    category: body.node.category.clone(),
                    object_kind: body.object_kind,
                    modality: body.node.modality,
                    vectors,
                });
            }
        }
    }
    Ok(out)
}

/// Every edge with an end among `node_ids`, home's and the ready winners' together, each id once, the
/// buffer's copy winning; none with an end whose node is deleted. Ordered by id.
pub async fn live_edges(store: &Store, node_ids: &[String]) -> Result<Vec<EdgeRecord>, Error> {
    live_edges_in(store, &Tables::standard(), node_ids).await
}

pub(crate) async fn live_edges_in(store: &Store, t: &Tables, node_ids: &[String]) -> Result<Vec<EdgeRecord>, Error> {
    let ids = dedupe(node_ids);
    let wanted: HashSet<&str> = ids.iter().map(String::as_str).collect();
    let rows = ready_rows(store, t).await?;
    let wins = winners(&rows);
    let deleted: HashSet<&str> = wins.iter().filter(|(_, w)| w.deleted).map(|(n, _)| n.as_str()).collect();
    // An edge removed through the buffer is hidden whenever its removal is newer than the copy
    let removals = super::removals::newest(&super::removals::removal_rows(store, t).await?);
    let pin = pinned(store, t).await?;
    let mut edges: BTreeMap<String, (Option<InstanceId>, EdgeRecord)> = BTreeMap::new();
    if !ids.is_empty() {
        let tbl = home_at(store, &t.edges, &pin).await?;
        for chunk in ids.chunks(256) {
            let list = sql_in(chunk)?;
            let batches: Vec<RecordBatch> = tbl
                .query()
                .only_if(format!("src IN {list} OR dst IN {list}"))
                .execute()
                .await
                .map_err(|e| Error::Store(format!("{}: {e}", t.edges)))?
                .try_collect()
                .await
                .map_err(|e| Error::Store(format!("{}: {e}", t.edges)))?;
            for b in &batches {
                for e in decode_edges(b, &t.edges)? {
                    edges.insert(e.id.clone(), (None, e));
                }
            }
        }
    }
    for w in wins.values() {
        let Some(body) = &w.body else { continue };
        for e in &body.edges {
            if !(wanted.contains(e.src.as_str()) || wanted.contains(e.dst.as_str())) {
                continue;
            }
            let newer = match edges.get(&e.id) {
                Some((Some(have), _)) => w.id > *have,
                _ => true,
            };
            if newer {
                edges.insert(e.id.clone(), (Some(w.id.clone()), e.clone()));
            }
        }
    }
    Ok(edges
        .into_values()
        .filter(|(copy, e)| !super::removals::removed(&removals, &e.id, copy.as_ref()))
        .map(|(_, e)| e)
        .filter(|e| !deleted.contains(e.src.as_str()) && !deleted.contains(e.dst.as_str()))
        .collect())
}

/// The `k` live nodes nearest `query` in the `embedding_type` column, nearest first (the promise of part 5).
pub async fn live_nearest(
    store: &Store,
    embedding_type: &str,
    query: &[f32],
    filter: &MapFilter,
    k: usize,
) -> Result<Vec<LiveHit>, Error> {
    live_nearest_in(store, &Tables::standard(), embedding_type, query, filter, k).await
}

pub(crate) async fn live_nearest_in(
    store: &Store,
    t: &Tables,
    embedding_type: &str,
    query: &[f32],
    filter: &MapFilter,
    k: usize,
) -> Result<Vec<LiveHit>, Error> {
    let pin = pinned(store, t).await?;
    let map = home_at(store, &t.map, &pin).await?;
    let schema = map.schema().await.map_err(store_err)?;
    let columns = vector_columns(&schema);
    check_query(&columns, embedding_type, query.len())?;
    let predicate = filter_sql(embedding_type, filter)?;
    if k == 0 {
        return Ok(Vec::new());
    }
    let rows = ready_rows(store, t).await?;
    let wins = winners(&rows);
    // a home row whose node has a passing or deleted winner is replaced by it, or dropped
    let overridden: HashSet<String> =
        wins.iter().filter(|(_, w)| w.deleted || w.status() == Status::Passing).map(|(n, _)| n.clone()).collect();

    let mut buffer_hits = Vec::new();
    for (node, w) in &wins {
        if w.deleted || w.status() != Status::Passing {
            continue;
        }
        let Some(b) = &w.body else { continue };
        let Some(e) = b.vectors.get(embedding_type) else { continue };
        if e.status != VectorStatus::Current || !keeps(filter, &b.node.category, b.object_kind, b.node.modality) {
            continue;
        }
        buffer_hits.push(LiveHit {
            hit: MapHit {
                node_id: node.clone(),
                category: b.node.category.clone(),
                object_kind: b.object_kind,
                modality: b.node.modality,
                distance: cosine_distance(query, &e.vector),
            },
            source: Source::Buffer(w.id.clone()),
        });
    }

    // enough home rows that `k` remain once the overridden ones are dropped
    let batches: Vec<RecordBatch> = map
        .vector_search(query.to_vec())
        .map_err(store_err)?
        .column(embedding_type)
        .distance_type(lancedb::DistanceType::Cosine)
        .minimum_nprobes(20)
        .map_err(store_err)?
        .maximum_nprobes(None)
        .map_err(store_err)?
        .only_if(predicate)
        .select(Select::Columns(["node_id", "category", "object_kind", "modality"].iter().map(|c| c.to_string()).collect()))
        .limit(k + overridden.len())
        .execute()
        .await
        .map_err(|e| Error::Store(format!("live_nearest on {}.{embedding_type}: {e}", t.map)))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("live_nearest on {}.{embedding_type}: {e}", t.map)))?;
    let mut home_hits = Vec::new();
    for b in &batches {
        let (id, cat, kind, modality) = (
            col::<StringArray>(b, &t.map, "node_id")?,
            col::<StringArray>(b, &t.map, "category")?,
            col::<StringArray>(b, &t.map, "object_kind")?,
            col::<StringArray>(b, &t.map, "modality")?,
        );
        let dist = col::<Float32Array>(b, &t.map, "_distance")?;
        for i in 0..b.num_rows() {
            let m = text(modality, i);
            home_hits.push(LiveHit {
                hit: MapHit {
                    node_id: text(id, i),
                    category: text(cat, i),
                    object_kind: opt(kind, i).and_then(|k| ObjectKind::parse(&k)),
                    modality: Modality::parse(&m).ok_or_else(|| Error::Store(format!("{}: modality {m:?}", t.map)))?,
                    distance: dist.value(i),
                },
                source: Source::Home,
            });
        }
    }
    Ok(merge_hits(buffer_hits, home_hits, &overridden, k))
}

/// Refuse an unknown task type or a query of the wrong length, naming what the map has (as `nearest`).
fn check_query(columns: &BTreeMap<String, i32>, embedding_type: &str, len: usize) -> Result<(), Error> {
    let has = || columns.iter().map(|(l, w)| format!("{l} ({w} wide)")).collect::<Vec<_>>().join(", ");
    let Some(width) = columns.get(embedding_type) else {
        return Err(Error::Store(format!(
            "live_nearest: the map has no column for the embedding task type {embedding_type:?}; its vector columns are: {}",
            has()
        )));
    };
    if len != *width as usize {
        return Err(Error::Store(format!(
            "live_nearest: the query has {len} values; the map's {embedding_type} column is {width} wide"
        )));
    }
    Ok(())
}

/// The prefilter: the status, a vector present, then each non-empty list.
fn filter_sql(label: &str, filter: &MapFilter) -> Result<String, Error> {
    let mut parts = vec![format!("{label}_status = 'current'"), format!("{label} IS NOT NULL")];
    if !filter.categories.is_empty() {
        parts.push(format!("category IN {}", sql_in(&filter.categories)?));
    }
    if !filter.object_kinds.is_empty() {
        let v: Vec<String> = filter.object_kinds.iter().map(|k| k.as_str().to_string()).collect();
        parts.push(format!("object_kind IN {}", sql_in(&v)?));
    }
    if !filter.modalities.is_empty() {
        let v: Vec<String> = filter.modalities.iter().map(|m| m.as_str().to_string()).collect();
        parts.push(format!("modality IN {}", sql_in(&v)?));
    }
    Ok(parts.join(" AND "))
}

/// The home tables' version the last finished flush recorded; `None` before the first. Changes nothing.
pub async fn last_flush(store: &Store) -> Result<Option<StoreVersion>, Error> {
    pinned(store, &Tables::standard()).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hot_buffer::rows::tests::{beat_instance, prov};
    use crate::hot_buffer::Instance;

    fn row(id: &str, node: &str, ready: bool, status: Status, deleted: bool) -> Row {
        let mut b: Instance = beat_instance("s", 1, ready);
        b.node.id = node.into();
        b.status = status;
        Row {
            id: InstanceId(id.into()),
            node_id: node.into(),
            ready,
            deleted,
            body: (!deleted).then_some(b),
            provenance: prov(),
            written_at: "w".into(),
        }
    }

    #[test]
    fn the_winner_is_the_newest_ready_passing_or_deleted_else_the_newest_missed() {
        let rows = [
            row("a1", "n", true, Status::Passing, false),
            row("a2", "n", true, Status::Passing, false),
            row("a3", "n", false, Status::Passing, false), // building: counts for nothing
            row("a4", "n", true, Status::Missed, false),   // newer, but missed
        ];
        assert_eq!(winner(&rows).unwrap().id.0, "a2");
        let rows = [row("b1", "m", true, Status::Missed, false), row("b2", "m", true, Status::Missed, false)];
        assert_eq!(winner(&rows).unwrap().id.0, "b2");
        let rows = [row("c1", "d", true, Status::Passing, false), row("c2", "d", true, Status::Passing, true)];
        assert!(winner(&rows).unwrap().deleted);
        let rows = [row("e1", "e", false, Status::Passing, false)];
        assert!(winner(&rows).is_none());
        let all = [row("a1", "n", true, Status::Passing, false), row("b1", "m", true, Status::Missed, false)];
        assert_eq!(winners(&all).keys().cloned().collect::<Vec<_>>(), vec!["m".to_string(), "n".to_string()]);
    }

    #[test]
    fn include_placed_visibility_respects_delete_and_passing_precedence_and_skips_malformed() {
        let nid = "object:narration:s/000001";
        // Newer ready=true deleted ALWAYS beats older ready=false Passing.
        let rows = [
            row("01900000-0000-7000-8000-000000000001", nid, false, Status::Passing, false),
            row("01900000-0000-7000-8000-000000000002", nid, true, Status::Passing, true),
        ];
        assert!(winner_with_visibility(&rows, Visibility::IncludePlaced).unwrap().deleted);

        // Newer ready=false Passing beats older ready=true Missed under IncludePlaced, but NOT ReadyOnly.
        let mut missed = row("01900000-0000-7000-8000-000000000001", nid, true, Status::Missed, false);
        if let Some(ref mut b) = missed.body {
            b.reason = Some("empty".into());
        }
        let placed = row("01900000-0000-7000-8000-000000000002", nid, false, Status::Passing, false);
        let pair = [missed, placed];
        assert_eq!(winner_with_visibility(&pair, Visibility::ReadyOnly).unwrap().id.0, "01900000-0000-7000-8000-000000000001");
        let w = winner_with_visibility(&pair, Visibility::IncludePlaced).unwrap();
        assert_eq!(w.id.0, "01900000-0000-7000-8000-000000000002");
        assert_eq!(w.body.as_ref().unwrap().status, Status::Passing);

        // Malformed ready=false row (empty text) is ignored even under IncludePlaced.
        let mut bad = row("01900000-0000-7000-8000-000000000003", nid, false, Status::Passing, false);
        bad.body.as_mut().unwrap().node.text.clear();
        assert!(winner_with_visibility(&[bad], Visibility::IncludePlaced).is_none());
    }

    #[test]
    fn a_node_resolves_by_its_winner_and_home() {
        let p = row("1", "n", true, Status::Passing, false);
        let m = row("2", "n", true, Status::Missed, false);
        let d = row("3", "n", true, Status::Passing, true);
        assert_eq!(resolve(Some(&p), Some(Status::Passing)), Resolved::Buffer(&p));
        assert_eq!(resolve(Some(&p), None), Resolved::Buffer(&p));
        assert_eq!(resolve(Some(&m), Some(Status::Passing)), Resolved::Home);
        assert_eq!(resolve(Some(&m), Some(Status::Missed)), Resolved::Buffer(&m));
        assert_eq!(resolve(Some(&m), None), Resolved::Buffer(&m));
        assert_eq!(resolve(Some(&d), Some(Status::Passing)), Resolved::Nothing);
        assert_eq!(resolve(None, Some(Status::Missed)), Resolved::Home);
        assert_eq!(resolve(None, None), Resolved::Nothing);
    }

    fn hit(id: &str, d: f32, source: Source) -> LiveHit {
        LiveHit {
            hit: MapHit { node_id: id.into(), category: "object".into(), object_kind: None, modality: Modality::Text, distance: d },
            source,
        }
    }

    #[test]
    fn a_search_merges_the_buffer_over_home_and_stays_k_long() {
        let b = InstanceId("i".into());
        let buffer = vec![hit("x", 0.05, Source::Buffer(b.clone()))];
        let home = vec![hit("x", 0.3, Source::Home), hit("y", 0.1, Source::Home), hit("gone", 0.2, Source::Home), hit("z", 0.4, Source::Home), hit("w", 0.5, Source::Home)];
        let over: HashSet<String> = ["x".to_string(), "gone".to_string()].into();
        let got = merge_hits(buffer, home, &over, 3);
        let ids: Vec<(&str, bool)> = got.iter().map(|h| (h.hit.node_id.as_str(), h.source == Source::Home)).collect();
        assert_eq!(ids, vec![("x", false), ("y", true), ("z", true)]);
    }

    #[test]
    fn cosine_distance_is_one_minus_cos() {
        assert!(cosine_distance(&[1.0, 0.0], &[1.0, 0.0]).abs() < 1e-6);
        assert!((cosine_distance(&[1.0, 0.0], &[0.0, 1.0]) - 1.0).abs() < 1e-6);
        assert!((cosine_distance(&[1.0, 0.0], &[-1.0, 0.0]) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn the_filter_keeps_like_the_prefilter() {
        let f = MapFilter { categories: vec!["object".into()], object_kinds: vec![ObjectKind::Beat], modalities: vec![] };
        assert!(keeps(&f, "object", Some(ObjectKind::Beat), Modality::Text));
        assert!(!keeps(&f, "object", Some(ObjectKind::Tile), Modality::Text));
        assert!(!keeps(&f, "object", None, Modality::Text));
        assert!(!keeps(&f, "concept", Some(ObjectKind::Beat), Modality::Text));
        assert!(keeps(&MapFilter::default(), "concept", None, Modality::Image));
        assert_eq!(
            filter_sql("embedder", &f).unwrap(),
            "embedder_status = 'current' AND embedder IS NOT NULL AND category IN ('object') AND object_kind IN ('beat')"
        );
    }
}

/// Live read tests against a live table-bucket store on fresh tables. Ignored by default; requires
/// `S3_*` environment variables.
#[cfg(test)]
pub(crate) mod live {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, RecordBatchIterator, RecordBatchReader};
    use arrow_schema::DataType;

    use super::*;
    use crate::hot_buffer::rows::tests::{beat_instance, prov};
    use crate::hot_buffer::writes::live::{fresh, run_live, types, version};
    use crate::hot_buffer::writes::{delete_nodes_in, mark_ready_in, prepare_in, write_instances_in};
    use crate::hot_buffer::Instance;

    /// Append rows to a table: the columns given by name, every other column empty text, zero, or null.
    pub(crate) async fn add(store: &Store, table: &str, n: usize, given: Vec<(&str, ArrayRef)>) {
        let tbl = open_table(store, table).await.unwrap();
        let schema = tbl.schema().await.unwrap();
        let cols: Vec<ArrayRef> = schema
            .fields()
            .iter()
            .map(|f| {
                if let Some((_, a)) = given.iter().find(|(name, _)| *name == f.name().as_str()) {
                    return a.clone();
                }
                match f.data_type() {
                    DataType::Float64 => Arc::new(Float64Array::from(vec![0.0; n])) as ArrayRef,
                    DataType::Int64 => Arc::new(Int64Array::from(vec![0i64; n])),
                    DataType::Utf8 if f.is_nullable() => Arc::new(StringArray::from(vec![None::<String>; n])),
                    DataType::Utf8 => Arc::new(StringArray::from(vec![""; n])),
                    other => panic!("give {} ({other})", f.name()),
                }
            })
            .collect();
        let b = RecordBatch::try_new(schema.clone(), cols).unwrap();
        tbl.add(Box::new(RecordBatchIterator::new(vec![Ok(b)], schema)) as Box<dyn RecordBatchReader + Send>)
            .execute()
            .await
            .unwrap();
    }

    pub(crate) fn s(v: &[&str]) -> ArrayRef {
        Arc::new(StringArray::from_iter_values(v.iter().copied()))
    }

    pub(crate) fn vecs(v: &[[f32; 3]]) -> ArrayRef {
        let item = Arc::new(arrow_schema::Field::new("item", DataType::Float32, true));
        let flat: Vec<f32> = v.iter().flatten().copied().collect();
        Arc::new(FixedSizeListArray::try_new(item, 3, Arc::new(Float32Array::from(flat)), None).unwrap())
    }

    pub(crate) fn ids(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    pub(crate) const B1: &str = "object:narration:s/000001";
    pub(crate) const B2: &str = "object:narration:s/000002";
    pub(crate) const B3: &str = "object:narration:s/000003";

    fn edited(seq: i64, text: &str, v: [f32; 3], ready: bool) -> Instance {
        let mut i = beat_instance("s", seq, ready);
        i.node.text = text.into();
        i.vectors.get_mut("embedder").unwrap().vector = v.to_vec();
        i
    }


    /// Home: two passing beats (1, 2), two concepts (x, y), three edges, one map row each.
    pub(crate) async fn seed_home(store: &Store, t: &Tables) {
        let store = store.clone();
        // home: two passing beats, two concepts, three edges, one map row each
        add(&store, &t.nodes, 4, vec![
            ("id", s(&[B1, B2, "concept:x", "concept:y"])),
            ("category", s(&["object", "object", "concept", "concept"])),
            ("modality", s(&["text"; 4])),
            ("text", s(&["home one", "home two", "x", "y"])),
            ("block_id", Arc::new(StringArray::from(vec![Some("narration:s/000001"), Some("narration:s/000002"), None, None]))),
            ("default_embedding", s(&["embedder"; 4])),
        ]).await;
        add(&store, &t.beats, 2, vec![
            ("id", s(&["narration:s/000001", "narration:s/000002"])),
            ("session", s(&["s", "s"])),
            ("seq", Arc::new(Int64Array::from(vec![1, 2]))),
            ("text", s(&["home one", "home two"])),
        ]).await;
        add(&store, &t.map, 4, vec![
            ("node_id", s(&[B1, B2, "concept:x", "concept:y"])),
            ("category", s(&["object", "object", "concept", "concept"])),
            ("object_kind", Arc::new(StringArray::from(vec![Some("beat"), Some("beat"), None, None]))),
            ("modality", s(&["text"; 4])),
            ("embedder", vecs(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.8, 0.6, 0.0]])),
            ("embedder_status", s(&["current"; 4])),
        ]).await;
        add(&store, &t.edges, 3, vec![
            ("id", s(&[&format!("{B1}|mentions|concept:x"), &format!("{B2}|mentions|concept:x"), "concept:x|rel|concept:y"])),
            ("src", s(&[B1, B2, "concept:x"])),
            ("dst", s(&["concept:x", "concept:x", "concept:y"])),
            ("relation", s(&["mentions", "mentions", "rel"])),
        ]).await;
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-hot-buffer/test-store.sh"]
    async fn hot_buffer_live_reads_lay_the_ready_winners_over_home_at_the_pin() {
        run_live(|store| async move {
            let t = fresh(&store, "reads").await;
            seed_home(&store, &t).await;
            prepare_in(&store, &t, &types()).await.unwrap();
            assert_eq!(pinned(&store, &t).await.unwrap(), None, "no flush yet");
            let home_v = (version(&store, &t.nodes).await, version(&store, &t.map).await, version(&store, &t.edges).await);

            // nothing in the buffer: home
            let l = live_nodes_in(&store, &t, &ids(&[B1, "concept:x", "concept:nowhere", B1])).await.unwrap();
            assert_eq!(l.iter().map(|n| (n.node.id.as_str(), n.source.clone())).collect::<Vec<_>>(), vec![(B1, Source::Home), ("concept:x", Source::Home)]);
            assert_eq!(l[0].status, Status::Passing);
            assert!(matches!(&l[0].block, Some(Block::Beat(b)) if b.seq == 1));
            assert_eq!(l[1].block, None);

            // a building instance is unseen; ready, it is live
            let w = write_instances_in(&store, &t, &[edited(1, "buffer one", [0.9, 0.1, 0.0], false)]).await.unwrap();
            assert_eq!(live_nodes_in(&store, &t, &ids(&[B1])).await.unwrap()[0].source, Source::Home);
            mark_ready_in(&store, &t, &w.instances).await.unwrap();
            let l = live_nodes_in(&store, &t, &ids(&[B1])).await.unwrap();
            assert_eq!((l[0].node.text.as_str(), l[0].source.clone()), ("buffer one", Source::Buffer(w.instances[0].clone())));

            // two ready instances: the newer wins
            let w2 = write_instances_in(&store, &t, &[edited(1, "buffer one, again", [0.95, 0.05, 0.0], true)]).await.unwrap();
            let l = live_nodes_in(&store, &t, &ids(&[B1])).await.unwrap();
            assert_eq!((l[0].node.text.as_str(), l[0].source.clone()), ("buffer one, again", Source::Buffer(w2.instances[0].clone())));

            // missed: hidden where home holds it passing; shown missed where nothing passes
            let missed = |seq: i64| {
                let mut i = beat_instance("s", seq, true);
                i.status = Status::Missed;
                i.vectors.clear();
                i.reason = Some("interrupted".into());
                i.node.text = "(no output)".into();
                i
            };
            let m = write_instances_in(&store, &t, &[missed(2), missed(3)]).await.unwrap();
            let l = live_nodes_in(&store, &t, &ids(&[B2, B3])).await.unwrap();
            assert_eq!(l[0].source, Source::Home);
            assert_eq!(l[0].status, Status::Passing);
            assert_eq!((l[1].source.clone(), l[1].status), (Source::Buffer(m.instances[1].clone()), Status::Missed));

            // vectors: the winner's over home's; home's alone; none for a missed instance
            let v = live_vectors_in(&store, &t, &ids(&[B1, B2, B3])).await.unwrap();
            assert_eq!(v.iter().map(|r| r.node_id.as_str()).collect::<Vec<_>>(), vec![B1, B2]);
            assert_eq!(v[0].vectors["embedder"].vector, vec![0.95, 0.05, 0.0]);
            assert_eq!(v[1].vectors["embedder"].vector, vec![0.0, 1.0, 0.0]);

            // edges: home's three and the missed beat three's own, one each by id, the buffer's copy winning
            let e = live_edges_in(&store, &t, &ids(&["concept:x"])).await.unwrap();
            assert_eq!(e.len(), 4);
            assert!(e.iter().any(|e| e.src == B3));
            let b1x = e.iter().find(|e| e.src == B1).unwrap();
            assert_eq!(b1x.valence, 0.5, "the buffer's copy");

            // a search: beat one from the buffer in place of home, still k long
            let hits = live_nearest_in(&store, &t, "embedder", &[1.0, 0.0, 0.0], &MapFilter::default(), 3).await.unwrap();
            assert_eq!(hits.len(), 3);
            assert_eq!((hits[0].hit.node_id.as_str(), hits[0].source.clone()), (B1, Source::Buffer(w2.instances[0].clone())));
            assert_eq!(hits.iter().filter(|h| h.hit.node_id == B1).count(), 1);
            let beats = MapFilter { object_kinds: vec![ObjectKind::Beat], ..Default::default() };
            let hits = live_nearest_in(&store, &t, "embedder", &[1.0, 0.0, 0.0], &beats, 5).await.unwrap();
            assert_eq!(hits.iter().map(|h| h.hit.node_id.as_str()).collect::<Vec<_>>(), vec![B1, B2], "a missed block is never returned");

            // a deleted node is gone from every read
            delete_nodes_in(&store, &t, &ids(&["concept:y"]), &prov()).await.unwrap();
            assert!(live_nodes_in(&store, &t, &ids(&["concept:y"])).await.unwrap().is_empty());
            assert!(live_vectors_in(&store, &t, &ids(&["concept:y"])).await.unwrap().is_empty());
            let e = live_edges_in(&store, &t, &ids(&["concept:x", "concept:y"])).await.unwrap();
            assert!(e.iter().all(|e| e.dst != "concept:y"), "{e:?}");
            let hits = live_nearest_in(&store, &t, "embedder", &[0.8, 0.6, 0.0], &MapFilter::default(), 3).await.unwrap();
            assert_eq!(hits.len(), 3);
            assert!(hits.iter().all(|h| h.hit.node_id != "concept:y"));

            // refusals, before searching
            let e = live_nearest_in(&store, &t, "embedder", &[1.0, 0.0], &MapFilter::default(), 3).await.unwrap_err().to_string();
            assert!(e.contains("2 values") && e.contains("3 wide"), "{e}");
            let e = live_nearest_in(&store, &t, "image_embedder", &[1.0, 0.0, 0.0], &MapFilter::default(), 3).await.unwrap_err().to_string();
            assert!(e.contains("no column") && e.contains("embedder (3 wide)"), "{e}");

            // no home table moved
            assert_eq!(home_v, (version(&store, &t.nodes).await, version(&store, &t.map).await, version(&store, &t.edges).await));

            // the pin: a flush-log row naming older versions; home read there, a later home row unseen
            let pin = StoreVersion(
                [(t.nodes.clone(), home_v.0), (t.map.clone(), home_v.1), (t.edges.clone(), home_v.2)].into_iter().collect(),
            );
            add(&store, &t.flush_log, 1, vec![
                ("flush_id", s(&["01a0f000-0000-7000-8000-000000000000"])),
                ("version", s(&[&serde_json::to_string(&pin).unwrap()])),
                ("landed", s(&["{}"])),
                ("missed", s(&["[]"])),
                ("left", s(&["[]"])),
            ]).await;
            add(&store, &t.nodes, 1, vec![
                ("id", s(&["concept:later"])),
                ("category", s(&["concept"])),
                ("modality", s(&["text"])),
                ("default_embedding", s(&["embedder"])),
            ]).await;
            assert_eq!(pinned(&store, &t).await.unwrap(), Some(pin));
            assert!(live_nodes_in(&store, &t, &ids(&["concept:later"])).await.unwrap().is_empty(), "home is read at the pin");
        })
        .await
    }
}
