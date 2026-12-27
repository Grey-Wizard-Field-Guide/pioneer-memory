// =====================================================================================================
// STANDING PROCEDURE — the Hot Buffer, the flush and data handling: raise any inconsistency or block
// explicitly, with evidence; investigate read-only; make no change to them without discussion and approval
// first. Missing data is not necessarily broken: find why before filling it. Judge by the state of the data,
// not by error types.
// =====================================================================================================

//! `land`, the flush, and the worker's run-now. The flush is the only writer of the home tables, and
//! `land` its only way to write one: rows and removals of one table in one `merge_insert`, one version.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use arrow_array::{Array, BooleanArray, RecordBatch, RecordBatchIterator, RecordBatchReader, StringArray};
use arrow_schema::SchemaRef;
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::table::{CompactionOptions, Duration, OptimizeAction};

use crate::{open_table, sql_in, store_err, Error, Status, Store, StoreVersion, Upserted};

use super::reads::{decode_edges, decode_map, home_nodes, read_all_in, winners};
use super::rows::{beat_cells, column_of, decode, edge_cells, node_cell, null_of, status_str, tile_cells, Row, Val};
use super::rules::{missing_part, next_id, now_iso};
use super::writes::Tables;
use super::{Block, EdgeRecord, InstanceId};

// ---- the types of part 5 -------------------------------------------------------------------------

/// Where a flush stops, for the demonstration and the tests: after that step, as a crash would.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushStep {
    /// The nodes are home; nothing else is.
    Nodes,
    /// Every home write has landed; the version is not recorded.
    HomeWrites,
    /// The version is recorded; nothing is removed from the buffer.
    Recorded,
    /// The checked-in instances are removed; the history is not pruned.
    Removed,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FlushOptions {
    pub stop_after: Option<FlushStep>,
}

/// A missed block the flush landed, with its reason, so downstream repair passes can retry or clear it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Missed {
    pub node_id: String,
    pub instance: InstanceId,
    pub reason: String,
}

/// An instance the flush left in the buffer because it is not complete, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Left {
    pub node_id: String,
    pub instance: InstanceId,
    pub reason: String,
}

/// Rows written home, per table, and removals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Landed {
    pub nodes: u64,
    pub vectors: u64,
    pub beats: u64,
    pub tiles: u64,
    pub edges: u64,
    pub removed_nodes: u64,
    pub removed_edges: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FlushReport {
    /// `None` when it stopped before recording.
    pub flush_id: Option<String>,
    pub stopped_after: Option<FlushStep>,
    pub landed: Landed,
    /// Instances removed from the buffer.
    pub checked_in: u64,
    pub missed: Vec<Missed>,
    pub left: Vec<Left>,
    /// The home tables' version before it and after it.
    pub before: StoreVersion,
    pub version: StoreVersion,
    /// Versions of the buffer left after it: 1 when it ran to the end.
    pub buffer_versions: u64,
}

/// Merge a landing instance's vectors over the existing home vector map, flipping any carried-forward
/// secondary-recipe vector from `Current` to `NotCurrent` when the node's text changed.
pub(crate) fn merge_home_vectors(
    home: Option<&BTreeMap<String, crate::Embedding>>,
    incoming: &BTreeMap<String, crate::Embedding>,
    text_changed: bool,
) -> BTreeMap<String, crate::Embedding> {
    let mut vectors = home.cloned().unwrap_or_default();
    if text_changed {
        for (l, emb) in vectors.iter_mut() {
            if !incoming.contains_key(l) {
                emb.status = crate::VectorStatus::NotCurrent;
            }
        }
    }
    for (l, e) in incoming {
        vectors.insert(l.clone(), e.clone());
    }
    vectors
}

/// The worker's jobs the flush's caller can run at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerJob {
    /// `lance_compact`
    Compact,
    /// `lance_optimize_indices`
    OptimizeIndices,
}

impl WorkerJob {
    pub fn job_type(self) -> &'static str {
        match self {
            WorkerJob::Compact => "lance_compact",
            WorkerJob::OptimizeIndices => "lance_optimize_indices",
        }
    }
}

// ---- land ----------------------------------------------------------------------------------------

/// Write one home table in one commit: `rows` updated where `key` matches and inserted where it does
/// not, and the rows whose `key` is in `removals` removed, all as one `merge_insert`. The flush's only
/// way to write a home table.
///
/// Rows equal to the stored ones are dropped first, and removals of keys the table does not hold; with
/// nothing left, nothing is committed and the version does not move. Refuses, before committing, a
/// `rows` whose columns are not the table's, a key given twice, and a key both in `rows` and in
/// `removals`.
pub async fn land(
    store: &Store,
    table: &str,
    key: &str,
    rows: RecordBatch,
    removals: &[String],
) -> Result<Upserted, Error> {
    land_counted(store, table, key, rows, removals).await.map(|(u, _)| u)
}

/// `land`, also counting the removals that took effect.
pub(crate) async fn land_counted(
    store: &Store,
    table: &str,
    key: &str,
    rows: RecordBatch,
    removals: &[String],
) -> Result<(Upserted, u64), Error> {
    let tbl = open_table(store, table).await?;
    let schema = tbl.schema().await.map_err(store_err)?;
    let have: Vec<(String, arrow_schema::DataType)> =
        schema.fields().iter().map(|f| (f.name().clone(), f.data_type().clone())).collect();
    let given: Vec<(String, arrow_schema::DataType)> =
        rows.schema().fields().iter().map(|f| (f.name().clone(), f.data_type().clone())).collect();
    if have != given {
        return Err(Error::Store(format!(
            "land {table}: the rows' columns are not the table's: given [{}], the table has [{}]",
            given.iter().map(|(n, t)| format!("{n} {t}")).collect::<Vec<_>>().join(", "),
            have.iter().map(|(n, t)| format!("{n} {t}")).collect::<Vec<_>>().join(", ")
        )));
    }
    let rows = RecordBatch::try_new(schema.clone(), rows.columns().to_vec())
        .map_err(|e| Error::Store(format!("land {table}: {e}")))?;
    let keys_col = rows
        .column_by_name(key)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| Error::Store(format!("land {table}: the key {key} is not a text column")))?
        .clone();
    let keys: Vec<String> = (0..keys_col.len()).map(|i| keys_col.value(i).to_string()).collect();
    let mut seen = HashSet::new();
    for k in &keys {
        if !seen.insert(k.as_str()) {
            return Err(Error::Store(format!("land {table}: the key {k:?} is given twice")));
        }
    }
    for r in removals {
        if seen.contains(r.as_str()) {
            return Err(Error::Store(format!("land {table}: the key {r:?} is both in the rows and in the removals")));
        }
    }

    // drop the rows equal to the stored ones
    let stored = read_all_in(&tbl, table, key, &keys).await?;
    let mut at: HashMap<String, (usize, usize)> = HashMap::new();
    for (bi, b) in stored.iter().enumerate() {
        let k = b.column_by_name(key).and_then(|c| c.as_any().downcast_ref::<StringArray>()).ok_or_else(|| {
            Error::Store(format!("land {table}: stored {key} is not text"))
        })?;
        for i in 0..b.num_rows() {
            at.insert(k.value(i).to_string(), (bi, i));
        }
    }
    let (mut inserted, mut updated) = (0u64, 0u64);
    let mut keep = Vec::with_capacity(keys.len());
    for (i, k) in keys.iter().enumerate() {
        match at.get(k) {
            None => {
                inserted += 1;
                keep.push(true);
            }
            Some((bi, j)) => {
                let s = &stored[*bi];
                let same = schema.fields().iter().all(|f| {
                    let a = rows.column_by_name(f.name()).expect("same columns").slice(i, 1);
                    s.column_by_name(f.name()).map(|b| b.slice(*j, 1).as_ref() == a.as_ref()).unwrap_or(false)
                });
                if !same {
                    updated += 1;
                }
                keep.push(!same);
            }
        }
    }
    let rows = datafusion::arrow::compute::filter_record_batch(&rows, &BooleanArray::from(keep))
        .map_err(|e| Error::Store(format!("land {table}: {e}")))?;

    // only removals of keys the table holds
    let mut removing: Vec<String> = Vec::new();
    for b in read_all_in(&tbl, table, key, removals).await? {
        let k = b.column_by_name(key).and_then(|c| c.as_any().downcast_ref::<StringArray>()).ok_or_else(|| {
            Error::Store(format!("land {table}: stored {key} is not text"))
        })?;
        removing.extend((0..b.num_rows()).map(|i| k.value(i).to_string()));
    }
    removing.sort();
    removing.dedup();

    if rows.num_rows() == 0 && removing.is_empty() {
        let version = tbl.version().await.map_err(store_err)?;
        return Ok((Upserted { inserted: 0, updated: 0, version }, 0));
    }
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(vec![Ok(rows)], schema.clone()));
    let mut m = tbl.merge_insert(&[key]);
    m.when_matched_update_all(None).when_not_matched_insert_all();
    if !removing.is_empty() {
        m.when_not_matched_by_source_delete(Some(format!("{key} IN {}", sql_in(&removing)?)));
    }
    let result = m.execute(reader).await.map_err(|e| Error::Store(format!("land {table}: {e}")))?;
    let version = tbl.version().await.map_err(store_err)?;
    if result.num_deleted_rows != removing.len() as u64 {
        return Err(Error::Store(format!(
            "land {table}: {} removals asked, {} rows removed (version {version})",
            removing.len(),
            result.num_deleted_rows
        )));
    }
    Ok((Upserted { inserted, updated, version }, removing.len() as u64))
}

/// A batch of `schema` from rows of named cells; a column a row does not name is null.
pub(crate) fn batch_of(schema: &SchemaRef, rows: &[Vec<(&str, Val)>]) -> Result<RecordBatch, Error> {
    let mut cols = Vec::with_capacity(schema.fields().len());
    for f in schema.fields() {
        let vals: Vec<Val> = rows
            .iter()
            .map(|r| r.iter().find(|(n, _)| *n == f.name().as_str()).map(|(_, v)| v.clone()).unwrap_or_else(|| null_of(f.data_type())))
            .collect();
        cols.push(column_of(f, vals)?);
    }
    RecordBatch::try_new(schema.clone(), cols).map_err(|e| Error::Store(format!("a batch of {}: {e}", schema.fields().len())))
}

// ---- the flush -----------------------------------------------------------------------------------

/// Land every complete ready instance home, one commit per home table changed; record the version in
/// `flush_log`; remove what it checked in; prune the buffer to its newest version (the promise of part 5).
pub async fn flush(store: &Store, options: &FlushOptions) -> Result<FlushReport, Error> {
    flush_in(store, &Tables::standard(), options).await
}

async fn versions_of(store: &Store, tables: &[String]) -> Result<StoreVersion, Error> {
    let mut out = BTreeMap::new();
    for t in tables {
        out.insert(t.clone(), open_table(store, t).await?.version().await.map_err(store_err)?);
    }
    Ok(StoreVersion(out))
}

fn s(v: &str) -> Val {
    Val::Str(Some(v.to_string()))
}

const NODE_CELLS: [&str; 18] = [
    "category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta", "run_id",
    "read_by", "block_id", "default_embedding", "x", "y", "x3", "y3", "z3",
];

pub(crate) async fn flush_in(store: &Store, t: &Tables, options: &FlushOptions) -> Result<FlushReport, Error> {
    let started = now_iso();
    let before = versions_of(store, &t.home).await?;
    let stop = options.stop_after;

    // 1. the buffer, read once
    let buffer = open_table(store, &t.buffer).await?;
    let t0 = std::time::Instant::now();
    let batches: Vec<RecordBatch> = buffer
        .query()
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.buffer)))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.buffer)))?;
    crate::readlog::batches(&t.buffer, "query", t0, &batches, None);
    let mut all: Vec<Row> = Vec::new();
    for b in &batches {
        all.extend(decode(b)?);
    }
    all.sort_by(|a, b| a.id.cmp(&b.id));

    // Edge removals read once beside the buffer: every row present now is applied by this flush
    let removal_rows = super::removals::removal_rows(store, t).await?;
    let removals_newest = super::removals::newest(&removal_rows);

    // 2. each node's winner
    let ready: Vec<Row> = all.iter().filter(|r| r.ready).cloned().collect();
    let wins = winners(&ready);

    // home as it stands, for the nodes in play and every edge end
    let mut in_play: BTreeSet<String> = wins.keys().cloned().collect();
    for w in wins.values() {
        if let Some(b) = &w.body {
            for e in &b.edges {
                in_play.insert(e.src.clone());
                in_play.insert(e.dst.clone());
            }
        }
    }
    let in_play: Vec<String> = in_play.into_iter().collect();
    let home = home_nodes(store, t, &None, &in_play).await?;

    let deleted: BTreeSet<String> = wins.iter().filter(|(_, w)| w.deleted).map(|(n, _)| n.clone()).collect();
    // winners whose node is written home; a missed one where home holds the node passing is checked in
    // without landing
    let mut landing: Vec<&Row> = Vec::new();
    for w in wins.values() {
        if w.deleted {
            continue;
        }
        let home_passing = home.get(&w.node_id).map(|h| h.status == Status::Passing).unwrap_or(false);
        if !(w.status() == Status::Missed && home_passing) {
            landing.push(w);
        }
    }
    let home_after: HashSet<String> = home
        .keys()
        .cloned()
        .chain(landing.iter().map(|w| w.node_id.clone()))
        .filter(|n| !deleted.contains(n))
        .collect();

    // edges: both ends home after this flush's node writes; an end being removed drops the edge
    let mut edges: BTreeMap<String, (InstanceId, EdgeRecord)> = BTreeMap::new();
    let mut waiting: BTreeMap<InstanceId, Vec<String>> = BTreeMap::new();
    for w in &landing {
        for e in &w.body.as_ref().expect("a landing winner has a body").edges {
            if deleted.contains(&e.src) || deleted.contains(&e.dst) {
                continue;
            }
            let missing: Vec<&String> = [&e.src, &e.dst].into_iter().filter(|n| !home_after.contains(*n)).collect();
            if missing.is_empty() {
                let newer = edges.get(&e.id).map(|(i, _)| w.id > *i).unwrap_or(true);
                if newer {
                    edges.insert(e.id.clone(), (w.id.clone(), e.clone()));
                }
            } else {
                waiting.entry(w.id.clone()).or_default().push(format!(
                    "edge {} waits for {}",
                    e.id,
                    missing.iter().map(|m| m.as_str()).collect::<Vec<_>>().join(" and ")
                ));
            }
        }
    }

    // the rows each table lands, and its removals
    let map_tbl = open_table(store, &t.map).await?;
    let map_schema = map_tbl.schema().await.map_err(store_err)?;
    let landing_ids: Vec<String> = landing.iter().map(|w| w.node_id.clone()).collect();
    let mut home_map = HashMap::new();
    for b in read_all_in(&map_tbl, &t.map, "node_id", &landing_ids).await? {
        for r in decode_map(&b, &t.map)? {
            home_map.insert(r.node_id.clone(), r);
        }
    }
    // each label's three map columns, named once
    let label_cols: Vec<(String, String, String)> = super::layout::vector_columns(&map_schema)
        .into_keys()
        .map(|l| (l.clone(), format!("{l}_setup"), format!("{l}_status")))
        .collect();

    let mut node_rows = Vec::new();
    let mut map_rows = Vec::new();
    let mut beat_rows = Vec::new();
    let mut tile_rows = Vec::new();
    let mut missed = Vec::new();
    for w in &landing {
        let b = w.body.as_ref().expect("a landing winner has a body");
        let mut cells: Vec<(&str, Val)> = vec![("id", s(&b.node.id))];
        for c in NODE_CELLS {
            cells.push((c, node_cell(&b.node, c).expect("a node column")));
        }
        node_rows.push(cells);
        let kind = Val::Str(b.object_kind.map(|k| k.as_str().to_string()));
        let base: Vec<(&str, Val)> = vec![
            ("node_id", s(&b.node.id)),
            ("category", s(&b.node.category)),
            ("object_kind", kind),
            ("modality", s(b.node.modality.as_str())),
            // the instance's own time, so a second landing of the same instance is the same row
            ("ts", s(&w.written_at)),
        ];
        match (b.status, home_map.get(&b.node.id)) {
            (Status::Passing, h) => {
                let text_changed = home.get(&b.node.id).is_some_and(|hn| hn.node.text != b.node.text);
                let vectors = merge_home_vectors(h.map(|h| &h.vectors), &b.vectors, text_changed);
                let mut cells = base;
                for (l, setup, status) in &label_cols {
                    let e = vectors.get(l);
                    cells.push((l.as_str(), Val::F32s(e.map(|e| e.vector.clone()))));
                    cells.push((setup.as_str(), Val::Str(e.and_then(|e| e.setup.clone()))));
                    cells.push((status.as_str(), Val::Str(e.map(|e| e.status.as_str().to_string()))));
                }
                map_rows.push(cells);
            }
            // a missed block has no vector: home's map row stays, or a row with none is made
            (Status::Missed, Some(_)) => {}
            (Status::Missed, None) => map_rows.push(base),
        }
        match &b.block {
            Some(Block::Beat(beat)) => {
                let mut c = beat_cells(beat);
                c.push(("status", s(status_str(b.status))));
                beat_rows.push(c);
            }
            Some(Block::Tile(tile)) => {
                let mut c = tile_cells(tile);
                c.push(("status", s(status_str(b.status))));
                tile_rows.push(c);
            }
            None => {}
        }
        if b.status == Status::Missed {
            missed.push(Missed {
                node_id: w.node_id.clone(),
                instance: w.id.clone(),
                reason: b.reason.clone().unwrap_or_default(),
            });
        }
    }


    let deleted_ids: Vec<String> = deleted.iter().cloned().collect();
    // a removed node's block, named by its home row; where a stopped flush already removed that row,
    // by the row the last recorded flush left
    let mut block_removals: Vec<String> =
        deleted_ids.iter().filter_map(|n| home.get(n)).filter_map(|h| h.node.block_id.clone()).collect();
    let gone_before: Vec<String> = deleted_ids.iter().filter(|n| !home.contains_key(*n)).cloned().collect();
    if !gone_before.is_empty() {
        let pin = super::writes::pinned(store, t).await?;
        if pin.is_some() {
            let then = home_nodes(store, t, &pin, &gone_before).await?;
            block_removals.extend(then.values().filter_map(|h| h.node.block_id.clone()));
        }
    }
    let mut edge_removals: Vec<String> = Vec::new();
    // An edge removed through the buffer is deleted from home and not landed, unless a newer instance
    // re-asserts it.
    for (edge_id, _) in &removals_newest {
        let landing_copy = edges.get(edge_id).map(|(i, _)| i.clone());
        if super::removals::removed(&removals_newest, edge_id, landing_copy.as_ref()) {
            edges.remove(edge_id);
            edge_removals.push(edge_id.clone());
        }
    }
    if !deleted_ids.is_empty() {
        let et = open_table(store, &t.edges).await?;
        let list = sql_in(&deleted_ids)?;
        let t0 = std::time::Instant::now();
        let found: Vec<RecordBatch> = et
            .query()
            .only_if(format!("src IN {list} OR dst IN {list}"))
            .execute()
            .await
            .map_err(|e| Error::Store(format!("{}: {e}", t.edges)))?
            .try_collect()
            .await
            .map_err(|e| Error::Store(format!("{}: {e}", t.edges)))?;
        crate::readlog::batches(&t.edges, "query", t0, &found, Some("src/dst IN removed"));
        for b in &found {
            edge_removals.extend(decode_edges(b, &t.edges)?.into_iter().map(|e| e.id));
        }
    }

    edge_removals.sort();
    edge_removals.dedup();
    let edge_rows: Vec<Vec<(&str, Val)>> = edges.values().map(|(_, e)| edge_cells(e)).collect();

    let mut landed = Landed::default();
    let schema_of = |name: &str| {
        let name = name.to_string();
        async move { open_table(store, &name).await?.schema().await.map_err(store_err) }
    };

    // 3. home, one land per table: the nodes first
    let (u, r) = land_counted(store, &t.nodes, "id", batch_of(&schema_of(&t.nodes).await?, &node_rows)?, &deleted_ids).await?;
    landed.nodes = u.inserted + u.updated;
    landed.removed_nodes = r;
    if stop == Some(FlushStep::Nodes) {
        return stopped(store, t, stop, landed, missed, before).await;
    }
    let (u, _) = land_counted(store, &t.map, "node_id", batch_of(&map_schema, &map_rows)?, &deleted_ids).await?;
    landed.vectors = u.inserted + u.updated;
    let (u, _) = land_counted(store, &t.beats, "id", batch_of(&schema_of(&t.beats).await?, &beat_rows)?, &block_removals).await?;
    landed.beats = u.inserted + u.updated;
    let (u, _) = land_counted(store, &t.tiles, "id", batch_of(&schema_of(&t.tiles).await?, &tile_rows)?, &block_removals).await?;
    landed.tiles = u.inserted + u.updated;
    let (u, r) = land_counted(store, &t.edges, "id", batch_of(&schema_of(&t.edges).await?, &edge_rows)?, &edge_removals).await?;
    landed.edges = u.inserted + u.updated;
    landed.removed_edges = r;
    if stop == Some(FlushStep::HomeWrites) {
        return stopped(store, t, stop, landed, missed, before).await;
    }

    // what goes out of the buffer, and what stays
    let mut out: BTreeSet<InstanceId> = BTreeSet::new();
    let mut left: Vec<Left> = Vec::new();
    let mut by_node: BTreeMap<&str, Vec<&Row>> = BTreeMap::new();
    for r in &all {
        by_node.entry(r.node_id.as_str()).or_default().push(r);
    }
    for (node, rows) in &by_node {
        let w = wins.get(*node);
        let winner_waits = w.map(|w| waiting.contains_key(&w.id)).unwrap_or(false);
        for r in rows {
            let not_ready = || {
                let why = r.body.as_ref().and_then(missing_part).unwrap_or_else(|| "complete, not marked ready".into());
                Left { node_id: r.node_id.clone(), instance: r.id.clone(), reason: format!("not ready: {why}") }
            };
            if let Some(reasons) = waiting.get(&r.id) {
                left.push(Left { node_id: r.node_id.clone(), instance: r.id.clone(), reason: reasons.join("; ") });
                continue;
            }
            match w {
                // the winner itself (landed, checked in, or a removal), or older than it: superseded
                Some(w) if r.id <= w.id => {
                    out.insert(r.id.clone());
                }
                Some(_) if r.ready && !winner_waits => {
                    out.insert(r.id.clone());
                }
                Some(_) if r.ready => left.push(Left {
                    node_id: r.node_id.clone(),
                    instance: r.id.clone(),
                    reason: "its node's winner waits for an edge".into(),
                }),
                _ => left.push(not_ready()),
            }
        }
    }

    // 4. the record
    let version = versions_of(store, &t.home).await?;
    let flush_id = next_id();
    let landed_json = serde_json::json!({
        "nodes": landed.nodes, "vectors": landed.vectors, "beats": landed.beats, "tiles": landed.tiles,
        "edges": landed.edges, "removed_nodes": landed.removed_nodes, "removed_edges": landed.removed_edges,
    });
    let listed = |v: Vec<(&String, &InstanceId, &String)>| {
        serde_json::Value::Array(
            v.into_iter()
                .map(|(n, i, r)| serde_json::json!({ "node_id": n, "instance": i.0, "reason": r }))
                .collect(),
        )
    };
    let log_row: Vec<(&str, Val)> = vec![
        ("flush_id", s(&flush_id.0)),
        ("started", s(&started)),
        ("finished", s(&now_iso())),
        ("version", s(&serde_json::to_string(&version).map_err(store_err)?)),
        ("landed", s(&landed_json.to_string())),
        ("checked_in", Val::I64(Some(out.len() as i64))),
        ("missed", s(&listed(missed.iter().map(|m| (&m.node_id, &m.instance, &m.reason)).collect()).to_string())),
        ("left", s(&listed(left.iter().map(|m| (&m.node_id, &m.instance, &m.reason)).collect()).to_string())),
    ];
    let log = open_table(store, &t.flush_log).await?;
    let log_schema = log.schema().await.map_err(store_err)?;
    let batch = batch_of(&log_schema, &[log_row])?;
    log.add(Box::new(RecordBatchIterator::new(vec![Ok(batch)], log_schema.clone())) as Box<dyn RecordBatchReader + Send>)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.flush_log)))?;
    let mut report = FlushReport {
        flush_id: Some(flush_id.0.clone()),
        stopped_after: None,
        landed,
        checked_in: 0,
        missed,
        left,
        before,
        version,
        buffer_versions: 0,
    };
    if stop == Some(FlushStep::Recorded) {
        report.stopped_after = stop;
        report.buffer_versions = buffer.list_versions().await.map_err(store_err)?.len() as u64;
        return Ok(report);
    }

    // 5. remove exactly what it checked in
    if !out.is_empty() {
        let ids: Vec<String> = out.iter().map(|i| i.0.clone()).collect();
        buffer
            .delete(format!("instance_id IN {}", sql_in(&ids)?).as_str())
            .await
            .map_err(|e| Error::Store(format!("{}: removing what the flush checked in: {e}", t.buffer)))?;
    }
    let taken: Vec<InstanceId> = removal_rows.iter().map(|(r, _)| r.clone()).collect();
    super::removals::clear(store, t, &taken).await?;
    report.checked_in = out.len() as u64;
    if stop == Some(FlushStep::Removed) {
        report.stopped_after = stop;
        report.buffer_versions = buffer.list_versions().await.map_err(store_err)?.len() as u64;
        return Ok(report);
    }

    // 6. kill the buffer's history (never pass delete_unverified=true; sweep aged orphans separately >= 6h)
    buffer
        .optimize(OptimizeAction::Compact { options: CompactionOptions::default(), remap_options: None })
        .await
        .map_err(|e| Error::Store(format!("{}: compacting: {e}", t.buffer)))?;
    buffer
        .optimize(OptimizeAction::Prune {
            older_than: Some(Duration::zero()),
            delete_unverified: Some(false),
            error_if_tagged_old_versions: Some(false),
        })
        .await
        .map_err(|e| Error::Store(format!("{}: pruning: {e}", t.buffer)))?;
    if let Err(e) = crate::writes::sweep_aged_orphans_on(
        &buffer,
        &t.buffer,
        crate::ORPHAN_TRANSIENT_MIN_AGE_HOURS,
        crate::ORPHAN_DELETE_CAP,
    )
    .await
    {
        eprintln!("flush :: {}: aged-orphan sweep skipped: {e}", t.buffer);
    }
    report.buffer_versions = buffer.list_versions().await.map_err(store_err)?.len() as u64;
    Ok(report)
}

/// Append a zero-landed version-pin row to `flush_log` recording current home table versions
/// (used after `ensure_indexes` creates new indices so live readers immediately open the indexed versions).
pub async fn record_version_pin(store: &Store) -> Result<String, Error> {
    record_version_pin_in(store, &Tables::standard()).await
}

pub(crate) async fn record_version_pin_in(store: &Store, t: &Tables) -> Result<String, Error> {
    let now = now_iso();
    let version = versions_of(store, &t.home).await?;
    let flush_id = next_id();
    let landed_json = serde_json::json!({
        "nodes": 0, "vectors": 0, "beats": 0, "tiles": 0,
        "edges": 0, "removed_nodes": 0, "removed_edges": 0,
    });
    let log_row: Vec<(&str, Val)> = vec![
        ("flush_id", s(&flush_id.0)),
        ("started", s(&now)),
        ("finished", s(&now)),
        ("version", s(&serde_json::to_string(&version).map_err(store_err)?)),
        ("landed", s(&landed_json.to_string())),
        ("checked_in", Val::I64(Some(0))),
        ("missed", s("[]")),
        ("left", s("[]")),
    ];
    let log = open_table(store, &t.flush_log).await?;
    let log_schema = log.schema().await.map_err(store_err)?;
    let batch = batch_of(&log_schema, &[log_row])?;
    log.add(Box::new(RecordBatchIterator::new(vec![Ok(batch)], log_schema.clone())) as Box<dyn RecordBatchReader + Send>)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.flush_log)))?;
    Ok(flush_id.0)
}

/// Return the newest `limit` `flush_log` entries (newest first) as `(flush_id, left_node_ids)` so
/// `/hot-buffer/held` can count consecutive flush cycles each held node has stayed in the buffer.
pub async fn recent_flush_left_nodes(store: &Store, limit: usize) -> Result<Vec<(String, HashSet<String>)>, Error> {
    let t = Tables::standard();
    let log = match open_table(store, &t.flush_log).await {
        Ok(tbl) => tbl,
        Err(Error::Store(m)) if m.starts_with("no table ") => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let batches: Vec<RecordBatch> = log
        .query()
        .select(lancedb::query::Select::Columns(vec!["flush_id".into(), "left".into()]))
        .limit(i32::MAX as usize)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.flush_log)))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.flush_log)))?;
    let mut rows: Vec<(String, HashSet<String>)> = Vec::new();
    for b in &batches {
        let ids = b.column_by_name("flush_id").and_then(|c| c.as_any().downcast_ref::<StringArray>());
        let lefts = b.column_by_name("left").and_then(|c| c.as_any().downcast_ref::<StringArray>());
        let (Some(ids), Some(lefts)) = (ids, lefts) else { continue };
        for i in 0..b.num_rows() {
            let fid = ids.value(i).to_string();
            let raw = if lefts.is_null(i) { "[]" } else { lefts.value(i) };
            let mut nodes = HashSet::new();
            if let Ok(serde_json::Value::Array(arr)) = serde_json::from_str::<serde_json::Value>(raw) {
                for item in arr {
                    if let Some(nid) = item.get("node_id").and_then(|v| v.as_str()) {
                        nodes.insert(nid.to_string());
                    }
                }
            }
            rows.push((fid, nodes));
        }
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    rows.truncate(limit);
    Ok(rows)
}

/// A report for a flush that stopped before recording.
async fn stopped(
    store: &Store,
    t: &Tables,
    stop: Option<FlushStep>,
    landed: Landed,
    missed: Vec<Missed>,
    before: StoreVersion,
) -> Result<FlushReport, Error> {
    let buffer = open_table(store, &t.buffer).await?;
    Ok(FlushReport {
        flush_id: None,
        stopped_after: stop,
        landed,
        checked_in: 0,
        missed,
        left: vec![],
        before,
        version: versions_of(store, &t.home).await?,
        buffer_versions: buffer.list_versions().await.map_err(store_err)?.len() as u64,
    })
}

// ---- the worker ----------------------------------------------------------------------------------

/// Run each job now on the worker's admin at `admin_url`, one after another. An answer other than
/// success fails with `Error::Store` naming the job. Calls nothing else.
pub async fn tell_worker(admin_url: &str, jobs: &[WorkerJob]) -> Result<(), Error> {
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(330))
        .build()
        .map_err(|e| Error::Config(format!("worker client: {e}")))?;
    for job in jobs {
        let url = format!("{}/api/plugin/job-types/{}/run", admin_url.trim_end_matches('/'), job.job_type());
        let resp = http
            .post(&url)
            .json(&serde_json::json!({ "timeout_seconds": 300 }))
            .send()
            .await
            .map_err(|e| Error::Store(format!("worker job {}: {e}", job.job_type())))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(Error::Store(format!("worker job {}: {status} {body}", job.job_type())));
        }
    }
    Ok(())
}

/// When SeaweedFS's maintenance worker last finished a job, read from the admin run history: the
/// newest `completed_at` across successful compaction and index optimization runs, or `None` if no
/// successful run is recorded. (`lance_cleanup_versions` is excluded because Datalake's `maintain.rs`
/// is the single version-cleanup owner.) Used by startup health checks to warn when background
/// maintenance has stalled.
pub async fn worker_last_finished(admin_url: &str) -> Result<Option<String>, Error> {
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .map_err(|e| Error::Config(format!("worker client: {e}")))?;
    let mut newest: Option<String> = None;
    for job in ["lance_compact", "lance_optimize_indices"] {
        let url = format!("{}/api/plugin/job-types/{job}/runs", admin_url.trim_end_matches('/'));
        let body: serde_json::Value = http
            .get(&url)
            .send()
            .await
            .map_err(|e| Error::Store(format!("worker runs {job}: {e}")))?
            .json()
            .await
            .map_err(|e| Error::Store(format!("worker runs {job}: {e}")))?;
        for run in body.get("successful_runs").and_then(|r| r.as_array()).into_iter().flatten() {
            if let Some(at) = run.get("completed_at").and_then(|a| a.as_str()) {
                if newest.as_deref().is_none_or(|n| at > n) {
                    newest = Some(at.to_string());
                }
            }
        }
    }
    Ok(newest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{home_layouts, EmbeddingType};

    #[test]
    fn a_batch_takes_named_cells_and_leaves_the_rest_null() {
        let l = home_layouts(&[EmbeddingType { label: "embedder".into(), width: 2 }]).unwrap();
        let map = l[2].1.clone();
        let b = batch_of(
            &map,
            &[vec![
                ("node_id", s("n")),
                ("category", s("object")),
                ("modality", s("text")),
                ("embedder", Val::F32s(Some(vec![1.0, 2.0]))),
                ("ts", s("t")),
            ]],
        )
        .unwrap();
        assert_eq!(b.num_rows(), 1);
        assert!(b.column_by_name("object_kind").unwrap().is_null(0));
        assert!(!b.column_by_name("embedder").unwrap().is_null(0));
        // a required column left out is refused
        assert!(batch_of(&map, &[vec![("node_id", s("n"))]]).is_err());
    }

    #[test]
    fn the_worker_jobs_are_named_as_the_admin_names_them() {
        assert_eq!(WorkerJob::Compact.job_type(), "lance_compact");
        assert_eq!(WorkerJob::OptimizeIndices.job_type(), "lance_optimize_indices");
    }
}

/// `land` and flush tests against a live table-bucket store on fresh tables. Ignored by default;
/// requires `S3_*` environment variables.
#[cfg(test)]
mod live {
    use super::*;
    use crate::hot_buffer::reads::live::{ids, seed_home, B1, B2, B3};
    use crate::hot_buffer::reads::{live_edges_in, live_nodes_in};
    use crate::hot_buffer::rows::tests::{beat_instance, node, prov};
    use crate::hot_buffer::writes::live::{fresh, run_live, types, version};
    use crate::hot_buffer::writes::{delete_nodes_in, prepare_in, write_instances_in};
    use crate::hot_buffer::Instance;
    use crate::hot_buffer::writes::pinned;

    fn edge_rows(ids_: &[&str]) -> Vec<Vec<(&'static str, Val)>> {
        ids_.iter()
            .map(|i| {
                let e = EdgeRecord {
                    id: i.to_string(),
                    src: "a".into(),
                    dst: "b".into(),
                    relation: "r".into(),
                    valence: 1.0,
                    hot: 0.0,
                    central: 0.0,
                    ts: "t".into(),
                    source_session: "s".into(),
                    meta: None,
                };
                edge_cells(&e)
            })
            .collect()
    }

    async fn all_ids(store: &Store, table: &str, key: &str) -> Vec<String> {
        let tbl = open_table(store, table).await.unwrap();
        let b: Vec<RecordBatch> = tbl.query().execute().await.unwrap().try_collect().await.unwrap();
        let mut out = Vec::new();
        for b in &b {
            let k = b.column_by_name(key).unwrap().as_any().downcast_ref::<StringArray>().unwrap();
            out.extend((0..b.num_rows()).map(|i| k.value(i).to_string()));
        }
        out.sort();
        out
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-hot-buffer/test-store.sh"]
    async fn hot_buffer_land_updates_inserts_and_removes_in_one_commit() {
        run_live(|store| async move {
            let t = fresh(&store, "land").await;
            let schema = open_table(&store, &t.edges).await.unwrap().schema().await.unwrap();
            let v0 = version(&store, &t.edges).await;
            let u = land(&store, &t.edges, "id", batch_of(&schema, &edge_rows(&["e1", "e2", "e3"])).unwrap(), &[]).await.unwrap();
            assert_eq!((u.inserted, u.updated, u.version), (3, 0, v0 + 1));

            // e1 changed, e4 new, e2 removed, e3 the same: one version
            let mut rows = edge_rows(&["e1", "e3", "e4"]);
            rows[0][4] = ("valence", Val::F64(Some(-1.0)));
            let (u, removed) =
                land_counted(&store, &t.edges, "id", batch_of(&schema, &rows).unwrap(), &ids(&["e2", "nowhere"])).await.unwrap();
            assert_eq!((u.inserted, u.updated, removed, u.version), (1, 1, 1, v0 + 2));
            assert_eq!(all_ids(&store, &t.edges, "id").await, ids(&["e1", "e3", "e4"]));

            // the same rows again: nothing committed
            let u = land(&store, &t.edges, "id", batch_of(&schema, &rows).unwrap(), &[]).await.unwrap();
            assert_eq!((u.inserted, u.updated, u.version), (0, 0, v0 + 2));
            // removals alone: one version
            let empty = batch_of(&schema, &[]).unwrap();
            let (u, removed) = land_counted(&store, &t.edges, "id", empty.clone(), &ids(&["e4"])).await.unwrap();
            assert_eq!((removed, u.version), (1, v0 + 3));

            // refusals, before committing
            let e = land(&store, &t.edges, "id", batch_of(&schema, &edge_rows(&["e9", "e9"])).unwrap(), &[]).await.unwrap_err().to_string();
            assert!(e.contains("given twice"), "{e}");
            let e = land(&store, &t.edges, "id", batch_of(&schema, &edge_rows(&["e1"])).unwrap(), &ids(&["e1"])).await.unwrap_err().to_string();
            assert!(e.contains("both in the rows and in the removals"), "{e}");
            let nodes = open_table(&store, &t.nodes).await.unwrap().schema().await.unwrap();
            let e = land(&store, &t.edges, "id", batch_of(&nodes, &[]).unwrap(), &[]).await.unwrap_err().to_string();
            assert!(e.contains("not the table's"), "{e}");
            assert_eq!(version(&store, &t.edges).await, v0 + 3);
        })
        .await
    }

    fn revised(seq: i64, text: &str) -> Instance {
        let mut i = beat_instance("s", seq, true);
        i.node.text = text.into();
        if let Some(Block::Beat(b)) = &mut i.block {
            b.text = text.into();
        }
        i
    }

    fn missed_beat(seq: i64, reason: &str) -> Instance {
        let mut i = beat_instance("s", seq, true);
        i.status = Status::Missed;
        i.vectors.clear();
        i.reason = Some(reason.into());
        i.node.text = "(no output)".into();
        i
    }

    /// The buffer of the flush tests: beat 1 revised; beat 2 missed (home holds it passing); beat 3
    /// missed and new; concept y removed; concept:new building with no vector; beat 4 with an edge to it.
    async fn scenario(store: &Store, label: &str) -> Tables {
        let t = fresh(store, label).await;
        seed_home(store, &t).await;
        prepare_in(store, &t, &types()).await.unwrap();
        let mut b4 = revised(4, "beat four");
        b4.edges.push(EdgeRecord {
            id: "object:narration:s/000004|mentions|concept:new".into(),
            src: "object:narration:s/000004".into(),
            dst: "concept:new".into(),
            relation: "mentions".into(),
            valence: 0.0,
            hot: 0.0,
            central: 0.0,
            ts: "t".into(),
            source_session: "s".into(),
            meta: None,
        });
        let mut new = beat_instance("s", 9, false);
        new.node = node("concept:new", "concept", None);
        new.object_kind = None;
        new.block = None;
        new.edges.clear();
        new.vectors.clear();
        write_instances_in(store, &t, &[revised(1, "beat one, older"), revised(1, "beat one, newer"), missed_beat(2, "empty model answer"), missed_beat(3, "interrupted"), new, b4])
            .await
            .unwrap();
        delete_nodes_in(store, &t, &ids(&["concept:y"]), &prov()).await.unwrap();
        t
    }

    /// Everything a count compares: each home table's keys, beats by status, the buffer's node ids.
    async fn counts(store: &Store, t: &Tables) -> (Vec<Vec<String>>, Vec<String>) {
        let mut home = vec![
            all_ids(store, &t.nodes, "id").await,
            all_ids(store, &t.map, "node_id").await,
            all_ids(store, &t.beats, "id").await,
            all_ids(store, &t.tiles, "id").await,
            all_ids(store, &t.edges, "id").await,
        ];
        let beats = open_table(store, &t.beats).await.unwrap();
        let b: Vec<RecordBatch> = beats.query().execute().await.unwrap().try_collect().await.unwrap();
        let mut st = Vec::new();
        for b in &b {
            let (id, s, x) = (
                b.column_by_name("id").unwrap().as_any().downcast_ref::<StringArray>().unwrap(),
                b.column_by_name("status").unwrap().as_any().downcast_ref::<StringArray>().unwrap(),
                b.column_by_name("text").unwrap().as_any().downcast_ref::<StringArray>().unwrap(),
            );
            st.extend((0..b.num_rows()).map(|i| format!("{} {} {}", id.value(i), s.value(i), x.value(i))));
        }
        st.sort();
        home.push(st);
        let mut buf = all_ids(store, &t.buffer, "node_id").await;
        buf.dedup();
        (home, buf)
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-hot-buffer/test-store.sh"]
    async fn hot_buffer_flush_lands_one_version_per_table_and_leaves_only_what_is_not_complete() {
        run_live(|store| async move {
            let t = scenario(&store, "flush").await;
            let before: Vec<u64> = futures::future::join_all(t.home.iter().map(|n| version(&store, n))).await;
            let r = flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
            let after: Vec<u64> = futures::future::join_all(t.home.iter().map(|n| version(&store, n))).await;
            // nodes, edges, map, beats changed; tiles did not
            let gained: Vec<u64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
            assert_eq!(gained, vec![1, 1, 1, 1, 0], "nodes, edges, map, beats, tiles");
            assert_eq!(r.before.0.values().copied().collect::<Vec<_>>().len(), 5);
            // beat 1 (newer), beat 3 (missed, new) and beat 4 landed; beat 2 checked in without landing
            assert_eq!(r.landed.nodes, 3);
            assert_eq!(r.landed.beats, 3);
            assert_eq!(r.landed.removed_nodes, 1);
            assert_eq!(r.landed.removed_edges, 1);
            assert_eq!(r.missed.iter().map(|m| (m.node_id.as_str(), m.reason.as_str())).collect::<Vec<_>>(), vec![(B3, "interrupted")]);
            let mut left: Vec<(String, String)> = r.left.iter().map(|l| (l.node_id.clone(), l.reason.clone())).collect();
            left.sort();
            assert_eq!(
                left,
                vec![
                    ("concept:new".to_string(), "not ready: no vector in embedder".to_string()),
                    ("object:narration:s/000004".to_string(), "edge object:narration:s/000004|mentions|concept:new waits for concept:new".to_string()),
                ]
            );
            assert_eq!(r.buffer_versions, 1);
            assert!(r.flush_id.is_some());
            assert_eq!(pinned(&store, &t).await.unwrap(), Some(r.version.clone()));

            let (home, buf) = counts(&store, &t).await;
            assert_eq!(home[0], ids(&["concept:x", B1, B2, B3, "object:narration:s/000004"]));
            assert_eq!(home[1], home[0], "one map row per node");
            assert!(home[4].iter().all(|e| !e.contains("concept:y")));
            assert!(!home[4].iter().any(|e| e.contains("concept:new")), "the waiting edge is not home");
            assert!(home[5].contains(&"narration:s/000001 passing a beat".to_string()) || home[5].iter().any(|b| b.starts_with("narration:s/000001 passing")));
            assert!(home[5].contains(&"narration:s/000003 missed a beat".to_string()), "{:?}", home[5]);
            assert!(home[5].contains(&"narration:s/000002 passing home two".to_string()), "home's passing beat two stays");
            assert_eq!(buf, ids(&["concept:new", "object:narration:s/000004"]));
            // beat one landed its newer text
            let n = live_nodes_in(&store, &t, &ids(&[B1])).await.unwrap();
            assert_eq!((n[0].node.text.as_str(), n[0].source.clone()), ("beat one, newer", crate::hot_buffer::Source::Home));

            // the other end arrives: the waiting edge lands; beat four's node, already home, lands as the same row
            let mut new = beat_instance("s", 9, true);
            new.node = node("concept:new", "concept", None);
            new.object_kind = None;
            new.block = None;
            new.edges.clear();
            write_instances_in(&store, &t, &[new]).await.unwrap();
            let v = version(&store, &t.nodes).await;
            let r2 = flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
            assert_eq!(r2.landed.edges, 1);
            assert_eq!(r2.landed.nodes, 1, "only concept:new is a new row");
            assert_eq!(version(&store, &t.nodes).await, v + 1);
            assert!(r2.left.is_empty(), "{:?}", r2.left);
            assert!(all_ids(&store, &t.edges, "id").await.contains(&"object:narration:s/000004|mentions|concept:new".to_string()));
            assert!(all_ids(&store, &t.buffer, "node_id").await.is_empty());
            let e = live_edges_in(&store, &t, &ids(&["concept:new"])).await.unwrap();
            assert_eq!(e.len(), 1);

            // a flush with nothing to do changes no home table
            let v: Vec<u64> = futures::future::join_all(t.home.iter().map(|n| version(&store, n))).await;
            let r3 = flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
            assert_eq!(r3.landed, Landed::default());
            assert_eq!(v, futures::future::join_all(t.home.iter().map(|n| version(&store, n))).await);
        })
        .await
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-hot-buffer/test-store.sh"]
    async fn hot_buffer_a_flush_stopped_at_any_step_and_run_again_ends_as_one_clean_flush() {
        run_live(|store| async move {
            let clean = scenario(&store, "clean").await;
            flush_in(&store, &clean, &FlushOptions::default()).await.unwrap();
            let want = counts(&store, &clean).await;
            for (n, step) in [FlushStep::Nodes, FlushStep::HomeWrites, FlushStep::Recorded, FlushStep::Removed].into_iter().enumerate() {
                let t = scenario(&store, &format!("stop{n}")).await;
                let before: Vec<u64> = futures::future::join_all(t.home.iter().map(|n| version(&store, n))).await;
                let pin_before = pinned(&store, &t).await.unwrap();
                let r = flush_in(&store, &t, &FlushOptions { stop_after: Some(step) }).await.unwrap();
                assert_eq!(r.stopped_after, Some(step));
                if matches!(step, FlushStep::Nodes | FlushStep::HomeWrites) {
                    assert_eq!(pinned(&store, &t).await.unwrap(), pin_before, "{step:?}: nothing recorded, reads keep the old pin");
                }
                let r = flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
                assert_eq!(r.buffer_versions, 1, "{step:?}");
                let got = counts(&store, &t).await;
                assert_eq!(got, want, "{step:?}: every count as after one clean flush");
                let after: Vec<u64> = futures::future::join_all(t.home.iter().map(|n| version(&store, n))).await;
                let gained: Vec<u64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
                assert_eq!(gained, vec![1, 1, 1, 1, 0], "{step:?}: each changed table one version over both runs");
            }

            // a removed beat, the flush stopped after its node: the rerun still removes its block row
            let t = scenario(&store, "stopbeat").await;
            flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
            delete_nodes_in(&store, &t, &ids(&[B1]), &prov()).await.unwrap();
            flush_in(&store, &t, &FlushOptions { stop_after: Some(FlushStep::Nodes) }).await.unwrap();
            assert!(all_ids(&store, &t.beats, "id").await.contains(&"narration:s/000001".to_string()));
            flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
            assert!(!all_ids(&store, &t.beats, "id").await.contains(&"narration:s/000001".to_string()));
            assert!(!all_ids(&store, &t.map, "node_id").await.contains(&B1.to_string()));
            assert!(all_ids(&store, &t.edges, "id").await.iter().all(|e| !e.contains(B1)));
        })
        .await
    }

    #[test]
    fn merge_home_vectors_flips_carried_secondary_vectors_not_current_when_text_changes() {
        let emb = |v: f32| crate::Embedding {
            vector: vec![v, 0.0],
            setup: Some("s1".into()),
            status: crate::VectorStatus::Current,
        };
        let home = BTreeMap::from([
            ("embedder".to_string(), emb(1.0)),
            ("secondary".to_string(), emb(2.0)),
        ]);
        let incoming = BTreeMap::from([("embedder".to_string(), emb(3.0))]);

        let changed = merge_home_vectors(Some(&home), &incoming, true);
        assert_eq!(changed["embedder"].status, crate::VectorStatus::Current);
        assert_eq!(changed["embedder"].vector, vec![3.0, 0.0]);
        assert_eq!(changed["secondary"].status, crate::VectorStatus::NotCurrent);

        let same = merge_home_vectors(Some(&home), &incoming, false);
        assert_eq!(same["secondary"].status, crate::VectorStatus::Current);
    }
}
