//! `prepare` and the three writes. Each write appends to the buffer, or sets `ready` on rows already
//! there, in one commit; none touches a home table.

use std::collections::{BTreeMap, HashMap, HashSet};

use arrow_array::{Array, Int64Array, RecordBatch, RecordBatchIterator, RecordBatchReader, StringArray};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::table::NewColumnTransform;

use crate::{
    declare_table, open_table, sql_in, status_of, store_err, EmbeddingType, Error, Status, Store, StoreVersion,
    EDGES, NARRATIVE_SUMMARY, NODES, NODE_EMBEDDING, SESSION_CACHE,
};

use super::layout::{buffer_layouts, vector_columns};
use super::rows::{decode, encode, Row};
use super::rules::{block_signals, check_instances, missing_part, next_id, now_iso, ordered};
use super::{Block, Instance, InstanceId, Provenance, Written, FLUSH_LOG, HOT_BUFFER};

/// The tables one buffer works against. The standard names in the store's namespace, or fresh ones in
/// a test.
#[derive(Clone, Debug)]
pub(crate) struct Tables {
    pub buffer: String,
    pub flush_log: String,
    pub nodes: String,
    pub beats: String,
    pub tiles: String,
    pub map: String,
    pub edges: String,
    /// Every home table a flush versions: the eight, or a test's own.
    pub home: Vec<String>,
    /// Edge-removals table: one row per edge removed through the buffer.
    pub edge_removals: String,
}

impl Tables {
    pub fn standard() -> Tables {
        Tables {
            buffer: HOT_BUFFER.into(),
            flush_log: FLUSH_LOG.into(),
            nodes: NODES.into(),
            beats: SESSION_CACHE.into(),
            tiles: NARRATIVE_SUMMARY.into(),
            map: NODE_EMBEDDING.into(),
            edges: EDGES.into(),
            home: crate::HOME_TABLES.iter().map(|t| t.to_string()).collect(),
            edge_removals: super::removals::EDGE_REMOVALS.into(),
        }
    }
}

// ---- prepare -------------------------------------------------------------------------------------

/// Declare `hot_buffer` and `flush_log` with `declare_table`, and add the nullable `status` column to
/// `session_cache` and `narrative_summary` where it is not there yet. Safe to call again.
///
/// The column is filled, in the same commit that adds it, with `status_of(text)` of each row: the rows
/// `status_of` calls missed are named by id in the column's expression, every other row is `passing`.
/// A column already there is left as it is, whatever it holds.
pub async fn prepare(store: &Store, types: &[EmbeddingType]) -> Result<(), Error> {
    prepare_in(store, &Tables::standard(), types).await.map(|_| ())
}

/// What `prepare` did to one of the two block tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StatusColumn {
    /// Added, with this many rows missed and this many passing.
    Added { missed: usize, passing: usize },
    /// Already there; nothing changed.
    AlreadyThere,
}

pub(crate) async fn prepare_in(
    store: &Store,
    t: &Tables,
    types: &[EmbeddingType],
) -> Result<Vec<(String, StatusColumn)>, Error> {
    let layouts = buffer_layouts(types)?;
    for (name, schema) in &layouts {
        let table = if *name == HOT_BUFFER { &t.buffer } else { &t.flush_log };
        declare_table(store, table, schema.clone()).await?;
    }
    // Declare the edge-removals table alongside the buffer
    declare_table(store, &t.edge_removals, super::removals::edge_removal_layout()).await?;
    let mut out = Vec::new();
    for table in [&t.beats, &t.tiles] {
        out.push((table.clone(), add_status(store, table).await?));
    }
    Ok(out)
}

async fn add_status(store: &Store, table: &str) -> Result<StatusColumn, Error> {
    let tbl = open_table(store, table).await?;
    let schema = tbl.schema().await.map_err(store_err)?;
    if schema.field_with_name("status").is_ok() {
        return Ok(StatusColumn::AlreadyThere);
    }
    let batches: Vec<RecordBatch> = tbl
        .query()
        .select(Select::Columns(vec!["id".into(), "text".into()]))
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{table}: {e}")))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{table}: {e}")))?;
    let (mut missed, mut passing) = (Vec::new(), 0usize);
    for b in &batches {
        let id = str_col(b, table, "id")?;
        let text = str_col(b, table, "text")?;
        for i in 0..b.num_rows() {
            match status_of(text.value(i)) {
                Status::Missed => missed.push(id.value(i).to_string()),
                Status::Passing => passing += 1,
            }
        }
    }
    // Lance's column expressions take no CASE: the membership test is cast to text and its two words
    // replaced. `replace` gives a nullable column, as the promise asks.
    let test = if missed.is_empty() { "id IS NULL".to_string() } else { format!("id IN {}", sql_in(&missed)?) };
    let expr = format!("replace(replace(CAST(({test}) AS STRING), 'true', 'missed'), 'false', 'passing')");
    tbl.add_columns()
        .transform(NewColumnTransform::SqlExpressions(vec![("status".to_string(), expr)]))
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{table}: adding status: {e}")))?;
    Ok(StatusColumn::Added { missed: missed.len(), passing })
}

// ---- the three writes ----------------------------------------------------------------------------

/// Append one row per instance, each with a new [`InstanceId`], greater than every id this process gave
/// before. Writes the buffer only, in one commit. Refuses the whole call, before writing anything,
/// naming the instance and the rule (see the promises of part 5).
pub async fn write_instances(store: &Store, instances: &[Instance]) -> Result<Written, Error> {
    write_instances_in(store, &Tables::standard(), instances).await
}

pub(crate) async fn write_instances_in(store: &Store, t: &Tables, instances: &[Instance]) -> Result<Written, Error> {
    let tbl = open_table(store, &t.buffer).await?;
    let schema = tbl.schema().await.map_err(store_err)?;
    check_instances(instances, &vector_columns(&schema))?;
    check_link_details(instances, &schema)?;
    if instances.is_empty() {
        let version = tbl.version().await.map_err(store_err)?;
        return Ok(Written { instances: vec![], signals: vec![], not_found: vec![], version });
    }
    let at = now_iso();
    let rows: Vec<Row> = instances
        .iter()
        .map(|i| Row {
            id: next_id(),
            node_id: i.node.id.clone(),
            ready: i.ready,
            deleted: false,
            body: Some(i.clone()),
            provenance: i.provenance.clone(),
            written_at: at.clone(),
        })
        .collect();
    append(&tbl, &schema, &rows).await?;
    let signals = ordered(
        instances.iter().filter(|i| i.ready).filter_map(|i| i.block.as_ref()).flat_map(block_signals),
    );
    let version = tbl.version().await.map_err(store_err)?;
    Ok(Written { instances: rows.into_iter().map(|r| r.id).collect(), signals, not_found: vec![], version })
}

/// Whether the buffer's links have a `meta` field (a project bucket's do, stage 3.5 A2; the store's own do not).
pub(crate) fn links_have_details(schema: &arrow_schema::Schema) -> bool {
    match schema.field_with_name(super::layout::LINKS).map(|f| f.data_type().clone()) {
        Ok(arrow_schema::DataType::List(item)) => match item.data_type() {
            arrow_schema::DataType::Struct(fields) => fields.iter().any(|f| f.name() == "meta"),
            _ => false,
        },
        _ => false,
    }
}

/// Refuses, before anything is written, a link that carries details into a buffer whose links have no place
/// for them, naming the instance and the edge: the details would otherwise be dropped without a word.
pub(crate) fn check_link_details(instances: &[Instance], schema: &arrow_schema::Schema) -> Result<(), Error> {
    if links_have_details(schema) {
        return Ok(());
    }
    for (n, i) in instances.iter().enumerate() {
        if let Some(e) = i.edges.iter().find(|e| e.meta.is_some()) {
            return Err(Error::Store(format!(
                "write_instances: instance {n} (node {:?}): the edge {:?} carries details (meta), and this store's \
                 links have no meta column",
                i.node.id, e.id
            )));
        }
    }
    Ok(())
}

/// Set `ready` on each instance the buffer holds, in one commit. An id it does not hold is returned in
/// `not_found`, never an error. Refuses, before changing anything, an instance that is not complete,
/// naming the part missing. An instance already ready is left as it is and signals nothing.
pub async fn mark_ready(store: &Store, ids: &[InstanceId]) -> Result<Written, Error> {
    mark_ready_in(store, &Tables::standard(), ids).await
}

pub(crate) async fn mark_ready_in(store: &Store, t: &Tables, ids: &[InstanceId]) -> Result<Written, Error> {
    let tbl = open_table(store, &t.buffer).await?;
    let mut asked: Vec<InstanceId> = Vec::new();
    let mut seen = HashSet::new();
    for id in ids {
        if seen.insert(id.clone()) {
            asked.push(id.clone());
        }
    }
    let keys: Vec<String> = asked.iter().map(|i| i.0.clone()).collect();
    let held: HashMap<InstanceId, Row> =
        read_rows(&tbl, &t.buffer, "instance_id", &keys).await?.into_iter().map(|r| (r.id.clone(), r)).collect();

    let mut turning: Vec<&Row> = Vec::new();
    for id in &asked {
        let Some(row) = held.get(id) else { continue };
        if row.ready {
            continue;
        }
        if let Some(body) = &row.body {
            if let Some(part) = missing_part(body) {
                return Err(Error::Store(format!(
                    "mark_ready: the instance {id} (node {:?}) is not complete: {part}",
                    row.node_id
                )));
            }
        }
        turning.push(row);
    }
    if !turning.is_empty() {
        let list: Vec<String> = turning.iter().map(|r| r.id.0.clone()).collect();
        tbl.update()
            .only_if(format!("instance_id IN {}", sql_in(&list)?))
            .column("ready", "true")
            .execute()
            .await
            .map_err(|e| Error::Store(format!("mark_ready on {}: {e}", t.buffer)))?;
    }
    let signals = ordered(
        turning.iter().filter_map(|r| r.body.as_ref()).filter_map(|b| b.block.as_ref()).flat_map(block_signals),
    );
    let version = tbl.version().await.map_err(store_err)?;
    Ok(Written {
        instances: asked.iter().filter(|i| held.contains_key(*i)).cloned().collect(),
        signals,
        not_found: asked.iter().filter(|i| !held.contains_key(*i)).cloned().collect(),
        version,
    })
}

/// Append, per node id, one instance that is ready and deleted, carrying the node id and provenance
/// and nothing else, in one commit. A node that is a beat or a tile signals its ancestors, found from
/// its newest instance in the buffer that carries its block, or else from home at the pinned version.
/// Refuses, before writing, an empty node id and a node id given twice.
pub async fn delete_nodes(store: &Store, node_ids: &[String], provenance: &Provenance) -> Result<Written, Error> {
    delete_nodes_in(store, &Tables::standard(), node_ids, provenance).await
}

pub(crate) async fn delete_nodes_in(
    store: &Store,
    t: &Tables,
    node_ids: &[String],
    provenance: &Provenance,
) -> Result<Written, Error> {
    let mut seen = HashSet::new();
    for id in node_ids {
        if id.trim().is_empty() {
            return Err(Error::Store("delete_nodes: a node id is empty".into()));
        }
        if !seen.insert(id.as_str()) {
            return Err(Error::Store(format!("delete_nodes: the node id {id:?} is given twice")));
        }
    }
    let tbl = open_table(store, &t.buffer).await?;
    let schema = tbl.schema().await.map_err(store_err)?;
    if node_ids.is_empty() {
        let version = tbl.version().await.map_err(store_err)?;
        return Ok(Written { instances: vec![], signals: vec![], not_found: vec![], version });
    }
    let signals = ordered(blocks_of(store, t, &tbl, node_ids).await?.iter().flat_map(block_signals));
    let at = now_iso();
    let rows: Vec<Row> = node_ids
        .iter()
        .map(|n| Row {
            id: next_id(),
            node_id: n.clone(),
            ready: true,
            deleted: true,
            body: None,
            provenance: provenance.clone(),
            written_at: at.clone(),
        })
        .collect();
    append(&tbl, &schema, &rows).await?;
    let version = tbl.version().await.map_err(store_err)?;
    Ok(Written { instances: rows.into_iter().map(|r| r.id).collect(), signals, not_found: vec![], version })
}

/// The block of each node that is a beat or a tile: from its newest buffered instance carrying one,
/// or else from home at the pinned version (the beat's or tile's row named by the node's `block_id`).
async fn blocks_of(store: &Store, t: &Tables, buffer: &lancedb::Table, node_ids: &[String]) -> Result<Vec<Block>, Error> {
    let mut found: BTreeMap<String, Block> = BTreeMap::new();
    let mut rows = read_rows(buffer, &t.buffer, "node_id", node_ids).await?;
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    for r in rows {
        if let Some(b) = r.body.and_then(|b| b.block) {
            found.insert(r.node_id.clone(), b); // the newest wins: rows are in id order
        }
    }
    let rest: Vec<String> = node_ids.iter().filter(|n| !found.contains_key(*n)).cloned().collect();
    if !rest.is_empty() {
        let pin = pinned(store, t).await?;
        let nodes = home_at(store, &t.nodes, &pin).await?;
        let mut block_ids: Vec<String> = Vec::new();
        for b in select_in(&nodes, &t.nodes, "id", &rest, &["id", "block_id"]).await? {
            let bid = str_col(&b, &t.nodes, "block_id")?;
            for i in 0..b.num_rows() {
                if !bid.is_null(i) {
                    block_ids.push(bid.value(i).to_string());
                }
            }
        }
        if !block_ids.is_empty() {
            let beats = home_at(store, &t.beats, &pin).await?;
            for b in select_in(&beats, &t.beats, "id", &block_ids, &["id", "session", "seq"]).await? {
                let (id, session, seq) =
                    (str_col(&b, &t.beats, "id")?, str_col(&b, &t.beats, "session")?, i64_col(&b, &t.beats, "seq")?);
                for i in 0..b.num_rows() {
                    found.insert(id.value(i).to_string(), Block::Beat(position_beat(session.value(i), seq.value(i))));
                }
            }
            let tiles = home_at(store, &t.tiles, &pin).await?;
            for b in select_in(&tiles, &t.tiles, "id", &block_ids, &["id", "session", "rank", "seq"]).await? {
                let (id, session) = (str_col(&b, &t.tiles, "id")?, str_col(&b, &t.tiles, "session")?);
                let (rank, seq) = (i64_col(&b, &t.tiles, "rank")?, i64_col(&b, &t.tiles, "seq")?);
                for i in 0..b.num_rows() {
                    found.insert(
                        id.value(i).to_string(),
                        Block::Tile(position_tile(session.value(i), rank.value(i), seq.value(i))),
                    );
                }
            }
        }
    }
    Ok(found.into_values().collect())
}

/// A beat carrying only its position: all a signal needs.
fn position_beat(session: &str, seq: i64) -> super::BeatRecord {
    super::BeatRecord {
        id: String::new(),
        session: session.into(),
        fingerprint: String::new(),
        seq,
        text: String::new(),
        ts: String::new(),
        first_seq: seq,
        last_seq: seq,
        run_id: None,
    }
}

fn position_tile(session: &str, rank: i64, seq: i64) -> super::TileRecord {
    super::TileRecord {
        id: String::new(),
        session: session.into(),
        narration_fp: String::new(),
        rollup_fp: String::new(),
        rank,
        seq,
        lo: 0,
        hi: 0,
        text: String::new(),
        children: vec![],
        ts: String::new(),
        run_id: String::new(),
    }
}

// ---- shared --------------------------------------------------------------------------------------

/// The home tables' version recorded by the newest flush-log row, or `None` before the first flush.
/// Read once per read request and shared across its steps; outside a request scope, read every time.
pub(crate) async fn pinned(store: &Store, t: &Tables) -> Result<Option<StoreVersion>, Error> {
    crate::buckets::pin_shared(store, &t.flush_log, || pinned_now(store, t)).await
}

async fn pinned_now(store: &Store, t: &Tables) -> Result<Option<StoreVersion>, Error> {
    let log = open_table(store, &t.flush_log).await?;
    let t0 = std::time::Instant::now();
    let batches: Vec<RecordBatch> = log
        .query()
        .select(Select::Columns(vec!["flush_id".into(), "version".into()]))
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.flush_log)))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.flush_log)))?;
    crate::readlog::batches(&t.flush_log, "query", t0, &batches, None);
    let mut newest: Option<(String, String)> = None;
    for b in &batches {
        let (id, v) = (str_col(b, &t.flush_log, "flush_id")?, str_col(b, &t.flush_log, "version")?);
        for i in 0..b.num_rows() {
            if newest.as_ref().map(|(n, _)| id.value(i) > n.as_str()).unwrap_or(true) {
                newest = Some((id.value(i).to_string(), v.value(i).to_string()));
            }
        }
    }
    newest
        .map(|(id, v)| {
            serde_json::from_str::<StoreVersion>(&v)
                .map_err(|e| Error::Store(format!("{}: the flush {id} recorded an unreadable version: {e}", t.flush_log)))
        })
        .transpose()
}

/// A home table at the pinned version, or at its newest when nothing is pinned or the pin does not
/// name it. Opened once per read request at that version and shared across its steps.
pub(crate) async fn home_at(store: &Store, table: &str, pin: &Option<StoreVersion>) -> Result<lancedb::Table, Error> {
    crate::buckets::open_shared(store, table, pin.as_ref().and_then(|p| p.0.get(table)).copied()).await
}

async fn append(tbl: &lancedb::Table, schema: &arrow_schema::SchemaRef, rows: &[Row]) -> Result<(), Error> {
    let batch = encode(schema, rows)?;
    let reader: Box<dyn RecordBatchReader + Send> =
        Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema.clone()));
    tbl.add(reader).execute().await.map_err(|e| Error::Store(format!("append to the Hot Buffer: {e}")))?;
    Ok(())
}

/// The buffer's rows whose `key` is one of `values`, decoded.
pub(crate) async fn read_rows(tbl: &lancedb::Table, table: &str, key: &str, values: &[String]) -> Result<Vec<Row>, Error> {
    let mut out = Vec::new();
    for chunk in values.chunks(256) {
        let t0 = std::time::Instant::now();
        let batches: Vec<RecordBatch> = tbl
            .query()
            .only_if(format!("{key} IN {}", sql_in(chunk)?))
            .execute()
            .await
            .map_err(|e| Error::Store(format!("{table}: {e}")))?
            .try_collect()
            .await
            .map_err(|e| Error::Store(format!("{table}: {e}")))?;
        crate::readlog::batches(table, "query in", t0, &batches, Some(key));
        for b in &batches {
            out.extend(decode(b)?);
        }
    }
    Ok(out)
}

pub(crate) async fn select_in(
    tbl: &lancedb::Table,
    table: &str,
    key: &str,
    values: &[String],
    columns: &[&str],
) -> Result<Vec<RecordBatch>, Error> {
    let mut out = Vec::new();
    for chunk in values.chunks(256) {
        let t0 = std::time::Instant::now();
        let mut got: Vec<RecordBatch> = tbl
            .query()
            .only_if(format!("{key} IN {}", sql_in(chunk)?))
            .select(Select::Columns(columns.iter().map(|c| c.to_string()).collect()))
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

pub(crate) fn str_col<'a>(b: &'a RecordBatch, table: &str, name: &str) -> Result<&'a StringArray, Error> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| Error::Store(format!("{table}.{name} is not a string column")))
}

pub(crate) fn i64_col<'a>(b: &'a RecordBatch, table: &str, name: &str) -> Result<&'a Int64Array, Error> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| Error::Store(format!("{table}.{name} is not an int64 column")))
}

/// Live write tests against a table-bucket store. Ignored by default; requires `S3_*` environment
/// variables. Each test declares its own tables under fresh names in the configured namespace;
/// existing tables are not touched.
#[cfg(test)]
pub(crate) mod live {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, ListArray};

    use super::*;
    use crate::hot_buffer::rows::tests::{beat_instance, prov, tile_instance};
    use crate::hot_buffer::AncestorSignal;
    use crate::{home_layouts, StoreConfig};

    const TYPES: [(&str, i32); 1] = [("embedder", 3)];

    pub(crate) fn types() -> Vec<EmbeddingType> {
        TYPES.iter().map(|(l, w)| EmbeddingType { label: l.to_string(), width: *w }).collect()
    }

    pub(crate) async fn store() -> Store {
        let cfg = StoreConfig::from_env().expect("the store's S3_* values");
        Store::open(&cfg).await.expect("open the store")
    }

    /// Fresh names for every table one buffer works against, the home ones declared empty.
    /// Every table set `fresh` made in this test process, to drop when the test ends.
    static MADE: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

    /// Drops every table `fresh` created via the catalog drop endpoint
    /// (`POST /v1/table/<bucket>$<namespace>$<name>/drop` with the store's key), removing both the
    /// table metadata and its data. Only `test_…` names are ever sent.
    pub(crate) async fn drop_made(store: &Store) {
        let names: Vec<String> = std::mem::take(&mut *MADE.lock().unwrap());
        let cfg = store.config();
        let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).build().unwrap();
        let key = format!("{}:{}", cfg.access_key, cfg.secret_key);
        for name in names {
            assert!(name.starts_with("test_"), "only a test's own tables are dropped: {name}");
            let url = format!("{}/v1/table/{}${}${name}/drop", cfg.catalog.trim_end_matches('/'), cfg.bucket, cfg.namespace);
            let r = http.post(&url).header("x-api-key", &key).json(&serde_json::json!({})).send().await;
            match r {
                Ok(r) if r.status().is_success() || r.status() == reqwest::StatusCode::NOT_FOUND => {}
                Ok(r) => eprintln!("drop {name}: {}", r.status()),
                Err(e) => eprintln!("drop {name}: {e}"),
            }
        }
    }

    /// Run a live test's body, then drop the tables it made, whether it passed or panicked.
    pub(crate) async fn run_live<F, Fut>(body: F)
    where
        F: FnOnce(Store) -> Fut,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        let store = store().await;
        let result = tokio::spawn(body(store.clone())).await;
        drop_made(&store).await;
        if let Err(e) = result {
            std::panic::resume_unwind(e.into_panic());
        }
    }

    pub(crate) async fn fresh(store: &Store, label: &str) -> Tables {
        let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let t = Tables {
            buffer: format!("test_{n}_{label}_buffer"),
            flush_log: format!("test_{n}_{label}_flush_log"),
            nodes: format!("test_{n}_{label}_nodes"),
            beats: format!("test_{n}_{label}_beats"),
            tiles: format!("test_{n}_{label}_tiles"),
            map: format!("test_{n}_{label}_map"),
            edges: format!("test_{n}_{label}_edges"),
            home: vec![],
            edge_removals: format!("test_{n}_{label}_edge_removals"),
        };
        let mut t = t;
        t.home = vec![t.nodes.clone(), t.edges.clone(), t.map.clone(), t.beats.clone(), t.tiles.clone()];
        MADE.lock().unwrap().extend([t.buffer.clone(), t.flush_log.clone(), t.nodes.clone(), t.beats.clone(),
            t.tiles.clone(), t.map.clone(), t.edges.clone(), t.edge_removals.clone()]);
        let home = home_layouts(&types()).unwrap();
        for (name, table) in [
            (NODES, &t.nodes),
            (SESSION_CACHE, &t.beats),
            (NARRATIVE_SUMMARY, &t.tiles),
            (NODE_EMBEDDING, &t.map),
            (EDGES, &t.edges),
        ] {
            let schema = home.iter().find(|(n, _)| *n == name).unwrap().1.clone();
            declare_table(store, table, schema).await.unwrap();
        }
        t
    }

    pub(crate) async fn version(store: &Store, table: &str) -> u64 {
        open_table(store, table).await.unwrap().version().await.unwrap()
    }

    async fn all_rows(store: &Store, t: &Tables) -> Vec<Row> {
        let tbl = open_table(store, &t.buffer).await.unwrap();
        let batches: Vec<RecordBatch> = tbl.query().execute().await.unwrap().try_collect().await.unwrap();
        let mut out = Vec::new();
        for b in &batches {
            out.extend(decode(b).unwrap());
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    fn strs(v: &[&str]) -> ArrayRef {
        Arc::new(StringArray::from_iter_values(v.iter().copied()))
    }

    fn ints(v: &[i64]) -> ArrayRef {
        Arc::new(Int64Array::from(v.to_vec()))
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-hot-buffer/test-store.sh"]
    async fn hot_buffer_prepare_declares_once_and_adds_status_from_the_text_once() {
        run_live(|store| async move {
            let t = fresh(&store, "prepare").await;
            // two beats (one passing, one an interrupt) and one tile with no output
            let beats = open_table(&store, &t.beats).await.unwrap();
            let schema = beats.schema().await.unwrap();
            let b = RecordBatch::try_new(
                schema.clone(),
                vec![
                    strs(&["narration:s/000000", "narration:s/000001"]),
                    strs(&["s", "s"]),
                    strs(&["f", "f"]),
                    ints(&[0, 1]),
                    strs(&["the user asked", "  (interrupted — nothing to narrate)\n"]),
                    strs(&["t", "t"]),
                    ints(&[0, 1]),
                    ints(&[0, 1]),
                    Arc::new(StringArray::from(vec![None::<String>, None])),
                ],
            )
            .unwrap();
            beats.add(Box::new(RecordBatchIterator::new(vec![Ok(b)], schema.clone())) as Box<dyn RecordBatchReader + Send>).execute().await.unwrap();
            let tiles = open_table(&store, &t.tiles).await.unwrap();
            let tschema = tiles.schema().await.unwrap();
            let kids: ArrayRef = {
                let field = match tschema.field_with_name("children").unwrap().data_type() {
                    arrow_schema::DataType::List(f) => f.clone(),
                    _ => unreachable!(),
                };
                Arc::new(
                    ListArray::try_new(
                        field,
                        datafusion::arrow::buffer::OffsetBuffer::new(vec![0i32, 0].into()),
                        Arc::new(StringArray::from_iter_values(Vec::<String>::new())),
                        None,
                    )
                    .unwrap(),
                )
            };
            let tb = RecordBatch::try_new(
                tschema.clone(),
                vec![
                    strs(&["tile:a"]),
                    strs(&["s"]),
                    strs(&[""]),
                    strs(&["r"]),
                    ints(&[4]),
                    ints(&[0]),
                    ints(&[0]),
                    ints(&[3]),
                    strs(&["(no output)"]),
                    kids,
                    strs(&["t"]),
                    strs(&["run"]),
                ],
            )
            .unwrap();
            tiles.add(Box::new(RecordBatchIterator::new(vec![Ok(tb)], tschema.clone())) as Box<dyn RecordBatchReader + Send>).execute().await.unwrap();

            let before = (version(&store, &t.beats).await, version(&store, &t.tiles).await);
            let did = prepare_in(&store, &t, &types()).await.unwrap();
            assert_eq!(
                did,
                vec![
                    (t.beats.clone(), StatusColumn::Added { missed: 1, passing: 1 }),
                    (t.tiles.clone(), StatusColumn::Added { missed: 1, passing: 0 }),
                ]
            );
            let after = (version(&store, &t.beats).await, version(&store, &t.tiles).await);
            assert_eq!(after, (before.0 + 1, before.1 + 1), "one version each for the column");
            let beats = open_table(&store, &t.beats).await.unwrap();
            let f = beats.schema().await.unwrap().field_with_name("status").unwrap().clone();
            assert!(f.is_nullable() && f.data_type() == &arrow_schema::DataType::Utf8, "{f:?}");
            let got: Vec<RecordBatch> = beats
                .query()
                .select(Select::Columns(vec!["id".into(), "text".into(), "status".into()]))
                .execute()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let mut n = 0;
            for b in &got {
                let (text, status) = (str_col(b, "b", "text").unwrap(), str_col(b, "b", "status").unwrap());
                for i in 0..b.num_rows() {
                    let want = match status_of(text.value(i)) {
                        Status::Missed => "missed",
                        Status::Passing => "passing",
                    };
                    assert_eq!(status.value(i), want);
                    n += 1;
                }
            }
            assert_eq!(n, 2);

            // again: nothing changes anywhere
            let v = (
                version(&store, &t.buffer).await,
                version(&store, &t.flush_log).await,
                version(&store, &t.beats).await,
                version(&store, &t.tiles).await,
            );
            let did = prepare_in(&store, &t, &types()).await.unwrap();
            assert!(did.iter().all(|(_, s)| *s == StatusColumn::AlreadyThere));
            assert_eq!(
                v,
                (
                    version(&store, &t.buffer).await,
                    version(&store, &t.flush_log).await,
                    version(&store, &t.beats).await,
                    version(&store, &t.tiles).await
                )
            );
            assert_eq!(open_table(&store, &t.buffer).await.unwrap().count_rows(None).await.unwrap(), 0);
        })
        .await
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-hot-buffer/test-store.sh"]
    async fn hot_buffer_writes_append_mark_and_remove_in_one_commit_each() {
        run_live(|store| async move {
            let t = fresh(&store, "writes").await;
            prepare_in(&store, &t, &types()).await.unwrap();
            let v0 = version(&store, &t.buffer).await;
            let home0 = (version(&store, &t.nodes).await, version(&store, &t.beats).await, version(&store, &t.tiles).await);

            // a building beat and a ready tile, in one call: one version, ids growing, the tile signals
            let building = beat_instance("s", 16, false);
            let tile = tile_instance("s", 4, 4);
            let w = write_instances_in(&store, &t, &[building.clone(), tile.clone()]).await.unwrap();
            assert_eq!(w.version, v0 + 1);
            assert_eq!(w.instances.len(), 2);
            assert!(w.instances[0] < w.instances[1]);
            let at = |rank, index| AncestorSignal { session: "s".into(), rank, index };
            assert_eq!(w.signals, vec![at(16, 1), at(64, 0), at(256, 0), at(1024, 0)]);
            let rows = all_rows(&store, &t).await;
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].body.as_ref().unwrap().node, building.node);
            assert_eq!(rows[0].body.as_ref().unwrap().block, building.block);
            assert_eq!(rows[0].body.as_ref().unwrap().edges, building.edges);
            assert!(!rows[0].ready && rows[1].ready);

            // mark the beat ready: one version, its five ancestors; the tile again: nothing; an unknown id: not_found
            let gone = InstanceId("01999999-0000-7000-8000-000000000000".into());
            let m = mark_ready_in(&store, &t, &[w.instances[0].clone(), w.instances[1].clone(), gone.clone()]).await.unwrap();
            assert_eq!(m.version, v0 + 2);
            assert_eq!(m.instances, w.instances);
            assert_eq!(m.not_found, vec![gone]);
            assert_eq!(m.signals, vec![at(4, 4), at(16, 1), at(64, 0), at(256, 0), at(1024, 0)]);
            let again = mark_ready_in(&store, &t, &w.instances).await.unwrap();
            assert_eq!(again.version, v0 + 2, "ready twice changes nothing");
            assert!(again.signals.is_empty());

            // an incomplete instance is refused by mark_ready before anything changes
            let mut bare = beat_instance("s", 17, false);
            bare.vectors.clear();
            let b = write_instances_in(&store, &t, &[bare]).await.unwrap();
            let e = mark_ready_in(&store, &t, &b.instances).await.unwrap_err().to_string();
            assert!(e.contains("not complete: no vector in embedder"), "{e}");
            assert_eq!(version(&store, &t.buffer).await, b.version);

            // a refused write writes nothing
            let mut bad = beat_instance("s", 18, true);
            bad.reason = Some("why".into());
            let e = write_instances_in(&store, &t, &[beat_instance("s", 19, true), bad]).await.unwrap_err().to_string();
            assert!(e.contains("instance 1") && e.contains("a reason on a passing instance"), "{e}");
            assert_eq!(version(&store, &t.buffer).await, b.version);

            // a removal: ready, deleted, nothing but its id; a beat's removal signals from the buffered block
            let d = delete_nodes_in(&store, &t, &[building.node.id.clone(), "concept:nowhere".into()], &prov()).await.unwrap();
            assert_eq!(d.version, b.version + 1);
            assert_eq!(d.signals, vec![at(4, 4), at(16, 1), at(64, 0), at(256, 0), at(1024, 0)]);
            let rows = all_rows(&store, &t).await;
            let removals: Vec<&Row> = rows.iter().filter(|r| r.deleted).collect();
            assert_eq!(removals.len(), 2);
            assert!(removals.iter().all(|r| r.ready && r.body.is_none()));
            let e = delete_nodes_in(&store, &t, &["a".into(), "a".into()], &prov()).await.unwrap_err().to_string();
            assert!(e.contains("given twice"), "{e}");

            // none of the writes above moved a home table
            assert_eq!(
                home0,
                (version(&store, &t.nodes).await, version(&store, &t.beats).await, version(&store, &t.tiles).await)
            );

            // a removal of a beat that only home holds signals from home's row, found through the node's block_id
            let nodes = open_table(&store, &t.nodes).await.unwrap();
            let ns = nodes.schema().await.unwrap();
            let cols: Vec<ArrayRef> = ns
                .fields()
                .iter()
                .map(|f| -> ArrayRef {
                    match (f.name().as_str(), f.data_type()) {
                        ("id", _) => strs(&["object:narration:h/000037"]),
                        ("category", _) => strs(&["object"]),
                        ("modality", _) => strs(&["text"]),
                        ("block_id", _) => strs(&["narration:h/000037"]),
                        ("default_embedding", _) => strs(&["embedder"]),
                        (_, arrow_schema::DataType::Float64) => Arc::new(arrow_array::Float64Array::from(vec![0.0])),
                        _ => strs(&[""]),
                    }
                })
                .collect();
            let nb = RecordBatch::try_new(ns.clone(), cols).unwrap();
            nodes.add(Box::new(RecordBatchIterator::new(vec![Ok(nb)], ns.clone())) as Box<dyn RecordBatchReader + Send>).execute().await.unwrap();
            let beats = open_table(&store, &t.beats).await.unwrap();
            let bs = beats.schema().await.unwrap();
            let bb = RecordBatch::try_new(
                bs.clone(),
                vec![
                    strs(&["narration:h/000037"]),
                    strs(&["h"]),
                    strs(&["f"]),
                    ints(&[37]),
                    strs(&["a beat"]),
                    strs(&["t"]),
                    ints(&[37]),
                    ints(&[37]),
                    Arc::new(StringArray::from(vec![None::<String>])),
                    strs(&["passing"]),
                ],
            )
            .unwrap();
            beats.add(Box::new(RecordBatchIterator::new(vec![Ok(bb)], bs.clone())) as Box<dyn RecordBatchReader + Send>).execute().await.unwrap();
            let home0 = (version(&store, &t.nodes).await, version(&store, &t.beats).await, version(&store, &t.tiles).await);
            let h = delete_nodes_in(&store, &t, &["object:narration:h/000037".into()], &prov()).await.unwrap();
            let at_h = |rank, index| AncestorSignal { session: "h".into(), rank, index };
            assert_eq!(h.signals, vec![at_h(4, 9), at_h(16, 2), at_h(64, 0), at_h(256, 0), at_h(1024, 0)]);

            // no home table moved
            assert_eq!(
                home0,
                (version(&store, &t.nodes).await, version(&store, &t.beats).await, version(&store, &t.tiles).await)
            );
        })
        .await
    }
}
