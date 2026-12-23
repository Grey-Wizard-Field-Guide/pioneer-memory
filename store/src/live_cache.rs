//! In-memory caches for the Hot Buffer and the vector map.
//!
//! **The buffer** ([`BufferCache`]) is held in memory, one entry per file piece (fragment) of the table, and
//! kept exact by its version: every request opens the table (a manifest read, a few kilobytes) and compares
//! its version with the one held. When it moved, only the pieces that are new or changed (a new deletion
//! file, say) are read; pieces that are gone are dropped. Python still writes the buffer directly until the
//! writes move here, so the version is the only way to know of a write, and it is checked every time.
//! A request is answered by DataFusion over the pieces in memory, with the same SQL filter the tools pass to
//! Lance, so a lookup by id, or every ready item, reads nothing from storage once the pieces are held.
//!
//! **The map** ([`MapCache`]) keeps the vector map's table open at the version asked for, so its index sits in
//! the connection's index cache (sized by `DT_INDEX_CACHE_MB`) and a nearest-point search reads it from memory
//! after the first. A new version (a flush that landed rows) opens the table again; the older handle is
//! dropped.
//!
//! **The ceiling**: the buffer's pieces sit under `DT_BUFFER_CACHE_MB`; past it, the least recently used
//! pieces are dropped after the answer and read from storage the next time, as before. The map's index is
//! under the index cache's own bound, which drops its least recently used entries the same way.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};

use crate::{open_table, store_err, Error, Store, HOT_BUFFER};

struct Piece {
    /// The piece's metadata, written out: its files and its deletion file. A change in either is a change.
    sig: String,
    batches: Vec<RecordBatch>,
    bytes: usize,
    used: u64,
}

#[derive(Default)]
struct BufState {
    version: u64,
    schema: Option<SchemaRef>,
    pieces: BTreeMap<u64, Piece>,
    tick: u64,
}

/// The Hot Buffer, held in memory and kept exact by its version (B1).
pub struct BufferCache {
    state: futures::lock::Mutex<BufState>,
    ceiling: usize,
}

/// What the buffer cache holds right now, for `/health` and the measurements.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct BufferUse {
    pub version: u64,
    pub pieces: usize,
    pub rows: usize,
    pub bytes: usize,
    pub ceiling: usize,
}

impl BufferCache {
    /// A cache holding at most `ceiling_mb` MiB of the buffer.
    pub fn new(ceiling_mb: usize) -> Self {
        BufferCache { state: futures::lock::Mutex::new(BufState::default()), ceiling: ceiling_mb * 1024 * 1024 }
    }

    /// Discard all cached buffer pieces and schema (used when `hot_buffer` is recreated).
    pub async fn clear(&self) {
        let mut st = self.state.lock().await;
        *st = BufState::default();
    }

    /// What it holds.
    pub async fn usage(&self) -> BufferUse {
        let st = self.state.lock().await;
        BufferUse {
            version: st.version,
            pieces: st.pieces.len(),
            rows: st.pieces.values().map(|p| p.batches.iter().map(|b| b.num_rows()).sum::<usize>()).sum(),
            bytes: st.pieces.values().map(|p| p.bytes).sum(),
            ceiling: self.ceiling,
        }
    }

    /// The buffer's current version, its schema and every live row, read only where the table changed since
    /// the last ask. Pieces over the ceiling are dropped after, least recently used first.
    async fn current(&self, store: &Store) -> Result<(u64, SchemaRef, Vec<RecordBatch>), Error> {
        // Opened once per read request and shared across its steps; the version below is that open's
        let tbl = crate::buckets::open_shared(store, HOT_BUFFER, None).await?;
        let ds = tbl
            .dataset()
            .ok_or_else(|| Error::Store("hot_buffer: not a native table".into()))?
            .get()
            .await
            .map_err(store_err)?;
        let version = ds.version().version;
        let mut st = self.state.lock().await;
        st.tick += 1;
        let tick = st.tick;
        if st.schema.is_none() || st.version != version {
            st.schema = Some(tbl.schema().await.map_err(store_err)?);
        }
        let schema = st.schema.clone().unwrap();
        let frags = ds.get_fragments();
        let live: std::collections::HashSet<u64> = frags.iter().map(|f| f.id() as u64).collect();
        st.pieces.retain(|id, _| live.contains(id));
        let mut out = Vec::new();
        for f in &frags {
            let id = f.id() as u64;
            let sig = format!("{:?}", f.metadata());
            if let Some(p) = st.pieces.get_mut(&id) {
                if p.sig == sig {
                    p.used = tick;
                    out.extend(p.batches.iter().cloned());
                    continue;
                }
            }
            let t0 = Instant::now();
            let mut scan = ds.scan();
            scan.with_fragments(vec![f.metadata().clone()]);
            let got: Vec<RecordBatch> = scan
                .try_into_stream()
                .await
                .map_err(store_err)?
                .try_collect()
                .await
                .map_err(store_err)?;
            let got: Vec<RecordBatch> =
                got.into_iter().map(|b| b.with_schema(schema.clone()).map_err(store_err)).collect::<Result<_, _>>()?;
            crate::readlog::batches(HOT_BUFFER, "cache fill", t0, &got, None);
            let bytes = got.iter().map(|b| b.get_array_memory_size()).sum();
            out.extend(got.iter().cloned());
            st.pieces.insert(id, Piece { sig, batches: got, bytes, used: tick });
        }
        st.version = version;
        // the ceiling: drop the least recently used pieces until under it (they are read again when asked)
        let mut total: usize = st.pieces.values().map(|p| p.bytes).sum();
        while total > self.ceiling {
            let Some((&id, _)) = st.pieces.iter().min_by_key(|(_, p)| p.used) else { break };
            total -= st.pieces.remove(&id).map(|p| p.bytes).unwrap_or(0);
        }
        Ok((version, schema, out))
    }

    /// The buffer's current version (the cheap check, and the pieces brought up to it).
    pub async fn version(&self, store: &Store) -> Result<u64, Error> {
        Ok(self.current(store).await?.0)
    }

    /// The rows matching `filter` (Lance's SQL, run by DataFusion over the pieces in memory), only `columns`
    /// when named, at most `limit`. Returns the version answered at, the result's schema and its rows.
    pub async fn query(
        &self,
        store: &Store,
        filter: Option<&str>,
        columns: Option<&[String]>,
        limit: Option<usize>,
    ) -> Result<(u64, SchemaRef, Vec<RecordBatch>), Error> {
        let (version, schema, batches) = self.current(store).await?;
        let t0 = Instant::now();
        let ctx = datafusion::prelude::SessionContext::new();
        let mem = datafusion::datasource::MemTable::try_new(schema.clone(), vec![batches])
            .map_err(|e| Error::Store(format!("buffer cache: {e}")))?;
        ctx.register_table("buffer", Arc::new(mem)).map_err(|e| Error::Store(format!("buffer cache: {e}")))?;
        let cols = match columns {
            Some(c) if !c.is_empty() => c.iter().map(|n| format!("\"{}\"", n.replace('"', ""))).collect::<Vec<_>>().join(", "),
            _ => "*".to_string(),
        };
        let mut sql = format!("SELECT {cols} FROM buffer");
        if let Some(f) = filter.filter(|f| !f.trim().is_empty()) {
            sql.push_str(&format!(" WHERE {f}"));
        }
        if let Some(n) = limit {
            sql.push_str(&format!(" LIMIT {n}"));
        }
        let df = ctx.sql(&sql).await.map_err(|e| Error::Store(format!("buffer cache: {sql}: {e}")))?;
        let out_schema: SchemaRef = Arc::new(df.schema().as_arrow().clone());
        let out = df.collect().await.map_err(|e| Error::Store(format!("buffer cache: {e}")))?;
        if crate::readlog::on() {
            crate::readlog::batches(HOT_BUFFER, "from memory", t0, &out, filter);
        }
        Ok((version, out_schema, out))
    }
}

/// One version of the map, kept open, and its rows the vector index does not cover yet, held in memory.
struct MapEntry {
    table: lancedb::Table,
    used: u64,
    /// Per vector column: every row of the fragments its index does not cover (all columns), or nothing
    /// when the index covers them all. Read once per version.
    tails: HashMap<String, (SchemaRef, Vec<RecordBatch>)>,
}

/// The vector map kept open per version, with its index in the index cache and its unindexed rows in memory.
///
/// A nearest-point search is answered in two halves, matching Lance's own behavior: rows covered by
/// the vector index are searched through the index (`fast_search`, served from the index cache after
/// first load), while rows added since the index was last built are cached here and searched exactly
/// under the same DataFusion filter. Both halves are merged by distance and the nearest `k` kept,
/// avoiding repeated storage reads of unindexed tail vectors on every query.
#[derive(Default)]
pub struct MapCache {
    open: futures::lock::Mutex<HashMap<(String, u64), MapEntry>>,
    tick: std::sync::atomic::AtomicU64,
}

/// A text column's value, `None` for a null.
fn text_at(col: &dyn arrow_array::Array, i: usize) -> Result<Option<String>, Error> {
    use arrow_array::{LargeStringArray, StringArray, StringViewArray};
    if col.is_null(i) {
        return Ok(None);
    }
    let a = col.as_any();
    if let Some(s) = a.downcast_ref::<StringArray>() {
        return Ok(Some(s.value(i).to_string()));
    }
    if let Some(s) = a.downcast_ref::<LargeStringArray>() {
        return Ok(Some(s.value(i).to_string()));
    }
    if let Some(s) = a.downcast_ref::<StringViewArray>() {
        return Ok(Some(s.value(i).to_string()));
    }
    Err(Error::Store(format!("map nearest: a column of type {} is not text", col.data_type())))
}

/// A vector cell as `f32`s, `None` for a null.
fn vector_at(col: &dyn arrow_array::Array, i: usize) -> Option<Vec<f32>> {
    use arrow_array::{Array, FixedSizeListArray, Float32Array};
    let l = col.as_any().downcast_ref::<FixedSizeListArray>()?;
    if l.is_null(i) {
        return None;
    }
    let v = l.value(i);
    let f = v.as_any().downcast_ref::<Float32Array>()?;
    Some(f.values().to_vec())
}

/// Lance's cosine distance: one minus the cosine.
fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    1.0 - dot / (na.sqrt() * nb.sqrt())
}

impl MapCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Discard all open map table handles and cached tails (used when `node_embedding` is recreated).
    pub async fn clear(&self) {
        self.open.lock().await.clear();
    }

    /// The table at `version` (the latest when `None`), kept open; the newest two versions are kept.
    async fn entry<'a>(
        &self,
        open: &'a mut HashMap<(String, u64), MapEntry>,
        store: &Store,
        name: &str,
        version: Option<u64>,
    ) -> Result<&'a mut MapEntry, Error> {
        let tick = self.tick.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let want = match version {
            Some(v) => v,
            None => open_table(store, name).await?.version().await.map_err(store_err)?,
        };
        let key = (name.to_string(), want);
        if !open.contains_key(&key) {
            let t = open_table(store, name).await?;
            if t.version().await.map_err(store_err)? != want {
                t.checkout(want).await.map_err(|e| Error::Store(format!("{name} at version {want}: {e}")))?;
            }
            open.insert(key.clone(), MapEntry { table: t, used: tick, tails: HashMap::new() });
            while open.len() > 2 {
                let Some(k) = open.iter().min_by_key(|(_, e)| e.used).map(|(k, _)| k.clone()) else { break };
                open.remove(&k);
            }
        }
        let e = open.get_mut(&key).expect("inserted above");
        e.used = tick;
        Ok(e)
    }

    /// The rows of `column`'s unindexed fragments, read once per version.
    async fn tail(entry: &mut MapEntry, table: &str, column: &str) -> Result<(SchemaRef, Vec<RecordBatch>), Error> {
        use lance::index::DatasetIndexInternalExt;
        if let Some(t) = entry.tails.get(column) {
            return Ok(t.clone());
        }
        let schema = entry.table.schema().await.map_err(store_err)?;
        let index = entry
            .table
            .list_indices()
            .await
            .map_err(store_err)?
            .into_iter()
            .find(|i| i.columns == [column.to_string()])
            .map(|i| i.name);
        let ds = entry
            .table
            .dataset()
            .ok_or_else(|| Error::Store(format!("{table}: not a native table")))?
            .get()
            .await
            .map_err(store_err)?;
        let frags = match &index {
            Some(name) => ds.unindexed_fragments(name).await.map_err(store_err)?,
            None => ds.get_fragments().iter().map(|f| f.metadata().clone()).collect(),
        };
        let mut batches = Vec::new();
        if !frags.is_empty() {
            let t0 = Instant::now();
            let mut scan = ds.scan();
            scan.with_fragments(frags);
            batches = scan
                .try_into_stream()
                .await
                .map_err(store_err)?
                .try_collect()
                .await
                .map_err(store_err)?;
            batches = batches
                .into_iter()
                .map(|b| b.with_schema(schema.clone()).map_err(store_err))
                .collect::<Result<_, _>>()?;
            crate::readlog::batches(table, "map tail fill", t0, &batches, Some(column));
        }
        entry.tails.insert(column.to_string(), (schema.clone(), batches.clone()));
        Ok((schema, batches))
    }

    /// What it holds: the versions open and the unindexed rows kept, for `/health` and the measurements.
    pub async fn usage(&self) -> (usize, usize, usize) {
        let open = self.open.lock().await;
        let rows = open.values().flat_map(|e| e.tails.values()).map(|(_, b)| b.iter().map(|x| x.num_rows()).sum::<usize>()).sum();
        let bytes = open.values().flat_map(|e| e.tails.values()).map(|(_, b)| b.iter().map(|x| x.get_array_memory_size()).sum::<usize>()).sum();
        (open.len(), rows, bytes)
    }

    /// The `k` rows of `table` nearest `vector` in `column` by cosine, among those `filter` admits (a
    /// prefilter), probing at least `minimum_nprobes` partitions: what the tools asked Lance for directly.
    /// `columns` are text columns; the rows come back with them and `_distance`, nearest first.
    #[allow(clippy::too_many_arguments)]
    pub async fn nearest(
        &self,
        store: &Store,
        table: &str,
        version: Option<u64>,
        column: &str,
        vector: Vec<f32>,
        filter: Option<&str>,
        columns: &[String],
        k: usize,
        minimum_nprobes: usize,
    ) -> Result<Vec<RecordBatch>, Error> {
        let filter = filter.filter(|f| !f.trim().is_empty());
        let (tbl, tail) = {
            let mut open = self.open.lock().await;
            let e = self.entry(&mut open, store, table, version).await?;
            let tail = Self::tail(e, table, column).await?;
            (e.table.clone(), tail)
        };
        let t0 = Instant::now();
        // 1. the indexed rows, through the index the index cache holds
        let mut q = tbl
            .query()
            .nearest_to(vector.clone())
            .map_err(store_err)?
            .column(column)
            .distance_type(lancedb::DistanceType::Cosine)
            .minimum_nprobes(minimum_nprobes)
            .map_err(store_err)?
            .maximum_nprobes(None)
            .map_err(store_err)?
            .fast_search()
            .select(Select::Columns(columns.to_vec()))
            .limit(k);
        if let Some(f) = filter {
            q = q.only_if(f);
        }
        let indexed: Vec<RecordBatch> = q
            .execute()
            .await
            .map_err(|e| Error::Store(format!("nearest on {table}.{column}: {e}")))?
            .try_collect()
            .await
            .map_err(|e| Error::Store(format!("nearest on {table}.{column}: {e}")))?;
        let mut hits: Vec<(f32, Vec<Option<String>>)> = Vec::new();
        for b in &indexed {
            let d = b
                .column_by_name("_distance")
                .and_then(|c| c.as_any().downcast_ref::<arrow_array::Float32Array>().cloned())
                .ok_or_else(|| Error::Store("nearest: no _distance".into()))?;
            for i in 0..b.num_rows() {
                let mut row = Vec::with_capacity(columns.len());
                for c in columns {
                    let col = b.column_by_name(c).ok_or_else(|| Error::Store(format!("nearest: no column {c}")))?;
                    row.push(text_at(col.as_ref(), i)?);
                }
                hits.push((d.value(i), row));
            }
        }
        // 2. the rows the index does not cover yet, held in memory, under the same filter
        let (schema, batches) = tail;
        if batches.iter().any(|b| b.num_rows() > 0) {
            let ctx = datafusion::prelude::SessionContext::new();
            let mem = datafusion::datasource::MemTable::try_new(schema.clone(), vec![batches])
                .map_err(|e| Error::Store(format!("map tail: {e}")))?;
            ctx.register_table("tail", Arc::new(mem)).map_err(|e| Error::Store(format!("map tail: {e}")))?;
            let cols: Vec<String> = columns.iter().chain(std::iter::once(&column.to_string())).map(|c| format!("\"{c}\"")).collect();
            let mut sql = format!("SELECT {} FROM tail WHERE \"{column}\" IS NOT NULL", cols.join(", "));
            if let Some(f) = filter {
                sql.push_str(&format!(" AND ({f})"));
            }
            let got = ctx
                .sql(&sql)
                .await
                .map_err(|e| Error::Store(format!("map tail: {sql}: {e}")))?
                .collect()
                .await
                .map_err(|e| Error::Store(format!("map tail: {e}")))?;
            for b in &got {
                let vcol = b.column(columns.len());
                for i in 0..b.num_rows() {
                    let Some(v) = vector_at(vcol.as_ref(), i) else { continue };
                    let mut row = Vec::with_capacity(columns.len());
                    for j in 0..columns.len() {
                        row.push(text_at(b.column(j).as_ref(), i)?);
                    }
                    hits.push((cosine_distance(&vector, &v), row));
                }
            }
        }
        // 3. merged by distance, the nearest k
        hits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(k);
        let mut fields: Vec<arrow_schema::Field> =
            columns.iter().map(|c| arrow_schema::Field::new(c, arrow_schema::DataType::Utf8, true)).collect();
        fields.push(arrow_schema::Field::new("_distance", arrow_schema::DataType::Float32, true));
        let mut arrays: Vec<arrow_array::ArrayRef> = Vec::new();
        for j in 0..columns.len() {
            arrays.push(Arc::new(arrow_array::StringArray::from(
                hits.iter().map(|(_, r)| r[j].clone()).collect::<Vec<Option<String>>>(),
            )));
        }
        arrays.push(Arc::new(arrow_array::Float32Array::from(hits.iter().map(|(d, _)| *d).collect::<Vec<f32>>())));
        let out = RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays).map_err(store_err)?;
        crate::readlog::batches(table, "nearest (index in memory)", t0, std::slice::from_ref(&out), filter);
        Ok(vec![out])
    }
}
