//! The store crate: the only code that opens LanceDB, and the only one that names a `lancedb` or
//! `arrow` type or builds a `WHERE` string.
//!
//! The reader is served by the run row, the position reads of [`narration`] — one narration beat per
//! position, whatever made it — and tile texts by id.
//!
//! **Reads and writes.** In addition to the read paths used by `dofm`, this crate provides the
//! typed reads powering the management GUI ([`reads`]) and the typed writes used by intake and the
//! job queue ([`writes`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use arrow_array::{Array, RecordBatch, StringArray};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::Connection;

pub mod assets_s3;
pub mod narration;
mod buckets;
pub mod hot_buffer;
mod indexes;
mod layouts;
mod live;
pub mod moving;
mod reads;
pub mod readlog;
pub mod live_cache;
mod rows;
mod pinned;
// Project table-bucket lifecycle: create, drop, list, and flush
mod projects;
pub mod redimension;
mod stats;
// Conversation tree tracking: per-row fork fingerprints, lookup, and backfill
mod tree;
pub use tree::{id_key, to_hex, FillRow, TreeRow, TREE_FP};
mod stores;
pub mod storage_health;
mod vector_map;
mod writes;
pub use writes::{
    sweep_aged_orphans_on, NewAsset, OrphanSweepReport, ORPHAN_CLOCK_SKEW_MAX_SECS, ORPHAN_DELETE_CAP,
    ORPHAN_MIN_AGE_HOURS, ORPHAN_TRANSIENT_MIN_AGE_HOURS,
};

pub use narration::{
    resolve, status_of, NarrationBeat, NarrationExtent, NarrationTile, Status, GAP, INTERRUPTED, NO_OUTPUT,
};

pub use buckets::{declare_table, open_table, read_request, TableLocation};
pub use hot_buffer::{
    buffer_layouts, buffer_layouts_optional, delete_nodes, flush, hot_buffer_rows, hot_buffer_rows_for,
    is_placed_complete, land, last_flush,
    live_edges, live_nearest, live_nodes, live_nodes_with_visibility, live_vectors, mark_ready, prepare,
    recent_flush_left_nodes, record_version_pin, tell_worker, worker_last_finished, write_instances, AncestorSignal,
    BeatRecord, Block, BufferRow, EdgeRecord, FlushOptions, FlushReport, FlushStep, Instance, InstanceId, Landed, Left,
    LiveHit, LiveNode, Missed, Provenance, Source, TileRecord, Visibility, WorkerJob, Written, FLUSH_LOG, HOT_BUFFER,
};
// Filtered live scans, store table layouts, and live reads over table-bucket stores
pub use hot_buffer::{
    block_node_id, live_blocks, live_blocks_with_visibility, live_categories, live_edge_counts_by_src,
    live_edges_where, live_nodes_where, pending_nodes, ready_signals, BlockScope, LiveBlock, Pending, NOT_MARKED_READY,
};
pub use hot_buffer::{edge_removal_layout, remove_edges, EDGE_REMOVALS};
pub use indexes::{ensure_indexes, ivf_partitions, EnsureIndexesReport, VECTOR_INDEX_MIN_ROWS};
pub use assets_s3::{asset_key, AssetObjectStream, AssetS3, BucketEnsureOutcome, MULTIPART_CHUNK, MULTIPART_THRESHOLD};
pub use layouts::{
    assets_s3_schema, day1_dimensionless_layouts, declare_missing, embedding_types, embedding_types_optional,
    ensure_nullable_columns, read_embedding_widths, service_layouts, service_layouts_for, store_layouts,
    store_layouts_for, vector_table_layouts, DeclaredTable,
};
pub use redimension::{
    recover_redimension_backup, redimension_vector_tables, RedimensionBackup, RedimensionReport,
};
pub use reads::SORTABLE_MAX;
pub use live_cache::{BufferCache, BufferUse, MapCache};
pub use stats::session_stats_schema;
pub use rows::*;
pub use pinned::{read_at, StoreVersion};
pub use projects::{
    base_config, check_project_bucket, drop_project, flush_project, landed_any, list_projects, make_project, project_config,
    project_layouts, PROJECT_NAMESPACE, PROJECT_PREFIX,
};
pub use stores::{list_tables, read_page, read_stores, PageQuery, StoreEntry, StoreKind};
pub use vector_map::{
    dimensionless_home_layouts, home_layouts, map_layout, mark_not_current, nearest, not_current_filter,
    not_current_vectors, upsert_nodes, upsert_vectors, Embedding, EmbeddingType, MapFilter, MapHit, Modality,
    NodeRecord, ObjectKind, StaleVector, Upserted, VectorRecord, VectorStatus, DIGEST_RUN, EDGES, HOME_TABLES,
    NARRATIVE_RUN, NARRATIVE_SUMMARY, NODES, NODE_EMBEDDING, SESSION_CACHE, SESSION_SUMMARY,
};


/// What can go wrong opening or reading the store.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A configuration value is missing, empty or unreadable.
    #[error("store config: {0}")]
    Config(String),
    /// The store refused a request or returned something unexpected.
    #[error("store: {0}")]
    Store(String),
}

/// The `digest_run` table: one row per run.
const T_RUN: &str = "digest_run";
/// The `session_cache` table: one row per beat.
const T_BEATS: &str = "session_cache";
/// The `narrative_summary` table: one row per tile.
const T_TILES: &str = "narrative_summary";
/// The `session_stats` table: one row per session.
pub const SESSION_STATS: &str = "session_stats";

/// Where the store is and how to reach it: the six `S3_*` values, and where its table bucket's
/// catalog is (`S3_CATALOG`, `S3_NAMESPACE`).
#[derive(Clone, Debug)]
pub struct StoreConfig {
    /// The S3 server's URL. Becomes the `endpoint` storage option.
    pub endpoint: String,
    /// The bucket. Becomes part of the URI, `s3://<bucket>/lance`.
    pub bucket: String,
    /// Becomes the `aws_access_key_id` storage option.
    pub access_key: String,
    /// Becomes the `aws_secret_access_key` storage option.
    pub secret_key: String,
    /// Becomes the `region` storage option. Any string the server accepts; `"us-east-1"` by default.
    pub region: String,
    /// Becomes the `allow_http` storage option. `true` when the endpoint is plain http; the default.
    pub allow_http: bool,
    /// The catalog's base URL, e.g. "http://127.0.0.1:<catalog port>". Empty when the store has no
    /// table bucket; [`declare_table`] then refuses.
    pub catalog: String,
    /// The namespace inside the store's table bucket. At least 3 characters.
    pub namespace: String,
    /// Standard SeaweedFS S3 bucket for raw asset objects (`S3_ASSETS_BUCKET`, else `<bucket>-assets`).
    pub assets_bucket: Option<String>,
}

impl StoreConfig {
    /// Read the config from `S3_ENDPOINT`, `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`,
    /// `S3_REGION` (default `"us-east-1"`) and `S3_ALLOW_HTTP` (default `true`), and the table
    /// bucket's `S3_CATALOG` (required for a table-bucket store: [`declare_table`] refuses without
    /// it; empty otherwise, so a store with no table bucket opens as before) and `S3_NAMESPACE`
    /// (default `"lance"`).
    ///
    /// This is the only place in the crate that reads an environment variable.
    /// `Err(Error::Config)` names the first value that is missing, empty or unreadable.
    pub fn from_env() -> Result<StoreConfig, Error> {
        Ok(StoreConfig {
            endpoint: required("S3_ENDPOINT")?,
            bucket: required("S3_BUCKET")?,
            access_key: required("S3_ACCESS_KEY")?,
            secret_key: required("S3_SECRET_KEY")?,
            region: optional("S3_REGION").unwrap_or_else(|| "us-east-1".to_string()),
            allow_http: match optional("S3_ALLOW_HTTP") {
                None => true,
                Some(v) => match v.trim().to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" | "on" => true,
                    "false" | "0" | "no" | "off" => false,
                    _ => {
                        return Err(Error::Config(format!(
                            "S3_ALLOW_HTTP is {v:?}; expected true or false"
                        )))
                    }
                },
            },
            catalog: optional("S3_CATALOG").unwrap_or_default(),
            namespace: optional("S3_NAMESPACE").unwrap_or_else(|| "lance".to_string()),
            assets_bucket: optional("S3_ASSETS_BUCKET"),
        })
    }

    /// Standard S3 bucket name for S3-native assets (`S3_ASSETS_BUCKET`, defaulting to `<bucket>-assets`,
    /// capped to 63 chars identically to the installer's `assets_bucket_for`).
    pub fn assets_bucket_name(&self) -> String {
        self.assets_bucket
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let mut base = self.bucket.as_str();
                if base.len() > 56 {
                    base = &base[..56];
                }
                let base = base.trim_end_matches('-');
                format!("{base}-assets")
            })
    }

    /// Whether this is a table-bucket store (configured with `S3_CATALOG`). Its tables are opened
    /// by their path in the namespace rather than by name through the connection.
    pub fn is_table_bucket(&self) -> bool {
        !self.catalog.trim().is_empty()
    }

    /// The LanceDB URI this config opens: `s3://<bucket>/lance`.
    pub fn uri(&self) -> String {
        format!("s3://{}/lance", self.bucket)
    }

    /// Storage options the URI does not carry, plus explicit HTTP/S3 timeout and idle-pool bounds
    /// so stalled or stale keepalive sockets cannot wedge async table operations indefinitely.
    fn storage_options(&self) -> Vec<(String, String)> {
        vec![
            ("endpoint".to_string(), self.endpoint.clone()),
            ("aws_access_key_id".to_string(), self.access_key.clone()),
            ("aws_secret_access_key".to_string(), self.secret_key.clone()),
            ("region".to_string(), self.region.clone()),
            ("allow_http".to_string(), self.allow_http.to_string()),
            ("timeout".to_string(), "60s".to_string()),
            ("connect_timeout".to_string(), "10s".to_string()),
            ("pool_idle_timeout".to_string(), "60s".to_string()),
            ("client_retry_timeout".to_string(), "120".to_string()),
        ]
    }
}

fn optional(key: &str) -> Option<String> {
    match std::env::var(key) {
        Ok(v) if !v.trim().is_empty() => Some(v),
        _ => None,
    }
}

fn required(key: &str) -> Result<String, Error> {
    optional(key).ok_or_else(|| Error::Config(format!("{key} is not set")))
}

/// Memory bounds for the store library's two in-process caches. Left unset, LanceDB sizes them at
/// 6 GiB for index data and 1 GiB for table metadata, so connections are always opened with explicit
/// bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheSizes {
    /// The index cache, in MiB.
    pub index_mb: usize,
    /// The metadata cache, in MiB.
    pub metadata_mb: usize,
}

impl CacheSizes {
    /// Default for `DT_INDEX_CACHE_MB`: 1.5 GiB, large enough to keep a typical vector-map IVF_FLAT
    /// index loaded in memory (~15.6 KiB per 2,048-dim vector; e.g. ~1.25 GiB for 80k points).
    /// Larger maps should raise this bound accordingly; entries beyond the bound are evicted LRU.
    pub const DEFAULT_INDEX_MB: usize = 1536;
    /// Default for `DT_BUFFER_CACHE_MB`: 256 MiB for the in-memory Hot Buffer cache (enough to hold
    /// several typical write passes before LRU eviction).
    pub const DEFAULT_BUFFER_MB: usize = 256;
    /// `DT_METADATA_CACHE_MB`'s default.
    pub const DEFAULT_METADATA_MB: usize = 64;
}

impl Default for CacheSizes {
    fn default() -> Self {
        CacheSizes { index_mb: Self::DEFAULT_INDEX_MB, metadata_mb: Self::DEFAULT_METADATA_MB }
    }
}

/// What the two caches hold right now.
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheUse {
    /// Bytes in the index cache.
    pub index_bytes: usize,
    /// Entries in the index cache.
    pub index_entries: usize,
    /// Bytes in the metadata cache.
    pub metadata_bytes: usize,
    /// Entries in the metadata cache.
    pub metadata_entries: usize,
}

const MIB: usize = 1024 * 1024;

/// An open, read-only handle on the store. Cheap to clone: it shares one connection.
#[derive(Clone)]
pub struct Store {
    conn: Connection,
    session: Arc<lancedb::Session>,
    caches: CacheSizes,
    /// How many times each table was opened for a read through this handle and its clones: what a
    /// test counts to prove a start reads no `raw` rows.
    reads: Arc<Mutex<HashMap<String, usize>>>,
    /// How many rows each counted read materialized, per table: used by tests to verify that
    /// incremental reads scan only changed rows.
    rows_read: Arc<Mutex<HashMap<String, usize>>>,
    /// The name the session-stats table goes by: [`SESSION_STATS`], except in a test that must not
    /// touch the real one.
    stats_table: String,
    /// The provenance order the position reads rank rows by: fingerprint -> `narrative_run.created`.
    /// Read once, and again when a row names a fingerprint it does not hold ([`narration`]).
    pub(crate) made_at: Arc<RwLock<Option<HashMap<String, String>>>>,
    /// The config this handle was opened with: [`declare_table`] needs the catalog and the key.
    cfg: StoreConfig,
    /// A read-only handle at fixed versions ([`Store::pinned_at`]): every read opens its table at the version
    /// named here, any unlisted table is refused, and every write is refused. Used to read a live store
    /// consistently while it continues serving.
    pinned: Option<Arc<HashMap<String, u64>>>,
    /// In-memory Hot Buffer cache shared across every clone of this handle so both tool-facing buffer
    /// reads and live service reads avoid redundant storage scans.
    buffer: Arc<crate::live_cache::BufferCache>,
}

impl Store {
    /// Returns the shared Hot Buffer cache.
    pub fn buffer_cache(&self) -> &crate::live_cache::BufferCache {
        &self.buffer
    }

    /// Whether the buffer's reads may come from the cache: the standard buffer of a handle that reads the
    /// latest versions (a pinned handle reads its own fixed versions from the table).
    pub(crate) fn buffer_cached(&self, table: &str) -> bool {
        table == crate::HOT_BUFFER && self.pinned.is_none()
    }

    /// The one connection, for the crate's own read and write modules.
    pub(crate) fn conn(&self) -> &Connection {
        &self.conn
    }

    /// The config this handle was opened with.
    pub(crate) fn config(&self) -> &StoreConfig {
        &self.cfg
    }

    /// Public read-only access to the store's S3 & catalog configuration.
    pub fn store_config(&self) -> &StoreConfig {
        &self.cfg
    }

    /// Open a table for a read, and count it. Every read path of the crate opens through here;
    /// the writes open through [`Store::open_write`] and are not counted. A table-bucket store's table
    /// is opened by its path ([`open_table`]); a plain store's by name, as before.
    pub(crate) async fn open_read(&self, table: &str) -> Result<lancedb::Table, Error> {
        *self.reads.lock().unwrap().entry(table.to_string()).or_insert(0) += 1;
        if let Some(pins) = &self.pinned {
            let Some(v) = pins.get(table) else {
                return Err(Error::Store(format!("table {table} was not found among the pinned versions (read only)")));
            };
            let tbl = self.open_any(table).await?;
            tbl.checkout(*v).await.map_err(|e| Error::Store(format!("{table} at version {v}: {e}")))?;
            // as in pinned::read_at: reading the version back makes a missing one fail here, not later
            let at = tbl.version().await.map_err(|e| Error::Store(format!("{table} at version {v}: {e}")))?;
            if at != *v {
                return Err(Error::Store(format!("{table} at version {v}: opened at {at} instead")));
            }
            return Ok(tbl);
        }
        if self.cfg.is_table_bucket() {
            // Within one read request each table is opened once and shared across its steps
            return crate::buckets::open_shared(self, table, None).await.map_err(|e| match e {
                Error::Store(m) if m.starts_with("no table ") => Error::Store(format!("{m} (table {table} was not found)")),
                other => other,
            });
        }
        self.open_any(table).await
    }

    /// Open a table to write it: by its path in a table bucket, by name in a plain store. Refused on a
    /// pinned (read-only) handle.
    pub(crate) async fn open_write(&self, table: &str) -> Result<lancedb::Table, Error> {
        if self.pinned.is_some() {
            return Err(Error::Store(format!("refused: a write to {table} through a read-only handle pinned at fixed versions")));
        }
        self.open_any(table).await
    }

    async fn open_any(&self, table: &str) -> Result<lancedb::Table, Error> {
        if self.cfg.is_table_bucket() {
            // `open_table` reports a missing table as "no table … at …"; callers that treat a missing
            // table as empty also match "was not found", so both phrases are preserved.
            return open_table(self, table).await.map_err(|e| match e {
                Error::Store(m) if m.starts_with("no table ") => Error::Store(format!("{m} (table {table} was not found)")),
                other => other,
            });
        }
        self.conn.open_table(table).execute().await.map_err(store_err)
    }

    /// Whether this store is a table bucket: its tables found by path, its block reads live.
    pub fn is_table_bucket(&self) -> bool {
        self.cfg.is_table_bucket()
    }

    /// How many reads this handle (and its clones) has opened on a table.
    pub fn reads_of(&self, table: &str) -> usize {
        self.reads.lock().unwrap().get(table).copied().unwrap_or(0)
    }

    /// How many rows this handle (and its clones) has materialized from a table through a counted
    /// read: the intake verify's reads of `raw`.
    pub fn rows_read_of(&self, table: &str) -> usize {
        self.rows_read.lock().unwrap().get(table).copied().unwrap_or(0)
    }

    pub(crate) fn count_rows_read(&self, table: &str, n: usize) {
        *self.rows_read.lock().unwrap().entry(table.to_string()).or_insert(0) += n;
    }

    /// The same connection, with the session-stats table under another name and its own read
    /// counts. For a test only: the real table is shared with the running service.
    pub fn with_session_stats_table(&self, name: &str) -> Store {
        Store {
            conn: self.conn.clone(),
            session: self.session.clone(),
            caches: self.caches,
            reads: Arc::new(Mutex::new(HashMap::new())),
            rows_read: Arc::new(Mutex::new(HashMap::new())),
            stats_table: name.to_string(),
            made_at: self.made_at.clone(),
            cfg: self.cfg.clone(),
            pinned: self.pinned.clone(),
            buffer: self.buffer.clone(),
        }
    }

    /// The same connection, read-only, with every table pinned to the version named in `versions`.
    /// Reading a table not listed in `versions` is refused (a missing table is omitted and reads as
    /// missing), and every write through this handle is refused.
    pub fn pinned_at(&self, versions: HashMap<String, u64>) -> Store {
        let mut s = self.with_session_stats_table(&self.stats_table);
        s.reads = self.reads.clone();
        s.rows_read = self.rows_read.clone();
        s.pinned = Some(Arc::new(versions));
        s
    }

    /// A table's newest version now, or `None` when the store has no such table. Reads nothing else; works
    /// on a plain store and a table bucket alike. What a pin records ([`Store::pinned_at`]).
    pub async fn table_version(&self, table: &str) -> Result<Option<u64>, Error> {
        match self.open_any(table).await {
            Ok(t) => Ok(Some(t.version().await.map_err(store_err)?)),
            Err(e) if e.to_string().contains("not found") || e.to_string().contains("was not found") => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// The versions this handle reads at, when it is pinned.
    pub fn pinned_versions(&self) -> Option<&HashMap<String, u64>> {
        self.pinned.as_deref()
    }

    /// The name the session-stats table goes by on this handle.
    pub fn session_stats_table(&self) -> &str {
        &self.stats_table
    }

    /// Open one connection to the store, for the life of the `Store`, with the default cache sizes.
    pub async fn open(cfg: &StoreConfig) -> Result<Store, Error> {
        Store::open_with_caches(cfg, CacheSizes::default()).await
    }

    /// Open one connection whose session caches are sized as given, never LanceDB's defaults.
    pub async fn open_with_caches(cfg: &StoreConfig, caches: CacheSizes) -> Result<Store, Error> {
        let session = Arc::new(lancedb::Session::new(
            caches.index_mb * MIB,
            caches.metadata_mb * MIB,
            Arc::new(lancedb::ObjectStoreRegistry::default()),
        ));
        let conn = lancedb::connect(&cfg.uri())
            .storage_options(cfg.storage_options())
            .session(session.clone())
            .execute()
            .await
            .map_err(store_err)?;
        Ok(Store {
            conn,
            session,
            caches,
            reads: Arc::new(Mutex::new(HashMap::new())),
            rows_read: Arc::new(Mutex::new(HashMap::new())),
            stats_table: SESSION_STATS.to_string(),
            made_at: Arc::new(RwLock::new(None)),
            cfg: cfg.clone(),
            pinned: None,
            buffer: Arc::new(crate::live_cache::BufferCache::new(
                std::env::var("DT_BUFFER_CACHE_MB")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(CacheSizes::DEFAULT_BUFFER_MB),
            )),
        })
    }

    /// The cache sizes this connection was opened with.
    pub fn cache_sizes(&self) -> CacheSizes {
        self.caches
    }

    /// What the connection's session caches hold now: proof a read went through this session.
    pub async fn cache_use(&self) -> CacheUse {
        let i = self.session.index_cache_stats().await;
        let m = self.session.metadata_cache_stats().await;
        CacheUse {
            index_bytes: i.size_bytes,
            index_entries: i.num_entries,
            metadata_bytes: m.size_bytes,
            metadata_entries: m.num_entries,
        }
    }

    /// The `digest_run` row for `run_id`: its `session`, or `None`. The run's `narration_fp` records
    /// how its first beats were made and is not read to find any.
    pub async fn run_row(&self, run_id: &str) -> Result<Option<String>, Error> {
        let filter = format!("run_id = {}", sql_str(run_id)?);
        let batches = self.rows(T_RUN, &filter, &["session"], 1).await?;
        for batch in &batches {
            let session = column(batch, T_RUN, "session")?;
            if session.len() > 0 {
                return Ok(Some(session.value(0).to_string()));
            }
        }
        Ok(None)
    }

    /// The texts of the named beats: one `WHERE id IN (...)` over `session_cache`.
    pub async fn beat_texts(&self, ids: &[String]) -> Result<HashMap<String, String>, Error> {
        self.beat_texts_with_visibility(ids, Visibility::ReadyOnly).await
    }

    /// Like [`Store::beat_texts`], with explicit hot-buffer [`Visibility`].
    pub async fn beat_texts_with_visibility(&self, ids: &[String], vis: Visibility) -> Result<HashMap<String, String>, Error> {
        if self.is_table_bucket() {
            return self.live_texts_with_visibility(ids, vis).await;
        }
        self.texts_by_id(T_BEATS, ids).await
    }

    /// The texts of the named tiles: one `WHERE id IN (...)` over `narrative_summary`.
    pub async fn tile_texts(&self, ids: &[String]) -> Result<HashMap<String, String>, Error> {
        self.tile_texts_with_visibility(ids, Visibility::ReadyOnly).await
    }

    /// Like [`Store::tile_texts`], with explicit hot-buffer [`Visibility`].
    pub async fn tile_texts_with_visibility(&self, ids: &[String], vis: Visibility) -> Result<HashMap<String, String>, Error> {
        if self.is_table_bucket() {
            return self.live_texts_with_visibility(ids, vis).await;
        }
        self.texts_by_id(T_TILES, ids).await
    }

    /// One batched targeted fetch: `{id: text}` for only the named blocks, columns `id` and `text`.
    ///
    /// A table that does not exist yields an empty map, so the reader reports the blocks as
    /// [`Error::NotBuilt`] rather than as a store failure — the Python's `_fetch` swallows the same
    /// case. Every other LanceDB error is reported as [`Error::Store`].
    async fn texts_by_id(
        &self,
        table: &str,
        ids: &[String],
    ) -> Result<HashMap<String, String>, Error> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let filter = format!("id IN {}", sql_in(ids)?);
        let batches = match self.rows(table, &filter, &["id", "text"], ids.len()).await {
            Ok(b) => b,
            Err(Error::Store(msg)) if msg.contains("was not found") => return Ok(HashMap::new()),
            Err(e) => return Err(e),
        };
        let mut out = HashMap::with_capacity(ids.len());
        for batch in &batches {
            let id = column(batch, table, "id")?;
            let text = column(batch, table, "text")?;
            for i in 0..batch.num_rows() {
                out.insert(id.value(i).to_string(), text.value(i).to_string());
            }
        }
        Ok(out)
    }

    /// The shared query path: open the table, filter, select the named columns, collect the batches.
    async fn rows(
        &self,
        table: &str,
        filter: &str,
        columns: &[&str],
        limit: usize,
    ) -> Result<Vec<RecordBatch>, Error> {
        let tbl = self.open_read(table).await?;
        let t0 = std::time::Instant::now();
        let out = tbl
            .query()
            .only_if(filter)
            .select(Select::Columns(
                columns.iter().map(|c| c.to_string()).collect(),
            ))
            .limit(limit)
            .execute()
            .await
            .map_err(store_err)?
            .try_collect::<Vec<_>>()
            .await
            .map_err(store_err)?;
        readlog::batches(table, "query", t0, &out, Some(filter));
        Ok(out)
    }
}

/// A LanceDB error, flattened to its `Display`. The LanceDB error type stops here.
pub(crate) fn store_err<E: std::fmt::Display>(e: E) -> Error {
    Error::Store(e.to_string())
}

/// Pull a `Utf8` column out of a batch, or say which table and column was not there.
fn column<'a>(batch: &'a RecordBatch, table: &str, name: &str) -> Result<&'a StringArray, Error> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| Error::Store(format!("{table}.{name} is not a string column")))
}

/// One SQL string literal. Any value carrying a quote is refused at the door, so nothing a filter
/// is built from can inject into it — the Python's `_sql_in` does the same.
pub(crate) fn sql_str(value: &str) -> Result<String, Error> {
    if value.contains('\'') || value.contains('"') {
        return Err(Error::Store(format!("unexpected quote in {value:?}")));
    }
    Ok(format!("'{value}'"))
}

/// A SQL `IN (...)` value list.
pub(crate) fn sql_in(ids: &[String]) -> Result<String, Error> {
    let mut parts = Vec::with_capacity(ids.len());
    for id in ids {
        parts.push(sql_str(id)?);
    }
    Ok(format!("({})", parts.join(",")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_uri_is_the_bucket_and_the_lance_prefix() {
        let cfg = StoreConfig {
            endpoint: "http://localhost:8333".into(),
            bucket: "graph-spike".into(),
            access_key: "k".into(),
            secret_key: "s".into(),
            region: "us-east-1".into(),
            allow_http: true,
            catalog: String::new(),
            namespace: "lance".into(),
            assets_bucket: None,
        };
        assert_eq!(cfg.assets_bucket_name(), "graph-spike-assets");
        let mut long_cfg = cfg.clone();
        long_cfg.bucket = format!("pioneer-{}-end", "a".repeat(52));
        let long_name = long_cfg.assets_bucket_name();
        assert!(long_name.len() <= 63, "bucket name exceeded 63 chars: {long_name}");
        assert!(long_name.ends_with("-assets"));
        assert!(!long_name.ends_with("--assets"));
        assert_eq!(cfg.uri(), "s3://graph-spike/lance");
        let opts = cfg.storage_options();
        assert_eq!(
            opts,
            vec![
                ("endpoint".to_string(), "http://localhost:8333".to_string()),
                ("aws_access_key_id".to_string(), "k".to_string()),
                ("aws_secret_access_key".to_string(), "s".to_string()),
                ("region".to_string(), "us-east-1".to_string()),
                ("allow_http".to_string(), "true".to_string()),
                ("timeout".to_string(), "60s".to_string()),
                ("connect_timeout".to_string(), "10s".to_string()),
                ("pool_idle_timeout".to_string(), "60s".to_string()),
                ("client_retry_timeout".to_string(), "120".to_string()),
            ]
        );
    }

    #[test]
    fn quotes_are_refused_at_the_door() {
        assert!(sql_str("narr:ok/fp/000001").is_ok());
        assert!(sql_str("narr:bad'; DROP").is_err());
        assert!(sql_str("narr:bad\"quote").is_err());
        assert!(sql_in(&["a".to_string(), "b".to_string()]).unwrap() == "('a','b')");
        assert!(sql_in(&["a".to_string(), "b'".to_string()]).is_err());
    }
}

/// Live read-only test verifying that a pinned handle reads at its pinned version and refuses
/// writes and unpinned tables. Ignored by default; requires `S3_*` environment variables.
#[cfg(test)]
mod pinned_handle {
    use super::*;

    #[tokio::test]
    #[ignore = "live: needs the spike server (test-store.sh)"]
    async fn a_pinned_handle_reads_at_its_pin_and_refuses_every_write_and_every_unpinned_table() {
        let cfg = StoreConfig::from_env().expect("the store's S3_* values");
        let open = Store::open(&cfg).await.expect("open the store");
        let now = open.table_version("nodes").await.expect("read").expect("nodes exists");
        assert!(now > 1, "nodes has more than one version ({now})");
        let s = open.pinned_at(HashMap::from([("nodes".to_string(), now - 1)]));
        let t = s.open_read("nodes").await.expect("nodes at its pin");
        assert_eq!(t.version().await.unwrap(), now - 1, "read at the pinned version, not the newest");
        let w = s.open_write("nodes").await.err().expect("a write is refused").to_string();
        assert!(w.contains("read-only handle"), "{w}");
        let r = s.open_read("edges").await.err().expect("an unpinned table is refused").to_string();
        assert!(r.contains("not found among the pinned versions"), "{r}");
        let c = s.create_session_stats(&[]).await.err().expect("session_stats is not written").to_string();
        assert!(c.contains("read-only"), "{c}");
        assert!(s.drop_session_stats().await.is_err());
        assert_eq!(open.table_version("nodes").await.unwrap(), Some(now), "nothing was written");
    }
}
