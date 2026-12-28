//! The Datalake Service.
//!
//! One program owns the store. It takes a session delta through one door, runs the work that
//! follows a write off a queue of subprocesses, expresses a run through the `dofm` crate, searches
//! by meaning, and serves the five-tab GUI that shows all of it.
//!
//! A library with a thin `main.rs`, so the same core can be called in process.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use axum::extract::Request;
use axum::middleware::Next;
use axum::response::Response;
use axum::routing::{get, post, put};
use axum::Router;
use serde_json::{json, Value};
use tower_http::services::{ServeDir, ServeFile};

pub mod api;
pub mod backup;
pub mod bootstrap;
pub mod config;
pub mod distill;
pub mod guard;
pub mod health;
pub mod intake;
pub mod maintain;
pub mod pass;
pub mod queue;
pub mod reembed;
pub mod search;
pub mod sessions;
pub mod settings;
pub mod storage_health;
pub mod tree;
pub mod vectorize;

use crate::config::Config;
use crate::intake::{Cursor, Intake, Msg, RawMeta};
use crate::queue::{EnqueueRequest, Enqueued, InProcessStage, Job, Queue};
use crate::search::{Embedder, TaskTypeEmbedder};
use crate::sessions::SessionIndex;

/// Harden the Datalake process at startup: restrict newly created files to owner-only (`umask 0077`)
/// and disable ptrace / core dumps (`PR_SET_DUMPABLE=0` on Linux) so same-UID sandboxed processes
/// cannot inspect `/proc/<pid>/environ` or process memory.
pub fn harden_process() {
    #[cfg(unix)]
    unsafe {
        libc::umask(0o077);
    }
    #[cfg(target_os = "linux")]
    unsafe {
        if libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) != 0 {
            eprintln!(
                "datalake :: prctl(PR_SET_DUMPABLE, 0) failed: {}",
                std::io::Error::last_os_error()
            );
        }
    }
}

/// Query the Linux `PR_GET_DUMPABLE` flag (`0` once [`harden_process`] has run).
#[cfg(target_os = "linux")]
pub fn dumpable_flag() -> i32 {
    unsafe { libc::prctl(libc::PR_GET_DUMPABLE, 0, 0, 0, 0) }
}

/// The port the one command serves on when `PORT` says nothing.
pub const PORT: u16 = config::DEFAULT_PORT;

/// What the reader wrote from a block to a point: the block's reading.
pub const READINGS: [&str; 2] = ["grounds", "mentions"];

/// The point-to-point edges a reading wrote at the block's clock.
pub const AT_CLOCK: [&str; 3] = ["supersedes", "proposed_by", "operates_on"];

/// Everything the handlers share.
pub struct App {
    /// The environment the service read at start.
    pub cfg: Config,
    /// The one door to the store, if the six `S3_*` values were there.
    pub store: Option<store::Store>,
    /// The store's URI, for `/health`.
    pub store_uri: String,
    /// Intake's spools, chains and request log.
    pub intake: Arc<Intake>,
    /// The queue and its scheduler.
    pub queue: Arc<Queue>,
    /// The session list, kept ready.
    pub sessions: Arc<SessionIndex>,
    /// The one embedder.
    pub embedder: Arc<dyn Embedder>,
    /// Express answers kept ready, keyed on the request.
    /// The answers as the Memory Builder Service gave them, cleared at each flush.
    pub express_cache: Mutex<HashMap<String, serde_json::Value>>,
    /// When the service started.
    pub started: Instant,
    embedder_health: Mutex<Option<(Instant, bool)>>,
    /// The inspector's picked stores: each stores-file entry opened once,
    /// on its first use, and kept. Read-only use; never the service's own store.
    pub picked: Mutex<HashMap<String, store::Store>>,
    /// The vector map kept open, its index in the index cache.
    pub map: store::MapCache,
    /// The store's settings list and the values set in it (`state/settings.json`).
    pub settings: Arc<settings::Settings>,
    /// The search embedder as its own type, when it is the task type's (not a test's stub): what a change of
    /// `models.<task_type>` swaps, and what the pass's re-embedding asks for the setup's key.
    pub task_embedder: Option<Arc<TaskTypeEmbedder>>,
    /// Guard 2d (zero-model Day-1 boot): true once vector tables (`nodes`, `edges`, `node_embedding`,
    /// `hot_buffer`, `flush_log`, etc.) are declared in the store. Always true when `mem_resilience` is off.
    pub vector_tables_ready: Arc<AtomicBool>,
    /// Guard 2d: serializes atomic one-time vector table initialization when the first embedder is bound.
    pub vector_init_lock: Arc<tokio::sync::Mutex<()>>,
    /// Standard SeaweedFS S3 client for S3-native `assets` objects (`S3_ASSETS_BUCKET`).
    /// Always constructed when a store is open so `GET /asset/:sha256` can read `s3_key` rows
    /// unconditionally even if `DT_FLAG_S3_ASSETS` is later toggled off.
    pub assets_s3: Option<store::AssetS3>,
    /// Non-`None` when `DT_FLAG_S3_ASSETS=1` and the startup bucket accessibility probe failed.
    pub assets_bucket_error: Option<String>,
    /// Per-launch random hex secret written with mode `0600` to `<state_dir>/settings-key`.
    /// Required as `Authorization: Bearer <secret>` on `PUT`/`DELETE /settings/:key`.
    pub settings_secret: String,
    /// Shared single-flight execution state and live health status for passes and cleanups.
    pub pass: Arc<pass::PassState>,
    /// Product-native cached read-only storage health snapshot surfaced in `GET /health`.
    pub storage_health: Arc<storage_health::StorageHealthCache>,
    /// Non-blocking customer backup status cache and single-flight execution state.
    pub backup: Arc<backup::BackupState>,
    /// Broadcasts `true` when shutdown begins so long-lived SSE streams close immediately.
    pub shutdown: tokio::sync::watch::Sender<bool>,
}

impl App {
    /// Subscribe to the server shutdown signal (`true` once shutdown begins).
    pub fn subscribe_shutdown(&self) -> tokio::sync::watch::Receiver<bool> {
        self.shutdown.subscribe()
    }

    /// Signal all long-lived SSE streams to close cleanly.
    pub fn trigger_shutdown(&self) {
        let _ = self.shutdown.send(true);
    }
    /// Whether `node_embedding` and vector-column `hot_buffer` are initialized and ready for vector
    /// search, flush, and indexing.
    pub fn vector_tables_ready(&self) -> bool {
        self.vector_tables_ready.load(Ordering::SeqCst)
    }

    /// Atomically declare missing vector tables once an embedder with `width` is connected.
    pub async fn ensure_vector_tables(&self, width: i32) -> Result<bool, String> {
        if self.vector_tables_ready() {
            return Ok(false);
        }
        let Some(st) = &self.store else { return Ok(false) };
        if !st.is_table_bucket() {
            self.vector_tables_ready.store(true, Ordering::SeqCst);
            return Ok(false);
        }
        let _guard = self.vector_init_lock.lock().await;
        if self.vector_tables_ready() {
            return Ok(false);
        }
        let types = vec![store::EmbeddingType { label: self.cfg.embedding_type.clone(), width }];
        let layouts = store::vector_table_layouts(&types).map_err(|e| format!("store :: {e}"))?;
        store::declare_missing(st, &layouts).await.map_err(|e| format!("store :: {e}"))?;
        for (name, schema) in &layouts {
            store::ensure_nullable_columns(st, name, schema)
                .await
                .map_err(|e| format!("store :: {name} columns: {e}"))?;
        }
        self.vector_tables_ready.store(true, Ordering::SeqCst);
        Ok(true)
    }
    /// The running-hash chain over what the service holds for a session: the store's rows, with
    /// the unflushed spool folded on top, so a writer never sees a cursor go backwards.
    pub async fn effective_chain(&self, session: &str) -> Result<Vec<String>, String> {
        if let Some(c) = self.intake.chain(session) {
            return Ok(c);
        }
        let mut chain = vec![intake::h0()];
        if let Some(store) = &self.store {
            let rows = store.raw_chain_rows(session).await.map_err(|e| e.to_string())?;
            let msgs: Vec<Msg> = rows
                .iter()
                .map(|r| Msg {
                    seq: r.seq,
                    role: r.role.clone(),
                    kind: r.kind.clone(),
                    text: r.text.clone(),
                    ts: r.ts.clone(),
                })
                .collect();
            chain = intake::chain_of(&msgs);
        }
        if let Some(spool) = self.intake.spool(session) {
            let cut = match (spool.delete_from, spool.messages.is_empty()) {
                (Some(c), _) => c.min(chain.len() - 1),
                (None, false) => spool.from.min(chain.len() - 1),
                (None, true) => chain.len() - 1,
            };
            chain.truncate(cut + 1);
            let start = chain.last().cloned().unwrap_or_else(intake::h0);
            chain.extend(intake::fold(&start, &spool.messages));
        }
        self.intake.set_chain(session, chain.clone());
        Ok(chain)
    }

    /// One edge, with the far end joined to `nodes`.
    pub async fn edge_rows(&self, edges: &[store::EdgeRow], outgoing: bool) -> Vec<Value> {
        let Some(store) = &self.store else { return Vec::new() };
        let mut unique: Vec<String> = edges
            .iter()
            .map(|e| if outgoing { e.dst.clone() } else { e.src.clone() })
            .collect();
        unique.sort();
        unique.dedup();
        let nodes: HashMap<String, store::NodeRow> = store
            .nodes_by_ids(&unique)
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|n| (n.id.clone(), n))
            .collect();
        self.edge_rows_with(&nodes, edges, outgoing)
    }

    /// The same, over a node map already fetched: what a page of blocks joins against.
    pub fn edge_rows_with(
        &self,
        nodes: &HashMap<String, store::NodeRow>,
        edges: &[store::EdgeRow],
        outgoing: bool,
    ) -> Vec<Value> {
        let ids: Vec<String> = edges
            .iter()
            .map(|e| if outgoing { e.dst.clone() } else { e.src.clone() })
            .collect();
        let mut out = Vec::with_capacity(edges.len());
        for (e, other_id) in edges.iter().zip(ids) {
            let run = e.source_session.split('|').nth(1).unwrap_or("").to_string();
            let node = nodes.get(&other_id);
            let minted_by = node.map(api::point_minted_by).unwrap_or_default();
            out.push(json!({
                "relation": e.relation,
                "other": {
                    "id": other_id,
                    "category": node.map(|n| n.category.clone()).unwrap_or_default(),
                    "title": node
                        .map(|n| if n.title.is_empty() { n.text.clone() } else { n.title.clone() })
                        .unwrap_or_else(|| other_id.clone()),
                    "minted": !minted_by.is_empty() && minted_by == run,
                },
                "valence": e.valence, "hot": e.hot, "central": e.central, "ts": e.ts,
            }));
        }
        out
    }

    /// A block's readings: the edges out of its object node, then the point-to-point edges written
    /// at the same clock for the same session.
    pub async fn block_edges(&self, block_id: &str, session: &str) -> Vec<Value> {
        self.block_edges_many(&[block_id.to_string()], session)
            .await
            .remove(block_id)
            .unwrap_or_default()
    }

    /// The readings of a whole page of blocks, in four store queries however many blocks there are.
    pub async fn block_edges_many(
        &self,
        block_ids: &[String],
        session: &str,
    ) -> HashMap<String, Vec<Value>> {
        let mut out: HashMap<String, Vec<Value>> = HashMap::new();
        let Some(store) = &self.store else { return out };
        if block_ids.is_empty() {
            return out;
        }
        let object_ids: Vec<String> = block_ids.iter().map(|b| format!("object:{b}")).collect();
        let objects = store.nodes_by_ids(&object_ids).await.unwrap_or_default();
        let clock_of: HashMap<String, String> =
            objects.iter().map(|o| (o.id.clone(), o.ts_first.clone())).collect();

        let own: Vec<store::EdgeRow> = store
            .edges_from_many(&object_ids)
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|e| READINGS.contains(&e.relation.as_str()))
            .collect();

        let mut clocks: Vec<String> = clock_of.values().cloned().collect();
        clocks.sort();
        clocks.dedup();
        let at_clock: Vec<store::EdgeRow> = store
            .edges_at_many(&clocks)
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|e| {
                !e.src.starts_with("object:")
                    && e.source_session.starts_with(session)
                    && AT_CLOCK.contains(&e.relation.as_str())
            })
            .collect();

        let mut far: Vec<String> = own.iter().chain(at_clock.iter()).map(|e| e.dst.clone()).collect();
        far.sort();
        far.dedup();
        let nodes: HashMap<String, store::NodeRow> = store
            .nodes_by_ids(&far)
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|n| (n.id.clone(), n))
            .collect();

        for (block, object) in block_ids.iter().zip(&object_ids) {
            let mine: Vec<store::EdgeRow> = own.iter().filter(|e| &e.src == object).cloned().collect();
            let mut rows = self.edge_rows_with(&nodes, &mine, true);
            if let Some(ts) = clock_of.get(object).filter(|t| !t.is_empty()) {
                let theirs: Vec<store::EdgeRow> =
                    at_clock.iter().filter(|e| &e.ts == ts).cloned().collect();
                rows.extend(self.edge_rows_with(&nodes, &theirs, true));
            }
            out.insert(block.clone(), rows);
        }
        out
    }

    /// Is the embedder answering? Checked at most every thirty seconds.
    pub async fn embedder_ok(&self) -> bool {
        if let Some((at, ok)) = *self.embedder_health.lock().unwrap() {
            if at.elapsed() < Duration::from_secs(30) {
                return ok;
            }
        }
        let ok = self.embedder.embed(vec!["ping".to_string()]).await.is_ok();
        *self.embedder_health.lock().unwrap() = Some((Instant::now(), ok));
        ok
    }

    /// Pull the map's vector column into the connection's cache, so the first search is not the one
    /// that waits for S3. A nearest of one against a zero vector reads the same column a real
    /// question does, through the same live reads, and nothing of its answer is kept. A plain store has
    /// no map to warm: it is served by today's build.
    pub async fn warm_search(&self) {
        let Some(store) = &self.store else { return };
        if !store.is_table_bucket() {
            eprintln!("search :: the store is not a table bucket; nothing to warm");
            return;
        }
        let Some(width) = self.embedder.width() else { return };
        let t0 = Instant::now();
        let zero = vec![0.0f32; width];
        let label = self.cfg.embedding_type.clone();
        // The warm-up is a search like any other: it waits its turn behind the one-at-a-time gate,
        // so a question asked in the first seconds never scans beside it.
        let gate = api::SEARCH_GATE.acquire().await.expect("the search gate is never closed");
        let blocks = store.live_nearest_blocks(&label, &zero, 1).await;
        let points = store.live_nearest_points(&label, &zero, 1).await;
        trim_heap().await;
        drop(gate);
        match (blocks, points) {
            (Ok(_), Ok(_)) => println!(
                "search :: node_embedding warm in {:.1} s (the [{label}] column, live)",
                t0.elapsed().as_secs_f64()
            ),
            (b, p) => eprintln!(
                "search :: warming failed: {:?} {:?}",
                b.err().map(|e| e.to_string()),
                p.err().map(|e| e.to_string())
            ),
        }
    }

    /// The inspector's saved views.
    pub fn views(&self) -> serde_json::Map<String, Value> {
        std::fs::read_to_string(self.cfg.views())
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Map<String, Value>>(&t).ok())
            .unwrap_or_default()
    }

    /// Write them back.
    pub fn write_views(&self, views: &serde_json::Map<String, Value>) {
        let _ = std::fs::write(self.cfg.views(), serde_json::to_string_pretty(views).unwrap_or_default());
    }
}

/// The service's own in-process stage: intake, spool to `raw`.
pub(crate) struct IntakeWorker {
    app: Weak<App>,
}

impl InProcessStage for IntakeWorker {
    fn run(
        &self,
        job: Job,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, String>> + Send>> {
        let weak = self.app.clone();
        Box::pin(async move {
            let Some(app) = weak.upgrade() else { return Err("the service is going down".into()) };
            flush(app, job.row.session).await
        })
    }

    /// Refresh only what the finished stage could have changed. An intake refreshed its row itself,
    /// from the `session_stats` row it wrote, so nothing more is done for one here.
    fn messages_of(&self, session: &str) -> Option<usize> {
        let app = self.app.upgrade()?;
        app.sessions.get(session).map(|r| r.messages)
    }

    fn touched(&self, session: String, stage: String) {
        if stage == "intake" {
            return;
        }
        let weak = self.app.clone();
        tokio::spawn(async move {
            if let Some(app) = weak.upgrade() {
                if let Some(store) = &app.store {
                    let _ = match stage.as_str() {
                        "narrate" => app.sessions.refresh_run_with_resilience(store, &session, app.cfg.mem_resilience).await,
                        "title" | "summarize" => app.sessions.refresh_summary(store, &session).await,
                        _ => app.sessions.refresh_counts(store, &session).await,
                    };
                }
            }
        });
    }

    fn newest_run(
        &self,
        session: String,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Option<String>, String>> + Send>> {
        let weak = self.app.clone();
        Box::pin(async move {
            let Some(app) = weak.upgrade() else { return Err("the service is going down".into()) };
            let Some(store) = &app.store else { return Err("no store open".into()) };
            store
                .newest_run(&session)
                .await
                .map(|r| r.map(|r| r.run_id))
                .map_err(|e| e.to_string())
        })
    }

    /// The catch-up poke's list, from the session index the Manager and `/health` already read.
    fn behind_distilled(
        &self,
        cap: usize,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Vec<String>> + Send>> {
        let weak = self.app.clone();
        Box::pin(async move {
            match weak.upgrade() {
                Some(app) => app.sessions.behind_distilled(cap),
                None => Vec::new(),
            }
        })
    }

    /// The weekly sweep's arc, from the same session index: every distilled session, in id order,
    /// resuming after the session last week's arc ended on.
    fn distilled_after(
        &self,
        after: String,
        cap: usize,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Vec<String>> + Send>> {
        let weak = self.app.clone();
        Box::pin(async move {
            match weak.upgrade() {
                Some(app) => app.sessions.distilled_after(&after, cap),
                None => Vec::new(),
            }
        })
    }

    /// A session's facts for the classifier: its `session_stats` row (or, before that table is built,
    /// the same fold over its `raw` rows) with `turns` and `replies` counted from `raw`. A session the
    /// store does not hold has no turns and no replies, so it is never processed.
    fn session_facts(
        &self,
        session: String,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Option<Value>, String>> + Send>> {
        let weak = self.app.clone();
        Box::pin(async move {
            let Some(app) = weak.upgrade() else { return Err("the service is going down".into()) };
            let Some(store) = &app.store else { return Ok(None) };
            let stat = match store.session_stats_exists().await.map_err(|e| e.to_string())? {
                true => store.session_stat(&session).await.map_err(|e| e.to_string())?,
                false => None,
            };
            let stat = match stat {
                Some(s) => Some(s),
                None => store.raw_session_stat(&session).await.map_err(|e| e.to_string())?,
            };
            let (turns, replies) = match stat.as_ref().and_then(|s| s.turns.zip(s.replies)) {
                Some((t, r)) => (t as usize, r as usize),
                None => store.raw_turns_and_replies(&session).await.map_err(|e| e.to_string())?,
            };
            let st = stat.unwrap_or_default();
            Ok(Some(json!({
                "session": session,
                "source": st.source,
                "title": st.title,
                "is_subagent": st.is_subagent,
                "messages": st.messages,
                "kind": st.kind,
                "parent": st.parent,
                "turns": turns,
                "replies": replies,
            })))
        })
    }
}

/// The intake worker: the spool **as it stands when the job starts** written to `raw` in one store
/// version, verified against the tail of what it wrote, and `narrate` enqueued behind it.
///
/// Two concurrency invariants live here. The spool is *taken*, not read and later
/// cleared, so a post arriving while this job writes opens a fresh spool behind it and is neither
/// swept into this batch nor dropped by a clear at the end. And the verify compares the store's own
/// rows **up to this job's own tail** against the `after` of the last delta in the spool it took —
/// never against the live cursor, which by then may already be ahead.
pub async fn flush(app: Arc<App>, session: String) -> Result<String, String> {
    if session.is_empty() {
        // An intake job with no session is the hourly pass's save: everything waiting, in batches.
        return save_all(app).await;
    }
    let Some(_save_lock) = app.backup.try_acquire_save_lock() else {
        return Ok(format!("backup running; kept spooled {session} for the next save"));
    };
    let Some(spool) = app.intake.take_spool(&session) else {
        return Ok(format!("nothing spooled for {session}"));
    };
    match write_spool(&app, &session, &spool).await {
        Ok(lines) => Ok(lines),
        Err(e) => {
            // The job owns these messages; if it could not write them they go back on the spool,
            // under anything posted since, rather than being lost with the failed job.
            app.intake.restore_spool(spool);
            Err(e)
        }
    }
}

/// What a waiting asset's record says (inline and S3-native assets): `state/assets/pending/<sha256>.json`.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct PendingAsset {
    pub kind: String,
    pub mime: String,
    #[serde(default)]
    pub byte_len: usize,
    /// Bucket-relative S3 key (`assets/<sha256>`) when bytes were already uploaded to `S3_ASSETS_BUCKET`.
    #[serde(default)]
    pub s3_key: Option<String>,
}

/// Metadata-only read of `state/assets/pending/<sha256>.json` (used by S3-native assets where no `.bin` copy sits on disk).
pub fn pending_asset_meta(cfg: &Config, sha256: &str) -> Option<PendingAsset> {
    let dir = cfg.asset_pending();
    serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{sha256}.json"))).ok()?).ok()
}

/// A posted legacy inline asset waiting for the hourly save, with its bytes; `None` when it does not wait.
/// A record whose bytes are missing, or not as long as it says, is not whole and is not served.
pub fn pending_asset(cfg: &Config, sha256: &str) -> Option<(PendingAsset, Vec<u8>)> {
    let dir = cfg.asset_pending();
    let meta = pending_asset_meta(cfg, sha256)?;
    let bytes = std::fs::read(dir.join(format!("{sha256}.bin"))).ok()?;
    (bytes.len() == meta.byte_len).then_some((meta, bytes))
}

/// The hourly save's assets (inline and S3-native): every asset posted since the last save, written in ONE
/// write — one assets version for the batch, keyed by content, a hash given twice or already held written once —
/// and only then removed from where they waited. Handles both S3-backed pending records (metadata JSON only;
/// bytes already durable in `S3_ASSETS_BUCKET`) and legacy inline `.bin` pending records.
pub async fn save_assets(app: &App, store: &store::Store) -> Result<String, String> {
    let dir = app.cfg.asset_pending();
    let mut waiting: Vec<(String, PendingAsset, Vec<u8>)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        let mut names: Vec<String> = rd
            .flatten()
            .filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".json")).map(str::to_string))
            .collect();
        names.sort();
        for sha in names {
            if let Some(meta) = pending_asset_meta(&app.cfg, &sha) {
                if meta.s3_key.as_deref().is_some_and(|k| !k.is_empty()) {
                    waiting.push((sha, meta, Vec::new()));
                } else if let Some((m, bytes)) = pending_asset(&app.cfg, &sha) {
                    waiting.push((sha, m, bytes));
                }
            }
        }
    }
    if waiting.is_empty() {
        return Ok("no assets waiting".into());
    }
    let batch: Vec<store::NewAsset> = waiting
        .iter()
        .map(|(sha, m, data)| store::NewAsset {
            sha256: sha,
            kind: &m.kind,
            mime: &m.mime,
            data,
            byte_len: if m.s3_key.as_deref().is_some_and(|k| !k.is_empty()) { m.byte_len } else { data.len() },
            s3_key: m.s3_key.as_deref().filter(|k| !k.is_empty()),
        })
        .collect();
    let bytes: usize = batch.iter().map(|a| a.byte_len).sum();
    let (n, version) = store
        .upsert_assets(&batch)
        .await
        .map_err(|e| format!("the save could not write assets ({e}); the {} waiting are kept for the next save", waiting.len()))?;
    for (sha, _, _) in &waiting {
        let _ = std::fs::remove_file(dir.join(format!("{sha}.bin")));
        let _ = std::fs::remove_file(dir.join(format!("{sha}.json")));
    }
    let line = format!("store write :: assets {n} rows ({bytes} bytes) -> version {version} (one write)");
    println!("{line}");
    Ok(line)
}

/// The hourly pass's save: every spool waiting, written in batches — one write
/// into `raw` for all of their messages, one into `session_stats` for all of their rows, one start of
/// the narration decision for all of them, one write into `jobs` for the narrations it admits. Batching
/// avoids per-session writes fragmenting those tables into thousands of small files during catch-up.
///
/// Each session is still verified against its own tail, as [`write_spool`] does, and a session that
/// fails its verify gets its spool back for the next pass while the rest are saved. A spool that cuts its
/// session (rare: an edited prompt) goes through [`write_spool`] on its own, since its rows are first kept
/// aside. The job fails, with every failed session named, when any session failed.
pub async fn save_all(app: Arc<App>) -> Result<String, String> {
    let Some(store) = &app.store else { return Err("no store open".into()) };
    let Some(_save_lock) = app.backup.try_acquire_save_lock() else {
        return Ok("backup running; kept waiting assets and spools for the next save".into());
    };
    // Write every asset posted since the last save in one write, before the messages that name them.
    let assets = save_assets(&app, store).await?;
    let names = app.intake.spooled_sessions();
    if names.is_empty() {
        return Ok(format!("nothing spooled; {assets}"));
    }
    let taken: Vec<intake::Spool> = names.iter().filter_map(|s| app.intake.take_spool(s)).collect();
    let (cuts, plain): (Vec<_>, Vec<_>) = taken.into_iter().partition(|sp| sp.delete_from.is_some());
    let mut lines: Vec<String> = vec![assets];
    let mut failed: Vec<String> = Vec::new();

    for sp in cuts {
        let session = sp.session.clone();
        match write_spool(&app, &session, &sp).await {
            Ok(l) => lines.push(l),
            Err(e) => {
                app.intake.restore_spool(sp);
                failed.push(format!("{session}: {e}"));
            }
        }
    }

    // Compute each message's fork fingerprint, carried on from its conversation's previous message, and write it with the message.
    let plain_refs: Vec<&intake::Spool> = plain.iter().collect();
    let tree_fps = match tree::fps_for(store, &plain_refs).await {
        Ok(Some(f)) => Some(f),
        Ok(None) => {
            lines.push("tree :: raw has no fingerprints yet (before the fill); this save records no tree".into());
            None
        }
        Err(e) => {
            lines.push(format!("tree :: fingerprints not worked out ({e}); this save records no tree"));
            None
        }
    };

    // 1. Every message waiting, into `raw` in one write.
    let mut rows = Vec::new();
    for sp in &plain {
        let meta = RawMeta {
            session: sp.session.clone(),
            source: sp.source.clone(),
            title: sp.title.clone(),
            project: sp.project.clone(),
            created: sp.created.clone(),
            is_subagent: sp.is_subagent,
        };
        let fps = tree_fps.as_ref().and_then(|m| m.get(&sp.session)).map(|f| f.fps.as_slice());
        rows.extend(intake::raw_rows_with(&meta, &sp.messages, fps));
    }
    if !rows.is_empty() {
        match store.upsert_raw(&rows).await {
            Ok((written, version)) => {
                let line = format!("store write :: raw {written} rows of {} sessions -> version {version} (one write)", plain.len());
                println!("{line}");
                lines.push(line);
            }
            Err(e) => {
                for sp in plain {
                    app.intake.restore_spool(sp);
                }
                return Err(format!("the save could not write raw ({e}); every spool is kept for the next pass"));
            }
        }
    }

    // 2. Each session verified against its own tail; a failure keeps that session's spool.
    let mut saved: Vec<(intake::Spool, Vec<Msg>, usize)> = Vec::new();
    let mut vlines: Vec<String> = Vec::new();
    for sp in plain {
        let session = sp.session.clone();
        let res = match sp.end() {
            Some(end) => verify(&app, store, &session, &sp, end, &mut vlines).await,
            None => Ok((Vec::new(), app.intake.verified_point(&session).map(|p| p.count).unwrap_or(0))),
        };
        match res {
            Ok((mine, count)) => saved.push((sp, mine, count)),
            Err(e) => {
                app.intake.restore_spool(sp);
                failed.push(format!("{session}: {e}"));
            }
        }
    }
    lines.push(format!("verified {} sessions", saved.len()));

    // 3. Every session's `session_stats` row, in one write. A spool that brings only a name writes the name
    // onto the record in this same write, and nothing else: its counts stay the record's, and it queues no
    // narration. A name for a conversation the store does not hold yet waits, spooled, for its first messages.
    let saved_names: Vec<String> = saved.iter().map(|(sp, _, _)| sp.session.clone()).collect();
    let mut stats: Vec<store::RawSessionStat> = Vec::new();
    let mut named: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut waiting_names: Vec<intake::Spool> = Vec::new();
    let mut tree_extra: Vec<store::RawSessionStat> = Vec::new();
    {
        let table = store.session_stats_table().to_string();
        let mut gate = app.sessions.stats_gate().lock().await;
        if let Some(skipped) = gate.as_mut() {
            for (sp, _, _) in &saved {
                if sp.only_a_name() {
                    waiting_names.push(sp.clone());
                } else {
                    skipped.insert(sp.session.clone());
                }
            }
            lines.push(format!("{table} :: being built from raw; these sessions are recounted when the build lands"));
        } else if store.session_stats_exists().await.map_err(|e| e.to_string())? {
            let prev = store.session_stats_for(&saved_names).await.map_err(|e| e.to_string())?;
            for (sp, mine, count) in &saved {
                match intake::next_session_stat(prev.get(&sp.session), sp, mine) {
                    Some(st) if sp.only_a_name() => {
                        named.insert(st.session.clone());
                        stats.push(st);
                    }
                    Some(mut st) => {
                        st.messages = *count;
                        stats.push(st);
                    }
                    None if sp.only_a_name() => waiting_names.push(sp.clone()),
                    None => {}
                }
            }
            // Look up conversations whose first human message arrived (or whose shared run moved);
            // their origin and branch point, and any earlier-posted fork that now names one of them, go
            // into this same one write.
            if let Some(fps) = &tree_fps {
                let pairs: Vec<(&intake::Spool, Option<&store::RawSessionStat>)> = saved
                    .iter()
                    .filter(|(sp, _, _)| !sp.only_a_name())
                    .map(|(sp, _, _)| (sp, prev.get(&sp.session)))
                    .collect();
                let found = match tree::items_for(store, &pairs, fps).await {
                    Ok(items) => tree::record(store, &items, &mut stats).await,
                    Err(e) => Err(e),
                };
                match found {
                    Ok((extra, tl)) => {
                        lines.extend(tl);
                        tree_extra = extra;
                    }
                    Err(e) => lines.push(format!("tree :: no origin recorded this save ({e})")),
                }
            }
            if !stats.is_empty() {
                let all: Vec<store::RawSessionStat> = stats.iter().chain(tree_extra.iter()).cloned().collect();
                match store.upsert_session_stats(&all).await {
                    Ok((n, version)) => {
                        let line = format!("store write :: {table} {n} rows -> version {version} (one write)");
                        println!("{line}");
                        lines.push(line);
                    }
                    Err(e) => {
                        drop(gate);
                        for (sp, _, _) in saved {
                            app.intake.restore_spool(sp);
                        }
                        return Err(format!("the save could not write {table} ({e}); the spools are kept for the next pass"));
                    }
                }
            }
        } else {
            for (sp, _, _) in &saved {
                if sp.only_a_name() {
                    waiting_names.push(sp.clone());
                }
            }
            lines.push(format!("{table} :: not built yet; counted when the service builds it from raw"));
        }
    }
    for st in stats.iter().chain(tree_extra.iter()) {
        app.sessions.apply_stat(st);
    }
    if !named.is_empty() {
        lines.push(format!("{} named (the name only: no count moved, no narration)", named.len()));
    }
    if !waiting_names.is_empty() {
        lines.push(format!("{} names wait for their conversation's first messages", waiting_names.len()));
        for sp in waiting_names {
            app.intake.restore_spool(sp);
        }
    }

    // 4. The narration decision once for all of them, and their narrations queued in one write.
    stats.retain(|st| !named.contains(&st.session));
    if app.queue.has_tool("narrate") && !stats.is_empty() {
        let names: Vec<String> = stats.iter().map(|s| s.session.clone()).collect();
        // Use the record's own counts; `raw` is read only for a record that does not know them.
        let unknown: Vec<String> =
            stats.iter().filter(|s| s.turns.is_none() || s.replies.is_none()).map(|s| s.session.clone()).collect();
        let counts = if unknown.is_empty() {
            HashMap::new()
        } else {
            store.raw_turns_and_replies_for(&unknown).await.map_err(|e| e.to_string())?
        };
        let facts: Vec<(String, Value)> = stats
            .iter()
            .map(|st| {
                let (turns, replies) = match st.turns.zip(st.replies) {
                    Some((t, r)) => (t as usize, r as usize),
                    None => counts.get(&st.session).copied().unwrap_or((0, 0)),
                };
                (st.session.clone(), json!({
                    "session": st.session, "source": st.source, "title": st.title,
                    "is_subagent": st.is_subagent, "messages": st.messages, "kind": st.kind,
                    "parent": st.parent, "turns": turns, "replies": replies,
                }))
            })
            .collect();
        let verdicts = app.queue.admit_many(facts).await;
        let admitted: Vec<String> = names.iter().filter(|s| matches!(verdicts.get(*s), Some(Ok(())))).cloned().collect();
        let refused = names.len() - admitted.len();
        let (queued, waiting) = app.queue.enqueue_many_now("narrate", &admitted).await;
        let line = format!("narrate: {queued} queued, {waiting} already waiting, {refused} not narrated (not conversations)");
        println!("queue :: {line}");
        lines.push(line);
    }

    let summary = format!("saved {} sessions, {} rows; {}", saved_names.len(), rows.len(), lines.join("; "));
    if failed.is_empty() {
        Ok(summary)
    } else {
        eprintln!("save :: {} sessions failed and keep their spools: {}", failed.len(), failed.join(" | "));
        Err(format!("{summary}; {} sessions failed and keep their spools for the next pass: {}", failed.len(), failed.join(" | ")))
    }
}

/// The second half of an intake job: write one **taken** spool and verify it against its own tail.
///
/// Public so a test can play the two halves apart — take the spool, post again in the gap, then
/// write — and see that the verify still passes against the spool it holds and not against the
/// cursor the later post moved. [`flush`] is the whole job: take, then this.
pub async fn write_spool(app: &Arc<App>, session: &str, spool: &intake::Spool) -> Result<String, String> {
    let Some(store) = &app.store else { return Err("no store open".into()) };

    let mut lines: Vec<String> = Vec::new();
    if let Some(cut) = spool.delete_from {
        // Raw is permanent: the rows a cut replaces are first kept aside,
        // whole, as a session of their own — `<session>__superseded__<cut>-<end>` with kind `superseded`
        // and this session as its parent — and only then removed from this one. Nothing once stored is
        // dropped; the classifier never processes a superseded piece.
        let gone = store.raw_rows_from(session, cut).await.map_err(|e| e.to_string())?;
        if !gone.is_empty() {
            let aside = format!("{session}__superseded__{cut}-{}", cut + gone.len());
            let kept: Vec<store::RawRow> = gone
                .iter()
                .enumerate()
                .map(|(i, r)| store::RawRow {
                    id: intake::row_id(&aside, i),
                    session: aside.clone(),
                    seq: i as i64,
                    // A piece kept aside holds no fork fingerprint, so no lookup ever finds it.
                    tree_fp: r.tree_fp.as_ref().map(|_| String::new()),
                    ..r.clone()
                })
                .collect();
            let (n, version) = store.upsert_raw(&kept).await.map_err(|e| e.to_string())?;
            let st = store::RawSessionStat {
                session: aside.clone(),
                source: kept[0].source.clone(),
                title: kept[0].title.clone(),
                created: kept[0].created.clone(),
                first_ts: kept.iter().map(|r| r.ts.clone()).filter(|t| !t.is_empty()).min().unwrap_or_default(),
                last_ts: kept.iter().map(|r| r.ts.clone()).max().unwrap_or_default(),
                messages: kept.len(),
                is_subagent: kept[0].is_subagent,
                kind: "superseded".into(),
                parent: session.to_string(),
                turns: Some(kept.iter().filter(|r| matches!(r.role.as_str(), "user" | "mail" | "assistant")).count() as i64),
                replies: Some(kept.iter().filter(|r| r.role == "assistant").count() as i64),
                narratable: None,
                narratable_last: None,
                ..Default::default()
            };
            let (said, last) =
                store::narratable_of(kept.iter().map(|r| (r.seq, r.role.as_str(), r.kind.as_str(), r.text.as_str())));
            let st = store::RawSessionStat { narratable: Some(said), narratable_last: Some(last), ..st };
            if store.session_stats_exists().await.map_err(|e| e.to_string())? {
                store.upsert_session_stats(std::slice::from_ref(&st)).await.map_err(|e| e.to_string())?;
                app.sessions.apply_stat(&st);
            }
            let line = format!("store write :: raw kept aside {n} rows (seq >= {cut}) as {aside} -> version {version}");
            println!("{line}");
            lines.push(line);
        }
        let version = store.delete_raw_from(session, cut).await.map_err(|e| e.to_string())?;
        let line = format!("store write :: raw delete seq >= {cut}, kept aside first -> version {version}");
        println!("{line}");
        lines.push(line);
    }

    let meta = RawMeta {
        session: session.to_string(),
        source: spool.source.clone(),
        title: spool.title.clone(),
        project: spool.project.clone(),
        created: spool.created.clone(),
        is_subagent: spool.is_subagent,
    };
    // Compute fork fingerprints, carried on from the row below what this job writes (it is below any cut).
    let tree_fps = tree::fps_for(store, &[spool]).await.unwrap_or_else(|e| {
        lines.push(format!("tree :: fingerprints not worked out ({e}); no tree recorded"));
        None
    });
    let fps = tree_fps.as_ref().and_then(|m| m.get(session)).map(|f| f.fps.as_slice());
    let rows = intake::raw_rows_with(&meta, &spool.messages, fps);
    let (written, version) = store.upsert_raw(&rows).await.map_err(|e| e.to_string())?;
    let line = format!("store write :: raw {written} rows -> version {version}");
    println!("{line}");
    lines.push(line);

    // Verify what THIS job wrote against the spool's own `after`, starting from the
    // session's last verified point when one is kept so verification only costs what changed.
    let (mine, count) = match spool.end() {
        Some(end) => verify(app, store, session, spool, end, &mut lines).await?,
        None => (Vec::new(), app.intake.verified_point(session).map(|p| p.count).unwrap_or(0)),
    };

    // Write the session's `session_stats` row in the same pass, after the verify.
    // A failure here fails the job: its spool goes back and the rewrite is a replay.
    let (stat_line, kept_stat) = record_session_stat(app, store, spool, &mine, count, tree_fps.as_ref()).await?;
    lines.push(stat_line);

    // The intake's one refresh: the list's row takes its counts and clocks from the row just written and
    // reads nothing else. Only when no row was written (the table not built yet) is it read.
    match kept_stat {
        Some(st) => app.sessions.apply_stat(&st),
        None if spool.only_a_name() => {
            // No record to name yet; the name waits, spooled, for the conversation's first messages.
            app.intake.restore_spool(spool.clone());
            lines.push(format!("the name for {session} waits for its first messages"));
            return Ok(lines.join("; "));
        }
        None => {
            let _ = app.sessions.refresh_counts(store, session).await;
        }
    }
    if spool.only_a_name() {
        lines.push("named (the name only: no count moved, no narration)".into());
        return Ok(lines.join("; "));
    }
    if app.queue.has_tool("narrate") {
        // At most one pending narrate per session: several intakes in a row leave one waiting, and
        // the narrate that starts after them covers all of them.
        //
        // Only for a session the classifier says to distil: an agent
        // run or a session where nothing was said is stored raw above, and that is all.
        match app
            .queue
            .enqueue_processing(EnqueueRequest {
                stage: "narrate".into(),
                session: session.to_string(),
                ..Default::default()
            })
            .await
        {
            Enqueued::Queued(j) => lines.push(format!("enqueued narrate as {}", j.row.id)),
            Enqueued::Pending => lines.push("a narrate is already pending for this session".into()),
            Enqueued::Refused(why) => lines.push(format!("no narrate: {why}")),
        }
    }
    lines.push(format!("{written} rows written, {count} messages held"));
    Ok(lines.join("; "))
}

/// The verify of one intake job: the rows it wrote, folded and compared with the spool's own `after`.
///
/// With a kept point (the count and hash the last job verified) only the rows from that count to the
/// job's tail are read, and folded from that hash. The whole session below the tail is reread when
/// there is no point, when the job cuts the session, or when the rows read from the point disagree
/// with it (not exactly the rows expected, or not hashing to the spool's `after`); the log line says
/// which, and the point then kept is the reread's. Returns the rows read below the tail and the tail.
async fn verify(
    app: &Arc<App>,
    store: &store::Store,
    session: &str,
    spool: &intake::Spool,
    end: usize,
    lines: &mut Vec<String>,
) -> Result<(Vec<Msg>, usize), String> {
    let as_msg = |r: &store::RawRow| Msg {
        seq: r.seq,
        role: r.role.clone(),
        kind: r.kind.clone(),
        text: r.text.clone(),
        ts: r.ts.clone(),
    };
    let point = app.intake.verified_point(session);
    let why = match intake::verify_from(point.as_ref(), spool) {
        intake::VerifyFrom::Point(p) => {
            let rows = store.raw_chain_rows_from(session, p.count, end).await.map_err(|e| e.to_string())?;
            let new: Vec<Msg> = rows.iter().map(as_msg).collect();
            let exact = new.len() == end - p.count
                && new.iter().enumerate().all(|(i, m)| m.seq as usize == p.count + i);
            let got = intake::fold(&p.hash, &new).last().cloned().unwrap_or_else(|| p.hash.clone());
            if exact && (spool.after.is_empty() || got == spool.after) {
                app.intake.set_verified_point(session, Cursor { count: end, hash: got });
                let line = format!(
                    "verify :: {session}: read {} new rows from the kept point {} to {end}",
                    new.len(),
                    p.count
                );
                println!("{line}");
                lines.push(line);
                return Ok((new, end));
            }
            format!(
                "the kept point {} disagrees with the store: {} rows read from it where {} were expected, \
                 hashing to {got} where the spool's after is {}",
                p.count,
                new.len(),
                end - p.count,
                spool.after
            )
        }
        intake::VerifyFrom::Full(why) => why,
    };

    let held = store.raw_chain_rows(session).await.map_err(|e| e.to_string())?;
    let mine: Vec<Msg> = held.iter().filter(|r| (r.seq as usize) < end).map(as_msg).collect();
    let chain = intake::chain_of(&mine);
    let count = chain.len() - 1;
    let got = chain.last().cloned().unwrap_or_default();
    if count != end || (!spool.after.is_empty() && got != spool.after) {
        app.intake.forget_verified_point(session);
        return Err(format!(
            "verify failed: the store holds {count} of this job's {end} messages, hashing to {got}, \
             and the spool's own after is {}",
            spool.after
        ));
    }
    app.intake.set_verified_point(session, Cursor { count: end, hash: got });
    let line = format!("verify :: {session}: full reread of {} rows ({why}); the kept point is now {end}", held.len());
    println!("{line}");
    lines.push(line);
    Ok((mine, end))
}

/// Move one session's `session_stats` row by what an intake job just wrote and verified.
///
/// `held` is the job's own verified rows (below its tail) and `verified` their count. The row is the
/// paragraph's arithmetic — a post adds, a truncating post sets `from` plus written — and when that
/// disagrees with the count the verify just proved (the table drifted from `raw`: rows deleted by
/// hand, a post that landed while an older binary served), the verified count is written and the
/// line says so.
async fn record_session_stat(
    app: &Arc<App>,
    store: &store::Store,
    spool: &intake::Spool,
    held: &[Msg],
    verified: usize,
    tree_fps: Option<&HashMap<String, tree::SpoolFps>>,
) -> Result<(String, Option<store::RawSessionStat>), String> {
    let session = spool.session.as_str();
    let table = store.session_stats_table().to_string();
    let mut gate = app.sessions.stats_gate().lock().await;
    if let Some(skipped) = gate.as_mut() {
        skipped.insert(session.to_string());
        let line = format!("{table} :: being built from raw; {session} is recounted when the build lands");
        println!("{line}");
        return Ok((line, None));
    }
    if !store.session_stats_exists().await.map_err(|e| e.to_string())? {
        let line = format!("{table} :: not built yet; {session} is counted when the service builds it from raw");
        println!("{line}");
        return Ok((line, None));
    }
    let prev = store.session_stat(session).await.map_err(|e| e.to_string())?;
    let Some(mut st) = intake::next_session_stat(prev.as_ref(), spool, held) else {
        return Ok((format!("{table} :: nothing to move for {session}"), None));
    };
    let mut drift = String::new();
    if st.messages != verified && !spool.only_a_name() {
        drift = format!("; the row would say {} but the store verified {verified}, which is kept", st.messages);
        st.messages = verified;
    }
    // Record origin and branch point (and any earlier-posted fork that now names it) in the same write.
    let mut rows = vec![st];
    let mut tree_lines = String::new();
    if let Some(fps) = tree_fps {
        let found = match tree::items_for(store, &[(spool, prev.as_ref())], fps).await {
            Ok(items) => tree::record(store, &items, &mut rows).await,
            Err(e) => Err(e),
        };
        match found {
            Ok((extra, tl)) => {
                rows.extend(extra);
                if !tl.is_empty() {
                    tree_lines = format!("; {}", tl.join("; "));
                }
            }
            Err(e) => tree_lines = format!("; tree :: no origin recorded ({e})"),
        }
    }
    let (n, version) = store.upsert_session_stats(&rows).await.map_err(|e| e.to_string())?;
    drop(gate);
    for other in &rows[1..] {
        app.sessions.apply_stat(other);
    }
    let st = rows.swap_remove(0);
    let line = format!(
        "store write :: {table} {n} row -> version {version} ({session}: messages {}, last_ts {}{drift}){tree_lines}",
        st.messages, st.last_ts
    );
    println!("{line}");
    Ok((line, Some(st)))
}

/// The glibc arenas the process may use. Left alone, glibc gives up to eight per core
/// and keeps each at its high-water mark: concurrent searches spread across arenas can retain
/// gigabytes of freed memory that is never returned to the OS.
pub const MALLOC_ARENAS: i32 = 2;
/// Allocations at or above this many bytes are mapped and unmapped on their own, so an Arrow
/// buffer a scan frees goes back to the system. Setting it also stops glibc raising the threshold
/// on its own, which is what moved those buffers into the arenas.
pub const MALLOC_MMAP_THRESHOLD: i32 = 64 * 1024;
/// The store library's read-ahead per scan, in bytes. Its default is 2 GiB; a search is a scan
/// of a 2,048-wide vector column, so the default let one search hold far more than the bound.
pub const LANCE_IO_BUFFER: u64 = 64 * 1024 * 1024;
/// The store library's compute threads, which also set how many batches a scan decodes at once.
/// Capping it below the core count keeps peak scan memory bounded while keeping latency low.
pub const LANCE_CPU_THREADS: usize = 4;

/// Bound the process's memory before any thread or scan exists. Called first thing
/// in `main`; a test that builds an `App` in process does without it.
pub fn bound_memory() {
    // SAFETY: mallopt is called before any other thread exists; both parameters are documented.
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, MALLOC_ARENAS);
        libc::mallopt(libc::M_MMAP_THRESHOLD, MALLOC_MMAP_THRESHOLD);
    }
    // Both are read once by the store library, lazily, at its first scan; set before any thread
    // exists, and only when the environment has not already chosen.
    if std::env::var_os("LANCE_DEFAULT_IO_BUFFER_SIZE").is_none() {
        std::env::set_var("LANCE_DEFAULT_IO_BUFFER_SIZE", LANCE_IO_BUFFER.to_string());
    }
    if std::env::var_os("LANCE_CPU_THREADS").is_none() {
        std::env::set_var("LANCE_CPU_THREADS", LANCE_CPU_THREADS.to_string());
    }
}

/// Give the heap's free pages back to the system: what a search or an express freed. Runs on a
/// blocking thread, since it walks every arena.
pub async fn trim_heap() {
    let _ = tokio::task::spawn_blocking(|| unsafe { libc::malloc_trim(0) }).await;
}

/// This process's resident memory in MiB, from `/proc/self/status` (`/health`'s `rss_mb`).
pub fn rss_mb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmRSS:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024)
}

/// One read request: every step of it shares one open of each table and one read of the flush record,
/// instead of each step opening its tables from storage again. What the read returns is not changed or kept.
async fn one_read(req: Request, next: Next) -> Response {
    store::read_request(next.run(req)).await
}

/// One line per request: method, path, status, milliseconds.
async fn log_requests(req: Request, next: Next) -> Response {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let query = req.uri().query().map(|q| format!("?{q}")).unwrap_or_default();
    let t0 = Instant::now();
    let res = next.run(req).await;
    println!(
        "{} {} {}{} {} {} ms",
        queue::now(),
        method,
        path,
        query,
        res.status().as_u16(),
        t0.elapsed().as_millis()
    );
    res
}

/// The router over one `App`.
pub fn router(app: Arc<App>) -> Router {
    let web_dir = app.cfg.web_dir.clone();
    let index = web_dir.join("index.html");
    let host_guard = Arc::new(guard::HostGuard::from_env(app.cfg.port));
    Router::new()
        .route("/health", get(api::health))
        .route("/intake/session", post(api::post_delta))
        // The one route with no body limit: a screenshot or a PDF page is not a JSON delta, and a
        // host may hand the model an image of 20 MB. `DefaultBodyLimit::disable()` is layered on
        // this route alone, so axum's 2 MB default still guards every other one.
        .route(
            "/intake/asset",
            post(api::post_asset).layer(axum::extract::DefaultBodyLimit::disable()),
        )
        .route("/asset/:sha256", get(api::get_asset))
        .route("/sessions", get(api::sessions))
        // Batch cursor lookup at session start; a list of ids can exceed axum's 2 MB default limit.
        .route(
            "/sessions/cursors",
            post(api::cursors).layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route("/sessions/:session", get(api::session).layer(axum::middleware::from_fn(one_read)))
        .route("/sessions/:session/cursor", get(api::cursor))
        .route("/sessions/:session/label", post(api::label))
        .route("/sessions/:session/messages", get(api::messages))
        .route("/sessions/:session/tiles", get(api::tiles).layer(axum::middleware::from_fn(one_read)))
        .route("/sessions/:session/beat", get(api::beat).layer(axum::middleware::from_fn(one_read)))
        .route("/queue", get(api::get_queue))
        .route("/queue/enqueue", post(api::enqueue))
        .route("/events", get(api::events))
        .route("/store/health", get(api::store_health))
        .route("/queue/reload", post(api::reload))
        .route("/queue/:stage/pause", post(api::pause_stage))
        .route("/queue/:stage/resume", post(api::resume_stage))
        .route("/queue/:stage/retry", post(api::retry_stage))
        .route("/jobs", get(api::get_jobs))
        .route("/jobs/:id", get(api::get_job))
        .route("/jobs/:id/log", get(api::get_job_log))
        .route("/jobs/:id/retry", post(api::retry_job))
        .route("/jobs/:id/cancel", post(api::cancel_job))
        .route("/sessions/narratable", post(api::fill_narratable))
        .route("/tree/fill", post(api::tree_fill))
        .route("/loose-ends", get(api::loose_ends_page))
        .route("/loose-ends/data", get(api::loose_ends_data))
        .route("/work", get(api::work))
        .route("/jobs/:id/progress", post(api::job_progress))
        .route("/jobs/:id/done", post(api::job_done))
        .route("/express", post(api::express).layer(axum::middleware::from_fn(one_read)))
        .route("/run/blocks", post(api::run_blocks).layer(axum::middleware::from_fn(one_read)))
        .route("/maintain", post(api::maintain_now))
        .route("/pass/run", post(api::pass_run))
        .route("/cleanup/run", post(api::cleanup_run))
        .route("/backup/status", get(api::backup_status))
        .route("/backup/run", post(api::backup_run))
        .route("/vectorize", post(api::vectorize_now))
        .route("/hot-buffer/held", get(api::hot_buffer_held))
        .route("/search", post(api::search))
        .route("/block", get(api::get_block))
        .route("/point", get(api::get_point))
        .route("/documents", get(api::documents))
        .route("/document", get(api::get_document))
        .route("/stores", get(api::stores))
        .route("/tables", get(api::tables))
        .route("/buffer/version", get(api::buffer_version))
        .route("/buffer/query", post(api::buffer_query))
        .route("/map/nearest", post(api::map_nearest))
        .route("/table/:name", get(api::table))
        .route("/views", get(api::get_views))
        .route("/views/:name", put(api::put_view).delete(api::delete_view))
        // The store's settings: the list, one key, and its change stream.
        .route("/settings", get(api::get_settings))
        .route("/settings/events", get(api::settings_events))
        .route(
            "/settings/:key",
            get(api::get_setting).put(api::put_setting).delete(api::delete_setting),
        )
        .route("/writers", get(api::writers))
        .route("/writers/:writer/requests", get(api::writer_requests))
        .layer(axum::middleware::from_fn(log_requests))
        // The health dashboard, served from the same origin as the service so `/store/health` and
        // `/events` resolve with no cross-origin arrangement at all. `dashboard/web` is the built
        // output copied into place; when it is not there the path simply 404s and nothing else in
        // the service cares.
        .nest_service(
            "/dashboard",
            ServeDir::new(web_dir.join("..").join("..").join("dashboard").join("web"))
                .not_found_service(ServeFile::new(
                    web_dir.join("..").join("..").join("dashboard").join("web").join("index.html"),
                )),
        )
        .fallback_service(ServeDir::new(&web_dir).not_found_service(ServeFile::new(index)))
        .layer(axum::middleware::from_fn_with_state(host_guard, guard::enforce))
        .with_state(app)
}

/// The starter's shell, kept so a caller with only a web folder can still mount the GUI.
pub fn app(web_dir: &Path) -> Router {
    let index = web_dir.join("index.html");
    Router::new()
        .route("/health", get(|| async { axum::Json(json!({ "ok": true })) }))
        .fallback_service(ServeDir::new(web_dir).not_found_service(ServeFile::new(index)))
}

/// Build an `App` over parts a caller chose: the configuration, a store or none, an embedder.
///
/// The scheduler is **not** started here, so a test can enqueue without a subprocess ever running;
/// [`build`] starts it. This seam is also used by the endpoint smoke tests.
pub async fn build_parts(
    cfg: Config,
    store: Option<store::Store>,
    store_uri: String,
    embedder: Arc<dyn Embedder>,
) -> Result<Arc<App>, String> {
    let queue_store = store.clone();
    build_parts_with(cfg, store, store_uri, embedder, queue_store).await
}

/// Like [`build_parts`], but the queue's own store is given separately.
///
/// Passing `None` for it gives the queue a **private** job list: it runs the same state machine
/// over rows it keeps in memory, reads none of the shared `jobs` table and writes none of it. That
/// is what a test that schedules wants on this machine, where two services and every test run
/// share one `jobs` table and will otherwise take each other's pending work (section 12, note 4).
pub async fn build_parts_with(
    cfg: Config,
    store: Option<store::Store>,
    store_uri: String,
    embedder: Arc<dyn Embedder>,
    queue_store: Option<store::Store>,
) -> Result<Arc<App>, String> {
    cfg.ensure_dirs().map_err(|e| format!("state dir: {e}"))?;
    let settings = Arc::new(open_settings(&cfg)?);
    build_parts_inner(cfg, settings, store, store_uri, embedder, None, queue_store).await
}

/// Like [`build_parts_with`], with the task type's own search embedder: bound from the store's settings, swapped
/// when `models.<task_type>` changes, and a change of its model marks and enqueues a re-embedding.
/// No scheduler, no pass clock.
pub async fn build_parts_with_task_embedder(
    cfg: Config,
    store: Option<store::Store>,
    store_uri: String,
    queue_store: Option<store::Store>,
) -> Result<Arc<App>, String> {
    cfg.ensure_dirs().map_err(|e| format!("state dir: {e}"))?;
    let settings = Arc::new(open_settings(&cfg)?);
    let e = Arc::new(task_embedder(&cfg, &settings)?);
    build_parts_inner(cfg, settings, store, store_uri, e.clone(), Some(e), queue_store).await
}

async fn build_parts_inner(
    cfg: Config,
    settings: Arc<settings::Settings>,
    store: Option<store::Store>,
    store_uri: String,
    embedder: Arc<dyn Embedder>,
    task_embedder: Option<Arc<TaskTypeEmbedder>>,
    queue_store: Option<store::Store>,
) -> Result<Arc<App>, String> {
    let settings_secret = cfg.init_settings_key()?;
    let intake = Arc::new(Intake::open(&cfg));
    let queue = Queue::open(&cfg, queue_store).await?;
    let sessions = Arc::new(SessionIndex::new());
    let assets_s3 = store.as_ref().and_then(|st| {
        let b = cfg.resolved_assets_bucket(st);
        store::AssetS3::from_store_config(st.store_config(), b).ok()
    });
    let backup = Arc::new(backup::BackupState::from_env(cfg.state_dir.clone()));
    let app = Arc::new(App {
        cfg,
        store,
        store_uri,
        intake,
        queue: queue.clone(),
        sessions,
        embedder,
        express_cache: Mutex::new(HashMap::new()),
        started: Instant::now(),
        embedder_health: Mutex::new(None),
        picked: Mutex::new(HashMap::new()),
        map: store::MapCache::new(),
        settings: settings.clone(),
        task_embedder,
        vector_tables_ready: Arc::new(AtomicBool::new(true)),
        vector_init_lock: Arc::new(tokio::sync::Mutex::new(())),
        assets_s3,
        assets_bucket_error: None,
        settings_secret,
        pass: Arc::new(pass::PassState::from_env()),
        storage_health: Arc::new(storage_health::StorageHealthCache::new()),
        backup,
        shutdown: tokio::sync::watch::channel(false).0,
    });
    queue.set_settings(settings);
    queue.set_in_process(Arc::new(IntakeWorker { app: Arc::downgrade(&app) }));
    follow_settings(&app).await;
    Ok(app)
}

/// The store's settings: the release's list beside the service, the roles file's task types, the values
/// kept in the state folder. A store that ran before its settings existed carries its roles file's models over
/// once ([`settings::Settings::carry_over`]), so it narrates and searches exactly as it did.
fn open_settings(cfg: &Config) -> Result<settings::Settings, String> {
    let s = settings::Settings::open(&cfg.settings_list(), &cfg.roles_path(), &cfg.settings_file())
        .map_err(|e| format!("settings :: {e}"))?;
    let carried = s.carry_over(&cfg.roles_path(), ran_before(cfg)).map_err(|e| format!("settings :: {e}"))?;
    if !carried.is_empty() {
        println!(
            "settings :: carried over once from {}: {} (each set to the model and address it names, no key)",
            cfg.roles_path().display(),
            carried.join(", ")
        );
    }
    Ok(s)
}

/// Whether this state folder belongs to a store that ran before: it holds the request log, the queue's
/// flags, a maintenance report, or a job's record.
pub fn ran_before(cfg: &Config) -> bool {
    let d = &cfg.state_dir;
    d.join("requests.jsonl").exists()
        || d.join("queue.json").exists()
        || d.join("maintain.jsonl").exists()
        || std::fs::read_dir(d.join("jobs")).map(|mut r| r.next().is_some()).unwrap_or(false)
}

/// The search embedder, bound from `models.<embedding_type>`, its search cap read from the settings at each
/// question (the environment's `DT_SERVICE_CALL_CAP` winning).
fn task_embedder(cfg: &Config, settings: &Arc<settings::Settings>) -> Result<TaskTypeEmbedder, String> {
    task_embedder_with_width(cfg, settings, None)
}

fn task_embedder_with_width(
    cfg: &Config,
    settings: &Arc<settings::Settings>,
    initial_width: Option<usize>,
) -> Result<TaskTypeEmbedder, String> {
    let key = format!("models.{}", cfg.embedding_type);
    let value = settings.value(&key).unwrap_or(Value::Null);
    let e = TaskTypeEmbedder::from_setting_with_width(&cfg.roles_path(), &cfg.embedding_type, &value, initial_width)
        .map_err(|e| format!("search :: {e}"))?;
    let (s, c) = (settings.clone(), cfg.clone());
    e.set_cap_rule(Arc::new(move || {
        let cap = c.search_call_cap(&s);
        (cap.value, if c.overrides.search_call_cap.is_some() { "DT_SERVICE_CALL_CAP".into() } else { "store.search_call_cap".into() })
    }));
    Ok(e)
}

/// Bind the search embedder to `models.<task_type>` as it is now, and handle a model change:
/// mark the old setup's rows not current and enqueue one re-embedding job for the pass.
pub async fn apply_embedder_setting(app: &App) -> Option<reembed::Applied> {
    apply_embedder_setting_inner(app, false).await
}

/// Like [`apply_embedder_setting`], optionally forcing a single re-embedding job when vector tables
/// were recreated with seeded `not_current` rows (even if the model name stayed unchanged).
pub async fn apply_embedder_setting_inner(app: &App, force_reembed: bool) -> Option<reembed::Applied> {
    let e = app.task_embedder.as_ref()?;
    let key = format!("models.{}", e.label);
    let value = app.settings.value(&key).unwrap_or(Value::Null);
    if let Some(w) = value.get("width").and_then(|v| v.as_u64()).filter(|w| (1..=65536).contains(w)) {
        e.set_width(Some(w as usize));
    }
    let (before, after) = e.set_binding(&value);
    if before != after {
        match &after {
            Some(b) => println!("search :: [{}] now {} at {} (models.{})", e.label, b.model, b.url, e.label),
            None => println!("search :: [{}] not connected (models.{} is not set)", e.label, e.label),
        }
    }
    let setup = after.as_ref().map(|b| e.setup_of(b)).unwrap_or_default();
    let live = app.store.as_ref().filter(|s| s.is_table_bucket() && app.vector_tables_ready()).map(reembed::LiveStore);
    let mut applied = reembed::apply(
        &app.cfg.state_dir,
        &e.label,
        after.as_ref(),
        &setup,
        live.as_ref().map(|l| l as &dyn reembed::ReembedStore),
    )
    .await;
    if force_reembed {
        if let (Ok(a), Some(b)) = (applied.as_mut(), after.as_ref()) {
            if !a.enqueued {
                if let Err(err) = reembed::enqueue(
                    &app.cfg.state_dir,
                    reembed::Job {
                        label: e.label.clone(),
                        setup: setup.clone(),
                        model: b.model.clone(),
                        from_model: before.as_ref().map(|x| x.model.clone()).unwrap_or_default(),
                        since: chrono::Utc::now().to_rfc3339(),
                        done: 0,
                    },
                ) {
                    eprintln!("search :: [{}] enqueue reembed after redimension: {err}", e.label);
                } else {
                    a.enqueued = true;
                }
            }
        }
    }
    match &applied {
        Ok(a) if a.enqueued => println!(
            "search :: [{}] changed model ({} -> {}): {}; one re-embedding job waits for the pass",
            e.label,
            a.changed_from.as_deref().unwrap_or("?"),
            after.as_ref().map(|b| b.model.as_str()).unwrap_or("?"),
            match &a.marked {
                Some(Ok(n)) => format!("{n} rows marked not current"),
                Some(Err(err)) => format!("marking the old rows failed ({err}); the pass marks them"),
                None => "no store open to mark in; the pass marks them".into(),
            }
        ),
        Ok(_) => {}
        Err(err) => eprintln!("search :: [{}] {err}", e.label),
    }
    applied.ok()
}

/// Follow the store's own settings: the search embedder's binding now and at every change of it.
async fn follow_settings(app: &Arc<App>) {
    if app.task_embedder.is_none() {
        return;
    }
    let mut rx = app.settings.watch();
    apply_embedder_setting(app).await;
    let weak = Arc::downgrade(app);
    tokio::spawn(async move {
        loop {
            let msg = match rx.recv().await {
                Ok(m) => m,
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => String::new(),
                Err(_) => break,
            };
            let Some(app) = weak.upgrade() else { break };
            let key = serde_json::from_str::<Value>(&msg).ok().and_then(|v| v["key"].as_str().map(String::from));
            let label = app.task_embedder.as_ref().map(|e| format!("models.{}", e.label));
            // a lagged reader reads the whole again
            if msg.is_empty() || key == label {
                apply_embedder_setting(&app).await;
            }
        }
    });
}

/// Open the configured store and declare missing tables with exponential backoff (`0.5s -> 1s -> 2s -> 4s -> 5s`)
/// up to `cfg.store_open_timeout()`. Returns `Err` (so the process exits non-zero and systemd restarts it)
/// instead of silently running without a store when `S3_*` is configured and unreachable.
pub async fn open_and_prepare_store_with_retry(
    sc: &dofm::StoreConfig,
    caches: store::CacheSizes,
    cfg: &Config,
    settings: &settings::Settings,
    uri: &str,
) -> Result<(dofm::Store, bool, Option<usize>), String> {
    let deadline = Instant::now() + cfg.store_open_timeout();
    let backoffs_ms: [u64; 5] = [500, 1000, 2000, 4000, 5000];
    let mut attempt: usize = 0;

    loop {
        attempt += 1;
        match try_open_and_prepare_store(sc, caches, cfg, settings, uri).await {
            Ok(ok) => return Ok(ok),
            Err(PrepareErr::Permanent(msg)) => return Err(msg),
            Err(PrepareErr::Transient(msg)) => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(format!(
                        "store :: {uri} unreachable after {attempt} attempts ({}s): {msg}",
                        cfg.store_open_timeout().as_secs()
                    ));
                }
                let delay_ms = backoffs_ms[(attempt - 1).min(backoffs_ms.len() - 1)];
                let wait = std::time::Duration::from_millis(delay_ms).min(deadline - now);
                eprintln!(
                    "store :: {uri} not ready on attempt {attempt} ({msg}); retrying in {:.1}s",
                    wait.as_secs_f64()
                );
                tokio::time::sleep(wait).await;
            }
        }
    }
}

enum PrepareErr {
    Permanent(String),
    Transient(String),
}

async fn try_open_and_prepare_store(
    sc: &dofm::StoreConfig,
    caches: store::CacheSizes,
    cfg: &Config,
    settings: &settings::Settings,
    uri: &str,
) -> Result<(dofm::Store, bool, Option<usize>), PrepareErr> {
    let st = dofm::Store::open_with_caches(sc, caches).await.map_err(|e| match e {
        store::Error::Config(m) => PrepareErr::Permanent(format!("store :: {uri}: {m}")),
        store::Error::Store(m) => PrepareErr::Transient(m),
    })?;

    if !st.is_table_bucket() {
        println!("store :: {uri} open");
        println!("store :: a plain store: read by name as before; no flush, no live reads, no search");
        return Ok((st, true, None));
    }

    // 1. Replay any crash-recovery backup left by an interrupted vector re-dimensioning.
    match store::recover_redimension_backup(&st, &cfg.redim_backup_file()).await {
        Ok(0) => {}
        Ok(n) => println!("store :: replayed {n} hot_buffer rows from crash-recovery backup"),
        Err(store::Error::Config(m)) => return Err(PrepareErr::Permanent(format!("store :: recovery: {m}"))),
        Err(store::Error::Store(m)) => return Err(PrepareErr::Transient(format!("recovery: {m}"))),
    }

    // 2. Authoritative width resolution order:
    //    (a) live `node_embedding` Arrow schema on disk (zero mutation on existing stores)
    //    (b) stored `models.<embedding_type>.width` in settings.json
    //    (c) optional `llm-roles.toml` fallback
    let live_widths = store::read_embedding_widths(&st).await.map_err(|e| match e {
        store::Error::Config(m) => PrepareErr::Permanent(format!("store :: {m}")),
        store::Error::Store(m) => PrepareErr::Transient(m),
    })?;

    let types: Vec<store::EmbeddingType> = if !live_widths.is_empty() {
        live_widths
            .into_iter()
            .map(|(label, width)| store::EmbeddingType { label, width })
            .collect()
    } else if let Some(w) = settings
        .value(&format!("models.{}", cfg.embedding_type))
        .and_then(|v| v.get("width").and_then(|x| x.as_i64()))
        .filter(|w| (1..=65536).contains(w))
    {
        vec![store::EmbeddingType { label: cfg.embedding_type.clone(), width: w as i32 }]
    } else if cfg.mem_resilience {
        store::embedding_types_optional(&cfg.roles_path())
            .map_err(|e| PrepareErr::Permanent(format!("store :: {e}")))?
    } else {
        store::embedding_types(&cfg.roles_path())
            .map_err(|e| PrepareErr::Permanent(format!("store :: {e}")))?
    };

    let primary_width = types
        .iter()
        .find(|t| t.label == cfg.embedding_type)
        .or_else(|| types.first())
        .map(|t| t.width as usize);

    // `session_stats` is left to the session index: when it is missing the index builds it once
    // from `raw` (and declares it then); declared empty here, that build would never run.
    let (vector_tables_ready, layouts): (bool, Vec<_>) = if cfg.mem_resilience && types.is_empty() {
        println!("store :: zero-embedder boot: declaring dimensionless home, hot_buffer, and service tables");
        (
            false,
            store::day1_dimensionless_layouts(cfg.s3_assets)
                .into_iter()
                .filter(|(name, _)| *name != store::SESSION_STATS)
                .collect(),
        )
    } else {
        (
            true,
            store::store_layouts_for(&types, cfg.s3_assets)
                .map_err(|e| PrepareErr::Permanent(format!("store :: {e}")))?
                .into_iter()
                .filter(|(name, _)| *name != store::SESSION_STATS)
                .collect(),
        )
    };

    let done = store::declare_missing(&st, &layouts).await.map_err(|e| match e {
        store::Error::Config(m) => PrepareErr::Permanent(format!("store :: declaring its tables: {m}")),
        store::Error::Store(m) => PrepareErr::Transient(format!("declaring tables: {m}")),
    })?;
    println!("store :: {uri} open");
    let made: Vec<String> = done
        .iter()
        .filter_map(|d| match d {
            store::DeclaredTable::Declared(n) => Some(n.clone()),
            store::DeclaredTable::AlreadyThere(_) => None,
        })
        .collect();
    println!(
        "store :: a table bucket: every table by its path; {} declared now{}",
        made.len(),
        if made.is_empty() { String::new() } else { format!(" ({})", made.join(", ")) }
    );

    if cfg.mem_resilience {
        for (name, schema) in &layouts {
            match store::ensure_nullable_columns(&st, name, schema).await {
                Ok(added) if !added.is_empty() => {
                    println!("store :: {name} gained nullable columns {added:?}");
                }
                Ok(_) => {}
                Err(store::Error::Config(m)) => return Err(PrepareErr::Permanent(format!("store :: {name} columns: {m}"))),
                Err(store::Error::Store(m)) => return Err(PrepareErr::Transient(format!("{name} columns: {m}"))),
            }
        }
    }
    // Ensure pre-migration `assets` tables gain nullable `s3_key` when DT_FLAG_S3_ASSETS=1
    // even if DT_FLAG_MEM_RESILIENCE is off.
    if cfg.s3_assets && !cfg.mem_resilience {
        match store::ensure_nullable_columns(&st, "assets", &store::assets_s3_schema()).await {
            Ok(added) if !added.is_empty() => {
                println!("store :: assets gained nullable columns {added:?}");
            }
            Ok(_) => {}
            Err(store::Error::Config(m)) => return Err(PrepareErr::Permanent(format!("store :: assets columns: {m}"))),
            Err(store::Error::Store(m)) => return Err(PrepareErr::Transient(format!("assets columns: {m}"))),
        }
    }

    Ok((st, vector_tables_ready, primary_width))
}

/// Build the whole service: open the store, the queue and the intake state, and start the workers.
pub async fn build() -> Result<Arc<App>, String> {
    let cfg = Config::from_env();
    cfg.ensure_dirs().map_err(|e| format!("state dir: {e}"))?;

    let caches = cfg.cache_sizes();
    println!(
        "store :: caches: index {} MB (DT_INDEX_CACHE_MB), metadata {} MB (DT_METADATA_CACHE_MB), Hot Buffer {} MB (DT_BUFFER_CACHE_MB)",
        caches.index_mb, caches.metadata_mb, cfg.buffer_cache_mb
    );
    println!(
        "memory :: malloc arenas {MALLOC_ARENAS}, mmap threshold {} KB, store io buffer {} MB \
         (LANCE_DEFAULT_IO_BUFFER_SIZE), store cpu threads {} (LANCE_CPU_THREADS), searches one \
         at a time, rss {} MB",
        MALLOC_MMAP_THRESHOLD / 1024,
        std::env::var("LANCE_DEFAULT_IO_BUFFER_SIZE")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|b| b / (1024 * 1024))
            .unwrap_or(0),
        std::env::var("LANCE_CPU_THREADS").unwrap_or_default(),
        rss_mb().unwrap_or(0)
    );
    let settings = Arc::new(open_settings(&cfg)?);
    println!(
        "settings :: the store's list {} (version {}), kept in {}",
        cfg.settings_list().display(),
        settings.list_version(),
        cfg.settings_file().display()
    );

    let (store, store_uri, vector_tables_ready, primary_width) = match dofm::StoreConfig::from_env() {
        Ok(sc) => {
            let uri = if sc.is_table_bucket() { format!("s3://{}/{}", sc.bucket, sc.namespace) } else { sc.uri() };
            let (st, vready, pwidth) =
                open_and_prepare_store_with_retry(&sc, caches, &cfg, &settings, &uri).await?;
            (Some(st), uri, vready, pwidth)
        }
        Err(e) => {
            eprintln!("store :: no configuration ({e}); the service runs without one");
            (None, String::new(), true, None)
        }
    };

    // Older `session_stats` tables gain their `kind` and `parent` columns once, initialized to null.
    if let Some(st) = &store {
        match st.ensure_session_stats_columns().await {
            Ok(added) if !added.is_empty() => println!("store :: session_stats gained {added:?}, all null"),
            Ok(_) => {}
            Err(e) => return Err(format!("store :: session_stats columns: {e}")),
        }
        // Records that do not know their turns and replies are filled once, from raw, in one write.
        if st.session_stats_exists().await.unwrap_or(false) {
            match st.fill_turns().await {
                Ok(0) => {}
                Ok(n) => println!("store write :: session_stats turns and replies filled from raw for {n} sessions (once)"),
                Err(e) => println!("store :: session_stats turns not filled ({e}); the decision counts raw for them"),
            }
        }
    }

    let intake = Arc::new(Intake::open(&cfg));
    let queue = Queue::open(&cfg, store.clone()).await?;
    let sessions = Arc::new(SessionIndex::new());
    // Always construct TaskTypeEmbedder at boot (with width None on a zero-embedder boot until connected)
    // so connecting an embedder via PUT /settings/models.<label> takes effect without restarting.
    let te = Arc::new(task_embedder_with_width(&cfg, &settings, primary_width)?);
    let embedder: Arc<dyn Embedder> = te.clone();
    let task_e = Some(te);
    println!(
        "search :: questions embedded through [{}] ({}); cap per clock hour {}",
        cfg.embedding_type,
        embedder.url(),
        {
            let c = cfg.search_call_cap(&settings);
            format!("{} from {}", c.value.map(|n| n.to_string()).unwrap_or_else(|| "none".into()), c.source)
        }
    );
    {
        let c = cfg.model_call_cap(&settings);
        let p = cfg.poke_max(&settings);
        println!(
            "queue :: model calls per job {} from {}; the night's catch-up takes at most {} from {}",
            c.value.map(|n| n.to_string()).unwrap_or_else(|| "no cap".into()),
            c.source,
            p.value,
            p.source
        );
    }

    let (assets_s3, assets_bucket_error) = match &store {
        Some(st) => {
            let b = cfg.resolved_assets_bucket(st);
            match store::AssetS3::from_store_config(st.store_config(), b.clone()) {
                Ok(s3) => {
                    if cfg.s3_assets {
                        match s3.ensure_accessible_on_startup().await {
                            Ok(store::BucketEnsureOutcome::Existing) => {
                                println!("assets :: S3 bucket '{b}' accessible (DT_FLAG_S3_ASSETS=1)");
                                (Some(s3), None)
                            }
                            Ok(store::BucketEnsureOutcome::Created) => {
                                println!(
                                    "assets :: S3 bucket '{b}' created on startup (was 404 NoSuchBucket) and verified accessible (DT_FLAG_S3_ASSETS=1)"
                                );
                                (Some(s3), None)
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                eprintln!("assets :: FAIL-LOUD startup check: {msg}");
                                (Some(s3), Some(msg))
                            }
                        }
                    } else {
                        (Some(s3), None)
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    if cfg.s3_assets {
                        eprintln!("assets :: FAIL-LOUD client init: {msg}");
                    }
                    (None, if cfg.s3_assets { Some(msg) } else { None })
                }
            }
        }
        None => (None, None),
    };

    let settings_secret = cfg.init_settings_key()?;
    let backup = Arc::new(backup::BackupState::from_env(cfg.state_dir.clone()));
    let app = Arc::new(App {
        cfg,
        store,
        store_uri,
        intake,
        queue: queue.clone(),
        sessions: sessions.clone(),
        embedder,
        express_cache: Mutex::new(HashMap::new()),
        started: Instant::now(),
        embedder_health: Mutex::new(None),
        picked: Mutex::new(HashMap::new()),
        map: store::MapCache::new(),
        settings: settings.clone(),
        task_embedder: task_e,
        vector_tables_ready: Arc::new(AtomicBool::new(vector_tables_ready)),
        vector_init_lock: Arc::new(tokio::sync::Mutex::new(())),
        assets_s3,
        assets_bucket_error,
        settings_secret,
        pass: Arc::new(pass::PassState::from_env()),
        storage_health: Arc::new(storage_health::StorageHealthCache::new()),
        backup,
        shutdown: tokio::sync::watch::channel(false).0,
    });

    queue.set_settings(settings);
    queue.set_in_process(Arc::new(IntakeWorker { app: Arc::downgrade(&app) }));
    follow_settings(&app).await;
    queue.spawn_scheduler();

    // Non-blocking startup storage health & backup destination probes (never delay boot).
    storage_health::spawn_refresh(app.clone(), true);
    backup::spawn_destination_probe(app.clone());

    // Guard 2a: ensure declared scalar & cosine IVF_SQ indexes on startup (under ONE_AT_A_TIME).
    if app.cfg.mem_resilience && app.vector_tables_ready() {
        let a = app.clone();
        tokio::spawn(async move {
            match crate::maintain::ensure_indexes_and_pin(&a).await {
                Ok(rep) if !rep.created.is_empty() => {
                    println!("store :: ensured startup indexes: {}", rep.created.join(", "));
                }
                Ok(_) => {}
                Err(e) => eprintln!("store :: startup ensure_indexes failed: {e}"),
            }
        });
    }

    // The session list is `session_stats` joined to the run tables, no `raw` row read (built once
    // from `raw` when the table is missing); it runs behind the server so the page is up at once
    // and fills in when it lands.
    if let Some(store) = app.store.clone() {
        let sessions = sessions.clone();
        let mem_resilience = app.cfg.mem_resilience;
        tokio::spawn(async move {
            if let Err(e) = sessions.build_with_resilience(&store, mem_resilience).await {
                eprintln!("sessions :: the scan failed: {e}");
            }
        });
    }

    // Search has no index: it is a brute-force scan of two vector columns, and the FIRST one after
    // a start pays for pulling them over S3 — about 30 s, against about 0.8 s once they are warm.
    // One throwaway nearest per table at start moves that cost off the first real question.
    if app.vector_tables_ready() {
        let warm = app.clone();
        tokio::spawn(async move { warm.warm_search().await });
    }

    // The store's maintenance pass, on `store.pass.every`, and the night at `store.pass.nightly_hour`: one clock.
    // The flush's own clock (DT_MAINTAIN_EVERY) is gone; that variable is read only as the pass's fallback.
    if app.queue.has_tool("read") {
        println!(
            "night :: the sweep of the sessions that moved takes at most {} (DT_SWEEP_MAX), \
             and once a week an arc of {} of every distilled session (DT_WEEKLY_MAX)",
            app.cfg.sweep_max, app.cfg.weekly_max
        );
    }
    {
        let a = app.clone();
        let bootstrapped = bootstrapped_from_file();
        tokio::spawn(async move { pass::clock(a, bootstrapped).await });
    }
    Ok(app)
}

/// Whether this store was set up from `~/.pioneer/config` (its `[datalake]` table), as the bootstrap read it.
pub fn bootstrapped_from_file() -> bool {
    bootstrap::config_path(&bootstrap::process_env)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| t.parse::<toml::Table>().ok())
        .is_some_and(|d| d.get("datalake").is_some_and(|v| v.is_table()))
}

/// Wait for SIGINT (Ctrl-C) or Unix SIGTERM for graceful shutdown (Guard 2c).
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

/// Maximum wait for open connections to drain after shutdown is signaled.
pub const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Serve `app` on `listener` until `signal` resolves, close long-lived SSE streams immediately,
/// wait at most `drain_timeout` for remaining connections to finish, and flush dirty job statuses.
pub async fn serve_until<F>(
    listener: tokio::net::TcpListener,
    app: Arc<App>,
    signal: F,
    drain_timeout: Duration,
) -> Result<(), std::io::Error>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let queue_for_shutdown = app.queue.clone();
    let app_for_signal = app.clone();
    let (drain_tx, drain_rx) = tokio::sync::oneshot::channel::<()>();

    // Each request carries its caller's address: settings writes are taken only from this machine (api.rs).
    let server = std::future::IntoFuture::into_future(
        axum::serve(
            listener,
            router(app).into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .with_graceful_shutdown(async move {
            signal.await;
            app_for_signal.trigger_shutdown();
            let _ = drain_tx.send(());
        }),
    );

    tokio::pin!(server);
    let result = tokio::select! {
        res = &mut server => res,
        _ = drain_rx => {
            match tokio::time::timeout(drain_timeout, &mut server).await {
                Ok(res) => res,
                Err(_) => {
                    eprintln!(
                        "datalake :: graceful shutdown drain timed out after {}s; flushing job statuses and exiting",
                        drain_timeout.as_secs()
                    );
                    Ok(())
                }
            }
        }
    };
    queue_for_shutdown.write_statuses().await;
    result
}

/// The one command's entry: build, bind, serve.
pub async fn serve() -> Result<(), Box<dyn std::error::Error>> {
    let app = build().await?;
    let port = app.cfg.port;
    let web = app.cfg.web_dir.clone();
    // BIND_ADDR: the instance's own, else `datalake.reachable` in ~/.pioneer/config (off: 127.0.0.1, on: every
    // interface), else 127.0.0.1 so standalone runs fail closed to local-only.
    let host = std::env::var("BIND_ADDR").unwrap_or_else(|_| "127.0.0.1".to_string());
    let listener = tokio::net::TcpListener::bind(format!("{host}:{port}")).await?;
    println!("datalake :: serving {} on http://localhost:{port}/", web.display());
    serve_until(listener, app, shutdown_signal(), SHUTDOWN_DRAIN_TIMEOUT).await?;
    Ok(())
}
