//! Stage 2 Unified Primary Vector Sweeper & Held-Pieces Inspection (`DT_FLAG_MEM_RESILIENCE`).
//!
//! Replaces inline embedding in `dofm.py` and the direct-to-home bypass in `reembed.rs`. Every
//! primary vector — whether for newly placed unvectorized Hot Buffer rows (Source A) or stale home
//! vectors from a model change (Source B) — is embedded here in batches of 16 with 4-try backoff
//! and written strictly into `hot_buffer` as a `ready = true` instance so `flush()` remains the
//! sole writer of home tables.
//!
//! Lock discipline: `maintain::ONE_AT_A_TIME` is NEVER held across HTTP embedder calls. It is
//! acquired strictly around the fast pre-commit compare-and-skip check and `write_instances()` call.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};
use store::{
    is_placed_complete, BufferRow, Embedding, Instance, InstanceId, NodeRecord, ObjectKind, Provenance, Status,
    VectorStatus,
};

use crate::reembed;
use crate::search::Embedder;

pub type BoxFut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Texts embedded per HTTP call.
pub const BATCH: usize = 16;

/// Soft character budget per embedder HTTP call. Batches split before exceeding this total
/// character count while always allowing at least one item per batch, keeping multi-item
/// requests comfortably inside local model context windows.
pub const BATCH_MAX_CHARS: usize = 12_000;

/// Maximum consecutive single-item `HTTP 400`/`413`/`422` rejections allowed when zero items
/// have succeeded in the sweep. Prevents a misconfigured embedder (wrong model name or request
/// schema) from causing a bisection call storm across the entire backlog.
pub const MAX_CONSECUTIVE_POISON_WITHOUT_SUCCESS: u64 = 3;

/// Maximum wall time for a single store read/write operation inside a vectorize sweep.
pub const STORE_OP_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum wall time waiting to acquire the single-writer commit lock inside a vectorize sweep.
pub const COMMIT_LOCK_TIMEOUT: Duration = Duration::from_secs(120);

/// Embedded Source-B rows accumulated before a single `hot_buffer` `write_instances()` commit.
/// Batching 512 rows per append (instead of 16) cuts staging version/fragment churn 32x during
/// model-switch bulk re-embedding while keeping `ONE_AT_A_TIME` lock holds strictly brief.
pub const SOURCE_B_COMMIT_BATCH: usize = 512;

/// Maximum Source-B nodes vectorized per sweep before yielding to `maintain_with` (flush).
/// 8,192 nodes/flush = 16 `hot_buffer` commits per flush (~18 flushes for 144k nodes = ~35 min).
pub const SOURCE_B_FLUSH_CHUNK: usize = 8_192;

/// Maximum `vectorize (8,192) -> flush` cycles executed in one bulk re-embed drain call.
pub const MAX_BULK_DRAIN_CYCLES: usize = 64;

/// Exponential backoff delays between retry attempts (4 total tries: 0ms, 500ms, 2000ms, 5000ms).
pub const DEFAULT_BACKOFF_MS: [u64; 3] = [500, 2000, 5000];

/// Prevents overlapping Stage 2 vectorization sweeps across passes and `POST /vectorize`.
pub static VECTORIZE_RUNNING: AtomicBool = AtomicBool::new(false);

struct RunningGuard;
impl Drop for RunningGuard {
    fn drop(&mut self) {
        VECTORIZE_RUNNING.store(false, Ordering::SeqCst);
    }
}

/// Summary report of one Stage 2 vectorization sweep.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SweepReport {
    pub label: String,
    pub source_a_embedded: u64,
    pub source_b_embedded: u64,
    pub calls: u64,
    pub skipped_malformed: u64,
    pub skipped_raced: u64,
    pub skipped_poison: u64,
    pub reembed_marked: u64,
    pub reembed_finished: bool,
    pub busy: bool,
    pub skipped_reason: Option<String>,
    pub error: Option<String>,
}

/// Store abstraction for Stage 2 vectorization (real Lance store in service; in-memory fake in unit tests).
pub trait VectorizeStore: Send + Sync {
    fn all_buffer_rows(&self) -> BoxFut<'_, Result<Vec<BufferRow>, String>>;
    fn buffer_rows_for(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<BufferRow>, String>>;
    fn live_vectors(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<store::VectorRecord>, String>>;
    fn live_nodes(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<store::LiveNode>, String>>;
    fn mark_not_current(&self, label: &str, keep_setup: &str) -> BoxFut<'_, Result<u64, String>>;
    fn not_current_vectors(&self, label: &str, limit: usize) -> BoxFut<'_, Result<Vec<store::StaleVector>, String>>;
    fn write_instances(&self, instances: &[Instance]) -> BoxFut<'_, Result<Vec<InstanceId>, String>>;
}

/// Real `store::Store` adapter for Stage 2 vectorization.
pub struct LiveVectorizeStore<'a>(pub &'a store::Store);

impl VectorizeStore for LiveVectorizeStore<'_> {
    fn all_buffer_rows(&self) -> BoxFut<'_, Result<Vec<BufferRow>, String>> {
        Box::pin(async move { store::hot_buffer_rows(self.0, true).await.map_err(|e| e.to_string()) })
    }

    fn buffer_rows_for(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<BufferRow>, String>> {
        let ids = node_ids.to_vec();
        Box::pin(async move { store::hot_buffer_rows_for(self.0, &ids).await.map_err(|e| e.to_string()) })
    }

    fn live_vectors(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<store::VectorRecord>, String>> {
        let ids = node_ids.to_vec();
        Box::pin(async move { store::live_vectors(self.0, &ids).await.map_err(|e| e.to_string()) })
    }

    fn live_nodes(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<store::LiveNode>, String>> {
        let ids = node_ids.to_vec();
        Box::pin(async move { store::live_nodes(self.0, &ids).await.map_err(|e| e.to_string()) })
    }

    fn mark_not_current(&self, label: &str, keep_setup: &str) -> BoxFut<'_, Result<u64, String>> {
        let (l, s) = (label.to_string(), keep_setup.to_string());
        Box::pin(async move { store::mark_not_current(self.0, &l, &s).await.map_err(|e| e.to_string()) })
    }

    fn not_current_vectors(&self, label: &str, limit: usize) -> BoxFut<'_, Result<Vec<store::StaleVector>, String>> {
        let l = label.to_string();
        Box::pin(async move { store::not_current_vectors(self.0, &l, limit).await.map_err(|e| e.to_string()) })
    }

    fn write_instances(&self, instances: &[Instance]) -> BoxFut<'_, Result<Vec<InstanceId>, String>> {
        let insts = instances.to_vec();
        Box::pin(async move {
            store::write_instances(self.0, &insts)
                .await
                .map(|w| w.instances)
                .map_err(|e| e.to_string())
        })
    }
}

/// Cosine similarity between two equal-length vectors; `0.0` if empty, mismatched, or zero-norm.
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Deterministic client-side request rejection (`HTTP 400`/`413`/`422`) that retrying the exact
/// same batch unchanged will not fix — used to trigger immediate binary split and poison isolation.
fn is_client_bad_request_error(err: &str) -> bool {
    err.contains("HTTP 400") || err.contains("HTTP 413") || err.contains("HTTP 422")
}

/// Partition `items` in order into slices bounded by both `max_items` and `max_chars`.
/// Always includes at least one item per slice even when a single item exceeds `max_chars`.
pub fn plan_char_budget_batches<'a, T, F>(
    items: &'a [T],
    max_items: usize,
    max_chars: usize,
    text_len: F,
) -> Vec<&'a [T]>
where
    F: Fn(&T) -> usize,
{
    let max_items = max_items.max(1);
    let mut batches = Vec::new();
    let mut start = 0usize;
    let mut count = 0usize;
    let mut chars = 0usize;
    for (idx, item) in items.iter().enumerate() {
        let len = text_len(item);
        if count > 0 && (count >= max_items || chars.saturating_add(len) > max_chars) {
            batches.push(&items[start..idx]);
            start = idx;
            count = 0;
            chars = 0;
        }
        count += 1;
        chars = chars.saturating_add(len);
    }
    if start < items.len() {
        batches.push(&items[start..]);
    }
    batches
}

/// Call `embed_job` with up to 4 tries and exponential backoff on transient failures.
/// Deterministic client request rejections (`HTTP 400`/`413`/`422`) return immediately without
/// burning retries so the caller can split the batch and isolate any poison item.
async fn embed_with_backoff(
    embedder: &dyn Embedder,
    texts: Vec<String>,
    backoff: &[Duration],
) -> Result<(Vec<Vec<f32>>, u64), (String, u64)> {
    let mut calls = 0u64;
    let total_tries = backoff.len() + 1;
    let mut last_err = String::new();
    for attempt in 0..total_tries {
        calls += 1;
        match embedder.embed_job(texts.clone()).await {
            Ok(vs) if vs.len() == texts.len() => return Ok((vs, calls)),
            Ok(vs) => {
                last_err = format!("asked for {} vectors, the embedder answered {}", texts.len(), vs.len());
            }
            Err(e) => {
                if is_client_bad_request_error(&e) {
                    return Err((e, calls));
                }
                last_err = e;
            }
        }
        if attempt < backoff.len() && !backoff[attempt].is_zero() {
            tokio::time::sleep(backoff[attempt]).await;
        }
    }
    Err((last_err, calls))
}

struct ResilientEmbedOutcome {
    succeeded: Vec<(usize, Vec<f32>)>,
    poison: Vec<(usize, String)>,
    fatal_error: Option<String>,
}

/// Embed `items` as a batch; if the embedder rejects a multi-item batch with `HTTP 400`/`413`/`422`,
/// iteratively bisect down to single items so healthy siblings succeed and only a single bad item
/// is isolated. Aborts early with a configuration error if `MAX_CONSECUTIVE_POISON_WITHOUT_SUCCESS`
/// single items are rejected in a row with zero successes in the sweep.
#[allow(clippy::too_many_arguments)]
async fn embed_batch_resilient<T, FText, FId>(
    embedder: &dyn Embedder,
    items: &[T],
    text_of: FText,
    id_of: FId,
    backoff: &[Duration],
    cap: Option<u64>,
    calls_used: &mut u64,
    had_any_success: &mut bool,
    consecutive_poison: &mut u64,
) -> ResilientEmbedOutcome
where
    FText: Fn(&T) -> &str,
    FId: Fn(&T) -> &str,
{
    let mut out = ResilientEmbedOutcome {
        succeeded: Vec::with_capacity(items.len()),
        poison: Vec::new(),
        fatal_error: None,
    };
    if items.is_empty() {
        return out;
    }
    let mut stack: Vec<(usize, usize)> = vec![(0, items.len())];
    while let Some((lo, hi)) = stack.pop() {
        if cap.is_some_and(|c| *calls_used >= c) {
            break;
        }
        let slice = &items[lo..hi];
        let texts: Vec<String> = slice.iter().map(|it| text_of(it).to_string()).collect();
        match embed_with_backoff(embedder, texts, backoff).await {
            Ok((vs, used)) => {
                *calls_used += used;
                *had_any_success = true;
                *consecutive_poison = 0;
                for (offset, v) in vs.into_iter().enumerate() {
                    out.succeeded.push((lo + offset, v));
                }
            }
            Err((e, used)) => {
                *calls_used += used;
                if is_client_bad_request_error(&e) {
                    if slice.len() > 1 {
                        let mid = lo + slice.len() / 2;
                        // Push right first so left half runs first, preserving deterministic order.
                        stack.push((mid, hi));
                        stack.push((lo, mid));
                    } else {
                        eprintln!(
                            "vectorize :: isolating poison item {} after client error: {e}",
                            id_of(&items[lo])
                        );
                        out.poison.push((lo, e.clone()));
                        *consecutive_poison += 1;
                        if !*had_any_success && *consecutive_poison >= MAX_CONSECUTIVE_POISON_WITHOUT_SUCCESS {
                            // Distinguish a broken model configuration from three consecutive bad/oversized
                            // items at the head of the queue using one tiny fixed probe call.
                            *calls_used += 1;
                            match embedder.embed_job(vec!["ping".to_string()]).await {
                                Ok(vs) if vs.len() == 1 => {
                                    *had_any_success = true;
                                    *consecutive_poison = 0;
                                }
                                _ => {
                                    out.fatal_error = Some(format!(
                                        "embedder rejected {} consecutive single items with zero successes (check model configuration): {e}",
                                        *consecutive_poison
                                    ));
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    out.fatal_error = Some(e);
                    break;
                }
            }
        }
    }
    out
}

async fn store_op_timeout<T, F>(op: &str, timeout: Duration, fut: F) -> Result<T, String>
where
    F: std::future::Future<Output = Result<T, String>>,
{
    match tokio::time::timeout(timeout, fut).await {
        Ok(res) => res,
        Err(_) => Err(format!("{op} timed out after {}s", timeout.as_secs())),
    }
}

struct SourceAItem {
    node_id: String,
    source_row_id: InstanceId,
    instance: Instance,
}

struct SourceBItem {
    node_id: String,
    snapshot_max_id: Option<InstanceId>,
    node: NodeRecord,
    object_kind: Option<ObjectKind>,
    block: Option<store::Block>,
}

/// Run one Stage 2 sweep on the live service App (using `maintain::ONE_AT_A_TIME` strictly for commit).
pub async fn run_live(app: &crate::App) -> SweepReport {
    let label = app.cfg.embedding_type.clone();
    let Some(st) = &app.store else {
        return SweepReport { label, skipped_reason: Some("no store is open".into()), ..Default::default() };
    };
    if !st.is_table_bucket() {
        return SweepReport {
            label,
            skipped_reason: Some("not a table-bucket store".into()),
            ..Default::default()
        };
    }
    let (setup, embedder): (Option<String>, &dyn Embedder) = match &app.task_embedder {
        Some(te) => match te.binding() {
            Some(b) => (Some(te.setup_of(&b)), te.as_ref()),
            None => {
                return SweepReport {
                    label,
                    skipped_reason: Some("embedder not connected".into()),
                    ..Default::default()
                };
            }
        },
        None => (Some("stub".into()), app.embedder.as_ref()),
    };
    let Some(setup) = setup else {
        return SweepReport {
            label,
            skipped_reason: Some("embedder not connected".into()),
            ..Default::default()
        };
    };
    if VECTORIZE_RUNNING.swap(true, Ordering::SeqCst) {
        return SweepReport {
            label,
            busy: true,
            skipped_reason: Some("vectorize sweep already running".into()),
            ..Default::default()
        };
    }
    let _guard = RunningGuard;
    let cap = app.queue.model_call_cap().value;
    let backoff: Vec<Duration> = DEFAULT_BACKOFF_MS.iter().map(|&ms| Duration::from_millis(ms)).collect();
    run_sweep(
        &app.cfg.state_dir,
        &LiveVectorizeStore(st),
        embedder,
        &label,
        &setup,
        cap,
        &crate::maintain::ONE_AT_A_TIME,
        &backoff,
    )
    .await
}

/// Summary of a chunked `vectorize (8,192) -> flush` bulk re-embed drain.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct BulkDrainReport {
    pub cycles: u64,
    pub total_embedded: u64,
    pub total_calls: u64,
    pub finished: bool,
    pub indexes_created: Vec<String>,
    pub error: Option<String>,
}

/// Chunked bulk re-embed drain (`vectorize (8,192) -> flush` loop + final `ensure_indexes_and_pin`).
/// Runs only while a `state/reembed.json` job for the primary embedding label is pending; stops
/// cleanly when complete, on any error, or if an explicit low call cap stops further progress.
pub async fn drain_reembed_live(app: &std::sync::Arc<crate::App>) -> BulkDrainReport {
    let mut out = BulkDrainReport::default();
    let label = app.cfg.embedding_type.clone();
    for _ in 0..MAX_BULK_DRAIN_CYCLES {
        let pending = reembed::pending(&app.cfg.state_dir);
        if !pending.iter().any(|j| j.label == label) {
            out.finished = true;
            break;
        }
        let rep = run_live(app).await;
        out.cycles += 1;
        out.total_embedded += rep.source_b_embedded;
        out.total_calls += rep.calls;
        if let Some(e) = rep.error {
            out.error = Some(e);
            break;
        }
        if rep.busy || rep.skipped_reason.is_some() {
            break;
        }
        if rep.source_b_embedded > 0 || rep.source_a_embedded > 0 {
            if let Err(e) = crate::maintain::maintain_with(app).await {
                out.error = Some(format!("bulk drain flush: {e}"));
                break;
            }
        }
        if rep.reembed_finished {
            out.finished = true;
            match crate::maintain::ensure_indexes_and_pin(app).await {
                Ok(idx) => out.indexes_created = idx.created,
                Err(e) => eprintln!("vectorize :: bulk drain ensure_indexes_and_pin failed: {e}"),
            }
            break;
        }
        if rep.source_b_embedded == 0 {
            break;
        }
    }
    out
}

/// Core Stage 2 sweeper: processes Source A (unvectorized `hot_buffer` rows) and Source B (pending
/// `reembed.json` job for `primary_label`), committing exclusively via `hot_buffer` `ready = true`
/// instances with compare-and-skip race protection under `commit_lock`.
#[allow(clippy::too_many_arguments)]
pub async fn run_sweep(
    state_dir: &Path,
    store: &dyn VectorizeStore,
    embedder: &dyn Embedder,
    primary_label: &str,
    setup: &str,
    cap: Option<u64>,
    commit_lock: &tokio::sync::Mutex<()>,
    backoff: &[Duration],
) -> SweepReport {
    run_sweep_with_timeouts(
        state_dir,
        store,
        embedder,
        primary_label,
        setup,
        cap,
        commit_lock,
        backoff,
        STORE_OP_TIMEOUT,
        COMMIT_LOCK_TIMEOUT,
    )
    .await
}

/// Core Stage 2 sweeper with explicit per-operation store and commit-lock timeouts.
#[allow(clippy::too_many_arguments)]
pub async fn run_sweep_with_timeouts(
    state_dir: &Path,
    store: &dyn VectorizeStore,
    embedder: &dyn Embedder,
    primary_label: &str,
    setup: &str,
    cap: Option<u64>,
    commit_lock: &tokio::sync::Mutex<()>,
    backoff: &[Duration],
    store_timeout: Duration,
    lock_timeout: Duration,
) -> SweepReport {
    let mut report = SweepReport { label: primary_label.to_string(), ..Default::default() };

    let all_rows = match store_op_timeout("reading hot_buffer", store_timeout, store.all_buffer_rows()).await {
        Ok(r) => r,
        Err(e) => {
            report.error = Some(format!("reading hot_buffer: {e}"));
            return report;
        }
    };

    // Group buffer rows by node_id to select Source A candidates and build Source B exclusion sets.
    let mut by_node: HashMap<String, Vec<&BufferRow>> = HashMap::new();
    let mut max_id_by_node: HashMap<String, InstanceId> = HashMap::new();
    for r in &all_rows {
        by_node.entry(r.node_id.clone()).or_default().push(r);
        max_id_by_node
            .entry(r.node_id.clone())
            .and_modify(|cur| {
                if r.id > *cur {
                    *cur = r.id.clone();
                }
            })
            .or_insert_with(|| r.id.clone());
    }

    let mut source_a: Vec<SourceAItem> = Vec::new();
    let mut already_vectorized_in_buffer: HashSet<String> = HashSet::new();

    for (node_id, rows) in &by_node {
        let max_ready = rows.iter().filter(|r| r.ready).max_by(|a, b| a.id.cmp(&b.id)).copied();
        let newest_unready = rows
            .iter()
            .filter(|r| !r.ready && !r.deleted)
            .max_by(|a, b| a.id.cmp(&b.id))
            .copied();

        let unready_is_newer = match (newest_unready, max_ready) {
            (Some(u), Some(m)) => u.id > m.id,
            (Some(_), None) => true,
            (None, _) => false,
        };

        if unready_is_newer {
            let u = newest_unready.expect("checked Some");
            match &u.body {
                Some(inst) if is_placed_complete(inst) => {
                    source_a.push(SourceAItem {
                        node_id: node_id.clone(),
                        source_row_id: u.id.clone(),
                        instance: inst.clone(),
                    });
                    already_vectorized_in_buffer.insert(node_id.clone());
                }
                _ => {
                    report.skipped_malformed += 1;
                    eprintln!(
                        "vectorize :: skipping malformed unready hot_buffer row {} for node {}",
                        u.id, node_id
                    );
                }
            }
        } else if let Some(m) = max_ready {
            if m.deleted {
                already_vectorized_in_buffer.insert(node_id.clone());
            } else if let Some(inst) = &m.body {
                if let Some(emb) = inst.vectors.get(primary_label) {
                    if emb.status == VectorStatus::Current && emb.setup.as_deref() == Some(setup) {
                        already_vectorized_in_buffer.insert(node_id.clone());
                    }
                }
            }
        }
    }

    // Deterministic order by source_row_id (oldest first).
    source_a.sort_by(|a, b| a.source_row_id.cmp(&b.source_row_id));

    // ---- Source A: embed unvectorized Hot Buffer rows within BATCH & BATCH_MAX_CHARS ----
    let mut had_any_success = false;
    let mut consecutive_poison = 0u64;
    let mut last_poison_err: Option<String> = None;
    for chunk in plan_char_budget_batches(&source_a, BATCH, BATCH_MAX_CHARS, |it| it.instance.node.text.len()) {
        if cap.is_some_and(|c| report.calls >= c) {
            break;
        }
        let outcome = embed_batch_resilient(
            embedder,
            chunk,
            |it| it.instance.node.text.as_str(),
            |it| it.node_id.as_str(),
            backoff,
            cap,
            &mut report.calls,
            &mut had_any_success,
            &mut consecutive_poison,
        )
        .await;
        if !outcome.poison.is_empty() {
            report.skipped_poison += outcome.poison.len() as u64;
            if let Some((_, err)) = outcome.poison.last() {
                last_poison_err = Some(err.clone());
            }
        }
        if !outcome.succeeded.is_empty() {
            let mut batch_vecs: HashMap<String, Vec<f32>> = HashMap::with_capacity(outcome.succeeded.len());
            for (idx, v) in &outcome.succeeded {
                batch_vecs.insert(chunk[*idx].node_id.clone(), v.clone());
            }

            // Gather partner endpoints for `next` / `parent_of` edge central scoring.
            let mut partner_ids: Vec<String> = Vec::new();
            for (idx, _) in &outcome.succeeded {
                for e in &chunk[*idx].instance.edges {
                    if e.relation == "next" || e.relation == "parent_of" {
                        if !batch_vecs.contains_key(&e.src) {
                            partner_ids.push(e.src.clone());
                        }
                        if !batch_vecs.contains_key(&e.dst) {
                            partner_ids.push(e.dst.clone());
                        }
                    }
                }
            }
            partner_ids.sort();
            partner_ids.dedup();
            let mut partner_vecs: HashMap<String, Vec<f32>> = HashMap::new();
            if !partner_ids.is_empty() {
                match store_op_timeout("live_vectors", store_timeout, store.live_vectors(&partner_ids)).await {
                    Ok(recs) => {
                        for r in recs {
                            if let Some(emb) = r.vectors.get(primary_label) {
                                if emb.status == VectorStatus::Current {
                                    partner_vecs.insert(r.node_id, emb.vector.clone());
                                }
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("vectorize :: partner live_vectors lookup failed ({e}); continuing with central=0.0");
                    }
                }
            }

            // Build ready=true instances with primary vector and central cosine scores.
            let mut prepared: Vec<(&SourceAItem, Instance)> = Vec::with_capacity(outcome.succeeded.len());
            for (idx, v) in outcome.succeeded {
                let it = &chunk[idx];
                let mut inst = it.instance.clone();
                inst.vectors.insert(
                    primary_label.to_string(),
                    Embedding {
                        vector: v,
                        setup: Some(setup.to_string()),
                        status: VectorStatus::Current,
                    },
                );
                for edge in &mut inst.edges {
                    if edge.relation == "next" || edge.relation == "parent_of" {
                        let vs = batch_vecs.get(&edge.src).or_else(|| partner_vecs.get(&edge.src));
                        let vd = batch_vecs.get(&edge.dst).or_else(|| partner_vecs.get(&edge.dst));
                        edge.central = match (vs, vd) {
                            (Some(a), Some(b)) => cosine(a, b),
                            _ => 0.0,
                        };
                    }
                }
                inst.ready = true;
                inst.reason = None;
                prepared.push((it, inst));
            }

            // Compare-and-skip commit strictly under commit_lock (NEVER held during HTTP embed calls).
            let node_ids: Vec<String> = prepared.iter().map(|(it, _)| it.node_id.clone()).collect();
            let _guard = match tokio::time::timeout(lock_timeout, commit_lock.lock()).await {
                Ok(g) => g,
                Err(_) => {
                    report.error = Some(format!(
                        "waiting for commit_lock timed out after {}s",
                        lock_timeout.as_secs()
                    ));
                    return report;
                }
            };
            let fresh_rows = match store_op_timeout(
                "pre-commit buffer re-read",
                store_timeout,
                store.buffer_rows_for(&node_ids),
            )
            .await
            {
                Ok(r) => r,
                Err(e) => {
                    report.error = Some(format!("pre-commit buffer re-read: {e}"));
                    return report;
                }
            };
            let mut latest_by_node: HashMap<String, InstanceId> = HashMap::new();
            for r in &fresh_rows {
                latest_by_node
                    .entry(r.node_id.clone())
                    .and_modify(|cur| {
                        if r.id > *cur {
                            *cur = r.id.clone();
                        }
                    })
                    .or_insert_with(|| r.id.clone());
            }
            let mut to_write: Vec<Instance> = Vec::with_capacity(prepared.len());
            for (it, inst) in prepared {
                if latest_by_node.get(&it.node_id) == Some(&it.source_row_id) {
                    to_write.push(inst);
                } else {
                    report.skipped_raced += 1;
                }
            }
            if !to_write.is_empty() {
                match store_op_timeout(
                    "writing vectorized Source A rows",
                    store_timeout,
                    store.write_instances(&to_write),
                )
                .await
                {
                    Ok(_) => {
                        report.source_a_embedded += to_write.len() as u64;
                    }
                    Err(e) => {
                        report.error = Some(format!("writing vectorized Source A rows: {e}"));
                        return report;
                    }
                }
            }
        }
        if let Some(fatal) = outcome.fatal_error {
            report.error = Some(fatal);
            return report;
        }
    }
    if report.source_a_embedded == 0 && report.skipped_poison > 0 && report.error.is_none() {
        report.error = Some(format!(
            "all {} Source A item(s) rejected by embedder ({})",
            report.skipped_poison,
            last_poison_err.unwrap_or_else(|| "client error".into())
        ));
    }

    // ---- Source B: pending reembed.json job for primary_label ----
    let pending_jobs = reembed::pending(state_dir);
    let Some(job) = pending_jobs.into_iter().find(|j| j.label == primary_label) else {
        return report;
    };
    if job.setup != setup {
        let _ = reembed::update(state_dir, &job.label, None);
        report.skipped_reason = Some(format!("[{}] setup changed; replaced stale reembed job", job.label));
        return report;
    }

    match store_op_timeout("mark_not_current", store_timeout, store.mark_not_current(primary_label, &job.setup)).await {
        Ok(n) => report.reembed_marked = n,
        Err(e) => {
            report.error = Some(format!("mark_not_current: {e}"));
            return report;
        }
    }

    let mut session_done = 0u64;
    let mut source_b_poison = 0u64;
    let mut last_poison_err_b: Option<String> = None;
    loop {
        if cap.is_some_and(|c| report.calls >= c) {
            break;
        }
        let chunk_remaining = SOURCE_B_FLUSH_CHUNK.saturating_sub(session_done as usize);
        if chunk_remaining == 0 {
            break;
        }
        let cap_room = cap
            .map(|c| ((c.saturating_sub(report.calls)) as usize).saturating_mul(BATCH))
            .unwrap_or(chunk_remaining);
        let room = cap_room.min(chunk_remaining);
        if room == 0 {
            break;
        }
        // Fetch enough stale rows to skip any already waiting in hot_buffer (no 512-node clamp).
        let fetch_limit = room.saturating_add(already_vectorized_in_buffer.len());
        let stale = match store_op_timeout(
            "not_current_vectors",
            store_timeout,
            store.not_current_vectors(primary_label, fetch_limit),
        )
        .await
        {
            Ok(s) => s,
            Err(e) => {
                report.error = Some(format!("not_current_vectors: {e}"));
                break;
            }
        };
        if stale.is_empty() {
            report.reembed_finished = true;
            break;
        }
        let filtered: Vec<store::StaleVector> = stale
            .into_iter()
            .filter(|s| !already_vectorized_in_buffer.contains(&s.node_id))
            .take(room)
            .collect();
        if filtered.is_empty() {
            // Every remaining stale home row already has a current ready=true vector waiting in
            // hot_buffer for the next flush — do NOT re-embed, and keep reembed.json until flush lands them.
            break;
        }
        let wanted_ids: Vec<String> = filtered.iter().map(|s| s.node_id.clone()).collect();
        let live_nodes = match store_op_timeout(
            "live_nodes for Source B",
            store_timeout,
            store.live_nodes(&wanted_ids),
        )
        .await
        {
            Ok(ns) => ns,
            Err(e) => {
                report.error = Some(format!("live_nodes for Source B: {e}"));
                break;
            }
        };
        let mut source_b: Vec<SourceBItem> = Vec::with_capacity(live_nodes.len());
        for ln in live_nodes {
            if ln.status != Status::Passing || ln.node.text.trim().is_empty() {
                continue;
            }
            source_b.push(SourceBItem {
                snapshot_max_id: max_id_by_node.get(&ln.node.id).cloned(),
                node_id: ln.node.id.clone(),
                node: ln.node,
                object_kind: ln.object_kind,
                block: ln.block,
            });
        }
        if source_b.is_empty() {
            break;
        }

        let mut progressed = false;
        let mut pending_commit: Vec<(&SourceBItem, Instance)> = Vec::with_capacity(SOURCE_B_COMMIT_BATCH);

        let chunks: Vec<&[SourceBItem]> =
            plan_char_budget_batches(&source_b, BATCH, BATCH_MAX_CHARS, |it| it.node.text.len());
        let total_chunks = chunks.len();
        for (idx, chunk) in chunks.into_iter().enumerate() {
            if cap.is_some_and(|c| report.calls >= c) {
                break;
            }
            let outcome = embed_batch_resilient(
                embedder,
                chunk,
                |it| it.node.text.as_str(),
                |it| it.node_id.as_str(),
                backoff,
                cap,
                &mut report.calls,
                &mut had_any_success,
                &mut consecutive_poison,
            )
            .await;
            if !outcome.poison.is_empty() {
                let n = outcome.poison.len() as u64;
                report.skipped_poison += n;
                source_b_poison += n;
                if let Some((_, err)) = outcome.poison.last() {
                    last_poison_err_b = Some(err.clone());
                }
                for (pidx, _) in &outcome.poison {
                    already_vectorized_in_buffer.insert(chunk[*pidx].node_id.clone());
                }
            }

            for (sidx, v) in outcome.succeeded {
                let it = &chunk[sidx];
                let mut vectors = BTreeMap::new();
                vectors.insert(
                    primary_label.to_string(),
                    Embedding {
                        vector: v,
                        setup: Some(setup.to_string()),
                        status: VectorStatus::Current,
                    },
                );
                let inst = Instance {
                    node: it.node.clone(),
                    object_kind: it.object_kind,
                    vectors,
                    block: it.block.clone(),
                    // Pure vector re-embed NEVER re-emits edges, preventing resurrection of deleted edges.
                    edges: vec![],
                    status: Status::Passing,
                    reason: None,
                    ready: true,
                    provenance: Provenance {
                        task_type: "embedder".into(),
                        setup: Some(setup.to_string()),
                        writer: "service/vectorize".into(),
                    },
                };
                pending_commit.push((it, inst));
            }
            if let Some(fatal) = outcome.fatal_error {
                report.error = Some(fatal);
                break;
            }

            let is_last = idx + 1 == total_chunks || cap.is_some_and(|c| report.calls >= c);
            if pending_commit.len() >= SOURCE_B_COMMIT_BATCH || (is_last && !pending_commit.is_empty()) {
                let batch_to_commit = std::mem::take(&mut pending_commit);
                let node_ids: Vec<String> = batch_to_commit.iter().map(|(it, _)| it.node_id.clone()).collect();
                let _guard = match tokio::time::timeout(lock_timeout, commit_lock.lock()).await {
                    Ok(g) => g,
                    Err(_) => {
                        report.error = Some(format!(
                            "waiting for commit_lock (Source B) timed out after {}s",
                            lock_timeout.as_secs()
                        ));
                        break;
                    }
                };
                let fresh_rows = match store_op_timeout(
                    "pre-commit buffer re-read (Source B)",
                    store_timeout,
                    store.buffer_rows_for(&node_ids),
                )
                .await
                {
                    Ok(r) => r,
                    Err(e) => {
                        report.error = Some(format!("pre-commit buffer re-read (Source B): {e}"));
                        break;
                    }
                };
                let mut latest_by_node: HashMap<String, InstanceId> = HashMap::new();
                for r in &fresh_rows {
                    latest_by_node
                        .entry(r.node_id.clone())
                        .and_modify(|cur| {
                            if r.id > *cur {
                                *cur = r.id.clone();
                            }
                        })
                        .or_insert_with(|| r.id.clone());
                }
                let mut to_write: Vec<Instance> = Vec::with_capacity(batch_to_commit.len());
                for (it, inst) in batch_to_commit {
                    let raced = match (latest_by_node.get(&it.node_id), &it.snapshot_max_id) {
                        (None, None) => false,
                        (Some(cur), Some(snap)) => cur > snap,
                        (Some(_), None) => true,
                        (None, Some(_)) => false,
                    };
                    if raced {
                        report.skipped_raced += 1;
                    } else {
                        already_vectorized_in_buffer.insert(it.node_id.clone());
                        to_write.push(inst);
                    }
                }
                if !to_write.is_empty() {
                    match store_op_timeout(
                        "writing vectorized Source B rows",
                        store_timeout,
                        store.write_instances(&to_write),
                    )
                    .await
                    {
                        Ok(_) => {
                            let n = to_write.len() as u64;
                            report.source_b_embedded += n;
                            session_done += n;
                            progressed = true;
                        }
                        Err(e) => {
                            report.error = Some(format!("writing vectorized Source B rows: {e}"));
                            break;
                        }
                    }
                }
            }
        }
        // Flush any embedded rows accumulated before an early error or cap stop.
        if !pending_commit.is_empty() {
            let batch_to_commit = std::mem::take(&mut pending_commit);
            let node_ids: Vec<String> = batch_to_commit.iter().map(|(it, _)| it.node_id.clone()).collect();
            if let Ok(_guard) = tokio::time::timeout(lock_timeout, commit_lock.lock()).await {
                if let Ok(fresh_rows) = store_op_timeout(
                    "pre-commit buffer re-read (Source B tail)",
                    store_timeout,
                    store.buffer_rows_for(&node_ids),
                )
                .await
                {
                    let mut latest_by_node: HashMap<String, InstanceId> = HashMap::new();
                    for r in &fresh_rows {
                        latest_by_node
                            .entry(r.node_id.clone())
                            .and_modify(|cur| {
                                if r.id > *cur {
                                    *cur = r.id.clone();
                                }
                            })
                            .or_insert_with(|| r.id.clone());
                    }
                    let mut to_write: Vec<Instance> = Vec::with_capacity(batch_to_commit.len());
                    for (it, inst) in batch_to_commit {
                        let raced = match (latest_by_node.get(&it.node_id), &it.snapshot_max_id) {
                            (None, None) => false,
                            (Some(cur), Some(snap)) => cur > snap,
                            (Some(_), None) => true,
                            (None, Some(_)) => false,
                        };
                        if raced {
                            report.skipped_raced += 1;
                        } else {
                            already_vectorized_in_buffer.insert(it.node_id.clone());
                            to_write.push(inst);
                        }
                    }
                    if !to_write.is_empty() {
                        match store_op_timeout(
                            "writing vectorized Source B rows",
                            store_timeout,
                            store.write_instances(&to_write),
                        )
                        .await
                        {
                            Ok(_) => {
                                let n = to_write.len() as u64;
                                report.source_b_embedded += n;
                                session_done += n;
                                progressed = true;
                            }
                            Err(e) => {
                                if report.error.is_none() {
                                    report.error = Some(format!("writing vectorized Source B rows: {e}"));
                                }
                            }
                        }
                    }
                }
            }
        }
        if report.error.is_some() || !progressed {
            break;
        }
    }
    if report.source_b_embedded == 0 && source_b_poison > 0 && report.error.is_none() {
        report.error = Some(format!(
            "all {} Source B item(s) rejected by embedder ({})",
            source_b_poison,
            last_poison_err_b.unwrap_or_else(|| "client error".into())
        ));
    }

    let _ = if report.reembed_finished {
        reembed::update(state_dir, &job.label, None)
    } else {
        reembed::update(state_dir, &job.label, Some(job.done + session_done))
    };

    report
}

/// Read-only inspection payload for `GET /hot-buffer/held` (zero raw vectors).
pub async fn held_report(store: &store::Store, primary_label: &str, limit: usize) -> Result<Value, store::Error> {
    let rows = store::hot_buffer_rows(store, true).await?;
    let recent_left = store::recent_flush_left_nodes(store, 20).await.unwrap_or_default();

    let mut by_node: HashMap<&str, Vec<&BufferRow>> = HashMap::new();
    for r in &rows {
        by_node.entry(r.node_id.as_str()).or_default().push(r);
    }

    // Count consecutive recent flushes (from newest backwards) that left a given node behind.
    let consecutive_cycles = |node_id: &str| -> usize {
        let mut c = 0usize;
        for (_, left_set) in &recent_left {
            if left_set.contains(node_id) {
                c += 1;
            } else {
                break;
            }
        }
        c
    };

    let mut counts_by_cause: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut items: Vec<Value> = Vec::new();
    let mut high_risk = 0usize;

    for (node_id, group) in &by_node {
        let Some(newest) = group.iter().max_by(|a, b| a.id.cmp(&b.id)).copied() else {
            continue;
        };
        if newest.deleted {
            continue;
        }
        let cycles = consecutive_cycles(node_id);
        let cause = if !newest.ready {
            match &newest.body {
                Some(inst) if !is_placed_complete(inst) => "incomplete_block",
                Some(inst) => {
                    let has_primary = inst
                        .vectors
                        .get(primary_label)
                        .is_some_and(|e| e.status == VectorStatus::Current);
                    if has_primary {
                        "unmarked_ready"
                    } else {
                        "missing_primary_vector"
                    }
                }
                None => "incomplete_block",
            }
        } else if cycles > 0 {
            "waiting_for_edge"
        } else {
            continue;
        };

        *counts_by_cause.entry(cause).or_insert(0) += 1;
        let risk = if cycles >= 3 || cause == "incomplete_block" {
            high_risk += 1;
            "high"
        } else {
            "low"
        };
        let (category, status) = match &newest.body {
            Some(inst) => (inst.node.category.as_str(), format!("{:?}", inst.status).to_lowercase()),
            None => ("", "unknown".into()),
        };
        items.push(json!({
            "node_id": node_id,
            "instance_id": newest.id.0,
            "ready": newest.ready,
            "category": category,
            "status": status,
            "cause": cause,
            "cycles_held": cycles,
            "risk": risk,
        }));
    }

    // Sort highest cycles_held first, then node_id for stable pagination.
    items.sort_by(|a, b| {
        b["cycles_held"]
            .as_u64()
            .cmp(&a["cycles_held"].as_u64())
            .then_with(|| a["node_id"].as_str().cmp(&b["node_id"].as_str()))
    });

    let total_held = items.len();
    let truncated = items.len() > limit;
    items.truncate(limit);

    let overall_risk = if high_risk > 0 { "high" } else { "low" };
    let (summary, suggested_action) = if total_held == 0 {
        (
            "All Hot Buffer pieces are ready or flushed.".to_string(),
            "No action needed.".to_string(),
        )
    } else if counts_by_cause.contains_key("missing_primary_vector") {
        (
            format!(
                "{total_held} Hot Buffer piece(s) are waiting on vectors or flush ({high_risk} high-risk)."
            ),
            "Check that the embedding model service is reachable; the next pass or POST /vectorize will embed and flush them automatically.".to_string(),
        )
    } else if counts_by_cause.contains_key("incomplete_block") {
        (
            format!(
                "{total_held} Hot Buffer piece(s) have incomplete block data ({high_risk} high-risk)."
            ),
            "Inspect the flagged node IDs or re-run narration for the affected session.".to_string(),
        )
    } else {
        (
            format!(
                "{total_held} Hot Buffer piece(s) are waiting for a related edge or flush ({high_risk} high-risk)."
            ),
            "Wait for the next maintenance pass or run POST /maintain once partner nodes are placed.".to_string(),
        )
    };

    Ok(json!({
        "total_held": total_held,
        "high_risk": high_risk,
        "risk": overall_risk,
        "counts_by_cause": counts_by_cause,
        "truncated": truncated,
        "limit": limit,
        "summary": summary,
        "suggested_action": suggested_action,
        "items": items,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use store::{BeatRecord, Block, EdgeRecord, LiveNode, Modality, Source, StaleVector, VectorRecord};

    #[derive(Default)]
    struct FakeStore {
        buffer: Mutex<Vec<BufferRow>>,
        live_vecs: Mutex<Vec<VectorRecord>>,
        live_nodes: Mutex<Vec<LiveNode>>,
        stale: Mutex<Vec<StaleVector>>,
        writes: Mutex<Vec<Instance>>,
        write_calls: Mutex<usize>,
        seq: Mutex<u64>,
    }

    impl FakeStore {
        fn next_id(&self) -> InstanceId {
            let mut s = self.seq.lock().unwrap();
            *s += 1;
            InstanceId(format!("01900000-0000-7000-8000-{:012}", *s))
        }

        fn push_row(&self, node_id: &str, id: &str, ready: bool, deleted: bool, body: Option<Instance>) {
            self.buffer.lock().unwrap().push(BufferRow {
                id: InstanceId(id.into()),
                node_id: node_id.into(),
                ready,
                deleted,
                body,
                provenance: Provenance {
                    task_type: "narrator".into(),
                    setup: Some("fp1".into()),
                    writer: "test".into(),
                },
                written_at: "2026-12-01T00:00:00Z".into(),
            });
        }
    }

    impl VectorizeStore for FakeStore {
        fn all_buffer_rows(&self) -> BoxFut<'_, Result<Vec<BufferRow>, String>> {
            let rows = self.buffer.lock().unwrap().clone();
            Box::pin(async move { Ok(rows) })
        }
        fn buffer_rows_for(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<BufferRow>, String>> {
            let set: HashSet<&str> = node_ids.iter().map(String::as_str).collect();
            let rows: Vec<BufferRow> = self
                .buffer
                .lock()
                .unwrap()
                .iter()
                .filter(|r| set.contains(r.node_id.as_str()))
                .cloned()
                .collect();
            Box::pin(async move { Ok(rows) })
        }
        fn live_vectors(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<VectorRecord>, String>> {
            let set: HashSet<&str> = node_ids.iter().map(String::as_str).collect();
            let rows: Vec<VectorRecord> = self
                .live_vecs
                .lock()
                .unwrap()
                .iter()
                .filter(|r| set.contains(r.node_id.as_str()))
                .cloned()
                .collect();
            Box::pin(async move { Ok(rows) })
        }
        fn live_nodes(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<LiveNode>, String>> {
            let set: HashSet<&str> = node_ids.iter().map(String::as_str).collect();
            let rows: Vec<LiveNode> = self
                .live_nodes
                .lock()
                .unwrap()
                .iter()
                .filter(|r| set.contains(r.node.id.as_str()))
                .cloned()
                .collect();
            Box::pin(async move { Ok(rows) })
        }
        fn mark_not_current(&self, _label: &str, _keep_setup: &str) -> BoxFut<'_, Result<u64, String>> {
            let n = self.stale.lock().unwrap().len() as u64;
            Box::pin(async move { Ok(n) })
        }
        fn not_current_vectors(&self, _label: &str, limit: usize) -> BoxFut<'_, Result<Vec<StaleVector>, String>> {
            let rows: Vec<StaleVector> = self.stale.lock().unwrap().iter().take(limit).cloned().collect();
            Box::pin(async move { Ok(rows) })
        }
        fn write_instances(&self, instances: &[Instance]) -> BoxFut<'_, Result<Vec<InstanceId>, String>> {
            *self.write_calls.lock().unwrap() += 1;
            let mut ids = Vec::with_capacity(instances.len());
            let mut buf = self.buffer.lock().unwrap();
            let mut writes = self.writes.lock().unwrap();
            for inst in instances {
                let id = self.next_id();
                buf.push(BufferRow {
                    id: id.clone(),
                    node_id: inst.node.id.clone(),
                    ready: inst.ready,
                    deleted: false,
                    body: Some(inst.clone()),
                    provenance: inst.provenance.clone(),
                    written_at: "2026-12-01T00:00:00Z".into(),
                });
                writes.push(inst.clone());
                ids.push(id);
            }
            Box::pin(async move { Ok(ids) })
        }
    }

    fn beat_instance(id: &str, seq: i64, text: &str, edges: Vec<EdgeRecord>) -> Instance {
        let block_id = format!("narration:s/{seq:06}");
        Instance {
            node: NodeRecord {
                id: id.into(),
                category: "object".into(),
                modality: Modality::Text,
                text: text.into(),
                title: String::new(),
                asset_ref: String::new(),
                project: String::new(),
                ts_first: "2026-12-01T00:00:00Z".into(),
                ts_last: "2026-12-01T00:00:00Z".into(),
                meta: "{}".into(),
                run_id: Some("r1".into()),
                read_by: None,
                block_id: Some(block_id.clone()),
                default_embedding: "embedder".into(),
                x: 0.0,
                y: 0.0,
                x3: 0.0,
                y3: 0.0,
                z3: 0.0,
            },
            object_kind: Some(ObjectKind::Beat),
            vectors: BTreeMap::new(),
            block: Some(Block::Beat(BeatRecord {
                id: block_id,
                session: "s".into(),
                fingerprint: "fp1".into(),
                seq,
                text: text.into(),
                ts: "2026-12-01T00:00:00Z".into(),
                first_seq: seq * 2,
                last_seq: seq * 2 + 1,
                run_id: Some("r1".into()),
            })),
            edges,
            status: Status::Passing,
            reason: None,
            ready: false,
            provenance: Provenance {
                task_type: "narrator".into(),
                setup: Some("fp1".into()),
                writer: "dofm".into(),
            },
        }
    }

    struct CountingEmbedder {
        calls: Arc<Mutex<usize>>,
        lock_to_probe: Option<Arc<tokio::sync::Mutex<()>>>,
        lock_was_free: Arc<AtomicBool>,
        inject_race: Option<Arc<dyn Fn() + Send + Sync>>,
    }

    impl Embedder for CountingEmbedder {
        fn embed(&self, _texts: Vec<String>) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>> {
            Box::pin(async { Err("search path not expected".into()) })
        }
        fn embed_job(&self, texts: Vec<String>) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>> {
            *self.calls.lock().unwrap() += 1;
            if let Some(l) = &self.lock_to_probe {
                if l.try_lock().is_ok() {
                    self.lock_was_free.store(true, Ordering::SeqCst);
                }
            }
            if let Some(f) = &self.inject_race {
                f();
            }
            Box::pin(async move { Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect()) })
        }
        fn url(&self) -> String {
            "fake://embed".into()
        }
    }

    #[tokio::test]
    async fn source_a_skips_malformed_row_dedupes_and_scores_central_cosine() {
        let dir = tempfile::tempdir().unwrap();
        let store = FakeStore::default();
        // Node 1 has two unready rows: older should be deduped away; newest has a `next` edge to partner p0.
        let edge = EdgeRecord {
            id: "e1".into(),
            src: "block:n1".into(),
            dst: "block:p0".into(),
            relation: "next".into(),
            valence: 0.0,
            hot: 1.0,
            central: 0.0,
            ts: "2026-12-01T00:00:00Z".into(),
            source_session: "s".into(),
            meta: None,
        };
        store.push_row("block:n1", "01800000-0000-7000-8000-000000000001", false, false, Some(beat_instance("block:n1", 1, "older text", vec![])));
        store.push_row("block:n1", "01800000-0000-7000-8000-000000000002", false, false, Some(beat_instance("block:n1", 1, "newer text", vec![edge])));
        // Malformed row (empty text) must be skipped individually without stalling block:n1.
        let mut bad = beat_instance("block:bad", 2, "", vec![]);
        bad.node.text = "".into();
        store.push_row("block:bad", "01800000-0000-7000-8000-000000000003", false, false, Some(bad));

        // Partner p0 already has a home vector [0.0, 1.0] (orthogonal -> cosine 0.0) or [1.0, 0.0] (cosine 1.0).
        store.live_vecs.lock().unwrap().push(VectorRecord {
            node_id: "block:p0".into(),
            category: "object".into(),
            object_kind: Some(ObjectKind::Beat),
            modality: Modality::Text,
            vectors: BTreeMap::from([(
                "embedder".into(),
                Embedding { vector: vec![1.0, 0.0], setup: Some("s1".into()), status: VectorStatus::Current },
            )]),
        });

        let lock = Arc::new(tokio::sync::Mutex::new(()));
        let lock_was_free = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(Mutex::new(0));
        let emb = CountingEmbedder {
            calls: calls.clone(),
            lock_to_probe: Some(lock.clone()),
            lock_was_free: lock_was_free.clone(),
            inject_race: None,
        };

        let rep = run_sweep(dir.path(), &store, &emb, "embedder", "s1", Some(10), &lock, &[]).await;
        assert_eq!(rep.source_a_embedded, 1);
        assert_eq!(rep.skipped_malformed, 1);
        assert_eq!(rep.calls, 1);
        assert!(lock_was_free.load(Ordering::SeqCst), "commit lock must NOT be held across embed HTTP call");

        let written = store.writes.lock().unwrap();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].node.text, "newer text");
        assert!(written[0].ready);
        assert!((written[0].edges[0].central - 1.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn compare_and_skip_preserves_newer_concurrent_write_t2() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FakeStore::default());
        store.push_row("block:n1", "01800000-0000-7000-8000-000000000001", false, false, Some(beat_instance("block:n1", 0, "T1 text", vec![])));

        let store_for_race = store.clone();
        let lock = Arc::new(tokio::sync::Mutex::new(()));
        let emb = CountingEmbedder {
            calls: Arc::new(Mutex::new(0)),
            lock_to_probe: None,
            lock_was_free: Arc::new(AtomicBool::new(false)),
            inject_race: Some(Arc::new(move || {
                // Concurrent queue.rs narrate writes newer T2 > T1 while embedder is in flight!
                store_for_race.push_row(
                    "block:n1",
                    "01850000-0000-7000-8000-000000000099",
                    false,
                    false,
                    Some(beat_instance("block:n1", 0, "T2 newer text", vec![])),
                );
            })),
        };

        let rep = run_sweep(dir.path(), store.as_ref(), &emb, "embedder", "s1", Some(10), &lock, &[]).await;
        assert_eq!(rep.source_a_embedded, 0);
        assert_eq!(rep.skipped_raced, 1);
        assert!(store.writes.lock().unwrap().is_empty(), "stale T1 vector must NOT overwrite T2");
    }

    #[tokio::test]
    async fn source_b_writes_empty_edges_and_skips_repeat_embed_before_flush() {
        let dir = tempfile::tempdir().unwrap();
        let store = FakeStore::default();
        reembed::enqueue(
            dir.path(),
            reembed::Job {
                label: "embedder".into(),
                setup: "s2".into(),
                model: "m2".into(),
                from_model: "m1".into(),
                since: "2026-12-01T00:00:00Z".into(),
                done: 0,
            },
        )
        .unwrap();

        let inst = beat_instance("block:b1", 0, "reembed me", vec![]);
        store.live_nodes.lock().unwrap().push(LiveNode {
            node: inst.node.clone(),
            object_kind: inst.object_kind,
            status: Status::Passing,
            block: inst.block.clone(),
            source: Source::Home,
        });
        store.stale.lock().unwrap().push(StaleVector {
            node_id: "block:b1".into(),
            category: "object".into(),
            object_kind: Some(ObjectKind::Beat),
            modality: Modality::Text,
        });

        let lock = tokio::sync::Mutex::new(());
        let calls = Arc::new(Mutex::new(0));
        let emb = CountingEmbedder {
            calls: calls.clone(),
            lock_to_probe: None,
            lock_was_free: Arc::new(AtomicBool::new(false)),
            inject_race: None,
        };

        // First sweep embeds block:b1 once into hot_buffer with edges: vec![].
        let rep1 = run_sweep(dir.path(), &store, &emb, "embedder", "s2", Some(10), &lock, &[]).await;
        assert_eq!(rep1.source_b_embedded, 1);
        assert_eq!(*calls.lock().unwrap(), 1);
        assert!(store.writes.lock().unwrap()[0].edges.is_empty(), "Source B MUST emit empty edges");

        // Second sweep BEFORE flush (home still reports block:b1 as NotCurrent) makes 0 repeat embedder calls!
        let rep2 = run_sweep(dir.path(), &store, &emb, "embedder", "s2", Some(10), &lock, &[]).await;
        assert_eq!(rep2.source_b_embedded, 0);
        assert_eq!(*calls.lock().unwrap(), 1, "unflushed Source B row must NOT be re-embedded");
        assert!(!reembed::pending(dir.path()).is_empty(), "reembed.json persists until flushed home");
    }

    #[tokio::test]
    async fn source_b_batches_commits_to_512_rows_and_breaks_past_legacy_512_clamp() {
        let dir = tempfile::tempdir().unwrap();
        let store = FakeStore::default();
        reembed::enqueue(
            dir.path(),
            reembed::Job {
                label: "embedder".into(),
                setup: "s2".into(),
                model: "m2".into(),
                from_model: "m1".into(),
                since: "2026-12-01T00:00:00Z".into(),
                done: 0,
            },
        )
        .unwrap();

        let total = 1_050usize;
        for i in 0..total {
            let id = format!("block:b{i}");
            let inst = beat_instance(&id, i as i64, &format!("beat text {i}"), vec![]);
            store.live_nodes.lock().unwrap().push(LiveNode {
                node: inst.node.clone(),
                object_kind: inst.object_kind,
                status: Status::Passing,
                block: inst.block.clone(),
                source: Source::Home,
            });
            store.stale.lock().unwrap().push(StaleVector {
                node_id: id,
                category: "object".into(),
                object_kind: Some(ObjectKind::Beat),
                modality: Modality::Text,
            });
        }

        let lock = tokio::sync::Mutex::new(());
        let calls = Arc::new(Mutex::new(0));
        let emb = CountingEmbedder {
            calls: calls.clone(),
            lock_to_probe: None,
            lock_was_free: Arc::new(AtomicBool::new(false)),
            inject_race: None,
        };

        let rep = run_sweep(dir.path(), &store, &emb, "embedder", "s2", None, &lock, &[]).await;
        assert_eq!(rep.source_b_embedded, total as u64, "breaks past legacy 512-node clamp in one sweep");
        assert_eq!(
            *store.write_calls.lock().unwrap(),
            3,
            "1,050 rows MUST batch into 3 hot_buffer commits (512 + 512 + 26), NOT 66"
        );
    }

    #[test]
    fn plan_char_budget_batches_respects_count_and_chars_without_starving_large_items() {
        let items = vec![4_000usize, 4_000, 4_000, 5_000, 15_000, 1_000, 1_000];
        let batches = plan_char_budget_batches(&items, 16, 12_000, |&n| n);
        assert_eq!(
            batches,
            vec![
                &[4_000, 4_000, 4_000][..],
                &[5_000][..],
                &[15_000][..],
                &[1_000, 1_000][..],
            ]
        );
    }

    #[tokio::test]
    async fn source_a_bisects_http_400_and_isolates_single_poison_item() {
        struct PoisonEmbedder;
        impl Embedder for PoisonEmbedder {
            fn embed(&self, texts: Vec<String>) -> BoxFut<'static, Result<Vec<Vec<f32>>, String>> {
                Box::pin(async move {
                    if texts.iter().any(|t| t.contains("POISON_PAYLOAD")) {
                        return Err("http://127.0.0.1:8706/v1/embeddings: HTTP 400 input too large".into());
                    }
                    Ok(texts.iter().map(|_| vec![0.25, 0.75]).collect())
                })
            }
            fn url(&self) -> String {
                "poison-test".into()
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store = FakeStore::default();
        for i in 0..4usize {
            let id = format!("block:b{i}");
            let text = if i == 2 { "POISON_PAYLOAD".to_string() } else { format!("healthy text {i}") };
            let mut inst = beat_instance(&id, i as i64, &text, vec![]);
            inst.ready = false;
            store.push_row(&format!("01a00000-0000-7000-8000-00000000000{i}"), &id, false, false, Some(inst));
        }

        let lock = tokio::sync::Mutex::new(());
        let rep = run_sweep(dir.path(), &store, &PoisonEmbedder, "embedder", "s1", None, &lock, &[]).await;
        assert_eq!(rep.error, None, "healthy siblings must succeed even when one item fails 400");
        assert_eq!(rep.source_a_embedded, 3);
        assert_eq!(rep.skipped_poison, 1);
        let written_ids: Vec<String> = store.writes.lock().unwrap().iter().map(|w| w.node.id.clone()).collect();
        assert_eq!(written_ids, vec!["block:b0", "block:b1", "block:b3"]);
    }

    #[tokio::test]
    async fn source_a_commit_lock_and_store_write_timeouts_return_named_errors() {
        struct HangingWriteStore(FakeStore);
        impl VectorizeStore for HangingWriteStore {
            fn all_buffer_rows(&self) -> BoxFut<'_, Result<Vec<BufferRow>, String>> {
                self.0.all_buffer_rows()
            }
            fn buffer_rows_for(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<BufferRow>, String>> {
                self.0.buffer_rows_for(node_ids)
            }
            fn live_vectors(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<store::VectorRecord>, String>> {
                self.0.live_vectors(node_ids)
            }
            fn live_nodes(&self, node_ids: &[String]) -> BoxFut<'_, Result<Vec<store::LiveNode>, String>> {
                self.0.live_nodes(node_ids)
            }
            fn mark_not_current(&self, label: &str, keep_setup: &str) -> BoxFut<'_, Result<u64, String>> {
                self.0.mark_not_current(label, keep_setup)
            }
            fn not_current_vectors(&self, label: &str, limit: usize) -> BoxFut<'_, Result<Vec<store::StaleVector>, String>> {
                self.0.not_current_vectors(label, limit)
            }
            fn write_instances(&self, _instances: &[Instance]) -> BoxFut<'_, Result<Vec<InstanceId>, String>> {
                Box::pin(async move { std::future::pending().await })
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let inner = FakeStore::default();
        let mut inst = beat_instance("block:hang", 0, "hello", vec![]);
        inst.ready = false;
        inner.push_row("01a00000-0000-7000-8000-000000000001", "block:hang", false, false, Some(inst));
        let store = HangingWriteStore(inner);

        let emb = CountingEmbedder {
            calls: Arc::new(Mutex::new(0)),
            lock_to_probe: None,
            lock_was_free: Arc::new(AtomicBool::new(false)),
            inject_race: None,
        };

        // 1. Held commit_lock times out cleanly instead of deadlocking forever.
        let held_lock = tokio::sync::Mutex::new(());
        let _held_guard = held_lock.lock().await;
        let rep_lock = run_sweep_with_timeouts(
            dir.path(),
            &store,
            &emb,
            "embedder",
            "s1",
            None,
            &held_lock,
            &[],
            Duration::from_millis(50),
            Duration::from_millis(30),
        )
        .await;
        assert!(
            rep_lock.error.as_deref().unwrap_or("").contains("commit_lock timed out"),
            "got: {:?}",
            rep_lock.error
        );
        drop(_held_guard);

        // 2. Hung write_instances times out cleanly and releases commit_lock.
        let rep_write = run_sweep_with_timeouts(
            dir.path(),
            &store,
            &emb,
            "embedder",
            "s1",
            None,
            &held_lock,
            &[],
            Duration::from_millis(40),
            Duration::from_millis(100),
        )
        .await;
        assert!(
            rep_write.error.as_deref().unwrap_or("").contains("writing vectorized Source A rows timed out"),
            "got: {:?}",
            rep_write.error
        );
        assert!(held_lock.try_lock().is_ok(), "commit_lock must be released after write timeout");
    }

    #[tokio::test]
    async fn source_a_aborts_early_when_every_item_returns_http_400() {
        struct Always400Embedder;
        impl Embedder for Always400Embedder {
            fn embed(&self, _texts: Vec<String>) -> BoxFut<'static, Result<Vec<Vec<f32>>, String>> {
                Box::pin(async move {
                    Err("http://127.0.0.1:8706/v1/embeddings: HTTP 400 unknown model".into())
                })
            }
            fn url(&self) -> String {
                "always-400".into()
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store = FakeStore::default();
        for i in 0..16usize {
            let id = format!("block:bad{i:02}");
            let mut inst = beat_instance(&id, i as i64, &format!("row {i}"), vec![]);
            inst.ready = false;
            store.push_row(&format!("01a00000-0000-7000-8000-0000000000{i:02}"), &id, false, false, Some(inst));
        }

        let lock = tokio::sync::Mutex::new(());
        let rep = run_sweep(dir.path(), &store, &Always400Embedder, "embedder", "s1", None, &lock, &[]).await;
        assert_eq!(rep.source_a_embedded, 0);
        assert_eq!(rep.skipped_poison, MAX_CONSECUTIVE_POISON_WITHOUT_SUCCESS);
        assert!(
            rep.calls < 12,
            "circuit breaker must abort well before a 31-call storm (used {} calls)",
            rep.calls
        );
        assert!(
            rep.error.as_deref().unwrap_or("").contains("check model configuration"),
            "unexpected error: {:?}",
            rep.error
        );
    }

    #[tokio::test]
    async fn source_b_sets_error_when_all_items_rejected_by_embedder() {
        struct RejectSingle400;
        impl Embedder for RejectSingle400 {
            fn embed(&self, _texts: Vec<String>) -> BoxFut<'static, Result<Vec<Vec<f32>>, String>> {
                Box::pin(async move {
                    Err("http://127.0.0.1:8706/v1/embeddings: HTTP 400 input too large".into())
                })
            }
            fn url(&self) -> String {
                "reject-b".into()
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store = FakeStore::default();
        reembed::enqueue(
            dir.path(),
            reembed::Job {
                label: "embedder".into(),
                setup: "s2".into(),
                model: "m2".into(),
                from_model: "m1".into(),
                since: "2026-12-01T00:00:00Z".into(),
                done: 0,
            },
        )
        .unwrap();
        let inst = beat_instance("block:only_poison", 0, "oversized body", vec![]);
        store.live_nodes.lock().unwrap().push(LiveNode {
            node: inst.node.clone(),
            object_kind: inst.object_kind,
            status: Status::Passing,
            block: inst.block.clone(),
            source: Source::Home,
        });
        store.stale.lock().unwrap().push(StaleVector {
            node_id: "block:only_poison".into(),
            category: "object".into(),
            object_kind: Some(ObjectKind::Beat),
            modality: Modality::Text,
        });

        let lock = tokio::sync::Mutex::new(());
        let rep = run_sweep(dir.path(), &store, &RejectSingle400, "embedder", "s2", None, &lock, &[]).await;
        assert_eq!(rep.source_b_embedded, 0);
        assert!(!rep.reembed_finished);
        assert_eq!(rep.skipped_poison, 1);
        assert!(
            rep.error.as_deref().unwrap_or("").contains("Source B item(s) rejected by embedder"),
            "unexpected error: {:?}",
            rep.error
        );
    }

    #[tokio::test]
    async fn source_a_continues_past_three_leading_poison_rows_when_model_probe_succeeds() {
        struct OversizedOnlyEmbedder;
        impl Embedder for OversizedOnlyEmbedder {
            fn embed(&self, texts: Vec<String>) -> BoxFut<'static, Result<Vec<Vec<f32>>, String>> {
                Box::pin(async move {
                    if texts.iter().any(|t| t.contains("OVERSIZED")) {
                        return Err("http://127.0.0.1:8706/v1/embeddings: HTTP 400 input too large".into());
                    }
                    Ok(texts.iter().map(|_| vec![0.5, 0.5]).collect())
                })
            }
            fn url(&self) -> String {
                "oversized-only".into()
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let store = FakeStore::default();
        for i in 0..5usize {
            let id = format!("block:row{i}");
            let text = if i < 3 { format!("OVERSIZED payload {i}") } else { format!("healthy row {i}") };
            let mut inst = beat_instance(&id, i as i64, &text, vec![]);
            inst.ready = false;
            store.push_row(&format!("01a00000-0000-7000-8000-00000000000{i}"), &id, false, false, Some(inst));
        }

        let lock = tokio::sync::Mutex::new(());
        let rep = run_sweep(dir.path(), &store, &OversizedOnlyEmbedder, "embedder", "s1", None, &lock, &[]).await;
        assert_eq!(rep.error, None, "healthy probe must allow remaining rows to embed cleanly");
        assert_eq!(rep.skipped_poison, 3);
        assert_eq!(rep.source_a_embedded, 2);
        let written_ids: Vec<String> = store.writes.lock().unwrap().iter().map(|w| w.node.id.clone()).collect();
        assert_eq!(written_ids, vec!["block:row3", "block:row4"]);
    }
}
