//! The flush, the first and last step of the store's maintenance pass (`pass.rs`) and of `POST /maintain`.
//!
//! At maintenance time the service flushes the Hot Buffer (the only writer of the home
//! block tables), clears the express cache on the flush's report, tells the store's worker to run when
//! the flush landed rows, and queues the rebuild of the tiles above each block that landed. The service
//! asks for no compaction, fold or prune of its own — on a table bucket SeaweedFS's worker does those.
//!
//! With `DT_FLUSH_PROJECTS` on, after its own flush the pass flushes every
//! `project-…` table bucket the store's catalog lists (via `flush_project`, the same pass the
//! `project-store flush` program runs for one), and tells the worker once when any of the flushes landed rows.
//! Its report and its log name each bucket's flush; a bucket whose flush fails is named with the words, and
//! the others still run.

use std::collections::BTreeSet;

use serde_json::{json, Value};
use store::{AncestorSignal, Error, FlushOptions, FlushReport, WorkerJob};

use crate::App;

/// One maintenance pass at a time: the clock, `POST /maintain`, Stage 2 commits, and index ensure share it.
pub(crate) static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// What one pass did beyond the flush: the cache, the worker and the ancestors.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Aftermath {
    /// Express answers dropped from the cache.
    pub cache_cleared: usize,
    /// `Ok` when the worker was told, the error when telling it failed, `None` when it was not told:
    /// nothing landed, or no admin is configured.
    pub worker: Option<Result<(), String>>,
    /// The ancestor signals of the blocks this flush was to land.
    pub signals: usize,
    /// The sessions a rebuild (a narrate) was queued for, one per session the signals name.
    pub rebuilds_queued: Vec<String>,
    /// Sessions the signals name whose rebuild was already waiting.
    pub rebuilds_waiting: Vec<String>,
    /// Each project bucket's flush, in the order listed (empty when `DT_FLUSH_PROJECTS` is off).
    pub projects: Vec<ProjectFlush>,
    /// Why the project buckets could not be listed, when they could not.
    pub projects_error: Option<String>,
}

/// One project bucket's flush in a maintenance pass.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectFlush {
    pub bucket: String,
    /// The flush's report, or the words of its failure.
    pub flush: Result<FlushReport, String>,
}

/// Whether a flush landed any row.
pub fn landed_rows(r: &FlushReport) -> bool {
    let l = &r.landed;
    l.nodes + l.vectors + l.beats + l.tiles + l.edges + l.removed_nodes + l.removed_edges > 0
}

/// The sessions a set of signals asks rebuilds for, each once, ordered.
pub fn sessions_of(signals: &[AncestorSignal]) -> Vec<String> {
    signals.iter().map(|s| s.session.clone()).collect::<BTreeSet<_>>().into_iter().collect()
}

/// One maintenance pass: `flush`; the express cache cleared on its report; `tell_worker` when it
/// landed rows; a rebuild queued for each session an ancestor signal names. Nothing else writes home.
///
/// The signals are read before the flush ([`store::ready_signals`]: every ready block the flush is to
/// land), since the flush's report counts what landed and does not name it. The rebuild of a tile above
/// a block is a `narrate` of its session, the stage that builds tiles; one waiting per session is
/// enough, however many signals name it.
/// All 16 store tables managed under one uniform 24-hour version retention policy.
/// `maintain.rs` is the sole version-cleanup owner (eliminating split-brain with SeaweedFS's
/// external worker and guaranteeing every customer table stays bounded even if `weed-worker` stalls).
pub const HISTORY_TABLES: &[&str] = &[
    "assets",
    "digest_run",
    "edge_removals",
    "edges",
    "flush_log",
    "hot_buffer",
    "jobs",
    "narrative_run",
    "narrative_summary",
    "node_embedding",
    "nodes",
    "parse_error",
    "raw",
    "session_cache",
    "session_stats",
    "session_summary",
];
pub const HISTORY_KEEP_HOURS: i64 = 24;

/// Minimum age (hours) before sweeping unreferenced orphan files for `table`.
/// Transient staging tables (`hot_buffer`, `edge_removals`) use the 6-hour safety floor;
/// all other tables use 24 hours. Never `0h`.
pub fn orphan_min_age_hours(table: &str) -> i64 {
    if matches!(table, store::HOT_BUFFER | store::EDGE_REMOVALS) {
        store::ORPHAN_TRANSIENT_MIN_AGE_HOURS
    } else {
        store::ORPHAN_MIN_AGE_HOURS
    }
}

pub async fn maintain(app: &App) -> Result<FlushReport, Error> {
    maintain_with(app).await.map(|(r, _)| r)
}

/// Ensure declared scalar and cosine `IVF_SQ` vector indexes under `ONE_AT_A_TIME`, and append a
/// `flush_log` version-pin record whenever at least one index was created so live readers immediately
/// open the newly indexed table versions (Guard 2a). No-ops cleanly before vector tables are ready.
pub async fn ensure_indexes_and_pin(app: &App) -> Result<store::EnsureIndexesReport, Error> {
    let Some(st) = &app.store else {
        return Ok(store::EnsureIndexesReport::default());
    };
    if !app.vector_tables_ready() {
        return Ok(store::EnsureIndexesReport::default());
    }
    let _one = ONE_AT_A_TIME.lock().await;
    let rep = store::ensure_indexes(st, Some(&app.cfg.embedding_type)).await?;
    if !rep.created.is_empty() && st.is_table_bucket() {
        store::record_version_pin(st).await?;
    }
    Ok(rep)
}

/// [`maintain`], with what it did after the flush.
pub async fn maintain_with(app: &App) -> Result<(FlushReport, Aftermath), Error> {
    let Some(store) = &app.store else { return Err(Error::Config("no store is open".into())) };
    if !store.is_table_bucket() {
        return Err(Error::Config(
            "the flush needs a table-bucket store (S3_CATALOG): a plain store has no Hot Buffer".into(),
        ));
    }
    let _one = ONE_AT_A_TIME.lock().await;
    let (signals, report) = if app.vector_tables_ready() {
        let signals = store::ready_signals(store).await?;
        let report = store::flush(store, &FlushOptions::default()).await?;
        let landed_total = report.landed.nodes + report.landed.beats + report.landed.tiles;
        app.pass.record_flush_outcome(
            report.left.len() as u64,
            landed_total,
            chrono::Utc::now().to_rfc3339(),
        );
        (signals, report)
    } else {
        (
            Vec::new(),
            FlushReport {
                flush_id: None,
                stopped_after: None,
                landed: store::Landed::default(),
                checked_in: 0,
                missed: Vec::new(),
                left: Vec::new(),
                before: store::StoreVersion(std::collections::BTreeMap::new()),
                version: store::StoreVersion(std::collections::BTreeMap::new()),
                buffer_versions: 0,
            },
        )
    };
    // Advance `flush_log` pin ONLY when vector tables are ready AND flush completed cleanly
    // (no partial stop), so background compaction/indexing advancing a home table version never
    // leaves `flush_log` pinning a stale version that `prune_history` would either break or refuse.
    if app.vector_tables_ready() && report.stopped_after.is_none() && report.flush_id.is_none() {
        if let Err(e) = store::record_version_pin(store).await {
            eprintln!("maintain :: record_version_pin: {e}");
        }
    }

    // Uniform 24-hour history retention + safe aged-orphan sweep across all 16 tables.
    for table in HISTORY_TABLES {
        let keep = HISTORY_KEEP_HOURS;
        let t0 = std::time::Instant::now();
        match store.prune_history(table, keep).await {
            Ok((versions, bytes)) => {
                if versions > 0 || bytes > 0 {
                    println!(
                        "maintain :: {table}: history older than {keep} h pruned — {versions} versions, {} MB, in {:.1} s",
                        bytes / 1_000_000,
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
            Err(store::Error::Store(m)) if m.starts_with("no table ") || m.contains("was not found") => {
                // Day-1 zero-model boot before vector/home tables are declared: skip cleanly.
                continue;
            }
            Err(e) => eprintln!("maintain :: {table}: {e}"),
        }

        let min_age = orphan_min_age_hours(table);
        match store.sweep_aged_orphans(table, min_age).await {
            Ok(rep) if rep.clock_skew_aborted => {
                eprintln!("maintain :: {table}: aged-orphan sweep ABORTED (clock skew > +5 min detected)");
            }
            Ok(rep) if rep.files_removed > 0 => {
                println!(
                    "maintain :: {table}: swept {} aged orphan files ({} MB, min_age={min_age}h{})",
                    rep.files_removed,
                    rep.bytes_removed / 1_000_000,
                    if rep.capped { ", capped at 1000" } else { "" }
                );
            }
            Ok(_) => {}
            Err(store::Error::Store(m)) if m.starts_with("no table ") || m.contains("was not found") => {}
            Err(e) => eprintln!("maintain :: {table}: aged-orphan sweep failed: {e}"),
        }
    }
    let mut after = Aftermath { signals: signals.len(), ..Default::default() };

    // Flush every project bucket after the store's own flush.
    if app.cfg.flush_projects {
        let base = store::base_config(store);
        match store::list_projects(&base).await {
            Ok(buckets) => {
                for bucket in buckets {
                    let flush = store::flush_project(&base, &bucket, None).await.map(|(r, _)| r).map_err(|e| e.to_string());
                    after.projects.push(ProjectFlush { bucket, flush });
                }
            }
            Err(e) => after.projects_error = Some(e.to_string()),
        }
    }
    let projects_landed = after.projects.iter().any(|p| p.flush.as_ref().map(store::landed_any).unwrap_or(false));

    // the express cache, on the flush's report: whatever it held was answered before this flush
    {
        let mut cache = app.express_cache.lock().unwrap();
        after.cache_cleared = cache.len();
        cache.clear();
    }

    if landed_rows(&report) || projects_landed {
        if let Some(admin) = &app.cfg.worker_admin {
            after.worker = Some(
                store::tell_worker(admin, &[WorkerJob::Compact, WorkerJob::OptimizeIndices])
                    .await
                    .map_err(|e| e.to_string()),
            );
        }
    }
    if landed_rows(&report) {
        if app.queue.has_tool("narrate") {
            // Queue rebuilds in one write so a pass landing many sessions does not fragment the jobs table.
            // A session already waiting, or one the classifier refuses, is not queued again.
            let mut admitted = Vec::new();
            for session in sessions_of(&signals) {
                if !app.queue.pending_for("narrate", &session).is_empty()
                    || app.queue.admits("narrate", &session).await.is_err()
                {
                    after.rebuilds_waiting.push(session);
                } else {
                    admitted.push(session);
                }
            }
            app.queue.enqueue_many_now("narrate", &admitted).await;
            after.rebuilds_queued.extend(admitted);
        }
    }
    let line = report_json(&report, &after);
    append_log(app, &line);
    Ok((report, after))
}

/// The report of one pass, as `POST /maintain` answers it and `state/maintain.jsonl` keeps it. Printed
/// in full, including the long cells.
pub fn report_json(r: &FlushReport, a: &Aftermath) -> Value {
    let mut v = flush_json(r);
    let more = json!({
        "express_cache_cleared": a.cache_cleared,
        "worker": match &a.worker {
            None => Value::String("not told".into()),
            Some(Ok(())) => Value::String("told: lance_compact, lance_optimize_indices".into()),
            Some(Err(e)) => Value::String(format!("telling it failed: {e}")),
        },
        "signals": a.signals,
        "rebuilds_queued": a.rebuilds_queued,
        "rebuilds_waiting": a.rebuilds_waiting,
        "projects": a.projects.iter().map(|p| match &p.flush {
            Ok(r) => json!({"bucket": p.bucket, "flush": flush_json(r)}),
            Err(e) => json!({"bucket": p.bucket, "error": e}),
        }).collect::<Vec<_>>(),
    });
    for (k, x) in more.as_object().expect("an object") {
        v[k] = x.clone();
    }
    if let Some(e) = &a.projects_error {
        v["projects_error"] = Value::String(e.clone());
    }
    v
}

/// One flush's report as JSON: what the store's own flush and each project bucket's flush print.
pub fn flush_json(r: &FlushReport) -> Value {
    json!({
        "flush_id": r.flush_id,
        "stopped_after": r.stopped_after.map(|s| format!("{s:?}")),
        "landed": {
            "nodes": r.landed.nodes, "vectors": r.landed.vectors, "beats": r.landed.beats,
            "tiles": r.landed.tiles, "edges": r.landed.edges,
            "removed_nodes": r.landed.removed_nodes, "removed_edges": r.landed.removed_edges,
        },
        "checked_in": r.checked_in,
        "missed": r.missed.iter().map(|m| json!({"node_id": m.node_id, "instance": m.instance.0, "reason": m.reason})).collect::<Vec<_>>(),
        "left": r.left.iter().map(|m| json!({"node_id": m.node_id, "instance": m.instance.0, "reason": m.reason})).collect::<Vec<_>>(),
        "before": r.before.0,
        "version": r.version.0,
        "buffer_versions": r.buffer_versions,
    })
}

fn append_log(app: &App, line: &Value) {
    use std::io::Write;
    let mut v = line.clone();
    v["at"] = Value::String(chrono::Utc::now().to_rfc3339());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(app.cfg.state_dir.join("maintain.jsonl")) {
        let _ = writeln!(f, "{v}");
    }
}

/// The log's lines for each project bucket's flush in a pass.
pub fn project_lines(a: &Aftermath) -> Vec<String> {
    let mut out: Vec<String> = a
        .projects
        .iter()
        .map(|p| match &p.flush {
            Ok(r) => format!(
                "maintain :: project {} — flush {}: landed {} nodes, {} vectors, {} edges, {} removed; {} checked in, {} left",
                p.bucket,
                r.flush_id.clone().unwrap_or_default(),
                r.landed.nodes,
                r.landed.vectors,
                r.landed.edges,
                r.landed.removed_nodes + r.landed.removed_edges,
                r.checked_in,
                r.left.len()
            ),
            Err(e) => format!("maintain :: project {} — the flush failed: {e}", p.bucket),
        })
        .collect();
    if let Some(e) = &a.projects_error {
        out.push(format!("maintain :: the project buckets could not be listed: {e}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signals_ask_one_rebuild_per_session() {
        let s = |session: &str, rank: i64, index: i64| AncestorSignal { session: session.into(), rank, index };
        let got = sessions_of(&[s("b", 4, 0), s("a", 16, 0), s("b", 16, 0), s("a", 4, 1)]);
        assert_eq!(got, vec!["a".to_string(), "b".to_string()]);
        assert!(sessions_of(&[]).is_empty());
    }

    fn report(nodes: u64) -> FlushReport {
        FlushReport {
            flush_id: Some("f1".into()),
            stopped_after: None,
            landed: store::Landed { nodes, ..Default::default() },
            checked_in: nodes,
            missed: vec![],
            left: vec![],
            before: store::StoreVersion(Default::default()),
            version: store::StoreVersion(Default::default()),
            buffer_versions: 1,
        }
    }

    #[test]
    fn the_report_and_the_log_name_each_project_buckets_flush() {
        let a = Aftermath {
            projects: vec![
                ProjectFlush { bucket: "project-a".into(), flush: Ok(report(2)) },
                ProjectFlush { bucket: "project-b".into(), flush: Err("the store did not answer".into()) },
            ],
            ..Default::default()
        };
        let v = report_json(&report(0), &a);
        assert_eq!(v["flush_id"], "f1");
        assert_eq!(v["projects"][0]["bucket"], "project-a");
        assert_eq!(v["projects"][0]["flush"]["landed"]["nodes"], 2);
        assert_eq!(v["projects"][1]["error"], "the store did not answer");
        let lines = project_lines(&a);
        assert!(lines[0].contains("project project-a") && lines[0].contains("landed 2 nodes"), "{}", lines[0]);
        assert!(lines[1].contains("project project-b — the flush failed"), "{}", lines[1]);
        let none = report_json(&report(0), &Aftermath::default());
        assert_eq!(none["projects"], serde_json::json!([]));
    }

    #[test]
    fn history_policy_covers_all_16_tables_at_24h_with_6h_transient_orphan_floor() {
        assert_eq!(HISTORY_TABLES.len(), 16);
        assert_eq!(HISTORY_KEEP_HOURS, 24);
        let uniq: BTreeSet<&str> = HISTORY_TABLES.iter().copied().collect();
        assert_eq!(uniq.len(), 16);
        for home in store::HOME_TABLES {
            assert!(uniq.contains(home), "missing home table {home}");
        }
        assert_eq!(orphan_min_age_hours(store::HOT_BUFFER), 6);
        assert_eq!(orphan_min_age_hours(store::EDGE_REMOVALS), 6);
        assert_eq!(orphan_min_age_hours("node_embedding"), 24);
        assert_eq!(orphan_min_age_hours("raw"), 24);
    }
}
