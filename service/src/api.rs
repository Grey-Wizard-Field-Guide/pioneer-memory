//! The HTTP API. Handlers are thin: they validate, call one module, and shape JSON.
//!
//! No handler opens the store, builds a `WHERE` string, spawns a process or computes a cover: each
//! of those lives behind its own module.

use std::collections::HashMap;
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::intake::{self, Cursor, Delta, Decision, RequestLine};
use axum::response::sse::{Event, Sse};

use crate::queue::{self, EnqueueRequest, STAGE_NAMES};
use crate::search::{rank_blocks, rank_points, Hit};
use crate::App;

type Sh = State<std::sync::Arc<App>>;

/// Every error the api answers with: a code, plain words, and whatever detail helps.
pub fn err(status: StatusCode, code: &str, message: &str, detail: Value) -> Response {
    (status, Json(json!({ "error": code, "message": message, "detail": detail }))).into_response()
}

fn no_store() -> Response {
    err(
        StatusCode::INTERNAL_SERVER_ERROR,
        "no_store",
        "the service has no store open; the six S3_* values were not in its environment",
        json!({}),
    )
}

fn store_error(e: impl std::fmt::Display) -> Response {
    err(StatusCode::INTERNAL_SERVER_ERROR, "store", &e.to_string(), json!({}))
}

// ---------------------------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------------------------

/// `GET /health`.
pub async fn health(State(app): Sh) -> Response {
    let tables = match &app.store {
        Some(s) => s.table_stats().await.unwrap_or_default(),
        None => Vec::new(),
    };
    let jobs = app.queue.jobs();
    let count = |st: &str| jobs.iter().filter(|j| j.row.status == st).count();
    let failed_unrecovered = app.queue.failed_unrecovered();
    let failed_unrecovered_actionable = app.queue.failed_unrecovered_actionable();
    let embedder_ok = app.embedder_ok().await;
    let embedder_configured = match &app.task_embedder {
        Some(te) => te.binding().is_some(),
        None => false,
    };
    let behind: Vec<Value> = app
        .sessions
        .behind()
        .into_iter()
        .take(50)
        .map(|(session, messages, narrated_to)| json!({ "session": session, "messages": messages, "narrated_to": narrated_to }))
        .collect();
    let assets_bucket = app.assets_s3.as_ref().map(|s3| {
        json!({
            "enabled": app.cfg.s3_assets,
            "name": s3.bucket(),
            "ok": app.assets_bucket_error.is_none(),
            "error": app.assets_bucket_error,
        })
    });
    let storage_health_json = app.storage_health.health_json();
    let storage_status = storage_health_json
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let storage_has_error = storage_health_json
        .get("error")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.is_empty());
    let storage_warning_codes: Vec<String> = storage_health_json
        .get("warnings")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|w| w.get("code").and_then(|c| c.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let pass_snap = app.pass.health_snapshot();
    let hot_buffer_rows = tables
        .iter()
        .find(|t| t.table == store::HOT_BUFFER)
        .map(|t| t.rows as u64)
        .unwrap_or(0);
    let backup_summary = app.backup.health_summary(&app.settings);
    let uptime_s = app.started.elapsed().as_secs();
    let eval = crate::health::evaluate_health(&crate::health::HealthInputs {
        now: chrono::Utc::now(),
        uptime_s,
        pass_running: pass_snap.running,
        pass_running_started: pass_snap.running_started,
        pass_every_secs: app.cfg.pass_every(&app.settings).value,
        last_pass: pass_snap.last_pass,
        last_cleanup: pass_snap.last_cleanup,
        buffer_stall: pass_snap.stall,
        hot_buffer_rows,
        session_count: app.sessions.counts().len(),
        embedder_configured,
        embedder_ok,
        assets_bucket_enabled: app.cfg.s3_assets,
        assets_bucket_has_error: app.assets_bucket_error.is_some(),
        storage_status,
        storage_has_error,
        storage_warning_codes,
        queue_failed_unrecovered: failed_unrecovered_actionable,
        backup: backup_summary.clone(),
    });
    Json(json!({
        "ok": eval.ok,
        "status": eval.status,
        "issues": eval.issues,
        "uptime_s": uptime_s,
        "rss_mb": crate::rss_mb(),
        "store": { "uri": app.store_uri.clone(), "tables": tables },
        "assets_bucket": assets_bucket,
        // `failed` counts only failures that were NOT recovered by a later success of the same
        // stage, session and table. The rows stay in the history; they stop being current.
        "queue": {
            "pending": count("pending"),
            "running": count("running"),
            "failed": failed_unrecovered,
        },
        "embedder": { "url": app.embedder.url(), "ok": embedder_ok },
        // The distillation service, and the job it has in hand with its last progress.
        "distillation": {
            "mode": app.queue.distiller.mode(),
            "connected": app.queue.distiller.connected(),
            "in_hand": app.queue.distiller.in_hand(),
        },
        "behind": behind,
        "sessions_ready": app.sessions.ready(),
        "pass": app.pass.health_json(),
        "storage_health": storage_health_json,
        "backup": backup_summary,
    }))
    .into_response()
}

// ---------------------------------------------------------------------------------------------
// Intake
// ---------------------------------------------------------------------------------------------

/// `GET /sessions/:session/cursor`.
pub async fn cursor(State(app): Sh, Path(session): Path<String>) -> Response {
    match app.effective_chain(&session).await {
        Ok(chain) => Json(json!({
            "session": session,
            "count": chain.len() - 1,
            "hash": chain.last().cloned().unwrap_or_else(intake::h0),
        }))
        .into_response(),
        Err(e) => store_error(e),
    }
}

/// The body of `POST /sessions/:session/label`.
#[derive(Deserialize)]
pub struct LabelBody {
    /// What the plugin now says the session is: conversation, nothing-said, sdk-run, sub-agent, …
    pub kind: String,
    /// Its parent, when it has one.
    #[serde(default)]
    pub parent: String,
}

/// `POST /sessions/:session/label`: the plugin's label for a session the store already
/// holds, sent when the plugin's reading of the session changed but no message did. A Codex session first
/// read mid-turn is "nothing said"; its turn then completes with a marker the reader does not count as a
/// message, so the label must travel on its own or the store keeps the stale one. Sets `kind` and
/// `parent` on the session's row (and on its spool, so the next take-in keeps it). 404 when the store
/// does not hold the session: the label then travels with its messages.
pub async fn label(State(app): Sh, Path(session): Path<String>, Json(body): Json<LabelBody>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    if body.kind.is_empty() {
        return err(StatusCode::BAD_REQUEST, "no_kind", "a label needs a kind", json!({ "session": session }));
    }
    if let Some(mut sp) = app.intake.spool(&session) {
        sp.kind = body.kind.clone();
        if !body.parent.is_empty() {
            sp.parent = body.parent.clone();
        }
        app.intake.put_spool(sp);
    }
    let gate = app.sessions.stats_gate().lock().await;
    let prev = match store.session_stat(&session).await {
        Ok(p) => p,
        Err(e) => return store_error(e),
    };
    let Some(mut st) = prev else {
        drop(gate);
        return err(StatusCode::NOT_FOUND, "no_session", "the store does not hold this session yet; its label travels with its messages",
                   json!({ "session": session }));
    };
    let was = st.kind.clone();
    if st.kind == body.kind && (body.parent.is_empty() || st.parent == body.parent) {
        drop(gate);
        return Json(json!({ "session": session, "kind": st.kind, "changed": false })).into_response();
    }
    st.kind = body.kind.clone();
    if !body.parent.is_empty() {
        st.parent = body.parent.clone();
    }
    let res = store.upsert_session_stats(std::slice::from_ref(&st)).await;
    drop(gate);
    match res {
        Ok((_, v)) => {
            println!("store write :: {} 1 row -> version {v} ({session}: label {was:?} -> {:?})", store.session_stats_table(), st.kind);
            Json(json!({ "session": session, "kind": st.kind, "was": was, "changed": true })).into_response()
        }
        Err(e) => store_error(e),
    }
}

/// The body of `POST /sessions/cursors`.
#[derive(Deserialize)]
pub struct CursorsBody {
    /// The session ids asked about.
    pub sessions: Vec<String>,
}

/// `POST /sessions/cursors`: how many messages the store holds for each of a list of sessions,
/// in one read-only call — the plugin's check at a session start. Answered from memory: the session
/// list's counts (built from `session_stats` at start, moved by every intake) and anything spooled and
/// not yet written. No store read, no hash (a hash means reading a session's text; the plugin asks for
/// one per session when it posts). A session the store has never seen counts 0.
pub async fn cursors(State(app): Sh, Json(body): Json<CursorsBody>) -> Response {
    let counts = app.sessions.counts();
    let mut out = serde_json::Map::new();
    let mut held = 0usize;
    for s in &body.sessions {
        let stored = counts.get(s).copied().unwrap_or(0);
        let n = match app.intake.spool(s) {
            Some(sp) => sp.count(stored),
            None => stored,
        };
        if n > 0 {
            held += 1;
        }
        out.insert(s.clone(), json!(n));
    }
    println!("cursors :: one check: {} session(s) asked, {held} held", body.sessions.len());
    // When SeaweedFS's maintenance last finished a job, so the plugin can warn when it has stopped (G7).
    let maintenance = match app.cfg.worker_admin.as_deref() {
        None => json!({ "known": false, "why": "no admin named (DT_WORKER_ADMIN)" }),
        Some(admin) => match store::worker_last_finished(admin).await {
            Ok(at) => json!({ "known": true, "last_finished": at }),
            Err(e) => json!({ "known": false, "why": e.to_string() }),
        },
    };
    Json(json!({ "asked": body.sessions.len(), "held": held, "counts": out, "maintenance": maintenance })).into_response()
}

/// `POST /intake/session`.
pub async fn post_delta(State(app): Sh, body: Bytes) -> Response {
    let bytes = body.len();
    let delta: Delta = match serde_json::from_slice(&body) {
        Ok(d) => d,
        Err(e) => {
            return err(
                StatusCode::BAD_REQUEST,
                "invalid",
                "the body is not a delta",
                json!({ "reasons": [e.to_string()] }),
            )
        }
    };

    if delta.session.contains('\'') || delta.session.contains('"') {
        app.intake.log_request(&RequestLine {
            ts: queue::now(),
            writer: delta.writer.clone(),
            session: delta.session.clone(),
            from: delta.from,
            received: delta.messages.len(),
            status: "invalid".into(),
            reason: "the session id carries a quote".into(),
            bytes,
        });
        return err(
            StatusCode::BAD_REQUEST,
            "invalid",
            "the post was refused",
            json!({ "reasons": ["the session id carries a quote"] }),
        );
    }

    let chain = match app.effective_chain(&delta.session).await {
        Ok(c) => c,
        Err(e) => return store_error(e),
    };

    match intake::decide(&chain, &delta) {
        Decision::Invalid(reasons) => {
            app.intake.log_request(&RequestLine {
                ts: queue::now(),
                writer: delta.writer.clone(),
                session: delta.session.clone(),
                from: delta.from,
                received: delta.messages.len(),
                status: "invalid".into(),
                reason: reasons.join("; "),
                bytes,
            });
            err(StatusCode::BAD_REQUEST, "invalid", "the post was refused", json!({ "reasons": reasons }))
        }
        Decision::Conflict(c) => {
            app.intake.log_request(&RequestLine {
                ts: queue::now(),
                writer: delta.writer.clone(),
                session: delta.session.clone(),
                from: delta.from,
                received: delta.messages.len(),
                status: "cursor_mismatch".into(),
                reason: format!("the service holds {}", c.count),
                bytes,
            });
            err(
                StatusCode::CONFLICT,
                "cursor_mismatch",
                &format!(
                    "the service holds {} messages of this session; recompute the delta from its cursor",
                    c.count
                ),
                json!({ "service_cursor": c }),
            )
        }
        Decision::Accept(plan) => {
            app.intake.absorb(&delta, &plan);
            let mut chain = chain;
            chain.truncate(plan.from + 1);
            chain.extend(plan.chain_tail.iter().cloned());
            app.intake.set_chain(&delta.session, chain);

            let ts = queue::now();
            app.intake.log_request(&RequestLine {
                ts: ts.clone(),
                writer: delta.writer.clone(),
                session: delta.session.clone(),
                from: plan.from,
                received: plan.received,
                status: "accepted".into(),
                reason: String::new(),
                bytes,
            });
            app.sessions.set_last_received(&delta.session, &ts);

            // No job per post: a job per post would write to `jobs` on every turn of every
            // session. The messages wait in the holding folder and the hourly pass's save takes them all.

            (
                StatusCode::ACCEPTED,
                Json(json!({
                    "session": delta.session,
                    "from": plan.from,
                    "received": plan.received,
                    "count": plan.cursor.count,
                    "hash": plan.cursor.hash,
                    "job": "",
                })),
            )
                .into_response()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Queue and jobs
// ---------------------------------------------------------------------------------------------

/// `GET /queue`: every stage name of [`STAGE_NAMES`], with or without a tool.
pub async fn get_queue(State(app): Sh) -> Response {
    let defs = app.queue.stages();
    let paused = app.queue.paused();
    let jobs = app.queue.jobs();
    let queuing = app.queue.queuing();
    let stages: Vec<Value> = STAGE_NAMES
        .iter()
        .map(|name| {
            let def = defs.get(*name);
            let has_tool = def.is_some();
            let mine: Vec<&crate::queue::Job> = jobs.iter().filter(|j| j.row.kind == *name).collect();
            let now: Vec<Value> = mine
                .iter()
                .filter(|j| j.row.status == "running")
                .map(|j| json!({ "job": j.row.id, "session": j.row.session, "pid": j.row.pid }))
                .collect();
            let last = mine
                .iter()
                .find(|j| j.row.status == "done" || j.row.status == "failed" || j.row.status == "loop")
                .map(|j| json!({ "job": j.row.id, "status": j.row.status, "finished": j.row.finished }));
            json!({
                "stage": name,
                "source_kind": def.map(|d| d.source_kind.clone()).unwrap_or_default(),
                "paused": paused.contains(*name),
                "has_tool": has_tool,
                "in_process": def.map(|d| d.command.is_none()).unwrap_or(false),
                "parallelism": def.map(|d| d.parallelism).unwrap_or(0),
                "pending": if has_tool { mine.iter().filter(|j| j.row.status == "pending").count() } else { 0 },
                "running": if has_tool { now.len() } else { 0 },
                "failed": if has_tool {
                    mine.iter()
                        .filter(|j| j.row.status == "failed")
                        .filter(|j| !crate::queue::recovered_by_later_success(j, &jobs))
                        .count()
                } else { 0 },
                // Narration runs stopped as a loop, apart from failures.
                "loops": mine.iter().filter(|j| j.row.status == "loop").count(),
                "now": now,
                "last": last,
                "queuing": queuing.get(*name),
            })
        })
        .collect();
    Json(json!({ "stages": stages })).into_response()
}

/// The filters `GET /jobs` takes.
#[derive(Deserialize)]
pub struct JobsQuery {
    stage: Option<String>,
    status: Option<String>,
    session: Option<String>,
    limit: Option<usize>,
    offset: Option<usize>,
}

/// `GET /jobs`.
pub async fn get_jobs(State(app): Sh, Query(q): Query<JobsQuery>) -> Response {
    let all = app.queue.jobs();
    let filtered: Vec<&crate::queue::Job> = all
        .iter()
        .filter(|j| q.stage.as_ref().is_none_or(|s| &j.row.kind == s))
        .filter(|j| q.status.as_ref().is_none_or(|s| &j.row.status == s))
        .filter(|j| q.session.as_ref().is_none_or(|s| &j.row.session == s))
        .collect();
    let total = filtered.len();
    let offset = q.offset.unwrap_or(0);
    let limit = q.limit.unwrap_or(50).min(500);
    let page: Vec<Value> = filtered.into_iter().skip(offset).take(limit).map(job_json).collect();
    Json(json!({ "total": total, "jobs": page })).into_response()
}

fn job_json(j: &crate::queue::Job) -> Value {
    json!({
        "id": j.row.id, "stage": j.row.kind, "source_kind": j.source_kind, "session": j.row.session,
        "status": j.row.status, "detail": j.row.detail, "started": j.row.started,
        "finished": j.row.finished, "host": j.row.host, "pid": j.row.pid, "token": j.row.token,
        "writer": j.writer, "fingerprint": j.row.fingerprint,
    })
}

/// `GET /jobs/:id`.
pub async fn get_job(State(app): Sh, Path(id): Path<String>) -> Response {
    match app.queue.job(&id) {
        Some(j) => Json(job_json(&j)).into_response(),
        None => err(StatusCode::NOT_FOUND, "no_job", "no job with that id", json!({ "id": id })),
    }
}

/// `GET /jobs/:id/log`.
pub async fn get_job_log(State(app): Sh, Path(id): Path<String>) -> Response {
    if !valid_job_id(&id) {
        return err(StatusCode::BAD_REQUEST, "bad_job_id", "job id contains disallowed characters", json!({ "id": id }));
    }
    if app.queue.job(&id).is_none() {
        return err(StatusCode::NOT_FOUND, "no_job", "no job with that id", json!({ "id": id }));
    }
    let text = std::fs::read_to_string(app.cfg.job_log(&id)).unwrap_or_default();
    ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], text).into_response()
}

/// `POST /jobs/:id/retry`.
pub async fn retry_job(State(app): Sh, Path(id): Path<String>) -> Response {
    if app.queue.job(&id).is_none() {
        return err(StatusCode::NOT_FOUND, "no_job", "no job with that id", json!({ "id": id }));
    }
    match app.queue.retry(&id).await {
        Ok(j) => Json(job_json(&j)).into_response(),
        Err(e) => err(StatusCode::CONFLICT, "not_failed", &e, json!({ "id": id })),
    }
}

/// `POST /jobs/:id/cancel`: cancel a pending job.
pub async fn cancel_job(State(app): Sh, Path(id): Path<String>) -> Response {
    if app.queue.job(&id).is_none() {
        return err(StatusCode::NOT_FOUND, "no_job", "no job with that id", json!({ "id": id }));
    }
    match app.queue.cancel(&id).await {
        Ok(j) => Json(job_json(&j)).into_response(),
        Err(e) => err(StatusCode::CONFLICT, "not_pending", &e, json!({ "id": id })),
    }
}

/// The body of `POST /sessions/narratable`.
#[derive(Deserialize)]
pub struct NarratableBody {
    sessions: Vec<String>,
}

/// `POST /sessions/narratable`: the records of these conversations that do not know their narratable
/// count are given it, counted from their own `raw` rows, in one write. The loose-ends check asks for it the
/// first time it meets such a record. Answers each record asked about as it now stands.
pub async fn fill_narratable(State(app): Sh, Json(body): Json<NarratableBody>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    let gate = app.sessions.stats_gate().lock().await;
    if gate.is_some() {
        drop(gate);
        return err(StatusCode::CONFLICT, "building", "session_stats is being built from raw; ask again", json!({}));
    }
    let filled = match store.fill_narratable(&body.sessions).await {
        Ok(f) => f,
        Err(e) => return store_error(e),
    };
    for st in &filled {
        app.sessions.apply_stat(st);
    }
    let now = match store.session_stats_for(&body.sessions).await {
        Ok(n) => n,
        Err(e) => return store_error(e),
    };
    drop(gate);
    if !filled.is_empty() {
        println!("store write :: {} {} rows: narratable counted from raw (F18 B2)", store.session_stats_table(), filled.len());
    }
    let records: Vec<Value> = now
        .values()
        .map(|st| json!({ "session": st.session, "narratable": st.narratable, "narratable_last": st.narratable_last }))
        .collect();
    Json(json!({ "filled": filled.len(), "records": records })).into_response()
}

/// `POST /tree/fill`: one-off tree backfill — every message already held gets its fork
/// fingerprint, worked out from its own conversation, in one change to `raw`; the column's index is made; then every
/// conversation's origin and branch point, by the save's rule, in one write to the records. Refused unless the save
/// is paused and not running (no save may write `raw` meanwhile), and once `raw` has the column.
pub async fn tree_fill(State(app): Sh) -> Response {
    let Some(store) = &app.store else { return no_store() };
    let busy = app.queue.jobs().iter().any(|j| j.row.kind == "intake" && j.row.status == "running");
    if !app.queue.paused().contains("intake") || busy {
        return err(StatusCode::CONFLICT, "save", "pause the save (intake) and let it finish first", json!({ "running": busy }));
    }
    let gate = app.sessions.stats_gate().lock().await;
    if gate.is_some() {
        drop(gate);
        return err(StatusCode::CONFLICT, "building", "session_stats is being built from raw; ask again", json!({}));
    }
    let report = match crate::tree::fill(store).await {
        Ok(r) => r,
        Err(e) => return err(StatusCode::CONFLICT, "fill", &e, json!({})),
    };
    drop(gate);
    if let Ok(all) = store.all_session_stats().await {
        for st in all.iter().filter(|st| !st.origin.is_empty()) {
            app.sessions.apply_stat(st);
        }
    }
    println!("tree fill :: {}", serde_json::to_string(&report).unwrap_or_default());
    Json(json!(report)).into_response()
}

/// `GET /loose-ends`: the page of what the loose-ends checks found. Plain, dark, sortable and
/// filterable; its data is `GET /loose-ends/data`.
pub async fn loose_ends_page() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], include_str!("loose_ends.html")).into_response()
}

/// `GET /loose-ends/data`: the checks' own records, as they wrote them under `state/loose_ends/` -- every run
/// (an hour's or a night's) and the open list (what is found and not yet cleared, with why). Files, read as
/// they are: the page costs the store nothing.
pub async fn loose_ends_data(State(app): Sh) -> Response {
    let dir = app.cfg.state_dir.join("loose_ends");
    let mut runs: Vec<Value> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir.join("runs")) {
        let mut files: Vec<_> =
            rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
        files.sort();
        files.reverse();
        for f in files.into_iter().take(400) {
            if let Some(v) = std::fs::read_to_string(&f).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) {
                runs.push(v);
            }
        }
    }
    let read = |name: &str| {
        std::fs::read_to_string(dir.join(name)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok())
    };
    Json(json!({ "runs": runs, "open": read("open.json").unwrap_or(json!({})), "rotation": read("rotation.json") }))
        .into_response()
}

/// `POST /queue/:stage/pause` and `/resume`.
pub async fn pause_stage(State(app): Sh, Path(stage): Path<String>) -> Response {
    set_paused(app, stage, true).await
}

/// `POST /queue/:stage/resume`.
pub async fn resume_stage(State(app): Sh, Path(stage): Path<String>) -> Response {
    set_paused(app, stage, false).await
}

async fn set_paused(app: std::sync::Arc<App>, stage: String, paused: bool) -> Response {
    if !STAGE_NAMES.contains(&stage.as_str()) {
        return err(StatusCode::NOT_FOUND, "no_stage", "no stage of that name", json!({ "stage": stage }));
    }
    app.queue.set_paused(&stage, paused);
    let all = get_queue(State(app)).await;
    all
}

/// `POST /queue/:stage/retry`.
pub async fn retry_stage(State(app): Sh, Path(stage): Path<String>) -> Response {
    if !STAGE_NAMES.contains(&stage.as_str()) {
        return err(StatusCode::NOT_FOUND, "no_stage", "no stage of that name", json!({ "stage": stage }));
    }
    let n = app.queue.retry_stage(&stage).await;
    Json(json!({ "retried": n })).into_response()
}

/// The body of `POST /queue/enqueue`.
#[derive(Deserialize)]
pub struct EnqueueBody {
    stage: String,
    #[serde(default)]
    session: String,
    #[serde(default)]
    run: String,
    #[serde(default)]
    fingerprint: String,
    #[serde(default)]
    budget: String,
    /// A table, for a stage that works on one.
    #[serde(default)]
    table: String,
    /// Asked by the loose-ends check: one job per conversation and stage, and a narration that runs even
    /// when nothing new arrived (see [`queue::Queue::enqueue_loose_end`]).
    #[serde(default)]
    loose_end: bool,
}

/// `POST /queue/enqueue`.
/// `GET /store/health`: the last health record, as written by the upkeep.
///
/// A file, served as it was measured. The dashboard's resting state is exactly what the last
/// maintenance found — no recomputation on read, so opening the page cannot itself cost the store a
/// bucket listing, and a record that is hours old says so in its own timestamp rather than being
/// silently refreshed into looking current.
pub async fn store_health(State(app): Sh) -> Response {
    let path = app.cfg.state_dir.join("health").join("latest.json");
    match std::fs::read_to_string(&path) {
        Ok(body) => ([(header::CONTENT_TYPE, "application/json")], body).into_response(),
        Err(e) => err(
            StatusCode::NOT_FOUND,
            "no_health_record",
            "no health record has been written yet; it is written at the end of every upkeep",
            json!({ "path": path.display().to_string(), "error": e.to_string() }),
        ),
    }
}

/// Resolve once the server's shutdown watch signals `true` (or the sender drops).
async fn wait_shutdown(shut: &mut tokio::sync::watch::Receiver<bool>) {
    let _ = shut.wait_for(|&v| v).await;
}

/// `GET /events`: every job transition, as it happens, as Server-Sent Events.
///
/// This is the live half of the dashboard. It is a stream and not a poll on purpose: a page asking
/// `/queue` every second is a page that is mostly asking about nothing, and during an upkeep — when
/// there IS something to see — it still only ever catches snapshots between them. Here the queue
/// says what moved, when it moved.
///
/// A keep-alive comment goes down the wire every fifteen seconds so a quiet hour does not look like
/// a dropped connection.
pub async fn events(State(app): Sh) -> Sse<impl futures::Stream<Item = Result<Event, std::convert::Infallible>>> {
    let rx = app.queue.watch();
    let mut shut = app.subscribe_shutdown();
    let stream = async_stream::stream! {
        let mut rx = rx;
        loop {
            tokio::select! {
                biased;
                _ = wait_shutdown(&mut shut) => break,
                msg = rx.recv() => match msg {
                    Ok(msg) => yield Ok(Event::default().event("job").data(msg)),
                    // Lagged: the watcher fell behind and lost events. Say so rather than pretend the
                    // gap did not happen; the page re-reads the queue when it sees this.
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        yield Ok(Event::default().event("lagged").data(n.to_string()))
                    }
                    Err(_) => break,
                }
            }
        }
    };
    Sse::new(stream).keep_alive(
        axum::response::sse::KeepAlive::new().interval(std::time::Duration::from_secs(15)),
    )
}

pub async fn enqueue(State(app): Sh, Json(body): Json<EnqueueBody>) -> Response {
    if !STAGE_NAMES.contains(&body.stage.as_str()) {
        return err(StatusCode::NOT_FOUND, "no_stage", "no stage of that name", json!({ "stage": body.stage }));
    }
    if !app.queue.has_tool(&body.stage) {
        return err(
            StatusCode::CONFLICT,
            "no_tool",
            &format!("the stage {} has no entry in stages.toml, so it has no tool", body.stage),
            json!({ "stage": body.stage }),
        );
    }
    // `intake` with no session flushes every spool: one job per spooled session that has none
    // waiting, written in one batch, in the background. The answer is immediate; the progress is
    // `queuing` in `GET /queue` (a caller checks status rather than timing the request out).
    if body.stage == "intake" && body.session.is_empty() {
        // One save job for everything waiting: it writes every spool in batches. A save
        // already waiting covers anything posted since, so none is added beside it.
        let waiting = app.intake.spooled_sessions().len();
        let job = app
            .queue
            .enqueue_unless_pending(EnqueueRequest { stage: "intake".into(), ..Default::default() })
            .await;
        let q = json!({ "active": false, "total": waiting, "queued": usize::from(job.is_some()),
                        "skipped": usize::from(job.is_none()), "error": "" });
        return (StatusCode::ACCEPTED, Json(json!({ "queuing": q }))).into_response();
    }

    if body.loose_end && !body.session.is_empty() {
        let req = EnqueueRequest {
            stage: body.stage.clone(),
            session: body.session.clone(),
            budget: body.budget.clone(),
            table: body.table.clone(),
            ..Default::default()
        };
        return match app.queue.enqueue_loose_end(req).await {
            queue::Enqueued::Queued(job) => (StatusCode::ACCEPTED, Json(job_json(&job))).into_response(),
            queue::Enqueued::Pending => Json(json!({ "pending": true, "stage": body.stage, "session": body.session })).into_response(),
            queue::Enqueued::Refused(why) => err(
                StatusCode::CONFLICT,
                "not_processed",
                &why,
                json!({ "stage": body.stage, "session": body.session }),
            ),
        };
    }
    let mut run = body.run.clone();
    if run.is_empty() && !body.session.is_empty() {
        if let Some(row) = app.sessions.get(&body.session) {
            run = row.runs.first().map(|r| r.run_id.clone()).unwrap_or_default();
        }
    }
    // A narrate, summarize or read of a session the classifier does not say to distil is refused
    // here, as everywhere else a processing job is made.
    let job = app
        .queue
        .enqueue_admitted(EnqueueRequest {
            stage: body.stage.clone(),
            session: body.session.clone(),
            run,
            fingerprint: body.fingerprint.clone(),
            budget: body.budget.clone(),
            writer: String::new(),
            table: body.table.clone(),
            loose_end: false,
        })
        .await;
    match job {
        Ok(job) => (StatusCode::ACCEPTED, Json(job_json(&job))).into_response(),
        Err(why) => err(
            StatusCode::CONFLICT,
            "not_processed",
            &why,
            json!({ "stage": body.stage, "session": body.session }),
        ),
    }
}

/// `POST /queue/reload`.
pub async fn reload(State(app): Sh) -> Response {
    match app.queue.reload() {
        Ok(stages) => Json(json!({ "stages": stages })).into_response(),
        Err(e) => err(StatusCode::BAD_REQUEST, "bad_stages", &e, json!({})),
    }
}

// ---------------------------------------------------------------------------------------------
// Express
// ---------------------------------------------------------------------------------------------

/// The body of `POST /express`.
#[derive(Deserialize)]
pub struct ExpressBody {
    #[serde(default)]
    run: String,
    #[serde(default)]
    session: String,
    budget: usize,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    start: Option<usize>,
    #[serde(default)]
    end: Option<usize>,
    /// Rank target's rank being built (4, 16, 64, 256, …); the other forms take none.
    #[serde(default)]
    build_rank: Option<usize>,
}

/// How long an express worked out in the Memory Builder Service may take before it is reported as not answered.
const EXPRESS_TIMEOUT_S: u64 = 300;

/// `POST /express`: the address and the cache stay here; the express is worked out in the Memory Builder
/// Service — the one cover planner, the overflow fix, the fill, tokens by the one counter — and its answer is kept
/// in the express cache until the next flush. When the Memory Builder Service is not running, it says so, and what
/// the cache holds is still answered.
pub async fn express(State(app): Sh, Json(body): Json<ExpressBody>) -> Response {
    let t0 = Instant::now();
    let mode = match body.mode.as_deref().unwrap_or("recent") {
        "recent" | "nonlinear" => "recent",
        "uniform" | "linear" => "uniform",
        "rank_target" | "rank-target" => "rank_target",
        other => {
            return err(
                StatusCode::BAD_REQUEST,
                "invalid",
                &format!("mode {other:?} is not uniform, recent or rank_target"),
                json!({}),
            )
        }
    };
    // the rank being built is Rank target's alone; the Memory Builder Service checks it
    let build_rank = if mode == "rank_target" { body.build_rank } else { None };

    let run_id = if !body.run.is_empty() {
        body.run.clone()
    } else if !body.session.is_empty() {
        let Some(store) = &app.store else { return no_store() };
        match store.newest_run(&body.session).await {
            Ok(Some(r)) => r.run_id,
            Ok(None) => {
                return err(
                    StatusCode::NOT_FOUND,
                    "no_run",
                    "that session has no run",
                    json!({ "session": body.session }),
                )
            }
            Err(e) => return store_error(e),
        }
    } else {
        return err(StatusCode::BAD_REQUEST, "invalid", "a run or a session is required", json!({}));
    };

    // the key as before: a window given with only one end runs from the first beat, or to the last
    let window = match (body.start, body.end) {
        (None, None) => None,
        (s, e) => Some((s.unwrap_or(0), e)),
    };
    let key = match build_rank {
        None => format!("{run_id}|{}|{mode}|{:?}", body.budget, window),
        Some(r) => format!("{run_id}|{}|{mode}:{r}|{:?}", body.budget, window),
    };
    if let Some(cached) = app.express_cache.lock().unwrap().get(&key).cloned() {
        return Json(served(cached, "cache", t0)).into_response();
    }

    let ask = json!({ "run": run_id, "budget": body.budget, "mode": mode, "start": body.start, "end": body.end,
                      "build_rank": build_rank });
    let url = format!("{}/express", app.cfg.memory_builder);
    let sent = reqwest::Client::new()
        .post(&url)
        .timeout(std::time::Duration::from_secs(EXPRESS_TIMEOUT_S))
        .json(&ask)
        .send()
        .await;
    let resp = match sent {
        Ok(r) => r,
        Err(e) => {
            return err(
                StatusCode::SERVICE_UNAVAILABLE,
                "memory_builder_down",
                "the Memory Builder Service, where express is worked out, is not answering; only what the express \
                 cache holds can be answered until it is back",
                json!({ "memory_builder": app.cfg.memory_builder, "why": e.to_string(), "cached": app.express_cache.lock().unwrap().len() }),
            )
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let answer: Value = match resp.json().await {
        Ok(v) => v,
        Err(e) => {
            return err(
                StatusCode::BAD_GATEWAY,
                "memory_builder_answer",
                "the Memory Builder Service's answer to an express did not read as JSON",
                json!({ "why": e.to_string() }),
            )
        }
    };
    if !status.is_success() {
        return (status, Json(answer)).into_response();
    }
    app.express_cache.lock().unwrap().insert(key, answer.clone());
    Json(served(answer, "store", t0)).into_response()
}

/// An express answer as served: where it came from and how long this ask took.
fn served(mut answer: Value, from: &str, t0: Instant) -> Value {
    answer["served_from"] = json!(from);
    answer["ms"] = json!(t0.elapsed().as_millis() as u64);
    answer
}

// ---------------------------------------------------------------------------------------------
// A run's blocks
// ---------------------------------------------------------------------------------------------

/// The body of `POST /run/blocks`.
#[derive(Deserialize)]
pub struct RunBlocksBody {
    #[serde(default)]
    run: String,
    #[serde(default)]
    session: String,
    /// `[rank, index]` pairs; none: only the run, its conversation and its beat count are answered.
    #[serde(default)]
    blocks: Vec<(usize, usize)>,
}

/// `POST /run/blocks`: a run's blocks, live — home at the last flush with the Hot Buffer's ready blocks
/// over it, as every read sees them — for the Memory Builder Service, which never opens a table.
///
/// The run is named, or found as the newest run of a session. The headers carry the run (`x-run`), its
/// conversation (`x-session`) and its beat count (`x-n`: the positions holding any beat). The rows, as Arrow, are
/// the blocks asked for that the store holds, in the order asked: `rank`, `index`, `id`, `lo`, `hi`, `text` and
/// `state` — `missed` (it holds no content), `partial` (a tile whose stored span stops short of its place's full
/// span) or `complete`. A block the store does not hold is not in the rows. The reads are the ones express made
/// before: the beats at their positions, the tiles by id.
pub async fn run_blocks(State(app): Sh, Json(body): Json<RunBlocksBody>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    let run_id = if !body.run.is_empty() {
        body.run.clone()
    } else if !body.session.is_empty() {
        match store.newest_run(&body.session).await {
            Ok(Some(r)) => r.run_id,
            Ok(None) => {
                return err(StatusCode::NOT_FOUND, "no_run", "that session has no run", json!({ "session": body.session }))
            }
            Err(e) => return store_error(e),
        }
    } else {
        return err(StatusCode::BAD_REQUEST, "invalid", "a run or a session is required", json!({}));
    };
    let session = match store.run_row(&run_id).await {
        Ok(Some(s)) => s,
        Ok(None) => return err(StatusCode::NOT_FOUND, "no_run", "no run with that id", json!({ "run": run_id })),
        Err(e) => return store_error(e),
    };
    let vis = if app.cfg.mem_resilience {
        store::Visibility::IncludePlaced
    } else {
        store::Visibility::ReadyOnly
    };
    let n = match store.narration_extent_with_visibility(&session, vis).await {
        Ok(e) => if app.cfg.mem_resilience { e.span() } else { e.positions },
        Err(e) => return store_error(e),
    };
    let rows = match read_run_blocks(store, &run_id, &session, &body.blocks, vis).await {
        Ok(r) => r,
        Err(e) => return store_error(e),
    };
    crate::trim_heap().await;
    let mut resp = run_blocks_arrow(&rows);
    for (name, value) in [("x-run", run_id.as_str()), ("x-session", session.as_str()), ("x-n", &n.to_string())] {
        if let Ok(h) = header::HeaderValue::from_str(value) {
            resp.headers_mut().insert(name, h);
        }
    }
    resp
}

/// One row of `POST /run/blocks`.
#[derive(Clone, Debug, PartialEq)]
pub struct RunBlock {
    pub rank: usize,
    pub index: usize,
    pub id: String,
    pub lo: i64,
    pub hi: i64,
    pub text: String,
    pub state: &'static str,
}

/// A block's state from its status and, for a tile, its stored span: `missed`, `partial` or `complete`.
pub fn block_state(rank: usize, index: usize, hi: i64, status: store::Status) -> &'static str {
    if status == store::Status::Missed {
        "missed"
    } else if rank > 0 && hi < ((index + 1) * rank) as i64 - 1 {
        "partial"
    } else {
        "complete"
    }
}

async fn read_run_blocks(
    store: &store::Store,
    run_id: &str,
    session: &str,
    wanted: &[(usize, usize)],
    vis: store::Visibility,
) -> Result<Vec<RunBlock>, store::Error> {
    let seqs: Vec<i64> = wanted.iter().filter(|(r, _)| *r == 0).map(|(_, i)| *i as i64).collect();
    let tile_ids: Vec<String> =
        wanted.iter().filter(|(r, _)| *r > 0).map(|(r, i)| dofm::tile_id(run_id, *r, *i)).collect();
    let beats = store.narration_beats_with_visibility(session, &seqs, vis).await?;
    let mut tiles: HashMap<String, (i64, i64, String, store::Status)> = HashMap::new();
    if !tile_ids.is_empty() {
        if store.is_table_bucket() {
            for b in store::live_blocks_with_visibility(store, &store::BlockScope::BlockIds(tile_ids.clone()), true, vis).await? {
                if let store::Block::Tile(t) = b.block {
                    tiles.insert(t.id.clone(), (t.lo, t.hi, t.text, b.status));
                }
            }
        } else {
            let places: Vec<(i64, i64)> =
                wanted.iter().filter(|(r, _)| *r > 0).map(|(r, i)| (*r as i64, *i as i64)).collect();
            for (_, t) in store.tiles_at_with_visibility(run_id, &places, vis).await? {
                tiles.insert(t.row.id.clone(), (t.row.lo, t.row.hi, t.row.text, t.status));
            }
        }
    }
    let mut out = Vec::with_capacity(wanted.len());
    for &(rank, index) in wanted {
        if rank == 0 {
            if let Some(b) = beats.get(&(index as i64)) {
                out.push(RunBlock {
                    rank,
                    index,
                    id: b.row.id.clone(),
                    lo: index as i64,
                    hi: index as i64,
                    text: b.row.text.clone(),
                    state: block_state(0, index, index as i64, b.status),
                });
            }
        } else {
            let id = dofm::tile_id(run_id, rank, index);
            if let Some((lo, hi, text, status)) = tiles.get(&id) {
                out.push(RunBlock { rank, index, id, lo: *lo, hi: *hi, text: text.clone(), state: block_state(rank, index, *hi, *status) });
            }
        }
    }
    Ok(out)
}

fn run_blocks_arrow(rows: &[RunBlock]) -> Response {
    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    let schema = std::sync::Arc::new(Schema::new(vec![
        Field::new("rank", DataType::Int64, false),
        Field::new("index", DataType::Int64, false),
        Field::new("id", DataType::Utf8, false),
        Field::new("lo", DataType::Int64, false),
        Field::new("hi", DataType::Int64, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("state", DataType::Utf8, false),
    ]));
    let cols: Vec<ArrayRef> = vec![
        std::sync::Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.rank as i64))),
        std::sync::Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.index as i64))),
        std::sync::Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.id.as_str()))),
        std::sync::Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.lo))),
        std::sync::Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.hi))),
        std::sync::Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.text.as_str()))),
        std::sync::Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.state))),
    ];
    match RecordBatch::try_new(schema.clone(), cols) {
        Ok(batch) => arrow_response(&schema, &[batch], None),
        Err(e) => store_error(e),
    }
}

// ---------------------------------------------------------------------------------------------
// Maintenance
// ---------------------------------------------------------------------------------------------

/// `POST /maintain`: one maintenance pass now — the flush, the express cache cleared, the worker told
/// when rows landed, the ancestors' rebuilds queued — and its report, in full.
pub async fn maintain_now(State(app): Sh) -> Response {
    match crate::maintain::maintain_with(&app).await {
        Ok((r, a)) => Json(crate::maintain::report_json(&r, &a)).into_response(),
        Err(store::Error::Config(m)) => err(StatusCode::CONFLICT, "not_a_table_bucket", &m, json!({})),
        Err(e) => store_error(e),
    }
}

fn start_blocked_response(blocked: crate::pass::StartBlocked) -> Response {
    match blocked {
        crate::pass::StartBlocked::AlreadyRunning { kind, started } => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": "already_running",
                "code": "already_running",
                "message": format!("a memory {kind} is already running"),
                "started": started,
                "detail": { "kind": kind, "started": started },
            })),
        )
            .into_response(),
        crate::pass::StartBlocked::Cooldown { retry_after_s } => (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({
                "error": "cooldown",
                "code": "cooldown",
                "retry_after_seconds": retry_after_s,
                "message": format!("wait {retry_after_s}s before starting another run"),
                "detail": { "retry_after_s": retry_after_s, "retry_after_seconds": retry_after_s },
            })),
        )
            .into_response(),
    }
}

/// `POST /pass/run`: trigger a non-blocking full memory build pass in the background.
pub async fn pass_run(State(app): Sh) -> Response {
    if app.store.is_none() {
        return no_store();
    }
    let has_summarizer = crate::pass::model_configured(&app.settings, "models.narrator")
        || crate::pass::model_configured(&app.settings, "models.summarizer");
    let has_embedder = crate::pass::model_configured(&app.settings, "models.embedder");
    if !has_summarizer && !has_embedder {
        return err(
            StatusCode::CONFLICT,
            "no_models_configured",
            "no summarizer or embedder model is configured",
            json!({}),
        );
    }
    let distil = app.cfg.overrides.pass_distil != Some(false) && has_summarizer;
    if distil && app.queue.distiller.must_wait() {
        return err(
            StatusCode::SERVICE_UNAVAILABLE,
            "distiller_not_connected",
            "memory builder is not connected",
            json!({ "mode": app.queue.distiller.mode() }),
        );
    }
    let guard = match app.pass.try_start("pass", true) {
        Ok(g) => g,
        Err(blocked) => return start_blocked_response(blocked),
    };
    let started = guard.started().to_string();
    let a = app.clone();
    tokio::spawn(async move {
        let report = crate::pass::run(&a, distil).await;
        crate::pass::append(&a, &report);
        let err = crate::pass::report_error(&report);
        guard.finish(err.is_none(), err);
    });
    (
        StatusCode::ACCEPTED,
        Json(json!({
            "ok": true,
            "kind": "pass",
            "status": "running",
            "started": started,
            "distil": distil,
        })),
    )
        .into_response()
}

/// `POST /cleanup/run`: trigger a non-blocking maintenance and cleanup pass in the background.
/// Requires loopback peer + `Authorization: Bearer <settings-key>`.
pub async fn cleanup_run(
    State(app): Sh,
    peer: Option<ConnectInfo<std::net::SocketAddr>>,
    headers: axum::http::HeaderMap,
) -> Response {
    let peer = peer.map(|ConnectInfo(a)| a);
    if !settings_write_allowed(peer) {
        return err(
            StatusCode::FORBIDDEN,
            "local_only",
            "cleanup may only be triggered from this machine (a loopback address)",
            json!({ "from": peer.map(|a| a.ip().to_string()) }),
        );
    }
    if !crate::guard::bearer_matches(&headers, &app.settings_secret) {
        return err(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "cleanup requires the Datalake launch secret (Authorization: Bearer <settings-key>)",
            json!({}),
        );
    }
    let Some(store) = &app.store else { return no_store() };
    if !store.is_table_bucket() {
        return err(
            StatusCode::CONFLICT,
            "not_a_table_bucket",
            "cleanup requires a table bucket",
            json!({}),
        );
    }
    let guard = match app.pass.try_start("cleanup", true) {
        Ok(g) => g,
        Err(blocked) => return start_blocked_response(blocked),
    };
    let started = guard.started().to_string();
    let has_summarizer = crate::pass::model_configured(&app.settings, "models.narrator")
        || crate::pass::model_configured(&app.settings, "models.summarizer");
    let run_night = has_summarizer && !app.queue.distiller.must_wait();
    let a = app.clone();
    tokio::spawn(async move {
        let (_report, err) = crate::pass::run_cleanup(&a, run_night).await;
        guard.finish(err.is_none(), err);
    });
    (
        StatusCode::ACCEPTED,
        Json(json!({
            "ok": true,
            "kind": "cleanup",
            "status": "running",
            "started": started,
        })),
    )
        .into_response()
}

/// `GET /backup/status`: instant non-blocking (`< 1 ms`) cached backup status, loopback-only.
pub async fn backup_status(
    State(app): Sh,
    peer: Option<ConnectInfo<std::net::SocketAddr>>,
) -> Response {
    let peer = peer.map(|ConnectInfo(a)| a);
    if !settings_write_allowed(peer) {
        return err(
            StatusCode::FORBIDDEN,
            "local_only",
            "backup status is restricted to this machine (a loopback address)",
            json!({ "from": peer.map(|a| a.ip().to_string()) }),
        );
    }
    Json(app.backup.status_json(&app.settings, &app.cfg)).into_response()
}

/// `POST /backup/run`: trigger a non-blocking verified backup to the validated saved `backup.destination`.
/// Enforces loopback IP + `Authorization: Bearer <settings-key>` + `Content-Type: application/json` + `{}` body only.
pub async fn backup_run(
    State(app): Sh,
    peer: Option<ConnectInfo<std::net::SocketAddr>>,
    headers: axum::http::HeaderMap,
    body: Bytes,
) -> Response {
    let peer = peer.map(|ConnectInfo(a)| a);
    if !settings_write_allowed(peer) {
        return err(
            StatusCode::FORBIDDEN,
            "local_only",
            "backups may only be triggered from this machine (a loopback address)",
            json!({ "from": peer.map(|a| a.ip().to_string()) }),
        );
    }
    if !crate::guard::bearer_matches(&headers, &app.settings_secret) {
        return err(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "backup triggers require the Datalake launch secret (Authorization: Bearer <settings-key>)",
            json!({}),
        );
    }
    let ct_ok = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|raw| raw.split(';').next().unwrap_or("").trim().to_ascii_lowercase())
        .is_some_and(|ct| ct == "application/json" || ct.ends_with("+json"));
    if !ct_ok {
        return err(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_content_type",
            "POST /backup/run requires Content-Type: application/json",
            json!({}),
        );
    }
    // Accept `{}` only (no ad-hoc destination override).
    if !body.is_empty() {
        match serde_json::from_slice::<Value>(&body) {
            Ok(Value::Object(m)) if m.is_empty() => {}
            _ => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": "invalid_body",
                        "code": "invalid_body",
                        "message": "POST /backup/run accepts an empty JSON object {} only; configure backup.destination via Settings first",
                    })),
                )
                    .into_response();
            }
        }
    }

    let Some(store) = &app.store else { return no_store() };
    if !store.is_table_bucket() {
        return err(
            StatusCode::CONFLICT,
            "not_a_table_bucket",
            "backup requires a table bucket",
            json!({}),
        );
    }

    let Some(dest_str) = app
        .settings
        .value("backup.destination")
        .and_then(|v| v.as_str().map(String::from))
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": "no_destination",
                "code": "no_destination",
                "message": crate::backup::BackupErrorCode::NoDestination.message(),
            })),
        )
            .into_response();
    };

    let path_ctx = crate::backup::PathContext::from_env(
        Some(app.cfg.state_dir.clone()),
        Some(app.cfg.spike_dir.clone()),
        None,
    );
    let dest = match crate::backup::validate_destination(&dest_str, &path_ctx) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": e.code.as_str(),
                    "code": e.code.as_str(),
                    "message": e.message,
                })),
            )
                .into_response();
        }
    };

    let guard = match app.backup.try_start(true) {
        Ok(g) => g,
        Err(crate::backup::BackupStartBlocked::AlreadyRunning { started }) => {
            return (
                StatusCode::CONFLICT,
                Json(json!({
                    "error": "already_running",
                    "code": "already_running",
                    "started": started,
                    "message": crate::backup::BackupErrorCode::AlreadyRunning.message(),
                })),
            )
                .into_response();
        }
        Err(crate::backup::BackupStartBlocked::Cooldown { retry_after_seconds }) => {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": "cooldown",
                    "code": "cooldown",
                    "retry_after_seconds": retry_after_seconds,
                    "message": format!("Wait {retry_after_seconds} seconds before starting another backup."),
                })),
            )
                .into_response();
        }
    };

    let started = guard.started().to_string();
    crate::backup::spawn_backup(app.clone(), guard, dest);
    (
        StatusCode::ACCEPTED,
        Json(json!({
            "ok": true,
            "status": "running",
            "started": started,
            "destination": dest_str,
        })),
    )
        .into_response()
}

/// `POST /vectorize`: loopback-only Stage 2 primary vector sweep (`DT_FLAG_MEM_RESILIENCE=1`).
pub async fn vectorize_now(
    State(app): Sh,
    peer: Option<ConnectInfo<std::net::SocketAddr>>,
) -> Response {
    if !app.cfg.mem_resilience {
        return err(StatusCode::NOT_FOUND, "feature_disabled", "DT_FLAG_MEM_RESILIENCE is off", json!({}));
    }
    let peer = peer.map(|ConnectInfo(a)| a);
    if !settings_write_allowed(peer) {
        return err(
            StatusCode::FORBIDDEN,
            "local_only",
            "vectorize may only be invoked from this machine (a loopback address)",
            json!({ "from": peer.map(|a| a.ip().to_string()) }),
        );
    }
    let rep = crate::vectorize::run_live(&app).await;
    if rep.busy {
        return (StatusCode::CONFLICT, Json(rep)).into_response();
    }
    Json(rep).into_response()
}

#[derive(Deserialize)]
pub struct HeldQuery {
    limit: Option<usize>,
}

/// `GET /hot-buffer/held`: loopback-only read-only held-pieces inspection (`DT_FLAG_MEM_RESILIENCE=1`).
pub async fn hot_buffer_held(
    State(app): Sh,
    peer: Option<ConnectInfo<std::net::SocketAddr>>,
    Query(q): Query<HeldQuery>,
) -> Response {
    if !app.cfg.mem_resilience {
        return err(StatusCode::NOT_FOUND, "feature_disabled", "DT_FLAG_MEM_RESILIENCE is off", json!({}));
    }
    let peer = peer.map(|ConnectInfo(a)| a);
    if !settings_write_allowed(peer) {
        return err(
            StatusCode::FORBIDDEN,
            "local_only",
            "hot-buffer inspection is restricted to this machine (a loopback address)",
            json!({ "from": peer.map(|a| a.ip().to_string()) }),
        );
    }
    let Some(store) = &app.store else { return no_store() };
    if !store.is_table_bucket() {
        return err(StatusCode::CONFLICT, "not_a_table_bucket", "a plain store has no Hot Buffer", json!({}));
    }
    let limit = q.limit.unwrap_or(200).clamp(1, 1000);
    match crate::vectorize::held_report(store, &app.cfg.embedding_type, limit).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => store_error(e),
    }
}

// ---------------------------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------------------------

/// The body of `POST /search`.
#[derive(Deserialize)]
pub struct SearchBody {
    question: String,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    k: Option<usize>,
}

/// How many extra candidates a block search over-fetches, to survive the empty tiles.
const OVER_FETCH: usize = 350;

/// `POST /search`.
pub async fn search(State(app): Sh, Json(body): Json<SearchBody>) -> Response {
    let t0 = Instant::now();
    let scope = body.scope.clone().unwrap_or_else(|| "tiles".into());
    if !["tiles", "points", "both"].contains(&scope.as_str()) {
        return err(StatusCode::BAD_REQUEST, "invalid", "scope is tiles, points or both", json!({}));
    }
    let k = body.k.unwrap_or(10).clamp(1, 50);

    if app.cfg.mem_resilience && !app.vector_tables_ready() {
        return err(
            StatusCode::SERVICE_UNAVAILABLE,
            "embedder_not_configured",
            "connect an embedding model before searching memory",
            json!({}),
        );
    }

    // The question is embedded before the store is touched:
    // an unreachable embedder is the first thing a search finds, and the answer is its 502.
    let vector = match app.embedder.embed(vec![body.question.clone()]).await {
        Ok(v) => match v.into_iter().next() {
            Some(v) => v,
            None => return err(StatusCode::BAD_GATEWAY, "embedder_down", "the embedder returned no vector", json!({})),
        },
        Err(e) => {
            return err(
                StatusCode::BAD_GATEWAY,
                "embedder_down",
                &format!("the embedder could not be reached — {e}"),
                json!({ "url": app.embedder.url() }),
            )
        }
    };

    let Some(store) = &app.store else { return no_store() };
    // One search at a time: each is a brute-force scan of a 2,048-wide vector column,
    // and a lone one leaves nothing behind, while four at once held gigabytes between them. The
    // gate is taken after the embedder answers, so only the store's part waits; the heap is trimmed
    // before it is released.
    let _gate = SEARCH_GATE.acquire().await.expect("the search gate is never closed");
    let answer = search_store(&app, store, &scope, k, vector).await;
    crate::trim_heap().await;
    match answer {
        Ok((hits, excluded)) => Json(json!({
            "question": body.question,
            "scope": scope,
            "k": k,
            "hits": hits,
            "excluded_empty": excluded,
            "ms": t0.elapsed().as_millis() as u64,
        }))
        .into_response(),
        Err(r) => r,
    }
}

/// Searches run one at a time; the start-up warm-up takes the same gate.
pub(crate) static SEARCH_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

/// The store's half of a search: the nearest blocks and points, joined and ranked.
async fn search_store(
    app: &App,
    store: &store::Store,
    scope: &str,
    k: usize,
    vector: Vec<f32>,
) -> Result<(Vec<Hit>, usize), Response> {
    let mut hits: Vec<Hit> = Vec::new();
    let mut excluded = 0usize;

    // Through the live reads: the map's column of the embedding task type the question was
    // embedded with, home at the last flush with the buffer's ready instances over it. The distance
    // is the map's, cosine.
    let label = app.cfg.embedding_type.clone();
    if scope == "tiles" || scope == "both" {
        match store.live_nearest_blocks(&label, &vector, k + OVER_FETCH).await {
            Ok(ns) => {
                let ids: Vec<String> = ns.iter().map(|n| n.node_id.clone()).collect();
                let beat_ids: Vec<String> = ids.iter().filter(|i| !i.starts_with("tile:")).cloned().collect();
                let tile_ids: Vec<String> = ids.iter().filter(|i| i.starts_with("tile:")).cloned().collect();
                let beats: HashMap<String, store::BeatRow> = match store.beats_by_ids(&beat_ids).await {
                    Ok(rows) => rows.into_iter().map(|r| (r.id.clone(), r)).collect(),
                    Err(e) => return Err(store_error(e)),
                };
                let tiles: HashMap<String, store::TileRow> = match store.tiles_by_ids(&tile_ids).await {
                    Ok(rows) => rows.into_iter().map(|r| (r.id.clone(), r)).collect(),
                    Err(e) => return Err(store_error(e)),
                };
                // A beat's `run` is the newest run over its narration. The session
                // list answers that in memory, but it is built behind the server and a search can
                // land first, so any session it does not know is asked of the store directly —
                // a handful of ids, never a scan.
                let mut newest: HashMap<String, String> = app
                    .sessions
                    .all()
                    .into_iter()
                    .filter_map(|r| r.runs.first().map(|run| (r.session, run.run_id.clone())))
                    .collect();
                for b in beats.values() {
                    if newest.contains_key(&b.session) {
                        continue;
                    }
                    let run = match store.newest_run(&b.session).await {
                        Ok(Some(r)) => r.run_id,
                        _ => String::new(),
                    };
                    newest.insert(b.session.clone(), run);
                }
                let (h, x) = rank_blocks(&ns, &beats, &tiles, &newest, k);
                hits.extend(h);
                excluded += x;
            }
            Err(e) => return Err(store_error(e)),
        }
    }

    if scope == "points" || scope == "both" {
        match store.live_nearest_points(&label, &vector, k).await {
            Ok(rows) => hits.extend(rank_points(&rows, k)),
            Err(e) => return Err(store_error(e)),
        }
    }

    Ok((hits, excluded))
}

// ---------------------------------------------------------------------------------------------
// Blocks, points, documents
// ---------------------------------------------------------------------------------------------

/// `?id=` for the two endpoints whose ids carry a slash.
#[derive(Deserialize)]
pub struct IdQuery {
    id: String,
}

/// `GET /block?id=`.
pub async fn get_block(State(app): Sh, Query(mut q): Query<IdQuery>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    // A beat id in today's shape (`narr:<session>/<fp>/<seq>`) still finds its beat on a table bucket, where
    // beats are named by position: a legacy beat link still resolves under the new id.
    if store.is_table_bucket() {
        q.id = store::moving::rename_block(&q.id);
    }
    let vis = if app.cfg.mem_resilience {
        store::Visibility::IncludePlaced
    } else {
        store::Visibility::ReadyOnly
    };
    let (kind, session, run, rank, seq, lo, hi, text, ts) = if q.id.starts_with("tile:") {
        match store.tile_by_id_with_visibility(&q.id, vis).await {
            Ok(Some(t)) => ("tile", t.session, t.run_id, t.rank, t.seq, t.lo, t.hi, t.text, t.ts),
            Ok(None) => return not_found_block(&q.id),
            Err(e) => return store_error(e),
        }
    } else {
        match store.beat_by_id_with_visibility(&q.id, vis).await {
            Ok(Some(b)) => ("beat", b.session, String::new(), 0, b.seq, b.seq, b.seq, b.text, b.ts),
            Ok(None) => return not_found_block(&q.id),
            Err(e) => return store_error(e),
        }
    };
    let edges = app.block_edges(&q.id, &session).await;
    Json(json!({
        "id": q.id, "kind": kind, "run": run, "session": session, "rank": rank, "seq": seq,
        "lo": lo, "hi": hi, "text": text, "ts": ts, "edges": edges,
    }))
    .into_response()
}

fn not_found_block(id: &str) -> Response {
    err(StatusCode::NOT_FOUND, "no_block", "no block with that id", json!({ "id": id }))
}

/// `GET /point?id=`.
pub async fn get_point(State(app): Sh, Query(mut q): Query<IdQuery>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    if store.is_table_bucket() {
        q.id = store::moving::rename_node(&q.id);
    }
    let node = match store.node_by_id(&q.id).await {
        Ok(Some(n)) => n,
        Ok(None) => return err(StatusCode::NOT_FOUND, "no_point", "no node with that id", json!({ "id": q.id })),
        Err(e) => return store_error(e),
    };
    let out = store.edges_from(&q.id).await.unwrap_or_default();
    let into = store.edges_to(&q.id).await.unwrap_or_default();
    let edges_out = app.edge_rows(&out, true).await;
    let edges_in = app.edge_rows(&into, false).await;
    Json(json!({
        "id": node.id, "category": node.category, "title": node.title, "text": node.text,
        "project": node.project, "ts_first": node.ts_first, "ts_last": node.ts_last,
        "minted_by": point_minted_by(&node), "edges_out": edges_out, "edges_in": edges_in,
    }))
    .into_response()
}

/// The run that minted a node, from its `meta` JSON, or `""`.
/// The run that minted a node: its `run_id` column for a point; a block
/// node's `run_id` is its block's run, which is not a minting, so a block reads `meta` as before (none).
pub fn point_minted_by(n: &store::NodeRow) -> String {
    match (&n.run_id, &n.block_id) {
        (Some(r), None) => r.clone(),
        _ => minted_by(&n.meta),
    }
}

pub fn minted_by(meta: &str) -> String {
    serde_json::from_str::<Value>(meta)
        .ok()
        .and_then(|v| v.get("minted_by").and_then(|m| m.as_str().map(|s| s.to_string())))
        .unwrap_or_default()
}

/// `GET /documents`.
pub async fn documents(State(app): Sh) -> Response {
    let Some(store) = &app.store else { return no_store() };
    let docs = match store.documents().await {
        Ok(d) => d,
        Err(e) => return store_error(e),
    };
    let counts = store.edge_counts_by_src().await.unwrap_or_default();
    let mut out = Vec::with_capacity(docs.len());
    for d in docs {
        let edges = counts.get(&d.id).copied().unwrap_or(0);
        out.push(json!({
            "id": d.id, "title": if d.title.is_empty() { d.id.clone() } else { d.title.clone() },
            "project": d.project, "ts_first": d.ts_first, "ts_last": d.ts_last,
            "read_under": recipe_of(&d.meta), "edges": edges,
        }));
    }
    Json(json!({ "documents": out })).into_response()
}

fn recipe_of(meta: &str) -> String {
    serde_json::from_str::<Value>(meta)
        .ok()
        .and_then(|v| v.get("recipe").and_then(|m| m.as_str().map(|s| s.to_string())))
        .unwrap_or_default()
}

/// `GET /document?id=`.
pub async fn get_document(State(app): Sh, Query(q): Query<IdQuery>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    let node = match store.node_by_id(&q.id).await {
        Ok(Some(n)) => n,
        Ok(None) => return err(StatusCode::NOT_FOUND, "no_document", "no document with that id", json!({ "id": q.id })),
        Err(e) => return store_error(e),
    };
    let out = store.edges_from(&q.id).await.unwrap_or_default();
    let rows = app.edge_rows(&out, true).await;
    let mut by_relation: HashMap<String, Vec<Value>> = HashMap::new();
    for r in rows {
        let rel = r.get("relation").and_then(|v| v.as_str()).unwrap_or("").to_string();
        by_relation.entry(rel).or_default().push(r);
    }
    Json(json!({
        "id": node.id, "title": if node.title.is_empty() { node.id.clone() } else { node.title.clone() },
        "text": node.text, "project": node.project, "ts_first": node.ts_first, "ts_last": node.ts_last,
        "read_under": recipe_of(&node.meta), "edges_out": by_relation,
    }))
    .into_response()
}

// ---------------------------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------------------------

/// The filters `GET /sessions` takes.
#[derive(Deserialize)]
pub struct SessionsQuery {
    limit: Option<usize>,
    offset: Option<usize>,
    source: Option<String>,
    q: Option<String>,
}

/// `GET /sessions`.
pub async fn sessions(State(app): Sh, Query(sq): Query<SessionsQuery>) -> Response {
    let all = app.sessions.all();
    let needle = sq.q.unwrap_or_default().to_lowercase();
    let filtered: Vec<&crate::sessions::SessionRow> = all
        .iter()
        .filter(|r| sq.source.as_ref().is_none_or(|s| &r.source == s))
        .filter(|r| {
            needle.is_empty()
                || r.title.to_lowercase().contains(&needle)
                || r.session.to_lowercase().contains(&needle)
        })
        .collect();
    let total = filtered.len();
    let offset = sq.offset.unwrap_or(0);
    let limit = sq.limit.unwrap_or(100).min(1000);
    let page: Vec<&crate::sessions::SessionRow> = filtered.into_iter().skip(offset).take(limit).collect();
    Json(json!({ "total": total, "sessions": page, "ready": app.sessions.ready() })).into_response()
}

/// `GET /sessions/:session`.
pub async fn session(State(app): Sh, Path(session): Path<String>) -> Response {
    let Some(row) = app.sessions.get(&session) else {
        return err(StatusCode::NOT_FOUND, "no_session", "no session of that id", json!({ "session": session }));
    };
    let chain = app.effective_chain(&session).await.unwrap_or_else(|_| vec![intake::h0()]);
    let mut v = serde_json::to_value(&row).unwrap_or(json!({}));
    v["cursor"] = json!(Cursor {
        count: chain.len() - 1,
        hash: chain.last().cloned().unwrap_or_else(intake::h0)
    });
    Json(v).into_response()
}

/// The paging `GET /sessions/:session/messages` takes.
#[derive(Deserialize)]
pub struct PageQuery {
    offset: Option<usize>,
    limit: Option<usize>,
}

/// `GET /sessions/:session/messages`.
pub async fn messages(State(app): Sh, Path(session): Path<String>, Query(p): Query<PageQuery>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    let offset = p.offset.unwrap_or(0);
    let limit = p.limit.unwrap_or(50).min(500);
    let total = store.raw_count(&session).await.unwrap_or(0);
    match store.raw_page(&session, offset, limit).await {
        Ok(rows) => Json(json!({ "total": total, "offset": offset, "limit": limit, "rows": rows })).into_response(),
        Err(e) => store_error(e),
    }
}

/// The picker `GET /sessions/:session/tiles` takes.
#[derive(Deserialize)]
pub struct TilesQuery {
    run: Option<String>,
    rank: Option<i64>,
    /// Rank 0 only: the first beat position listed (default 0).
    from: Option<i64>,
    /// Rank 0 only: the position after the last listed (default 200).
    to: Option<i64>,
}

/// `GET /sessions/:session/tiles`.
pub async fn tiles(State(app): Sh, Path(session): Path<String>, Query(t): Query<TilesQuery>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    let row = app.sessions.get(&session);
    let run_info = match (&t.run, &row) {
        (Some(r), Some(row)) => row.runs.iter().find(|x| &x.run_id == r).cloned(),
        (None, Some(row)) => row.runs.first().cloned(),
        _ => None,
    };
    let Some(run_info) = run_info else {
        return err(StatusCode::NOT_FOUND, "no_run", "that session has no run", json!({ "session": session }));
    };
    let rank = t.rank.unwrap_or(0);
    // The picker offers `raw`, then every rank the run has: rank 0 is its beats, which live in
    // `session_cache` and so are not in the tile counts.
    let mut ranks: Vec<Value> = vec![json!({ "rank": 0, "count": run_info.beats })];
    ranks.extend(
        run_info
            .ranks
            .iter()
            .filter(|r| r.rank > 0)
            .map(|r| json!({ "rank": r.rank, "count": r.count })),
    );

    let mut blocks: Vec<Value> = Vec::new();
    if rank == 0 {
        // One narration beat per position, whatever made it, each the row that fills it; positions
        // `from..to`, 0..200 when neither is given.
        let (from, to) = (t.from.unwrap_or(0), t.to.unwrap_or(200));
        if from < 0 || to < from {
            return err(
                StatusCode::BAD_REQUEST,
                "invalid",
                "from and to are beat positions, 0 <= from <= to",
                json!({ "from": from, "to": to }),
            );
        }
        let vis = if app.cfg.mem_resilience {
            store::Visibility::IncludePlaced
        } else {
            store::Visibility::ReadyOnly
        };
        match store.narration_beats_over_with_visibility(&session, from, to, vis).await {
            Ok(beats) => {
                let rows: Vec<store::BeatRow> = beats.into_iter().map(|b| b.row).collect();
                let ids: Vec<String> = rows.iter().map(|b| b.id.clone()).collect();
                let mut edges = app.block_edges_many(&ids, &session).await;
                for b in rows {
                    let e = edges.remove(&b.id).unwrap_or_default();
                    blocks.push(json!({
                        "id": b.id, "text": b.text, "ts": b.ts, "rank": 0, "seq": b.seq,
                        "lo": b.seq, "hi": b.seq, "first_seq": b.first_seq, "last_seq": b.last_seq,
                        "edges": e,
                    }));
                }
            }
            Err(e) => return store_error(e),
        }
    } else {
        let vis = if app.cfg.mem_resilience {
            store::Visibility::IncludePlaced
        } else {
            store::Visibility::ReadyOnly
        };
        match store.tiles_of_run_with_visibility(&run_info.run_id, rank, vis).await {
            Ok(rows) => {
                let ids: Vec<String> = rows.iter().map(|t| t.id.clone()).collect();
                let mut edges = app.block_edges_many(&ids, &session).await;
                for t in rows {
                    let e = edges.remove(&t.id).unwrap_or_default();
                    blocks.push(json!({
                        "id": t.id, "text": t.text, "ts": t.ts, "rank": t.rank, "seq": t.seq,
                        "lo": t.lo, "hi": t.hi, "edges": e,
                    }));
                }
            }
            Err(e) => return store_error(e),
        }
    }
    Json(json!({
        "run": run_info.run_id, "rank": rank, "ranks": ranks, "beats": run_info.beats, "tiles": blocks
    }))
    .into_response()
}

/// The query `GET /sessions/:session/beat` takes.
#[derive(Deserialize)]
pub struct BeatQuery {
    run: Option<String>,
    seq: Option<i64>,
}

/// One beat's place: its position and the messages it covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BeatSpan {
    /// The beat's position (its index, the unit the pyramid and READ count in).
    pub beat: i64,
    /// The first message it covers.
    pub first_seq: i64,
    /// The last message it covers.
    pub last_seq: i64,
}

/// Why no beat holds a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoBeat {
    /// The session has no beats yet.
    NoBeats,
    /// The message is past the newest beat, which ends at this message.
    NotNarrated(i64),
    /// The message falls between two beats' ranges: the beat before the gap (none: the message is before the
    /// first beat) and the beat after it.
    NotCovered { before: Option<BeatSpan>, after: Option<BeatSpan> },
}

/// How many positions the first read of one probe of [`beat_of_message`] covers; it doubles while it finds none.
const BEAT_PROBE: i64 = 8;

/// What the session row says of its beats: how many positions hold one, the exclusive span (`max_seq + 1`),
/// and the last message any covers.
#[derive(Clone, Copy, Debug)]
pub struct BeatCount {
    /// Positions holding a beat (`SessionRow::beats_present`, or `SessionRow::beats` when flag OFF).
    pub positions: i64,
    /// Exclusive beat-position span (`max_seq + 1`) so gapped sessions probe the newest beat directly.
    pub span: i64,
    /// The last message any beat covers (`SessionRow::narrated_to`), -1 for none.
    pub narrated_to: i64,
}

/// The beat whose `first_seq <= n <= last_seq`, read a few positions at a time (`read(lo, hi)` = the beats at
/// positions `lo..hi`, in order): the newest beat first, from the counted end forward in doubling reads (positions
/// can be missing, so the newest sits at or past `span - 1`), then a binary search over the positions before
/// it, each probe widened while it finds none.
///
/// What it relies on, as the store holds beats: their message ranges rise with their positions and do not
/// overlap, so the beat at position `p` ends at a message `>= p`. A message between two beats' ranges is covered
/// by none. Past the row's `narrated_to` the answer is "not narrated yet" without a read (the row is counted again
/// after every narrate).
pub async fn beat_of_message<F, Fut, E>(n: i64, count: BeatCount, read: F) -> Result<Result<BeatSpan, NoBeat>, E>
where
    F: Fn(i64, i64) -> Fut,
    Fut: std::future::Future<Output = Result<Vec<BeatSpan>, E>>,
{
    if count.narrated_to < 0 {
        return Ok(Err(NoBeat::NoBeats));
    }
    if n > count.narrated_to {
        return Ok(Err(NoBeat::NotNarrated(count.narrated_to)));
    }
    // The newest beat: start probing at `(span - 1).max(0)` (falls back to `positions` if span == 0).
    let mut newest: Option<BeatSpan> = None;
    let start_bound = if count.span > 0 { count.span } else { count.positions };
    let (mut at, mut width) = ((start_bound - 1).max(0), BEAT_PROBE);
    while at <= count.narrated_to {
        match read(at, at + width).await?.last() {
            Some(b) => {
                newest = Some(*b);
                if b.last_seq >= count.narrated_to {
                    break;
                }
                at = b.beat + 1;
            }
            None => {
                at += width;
                width *= 2;
            }
        }
    }
    let Some(newest) = newest else { return Ok(Err(NoBeat::NoBeats)) };
    if n > newest.last_seq {
        return Ok(Err(NoBeat::NotNarrated(newest.last_seq)));
    }
    if n >= newest.first_seq {
        return Ok(Ok(newest));
    }
    // The positions before it. The nearest beats seen on each side of the message are the gap's neighbours: the
    // search narrows to the positions between them, and the positions it skips hold no beat.
    let (mut before, mut after): (Option<BeatSpan>, Option<BeatSpan>) = (None, Some(newest));
    let (mut lo, mut hi) = (0, newest.beat);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut width = BEAT_PROBE;
        let got = loop {
            let end = (mid + width).min(hi);
            let got = read(mid, end).await?;
            if !got.is_empty() || end == hi {
                break got;
            }
            width *= 2;
        };
        if let Some(b) = got.iter().find(|b| b.first_seq <= n && n <= b.last_seq) {
            return Ok(Ok(*b));
        }
        for b in &got {
            if b.last_seq < n && before.is_none_or(|x| b.beat > x.beat) {
                before = Some(*b);
            }
            if b.first_seq > n && after.is_none_or(|x| b.beat < x.beat) {
                after = Some(*b);
            }
        }
        match (got.first(), got.last()) {
            (Some(f), _) if n < f.first_seq => hi = mid,
            (_, Some(l)) if n > l.last_seq => lo = l.beat + 1,
            (Some(_), Some(_)) => return Ok(Err(NoBeat::NotCovered { before, after })),
            _ => hi = mid,
        }
    }
    Ok(Err(NoBeat::NotCovered { before, after }))
}

/// The answer `GET /sessions/:session/beat` gives, store reads aside: `run` is the chosen run (`None`: the
/// session has none), with its session's beat count.
pub async fn beat_answer<F, Fut, E>(
    session: &str,
    run: Option<(String, BeatCount)>,
    seq: Option<i64>,
    read: F,
) -> Result<(StatusCode, Value), E>
where
    F: Fn(i64, i64) -> Fut,
    Fut: std::future::Future<Output = Result<Vec<BeatSpan>, E>>,
{
    let fail = |status: StatusCode, code: &str, message: String, detail: Value| {
        Ok((status, json!({ "error": code, "message": message, "detail": detail })))
    };
    let Some(n) = seq.filter(|n| *n >= 0) else {
        return fail(StatusCode::BAD_REQUEST, "invalid", "seq is a message number, 0 or more".into(), json!({}));
    };
    let Some((run, count)) = run else {
        return fail(StatusCode::NOT_FOUND, "no_run", "that session has no run".into(), json!({ "session": session }));
    };
    let detail = json!({ "session": session, "run": run, "seq": n });
    Ok(match beat_of_message(n, count, read).await? {
        Ok(b) => (
            StatusCode::OK,
            json!({
                "session": session, "run": run, "seq": n,
                "beat": b.beat, "first_seq": b.first_seq, "last_seq": b.last_seq,
            }),
        ),
        Err(NoBeat::NoBeats) => {
            return fail(StatusCode::NOT_FOUND, "not_narrated", "not narrated yet: the session has no beats".into(), detail)
        }
        Err(NoBeat::NotNarrated(m)) => {
            return fail(StatusCode::NOT_FOUND, "not_narrated", format!("not narrated yet: the newest beat ends at message {m}"), detail)
        }
        Err(NoBeat::NotCovered { before, after }) => {
            let mut body = json!({ "error": "not_covered", "message": format!("no beat covers message {n}"), "detail": detail });
            if let Some(b) = before {
                body["beat_before"] = json!(b.beat);
                body["beat_before_last_seq"] = json!(b.last_seq);
            }
            if let Some(a) = after {
                body["beat_after"] = json!(a.beat);
                body["beat_after_first_seq"] = json!(a.first_seq);
            }
            (StatusCode::NOT_FOUND, body)
        }
    })
}

/// `GET /sessions/:session/beat?seq=N`: the beat of a message (read only).
pub async fn beat(State(app): Sh, Path(session): Path<String>, Query(q): Query<BeatQuery>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    let row = app.sessions.get(&session);
    let run = row.as_ref().and_then(|row| {
        let positions = row.beats_present.unwrap_or(row.beats) as i64;
        let span = row.beats as i64;
        let count = BeatCount { positions, span, narrated_to: row.narrated_to };
        match &q.run {
            Some(r) => row.runs.iter().find(|x| &x.run_id == r),
            None => row.runs.first(),
        }
        .map(|x| (x.run_id.clone(), count))
    });
    let vis = if app.cfg.mem_resilience {
        store::Visibility::IncludePlaced
    } else {
        store::Visibility::ReadyOnly
    };
    let read = |lo: i64, hi: i64| {
        let session = session.clone();
        async move {
            let beats = store.narration_beats_over_with_visibility(&session, lo, hi, vis).await?;
            Ok::<_, store::Error>(
                beats
                    .into_iter()
                    .map(|b| BeatSpan { beat: b.row.seq, first_seq: b.row.first_seq, last_seq: b.row.last_seq })
                    .collect(),
            )
        }
    };
    match beat_answer(&session, run, q.seq, read).await {
        Ok((status, v)) => (status, Json(v)).into_response(),
        Err(e) => store_error(e),
    }
}

// ---------------------------------------------------------------------------------------------
// Tables and views
// ---------------------------------------------------------------------------------------------

/// `GET /tables`.
pub async fn tables(State(app): Sh, Query(p): Query<StoreParam>) -> Response {
    if let Some(name) = p.store.filter(|n| !n.is_empty()) {
        return picked_tables(&app, &name).await;
    }
    let Some(store) = &app.store else { return Json(json!({ "tables": [] })).into_response() };
    match store.table_stats().await {
        Ok(t) => Json(json!({ "tables": t })).into_response(),
        Err(e) => store_error(e),
    }
}

/// What `GET /table/:name` takes.
#[derive(Deserialize)]
pub struct TableQuery {
    /// A stores-file entry to read instead of the service's own store (the store picker).
    store: Option<String>,
    r#where: Option<String>,
    order_by: Option<String>,
    dir: Option<String>,
    limit: Option<usize>,
    offset: Option<usize>,
}

/// `GET /table/:name`.
pub async fn table(State(app): Sh, Path(name): Path<String>, Query(t): Query<TableQuery>) -> Response {
    if let Some(chosen) = t.store.clone().filter(|n| !n.is_empty()) {
        return picked_table(&app, &chosen, &name, &t).await;
    }
    let Some(store) = &app.store else { return no_store() };
    // Ask the store, never a constant: the inspector opens any table the store holds.
    match store.listed_tables().await {
        Ok(names) if names.iter().any(|n| n == &name) => {}
        Ok(_) => {
            return err(StatusCode::NOT_FOUND, "no_table", "no table of that name",
                       json!({ "table": name }))
        }
        Err(e) => return err(StatusCode::BAD_GATEWAY, "store", &e.to_string(), json!({})),
    }
    let limit = t.limit.unwrap_or(25).min(500);
    let offset = t.offset.unwrap_or(0);
    let desc = t.dir.as_deref() == Some("desc");
    match store
        .table_page(&name, t.r#where.as_deref().unwrap_or(""), t.order_by.as_deref().unwrap_or(""), desc, limit, offset)
        .await
    {
        Ok(page) => Json(serde_json::to_value(page).unwrap_or(json!({}))).into_response(),
        Err(e) => err(
            StatusCode::BAD_REQUEST,
            "bad_where",
            &e.to_string(),
            json!({ "where": t.r#where.unwrap_or_default() }),
        ),
    }
}

// ---------------------------------------------------------------------------------------------
// The store picker: any store of the stores file, read-only
// ---------------------------------------------------------------------------------------------
//
// The store side is `store::stores` (the entries, their configs, both layouts); these handlers resolve
// the `store` parameter to an entry, check where it points before a byte is sent, open it once, and
// shape JSON. Nothing here writes to a picked store, and no endpoint that writes takes `store`.

/// `?store=` on `GET /tables`.
#[derive(Deserialize)]
pub struct StoreParam {
    store: Option<String>,
}

/// The stores file: `DT_STORES`.
fn stores_file() -> Result<std::path::PathBuf, Response> {
    std::env::var("DT_STORES").map(std::path::PathBuf::from).map_err(|_| {
        err(StatusCode::NOT_FOUND, "no_stores_file", "DT_STORES names no stores file", json!({}))
    })
}

fn read_entries() -> Result<Vec<store::StoreEntry>, Response> {
    let path = stores_file()?;
    store::read_stores(&path).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, "stores_file", &e.to_string(), json!({})))
}

/// Ports reserved for local infrastructure services that no picked store may target.
/// 8333 is allowed only as a plain entry's exact endpoint.
const NEVER: [u16; 15] = [8333, 8888, 9333, 8110, 8111, 8112, 8080, 9101, 23646, 18080, 18333, 18888, 19333, 19101, 33646];

/// Where a picked store may be: a plain entry only at exactly `http://localhost:8333`;
/// a table-bucket entry's endpoint and catalog only on 127.0.0.1 at a port listed in the file
/// `DT_PORTS_FILE` names. Anything else is refused before a byte is sent, naming the entry and the rule.
pub fn entry_allowed(e: &store::StoreEntry, ports_file: Option<&std::path::Path>) -> Result<(), String> {
    let refuse = |rule: String| Err(format!("the store {:?} is refused: {rule}", e.name));
    match e.kind {
        store::StoreKind::Plain => {
            if e.endpoint != "http://localhost:8333" {
                return refuse(format!(
                    "a plain store is read only at http://localhost:8333, and its endpoint is {}",
                    e.endpoint
                ));
            }
            Ok(())
        }
        store::StoreKind::TableBucket => {
            let Some(path) = ports_file else {
                return refuse("DT_PORTS_FILE names no ports file, so no table-bucket port is allowed".into());
            };
            let listed: Vec<u16> = std::fs::read_to_string(path)
                .unwrap_or_default()
                .lines()
                .filter(|l| !l.trim_start().starts_with('#'))
                .filter_map(|l| l.split_once('='))
                .filter_map(|(_, v)| v.split_whitespace().next().and_then(|p| p.parse().ok()))
                .collect();
            for (what, url) in [("endpoint", &e.endpoint), ("catalog", &e.catalog)] {
                let rest = url.strip_prefix("http://").unwrap_or("");
                let hostport = rest.split('/').next().unwrap_or("");
                let (host, port) = hostport.rsplit_once(':').unwrap_or((hostport, ""));
                let port: Option<u16> = port.parse().ok();
                match port {
                    _ if host != "127.0.0.1" => {
                        return refuse(format!("its {what} {url} is not on 127.0.0.1"));
                    }
                    Some(p) if NEVER.contains(&p) => {
                        return refuse(format!("its {what} {url} is at port {p}, on the never-address list"));
                    }
                    Some(p) if listed.contains(&p) => {}
                    _ => {
                        return refuse(format!("its {what} {url} is not at a port listed in {}", path.display()));
                    }
                }
            }
            Ok(())
        }
    }
}

/// The entry named `name`, checked and opened (once, then kept).
async fn picked(app: &App, name: &str) -> Result<(store::StoreEntry, store::Store), Response> {
    let entries = read_entries()?;
    let Some(entry) = entries.into_iter().find(|e| e.name == name) else {
        return Err(err(StatusCode::NOT_FOUND, "no_store_entry", "no store of that name in the stores file", json!({ "store": name })));
    };
    let ports = std::env::var("DT_PORTS_FILE").ok().map(std::path::PathBuf::from);
    if let Err(rule) = entry_allowed(&entry, ports.as_deref()) {
        return Err(err(StatusCode::FORBIDDEN, "refused_entry", &rule, json!({ "store": name })));
    }
    if let Some(s) = app.picked.lock().unwrap().get(name).cloned() {
        return Ok((entry, s));
    }
    let cfg = entry
        .config()
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, "store_config", &e.to_string(), json!({ "store": name })))?;
    let s = store::Store::open(&cfg)
        .await
        .map_err(|e| err(StatusCode::BAD_GATEWAY, "store", &e.to_string(), json!({ "store": name })))?;
    app.picked.lock().unwrap().insert(name.to_string(), s.clone());
    Ok((entry, s))
}

/// Whether an entry is the service's own store: the same endpoint, bucket and namespace.
fn owned(app: &App, e: &store::StoreEntry) -> bool {
    app.store.is_some()
        && store::StoreConfig::from_env()
            .map(|c| c.endpoint == e.endpoint && c.bucket == e.bucket && c.namespace == e.namespace)
            .unwrap_or(false)
}

/// `GET /stores`: the stores file's entries, in its order; never a key or an env file's path.
pub async fn stores(State(app): Sh) -> Response {
    let entries = match read_entries() {
        Ok(e) => e,
        Err(r) => return r,
    };
    let list: Vec<Value> = entries
        .iter()
        .map(|e| {
            json!({
                "name": e.name,
                "kind": e.kind,
                "endpoint": e.endpoint,
                "bucket": e.bucket,
                "namespace": e.namespace,
                "owned": owned(&app, e),
            })
        })
        .collect();
    Json(json!({ "stores": list })).into_response()
}

async fn picked_tables(app: &App, name: &str) -> Response {
    let (entry, s) = match picked(app, name).await {
        Ok(p) => p,
        Err(r) => return r,
    };
    match store::list_tables(&s, entry.kind).await {
        Ok(t) => Json(json!({ "store": name, "tables": t })).into_response(),
        Err(e) => err(StatusCode::BAD_GATEWAY, "store", &e.to_string(), json!({ "store": name })),
    }
}

async fn picked_table(app: &App, chosen: &str, table: &str, t: &TableQuery) -> Response {
    let (entry, s) = match picked(app, chosen).await {
        Ok(p) => p,
        Err(r) => return r,
    };
    match store::list_tables(&s, entry.kind).await {
        Ok(ts) if ts.iter().any(|x| x.table == table) => {}
        Ok(_) => return err(StatusCode::NOT_FOUND, "no_table", "no table of that name", json!({ "store": chosen, "table": table })),
        Err(e) => return err(StatusCode::BAD_GATEWAY, "store", &e.to_string(), json!({ "store": chosen })),
    }
    let q = store::PageQuery {
        filter: t.r#where.clone().unwrap_or_default(),
        order_by: t.order_by.clone().unwrap_or_default(),
        desc: t.dir.as_deref() == Some("desc"),
        limit: t.limit.unwrap_or(25).min(500),
        offset: t.offset.unwrap_or(0),
    };
    match store::read_page(&s, entry.kind, table, &q).await {
        Ok(page) => {
            let mut v = serde_json::to_value(page).unwrap_or(json!({}));
            v["store"] = json!(chosen);
            Json(v).into_response()
        }
        Err(e) => err(StatusCode::BAD_REQUEST, "bad_where", &e.to_string(), json!({ "where": q.filter, "store": chosen })),
    }
}

/// `GET /views`.
pub async fn get_views(State(app): Sh) -> Response {
    Json(json!({ "views": app.views() })).into_response()
}

/// `PUT /views/:name`.
pub async fn put_view(State(app): Sh, Path(name): Path<String>, Json(body): Json<Value>) -> Response {
    let mut views = app.views();
    views.insert(name, body);
    app.write_views(&views);
    Json(json!({ "views": views })).into_response()
}

/// `DELETE /views/:name`.
pub async fn delete_view(State(app): Sh, Path(name): Path<String>) -> Response {
    let mut views = app.views();
    views.remove(&name);
    app.write_views(&views);
    Json(json!({ "views": views })).into_response()
}

// ---------------------------------------------------------------------------------------------
// Writers
// ---------------------------------------------------------------------------------------------

/// `GET /writers`.
pub async fn writers(State(app): Sh) -> Response {
    let lines = app.intake.requests(20_000);
    let today = queue::now()[..10].to_string();
    let mut by_writer: HashMap<String, Value> = HashMap::new();
    for l in &lines {
        let e = by_writer.entry(l.writer.clone()).or_insert_with(|| {
            json!({ "writer": l.writer, "last_received": "", "requests_today": 0, "messages_today": 0,
                    "bytes_today": 0, "rejected_today": 0, "health": "ok" })
        });
        if e["last_received"].as_str().unwrap_or("") < l.ts.as_str() {
            e["last_received"] = json!(l.ts);
        }
        if l.ts.starts_with(&today) {
            e["requests_today"] = json!(e["requests_today"].as_u64().unwrap_or(0) + 1);
            e["bytes_today"] = json!(e["bytes_today"].as_u64().unwrap_or(0) + l.bytes as u64);
            if l.status == "accepted" {
                e["messages_today"] = json!(e["messages_today"].as_u64().unwrap_or(0) + l.received as u64);
            } else {
                e["rejected_today"] = json!(e["rejected_today"].as_u64().unwrap_or(0) + 1);
            }
        }
    }
    let mut out: Vec<Value> = by_writer.into_values().collect();
    for w in out.iter_mut() {
        let last = w["last_received"].as_str().unwrap_or("").to_string();
        let health = if w["rejected_today"].as_u64().unwrap_or(0) > 0 {
            "rejecting".to_string()
        } else {
            match days_since(&last) {
                Some(d) if d >= 1 => format!("silent {d} days"),
                _ => "ok".to_string(),
            }
        };
        w["health"] = json!(health);
    }
    out.sort_by(|a, b| b["last_received"].as_str().cmp(&a["last_received"].as_str()));
    Json(json!({ "writers": out })).into_response()
}

fn days_since(ts: &str) -> Option<i64> {
    let then = chrono::DateTime::parse_from_rfc3339(ts).ok()?;
    Some((chrono::Utc::now() - then.with_timezone(&chrono::Utc)).num_days())
}

/// `GET /writers/:writer/requests`.
pub async fn writer_requests(State(app): Sh, Path(writer): Path<String>, Query(p): Query<PageQuery>) -> Response {
    let limit = p.limit.unwrap_or(100).min(1000);
    let rows: Vec<Value> = app
        .intake
        .requests(20_000)
        .into_iter()
        .filter(|l| l.writer == writer)
        .take(limit)
        .map(|l| json!({ "ts": l.ts, "session": l.session, "from": l.from, "received": l.received,
                         "status": l.status, "reason": l.reason, "bytes": l.bytes }))
        .collect();
    Json(json!({ "requests": rows })).into_response()
}

// ---------------------------------------------------------------------------------------------
// Assets: the door binary attachments in a transcript come through
// ---------------------------------------------------------------------------------------------

/// `?kind=` on the asset door. Anything else in the query is ignored.
#[derive(Debug, Default, Deserialize)]
pub struct AssetQuery {
    /// What kind of thing the bytes are: `image`, `pdf`, `file`, …
    pub kind: Option<String>,
}

/// `POST /intake/asset?kind=<kind>`.
///
/// The body is the bytes themselves and has **no limit** (the route's layer in [`crate::router`]).
/// They are never held whole in memory on the way in: each chunk is hashed and appended to a spill
/// file under `state/assets/`. Bytes the store already holds, or that already wait, cost nothing more.
/// New bytes wait under `state/assets/pending/` for the hourly save, which writes every waiting asset in
/// ONE write to avoid creating a new table version per uploaded asset. Until
/// then `GET /asset/:sha256` serves them from there, so a post is readable at once.
pub async fn post_asset(
    State(app): Sh,
    Query(q): Query<AssetQuery>,
    headers: axum::http::HeaderMap,
    body: axum::body::Body,
) -> Response {
    use futures::StreamExt;
    use sha2::{Digest, Sha256};
    use tokio::io::AsyncWriteExt;

    let kind = q.kind.unwrap_or_default().trim().to_string();
    if kind.is_empty() {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid",
            "the asset door needs a kind",
            json!({ "reasons": ["kind is missing"] }),
        );
    }
    let mime = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "application/octet-stream".to_string());

    // In: one chunk at a time, hashed and spilled, never gathered, capped at `max_asset_bytes`.
    let max_bytes = app.cfg.max_asset_bytes();
    let path = app.cfg.asset_spill();
    let mut open_opts = tokio::fs::OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    open_opts.mode(0o600);
    let mut file = match open_opts.open(&path).await {
        Ok(f) => f,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, "spill", &e.to_string(), json!({})),
    };
    let mut hasher = Sha256::new();
    let mut byte_len: usize = 0;
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                drop(file);
                let _ = tokio::fs::remove_file(&path).await;
                return err(
                    StatusCode::BAD_REQUEST,
                    "invalid",
                    "the body stopped before it ended",
                    json!({ "reasons": [e.to_string()], "read": byte_len }),
                );
            }
        };
        if byte_len.saturating_add(chunk.len()) > max_bytes {
            drop(file);
            let _ = tokio::fs::remove_file(&path).await;
            return err(
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload_too_large",
                &format!("asset exceeds maximum size of {max_bytes} bytes"),
                json!({ "max_bytes": max_bytes }),
            );
        }
        hasher.update(&chunk);
        byte_len += chunk.len();
        if let Err(e) = file.write_all(&chunk).await {
            drop(file);
            let _ = tokio::fs::remove_file(&path).await;
            return err(StatusCode::INTERNAL_SERVER_ERROR, "spill", &e.to_string(), json!({}));
        }
    }
    if let Err(e) = file.flush().await {
        drop(file);
        let _ = tokio::fs::remove_file(&path).await;
        return err(StatusCode::INTERNAL_SERVER_ERROR, "spill", &e.to_string(), json!({}));
    }
    drop(file);

    if byte_len == 0 {
        let _ = tokio::fs::remove_file(&path).await;
        return err(
            StatusCode::BAD_REQUEST,
            "invalid",
            "the body is empty",
            json!({ "reasons": ["the body is empty"] }),
        );
    }
    let sha256 = hex::encode(hasher.finalize());

    // The store is asked only once the request is known to be a good one: a missing `kind` and an
    // empty body are 400 whether or not the service has a store open.
    let Some(store) = &app.store else {
        let _ = tokio::fs::remove_file(&path).await;
        return no_store();
    };

    // S3-native path (DT_FLAG_S3_ASSETS=1): stream bytes directly to SeaweedFS S3 (`S3_ASSETS_BUCKET`)
    // and queue only tiny metadata JSON for the hourly Lance batch write (zero `.bin` copy on disk).
    if app.cfg.s3_assets {
        let Some(s3) = &app.assets_s3 else {
            let _ = tokio::fs::remove_file(&path).await;
            return err(
                StatusCode::SERVICE_UNAVAILABLE,
                "assets_bucket_unavailable",
                "S3 assets client is not configured",
                json!({ "error": app.assets_bucket_error }),
            );
        };
        if let Some(startup_err) = &app.assets_bucket_error {
            // Re-probe once in case bucket was created after service startup; fail loudly if still unreachable.
            if let Err(e) = s3.check_accessible().await {
                let _ = tokio::fs::remove_file(&path).await;
                return err(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "assets_bucket_unavailable",
                    "S3 assets bucket is unreachable or access denied",
                    json!({ "bucket": s3.bucket(), "startup_error": startup_err, "error": e.to_string() }),
                );
            }
        }

        let key = store::asset_key(&sha256);
        let pending = app.cfg.asset_pending();
        let meta_path = pending.join(format!("{sha256}.json"));
        if let Some(existing) = crate::pending_asset_meta(&app.cfg, &sha256) {
            let _ = tokio::fs::remove_file(&path).await;
            return (
                StatusCode::OK,
                Json(json!({
                    "sha256": sha256, "kind": existing.kind, "mime": existing.mime,
                    "byte_len": existing.byte_len, "s3_key": existing.s3_key, "new": false
                })),
            )
                .into_response();
        }
        match store.asset_meta(&sha256).await {
            Err(e) => {
                let _ = tokio::fs::remove_file(&path).await;
                return store_error(e);
            }
            Ok(Some(held)) => {
                let _ = tokio::fs::remove_file(&path).await;
                return (
                    StatusCode::OK,
                    Json(json!({
                        "sha256": held.sha256, "kind": held.kind, "mime": held.mime,
                        "byte_len": held.byte_len, "s3_key": held.s3_key, "new": false
                    })),
                )
                    .into_response();
            }
            Ok(None) => {}
        }

        // Dedup against S3 directly (heals Lance metadata if a prior upload crashed before pending JSON rename).
        match s3.head(&key).await {
            Err(e) => {
                let _ = tokio::fs::remove_file(&path).await;
                return err(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "assets_s3_error",
                    &e.to_string(),
                    json!({ "bucket": s3.bucket(), "s3_key": key }),
                );
            }
            Ok(Some(_)) => {}
            Ok(None) => {
                if let Err(e) = s3.put_file(&key, &path, byte_len, &mime, &kind, &sha256).await {
                    let _ = tokio::fs::remove_file(&path).await;
                    return err(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "assets_s3_upload_failed",
                        &e.to_string(),
                        json!({ "bucket": s3.bucket(), "s3_key": key }),
                    );
                }
            }
        }

        // Atomic temp+rename of tiny metadata JSON (no `.bin` copy left on disk).
        let kept = async {
            tokio::fs::create_dir_all(&pending).await?;
            let tmp_meta = pending.join(format!("{sha256}.json.tmp.{}", std::process::id()));
            let rec = json!({
                "kind": kind,
                "mime": mime,
                "byte_len": byte_len,
                "s3_key": key,
                "posted": queue::now(),
            });
            tokio::fs::write(&tmp_meta, rec.to_string()).await?;
            tokio::fs::rename(&tmp_meta, &meta_path).await
        }
        .await;
        let _ = tokio::fs::remove_file(&path).await;
        if let Err(e) = kept {
            return err(StatusCode::INTERNAL_SERVER_ERROR, "spill", &e.to_string(), json!({}));
        }
        println!("intake :: asset {sha256} ({byte_len} bytes) uploaded to {}/{key}; metadata waits for hourly save", s3.bucket());
        return (
            StatusCode::CREATED,
            Json(json!({
                "sha256": sha256, "kind": kind, "mime": mime,
                "byte_len": byte_len, "s3_key": key, "new": true
            })),
        )
            .into_response();
    }

    // Legacy inline path (DT_FLAG_S3_ASSETS=0): stage bytes on disk until the hourly save.
    // Held already, or already waiting? Then nothing more is kept.
    let pending = app.cfg.asset_pending();
    let (bin, meta) = (pending.join(format!("{sha256}.bin")), pending.join(format!("{sha256}.json")));
    if meta.exists() && bin.exists() {
        let _ = tokio::fs::remove_file(&path).await;
        return (StatusCode::OK, Json(json!({ "sha256": sha256, "kind": kind, "mime": mime, "byte_len": byte_len, "new": false })))
            .into_response();
    }
    match store.asset_meta(&sha256).await {
        Err(e) => {
            let _ = tokio::fs::remove_file(&path).await;
            return store_error(e);
        }
        Ok(Some(held)) => {
            let _ = tokio::fs::remove_file(&path).await;
            return (
                StatusCode::OK,
                Json(json!({
                    "sha256": held.sha256, "kind": held.kind, "mime": held.mime,
                    "byte_len": held.byte_len, "new": false
                })),
            )
                .into_response();
        }
        Ok(None) => {}
    }

    // New: the bytes wait for the hourly save. The bytes first, then the record that says they are whole.
    let kept = async {
        tokio::fs::create_dir_all(&pending).await?;
        tokio::fs::rename(&path, &bin).await?;
        let rec = json!({ "kind": kind, "mime": mime, "byte_len": byte_len, "posted": queue::now() });
        tokio::fs::write(&meta, rec.to_string()).await
    }
    .await;
    if let Err(e) = kept {
        let _ = tokio::fs::remove_file(&path).await;
        return err(StatusCode::INTERNAL_SERVER_ERROR, "spill", &e.to_string(), json!({}));
    }
    println!("intake :: asset {sha256} ({byte_len} bytes) waits for the hourly save");
    (
        StatusCode::CREATED,
        Json(json!({
            "sha256": sha256, "kind": kind, "mime": mime,
            "byte_len": byte_len, "new": true
        })),
    )
        .into_response()
}

/// Strict allowlist of asset media types permitted to render inline inside a sandboxed CSP.
/// Anything else (including `text/html` and `image/svg+xml`) is forced to `application/octet-stream`
/// with `Content-Disposition: attachment`.
pub(crate) fn safe_inline_asset_mime(raw: &str) -> Option<&'static str> {
    let media = raw.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    match media.as_str() {
        "image/png" => Some("image/png"),
        "image/jpeg" => Some("image/jpeg"),
        "image/gif" => Some("image/gif"),
        "image/webp" => Some("image/webp"),
        "image/avif" => Some("image/avif"),
        "application/pdf" => Some("application/pdf"),
        _ => None,
    }
}

/// Apply defensive response headers to every `/asset/:sha256` response (S3 stream or legacy inline).
pub(crate) fn apply_asset_security_headers(headers: &mut axum::http::HeaderMap, raw_mime: &str, sha256: &str) {
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        header::HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        header::HeaderValue::from_static("default-src 'none'; sandbox"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    if let Some(safe) = safe_inline_asset_mime(raw_mime) {
        headers.insert(header::CONTENT_TYPE, header::HeaderValue::from_static(safe));
        headers.insert(
            header::CONTENT_DISPOSITION,
            header::HeaderValue::from_static("inline"),
        );
    } else {
        headers.insert(
            header::CONTENT_TYPE,
            header::HeaderValue::from_static("application/octet-stream"),
        );
        let disp = format!("attachment; filename=\"{sha256}.bin\"");
        if let Ok(v) = header::HeaderValue::from_str(&disp) {
            headers.insert(header::CONTENT_DISPOSITION, v);
        }
    }
}

/// Stream an S3 object response with hardened security headers and dynamic `X-Asset-S3-URI`.
fn s3_stream_response(
    s3: &store::AssetS3,
    key: &str,
    sha256: &str,
    mime_hint: Option<&str>,
    obj: store::AssetObjectStream,
) -> Response {
    let mime = mime_hint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| obj.content_type.filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| "application/octet-stream".to_string());
    let body = axum::body::Body::from_stream(obj.stream);
    let uri = s3.uri_for(key);
    let mut resp = Response::new(body);
    apply_asset_security_headers(resp.headers_mut(), &mime, sha256);
    if let Ok(v) = header::HeaderValue::from_str(&uri) {
        resp.headers_mut().insert(header::HeaderName::from_static("x-asset-s3-uri"), v);
    }
    resp
}

/// Build a hardened response for legacy pending or inline asset bytes.
fn bytes_asset_response(raw_mime: &str, sha256: &str, bytes: Vec<u8>) -> Response {
    let mut resp = bytes.into_response();
    apply_asset_security_headers(resp.headers_mut(), raw_mime, sha256);
    resp
}

/// `GET /asset/:sha256`: the bytes back, with hardened asset security headers.
///
/// Unconditional reader (works identically whether `DT_FLAG_S3_ASSETS` is ON or OFF):
///   1. Pending JSON (`s3_key` -> stream from S3; else legacy `.bin` pending file).
///   2. Lance `assets` metadata (`s3_key` -> stream from S3; else legacy inline `data` if present).
///   3. Direct S3 fallback (`assets/<sha256>`) when `DT_FLAG_S3_ASSETS=1` to recover from crash windows.
///
/// Singular on purpose. `GET /assets/*` is the GUI's own files, served by the fallback.
pub async fn get_asset(State(app): Sh, Path(sha256): Path<String>) -> Response {
    let id = sha256.trim().to_ascii_lowercase();
    let unknown = || {
        err(
            StatusCode::NOT_FOUND,
            "no_asset",
            "no asset with that id",
            json!({ "sha256": sha256 }),
        )
    };
    if id.len() != 64 || !id.chars().all(|c| c.is_ascii_hexdigit()) {
        return unknown();
    }

    // 1. Instant read-after-write from pending metadata (before hourly Lance metadata flush).
    if let Some(meta) = crate::pending_asset_meta(&app.cfg, &id) {
        if let Some(key) = meta.s3_key.as_deref().filter(|k| !k.is_empty()) {
            if let Some(s3) = &app.assets_s3 {
                match s3.get_stream(key).await {
                    Ok(Some(obj)) => return s3_stream_response(s3, key, &id, Some(&meta.mime), obj),
                    Ok(None) => {}
                    Err(e) => return store_error(e),
                }
            }
        } else if let Some((m, bytes)) = crate::pending_asset(&app.cfg, &id) {
            return bytes_asset_response(&m.mime, &id, bytes);
        }
    }

    let Some(store) = &app.store else { return no_store() };

    // 2. Lance `assets` metadata (`s3_key` -> S3 stream; else legacy inline `data` column if present).
    match store.asset_meta(&id).await {
        Ok(Some(meta)) => {
            if let Some(key) = meta.s3_key.as_deref().filter(|k| !k.is_empty()) {
                let Some(s3) = &app.assets_s3 else {
                    return err(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "assets_bucket_unavailable",
                        "S3 assets client is not configured",
                        json!({ "s3_key": key }),
                    );
                };
                match s3.get_stream(key).await {
                    Ok(Some(obj)) => return s3_stream_response(s3, key, &id, Some(&meta.mime), obj),
                    Ok(None) => return unknown(),
                    Err(e) => return store_error(e),
                }
            }
            // Legacy inline row (s3_key null/empty): read from `assets.data` if the column exists.
            match store.asset_bytes(&id).await {
                Ok(Some((mime, bytes))) => bytes_asset_response(&mime, &id, bytes),
                Ok(None) => unknown(),
                Err(e) => store_error(e),
            }
        }
        Ok(None) => {
            // 3. Crash-recovery fallback: direct S3 object lookup if pending JSON was lost before flush.
            if app.cfg.s3_assets {
                if let Some(s3) = &app.assets_s3 {
                    let key = store::asset_key(&id);
                    match s3.get_stream(&key).await {
                        Ok(Some(obj)) => return s3_stream_response(s3, &key, &id, None, obj),
                        Ok(None) => return unknown(),
                        Err(e) => return store_error(e),
                    }
                }
            }
            unknown()
        }
        Err(e) => store_error(e),
    }
}

#[cfg(test)]
mod store_picker_tests {
    use super::*;

    fn entry(kind: store::StoreKind, endpoint: &str, catalog: &str) -> store::StoreEntry {
        store::StoreEntry {
            name: "e".into(),
            kind,
            endpoint: endpoint.into(),
            bucket: "b".into(),
            namespace: if kind == store::StoreKind::Plain { "lance".into() } else { "vectormap".into() },
            catalog: catalog.into(),
            env_file: "/abs/x.env".into(),
        }
    }

    fn ports() -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("picker-ports-{}.env", std::process::id()));
        std::fs::write(&p, "S3_PORT=27404   # s3\nLANCE_PORT=27405\n# NOTE=8333\n").unwrap();
        p
    }

    #[test]
    fn a_plain_entry_is_read_only_at_localhost_8333() {
        use store::StoreKind::Plain;
        assert!(entry_allowed(&entry(Plain, "http://localhost:8333", ""), None).is_ok());
        for bad in ["http://localhost:8888", "http://localhost:8110", "http://127.0.0.1:8333", "http://localhost:8111", "http://elsewhere:8333"] {
            let e = entry_allowed(&entry(Plain, bad, ""), None).unwrap_err();
            assert!(e.contains("\"e\"") && e.contains(bad) && e.contains("only at http://localhost:8333"), "{e}");
        }
    }

    #[test]
    fn a_table_bucket_entry_is_read_only_on_127_0_0_1_at_a_listed_port() {
        use store::StoreKind::TableBucket;
        let p = ports();
        assert!(entry_allowed(&entry(TableBucket, "http://127.0.0.1:27404", "http://127.0.0.1:27405"), Some(&p)).is_ok());
        let e = entry_allowed(&entry(TableBucket, "http://127.0.0.1:8333", "http://127.0.0.1:27405"), Some(&p)).unwrap_err();
        assert!(e.contains("never-address"), "{e}");
        let e = entry_allowed(&entry(TableBucket, "http://127.0.0.1:27404", "http://127.0.0.1:27499"), Some(&p)).unwrap_err();
        assert!(e.contains("catalog") && e.contains("not at a port listed"), "{e}");
        let e = entry_allowed(&entry(TableBucket, "http://localhost:27404", "http://127.0.0.1:27405"), Some(&p)).unwrap_err();
        assert!(e.contains("not on 127.0.0.1"), "{e}");
        let e = entry_allowed(&entry(TableBucket, "http://127.0.0.1:27404", "http://127.0.0.1:27405"), None).unwrap_err();
        assert!(e.contains("DT_PORTS_FILE"), "{e}");
    }
}

// ---------------------------------------------------------------------------------------------
// The Hot Buffer and the vector map, from memory
// ---------------------------------------------------------------------------------------------

/// Rows as an Arrow stream: what the tools read with `pyarrow.ipc`, schema included even when empty.
fn arrow_response(schema: &arrow_schema::SchemaRef, batches: &[arrow_array::RecordBatch], version: Option<u64>) -> Response {
    let mut buf = Vec::new();
    let written = (|| -> Result<(), arrow_schema::ArrowError> {
        let mut w = arrow_ipc::writer::StreamWriter::try_new(&mut buf, schema)?;
        for b in batches {
            w.write(b)?;
        }
        w.finish()
    })();
    if let Err(e) = written {
        return store_error(e);
    }
    let mut resp = ([(header::CONTENT_TYPE, "application/vnd.apache.arrow.stream")], buf).into_response();
    if let Some(v) = version {
        if let Ok(h) = v.to_string().parse() {
            resp.headers_mut().insert("x-buffer-version", h);
        }
    }
    resp
}

/// `GET /buffer/version`: the Hot Buffer's version, checked against the table now; the cache is brought up
/// to it on the way.
pub async fn buffer_version(State(app): Sh) -> Response {
    let Some(store) = &app.store else { return no_store() };
    match store.buffer_cache().version(store).await {
        Ok(v) => Json(json!({ "version": v, "cache": store.buffer_cache().usage().await })).into_response(),
        Err(e) => store_error(e),
    }
}

/// The body of `POST /buffer/query`.
#[derive(Deserialize)]
pub struct BufferQueryBody {
    #[serde(default)]
    filter: Option<String>,
    #[serde(default)]
    columns: Option<Vec<String>>,
    #[serde(default)]
    limit: Option<usize>,
}

/// `POST /buffer/query`: the Hot Buffer's rows matching `filter` (Lance's SQL), only `columns` when named,
/// at most `limit`, as Arrow, from memory.
pub async fn buffer_query(State(app): Sh, Json(body): Json<BufferQueryBody>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    match store.buffer_cache().query(store, body.filter.as_deref(), body.columns.as_deref(), body.limit).await {
        Ok((v, schema, batches)) => arrow_response(&schema, &batches, Some(v)),
        Err(e) => store_error(e),
    }
}

/// The body of `POST /map/nearest`.
#[derive(Deserialize)]
pub struct MapNearestBody {
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    version: Option<u64>,
    column: String,
    vector: Vec<f32>,
    #[serde(default)]
    filter: Option<String>,
    columns: Vec<String>,
    k: usize,
    #[serde(default)]
    minimum_nprobes: Option<usize>,
}

/// `POST /map/nearest`: the `k` rows nearest `vector` in the map at `version`, by cosine, under `filter` as
/// a prefilter, from the table the service keeps open.
pub async fn map_nearest(State(app): Sh, Json(body): Json<MapNearestBody>) -> Response {
    let Some(store) = &app.store else { return no_store() };
    let table = body.table.as_deref().unwrap_or("node_embedding");
    if table != "node_embedding" {
        return err(StatusCode::BAD_REQUEST, "invalid", "only the map is searched here", json!({ "table": table }));
    }
    let got = app
        .map
        .nearest(store, table, body.version, &body.column, body.vector, body.filter.as_deref(), &body.columns,
                 body.k, body.minimum_nprobes.unwrap_or(20))
        .await;
    match got {
        Ok(batches) if !batches.is_empty() => {
            let schema = batches[0].schema();
            arrow_response(&schema, &batches, None)
        }
        Ok(_) => {
            let fields: Vec<arrow_schema::Field> = body
                .columns
                .iter()
                .map(|c| arrow_schema::Field::new(c, arrow_schema::DataType::Utf8, true))
                .chain(std::iter::once(arrow_schema::Field::new("_distance", arrow_schema::DataType::Float32, true)))
                .collect();
            arrow_response(&std::sync::Arc::new(arrow_schema::Schema::new(fields)), &[], None)
        }
        Err(e) => store_error(e),
    }
}

// ---------------------------------------------------------------------------------------------
// The distillation service's calls
// ---------------------------------------------------------------------------------------------

/// Ends a `/work` stream's connection when the stream is dropped: the distillation service went away.
struct WorkConn {
    queue: std::sync::Arc<crate::queue::Queue>,
    id: u64,
}

impl Drop for WorkConn {
    fn drop(&mut self) {
        self.queue.distiller.disconnect(self.id);
    }
}

/// `GET /work`: a stream, held open, of the jobs for the distillation service — one JSON event per job (`id`,
/// `stage`, `session`, `run`, `cap`). It connects once its models are loaded; a restart is a reconnect.
pub async fn work(State(app): Sh) -> Sse<impl futures::Stream<Item = Result<Event, std::convert::Infallible>>> {
    let (id, rx) = app.queue.distiller.connect();
    let conn = WorkConn { queue: app.queue.clone(), id };
    let mut shut = app.subscribe_shutdown();
    let stream = async_stream::stream! {
        let _conn = conn;
        let mut rx = rx;
        loop {
            tokio::select! {
                biased;
                _ = wait_shutdown(&mut shut) => break,
                job = rx.recv() => match job {
                    Some(job) => yield Ok(Event::default().event("job").data(job)),
                    None => break,
                }
            }
        }
    };
    Sse::new(stream).keep_alive(axum::response::sse::KeepAlive::new().interval(std::time::Duration::from_secs(15)))
}

/// Validate a job path parameter so `..`, path separators, or control characters can never escape `state/jobs/`.
pub(crate) fn valid_job_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b':' | b'_' | b'-'))
}

/// `POST /jobs/:id/progress`: phase, model calls so far, items so far. Kept and shown; a change is written to the
/// job's log. Nothing is timed out on it: progress is what a long step is checked by.
pub async fn job_progress(State(app): Sh, Path(id): Path<String>, Json(body): Json<Value>) -> Response {
    if !valid_job_id(&id) {
        return err(
            StatusCode::BAD_REQUEST,
            "bad_job_id",
            "job id contains disallowed characters",
            json!({ "id": id }),
        );
    }
    let changed = app.queue.distiller.progress(&id, body.clone());
    if changed && !id.starts_with("decide:") {
        let log = app.cfg.job_log(&id);
        crate::queue::append_log(&log, &format!("[progress] {}\n", body));
    }
    Json(json!({ "ok": true })).into_response()
}

/// `POST /jobs/:id/done`: status, the call count and tokens, what it wrote, or the error. The queue's next step
/// (the title after a narration that wrote) stays the store service's decision.
pub async fn job_done(State(app): Sh, Path(id): Path<String>, Json(body): Json<crate::distill::Done>) -> Response {
    if app.queue.distiller.done(&id, body) {
        Json(json!({ "ok": true })).into_response()
    } else {
        err(StatusCode::NOT_FOUND, "no_job_in_hand", "no job of that id is waiting for its end", json!({ "job": id }))
    }
}

// ---------------------------------------------------------------------------------------------
// The store's settings
// ---------------------------------------------------------------------------------------------

fn no_setting(app: &App, key: &str) -> Response {
    let list = app.settings.list_version();
    err(
        StatusCode::NOT_FOUND,
        "no_setting",
        &format!("{key} is not in the store's settings list (version {list})"),
        json!({ "key": key, "list": list }),
    )
}

fn settings_refused(app: &App, key: &str, r: crate::settings::Refused) -> Response {
    use crate::settings::Refused;
    match r {
        Refused::NoSetting => no_setting(app, key),
        Refused::BadValue(why) => err(StatusCode::BAD_REQUEST, "bad_value", &why, json!({ "key": key })),
        Refused::Stale(now) => err(
            StatusCode::CONFLICT,
            "stale",
            &format!("{key} changed after the rev this write was based on; read it again and decide"),
            now,
        ),
        Refused::NotSaved(why) => err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "not_saved",
            &format!("the settings file could not be written; nothing changed ({why})"),
            json!({ "key": key }),
        ),
    }
}

/// A write's body as JSON, so a missing field is a plain `bad_value` rather than axum's own refusal.
fn settings_body(body: &Bytes) -> Result<serde_json::Map<String, Value>, String> {
    if body.is_empty() {
        return Ok(serde_json::Map::new());
    }
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(m)) => Ok(m),
        _ => Err("the body must be a JSON object".to_string()),
    }
}

/// `GET /settings`: every setting in the store's list.
pub async fn get_settings(State(app): Sh) -> Response {
    Json(app.settings.all()).into_response()
}

/// `GET /settings/<key>`.
pub async fn get_setting(State(app): Sh, Path(key): Path<String>) -> Response {
    match app.settings.one(&key) {
        Some(v) => Json(v).into_response(),
        None => no_setting(&app, &key),
    }
}

/// Whether a settings write may come from this caller: only from this machine, a loopback address (127.0.0.0/8,
/// ::1, or 127.x mapped into IPv6). A caller whose address is not known is refused. When `datalake.reachable` is
/// enabled the service binds every interface, so reading settings stays open and changing them stays local-only
/// and authenticated by the owner-only `settings-key` bearer token.
pub fn settings_write_allowed(peer: Option<std::net::SocketAddr>) -> bool {
    match peer.map(|a| a.ip()) {
        Some(std::net::IpAddr::V4(v4)) => v4.is_loopback(),
        Some(std::net::IpAddr::V6(v6)) => v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback()),
        None => false,
    }
}

/// The answer to a settings write from another machine: 403 `settings_local_only`.
fn settings_local_only(key: &str, peer: Option<std::net::SocketAddr>) -> Response {
    err(
        StatusCode::FORBIDDEN,
        "settings_local_only",
        "settings are changed only from this machine (a loopback address); reading them is open to every caller",
        json!({ "key": key, "from": peer.map(|a| a.ip().to_string()) }),
    )
}

/// The answer to a settings write missing or failing the owner-only `settings-key` bearer token: 401 `unauthorized`.
fn settings_unauthorized(key: &str) -> Response {
    err(
        StatusCode::UNAUTHORIZED,
        "unauthorized",
        "settings writes require the Datalake launch secret (Authorization: Bearer <settings-key>)",
        json!({ "key": key }),
    )
}

/// `PUT /settings/<key>`, body `{ value, by, base_rev }`. Loopback + `Authorization: Bearer <settings-key>`.
pub async fn put_setting(
    State(app): Sh,
    peer: Option<ConnectInfo<std::net::SocketAddr>>,
    headers: axum::http::HeaderMap,
    Path(key): Path<String>,
    body: Bytes,
) -> Response {
    let peer = peer.map(|ConnectInfo(a)| a);
    if !settings_write_allowed(peer) {
        return settings_local_only(&key, peer);
    }
    if !crate::guard::bearer_matches(&headers, &app.settings_secret) {
        return settings_unauthorized(&key);
    }
    let b = match settings_body(&body) {
        Ok(b) => b,
        Err(why) => return err(StatusCode::BAD_REQUEST, "bad_value", &why, json!({ "key": key })),
    };
    let Some(value) = b.get("value") else {
        if app.settings.one(&key).is_none() {
            return no_setting(&app, &key);
        }
        return err(
            StatusCode::BAD_REQUEST,
            "bad_value",
            "a write carries value; DELETE puts back the default",
            json!({ "key": key }),
        );
    };

    if !app.settings.is_embedding_key(&key) {
        if key == "backup.destination" && app.store.is_some() {
            let checked = match app.settings.preflight_write(&key, Some(value), b.get("by"), b.get("base_rev")) {
                Ok(c) => c,
                Err(r) => return settings_refused(&app, &key, r),
            };
            if let Some(dest_str) = checked.as_ref().and_then(|v| v.as_str()) {
                let dest_pb = std::path::PathBuf::from(dest_str);
                let store_id = app.backup.store_id().to_string();
                let claim_res = tokio::task::spawn_blocking(move || {
                    crate::backup::claim_destination_for_store(&dest_pb, &store_id)
                })
                .await;
                match claim_res {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({
                                "error": e.code.as_str(),
                                "code": e.code.as_str(),
                                "message": e.message,
                                "detail": { "key": key },
                            })),
                        )
                            .into_response();
                    }
                    Err(_) => {
                        return err(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "backup_failed",
                            "could not verify the backup folder",
                            json!({ "key": key }),
                        );
                    }
                }
            }
        }
        return match app.settings.write(&key, Some(value), b.get("by"), b.get("base_rev")) {
            Ok(v) => {
                if key == "backup.destination" {
                    crate::backup::spawn_destination_probe(app.clone());
                }
                Json(v).into_response()
            }
            Err(r) => settings_refused(&app, &key, r),
        };
    }

    // 1. Validate schema + writer + base_rev CAS BEFORE any network probe or storage mutation.
    if let Err(r) = app.settings.preflight_write(&key, Some(value), b.get("by"), b.get("base_rev")) {
        return settings_refused(&app, &key, r);
    }

    // 2. Resolve target embedding width: explicit width wins; otherwise auto-probe when no fixed
    //    default width is configured or when resilience mode is active.
    let mut effective_value = value.clone();
    let mut target_width: Option<usize> = None;
    if let Some(m) = value.as_object() {
        let protocol = m.get("protocol").and_then(|v| v.as_str()).unwrap_or("");
        if protocol == "embeddings" {
            let explicit_w = m.get("width").and_then(|v| v.as_i64()).filter(|w| (1..=65536).contains(w));
            if let Some(w) = explicit_w {
                target_width = Some(w as usize);
            } else {
                let default_w = app.settings.default_width(&key);
                if default_w.is_none() || app.cfg.mem_resilience {
                    let url = m.get("url").and_then(|v| v.as_str()).unwrap_or("");
                    let model = m.get("model").and_then(|v| v.as_str()).unwrap_or("");
                    let key_env = m.get("key_env").and_then(|v| v.as_str()).unwrap_or("");
                    let resolver = app
                        .task_embedder
                        .as_ref()
                        .map(|te| te.resolver())
                        .unwrap_or_else(crate::search::system_resolver);
                    match crate::search::probe_embedding_width(url, model, key_env, &resolver).await {
                        Ok(dim) => {
                            target_width = Some(dim);
                            if let Some(obj) = effective_value.as_object_mut() {
                                obj.insert("width".into(), json!(dim));
                            }
                        }
                        Err(why) => {
                            return err(
                                StatusCode::BAD_REQUEST,
                                "bad_value",
                                &format!(
                                    "could not auto-detect embedding width ({why}); start the embedding endpoint or pass width explicitly"
                                ),
                                json!({ "key": key }),
                            );
                        }
                    }
                } else if let Some(w) = default_w {
                    target_width = Some(w as usize);
                }
            }
        }
    }

    // 3. Serialize CAS re-check + vector table initialization/re-dimensioning + settings commit
    //    under ONE_AT_A_TIME so no concurrent flush, vectorize, or writer can race.
    let primary_key = format!("models.{}", app.cfg.embedding_type);
    let mut redimensioned = false;
    let mut restored_buffer_rows = 0usize;
    let mut seeded_map_rows = 0usize;

    let response = {
        let _one = crate::maintain::ONE_AT_A_TIME.lock().await;
        let mut _redim_guard: Option<crate::queue::RedimPauseGuard> = None;
        if let Err(r) = app.settings.preflight_write(&key, Some(&effective_value), b.get("by"), b.get("base_rev")) {
            return settings_refused(&app, &key, r);
        }

        if key == primary_key {
            if let Some(new_w) = target_width {
                if let Some(st) = &app.store {
                    if st.is_table_bucket() {
                        let drain_timeout = std::time::Duration::from_millis(
                            std::env::var("DT_REDIM_DRAIN_TIMEOUT_MS")
                                .ok()
                                .and_then(|v| v.trim().parse::<u64>().ok())
                                .filter(|ms| *ms >= 50)
                                .unwrap_or(15_000),
                        );
                        // If a redimension backup file is present from a prior interrupted attempt,
                        // recover or discard it BEFORE reading widths or flushing so neither a
                        // partial drop nor a post-redeclare crash leaves rows stranded or blocks retry.
                        let backup_file = app.cfg.redim_backup_file();
                        if backup_file.exists() {
                            match app.queue.pause_and_drain_for_redim(drain_timeout).await {
                                Ok(guard) => {
                                    _redim_guard = Some(guard);
                                }
                                Err(active) => {
                                    return err(
                                        StatusCode::CONFLICT,
                                        "writers_busy",
                                        &format!(
                                            "cannot recover pending redimension backup while Memory Builder jobs are still running ({}); wait for them to finish and retry",
                                            active.join(", ")
                                        ),
                                        json!({ "key": key, "active_jobs": active }),
                                    );
                                }
                            }
                            match store::recover_redimension_backup(st, &backup_file).await {
                                Ok(replayed) => {
                                    if replayed > 0 {
                                        println!(
                                            "store :: recovered {} hot_buffer row(s) from pending redimension backup before width check",
                                            replayed
                                        );
                                        restored_buffer_rows = restored_buffer_rows.saturating_add(replayed);
                                        app.map.clear().await;
                                        app.express_cache.lock().unwrap().clear();
                                    }
                                }
                                Err(e) => return store_error(e),
                            }
                        }

                        let live_widths = match store::read_embedding_widths(st).await {
                            Ok(w) => w,
                            Err(e) => return store_error(e),
                        };
                        let current_w = live_widths.get(&app.cfg.embedding_type).copied().map(|w| w as usize);
                        if current_w == Some(new_w) {
                            app.vector_tables_ready.store(true, std::sync::atomic::Ordering::SeqCst);
                        } else {
                            // Pause and drain any active Memory Builder / hot_buffer-writing jobs
                            // before flushing, snapshotting, dropping, and recreating vector tables.
                            if _redim_guard.is_none() {
                                match app.queue.pause_and_drain_for_redim(drain_timeout).await {
                                    Ok(guard) => {
                                        _redim_guard = Some(guard);
                                    }
                                    Err(active) => {
                                        return err(
                                            StatusCode::CONFLICT,
                                            "writers_busy",
                                            &format!(
                                                "cannot change embedding width while Memory Builder jobs are still running ({}); wait for them to finish and retry",
                                                active.join(", ")
                                            ),
                                            json!({ "key": key, "active_jobs": active }),
                                        );
                                    }
                                }
                            }
                            // Flush any ready instances to home tables before dropping hot_buffer on W1 -> W2.
                            if current_w.is_some() {
                                if let Err(e) = store::flush(st, &store::FlushOptions::default()).await {
                                    return store_error(e);
                                }
                                app.express_cache.lock().unwrap().clear();
                            }
                            match store::redimension_vector_tables(
                                st,
                                &app.cfg.embedding_type,
                                new_w as i32,
                                &backup_file,
                            )
                            .await
                            {
                                Ok(rep) => {
                                    println!(
                                        "store :: redimensioned [{}] vector tables ({:?} -> {}): restored {} hot_buffer rows, seeded {} map rows",
                                        rep.label, current_w, rep.new_width, rep.restored_buffer_rows, rep.seeded_map_rows
                                    );
                                    redimensioned = true;
                                    restored_buffer_rows = restored_buffer_rows.saturating_add(rep.restored_buffer_rows);
                                    seeded_map_rows = rep.seeded_map_rows;
                                }
                                Err(e) => return store_error(e),
                            }
                            app.map.clear().await;
                            app.vector_tables_ready.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                }
                if let Some(te) = &app.task_embedder {
                    te.set_width(Some(new_w));
                }
            }
        }

        let written = match app.settings.write(&key, Some(&effective_value), b.get("by"), b.get("base_rev")) {
            Ok(v) => v,
            Err(r) => return settings_refused(&app, &key, r),
        };

        // Apply the new embedder binding & width synchronously under ONE_AT_A_TIME so immediate
        // searches see it right away and follow_settings does not double-enqueue a reembed job.
        if key == primary_key {
            let _ = crate::apply_embedder_setting_inner(&app, redimensioned && seeded_map_rows > 0).await;
        }
        Json(written).into_response()
    };

    // Kick Stage 2 vectorization right away when Day-1 held beats are waiting after first connect.
    if app.cfg.mem_resilience && redimensioned && restored_buffer_rows > 0 {
        let a = app.clone();
        tokio::spawn(async move {
            let _ = crate::vectorize::run_live(&a).await;
        });
    }

    response
}

/// `DELETE /settings/<key>`, body `{ by, base_rev }`: back to the default. Loopback + `Authorization: Bearer <settings-key>`.
pub async fn delete_setting(
    State(app): Sh,
    peer: Option<ConnectInfo<std::net::SocketAddr>>,
    headers: axum::http::HeaderMap,
    Path(key): Path<String>,
    body: Bytes,
) -> Response {
    let peer = peer.map(|ConnectInfo(a)| a);
    if !settings_write_allowed(peer) {
        return settings_local_only(&key, peer);
    }
    if !crate::guard::bearer_matches(&headers, &app.settings_secret) {
        return settings_unauthorized(&key);
    }
    let b = match settings_body(&body) {
        Ok(b) => b,
        Err(why) => return err(StatusCode::BAD_REQUEST, "bad_value", &why, json!({ "key": key })),
    };
    match app.settings.write(&key, None, b.get("by"), b.get("base_rev")) {
        Ok(v) => {
            if key == "backup.destination" {
                crate::backup::spawn_destination_probe(app.clone());
            }
            Json(v).into_response()
        }
        Err(r) => settings_refused(&app, &key, r),
    }
}

/// `GET /settings/events`: one `all` event (the whole of `GET /settings`), then one `setting` event per
/// change; `lagged` when this reader fell behind (it reads `GET /settings` again); a keep-alive every 15 s.
/// The stream is subscribed before `all` is taken, so no change falls between them (one may show in both;
/// its `rev` says so).
pub async fn settings_events(State(app): Sh) -> Sse<impl futures::Stream<Item = Result<Event, std::convert::Infallible>>> {
    let rx = app.settings.watch();
    let all = app.settings.all().to_string();
    let mut shut = app.subscribe_shutdown();
    let stream = async_stream::stream! {
        if !*shut.borrow() {
            yield Ok(Event::default().event("all").data(all));
            let mut rx = rx;
            loop {
                tokio::select! {
                    biased;
                    _ = wait_shutdown(&mut shut) => break,
                    msg = rx.recv() => match msg {
                        Ok(msg) => yield Ok(Event::default().event("setting").data(msg)),
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                            yield Ok(Event::default().event("lagged").data(n.to_string()))
                        }
                        Err(_) => break,
                    }
                }
            }
        }
    };
    Sse::new(stream).keep_alive(
        axum::response::sse::KeepAlive::new().interval(std::time::Duration::from_secs(15)),
    )
}

#[cfg(test)]
mod beat_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Beats at positions 0..count, each covering 10 messages from message 3: 3..=12, 13..=22, ...
    fn beats(count: i64) -> Vec<BeatSpan> {
        (0..count).map(|i| BeatSpan { beat: i, first_seq: 3 + 10 * i, last_seq: 12 + 10 * i }).collect()
    }

    /// As the store holds them: some positions missing, and a few messages between some beats.
    fn gappy() -> Vec<BeatSpan> {
        let mut out = Vec::new();
        let mut next = 3;
        for p in 0..300 {
            let len = 5 + p % 7;
            let gap = if p % 9 == 0 { 3 } else { 0 };
            if !(83..=85).contains(&p) && !(159..=164).contains(&p) {
                out.push(BeatSpan { beat: p, first_seq: next, last_seq: next + len - 1 });
            }
            next += len + gap;
        }
        out
    }

    fn narrated_to(all: &[BeatSpan]) -> i64 {
        all.last().map(|b| b.last_seq).unwrap_or(-1)
    }

    async fn ask(all: &[BeatSpan], narrated_to: i64, run: bool, seq: i64) -> (StatusCode, Value, usize) {
        ask_counted(all, all.len() as i64, narrated_to, run, seq).await
    }

    async fn ask_counted(all: &[BeatSpan], positions: i64, narrated_to: i64, run: bool, seq: i64) -> (StatusCode, Value, usize) {
        let reads = AtomicUsize::new(0);
        let read = |lo: i64, hi: i64| {
            reads.fetch_add(1, Ordering::SeqCst);
            let got: Vec<BeatSpan> = all.iter().filter(|b| b.beat >= lo && b.beat < hi).copied().collect();
            async move { Ok::<_, String>(got) }
        };
        let run = run.then(|| ("run_x".to_string(), BeatCount { positions, span: positions, narrated_to }));
        let (s, v) = beat_answer("s", run, Some(seq), read).await.unwrap();
        (s, v, reads.load(Ordering::SeqCst))
    }

    #[tokio::test]
    async fn a_message_inside_a_beat_finds_it_in_few_reads() {
        let all = beats(1000);
        let (s, v, reads) = ask(&all, narrated_to(&all), true, 5004).await;
        assert!(reads <= 14, "a binary search, not a scan: {reads} reads");
        assert_eq!(s, StatusCode::OK);
        assert_eq!(
            v,
            json!({ "session": "s", "run": "run_x", "seq": 5004, "beat": 500, "first_seq": 5003, "last_seq": 5012 })
        );
    }

    #[tokio::test]
    async fn the_first_and_last_message_of_a_beat_are_its_own() {
        let all = beats(50);
        for (seq, beat) in [(3, 0), (12, 0), (13, 1), (22, 1), (252, 24), (253, 25), (483, 48), (493, 49), (502, 49)] {
            let (s, v, _) = ask(&all, narrated_to(&all), true, seq).await;
            assert_eq!(s, StatusCode::OK, "{seq}: {v}");
            assert_eq!(v["beat"], beat, "message {seq}");
            assert_eq!((v["first_seq"].as_i64().unwrap(), v["last_seq"].as_i64().unwrap()), (3 + 10 * beat, 12 + 10 * beat));
        }
    }

    #[tokio::test]
    async fn every_message_matches_a_linear_scan_with_missing_positions_and_message_gaps() {
        let all = gappy();
        let m = narrated_to(&all);
        for n in 0..=m + 5 {
            let want = all.iter().find(|b| b.first_seq <= n && n <= b.last_seq);
            let (s, v, _) = ask(&all, m, true, n).await;
            match want {
                Some(b) => {
                    assert_eq!(s, StatusCode::OK, "{n}: {v}");
                    assert_eq!((v["beat"].as_i64(), v["first_seq"].as_i64(), v["last_seq"].as_i64()),
                        (Some(b.beat), Some(b.first_seq), Some(b.last_seq)), "message {n}");
                }
                None => {
                    assert_eq!(s, StatusCode::NOT_FOUND, "{n}: {v}");
                    let code = if n > m { "not_narrated" } else { "not_covered" };
                    assert_eq!(v["error"], code, "message {n}");
                    if n <= m {
                        let before = all.iter().rev().find(|b| b.last_seq < n);
                        let after = all.iter().find(|b| b.first_seq > n);
                        assert_eq!(v["beat_before"].as_i64(), before.map(|b| b.beat), "message {n}: {v}");
                        assert_eq!(v["beat_before_last_seq"].as_i64(), before.map(|b| b.last_seq), "message {n}: {v}");
                        assert_eq!(v["beat_after"].as_i64(), after.map(|b| b.beat), "message {n}: {v}");
                        assert_eq!(v["beat_after_first_seq"].as_i64(), after.map(|b| b.first_seq), "message {n}: {v}");
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn past_the_newest_beat_is_not_narrated_yet() {
        let all = beats(50);
        let (s, v, _) = ask(&all, narrated_to(&all), true, 503).await;
        assert_eq!(s, StatusCode::NOT_FOUND);
        assert_eq!(v["error"], "not_narrated");
        assert_eq!(v["message"], "not narrated yet: the newest beat ends at message 502");
    }

    #[tokio::test]
    async fn a_row_counted_short_still_finds_the_newest_beat() {
        let all = beats(50);
        let (s, v, _) = ask_counted(&all, 30, 502, true, 495).await;
        assert_eq!((s, v["beat"].clone()), (StatusCode::OK, json!(49)));
        let (s, v, _) = ask_counted(&all, 0, 502, true, 20).await;
        assert_eq!((s, v["beat"].clone()), (StatusCode::OK, json!(1)));
    }

    #[tokio::test]
    async fn a_long_session_takes_few_reads() {
        let all = gappy();
        let m = narrated_to(&all);
        let mut most = 0;
        for n in (0..=m).step_by(37) {
            most = most.max(ask(&all, m, true, n).await.2);
        }
        assert!(most <= 20, "{most} reads");
    }

    #[tokio::test]
    async fn before_the_first_beat_is_not_covered_and_no_beats_is_not_narrated() {
        let (s, v, _) = ask(&beats(50), 502, true, 1).await;
        assert_eq!((s, v["error"].clone()), (StatusCode::NOT_FOUND, json!("not_covered")));
        assert!(v.get("beat_before").is_none() && v.get("beat_before_last_seq").is_none(), "{v}");
        assert_eq!((v["beat_after"].clone(), v["beat_after_first_seq"].clone()), (json!(0), json!(3)));
        let (s, v, _) = ask(&[], -1, true, 1).await;
        assert_eq!((s, v["error"].clone()), (StatusCode::NOT_FOUND, json!("not_narrated")));
        assert_eq!(v["message"], "not narrated yet: the session has no beats");
    }

    #[tokio::test]
    async fn a_message_in_a_gap_names_the_beats_either_side() {
        // Beat 8 ends at 321, beat 9 starts at 324; positions 9..=11 missing, so the beat after is 12.
        let all = vec![
            BeatSpan { beat: 7, first_seq: 300, last_seq: 310 },
            BeatSpan { beat: 8, first_seq: 311, last_seq: 321 },
            BeatSpan { beat: 12, first_seq: 324, last_seq: 330 },
            BeatSpan { beat: 13, first_seq: 331, last_seq: 340 },
        ];
        let (s, v, _) = ask_counted(&all, 4, 340, true, 322).await;
        assert_eq!(s, StatusCode::NOT_FOUND);
        assert_eq!(
            v,
            json!({
                "error": "not_covered", "message": "no beat covers message 322",
                "detail": { "session": "s", "run": "run_x", "seq": 322 },
                "beat_before": 8, "beat_before_last_seq": 321, "beat_after": 12, "beat_after_first_seq": 324,
            })
        );
    }

    #[tokio::test]
    async fn a_session_with_no_run_is_404_and_reads_nothing() {
        let (s, v, reads) = ask(&beats(5), 52, false, 4).await;
        assert_eq!(s, StatusCode::NOT_FOUND);
        assert_eq!(v["error"], "no_run");
        assert_eq!(v["message"], "that session has no run");
        assert_eq!(reads, 0);
    }

    #[tokio::test]
    async fn a_missing_or_negative_seq_is_400() {
        let read = |_: i64, _: i64| async { Ok::<Vec<BeatSpan>, String>(vec![]) };
        let count = BeatCount { positions: 1, span: 1, narrated_to: 9 };
        let (s, _) = beat_answer("s", Some(("r".into(), count)), None, read).await.unwrap();
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let (s, _) = beat_answer("s", Some(("r".into(), count)), Some(-1), read).await.unwrap();
        assert_eq!(s, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn gapped_session_beat_of_message_probes_newest_beat_directly_via_span() {
        let gapped = vec![
            BeatSpan { beat: 0, first_seq: 0, last_seq: 2 },
            BeatSpan { beat: 1, first_seq: 3, last_seq: 5 },
            // beat 2 is missing (gap)
            BeatSpan { beat: 3, first_seq: 9, last_seq: 11 },
            BeatSpan { beat: 4, first_seq: 12, last_seq: 15 },
        ];
        let reads = AtomicUsize::new(0);
        let read = |lo: i64, hi: i64| {
            reads.fetch_add(1, Ordering::SeqCst);
            let got: Vec<BeatSpan> = gapped.iter().filter(|b| b.beat >= lo && b.beat < hi).copied().collect();
            async move { Ok::<_, String>(got) }
        };
        let count = BeatCount { positions: 4, span: 5, narrated_to: 15 };
        let got = beat_of_message(14, count, read).await.unwrap().unwrap();
        assert_eq!(got.beat, 4);
        assert_eq!(reads.load(Ordering::SeqCst), 1, "span=5 hits beat 4 on the very first probe");
    }
}
