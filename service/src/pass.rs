//! The store's maintenance pass, on the Datalake Service's own clock: save, then tell the worker; distil;
//! flush; remove the busy tables' old versions; tell the worker. And the night, at its hour.
//!
//! The clock reads `store.pass.every` and `store.pass.nightly_hour` from the store's settings at every tick, so
//! a change applies at once with no restart; the environment's `DT_MAINTAIN_EVERY` and `DT_NIGHTLY_HOUR`, when
//! an instance sets them, win (today's variables kept as the fallback). The flush's separate clock is gone: the
//! flush is the pass's first and last step ([`crate::maintain::maintain_with`], which also removes the busy
//! tables' old versions and tells the worker).
//!
//! **The distil step** runs the command `stages.toml` names under `[pass]` (today the hourly cycle program,
//! `cycle.py`, pointed at this service: the backlog the classifier admits, the stages run one at a time and paused
//! between passes, the reader's work list from the store, its stale-lock takeover and its record of each phase),
//! then the re-embedding jobs a change of the embedder's model left ([`crate::reembed`]) — those run here and
//! nowhere else. Whether a store's pass distils is the instance's (`DT_PASS_DISTIL`; unset: on only for a store
//! set up from `~/.pioneer/config`), so the stores on this machine keep their distillation where it is today.
//!
//! A pass still running when the next is due is not started again; the next one picks up what is left.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::App;

/// Minimum pause between completed manual pass/cleanup triggers (seconds).
pub const DEFAULT_MANUAL_COOLDOWN_SECS: u64 = 30;

/// Summary of the most recently completed pass or cleanup, surfaced in `GET /health`.
#[derive(Clone, Debug, Serialize)]
pub struct LastRun {
    pub kind: String,
    pub started: String,
    pub finished: String,
    pub seconds: u64,
    pub ok: bool,
    pub error: Option<String>,
}

/// Why a pass or cleanup trigger was not started.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartBlocked {
    AlreadyRunning { kind: String, started: String },
    Cooldown { retry_after_s: u64 },
}

/// In-memory Hot Buffer flush-stall snapshot tracked across completed flushes.
#[derive(Clone, Debug, Default, Serialize)]
pub struct BufferStallState {
    pub unflushed_left: u64,
    pub consecutive_stalled_passes: u32,
    pub first_stalled_at: Option<String>,
    pub observed_flush: bool,
}

#[derive(Default)]
struct PassInner {
    running: bool,
    kind: Option<String>,
    started: Option<String>,
    last: Option<LastRun>,
    last_pass: Option<LastRun>,
    last_cleanup: Option<LastRun>,
    last_manual_finished: Option<Instant>,
    stall: BufferStallState,
}

/// In-memory pass & Hot Buffer stall snapshot evaluated by `GET /health`.
#[derive(Clone, Debug, Default)]
pub struct PassHealthSnapshot {
    pub running: bool,
    pub running_started: Option<String>,
    pub last_pass: Option<LastRun>,
    pub last_cleanup: Option<LastRun>,
    pub stall: BufferStallState,
}

/// Shared single-flight execution state and live status for scheduled passes, `POST /pass/run`,
/// and `POST /cleanup/run`.
pub struct PassState {
    inner: Mutex<PassInner>,
    cooldown_secs: u64,
}

impl PassState {
    /// Build with the default manual cooldown (`DT_MANUAL_COOLDOWN_SECS`, clamped `0..=300`).
    pub fn from_env() -> Self {
        let secs = std::env::var("DT_MANUAL_COOLDOWN_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|n| n.min(300))
            .unwrap_or(DEFAULT_MANUAL_COOLDOWN_SECS);
        Self::with_cooldown(secs)
    }

    /// Build with an explicit manual cooldown in seconds (useful in tests).
    pub fn with_cooldown(cooldown_secs: u64) -> Self {
        Self { inner: Mutex::new(PassInner::default()), cooldown_secs }
    }

    /// Acquire the single-flight slot for `kind` (`"pass"` or `"cleanup"`).
    /// Manual triggers also enforce the post-completion cooldown.
    pub fn try_start(self: &Arc<Self>, kind: &str, manual: bool) -> Result<RunGuard, StartBlocked> {
        let mut g = self.inner.lock().unwrap();
        if g.running {
            return Err(StartBlocked::AlreadyRunning {
                kind: g.kind.clone().unwrap_or_else(|| "pass".into()),
                started: g.started.clone().unwrap_or_default(),
            });
        }
        if manual && self.cooldown_secs > 0 {
            if let Some(fin) = g.last_manual_finished {
                let elapsed = fin.elapsed().as_secs();
                if elapsed < self.cooldown_secs {
                    return Err(StartBlocked::Cooldown {
                        retry_after_s: (self.cooldown_secs - elapsed).max(1),
                    });
                }
            }
        }
        let started = chrono::Utc::now().to_rfc3339();
        g.running = true;
        g.kind = Some(kind.to_string());
        g.started = Some(started.clone());
        Ok(RunGuard {
            state: Arc::clone(self),
            kind: kind.to_string(),
            started,
            t0: Instant::now(),
            manual,
            completed: false,
        })
    }

    /// Record the outcome of a completed Hot Buffer flush so `GET /health` can surface
    /// stalled-buffer warnings and errors without performing additional storage scans.
    pub fn record_flush_outcome(&self, left_count: u64, landed_total: u64, now_iso: String) {
        let mut g = self.inner.lock().unwrap();
        g.stall.observed_flush = true;
        g.stall.unflushed_left = left_count;
        if left_count == 0 {
            g.stall.consecutive_stalled_passes = 0;
            g.stall.first_stalled_at = None;
        } else if landed_total > 0 {
            // Forward progress is landing on this store; reset stall counters so active
            // in-flight traffic does not accumulate a false stall age.
            g.stall.consecutive_stalled_passes = 0;
            g.stall.first_stalled_at = None;
        } else {
            if g.stall.first_stalled_at.is_none() {
                g.stall.first_stalled_at = Some(now_iso);
            }
            g.stall.consecutive_stalled_passes = g.stall.consecutive_stalled_passes.saturating_add(1);
        }
    }

    /// Snapshot of running state, per-kind last runs, and buffer stall state for health evaluation.
    pub fn health_snapshot(&self) -> PassHealthSnapshot {
        let g = self.inner.lock().unwrap();
        PassHealthSnapshot {
            running: g.running,
            running_started: g.started.clone(),
            last_pass: g.last_pass.clone(),
            last_cleanup: g.last_cleanup.clone(),
            stall: g.stall.clone(),
        }
    }

    /// Snapshot for `GET /health`.
    pub fn health_json(&self) -> Value {
        let g = self.inner.lock().unwrap();
        json!({
            "running": g.running,
            "kind": g.kind,
            "started": g.started,
            "last": g.last,
            "unflushed_left": g.stall.unflushed_left,
            "consecutive_stalled_passes": g.stall.consecutive_stalled_passes,
        })
    }
}

/// RAII lock guard for an active pass or cleanup; releases the slot even if a task aborts.
pub struct RunGuard {
    state: Arc<PassState>,
    kind: String,
    started: String,
    t0: Instant,
    manual: bool,
    completed: bool,
}

impl std::fmt::Debug for RunGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunGuard")
            .field("kind", &self.kind)
            .field("started", &self.started)
            .field("manual", &self.manual)
            .field("completed", &self.completed)
            .finish()
    }
}

impl RunGuard {
    pub fn started(&self) -> &str {
        &self.started
    }

    pub fn finish(mut self, ok: bool, error: Option<String>) {
        self.record(ok, error);
        self.completed = true;
    }

    fn record(&self, ok: bool, error: Option<String>) {
        let mut g = self.state.inner.lock().unwrap();
        g.running = false;
        g.kind = None;
        g.started = None;
        let run = LastRun {
            kind: self.kind.clone(),
            started: self.started.clone(),
            finished: chrono::Utc::now().to_rfc3339(),
            seconds: self.t0.elapsed().as_secs(),
            ok,
            error,
        };
        if self.kind == "cleanup" {
            g.last_cleanup = Some(run.clone());
        } else {
            g.last_pass = Some(run.clone());
        }
        g.last = Some(run);
        if self.manual {
            g.last_manual_finished = Some(Instant::now());
        }
    }
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.record(false, Some("aborted".into()));
        }
    }
}

/// Whether a model setting (`models.<task>`) is bound to a configured model object.
pub fn model_configured(settings: &crate::settings::Settings, key: &str) -> bool {
    settings.value(key).is_some_and(|v| v.is_object())
}

/// Extract the first step failure from a pass report, or `None` when every step succeeded.
pub fn report_error(report: &Value) -> Option<String> {
    for key in ["save", "flush", "vectorize_pre", "vectorize", "reembed_drain"] {
        if let Some(err) = report.get(key).and_then(|v| v.get("error")).and_then(|e| e.as_str()) {
            if !err.is_empty() {
                return Some(format!("{key}: {err}"));
            }
        }
    }
    if let Some(d) = report.get("distil") {
        if let Some(err) = d.get("error").and_then(|e| e.as_str()) {
            if !err.is_empty() {
                return Some(format!("distil: {err}"));
            }
        }
        if let Some(code) = d.get("exit").and_then(|c| c.as_i64()) {
            if code != 0 {
                return Some(format!("distil exited with code {code}"));
            }
        }
    }
    None
}

#[derive(Deserialize, Default)]
struct PassFile {
    #[serde(default)]
    pass: Option<PassEntry>,
}

#[derive(Deserialize)]
struct PassEntry {
    cwd: Option<String>,
    distil: Option<Vec<String>>,
}

/// The distil step's command from `stages.toml`'s `[pass]` (`cwd` inside the spike folder, `distil` an argv
/// list). `None`: the file names none.
pub fn distil_command(stages_file: &Path, spike_dir: &Path) -> Result<Option<(PathBuf, Vec<String>)>, String> {
    let text = std::fs::read_to_string(stages_file).map_err(|e| format!("stages.toml: {} ({e})", stages_file.display()))?;
    let f: PassFile = toml::from_str(&text).map_err(|e| format!("stages.toml [pass]: {e}"))?;
    let Some(p) = f.pass else { return Ok(None) };
    let Some(argv) = p.distil.filter(|a| !a.is_empty()) else { return Ok(None) };
    let cwd = p.cwd.unwrap_or_else(|| ".".into());
    let c = Path::new(&cwd);
    if c.is_absolute() || c.components().any(|x| matches!(x, std::path::Component::ParentDir)) {
        return Err("stages.toml [pass]: cwd leaves the spike folder".into());
    }
    Ok(Some((spike_dir.join(c), argv)))
}

fn local_hour_and_date() -> (u32, String) {
    let now = chrono::Local::now();
    (now.format("%H").to_string().parse().unwrap_or(0), now.format("%Y-%m-%d").to_string())
}

/// Whether the night is due now: in its hour, and not yet run on this local date (kept in `state/nightly.json`, so
/// a restart in that hour does not run it twice).
pub fn night_due(hour: Option<u32>, now_hour: u32, today: &str, last: &str) -> bool {
    hour == Some(now_hour) && last.trim() != today
}

/// Whether a pass is due: `every` seconds since the last one started (the first one, one period after start).
pub fn pass_due(every: Option<u64>, since_last: Duration) -> bool {
    every.is_some_and(|e| since_last >= Duration::from_secs(e))
}

/// The clock: every 30 seconds, the night when it is due and a pass when it is due.
pub async fn clock(app: Arc<App>, bootstrapped: bool) {
    let distil = app.cfg.pass_distil(bootstrapped);
    let mut said_every = None;
    let mut said_hour = None;
    let mut last = Instant::now();
    println!("pass :: the distil step is {} ({})", if distil.value { "on" } else { "off" }, distil.source);
    loop {
        let every = app.cfg.pass_every(&app.settings);
        if said_every.as_ref() != Some(&every.value) {
            match every.value {
                Some(e) => println!("pass :: one pass every {e} s, from {}", every.source),
                None => println!("pass :: no timed pass (off, from {}); POST /maintain still flushes", every.source),
            }
            said_every = Some(every.value);
        }
        let hour = app.cfg.nightly_hour(&app.settings);
        if said_hour.as_ref() != Some(&hour.value) {
            match hour.value {
                Some(h) => println!("night :: the catch-up and the sweeps at {h:02}:00 local, from {}", hour.source),
                None => println!("night :: no night (off, from {})", hour.source),
            }
            said_hour = Some(hour.value);
        }

        let (now_hour, today) = local_hour_and_date();
        let last_night = std::fs::read_to_string(app.cfg.nightly_state()).unwrap_or_default();
        if night_due(hour.value, now_hour, &today, &last_night) {
            // written before the night runs, so a failure does not make it fire every tick
            let _ = std::fs::write(app.cfg.nightly_state(), &today);
            println!("night :: {today}: the catch-up and the sweeps");
            app.queue.night().await;
            if app.cfg.mem_resilience {
                match crate::maintain::ensure_indexes_and_pin(&app).await {
                    Ok(rep) if !rep.created.is_empty() => {
                        println!("night :: ensured indexes: {}", rep.created.join(", "));
                    }
                    Ok(_) => {}
                    Err(e) => eprintln!("night :: ensure_indexes failed: {e}"),
                }
            }
            crate::backup::trigger_scheduled_backup(app.clone());
        }

        if pass_due(every.value, last.elapsed()) {
            last = Instant::now();
            match app.pass.try_start("pass", false) {
                Err(_) => {
                    println!("pass :: the last pass is still running; this one is not started (the next picks up what is left)");
                }
                Ok(guard) => {
                    let a = app.clone();
                    let d = distil.value;
                    tokio::spawn(async move {
                        let report = run(&a, d).await;
                        append(&a, &report);
                        let err = report_error(&report);
                        guard.finish(err.is_none(), err);
                    });
                }
            }
        }
        tokio::time::sleep(Duration::from_secs(30)).await;
    }
}

pub fn append(app: &App, line: &Value) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(app.cfg.state_dir.join("pass.jsonl")) {
        let _ = writeln!(f, "{line}");
    }
}

/// Maximum wall time for one Stage 2 vectorize sweep inside a pass before aborting the step.
pub const VECTORIZE_STEP_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// Maximum wall time for one Hot Buffer flush + version-cleanup step inside a pass or cleanup.
pub const MAINTAIN_STEP_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// Maximum wall time for the distil subprocess inside a pass before killing and reaping it.
pub const DISTIL_STEP_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// Maximum wall time for a chunked bulk re-embed drain inside a pass.
pub const DRAIN_REEMBED_STEP_TIMEOUT: Duration = Duration::from_secs(45 * 60);
/// Maximum wall time for on-demand index creation during a cleanup pass.
pub const INDEX_STEP_TIMEOUT: Duration = Duration::from_secs(15 * 60);

async fn run_step_timeout<T, F>(step: &str, timeout: Duration, fut: F) -> Result<T, String>
where
    F: std::future::Future<Output = T>,
{
    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| format!("{step} timed out after {}s", timeout.as_secs()))
}

async fn run_distil_command(
    cwd: &Path,
    argv: &[String],
    port: u16,
    memory_builder: &str,
    state_dir: &Path,
    timeout: Duration,
) -> Value {
    let t = Instant::now();
    let mut cmd = tokio::process::Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .current_dir(cwd)
        .env("CYCLE_BASE", format!("http://127.0.0.1:{port}"))
        .env("DT_STORE_SERVICE", format!("http://127.0.0.1:{port}"))
        .env("DT_MEMORY_BUILDER", memory_builder)
        .env("STATE_DIR", state_dir)
        .kill_on_drop(true);
    // Run distil in its own process group so timeout termination kills wrapper grandchildren
    // (such as Python spawned under `uv run`) instead of leaving an orphan writer behind.
    #[cfg(unix)]
    cmd.process_group(0);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return json!({ "error": format!("cannot start {}: {e}", argv[0]) }),
    };
    match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(s)) => json!({ "exit": s.code(), "seconds": t.elapsed().as_secs() }),
        Ok(Err(e)) => json!({ "error": format!("waiting for {}: {e}", argv[0]), "seconds": t.elapsed().as_secs() }),
        Err(_) => {
            #[cfg(unix)]
            if let Some(pid) = child.id() {
                if pid > 0 {
                    // SAFETY: `pid` is the live process-group leader created by `process_group(0)`
                    // before `child.wait()` reaps it.
                    unsafe {
                        libc::killpg(pid as i32, libc::SIGKILL);
                    }
                }
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
            json!({
                "error": format!("distil timed out after {}s", timeout.as_secs()),
                "seconds": t.elapsed().as_secs(),
            })
        }
    }
}

/// One on-demand cleanup pass: flush Hot Buffer, prune old versions, notify the worker,
/// verify/build vector indexes, and run nightly catch-up queues when models are ready.
pub async fn run_cleanup(app: &Arc<App>, run_night: bool) -> (Value, Option<String>) {
    let t0 = Instant::now();
    let mut steps = serde_json::Map::new();
    let mut first_err: Option<String> = None;
    steps.insert("kind".into(), json!("cleanup"));
    steps.insert("started".into(), json!(chrono::Utc::now().to_rfc3339()));

    let saved = match run_step_timeout("save", MAINTAIN_STEP_TIMEOUT, crate::maintain::maintain_with(app)).await {
        Ok(res) => res,
        Err(msg) => {
            eprintln!("cleanup :: {msg}");
            Err(store::Error::Store(msg))
        }
    };
    if let Err(e) = &saved {
        first_err.get_or_insert_with(|| format!("save: {e}"));
    }
    println!("cleanup :: save {}", if saved.is_ok() { "done" } else { "failed" });
    steps.insert("save".into(), flush_step(&saved));

    if app.cfg.mem_resilience && app.vector_tables_ready() {
        match run_step_timeout("indexes", INDEX_STEP_TIMEOUT, crate::maintain::ensure_indexes_and_pin(app)).await {
            Ok(Ok(rep)) => {
                steps.insert("indexes".into(), json!({ "created": rep.created }));
            }
            Ok(Err(e)) => {
                let msg = format!("indexes: {e}");
                eprintln!("cleanup :: {msg}");
                first_err.get_or_insert(msg.clone());
                steps.insert("indexes".into(), json!({ "error": msg }));
            }
            Err(msg) => {
                eprintln!("cleanup :: {msg}");
                first_err.get_or_insert(msg.clone());
                steps.insert("indexes".into(), json!({ "error": msg }));
            }
        }
    }

    if run_night {
        app.queue.night().await;
    }
    crate::storage_health::spawn_refresh(app.clone(), true);
    steps.insert("night".into(), json!(run_night));
    steps.insert("seconds".into(), json!(t0.elapsed().as_secs()));
    let report = Value::Object(steps);
    append(app, &report);
    (report, first_err)
}

fn flush_step(r: &Result<(store::FlushReport, crate::maintain::Aftermath), store::Error>) -> Value {
    match r {
        Ok((rep, a)) => crate::maintain::report_json(rep, a),
        Err(e) => json!({ "error": e.to_string() }),
    }
}

/// One pass, in order; its record. Every step runs under a bounded timeout so a stalled storage,
/// embedder, or subprocess call releases its locks and pass guard cleanly instead of wedging
/// subsequent hourly passes.
pub async fn run(app: &Arc<App>, distil: bool) -> Value {
    let t0 = Instant::now();
    let mut steps = serde_json::Map::new();
    steps.insert("started".into(), json!(chrono::Utc::now().to_rfc3339()));

    // 0. Stage 2 vector sweep before Step 1 flush when DT_FLAG_MEM_RESILIENCE=1
    if app.cfg.mem_resilience {
        let pre = match run_step_timeout("vectorize_pre", VECTORIZE_STEP_TIMEOUT, crate::vectorize::run_live(app)).await {
            Ok(rep) => rep,
            Err(msg) => {
                eprintln!("pass :: {msg}");
                crate::vectorize::SweepReport {
                    label: app.cfg.embedding_type.clone(),
                    error: Some(msg),
                    ..Default::default()
                }
            }
        };
        println!(
            "pass :: vectorize (pre-flush) [{}]: {} source_a, {} source_b in {} calls{}{}",
            pre.label,
            pre.source_a_embedded,
            pre.source_b_embedded,
            pre.calls,
            pre.skipped_reason.as_deref().map(|s| format!(" ({s})")).unwrap_or_default(),
            pre.error.as_deref().map(|e| format!(" [error: {e}]")).unwrap_or_default()
        );
        steps.insert("vectorize_pre".into(), json!(pre));
    }

    // 1. save, then tell the worker
    let saved = match run_step_timeout("save", MAINTAIN_STEP_TIMEOUT, crate::maintain::maintain_with(app)).await {
        Ok(res) => res,
        Err(msg) => {
            eprintln!("pass :: {msg}");
            Err(store::Error::Store(msg))
        }
    };
    println!("pass :: save {}", if saved.is_ok() { "done" } else { "failed" });
    steps.insert("save".into(), flush_step(&saved));

    // 2. distil: the stages, then Stage 2 vector sweep (when resilient) or legacy reembed
    let mut worked = false;
    if distil {
        match distil_command(&app.cfg.stages_file, &app.cfg.spike_dir) {
            Ok(Some((cwd, argv))) => {
                let line = run_distil_command(
                    &cwd,
                    &argv,
                    app.cfg.port,
                    &app.cfg.memory_builder,
                    &app.cfg.state_dir,
                    DISTIL_STEP_TIMEOUT,
                )
                .await;
                println!("pass :: distil {line}");
                steps.insert("distil".into(), line);
                worked = true;
            }
            Ok(None) => {
                steps.insert("distil".into(), json!("stages.toml names no [pass] distil command"));
            }
            Err(e) => {
                steps.insert("distil".into(), json!({ "error": e }));
            }
        }
    } else {
        steps.insert("distil".into(), json!("off for this store (DT_PASS_DISTIL)"));
    }
    if app.cfg.mem_resilience {
        let post = match run_step_timeout("vectorize", VECTORIZE_STEP_TIMEOUT, crate::vectorize::run_live(app)).await {
            Ok(rep) => rep,
            Err(msg) => {
                eprintln!("pass :: {msg}");
                crate::vectorize::SweepReport {
                    label: app.cfg.embedding_type.clone(),
                    error: Some(msg),
                    ..Default::default()
                }
            }
        };
        println!(
            "pass :: vectorize (post-distil) [{}]: {} source_a, {} source_b in {} calls{}{}",
            post.label,
            post.source_a_embedded,
            post.source_b_embedded,
            post.calls,
            post.skipped_reason.as_deref().map(|s| format!(" ({s})")).unwrap_or_default(),
            post.error.as_deref().map(|e| format!(" [error: {e}]")).unwrap_or_default()
        );
        worked |= post.source_a_embedded > 0 || post.source_b_embedded > 0 || post.reembed_marked > 0;
        steps.insert("vectorize".into(), json!(post));
    } else if let (Some(st), Some(e)) = (&app.store, &app.task_embedder) {
        if st.is_table_bucket() && !crate::reembed::pending(&app.cfg.state_dir).is_empty() {
            let setup = e.binding().map(|b| e.setup_of(&b));
            let cap = app.queue.model_call_cap().value;
            let ran = crate::reembed::run_pending(
                &app.cfg.state_dir,
                &crate::reembed::LiveStore(st),
                e.as_ref(),
                &e.label,
                setup,
                cap,
            )
            .await;
            for r in &ran {
                println!(
                    "pass :: re-embedding [{}]: {} marked, {} made again in {} calls{}{}",
                    r.label,
                    r.marked,
                    r.embedded,
                    r.calls,
                    if r.finished { "; done" } else { "; the rest waits for the next pass" },
                    r.error.as_deref().map(|e| format!(" ({e})")).unwrap_or_default()
                );
                worked |= r.embedded > 0 || r.marked > 0;
            }
            steps.insert(
                "reembed".into(),
                json!(ran
                    .iter()
                    .map(|r| json!({ "label": r.label, "marked": r.marked, "embedded": r.embedded, "calls": r.calls,
                                     "finished": r.finished, "error": r.error }))
                    .collect::<Vec<_>>()),
            );
        }
    }

    // 3. flush, remove old versions, tell the worker: what the distil step wrote
    if worked {
        let flushed = match run_step_timeout("flush", MAINTAIN_STEP_TIMEOUT, crate::maintain::maintain_with(app)).await {
            Ok(res) => res,
            Err(msg) => {
                eprintln!("pass :: {msg}");
                Err(store::Error::Store(msg))
            }
        };
        steps.insert("flush".into(), flush_step(&flushed));
    } else {
        steps.insert("flush".into(), json!("nothing distilled since the save"));
    }

    // 4. If a customer model-switch re-embed job is still pending, drain it in chunked 8,192->flush cycles.
    if app.cfg.mem_resilience && !crate::reembed::pending(&app.cfg.state_dir).is_empty() {
        let drain = match run_step_timeout(
            "reembed_drain",
            DRAIN_REEMBED_STEP_TIMEOUT,
            crate::vectorize::drain_reembed_live(app),
        )
        .await
        {
            Ok(d) => d,
            Err(msg) => {
                eprintln!("pass :: {msg}");
                crate::vectorize::BulkDrainReport { error: Some(msg), ..Default::default() }
            }
        };
        if drain.cycles > 0 || drain.error.is_some() {
            println!(
                "pass :: bulk re-embed drain: {} cycles, {} embedded, finished={}{}",
                drain.cycles,
                drain.total_embedded,
                drain.finished,
                drain.error.as_deref().map(|e| format!(" [error: {e}]")).unwrap_or_default()
            );
            steps.insert("reembed_drain".into(), json!(drain));
        }
    }

    crate::storage_health::spawn_refresh(app.clone(), false);
    steps.insert("seconds".into(), json!(t0.elapsed().as_secs()));
    Value::Object(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_night_runs_once_in_its_hour() {
        assert!(night_due(Some(3), 3, "2026-11-07", ""));
        assert!(!night_due(Some(3), 3, "2026-11-07", "2026-11-07\n"), "not twice on one date");
        assert!(!night_due(Some(3), 4, "2026-11-07", ""));
        assert!(!night_due(None, 3, "2026-11-07", ""), "off is off");
        assert!(night_due(Some(0), 0, "2026-11-08", "2026-11-07"), "0 is midnight");
    }

    #[test]
    fn a_pass_is_due_every_period_and_never_when_off() {
        assert!(pass_due(Some(3600), Duration::from_secs(3600)));
        assert!(!pass_due(Some(3600), Duration::from_secs(3599)));
        assert!(!pass_due(None, Duration::from_secs(1_000_000)));
    }

    #[test]
    fn the_distil_command_is_read_from_stages_toml() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("stages.toml");
        std::fs::write(&f, "[stages.narrate]\ncommand = [\"true\"]\n").unwrap();
        assert_eq!(distil_command(&f, dir.path()).unwrap(), None);
        std::fs::write(&f, "[pass]\ncwd = \"inputs/tools\"\ndistil = [\"python\", \"cycle.py\"]\n").unwrap();
        let (cwd, argv) = distil_command(&f, dir.path()).unwrap().unwrap();
        assert_eq!(cwd, dir.path().join("inputs/tools"));
        assert_eq!(argv, vec!["python", "cycle.py"]);
        std::fs::write(&f, "[pass]\ncwd = \"../elsewhere\"\ndistil = [\"x\"]\n").unwrap();
        assert!(distil_command(&f, dir.path()).is_err());
        // the spike's own file reads, and the queue still reads its stages beside it
        let spike = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let (_, argv) = distil_command(&spike.join("stages.toml"), &spike).unwrap().expect("stages.toml names the distil step");
        assert!(argv.iter().any(|a| a == "cycle.py"));
        assert!(crate::queue::read_stages(&spike.join("stages.toml"), &spike).is_ok());
    }

    #[test]
    fn pass_state_single_flight_and_cooldown() {
        let state = Arc::new(PassState::with_cooldown(30));
        assert_eq!(state.health_json()["running"], false);

        let guard = state.try_start("pass", true).expect("first start acquires slot");
        let h = state.health_json();
        assert_eq!(h["running"], true);
        assert_eq!(h["kind"], "pass");
        assert!(h["started"].as_str().is_some());

        // Second start while running is blocked with AlreadyRunning (both pass and cleanup).
        match state.try_start("cleanup", true) {
            Err(StartBlocked::AlreadyRunning { kind, .. }) => assert_eq!(kind, "pass"),
            other => panic!("expected AlreadyRunning, got {other:?}"),
        }

        guard.finish(true, None);
        let h = state.health_json();
        assert_eq!(h["running"], false);
        assert!(h["kind"].is_null());
        assert_eq!(h["last"]["kind"], "pass");
        assert_eq!(h["last"]["ok"], true);
        assert!(h["last"]["error"].is_null());

        // Immediate manual re-trigger hits cooldown; scheduled trigger bypasses manual cooldown.
        match state.try_start("cleanup", true) {
            Err(StartBlocked::Cooldown { retry_after_s }) => assert!(retry_after_s >= 1),
            other => panic!("expected Cooldown, got {other:?}"),
        }
        let sched = state.try_start("pass", false).expect("scheduled pass ignores manual cooldown");
        sched.finish(true, None);
    }

    #[test]
    fn pass_state_drop_releases_slot_on_abort() {
        let state = Arc::new(PassState::with_cooldown(0));
        {
            let _guard = state.try_start("cleanup", true).unwrap();
            assert_eq!(state.health_json()["running"], true);
        }
        let h = state.health_json();
        assert_eq!(h["running"], false);
        assert_eq!(h["last"]["kind"], "cleanup");
        assert_eq!(h["last"]["ok"], false);
        assert_eq!(h["last"]["error"], "aborted");
        // Zero cooldown allows immediate retry after drop.
        state.try_start("pass", true).expect("slot released after drop").finish(true, None);
    }

    #[test]
    fn report_error_detects_step_failures() {
        assert_eq!(report_error(&json!({ "save": { "flushed": 0 }, "distil": { "exit": 0 } })), None);
        assert_eq!(
            report_error(&json!({ "save": { "error": "disk full" } })),
            Some("save: disk full".into())
        );
        assert_eq!(
            report_error(&json!({ "distil": { "exit": 2 } })),
            Some("distil exited with code 2".into())
        );
        assert_eq!(
            report_error(&json!({ "vectorize": { "error": "embedder down" } })),
            Some("vectorize: embedder down".into())
        );
        assert_eq!(
            report_error(&json!({ "reembed_drain": { "error": "reembed_drain timed out after 2700s" } })),
            Some("reembed_drain: reembed_drain timed out after 2700s".into())
        );
    }

    #[tokio::test]
    async fn run_step_timeout_drops_hung_future_and_releases_guards() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct FlagGuard(Arc<AtomicBool>);
        impl Drop for FlagGuard {
            fn drop(&mut self) {
                self.0.store(false, Ordering::SeqCst);
            }
        }

        let held = Arc::new(AtomicBool::new(false));
        let held_inner = held.clone();
        let res = run_step_timeout("vectorize_pre", Duration::from_millis(30), async move {
            held_inner.store(true, Ordering::SeqCst);
            let _g = FlagGuard(held_inner);
            std::future::pending::<()>().await;
        })
        .await;

        assert!(res.is_err());
        assert!(res.unwrap_err().contains("vectorize_pre timed out"));
        assert!(!held.load(Ordering::SeqCst), "dropping timed-out step future must release RAII guards");
    }

    #[tokio::test]
    async fn run_distil_command_kills_and_reaps_hung_subprocess_on_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("grandchild.pid");
        let script = format!("sleep 30 & echo $! > {}; wait", pid_file.display());
        let argv = vec!["sh".to_string(), "-c".to_string(), script];
        let out = run_distil_command(
            dir.path(),
            &argv,
            8111,
            "http://127.0.0.1:8121",
            dir.path(),
            Duration::from_millis(250),
        )
        .await;
        let err = out["error"].as_str().expect("timed-out distil must record an error");
        assert!(err.contains("distil timed out"), "unexpected error: {err}");
        #[cfg(unix)]
        {
            let raw = std::fs::read_to_string(&pid_file).expect("grandchild pid should be recorded before timeout");
            let gpid: i32 = raw.trim().parse().expect("valid grandchild pid");
            // Give the kernel a brief window to complete SIGKILL teardown on the process group.
            let mut alive = true;
            for _ in 0..20 {
                if unsafe { libc::kill(gpid, 0) } != 0 {
                    alive = false;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            assert!(!alive, "grandchild pid {gpid} must be terminated when distil times out");
        }
    }
}
