//! The queue: the `jobs` table as a state machine, plus the scheduler that runs a stage's tool as
//! a subprocess.
//!
//! The only code in the service that spawns a process or knows about scheduling. Handlers enqueue
//! and read; stage tools never write a `jobs` row. `intake` is the one stage with no command: it
//! is the service's own in-process write path, run through the same states so it shows in the same
//! history.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use futures::Future;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use store::{JobRow, Store};
use tokio::sync::{broadcast, Notify};

use crate::config::Config;

/// The stage names the Manager lists, in its order.
///
/// The upkeep stages (`compact`, `index`, `optimize` and `prune`) are handled automatically
/// by SeaweedFS's worker on table buckets (triggered by the maintenance loop after a flush
/// that landed rows). `collect` (orphan collection), `measure` and `restore_point` stay.
pub const STAGE_NAMES: [&str; 12] = [
    "intake",
    "narrate",
    "title",
    "tile",
    "objects",
    "read",
    "read_batch",
    "embed",
    "collect",
    "measure",
    "restore_point",
    "loose_ends",
];

/// The stages a done `narrate` starts.
///
/// `title` (the title generator, formerly `summarize`) takes the run's new top tile and writes the
/// session's title.
///
/// `read` is not queued per narration: reading runs as one batch per cycle
/// (`read_batch`, one process for a whole list of runs, so GLiNER2 loads once instead of once per
/// session). Leaving per-session `read` here would pile up unstarted jobs in `jobs` and make
/// the dashboard show a permanently backed-up stage.
pub const AFTER_NARRATE: [&str; 1] = ["title"];

/// The stages that process a session — narrate it, summarise and title it, read it — and so run only
/// for a session the classifier says to distil.
///
/// Every way such a job comes to exist goes through [`Queue::admits`]: intake's narrate, the narrate a
/// flush's rebuild queues, a done narrate's summarize, the night's catch-up poke and its two read
/// sweeps, and `POST /queue/enqueue`, which the hourly cycle uses. A job that is pending from before is
/// asked again when it would start, and cancelled if the answer is no. An agent run or a session where
/// nothing was said is stored raw and nothing more: no job is made for it.
pub const PROCESSING: [&str; 6] = ["narrate", "title", "tile", "objects", "read", "embed"];

/// Stages that read or write `hot_buffer` / `node_embedding` (directly or via the Memory Builder)
/// and therefore must be paused and drained before re-dimensioning vector tables.
pub const REDIM_DRAIN_STAGES: [&str; 8] = [
    "narrate",
    "title",
    "tile",
    "objects",
    "read",
    "read_batch",
    "embed",
    "loose_ends",
];

/// RAII guard returned by [`Queue::pause_and_drain_for_redim`].
///
/// Holds an in-memory `redim_hold` gate so `Queue::tick` refuses to start any stage in
/// [`REDIM_DRAIN_STAGES`] without mutating persisted `state/queue.json` pause flags (preventing
/// a crash mid-swap from leaving stages permanently paused and preserving any manual pause made
/// mid-drain). On drop — via success, error, timeout, or panic — releases the gate and wakes the
/// scheduler.
pub struct RedimPauseGuard {
    queue: Arc<Queue>,
}

impl Drop for RedimPauseGuard {
    fn drop(&mut self) {
        self.queue.redim_hold.fetch_sub(1, Ordering::SeqCst);
        self.queue.notify.notify_one();
    }
}

/// The classifier's answer for one session: its class in `decisions.toml` and that class's verdict.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Class {
    /// The session asked about.
    #[serde(default)]
    pub session: String,
    /// The class: `conversation`, `agent-run`, `no-conversation`, …
    pub class: String,
    /// `distil`, `exclude` or `undecided`. Only `distil` is processed.
    pub verdict: String,
}

impl Class {
    /// Whether this session may be narrated, summarised, titled or read.
    pub fn processed(&self) -> bool {
        self.verdict == "distil"
    }
}

/// The `[classifier]` entry of `stages.toml`: the command that answers for a session's class, given
/// its facts as one line of JSON on stdin (`policy.py verdict`).
#[derive(Clone, Debug, Serialize)]
pub struct ClassifierDef {
    /// The child's working directory, relative to the spike folder.
    pub cwd: Option<String>,
    /// The argv.
    pub command: Vec<String>,
    /// How long one answer may take.
    pub timeout_s: u64,
}

#[derive(Deserialize)]
struct ClassifierFile {
    classifier: Option<ClassifierEntry>,
}

#[derive(Deserialize)]
struct ClassifierEntry {
    cwd: Option<String>,
    command: Vec<String>,
    timeout_s: Option<u64>,
}

/// Read the `[classifier]` entry of `stages.toml`, if it has one, refusing a `cwd` outside the spike.
///
/// With no entry nothing is gated, as a stage with no entry has no tool; the queue says so when it
/// opens. The spike's own `stages.toml` has one.
pub fn read_classifier(path: &Path, spike_dir: &Path) -> Result<Option<ClassifierDef>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("stages.toml: {} ({e})", path.display()))?;
    let parsed: ClassifierFile = toml::from_str(&text).map_err(|e| format!("stages.toml: {e}"))?;
    let Some(entry) = parsed.classifier else { return Ok(None) };
    if let Some(cwd) = &entry.cwd {
        check_inside(cwd, spike_dir).map_err(|e| format!("stages.toml: classifier: {e}"))?;
    }
    if entry.command.is_empty() {
        return Err("stages.toml: classifier: an empty command".into());
    }
    Ok(Some(ClassifierDef { cwd: entry.cwd, command: entry.command, timeout_s: entry.timeout_s.unwrap_or(60) }))
}

/// Ask the classifier about one session: its facts in on stdin as one line of JSON, one line of JSON
/// out. Any failure is an `Err`, and the caller treats it as "not processed".
pub async fn ask_classifier(def: &ClassifierDef, spike_dir: &Path, facts: &serde_json::Value) -> Result<Class, String> {
    use tokio::io::AsyncWriteExt;
    let cwd = def.cwd.as_deref().map(|c| spike_dir.join(c)).unwrap_or_else(|| spike_dir.to_path_buf());
    let mut cmd = tokio::process::Command::new(&def.command[0]);
    cmd.args(&def.command[1..])
        .current_dir(&cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", def.command[0]))?;
    let (pid, started) = (child.id().unwrap_or(0), std::time::Instant::now());
    store::readlog::proc_event(serde_json::json!({"event": "start", "what": "classifier", "pid": pid,
        "sessions": 1, "session": facts.get("session")}));
    let line = format!("{}\n", facts);
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(line.as_bytes()).await.map_err(|e| format!("the classifier's stdin: {e}"))?;
    }
    let out = tokio::time::timeout(Duration::from_secs(def.timeout_s), child.wait_with_output())
        .await
        .map_err(|_| format!("the classifier gave no answer in {} s", def.timeout_s))?
        .map_err(|e| format!("the classifier: {e}"))?;
    store::readlog::proc_event(serde_json::json!({"event": "end", "what": "classifier", "pid": pid,
        "secs": started.elapsed().as_secs_f64(), "outcome": format!("{:?}", out.status.code())}));
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("the classifier exited {}: {}", out.status, err.lines().last().unwrap_or("")));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().find(|l| !l.trim().is_empty()).ok_or("the classifier answered nothing")?;
    serde_json::from_str::<Class>(first).map_err(|e| format!("the classifier's answer {first:?}: {e}"))
}

/// [`ask_classifier`] for many sessions in one start of the classifier: one fact row per line in, one
/// answer per line out, in the same order (one classifier invocation per save batch).
pub async fn ask_classifier_many(
    def: &ClassifierDef,
    spike_dir: &Path,
    facts: &[serde_json::Value],
) -> Result<Vec<Class>, String> {
    use tokio::io::AsyncWriteExt;
    if facts.is_empty() {
        return Ok(Vec::new());
    }
    let cwd = def.cwd.as_deref().map(|c| spike_dir.join(c)).unwrap_or_else(|| spike_dir.to_path_buf());
    let mut cmd = tokio::process::Command::new(&def.command[0]);
    cmd.args(&def.command[1..])
        .current_dir(&cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", def.command[0]))?;
    let (pid, started) = (child.id().unwrap_or(0), std::time::Instant::now());
    store::readlog::proc_event(serde_json::json!({"event": "start", "what": "classifier", "pid": pid,
        "sessions": facts.len()}));
    let mut input = String::new();
    for f in facts {
        input.push_str(&f.to_string());
        input.push('\n');
    }
    let mut stdin = child.stdin.take().ok_or("the classifier has no stdin")?;
    let writer = tokio::spawn(async move {
        let r = stdin.write_all(input.as_bytes()).await;
        drop(stdin);
        r
    });
    // The time allowed grows with the list: one answer's allowance, plus a second per hundred rows.
    let allowed = def.timeout_s + (facts.len() as u64) / 100;
    let out = tokio::time::timeout(Duration::from_secs(allowed), child.wait_with_output())
        .await
        .map_err(|_| format!("the classifier gave no answer in {allowed} s"))?
        .map_err(|e| format!("the classifier: {e}"))?;
    store::readlog::proc_event(serde_json::json!({"event": "end", "what": "classifier", "pid": pid,
        "secs": started.elapsed().as_secs_f64(), "outcome": format!("{:?}", out.status.code())}));
    writer
        .await
        .map_err(|e| format!("the classifier's stdin: {e}"))?
        .map_err(|e| format!("the classifier's stdin: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("the classifier exited {}: {}", out.status, err.lines().last().unwrap_or("")));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let answers: Vec<Class> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Class>(l).map_err(|e| format!("the classifier's answer {l:?}: {e}")))
        .collect::<Result<_, _>>()?;
    if answers.len() != facts.len() {
        return Err(format!("the classifier answered {} of {} rows", answers.len(), facts.len()));
    }
    Ok(answers)
}

/// The queue keeps no table upkeep state: on a table bucket SeaweedFS's worker handles
/// compaction, index folding and pruning, and the flush is the only writer of the block tables.

/// One stage's entry in `stages.toml`.
#[derive(Clone, Debug, Serialize)]
pub struct StageDef {
    /// The stage's name.
    pub name: String,
    /// The child's working directory, relative to the spike folder.
    pub cwd: Option<String>,
    /// `session` or `store`.
    pub source_kind: String,
    /// The argv, or `None` for the one in-process stage.
    pub command: Option<Vec<String>>,
    /// How many of this stage's processes may run at once.
    pub parallelism: usize,
    /// How long one job may run before the queue kills its process group.
    pub timeout_s: Option<u64>,
}

#[derive(Deserialize)]
struct StagesFile {
    #[serde(default)]
    stages: HashMap<String, StageEntry>,
}

#[derive(Deserialize)]
struct StageEntry {
    cwd: Option<String>,
    source_kind: Option<String>,
    command: Option<Vec<String>>,
    parallelism: Option<usize>,
    timeout_s: Option<u64>,
}

/// Read `stages.toml`, refusing any `cwd` that leaves the spike folder.
pub fn read_stages(path: &Path, spike_dir: &Path) -> Result<HashMap<String, StageDef>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("stages.toml: {} ({e})", path.display()))?;
    let parsed: StagesFile = toml::from_str(&text).map_err(|e| format!("stages.toml: {e}"))?;
    let mut out = HashMap::new();
    for (name, entry) in parsed.stages {
        if let Some(cwd) = &entry.cwd {
            check_inside(cwd, spike_dir).map_err(|e| format!("stages.toml: {name}: {e}"))?;
        }
        out.insert(
            name.clone(),
            StageDef {
                name,
                cwd: entry.cwd,
                source_kind: entry.source_kind.unwrap_or_else(|| "session".into()),
                command: entry.command,
                parallelism: entry.parallelism.unwrap_or(1).max(1),
                timeout_s: entry.timeout_s,
            },
        );
    }
    Ok(out)
}

/// A `cwd` must resolve inside the spike folder: no absolute path, no climbing out with `..`.
fn check_inside(cwd: &str, spike_dir: &Path) -> Result<PathBuf, String> {
    let p = Path::new(cwd);
    if p.is_absolute() || p.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err("cwd leaves the spike folder".into());
    }
    let joined = spike_dir.join(p);
    let real = joined.canonicalize().unwrap_or(joined);
    let base = spike_dir.canonicalize().unwrap_or_else(|_| spike_dir.to_path_buf());
    if !real.starts_with(&base) {
        return Err("cwd leaves the spike folder".into());
    }
    Ok(real)
}

/// When a job ended, or when it started if it never finished.
fn job_time(j: &Job) -> &str {
    if j.row.finished.is_empty() { &j.row.started } else { &j.row.finished }
}

/// Was this failure recovered — did the same work later succeed?
///
/// The same stage, the same session and the same table, finishing after the failure. Lives here as
/// a free function over a plain list so that BOTH readers share one rule: `/health`'s overall count
/// and `/queue`'s per-stage counts. They were written separately once, and only the first was
/// taught this, so the Manager kept showing a red number that only ever went up.
pub fn recovered_by_later_success(failed: &Job, jobs: &[Job]) -> bool {
    let failed_at = job_time(failed);
    jobs.iter().any(|d| {
        d.row.status == "done"
            && d.row.kind == failed.row.kind
            && d.row.session == failed.row.session
            && d.table == failed.table
            && job_time(d) > failed_at
    })
}

/// One job, as the service knows it: the `jobs` row plus the two fields the table has no column
/// for (section 12, note 4).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Job {
    /// The `jobs` row.
    #[serde(flatten)]
    pub row: JobRow,
    /// `session` or `store`, from `stages.toml`.
    #[serde(default)]
    pub source_kind: String,
    /// The writer whose post caused an intake job, or `""`.
    #[serde(default)]
    pub writer: String,
    /// The table a `compact` job works on, or `""`.
    ///
    /// Kept on the job so two compactions are told apart without reading a file for each: a failed
    /// compaction of `raw` must not be counted as recovered by a successful compaction of `jobs`.
    #[serde(default)]
    pub table: String,
}

/// What a caller asks the queue to run.
#[derive(Clone, Debug, Default)]
pub struct EnqueueRequest {
    /// The stage.
    pub stage: String,
    /// The session, for a session stage.
    pub session: String,
    /// A run id, when the request carries one.
    pub run: String,
    /// A recipe fingerprint, when the request carries one.
    pub fingerprint: String,
    /// A token budget, when the request carries one.
    pub budget: String,
    /// The writer, for an intake job.
    pub writer: String,
    /// The table a `compact` job works on: the one thing that job is about.
    pub table: String,
    /// Asked by the loose-ends check: a narration it asks for runs even when the conversation holds
    /// nothing new since its last narration, because what it found (a grown beat) is in what is already there.
    pub loose_end: bool,
}

/// What the service must do for a stage the queue cannot run as a process: today, `intake`.
pub trait InProcessStage: Send + Sync {
    /// Run the stage for one job. `Ok(detail)` is done, `Err(detail)` is failed; both are written
    /// into the log the queue opened.
    fn run(&self, job: Job) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send>>;
    /// Called after any job of a session finishes, with its stage, so the session list can refresh
    /// what that stage could have changed.
    fn touched(&self, session: String, stage: String);

    /// How many messages the store holds for `session`, from the session list kept in memory;
    /// `None` when the list does not know it.
    fn messages_of(&self, _session: &str) -> Option<usize> {
        None
    }
    /// The newest run of a session, whatever narrated its first beats, which a narrate job extends
    /// (narration extends the newest run rather than minting a new one); `Ok(None)` when the session has none.
    fn newest_run(&self, session: String) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send>>;
    /// The sessions the catch-up poke should distil after the nightly prune: distilled before and
    /// since fallen behind, furthest behind first, at most `cap` of them.
    fn behind_distilled(&self, cap: usize) -> Pin<Box<dyn Future<Output = Vec<String>> + Send>>;
    /// The weekly sweep's arc: every distilled session in id order, starting after `after` and
    /// wrapping at the end, at most `cap` of them.
    fn distilled_after(
        &self,
        after: String,
        cap: usize,
    ) -> Pin<Box<dyn Future<Output = Vec<String>> + Send>>;
    /// What the store holds about a session, as the classifier reads it: its `session_stats` row
    /// with `turns` and `replies` counted from `raw` (`policy.py verdict`'s fact row). `Ok(None)` when
    /// the service has no store to ask. Only asked when `stages.toml` names a classifier.
    fn session_facts(
        &self,
        _session: String,
    ) -> Pin<Box<dyn Future<Output = Result<Option<serde_json::Value>, String>> + Send>> {
        Box::pin(async { Ok(None) })
    }
}

/// What [`Queue::enqueue_processing`] did.
#[derive(Clone, Debug)]
pub enum Enqueued {
    /// A job was made.
    Queued(Job),
    /// One of this stage was already pending for the session; nothing was made.
    Pending,
    /// The classifier said no, or could not be asked: nothing was made, for this reason.
    Refused(String),
}

struct QueueState {
    jobs: Vec<Job>,
    paused: HashSet<String>,
    running: HashSet<String>,
    /// Stages being queued in the background, and how far each has got.
    queuing: HashMap<String, Queuing>,
}

/// A background queuing's progress, as `GET /queue` reports it: a caller checks this rather than
/// holding a request open (callers poll status rather than waiting on a long-lived request).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Queuing {
    /// Still working.
    pub active: bool,
    /// Sessions that wanted a job.
    pub total: usize,
    /// Jobs made (written in one batch).
    pub queued: usize,
    /// Sessions skipped because a job of the stage was already waiting.
    pub skipped: usize,
    /// What went wrong, if it did; empty when it did not.
    pub error: String,
    pub started: String,
    pub finished: String,
}

/// The queue.
pub struct Queue {
    cfg: Config,
    store: Option<Store>,
    stages: RwLock<HashMap<String, StageDef>>,
    state: Mutex<QueueState>,
    notify: Notify,
    /// Every job transition, for anyone watching. Separate from `notify`, which wakes the scheduler
    /// and is single-consumer: a dashboard must not be able to swallow the wake-up the queue needs.
    /// Lagging subscribers lose old events rather than holding the queue up — a watcher that cannot
    /// keep pace is a watcher's problem.
    events: broadcast::Sender<String>,
    seq: AtomicU64,
    host: String,
    in_process: OnceLock<Arc<dyn InProcessStage>>,
    /// The `[classifier]` of `stages.toml`: what [`Queue::admits`] asks.
    classifier: RwLock<Option<ClassifierDef>>,
    /// Status changes not yet written to the `jobs` table, by job id: written together every
    /// [`JOB_STATUS_EVERY`]. A job's creation is written at once.
    dirty: Mutex<HashMap<String, JobRow>>,
    /// Serializes `write_statuses` across synchronous terminal commits, the 60s flush timer,
    /// and graceful shutdown so concurrent Lance appends to `jobs` never race (Guard 2c).
    jobs_flush_lock: tokio::sync::Mutex<()>,
    /// When the narrate stage was last switched on: the start of this pass.
    narrate_pass: Mutex<String>,
    /// Per session, the message count at which its last narration finished, kept in
    /// `state/narrate_idle.json`. A narration is not started again until the session holds more — unless the
    /// last one stopped at its call cap, which leaves work for the next.
    narrate_idle: Mutex<HashMap<String, usize>>,
    /// The distillation service's connection and the jobs in its hands.
    pub distiller: Arc<crate::distill::Distiller>,
    /// The store's settings, for the caps (`store.model_call_cap`, `store.nightly_poke_max`); set once the
    /// service is built. Unset (a test's queue alone): the environment's values, else no cap.
    settings: OnceLock<Arc<crate::settings::Settings>>,
    /// Active vector-table re-dimensioning hold count; while > 0, `tick` never starts [`REDIM_DRAIN_STAGES`].
    redim_hold: AtomicUsize,
}

/// How often the status changes of running and finished jobs are written, in one write.
/// Batching avoids writing a separate table version for every job start and finish.
pub const JOB_STATUS_EVERY: Duration = Duration::from_secs(60);

impl Queue {
    /// The store's settings, from now on (the service sets them once it is built).
    pub fn set_settings(&self, s: Arc<crate::settings::Settings>) {
        let _ = self.settings.set(s);
    }

    /// Model calls one job may make, and where that came from: `DT_MODEL_CALL_CAP`, else
    /// `store.model_call_cap`. Read at each job, so a change applies from the next one.
    pub fn model_call_cap(&self) -> crate::config::Sourced<Option<u64>> {
        match self.settings.get() {
            Some(s) => self.cfg.model_call_cap(s),
            None => crate::config::Sourced {
                value: self.cfg.overrides.model_call_cap,
                source: "DT_MODEL_CALL_CAP (no settings)".into(),
            },
        }
    }

    /// Sessions the nightly catch-up may send to a model: `DT_POKE_MAX`, else `store.nightly_poke_max`.
    pub fn poke_max(&self) -> crate::config::Sourced<usize> {
        match self.settings.get() {
            Some(s) => self.cfg.poke_max(s),
            None => crate::config::Sourced {
                value: self.cfg.overrides.poke_max.unwrap_or(crate::config::DEFAULT_POKE_MAX),
                source: "DT_POKE_MAX (no settings)".into(),
            },
        }
    }

    /// Open the queue: read `stages.toml`, read back the paused flags, load the `jobs` table, and
    /// reconcile any `running` row of this host whose process is gone.
    pub async fn open(cfg: &Config, store: Option<Store>) -> Result<Arc<Queue>, String> {
        let stages = read_stages(&cfg.stages_file, &cfg.spike_dir)?;
        let classifier = read_classifier(&cfg.stages_file, &cfg.spike_dir)?;
        match &classifier {
            Some(c) => println!(
                "queue :: the classifier is {} (in {}): only a session it says to distil is narrated, \
                 summarised or read",
                c.command.join(" "),
                c.cwd.as_deref().unwrap_or(".")
            ),
            None => println!("queue :: stages.toml names no [classifier]: every session is processed"),
        }
        let paused: HashSet<String> = std::fs::read_to_string(cfg.queue_flags())
            .ok()
            .and_then(|t| serde_json::from_str::<Vec<String>>(&t).ok())
            .unwrap_or_default()
            .into_iter()
            .collect();

        let host = hostname();
        let mut jobs: Vec<Job> = Vec::new();
        if let Some(s) = &store {
            for row in s.all_jobs().await.map_err(|e| e.to_string())? {
                let side = read_side(cfg, &row.id);
                let table = read_args(cfg, &row.id).table;
                jobs.push(Job { row, source_kind: side.0, writer: side.1, table });
            }
        }
        jobs.sort_by(|a, b| a.row.started.cmp(&b.row.started));
        // Legacy `summarize` jobs still waiting run as `title`.
        for j in jobs.iter_mut() {
            if j.row.kind == "summarize" && (j.row.status == "pending" || j.row.status == "running") {
                j.row.kind = "title".into();
            }
        }

        let q = Arc::new(Queue {
            cfg: cfg.clone(),
            store,
            stages: RwLock::new(stages),
            state: Mutex::new(QueueState { jobs, paused, running: HashSet::new(), queuing: HashMap::new() }),
            notify: Notify::new(),
            events: broadcast::channel(256).0,
            seq: AtomicU64::new(0),
            host,
            in_process: OnceLock::new(),
            distiller: Arc::new(crate::distill::Distiller::from_env()),
            settings: OnceLock::new(),
            redim_hold: AtomicUsize::new(0),
            classifier: RwLock::new(classifier),
            dirty: Mutex::new(HashMap::new()),
            jobs_flush_lock: tokio::sync::Mutex::new(()),
            narrate_pass: Mutex::new(String::new()),
            narrate_idle: Mutex::new(
                std::fs::read_to_string(cfg.narrate_idle_state())
                    .ok()
                    .and_then(|t| serde_json::from_str(&t).ok())
                    .unwrap_or_default(),
            ),
        });
        q.reconcile().await;
        let weak = Arc::downgrade(&q);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(JOB_STATUS_EVERY).await;
                let Some(q) = weak.upgrade() else { break };
                q.write_statuses().await;
            }
        });
        Ok(q)
    }

    /// Give the queue the service's own in-process stage worker.
    pub fn set_in_process(&self, w: Arc<dyn InProcessStage>) {
        let _ = self.in_process.set(w);
    }

    /// A `running` row of this host whose pid is gone cannot report itself: fail it, and say so.
    async fn reconcile(&self) {
        let stale: Vec<Job> = {
            let st = self.state.lock().unwrap();
            st.jobs
                .iter()
                .filter(|j| j.row.status == "running" && j.row.host == self.host && !pid_alive(j.row.pid))
                .cloned()
                .collect()
        };
        for mut j in stale {
            let detail = format!("killed — process gone (pid {})", j.row.pid);
            j.row.status = "failed".into();
            j.row.detail = detail;
            j.row.finished = now();
            self.save(&j).await;
        }
    }

    /// The stage definitions as read.
    pub fn stages(&self) -> HashMap<String, StageDef> {
        self.stages.read().unwrap().clone()
    }

    /// Whether a stage has a tool: an entry with a command, or the in-process `intake` entry.
    pub fn has_tool(&self, stage: &str) -> bool {
        self.stages.read().unwrap().contains_key(stage)
    }

    /// Re-read `stages.toml`; running jobs finish under the old commands.
    pub fn reload(&self) -> Result<Vec<String>, String> {
        let stages = read_stages(&self.cfg.stages_file, &self.cfg.spike_dir)?;
        let classifier = read_classifier(&self.cfg.stages_file, &self.cfg.spike_dir)?;
        let mut names: Vec<String> = stages.keys().cloned().collect();
        names.sort();
        *self.stages.write().unwrap() = stages;
        *self.classifier.write().unwrap() = classifier;
        self.notify.notify_one();
        Ok(names)
    }

    /// How many failures are still failures: a `failed` job with no **later** successful job of the
    /// same stage, session and table.
    ///
    /// The failed rows stay in the table and stay in the job history; they simply stop counting as
    /// current failures. A count that is permanently red is a count nobody reads, which is when a
    /// real failure slips past.
    ///
    /// This is derived from the job list rather than written onto the rows when the later job
    /// succeeds. The queue already holds every job in memory for the Manager, so it is a scan of a
    /// few hundred structs and not a table scan; it needs no column the `jobs` table does not have;
    /// and it cannot go stale across a restart or miss a row this process did not write itself.
    pub fn failed_unrecovered(&self) -> usize {
        let st = self.state.lock().unwrap();
        st.jobs
            .iter()
            .filter(|f| f.row.status == "failed")
            .filter(|f| !recovered_by_later_success(f, &st.jobs))
            .count()
    }

    /// Actionable unrecovered failures for overall health: excludes jobs that stopped
    /// solely because their required model settings were intentionally left unset.
    pub fn failed_unrecovered_actionable(&self) -> usize {
        let st = self.state.lock().unwrap();
        st.jobs
            .iter()
            .filter(|f| f.row.status == "failed")
            .filter(|f| !crate::health::is_unset_model_failure(&f.row.detail))
            .filter(|f| !recovered_by_later_success(f, &st.jobs))
            .count()
    }

    /// Every job, newest first.
    pub fn jobs(&self) -> Vec<Job> {
        let st = self.state.lock().unwrap();
        let mut jobs = st.jobs.clone();
        jobs.sort_by(|a, b| b.row.started.cmp(&a.row.started).then(b.row.id.cmp(&a.row.id)));
        jobs
    }

    /// One job by id.
    pub fn job(&self, id: &str) -> Option<Job> {
        self.state.lock().unwrap().jobs.iter().find(|j| j.row.id == id).cloned()
    }

    /// Which stages are paused.
    pub fn paused(&self) -> HashSet<String> {
        self.state.lock().unwrap().paused.clone()
    }

    /// Pause or resume a stage. The flag lives in `state/queue.json`, never on a row.
    pub fn set_paused(&self, stage: &str, paused: bool) {
        {
            let mut st = self.state.lock().unwrap();
            if paused {
                st.paused.insert(stage.to_string());
            } else {
                // Switching narration on starts a pass: each session is narrated at most once in it.
                if stage == "narrate" && st.paused.contains(stage) {
                    *self.narrate_pass.lock().unwrap() = now();
                }
                st.paused.remove(stage);
            }
            let list: Vec<String> = st.paused.iter().cloned().collect();
            let _ = std::fs::write(self.cfg.queue_flags(), serde_json::to_string(&list).unwrap_or_default());
        }
        self.notify.notify_one();
    }

    /// Hold all stages that can write or read `hot_buffer` / `node_embedding` strictly in memory,
    /// and wait until any already-running jobs in those stages finish.
    ///
    /// Returns an RAII [`RedimPauseGuard`] that keeps those stages gated via `redim_hold` without
    /// writing persisted pause flags to `state/queue.json`. If running jobs do not drain within
    /// `timeout`, the guard is dropped immediately and `Err` lists the still-running jobs.
    pub async fn pause_and_drain_for_redim(
        self: &Arc<Self>,
        timeout: Duration,
    ) -> Result<RedimPauseGuard, Vec<String>> {
        self.redim_hold.fetch_add(1, Ordering::SeqCst);
        let guard = RedimPauseGuard { queue: self.clone() };

        let deadline = Instant::now() + timeout;
        loop {
            let active = self.running_redim_jobs();
            if active.is_empty() {
                return Ok(guard);
            }
            let now = Instant::now();
            if now >= deadline {
                drop(guard);
                return Err(active);
            }
            let step = Duration::from_millis(50).min(deadline - now);
            tokio::time::sleep(step).await;
        }
    }

    /// Running jobs belonging to [`REDIM_DRAIN_STAGES`], formatted for logs and conflict errors.
    pub fn running_redim_jobs(&self) -> Vec<String> {
        let st = self.state.lock().unwrap();
        st.jobs
            .iter()
            .filter(|j| {
                j.row.status == "running" && REDIM_DRAIN_STAGES.contains(&j.row.kind.as_str())
            })
            .map(|j| format!("{} ({})", j.row.kind, j.row.id))
            .collect()
    }

    /// Each stage's background queuing, as far as it has got.
    pub fn queuing(&self) -> HashMap<String, Queuing> {
        self.state.lock().unwrap().queuing.clone()
    }

    /// Queue one job of `stage` for every session given that has none of that stage waiting, all in
    /// ONE store write, in the background. Returns at once; the progress is [`Queue::queuing`].
    ///
    /// Refused (`Err`) while a queuing of the same stage is still working, so two callers cannot
    /// double it. Only for a stage that is not [`PROCESSING`]: those ask the classifier per session.
    pub fn enqueue_many_in_background(self: &Arc<Self>, stage: &str, sessions: Vec<String>) -> Result<Queuing, String> {
        if PROCESSING.contains(&stage) {
            return Err(format!("{stage} asks the classifier per session; it is not queued in bulk"));
        }
        let start = Queuing { active: true, total: sessions.len(), started: now(), ..Default::default() };
        {
            let mut st = self.state.lock().unwrap();
            if st.queuing.get(stage).is_some_and(|q| q.active) {
                return Err(format!("a queuing of {stage} is already working"));
            }
            st.queuing.insert(stage.to_string(), start.clone());
        }
        let q = Arc::clone(self);
        let stage = stage.to_string();
        tokio::spawn(async move {
            let mut made: Vec<Job> = Vec::new();
            let mut skipped = 0usize;
            {
                let mut st = q.state.lock().unwrap();
                let waiting: HashSet<String> = st
                    .jobs
                    .iter()
                    .filter(|j| j.row.status == "pending" && j.row.kind == stage)
                    .map(|j| j.row.session.clone())
                    .collect();
                let mut seen = HashSet::new();
                for s in sessions {
                    if waiting.contains(&s) || !seen.insert(s.clone()) {
                        skipped += 1;
                        continue;
                    }
                    let req = EnqueueRequest { stage: stage.clone(), session: s, ..Default::default() };
                    made.push(q.new_job(&req));
                }
                st.jobs.extend(made.iter().cloned());
            }
            for j in &made {
                write_side(&q.cfg, j);
                let req = EnqueueRequest { stage: stage.clone(), session: j.row.session.clone(), ..Default::default() };
                write_args(&q.cfg, &j.row.id, &req);
            }
            let mut error = String::new();
            if let (Some(s), false) = (&q.store, made.is_empty()) {
                let rows: Vec<JobRow> = made.iter().map(|j| j.row.clone()).collect();
                match s.write_jobs(&rows).await {
                    Ok(v) => println!("store write :: jobs {} rows -> version {v} ({stage} queued in one write)", rows.len()),
                    Err(e) => {
                        error = format!("the jobs could not be written: {e}");
                        eprintln!("store write :: jobs {} rows failed: {e}", rows.len());
                    }
                }
            }
            println!("queue :: {stage}: {} queued, {skipped} already waiting{}", made.len(),
                     if error.is_empty() { String::new() } else { format!(" — {error}") });
            {
                let mut st = q.state.lock().unwrap();
                if let Some(p) = st.queuing.get_mut(&stage) {
                    p.active = false;
                    p.queued = made.len();
                    p.skipped = skipped;
                    p.error = error;
                    p.finished = now();
                }
            }
            q.notify.notify_one();
        });
        Ok(start)
    }

    /// The narration decision for many sessions at once, from facts the caller already holds: one start
    /// of the classifier for the whole list. Each session maps to `Ok` when it may be
    /// processed, or the reason it is not. With no classifier named, every session may.
    pub async fn admit_many(&self, facts: Vec<(String, serde_json::Value)>) -> HashMap<String, Result<(), String>> {
        let mut out = HashMap::new();
        let Some(def) = self.classifier.read().unwrap().clone() else {
            for (s, _) in facts {
                out.insert(s, Ok(()));
            }
            return out;
        };
        if self.distiller.takes_jobs() {
            // Ask the distillation service for each session concurrently (it answers them between jobs).
            let asks = facts.iter().map(|(s, _)| self.decide_in_service(s));
            let answers = futures::future::join_all(asks).await;
            let mut all = true;
            for ((s, _), a) in facts.iter().zip(answers.iter()) {
                match a {
                    Some(Ok(c)) if c.processed() => {
                        out.insert(s.clone(), Ok(()));
                    }
                    Some(Ok(c)) => {
                        out.insert(s.clone(), Err(format!("{s} is {} ({}): stored raw, not processed", c.class, c.verdict)));
                    }
                    _ => all = false,
                }
            }
            if all {
                return out;
            }
            out.clear(); // it went away part way: the program answers for all of them, as before
        }
        let rows: Vec<serde_json::Value> = facts.iter().map(|(_, f)| f.clone()).collect();
        match ask_classifier_many(&def, &self.cfg.spike_dir, &rows).await {
            Ok(answers) => {
                for ((s, _), c) in facts.into_iter().zip(answers) {
                    let v = if c.processed() {
                        Ok(())
                    } else {
                        Err(format!("{s} is {} ({}): stored raw, not processed", c.class, c.verdict))
                    };
                    out.insert(s, v);
                }
            }
            Err(e) => {
                for (s, _) in facts {
                    out.insert(s.clone(), Err(format!("{s}: the classifier could not be asked ({e}), so it is not processed")));
                }
            }
        }
        out
    }

    /// Queue one job of `stage` for each session given that has none of that stage waiting, written to the
    /// store in ONE write. Returns (queued, already waiting). The caller has decided the
    /// sessions may be processed.
    pub async fn enqueue_many_now(&self, stage: &str, sessions: &[String]) -> (usize, usize) {
        let mut made: Vec<Job> = Vec::new();
        let mut waiting_n = 0usize;
        {
            let mut st = self.state.lock().unwrap();
            let waiting: HashSet<String> = st
                .jobs
                .iter()
                .filter(|j| j.row.status == "pending" && j.row.kind == stage)
                .map(|j| j.row.session.clone())
                .collect();
            let mut seen = HashSet::new();
            for s in sessions {
                if waiting.contains(s) || !seen.insert(s.clone()) {
                    waiting_n += 1;
                    continue;
                }
                made.push(self.new_job(&EnqueueRequest { stage: stage.to_string(), session: s.clone(), ..Default::default() }));
            }
            st.jobs.extend(made.iter().cloned());
        }
        for j in &made {
            write_side(&self.cfg, j);
            write_args(&self.cfg, &j.row.id, &EnqueueRequest { stage: stage.to_string(), session: j.row.session.clone(), ..Default::default() });
        }
        if let (Some(s), false) = (&self.store, made.is_empty()) {
            let rows: Vec<JobRow> = made.iter().map(|j| j.row.clone()).collect();
            match s.write_jobs(&rows).await {
                Ok(v) => println!("store write :: jobs {} rows -> version {v} ({stage} queued in one write)", rows.len()),
                Err(e) => eprintln!("store write :: jobs {} rows failed: {e}", rows.len()),
            }
        }
        if !made.is_empty() {
            self.notify.notify_one();
        }
        (made.len(), waiting_n)
    }

    /// Put a job in `pending`. The caller has already checked the stage has a tool.
    pub async fn enqueue(&self, req: EnqueueRequest) -> Job {
        let job = self.new_job(&req);
        self.state.lock().unwrap().jobs.push(job.clone());
        self.record(&job, &req).await;
        job
    }

    /// Put a job in `pending` **unless** this session already has one of this stage waiting, in
    /// which case nothing is enqueued and `None` comes back.
    ///
    /// Keeps at most one pending narrate per session: ten intakes in a row leave one narrate
    /// waiting, and the narrate that starts after them covers all of them, because `digest-run`
    /// reads the session as it stands when it starts. The check and the push happen under the one
    /// lock, so two intakes finishing together still leave one.
    ///
    /// A [`PROCESSING`] stage is made only for a session the classifier admits ([`Queue::admits`]);
    /// a refusal is `None` too, and printed with its reason.
    pub async fn enqueue_unless_pending(&self, req: EnqueueRequest) -> Option<Job> {
        match self.enqueue_processing(req).await {
            Enqueued::Queued(job) => Some(job),
            Enqueued::Pending | Enqueued::Refused(_) => None,
        }
    }

    /// [`Queue::enqueue_unless_pending`], saying which of the three happened.
    pub async fn enqueue_processing(&self, req: EnqueueRequest) -> Enqueued {
        if !req.session.is_empty() && !self.pending_for(&req.stage, &req.session).is_empty() {
            return Enqueued::Pending;
        }
        if let Err(why) = self.admits(&req.stage, &req.session).await {
            println!("queue :: no {} job: {why}", req.stage);
            return Enqueued::Refused(why);
        }
        let job = self.new_job(&req);
        {
            let mut st = self.state.lock().unwrap();
            if st.jobs.iter().any(|j| {
                j.row.status == "pending" && j.row.kind == req.stage && j.row.session == req.session
            }) {
                return Enqueued::Pending;
            }
            st.jobs.push(job.clone());
        }
        self.record(&job, &req).await;
        Enqueued::Queued(job)
    }

    /// What the loose-ends check asks for: one job of the stage for the conversation, made as any
    /// processing job is, marked as asked by the check. A job of the stage already waiting is marked instead, so
    /// the narration that runs knows it is not "nothing new".
    pub async fn enqueue_loose_end(&self, mut req: EnqueueRequest) -> Enqueued {
        req.loose_end = true;
        let got = self.enqueue_processing(req.clone()).await;
        if matches!(got, Enqueued::Pending) {
            for j in self.pending_for(&req.stage, &req.session) {
                let mut args = read_args(&self.cfg, &j.row.id);
                if !args.loose_end {
                    args.loose_end = true;
                    let path = self.cfg.state_dir.join("jobs").join(format!("{}.args.json", j.row.id.replace(':', "_")));
                    let _ = std::fs::write(path, serde_json::to_string(&args).unwrap_or_default());
                    append_log(&self.cfg.job_log(&j.row.id), "[queue] the loose-ends check asked for this job too\n");
                }
            }
        }
        got
    }

    /// Put a [`PROCESSING`] job in `pending` only if the classifier admits its session; any other
    /// stage as [`Queue::enqueue`] does.
    pub async fn enqueue_admitted(&self, req: EnqueueRequest) -> Result<Job, String> {
        self.admits(&req.stage, &req.session).await?;
        Ok(self.enqueue(req).await)
    }

    /// Whether a job of this stage may exist for this session: the one question every processing
    /// start asks.
    ///
    /// Only a [`PROCESSING`] stage with a session is asked about, and only when `stages.toml` names a
    /// classifier. The session's facts come from the store (its `session_stats` row, `turns` and
    /// `replies`), the answer from `decisions.toml` through `policy.py verdict`. `Ok` only for a
    /// `distil` verdict; a classifier that cannot be asked is a refusal, never a yes — what is not
    /// processed now stays raw and can be processed later, what is processed wrongly is billed.
    pub async fn admits(&self, stage: &str, session: &str) -> Result<(), String> {
        if !PROCESSING.contains(&stage) || session.is_empty() {
            return Ok(());
        }
        let Some(def) = self.classifier.read().unwrap().clone() else { return Ok(()) };
        if let Some(c) = self.decide_in_service(session).await {
            return match c {
                Ok(c) if c.processed() => Ok(()),
                Ok(c) => Err(format!("{session} is {} ({}): stored raw, not processed", c.class, c.verdict)),
                Err(e) => Err(format!("{session}: the classifier could not be asked ({e}), so it is not processed")),
            };
        }
        let Some(w) = self.in_process.get().cloned() else {
            return Err(format!("{session}: no store to read its facts from, so it is not processed"));
        };
        let facts = match w.session_facts(session.to_string()).await {
            Ok(Some(f)) => f,
            Ok(None) => return Err(format!("{session}: no store to read its facts from, so it is not processed")),
            Err(e) => return Err(format!("{session}: its facts could not be read ({e}), so it is not processed")),
        };
        match ask_classifier(&def, &self.cfg.spike_dir, &facts).await {
            Ok(c) if c.processed() => Ok(()),
            Ok(c) => Err(format!("{session} is {} ({}): stored raw, not processed", c.class, c.verdict)),
            Err(e) => Err(format!("{session}: the classifier could not be asked ({e}), so it is not processed")),
        }
    }

    /// The narration decision asked of the distillation service: `None` when it is not connected
    /// (or the old way is switched on), and the program is asked instead.
    async fn decide_in_service(&self, session: &str) -> Option<Result<Class, String>> {
        if !self.distiller.takes_jobs() {
            return None;
        }
        match self.distiller.decide(session).await {
            Ok(d) if d.status == "done" => match d.result {
                Some(v) => Some(serde_json::from_value::<Class>(v).map_err(|e| format!("its answer: {e}"))),
                None => Some(Ok(Class { session: session.into(), class: "unknown".into(), verdict: "no".into() })),
            },
            Ok(d) => Some(Err(d.error.unwrap_or(d.status))),
            // not connected, stuck, or gone part way: the classifier program answers instead
            Err(_) => None,
        }
    }

    /// The pending jobs of a stage for one session.
    pub fn pending_for(&self, stage: &str, session: &str) -> Vec<Job> {
        self.state
            .lock()
            .unwrap()
            .jobs
            .iter()
            .filter(|j| j.row.status == "pending" && j.row.kind == stage && j.row.session == session)
            .cloned()
            .collect()
    }

    /// The `pending` row a caller is about to hold, built but not yet in the queue.
    fn new_job(&self, req: &EnqueueRequest) -> Job {
        let source_kind = self
            .stages
            .read()
            .unwrap()
            .get(&req.stage)
            .map(|s| s.source_kind.clone())
            .unwrap_or_else(|| "session".into());
        let id = self.new_id("job");
        Job {
            row: JobRow {
                id: id.clone(),
                kind: req.stage.clone(),
                session: req.session.clone(),
                fingerprint: req.fingerprint.clone(),
                status: "pending".into(),
                detail: String::new(),
                started: now(),
                finished: String::new(),
                host: self.host.clone(),
                pid: 0,
                token: self.new_token(&id),
            },
            source_kind,
            writer: req.writer.clone(),
            table: req.table.clone(),
        }
    }

    /// Write a newly queued job's two side files and its row, and wake the scheduler.
    async fn record(&self, job: &Job, req: &EnqueueRequest) {
        write_side(&self.cfg, job);
        // The placeholders a command may name are kept beside the job, so a retry expands the same.
        write_args(&self.cfg, &job.row.id, req);
        self.save(job).await;
        self.notify.notify_one();
    }

    /// Put a failed job back in `pending`. Anything else is refused.
    pub async fn retry(&self, id: &str) -> Result<Job, String> {
        let mut job = self.job(id).ok_or_else(|| "no such job".to_string())?;
        if job.row.status != "failed" {
            return Err(format!("job is {}, not failed", job.row.status));
        }
        let log = self.cfg.job_log(&job.row.id);
        let n = read_retries(&log) + 1;
        append_log(&log, &format!("[queue] retry #{n}\n"));
        job.row.status = "pending".into();
        job.row.detail = String::new();
        job.row.finished = String::new();
        job.row.pid = 0;
        job.row.started = now();
        self.replace(&job);
        self.save(&job).await;
        self.notify.notify_one();
        Ok(job)
    }

    /// Cancel a pending job. A
    /// job that is not pending is refused: a running one is the scheduler's.
    pub async fn cancel(&self, id: &str) -> Result<Job, String> {
        let mut job = self.job(id).ok_or_else(|| "no such job".to_string())?;
        if job.row.status != "pending" {
            return Err(format!("job is {}, not pending", job.row.status));
        }
        append_log(&self.cfg.job_log(&job.row.id), "[queue] cancelled by request\n");
        job.row.status = "cancelled".into();
        job.row.detail = "cancelled by request".into();
        job.row.finished = now();
        self.replace(&job);
        self.save(&job).await;
        self.notify.notify_one();
        Ok(job)
    }

    /// Every failed job of a stage back to `pending`.
    pub async fn retry_stage(&self, stage: &str) -> usize {
        let ids: Vec<String> = self
            .state
            .lock()
            .unwrap()
            .jobs
            .iter()
            .filter(|j| j.row.kind == stage && j.row.status == "failed")
            .map(|j| j.row.id.clone())
            .collect();
        let mut n = 0;
        for id in ids {
            if self.retry(&id).await.is_ok() {
                n += 1;
            }
        }
        n
    }

    fn replace(&self, job: &Job) {
        let mut st = self.state.lock().unwrap();
        if let Some(slot) = st.jobs.iter_mut().find(|j| j.row.id == job.row.id) {
            *slot = job.clone();
        }
    }

    /// Mirror a job to the `jobs` table. Every store write is logged.
    /// Watch every job transition as it happens. The stream is a fact of the queue, not a poll of
    /// it: a subscriber is told when something moves and is otherwise silent.
    pub fn watch(&self) -> broadcast::Receiver<String> {
        self.events.subscribe()
    }

    async fn save(&self, job: &Job) {
        self.replace(job);
        // Told, not polled. A dashboard asking "what is happening now" every second is the thing
        // this exists to avoid.
        let _ = self.events.send(
            serde_json::json!({
                "job": job.row.id,
                "stage": job.row.kind,
                "status": job.row.status,
                "session": job.row.session,
                "table": job.table,
                "detail": job.row.detail,
                "at": now(),
            })
            .to_string(),
        );
        write_side(&self.cfg, job);
        if job.row.status != "pending" {
            // A start, a finish or a failure: written with the others at the next tick.
            self.dirty.lock().unwrap().insert(job.row.id.clone(), job.row.clone());
            // Guard 2c: commit terminal restore_point transitions synchronously so a restart
            // within the 60s tick window never resurrects an already-finished restore_point job.
            if self.cfg.mem_resilience
                && job.row.kind == "restore_point"
                && matches!(job.row.status.as_str(), "done" | "failed" | "cancelled")
            {
                self.write_statuses().await;
            }
            return;
        }
        if let Some(s) = &self.store {
            match s.write_job(&job.row).await {
                Ok(v) => println!(
                    "store write :: jobs 1 row -> version {v} ({} {})",
                    job.row.id, job.row.status
                ),
                Err(e) => eprintln!("store write :: jobs {} failed: {e}", job.row.id),
            }
        }
    }

    /// Write every status change since the last tick, in one write into `jobs`. A row that
    /// cannot be written goes back to wait for the next tick, unless a newer change replaced it.
    pub async fn write_statuses(&self) {
        let _flush_guard = self.jobs_flush_lock.lock().await;
        let batch: Vec<JobRow> = {
            let mut d = self.dirty.lock().unwrap();
            if d.is_empty() {
                return;
            }
            d.drain().map(|(_, r)| r).collect()
        };
        let Some(s) = &self.store else { return };
        match s.write_jobs(&batch).await {
            Ok(v) => println!("store write :: jobs {} status rows -> version {v} (one write)", batch.len()),
            Err(e) => {
                eprintln!("store write :: jobs {} status rows failed, kept for the next tick: {e}", batch.len());
                let mut d = self.dirty.lock().unwrap();
                for r in batch {
                    d.entry(r.id.clone()).or_insert(r);
                }
            }
        }
    }

    fn new_id(&self, prefix: &str) -> String {
        let n = self.seq.fetch_add(1, Ordering::SeqCst);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let digest = Sha256::digest(format!("{prefix}:{nanos}:{n}:{}", self.host).as_bytes());
        format!("{prefix}:{}", hex::encode(&digest[..6]))
    }

    fn new_token(&self, id: &str) -> String {
        hex::encode(&Sha256::digest(format!("token:{id}").as_bytes())[..6])
    }

    /// Run one session's oldest pending `intake` job to completion, here and now, without the
    /// scheduler: the per-session "flush now". A caller that enqueues and then wants the write
    /// done before it looks (a test, or a client that cannot wait half a second) uses this, and it
    /// leaves the row `done` or `failed` like any other, never `pending`.
    pub async fn run_pending_intake(self: &Arc<Queue>, session: &str) -> Option<Job> {
        let job = {
            let mut st = self.state.lock().unwrap();
            let found = st
                .jobs
                .iter_mut()
                .find(|j| j.row.kind == "intake" && j.row.status == "pending" && j.row.session == session)?;
            found.row.status = "running".into();
            found.clone()
        };
        let mut running = job.clone();
        running.row.status = "running".into();
        self.clone().run_job(running).await;
        self.job(&job.row.id)
    }

    /// The scheduler. One pass every half second, and at once when something is enqueued.
    pub fn spawn_scheduler(self: &Arc<Queue>) {
        let q = self.clone();
        tokio::spawn(async move {
            loop {
                q.tick().await;
                tokio::select! {
                    _ = q.notify.notified() => {}
                    _ = tokio::time::sleep(Duration::from_millis(500)) => {}
                }
            }
        });
    }

    /// Start whatever may start: a stage under its `parallelism`, a session with nothing of **that
    /// stage** running, oldest first, and never a paused stage.
    ///
    /// The lock is per session *per stage*, not per session: a
    /// session's intake job runs while that session's narrate runs, so a post is readable in
    /// seconds instead of waiting out a two-hour narration.
    async fn tick(self: &Arc<Queue>) {
        let starts: Vec<Job> = {
            let mut st = self.state.lock().unwrap();
            let stages = self.stages.read().unwrap().clone();
            let mut per_stage: HashMap<String, usize> = HashMap::new();
            let mut busy: HashSet<(String, String)> = HashSet::new();
            let mut running_kinds: Vec<String> = Vec::new();
            for j in st.jobs.iter().filter(|j| j.row.status == "running") {
                *per_stage.entry(j.row.kind.clone()).or_insert(0) += 1;
                running_kinds.push(j.row.kind.clone());
                if !j.row.session.is_empty() {
                    busy.insert((j.row.kind.clone(), j.row.session.clone()));
                }
            }
            let mut pending: Vec<Job> = st
                .jobs
                .iter()
                .filter(|j| j.row.status == "pending")
                .cloned()
                .collect();
            pending.sort_by(|a, b| a.row.started.cmp(&b.row.started));

            let mut chosen: Vec<Job> = Vec::new();
            // In the distillation service, one job at a time across its stages, and only while it is
            // connected (a job waits, pending, for it to come back).
            let to_service = self.distiller.takes_jobs();
            let mut distilling = to_service && running_kinds.iter().any(|k| crate::distill::work_stage(k).is_some());
            let redim_held = self.redim_hold.load(Ordering::SeqCst) > 0;
            for job in pending {
                let Some(def) = stages.get(&job.row.kind) else { continue };
                if st.paused.contains(&job.row.kind)
                    || (redim_held && REDIM_DRAIN_STAGES.contains(&job.row.kind.as_str()))
                {
                    continue;
                }
                if crate::distill::work_stage(&job.row.kind).is_some() {
                    if self.distiller.must_wait() {
                        continue;
                    }
                    if to_service {
                        if distilling {
                            continue;
                        }
                        distilling = true;
                    }
                }
                let running = per_stage.entry(job.row.kind.clone()).or_insert(0);
                if *running >= def.parallelism {
                    continue;
                }
                let lock = (job.row.kind.clone(), job.row.session.clone());
                if !job.row.session.is_empty() && busy.contains(&lock) {
                    continue;
                }
                // A read never starts beside its own session's narrate. The lock above is per
                // session *per stage*, which is right for intake — it
                // writes `raw` and nothing the distiller is holding — but a read of a session
                // whose narrate is still running would take the run's blocks half written, mint
                // points for the ones it saw, and write `node_embedding` while the distiller is
                // writing it too. So this one pair is excluded, in the only place that decides a
                // start. It is one-way: the read waits for the narrate, never the narrate for the
                // read, because the distillation is the paid work and everything else stays
                // out of its way. Like a blocked compaction, the read stays pending and is looked
                // at again next tick.
                if job.row.kind == "read"
                    && busy.contains(&("narrate".to_string(), job.row.session.clone()))
                {
                    continue;
                }
                *running += 1;
                running_kinds.push(job.row.kind.clone());
                if !job.row.session.is_empty() {
                    busy.insert(lock);
                }
                st.running.insert(job.row.id.clone());
                chosen.push(job);
            }
            // Mark them running in memory before the lock goes, so a second tick cannot re-pick.
            for c in &chosen {
                if let Some(slot) = st.jobs.iter_mut().find(|j| j.row.id == c.row.id) {
                    slot.row.status = "running".into();
                }
            }
            chosen
        };

        for mut job in starts {
            job.row.status = "running".into();
            job.row.started = now();
            let q = self.clone();
            tokio::spawn(async move { q.run_job(job).await });
        }
    }

    async fn run_job(self: Arc<Queue>, mut job: Job) {
        let def = self.stages.read().unwrap().get(&job.row.kind).cloned();
        let Some(def) = def else {
            job.row.status = "failed".into();
            job.row.detail = format!("no tool for stage {}", job.row.kind);
            job.row.finished = now();
            self.save(&job).await;
            return;
        };
        let log = self.cfg.job_log(&job.row.id);

        match def.command.clone() {
            None => {
                // The in-process stage: intake.
                job.row.pid = std::process::id() as i64;
                self.save(&job).await;
                append_log(&log, &format!("[queue] start (in process) {}\n", job.row.kind));
                let worker = self.in_process.get().cloned();
                let outcome = match worker {
                    Some(w) => w.run(job.clone()).await,
                    None => Err("no in-process worker for this stage".into()),
                };
                let (status, detail) = match outcome {
                    Ok(d) => ("done", d),
                    Err(d) => ("failed", d),
                };
                append_log(&log, &format!("[queue] {status}: {detail}\n"));
                job.row.status = status.into();
                job.row.detail = cut200(&detail);
                job.row.finished = now();
                self.save(&job).await;
                self.after(&job).await;
            }
            Some(argv) => {
                // A session is narrated at most once a pass, and only when it holds something the
                // last narration that found nothing did not see. Asked before anything is started.
                let messages_at_start =
                    self.in_process.get().and_then(|w| w.messages_of(&job.row.session));
                if let Some(why) = self.narrate_needless(&job, messages_at_start) {
                    let line = format!("not started: {why}");
                    println!("queue :: {} {}", job.row.id, line);
                    append_log(&log, &format!("[queue] {line}\n"));
                    job.row.status = "cancelled".into();
                    job.row.detail = cut200(&line);
                    job.row.finished = now();
                    self.save(&job).await;
                    self.notify.notify_one();
                    return;
                }
                // A job pending from before (made before the classifier was asked, or for a session
                // whose class has changed since) is asked again here, where processing would start.
                if let Err(why) = self.admits(&job.row.kind, &job.row.session).await {
                    let line = format!("not started: {why}");
                    println!("queue :: {} {}", job.row.id, line);
                    append_log(&log, &format!("[queue] {line}\n"));
                    job.row.status = "cancelled".into();
                    job.row.detail = cut200(&line);
                    job.row.finished = now();
                    self.save(&job).await;
                    self.after(&job).await;
                    return;
                }
                let args = read_args(&self.cfg, &job.row.id);
                let expanded: Vec<String> =
                    argv.iter().map(|a| expand(a, &job, &args, &self.cfg)).collect();
                let expanded = match self.narrate_extends(&job, &argv, expanded, &log).await {
                    Ok(v) => v,
                    Err(e) => {
                        append_log(&log, &format!("[queue] {e}\n"));
                        job.row.status = "failed".into();
                        job.row.detail = cut200(&e);
                        job.row.finished = now();
                        self.save(&job).await;
                        self.after(&job).await;
                        return;
                    }
                };
                if crate::distill::work_stage(&job.row.kind).is_some() && self.distiller.must_wait() {
                    // it went away between the pick and here: back to pending, to wait for it
                    append_log(&log, "[queue] the distillation service is away; back to pending\n");
                    job.row.status = "pending".into();
                    self.save(&job).await;
                    return;
                }
                if let Some(ws) = crate::distill::work_stage(&job.row.kind).filter(|_| self.distiller.takes_jobs()) {
                    self.clone().run_in_service(job, ws, &expanded, &log, messages_at_start).await;
                    return;
                }
                let cwd = def
                    .cwd
                    .as_deref()
                    .map(|c| self.cfg.spike_dir.join(c))
                    .unwrap_or_else(|| self.cfg.spike_dir.clone());
                append_log(&log, &format!("[queue] start {}\n", shell_join(&expanded)));

                let started = Instant::now();
                let mut child = match spawn_child(&expanded, &cwd, &log, &job, &self.cfg, self.model_call_cap().value) {
                    Ok(c) => c,
                    Err(e) => {
                        append_log(&log, &format!("[queue] {e}\n"));
                        job.row.status = "failed".into();
                        job.row.detail = cut200(&e);
                        job.row.finished = now();
                        self.save(&job).await;
                        self.after(&job).await;
                        return;
                    }
                };
                // The pid goes on the row before the wait, so the Manager shows the running child.
                job.row.pid = child.id().unwrap_or(0) as i64;
                store::readlog::proc_event(serde_json::json!({"event": "start", "what": "job",
                    "stage": job.row.kind, "session": job.row.session, "job": job.row.id, "pid": job.row.pid,
                    "argv": expanded.iter().skip_while(|a| !a.ends_with(".py")).cloned().collect::<Vec<_>>()}));
                self.save(&job).await;

                let outcome = wait_for(&mut child, job.row.pid, &log, def.timeout_s).await;
                let secs = started.elapsed().as_secs();
                store::readlog::proc_event(serde_json::json!({"event": "end", "what": "job", "stage": job.row.kind,
                    "job": job.row.id, "pid": job.row.pid, "secs": started.elapsed().as_secs_f64(),
                    "outcome": format!("{outcome:?}")}));

                // The detail is the TOOL's last line, so it is read before the queue writes its own.
                let tail = last_line(&log);
                let (status, detail) = match outcome {
                    Ok(code) => {
                        append_log(&log, &format!("[queue] exit {code} after {secs} s\n"));
                        // A narration run stopped past its own limit exits 4: a loop, not a failure.
                        (if code == 0 { "done" } else if code == 4 && job.row.kind == "narrate" { "loop" } else { "failed" }, tail)
                    }
                    // A kill is the QUEUE's verdict, not the tool's — a timeout, a restart, an
                    // operator — and the queue is the half of the pair that cannot see the store.
                    // So before a kill is written down as a failure, the tool's own log is asked
                    // what landed: the cost line, which a tool prints after its writes commit.
                    // A pass that got that far did its work and was killed on the way
                    // out. Recording it `failed` leaves the record disagreeing with the store, and
                    // sends tonight's sweep after work that is already done.
                    //
                    // The queue never overrides the TOOL's verdict, only its own: a non-zero exit is
                    // the tool saying it failed, and that stands whatever the log says it wrote.
                    Err(e) => {
                        let applied = tables_written(&log);
                        if applied.is_empty() {
                            append_log(&log, &format!("[queue] {e} after {secs} s\n"));
                            ("failed", tail)
                        } else {
                            let line = format!(
                                "{e} after {secs} s, on the way out: the tool's own cost line \
                                 reports its writes landed ({}), so this is done",
                                applied.join(", ")
                            );
                            append_log(&log, &format!("[queue] {line}\n"));
                            ("done", line)
                        }
                    }
                };
                job.row.status = status.into();
                job.row.detail = cut_detail(&detail);
                job.row.finished = now();
                if job.row.kind == "narrate" && status == "done" {
                    let capped = std::fs::read_to_string(&log).map(|t| t.contains("STOPPED AT THE CAP")).unwrap_or(true);
                    self.note_narrate_outcome(&job.row.session, !capped, messages_at_start);
                }
                self.save(&job).await;
                self.after(&job).await;
            }
        }
    }

    /// One job in the distillation service: sent down `/work`, waited for however long it takes
    /// (its progress is watched, nothing is timed out), and recorded as the program per job's was — its output in
    /// the job's log, its last line the detail, its cost line read for what it wrote. If the distillation service
    /// goes away with it, the job goes back to pending and is sent again when it is back.
    async fn run_in_service(self: Arc<Queue>, mut job: Job, stage: &str, expanded: &[String], log: &Path,
                            messages_at_start: Option<usize>) {
        let run = expanded.iter().position(|a| a == "--run").and_then(|i| expanded.get(i + 1)).cloned().unwrap_or_default();
        let session = if job.row.kind == "read_batch" { String::new() } else { job.row.session.clone() };
        let cap = self.model_call_cap().value;
        append_log(log, &format!("[queue] sent to the distillation service: {stage} {session} {run}\n"));
        job.row.pid = 0;
        self.save(&job).await;
        let started = Instant::now();
        match self.distiller.run(&job.row.id, stage, &session, &run, cap).await {
            Ok(d) => {
                if let Some(text) = d.log.as_deref().filter(|t| !t.is_empty()) {
                    append_log(log, text);
                    if !text.ends_with('\n') {
                        append_log(log, "\n");
                    }
                }
                // The Memory Builder reports a narration run stopped past its own limit as a loop.
                let status = match d.status.as_str() { "done" => "done", "loop" => "loop", _ => "failed" };
                append_log(log, &format!(
                    "[queue] {status} in the distillation service after {} s (exit {}, {} model calls, rss {} MB){}\n",
                    started.elapsed().as_secs(), d.exit.unwrap_or(0), d.calls.unwrap_or(0),
                    d.rss_mb.unwrap_or(0.0), d.error.as_deref().map(|e| format!(": {e}")).unwrap_or_default()));
                job.row.status = status.into();
                job.row.detail = cut_detail(d.detail.as_deref().or(d.error.as_deref()).unwrap_or(""));
                job.row.finished = now();
                if job.row.kind == "narrate" && status == "done" {
                    let capped = std::fs::read_to_string(log).map(|t| t.contains("STOPPED AT THE CAP")).unwrap_or(true);
                    self.note_narrate_outcome(&job.row.session, !capped, messages_at_start);
                }
                self.save(&job).await;
                self.after(&job).await;
            }
            Err(gone) => {
                append_log(log, &format!("[queue] the distillation service did not finish it ({gone:?}); back to pending\n"));
                job.row.status = "pending".into();
                job.row.pid = 0;
                self.save(&job).await;
                self.notify.notify_one();
            }
        }
    }

    /// Why this narration need not run, or `None` when it should: the session was already narrated
    /// in this pass (since the narrate stage was last switched on), or it holds no more messages than when
    /// its last narration finished. A narration builds the session's tiles over every beat it has (the
    /// `--top` pace), so with no new message there is nothing to build.
    fn narrate_needless(&self, job: &Job, messages: Option<usize>) -> Option<String> {
        if job.row.kind != "narrate" || job.row.session.is_empty() {
            return None;
        }
        let pass = self.narrate_pass.lock().unwrap().clone();
        if !pass.is_empty() {
            let st = self.state.lock().unwrap();
            if st.jobs.iter().any(|j| {
                j.row.kind == "narrate"
                    && j.row.session == job.row.session
                    && j.row.status == "done"
                    && j.row.id != job.row.id
                    && j.row.finished.as_str() >= pass.as_str()
            }) {
                return Some(format!("{} was already narrated in this pass", job.row.session));
            }
        }
        // The loose-ends check found work in what the conversation already holds (a grown beat, messages a
        // lost request never narrated), so "nothing new since the last narration" does not apply to it.
        if read_args(&self.cfg, &job.row.id).loose_end {
            return None;
        }
        let idle = self.narrate_idle.lock().unwrap().get(&job.row.session).copied();
        match (idle, messages) {
            (Some(at), Some(now)) if now <= at => Some(format!(
                "nothing new in {}: its last narration finished at {at} messages, and it holds {now}",
                job.row.session
            )),
            _ => None,
        }
    }

    /// Remember at how many messages a narration finished, unless it stopped at its cap.
    fn note_narrate_outcome(&self, session: &str, finished: bool, messages: Option<usize>) {
        let mut idle = self.narrate_idle.lock().unwrap();
        match (finished, messages) {
            (true, Some(m)) => {
                idle.insert(session.to_string(), m);
            }
            _ => {
                idle.remove(session);
            }
        }
        let _ = std::fs::write(self.cfg.narrate_idle_state(), serde_json::to_string(&*idle).unwrap_or_default());
    }

    /// A narrate job extends its session's newest run, whatever narrated that run's first beats:
    /// `--run <id>` is added to the command, so the distiller reuses that run's tiles, rebuilds its
    /// stale boundary tiles and narrates only the positions no beat fills. A run is minted only when
    /// the session has none (narration extends rather than minting a new run). A command that names `--run`
    /// itself is run as it is written. The choice is written into the job's log.
    ///
    /// PROVENANCE INVARIANT (`digest_run.narration_fp`):
    /// `digest_run.narration_fp` is the initial run-creation stamp ONLY. DO NOT filter, group, or split
    /// active runs by `digest_run.narration_fp` — resumed runs legitimately span multiple models after a
    /// model switch. Always read per-item provenance (`session_cache.fingerprint` for beats,
    /// `narrative_summary.{narration_fp,rollup_fp}` for tiles) for attribution, analytics, or Model Tournaments.
    async fn narrate_extends(
        &self,
        job: &Job,
        template: &[String],
        expanded: Vec<String>,
        log: &Path,
    ) -> Result<Vec<String>, String> {
        if job.row.kind != "narrate" || template.iter().any(|a| a == "--run") {
            return Ok(expanded);
        }
        let Some(w) = self.in_process.get().cloned() else {
            return Ok(expanded);
        };
        let session = job.row.session.clone();
        match w.newest_run(session.clone()).await {
            Ok(Some(run)) => {
                let line = format!("narrate extends {run}, the newest run of {session}");
                println!("queue :: {line}");
                append_log(log, &format!("[queue] {line}\n"));
                Ok(with_run(expanded, &run))
            }
            Ok(None) => {
                let line = format!("narrate mints a run: {session} has none");
                println!("queue :: {line}");
                append_log(log, &format!("[queue] {line}\n"));
                Ok(expanded)
            }
            Err(e) => Err(format!("narrate could not look up the newest run of {session}: {e}")),
        }
    }

    /// Whether `key` (`models.<task>`) is configured in the store's settings.
    /// Returns `true` when settings are not attached (unit tests and legacy stores).
    fn model_configured(&self, key: &str) -> bool {
        match self.settings.get() {
            None => true,
            Some(s) => s.value(key).is_some_and(|v| v.is_object()),
        }
    }

    /// Whether `[node_miner]` in the roles file declares a local model (stripped in packaged builds).
    fn local_node_miner_declared(&self) -> bool {
        std::fs::read_to_string(self.cfg.roles_path())
            .ok()
            .and_then(|t| t.parse::<toml::Table>().ok())
            .and_then(|doc| doc.get("node_miner")?.as_table().cloned())
            .and_then(|sec| sec.get("model")?.as_str().map(|s| !s.trim().is_empty()))
            .unwrap_or(false)
    }

    /// Whether reading (`read` / `read_batch`) has a configured `models.node_miner` API or a local
    /// model declared in the roles file.
    fn read_model_available(&self) -> bool {
        match self.settings.get() {
            None => true,
            Some(s) => {
                s.value("models.node_miner").is_some_and(|v| v.is_object())
                    || self.local_node_miner_declared()
            }
        }
    }

    /// The night: the catch-up poke, the sweep of the sessions that moved, and the weekly sweep.
    ///
    /// On a table bucket SeaweedFS's worker cleans old versions automatically, so the nightly timer
    /// calls this directly at the scheduled hour: the poke is capped by `DT_POKE_MAX`, the sweeps by
    /// `DT_SWEEP_MAX` and `DT_WEEKLY_MAX`, and every one of them only enqueues.
    pub async fn night(self: &Arc<Queue>) {
        if self.has_tool("narrate")
            && self.model_configured("models.narrator")
            && self.model_configured("models.summarizer")
        {
            if let Some(w) = self.in_process.get().cloned() {
                for session in w.behind_distilled(self.poke_max().value).await {
                    let queued = self
                        .enqueue_unless_pending(EnqueueRequest {
                            stage: "narrate".into(),
                            session: session.clone(),
                            ..Default::default()
                        })
                        .await;
                    if queued.is_some() {
                        println!(
                            "queue :: catch-up poke: {session} was distilled and has fallen \
                             behind; a narrate is queued"
                        );
                    }
                }
            }
        }
        if self.read_model_available() {
            self.sweep_moved().await;
            self.sweep_weekly().await;
        } else {
            println!("queue :: nightly read sweeps skipped (models.node_miner is not configured)");
        }
        // The loose-ends rotation — every conversation checked, one at a time at low priority; what it
        // finds is queued as normal work. One job, never two: a rotation still going is left to finish.
        let rotating = self.state.lock().unwrap().jobs.iter().any(|j| j.row.kind == "loose_ends" && j.row.status == "running");
        if self.has_tool("loose_ends") && !rotating {
            if let Some(j) = self
                .enqueue_unless_pending(EnqueueRequest { stage: "loose_ends".into(), ..Default::default() })
                .await
            {
                println!("queue :: the night's loose-ends rotation is queued as {}", j.row.id);
            }
        }
        self.notify.notify_one();
    }

    /// The sessions that have moved and not been read: **"since the last sweep", read off the
    /// `jobs` table** rather than off a clock. Oldest narrate first.
    ///
    /// A session is here when its newest `done` narrate has no `done` read finishing after it. That
    /// is the same shape as [`recovered_by_later_success`], and it is the reason this needs no
    /// watermark in a state file:
    ///
    /// * A watermark says what the sweep last *looked at*. This says what is still *outstanding*,
    ///   which is the actual question. The per-narrate enqueue of [`AFTER_NARRATE`] is what
    ///   normally does the work; the night is the net under it, and a net stitched to a clock has
    ///   exactly the wrong holes — a read that was enqueued and then died (a crash, a restart
    ///   mid-job, the stage paused and the row still pending at dawn) is behind the watermark
    ///   forever and would never be swept again. Derived from the jobs, it is outstanding until a
    ///   read actually finishes, which is what "the night catches it" has to mean.
    /// * It needs no store read the queue does not already do: every `jobs` row is loaded on open
    ///   and kept in memory for the Manager, so this is a scan of a few thousand structs.
    /// * It cannot go stale across a restart, and it needs no column the `jobs` table lacks.
    ///
    /// A read that is `pending` or `running` counts as covered: it is about to do this work, and
    /// stacking a second one behind it would only have the reader open the store twice for nothing.
    /// A `failed` read does not count, so the night retries it.
    ///
    /// The first sweep on an existing store picks up any session distilled before `read` jobs were
    /// recorded, bounded by `DT_SWEEP_MAX`; the reader skips sessions it has already read.
    pub fn sessions_needing_read(&self) -> Vec<String> {
        let st = self.state.lock().unwrap();
        // The newest done narrate of each session: the moment that session last moved.
        let mut moved: HashMap<String, String> = HashMap::new();
        for j in st.jobs.iter() {
            if j.row.kind != "narrate" || j.row.status != "done" || j.row.session.is_empty() {
                continue;
            }
            let at = job_time(j).to_string();
            let slot = moved.entry(j.row.session.clone()).or_default();
            if *slot < at {
                *slot = at;
            }
        }
        // A read that covers it takes it off the list. Two passes, because a row's order in the
        // list is the order it was started in and a read may precede the narrate it follows.
        for j in st.jobs.iter() {
            if j.row.kind != "read" || j.row.session.is_empty() {
                continue;
            }
            let covers = match j.row.status.as_str() {
                "pending" | "running" => true,
                "done" => moved.get(&j.row.session).is_some_and(|at| job_time(j) > at.as_str()),
                _ => false,
            };
            if covers {
                moved.remove(&j.row.session);
            }
        }
        let mut out: Vec<(String, String)> = moved.into_iter().map(|(s, at)| (at, s)).collect();
        out.sort();
        out.into_iter().map(|(_, s)| s).collect()
    }

    /// The nightly sweep: a read for every session that moved and was not read.
    ///
    /// The net under the per-narrate enqueue. Bounded by `DT_SWEEP_MAX`; what it does not reach is
    /// still outstanding tomorrow night, because the list is derived and not marked off.
    ///
    /// It enqueues and nothing more — which may start, and when, is the scheduler's rule alone, and
    /// that rule is what keeps a sweep out of the way of the work: a read never starts beside its
    /// own session's narrate, and the per-session lock is per stage, so intake is never made to
    /// wait. Pending reads cannot block a distillation either; the
    /// distiller is the paid work and nothing here waits on it or holds it up.
    pub async fn sweep_moved(&self) -> Vec<String> {
        if !self.has_tool("read") || !self.read_model_available() {
            return Vec::new();
        }
        let due = self.sessions_needing_read();
        let total = due.len();
        let mut queued: Vec<String> = Vec::new();
        for session in due.into_iter().take(self.cfg.sweep_max) {
            let job = self
                .enqueue_unless_pending(EnqueueRequest {
                    stage: "read".into(),
                    session: session.clone(),
                    ..Default::default()
                })
                .await;
            if job.is_some() {
                queued.push(session);
            }
        }
        if !queued.is_empty() {
            println!(
                "queue :: the nightly sweep queued a read for {} of {total} session(s) that moved \
                 and were not read (cap {}): {}",
                queued.len(),
                self.cfg.sweep_max,
                summarize_list(&queued)
            );
        }
        queued
    }

    /// The weekly sweep: a read for **every** distilled session, not only the ones that moved —
    /// the pass that finds the holes nobody predicted.
    ///
    /// It rides the same nightly moment rather than a timer of its own, and "weekly" is the local
    /// date it last ran, kept in `state/sweep.json` beside the session it stopped at. That is the
    /// shape the nightly prune already has (`state/nightly.json`, the date it last fired): a date
    /// on disk, so a restart cannot make it fire twice and a service that was down simply sweeps on
    /// the next night it is up. The date is written **before** the enqueues, for the same reason the
    /// prune's is: a failure to enqueue must not turn into a sweep every night.
    ///
    /// It is affordable because the reader skips what it has already read, and it is bounded by
    /// `DT_WEEKLY_MAX`: one arc of the circuit a week, resuming after last week's last session, so
    /// a cap smaller than the store still reaches every session eventually instead of re-reading
    /// the same head.
    pub async fn sweep_weekly(&self) -> Vec<String> {
        if !self.has_tool("read") || !self.read_model_available() {
            return Vec::new();
        }
        let today = chrono::Local::now().format("%Y-%m-%d").to_string();
        let mut mark = read_sweep_mark(&self.cfg);
        if let Some(days) = days_between(&mark.weekly_on, &today) {
            if days < crate::config::WEEKLY_DAYS {
                return Vec::new();
            }
        }
        let Some(w) = self.in_process.get().cloned() else {
            return Vec::new();
        };
        let arc = w.distilled_after(mark.weekly_from.clone(), self.cfg.weekly_max).await;
        if arc.is_empty() {
            // No distilled session at all, or a cap of none: nothing was swept, so the week is not
            // marked off and the next night looks again.
            return Vec::new();
        }
        let resumed_after = std::mem::take(&mut mark.weekly_from);
        mark.weekly_on = today.clone();
        mark.weekly_from = arc.last().cloned().unwrap_or_default();
        write_sweep_mark(&self.cfg, &mark);
        let mut queued: Vec<String> = Vec::new();
        for session in arc {
            let job = self
                .enqueue_unless_pending(EnqueueRequest {
                    stage: "read".into(),
                    session: session.clone(),
                    ..Default::default()
                })
                .await;
            if job.is_some() {
                queued.push(session);
            }
        }
        println!(
            "queue :: the weekly sweep ({today}) queued a read for {} session(s), the arc after \
             {:?} (cap {}): {}",
            queued.len(),
            resumed_after,
            self.cfg.weekly_max,
            summarize_list(&queued)
        );
        queued
    }

    /// What follows a finished job: a done narrate enqueues each of [`AFTER_NARRATE`]; anything
    /// touching a session refreshes it in the session list.
    async fn after(self: &Arc<Queue>, job: &Job) {
        if !job.row.session.is_empty() {
            if let Some(w) = self.in_process.get() {
                w.touched(job.row.session.clone(), job.row.kind.clone());
            }
        }
        // A narrate that wrote nothing built no new block, so its session's title cannot have changed:
        // nothing follows it, avoiding no-op title jobs.
        let built = job.row.kind == "narrate" && !tables_written(&self.cfg.job_log(&job.row.id)).is_empty();
        if job.row.kind == "narrate" && job.row.status == "done" && !built {
            println!("queue :: no title after {}: the narrate wrote nothing, so nothing above it changed", job.row.id);
        }
        if job.row.kind == "narrate" && job.row.status == "done" && built {
            // Each of them for the narrate's session, none of them if it has no tool. They are
            // enqueued, not run: which may start, and when, is the scheduler's rule alone.
            for stage in AFTER_NARRATE {
                if !self.has_tool(stage) {
                    continue;
                }
                if stage == "title" && !self.model_configured("models.titler") {
                    println!("queue :: no title after the narrate: models.titler is not configured");
                    continue;
                }
                if let Err(why) = self
                    .enqueue_admitted(EnqueueRequest {
                        stage: stage.into(),
                        session: job.row.session.clone(),
                        ..Default::default()
                    })
                    .await
                {
                    println!("queue :: no {stage} after the narrate: {why}");
                }
            }
        }
        // No upkeep follows a job: the worker keeps the tables, and the night's poke and sweeps
        // are the nightly timer's own call ([`Queue::night`]).
        self.notify.notify_one();
    }
}

/// What the weekly sweep remembers between nights, in `state/sweep.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SweepMark {
    /// The local date, `YYYY-MM-DD`, the weekly sweep last ran.
    #[serde(default)]
    pub weekly_on: String,
    /// The last session of last week's arc, so the next one resumes after it and the circuit turns.
    #[serde(default)]
    pub weekly_from: String,
}

fn read_sweep_mark(cfg: &Config) -> SweepMark {
    std::fs::read_to_string(cfg.sweep_state())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

fn write_sweep_mark(cfg: &Config, mark: &SweepMark) {
    let _ = std::fs::write(cfg.sweep_state(), serde_json::to_string(mark).unwrap_or_default());
}

/// Whole days from one `YYYY-MM-DD` to another, or `None` when either is not a date.
///
/// `None` means "as long ago as you like": an empty mark is a sweep that has never run, and a mark
/// nobody can read is not a reason to stop sweeping.
pub fn days_between(from: &str, to: &str) -> Option<i64> {
    let parse = |s: &str| chrono::NaiveDate::parse_from_str(s.trim(), "%Y-%m-%d").ok();
    Some(parse(to)?.signed_duration_since(parse(from)?).num_days())
}

/// A list of sessions for one log line: the first three and how many more.
fn summarize_list(list: &[String]) -> String {
    match list.len() {
        0..=3 => list.join(", "),
        n => format!("{}, and {} more", list[..3].join(", "), n - 3),
    }
}

/// Start the child in its own process group, both pipes into the job's log.
fn spawn_child(
    argv: &[String],
    cwd: &Path,
    log: &Path,
    job: &Job,
    cfg: &Config,
    cap: Option<u64>,
) -> Result<tokio::process::Child, String> {
    let out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
        .map_err(|e| format!("cannot open the log: {e}"))?;
    let err = out.try_clone().map_err(|e| format!("cannot open the log: {e}"))?;

    let mut cmd = tokio::process::Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .current_dir(cwd)
        .env("JOB_ID", &job.row.id)
        .env("JOB_STAGE", &job.row.kind)
        .env("JOB_SESSION", &job.row.session)
        .env("STATE_DIR", &cfg.state_dir)
        // Endpoint where tools ask for the Hot Buffer and the map's nearest points.
        .env("DT_STORE_SERVICE", format!("http://127.0.0.1:{}", cfg.port))
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err));
    unsafe {
        cmd.pre_exec(|| {
            // Its own process group, so a timeout can kill the whole tree.
            libc::setpgid(0, 0);
            Ok(())
        });
    }
    // each job's own model-call cap: the environment's, else `store.model_call_cap`
    if let Some(c) = cap {
        cmd.env("DT_MODEL_CALL_CAP", c.to_string());
    }
    cmd.spawn().map_err(|e| format!("cannot start {}: {e}", argv[0]))
}

/// Wait on the child, killing its process group if it runs past the stage's `timeout_s`.
///
/// `Err` is a kill — the queue's own doing, not the tool's — and what that means for the record is
/// decided by the caller, which asks the log what the tool had already written (see `run_job`).
async fn wait_for(
    child: &mut tokio::process::Child,
    pid: i64,
    log: &Path,
    timeout_s: Option<u64>,
) -> Result<i32, String> {
    let status = match timeout_s {
        Some(t) => match tokio::time::timeout(Duration::from_secs(t), child.wait()).await {
            Ok(s) => s,
            Err(_) => {
                append_log(log, &format!("timeout after {t} s\n"));
                unsafe {
                    libc::killpg(pid as i32, libc::SIGKILL);
                }
                let _ = child.wait().await;
                return Err(format!("timeout after {t} s"));
            }
        },
        None => child.wait().await,
    };
    let status = status.map_err(|e| format!("wait failed: {e}"))?;
    match status.code() {
        Some(c) => Ok(c),
        None => Err("killed by a signal".into()),
    }
}

/// One job's placeholder values, kept beside it so a retry expands the same command.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Args {
    session: String,
    run: String,
    fingerprint: String,
    budget: String,
    tag: String,
    /// The table a `compact` job works on. `default` so a job file written before this stage
    /// existed still reads.
    #[serde(default)]
    table: String,
    /// Asked by the loose-ends check.
    #[serde(default)]
    loose_end: bool,
}

fn write_args(cfg: &Config, id: &str, req: &EnqueueRequest) {
    let a = Args {
        session: req.session.clone(),
        run: req.run.clone(),
        fingerprint: req.fingerprint.clone(),
        budget: req.budget.clone(),
        tag: format!("spike-{}", id.trim_start_matches("job:")),
        table: req.table.clone(),
        loose_end: req.loose_end,
    };
    let path = cfg.state_dir.join("jobs").join(format!("{}.args.json", id.replace(':', "_")));
    let _ = std::fs::write(path, serde_json::to_string(&a).unwrap_or_default());
}

fn read_args(cfg: &Config, id: &str) -> Args {
    let path = cfg.state_dir.join("jobs").join(format!("{}.args.json", id.replace(':', "_")));
    std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

fn write_side(cfg: &Config, job: &Job) {
    let _ = std::fs::write(
        cfg.job_side(&job.row.id),
        serde_json::to_string(&(&job.source_kind, &job.writer)).unwrap_or_default(),
    );
}

fn read_side(cfg: &Config, id: &str) -> (String, String) {
    std::fs::read_to_string(cfg.job_side(id))
        .ok()
        .and_then(|t| serde_json::from_str::<(String, String)>(&t).ok())
        .unwrap_or_else(|| ("session".to_string(), String::new()))
}

/// The tables one distillation wrote, read off the distiller's own cost line in the job's log.
///
/// `digest_forward` ends every pass with, for example:
///
/// ```text
/// digest_forward: cost — model calls 1; tiles deleted 0; writes: session_cache 1 write (1 row)
/// ```
///
/// so the tables it actually wrote are named by the tool that wrote them, rather than assumed from
/// the stage. A pass that wrote nothing says `writes: (none)` and this returns empty.
pub fn tables_written(log: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(log).unwrap_or_default();
    let mut out: Vec<String> = Vec::new();
    for line in text.lines().filter(|l| l.contains("cost") && l.contains("writes:")) {
        let Some((_, written)) = line.split_once("writes:") else { continue };
        for part in written.split(',') {
            // "session_cache 1 write (1 row)", or "narrative_summary (delete) 1 write (5 rows)"
            let name = part.trim().split_whitespace().next().unwrap_or("");
            if name.is_empty() || name == "(none)" || name.starts_with('(') {
                continue;
            }
            if !out.iter().any(|t| t == name) {
                out.push(name.to_string());
            }
        }
    }
    out
}

/// A command with `--run <id>` added at its end.
pub fn with_run(mut argv: Vec<String>, run: &str) -> Vec<String> {
    argv.push("--run".into());
    argv.push(run.into());
    argv
}

/// Expand one argv element. An element is one argument whatever the value holds.
fn expand(arg: &str, job: &Job, args: &Args, cfg: &Config) -> String {
    arg.replace("{job}", &job.row.id)
        .replace("{session}", &job.row.session)
        .replace("{run}", &args.run)
        .replace("{fingerprint}", &args.fingerprint)
        .replace("{budget}", &args.budget)
        .replace("{tag}", &args.tag)
        .replace("{table}", &args.table)
        .replace("{log}", &cfg.job_log(&job.row.id).display().to_string())
        .replace("{state_dir}", &cfg.state_dir.display().to_string())
}

fn shell_join(argv: &[String]) -> String {
    argv.iter()
        .map(|a| if a.contains(' ') { format!("{a:?}") } else { a.clone() })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Append to a job's log, making it if it is not there.
pub fn append_log(path: &Path, text: &str) {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(text.as_bytes());
    }
}

/// The last non-empty line of a log.
fn last_line(path: &Path) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    text.lines()
        .rev()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string()
}

fn read_retries(path: &Path) -> usize {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|l| l.starts_with("[queue] retry #"))
        .count()
}

/// A finished job's detail: its tool's last line, which for a narration run is every task type's calls, tokens and
/// binding on one line, so it is kept to 600 characters, not 200.
fn cut_detail(s: &str) -> String {
    s.chars().take(600).collect()
}

fn cut200(s: &str) -> String {
    if s.chars().count() > 200 {
        s.chars().take(200).collect()
    } else {
        s.to_string()
    }
}

/// Is a pid still there? `kill(pid, 0)` and nothing else.
fn pid_alive(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

/// This host's name, as the `jobs` row records it.
pub fn hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "localhost".into())
}

/// Now, ISO-8601 UTC, as every timestamp in the store is written.
pub fn now() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S%.6f+00:00").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_narrate_command_takes_the_run_at_its_end() {
        let spike = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let stages = read_stages(&spike.join("stages.toml"), &spike).unwrap();
        let argv = stages["narrate"].command.clone().unwrap();
        assert!(argv.iter().any(|a| a == "{session}") && !argv.iter().any(|a| a == "--run"));
        assert_eq!(with_run(vec!["a".into()], "run_x"), vec!["a", "--run", "run_x"]);
    }

    #[test]
    fn the_spikes_own_stage_file_reads_as_its_stages_and_no_upkeep_stage() {
        let spike = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let stages = read_stages(&spike.join("stages.toml"), &spike).unwrap();
        for name in ["intake", "narrate", "read", "title", "measure", "restore_point", "read_batch"] {
            assert!(stages.contains_key(name), "{name} is declared");
        }
        // Upkeep is handled automatically: on a table bucket SeaweedFS's worker compacts, folds and
        // cleans old versions by itself; nothing in the running system may ask for any of it.
        for gone in ["compact", "index", "optimize", "prune"] {
            assert!(!stages.contains_key(gone), "{gone} is not a stage any more");
            assert!(!STAGE_NAMES.contains(&gone), "{gone} is not listed either");
        }
        for name in stages.keys() {
            assert!(STAGE_NAMES.contains(&name.as_str()), "{name} is a stage the Manager lists");
        }
        assert!(stages["intake"].command.is_none(), "intake is in process");
        assert_eq!(stages["narrate"].parallelism, 1);
        assert_eq!(stages["title"].parallelism, 2);
        assert_eq!(stages["measure"].source_kind, "store");
        assert!(stages["restore_point"].command.as_ref().unwrap().contains(&"{tag}".to_string()));
        // no stage names a model, an endpoint or a width: the tools ask for task types
        for def in stages.values() {
            for arg in def.command.clone().unwrap_or_default() {
                assert!(!arg.contains("http") && !arg.contains(":cloud"), "{} names {arg}", def.name);
            }
        }

        // The batch read: one process for a list of runs, so the model is loaded once, and no
        // timeout for the same reason the per-session read has none.
        assert_eq!(stages["read_batch"].parallelism, 1, "the reader holds the GPU");
        assert_eq!(stages["read_batch"].timeout_s, None, "a batch that runs long is a fault to find");
        let batch = stages["read_batch"].command.clone().unwrap();
        assert!(batch.contains(&"read-many".to_string()), "the batch is one process for many runs");

        // The reader is a stage with parallelism 1 (it holds the GPU) and no
        // time limit. A pass that runs long is a fault to find, and a kill
        // throws away a whole pass — so nothing here may put a timeout limit on it.
        assert_eq!(stages["read"].source_kind, "session");
        assert_eq!(stages["read"].parallelism, 1, "two readers would mint the same node twice");
        assert_eq!(stages["read"].timeout_s, None, "no invented limit on the reader");

        for name in ["tile", "objects", "embed"] {
            assert!(!stages.contains_key(name), "{name} must have no tool");
        }
        assert!(AFTER_NARRATE.contains(&"title"));
        assert!(
            !AFTER_NARRATE.contains(&"read"),
            "the reading is a batch per cycle now; queueing a per-session read after every narrate \
             just grows a queue nothing starts"
        );
        for stage in AFTER_NARRATE {
            assert!(STAGE_NAMES.contains(&stage), "{stage} is a stage the Manager lists");
        }
    }

    #[test]
    fn a_cwd_that_leaves_the_spike_folder_is_refused() {
        let spike = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        assert!(check_inside("inputs/tools", &spike).is_ok());
        assert!(check_inside("../elsewhere", &spike).is_err());
        assert!(check_inside("/etc", &spike).is_err());
        assert!(check_inside("inputs/../../out", &spike).is_err());
    }

    #[test]
    fn a_placeholder_expands_to_one_argument() {
        let cfg = Config::from_env();
        let job = Job {
            row: JobRow { id: "job:abc".into(), kind: "narrate".into(), session: "s p a c e".into(), ..Default::default() },
            source_kind: "session".into(),
            writer: String::new(),
            table: String::new(),
        };
        let args = Args { tag: "spike-abc".into(), ..Default::default() };
        assert_eq!(expand("{session}", &job, &args, &cfg), "s p a c e");
        assert_eq!(expand("{tag}", &job, &args, &cfg), "spike-abc");
        assert_eq!(expand("{job}", &job, &args, &cfg), "job:abc");
    }

    #[test]
    fn a_detail_is_the_last_non_empty_line_cut_to_two_hundred() {
        assert_eq!(cut200(&"x".repeat(300)).chars().count(), 200);
    }


    /// A stage file with no stage at all: the queue's own state machine and nothing to run.
    fn no_stages(dir: &Path) -> PathBuf {
        let path = dir.join("stages.toml");
        std::fs::write(&path, "").unwrap();
        path
    }

    fn test_cfg(dir: &Path) -> Config {
        let mut cfg = Config::from_env();
        cfg.spike_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        cfg.state_dir = dir.to_path_buf();
        cfg.stages_file = no_stages(dir);
        cfg.overrides = crate::config::EnvOverrides::quiet();
        cfg.ensure_dirs().unwrap();
        cfg
    }

    /// A stage file whose narrate, summarize and read are stand-ins that do nothing, so what a done
    /// narrate starts can be exercised without the real tools. Without `with_read` the reader has
    /// no entry, which is the spike's own state today.
    fn narrate_stages(dir: &Path, with_read: bool) -> PathBuf {
        let path = dir.join("narrate-stages.toml");
        let session_stage = |name: &str| {
            format!(
                "[stages.{name}]\ncwd = \"inputs/tools\"\nsource_kind = \"session\"\n\
                 parallelism = 1\ncommand = [\"true\"]\n\n"
            )
        };
        let mut text = session_stage("narrate");
        text.push_str(&session_stage("title"));
        if with_read {
            text.push_str(&session_stage("read"));
        }
        std::fs::write(&path, text).unwrap();
        path
    }

    fn cfg_with_stages(dir: &Path, stages: PathBuf) -> Config {
        let mut cfg = test_cfg(dir);
        cfg.stages_file = stages;
        cfg
    }

    /// A `done` job of a stage, as the queue hands one to [`Queue::after`].
    fn finished(id: &str, stage: &str, session: &str, status: &str) -> Job {
        Job {
            row: JobRow {
                id: id.into(),
                kind: stage.into(),
                session: session.into(),
                status: status.into(),
                ..Default::default()
            },
            source_kind: "session".into(),
            ..Default::default()
        }
    }

    fn pending_kinds(q: &Arc<Queue>) -> Vec<String> {
        let mut kinds: Vec<String> = q
            .jobs()
            .iter()
            .filter(|j| j.row.status == "pending")
            .map(|j| j.row.kind.clone())
            .collect();
        kinds.sort();
        kinds
    }

    #[tokio::test]
    async fn a_done_narrate_that_wrote_nothing_starts_no_title() {
        // A narrate that built no block cannot have changed its session's title.
        let tmp = tempfile::tempdir().unwrap();
        let cfg = cfg_with_stages(tmp.path(), narrate_stages(tmp.path(), true));
        let q = Queue::open(&cfg, None).await.unwrap();
        std::fs::write(q.cfg.job_log("job:n0"), "digest_forward: cost — model calls 0; tiles deleted 0; writes: (none)\n").unwrap();
        q.after(&finished("job:n0", "narrate", "alpha", "done")).await;
        assert!(pending_kinds(&q).is_empty(), "nothing follows a narrate that wrote nothing");
    }

    #[tokio::test]
    async fn a_done_narrate_starts_the_summary_and_nothing_else() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = cfg_with_stages(tmp.path(), narrate_stages(tmp.path(), true));
        let q = Queue::open(&cfg, None).await.unwrap();

        // a narrate that built something (its cost line names a table it wrote)

        std::fs::write(q.cfg.job_log("job:n1"), "digest_forward: cost — model calls 1; tiles deleted 0; writes: session_cache 1 write (1 row)\n").unwrap();

        q.after(&finished("job:n1", "narrate", "alpha", "done")).await;
        assert_eq!(
            pending_kinds(&q),
            vec!["title".to_string()],
            "the summary, and NOT a per-session read: the reading is a batch per cycle now"
        );
        for j in q.jobs() {
            assert_eq!(j.row.session, "alpha", "each one is for the narrate's session");
        }

        // A narrate that failed distilled nothing, so there is nothing to summarize.
        let tmp2 = tempfile::tempdir().unwrap();
        let cfg2 = cfg_with_stages(tmp2.path(), narrate_stages(tmp2.path(), true));
        let q2 = Queue::open(&cfg2, None).await.unwrap();
        q2.after(&finished("job:n2", "narrate", "alpha", "failed")).await;
        assert!(pending_kinds(&q2).is_empty(), "a failed narrate starts nothing");
    }

    #[tokio::test]
    async fn a_stage_with_no_tool_is_never_enqueued_and_wedges_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = cfg_with_stages(tmp.path(), narrate_stages(tmp.path(), false));
        let q = Queue::open(&cfg, None).await.unwrap();
        assert!(!q.has_tool("read"), "no entry in the stage file, so no tool");

        // a narrate that built something (its cost line names a table it wrote)

        std::fs::write(q.cfg.job_log("job:n1"), "digest_forward: cost — model calls 1; tiles deleted 0; writes: session_cache 1 write (1 row)\n").unwrap();

        q.after(&finished("job:n1", "narrate", "alpha", "done")).await;
        assert_eq!(
            pending_kinds(&q),
            vec!["title".to_string()],
            "nothing can be enqueued for a stage with no tool (5.2)"
        );

        // And a read row put in the queue some other way is inert: the scheduler passes over a
        // stage it has no definition for, so the row waits and holds nothing else up.
        let read = q
            .enqueue(EnqueueRequest {
                stage: "read".into(),
                session: "alpha".into(),
                ..Default::default()
            })
            .await;
        q.spawn_scheduler();
        for _ in 0..200 {
            if q.jobs().iter().any(|j| j.row.kind == "title" && j.row.status == "done") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            q.job(&read.row.id).unwrap().row.status,
            "pending",
            "a stage with no tool is not started, and not failed either"
        );
        assert_eq!(
            q.jobs().iter().filter(|j| j.row.kind == "title" && j.row.status == "done").count(),
            1,
            "the rest of the queue ran on past it"
        );
    }

    #[tokio::test]
    async fn a_read_waits_for_its_own_sessions_narrate_and_for_no_other() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = cfg_with_stages(tmp.path(), narrate_stages(tmp.path(), true));
        let q = Queue::open(&cfg, None).await.unwrap();

        // Alpha's narrate is running: its blocks are half written and it is writing node_embedding.
        q.state.lock().unwrap().jobs.push(Job {
            row: JobRow {
                id: "job:n1".into(),
                kind: "narrate".into(),
                session: "alpha".into(),
                status: "running".into(),
                pid: std::process::id() as i64,
                ..Default::default()
            },
            source_kind: "session".into(),
            ..Default::default()
        });

        let alpha = q
            .enqueue(EnqueueRequest {
                stage: "read".into(),
                session: "alpha".into(),
                ..Default::default()
            })
            .await;
        let beta = q
            .enqueue(EnqueueRequest {
                stage: "read".into(),
                session: "beta".into(),
                ..Default::default()
            })
            .await;

        q.tick().await;
        assert_eq!(
            q.job(&alpha.row.id).unwrap().row.status,
            "pending",
            "a read never starts beside its own session's narrate"
        );
        for _ in 0..200 {
            if q.job(&beta.row.id).unwrap().row.status == "done" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            q.job(&beta.row.id).unwrap().row.status,
            "done",
            "another session's narrate is not this session's: beta's read is not held"
        );

        // The narrate ends, and the read that was waiting is looked at again on the next tick.
        {
            let mut st = q.state.lock().unwrap();
            let n = st.jobs.iter_mut().find(|j| j.row.id == "job:n1").unwrap();
            n.row.status = "done".into();
            n.row.finished = now();
        }
        q.tick().await;
        for _ in 0..200 {
            if q.job(&alpha.row.id).unwrap().row.status == "done" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            q.job(&alpha.row.id).unwrap().row.status,
            "done",
            "and it is not forgotten: the next tick starts it"
        );
    }



    #[test]
    fn the_tables_a_distillation_wrote_are_read_off_its_own_cost_line() {
        let tmp = tempfile::tempdir().unwrap();
        let log = tmp.path().join("job.log");
        std::fs::write(
            &log,
            "digest_forward: cost — model calls 3; tiles deleted 5; writes: narrative_summary 2 \
             writes (2 rows), narrative_summary (delete) 1 write (5 rows), node_embedding 2 writes \
             (2 rows), session_cache 1 write (1 row)\n",
        )
        .unwrap();
        assert_eq!(
            tables_written(&log),
            vec!["narrative_summary", "node_embedding", "session_cache"],
            "each table once, the (delete) marker not mistaken for a table"
        );

        std::fs::write(&log, "digest_forward: cost — model calls 0; tiles deleted 0; writes: (none)\n").unwrap();
        assert!(tables_written(&log).is_empty(), "a pass that wrote nothing asks for no compaction");
    }

    /// A stage file whose `read` is the given shell line under a one-second limit, so the queue
    /// kills it, with the `compact` stand-in beside it so what a killed job asks for can be seen.
    fn killable_read_stages(dir: &Path, name: &str, shell: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(
            &path,
            format!(
                "[stages.compact]\ncwd = \"inputs/tools\"\nsource_kind = \"store\"\n\
                 parallelism = 1\ncommand = [\"true\", \"{{table}}\"]\n\n\
                 [stages.read]\ncwd = \"inputs/tools\"\nsource_kind = \"session\"\n\
                 parallelism = 1\ntimeout_s = 1\ncommand = [\"sh\", \"-c\", \"{shell}\"]\n"
            ),
        )
        .unwrap();
        path
    }

    /// The cost line the reader ends a pass with, once its writes are in the store. It is put in a
    /// file for the stand-in to print rather than in the command, because the command itself is
    /// written into the same log the queue then reads.
    fn a_cost_line(dir: &Path) -> String {
        let path = dir.join("applied.txt");
        std::fs::write(
            &path,
            "reader: cost — session alpha; run run_x; objects read 9; \
             writes: nodes 2 writes (5 rows), edges 1 write (9 rows)\n",
        )
        .unwrap();
        format!("cat {}", path.display())
    }

    /// Tick until the job is off the queue's hands, and hand back its row.
    async fn run_to_the_end(q: &Arc<Queue>, id: &str) -> Job {
        for _ in 0..200 {
            q.tick().await;
            let job = q.job(id).unwrap();
            if job.row.status == "done" || job.row.status == "failed" {
                return job;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("{id} never finished");
    }

    /// A kill is the queue's own verdict, and the queue cannot see the store. The tool can, and it
    /// says so in the cost line it prints once its writes are in. So a pass killed on the way out
    /// is `done` — and, since work no longer triggers upkeep, it queues nothing at all.
    #[tokio::test]
    async fn a_killed_job_whose_writes_landed_is_recorded_done() {
        let tmp = tempfile::tempdir().unwrap();
        let cost = a_cost_line(tmp.path());
        let stages =
            killable_read_stages(tmp.path(), "killed-applied.toml", &format!("{cost}; sleep 30"));
        let cfg = cfg_with_stages(tmp.path(), stages);
        let q = Queue::open(&cfg, None).await.unwrap();

        let read = q
            .enqueue(EnqueueRequest { stage: "read".into(), session: "alpha".into(), ..Default::default() })
            .await;
        let job = run_to_the_end(&q, &read.row.id).await;

        assert_eq!(
            job.row.status, "done",
            "the pass had applied its work; the kill caught it on the way out"
        );
        assert!(
            job.row.detail.contains("timeout after 1 s"),
            "the kill stays on the record: {}",
            job.row.detail
        );
        assert!(
            job.row.detail.contains("nodes") && job.row.detail.contains("edges"),
            "and the record says what landed: {}",
            job.row.detail
        );

        // And nothing is queued off the back of it: no stage but the job's own is in the queue.
        assert!(q.jobs().iter().all(|j| j.row.kind == "read"), "a finished job queues nothing of its own");
    }

    /// The other three of the four: killed with nothing written. Nothing about this changes — it is
    /// a failure, it says so, and tonight's sweep does it again.
    #[tokio::test]
    async fn a_killed_job_that_wrote_nothing_is_a_failure_and_asks_for_no_compaction() {
        let tmp = tempfile::tempdir().unwrap();
        let stages = killable_read_stages(tmp.path(), "killed-empty.toml", "sleep 30");
        let cfg = cfg_with_stages(tmp.path(), stages);
        let q = Queue::open(&cfg, None).await.unwrap();

        let read = q
            .enqueue(EnqueueRequest { stage: "read".into(), session: "alpha".into(), ..Default::default() })
            .await;
        let job = run_to_the_end(&q, &read.row.id).await;

        assert_eq!(job.row.status, "failed", "nothing landed, so nothing is claimed");
        assert_eq!(job.row.detail, "timeout after 1 s");
        assert!(
            !q.jobs().iter().any(|j| j.row.kind == "compact"),
            "a pass that wrote nothing leaves nothing to compact"
        );
    }

    /// What the night then sees. The sweep's list is derived from the `jobs` rows, so the two kills
    /// part company there: the one whose work landed is covered, the one that lost its pass is
    /// outstanding and is read again.
    #[tokio::test]
    async fn the_sweep_re_reads_the_kill_that_lost_its_pass_and_leaves_the_one_that_landed() {
        let tmp = tempfile::tempdir().unwrap();
        // The session decides whether the stand-in gets as far as its cost line.
        let cost = a_cost_line(tmp.path());
        let stages = killable_read_stages(
            tmp.path(),
            "killed-both.toml",
            &format!("if [ x$JOB_SESSION = xapplied ]; then {cost}; fi; sleep 30"),
        );
        let cfg = cfg_with_stages(tmp.path(), stages);
        let q = Queue::open(&cfg, None).await.unwrap();
        past(&q, "job:na", "narrate", "applied", "done", "2026-09-10T00:00:01+00:00");
        past(&q, "job:nb", "narrate", "lost", "done", "2026-09-10T00:00:02+00:00");

        let mut ended: Vec<(String, String)> = Vec::new();
        for session in ["applied", "lost"] {
            let read = q
                .enqueue(EnqueueRequest {
                    stage: "read".into(),
                    session: session.into(),
                    ..Default::default()
                })
                .await;
            let job = run_to_the_end(&q, &read.row.id).await;
            ended.push((job.row.session.clone(), job.row.status.clone()));
        }
        assert_eq!(
            ended,
            vec![("applied".to_string(), "done".to_string()), ("lost".to_string(), "failed".to_string())],
        );

        assert_eq!(
            q.sessions_needing_read(),
            vec!["lost".to_string()],
            "the night goes after the pass that was lost, and not after the one already in the store"
        );
    }

    #[test]
    fn a_compact_command_takes_its_table_as_one_argument() {
        let cfg = Config::from_env();
        let job = Job {
            row: JobRow { id: "job:abc".into(), kind: "compact".into(), ..Default::default() },
            source_kind: "store".into(),
            writer: String::new(),
            table: "narrative_summary".into(),
        };
        let args = Args { table: "narrative_summary".into(), ..Default::default() };
        assert_eq!(expand("{table}", &job, &args, &cfg), "narrative_summary");
    }



    // ---- Vector index folding -------------------------------------------------------------------










    // ---- Nightly and weekly sweeps --------------------------------------------------------------

    /// A stage file for the night: the prune the timer fires, a compaction so the "upkeep begets no
    /// upkeep" rule has something it could wrongly enqueue, and stand-ins for the session stages.
    /// Without `with_read` the reader has no entry, which is the spike's own state today.
    fn sweep_stages(dir: &Path, with_read: bool) -> PathBuf {
        let path = dir.join("sweep-stages.toml");
        let mut text = String::from(
            "[stages.prune]\ncwd = \"inputs/tools\"\nsource_kind = \"store\"\nparallelism = 1\n\
             command = [\"true\"]\n\n\
             [stages.compact]\ncwd = \"inputs/tools\"\nsource_kind = \"store\"\nparallelism = 1\n\
             command = [\"true\", \"{table}\"]\n\n\
             [stages.narrate]\ncwd = \"inputs/tools\"\nsource_kind = \"session\"\nparallelism = 1\n\
             command = [\"true\"]\n\n",
        );
        if with_read {
            text.push_str(
                "[stages.read]\ncwd = \"inputs/tools\"\nsource_kind = \"session\"\n\
                 parallelism = 1\ncommand = [\"true\"]\n\n",
            );
        }
        std::fs::write(&path, text).unwrap();
        path
    }

    /// Put a finished job row straight into the queue's list, as a restart would load it from the
    /// `jobs` table. `at` is the finish time the sweep reads.
    fn past(q: &Arc<Queue>, id: &str, stage: &str, session: &str, status: &str, at: &str) {
        q.state.lock().unwrap().jobs.push(Job {
            row: JobRow {
                id: id.into(),
                kind: stage.into(),
                session: session.into(),
                status: status.into(),
                started: at.into(),
                finished: if status == "pending" || status == "running" { String::new() } else { at.into() },
                ..Default::default()
            },
            source_kind: "session".into(),
            ..Default::default()
        });
    }

    /// The sessions a stage has a row for, each once, in queue order.
    fn sessions_of(q: &Arc<Queue>, stage: &str, status: &str) -> Vec<String> {
        let mut jobs: Vec<Job> =
            q.jobs().into_iter().filter(|j| j.row.kind == stage && j.row.status == status).collect();
        jobs.sort_by(|a, b| a.row.started.cmp(&b.row.started));
        jobs.into_iter().map(|j| j.row.session).collect()
    }

    /// The session index's two answers, without a store or a session list.
    struct StubWorker {
        distilled: Vec<String>,
    }

    impl InProcessStage for StubWorker {
        fn run(&self, _job: Job) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send>> {
            Box::pin(async { Ok("the stub ran nothing".to_string()) })
        }
        fn touched(&self, _session: String, _stage: String) {}
        fn newest_run(&self, _session: String) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send>> {
            Box::pin(async { Ok(None) })
        }
        fn behind_distilled(&self, _cap: usize) -> Pin<Box<dyn Future<Output = Vec<String>> + Send>> {
            Box::pin(async { Vec::new() })
        }
        fn distilled_after(
            &self,
            after: String,
            cap: usize,
        ) -> Pin<Box<dyn Future<Output = Vec<String>> + Send>> {
            let mut ids = self.distilled.clone();
            ids.sort();
            let split = ids.partition_point(|s| *s <= after);
            let arc: Vec<String> =
                ids[split..].iter().chain(ids[..split].iter()).take(cap).cloned().collect();
            Box::pin(async move { arc })
        }
    }

    /// Two narrates and the reads around them, as a week of jobs leaves them.
    async fn a_week_of_jobs(cfg: &Config) -> Arc<Queue> {
        let q = Queue::open(cfg, None).await.unwrap();
        // moved and never read: the plain hole.
        past(&q, "job:n1", "narrate", "moved", "done", "2026-09-10T00:00:03+00:00");
        // read after its narrate: nothing to do.
        past(&q, "job:n2", "narrate", "read-after", "done", "2026-09-10T00:00:01+00:00");
        past(&q, "job:r2", "read", "read-after", "done", "2026-09-10T00:00:02+00:00");
        // read, and then distilled again: read up to a point and no further.
        past(&q, "job:r3", "read", "read-before", "done", "2026-09-10T00:00:01+00:00");
        past(&q, "job:n3", "narrate", "read-before", "done", "2026-09-10T00:00:04+00:00");
        // a read already waiting: covered, and a second must not be stacked behind it.
        past(&q, "job:n4", "narrate", "read-pending", "done", "2026-09-10T00:00:05+00:00");
        past(&q, "job:r4", "read", "read-pending", "pending", "2026-09-10T00:00:05+00:00");
        // a read that died: a crash, a restart mid-job. The night must catch this one.
        past(&q, "job:n5", "narrate", "read-failed", "done", "2026-09-10T00:00:02+00:00");
        past(&q, "job:r5", "read", "read-failed", "failed", "2026-09-10T00:00:06+00:00");
        // never distilled, and a narrate that failed: neither has blocks to read.
        past(&q, "job:i6", "intake", "never-narrated", "done", "2026-09-10T00:00:01+00:00");
        past(&q, "job:n7", "narrate", "narrate-failed", "failed", "2026-09-10T00:00:07+00:00");
        q
    }

    #[tokio::test]
    async fn the_nightly_sweeps_the_sessions_that_moved_and_leaves_the_others() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = cfg_with_stages(tmp.path(), sweep_stages(tmp.path(), true));
        let q = a_week_of_jobs(&cfg).await;

        assert_eq!(
            q.sessions_needing_read(),
            vec![
                "read-failed".to_string(),  // the read died: still outstanding
                "moved".to_string(),
                "read-before".to_string(), // distilled again since its read
            ],
            "a session whose newest done narrate has no done read after it, oldest narrate first; \
             the one with a read already waiting is covered by it"
        );

        let queued = q.sweep_moved().await;
        assert_eq!(
            queued,
            vec!["read-failed".to_string(), "moved".to_string(), "read-before".to_string()],
            "a read for each, and none for the sessions that are read, undistilled or failed"
        );
        assert_eq!(
            sessions_of(&q, "read", "pending"),
            vec![
                "read-pending".to_string(),
                "read-failed".to_string(),
                "moved".to_string(),
                "read-before".to_string(),
            ],
            "one pending read per session: the one already waiting was not stacked on"
        );

        // And the sweep enqueues reads and nothing else: upkeep begets no upkeep.
        q.night().await;
        let kinds = pending_kinds(&q);
        assert!(
            kinds.iter().all(|k| k == "read"),
            "the night's sweeps queue reads and no compaction or prune of their own: {kinds:?}"
        );
        assert_eq!(
            sessions_of(&q, "read", "pending").len(),
            4,
            "and the prune's own sweep found nothing new to add"
        );
    }

    #[tokio::test]
    async fn the_nightly_sweep_stops_at_its_cap_and_the_rest_waits_for_the_next_night() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = cfg_with_stages(tmp.path(), sweep_stages(tmp.path(), true));
        cfg.sweep_max = 2;
        let q = a_week_of_jobs(&cfg).await;

        assert_eq!(
            q.sweep_moved().await,
            vec!["read-failed".to_string(), "moved".to_string()],
            "the cap holds, and the longest-waiting go first"
        );
        // Nothing was marked off, so what the cap left out is still outstanding — that is the point
        // of reading the list off the `jobs` table rather than off a watermark.
        assert!(
            q.sessions_needing_read().contains(&"read-before".to_string()),
            "the session the cap left out is still owed a read tomorrow night"
        );

        let mut none = cfg.clone();
        none.sweep_max = 0;
        let q0 = a_week_of_jobs(&none).await;
        assert!(q0.sweep_moved().await.is_empty(), "a cap of none sweeps nothing");
    }

    #[tokio::test]
    async fn the_weekly_sweep_fires_on_its_own_schedule_and_not_every_night() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = cfg_with_stages(tmp.path(), sweep_stages(tmp.path(), true));
        cfg.weekly_max = 2;
        let q = Queue::open(&cfg, None).await.unwrap();
        q.set_in_process(Arc::new(StubWorker {
            distilled: vec!["a".into(), "b".into(), "c".into()],
        }));

        // The first night: one arc of the circuit, capped, whether or not those sessions moved.
        assert_eq!(
            q.sweep_weekly().await,
            vec!["a".to_string(), "b".to_string()],
            "every distilled session is in the circuit, not only the ones that moved"
        );
        let mark = read_sweep_mark(&cfg);
        assert_eq!(mark.weekly_on, chrono::Local::now().format("%Y-%m-%d").to_string());
        assert_eq!(mark.weekly_from, "b", "and where it stopped, so next week resumes after it");

        // Every night after it, including the prune's own nightly moment: nothing.
        assert!(q.sweep_weekly().await.is_empty(), "a second night in the same week sweeps nothing");
        q.night().await;
        assert_eq!(
            sessions_of(&q, "read", "pending"),
            vec!["a".to_string(), "b".to_string()],
            "the nightly moment does not fire the weekly again"
        );

        // A week later it fires, and the circuit turns: the arc resumes after b and wraps.
        write_sweep_mark(
            &cfg,
            &SweepMark { weekly_on: "2026-09-01".into(), weekly_from: "b".into() },
        );
        assert_eq!(days_between("2026-09-01", "2026-09-08"), Some(7));
        let queued = q.sweep_weekly().await;
        assert_eq!(queued, vec!["c".to_string()], "c is new; a already has a read waiting");
        let mut swept = sessions_of(&q, "read", "pending");
        swept.sort();
        assert_eq!(
            swept,
            vec!["a".to_string(), "b".to_string(), "c".to_string()],
            "a cap smaller than the store still reaches every session, one arc at a time, and \
             stacks nothing on a read already waiting"
        );
        assert_eq!(read_sweep_mark(&cfg).weekly_from, "a", "the cursor wrapped with the arc");
    }

    #[tokio::test]
    async fn a_stage_with_no_tool_makes_both_sweeps_harmless() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = cfg_with_stages(tmp.path(), sweep_stages(tmp.path(), false));
        let q = a_week_of_jobs(&cfg).await;
        q.set_in_process(Arc::new(StubWorker { distilled: vec!["a".into(), "b".into()] }));
        assert!(!q.has_tool("read"), "no entry in the stage file, so no tool");

        assert!(q.sweep_moved().await.is_empty(), "nothing is enqueued for a stage with no tool");
        assert!(q.sweep_weekly().await.is_empty(), "nor by the weekly");
        assert!(
            !cfg.sweep_state().exists(),
            "and the week is not marked off, so the first night after the tool arrives sweeps"
        );

        // The whole nightly moment, with the prune's own hook: still nothing, and nothing wedged.
        // The one pending read is the row the week left behind, not a row a sweep added.
        q.night().await;
        let waiting: Vec<String> = q
            .jobs()
            .iter()
            .filter(|j| j.row.status == "pending")
            .map(|j| j.row.id.clone())
            .collect();
        assert_eq!(
            waiting,
            vec!["job:r4".to_string()],
            "no read row, no compaction, no second prune — only what was already waiting"
        );

    }
    // ---- Session classifier --------------------------------------------------------------------

    /// A stage file with stand-in narrate, summarize and read, and the spike's own classifier: the
    /// real `policy.py` and `decisions.toml` in `inputs/tools`, asked as the service asks them.
    fn classified_stages(dir: &Path, classifier: &str) -> PathBuf {
        let path = dir.join("classified-stages.toml");
        let mut text = String::new();
        for name in ["narrate", "title", "read"] {
            text.push_str(&format!(
                "[stages.{name}]\ncwd = \"inputs/tools\"\nsource_kind = \"session\"\n\
                 parallelism = 1\ncommand = [\"true\"]\n\n"
            ));
        }
        text.push_str(&format!("[classifier]\ncwd = \"inputs/tools\"\ncommand = {classifier}\ntimeout_s = 30\n"));
        std::fs::write(&path, text).unwrap();
        path
    }

    const POLICY: &str = "[\"python3\", \"policy.py\", \"verdict\"]";

    /// Facts as the store would give them, per session, and the night's two lists.
    struct FactsWorker {
        behind: Vec<String>,
    }

    fn facts_of(session: &str) -> serde_json::Value {
        let (sub, turns, replies) = match session {
            "a-subagent" => (true, 6, 3),
            "nothing-said" => (false, 1, 0),
            _ => (false, 6, 3),
        };
        serde_json::json!({ "session": session, "source": "claude-code", "title": "", "is_subagent": sub,
                            "messages": 20, "turns": turns, "replies": replies })
    }

    impl InProcessStage for FactsWorker {
        fn run(&self, _job: Job) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send>> {
            Box::pin(async { Ok("ran nothing".to_string()) })
        }
        fn touched(&self, _session: String, _stage: String) {}
        fn newest_run(&self, _session: String) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send>> {
            Box::pin(async { Ok(None) })
        }
        fn behind_distilled(&self, _cap: usize) -> Pin<Box<dyn Future<Output = Vec<String>> + Send>> {
            let b = self.behind.clone();
            Box::pin(async move { b })
        }
        fn distilled_after(&self, _after: String, cap: usize) -> Pin<Box<dyn Future<Output = Vec<String>> + Send>> {
            let b: Vec<String> = self.behind.iter().take(cap).cloned().collect();
            Box::pin(async move { b })
        }
        fn session_facts(
            &self,
            session: String,
        ) -> Pin<Box<dyn Future<Output = Result<Option<serde_json::Value>, String>> + Send>> {
            Box::pin(async move { Ok(Some(facts_of(&session))) })
        }
    }

    async fn classified_queue(dir: &Path, classifier: &str, behind: &[&str]) -> Arc<Queue> {
        let cfg = cfg_with_stages(dir, classified_stages(dir, classifier));
        let q = Queue::open(&cfg, None).await.unwrap();
        q.set_in_process(Arc::new(FactsWorker { behind: behind.iter().map(|s| s.to_string()).collect() }));
        q
    }

    fn narrate(session: &str) -> EnqueueRequest {
        EnqueueRequest { stage: "narrate".into(), session: session.into(), ..Default::default() }
    }

    #[tokio::test]
    async fn a_posted_subagent_gets_no_narrate_and_a_conversation_does() {
        let tmp = tempfile::tempdir().unwrap();
        let q = classified_queue(tmp.path(), POLICY, &[]).await;
        match q.enqueue_processing(narrate("a-subagent")).await {
            Enqueued::Refused(why) => assert!(why.contains("agent-run"), "{why}"),
            other => panic!("a sub-agent was not refused: {other:?}"),
        }
        match q.enqueue_processing(narrate("nothing-said")).await {
            Enqueued::Refused(why) => assert!(why.contains("no-conversation"), "{why}"),
            other => panic!("a session with no reply was not refused: {other:?}"),
        }
        assert!(matches!(q.enqueue_processing(narrate("a-conversation")).await, Enqueued::Queued(_)));
        assert_eq!(sessions_of(&q, "narrate", "pending"), vec!["a-conversation".to_string()]);
        // and the cycle's door says the same
        assert!(q.enqueue_admitted(narrate("a-subagent")).await.is_err());
        let summarize = EnqueueRequest { stage: "title".into(), session: "a-subagent".into(), ..Default::default() };
        assert!(q.enqueue_admitted(summarize).await.is_err(), "no title for a sub-agent either");
        assert!(q.jobs().iter().all(|j| j.row.session == "a-conversation"), "no job of any stage for the others");
    }

    #[tokio::test]
    async fn the_night_pokes_and_sweeps_only_conversations() {
        let tmp = tempfile::tempdir().unwrap();
        let q = classified_queue(tmp.path(), POLICY, &["a-subagent", "a-conversation"]).await;
        // both narrated before the classifier was asked, as the 53 sub-agents of 10-03 were
        past(&q, "job:n1", "narrate", "a-subagent", "done", "2026-10-03T03:00:00+00:00");
        past(&q, "job:n2", "narrate", "a-conversation", "done", "2026-10-03T03:00:01+00:00");
        q.night().await;
        assert_eq!(sessions_of(&q, "narrate", "pending"), vec!["a-conversation".to_string()], "the poke");
        assert_eq!(sessions_of(&q, "read", "pending"), vec!["a-conversation".to_string()], "the sweeps");
    }

    #[tokio::test]
    async fn a_done_narrate_of_a_subagent_starts_no_summarize() {
        let tmp = tempfile::tempdir().unwrap();
        let q = classified_queue(tmp.path(), POLICY, &[]).await;
        // a narrate that built something (its cost line names a table it wrote)
        std::fs::write(q.cfg.job_log("job:n1"), "digest_forward: cost — model calls 1; tiles deleted 0; writes: session_cache 1 write (1 row)\n").unwrap();
        q.after(&finished("job:n1", "narrate", "a-subagent", "done")).await;
        // a narrate that built something (its cost line names a table it wrote)
        std::fs::write(q.cfg.job_log("job:n2"), "digest_forward: cost — model calls 1; tiles deleted 0; writes: session_cache 1 write (1 row)\n").unwrap();
        q.after(&finished("job:n2", "narrate", "a-conversation", "done")).await;
        assert_eq!(sessions_of(&q, "title", "pending"), vec!["a-conversation".to_string()]);
    }

    #[tokio::test]
    async fn a_narrate_pending_from_before_is_cancelled_when_it_would_start() {
        let tmp = tempfile::tempdir().unwrap();
        let q = classified_queue(tmp.path(), POLICY, &[]).await;
        past(&q, "job:old", "narrate", "a-subagent", "pending", "2026-10-03T02:53:00+00:00");
        for _ in 0..100 {
            q.tick().await;
            if q.job("job:old").unwrap().row.status == "cancelled" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let job = q.job("job:old").unwrap();
        assert_eq!(job.row.status, "cancelled", "{}", job.row.detail);
        assert!(job.row.detail.contains("agent-run"), "{}", job.row.detail);
        assert_eq!(job.row.pid, 0, "no process was started");
    }

    #[tokio::test]
    async fn a_classifier_that_cannot_answer_is_a_no() {
        let tmp = tempfile::tempdir().unwrap();
        let q = classified_queue(tmp.path(), "[\"false\"]", &[]).await;
        match q.enqueue_processing(narrate("a-conversation")).await {
            Enqueued::Refused(why) => assert!(why.contains("could not be asked"), "{why}"),
            other => panic!("processed without an answer: {other:?}"),
        }
        assert!(q.jobs().is_empty());
    }

    #[tokio::test]
    async fn stages_with_no_classifier_gate_nothing_and_other_stages_are_never_asked() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = cfg_with_stages(tmp.path(), narrate_stages(tmp.path(), false));
        let q = Queue::open(&cfg, None).await.unwrap();
        q.set_in_process(Arc::new(FactsWorker { behind: vec![] }));
        assert!(q.admits("narrate", "a-subagent").await.is_ok(), "no [classifier]: as before");
        let q = classified_queue(tmp.path(), POLICY, &[]).await;
        assert!(q.admits("intake", "a-subagent").await.is_ok(), "intake always stores raw");
        assert!(q.admits("measure", "").await.is_ok());
    }

    #[test]
    fn the_spikes_stages_file_names_the_classifier() {
        let spike = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let c = read_classifier(&spike.join("stages.toml"), &spike).unwrap().expect("a [classifier] entry");
        assert!(c.command.iter().any(|a| a == "policy.py") && c.command.iter().any(|a| a == "verdict"));
        assert_eq!(c.cwd.as_deref(), Some("inputs/tools"));
    }

}

#[cfg(test)]
mod recovered_tests {
    use super::*;

    fn job(kind: &str, session: &str, status: &str, finished: &str) -> Job {
        Job {
            row: JobRow {
                kind: kind.into(),
                session: session.into(),
                status: status.into(),
                finished: finished.into(),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn a_failure_is_recovered_only_by_later_success_of_the_same_work() {
        let jobs = vec![
            job("narrate", "alpha", "failed", "2026-09-16T01:00:00Z"),
            job("narrate", "alpha", "done", "2026-09-16T02:00:00Z"),
            job("narrate", "beta", "failed", "2026-09-16T01:00:00Z"),
            job("title", "alpha", "done", "2026-09-16T03:00:00Z"),
        ];
        assert!(recovered_by_later_success(&jobs[0], &jobs), "alpha was retried and succeeded");
        assert!(!recovered_by_later_success(&jobs[2], &jobs), "beta never succeeded");
    }

    #[test]
    fn an_earlier_success_does_not_recover_a_later_failure() {
        let jobs = vec![
            job("narrate", "alpha", "done", "2026-09-16T01:00:00Z"),
            job("narrate", "alpha", "failed", "2026-09-16T02:00:00Z"),
        ];
        assert!(!recovered_by_later_success(&jobs[1], &jobs), "the success came first");
    }

    #[test]
    fn a_compaction_of_one_table_does_not_recover_a_failure_on_another() {
        let mut f = job("compact", "", "failed", "2026-09-16T01:00:00Z");
        f.table = "raw".into();
        let mut d = job("compact", "", "done", "2026-09-16T02:00:00Z");
        d.table = "jobs".into();
        let jobs = vec![f.clone(), d];
        assert!(!recovered_by_later_success(&f, &jobs), "different tables, different work");
    }

    #[tokio::test]
    async fn restore_point_terminal_transitions_flush_dirty_synchronously_when_resilient() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::from_env();
        cfg.spike_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        cfg.state_dir = dir.path().to_path_buf();
        let st_file = dir.path().join("stages.toml");
        std::fs::write(&st_file, "[stages]\n").unwrap();
        cfg.stages_file = st_file;
        cfg.overrides = crate::config::EnvOverrides::quiet();
        cfg.mem_resilience = true;
        cfg.ensure_dirs().unwrap();

        let q = Queue::open(&cfg, None).await.unwrap();

        // Non-terminal "running" stays buffered in dirty.
        let running = job("restore_point", "", "running", "");
        q.save(&running).await;
        assert_eq!(q.dirty.lock().unwrap().len(), 1, "running stays buffered until tick");

        // Terminal statuses ("done", "failed", "cancelled") trigger synchronous write_statuses() draining dirty.
        for status in ["done", "failed", "cancelled"] {
            let mut j = job("restore_point", "", status, "2026-12-01T00:00:00Z");
            j.row.id = format!("job:rp-{status}");
            q.save(&j).await;
            assert!(
                q.dirty.lock().unwrap().is_empty(),
                "restore_point terminal status {status:?} must drain dirty synchronously"
            );
        }

        // Ordinary non-restore_point jobs stay buffered until the 60s tick.
        let mut ordinary = job("narrate", "s1", "done", "2026-12-01T00:00:00Z");
        ordinary.row.id = "job:narr-1".into();
        q.save(&ordinary).await;
        assert_eq!(q.dirty.lock().unwrap().len(), 1, "non-restore_point stays buffered");

        // Flag-OFF preserves exact legacy buffering even for restore_point done.
        cfg.mem_resilience = false;
        let q_off = Queue::open(&cfg, None).await.unwrap();
        let mut rp_off = job("restore_point", "", "done", "2026-12-01T00:00:00Z");
        rp_off.row.id = "job:rp-off".into();
        q_off.save(&rp_off).await;
        assert_eq!(q_off.dirty.lock().unwrap().len(), 1, "flag OFF buffers restore_point done");
    }

    #[tokio::test]
    async fn redim_pause_and_drain_waits_for_active_writer_and_restores_paused_state() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::from_env();
        cfg.spike_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        cfg.state_dir = dir.path().to_path_buf();
        let st_file = dir.path().join("stages.toml");
        std::fs::write(&st_file, "[stages.narrate]\ncommand = [\"true\"]\nparallelism = 1\n").unwrap();
        cfg.stages_file = st_file;
        cfg.overrides = crate::config::EnvOverrides::quiet();
        cfg.ensure_dirs().unwrap();

        let q = Queue::open(&cfg, None).await.unwrap();
        // Pre-pause `title` while leaving `narrate` unpaused so we verify exact restoration.
        q.set_paused("title", true);
        q.set_paused("narrate", false);

        // Simulate an active narrate writer and a queued second narrate waiting behind it.
        let mut active = job("narrate", "s-active", "running", "");
        active.row.id = "job:active-writer".into();
        let mut waiting = job("narrate", "s-waiting", "pending", "");
        waiting.row.id = "job:waiting-writer".into();
        {
            let mut st = q.state.lock().unwrap();
            st.jobs.push(active);
            st.jobs.push(waiting);
        }

        let q_bg = q.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            let mut st = q_bg.state.lock().unwrap();
            if let Some(j) = st.jobs.iter_mut().find(|j| j.row.id == "job:active-writer") {
                j.row.status = "done".into();
            }
        });

        let t0 = Instant::now();
        let guard = q
            .pause_and_drain_for_redim(Duration::from_secs(2))
            .await
            .expect("should drain once active writer finishes");
        assert!(t0.elapsed() >= Duration::from_millis(100), "must wait for active writer to finish");
        // Strictly in-memory hold: persisted paused flags must NOT have been mutated.
        assert!(
            !q.paused().contains("narrate"),
            "in-memory redim_hold must not persist a paused flag for narrate"
        );
        let flags_on_disk = std::fs::read_to_string(cfg.queue_flags()).unwrap_or_default();
        assert!(
            !flags_on_disk.contains("narrate"),
            "state/queue.json must never record narrate paused by redim_hold: {flags_on_disk}"
        );

        // Even while narrate is unpaused, tick must not start pending work while the guard is held.
        q.tick().await;
        assert!(
            q.running_redim_jobs().is_empty(),
            "redim_hold must prevent tick from starting a new hot_buffer writer mid-swap"
        );

        // A user's manual pause made mid-drain must be preserved after the guard drops.
        q.set_paused("narrate", true);
        drop(guard);
        assert_eq!(q.redim_hold.load(Ordering::SeqCst), 0, "redim_hold must return to 0");
        let after = q.paused();
        assert!(after.contains("narrate"), "manual pause made mid-drain must not be clobbered");
        assert!(after.contains("title"), "pre-paused title stage must remain paused");
    }

    #[tokio::test]
    async fn redim_pause_and_drain_times_out_when_writer_stays_busy_and_restores() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::from_env();
        cfg.spike_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        cfg.state_dir = dir.path().to_path_buf();
        let st_file = dir.path().join("stages.toml");
        std::fs::write(&st_file, "[stages]\n").unwrap();
        cfg.stages_file = st_file;
        cfg.overrides = crate::config::EnvOverrides::quiet();
        cfg.ensure_dirs().unwrap();

        let q = Queue::open(&cfg, None).await.unwrap();
        q.set_paused("narrate", false);
        let mut stuck = job("narrate", "s-busy", "running", "");
        stuck.row.id = "job:busy-writer".into();
        q.state.lock().unwrap().jobs.push(stuck);

        let err = q
            .pause_and_drain_for_redim(Duration::from_millis(120))
            .await
            .err()
            .expect("must fail with busy writers on timeout");
        assert!(
            err.iter().any(|s| s.contains("narrate") && s.contains("job:busy-writer")),
            "error must name active writer: {err:?}"
        );
        assert!(
            !q.paused().contains("narrate"),
            "narrate paused flag must remain untouched on timeout"
        );
        assert_eq!(q.redim_hold.load(Ordering::SeqCst), 0, "redim_hold must return to 0");
    }

    #[tokio::test]
    async fn night_skips_read_sweeps_when_node_miner_unconfigured_and_runs_when_configured() {
        let dir = tempfile::tempdir().unwrap();
        let spike = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let roles = dir.path().join("llm-roles.toml");
        // Release-form roles file: no local [node_miner] model declared.
        std::fs::write(
            &roles,
            "[narrator]\n[summarizer]\n[titler]\n[embedder]\nkind = \"embedding\"\n[node_miner]\nkind = \"extraction\"\n",
        )
        .unwrap();
        let st_file = dir.path().join("stages.toml");
        std::fs::write(
            &st_file,
            "[stages.read]\nsource_kind = \"session\"\ncommand = [\"true\"]\nparallelism = 1\n\
             [stages.title]\nsource_kind = \"session\"\ncommand = [\"true\"]\nparallelism = 1\n\
             [stages.narrate]\nsource_kind = \"session\"\ncommand = [\"true\"]\nparallelism = 1\n",
        )
        .unwrap();
        let mut cfg = Config::from_env();
        cfg.spike_dir = spike.clone();
        cfg.state_dir = dir.path().to_path_buf();
        cfg.stages_file = st_file;
        cfg.roles_file = roles.clone();
        cfg.overrides = crate::config::EnvOverrides::quiet();
        cfg.ensure_dirs().unwrap();

        let settings = Arc::new(
            crate::settings::Settings::open(&cfg.settings_list(), &roles, &cfg.settings_file())
                .unwrap(),
        );
        let q = Queue::open(&cfg, None).await.unwrap();
        q.set_settings(settings.clone());
        let mut done_narrate = job("narrate", "sess-1", "done", "");
        done_narrate.row.finished = "2026-01-01T00:00:00Z".into();
        q.state.lock().unwrap().jobs.push(done_narrate);

        // With models.node_miner unset and no local model declared, sweep_moved queues nothing.
        assert!(!q.read_model_available());
        assert!(q.sweep_moved().await.is_empty());
        assert!(!q.jobs().iter().any(|j| j.row.kind == "read"));

        // Configuring models.node_miner enables sweep_moved immediately.
        settings
            .write(
                "models.node_miner",
                Some(&serde_json::json!({
                    "protocol": "gliner2-api",
                    "url": "http://127.0.0.1:8799/gliner-2",
                    "model": "miner",
                    "key_env": "",
                })),
                Some(&serde_json::json!("menu")),
                Some(&serde_json::json!(0)),
            )
            .unwrap();
        assert!(q.read_model_available());
        let queued = q.sweep_moved().await;
        assert_eq!(queued, vec!["sess-1".to_string()]);
        assert!(q.jobs().iter().any(|j| j.row.kind == "read" && j.row.session == "sess-1"));
    }

    #[tokio::test]
    async fn failed_unrecovered_actionable_ignores_unset_model_stops_but_counts_real_failures() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::from_env();
        cfg.state_dir = dir.path().to_path_buf();
        cfg.stages_file = dir.path().join("stages.toml");
        std::fs::write(
            &cfg.stages_file,
            "[stages.narrate]\nsource_kind = \"session\"\ncommand = [\"true\"]\nparallelism = 1\n\
             [stages.title]\nsource_kind = \"session\"\ncommand = [\"true\"]\nparallelism = 1\n",
        )
        .unwrap();
        cfg.overrides = crate::config::EnvOverrides::quiet();
        cfg.ensure_dirs().unwrap();

        let q = Queue::open(&cfg, None).await.unwrap();
        let mk = |id: &str, kind: &str, sess: &str, detail: &str| {
            let mut j = job(kind, sess, "failed", "");
            j.row.id = id.into();
            j.row.started = "2026-01-01T00:00:00Z".into();
            j.row.finished = "2026-01-01T00:00:05Z".into();
            j.row.detail = detail.into();
            j
        };

        {
            let mut st = q.state.lock().unwrap();
            // 6 jobs stopped solely because models are unset -> raw failed=6, actionable=0.
            for i in 0..5 {
                st.jobs.push(mk(
                    &format!("job:unset-n-{i}"),
                    "narrate",
                    &format!("sess-{i}"),
                    "not_connected: models.narrator is not set in the store's settings; models.summarizer is not set in the store's settings",
                ));
            }
            st.jobs.push(mk(
                "job:unset-t-0",
                "title",
                "sess-0",
                "narrate.NotConnected: llm: [titler] models.titler is not set in the store's settings (not connected)",
            ));
        }
        assert_eq!(q.failed_unrecovered(), 6);
        assert_eq!(q.failed_unrecovered_actionable(), 0);

        // Adding one real failure and one missing-key failure for a configured model -> actionable=2.
        {
            let mut st = q.state.lock().unwrap();
            st.jobs.push(mk("job:real-1", "narrate", "sess-real", "HTTP 502 Bad Gateway"));
            st.jobs.push(mk(
                "job:key-1",
                "narrate",
                "sess-key",
                "not_connected: models.narrator names the key MODEL_KEY_X, which is not set on this machine",
            ));
        }
        assert_eq!(q.failed_unrecovered(), 8);
        assert_eq!(q.failed_unrecovered_actionable(), 2);
    }
}
