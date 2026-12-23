//! The store service's side of the distillation service.
//!
//! The distillation service — one Python program, always running — connects to `GET /work` once its models are
//! loaded. The queue stays here: when a distillation job may start, it is sent down that stream as one JSON event
//! (`id`, `stage` — narrate, read, title or decide — `session`, `run`, `cap`), and the job waits for
//! `POST /jobs/:id/done`. `POST /jobs/:id/progress` reports while it works; nothing is killed on a timer. A restart
//! of the distillation service is a reconnect: the job it had in hand goes back to pending and is sent again.
//!
//! Which way a job goes: by default, to the distillation service when it is connected. Once it has connected, a
//! distillation job waits for it while it is away (a restart is a reconnect); only a store service that has never
//! seen it starts programs per job (the old way), as the unit tests' does. `DT_DISTILL=programs` keeps the old way always — the way back; `DT_DISTILL=service`
//! makes the distillation jobs wait for the distillation service instead. The narration decision follows the same
//! rule, so a save never waits on a service that is down.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};

/// The queue stages the distillation service runs, and the `/work` stage each is sent as.
pub fn work_stage(queue_stage: &str) -> Option<&'static str> {
    match queue_stage {
        "narrate" => Some("narrate"),
        "title" | "summarize" => Some("title"),
        "read" | "read_batch" => Some("read"),
        _ => None,
    }
}

/// What `POST /jobs/:id/done` carries.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Done {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub exit: Option<i64>,
    #[serde(default)]
    pub calls: Option<u64>,
    #[serde(default)]
    pub tokens_in: Option<u64>,
    #[serde(default)]
    pub tokens_out: Option<u64>,
    #[serde(default)]
    pub wrote: Option<Value>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
    /// The job's own output, as the program per job wrote it to its log.
    #[serde(default)]
    pub log: Option<String>,
    /// A decision's verdict.
    #[serde(default)]
    pub result: Option<Value>,
    #[serde(default)]
    pub seconds: Option<f64>,
    #[serde(default)]
    pub rss_mb: Option<f64>,
    #[serde(default)]
    pub reader_loads: Option<u64>,
}

/// Why a job did not come back.
#[derive(Debug)]
pub enum Gone {
    /// No distillation service is connected.
    NotConnected,
    /// It went away with the job in hand (a restart): the job is sent again when it is back.
    Dropped,
}

struct Waiting {
    conn: u64,
    reply: oneshot::Sender<Done>,
}

/// The connection to the distillation service, the jobs in its hands and their progress.
pub struct Distiller {
    programs: bool,
    wait: bool,
    ever: std::sync::atomic::AtomicBool,
    conn: Mutex<Option<(u64, mpsc::UnboundedSender<String>)>>,
    waiting: Mutex<HashMap<String, Waiting>>,
    progress: Mutex<HashMap<String, (Instant, Value)>>,
    /// One job at a time (the decisions apart, which are answered between).
    slot: tokio::sync::Semaphore,
    seq: AtomicU64,
    /// Set by the queue: wakes the scheduler when the distillation service connects.
    pub on_connect: Mutex<Option<std::sync::Arc<tokio::sync::Notify>>>,
}

impl Distiller {
    pub fn from_env() -> Self {
        let mode = std::env::var("DT_DISTILL").unwrap_or_default().trim().to_ascii_lowercase();
        Distiller {
            programs: mode == "programs",
            wait: mode == "service",
            ever: std::sync::atomic::AtomicBool::new(false),
            conn: Mutex::new(None),
            waiting: Mutex::new(HashMap::new()),
            progress: Mutex::new(HashMap::new()),
            slot: tokio::sync::Semaphore::new(1),
            seq: AtomicU64::new(1),
            on_connect: Mutex::new(None),
        }
    }

    /// `DT_DISTILL=programs`: the old way, a program per job.
    pub fn programs(&self) -> bool {
        self.programs
    }

    pub fn connected(&self) -> bool {
        self.conn.lock().unwrap().is_some()
    }

    /// Whether a distillation job starting now goes to the distillation service.
    pub fn takes_jobs(&self) -> bool {
        !self.programs && self.connected()
    }

    /// Whether a distillation job must wait, pending, for the distillation service (`DT_DISTILL=service`).
    pub fn must_wait(&self) -> bool {
        !self.programs && (self.wait || self.ever.load(Ordering::Relaxed)) && !self.connected()
    }

    /// The mode, for `/health`: `service`, `programs`, or `auto` (the service when connected).
    pub fn mode(&self) -> &'static str {
        if self.programs { "programs" } else if self.wait { "service" } else { "auto" }
    }

    /// A new `/work` stream: it replaces any older one, whose jobs go back to pending.
    pub fn connect(&self) -> (u64, mpsc::UnboundedReceiver<String>) {
        let id = self.seq.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        self.ever.store(true, Ordering::Relaxed);
        let old = self.conn.lock().unwrap().replace((id, tx));
        if let Some((old_id, _)) = old {
            self.drop_jobs_of(old_id);
        }
        println!("distillation :: the distillation service connected to /work (stream {id})");
        store::readlog::proc_event(json!({"event": "connect", "what": "distillation service", "stream": id}));
        if let Some(n) = self.on_connect.lock().unwrap().clone() {
            n.notify_one();
        }
        (id, rx)
    }

    /// The stream `id` ended: its jobs go back to pending.
    pub fn disconnect(&self, id: u64) {
        {
            let mut c = self.conn.lock().unwrap();
            if matches!(&*c, Some((cur, _)) if *cur == id) {
                *c = None;
                println!("distillation :: the distillation service went away (stream {id})");
                store::readlog::proc_event(json!({"event": "disconnect", "what": "distillation service", "stream": id}));
            }
        }
        self.drop_jobs_of(id);
    }

    fn drop_jobs_of(&self, conn: u64) {
        let mut w = self.waiting.lock().unwrap();
        let gone: Vec<String> = w.iter().filter(|(_, v)| v.conn == conn).map(|(k, _)| k.clone()).collect();
        for k in gone {
            w.remove(&k); // dropping the sender tells the waiting job it was dropped
        }
    }

    fn send(&self, id: &str, event: Value) -> Result<oneshot::Receiver<Done>, Gone> {
        let c = self.conn.lock().unwrap();
        let Some((conn, tx)) = &*c else { return Err(Gone::NotConnected) };
        let (reply, rx) = oneshot::channel();
        self.waiting.lock().unwrap().insert(id.to_string(), Waiting { conn: *conn, reply });
        if tx.send(event.to_string()).is_err() {
            self.waiting.lock().unwrap().remove(id);
            return Err(Gone::NotConnected);
        }
        Ok(rx)
    }

    /// Send one job and wait for its `done`, however long it takes; its progress is watched, not timed.
    pub async fn run(&self, id: &str, stage: &str, session: &str, run: &str, cap: Option<u64>) -> Result<Done, Gone> {
        let _slot = self.slot.acquire().await.map_err(|_| Gone::NotConnected)?;
        let rx = self.send(id, json!({"id": id, "stage": stage, "session": session, "run": run, "cap": cap}))?;
        store::readlog::proc_event(json!({"event": "send", "what": "work", "stage": stage, "session": session, "job": id}));
        let out = rx.await.map_err(|_| Gone::Dropped);
        self.progress.lock().unwrap().remove(id);
        store::readlog::proc_event(json!({"event": "done", "what": "work", "stage": stage, "job": id,
            "ok": out.is_ok()}));
        out
    }

    /// The narration decision for one session, asked of the distillation service: its verdict, as
    /// `policy.py verdict` answers it.
    pub async fn decide(&self, session: &str) -> Result<Done, Gone> {
        let id = format!("decide:{}", self.seq.fetch_add(1, Ordering::Relaxed));
        let rx = self.send(&id, json!({"id": id, "stage": "decide", "session": session, "run": "", "cap": null}))?;
        store::readlog::proc_event(json!({"event": "send", "what": "work", "stage": "decide", "session": session, "job": id}));
        // A decision takes milliseconds. One not answered in 30 s means the distillation service is stuck; the
        // question goes to the program instead, as when it is not connected, so a save or an enqueue never hangs on
        // it. Nothing is stopped: the distillation service's own work goes on.
        match tokio::time::timeout(std::time::Duration::from_secs(30), rx).await {
            Ok(r) => r.map_err(|_| Gone::Dropped),
            Err(_) => {
                self.waiting.lock().unwrap().remove(&id);
                println!("distillation :: no answer to {id} in 30 s; the classifier program is asked instead");
                Err(Gone::NotConnected)
            }
        }
    }

    /// `POST /jobs/:id/done`. `false` when no job of that id is waiting.
    pub fn done(&self, id: &str, body: Done) -> bool {
        match self.waiting.lock().unwrap().remove(id) {
            Some(w) => w.reply.send(body).is_ok(),
            None => false,
        }
    }

    /// `POST /jobs/:id/progress`: kept, and `true` when it says something new (a new phase or more calls).
    pub fn progress(&self, id: &str, body: Value) -> bool {
        let mut p = self.progress.lock().unwrap();
        let changed = match p.get(id) {
            Some((_, prev)) => prev.get("phase") != body.get("phase") || prev.get("calls") != body.get("calls"),
            None => true,
        };
        p.insert(id.to_string(), (Instant::now(), body));
        changed
    }

    /// Each job in hand: its last progress and how long ago it came.
    pub fn in_hand(&self) -> Vec<Value> {
        self.progress
            .lock()
            .unwrap()
            .iter()
            .map(|(id, (at, v))| json!({"job": id, "progress": v, "seconds_since": at.elapsed().as_secs()}))
            .collect()
    }
}
