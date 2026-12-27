//! What the service reads from its environment. Four values, all optional but one.

use std::path::{Path, PathBuf};

/// The default port when neither `PORT` nor `~/.pioneer/config` specifies one.
/// Packaged installs configure `datalake.port` (default 8701) via `~/.pioneer/config`.
pub const DEFAULT_PORT: u16 = 8111;
/// The Memory Builder Service fallback address when neither `DT_MEMORY_BUILDER` nor `~/.pioneer/config` sets one.
pub const DEFAULT_MEMORY_BUILDER: &str = "http://127.0.0.1:8122";
/// Default streaming upload cap for `POST /intake/asset` (256 MiB; overridable via `DT_MAX_ASSET_BYTES`).
pub const DEFAULT_MAX_ASSET_BYTES: usize = 256 * 1024 * 1024;

/// Seconds between the store's passes when neither `store.pass.every` nor `DT_MAINTAIN_EVERY` says.
pub const DEFAULT_MAINTAIN_EVERY_S: u64 = 3600;

/// The embedding task type the service embeds a question with, and whose map column it searches, when
/// `DT_EMBEDDING_TYPE` says nothing: the node's own (`default_embedding`), as narrate writes it.
pub const DEFAULT_EMBEDDING_TYPE: &str = "embedder";

/// The hour, local time, the night's poke and sweeps fire when `DT_NIGHTLY_HOUR` says nothing.
pub const DEFAULT_NIGHTLY_HOUR: u32 = 3;

/// How many sessions one catch-up poke distils when `DT_POKE_MAX` says nothing.
///
/// Deliberately small. Each one is a paid model call on a session deep enough to have been
/// distilled before, and a night where many sessions are behind must not become a large bill.
pub const DEFAULT_POKE_MAX: usize = 3;

/// How many sessions the nightly sweep of the sessions that moved may enqueue a read for when
/// `DT_SWEEP_MAX` says nothing.
///
/// Much larger than [`DEFAULT_POKE_MAX`] because a read is not a paid model call: it embeds through
/// the spike's own embedder and searches the store. What it bounds is the night — a read is a
/// subprocess against the store, and 200 of them is a few tens of minutes of the `read` stage. A
/// normal night has a handful; 200 is the headroom for a week nobody watched. Nothing is lost by
/// the cap: the sweep derives its list from the `jobs` table rather than from a watermark, so what
/// it does not reach tonight is still outstanding tomorrow night.
pub const DEFAULT_SWEEP_MAX: usize = 200;

/// How many sessions the weekly sweep may enqueue a read for when `DT_WEEKLY_MAX` says nothing.
///
/// The weekly sweep is a rotation over **every** distilled session, most of which the reader will
/// skip. The cap is therefore an arc of the circuit, not a limit on the work that needs doing: at
/// 200 a week, today's 746 distilled sessions come round about once a month. Raising it shortens
/// the circuit and lengthens the wait a freshly distilled session's own read sits through behind the
/// arc, because the scheduler starts pending jobs oldest first.
pub const DEFAULT_WEEKLY_MAX: usize = 200;

/// How many days apart two weekly sweeps are.
pub const WEEKLY_DAYS: i64 = 7;

/// Where the service is, what it listens on, and where it keeps its own files.
#[derive(Clone, Debug)]
pub struct Config {
    /// The port to listen on: `PORT` (or `datalake.port` from `~/.pioneer/config`), else `DEFAULT_PORT`.
    pub port: u16,
    /// The program folder holding `stages.toml` and `service/settings-list.toml`. Every path the queue
    /// resolves must stay inside it.
    pub spike_dir: PathBuf,
    /// `STATE_DIR`, else `state/` inside the spike folder: the spool, the logs, the views, the
    /// queue's flags and the asset door's spill files.
    pub state_dir: PathBuf,
    /// `DT_LLM_ROLES`, else `inputs/tools/llm-roles.toml` in the spike folder: the task-type file, the
    /// one place a model and its endpoint are named. The service's question embedding is read
    /// from it; the tools it starts read it too.
    pub roles_file: PathBuf,
    /// `DT_EMBEDDING_TYPE`, else `embedder`: the embedding task type a question is embedded with.
    pub embedding_type: String,
    /// `DT_WORKER_ADMIN`: the SeaweedFS admin the worker is told through after a flush that landed rows
    /// (`http://127.0.0.1:<port>`). Unset: the worker is not told, and the maintenance report says so.
    pub worker_admin: Option<String>,
    /// `DT_SEAWEEDFS_MASTER`: optional loopback SeaweedFS master URL (e.g. `http://127.0.0.1:9333`)
    /// for read-only volume garbage monitoring inside product-native `storage_health`.
    pub seaweedfs_master: Option<String>,
    /// `DT_FLUSH_PROJECTS` (`on`/`true`/`1`), else off: after its own flush the maintenance pass flushes every
    /// `project-…` table bucket on the store's server. On for the dev store only, so no two
    /// services ever flush the same project.
    pub flush_projects: bool,
    /// `STAGES_FILE`, else `stages.toml` in the spike folder.
    pub stages_file: PathBuf,
    /// Where the built GUI is served from.
    pub web_dir: PathBuf,
    /// `DT_INDEX_CACHE_MB`, else 256: the store connection's index cache.
    pub index_cache_mb: usize,
    /// `DT_METADATA_CACHE_MB`, else 64: the store connection's metadata cache.
    pub metadata_cache_mb: usize,
    /// `DT_BUFFER_CACHE_MB`, else 256: the Hot Buffer held in memory.
    pub buffer_cache_mb: usize,
    /// What the instance's environment says about the store's own settings (`store.*`). Each one, when given,
    /// wins over the setting (environment variables act as an override); unset, the store's
    /// settings decide ([`Config::model_call_cap`] and the rest, each naming its source).
    pub overrides: EnvOverrides,
    /// `DT_SWEEP_MAX`, else 200: how many sessions the nightly sweep of the sessions that moved may
    /// enqueue a read for in one pass.
    pub sweep_max: usize,
    /// `DT_WEEKLY_MAX`, else 200: how many sessions the weekly sweep may enqueue a read for in one
    /// pass — one arc of the circuit over every distilled session.
    pub weekly_max: usize,
    /// `DT_MEMORY_BUILDER`, else `http://127.0.0.1:8122`: the Memory Builder Service, where express is worked out.
    /// The bootstrap resolves it as the Memory Builder Service resolves its own port.
    pub memory_builder: String,
    /// `DT_FLAG_MEM_RESILIENCE` (`on`/`true`/`1`/`yes`), else off: 4-stage vectorise-last Hot Buffer,
    /// unified Stage 2 vector sweeper, gap-safe read-length math, held-pieces visibility, and zero-migration guards.
    pub mem_resilience: bool,
    /// `DT_FLAG_S3_ASSETS` (`on`/`true`/`1`/`yes`), else off: store raw attachment bytes as standard
    /// content-addressed SeaweedFS S3 objects (`S3_ASSETS_BUCKET/assets/<sha256>`) and keep only
    /// lightweight metadata + bucket-relative `s3_key` in the Lance `assets` table.
    pub s3_assets: bool,
    /// `S3_ASSETS_BUCKET`: optional override for the standard S3 bucket holding raw asset objects
    /// (defaults to `<S3_BUCKET>-assets` when unset).
    pub assets_bucket: Option<String>,
}

/// The store's own settings as today's environment variables give them. `None`: the variable is not set (or does
/// not read), and the store's setting decides.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnvOverrides {
    /// `DT_MODEL_CALL_CAP`: model calls one job may make.
    pub model_call_cap: Option<u64>,
    /// `DT_SERVICE_CALL_CAP`: the search embedder's calls (now per clock hour).
    pub search_call_cap: Option<u32>,
    /// `DT_POKE_MAX`: sessions the nightly catch-up may send to a model.
    pub poke_max: Option<usize>,
    /// `DT_MAINTAIN_EVERY` (the flush's old clock, read as the pass's): `Some(None)` is `off`.
    pub pass_every: Option<Option<u64>>,
    /// `DT_NIGHTLY_HOUR`: `Some(None)` is `off`.
    pub nightly_hour: Option<Option<u32>>,
    /// `DT_PASS_DISTIL` (`on`/`off`): whether this store's pass runs the distil step. Unset: on when the store
    /// was set up from `~/.pioneer/config`, off otherwise — on this machine the hourly cycle's own timer drives
    /// production's distillation, and the test and dev stores have none (memory's change 15: which store runs
    /// the pass is the instance's).
    pub pass_distil: Option<bool>,
}

impl EnvOverrides {
    pub fn from_env() -> EnvOverrides {
        Self::from(&|k: &str| env(k))
    }

    /// From any environment (a test passes its own).
    pub fn from(get: &dyn Fn(&str) -> Option<String>) -> EnvOverrides {
        let num = |k: &str| get(k).and_then(|v| v.trim().parse::<u64>().ok());
        let switch = |k: &str| -> Option<bool> {
            match get(k)?.trim().to_ascii_lowercase().as_str() {
                "on" | "true" | "1" | "yes" => Some(true),
                "off" | "false" | "0" | "no" => Some(false),
                _ => None,
            }
        };
        EnvOverrides {
            model_call_cap: num("DT_MODEL_CALL_CAP"),
            search_call_cap: num("DT_SERVICE_CALL_CAP").map(|n| n.min(u32::MAX as u64) as u32),
            poke_max: num("DT_POKE_MAX").map(|n| n as usize),
            pass_every: get("DT_MAINTAIN_EVERY").map(|v| parse_every(Some(&v))),
            nightly_hour: get("DT_NIGHTLY_HOUR").map(|v| parse_nightly_hour(Some(&v))),
            pass_distil: switch("DT_PASS_DISTIL"),
        }
    }

    /// Every override off: what a test that must not have a timer or a pass wants.
    pub fn quiet() -> EnvOverrides {
        EnvOverrides { pass_every: Some(None), nightly_hour: Some(None), pass_distil: Some(false), ..Default::default() }
    }
}

/// An effective value and where it came from, for the log.
#[derive(Clone, Debug, PartialEq)]
pub struct Sourced<T> {
    pub value: T,
    pub source: String,
}

fn from_env<T>(value: T, var: &str) -> Sourced<T> {
    Sourced { value, source: format!("{var} (the environment, kept as the fallback)") }
}

fn from_setting<T>(value: T, key: &str) -> Sourced<T> {
    Sourced { value, source: format!("{key} (the store's settings)") }
}

/// A `store.*` setting that is a whole number or one word (`off`): `Ok(None)` is the word or null.
fn setting_int(s: &crate::settings::Settings, key: &str) -> Option<i64> {
    s.value(key).and_then(|v| v.as_i64())
}

impl Config {
    /// Model calls one job may make: `DT_MODEL_CALL_CAP`, else `store.model_call_cap`.
    pub fn model_call_cap(&self, s: &crate::settings::Settings) -> Sourced<Option<u64>> {
        match self.overrides.model_call_cap {
            Some(n) => from_env(Some(n), "DT_MODEL_CALL_CAP"),
            None => from_setting(setting_int(s, "store.model_call_cap").map(|n| n.max(0) as u64), "store.model_call_cap"),
        }
    }

    /// The search embedder's calls in one clock hour: `DT_SERVICE_CALL_CAP`, else `store.search_call_cap`
    /// (null: no cap).
    pub fn search_call_cap(&self, s: &crate::settings::Settings) -> Sourced<Option<u32>> {
        match self.overrides.search_call_cap {
            Some(n) => from_env(Some(n), "DT_SERVICE_CALL_CAP"),
            None => from_setting(
                setting_int(s, "store.search_call_cap").map(|n| n.clamp(0, u32::MAX as i64) as u32),
                "store.search_call_cap",
            ),
        }
    }

    /// Sessions the nightly catch-up may send to a model: `DT_POKE_MAX`, else `store.nightly_poke_max`.
    pub fn poke_max(&self, s: &crate::settings::Settings) -> Sourced<usize> {
        match self.overrides.poke_max {
            Some(n) => from_env(n, "DT_POKE_MAX"),
            None => from_setting(
                setting_int(s, "store.nightly_poke_max").map(|n| n.max(0) as usize).unwrap_or(DEFAULT_POKE_MAX),
                "store.nightly_poke_max",
            ),
        }
    }

    /// Seconds between passes (`None`: no timed pass): `DT_MAINTAIN_EVERY`, else `store.pass.every`.
    pub fn pass_every(&self, s: &crate::settings::Settings) -> Sourced<Option<u64>> {
        match self.overrides.pass_every {
            Some(v) => from_env(v, "DT_MAINTAIN_EVERY"),
            None => from_setting(
                match s.value("store.pass.every") {
                    Some(v) if v.as_str() == Some("off") => None,
                    Some(v) => v.as_u64().filter(|n| *n >= 1).or(Some(DEFAULT_MAINTAIN_EVERY_S)),
                    None => Some(DEFAULT_MAINTAIN_EVERY_S),
                },
                "store.pass.every",
            ),
        }
    }

    /// The local hour of the night (`None`: no night): `DT_NIGHTLY_HOUR`, else `store.pass.nightly_hour`.
    pub fn nightly_hour(&self, s: &crate::settings::Settings) -> Sourced<Option<u32>> {
        match self.overrides.nightly_hour {
            Some(v) => from_env(v, "DT_NIGHTLY_HOUR"),
            None => from_setting(
                match s.value("store.pass.nightly_hour") {
                    Some(v) if v.as_str() == Some("off") => None,
                    Some(v) => v.as_u64().filter(|h| *h < 24).map(|h| h as u32).or(Some(DEFAULT_NIGHTLY_HOUR)),
                    None => Some(DEFAULT_NIGHTLY_HOUR),
                },
                "store.pass.nightly_hour",
            ),
        }
    }

    /// Whether the pass runs the distil step: `DT_PASS_DISTIL`, else on only for a store set up from
    /// `~/.pioneer/config` (`bootstrapped`).
    pub fn pass_distil(&self, bootstrapped: bool) -> Sourced<bool> {
        match self.overrides.pass_distil {
            Some(b) => from_env(b, "DT_PASS_DISTIL"),
            None => Sourced {
                value: bootstrapped,
                source: if bootstrapped {
                    "on: the store was set up from ~/.pioneer/config".into()
                } else {
                    "off: no ~/.pioneer/config [datalake] (the hourly cycle's own timer drives distillation here)".into()
                },
            },
        }
    }
}

fn env(key: &str) -> Option<String> {
    match std::env::var(key) {
        Ok(v) if !v.trim().is_empty() => Some(v),
        _ => None,
    }
}

impl Config {
    /// Read the environment, resolving every path to an absolute one so a child process and a log
    /// line mean the same thing the service does.
    pub fn from_env() -> Config {
        let spike_dir = env("SPIKE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let spike_dir = absolute(&spike_dir, Path::new("."));
        Config {
            port: env("PORT").and_then(|p| p.parse().ok()).unwrap_or(DEFAULT_PORT),
            state_dir: absolute(
                &env("STATE_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("state")),
                &spike_dir,
            ),
            roles_file: absolute(
                &env("DT_LLM_ROLES")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("inputs/tools/llm-roles.toml")),
                &spike_dir,
            ),
            embedding_type: env("DT_EMBEDDING_TYPE").unwrap_or_else(|| DEFAULT_EMBEDDING_TYPE.to_string()),
            worker_admin: env("DT_WORKER_ADMIN").map(|v| v.trim().trim_end_matches('/').to_string()),
            seaweedfs_master: env("DT_SEAWEEDFS_MASTER")
                .map(|v| v.trim().trim_end_matches('/').to_string())
                .or_else(|| {
                    // Shipped single-machine customer installs run SeaweedFS master on loopback :9333
                    // whenever DT_WORKER_ADMIN is configured; probe fails gracefully to None if unreachable.
                    env("DT_WORKER_ADMIN").map(|_| "http://127.0.0.1:9333".to_string())
                }),
            flush_projects: matches!(
                env("DT_FLUSH_PROJECTS").map(|v| v.trim().to_ascii_lowercase()).as_deref(),
                Some("on" | "true" | "1" | "yes")
            ),
            stages_file: absolute(
                &env("STAGES_FILE").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("stages.toml")),
                &spike_dir,
            ),
            web_dir: spike_dir.join("gui/web"),
            index_cache_mb: env("DT_INDEX_CACHE_MB")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(store::CacheSizes::DEFAULT_INDEX_MB),
            metadata_cache_mb: env("DT_METADATA_CACHE_MB")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(store::CacheSizes::DEFAULT_METADATA_MB),
            buffer_cache_mb: env("DT_BUFFER_CACHE_MB")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(store::CacheSizes::DEFAULT_BUFFER_MB),
            overrides: EnvOverrides::from_env(),
            sweep_max: env("DT_SWEEP_MAX")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(DEFAULT_SWEEP_MAX),
            weekly_max: env("DT_WEEKLY_MAX")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(DEFAULT_WEEKLY_MAX),
            memory_builder: env("DT_MEMORY_BUILDER")
                .map(|v| v.trim().trim_end_matches('/').to_string())
                .unwrap_or_else(|| DEFAULT_MEMORY_BUILDER.to_string()),
            mem_resilience: matches!(
                env("DT_FLAG_MEM_RESILIENCE").map(|v| v.trim().to_ascii_lowercase()).as_deref(),
                Some("on" | "true" | "1" | "yes")
            ),
            s3_assets: matches!(
                env("DT_FLAG_S3_ASSETS").map(|v| v.trim().to_ascii_lowercase()).as_deref(),
                Some("on" | "true" | "1" | "yes")
            ),
            assets_bucket: env("S3_ASSETS_BUCKET").map(|v| v.trim().to_string()),
            spike_dir,
        }
    }

    /// Resolve the standard S3 assets bucket for a store (`S3_ASSETS_BUCKET`, else `<S3_BUCKET>-assets`).
    pub fn resolved_assets_bucket(&self, store: &store::Store) -> String {
        self.assets_bucket
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| store.store_config().assets_bucket_name())
    }

    /// The store connection's cache sizes, as configured.
    pub fn cache_sizes(&self) -> store::CacheSizes {
        store::CacheSizes { index_mb: self.index_cache_mb, metadata_mb: self.metadata_cache_mb }
    }

    /// The state folder's sub-folders, made on start with owner-only permissions (`0700` on Unix).
    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        create_private_dir(&self.state_dir)?;
        for sub in ["spool", "jobs", "chain", "assets", "assets/pending", "verified"] {
            create_private_dir(&self.state_dir.join(sub))?;
        }
        Ok(())
    }

    /// Streaming upload ceiling for `POST /intake/asset` (`DT_MAX_ASSET_BYTES`, default 256 MiB).
    pub fn max_asset_bytes(&self) -> usize {
        env("DT_MAX_ASSET_BYTES")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| *n >= 1)
            .unwrap_or(DEFAULT_MAX_ASSET_BYTES)
    }

    /// Path to the owner-only per-launch settings write token (`PIONEER_DATALAKE_SECRET_FILE`,
    /// else `<state_dir>/settings-key`).
    pub fn settings_key_file(&self) -> PathBuf {
        env("PIONEER_DATALAKE_SECRET_FILE")
            .map(PathBuf::from)
            .unwrap_or_else(|| self.state_dir.join("settings-key"))
    }

    /// Generate a fresh 32-byte random hex token from `/dev/urandom` and write it atomically with
    /// mode `0600` to `settings_key_file()`. Fails closed if `/dev/urandom` cannot be read.
    pub fn init_settings_key(&self) -> Result<String, String> {
        use std::io::Read;
        let mut raw = [0u8; 32];
        let mut urandom = std::fs::File::open("/dev/urandom")
            .map_err(|e| format!("settings-key: cannot open /dev/urandom: {e}"))?;
        urandom
            .read_exact(&mut raw)
            .map_err(|e| format!("settings-key: cannot read /dev/urandom: {e}"))?;
        let token = hex::encode(raw);
        let path = self.settings_key_file();
        if let Some(parent) = path.parent() {
            create_private_dir(parent)
                .map_err(|e| format!("settings-key: create dir {}: {e}", parent.display()))?;
        }
        write_private_file(&path, format!("{token}\n").as_bytes())
            .map_err(|e| format!("settings-key: write {}: {e}", path.display()))?;
        Ok(token)
    }

    /// `state/jobs/<id>.log`, sanitized to a single path segment inside `state/jobs/`.
    pub fn job_log(&self, job_id: &str) -> PathBuf {
        self.state_dir.join("jobs").join(format!("{}.log", safe_job_segment(job_id)))
    }

    /// `state/jobs/<id>.json`: the two fields the `jobs` table has no column for.
    pub fn job_side(&self, job_id: &str) -> PathBuf {
        self.state_dir.join("jobs").join(format!("{}.json", safe_job_segment(job_id)))
    }

    /// `state/spool/<session>.json`.
    pub fn spool(&self, session: &str) -> PathBuf {
        self.state_dir.join("spool").join(format!("{}.json", safe_name(session)))
    }

    /// `state/chain/<session>.json`: the running-hash chain of a session the service has folded.
    pub fn chain(&self, session: &str) -> PathBuf {
        self.state_dir.join("chain").join(format!("{}.json", safe_name(session)))
    }

    /// `state/verified/<session>.json`: the count and hash an intake job last verified for a session
    /// so subsequent verification only checks newly added rows.
    pub fn verified(&self, session: &str) -> PathBuf {
        self.state_dir.join("verified").join(format!("{}.json", safe_name(session)))
    }

    /// `state/assets/<a name no two calls share>.part`: where a posted asset's bytes land while
    /// they stream in, so the door never holds a 30 MB body in memory. Removed when the row is
    /// written, or at once when the store already holds those bytes.
    pub fn asset_spill(&self) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        self.state_dir.join("assets").join(format!("{}-{nanos}-{n}.part", std::process::id()))
    }

    /// `state/assets/pending/`: posted assets waiting for the hourly save, each as `<sha256>.bin` (its
    /// bytes) and `<sha256>.json` (its kind and mime). The save writes them all in one write and removes them.
    pub fn asset_pending(&self) -> PathBuf {
        self.state_dir.join("assets").join("pending")
    }

    /// `state/requests.jsonl`: every accepted or refused post.
    pub fn requests(&self) -> PathBuf {
        self.state_dir.join("requests.jsonl")
    }

    /// `state/views.json`: the inspector's saved views.
    pub fn views(&self) -> PathBuf {
        self.state_dir.join("views.json")
    }

    /// `state/settings.json`: the store's settings a person set, the revision counter, and each key's
    /// last change.
    pub fn settings_file(&self) -> PathBuf {
        self.state_dir.join("settings.json")
    }

    /// `state/hot-buffer-redim-backup.json`: crash-recovery snapshot written before recreating
    /// `hot_buffer` during an embedding dimension change.
    pub fn redim_backup_file(&self) -> PathBuf {
        self.state_dir.join("hot-buffer-redim-backup.json")
    }

    /// Maximum time to retry opening and declaring the store on startup (`DT_STORE_OPEN_TIMEOUT_S`, default 30 s).
    pub fn store_open_timeout(&self) -> std::time::Duration {
        let secs = env("DT_STORE_OPEN_TIMEOUT_S")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(30);
        std::time::Duration::from_secs(secs)
    }

    /// `service/settings-list.toml` in the spike folder: the store's settings list, shipped with the service.
    pub fn settings_list(&self) -> PathBuf {
        self.spike_dir.join("service").join("settings-list.toml")
    }

    /// The roles file, a relative path read from the spike folder.
    pub fn roles_path(&self) -> PathBuf {
        absolute(&self.roles_file, &self.spike_dir)
    }

    /// `state/queue.json`: which stages are paused.
    pub fn queue_flags(&self) -> PathBuf {
        self.state_dir.join("queue.json")
    }

    /// `state/nightly.json`: the local date the nightly prune last fired, so a restart during the
    /// same day does not fire it again.
    pub fn nightly_state(&self) -> PathBuf {
        self.state_dir.join("nightly.json")
    }

    /// `state/sweep.json`: what the **weekly** sweep remembers between nights — the local date it
    /// last ran, and the session it stopped at so the next one resumes after it.
    ///
    /// Its own file rather than a second field in `nightly.json`, which holds one bare date and is
    /// read by the timer as one: two things that fire at the same moment but mean different things
    /// (a destructive prune; a rotation over the reader's backlog) are kept apart, as the spool, the
    /// chain and the verified marks are.
    ///
    /// The nightly sweep of the sessions that moved keeps nothing here on purpose: "since the last
    /// sweep" is read off the `jobs` table, not off a clock (see `Queue::sessions_needing_read`).
    pub fn sweep_state(&self) -> PathBuf {
        self.state_dir.join("sweep.json")
    }

    /// Where the queue remembers, per session, the message count at which a narration found nothing to
    /// do: `state/narrate_idle.json`.
    pub fn narrate_idle_state(&self) -> PathBuf {
        self.state_dir.join("narrate_idle.json")
    }
}

/// `DT_NIGHTLY_HOUR`: an hour 0-23, or `off`.
///
/// The spelling is chosen so the setting says what it means to someone reading the environment
/// file. `0` is midnight, because that is what 0 o'clock is; the way to stop the timer is the word
/// `off`, which cannot be mistaken for an hour. Unset is the default hour. Anything else — a typo,
/// an hour past 23 — falls back to the default, and the service prints the hour it settled on at
/// start, so a typo shows up in the log rather than silently turning upkeep off.
pub fn parse_nightly_hour(value: Option<&str>) -> Option<u32> {
    match value {
        None => Some(DEFAULT_NIGHTLY_HOUR),
        Some(v) if v.trim().eq_ignore_ascii_case("off") => None,
        Some(v) => match v.trim().parse::<u32>() {
            Ok(h) if h < 24 => Some(h),
            _ => Some(DEFAULT_NIGHTLY_HOUR),
        },
    }
}

/// `DT_MAINTAIN_EVERY`: whole seconds (at least 1), or `off`. Unset, or anything that is not a number
/// of seconds, is the default; the service prints what it settled on at start.
pub fn parse_every(value: Option<&str>) -> Option<u64> {
    match value {
        None => Some(DEFAULT_MAINTAIN_EVERY_S),
        Some(v) if v.trim().eq_ignore_ascii_case("off") => None,
        Some(v) => match v.trim().parse::<u64>() {
            Ok(n) if n >= 1 => Some(n),
            _ => Some(DEFAULT_MAINTAIN_EVERY_S),
        },
    }
}

/// A job id flattened to a single safe filename segment (never contains path separators or `..`).
fn safe_job_segment(job_id: &str) -> String {
    let clean: String = job_id
        .chars()
        .map(|c| match c {
            ':' | '/' | '\\' | '\0' => '_',
            c if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') => c,
            _ => '_',
        })
        .collect();
    if clean.is_empty() {
        "_".to_string()
    } else {
        clean
    }
}

/// A session id as one path segment.
fn safe_name(session: &str) -> String {
    session.chars().map(|c| if c == '/' || c == std::path::MAIN_SEPARATOR { '_' } else { c }).collect()
}

/// Create `dir` (and any missing parents) with owner-only permissions (`0700` on Unix).
pub fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(dir)?;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(dir)
    }
}

/// Atomically write `bytes` to `path` with owner-only permissions (`0600` on Unix).
pub fn write_private_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("state");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{fname}.{}.{seq}.tmp", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

fn absolute(p: &Path, base: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_maintenance_clock_is_read_from_the_setting_and_off_turns_it_off() {
        assert_eq!(parse_every(None), Some(DEFAULT_MAINTAIN_EVERY_S));
        assert_eq!(parse_every(Some("60")), Some(60));
        assert_eq!(parse_every(Some(" off ")), None);
        assert_eq!(parse_every(Some("0")), Some(DEFAULT_MAINTAIN_EVERY_S));
        assert_eq!(parse_every(Some("soon")), Some(DEFAULT_MAINTAIN_EVERY_S));
    }

    #[test]
    fn the_nightly_hour_is_read_from_the_setting_and_off_turns_the_timer_off() {
        // the setting is read
        assert_eq!(parse_nightly_hour(Some("3")), Some(3));
        assert_eq!(parse_nightly_hour(Some("23")), Some(23));
        assert_eq!(parse_nightly_hour(Some(" 5 ")), Some(5));

        // 0 is midnight, which is what 0 o'clock is — it does NOT mean off
        assert_eq!(parse_nightly_hour(Some("0")), Some(0));

        // off is the off switch, however it is spelled in the file
        assert_eq!(parse_nightly_hour(Some("off")), None);
        assert_eq!(parse_nightly_hour(Some("OFF")), None);
        assert_eq!(parse_nightly_hour(Some(" off ")), None);

        // unset is the default, and so is anything that is not an hour: the service prints the
        // hour it settled on, so a typo is visible rather than silently stopping upkeep
        assert_eq!(parse_nightly_hour(None), Some(DEFAULT_NIGHTLY_HOUR));
        assert_eq!(parse_nightly_hour(Some("24")), Some(DEFAULT_NIGHTLY_HOUR));
        assert_eq!(parse_nightly_hour(Some("banana")), Some(DEFAULT_NIGHTLY_HOUR));
    }
}
