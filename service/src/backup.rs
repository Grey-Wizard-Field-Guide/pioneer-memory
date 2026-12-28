//! Customer Memory backup destination validation, non-blocking status cache, single-flight
//! execution, and scrubbed subprocess invocation of `inputs/tools/memory_backup.py`.
//!
//! Security invariants:
//! - `validate_destination` agrees 100% with Python `inputs/tools/memory_backup.py` on the shared
//!   `inputs/tools/fixtures/backup_path_cases.json` test vector.
//! - `GET /backup/status` is strictly non-blocking (`< 1 ms` in-memory `RwLock` read backed by
//!   `STATE_DIR/backup-status.json`), never doing synchronous USB/NFS I/O in the HTTP handler.
//! - Startup reconciles any stale `running: true` persisted across a crash/restart to `interrupted`.
//! - `last.error` maps strictly to a fixed enum of plain-English messages (zero raw exception traces
//!   or host secret paths).
//! - Cross-caller `flock` lock file (`STATE_DIR/backup.lock`) coordinates HTTP, nightly timer, and CLI.
//! - Child subprocess runs with `env_clear()` + explicit allowlist (zero `settings-key` or `MODEL_KEY_*`)
//!   and `umask 0077`.

use std::fs::OpenOptions;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use chrono::TimeZone;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

use crate::config::Config;
use crate::settings::Settings;
use crate::App;

/// Minimum pause between completed manual backup triggers (seconds).
pub const DEFAULT_BACKUP_COOLDOWN_SECS: u64 = 30;
const STATUS_FILENAME: &str = "backup-status.json";
const LOCK_FILENAME: &str = "backup.lock";
const SAVE_LOCK_FILENAME: &str = "save.lock";
const MARKER_FILENAME: &str = ".pioneer-backup.json";
const STORE_ID_FILENAME: &str = "store-id";

/// Hard-blocked OS root prefixes (second net alongside ownership & claimed-root checks).
/// `/run` is handled separately with the `/run/media/<user>/...` desktop mount exception, and
/// `/var` allows `/var/home/<user>/...` on immutable Linux desktops.
const BLOCKED_OS_ROOTS: &[&str] = &[
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/var",
    "/opt",
    "/tmp",
    "/srv",
    "/root",
    "/System",
    "/Library",
];

/// Fixed error codes surfaced by backup validation and runtime status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackupErrorCode {
    AlreadyRunning,
    NoDestination,
    InvalidDestination,
    SymlinkNotAllowed,
    UnsafePermissions,
    DestinationUnreachable,
    DestinationNotEmpty,
    DestinationOtherStore,
    InsufficientSpace,
    SameFilesystemSpace,
    SecretDetected,
    StoreUnreachable,
    VerificationFailed,
    Interrupted,
    BackupFailed,
}

impl BackupErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AlreadyRunning => "already_running",
            Self::NoDestination => "no_destination",
            Self::InvalidDestination => "invalid_destination",
            Self::SymlinkNotAllowed => "symlink_not_allowed",
            Self::UnsafePermissions => "unsafe_permissions",
            Self::DestinationUnreachable => "destination_unreachable",
            Self::DestinationNotEmpty => "destination_not_empty",
            Self::DestinationOtherStore => "destination_other_store",
            Self::InsufficientSpace => "insufficient_space",
            Self::SameFilesystemSpace => "same_filesystem_space",
            Self::SecretDetected => "secret_detected",
            Self::StoreUnreachable => "store_unreachable",
            Self::VerificationFailed => "verification_failed",
            Self::Interrupted => "interrupted",
            Self::BackupFailed => "backup_failed",
        }
    }

    pub fn from_code(code: &str) -> Self {
        match code {
            "already_running" => Self::AlreadyRunning,
            "no_destination" => Self::NoDestination,
            "invalid_destination" => Self::InvalidDestination,
            "symlink_not_allowed" => Self::SymlinkNotAllowed,
            "unsafe_permissions" => Self::UnsafePermissions,
            "destination_unreachable" => Self::DestinationUnreachable,
            "destination_not_empty" => Self::DestinationNotEmpty,
            "destination_other_store" => Self::DestinationOtherStore,
            "insufficient_space" => Self::InsufficientSpace,
            "same_filesystem_space" => Self::SameFilesystemSpace,
            "secret_detected" => Self::SecretDetected,
            "store_unreachable" => Self::StoreUnreachable,
            "verification_failed" => Self::VerificationFailed,
            "interrupted" => Self::Interrupted,
            _ => Self::BackupFailed,
        }
    }

    /// Fixed plain-English message safe for UI display (never leaks traces or local secret paths).
    pub fn message(self) -> &'static str {
        match self {
            Self::AlreadyRunning => "A backup is already running.",
            Self::NoDestination => "Choose a backup folder before starting a backup.",
            Self::InvalidDestination => "That folder cannot be used for Memory backups. Choose a regular folder inside your home directory or on an external drive.",
            Self::SymlinkNotAllowed => "Backup destinations cannot use symbolic links. Choose the real folder path instead.",
            Self::UnsafePermissions => "That backup path passes through a shared folder that other users can modify. Choose a private folder instead.",
            Self::DestinationUnreachable => "The backup folder or drive is not reachable right now. Check that the drive is connected.",
            Self::DestinationNotEmpty => "That folder already has other files in it. Choose an empty folder, a new subfolder, or an existing Pioneer backup folder.",
            Self::DestinationOtherStore => "That folder already holds backups from a different Pioneer Memory store. Choose a separate folder for this store.",
            Self::InsufficientSpace => "Not enough free space on the backup drive to complete this backup safely.",
            Self::SameFilesystemSpace => "Not enough free space would remain on the drive shared with your live Memory after this backup. Choose an external drive or free up space.",
            Self::SecretDetected => "Backup stopped because a credential-like file or token was detected in staged metadata.",
            Self::StoreUnreachable => "Could not read your Memory store to start the backup.",
            Self::VerificationFailed => "The backup finished writing but failed integrity verification, so it was discarded.",
            Self::Interrupted => "The previous backup was interrupted when the service restarted.",
            Self::BackupFailed => "The backup could not be completed.",
        }
    }
}

/// Destination path validation failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackupPathError {
    pub code: BackupErrorCode,
    pub message: String,
}

impl BackupPathError {
    fn new(code: BackupErrorCode) -> Self {
        Self { code, message: code.message().to_string() }
    }
}

/// Runtime context for rule-based destination path validation.
#[derive(Clone, Debug)]
pub struct PathContext {
    pub home: Option<PathBuf>,
    pub user: Option<String>,
    pub state_dir: Option<PathBuf>,
    pub spike_dir: Option<PathBuf>,
    pub live_data_dir: Option<PathBuf>,
    pub backup_tmpdir: Option<PathBuf>,
    pub euid: u32,
    pub egid: u32,
}

/// Resolve the live SeaweedFS data directory for self-nesting protection:
/// 1. `PIONEER_SEAWEEDFS_DATA_DIR` env var (written by the installer drop-in).
/// 2. Fallback: top-level `data` key in `PIONEER_CONFIG` / `~/.pioneer/config` (`<data>/seaweedfs`).
pub fn resolve_live_data_dir() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("PIONEER_SEAWEEDFS_DATA_DIR") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let env_fn = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
    let cfg_path = crate::bootstrap::config_path(&env_fn)?;
    let text = std::fs::read_to_string(&cfg_path).ok()?;
    let doc: toml::Table = text.parse().ok()?;
    let home = env_fn("HOME");
    let data = match doc.get("data") {
        Some(toml::Value::String(s)) if !s.trim().is_empty() => s.clone(),
        _ => "~/.pioneer/data".to_string(),
    };
    let expanded = crate::bootstrap::expand_home(&data, home.as_deref());
    Some(PathBuf::from(expanded).join("seaweedfs"))
}

impl PathContext {
    pub fn from_env(
        state_dir: Option<PathBuf>,
        spike_dir: Option<PathBuf>,
        live_data_dir: Option<PathBuf>,
    ) -> Self {
        let home = std::env::var("HOME").ok().filter(|s| !s.is_empty()).map(PathBuf::from);
        let user = std::env::var("USER")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("LOGNAME").ok().filter(|s| !s.is_empty()));
        let backup_tmpdir = std::env::var("MEMORY_BACKUP_TMPDIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let live_data = live_data_dir.or_else(resolve_live_data_dir);
        #[cfg(unix)]
        let (euid, egid) = unsafe { (libc::geteuid(), libc::getegid()) };
        #[cfg(not(unix))]
        let (euid, egid) = (0, 0);
        Self { home, user, state_dir, spike_dir, live_data_dir: live_data, backup_tmpdir, euid, egid }
    }
}

fn norm_lexical(raw: &str) -> String {
    if raw == "/" {
        return "/".to_string();
    }
    let parts: Vec<&str> = raw.split('/').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", parts.join("/"))
    }
}

fn is_equal_or_child(path_str: &str, root_str: &str) -> bool {
    let p = norm_lexical(path_str);
    let r = norm_lexical(root_str);
    if r == "/" {
        return true;
    }
    p == r || p.starts_with(&format!("{r}/"))
}

fn canonical_if_exists(p: &Path) -> String {
    if p.exists() {
        if let Ok(c) = std::fs::canonicalize(p) {
            return norm_lexical(&c.to_string_lossy());
        }
    }
    norm_lexical(&p.to_string_lossy())
}

#[cfg(unix)]
fn check_dir_permissions(
    meta: &std::fs::Metadata,
    is_target: bool,
    parent_dev: Option<u64>,
    ctx: &PathContext,
) -> Result<(), BackupPathError> {
    use std::os::unix::fs::MetadataExt;
    if !meta.is_dir() {
        return Ok(());
    }
    let dev = meta.dev();
    let uid = meta.uid();
    let gid = meta.gid();
    if is_target && parent_dev.is_some_and(|pd| pd != dev) && uid == ctx.euid {
        return Ok(());
    }
    let mode = meta.mode() & 0o7777;
    let is_sticky = (mode & 0o1000) != 0;
    if (mode & 0o002) != 0 && !is_sticky {
        return Err(BackupPathError::new(BackupErrorCode::UnsafePermissions));
    }
    if (mode & 0o020) != 0 && !is_sticky && uid != 0 && uid != ctx.euid && gid != ctx.egid {
        return Err(BackupPathError::new(BackupErrorCode::UnsafePermissions));
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_dir_permissions(
    _meta: &std::fs::Metadata,
    _is_target: bool,
    _parent_dev: Option<u64>,
    _ctx: &PathContext,
) -> Result<(), BackupPathError> {
    Ok(())
}

fn has_disallowed_path_char(raw: &str) -> bool {
    raw.chars().any(|ch| {
        let cp = ch as u32;
        cp < 32
            || cp == 0x7F
            || matches!(cp, 0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069)
    })
}

/// Rule-based backup destination validator.
///
/// Must agree 100% with Python `inputs/tools/memory_backup.py::validate_destination_path` on
/// `inputs/tools/fixtures/backup_path_cases.json`.
pub fn validate_destination(raw: &str, ctx: &PathContext) -> Result<PathBuf, BackupPathError> {
    if raw.is_empty() || has_disallowed_path_char(raw) {
        return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
    }
    if !raw.starts_with('/') {
        return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
    }
    let raw_segments: Vec<&str> = raw.split('/').filter(|s| !s.is_empty()).collect();
    if raw_segments.is_empty() {
        return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
    }
    for seg in &raw_segments {
        if *seg == "." || *seg == ".." {
            return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
        }
    }

    // Walk from root down to deepest existing ancestor checking lstat symlinks & ancestor permissions.
    let mut cur = String::from("/");
    let mut deepest_existing = String::from("/");
    let mut remaining_start = raw_segments.len();
    #[cfg(unix)]
    let mut parent_dev: Option<u64> = {
        use std::os::unix::fs::MetadataExt;
        std::fs::symlink_metadata("/").ok().map(|m| m.dev())
    };
    #[cfg(not(unix))]
    let mut parent_dev: Option<u64> = None;

    for (idx, seg) in raw_segments.iter().enumerate() {
        let nxt = if cur == "/" { format!("/{seg}") } else { format!("{cur}/{seg}") };
        match std::fs::symlink_metadata(&nxt) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(BackupPathError::new(BackupErrorCode::SymlinkNotAllowed));
                }
                let is_target = idx == raw_segments.len() - 1;
                if !meta.is_dir() {
                    return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
                }
                check_dir_permissions(&meta, is_target, parent_dev, ctx)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    parent_dev = Some(meta.dev());
                }
                deepest_existing = nxt.clone();
                cur = nxt;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                remaining_start = idx;
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                return Err(BackupPathError::new(BackupErrorCode::DestinationUnreachable));
            }
            Err(e) => {
                // ENOTDIR or similar
                if e.raw_os_error() == Some(libc::ENOTDIR) {
                    remaining_start = idx;
                    break;
                }
                return Err(BackupPathError::new(BackupErrorCode::DestinationUnreachable));
            }
        }
    }

    let canon_ancestor = std::fs::canonicalize(&deepest_existing)
        .unwrap_or_else(|_| PathBuf::from(&deepest_existing));
    let mut normalized_pb = canon_ancestor;
    for seg in &raw_segments[remaining_start..] {
        normalized_pb.push(seg);
    }
    let normalized = norm_lexical(&normalized_pb.to_string_lossy());
    if normalized == "/" {
        return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
    }

    // Reject $HOME itself and ANY hidden directory directly under $HOME (~/.*).
    if let Some(home) = &ctx.home {
        let home_norm = canonical_if_exists(home);
        if normalized == home_norm {
            return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
        }
        if home_norm != "/" {
            if let Some(rel) = normalized.strip_prefix(&format!("{home_norm}/")) {
                let first_seg = rel.split('/').next().unwrap_or("");
                if first_seg.starts_with('.') {
                    return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
                }
            }
        }
    }

    // Reject blocked OS roots, allowing /var/home/<current_user>/... on immutable Linux desktops.
    for os_root in BLOCKED_OS_ROOTS {
        if is_equal_or_child(&normalized, os_root) {
            if *os_root == "/var" {
                if let Some(user) = &ctx.user {
                    if !user.is_empty() {
                        let prefix = format!("/var/home/{user}/");
                        if let Some(rest) = normalized.strip_prefix(&prefix) {
                            if !rest.is_empty() && !rest.starts_with('.') {
                                continue;
                            }
                        }
                    }
                }
            }
            return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
        }
    }

    // Reject /run EXCEPT /run/media/<current_user>/<drive>[/...] (desktop removable drive mounts).
    if is_equal_or_child(&normalized, "/run") {
        let mut allowed_run = false;
        if let Some(user) = &ctx.user {
            if !user.is_empty() {
                let prefix = format!("/run/media/{user}/");
                if let Some(rest) = normalized.strip_prefix(&prefix) {
                    if !rest.is_empty() && !rest.starts_with('.') {
                        allowed_run = true;
                    }
                }
            }
        }
        if !allowed_run {
            return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
        }
    }

    // Reject self-nesting or ancestor overlap with protected live/state/app/tmp directories.
    for prot in [
        ctx.state_dir.as_deref(),
        ctx.spike_dir.as_deref(),
        ctx.live_data_dir.as_deref(),
        ctx.backup_tmpdir.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        let prot_norm = canonical_if_exists(prot);
        if is_equal_or_child(&normalized, &prot_norm) || is_equal_or_child(&prot_norm, &normalized) {
            return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
        }
    }

    // Reject any residual parent/curdir components defensively.
    let final_path = PathBuf::from(&normalized);
    if final_path
        .components()
        .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
    }
    Ok(final_path)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackupProgress {
    pub stage: String,
    pub percent: u8,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LastBackup {
    pub started: String,
    pub finished: String,
    pub seconds: u64,
    pub ok: bool,
    pub verified: bool,
    pub snapshot_id: Option<String>,
    pub size_bytes: Option<u64>,
    pub tables: Option<usize>,
    pub error_code: Option<String>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SnapshotSummary {
    pub id: String,
    pub size_bytes: u64,
    pub verified: bool,
    pub pinned: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PersistedStatus {
    running: bool,
    started: Option<String>,
    last: Option<LastBackup>,
    permissions_enforced: Option<bool>,
}

#[derive(Clone, Debug, Default)]
struct CachedProbe {
    destination: Option<String>,
    reachable: bool,
    free_gib: Option<f64>,
    same_filesystem: Option<bool>,
    permissions_enforced: Option<bool>,
    snapshots: Vec<SnapshotSummary>,
}

#[derive(Clone, Debug, Default)]
struct LiveState {
    running: bool,
    started: Option<String>,
    progress: Option<BackupProgress>,
    last: Option<LastBackup>,
    permissions_enforced: Option<bool>,
    probe: CachedProbe,
}

/// Why a backup trigger was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackupStartBlocked {
    AlreadyRunning { started: Option<String> },
    Cooldown { retry_after_seconds: u64 },
}

/// Read or initialize the persistent per-store ID at `STATE_DIR/store-id` (`0600`).
///
/// Carried through `state.tar.zst` across load-beside-then-switch restores so a customer's
/// existing backup folder continues matching even when the underlying bucket name changes.
pub fn ensure_store_id(state_dir: &Path) -> String {
    let p = state_dir.join(STORE_ID_FILENAME);
    if let Ok(meta) = std::fs::symlink_metadata(&p) {
        if !meta.file_type().is_symlink() && meta.is_file() {
            if let Ok(txt) = std::fs::read_to_string(&p) {
                let trimmed = txt.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_string();
                }
            }
        }
    }
    let mut bytes = [0u8; 16];
    let ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut bytes))
        .is_ok();
    let id = if ok {
        hex::encode(bytes)
    } else {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(state_dir.to_string_lossy().as_bytes());
        h.update(chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0).to_le_bytes());
        hex::encode(&h.finalize()[..16])
    };
    let _ = crate::config::write_private_file(&p, format!("{id}\n").as_bytes());
    id
}

/// Compact, path-free backup health summary surfaced on `GET /health`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BackupHealthSummary {
    pub configured: bool,
    pub schedule: String,
    /// `None` while the async destination probe has not yet completed for the current destination.
    pub destination_reachable: Option<bool>,
    pub last_ok: Option<bool>,
    pub last_finished: Option<String>,
    /// Newest successful backup timestamp or snapshot date for overdue evaluation (not serialized).
    #[serde(skip_serializing)]
    pub newest_backup_ts: Option<String>,
}

/// Shared non-blocking backup status cache & single-flight runner owned by [`App`].
pub struct BackupState {
    state_dir: PathBuf,
    store_id: String,
    cooldown_secs: u64,
    live: RwLock<LiveState>,
    gate: Mutex<Option<Instant>>,
}

impl BackupState {
    /// Open and reconcile persisted `STATE_DIR/backup-status.json` (stale `running: true` -> `interrupted`).
    pub fn open(state_dir: PathBuf, cooldown_secs: u64) -> Self {
        let store_id = ensure_store_id(&state_dir);
        let status_path = state_dir.join(STATUS_FILENAME);
        let mut persisted: PersistedStatus = std::fs::read_to_string(&status_path)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();

        if persisted.running {
            let started = persisted.started.take().unwrap_or_else(|| chrono::Utc::now().to_rfc3339());
            persisted.running = false;
            persisted.last = Some(LastBackup {
                started,
                finished: chrono::Utc::now().to_rfc3339(),
                seconds: 0,
                ok: false,
                verified: false,
                snapshot_id: None,
                size_bytes: None,
                tables: None,
                error_code: Some(BackupErrorCode::Interrupted.as_str().to_string()),
                error: Some(BackupErrorCode::Interrupted.message().to_string()),
            });
            let _ = save_persisted(&status_path, &persisted);
        }

        let live = LiveState {
            running: false,
            started: None,
            progress: None,
            last: persisted.last,
            permissions_enforced: persisted.permissions_enforced,
            probe: CachedProbe::default(),
        };
        Self {
            state_dir,
            store_id,
            cooldown_secs,
            live: RwLock::new(live),
            gate: Mutex::new(None),
        }
    }

    fn pick_newer_backup_ts(a: Option<String>, b: Option<String>) -> Option<String> {
    fn as_utc(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
        let t = s.trim();
        if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(t) {
            return Some(dt.with_timezone(&chrono::Utc));
        }
        t.get(..10)
            .and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok())
            .and_then(|d| d.and_hms_opt(23, 59, 59))
            .map(|ndt| ndt.and_utc())
    }
    match (a, b) {
        (Some(x), Some(y)) => match (as_utc(&x), as_utc(&y)) {
            (Some(tx), Some(ty)) if ty > tx => Some(y),
            (None, Some(_)) => Some(y),
            _ => Some(x),
        },
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// Stable per-store identity persisted in `STATE_DIR/store-id`.
    pub fn store_id(&self) -> &str {
        &self.store_id
    }

    pub fn from_env(state_dir: PathBuf) -> Self {
        let secs = std::env::var("DT_BACKUP_COOLDOWN_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|n| n.min(300))
            .unwrap_or(DEFAULT_BACKUP_COOLDOWN_SECS);
        Self::open(state_dir, secs)
    }

    /// Instant non-blocking `< 1 ms` path-free backup health summary for `GET /health`.
    pub fn health_summary(&self, settings: &Settings) -> BackupHealthSummary {
        let destination = settings
            .value("backup.destination")
            .and_then(|v| v.as_str().map(String::from))
            .filter(|s| !s.trim().is_empty());
        let configured = destination.is_some();
        let schedule = settings
            .value("backup.schedule")
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_else(|| "off".to_string());

        let g = self.live.read().unwrap_or_else(|e| e.into_inner());
        let probe_matches = configured && g.probe.destination == destination;
        let destination_reachable = if probe_matches { Some(g.probe.reachable) } else { None };
        let last_ok = g.last.as_ref().map(|l| l.ok);
        let last_finished = g.last.as_ref().map(|l| l.finished.clone());
        let today = chrono::Utc::now().date_naive();
        let newest_snapshot_id = if probe_matches {
            g.probe
                .snapshots
                .iter()
                .filter(|s| {
                    s.id.get(..10)
                        .and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok())
                        .is_some_and(|d| d <= today)
                })
                .map(|s| s.id.as_str())
                .max()
                .map(String::from)
        } else {
            None
        };
        let last_ok_ts = g.last.as_ref().filter(|l| l.ok).map(|l| l.finished.clone());
        let newest_backup_ts = Self::pick_newer_backup_ts(last_ok_ts, newest_snapshot_id);

        BackupHealthSummary {
            configured,
            schedule,
            destination_reachable,
            last_ok,
            last_finished,
            newest_backup_ts,
        }
    }

    /// Instant non-blocking `< 1 ms` status snapshot for `GET /backup/status`.
    pub fn status_json(&self, settings: &Settings, cfg: &Config) -> Value {
        let destination = settings
            .value("backup.destination")
            .and_then(|v| v.as_str().map(String::from));
        let schedule = settings
            .value("backup.schedule")
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_else(|| "off".to_string());
        let daily = settings
            .value("backup.retention_daily")
            .and_then(|v| v.as_i64())
            .unwrap_or(7);
        let weekly = settings
            .value("backup.retention_weekly")
            .and_then(|v| v.as_i64())
            .unwrap_or(4);
        let next_scheduled = if schedule == "daily" && destination.is_some() {
            let hour = cfg.nightly_hour(settings).value.unwrap_or(crate::config::DEFAULT_NIGHTLY_HOUR);
            Some(next_local_hour_iso(hour))
        } else {
            None
        };

        let g = self.live.read().unwrap_or_else(|e| e.into_inner());
        let probe_matches = destination.is_some() && g.probe.destination == destination;
        let destination_reachable = if probe_matches { g.probe.reachable } else { false };
        let destination_free_gib = if probe_matches { g.probe.free_gib } else { None };
        let destination_same_filesystem = if probe_matches { g.probe.same_filesystem } else { None };
        let permissions_enforced = g
            .permissions_enforced
            .or(if probe_matches { g.probe.permissions_enforced } else { None });
        let snapshots = if probe_matches { &g.probe.snapshots } else { &[][..] };

        json!({
            "store_id": self.store_id,
            "running": g.running,
            "started": g.started,
            "progress": g.progress,
            "destination": destination,
            "destination_reachable": destination_reachable,
            "destination_free_gib": destination_free_gib,
            "destination_same_filesystem": destination_same_filesystem,
            "permissions_enforced": permissions_enforced,
            "schedule": schedule,
            "next_scheduled": next_scheduled,
            "retention": { "daily": daily, "weekly": weekly },
            "last": g.last,
            "snapshots": snapshots,
        })
    }

    /// Whether a backup is currently active (either in-process or via an external `backup.lock` holder).
    /// Checked by `save_all` and `flush` so local `assets/pending` and `spool` are never cleared mid-backup.
    pub fn is_active(&self) -> bool {
        let running = self.live.read().unwrap_or_else(|e| e.into_inner()).running;
        running || is_external_flock_held(&self.state_dir.join(LOCK_FILENAME))
    }

    /// Acquire a shared non-blocking lock on `STATE_DIR/save.lock` for the duration of a save
    /// (`flush` or `save_all`), returning `None` if a backup is active or waiting to pack state.
    ///
    /// Ordering protocol (deadlock-free):
    /// - Save checks `is_active()`, acquires `LOCK_SH | LOCK_NB` on `save.lock`, and re-checks
    ///   `is_active()` before touching `assets/pending` or `spool`.
    /// - Backup acquires `LOCK_EX` on `backup.lock` (making `is_active()` true), then waits for
    ///   `LOCK_EX` on `save.lock` so any already-running save finishes writing rows or restoring
    ///   its spool before Backup packs state and pins tables.
    pub fn try_acquire_save_lock(&self) -> Option<SaveLockGuard> {
        if self.is_active() {
            return None;
        }
        let guard = acquire_shared_save_lock(&self.state_dir.join(SAVE_LOCK_FILENAME))?;
        if self.is_active() {
            drop(guard);
            return None;
        }
        Some(guard)
    }

    /// Acquire single-flight slot, checking post-completion manual cooldown and external `flock` lock.
    pub fn try_start(self: &Arc<Self>, manual: bool) -> Result<BackupRunGuard, BackupStartBlocked> {
        let last_manual = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = self.live.write().unwrap_or_else(|e| e.into_inner());
        if g.running {
            return Err(BackupStartBlocked::AlreadyRunning { started: g.started.clone() });
        }
        if manual && self.cooldown_secs > 0 {
            if let Some(fin) = *last_manual {
                let elapsed = fin.elapsed().as_secs();
                if elapsed < self.cooldown_secs {
                    return Err(BackupStartBlocked::Cooldown {
                        retry_after_seconds: (self.cooldown_secs - elapsed).max(1),
                    });
                }
            }
        }
        // Pre-flight check of the shared cross-caller flock file (coordinates with CLI `pioneer backup`).
        if is_external_flock_held(&self.state_dir.join(LOCK_FILENAME)) {
            return Err(BackupStartBlocked::AlreadyRunning { started: None });
        }
        let started = chrono::Utc::now().to_rfc3339();
        g.running = true;
        g.started = Some(started.clone());
        g.progress = Some(BackupProgress {
            stage: "starting".into(),
            percent: 0,
            detail: "Starting backup...".into(),
        });
        let persisted = PersistedStatus {
            running: true,
            started: Some(started.clone()),
            last: g.last.clone(),
            permissions_enforced: g.permissions_enforced,
        };
        drop(g);
        drop(last_manual);
        let _ = save_persisted(&self.state_dir.join(STATUS_FILENAME), &persisted);
        Ok(BackupRunGuard {
            state: Arc::clone(self),
            started,
            t0: Instant::now(),
            manual,
            completed: false,
        })
    }

    fn update_progress(&self, stage: String, percent: u8, detail: String) {
        let mut g = self.live.write().unwrap_or_else(|e| e.into_inner());
        if g.running {
            g.progress = Some(BackupProgress { stage, percent: percent.min(100), detail });
        }
    }

    fn set_permissions_enforced(&self, enforced: bool) {
        let mut g = self.live.write().unwrap_or_else(|e| e.into_inner());
        g.permissions_enforced = Some(enforced);
    }

    fn apply_probe(&self, probe: CachedProbe) {
        let mut g = self.live.write().unwrap_or_else(|e| e.into_inner());
        g.probe = probe;
    }
}

/// RAII single-flight guard for an active backup run.
pub struct BackupRunGuard {
    state: Arc<BackupState>,
    started: String,
    t0: Instant,
    manual: bool,
    completed: bool,
}

impl BackupRunGuard {
    pub fn started(&self) -> &str {
        &self.started
    }

    pub fn finish_ok(
        mut self,
        snapshot_id: Option<String>,
        size_bytes: Option<u64>,
        tables: Option<usize>,
        permissions_enforced: Option<bool>,
    ) {
        self.record(true, true, snapshot_id, size_bytes, tables, None, permissions_enforced);
        self.completed = true;
    }

    pub fn finish_err(mut self, code: BackupErrorCode) {
        self.record(false, false, None, None, None, Some(code), None);
        self.completed = true;
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        ok: bool,
        verified: bool,
        snapshot_id: Option<String>,
        size_bytes: Option<u64>,
        tables: Option<usize>,
        err_code: Option<BackupErrorCode>,
        permissions_enforced: Option<bool>,
    ) {
        let mut last_manual = self.state.gate.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = self.state.live.write().unwrap_or_else(|e| e.into_inner());
        g.running = false;
        g.started = None;
        g.progress = None;
        if let Some(pe) = permissions_enforced {
            g.permissions_enforced = Some(pe);
        }
        g.last = Some(LastBackup {
            started: self.started.clone(),
            finished: chrono::Utc::now().to_rfc3339(),
            seconds: self.t0.elapsed().as_secs(),
            ok,
            verified,
            snapshot_id,
            size_bytes,
            tables,
            error_code: err_code.map(|c| c.as_str().to_string()),
            error: err_code.map(|c| c.message().to_string()),
        });
        if self.manual {
            *last_manual = Some(Instant::now());
        }
        let persisted = PersistedStatus {
            running: false,
            started: None,
            last: g.last.clone(),
            permissions_enforced: g.permissions_enforced,
        };
        drop(g);
        drop(last_manual);
        let _ = save_persisted(&self.state.state_dir.join(STATUS_FILENAME), &persisted);
    }
}

impl Drop for BackupRunGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.record(false, false, None, None, None, Some(BackupErrorCode::Interrupted), None);
        }
    }
}

fn save_persisted(path: &Path, status: &PersistedStatus) -> std::io::Result<()> {
    let body = serde_json::to_string_pretty(status).unwrap_or_default();
    crate::config::write_private_file(path, body.as_bytes())
}

/// RAII guard holding a shared `flock` (`LOCK_SH`) on `STATE_DIR/save.lock` while a save runs.
pub struct SaveLockGuard {
    #[cfg(unix)]
    file: std::fs::File,
}

#[cfg(unix)]
impl Drop for SaveLockGuard {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

#[cfg(unix)]
fn acquire_shared_save_lock(lock_path: &Path) -> Option<SaveLockGuard> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    if let Some(parent) = lock_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(lock_path)
        .ok()?;
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
    if rc == 0 {
        Some(SaveLockGuard { file })
    } else {
        None
    }
}

#[cfg(not(unix))]
fn acquire_shared_save_lock(_lock_path: &Path) -> Option<SaveLockGuard> {
    Some(SaveLockGuard {})
}

/// Non-blocking check whether another process (e.g. CLI `pioneer backup`) currently holds `backup.lock`.
/// Probes with `LOCK_SH | LOCK_NB` on an existing lock file without creating one or blocking readers.
#[cfg(unix)]
pub fn is_external_flock_held(lock_path: &Path) -> bool {
    use std::os::unix::io::AsRawFd;
    let Ok(f) = OpenOptions::new().read(true).open(lock_path) else {
        return false;
    };
    let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
    if rc == 0 {
        unsafe {
            libc::flock(f.as_raw_fd(), libc::LOCK_UN);
        }
        false
    } else {
        let err = std::io::Error::last_os_error();
        err.kind() == std::io::ErrorKind::WouldBlock
            || err.raw_os_error() == Some(libc::EWOULDBLOCK)
            || err.raw_os_error() == Some(libc::EAGAIN)
    }
}

#[cfg(not(unix))]
pub fn is_external_flock_held(_lock_path: &Path) -> bool {
    false
}

fn next_local_hour_iso(hour: u32) -> String {
    let now = chrono::Local::now();
    let today = now.date_naive();
    let target_time = chrono::NaiveTime::from_hms_opt(hour.min(23), 0, 0).unwrap();
    let candidate_naive = today.and_time(target_time);
    let candidate = chrono::Local
        .from_local_datetime(&candidate_naive)
        .earliest()
        .unwrap_or(now);
    let next = if candidate > now {
        candidate
    } else {
        let tomorrow = today.succ_opt().unwrap_or(today);
        chrono::Local
            .from_local_datetime(&tomorrow.and_time(target_time))
            .earliest()
            .unwrap_or(now + chrono::Duration::hours(24))
    };
    next.to_rfc3339_opts(chrono::SecondsFormat::Secs, false)
}

/// Spawn an asynchronous, non-blocking probe of `backup.destination` (`destination_reachable`,
/// `destination_free_gib`, `snapshots`, `permissions_enforced`) so `GET /backup/status` stays `< 1 ms`.
pub fn spawn_destination_probe(app: Arc<App>) {
    let dest_opt = app
        .settings
        .value("backup.destination")
        .and_then(|v| v.as_str().map(String::from));
    let store_id = app.backup.store_id().to_string();
    let state_dir = app.cfg.state_dir.clone();
    tokio::spawn(async move {
        let probe = match dest_opt {
            None => CachedProbe::default(),
            Some(dest_str) => {
                let d_clone = dest_str.clone();
                tokio::task::spawn_blocking(move || {
                    probe_destination_blocking(&d_clone, Some(&store_id), Some(&state_dir))
                })
                .await
                .unwrap_or_else(|_| CachedProbe { destination: Some(dest_str), ..Default::default() })
            }
        };
        app.backup.apply_probe(probe);
    });
}

/// Claim a validated destination folder when `backup.destination` is saved by writing (or verifying)
/// `.pioneer-backup.json` for `store_id`. Subsequent service-started backups pass `--require-marker`
/// so an unplugged persistent mountpoint (empty folder on the system disk) is refused.
pub fn claim_destination_for_store(dest: &Path, store_id: &str) -> Result<(), BackupPathError> {
    match std::fs::symlink_metadata(dest) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(BackupPathError::new(BackupErrorCode::SymlinkNotAllowed));
            }
            if !meta.is_dir() {
                return Err(BackupPathError::new(BackupErrorCode::InvalidDestination));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let Some(parent) = dest.parent() else {
                return Err(BackupPathError::new(BackupErrorCode::DestinationUnreachable));
            };
            match std::fs::symlink_metadata(parent) {
                Ok(pm) if !pm.file_type().is_symlink() && pm.is_dir() => {}
                _ => return Err(BackupPathError::new(BackupErrorCode::DestinationUnreachable)),
            }
            std::fs::create_dir(dest)
                .map_err(|_| BackupPathError::new(BackupErrorCode::DestinationUnreachable))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(dest, std::fs::Permissions::from_mode(0o700));
            }
        }
        Err(_) => return Err(BackupPathError::new(BackupErrorCode::DestinationUnreachable)),
    }

    let marker_path = dest.join(MARKER_FILENAME);
    match std::fs::symlink_metadata(&marker_path) {
        Ok(m_meta) => {
            if m_meta.file_type().is_symlink() || !m_meta.is_file() {
                return Err(BackupPathError::new(BackupErrorCode::SymlinkNotAllowed));
            }
            let txt = std::fs::read_to_string(&marker_path)
                .map_err(|_| BackupPathError::new(BackupErrorCode::DestinationOtherStore))?;
            let v: Value = serde_json::from_str(&txt)
                .map_err(|_| BackupPathError::new(BackupErrorCode::DestinationOtherStore))?;
            if v.get("store_id").and_then(|s| s.as_str()) != Some(store_id) {
                return Err(BackupPathError::new(BackupErrorCode::DestinationOtherStore));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let mut rd = std::fs::read_dir(dest)
                .map_err(|_| BackupPathError::new(BackupErrorCode::DestinationUnreachable))?;
            if rd.next().is_some() {
                return Err(BackupPathError::new(BackupErrorCode::DestinationNotEmpty));
            }
            let body = serde_json::to_string_pretty(&json!({
                "format_version": 1,
                "store_id": store_id,
                "created_at": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            }))
            .unwrap_or_default();
            crate::config::write_private_file(&marker_path, format!("{body}\n").as_bytes())
                .map_err(|_| BackupPathError::new(BackupErrorCode::DestinationUnreachable))?;
            Ok(())
        }
        Err(_) => Err(BackupPathError::new(BackupErrorCode::DestinationUnreachable)),
    }
}

#[cfg(unix)]
fn shares_filesystem(dest: &Path, ref_dir: &Path) -> Option<bool> {
    use std::os::unix::fs::MetadataExt;
    let d_dev = std::fs::symlink_metadata(dest).ok()?.dev();
    let r_dev = std::fs::symlink_metadata(ref_dir).ok()?.dev();
    Some(d_dev == r_dev)
}

#[cfg(not(unix))]
fn shares_filesystem(_dest: &Path, _ref_dir: &Path) -> Option<bool> {
    None
}

fn probe_destination_blocking(
    dest_str: &str,
    store_id: Option<&str>,
    state_dir: Option<&Path>,
) -> CachedProbe {
    let dest = Path::new(dest_str);
    let mut out = CachedProbe { destination: Some(dest_str.to_string()), ..Default::default() };

    let Ok(meta) = std::fs::symlink_metadata(dest) else {
        return out;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return out;
    }

    // Require matching `.pioneer-backup.json` marker so an unplugged persistent mountpoint
    // (empty folder on the system disk) reports `reachable = false`.
    let marker_path = dest.join(MARKER_FILENAME);
    let Ok(m_meta) = std::fs::symlink_metadata(&marker_path) else {
        return out;
    };
    if m_meta.file_type().is_symlink() || !m_meta.is_file() {
        return out;
    }
    let Ok(txt) = std::fs::read_to_string(&marker_path) else {
        return out;
    };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else {
        return out;
    };
    if let Some(want) = store_id {
        if v.get("store_id").and_then(|s| s.as_str()) != Some(want) {
            return out;
        }
    }

    out.reachable = true;
    out.free_gib = crate::storage_health::local_free_gib(dest);
    let live_dir = resolve_live_data_dir();
    out.same_filesystem = live_dir
        .as_deref()
        .and_then(|ld| shares_filesystem(dest, ld))
        .or_else(|| state_dir.and_then(|sd| shares_filesystem(dest, sd)));

    let mut snaps: Vec<(String, SnapshotSummary, Option<bool>)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dest) {
        for entry in rd.flatten() {
            let p = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&p) else { continue };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if !looks_like_snapshot_id(&name) {
                continue;
            }
            let mf = p.join("MANIFEST.json");
            let sf = p.join("SHA256SUMS");
            let (Ok(m_meta), Ok(s_meta)) = (std::fs::symlink_metadata(&mf), std::fs::symlink_metadata(&sf)) else {
                continue;
            };
            if m_meta.file_type().is_symlink()
                || !m_meta.is_file()
                || s_meta.file_type().is_symlink()
                || !s_meta.is_file()
            {
                continue;
            }
            let Ok(txt) = std::fs::read_to_string(&mf) else { continue };
            let Ok(m) = serde_json::from_str::<Value>(&txt) else { continue };
            if let Some(want) = store_id {
                if m.get("store_id").and_then(|s| s.as_str()) != Some(want) {
                    continue;
                }
            }
            let pinned = m
                .get("pinned")
                .map(|v| match v {
                    Value::Bool(b) => *b,
                    Value::String(s) => !s.is_empty(),
                    _ => false,
                })
                .unwrap_or(false);
            let pe = m.get("permissions_enforced").and_then(|v| v.as_bool());
            let sz = dir_bytes_no_symlinks(&p);
            snaps.push((
                name.clone(),
                SnapshotSummary { id: name, size_bytes: sz, verified: true, pinned },
                pe,
            ));
        }
    }
    snaps.sort_by(|a, b| b.0.cmp(&a.0));
    if let Some((_, _, pe)) = snaps.first() {
        out.permissions_enforced = *pe;
    }
    out.snapshots = snaps.into_iter().map(|(_, s, _)| s).collect();
    out
}

fn looks_like_snapshot_id(name: &str) -> bool {
    let b = name.as_bytes();
    let date_ok = |slice: &[u8]| {
        slice.len() == 10
            && slice[0..4].iter().all(u8::is_ascii_digit)
            && slice[4] == b'-'
            && slice[5..7].iter().all(u8::is_ascii_digit)
            && slice[7] == b'-'
            && slice[8..10].iter().all(u8::is_ascii_digit)
    };
    if b.len() == 10 {
        return date_ok(b);
    }
    if b.len() == 17 {
        return date_ok(&b[..10]) && b[10] == b'-' && b[11..17].iter().all(u8::is_ascii_digit);
    }
    false
}

fn dir_bytes_no_symlinks(root: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&p) else { continue };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            } else if meta.is_dir() {
                stack.push(p);
            }
        }
    }
    total
}

/// Build the scrubbed environment allowlist for the backup child process.
///
/// Explicitly excludes `settings-key`, `MODEL_KEY_*`, and `S3_MEMORY_BUILDER_*`.
pub fn build_scrubbed_child_env(
    store_cfg: &store::StoreConfig,
    assets_bucket: &str,
) -> Vec<(String, String)> {
    let mut env_pairs: Vec<(String, String)> = Vec::new();
    for passthrough in [
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "MEMORY_BACKUP_TMPDIR",
        "UV_CACHE_DIR",
        "XDG_CACHE_HOME",
        "LANG",
        "LC_ALL",
    ] {
        if let Ok(v) = std::env::var(passthrough) {
            if !v.is_empty() {
                env_pairs.push((passthrough.to_string(), v));
            }
        }
    }
    env_pairs.push(("S3_ENDPOINT".into(), store_cfg.endpoint.clone()));
    env_pairs.push(("S3_CATALOG".into(), store_cfg.catalog.clone()));
    env_pairs.push(("S3_REGION".into(), store_cfg.region.clone()));
    env_pairs.push(("S3_ALLOW_HTTP".into(), store_cfg.allow_http.to_string()));
    env_pairs.push(("S3_BUCKET".into(), store_cfg.bucket.clone()));
    env_pairs.push(("S3_ASSETS_BUCKET".into(), assets_bucket.to_string()));
    env_pairs.push(("S3_DATALAKE_ACCESS_KEY".into(), store_cfg.access_key.clone()));
    env_pairs.push(("S3_DATALAKE_SECRET_KEY".into(), store_cfg.secret_key.clone()));
    // Keep child RSS well below Datalake's 4 GB cgroup limit (~513 MB peak on 144k-row vector tables).
    env_pairs.push(("MALLOC_ARENA_MAX".into(), "2".into()));
    env_pairs.push(("LANCE_CPU_THREADS".into(), "2".into()));
    env_pairs
}

/// Resolve how to invoke `inputs/tools/memory_backup.py`:
/// - Customer archives (`scripts/release.sh`) install `release-src/pyproject.toml` (which declares
///   `pylance`) into `inputs/tools/.venv`, so invoke `.venv/bin/python` directly.
/// - Sealed internal releases (`scripts/release`) and dev checkouts build `.venv` from
///   `inputs/tools/pyproject.toml` (which omits `pylance`), so invoke `uv run --offline --no-project`
///   with the exact pinned packages from `stages.toml`.
pub fn resolve_backup_command(spike_dir: &Path) -> (PathBuf, Vec<String>) {
    if let Ok(custom) = std::env::var("DT_BACKUP_PYTHON") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            let script = spike_dir.join("inputs/tools/memory_backup.py");
            return (PathBuf::from(trimmed), vec![script.to_string_lossy().to_string()]);
        }
    }
    let tools_dir = spike_dir.join("inputs/tools");
    let script = tools_dir.join("memory_backup.py");
    let venv_py = tools_dir.join(".venv/bin/python");
    let pyproject = tools_dir.join("pyproject.toml");
    let venv_has_pylance = venv_py.is_file()
        && std::fs::read_to_string(&pyproject)
            .map(|t| t.contains("pylance"))
            .unwrap_or(false);
    if venv_has_pylance {
        return (venv_py, vec![script.to_string_lossy().to_string()]);
    }
    (
        PathBuf::from("uv"),
        vec![
            "run".into(),
            "--offline".into(),
            "--no-project".into(),
            "--with".into(),
            "lancedb==0.37.1".into(),
            "--with".into(),
            "pylance==10.0.0".into(),
            "--with".into(),
            "pyarrow==25.0.1".into(),
            "--with".into(),
            "boto3==1.43.95".into(),
            "python".into(),
            script.to_string_lossy().to_string(),
        ],
    )
}

/// Spawn the backup subprocess asynchronously, streaming JSON-line progress into [`BackupState`].
pub fn spawn_backup(app: Arc<App>, guard: BackupRunGuard, dest: PathBuf) {
    tokio::spawn(async move {
        let Some(store) = &app.store else {
            guard.finish_err(BackupErrorCode::StoreUnreachable);
            return;
        };
        let store_cfg = store.store_config().clone();
        let assets_bucket = app.cfg.resolved_assets_bucket(store);
        let daily = app
            .settings
            .value("backup.retention_daily")
            .and_then(|v| v.as_i64())
            .unwrap_or(7)
            .clamp(1, 30);
        let weekly = app
            .settings
            .value("backup.retention_weekly")
            .and_then(|v| v.as_i64())
            .unwrap_or(4)
            .clamp(0, 12);
        let lock_file = app.cfg.state_dir.join(LOCK_FILENAME);

        let (prog, mut args) = resolve_backup_command(&app.cfg.spike_dir);
        args.extend([
            "--json".into(),
            "create".into(),
            "--source".into(),
            store_cfg.bucket.clone(),
            "--store-id".into(),
            app.backup.store_id().to_string(),
            "--assets-bucket".into(),
            assets_bucket.clone(),
            "--dest".into(),
            dest.to_string_lossy().to_string(),
            "--state-dir".into(),
            app.cfg.state_dir.to_string_lossy().to_string(),
            "--spike-dir".into(),
            app.cfg.spike_dir.to_string_lossy().to_string(),
            "--lock-file".into(),
            lock_file.to_string_lossy().to_string(),
            "--base-url".into(),
            format!("http://127.0.0.1:{}", app.cfg.port),
            "--prune".into(),
            "--keep-daily".into(),
            daily.to_string(),
            "--keep-weekly".into(),
            weekly.to_string(),
            "--require-marker".into(),
        ]);
        if let Some(live_dir) = resolve_live_data_dir() {
            args.extend(["--live-data-dir".into(), live_dir.to_string_lossy().to_string()]);
        }

        let mut cmd = Command::new(&prog);
        cmd.args(&args)
            .env_clear()
            .envs(build_scrubbed_child_env(&store_cfg, &assets_bucket))
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                libc::umask(0o077);
                Ok(())
            });
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("backup :: failed to spawn {}: {e}", prog.display());
                guard.finish_err(BackupErrorCode::BackupFailed);
                return;
            }
        };

        let stderr_task = child.stderr.take().map(|mut stderr| {
            tokio::spawn(async move {
                use tokio::io::AsyncReadExt;
                const MAX_CAPTURE: usize = 8192;
                let mut buf = Vec::new();
                let mut chunk = [0u8; 2048];
                while let Ok(n) = stderr.read(&mut chunk).await {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if buf.len() > MAX_CAPTURE * 2 {
                        let keep_from = buf.len() - MAX_CAPTURE;
                        buf.drain(..keep_from);
                    }
                }
                if buf.len() > MAX_CAPTURE {
                    let keep_from = buf.len() - MAX_CAPTURE;
                    buf.drain(..keep_from);
                }
                String::from_utf8_lossy(&buf).trim().to_string()
            })
        });

        let mut done_snapshot: Option<String> = None;
        let mut done_bytes: Option<u64> = None;
        let mut done_tables: Option<usize> = None;
        let mut done_perms: Option<bool> = None;
        let mut err_code: Option<BackupErrorCode> = None;

        if let Some(stdout) = child.stdout.take() {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Ok(ev) = serde_json::from_str::<Value>(&line) {
                    match ev.get("event").and_then(|v| v.as_str()) {
                        Some("stage") => {
                            let st = ev.get("stage").and_then(|v| v.as_str()).unwrap_or("running").to_string();
                            let pct = ev.get("percent").and_then(|v| v.as_u64()).unwrap_or(0).min(100) as u8;
                            let det = ev.get("detail").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            app.backup.update_progress(st, pct, det);
                        }
                        Some("warning") => {
                            if ev.get("code").and_then(|v| v.as_str()) == Some("permissions_not_enforced") {
                                app.backup.set_permissions_enforced(false);
                                done_perms = Some(false);
                            }
                        }
                        Some("done") => {
                            done_snapshot = ev.get("snapshot_id").and_then(|v| v.as_str()).map(String::from);
                            done_bytes = ev.get("size_bytes").and_then(|v| v.as_u64());
                            done_tables = ev.get("tables").and_then(|v| v.as_u64()).map(|n| n as usize);
                            if let Some(pe) = ev.get("permissions_enforced").and_then(|v| v.as_bool()) {
                                done_perms = Some(pe);
                            }
                        }
                        Some("error") => {
                            let code_s = ev.get("code").and_then(|v| v.as_str()).unwrap_or("backup_failed");
                            err_code = Some(BackupErrorCode::from_code(code_s));
                        }
                        _ => {}
                    }
                }
            }
        }

        let status = child.wait().await;
        let stderr_tail = match stderr_task {
            Some(t) => t.await.unwrap_or_default(),
            None => String::new(),
        };
        let exit_ok = status.as_ref().is_ok_and(|s| s.success());
        if exit_ok && err_code.is_none() {
            guard.finish_ok(done_snapshot, done_bytes, done_tables, done_perms);
        } else {
            if let Ok(s) = &status {
                if !s.success() {
                    if stderr_tail.is_empty() {
                        eprintln!("backup :: subprocess exited with {s} (code={err_code:?})");
                    } else {
                        eprintln!("backup :: subprocess exited with {s} (code={err_code:?}): {stderr_tail}");
                    }
                }
            }
            guard.finish_err(err_code.unwrap_or(BackupErrorCode::BackupFailed));
        }
        spawn_destination_probe(app);
    });
}

/// Trigger a scheduled daily backup if `backup.schedule == "daily"` and `backup.destination` is valid.
pub fn trigger_scheduled_backup(app: Arc<App>) {
    let schedule = app
        .settings
        .value("backup.schedule")
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_else(|| "off".to_string());
    if schedule != "daily" {
        return;
    }
    let Some(dest_str) = app
        .settings
        .value("backup.destination")
        .and_then(|v| v.as_str().map(String::from))
    else {
        return;
    };
    let ctx = PathContext::from_env(
        Some(app.cfg.state_dir.clone()),
        Some(app.cfg.spike_dir.clone()),
        None,
    );
    let Ok(dest) = validate_destination(&dest_str, &ctx) else {
        eprintln!("backup :: scheduled backup skipped (destination failed validation)");
        return;
    };
    match app.backup.try_start(false) {
        Ok(guard) => {
            println!("backup :: starting scheduled daily backup");
            spawn_backup(app, guard, dest);
        }
        Err(_) => {
            println!("backup :: scheduled backup skipped (another backup is already running)");
        }
    }
}

/// Helper to create a private lock file for unit tests.
#[cfg(test)]
fn _touch_file(p: &Path) -> std::fs::File {
    use std::io::Write;
    let mut f = OpenOptions::new().create(true).write(true).open(p).unwrap();
    let _ = f.write_all(b"x");
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_path_validation_vector_matches_python() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("inputs/tools/fixtures/backup_path_cases.json");
        let spec: Value = serde_json::from_str(&std::fs::read_to_string(&fixtures).unwrap()).unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let fake_home = "/home/testuser";
        let fake_user = "testuser";
        let state_parent = "/home/testuser/pioneer-state-parent";
        let state_dir = format!("{state_parent}/state");
        let spike_dir = "/home/testuser/pioneer-app";
        let live_data_dir = "/home/testuser/pioneer-seaweedfs";
        let backup_tmpdir = "/home/testuser/pioneer-tmp";

        let real_target = tmp.path().join("real-target");
        std::fs::create_dir(&real_target).unwrap();
        let symlink_dir = tmp.path().join("symlink-dir");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real_target, &symlink_dir).unwrap();

        let world_writable = tmp.path().join("world-writable");
        std::fs::create_dir(&world_writable).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&world_writable, std::fs::Permissions::from_mode(0o777)).unwrap();
        }

        let ctx = PathContext {
            home: Some(PathBuf::from(fake_home)),
            user: Some(fake_user.to_string()),
            state_dir: Some(PathBuf::from(&state_dir)),
            spike_dir: Some(PathBuf::from(spike_dir)),
            live_data_dir: Some(PathBuf::from(live_data_dir)),
            backup_tmpdir: Some(PathBuf::from(backup_tmpdir)),
            #[cfg(unix)]
            euid: unsafe { libc::geteuid() },
            #[cfg(unix)]
            egid: unsafe { libc::getegid() },
            #[cfg(not(unix))]
            euid: 0,
            #[cfg(not(unix))]
            egid: 0,
        };

        let run_media_user = format!("/run/media/{fake_user}");
        let symlink_str = symlink_dir.to_string_lossy().to_string();
        let ww_str = world_writable.to_string_lossy().to_string();

        for case in spec["cases"].as_array().unwrap() {
            let id = case["id"].as_str().unwrap();
            let allowed = case["allowed"].as_bool().unwrap();
            let raw = case["path"]
                .as_str()
                .unwrap()
                .replace("{HOME}", fake_home)
                .replace("{USER}", fake_user)
                .replace("{RUN_MEDIA_USER}", &run_media_user)
                .replace("{STATE_DIR}", &state_dir)
                .replace("{STATE_PARENT}", state_parent)
                .replace("{SPIKE_DIR}", spike_dir)
                .replace("{LIVE_DATA_DIR}", live_data_dir)
                .replace("{BACKUP_TMPDIR}", backup_tmpdir)
                .replace("{SYMLINK_DIR}", &symlink_str)
                .replace("{WORLD_WRITABLE_DIR}", &ww_str);

            let res = validate_destination(&raw, &ctx);
            if allowed {
                assert!(res.is_ok(), "case {id} ({raw}) should be allowed, got {res:?}");
            } else {
                let err = res.expect_err(&format!("case {id} ({raw}) must be rejected"));
                if let Some(exp_code) = case.get("expected_code").and_then(|v| v.as_str()) {
                    assert_eq!(
                        err.code.as_str(),
                        exp_code,
                        "case {id}: expected {exp_code}, got {}",
                        err.code.as_str()
                    );
                }
            }
        }
    }

    #[test]
    fn startup_reconciles_stale_running_status_to_interrupted() {
        let tmp = tempfile::tempdir().unwrap();
        let status_path = tmp.path().join(STATUS_FILENAME);
        std::fs::write(
            &status_path,
            serde_json::to_string(&PersistedStatus {
                running: true,
                started: Some("2026-12-25T10:00:00Z".into()),
                last: None,
                permissions_enforced: Some(true),
            })
            .unwrap(),
        )
        .unwrap();

        let state = BackupState::open(tmp.path().to_path_buf(), 30);
        let g = state.live.read().unwrap();
        assert!(!g.running);
        let last = g.last.as_ref().expect("reconciled last backup");
        assert!(!last.ok);
        assert_eq!(last.error_code.as_deref(), Some("interrupted"));
        assert_eq!(last.error.as_deref(), Some(BackupErrorCode::Interrupted.message()));
    }

    #[test]
    fn single_flight_cooldown_and_external_flock_block_concurrent_runs() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(BackupState::open(tmp.path().to_path_buf(), 30));

        let guard = state.try_start(true).expect("first start succeeds");
        assert!(state.is_active(), "is_active must be true while in-process backup holds guard");
        assert!(matches!(
            state.try_start(true),
            Err(BackupStartBlocked::AlreadyRunning { .. })
        ));
        guard.finish_ok(Some("2026-12-25".into()), Some(1234), Some(16), Some(true));
        assert!(!state.is_active(), "is_active must clear after backup finishes");

        // Manual re-trigger hits 30s cooldown; scheduled trigger bypasses manual cooldown.
        assert!(matches!(
            state.try_start(true),
            Err(BackupStartBlocked::Cooldown { retry_after_seconds }) if retry_after_seconds >= 1
        ));
        let sched = state.try_start(false).expect("scheduled run ignores manual cooldown");
        sched.finish_ok(Some("2026-12-25".into()), Some(1234), Some(16), Some(true));

        // External flock held by CLI blocks try_start immediately.
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let lock_file = _touch_file(&tmp.path().join(LOCK_FILENAME));
            assert_eq!(unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) }, 0);
            let state2 = Arc::new(BackupState::open(tmp.path().to_path_buf(), 0));
            assert!(state2.is_active(), "is_active must detect external CLI flock");
            assert!(matches!(
                state2.try_start(true),
                Err(BackupStartBlocked::AlreadyRunning { .. })
            ));
            unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN) };
        }
    }

    #[test]
    fn scrubbed_child_env_excludes_model_keys_and_builder_keys() {
        let cfg = store::StoreConfig {
            endpoint: "http://127.0.0.1:8333".into(),
            catalog: "http://127.0.0.1:9101".into(),
            region: "us-east-1".into(),
            allow_http: true,
            bucket: "test-bucket".into(),
            assets_bucket: None,
            namespace: "lance".into(),
            access_key: "ak".into(),
            secret_key: "sk".into(),
        };
        let pairs = build_scrubbed_child_env(&cfg, "test-bucket-assets");
        let keys: Vec<&str> = pairs.iter().map(|(k, _)| k.as_str()).collect();
        assert!(keys.contains(&"S3_DATALAKE_ACCESS_KEY"));
        assert!(keys.contains(&"S3_DATALAKE_SECRET_KEY"));
        assert!(keys.contains(&"S3_ASSETS_BUCKET"));
        assert!(!keys.iter().any(|k| k.starts_with("MODEL_KEY_")));
        assert!(!keys.iter().any(|k| k.starts_with("S3_MEMORY_BUILDER_")));
        assert!(!keys.iter().any(|k| k.contains("SETTINGS")));
    }

    #[test]
    fn resolve_backup_command_handles_customer_archive_and_sealed_release_layouts() {
        // 1. Sealed release layout: .venv exists, but inputs/tools/pyproject.toml omits pylance -> uv --with pylance.
        let tmp_sealed = tempfile::tempdir().unwrap();
        let tools_s = tmp_sealed.path().join("inputs/tools");
        std::fs::create_dir_all(tools_s.join(".venv/bin")).unwrap();
        std::fs::write(tools_s.join(".venv/bin/python"), "").unwrap();
        std::fs::write(tools_s.join("pyproject.toml"), "dependencies = [\"lancedb\", \"boto3\"]\n").unwrap();
        let (prog_s, args_s) = resolve_backup_command(tmp_sealed.path());
        assert_eq!(prog_s, PathBuf::from("uv"));
        assert!(args_s.iter().any(|a| a == "pylance==10.0.0"), "{args_s:?}");

        // 2. Customer archive layout: .venv exists AND pyproject.toml declares pylance -> .venv/bin/python directly.
        let tmp_cust = tempfile::tempdir().unwrap();
        let tools_c = tmp_cust.path().join("inputs/tools");
        std::fs::create_dir_all(tools_c.join(".venv/bin")).unwrap();
        std::fs::write(tools_c.join(".venv/bin/python"), "").unwrap();
        std::fs::write(tools_c.join("pyproject.toml"), "dependencies = [\"lancedb==0.37.1\", \"pylance==10.0.0\"]\n").unwrap();
        let (prog_c, args_c) = resolve_backup_command(tmp_cust.path());
        assert_eq!(prog_c, tools_c.join(".venv/bin/python"));
        assert_eq!(args_c, vec![tools_c.join("memory_backup.py").to_string_lossy().to_string()]);
    }

    #[test]
    fn claim_and_unplugged_mountpoint_marker_check() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("nas-mount");
        std::fs::create_dir(&dest).unwrap();

        // Empty folder before claiming is NOT reachable (could be an unplugged mountpoint).
        let before = probe_destination_blocking(&dest.to_string_lossy(), Some("store-a"), Some(tmp.path()));
        assert!(!before.reachable);

        // Claiming writes .pioneer-backup.json and makes it reachable for store-a (not store-b).
        claim_destination_for_store(&dest, "store-a").expect("claim empty folder");
        let after = probe_destination_blocking(&dest.to_string_lossy(), Some("store-a"), Some(tmp.path()));
        assert!(after.reachable);
        assert!(after.free_gib.is_some());
        assert_eq!(after.same_filesystem, Some(true));
        let wrong_store = probe_destination_blocking(&dest.to_string_lossy(), Some("store-b"), Some(tmp.path()));
        assert!(!wrong_store.reachable);

        // Emptying folder (simulating drive unplug leaving an empty mountpoint) makes it unreachable again.
        std::fs::remove_file(dest.join(MARKER_FILENAME)).unwrap();
        let unplugged = probe_destination_blocking(&dest.to_string_lossy(), Some("store-a"), Some(tmp.path()));
        assert!(!unplugged.reachable);
    }

    #[test]
    fn ensure_store_id_persists_stably_across_restarts() {
        let tmp = tempfile::tempdir().unwrap();
        let id1 = ensure_store_id(tmp.path());
        let id2 = ensure_store_id(tmp.path());
        assert_eq!(id1, id2);
        assert_eq!(id1.len(), 32);
        assert_eq!(std::fs::read_to_string(tmp.path().join(STORE_ID_FILENAME)).unwrap().trim(), id1);
    }

    #[test]
    fn save_lock_coordinates_inflight_saves_with_backup_waiter() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(BackupState::open(tmp.path().to_path_buf(), 0));

        // Probing a missing backup.lock returns false and does not create the file.
        assert!(!state.is_active());
        assert!(!tmp.path().join(LOCK_FILENAME).exists());

        // Multiple concurrent saves may share save.lock (LOCK_SH).
        let g1 = state.try_acquire_save_lock().expect("first save acquires shared lock");
        let g2 = state.try_acquire_save_lock().expect("second concurrent save shares lock");

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let save_lock = OpenOptions::new()
                .read(true)
                .write(true)
                .open(tmp.path().join(SAVE_LOCK_FILENAME))
                .unwrap();
            // Exclusive backup waiter MUST block while either save holds LOCK_SH.
            assert_eq!(
                unsafe { libc::flock(save_lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
                -1
            );
            drop(g1);
            assert_eq!(
                unsafe { libc::flock(save_lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
                -1
            );
            drop(g2);
            // Once all saves finish, backup waiter acquires LOCK_EX immediately.
            assert_eq!(
                unsafe { libc::flock(save_lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
                0
            );
            // While backup holds save.lock exclusively, new saves defer.
            assert!(state.try_acquire_save_lock().is_none());
            unsafe { libc::flock(save_lock.as_raw_fd(), libc::LOCK_UN) };
        }

        // While an in-process backup is active, new saves defer cleanly.
        let bguard = state.try_start(true).expect("backup starts");
        assert!(state.try_acquire_save_lock().is_none());
        bguard.finish_ok(Some("2026-12-25".into()), Some(100), Some(1), Some(true));
        assert!(state.try_acquire_save_lock().is_some());
    }
}
