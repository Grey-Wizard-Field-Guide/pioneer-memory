//! Cached, non-blocking product-native storage health state for `GET /health`.
//!
//! Refreshed asynchronously on startup and after every maintenance/cleanup pass (throttled so
//! `GET /health` is ALWAYS an instant `< 1 ms` in-memory lock read and never blocks on S3).

use std::ffi::CString;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use store::storage_health::{
    collect_storage_health, evaluate_storage_health, StorageHealthReport, StorageHealthTracker,
};
use tokio::sync::Mutex;

use crate::App;

/// Minimum interval between automatic background refreshes (seconds).
const MIN_REFRESH_INTERVAL: Duration = Duration::from_secs(300);

#[derive(Default)]
struct Inner {
    last_refresh: Option<Instant>,
    tracker: StorageHealthTracker,
    latest: Option<StorageHealthReport>,
}

/// Shared non-blocking storage health cache owned by [`App`].
#[derive(Default)]
pub struct StorageHealthCache {
    inner: std::sync::RwLock<Option<StorageHealthReport>>,
    refresh_lock: Mutex<Inner>,
}

impl StorageHealthCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Instant non-blocking JSON snapshot for `GET /health`.
    pub fn health_json(&self) -> Value {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(rep) => serde_json::to_value(rep).unwrap_or_else(|_| json!({ "status": "unknown" })),
            None => json!({
                "status": "pending",
                "warnings": [],
                "message": "initial storage health check has not finished yet"
            }),
        }
    }

    /// Run a read-only refresh if `force == true` or `MIN_REFRESH_INTERVAL` has elapsed.
    pub async fn refresh(&self, app: &App, force: bool) {
        let Some(store) = &app.store else {
            return;
        };
        let mut st = self.refresh_lock.lock().await;
        if !force {
            if let Some(last) = st.last_refresh {
                if last.elapsed() < MIN_REFRESH_INTERVAL {
                    return;
                }
            }
        }
        let free_gib = local_free_gib(&app.cfg.state_dir);
        let master = app.cfg.seaweedfs_master.as_deref();
        let now_secs = chrono::Utc::now().timestamp();
        let report = match collect_storage_health(store, free_gib, master).await {
            Ok(raw) => evaluate_storage_health(&raw, &mut st.tracker, now_secs),
            Err(e) => {
                // Log exact detail locally; expose only a fixed message on unauthenticated /health.
                eprintln!("storage_health :: probe failed: {e}");
                StorageHealthReport {
                    status: "unknown".into(),
                    checked_at_unix: now_secs,
                    local_free_gib: free_gib,
                    error: Some("Storage health check temporarily unavailable".into()),
                    ..Default::default()
                }
            }
        };
        st.last_refresh = Some(Instant::now());
        st.latest = Some(report.clone());
        drop(st);
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        *guard = Some(report);
    }
}

/// Spawn a non-blocking background storage health refresh on `app`.
pub fn spawn_refresh(app: Arc<App>, force: bool) {
    tokio::spawn(async move {
        app.storage_health.refresh(&app, force).await;
    });
}

/// Query free disk space (GiB) on the filesystem backing `path` via `statvfs` (zero subprocesses).
#[cfg(unix)]
pub fn local_free_gib(path: &Path) -> Option<f64> {
    let probe = if path.exists() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("/"))
    };
    let c_path = CString::new(probe.to_string_lossy().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    let avail_bytes = (stat.f_bavail as f64) * (stat.f_frsize as f64);
    let gib = avail_bytes / (1024.0 * 1024.0 * 1024.0);
    Some((gib * 10.0).round() / 10.0)
}

#[cfg(not(unix))]
pub fn local_free_gib(_path: &Path) -> Option<f64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_free_gib_reads_existing_directory() {
        let gib = local_free_gib(Path::new("/tmp"));
        assert!(gib.is_some_and(|g| g > 0.0), "expected positive GiB on /tmp, got {gib:?}");
    }

    #[test]
    fn fresh_cache_reports_pending_without_blocking() {
        let cache = StorageHealthCache::new();
        let v = cache.health_json();
        assert_eq!(v["status"], "pending");
    }
}
