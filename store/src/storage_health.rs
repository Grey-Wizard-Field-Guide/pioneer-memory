//! Product-native read-only storage health evaluation for Pioneer Memory.
//!
//! Computes bucket footprint, live-vs-total bloat ratio, lingering restore tags, catalog
//! registration parity, optional local SeaweedFS garbage ratio, and local disk free space in a
//! single paginated object listing pass (zero per-object `HEAD` storms), then evaluates the 4
//! falsifiable storage alarms surfaced through `GET /health` to Pioneer Editor's System Health UI.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::TryStreamExt;
use lance::index::DatasetIndexExt;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjectPath;
use object_store::ObjectStore;
use serde::{Deserialize, Serialize};

use crate::{buckets, Error, Store};

/// Restore tags older than this (outside explicit `keep-*`) raise a stale-tag warning.
pub const STALE_TAG_MAX_HOURS: u64 = 26;
/// Sustained bloat ratio (`total_bytes / live_bytes`) threshold before warning.
pub const BLOAT_RATIO_WARN: f64 = 2.5;
/// Minimum live dataset bytes before evaluating ratio-based bloat (avoids Day-1 empty-store noise).
pub const BLOAT_MIN_LIVE_BYTES: u64 = 50_000_000;
/// Bloat ratio must persist across 2 checks at least this many seconds apart (2 hours).
pub const BLOAT_SUSTAIN_SECS: i64 = 2 * 3600;
/// Un-suppressed bloat multiplier (`total_bytes > 5x live_bytes`) scaled against live data
/// (replaces fixed 30 GB ceiling so large healthy stores are never falsely flagged critical).
pub const HARD_CEILING_RATIO: f64 = 5.0;
/// Minimum absolute bytes (10 GB) before the un-suppressed 5x ratio ceiling fires.
pub const HARD_CEILING_MIN_BYTES: u64 = 10_000_000_000;
/// Minimum local partition free-space floor (5 GiB), scaled upward by `2 * live_bytes` so
/// small customer laptops never get stuck on a permanent 40 GiB alarm.
pub const HARD_FREE_FLOOR_MIN_GIB: f64 = 5.0;
/// Maximum response body size (2 MiB) accepted from the loopback SeaweedFS master probe.
const SEAWEEDFS_MASTER_MAX_BYTES: usize = 2 * 1024 * 1024;
/// SeaweedFS total garbage threshold (10 GB) before sustained-backlog alarm.
pub const SEAWEEDFS_GARBAGE_BYTES_WARN: u64 = 10_000_000_000;
/// SeaweedFS per-volume garbage percentage threshold (30%, aligned with auto-vacuum `0.3`).
pub const SEAWEEDFS_VOLUME_GARBAGE_PCT_WARN: f64 = 30.0;
/// SeaweedFS garbage backlog must persist longer than this (24 hours) before warning.
pub const SEAWEEDFS_GARBAGE_SUSTAIN_SECS: i64 = 24 * 3600;

/// One lingering non-`keep-*` restore tag.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaleTag {
    pub table: String,
    pub tag: String,
    pub age_hours: u64,
}

/// One plain-English storage warning surfaced to `GET /health` -> Pioneer Editor System Health.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageWarning {
    pub code: String,
    pub severity: String,
    pub message: String,
}

/// Raw storage metrics collected in one read-only probe pass.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StorageHealthRaw {
    pub total_bytes: u64,
    pub live_bytes: u64,
    pub table_count: usize,
    pub stale_tags: Vec<StaleTag>,
    pub has_fresh_tag: bool,
    pub missing_from_catalog: Vec<String>,
    pub local_free_gib: Option<f64>,
    pub seaweedfs_garbage_bytes: Option<u64>,
    pub seaweedfs_max_volume_garbage_pct: Option<f64>,
}

/// Cross-check state tracking sustained-duration thresholds (`>= 2h` bloat, `> 24h` garbage).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StorageHealthTracker {
    pub bloat_high_since: Option<i64>,
    pub bloat_high_checks: u32,
    pub garbage_high_since: Option<i64>,
}

/// Evaluated product-native storage health snapshot returned in `GET /health`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StorageHealthReport {
    pub status: String,
    pub checked_at_unix: i64,
    pub total_bytes: u64,
    pub live_bytes: u64,
    pub bloat_ratio: f64,
    pub table_count: usize,
    pub stale_tags: Vec<StaleTag>,
    pub has_fresh_tag: bool,
    pub missing_from_catalog: Vec<String>,
    pub local_free_gib: Option<f64>,
    pub seaweedfs_garbage_bytes: Option<u64>,
    pub seaweedfs_max_volume_garbage_pct: Option<f64>,
    pub warnings: Vec<StorageWarning>,
    pub error: Option<String>,
}

fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Pure, deterministic alarm evaluator covering all 4 falsifiable storage health alarms.
pub fn evaluate_storage_health(
    raw: &StorageHealthRaw,
    tracker: &mut StorageHealthTracker,
    now_secs: i64,
) -> StorageHealthReport {
    let bloat_ratio = if raw.live_bytes > 0 {
        ((raw.total_bytes as f64 / raw.live_bytes as f64) * 100.0).round() / 100.0
    } else {
        0.0
    };

    let mut warnings = Vec::new();
    let mut critical = false;

    // 1. Stale restore tag (> 26h outside explicit keep-*).
    if !raw.stale_tags.is_empty() {
        let names: Vec<String> = raw
            .stale_tags
            .iter()
            .take(4)
            .map(|t| format!("{}/{} ({}h)", t.table, t.tag, t.age_hours))
            .collect();
        warnings.push(StorageWarning {
            code: "stale_restore_tag".into(),
            severity: "warning".into(),
            message: format!(
                "{} pre-upgrade safety tag(s) older than {}h are blocking cleanup: {}",
                raw.stale_tags.len(),
                STALE_TAG_MAX_HOURS,
                names.join(", ")
            ),
        });
    }

    // 2a. Sustained ratio bloat (> 2.5x live across 2 checks >= 2h apart, suppressed under fresh < 26h tag).
    let ratio_exceeded = raw.live_bytes >= BLOAT_MIN_LIVE_BYTES
        && (raw.total_bytes as f64) > (raw.live_bytes as f64 * BLOAT_RATIO_WARN);
    if ratio_exceeded && !raw.has_fresh_tag {
        let since = *tracker.bloat_high_since.get_or_insert(now_secs);
        tracker.bloat_high_checks = tracker.bloat_high_checks.saturating_add(1);
        if tracker.bloat_high_checks >= 2 && now_secs.saturating_sub(since) >= BLOAT_SUSTAIN_SECS {
            warnings.push(StorageWarning {
                code: "storage_bloat_ratio".into(),
                severity: "warning".into(),
                message: format!(
                    "Memory storage ({:.2} GB) has stayed above {:.1}x live data ({:.2} GB) for over 2 hours.",
                    raw.total_bytes as f64 / 1e9,
                    BLOAT_RATIO_WARN,
                    raw.live_bytes as f64 / 1e9,
                ),
            });
        }
    } else {
        tracker.bloat_high_since = None;
        tracker.bloat_high_checks = 0;
    }

    // 2b. Un-suppressed scaled hard ceilings (NEVER suppressed by fresh restore tags):
    //     - Total storage exceeds max(10 GB, 5x live data) [or optional DT_STORAGE_HARD_CEILING_GB], OR
    //     - Free disk space drops below max(5 GiB, 2x live data) [or optional DT_STORAGE_FREE_FLOOR_GIB].
    let ceiling_bytes = std::env::var("DT_STORAGE_HARD_CEILING_GB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|&gb| gb > 0.0)
        .map(|gb| (gb * 1e9) as u64)
        .unwrap_or_else(|| {
            ((raw.live_bytes as f64 * HARD_CEILING_RATIO) as u64).max(HARD_CEILING_MIN_BYTES)
        });
    if raw.total_bytes > ceiling_bytes {
        critical = true;
        warnings.push(StorageWarning {
            code: "storage_hard_ceiling".into(),
            severity: "critical".into(),
            message: format!(
                "Memory storage reached {:.2} GB, exceeding the {:.1} GB safety ceiling.",
                raw.total_bytes as f64 / 1e9,
                ceiling_bytes as f64 / 1e9,
            ),
        });
    }
    let free_floor_gib = std::env::var("DT_STORAGE_FREE_FLOOR_GIB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|&g| g > 0.0)
        .unwrap_or_else(|| {
            let live_gib = (raw.live_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            (live_gib * 2.0).max(HARD_FREE_FLOOR_MIN_GIB)
        });
    if let Some(free_gib) = raw.local_free_gib {
        if free_gib < free_floor_gib {
            critical = true;
            warnings.push(StorageWarning {
                code: "low_disk_space".into(),
                severity: "critical".into(),
                message: format!(
                    "Free space on the Memory disk is low ({:.1} GiB remaining; safety floor is {:.1} GiB).",
                    free_gib, free_floor_gib,
                ),
            });
        }
    }

    // 3. Catalog registration parity (tables with lance/*/_versions/ missing from catalog).
    if !raw.missing_from_catalog.is_empty() {
        warnings.push(StorageWarning {
            code: "catalog_parity_mismatch".into(),
            severity: "warning".into(),
            message: format!(
                "{} Memory table(s) on disk are missing from the storage catalog: {}",
                raw.missing_from_catalog.len(),
                raw.missing_from_catalog.join(", ")
            ),
        });
    }

    // 4. SeaweedFS unvacuumed garbage (> 10 GB total OR any volume > 30%) sustained > 24h.
    let garbage_high = raw
        .seaweedfs_garbage_bytes
        .is_some_and(|b| b > SEAWEEDFS_GARBAGE_BYTES_WARN)
        || raw
            .seaweedfs_max_volume_garbage_pct
            .is_some_and(|p| p > SEAWEEDFS_VOLUME_GARBAGE_PCT_WARN);
    if garbage_high {
        let since = *tracker.garbage_high_since.get_or_insert(now_secs);
        if now_secs.saturating_sub(since) >= SEAWEEDFS_GARBAGE_SUSTAIN_SECS {
            warnings.push(StorageWarning {
                code: "seaweedfs_garbage_backlog".into(),
                severity: "warning".into(),
                message: format!(
                    "Storage vacuum backlog has persisted over 24h ({:.2} GB garbage, max volume {:.1}%).",
                    raw.seaweedfs_garbage_bytes.unwrap_or(0) as f64 / 1e9,
                    raw.seaweedfs_max_volume_garbage_pct.unwrap_or(0.0),
                ),
            });
        }
    } else {
        tracker.garbage_high_since = None;
    }

    let status = if critical {
        "critical"
    } else if !warnings.is_empty() {
        "warning"
    } else {
        "ok"
    };

    StorageHealthReport {
        status: status.into(),
        checked_at_unix: now_secs,
        total_bytes: raw.total_bytes,
        live_bytes: raw.live_bytes,
        bloat_ratio,
        table_count: raw.table_count,
        stale_tags: raw.stale_tags.clone(),
        has_fresh_tag: raw.has_fresh_tag,
        missing_from_catalog: raw.missing_from_catalog.clone(),
        local_free_gib: raw.local_free_gib,
        seaweedfs_garbage_bytes: raw.seaweedfs_garbage_bytes,
        seaweedfs_max_volume_garbage_pct: raw.seaweedfs_max_volume_garbage_pct,
        warnings,
        error: None,
    }
}

/// Verify `url` targets a strictly loopback HTTP host before issuing a local probe.
fn is_loopback_http_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    if parsed.scheme() != "http" {
        return false;
    }
    matches!(
        parsed.host_str(),
        Some("127.0.0.1") | Some("::1") | Some("[::1]") | Some("localhost")
    )
}

/// Optional read-only loopback SeaweedFS master volume garbage probe (`GET <master>/vol/status`).
/// Enforces loopback host, `.no_proxy()`, no redirects, 3s timeout, and 2 MiB body cap.
async fn probe_seaweedfs_garbage(master_url: &str) -> Option<(u64, f64)> {
    if !is_loopback_http_url(master_url) {
        return None;
    }
    let url = format!("{}/vol/status", master_url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()?;
    let resp = client.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    if resp.content_length().is_some_and(|n| n as usize > SEAWEEDFS_MASTER_MAX_BYTES) {
        return None;
    }
    let bytes = resp.bytes().await.ok()?;
    if bytes.len() > SEAWEEDFS_MASTER_MAX_BYTES {
        return None;
    }
    let body: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let mut total_garbage: u64 = 0;
    let mut max_pct: f64 = 0.0;
    let mut saw_any = false;

    fn walk_volumes(v: &serde_json::Value, total: &mut u64, max_pct: &mut f64, saw: &mut bool) {
        match v {
            serde_json::Value::Object(map) => {
                if let (Some(sz), Some(del)) = (
                    map.get("Size").and_then(|x| x.as_u64()),
                    map.get("DeletedByteCount").and_then(|x| x.as_u64()),
                ) {
                    *saw = true;
                    *total = total.saturating_add(del);
                    if sz > 0 {
                        let pct = (del as f64 / sz as f64) * 100.0;
                        if pct > *max_pct {
                            *max_pct = pct;
                        }
                    }
                }
                for child in map.values() {
                    walk_volumes(child, total, max_pct, saw);
                }
            }
            serde_json::Value::Array(arr) => {
                for child in arr {
                    walk_volumes(child, total, max_pct, saw);
                }
            }
            _ => {}
        }
    }

    walk_volumes(&body, &mut total_garbage, &mut max_pct, &mut saw_any);
    saw_any.then_some((total_garbage, (max_pct * 10.0).round() / 10.0))
}

/// Collect a read-only storage health snapshot in ONE paginated S3 listing pass plus active dataset
/// manifest reads (zero per-object S3 `HEAD` calls).
pub async fn collect_storage_health(
    store: &Store,
    local_free_gib: Option<f64>,
    seaweedfs_master: Option<&str>,
) -> Result<StorageHealthRaw, Error> {
    let cfg = store.config();
    let s3 = AmazonS3Builder::new()
        .with_endpoint(&cfg.endpoint)
        .with_bucket_name(&cfg.bucket)
        .with_access_key_id(&cfg.access_key)
        .with_secret_access_key(&cfg.secret_key)
        .with_region(&cfg.region)
        .with_allow_http(cfg.allow_http)
        .with_virtual_hosted_style_request(false)
        .build()
        .map_err(|e| Error::Store(format!("storage health S3 client: {e}")))?;

    let ns = cfg.namespace.trim_matches('/');
    let prefix = ObjectPath::parse(ns).map_err(|e| Error::Store(format!("namespace prefix {ns}: {e}")))?;
    let now_secs = unix_now_secs();

    let mut total_bytes: u64 = 0;
    let mut disk_tables: BTreeSet<String> = BTreeSet::new();
    // Per table -> relative path under `<table>/` -> size in bytes.
    let mut files_by_table: BTreeMap<String, HashMap<String, u64>> = BTreeMap::new();
    // (table, tag_name) -> oldest observed mtime.
    let mut tags_seen: BTreeMap<(String, String), i64> = BTreeMap::new();

    let mut listing = s3.list(Some(&prefix));
    while let Some(meta) = listing
        .try_next()
        .await
        .map_err(|e| Error::Store(format!("storage health list {ns}: {e}")))?
    {
        let loc = meta.location.as_ref();
        let Some(after_ns) = loc.strip_prefix(&format!("{ns}/")) else {
            continue;
        };
        let Some((table, rel)) = after_ns.split_once('/') else {
            continue;
        };
        total_bytes = total_bytes.saturating_add(meta.size);
        if rel.starts_with("_versions/") {
            disk_tables.insert(table.to_string());
        } else if let Some(rest) = rel.strip_prefix("_refs/tags/") {
            let tag = rest.split('/').next().unwrap_or(rest).trim_end_matches(".json");
            if !tag.is_empty() {
                let mtime = meta.last_modified.timestamp();
                tags_seen
                    .entry((table.to_string(), tag.to_string()))
                    .and_modify(|cur| *cur = (*cur).min(mtime))
                    .or_insert(mtime);
            }
        }
        files_by_table
            .entry(table.to_string())
            .or_default()
            .insert(rel.to_string(), meta.size);
    }

    // Evaluate tag ages.
    let mut stale_tags = Vec::new();
    let mut has_fresh_tag = false;
    for ((table, tag), mtime) in tags_seen {
        let age_hours = now_secs.saturating_sub(mtime).max(0) as u64 / 3600;
        if age_hours <= STALE_TAG_MAX_HOURS {
            has_fresh_tag = true;
        } else if !tag.starts_with("keep-") {
            stale_tags.push(StaleTag { table, tag, age_hours });
        }
    }

    // Compute live latest-version bytes by matching active manifest data/deletion/index references
    // against the already-fetched listing map (zero extra S3 HEAD calls).
    let mut live_bytes: u64 = 0;
    for table in &disk_tables {
        let Some(table_files) = files_by_table.get(table) else {
            continue;
        };
        let Ok(tbl) = store.open_write(table).await else {
            continue;
        };
        let Some(native) = tbl.dataset() else {
            continue;
        };
        let Ok(ds) = native.get().await else {
            continue;
        };
        let mut referenced_rel: HashSet<String> = HashSet::new();
        for frag in ds.get_fragments() {
            let m = frag.metadata();
            for df in &m.files {
                let rel = format!("data/{}", df.path.trim_start_matches("data/"));
                referenced_rel.insert(rel);
            }
            if let Some(del) = &m.deletion_file {
                let rel = format!(
                    "_deletions/{}-{}-{}.{}",
                    m.id,
                    del.read_version,
                    del.id,
                    del.file_type.suffix()
                );
                referenced_rel.insert(rel);
            }
        }
        for rel in &referenced_rel {
            if let Some(&sz) = table_files.get(rel) {
                live_bytes = live_bytes.saturating_add(sz);
            }
        }
        if let Ok(indices) = ds.load_indices().await {
            let active_uuids: HashSet<String> = indices.iter().map(|ix| ix.uuid.to_string()).collect();
            for (rel, &sz) in table_files {
                if let Some(rest) = rel.strip_prefix("_indices/") {
                    if let Some(uuid) = rest.split('/').next() {
                        if active_uuids.contains(uuid) {
                            live_bytes = live_bytes.saturating_add(sz);
                        }
                    }
                }
            }
        }
    }

    // Catalog parity check scoped strictly to `<namespace>/*/_versions/` datasets.
    let missing_from_catalog = if store.is_table_bucket() {
        let cat_tables: HashSet<String> = buckets::catalog_list_tables(cfg, &cfg.bucket, ns)
            .await
            .unwrap_or_default()
            .into_iter()
            .collect();
        disk_tables
            .iter()
            .filter(|t| !cat_tables.contains(*t))
            .cloned()
            .collect()
    } else {
        Vec::new()
    };

    let (seaweedfs_garbage_bytes, seaweedfs_max_volume_garbage_pct) = match seaweedfs_master {
        Some(url) if !url.trim().is_empty() => match probe_seaweedfs_garbage(url).await {
            Some((b, pct)) => (Some(b), Some(pct)),
            None => (None, None),
        },
        _ => (None, None),
    };

    Ok(StorageHealthRaw {
        total_bytes,
        live_bytes,
        table_count: disk_tables.len(),
        stale_tags,
        has_fresh_tag,
        missing_from_catalog,
        local_free_gib,
        seaweedfs_garbage_bytes,
        seaweedfs_max_volume_garbage_pct,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloat_alarm_requires_sustained_2h_and_is_suppressed_by_fresh_tag_but_hard_ceiling_is_never_suppressed() {
        let mut tracker = StorageHealthTracker::default();
        let t0 = 1_700_000_000;

        // Bloat ratio 3.0x (> 2.5x) on check 1: not yet sustained.
        let mut raw = StorageHealthRaw {
            total_bytes: 3_000_000_000,
            live_bytes: 1_000_000_000,
            table_count: 16,
            local_free_gib: Some(200.0),
            ..Default::default()
        };
        let r1 = evaluate_storage_health(&raw, &mut tracker, t0);
        assert_eq!(r1.status, "ok");
        assert!(r1.warnings.is_empty());

        // Check 2 after 2 hours: bloat warning fires!
        let r2 = evaluate_storage_health(&raw, &mut tracker, t0 + BLOAT_SUSTAIN_SECS);
        assert_eq!(r2.status, "warning");
        assert!(r2.warnings.iter().any(|w| w.code == "storage_bloat_ratio"));

        // Fresh restore tag (< 26h) suppresses ratio warning...
        raw.has_fresh_tag = true;
        let r3 = evaluate_storage_health(&raw, &mut tracker, t0 + BLOAT_SUSTAIN_SECS + 60);
        assert_eq!(r3.status, "ok");

        // ...but NEVER suppresses scaled hard ceiling (> max(10 GB, 5x live) or < max(5 GiB, 2x live) free)!
        raw.total_bytes = 12_000_000_000;
        raw.local_free_gib = Some(3.0);
        let r4 = evaluate_storage_health(&raw, &mut tracker, t0 + BLOAT_SUSTAIN_SECS + 120);
        assert_eq!(r4.status, "critical");
        assert!(r4.warnings.iter().any(|w| w.code == "storage_hard_ceiling"));
        assert!(r4.warnings.iter().any(|w| w.code == "low_disk_space"));

        // Healthy large store (35 GB live, 36 GB total, 80 GiB free) is NOT falsely flagged critical!
        let large_healthy = StorageHealthRaw {
            total_bytes: 36_000_000_000,
            live_bytes: 35_000_000_000,
            table_count: 16,
            local_free_gib: Some(80.0),
            ..Default::default()
        };
        let mut t2 = StorageHealthTracker::default();
        let r5 = evaluate_storage_health(&large_healthy, &mut t2, t0);
        assert_eq!(r5.status, "ok", "healthy large store must not false-alarm: {r5:?}");

        // Small laptop with tiny 0.5 GB store and 12 GiB free is NOT falsely flagged critical!
        let small_laptop = StorageHealthRaw {
            total_bytes: 600_000_000,
            live_bytes: 500_000_000,
            table_count: 16,
            local_free_gib: Some(12.0),
            ..Default::default()
        };
        let r6 = evaluate_storage_health(&small_laptop, &mut t2, t0);
        assert_eq!(r6.status, "ok", "small laptop with 12 GiB free must not false-alarm: {r6:?}");

        // Loopback master guard rejects remote/non-http URLs.
        assert!(is_loopback_http_url("http://127.0.0.1:9333"));
        assert!(is_loopback_http_url("http://localhost:9333"));
        assert!(!is_loopback_http_url("http://192.168.1.50:9333"));
        assert!(!is_loopback_http_url("https://127.0.0.1:9333"));
    }

    #[test]
    fn stale_tag_catalog_parity_and_sustained_seaweedfs_garbage_alarms_fire_accurately() {
        let mut tracker = StorageHealthTracker::default();
        let t0 = 1_700_000_000;

        let raw = StorageHealthRaw {
            total_bytes: 5_000_000_000,
            live_bytes: 4_000_000_000,
            table_count: 16,
            stale_tags: vec![StaleTag {
                table: "node_embedding".into(),
                tag: "spike-20261224".into(),
                age_hours: 30,
            }],
            missing_from_catalog: vec!["node_embedding".into()],
            local_free_gib: Some(120.0),
            seaweedfs_garbage_bytes: Some(12_000_000_000),
            seaweedfs_max_volume_garbage_pct: Some(35.0),
            ..Default::default()
        };

        // At t0: stale_tag + catalog_parity fire immediately; seaweedfs_garbage waits 24h.
        let r1 = evaluate_storage_health(&raw, &mut tracker, t0);
        assert_eq!(r1.status, "warning");
        assert!(r1.warnings.iter().any(|w| w.code == "stale_restore_tag"));
        assert!(r1.warnings.iter().any(|w| w.code == "catalog_parity_mismatch"));
        assert!(!r1.warnings.iter().any(|w| w.code == "seaweedfs_garbage_backlog"));

        // After 24h sustained garbage: seaweedfs_garbage_backlog fires cleanly.
        let r2 = evaluate_storage_health(&raw, &mut tracker, t0 + SEAWEEDFS_GARBAGE_SUSTAIN_SECS);
        assert!(r2.warnings.iter().any(|w| w.code == "seaweedfs_garbage_backlog"));
    }
}
