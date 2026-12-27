//! The typed writes. Four of them here, and the `session_stats` writes in `stats.rs`: the service writes `raw` rows for the sessions a
//! writer posts, deletes a session's tail when a transcript diverged, keeps the `jobs` table, and
//! puts one `assets` row behind the asset door.
//!
//! The three row writes go through one path — JSON rows decoded against the table's own Arrow
//! schema, then a merge-insert on `id` — so a replay lands the same rows, and no caller ever builds
//! a batch. The asset write is the one exception, and says why in its own words: a blob does not go
//! through JSON. Each returns the table's version after the write, which the service logs
//! (section 9).

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use futures::TryStreamExt;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{sql_str, store_err, Error, JobRow, RawRow, Store, HOME_TABLES};

/// Maximum orphaned files deleted from a single table during one maintenance pass.
pub const ORPHAN_DELETE_CAP: usize = 1_000;
/// Maximum candidate files requested from read-only `CleanupOperation::explain()`.
const ORPHAN_EXPLAIN_LIMIT: usize = 20_000;
/// Clock-skew safety tripwire: abort orphan sweep if any object mtime lies more than 5 minutes in the future.
pub const ORPHAN_CLOCK_SKEW_MAX_SECS: i64 = 300;
/// Default minimum file age (hours) before an unreferenced orphan file may be deleted.
pub const ORPHAN_MIN_AGE_HOURS: i64 = 24;
/// Minimum file age (hours) for transient staging tables (`hot_buffer`, `edge_removals`). Never `0h`.
pub const ORPHAN_TRANSIENT_MIN_AGE_HOURS: i64 = 6;
/// Minimum monotonic time (seconds) a candidate must remain unreferenced and unchanged across two
/// passes before deletion (defeats laptop-suspend and forward-wall-clock-step races).
pub const ORPHAN_CONFIRM_MONOTONIC_SECS: u64 = 600;
/// Extended monotonic confirmation window (1 hour) required after a wall-clock jump is detected.
pub const ORPHAN_POST_JUMP_CONFIRM_SECS: u64 = 3600;
/// Maximum tolerated divergence (seconds) between wall-clock delta and monotonic delta between passes;
/// larger forward jumps indicate suspend/resume or NTP step and postpone deletion for one pass.
pub const ORPHAN_WALL_JUMP_MAX_SECS: i64 = 900;

/// One unreferenced candidate sighted on an earlier pass, waiting for monotonic confirmation.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SightedCandidate {
    size: u64,
    mtime: i64,
    first_seen_mono: Instant,
    required_confirm_secs: u64,
}

/// Per-table two-pass monotonic confirmation ledger for safe aged-orphan deletion.
#[derive(Clone, Debug, Default)]
pub struct OrphanSweepLedger {
    last_pass: Option<(Instant, i64)>,
    candidates: HashMap<String, SightedCandidate>,
}

static ORPHAN_LEDGERS: LazyLock<Mutex<HashMap<String, OrphanSweepLedger>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Summary of one safe aged-orphan sweep on a Lance table.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrphanSweepReport {
    pub files_removed: u64,
    pub bytes_removed: u64,
    pub candidates_seen: u64,
    pub skipped_fresh: u64,
    pub deferred_confirm: u64,
    pub capped: bool,
    pub clock_skew_aborted: bool,
    pub wall_jump_deferred: bool,
}

/// Refuse to prune any [`HOME_TABLES`] entry whose `flush_log` pinned version trails `current_version`.
pub(crate) fn check_home_prune_pin(
    table: &str,
    pin: Option<&crate::StoreVersion>,
    current_version: u64,
) -> Result<(), Error> {
    if !HOME_TABLES.contains(&table) {
        return Ok(());
    }
    if let Some(pinned_v) = pin.and_then(|p| p.0.get(table).copied()) {
        if pinned_v < current_version {
            return Err(Error::Store(format!(
                "{table}: refusing prune_history because flush_log pin ({pinned_v}) trails current version ({current_version})"
            )));
        }
    }
    Ok(())
}
fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Derive the `object_store::path::Path` prefix for a Lance dataset URI (works for both `s3://` and `file://`).
pub(crate) fn dataset_object_prefix(uri: &str) -> Result<ObjectPath, Error> {
    let url = lance_io::object_store::uri_to_url(uri)
        .map_err(|e| Error::Store(format!("dataset uri {uri}: {e}")))?;
    let trimmed = url.path().trim_matches('/');
    if trimmed.is_empty() {
        Ok(ObjectPath::default())
    } else {
        ObjectPath::parse(trimmed).map_err(|e| Error::Store(format!("dataset prefix {trimmed}: {e}")))
    }
}

/// Safe aged-orphan sweep on an already-open LanceDB table:
/// - Calls read-only `CleanupOperation::explain()` with `before_version: Some(0)` so 100% of retained
///   manifests, tags, and branches are preserved.
/// - Lists objects under the table prefix in ONE paginated `object_store::list` pass.
/// - Aborts with `0` deletions if any object mtime exceeds `now + 5 minutes` (clock-skew tripwire).
/// - Deletes ONLY unverified non-manifest candidate files (`data/`, `_indices/`, `_deletions/`,
///   `_transactions/`, temporary manifests) whose object-store mtime is at least `min_age_hours` old
///   (hard minimum `>= 6h`, never `0h`), capped at `max_deletes.min(ORPHAN_DELETE_CAP)` per pass.
pub async fn sweep_aged_orphans_on(
    tbl: &lancedb::Table,
    table: &str,
    min_age_hours: i64,
    max_deletes: usize,
) -> Result<OrphanSweepReport, Error> {
    let ledger_key = match tbl.dataset() {
        Some(w) => w
            .get()
            .await
            .ok()
            .map(|d| d.uri().to_string())
            .unwrap_or_else(|| table.to_string()),
        None => table.to_string(),
    };
    let mut ledger = {
        let map = ORPHAN_LEDGERS.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&ledger_key).cloned().unwrap_or_default()
    };
    let res = sweep_aged_orphans_at(
        tbl,
        table,
        min_age_hours,
        max_deletes,
        unix_now_secs(),
        Instant::now(),
        ORPHAN_CONFIRM_MONOTONIC_SECS,
        Some(&mut ledger),
    )
    .await;
    if res.is_ok() {
        let mut map = ORPHAN_LEDGERS.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(ledger_key, ledger);
    }
    res
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn sweep_aged_orphans_at(
    tbl: &lancedb::Table,
    table: &str,
    min_age_hours: i64,
    max_deletes: usize,
    now_secs: i64,
    now_mono: Instant,
    confirm_mono_secs: u64,
    ledger: Option<&mut OrphanSweepLedger>,
) -> Result<OrphanSweepReport, Error> {
    if min_age_hours < ORPHAN_TRANSIENT_MIN_AGE_HOURS {
        return Err(Error::Config(format!(
            "{table}: orphan sweep min_age_hours={min_age_hours} is below the {ORPHAN_TRANSIENT_MIN_AGE_HOURS}h safety floor"
        )));
    }
    let cap = max_deletes.min(ORPHAN_DELETE_CAP);
    let ds = tbl
        .dataset()
        .ok_or_else(|| Error::Store(format!("{table}: not a native Lance table")))?
        .get()
        .await
        .map_err(|e| Error::Store(format!("{table}: opening dataset for orphan sweep: {e}")))?;

    let policy = lance::dataset::cleanup::CleanupPolicy {
        before_timestamp: None,
        before_version: Some(0),
        delete_unverified: true,
        error_if_tagged_old_versions: false,
        clean_referenced_branches: false,
        delete_rate_limit: None,
    };
    let explanation = ds
        .cleanup(policy)
        .with_max_candidate_files(ORPHAN_EXPLAIN_LIMIT)
        .explain()
        .await
        .map_err(|e| Error::Store(format!("{table}: cleanup explain: {e}")))?;

    let unverified_candidates: Vec<_> = explanation
        .candidate_files
        .into_iter()
        .filter(|c| c.unverified && c.kind != lance::dataset::cleanup::CleanupFileKind::Manifest)
        .collect();

    let mut report = OrphanSweepReport {
        candidates_seen: unverified_candidates.len() as u64,
        ..Default::default()
    };
    if unverified_candidates.is_empty() || cap == 0 {
        if let Some(led) = ledger {
            led.candidates.clear();
            led.last_pass = Some((now_mono, now_secs));
        }
        return Ok(report);
    }

    let lance_store = ds
        .object_store(None)
        .await
        .map_err(|e| Error::Store(format!("{table}: dataset object store: {e}")))?;
    let prefix = dataset_object_prefix(ds.uri())?;

    // Single paginated listing pass across the entire table prefix.
    let mut listing = lance_store.inner.list(Some(&prefix));
    let mut meta_by_path: HashMap<ObjectPath, (i64, u64)> = HashMap::new();
    while let Some(meta) = listing
        .try_next()
        .await
        .map_err(|e| Error::Store(format!("{table}: listing table objects: {e}")))?
    {
        let mtime = meta.last_modified.timestamp();
        if mtime > now_secs + ORPHAN_CLOCK_SKEW_MAX_SECS {
            report.clock_skew_aborted = true;
            return Ok(report);
        }
        meta_by_path.insert(meta.location, (mtime, meta.size));
    }

    // Two-pass monotonic wall-jump guard: if wall-clock jumped much further than
    // monotonic time since the previous pass (laptop suspend/resume or NTP forward step), refresh
    // sightings with an extended 1-hour confirmation window and skip deletion for this pass.
    let mut wall_jumped = false;
    if let Some(led) = ledger.as_deref() {
        if let Some((prev_mono, prev_wall)) = led.last_pass {
            let mono_delta = now_mono.saturating_duration_since(prev_mono).as_secs() as i64;
            let wall_delta = now_secs.saturating_sub(prev_wall);
            if (wall_delta - mono_delta).abs() > ORPHAN_WALL_JUMP_MAX_SECS {
                wall_jumped = true;
                report.wall_jump_deferred = true;
            }
        }
    }

    let cutoff_secs = now_secs - min_age_hours.saturating_mul(3600);
    let mut next_ledger: HashMap<String, SightedCandidate> = HashMap::new();
    let mut to_delete: Vec<(ObjectPath, u64)> = Vec::new();
    for cand in unverified_candidates {
        let Ok(obj_path) = ObjectPath::parse(&cand.path) else {
            continue;
        };
        let Some(&(mtime, size)) = meta_by_path.get(&obj_path) else {
            continue;
        };
        if mtime > cutoff_secs {
            report.skipped_fresh += 1;
            continue;
        }
        if let Some(led) = ledger.as_deref() {
            let key = obj_path.to_string();
            let confirmed = !wall_jumped
                && led.candidates.get(&key).is_some_and(|prev| {
                    let req = prev.required_confirm_secs.max(confirm_mono_secs);
                    prev.size == size
                        && prev.mtime == mtime
                        && now_mono.saturating_duration_since(prev.first_seen_mono).as_secs() >= req
                });
            if confirmed {
                to_delete.push((obj_path, size));
            } else {
                let (first_seen, req_secs) = if wall_jumped {
                    (now_mono, confirm_mono_secs.max(ORPHAN_POST_JUMP_CONFIRM_SECS))
                } else {
                    led.candidates
                        .get(&key)
                        .filter(|p| p.size == size && p.mtime == mtime)
                        .map(|p| (p.first_seen_mono, p.required_confirm_secs))
                        .unwrap_or((now_mono, confirm_mono_secs))
                };
                next_ledger.insert(
                    key,
                    SightedCandidate {
                        size,
                        mtime,
                        first_seen_mono: first_seen,
                        required_confirm_secs: req_secs,
                    },
                );
                report.deferred_confirm += 1;
            }
        } else {
            to_delete.push((obj_path, size));
        }
    }

    if to_delete.len() > cap {
        report.capped = true;
        // Retain overflow confirmed candidates in next_ledger so the next pass deletes them right away.
        if ledger.is_some() {
            let backdated = now_mono
                .checked_sub(std::time::Duration::from_secs(confirm_mono_secs))
                .unwrap_or(now_mono);
            for (path, size) in &to_delete[cap..] {
                let mtime = meta_by_path.get(path).map(|&(m, _)| m).unwrap_or(0);
                next_ledger.insert(
                    path.to_string(),
                    SightedCandidate {
                        size: *size,
                        mtime,
                        first_seen_mono: backdated,
                        required_confirm_secs: confirm_mono_secs,
                    },
                );
            }
        }
        to_delete.truncate(cap);
    }

    for (path, size) in to_delete {
        match lance_store.inner.delete(&path).await {
            Ok(()) => {
                report.files_removed += 1;
                report.bytes_removed += size;
            }
            Err(object_store::Error::NotFound { .. }) => {}
            Err(e) => {
                return Err(Error::Store(format!("{table}: deleting aged orphan {path}: {e}")));
            }
        }
    }

    if let Some(led) = ledger {
        led.candidates = next_ledger;
        led.last_pass = Some((now_mono, now_secs));
    }

    Ok(report)
}

impl Store {
    /// Upsert `raw` rows on `id`: the same rows twice change nothing.
    ///
    /// Returns `(rows written, the table's version after)`.
    pub async fn upsert_raw(&self, rows: &[RawRow]) -> Result<(usize, u64), Error> {
        self.upsert("raw", rows).await
    }

    /// Delete a session's messages from `seq >= from`: the truncate half of truncate-and-rewrite.
    ///
    /// Returns the table's version after.
    pub async fn delete_raw_from(&self, session: &str, from: usize) -> Result<u64, Error> {
        let tbl = self.open_write("raw").await?;
        let predicate = format!("session = {} AND seq >= {}", sql_str(session)?, from);
        tbl.delete(predicate.as_str()).await.map_err(store_err)?;
        tbl.version().await.map_err(store_err)
    }

    /// Remove one `assets` row by content address. Not a door of its own: the service has no
    /// delete endpoint, and this exists so the asset test can start and end with the copy as it
    /// found it, rather than leaving a 30 MB row behind on every run.
    ///
    /// Returns the table's version after.
    pub async fn delete_asset(&self, sha256: &str) -> Result<u64, Error> {
        let tbl = self.open_write("assets").await?;
        let predicate = format!("sha256 = {}", sql_str(sha256)?);
        tbl.delete(predicate.as_str()).await.map_err(store_err)?;
        tbl.version().await.map_err(store_err)
    }

    /// Write one `jobs` row: the queue's only write, three times per job at most.
    pub async fn write_job(&self, job: &JobRow) -> Result<u64, Error> {
        Ok(self.upsert("jobs", std::slice::from_ref(job)).await?.1)
    }

    /// Drops table versions older than `keep_hours` along with verified unreferenced files so tables
    /// do not accumulate historical manifests. Tagged versions (restore points) are preserved and
    /// `delete_unverified` is ALWAYS `false` (aged orphans are swept separately by
    /// [`Store::sweep_aged_orphans`]).
    ///
    /// Pin safety: on a table-bucket store, refuses to prune any [`HOME_TABLES`] entry whose
    /// `flush_log` pinned version trails the table's current version (preventing live pinned reads
    /// from losing their checked-out manifest). Returns `(versions_removed, bytes_removed)`.
    pub async fn prune_history(&self, table: &str, keep_hours: i64) -> Result<(u64, u64), Error> {
        let tbl = self.open_write(table).await?;
        if self.is_table_bucket() && HOME_TABLES.contains(&table) {
            let pin = crate::last_flush(self).await?;
            let current_v = tbl.version().await.map_err(store_err)?;
            check_home_prune_pin(table, pin.as_ref(), current_v)?;
        }
        let stats = tbl
            .optimize(lancedb::table::OptimizeAction::Prune {
                older_than: Some(lancedb::table::Duration::hours(keep_hours)),
                delete_unverified: Some(false),
                error_if_tagged_old_versions: Some(false),
            })
            .await
            .map_err(|e| Error::Store(format!("{table}: pruning its history: {e}")))?;
        Ok(stats.prune.map(|p| (p.old_versions, p.bytes_removed)).unwrap_or((0, 0)))
    }

    /// Safely sweeps unreferenced orphan files on `table` older than `min_age_hours` (`>= 6h`, never `0h`),
    /// capped at [`ORPHAN_DELETE_CAP`] files per pass.
    pub async fn sweep_aged_orphans(&self, table: &str, min_age_hours: i64) -> Result<OrphanSweepReport, Error> {
        let tbl = self.open_write(table).await?;
        sweep_aged_orphans_on(&tbl, table, min_age_hours, ORPHAN_DELETE_CAP).await
    }

    /// Writes many `jobs` rows in a single batch commit (one table version and one fragment instead
    /// of one version per row).
    pub async fn write_jobs(&self, jobs: &[JobRow]) -> Result<u64, Error> {
        Ok(self.upsert("jobs", jobs).await?.1)
    }

    /// Write one legacy inline `assets` row: [`Store::upsert_assets`] with one asset.
    ///
    /// Returns the table's version after the write.
    pub async fn upsert_asset(&self, sha256: &str, kind: &str, mime: &str, data: &[u8]) -> Result<u64, Error> {
        Ok(self
            .upsert_assets(&[NewAsset { sha256, kind, mime, data, byte_len: data.len(), s3_key: None }])
            .await?
            .1)
    }

    /// Writes many `assets` rows in a single batch commit under their content-addressed `sha256`
    /// keys. Duplicate hashes within the batch are deduplicated and existing hashes are skipped
    /// (insert-only merge on `sha256`), keeping table version churn low for batched attachment saves.
    ///
    /// This is the one write that does **not** go through JSON. A 30 MB blob base64'd into a
    /// `serde_json::Value` and decoded back would cost three copies of it; the batch is built
    /// straight against the table's own schema instead, whichever binary and text widths it uses.
    ///
    /// Returns (rows given after removing repeats, the table's version after). Nothing given: no write.
    pub async fn upsert_assets(&self, assets: &[NewAsset<'_>]) -> Result<(usize, u64), Error> {
        use std::sync::Arc;

        use arrow_array::{
            ArrayRef, BinaryArray, BinaryViewArray, Int32Array, Int64Array, LargeBinaryArray,
            LargeStringArray, StringArray,
        };
        use arrow_schema::DataType;

        let tbl = self.open_write("assets").await?;
        let mut seen = std::collections::HashSet::new();
        let assets: Vec<&NewAsset> = assets.iter().filter(|a| seen.insert(a.sha256)).collect();
        if assets.is_empty() {
            return Ok((0, tbl.version().await.map_err(store_err)?));
        }
        let schema = tbl.schema().await.map_err(store_err)?;

        let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
        for field in schema.fields() {
            let text = |get: &dyn Fn(&NewAsset) -> String| -> Result<ArrayRef, Error> {
                let vals: Vec<String> = assets.iter().map(|a| get(a)).collect();
                match field.data_type() {
                    DataType::Utf8 => Ok(Arc::new(StringArray::from(vals))),
                    DataType::LargeUtf8 => Ok(Arc::new(LargeStringArray::from(vals))),
                    other => Err(Error::Store(format!("assets.{} is {other}, not text", field.name()))),
                }
            };
            let column: ArrayRef = match field.name().as_str() {
                "sha256" => text(&|a| a.sha256.to_string())?,
                "kind" => text(&|a| a.kind.to_string())?,
                "mime" => text(&|a| a.mime.to_string())?,
                "data" => {
                    // Pre-migration tables keep non-nullable `data: Binary`: S3-backed rows write
                    // 0-byte `b""` (zero 32-bit offset growth) while `s3_key` points to S3.
                    let bytes = assets.iter().map(|a| a.data);
                    match field.data_type() {
                        DataType::Binary => Arc::new(BinaryArray::from_iter_values(bytes)),
                        DataType::LargeBinary => Arc::new(LargeBinaryArray::from_iter_values(bytes)),
                        DataType::BinaryView => Arc::new(BinaryViewArray::from_iter_values(bytes)),
                        other => return Err(Error::Store(format!("assets.data is {other}, not bytes"))),
                    }
                }
                "byte_len" => match field.data_type() {
                    DataType::Int64 => Arc::new(Int64Array::from_iter_values(assets.iter().map(|a| a.byte_len as i64))),
                    DataType::Int32 => Arc::new(Int32Array::from_iter_values(assets.iter().map(|a| a.byte_len as i32))),
                    other => return Err(Error::Store(format!("assets.byte_len is {other}, not an int"))),
                },
                "s3_key" => match field.data_type() {
                    DataType::Utf8 => Arc::new(StringArray::from(assets.iter().map(|a| a.s3_key).collect::<Vec<_>>())),
                    DataType::LargeUtf8 => {
                        Arc::new(LargeStringArray::from(assets.iter().map(|a| a.s3_key).collect::<Vec<_>>()))
                    }
                    other => return Err(Error::Store(format!("assets.s3_key is {other}, not text"))),
                },
                other => {
                    return Err(Error::Store(format!("assets has a column this door does not know: {other}")))
                }
            };
            columns.push(column);
        }

        let batch = RecordBatch::try_new(schema.clone(), columns).map_err(store_err)?;
        let reader: Box<dyn RecordBatchReader + Send> =
            Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema));
        let mut merge = tbl.merge_insert(&["sha256"]);
        merge.when_not_matched_insert_all();
        merge.execute(reader).await.map_err(store_err)?;

        Ok((assets.len(), tbl.version().await.map_err(store_err)?))
    }

    /// The one write path: JSON rows decoded against the table's schema, merge-inserted on `id`.
    async fn upsert<T: Serialize>(&self, table: &str, rows: &[T]) -> Result<(usize, u64), Error> {
        self.upsert_on(table, "id", rows).await
    }

    /// The same path, merge-inserted on a key column of the caller's choosing.
    pub(crate) async fn upsert_on<T: Serialize>(
        &self,
        table: &str,
        key: &str,
        rows: &[T],
    ) -> Result<(usize, u64), Error> {
        if rows.is_empty() {
            let tbl = self.open_write(table).await?;
            return Ok((0, tbl.version().await.map_err(store_err)?));
        }
        let tbl = self.open_write(table).await?;
        let schema = tbl.schema().await.map_err(store_err)?;

        // Only the columns the table has, in the table's own order and types.
        let values: Vec<Value> = rows
            .iter()
            .map(|r| serde_json::to_value(r).map_err(store_err))
            .collect::<Result<_, Error>>()?;

        let mut decoder = arrow_json::ReaderBuilder::new(schema.clone())
            .build_decoder()
            .map_err(store_err)?;
        decoder.serialize(&values).map_err(store_err)?;
        let batch: RecordBatch = decoder
            .flush()
            .map_err(store_err)?
            .ok_or_else(|| Error::Store(format!("{table}: nothing to write")))?;
        let n = batch.num_rows();

        let reader: Box<dyn RecordBatchReader + Send> =
            Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema));
        let mut merge = tbl.merge_insert(&[key]);
        merge.when_matched_update_all(None).when_not_matched_insert_all();
        merge.execute(reader).await.map_err(store_err)?;

        let version = tbl.version().await.map_err(store_err)?;
        Ok((n, version))
    }
}

/// One asset to write: content address, metadata, optional inline bytes, real byte length,
/// and optional bucket-relative S3 key (`assets/<sha256>`).
#[derive(Clone, Copy, Debug)]
pub struct NewAsset<'a> {
    pub sha256: &'a str,
    pub kind: &'a str,
    pub mime: &'a str,
    /// Inline bytes for legacy flag-OFF writes; empty (`b""`) for S3-backed rows.
    pub data: &'a [u8],
    /// True byte length of the asset (even when `data` is empty because bytes live in S3).
    pub byte_len: usize,
    /// Bucket-relative S3 key (`Some("assets/<sha256>")`) for S3-backed rows; `None` for legacy inline rows.
    pub s3_key: Option<&'a str>,
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    use arrow_array::StringArray;
    use arrow_schema::{DataType, Field, Schema};
    use lancedb::index::scalar::BTreeIndexBuilder;
    use lancedb::index::Index;

    use super::*;

    fn set_age_secs(path: &Path, now_secs: i64, delta_secs: i64) {
        let target = if delta_secs >= 0 {
            UNIX_EPOCH + Duration::from_secs((now_secs - delta_secs) as u64)
        } else {
            UNIX_EPOCH + Duration::from_secs((now_secs + (-delta_secs)) as u64)
        };
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(target)
            .unwrap();
    }

    fn text_batch(ids: &[&str]) -> (Arc<Schema>, RecordBatch) {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let arr = Arc::new(StringArray::from(ids.iter().copied().collect::<Vec<_>>()));
        let batch = RecordBatch::try_new(schema.clone(), vec![arr]).unwrap();
        (schema, batch)
    }

    #[tokio::test]
    async fn sweep_aged_orphans_deletes_aged_and_preserves_fresh_across_data_indices_deletions_and_tags() {
        let dir = tempfile::tempdir().unwrap();
        let conn = lancedb::connect(dir.path().to_str().unwrap()).execute().await.unwrap();

        // v1: initial rows, tagged as a restore point.
        let (schema, b1) = text_batch(&["a", "b", "c"]);
        let tbl = conn
            .create_table(
                "items",
                Box::new(RecordBatchIterator::new(vec![Ok(b1)], schema.clone())) as Box<dyn RecordBatchReader + Send>,
            )
            .execute()
            .await
            .unwrap();
        let v1 = tbl.version().await.unwrap();
        tbl.tags().await.unwrap().create("restore-v1", v1).await.unwrap();

        // v2: create a scalar index (_indices/), then delete a row (_deletions/).
        tbl.create_index(&["id"], Index::BTree(BTreeIndexBuilder::default()))
            .execute()
            .await
            .unwrap();
        tbl.delete("id = 'b'").await.unwrap();

        let tbl_dir = dir.path().join("items.lance");
        let now = unix_now_secs();

        // Inject aged (>24h) and fresh (<24h) orphan files across data/, _indices/, and _deletions/.
        let data_aged = tbl_dir.join("data/orphan-aged.lance");
        let data_fresh = tbl_dir.join("data/orphan-fresh.lance");
        let idx_aged_dir = tbl_dir.join("_indices/00000000-0000-0000-0000-000000000001");
        let idx_fresh_dir = tbl_dir.join("_indices/00000000-0000-0000-0000-000000000002");
        let idx_aged = idx_aged_dir.join("index.idx");
        let idx_fresh = idx_fresh_dir.join("index.idx");
        let del_dir = tbl_dir.join("_deletions");
        let del_aged = del_dir.join("99999-0-00000000.arrow");
        let del_fresh = del_dir.join("99998-0-00000000.arrow");

        std::fs::create_dir_all(&idx_aged_dir).unwrap();
        std::fs::create_dir_all(&idx_fresh_dir).unwrap();
        std::fs::create_dir_all(&del_dir).unwrap();

        for p in [&data_aged, &data_fresh, &idx_aged, &idx_fresh, &del_aged, &del_fresh] {
            std::fs::write(p, b"orphan-payload").unwrap();
        }
        // Aged = 30 hours old; fresh = 2 hours old.
        for p in [&data_aged, &idx_aged, &del_aged] {
            set_age_secs(p, now, 30 * 3600);
        }
        for p in [&data_fresh, &idx_fresh, &del_fresh] {
            set_age_secs(p, now, 2 * 3600);
        }

        let rep = sweep_aged_orphans_at(
            &tbl,
            "items",
            ORPHAN_MIN_AGE_HOURS,
            ORPHAN_DELETE_CAP,
            now,
            Instant::now(),
            0,
            None,
        )
        .await
        .unwrap();
        assert!(!rep.clock_skew_aborted);
        assert!(!rep.capped);
        assert_eq!(rep.files_removed, 3, "exactly the 3 aged orphans removed: {rep:?}");
        assert_eq!(rep.skipped_fresh, 3, "exactly the 3 fresh orphans skipped: {rep:?}");

        // Aged orphans gone; fresh orphans preserved.
        assert!(!data_aged.exists());
        assert!(!idx_aged.exists());
        assert!(!del_aged.exists());
        assert!(data_fresh.exists());
        assert!(idx_fresh.exists());
        assert!(del_fresh.exists());

        // Live table and tagged restore point still read cleanly.
        assert_eq!(tbl.count_rows(None).await.unwrap(), 2);
        let tagged = conn.open_table("items").execute().await.unwrap();
        tagged.checkout_tag("restore-v1").await.unwrap();
        assert_eq!(tagged.count_rows(None).await.unwrap(), 3);
    }

    #[tokio::test]
    async fn sweep_aged_orphans_aborts_on_clock_skew_and_enforces_cap_and_floor() {
        let dir = tempfile::tempdir().unwrap();
        let conn = lancedb::connect(dir.path().to_str().unwrap()).execute().await.unwrap();
        let (schema, b1) = text_batch(&["x"]);
        let tbl = conn
            .create_table(
                "items",
                Box::new(RecordBatchIterator::new(vec![Ok(b1)], schema)) as Box<dyn RecordBatchReader + Send>,
            )
            .execute()
            .await
            .unwrap();

        // Floor guard: min_age_hours < 6 (including 0) MUST fail closed.
        let err = sweep_aged_orphans_at(&tbl, "items", 0, 10, unix_now_secs(), Instant::now(), 0, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("safety floor"));
        let err5 = sweep_aged_orphans_at(&tbl, "items", 5, 10, unix_now_secs(), Instant::now(), 0, None)
            .await
            .unwrap_err();
        assert!(err5.to_string().contains("safety floor"));

        let tbl_dir = dir.path().join("items.lance");
        let now = unix_now_secs();
        let o1 = tbl_dir.join("data/orphan-1.lance");
        let o2 = tbl_dir.join("data/orphan-2.lance");
        let skewed = tbl_dir.join("data/orphan-future.lance");
        for p in [&o1, &o2, &skewed] {
            std::fs::write(p, b"payload").unwrap();
        }
        set_age_secs(&o1, now, 30 * 3600);
        set_age_secs(&o2, now, 30 * 3600);
        // +10 minutes in the future (> +5 min tripwire) MUST abort entire table sweep with 0 deletions.
        set_age_secs(&skewed, now, -600);

        let skewed_rep = sweep_aged_orphans_at(&tbl, "items", 6, 10, now, Instant::now(), 0, None)
            .await
            .unwrap();
        assert!(skewed_rep.clock_skew_aborted);
        assert_eq!(skewed_rep.files_removed, 0);
        assert!(o1.exists() && o2.exists() && skewed.exists());

        // Fix future file to aged; verify max_deletes=1 cap deletes only 1 and reports capped=true.
        set_age_secs(&skewed, now, 30 * 3600);
        let capped_rep = sweep_aged_orphans_at(&tbl, "items", 6, 1, now, Instant::now(), 0, None)
            .await
            .unwrap();
        assert!(!capped_rep.clock_skew_aborted);
        assert!(capped_rep.capped);
        assert_eq!(capped_rep.files_removed, 1);
    }

    #[tokio::test]
    async fn two_pass_monotonic_confirmation_defeats_forward_wall_clock_jump_and_suspend() {
        let dir = tempfile::tempdir().unwrap();
        let conn = lancedb::connect(dir.path().to_str().unwrap()).execute().await.unwrap();
        let (schema, b1) = text_batch(&["k"]);
        let tbl = conn
            .create_table(
                "items",
                Box::new(RecordBatchIterator::new(vec![Ok(b1)], schema)) as Box<dyn RecordBatchReader + Send>,
            )
            .execute()
            .await
            .unwrap();

        let tbl_dir = dir.path().join("items.lance");
        let t0_wall = unix_now_secs();
        let t0_mono = Instant::now();
        let in_flight = tbl_dir.join("data/uncommitted-writer.lance");
        std::fs::write(&in_flight, b"partial-write").unwrap();
        set_age_secs(&in_flight, t0_wall, 30 * 3600);

        let mut ledger = OrphanSweepLedger::default();
        // Pass 1: first sighting MUST defer deletion (never delete on first pass).
        let r1 = sweep_aged_orphans_at(&tbl, "items", 24, 10, t0_wall, t0_mono, 600, Some(&mut ledger))
            .await
            .unwrap();
        assert_eq!(r1.files_removed, 0);
        assert_eq!(r1.deferred_confirm, 1);
        assert!(in_flight.exists());

        // Pass 2: simulate laptop suspend / NTP forward clock jump (+30h wall, only +2s monotonic).
        // MUST detect wall_jump_deferred and keep the uncommitted file untouched!
        let r2 = sweep_aged_orphans_at(
            &tbl,
            "items",
            24,
            10,
            t0_wall + 30 * 3600,
            t0_mono + Duration::from_secs(2),
            600,
            Some(&mut ledger),
        )
        .await
        .unwrap();
        assert!(r2.wall_jump_deferred);
        assert_eq!(r2.files_removed, 0);
        assert!(in_flight.exists());

        // Pass 3: +15 minutes after a wall jump is STILL deferred (extended 1-hour post-jump window).
        let r3 = sweep_aged_orphans_at(
            &tbl,
            "items",
            24,
            10,
            t0_wall + 30 * 3600 + 900,
            t0_mono + Duration::from_secs(902),
            600,
            Some(&mut ledger),
        )
        .await
        .unwrap();
        assert!(!r3.wall_jump_deferred);
        assert_eq!(r3.files_removed, 0);
        assert_eq!(r3.deferred_confirm, 1);
        assert!(in_flight.exists());

        // Pass 4: real monotonic time advances +65 minutes with matching wall time -> confirmed & deleted!
        let r4 = sweep_aged_orphans_at(
            &tbl,
            "items",
            24,
            10,
            t0_wall + 30 * 3600 + 3900,
            t0_mono + Duration::from_secs(3902),
            600,
            Some(&mut ledger),
        )
        .await
        .unwrap();
        assert!(!r4.wall_jump_deferred);
        assert_eq!(r4.files_removed, 1);
        assert!(!in_flight.exists());
    }

    #[test]
    fn check_home_prune_pin_refuses_stale_pin_on_home_tables_only() {
        let mut versions = std::collections::BTreeMap::new();
        versions.insert("node_embedding".to_string(), 42u64);
        versions.insert("nodes".to_string(), 10u64);
        let pin = crate::StoreVersion(versions);

        // Trailing pin on a home table MUST be refused.
        let err = check_home_prune_pin("node_embedding", Some(&pin), 45).unwrap_err();
        assert!(err.to_string().contains("refusing prune_history"));

        // Caught-up pin on a home table is allowed.
        check_home_prune_pin("node_embedding", Some(&pin), 42).unwrap();
        check_home_prune_pin("nodes", Some(&pin), 10).unwrap();

        // Non-home tables (raw, jobs, hot_buffer, etc.) are not pin-gated.
        check_home_prune_pin("raw", Some(&pin), 999).unwrap();
        check_home_prune_pin("jobs", Some(&pin), 999).unwrap();
    }
}
