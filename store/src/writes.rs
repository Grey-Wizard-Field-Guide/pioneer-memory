//! The typed writes. Four of them here, and the `session_stats` writes in `stats.rs`: the service writes `raw` rows for the sessions a
//! writer posts, deletes a session's tail when a transcript diverged, keeps the `jobs` table, and
//! puts one `assets` row behind the asset door.
//!
//! The three row writes go through one path — JSON rows decoded against the table's own Arrow
//! schema, then a merge-insert on `id` — so a replay lands the same rows, and no caller ever builds
//! a batch. The asset write is the one exception, and says why in its own words: a blob does not go
//! through JSON. Each returns the table's version after the write, which the service logs
//! (section 9).

use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use serde::Serialize;
use serde_json::Value;

use crate::{sql_str, store_err, Error, JobRow, RawRow, Store};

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

    /// Drops table versions older than `keep_hours` along with unreferenced files so frequently
    /// updated tables do not accumulate thousands of historical manifests. Tagged versions (restore
    /// points) are preserved. Returns `(versions_removed, bytes_removed)`.
    pub async fn prune_history(&self, table: &str, keep_hours: i64) -> Result<(u64, u64), Error> {
        let tbl = self.open_write(table).await?;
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
