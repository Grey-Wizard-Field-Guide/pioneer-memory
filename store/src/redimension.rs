//! Safe vector-table initialization and re-dimensioning.
//!
//! When an installation connects its first embedding model (dimensionless -> `W`) or switches to an
//! embedding model with a different vector dimension (`W1 -> W2`), only `hot_buffer` and
//! `node_embedding` hold fixed-width vector columns. All home content tables (`raw`, `nodes`,
//! `edges`, `session_cache`, `narrative_summary`, `digest_run`, `session_summary`, `narrative_run`,
//! `assets`, `jobs`, `session_stats`, `parse_error`) are dimensionless and untouched.
//!
//! Before dropping either vector table, any remaining `hot_buffer` rows are snapshotted atomically
//! to `backup_path` (temp file + fsync + rename) so a crash between drop and restore can replay
//! missing instances cleanly on the next startup.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, RecordBatchReader,
    StringArray,
};
use arrow_schema::{DataType, SchemaRef};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjectPath;
use object_store::ObjectStore;

use crate::buckets::catalog_drop_table;
use crate::hot_buffer::{encode_buffer_rows, now_iso};
use crate::{
    buffer_layouts, declare_table, hot_buffer_rows, map_layout, open_table, read_embedding_widths,
    record_version_pin, store_err, BufferRow, EmbeddingType, Error, Store, VectorStatus, HOT_BUFFER, NODES,
    NODE_EMBEDDING,
};

/// Crash-recovery snapshot written before dropping `hot_buffer` during a dimension change.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RedimensionBackup {
    pub label: String,
    pub new_width: i32,
    pub rows: Vec<BufferRow>,
}

/// Summary of a completed [`redimension_vector_tables`] run.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct RedimensionReport {
    pub label: String,
    pub new_width: i32,
    pub backup_rows: usize,
    pub restored_buffer_rows: usize,
    pub seeded_map_rows: usize,
}

#[derive(Clone, Debug)]
struct MapSeed {
    node_id: String,
    category: String,
    object_kind: Option<String>,
    modality: String,
    ts: String,
}

/// Drop and recreate `hot_buffer` and `node_embedding` with `label` sized to `new_width`,
/// preserving all in-flight `hot_buffer` rows (with `label` vectors cleared and non-deleted rows
/// marked `ready = false` for Stage 2 vectorization) and all `node_embedding` / landed `nodes`
/// metadata rows (marked `not_current` for background re-embedding).
///
/// Must be called while the caller holds exclusive maintenance serialization so no concurrent flush
/// or vectorize pass races the recreate.
pub async fn redimension_vector_tables(
    store: &Store,
    label: &str,
    new_width: i32,
    backup_path: &Path,
) -> Result<RedimensionReport, Error> {
    if !store.is_table_bucket() {
        return Err(Error::Config(
            "redimension_vector_tables requires a table-bucket store (S3_CATALOG)".into(),
        ));
    }
    if !(1..=65536).contains(&new_width) {
        return Err(Error::Config(format!(
            "redimension_vector_tables: width {new_width} is outside 1..=65536"
        )));
    }

    let mut widths = read_embedding_widths(store).await?;
    widths.insert(label.to_string(), new_width);
    let types: Vec<EmbeddingType> =
        widths.into_iter().map(|(l, w)| EmbeddingType { label: l, width: w }).collect();
    let hot_schema = buffer_layouts(&types)?
        .into_iter()
        .find(|(n, _)| *n == HOT_BUFFER)
        .expect("buffer_layouts includes hot_buffer")
        .1;
    let map_schema = map_layout(&types)?;

    // 1. Snapshot remaining hot_buffer rows with old vectors stripped. If an existing backup came
    //    from an attempt that failed before dropping hot_buffer (live table still opens at a width
    //    different from the backup's target width), discard that stale backup so live rows remain
    //    the source of truth; otherwise merge any live rows (live wins on the same instance_id)
    //    with the prior backup. Fail closed if files exist under the prefix when the table cannot
    //    be opened and no backup exists.
    let cfg = store.store_config();
    let live_hot_width = live_hot_buffer_width(store, label).await;
    let live_attempt = hot_buffer_rows(store, true).await;
    let prefix_has_files = match &live_attempt {
        Ok(_) => false,
        Err(Error::Store(m)) if is_table_missing_err(m) && !backup_path.exists() => {
            s3_prefix_has_objects(cfg, HOT_BUFFER).await?
        }
        Err(_) => false,
    };
    let backup = resolve_redimension_backup(
        backup_path,
        label,
        new_width,
        live_hot_width,
        live_attempt,
        prefix_has_files,
    )?;

    // 2. Snapshot node_embedding metadata (and seed any already-landed nodes not yet in the map).
    let map_seeds = collect_map_seeds(store).await?;

    // 3. Drop only hot_buffer and node_embedding through the catalog, then clear cached buffer state.
    catalog_drop_table(cfg, &cfg.bucket, &cfg.namespace, HOT_BUFFER).await?;
    catalog_drop_table(cfg, &cfg.bucket, &cfg.namespace, NODE_EMBEDDING).await?;
    store.buffer_cache().clear().await;

    // 4. Redeclare both tables with the new width.
    declare_table(store, HOT_BUFFER, hot_schema).await?;
    declare_table(store, NODE_EMBEDDING, map_schema.clone()).await?;

    // 5. Seed node_embedding, pin the fresh home table versions, then restore waiting hot_buffer
    //    rows and remove the backup file LAST. Keeping the backup until every earlier step
    //    succeeds ensures any crash during seeding or version pinning is fully recoverable and
    //    nothing can fail between row restoration and backup deletion.
    let (seeded_map_rows, restored_buffer_rows) = finish_redimension_steps(
        backup_path,
        || seed_node_embedding(store, &map_schema, &map_seeds),
        || async {
            store.buffer_cache().clear().await;
            record_version_pin(store).await.map(|_| ())
        },
        || async {
            let n = insert_buffer_rows_idempotent(store, &backup.rows).await?;
            store.buffer_cache().clear().await;
            Ok(n)
        },
    )
    .await?;

    Ok(RedimensionReport {
        label: label.to_string(),
        new_width,
        backup_rows: backup.rows.len(),
        restored_buffer_rows,
        seeded_map_rows,
    })
}

/// Replay any `hot-buffer-redim-backup.json` left behind by a crash during re-dimensioning.
///
/// If `hot_buffer` still opens cleanly and its width for `backup.label` does not match
/// `backup.new_width`, the table was never dropped: the stale backup file is removed and `Ok(0)` is
/// returned so older rows are never replayed over newer live content. Otherwise, ensures
/// `hot_buffer` and `node_embedding` exist (updating `backup.new_width` on disk before declaring
/// `hot_buffer` so an interrupted recovery stays consistent with the width rule), seeds any
/// missing `node_embedding` rows idempotently, pins the home table versions, restores any missing
/// backup rows into `hot_buffer`, and deletes the backup file last.
pub async fn recover_redimension_backup(store: &Store, backup_path: &Path) -> Result<usize, Error> {
    if !backup_path.exists() {
        return Ok(0);
    }
    let text = std::fs::read_to_string(backup_path)
        .map_err(|e| Error::Store(format!("reading {}: {e}", backup_path.display())))?;
    let mut backup: RedimensionBackup = serde_json::from_str(&text)
        .map_err(|e| Error::Store(format!("parsing {}: {e}", backup_path.display())))?;

    let live_hot_width = live_hot_buffer_width(store, &backup.label).await;
    if discard_stale_backup_if_undropped(backup_path, &backup, live_hot_width)? {
        return Ok(0);
    }

    let mut widths = read_embedding_widths(store).await?;
    let declared_width = *widths.entry(backup.label.clone()).or_insert(backup.new_width);
    let types: Vec<EmbeddingType> =
        widths.into_iter().map(|(l, w)| EmbeddingType { label: l, width: w }).collect();
    let hot_schema = buffer_layouts(&types)?
        .into_iter()
        .find(|(n, _)| *n == HOT_BUFFER)
        .expect("buffer_layouts includes hot_buffer")
        .1;
    let map_schema = map_layout(&types)?;

    if open_table(store, HOT_BUFFER).await.is_err() {
        reconcile_backup_width_before_declare(backup_path, &mut backup, declared_width)?;
        declare_table(store, HOT_BUFFER, hot_schema).await?;
    }
    if open_table(store, NODE_EMBEDDING).await.is_err() {
        declare_table(store, NODE_EMBEDDING, map_schema.clone()).await?;
    }

    let (_, restored) = finish_redimension_steps(
        backup_path,
        || seed_missing_node_embedding(store),
        || async {
            store.buffer_cache().clear().await;
            record_version_pin(store).await.map(|_| ())
        },
        || async {
            let n = insert_buffer_rows_idempotent(store, &backup.rows).await?;
            store.buffer_cache().clear().await;
            Ok(n)
        },
    )
    .await?;
    Ok(restored)
}

/// Strip stale vectors for `label` and mark non-deleted rows `ready = false` so Stage 2 vectorize
/// computes fresh embeddings at the new dimension.
pub(crate) fn prepare_rows_for_redim(rows: Vec<BufferRow>, label: &str) -> Vec<BufferRow> {
    rows.into_iter()
        .map(|mut row| {
            if let Some(body) = row.body.as_mut() {
                body.vectors.remove(label);
                if !row.deleted {
                    row.ready = false;
                    body.ready = false;
                }
            }
            row
        })
        .collect()
}

fn is_table_missing_err(msg: &str) -> bool {
    msg.starts_with("no table ") || msg.contains("was not found")
}

/// Read-only check whether any S3 object currently exists under `<namespace>/<table_name>/`.
/// Used to fail closed if `hot_buffer` cannot be opened while files still sit under its prefix.
async fn s3_prefix_has_objects(cfg: &crate::StoreConfig, table_name: &str) -> Result<bool, Error> {
    let s3 = AmazonS3Builder::new()
        .with_endpoint(&cfg.endpoint)
        .with_bucket_name(&cfg.bucket)
        .with_access_key_id(&cfg.access_key)
        .with_secret_access_key(&cfg.secret_key)
        .with_region(&cfg.region)
        .with_allow_http(cfg.allow_http)
        .with_virtual_hosted_style_request(false)
        .build()
        .map_err(|e| Error::Store(format!("redimension S3 client for {table_name}: {e}")))?;
    let ns = cfg.namespace.trim_matches('/');
    let prefix = ObjectPath::parse(format!("{ns}/{table_name}"))
        .map_err(|e| Error::Store(format!("redimension prefix {ns}/{table_name}: {e}")))?;
    let mut stream = s3.list(Some(&prefix));
    let first = stream
        .try_next()
        .await
        .map_err(|e| Error::Store(format!("list {ns}/{table_name}: {e}")))?;
    Ok(first.is_some())
}

/// Read the live vector width of `label` in `hot_buffer` when the table opens cleanly.
/// Returns `None` if `hot_buffer` cannot be opened, `Some(None)` if it opens without a column for
/// `label`, or `Some(Some(width))` if it opens with vector column `label` at `width`.
async fn live_hot_buffer_width(store: &Store, label: &str) -> Option<Option<i32>> {
    let tbl = open_table(store, HOT_BUFFER).await.ok()?;
    let schema = tbl.schema().await.ok()?;
    Some(crate::vector_map::vector_columns(&schema).get(label).copied())
}

/// Discard a backup file if `hot_buffer` still opens cleanly and its width for `backup.label` does
/// not equal `backup.new_width`, proving the table was never dropped.
fn discard_stale_backup_if_undropped(
    backup_path: &Path,
    backup: &RedimensionBackup,
    live_hot_width: Option<Option<i32>>,
) -> Result<bool, Error> {
    if let Some(live_w) = live_hot_width {
        if live_w != Some(backup.new_width) {
            remove_backup_file(backup_path)?;
            return Ok(true);
        }
    }
    Ok(false)
}

/// Persist `declared_width` into `backup.new_width` on disk before recovery redeclares
/// `hot_buffer`. When a switch stops between dropping `hot_buffer` and dropping `node_embedding`,
/// recovery redeclares `hot_buffer` at `node_embedding`'s existing width; updating `new_width`
/// first ensures that if recovery itself fails before restoring rows, the next recovery attempt
/// sees a matching width instead of mistaking the backup for a pre-drop snapshot.
fn reconcile_backup_width_before_declare(
    backup_path: &Path,
    backup: &mut RedimensionBackup,
    declared_width: i32,
) -> Result<(), Error> {
    if backup.new_width != declared_width {
        backup.new_width = declared_width;
        write_backup_atomic(backup_path, backup)?;
    }
    Ok(())
}

/// Run the final stages of a redimension or recovery in strict safety order:
/// 1. Seed missing `node_embedding` rows,
/// 2. Pin fresh home table versions in `flush_log`,
/// 3. Restore waiting `hot_buffer` rows idempotently,
/// 4. Remove `backup_path` last so every earlier failure keeps the backup intact.
async fn finish_redimension_steps<FSeed, FutSeed, FPin, FutPin, FRestore, FutRestore>(
    backup_path: &Path,
    seed_map: FSeed,
    pin_versions: FPin,
    restore_rows: FRestore,
) -> Result<(usize, usize), Error>
where
    FSeed: FnOnce() -> FutSeed,
    FutSeed: std::future::Future<Output = Result<usize, Error>>,
    FPin: FnOnce() -> FutPin,
    FutPin: std::future::Future<Output = Result<(), Error>>,
    FRestore: FnOnce() -> FutRestore,
    FutRestore: std::future::Future<Output = Result<usize, Error>>,
{
    let seeded = seed_map().await?;
    pin_versions().await?;
    let restored = restore_rows().await?;
    remove_backup_file(backup_path)?;
    Ok((seeded, restored))
}

/// Build and atomically persist the crash-recovery backup for a redimension attempt:
/// - If `backup_path` already exists and `hot_buffer` still opens cleanly with a width different
///   from `prior.new_width`, the previous attempt never dropped the table: discard the stale backup
///   file and snapshot only the current live rows so edits and deletes are never overwritten.
/// - Otherwise, if `backup_path` already exists (partial failure after drop or redeclare), merge
///   live rows first (so live wins on matching `instance_id`) with any remaining prior backup rows.
/// - If no backup file exists and `hot_buffer` returned a missing-table error while objects still
///   exist under its S3 prefix, fail closed without writing a backup or dropping anything.
fn resolve_redimension_backup(
    backup_path: &Path,
    label: &str,
    new_width: i32,
    live_hot_width: Option<Option<i32>>,
    live_rows: Result<Vec<BufferRow>, Error>,
    prefix_has_objects: bool,
) -> Result<RedimensionBackup, Error> {
    let prior: Option<RedimensionBackup> = if backup_path.exists() {
        let text = std::fs::read_to_string(backup_path)
            .map_err(|e| Error::Store(format!("reading existing {}: {e}", backup_path.display())))?;
        let parsed: RedimensionBackup = serde_json::from_str(&text)
            .map_err(|e| Error::Store(format!("parsing existing {}: {e}", backup_path.display())))?;
        if discard_stale_backup_if_undropped(backup_path, &parsed, live_hot_width)? {
            None
        } else {
            Some(parsed)
        }
    } else {
        None
    };

    let current_live = match live_rows {
        Ok(rows) => rows,
        Err(Error::Store(m)) if is_table_missing_err(&m) => {
            if prior.is_none() && prefix_has_objects {
                return Err(Error::Store(format!(
                    "{HOT_BUFFER} could not be opened ({m}), but files exist under its storage prefix; refusing to continue so no waiting rows are lost"
                )));
            }
            Vec::new()
        }
        Err(e) => return Err(e),
    };

    let mut merged: Vec<BufferRow> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for row in prepare_rows_for_redim(current_live, label) {
        if seen.insert(row.id.0.clone()) {
            merged.push(row);
        }
    }
    if let Some(prev) = prior {
        for row in prepare_rows_for_redim(prev.rows, label) {
            if seen.insert(row.id.0.clone()) {
                merged.push(row);
            }
        }
    }

    let backup = RedimensionBackup {
        label: label.to_string(),
        new_width,
        rows: merged,
    };
    write_backup_atomic(backup_path, &backup)?;
    Ok(backup)
}

/// Write a backup JSON file atomically (write sibling temp file, fsync, rename).
pub(crate) fn write_backup_atomic(path: &Path, backup: &RedimensionBackup) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| Error::Store(format!("creating {}: {e}", parent.display())))?;
    }
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(backup)
        .map_err(|e| Error::Store(format!("serializing redimension backup: {e}")))?;
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)
            .map_err(|e| Error::Store(format!("creating {}: {e}", tmp.display())))?;
        f.write_all(&bytes)
            .map_err(|e| Error::Store(format!("writing {}: {e}", tmp.display())))?;
        f.sync_all()
            .map_err(|e| Error::Store(format!("syncing {}: {e}", tmp.display())))?;
    }
    std::fs::rename(&tmp, path)
        .map_err(|e| Error::Store(format!("renaming {} -> {}: {e}", tmp.display(), path.display())))?;
    Ok(())
}

fn remove_backup_file(path: &Path) -> Result<(), Error> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(Error::Store(format!("removing {}: {e}", path.display()))),
    }
}

async fn insert_buffer_rows_idempotent(store: &Store, rows: &[BufferRow]) -> Result<usize, Error> {
    if rows.is_empty() {
        return Ok(0);
    }
    let tbl = open_table(store, HOT_BUFFER).await?;
    let existing_ids: HashSet<String> = hot_buffer_rows(store, true)
        .await?
        .into_iter()
        .map(|r| r.id.0)
        .collect();
    let to_insert: Vec<BufferRow> = rows
        .iter()
        .filter(|r| !existing_ids.contains(&r.id.0))
        .cloned()
        .collect();
    if to_insert.is_empty() {
        return Ok(0);
    }
    let schema = tbl.schema().await.map_err(store_err)?;
    let batch = encode_buffer_rows(&schema, &to_insert)?;
    let count = to_insert.len();
    tbl.add(Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema)) as Box<dyn RecordBatchReader + Send>)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{HOT_BUFFER}: restoring {count} rows: {e}")))?;
    Ok(count)
}

async fn existing_map_node_ids(store: &Store) -> Result<HashSet<String>, Error> {
    let tbl = open_table(store, NODE_EMBEDDING).await?;
    let batches: Vec<RecordBatch> = tbl
        .query()
        .select(Select::Columns(vec!["node_id".into()]))
        .limit(i32::MAX as usize)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{NODE_EMBEDDING}: reading existing node ids: {e}")))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{NODE_EMBEDDING}: reading existing node ids: {e}")))?;
    let mut ids = HashSet::new();
    for b in &batches {
        let col = str_col(b, NODE_EMBEDDING, "node_id")?;
        for i in 0..b.num_rows() {
            ids.insert(col.value(i).to_string());
        }
    }
    Ok(ids)
}

fn filter_missing_map_seeds(seeds: Vec<MapSeed>, existing: &HashSet<String>) -> Vec<MapSeed> {
    seeds.into_iter().filter(|s| !existing.contains(&s.node_id)).collect()
}

/// Seed any landed `nodes` rows missing from `node_embedding` using the live table's schema so
/// recovery repairs an empty or partially seeded map even when `node_embedding` already exists.
async fn seed_missing_node_embedding(store: &Store) -> Result<usize, Error> {
    let tbl = open_table(store, NODE_EMBEDDING).await?;
    let schema = tbl.schema().await.map_err(store_err)?;
    let existing = existing_map_node_ids(store).await?;
    let seeds = collect_map_seeds(store).await?;
    let missing = filter_missing_map_seeds(seeds, &existing);
    seed_node_embedding(store, &schema, &missing).await
}

async fn collect_map_seeds(store: &Store) -> Result<Vec<MapSeed>, Error> {
    let mut by_id: BTreeMap<String, MapSeed> = BTreeMap::new();

    if let Ok(tbl) = open_table(store, NODE_EMBEDDING).await {
        let batches: Vec<RecordBatch> = tbl
            .query()
            .select(Select::Columns(vec![
                "node_id".into(),
                "category".into(),
                "object_kind".into(),
                "modality".into(),
                "ts".into(),
            ]))
            .limit(i32::MAX as usize)
            .execute()
            .await
            .map_err(|e| Error::Store(format!("{NODE_EMBEDDING}: reading metadata: {e}")))?
            .try_collect()
            .await
            .map_err(|e| Error::Store(format!("{NODE_EMBEDDING}: reading metadata: {e}")))?;
        for b in &batches {
            let ids = str_col(b, NODE_EMBEDDING, "node_id")?;
            let cats = str_col(b, NODE_EMBEDDING, "category")?;
            let kinds = str_col(b, NODE_EMBEDDING, "object_kind")?;
            let mods = str_col(b, NODE_EMBEDDING, "modality")?;
            let tss = str_col(b, NODE_EMBEDDING, "ts")?;
            for i in 0..b.num_rows() {
                let id = ids.value(i).to_string();
                by_id.insert(
                    id.clone(),
                    MapSeed {
                        node_id: id,
                        category: cats.value(i).to_string(),
                        object_kind: (!kinds.is_null(i)).then(|| kinds.value(i).to_string()),
                        modality: mods.value(i).to_string(),
                        ts: tss.value(i).to_string(),
                    },
                );
            }
        }
    }

    // Also include any already-landed `nodes` rows missing from `node_embedding` (for example,
    // nodes landed before the first embedder was configured).
    if let Ok(tbl) = open_table(store, NODES).await {
        let batches: Vec<RecordBatch> = tbl
            .query()
            .select(Select::Columns(vec![
                "id".into(),
                "category".into(),
                "modality".into(),
                "block_id".into(),
                "ts_last".into(),
            ]))
            .limit(i32::MAX as usize)
            .execute()
            .await
            .map_err(|e| Error::Store(format!("{NODES}: reading metadata: {e}")))?
            .try_collect()
            .await
            .map_err(|e| Error::Store(format!("{NODES}: reading metadata: {e}")))?;
        let now = now_iso();
        for b in &batches {
            let ids = str_col(b, NODES, "id")?;
            let cats = str_col(b, NODES, "category")?;
            let mods = str_col(b, NODES, "modality")?;
            let blocks = str_col(b, NODES, "block_id")?;
            let ts_last = str_col(b, NODES, "ts_last")?;
            for i in 0..b.num_rows() {
                let id = ids.value(i).to_string();
                if by_id.contains_key(&id) {
                    continue;
                }
                let cat = cats.value(i).to_string();
                let block_id = (!blocks.is_null(i)).then(|| blocks.value(i));
                let object_kind = infer_object_kind(&cat, block_id);
                let ts = if ts_last.value(i).is_empty() { now.clone() } else { ts_last.value(i).to_string() };
                by_id.insert(
                    id.clone(),
                    MapSeed {
                        node_id: id,
                        category: cat,
                        object_kind,
                        modality: mods.value(i).to_string(),
                        ts,
                    },
                );
            }
        }
    }

    Ok(by_id.into_values().collect())
}

fn infer_object_kind(category: &str, block_id: Option<&str>) -> Option<String> {
    if category != "object" {
        return None;
    }
    match block_id {
        Some(b) if b.starts_with("narration:") => Some("beat".to_string()),
        Some(b) if b.starts_with("tile:") => Some("tile".to_string()),
        _ => Some("document".to_string()),
    }
}

async fn seed_node_embedding(store: &Store, schema: &SchemaRef, seeds: &[MapSeed]) -> Result<usize, Error> {
    if seeds.is_empty() {
        return Ok(0);
    }
    let tbl = open_table(store, NODE_EMBEDDING).await?;
    let batch = encode_seed_batch(schema, seeds)?;
    let count = seeds.len();
    tbl.add(Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema.clone())) as Box<dyn RecordBatchReader + Send>)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{NODE_EMBEDDING}: seeding {count} rows: {e}")))?;
    Ok(count)
}

fn encode_seed_batch(schema: &SchemaRef, seeds: &[MapSeed]) -> Result<RecordBatch, Error> {
    let vector_cols = crate::vector_map::vector_columns(schema);
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for f in schema.fields() {
        let name = f.name().as_str();
        let col: ArrayRef = if let Some(&width) = vector_cols.get(name) {
            let w = width as usize;
            let values = vec![0.0f32; seeds.len() * w];
            let valid = vec![false; seeds.len()];
            let DataType::FixedSizeList(item, _) = f.data_type() else {
                unreachable!("vector column is FixedSizeList");
            };
            Arc::new(
                FixedSizeListArray::try_new(
                    item.clone(),
                    width,
                    Arc::new(Float32Array::from(values)),
                    Some(valid.into()),
                )
                .map_err(store_err)?,
            )
        } else if name.strip_suffix("_setup").is_some_and(|l| vector_cols.contains_key(l)) {
            Arc::new(StringArray::from(vec![None::<String>; seeds.len()]))
        } else if name.strip_suffix("_status").is_some_and(|l| vector_cols.contains_key(l)) {
            let not_cur = Some(VectorStatus::NotCurrent.as_str().to_string());
            Arc::new(StringArray::from(vec![not_cur; seeds.len()]))
        } else {
            match name {
                "node_id" => Arc::new(StringArray::from_iter_values(seeds.iter().map(|s| s.node_id.as_str()))),
                "category" => Arc::new(StringArray::from_iter_values(seeds.iter().map(|s| s.category.as_str()))),
                "object_kind" => Arc::new(StringArray::from(
                    seeds.iter().map(|s| s.object_kind.as_deref()).collect::<Vec<_>>(),
                )),
                "modality" => Arc::new(StringArray::from_iter_values(seeds.iter().map(|s| s.modality.as_str()))),
                "ts" => Arc::new(StringArray::from_iter_values(seeds.iter().map(|s| s.ts.as_str()))),
                other => return Err(Error::Store(format!("{NODE_EMBEDDING}: unexpected column {other}"))),
            }
        };
        cols.push(col);
    }
    RecordBatch::try_new(schema.clone(), cols).map_err(store_err)
}

fn str_col<'a>(b: &'a RecordBatch, table: &str, name: &str) -> Result<&'a StringArray, Error> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| Error::Store(format!("{table}.{name} is missing or not a string column")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hot_buffer::rows::tests::beat_instance;
    use crate::hot_buffer::{InstanceId, Provenance};

    #[test]
    fn backup_roundtrip_strips_old_vectors_and_marks_unready() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("hot-buffer-redim-backup.json");
        let ready_beat = beat_instance("s1", 1, true);
        assert!(ready_beat.vectors.contains_key("embedder"));
        let rows = vec![
            BufferRow {
                id: InstanceId("01950000-0000-7000-8000-000000000001".into()),
                node_id: ready_beat.node.id.clone(),
                ready: true,
                deleted: false,
                body: Some(ready_beat),
                provenance: Provenance { task_type: "narrator".into(), setup: None, writer: "test".into() },
                written_at: "2026-01-01T00:00:00Z".into(),
            },
            BufferRow {
                id: InstanceId("01950000-0000-7000-8000-000000000002".into()),
                node_id: "concept:gone".into(),
                ready: true,
                deleted: true,
                body: None,
                provenance: Provenance { task_type: "tool".into(), setup: None, writer: "test".into() },
                written_at: "2026-01-01T00:00:01Z".into(),
            },
        ];

        let prepared = prepare_rows_for_redim(rows, "embedder");
        assert!(!prepared[0].ready);
        assert!(!prepared[0].body.as_ref().unwrap().ready);
        assert!(prepared[0].body.as_ref().unwrap().vectors.is_empty());
        assert!(prepared[1].deleted && prepared[1].ready);

        let backup = RedimensionBackup { label: "embedder".into(), new_width: 768, rows: prepared.clone() };
        write_backup_atomic(&path, &backup).unwrap();
        assert!(path.exists());
        assert!(!path.with_extension("json.tmp").exists());

        let loaded: RedimensionBackup = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(loaded, backup);

        // Prepared rows encode cleanly into the new 768-wide hot_buffer schema.
        let new_schema = buffer_layouts(&[EmbeddingType { label: "embedder".into(), width: 768 }]).unwrap()[0].1.clone();
        let batch = encode_buffer_rows(&new_schema, &loaded.rows).unwrap();
        assert_eq!(batch.num_rows(), 2);
        assert!(batch.column_by_name("embedder").unwrap().is_null(0));
        assert!(batch.column_by_name("embedder_setup").unwrap().is_null(0));
        assert!(batch.column_by_name("embedder_status").unwrap().is_null(0));
    }

    #[test]
    fn seed_batch_marks_all_rows_not_current_with_null_vectors() {
        let schema = map_layout(&[EmbeddingType { label: "embedder".into(), width: 1536 }]).unwrap();
        let seeds = vec![
            MapSeed {
                node_id: "object:narration:s1/000000".into(),
                category: "object".into(),
                object_kind: Some("beat".into()),
                modality: "text".into(),
                ts: "2026-01-01T00:00:00Z".into(),
            },
            MapSeed {
                node_id: "concept:rust".into(),
                category: "concept".into(),
                object_kind: None,
                modality: "text".into(),
                ts: "2026-01-01T00:00:01Z".into(),
            },
        ];
        let batch = encode_seed_batch(&schema, &seeds).unwrap();
        assert_eq!(batch.num_rows(), 2);
        let vec_col = batch.column_by_name("embedder").unwrap();
        assert!(vec_col.is_null(0) && vec_col.is_null(1));
        let setup_col = batch.column_by_name("embedder_setup").unwrap();
        assert!(setup_col.is_null(0) && setup_col.is_null(1));
        let status_col = batch.column_by_name("embedder_status").unwrap().as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(status_col.value(0), "not_current");
        assert_eq!(status_col.value(1), "not_current");
    }

    #[test]
    fn same_process_retry_preserves_existing_backup_rows_when_table_missing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("hot-buffer-redim-backup.json");
        let beat1 = beat_instance("s1", 1, true);
        let beat2 = beat_instance("s1", 2, true);
        let row1 = BufferRow {
            id: InstanceId("01950000-0000-7000-8000-000000000011".into()),
            node_id: beat1.node.id.clone(),
            ready: true,
            deleted: false,
            body: Some(beat1),
            provenance: Provenance { task_type: "narrator".into(), setup: None, writer: "test".into() },
            written_at: "2026-01-01T00:00:00Z".into(),
        };
        let row2 = BufferRow {
            id: InstanceId("01950000-0000-7000-8000-000000000012".into()),
            node_id: beat2.node.id.clone(),
            ready: true,
            deleted: false,
            body: Some(beat2),
            provenance: Provenance { task_type: "narrator".into(), setup: None, writer: "test".into() },
            written_at: "2026-01-01T00:00:01Z".into(),
        };

        // First attempt wrote both waiting rows to backup, then failed after dropping hot_buffer.
        let first = resolve_redimension_backup(
            &path,
            "embedder",
            1024,
            Some(Some(2048)),
            Ok(vec![row1.clone(), row2.clone()]),
            false,
        )
        .expect("first backup succeeds");
        assert_eq!(first.rows.len(), 2);

        // Retry in the same process (no restart) sees hot_buffer missing: must keep both backup rows.
        let retry = resolve_redimension_backup(
            &path,
            "embedder",
            1024,
            None,
            Err(Error::Store("no table hot_buffer at s3://b/lance/hot_buffer".into())),
            true,
        )
        .expect("same-process retry recovers existing backup");
        assert_eq!(retry.rows.len(), 2);
        let on_disk: RedimensionBackup =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(on_disk.rows.len(), 2);
        assert_eq!(on_disk.rows[0].id, row1.id);
        assert_eq!(on_disk.rows[1].id, row2.id);

        // If an extra live row appeared after redeclare at the new width (1024), merging keeps all
        // three without losing prior rows, and live wins on matching instance_id.
        let beat3 = beat_instance("s1", 3, false);
        let row3 = BufferRow {
            id: InstanceId("01950000-0000-7000-8000-000000000013".into()),
            node_id: beat3.node.id.clone(),
            ready: false,
            deleted: false,
            body: Some(beat3),
            provenance: Provenance { task_type: "narrator".into(), setup: None, writer: "test".into() },
            written_at: "2026-01-01T00:00:02Z".into(),
        };
        let merged = resolve_redimension_backup(
            &path,
            "embedder",
            1024,
            Some(Some(1024)),
            Ok(vec![row3]),
            false,
        )
        .expect("merge preserves prior and new rows");
        assert_eq!(merged.rows.len(), 3);
    }

    #[test]
    fn unreadable_table_with_existing_prefix_files_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("hot-buffer-redim-backup.json");

        // No prior backup + files exist under prefix + open returned missing -> must refuse.
        let err = resolve_redimension_backup(
            &path,
            "embedder",
            1024,
            None,
            Err(Error::Store("Table hot_buffer was not found".into())),
            true,
        )
        .expect_err("unreadable prefix with files must fail closed");
        assert!(err.to_string().contains("files exist under its storage prefix"), "{err}");
        assert!(!path.exists(), "must not write an empty backup file on fail-closed refusal");

        // Brand-new store with truly zero files under prefix still succeeds with 0 rows.
        let fresh = resolve_redimension_backup(
            &path,
            "embedder",
            1024,
            None,
            Err(Error::Store("no table hot_buffer at s3://b/lance/hot_buffer".into())),
            false,
        )
        .expect("genuinely empty prefix succeeds");
        assert!(fresh.rows.is_empty());
    }

    fn make_text_row(id: &str, text: &str) -> BufferRow {
        let mut beat = beat_instance("s1", 1, true);
        beat.node.text = text.to_string();
        BufferRow {
            id: InstanceId(id.into()),
            node_id: beat.node.id.clone(),
            ready: true,
            deleted: false,
            body: Some(beat),
            provenance: Provenance { task_type: "narrator".into(), setup: None, writer: "test".into() },
            written_at: "2026-01-01T00:00:00Z".into(),
        }
    }

    #[test]
    fn stop_before_drop_then_edit_then_retry_discards_stale_backup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("hot-buffer-redim-backup.json");

        // Attempt 1 writes "OLD text" into the backup, then fails before dropping hot_buffer.
        let old_row = make_text_row("01950000-0000-7000-8000-000000000101", "OLD text");
        resolve_redimension_backup(&path, "embedder", 1024, Some(Some(2048)), Ok(vec![old_row]), false)
            .expect("first snapshot succeeds");
        assert!(path.exists());

        // Block is edited to "NEW text" while hot_buffer remains at the original width (2048).
        let new_row = make_text_row("01950000-0000-7000-8000-000000000102", "NEW text");
        let retry = resolve_redimension_backup(
            &path,
            "embedder",
            1024,
            Some(Some(2048)),
            Ok(vec![new_row.clone()]),
            false,
        )
        .expect("retry succeeds without replaying stale backup");
        assert_eq!(retry.rows.len(), 1);
        assert_eq!(retry.rows[0].id, new_row.id);
        assert_eq!(retry.rows[0].body.as_ref().unwrap().node.text, "NEW text");
    }

    #[test]
    fn stop_before_drop_then_delete_then_retry_does_not_resurrect_deleted_row() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("hot-buffer-redim-backup.json");

        // Attempt 1 snapshots a waiting row, then fails before dropping hot_buffer.
        let old_row = make_text_row("01950000-0000-7000-8000-000000000201", "to be deleted");
        resolve_redimension_backup(&path, "embedder", 1024, Some(Some(2048)), Ok(vec![old_row]), false)
            .expect("first snapshot succeeds");

        // The row is deleted and flushed while hot_buffer stays at width 2048, leaving it empty.
        let retry = resolve_redimension_backup(&path, "embedder", 1024, Some(Some(2048)), Ok(vec![]), false)
            .expect("retry discards stale backup");
        assert!(retry.rows.is_empty(), "deleted row must not come back on retry");
    }

    #[test]
    fn stop_before_drop_then_restart_discards_stale_backup_only_when_width_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("hot-buffer-redim-backup.json");

        let backup = RedimensionBackup {
            label: "embedder".into(),
            new_width: 1024,
            rows: vec![make_text_row("01950000-0000-7000-8000-000000000301", "OLD text")],
        };
        write_backup_atomic(&path, &backup).unwrap();

        // When hot_buffer is missing (dropped) or already redeclared at new_width (1024), keep the backup.
        assert!(!discard_stale_backup_if_undropped(&path, &backup, None).unwrap());
        assert!(path.exists());
        assert!(!discard_stale_backup_if_undropped(&path, &backup, Some(Some(1024))).unwrap());
        assert!(path.exists());

        // When hot_buffer opens at the old width (2048) or dimensionless (None), it was never
        // dropped: discard and delete the stale backup file so startup never replays old rows.
        assert!(discard_stale_backup_if_undropped(&path, &backup, Some(Some(2048))).unwrap());
        assert!(!path.exists());

        write_backup_atomic(&path, &backup).unwrap();
        assert!(discard_stale_backup_if_undropped(&path, &backup, Some(None)).unwrap());
        assert!(!path.exists());
    }

    #[test]
    fn recovery_stops_after_redeclare_at_old_width_then_second_recovery_keeps_backup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("hot-buffer-redim-backup.json");

        // Switch stopped between drops: hot_buffer dropped, node_embedding still at width 2048.
        let waiting = make_text_row("01950000-0000-7000-8000-000000000401", "waiting row");
        let mut backup = RedimensionBackup {
            label: "embedder".into(),
            new_width: 1024,
            rows: vec![waiting.clone()],
        };
        write_backup_atomic(&path, &backup).unwrap();

        // Recovery attempt 1 sees hot_buffer missing (None), updates backup.new_width to 2048
        // before redeclaring hot_buffer at 2048, and then fails before restoring rows.
        assert!(!discard_stale_backup_if_undropped(&path, &backup, None).unwrap());
        reconcile_backup_width_before_declare(&path, &mut backup, 2048).unwrap();
        assert_eq!(backup.new_width, 2048);

        // Recovery attempt 2 reloads the backup from disk and sees hot_buffer open at width 2048:
        // because backup.new_width was updated to 2048 before declare, it MUST NOT discard the backup.
        let reloaded: RedimensionBackup =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(reloaded.new_width, 2048);
        assert_eq!(reloaded.rows.len(), 1);
        assert!(!discard_stale_backup_if_undropped(&path, &reloaded, Some(Some(2048))).unwrap());
        assert!(path.exists(), "backup must stay intact for second recovery attempt");
    }

    #[tokio::test]
    async fn stop_at_map_seeding_keeps_backup_and_retry_seeds_missing_rows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("hot-buffer-redim-backup.json");

        let backup = RedimensionBackup {
            label: "embedder".into(),
            new_width: 1024,
            rows: vec![make_text_row("01950000-0000-7000-8000-000000000402", "waiting row")],
        };
        write_backup_atomic(&path, &backup).unwrap();

        // Attempt 1 stops during map seeding: pin and restore do not run, backup remains on disk.
        let mut pinned = false;
        let mut restored = false;
        let err = finish_redimension_steps(
            &path,
            || async { Err(Error::Store("simulated map seed failure".into())) },
            || async {
                pinned = true;
                Ok(())
            },
            || async {
                restored = true;
                Ok(1)
            },
        )
        .await
        .expect_err("seeding failure propagates");
        assert!(err.to_string().contains("simulated map seed failure"));
        assert!(!pinned && !restored);
        assert!(path.exists(), "backup must stay on disk when map seeding fails");

        // Retry filters out any already-present map IDs and seeds only missing nodes, then pins,
        // restores rows, and removes the backup file last.
        let seeds = vec![
            MapSeed {
                node_id: "concept:a".into(),
                category: "concept".into(),
                object_kind: None,
                modality: "text".into(),
                ts: "2026-01-01T00:00:00Z".into(),
            },
            MapSeed {
                node_id: "concept:b".into(),
                category: "concept".into(),
                object_kind: None,
                modality: "text".into(),
                ts: "2026-01-01T00:00:01Z".into(),
            },
        ];
        let existing = HashSet::from(["concept:a".to_string()]);
        let missing = filter_missing_map_seeds(seeds, &existing);
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0].node_id, "concept:b");

        let (seeded_n, restored_n) = finish_redimension_steps(
            &path,
            || async { Ok(missing.len()) },
            || async { Ok(()) },
            || async { Ok(backup.rows.len()) },
        )
        .await
        .expect("retry succeeds");
        assert_eq!((seeded_n, restored_n), (1, 1));
        assert!(!path.exists(), "backup removed last once seed, pin, and restore all succeed");
    }

    #[tokio::test]
    async fn stop_at_version_pin_keeps_backup_and_retry_completes_pin_and_restore() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state").join("hot-buffer-redim-backup.json");

        let backup = RedimensionBackup {
            label: "embedder".into(),
            new_width: 1024,
            rows: vec![make_text_row("01950000-0000-7000-8000-000000000403", "waiting row")],
        };
        write_backup_atomic(&path, &backup).unwrap();

        // Attempt 1 seeds the map, then fails at version pin before restoring rows: backup stays.
        let mut restored_called = false;
        let err = finish_redimension_steps(
            &path,
            || async { Ok(5) },
            || async { Err(Error::Store("simulated version pin failure".into())) },
            || async {
                restored_called = true;
                Ok(1)
            },
        )
        .await
        .expect_err("version pin failure propagates");
        assert!(err.to_string().contains("simulated version pin failure"));
        assert!(!restored_called, "rows are restored only after version pin succeeds");
        assert!(path.exists(), "backup must stay intact when version pin fails");

        // Retry runs seed (0 missing), pins versions, restores waiting rows, and deletes backup last.
        let order = std::sync::Mutex::new(Vec::new());
        let (seeded_n, restored_n) = finish_redimension_steps(
            &path,
            || {
                order.lock().unwrap().push("seed");
                async { Ok(0) }
            },
            || {
                order.lock().unwrap().push("pin");
                async { Ok(()) }
            },
            || {
                order.lock().unwrap().push("restore");
                async { Ok(1) }
            },
        )
        .await
        .expect("retry completes cleanly");
        assert_eq!(*order.lock().unwrap(), vec!["seed", "pin", "restore"]);
        assert_eq!((seeded_n, restored_n), (0, 1));
        assert!(!path.exists(), "backup deleted last after restore succeeds");
    }
}
