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

    // 1. Snapshot remaining hot_buffer rows with old vectors stripped.
    let existing_rows = match hot_buffer_rows(store, true).await {
        Ok(r) => r,
        Err(Error::Store(m)) if m.starts_with("no table ") || m.contains("was not found") => Vec::new(),
        Err(e) => return Err(e),
    };
    let prepared_rows = prepare_rows_for_redim(existing_rows, label);
    let backup = RedimensionBackup {
        label: label.to_string(),
        new_width,
        rows: prepared_rows,
    };
    write_backup_atomic(backup_path, &backup)?;

    // 2. Snapshot node_embedding metadata (and seed any already-landed nodes not yet in the map).
    let map_seeds = collect_map_seeds(store).await?;

    // 3. Drop only hot_buffer and node_embedding through the catalog, then clear cached buffer state.
    let cfg = store.store_config();
    catalog_drop_table(cfg, &cfg.bucket, &cfg.namespace, HOT_BUFFER).await?;
    catalog_drop_table(cfg, &cfg.bucket, &cfg.namespace, NODE_EMBEDDING).await?;
    store.buffer_cache().clear().await;

    // 4. Redeclare both tables with the new width.
    declare_table(store, HOT_BUFFER, hot_schema).await?;
    declare_table(store, NODE_EMBEDDING, map_schema.clone()).await?;

    // 5. Restore snapshotted hot_buffer rows and seed node_embedding metadata rows.
    let restored_buffer_rows = insert_buffer_rows_idempotent(store, &backup.rows).await?;
    let seeded_map_rows = seed_node_embedding(store, &map_schema, &map_seeds).await?;
    store.buffer_cache().clear().await;

    // 6. Pin the fresh table versions in flush_log so live readers never look up pre-drop versions.
    record_version_pin(store).await?;

    // 7. Remove the crash-recovery backup now that all rows are safely restored.
    remove_backup_file(backup_path)?;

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
/// Ensures `hot_buffer` and `node_embedding` exist at the target width, inserts any backup rows
/// whose `instance_id` is not already present, refreshes the `flush_log` version pin, and deletes
/// the backup file. Returns the number of rows replayed (0 when no backup file exists).
pub async fn recover_redimension_backup(store: &Store, backup_path: &Path) -> Result<usize, Error> {
    if !backup_path.exists() {
        return Ok(0);
    }
    let text = std::fs::read_to_string(backup_path)
        .map_err(|e| Error::Store(format!("reading {}: {e}", backup_path.display())))?;
    let backup: RedimensionBackup = serde_json::from_str(&text)
        .map_err(|e| Error::Store(format!("parsing {}: {e}", backup_path.display())))?;

    let mut widths = read_embedding_widths(store).await?;
    widths.entry(backup.label.clone()).or_insert(backup.new_width);
    let types: Vec<EmbeddingType> =
        widths.into_iter().map(|(l, w)| EmbeddingType { label: l, width: w }).collect();
    let hot_schema = buffer_layouts(&types)?
        .into_iter()
        .find(|(n, _)| *n == HOT_BUFFER)
        .expect("buffer_layouts includes hot_buffer")
        .1;
    let map_schema = map_layout(&types)?;

    if open_table(store, HOT_BUFFER).await.is_err() {
        declare_table(store, HOT_BUFFER, hot_schema).await?;
    }
    if open_table(store, NODE_EMBEDDING).await.is_err() {
        let seeds = collect_map_seeds(store).await?;
        declare_table(store, NODE_EMBEDDING, map_schema.clone()).await?;
        seed_node_embedding(store, &map_schema, &seeds).await?;
    }

    let restored = insert_buffer_rows_idempotent(store, &backup.rows).await?;
    store.buffer_cache().clear().await;
    record_version_pin(store).await?;
    remove_backup_file(backup_path)?;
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
    let existing_ids: HashSet<String> = match hot_buffer_rows(store, true).await {
        Ok(have) => have.into_iter().map(|r| r.id.0).collect(),
        Err(_) => HashSet::new(),
    };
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
}
