//! Declared & verified scalar and vector indexes (Guard 2a).
//!
//! Ensures every store table holds the scalar and cosine vector indexes its reads depend on,
//! without requiring a one-off migration CLI:
//! - Checks table existence first so a Day-1 zero-model boot (before `nodes`, `edges`, and
//!   `node_embedding` exist) returns an empty report cleanly.
//! - Leaves existing indexes untouched (`list_indices()`).
//! - Creates scalar indexes once a table has at least 1 row.
//! - Creates the cosine vector index on `node_embedding.<primary_label>` using `IvfSqIndexBuilder`
//!   once the column has at least 256 non-null rows (skipped cleanly below 256 rows).
//!
//! Callers running against a table-bucket store under `ONE_AT_A_TIME` should follow a non-empty
//! `created` report with [`crate::record_version_pin`] so live readers immediately open the newly
//! indexed table versions.

use std::collections::HashSet;

use lancedb::index::scalar::{BTreeIndexBuilder, BitmapIndexBuilder};
use lancedb::index::vector::IvfSqIndexBuilder;
use lancedb::index::Index;
use lancedb::DistanceType;

use crate::{Error, Store, EDGES, NODES, NODE_EMBEDDING};

/// Minimum non-null vector rows required before building an `IVF_SQ` cosine index.
pub const VECTOR_INDEX_MIN_ROWS: usize = 256;

/// What [`ensure_indexes`] created during one pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnsureIndexesReport {
    /// Human-readable labels (`"<table>.<column>"`) of indexes created in this pass.
    pub created: Vec<String>,
}

enum ScalarKind {
    BTree,
    Bitmap,
}

const SCALAR_SPECS: &[(&str, &[(&str, ScalarKind)])] = &[
    (NODES, &[("id", ScalarKind::BTree), ("category", ScalarKind::Bitmap)]),
    (
        NODE_EMBEDDING,
        &[
            ("node_id", ScalarKind::BTree),
            ("category", ScalarKind::Bitmap),
            ("object_kind", ScalarKind::Bitmap),
            ("modality", ScalarKind::Bitmap),
        ],
    ),
    (EDGES, &[("src", ScalarKind::BTree), ("dst", ScalarKind::BTree), ("ts", ScalarKind::BTree)]),
];

/// Ensure declared scalar indexes and (when `primary_label` is given and has `>= 256` non-null rows)
/// the cosine `IVF_SQ` vector index on `node_embedding.<primary_label>`.
pub async fn ensure_indexes(store: &Store, primary_label: Option<&str>) -> Result<EnsureIndexesReport, Error> {
    let mut report = EnsureIndexesReport::default();
    for (table_name, cols) in SCALAR_SPECS {
        let tbl = match open_if_present(store, table_name).await? {
            Some(t) => t,
            None => continue,
        };
        let created = ensure_scalar_indexes_on_table(&tbl, table_name, cols).await?;
        report.created.extend(created);
    }

    if let Some(label) = primary_label.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(tbl) = open_if_present(store, NODE_EMBEDDING).await? {
            if let Some(name) = ensure_vector_index_on_table(&tbl, NODE_EMBEDDING, label).await? {
                report.created.push(name);
            }
        }
    }

    Ok(report)
}

async fn open_if_present(store: &Store, table: &str) -> Result<Option<lancedb::Table>, Error> {
    match store.open_write(table).await {
        Ok(t) => Ok(Some(t)),
        Err(Error::Store(m)) if m.contains("was not found") || m.starts_with("no table ") => Ok(None),
        Err(e) => Err(e),
    }
}

async fn indexed_columns(tbl: &lancedb::Table, table: &str) -> Result<HashSet<String>, Error> {
    let existing = tbl
        .list_indices()
        .await
        .map_err(|e| Error::Store(format!("{table}: list_indices: {e}")))?;
    Ok(existing.into_iter().flat_map(|cfg| cfg.columns).collect())
}

async fn ensure_scalar_indexes_on_table(
    tbl: &lancedb::Table,
    table: &str,
    cols: &[(&str, ScalarKind)],
) -> Result<Vec<String>, Error> {
    let rows = tbl
        .count_rows(None)
        .await
        .map_err(|e| Error::Store(format!("{table}: count_rows: {e}")))?;
    if rows == 0 {
        return Ok(Vec::new());
    }
    let schema = tbl
        .schema()
        .await
        .map_err(|e| Error::Store(format!("{table}: schema: {e}")))?;
    let mut covered = indexed_columns(tbl, table).await?;
    let mut created = Vec::new();
    for (col, kind) in cols {
        if covered.contains(*col) || schema.field_with_name(col).is_err() {
            continue;
        }
        let index = match kind {
            ScalarKind::BTree => Index::BTree(BTreeIndexBuilder::default()),
            ScalarKind::Bitmap => Index::Bitmap(BitmapIndexBuilder::default()),
        };
        tbl.create_index(&[*col], index)
            .execute()
            .await
            .map_err(|e| Error::Store(format!("{table}.{col}: create scalar index: {e}")))?;
        covered.insert((*col).to_string());
        created.push(format!("{table}.{col}"));
    }
    Ok(created)
}

/// Partition count heuristic for `IVF_SQ`: `round(sqrt(rows)).clamp(1, 1024)`.
pub fn ivf_partitions(rows: usize) -> u32 {
    (rows as f64).sqrt().round().clamp(1.0, 1024.0) as u32
}

async fn ensure_vector_index_on_table(
    tbl: &lancedb::Table,
    table: &str,
    label: &str,
) -> Result<Option<String>, Error> {
    let schema = tbl
        .schema()
        .await
        .map_err(|e| Error::Store(format!("{table}: schema: {e}")))?;
    if schema.field_with_name(label).is_err() {
        return Ok(None);
    }
    let covered = indexed_columns(tbl, table).await?;
    if covered.contains(label) {
        return Ok(None);
    }
    let filter = format!("{label} IS NOT NULL");
    let non_null = tbl
        .count_rows(Some(filter))
        .await
        .map_err(|e| Error::Store(format!("{table}.{label}: count non-null rows: {e}")))?;
    if non_null < VECTOR_INDEX_MIN_ROWS {
        return Ok(None);
    }
    let parts = ivf_partitions(non_null);
    let builder = IvfSqIndexBuilder::default()
        .distance_type(DistanceType::Cosine)
        .num_partitions(parts);
    tbl.create_index(&[label], Index::IvfSq(builder))
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{table}.{label}: create IVF_SQ index: {e}")))?;
    Ok(Some(format!("{table}.{label}")))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, StringArray};
    use arrow_schema::{DataType, Field, Schema, SchemaRef};

    use super::*;

    fn map_batch(n: usize, dim: i32, start: usize) -> (SchemaRef, RecordBatch) {
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("node_id", DataType::Utf8, false),
            Field::new("category", DataType::Utf8, false),
            Field::new("object_kind", DataType::Utf8, true),
            Field::new("modality", DataType::Utf8, false),
            Field::new(
                "embedder",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
                true,
            ),
        ]));
        let ids: Vec<String> = (start..start + n).map(|i| format!("n:{i}")).collect();
        let cats = vec!["object"; n];
        let kinds = vec!["beat"; n];
        let mods = vec!["text"; n];
        let mut vals = Vec::with_capacity(n * dim as usize);
        for i in start..start + n {
            for d in 0..dim as usize {
                let angle = ((i + 1) * (d + 3)) as f32 * 0.13;
                vals.push(angle.sin() + 0.01 * (d as f32));
            }
        }
        let flat = Arc::new(Float32Array::from(vals));
        let vecs = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim,
            flat,
            None,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(StringArray::from(cats)),
                Arc::new(StringArray::from(kinds)),
                Arc::new(StringArray::from(mods)),
                Arc::new(vecs),
            ],
        )
        .unwrap();
        (schema, batch)
    }

    #[tokio::test]
    async fn scalar_and_ivf_sq_vector_indexes_respect_thresholds_and_are_idempotent() {
        let dir = std::env::temp_dir().join(format!("ensure-idx-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let conn = lancedb::connect(dir.to_str().unwrap()).execute().await.unwrap();

        // Start with 10 rows (< 256): scalar indexes created, vector index skipped.
        let (schema, batch10) = map_batch(10, 8, 0);
        let reader: Box<dyn arrow_array::RecordBatchReader + Send> =
            Box::new(RecordBatchIterator::new(vec![Ok(batch10)].into_iter(), schema.clone()));
        let tbl = conn.create_table(NODE_EMBEDDING, reader).execute().await.unwrap();

        let created_scalars = ensure_scalar_indexes_on_table(&tbl, NODE_EMBEDDING, SCALAR_SPECS[1].1).await.unwrap();
        assert_eq!(created_scalars.len(), 4);
        assert!(ensure_vector_index_on_table(&tbl, NODE_EMBEDDING, "embedder").await.unwrap().is_none());

        // Add 250 more rows (total 260 >= 256): IVF_SQ cosine vector index created.
        let (_, batch250) = map_batch(250, 8, 10);
        let reader2: Box<dyn arrow_array::RecordBatchReader + Send> =
            Box::new(RecordBatchIterator::new(vec![Ok(batch250)].into_iter(), schema.clone()));
        tbl.add(reader2).execute().await.unwrap();

        let created_vec = ensure_vector_index_on_table(&tbl, NODE_EMBEDDING, "embedder").await.unwrap();
        assert_eq!(created_vec.as_deref(), Some("node_embedding.embedder"));

        // Second pass is completely idempotent.
        assert!(ensure_scalar_indexes_on_table(&tbl, NODE_EMBEDDING, SCALAR_SPECS[1].1).await.unwrap().is_empty());
        assert!(ensure_vector_index_on_table(&tbl, NODE_EMBEDDING, "embedder").await.unwrap().is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ivf_partitions_clamps_square_root() {
        assert_eq!(ivf_partitions(256), 16);
        assert_eq!(ivf_partitions(10_000), 100);
        assert_eq!(ivf_partitions(10_000_000), 1024);
    }
}
