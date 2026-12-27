//! The vector map and home tables.
//!
//! [`home_layouts`] gives the eight home tables' columns, with the vector map's vector columns named
//! by the embedding task types it is handed. [`upsert_nodes`] and [`upsert_vectors`] write `nodes` and
//! the map, both keyed by node id. Every table is opened with [`open_table`], never by name through
//! the connection. Nothing here names a model, a width tied to a model, or a setup's key: a vector
//! column is named by its task type's label, and its width comes from the caller or the table.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Float64Array, RecordBatch, RecordBatchIterator,
    RecordBatchReader, StringArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase};

use crate::{open_table, sql_in, store_err, Error, Store};

/// `nodes`: one row per node, with no vector.
pub const NODES: &str = "nodes";
/// `edges`: the typed graph between nodes.
pub const EDGES: &str = "edges";
/// `node_embedding`: the vector map, one row per node.
pub const NODE_EMBEDDING: &str = "node_embedding";
/// `session_cache`: the beats.
pub const SESSION_CACHE: &str = "session_cache";
/// `narrative_summary`: the tiles.
pub const NARRATIVE_SUMMARY: &str = "narrative_summary";
/// `digest_run`: the runs.
pub const DIGEST_RUN: &str = "digest_run";
/// `session_summary`: a title and a sentence per session.
pub const SESSION_SUMMARY: &str = "session_summary";
/// `narrative_run`: every task type's setups.
pub const NARRATIVE_RUN: &str = "narrative_run";

/// The eight home tables, in the order [`home_layouts`] returns them.
pub const HOME_TABLES: [&str; 8] = [
    NODES,
    EDGES,
    NODE_EMBEDDING,
    SESSION_CACHE,
    NARRATIVE_SUMMARY,
    DIGEST_RUN,
    SESSION_SUMMARY,
    NARRATIVE_RUN,
];

/// The map's columns that are not a task type's.
const MAP_FIXED: [&str; 5] = ["node_id", "category", "object_kind", "modality", "ts"];

/// An embedding task type as the task-type file binds it: its label, which is its column's name in
/// the vector map, and the width of every vector it writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddingType {
    pub label: String,
    pub width: i32,
}

/// The seven non-vector home tables (`nodes`, `edges`, `session_cache`, `narrative_summary`,
/// `digest_run`, `session_summary`, `narrative_run`) with their columns.
pub fn dimensionless_home_layouts() -> Vec<(&'static str, SchemaRef)> {
    let s = |name: &str, nullable: bool| Field::new(name, DataType::Utf8, nullable);
    let i = |name: &str| Field::new(name, DataType::Int64, false);
    let f = |name: &str| Field::new(name, DataType::Float64, false);
    let schema = |fields: Vec<Field>| -> SchemaRef { Arc::new(Schema::new(fields)) };
    vec![
        (
            NODES,
            schema(vec![
                s("id", false),
                s("category", false),
                s("modality", false),
                s("text", false),
                s("title", false),
                s("asset_ref", false),
                s("project", false),
                s("ts_first", false),
                s("ts_last", false),
                s("meta", false),
                s("run_id", true),
                s("read_by", true),
                s("block_id", true),
                s("default_embedding", false),
                f("x"),
                f("y"),
                f("x3"),
                f("y3"),
                f("z3"),
            ]),
        ),
        (
            EDGES,
            schema(vec![
                s("id", false),
                s("src", false),
                s("dst", false),
                s("relation", false),
                f("valence"),
                f("hot"),
                f("central"),
                s("ts", false),
                s("source_session", false),
            ]),
        ),
        (
            SESSION_CACHE,
            schema(vec![
                s("id", false),
                s("session", false),
                s("fingerprint", false),
                i("seq"),
                s("text", false),
                s("ts", false),
                i("first_seq"),
                i("last_seq"),
                s("run_id", true),
            ]),
        ),
        (
            NARRATIVE_SUMMARY,
            schema(vec![
                s("id", false),
                s("session", false),
                s("narration_fp", false),
                s("rollup_fp", false),
                i("rank"),
                i("seq"),
                i("lo"),
                i("hi"),
                s("text", false),
                Field::new(
                    "children",
                    DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                    false,
                ),
                s("ts", false),
                s("run_id", false),
            ]),
        ),
        (
            DIGEST_RUN,
            // PROVENANCE INVARIANT (`digest_run.narration_fp`):
            // `digest_run.narration_fp` is the initial run-creation stamp ONLY.
            // DO NOT filter, group, or split active runs by this field — long-lived resumed runs
            // legitimately span multiple models after a model switch.
            // ALWAYS read per-item provenance (`session_cache.fingerprint` for beats,
            // `narrative_summary.{narration_fp,rollup_fp}` for tiles) joined to `narrative_run`
            // for model attribution, analytics, or Model Tournaments.
            schema(vec![s("run_id", false), s("session", false), s("narration_fp", false), s("created", false)]),
        ),
        (
            SESSION_SUMMARY,
            schema(vec![
                s("session", false),
                s("run_id", false),
                s("title", false),
                s("sentence", false),
                s("top_tile_id", false),
                i("top_rank"),
                s("model", false),
                s("created", false),
            ]),
        ),
        (
            NARRATIVE_RUN,
            schema(vec![
                s("fingerprint", false),
                s("role", false),
                s("model", false),
                s("mode", false),
                f("temp"),
                s("view", false),
                s("prompt", false),
                s("code_version", false),
                s("created", false),
                s("settings", true),
            ]),
        ),
    ]
}

/// The eight home tables, by name, with their columns; the map's vector columns come from `types`.
///
/// Refuses, naming the rule: no types; a label used twice; a label that is not lower-case letters,
/// digits and `_`, or that collides with another column; a width below 1.
pub fn home_layouts(types: &[EmbeddingType]) -> Result<Vec<(&'static str, SchemaRef)>, Error> {
    let map = map_layout(types)?;
    let mut out = dimensionless_home_layouts();
    out.insert(2, (NODE_EMBEDDING, map));
    Ok(out)
}

/// The map's columns: the key, the three filters, per type its vector, setup and status, and `ts`.
pub fn map_layout(types: &[EmbeddingType]) -> Result<SchemaRef, Error> {
    if types.is_empty() {
        return Err(Error::Config(
            "home_layouts: no embedding task types; the map needs at least one vector column".into(),
        ));
    }
    let mut taken: BTreeMap<String, String> =
        MAP_FIXED.iter().map(|c| (c.to_string(), "a column of the map".to_string())).collect();
    for t in types {
        let ok = !t.label.is_empty()
            && t.label.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
        if !ok {
            return Err(Error::Config(format!(
                "home_layouts: the label {:?} must be lower-case letters, digits and '_' only, and not empty",
                t.label
            )));
        }
        if t.width < 1 {
            return Err(Error::Config(format!(
                "home_layouts: the label {:?} has width {}; a width must be at least 1",
                t.label, t.width
            )));
        }
    }
    for (n, t) in types.iter().enumerate() {
        if types[..n].iter().any(|u| u.label == t.label) {
            return Err(Error::Config(format!("home_layouts: the label {:?} is used twice", t.label)));
        }
    }
    for t in types {
        for col in [t.label.clone(), setup_col(&t.label), status_col(&t.label)] {
            if let Some(owner) = taken.get(&col) {
                return Err(Error::Config(format!(
                    "home_layouts: the label {:?} makes the column {col:?}, which collides with {owner}",
                    t.label
                )));
            }
            taken.insert(col, format!("a column of the label {:?}", t.label));
        }
    }
    let mut fields = vec![
        Field::new("node_id", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("object_kind", DataType::Utf8, true),
        Field::new("modality", DataType::Utf8, false),
    ];
    for t in types {
        fields.push(Field::new(&t.label, vector_type(t.width), true));
        fields.push(Field::new(setup_col(&t.label), DataType::Utf8, true));
        fields.push(Field::new(status_col(&t.label), DataType::Utf8, true));
    }
    fields.push(Field::new("ts", DataType::Utf8, false));
    Ok(Arc::new(Schema::new(fields)))
}

fn vector_type(width: i32) -> DataType {
    DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), width)
}

fn setup_col(label: &str) -> String {
    format!("{label}_setup")
}

fn status_col(label: &str) -> String {
    format!("{label}_status")
}

/// Whether a node is text or an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Modality {
    Text,
    Image,
}

impl Modality {
    /// As the tables hold it.
    pub fn as_str(self) -> &'static str {
        match self {
            Modality::Text => "text",
            Modality::Image => "image",
        }
    }

    /// From the tables' word; `None` for any other.
    pub fn parse(s: &str) -> Option<Modality> {
        match s {
            "text" => Some(Modality::Text),
            "image" => Some(Modality::Image),
            _ => None,
        }
    }
}

/// What kind of `object` node a map row is, for the ones a search filters on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ObjectKind {
    Beat,
    Tile,
    Document,
}

impl ObjectKind {
    /// As the map holds it.
    pub fn as_str(self) -> &'static str {
        match self {
            ObjectKind::Beat => "beat",
            ObjectKind::Tile => "tile",
            ObjectKind::Document => "document",
        }
    }

    /// From the map's word; `None` for any other.
    pub fn parse(s: &str) -> Option<ObjectKind> {
        match s {
            "beat" => Some(ObjectKind::Beat),
            "tile" => Some(ObjectKind::Tile),
            "document" => Some(ObjectKind::Document),
            _ => None,
        }
    }
}

/// A node as `nodes` holds it. No vector.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NodeRecord {
    pub id: String,
    pub category: String,
    pub modality: Modality,
    pub text: String,
    pub title: String,
    pub asset_ref: String,
    pub project: String,
    pub ts_first: String,
    pub ts_last: String,
    /// What is left of today's JSON once the keys below are columns.
    pub meta: String,
    /// The run that minted it.
    pub run_id: Option<String>,
    /// The run whose read covered it: the read receipt.
    pub read_by: Option<String>,
    /// For a beat or tile node, the id of its `session_cache` or `narrative_summary` row.
    pub block_id: Option<String>,
    /// The label of the embedding task type that is the node's own.
    pub default_embedding: String,
    pub x: f64,
    pub y: f64,
    pub x3: f64,
    pub y3: f64,
    pub z3: f64,
}

/// Whether a vector was made by the setup that fulfils its task type now. A search passes over the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum VectorStatus {
    Current,
    NotCurrent,
}

impl VectorStatus {
    /// As the map holds it.
    pub fn as_str(self) -> &'static str {
        match self {
            VectorStatus::Current => "current",
            VectorStatus::NotCurrent => "not_current",
        }
    }
}

/// One vector, the key of the setup record it was made under (`None`: not recorded), and its status.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Embedding {
    pub vector: Vec<f32>,
    pub setup: Option<String>,
    pub status: VectorStatus,
}

/// A node's row in the vector map.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorRecord {
    pub node_id: String,
    pub category: String,
    pub object_kind: Option<ObjectKind>,
    pub modality: Modality,
    /// By embedding task type label. A label absent here is left as the row has it.
    pub vectors: BTreeMap<String, Embedding>,
}

/// What a write did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Upserted {
    pub inserted: u64,
    pub updated: u64,
    /// The table's version after the write.
    pub version: u64,
}

/// Write `nodes`, keyed by `id`: a new id is inserted, a known one replaced whole. Writing the same
/// rows twice leaves the same table: a row equal to the one stored is not written, and when no row
/// differs nothing is written and the version does not move.
///
/// Refuses, before writing anything, a row with an empty id or category, and an id given twice.
pub async fn upsert_nodes(store: &Store, rows: &[NodeRecord]) -> Result<Upserted, Error> {
    upsert_nodes_in(store, NODES, rows).await
}

/// Write the vector map, keyed by `node_id`, one row per node. A label in `vectors` sets that column,
/// its `_setup` and its `_status`; a label absent leaves them as they are; the filter columns are set
/// from the record. A row equal to the one stored is not written.
///
/// Refuses, before writing anything: a label the map has no column for, naming the columns it has;
/// a vector whose length is not the column's width, naming both; an `object_kind` on a row whose
/// category is not `object`; an empty `node_id` or one given twice. It does not check that the node
/// exists; the report does.
pub async fn upsert_vectors(store: &Store, rows: &[VectorRecord]) -> Result<Upserted, Error> {
    upsert_vectors_in(store, NODE_EMBEDDING, rows).await
}

// ---- handling an embedding task type's model change -----------------------------------------------------

/// The filter that finds the vectors of `label` made by a setup other than `keep_setup` and still marked current:
/// the rows a change of the task type's model leaves behind.
pub fn not_current_filter(label: &str, keep_setup: &str) -> Result<String, Error> {
    check_label(label)?;
    let status = status_col(label);
    let setup = setup_col(label);
    Ok(format!(
        "{status} = 'current' AND ({setup} IS NULL OR {setup} <> {})",
        crate::sql_str(keep_setup)?
    ))
}

fn check_label(label: &str) -> Result<(), Error> {
    if label.is_empty() || !label.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_') {
        return Err(Error::Store(format!("the embedding task type {label:?} is not a column name")));
    }
    Ok(())
}

/// Marks as `not_current` every vector of `label` in the map not produced by `keep_setup` so search
/// skips stale embeddings until they are regenerated. Performs a single update and returns the count
/// of updated rows without modifying other columns.
pub async fn mark_not_current(store: &Store, label: &str, keep_setup: &str) -> Result<u64, Error> {
    let filter = not_current_filter(label, keep_setup)?;
    let tbl = open_table(store, NODE_EMBEDDING).await?;
    let done = tbl
        .update()
        .only_if(filter)
        .column(status_col(label), format!("'{}'", VectorStatus::NotCurrent.as_str()))
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{NODE_EMBEDDING}: marking {label} not current: {e}")))?;
    Ok(done.rows_updated)
}

/// A map row whose `label` vector is not current: what the re-embedding needs to write it again.
#[derive(Clone, Debug, PartialEq)]
pub struct StaleVector {
    pub node_id: String,
    pub category: String,
    pub object_kind: Option<ObjectKind>,
    pub modality: Modality,
}

/// Up to `limit` map rows whose `label` vector is marked not current.
pub async fn not_current_vectors(store: &Store, label: &str, limit: usize) -> Result<Vec<StaleVector>, Error> {
    check_label(label)?;
    let tbl = open_table(store, NODE_EMBEDDING).await?;
    let batches: Vec<RecordBatch> = tbl
        .query()
        .only_if(format!("{} = 'not_current'", status_col(label)))
        .select(lancedb::query::Select::columns(&["node_id", "category", "object_kind", "modality"]))
        .limit(limit)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{NODE_EMBEDDING}: {e}")))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{NODE_EMBEDDING}: {e}")))?;
    let mut out = Vec::new();
    for b in &batches {
        let ids = str_col(b, NODE_EMBEDDING, "node_id")?;
        let cats = str_col(b, NODE_EMBEDDING, "category")?;
        let kinds = str_col(b, NODE_EMBEDDING, "object_kind")?;
        let mods = str_col(b, NODE_EMBEDDING, "modality")?;
        for i in 0..b.num_rows() {
            out.push(StaleVector {
                node_id: ids.value(i).to_string(),
                category: cats.value(i).to_string(),
                object_kind: if kinds.is_null(i) { None } else { ObjectKind::parse(kinds.value(i)) },
                modality: Modality::parse(mods.value(i)).unwrap_or(Modality::Text),
            });
        }
    }
    Ok(out)
}

// ---- nodes ---------------------------------------------------------------------------------------

const NODE_COLUMNS: [&str; 19] = [
    "id", "category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta",
    "run_id", "read_by", "block_id", "default_embedding", "x", "y", "x3", "y3", "z3",
];

pub(crate) fn check_nodes(rows: &[NodeRecord]) -> Result<(), Error> {
    let mut seen = std::collections::HashSet::new();
    for r in rows {
        if r.id.trim().is_empty() {
            return Err(Error::Store("upsert_nodes: a row has an empty id".into()));
        }
        if r.category.trim().is_empty() {
            return Err(Error::Store(format!("upsert_nodes: the row {:?} has an empty category", r.id)));
        }
        if !seen.insert(r.id.as_str()) {
            return Err(Error::Store(format!("upsert_nodes: the id {:?} is given twice", r.id)));
        }
    }
    Ok(())
}

pub(crate) async fn upsert_nodes_in(store: &Store, table: &str, rows: &[NodeRecord]) -> Result<Upserted, Error> {
    check_nodes(rows)?;
    let tbl = open_table(store, table).await?;
    let schema = tbl.schema().await.map_err(store_err)?;
    for f in schema.fields() {
        if !NODE_COLUMNS.contains(&f.name().as_str()) {
            return Err(Error::Store(format!("{table} has a column upsert_nodes does not know: {}", f.name())));
        }
    }
    let ids: Vec<String> = rows.iter().map(|r| r.id.clone()).collect();
    let have = read_where_in(&tbl, table, "id", &ids).await?;
    let mut stored: HashMap<String, NodeRecord> = HashMap::new();
    for b in &have {
        for r in decode_nodes(b, table)? {
            stored.insert(r.id.clone(), r);
        }
    }
    let (mut inserted, mut updated) = (0u64, 0u64);
    let mut write: Vec<&NodeRecord> = Vec::new();
    for r in rows {
        match stored.get(&r.id) {
            None => {
                inserted += 1;
                write.push(r);
            }
            Some(s) if !same_node(s, r) => {
                updated += 1;
                write.push(r);
            }
            Some(_) => {}
        }
    }
    if !write.is_empty() {
        let batch = encode_nodes(&write, schema.clone())?;
        merge(&tbl, "id", batch, schema).await?;
    }
    let version = tbl.version().await.map_err(store_err)?;
    Ok(Upserted { inserted, updated, version })
}

/// Equal as stored: floats compared by their bits, so a NaN coordinate does not rewrite a row forever.
fn same_node(a: &NodeRecord, b: &NodeRecord) -> bool {
    let fa = [a.x, a.y, a.x3, a.y3, a.z3].map(f64::to_bits);
    let fb = [b.x, b.y, b.x3, b.y3, b.z3].map(f64::to_bits);
    fa == fb
        && (&a.id, &a.category, a.modality, &a.text, &a.title, &a.asset_ref, &a.project)
            == (&b.id, &b.category, b.modality, &b.text, &b.title, &b.asset_ref, &b.project)
        && (&a.ts_first, &a.ts_last, &a.meta, &a.run_id, &a.read_by, &a.block_id, &a.default_embedding)
            == (&b.ts_first, &b.ts_last, &b.meta, &b.run_id, &b.read_by, &b.block_id, &b.default_embedding)
}

fn encode_nodes(rows: &[&NodeRecord], schema: SchemaRef) -> Result<RecordBatch, Error> {
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for f in schema.fields() {
        let s = |g: &dyn Fn(&NodeRecord) -> String| -> ArrayRef {
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| g(r))))
        };
        let o = |g: &dyn Fn(&NodeRecord) -> Option<String>| -> ArrayRef {
            Arc::new(StringArray::from(rows.iter().map(|r| g(r)).collect::<Vec<_>>()))
        };
        let n = |g: &dyn Fn(&NodeRecord) -> f64| -> ArrayRef {
            Arc::new(Float64Array::from_iter_values(rows.iter().map(|r| g(r))))
        };
        let col = match f.name().as_str() {
            "id" => s(&|r| r.id.clone()),
            "category" => s(&|r| r.category.clone()),
            "modality" => s(&|r| r.modality.as_str().to_string()),
            "text" => s(&|r| r.text.clone()),
            "title" => s(&|r| r.title.clone()),
            "asset_ref" => s(&|r| r.asset_ref.clone()),
            "project" => s(&|r| r.project.clone()),
            "ts_first" => s(&|r| r.ts_first.clone()),
            "ts_last" => s(&|r| r.ts_last.clone()),
            "meta" => s(&|r| r.meta.clone()),
            "run_id" => o(&|r| r.run_id.clone()),
            "read_by" => o(&|r| r.read_by.clone()),
            "block_id" => o(&|r| r.block_id.clone()),
            "default_embedding" => s(&|r| r.default_embedding.clone()),
            "x" => n(&|r| r.x),
            "y" => n(&|r| r.y),
            "x3" => n(&|r| r.x3),
            "y3" => n(&|r| r.y3),
            "z3" => n(&|r| r.z3),
            other => return Err(Error::Store(format!("nodes: no value for column {other}"))),
        };
        cols.push(col);
    }
    RecordBatch::try_new(schema, cols).map_err(store_err)
}

fn decode_nodes(b: &RecordBatch, table: &str) -> Result<Vec<NodeRecord>, Error> {
    let s = |name: &str| str_col(b, table, name);
    let n = |name: &str| f64_col(b, table, name);
    let (id, cat, modality, text, title) = (s("id")?, s("category")?, s("modality")?, s("text")?, s("title")?);
    let (asset, project, first, last, meta) = (s("asset_ref")?, s("project")?, s("ts_first")?, s("ts_last")?, s("meta")?);
    let (run, read, block, dflt) = (s("run_id")?, s("read_by")?, s("block_id")?, s("default_embedding")?);
    let (x, y, x3, y3, z3) = (n("x")?, n("y")?, n("x3")?, n("y3")?, n("z3")?);
    let opt = |a: &StringArray, i: usize| (!a.is_null(i)).then(|| a.value(i).to_string());
    let mut out = Vec::with_capacity(b.num_rows());
    for i in 0..b.num_rows() {
        out.push(NodeRecord {
            id: id.value(i).to_string(),
            category: cat.value(i).to_string(),
            modality: Modality::parse(modality.value(i)).ok_or_else(|| {
                Error::Store(format!("{table}: the row {:?} has modality {:?}", id.value(i), modality.value(i)))
            })?,
            text: text.value(i).to_string(),
            title: title.value(i).to_string(),
            asset_ref: asset.value(i).to_string(),
            project: project.value(i).to_string(),
            ts_first: first.value(i).to_string(),
            ts_last: last.value(i).to_string(),
            meta: meta.value(i).to_string(),
            run_id: opt(run, i),
            read_by: opt(read, i),
            block_id: opt(block, i),
            default_embedding: dflt.value(i).to_string(),
            x: x.value(i),
            y: y.value(i),
            x3: x3.value(i),
            y3: y3.value(i),
            z3: z3.value(i),
        });
    }
    Ok(out)
}

// ---- the map -------------------------------------------------------------------------------------

/// The map's vector columns, as its schema has them: label -> width.
pub(crate) fn vector_columns(schema: &Schema) -> BTreeMap<String, i32> {
    schema
        .fields()
        .iter()
        .filter_map(|f| match f.data_type() {
            DataType::FixedSizeList(item, w) if item.data_type() == &DataType::Float32 => {
                Some((f.name().clone(), *w))
            }
            _ => None,
        })
        .collect()
}

/// Every refusal `upsert_vectors` makes before writing, against the map's vector columns.
pub(crate) fn check_vectors(rows: &[VectorRecord], columns: &BTreeMap<String, i32>) -> Result<(), Error> {
    let has = || columns.iter().map(|(l, w)| format!("{l} ({w} wide)")).collect::<Vec<_>>().join(", ");
    let mut seen = std::collections::HashSet::new();
    for r in rows {
        if r.node_id.trim().is_empty() {
            return Err(Error::Store("upsert_vectors: a row has an empty node_id".into()));
        }
        if !seen.insert(r.node_id.as_str()) {
            return Err(Error::Store(format!("upsert_vectors: the node_id {:?} is given twice", r.node_id)));
        }
        if r.object_kind.is_some() && r.category != "object" {
            return Err(Error::Store(format!(
                "upsert_vectors: the row {:?} has object_kind {} but category {:?}; only an `object` has a kind",
                r.node_id,
                r.object_kind.unwrap().as_str(),
                r.category
            )));
        }
        for (label, e) in &r.vectors {
            let Some(width) = columns.get(label) else {
                return Err(Error::Store(format!(
                    "upsert_vectors: the map has no column {label:?}; its vector columns are: {}",
                    has()
                )));
            };
            if e.vector.len() != *width as usize {
                return Err(Error::Store(format!(
                    "upsert_vectors: the row {:?} gives {label} a vector of {} values; the column is {width} wide",
                    r.node_id,
                    e.vector.len()
                )));
            }
        }
    }
    Ok(())
}

/// A map row as stored: the three string columns of each label kept as they are.
#[derive(Clone, Debug, PartialEq)]
struct MapRow {
    category: String,
    object_kind: Option<String>,
    modality: String,
    /// label -> (vector, setup, status); a label whose three columns are all null is absent.
    cells: BTreeMap<String, (Option<Vec<f32>>, Option<String>, Option<String>)>,
    ts: String,
}

impl MapRow {
    fn same_as(&self, o: &MapRow) -> bool {
        let bits = |c: &BTreeMap<String, (Option<Vec<f32>>, Option<String>, Option<String>)>| {
            c.iter()
                .map(|(l, (v, s, t))| {
                    (l.clone(), v.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()), s.clone(), t.clone())
                })
                .collect::<Vec<_>>()
        };
        (&self.category, &self.object_kind, &self.modality) == (&o.category, &o.object_kind, &o.modality)
            && bits(&self.cells) == bits(&o.cells)
    }
}

pub(crate) async fn upsert_vectors_in(store: &Store, table: &str, rows: &[VectorRecord]) -> Result<Upserted, Error> {
    let tbl = open_table(store, table).await?;
    let schema = tbl.schema().await.map_err(store_err)?;
    let columns = vector_columns(&schema);
    check_vectors(rows, &columns)?;

    let ids: Vec<String> = rows.iter().map(|r| r.node_id.clone()).collect();
    let have = read_where_in(&tbl, table, "node_id", &ids).await?;
    let mut stored: HashMap<String, MapRow> = HashMap::new();
    for b in &have {
        for (id, row) in decode_map(b, table, &columns)? {
            stored.insert(id, row);
        }
    }

    let now = now_iso();
    let (mut inserted, mut updated) = (0u64, 0u64);
    let mut write: Vec<(String, MapRow)> = Vec::new();
    for r in rows {
        let before = stored.get(&r.node_id);
        let mut cells = before.map(|b| b.cells.clone()).unwrap_or_default();
        for (label, e) in &r.vectors {
            cells.insert(
                label.clone(),
                (Some(e.vector.clone()), e.setup.clone(), Some(e.status.as_str().to_string())),
            );
        }
        let row = MapRow {
            category: r.category.clone(),
            object_kind: r.object_kind.map(|k| k.as_str().to_string()),
            modality: r.modality.as_str().to_string(),
            cells,
            ts: now.clone(),
        };
        match before {
            None => {
                inserted += 1;
                write.push((r.node_id.clone(), row));
            }
            Some(b) if !b.same_as(&row) => {
                updated += 1;
                write.push((r.node_id.clone(), row));
            }
            Some(_) => {}
        }
    }
    if !write.is_empty() {
        let batch = encode_map(&write, schema.clone(), &columns)?;
        merge(&tbl, "node_id", batch, schema).await?;
    }
    let version = tbl.version().await.map_err(store_err)?;
    Ok(Upserted { inserted, updated, version })
}

fn encode_map(rows: &[(String, MapRow)], schema: SchemaRef, columns: &BTreeMap<String, i32>) -> Result<RecordBatch, Error> {
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for f in schema.fields() {
        let name = f.name().as_str();
        let col: ArrayRef = if let Some(width) = columns.get(name) {
            let w = *width as usize;
            let mut values: Vec<f32> = Vec::with_capacity(rows.len() * w);
            let mut valid = Vec::with_capacity(rows.len());
            for (_, r) in rows {
                match r.cells.get(name).and_then(|c| c.0.as_ref()) {
                    Some(v) => {
                        values.extend_from_slice(v);
                        valid.push(true);
                    }
                    None => {
                        values.extend(std::iter::repeat(0.0).take(w));
                        valid.push(false);
                    }
                }
            }
            let item = match f.data_type() {
                DataType::FixedSizeList(item, _) => item.clone(),
                _ => unreachable!("a vector column is a FixedSizeList"),
            };
            Arc::new(
                FixedSizeListArray::try_new(
                    item,
                    *width,
                    Arc::new(Float32Array::from(values)),
                    Some(valid.into()),
                )
                .map_err(store_err)?,
            )
        } else if let Some(label) = name.strip_suffix("_setup").filter(|l| columns.contains_key(*l)) {
            Arc::new(StringArray::from(
                rows.iter().map(|(_, r)| r.cells.get(label).and_then(|c| c.1.clone())).collect::<Vec<_>>(),
            ))
        } else if let Some(label) = name.strip_suffix("_status").filter(|l| columns.contains_key(*l)) {
            Arc::new(StringArray::from(
                rows.iter().map(|(_, r)| r.cells.get(label).and_then(|c| c.2.clone())).collect::<Vec<_>>(),
            ))
        } else {
            match name {
                "node_id" => Arc::new(StringArray::from_iter_values(rows.iter().map(|(id, _)| id.clone()))),
                "category" => Arc::new(StringArray::from_iter_values(rows.iter().map(|(_, r)| r.category.clone()))),
                "object_kind" => Arc::new(StringArray::from(
                    rows.iter().map(|(_, r)| r.object_kind.clone()).collect::<Vec<_>>(),
                )),
                "modality" => Arc::new(StringArray::from_iter_values(rows.iter().map(|(_, r)| r.modality.clone()))),
                "ts" => Arc::new(StringArray::from_iter_values(rows.iter().map(|(_, r)| r.ts.clone()))),
                other => {
                    return Err(Error::Store(format!("the map has a column upsert_vectors does not know: {other}")))
                }
            }
        };
        cols.push(col);
    }
    RecordBatch::try_new(schema, cols).map_err(store_err)
}

fn decode_map(b: &RecordBatch, table: &str, columns: &BTreeMap<String, i32>) -> Result<Vec<(String, MapRow)>, Error> {
    let id = str_col(b, table, "node_id")?;
    let cat = str_col(b, table, "category")?;
    let kind = str_col(b, table, "object_kind")?;
    let modality = str_col(b, table, "modality")?;
    let ts = str_col(b, table, "ts")?;
    let opt = |a: &StringArray, i: usize| (!a.is_null(i)).then(|| a.value(i).to_string());
    let mut per_label = Vec::new();
    for label in columns.keys() {
        let v = b
            .column_by_name(label)
            .and_then(|c| c.as_any().downcast_ref::<FixedSizeListArray>())
            .ok_or_else(|| Error::Store(format!("{table}.{label} is not a vector column")))?;
        per_label.push((label.clone(), v, str_col(b, table, &setup_col(label))?, str_col(b, table, &status_col(label))?));
    }
    let mut out = Vec::with_capacity(b.num_rows());
    for i in 0..b.num_rows() {
        let mut cells = BTreeMap::new();
        for (label, v, setup, status) in &per_label {
            let vector = (!v.is_null(i)).then(|| {
                let a = v.value(i);
                let f = a.as_any().downcast_ref::<Float32Array>().expect("a Float32 vector");
                f.values().to_vec()
            });
            let (s, t) = (opt(setup, i), opt(status, i));
            if vector.is_some() || s.is_some() || t.is_some() {
                cells.insert(label.clone(), (vector, s, t));
            }
        }
        out.push((
            id.value(i).to_string(),
            MapRow {
                category: cat.value(i).to_string(),
                object_kind: opt(kind, i),
                modality: modality.value(i).to_string(),
                cells,
                ts: ts.value(i).to_string(),
            },
        ));
    }
    Ok(out)
}

// ---- the search ----------------------------------------------------------------------------------

/// What a search keeps. An empty list means any.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MapFilter {
    pub categories: Vec<String>,
    pub object_kinds: Vec<ObjectKind>,
    pub modalities: Vec<Modality>,
}

/// One node a search found.
#[derive(Clone, Debug, PartialEq)]
pub struct MapHit {
    pub node_id: String,
    pub category: String,
    pub object_kind: Option<ObjectKind>,
    pub modality: Modality,
    /// Cosine distance.
    pub distance: f32,
}

/// The `k` current nodes nearest `query` in the map's column for `embedding_type`, nearest first.
///
/// `filter`, and `<label>_status = 'current'`, are applied before the nearest-neighbour step (a
/// prefilter), and the index is allowed to search every partition when the first ones hold fewer than
/// `k` matches, so when at least `k` current rows match, `k` come back. A row whose column is null is
/// never returned. No setup is named or filtered on: a row is skipped by its status alone.
///
/// Refuses, before searching, an `embedding_type` the map has no column for (naming the columns it
/// has) and a `query` whose length is not that column's width.
pub async fn nearest(
    store: &Store,
    embedding_type: &str,
    query: &[f32],
    filter: &MapFilter,
    k: usize,
) -> Result<Vec<MapHit>, Error> {
    nearest_in(store, NODE_EMBEDDING, embedding_type, query, filter, k).await
}

/// The prefilter `nearest` searches under: the status first, then each non-empty list.
///
/// No `<column> IS NOT NULL`: a vector search never returns a row without a vector, so omitting it
/// does not change results while avoiding a full vector-column prefilter scan on every query.
pub(crate) fn map_filter_sql(embedding_type: &str, filter: &MapFilter) -> Result<String, Error> {
    let mut parts = vec![format!("{} = 'current'", status_col(embedding_type))];
    if !filter.categories.is_empty() {
        parts.push(format!("category IN {}", sql_in(&filter.categories)?));
    }
    if !filter.object_kinds.is_empty() {
        let v: Vec<String> = filter.object_kinds.iter().map(|k| k.as_str().to_string()).collect();
        parts.push(format!("object_kind IN {}", sql_in(&v)?));
    }
    if !filter.modalities.is_empty() {
        let v: Vec<String> = filter.modalities.iter().map(|m| m.as_str().to_string()).collect();
        parts.push(format!("modality IN {}", sql_in(&v)?));
    }
    Ok(parts.join(" AND "))
}

/// Refuse an unknown task type or a query of the wrong length, naming what the map has.
pub(crate) fn check_query(columns: &BTreeMap<String, i32>, embedding_type: &str, len: usize) -> Result<(), Error> {
    let has = || columns.iter().map(|(l, w)| format!("{l} ({w} wide)")).collect::<Vec<_>>().join(", ");
    let Some(width) = columns.get(embedding_type) else {
        return Err(Error::Store(format!(
            "nearest: the map has no column for the embedding task type {embedding_type:?}; its vector columns are: {}",
            has()
        )));
    };
    if len != *width as usize {
        return Err(Error::Store(format!(
            "nearest: the query has {len} values; the map's {embedding_type} column is {width} wide"
        )));
    }
    Ok(())
}

pub(crate) async fn nearest_in(
    store: &Store,
    table: &str,
    embedding_type: &str,
    query: &[f32],
    filter: &MapFilter,
    k: usize,
) -> Result<Vec<MapHit>, Error> {
    let tbl = open_table(store, table).await?;
    let schema = tbl.schema().await.map_err(store_err)?;
    check_query(&vector_columns(&schema), embedding_type, query.len())?;
    if k == 0 {
        return Ok(Vec::new());
    }
    let predicate = map_filter_sql(embedding_type, filter)?;
    let t0 = std::time::Instant::now();
    let batches: Vec<RecordBatch> = tbl
        .vector_search(query.to_vec())
        .map_err(store_err)?
        .column(embedding_type)
        .distance_type(lancedb::DistanceType::Cosine)
        .minimum_nprobes(20)
        .map_err(store_err)?
        .maximum_nprobes(None)
        .map_err(store_err)?
        .only_if(predicate)
        .select(lancedb::query::Select::Columns(
            ["node_id", "category", "object_kind", "modality"].iter().map(|c| c.to_string()).collect(),
        ))
        .limit(k)
        .execute()
        .await
        .map_err(|e| Error::Store(format!("nearest on {table}.{embedding_type}: {e}")))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("nearest on {table}.{embedding_type}: {e}")))?;
    crate::readlog::batches(table, "nearest", t0, &batches, Some(embedding_type));
    let mut hits = Vec::new();
    for b in &batches {
        let id = str_col(b, table, "node_id")?;
        let cat = str_col(b, table, "category")?;
        let kind = str_col(b, table, "object_kind")?;
        let modality = str_col(b, table, "modality")?;
        let dist = b
            .column_by_name("_distance")
            .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
            .ok_or_else(|| Error::Store(format!("nearest on {table}: no _distance column")))?;
        for i in 0..b.num_rows() {
            hits.push(MapHit {
                node_id: id.value(i).to_string(),
                category: cat.value(i).to_string(),
                object_kind: (!kind.is_null(i)).then(|| ObjectKind::parse(kind.value(i))).flatten(),
                modality: Modality::parse(modality.value(i)).ok_or_else(|| {
                    Error::Store(format!("{table}: the row {:?} has modality {:?}", id.value(i), modality.value(i)))
                })?,
                distance: dist.value(i),
            });
        }
    }
    hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    Ok(hits)
}

// ---- shared --------------------------------------------------------------------------------------

/// The rows whose `key` is one of `ids`, every column, read in chunks so no filter grows unbounded.
pub(crate) async fn read_where_in(
    tbl: &lancedb::Table,
    table: &str,
    key: &str,
    ids: &[String],
) -> Result<Vec<RecordBatch>, Error> {
    let mut out = Vec::new();
    for chunk in ids.chunks(256) {
        let filter = format!("{key} IN {}", sql_in(chunk)?);
        let t0 = std::time::Instant::now();
        let mut got: Vec<RecordBatch> = tbl
            .query()
            .only_if(filter)
            .execute()
            .await
            .map_err(|e| Error::Store(format!("{table}: {e}")))?
            .try_collect()
            .await
            .map_err(|e| Error::Store(format!("{table}: {e}")))?;
        crate::readlog::batches(table, "query in", t0, &got, Some(key));
        out.append(&mut got);
    }
    Ok(out)
}

/// Merge-insert one batch on `key`: matched rows replaced whole, the rest inserted.
async fn merge(tbl: &lancedb::Table, key: &str, batch: RecordBatch, schema: SchemaRef) -> Result<(), Error> {
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema));
    let mut m = tbl.merge_insert(&[key]);
    m.when_matched_update_all(None).when_not_matched_insert_all();
    m.execute(reader).await.map_err(store_err)?;
    Ok(())
}

fn str_col<'a>(b: &'a RecordBatch, table: &str, name: &str) -> Result<&'a StringArray, Error> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| Error::Store(format!("{table}.{name} is not a string column")))
}

fn f64_col<'a>(b: &'a RecordBatch, table: &str, name: &str) -> Result<&'a Float64Array, Error> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
        .ok_or_else(|| Error::Store(format!("{table}.{name} is not a float64 column")))
}

/// Now, as `2026-09-27T12:34:56.789012+00:00`, the shape the tools write.
pub(crate) fn now_iso() -> String {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // civil from days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}+00:00",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60,
        d.subsec_micros()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn emb(label: &str, width: i32) -> EmbeddingType {
        EmbeddingType { label: label.into(), width }
    }

    fn names(s: &Schema) -> Vec<String> {
        s.fields().iter().map(|f| f.name().clone()).collect()
    }

    #[test]
    fn the_eight_tables_come_back_in_order_with_no_vector_on_nodes() {
        let l = home_layouts(&[emb("embedder", 2048)]).unwrap();
        assert_eq!(l.iter().map(|(n, _)| *n).collect::<Vec<_>>(), HOME_TABLES.to_vec());
        let nodes = &l[0].1;
        assert!(nodes.fields().iter().all(|f| !matches!(f.data_type(), DataType::FixedSizeList(..))));
        assert!(!names(nodes).contains(&"vector".to_string()));
        for c in ["run_id", "read_by", "block_id", "default_embedding"] {
            assert!(names(nodes).contains(&c.to_string()), "{c}");
        }
        let run = &l[7].1;
        assert!(run.field_with_name("settings").unwrap().is_nullable());
        let beats = &l[3].1;
        assert!(names(beats).contains(&"run_id".to_string()) && names(beats).contains(&"fingerprint".to_string()));
    }

    #[test]
    fn the_map_has_a_column_per_type_named_by_its_label() {
        let l = home_layouts(&[emb("embedder", 2048), emb("image_embedder", 8)]).unwrap();
        let map = &l[2].1;
        assert_eq!(
            names(map),
            [
                "node_id", "category", "object_kind", "modality", "embedder", "embedder_setup", "embedder_status",
                "image_embedder", "image_embedder_setup", "image_embedder_status", "ts"
            ]
        );
        let v = map.field_with_name("embedder").unwrap();
        assert!(v.is_nullable());
        assert_eq!(v.data_type(), &vector_type(2048));
        assert_eq!(map.field_with_name("image_embedder").unwrap().data_type(), &vector_type(8));
        for c in ["embedder_setup", "embedder_status", "object_kind"] {
            let f = map.field_with_name(c).unwrap();
            assert!(f.is_nullable() && f.data_type() == &DataType::Utf8, "{c}");
        }
        assert_eq!(vector_columns(map), BTreeMap::from([("embedder".into(), 2048), ("image_embedder".into(), 8)]));
    }

    #[test]
    fn the_layouts_refuse_naming_the_rule() {
        let e = |t: &[EmbeddingType]| home_layouts(t).unwrap_err().to_string();
        assert!(e(&[]).contains("no embedding task types"));
        assert!(e(&[emb("embedder", 4), emb("embedder", 8)]).contains("used twice"));
        assert!(e(&[emb("Embedder", 4)]).contains("lower-case letters, digits and '_'"));
        assert!(e(&[emb("em-bed", 4)]).contains("lower-case letters"));
        assert!(e(&[emb("", 4)]).contains("not empty"));
        assert!(e(&[emb("category", 4)]).contains("collides"));
        assert!(e(&[emb("ts", 4)]).contains("collides"));
        assert!(e(&[emb("a", 4), emb("a_setup", 4)]).contains("collides"));
        assert!(e(&[emb("embedder", 0)]).contains("at least 1"));
        assert!(e(&[emb("embedder", -3)]).contains("at least 1"));
    }

    fn vrec(id: &str, category: &str, kind: Option<ObjectKind>, vectors: &[(&str, usize)]) -> VectorRecord {
        VectorRecord {
            node_id: id.into(),
            category: category.into(),
            object_kind: kind,
            modality: Modality::Text,
            vectors: vectors
                .iter()
                .map(|(l, n)| {
                    (l.to_string(), Embedding { vector: vec![0.5; *n], setup: None, status: VectorStatus::Current })
                })
                .collect(),
        }
    }

    #[test]
    fn a_vector_write_is_refused_before_anything_is_written() {
        let cols = BTreeMap::from([("embedder".to_string(), 4)]);
        assert!(check_vectors(&[vrec("object:x", "object", Some(ObjectKind::Beat), &[("embedder", 4)])], &cols).is_ok());
        assert!(check_vectors(&[vrec("concept:x", "concept", None, &[])], &cols).is_ok());
        let e = check_vectors(&[vrec("a", "concept", None, &[("image", 4)])], &cols).unwrap_err().to_string();
        assert!(e.contains("no column \"image\"") && e.contains("embedder (4 wide)"), "{e}");
        let e = check_vectors(&[vrec("a", "concept", None, &[("embedder", 3)])], &cols).unwrap_err().to_string();
        assert!(e.contains("3 values") && e.contains("4 wide"), "{e}");
        let e = check_vectors(&[vrec("a", "concept", Some(ObjectKind::Tile), &[])], &cols).unwrap_err().to_string();
        assert!(e.contains("object_kind tile") && e.contains("concept"), "{e}");
        let e = check_vectors(&[vrec("a", "concept", None, &[]), vrec("a", "concept", None, &[])], &cols)
            .unwrap_err()
            .to_string();
        assert!(e.contains("given twice"), "{e}");
        assert!(check_vectors(&[vrec("", "concept", None, &[])], &cols).is_err());
    }

    fn node(id: &str, category: &str) -> NodeRecord {
        NodeRecord {
            id: id.into(),
            category: category.into(),
            modality: Modality::Text,
            text: "t".into(),
            title: "".into(),
            asset_ref: "".into(),
            project: "".into(),
            ts_first: "".into(),
            ts_last: "".into(),
            meta: "{}".into(),
            run_id: None,
            read_by: None,
            block_id: None,
            default_embedding: "embedder".into(),
            x: 0.0,
            y: 0.0,
            x3: 0.0,
            y3: 0.0,
            z3: 0.0,
        }
    }

    #[test]
    fn a_node_write_is_refused_for_an_empty_id_or_category_or_a_repeated_id() {
        assert!(check_nodes(&[node("a", "concept")]).is_ok());
        assert!(check_nodes(&[node("", "concept")]).unwrap_err().to_string().contains("empty id"));
        assert!(check_nodes(&[node("a", " ")]).unwrap_err().to_string().contains("empty category"));
        assert!(check_nodes(&[node("a", "c"), node("a", "c")]).unwrap_err().to_string().contains("twice"));
    }

    #[test]
    fn nodes_encode_and_decode_to_the_same_records() {
        let schema = home_layouts(&[emb("embedder", 4)]).unwrap()[0].1.clone();
        let mut a = node("concept:a", "concept");
        a.run_id = Some("run_1".into());
        a.x = f64::NAN;
        let b = node("object:narration:s/000001", "object");
        let batch = encode_nodes(&[&a, &b], schema).unwrap();
        let back = decode_nodes(&batch, "nodes").unwrap();
        assert!(same_node(&back[0], &a) && same_node(&back[1], &b));
        assert_eq!(back[1], b);
    }

    #[test]
    fn map_rows_encode_and_decode_keeping_a_null_vector_null() {
        let schema = home_layouts(&[emb("embedder", 2), emb("second", 3)]).unwrap()[2].1.clone();
        let cols = vector_columns(&schema);
        let full = MapRow {
            category: "object".into(),
            object_kind: Some("beat".into()),
            modality: "text".into(),
            cells: BTreeMap::from([("embedder".into(), (Some(vec![1.0, 2.0]), Some("k".into()), Some("current".into())))]),
            ts: "t".into(),
        };
        let bare = MapRow { category: "concept".into(), object_kind: None, modality: "text".into(), cells: BTreeMap::new(), ts: "t".into() };
        let batch = encode_map(&[("a".into(), full.clone()), ("b".into(), bare.clone())], schema, &cols).unwrap();
        let back = decode_map(&batch, "node_embedding", &cols).unwrap();
        assert_eq!(back, vec![("a".to_string(), full), ("b".to_string(), bare)]);
    }

    #[test]
    fn the_prefilter_is_the_status_then_each_list() {
        let f = MapFilter::default();
        assert_eq!(map_filter_sql("embedder", &f).unwrap(), "embedder_status = 'current'");
        let f = MapFilter {
            categories: vec!["concept".into(), "object".into()],
            object_kinds: vec![ObjectKind::Tile],
            modalities: vec![Modality::Image],
        };
        assert_eq!(
            map_filter_sql("embedder", &f).unwrap(),
            "embedder_status = 'current' AND category IN ('concept','object') \
             AND object_kind IN ('tile') AND modality IN ('image')"
        );
        let f = MapFilter { categories: vec!["x' OR 1=1".into()], ..Default::default() };
        assert!(map_filter_sql("embedder", &f).is_err(), "a quote is refused at the door");
    }

    #[test]
    fn a_search_is_refused_for_an_unknown_type_or_a_wrong_width() {
        let cols = BTreeMap::from([("embedder".to_string(), 2048)]);
        assert!(check_query(&cols, "embedder", 2048).is_ok());
        let e = check_query(&cols, "image_embedder", 2048).unwrap_err().to_string();
        assert!(e.contains("\"image_embedder\"") && e.contains("embedder (2048 wide)"), "{e}");
        let e = check_query(&cols, "embedder", 1024).unwrap_err().to_string();
        assert!(e.contains("1024 values") && e.contains("2048 wide"), "{e}");
    }

    #[test]
    fn the_rows_a_model_change_leaves_are_the_current_ones_another_setup_made() {
        assert_eq!(
            not_current_filter("embedder", "a5392cd577a9e271").unwrap(),
            "embedder_status = 'current' AND (embedder_setup IS NULL OR embedder_setup <> 'a5392cd577a9e271')"
        );
        assert!(not_current_filter("embedder; drop", "x").is_err());
        assert!(not_current_filter("embedder", "it's").is_err(), "a quote in a setup key is refused");
    }

    #[test]
    fn now_is_an_iso_utc_time() {
        let t = now_iso();
        assert_eq!(t.len(), "2026-09-27T12:34:56.789012+00:00".len(), "{t}");
        assert!(t.starts_with("20") && t.ends_with("+00:00") && &t[10..11] == "T", "{t}");
    }
}

/// `upsert_nodes` and `upsert_vectors` against a live table-bucket store. Ignored by default;
/// requires `S3_*` environment variables. Each test declares its own tables under fresh names
/// (`test_<nanos>_…`) in the configured namespace; the home tables are never touched.
#[cfg(test)]
mod live {
    use super::*;
    use crate::{declare_table, StoreConfig};

    fn fresh(label: &str) -> String {
        let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        format!("test_{n}_{label}")
    }

    async fn store() -> Store {
        let cfg = StoreConfig::from_env().expect("the store's S3_* values");
        assert!(!cfg.catalog.is_empty(), "S3_CATALOG must be set for these tests");
        Store::open(&cfg).await.expect("open the store")
    }

    fn layout(name: &str, types: &[EmbeddingType]) -> SchemaRef {
        home_layouts(types).unwrap().into_iter().find(|(n, _)| *n == name).unwrap().1
    }

    fn node(id: &str, title: &str) -> NodeRecord {
        NodeRecord {
            id: id.into(),
            category: "concept".into(),
            modality: Modality::Text,
            text: format!("text of {id}"),
            title: title.into(),
            asset_ref: String::new(),
            project: String::new(),
            ts_first: "2026-09-27T00:00:00Z".into(),
            ts_last: "2026-09-27T00:00:00Z".into(),
            meta: "{}".into(),
            run_id: Some("run_x".into()),
            read_by: None,
            block_id: None,
            default_embedding: "embedder".into(),
            x: 1.0,
            y: 2.0,
            x3: 0.0,
            y3: 0.0,
            z3: 0.0,
        }
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-vector-map/test-store.sh"]
    async fn nodes_insert_then_replace_whole_and_the_same_rows_twice_change_nothing() {
        let store = store().await;
        let name = fresh("nodes");
        declare_table(&store, &name, layout(NODES, &[EmbeddingType { label: "embedder".into(), width: 4 }]))
            .await
            .unwrap();
        let rows = vec![node("concept:a", "A"), node("concept:b", "B")];
        let first = upsert_nodes_in(&store, &name, &rows).await.unwrap();
        assert_eq!((first.inserted, first.updated), (2, 0));
        let again = upsert_nodes_in(&store, &name, &rows).await.unwrap();
        assert_eq!(again, Upserted { inserted: 0, updated: 0, version: first.version }, "no write, no new version");

        let mut changed = rows.clone();
        changed[1].title = "B, retitled".into();
        changed[1].read_by = Some("run_y".into());
        let third = upsert_nodes_in(&store, &name, &changed).await.unwrap();
        assert_eq!((third.inserted, third.updated), (0, 1));
        assert!(third.version > first.version);

        let tbl = open_table(&store, &name).await.unwrap();
        assert_eq!(tbl.count_rows(None).await.unwrap(), 2);
        let back = read_where_in(&tbl, &name, "id", &["concept:b".to_string()]).await.unwrap();
        assert_eq!(decode_nodes(&back[0], &name).unwrap(), vec![changed[1].clone()]);

        let e = upsert_nodes_in(&store, &name, &[node("", "x")]).await.unwrap_err();
        assert!(e.to_string().contains("empty id"));
        assert_eq!(tbl.version().await.unwrap(), third.version);
    }

    fn vrec(id: &str, vectors: Vec<(&str, Vec<f32>, VectorStatus)>) -> VectorRecord {
        VectorRecord {
            node_id: id.into(),
            category: "object".into(),
            object_kind: Some(ObjectKind::Beat),
            modality: Modality::Text,
            vectors: vectors
                .into_iter()
                .map(|(l, v, s)| (l.to_string(), Embedding { vector: v, setup: Some("k1".into()), status: s }))
                .collect(),
        }
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-vector-map/test-store.sh"]
    async fn vectors_keep_one_row_per_node_and_leave_an_absent_label_as_it_was() {
        let store = store().await;
        let name = fresh("map");
        let types = [
            EmbeddingType { label: "embedder".into(), width: 4 },
            EmbeddingType { label: "second".into(), width: 3 },
        ];
        declare_table(&store, &name, layout(NODE_EMBEDDING, &types)).await.unwrap();

        let a = vrec("object:narration:s/000001", vec![("embedder", vec![1.0, 0.0, 0.0, 0.0], VectorStatus::Current)]);
        let b = vrec("concept:b", vec![]);
        let b = VectorRecord { category: "concept".into(), object_kind: None, ..b };
        let first = upsert_vectors_in(&store, &name, &[a.clone(), b.clone()]).await.unwrap();
        assert_eq!((first.inserted, first.updated), (2, 0));
        let again = upsert_vectors_in(&store, &name, &[a.clone(), b.clone()]).await.unwrap();
        assert_eq!(again, Upserted { inserted: 0, updated: 0, version: first.version });

        // the second label only: the first stays as it was
        let a2 = vrec("object:narration:s/000001", vec![("second", vec![0.0, 1.0, 0.0], VectorStatus::NotCurrent)]);
        let third = upsert_vectors_in(&store, &name, &[a2]).await.unwrap();
        assert_eq!((third.inserted, third.updated), (0, 1));
        let tbl = open_table(&store, &name).await.unwrap();
        assert_eq!(tbl.count_rows(None).await.unwrap(), 2, "one row per node");
        let cols = vector_columns(&tbl.schema().await.unwrap());
        let back = read_where_in(&tbl, &name, "node_id", &["object:narration:s/000001".to_string()]).await.unwrap();
        let (_, row) = decode_map(&back[0], &name, &cols).unwrap().remove(0);
        assert_eq!(row.cells["embedder"], (Some(vec![1.0, 0.0, 0.0, 0.0]), Some("k1".into()), Some("current".into())));
        assert_eq!(row.cells["second"], (Some(vec![0.0, 1.0, 0.0]), Some("k1".into()), Some("not_current".into())));
        let back = read_where_in(&tbl, &name, "node_id", &["concept:b".to_string()]).await.unwrap();
        let (_, row) = decode_map(&back[0], &name, &cols).unwrap().remove(0);
        assert!(row.cells.is_empty() && row.object_kind.is_none(), "a node with no vector has null columns");

        // refused before anything is written
        let wide = vrec("x", vec![("embedder", vec![0.0; 5], VectorStatus::Current)]);
        let e = upsert_vectors_in(&store, &name, &[wide]).await.unwrap_err().to_string();
        assert!(e.contains("5 values") && e.contains("4 wide"), "{e}");
        let unknown = vrec("x", vec![("image", vec![0.0; 4], VectorStatus::Current)]);
        let e = upsert_vectors_in(&store, &name, &[unknown]).await.unwrap_err().to_string();
        assert!(e.contains("\"image\"") && e.contains("embedder (4 wide)") && e.contains("second (3 wide)"), "{e}");
        assert_eq!(tbl.version().await.unwrap(), third.version);
    }

    fn row(id: &str, category: &str, kind: Option<ObjectKind>, v: Option<Vec<f32>>, status: VectorStatus) -> VectorRecord {
        VectorRecord {
            node_id: id.into(),
            category: category.into(),
            object_kind: kind,
            modality: Modality::Text,
            vectors: v
                .map(|v| BTreeMap::from([("embedder".to_string(), Embedding { vector: v, setup: None, status })]))
                .unwrap_or_default(),
        }
    }

    /// A unit vector at `deg` degrees in the first two dimensions of four.
    fn at(deg: f32) -> Vec<f32> {
        let r = deg.to_radians();
        vec![r.cos(), r.sin(), 0.0, 0.0]
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-vector-map/test-store.sh"]
    async fn nearest_filters_first_skips_not_current_and_null_and_refuses_before_searching() {
        let store = store().await;
        let name = fresh("search");
        let types = [EmbeddingType { label: "embedder".into(), width: 4 }];
        declare_table(&store, &name, layout(NODE_EMBEDDING, &types)).await.unwrap();
        // 40 tiles fanned from 0 to 78 degrees, 5 concepts far away (at 90..), one concept near 0 but
        // not current, one node with no vector.
        let mut rows: Vec<VectorRecord> = (0..40)
            .map(|i| row(&format!("object:tile:{i:02}"), "object", Some(ObjectKind::Tile), Some(at(i as f32 * 2.0)), VectorStatus::Current))
            .collect();
        for i in 0..5 {
            rows.push(row(&format!("concept:{i}"), "concept", None, Some(at(90.0 + i as f32)), VectorStatus::Current));
        }
        rows.push(row("concept:stale", "concept", None, Some(at(0.5)), VectorStatus::NotCurrent));
        rows.push(row("concept:bare", "concept", None, None, VectorStatus::Current));
        upsert_vectors_in(&store, &name, &rows).await.unwrap();

        // no filter: nearest first, the not-current row passed over
        let hits = nearest_in(&store, &name, "embedder", &at(0.0), &MapFilter::default(), 3).await.unwrap();
        assert_eq!(hits.iter().map(|h| h.node_id.as_str()).collect::<Vec<_>>(), ["object:tile:00", "object:tile:01", "object:tile:02"]);
        assert!(hits[0].distance.abs() < 1e-5 && hits[0].distance <= hits[1].distance);
        assert_eq!(hits[0].object_kind, Some(ObjectKind::Tile));

        // a filter whose rows are all far away still gives k: it is applied before the search
        let concepts = MapFilter { categories: vec!["concept".into()], ..Default::default() };
        let hits = nearest_in(&store, &name, "embedder", &at(0.0), &concepts, 5).await.unwrap();
        assert_eq!(hits.len(), 5);
        assert!(hits.iter().all(|h| h.category == "concept" && h.node_id != "concept:stale" && h.node_id != "concept:bare"));
        // asked for more than match: every current match, and no more
        let hits = nearest_in(&store, &name, "embedder", &at(0.0), &concepts, 10).await.unwrap();
        assert_eq!(hits.len(), 5);
        let tiles = MapFilter { object_kinds: vec![ObjectKind::Tile], ..Default::default() };
        assert_eq!(nearest_in(&store, &name, "embedder", &at(90.0), &tiles, 10).await.unwrap().len(), 10);
        let images = MapFilter { modalities: vec![Modality::Image], ..Default::default() };
        assert!(nearest_in(&store, &name, "embedder", &at(0.0), &images, 10).await.unwrap().is_empty());

        // the refusals
        let e = nearest_in(&store, &name, "image_embedder", &at(0.0), &MapFilter::default(), 3).await.unwrap_err().to_string();
        assert!(e.contains("\"image_embedder\"") && e.contains("embedder (4 wide)"), "{e}");
        let e = nearest_in(&store, &name, "embedder", &[0.0; 3], &MapFilter::default(), 3).await.unwrap_err().to_string();
        assert!(e.contains("3 values") && e.contains("4 wide"), "{e}");

        // made current again, the row comes back, first
        upsert_vectors_in(&store, &name, &[row("concept:stale", "concept", None, Some(at(0.5)), VectorStatus::Current)]).await.unwrap();
        let hits = nearest_in(&store, &name, "embedder", &at(0.0), &concepts, 1).await.unwrap();
        assert_eq!(hits[0].node_id, "concept:stale");
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-vector-map/test-store.sh"]
    async fn every_home_layout_declares_and_opens_empty() {
        let store = store().await;
        let tag = fresh("home");
        for (name, schema) in home_layouts(&[EmbeddingType { label: "embedder".into(), width: 2048 }]).unwrap() {
            let t = format!("{tag}_{name}");
            declare_table(&store, &t, schema.clone()).await.unwrap_or_else(|e| panic!("{name}: {e}"));
            let tbl = open_table(&store, &t).await.unwrap();
            assert_eq!(tbl.count_rows(None).await.unwrap(), 0);
            assert_eq!(tbl.schema().await.unwrap().fields().len(), schema.fields().len(), "{name}");
        }
    }
}
