//! A buffer row in and out of Arrow: one [`Row`] per instance, encoded against the table's own
//! schema, column by column by name, and decoded back.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int64Array, ListArray,
    RecordBatch, StringArray, StructArray,
};
use arrow_schema::{DataType, Field, Fields, SchemaRef};

use crate::{store_err, Embedding, Error, Modality, NodeRecord, ObjectKind, Status, VectorStatus};

use super::layout::{vector_columns, BEAT, LINKS, TILE};
use super::{BeatRecord, Block, EdgeRecord, Instance, InstanceId, Provenance, TileRecord};

/// One row of the buffer. `body` is `None` exactly when the row is a removal.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Row {
    pub id: InstanceId,
    pub node_id: String,
    pub ready: bool,
    pub deleted: bool,
    /// The instance, with `ready` as the row has it; `None` on a removal.
    pub body: Option<Instance>,
    /// On a removal, its provenance; otherwise the instance's.
    pub provenance: Provenance,
    pub written_at: String,
}

impl Row {
    pub fn status(&self) -> Status {
        self.body.as_ref().map(|b| b.status).unwrap_or(Status::Passing)
    }
}

pub(crate) fn status_str(s: Status) -> &'static str {
    match s {
        Status::Passing => "passing",
        Status::Missed => "missed",
    }
}

fn parse_status(s: &str) -> Option<Status> {
    match s {
        "passing" => Some(Status::Passing),
        "missed" => Some(Status::Missed),
        _ => None,
    }
}

fn parse_vector_status(s: &str) -> Option<VectorStatus> {
    match s {
        "current" => Some(VectorStatus::Current),
        "not_current" => Some(VectorStatus::NotCurrent),
        _ => None,
    }
}

/// A cell, before it becomes a column of the field's type.
#[derive(Clone, Debug)]
pub(crate) enum Val {
    Str(Option<String>),
    I64(Option<i64>),
    F64(Option<f64>),
    Bool(Option<bool>),
    Strs(Option<Vec<String>>),
    F32s(Option<Vec<f32>>),
}

pub(crate) fn column_of(field: &Field, vals: Vec<Val>) -> Result<ArrayRef, Error> {
    let wrong = |v: &Val| Error::Store(format!("hot_buffer: column {} ({}) given {v:?}", field.name(), field.data_type()));
    Ok(match field.data_type() {
        DataType::Utf8 => {
            let mut out = Vec::with_capacity(vals.len());
            for v in &vals {
                match v {
                    Val::Str(s) => out.push(s.clone()),
                    other => return Err(wrong(other)),
                }
            }
            Arc::new(StringArray::from(out))
        }
        DataType::Int64 => {
            let mut out = Vec::with_capacity(vals.len());
            for v in &vals {
                match v {
                    Val::I64(s) => out.push(*s),
                    other => return Err(wrong(other)),
                }
            }
            Arc::new(Int64Array::from(out))
        }
        DataType::Float64 => {
            let mut out = Vec::with_capacity(vals.len());
            for v in &vals {
                match v {
                    Val::F64(s) => out.push(*s),
                    other => return Err(wrong(other)),
                }
            }
            Arc::new(Float64Array::from(out))
        }
        DataType::Boolean => {
            let mut out = Vec::with_capacity(vals.len());
            for v in &vals {
                match v {
                    Val::Bool(s) => out.push(*s),
                    other => return Err(wrong(other)),
                }
            }
            Arc::new(BooleanArray::from(out))
        }
        DataType::List(item) if item.data_type() == &DataType::Utf8 => {
            let mut offsets = vec![0i32];
            let mut values: Vec<String> = Vec::new();
            let mut valid = Vec::with_capacity(vals.len());
            for v in &vals {
                match v {
                    Val::Strs(Some(list)) => {
                        values.extend(list.iter().cloned());
                        valid.push(true);
                    }
                    Val::Strs(None) => valid.push(false),
                    other => return Err(wrong(other)),
                }
                offsets.push(values.len() as i32);
            }
            Arc::new(
                ListArray::try_new(
                    item.clone(),
                    offset_buffer(offsets),
                    Arc::new(StringArray::from_iter_values(values)),
                    Some(valid.into()),
                )
                .map_err(store_err)?,
            )
        }
        DataType::FixedSizeList(item, width) => {
            let w = *width as usize;
            let mut values: Vec<f32> = Vec::with_capacity(vals.len() * w);
            let mut valid = Vec::with_capacity(vals.len());
            for v in &vals {
                match v {
                    Val::F32s(Some(x)) if x.len() == w => {
                        values.extend_from_slice(x);
                        valid.push(true);
                    }
                    Val::F32s(None) => {
                        values.extend(std::iter::repeat(0.0).take(w));
                        valid.push(false);
                    }
                    other => return Err(wrong(other)),
                }
            }
            Arc::new(
                FixedSizeListArray::try_new(item.clone(), *width, Arc::new(Float32Array::from(values)), Some(valid.into()))
                    .map_err(store_err)?,
            )
        }
        other => return Err(Error::Store(format!("hot_buffer: no encoder for {} ({other})", field.name()))),
    })
}

/// List offsets from their running totals. `arrow-buffer` is reached through DataFusion's re-export,
/// the one arrow the lock file resolves, so the crate adds no dependency for it.
fn offset_buffer(v: Vec<i32>) -> datafusion::arrow::buffer::OffsetBuffer<i32> {
    datafusion::arrow::buffer::OffsetBuffer::new(v.into())
}

/// The struct column of `fields` with one struct per row, `None` a null struct (its children null too).
fn struct_of(fields: &Fields, rows: &[Option<Vec<(&str, Val)>>]) -> Result<StructArray, Error> {
    let mut cols = Vec::with_capacity(fields.len());
    for f in fields.iter() {
        let vals: Vec<Val> = rows
            .iter()
            .map(|r| match r {
                Some(cells) => cells
                    .iter()
                    .find(|(n, _)| *n == f.name().as_str())
                    .map(|(_, v)| v.clone())
                    .unwrap_or_else(|| null_of(f.data_type())),
                None => null_of(f.data_type()),
            })
            .collect();
        cols.push(column_of(f, vals)?);
    }
    let valid: Vec<bool> = rows.iter().map(|r| r.is_some()).collect();
    StructArray::try_new(fields.clone(), cols, Some(valid.into())).map_err(store_err)
}

pub(crate) fn null_of(t: &DataType) -> Val {
    match t {
        DataType::Int64 => Val::I64(None),
        DataType::Float64 => Val::F64(None),
        DataType::Boolean => Val::Bool(None),
        DataType::List(_) => Val::Strs(None),
        DataType::FixedSizeList(..) => Val::F32s(None),
        _ => Val::Str(None),
    }
}

pub(crate) fn beat_cells(b: &BeatRecord) -> Vec<(&'static str, Val)> {
    vec![
        ("id", Val::Str(Some(b.id.clone()))),
        ("session", Val::Str(Some(b.session.clone()))),
        ("fingerprint", Val::Str(Some(b.fingerprint.clone()))),
        ("seq", Val::I64(Some(b.seq))),
        ("text", Val::Str(Some(b.text.clone()))),
        ("ts", Val::Str(Some(b.ts.clone()))),
        ("first_seq", Val::I64(Some(b.first_seq))),
        ("last_seq", Val::I64(Some(b.last_seq))),
        ("run_id", Val::Str(b.run_id.clone())),
    ]
}

pub(crate) fn tile_cells(t: &TileRecord) -> Vec<(&'static str, Val)> {
    vec![
        ("id", Val::Str(Some(t.id.clone()))),
        ("session", Val::Str(Some(t.session.clone()))),
        ("narration_fp", Val::Str(Some(t.narration_fp.clone()))),
        ("rollup_fp", Val::Str(Some(t.rollup_fp.clone()))),
        ("rank", Val::I64(Some(t.rank))),
        ("seq", Val::I64(Some(t.seq))),
        ("lo", Val::I64(Some(t.lo))),
        ("hi", Val::I64(Some(t.hi))),
        ("text", Val::Str(Some(t.text.clone()))),
        ("children", Val::Strs(Some(t.children.clone()))),
        ("ts", Val::Str(Some(t.ts.clone()))),
        ("run_id", Val::Str(Some(t.run_id.clone()))),
    ]
}

pub(crate) fn edge_cells(e: &EdgeRecord) -> Vec<(&'static str, Val)> {
    vec![
        ("id", Val::Str(Some(e.id.clone()))),
        ("src", Val::Str(Some(e.src.clone()))),
        ("dst", Val::Str(Some(e.dst.clone()))),
        ("relation", Val::Str(Some(e.relation.clone()))),
        ("valence", Val::F64(Some(e.valence))),
        ("hot", Val::F64(Some(e.hot))),
        ("central", Val::F64(Some(e.central))),
        ("ts", Val::Str(Some(e.ts.clone()))),
        ("source_session", Val::Str(Some(e.source_session.clone()))),
        // A2: written where the table's links have the field; `struct_of`/`batch_of` take only the columns there
        ("meta", Val::Str(e.meta.clone())),
    ]
}

pub(crate) fn node_cell(n: &NodeRecord, name: &str) -> Option<Val> {
    let s = |v: &String| Val::Str(Some(v.clone()));
    Some(match name {
        "category" => s(&n.category),
        "modality" => Val::Str(Some(n.modality.as_str().to_string())),
        "text" => s(&n.text),
        "title" => s(&n.title),
        "asset_ref" => s(&n.asset_ref),
        "project" => s(&n.project),
        "ts_first" => s(&n.ts_first),
        "ts_last" => s(&n.ts_last),
        "meta" => s(&n.meta),
        "run_id" => Val::Str(n.run_id.clone()),
        "read_by" => Val::Str(n.read_by.clone()),
        "block_id" => Val::Str(n.block_id.clone()),
        "default_embedding" => s(&n.default_embedding),
        "x" => Val::F64(Some(n.x)),
        "y" => Val::F64(Some(n.y)),
        "x3" => Val::F64(Some(n.x3)),
        "y3" => Val::F64(Some(n.y3)),
        "z3" => Val::F64(Some(n.z3)),
        _ => return None,
    })
}

/// The rows as one batch of the buffer's schema.
pub(crate) fn encode(schema: &SchemaRef, rows: &[Row]) -> Result<RecordBatch, Error> {
    let vectors = vector_columns(schema);
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for f in schema.fields() {
        let name = f.name().as_str();
        let col: ArrayRef = if let Some(width) = vectors.get(name) {
            let w = *width as usize;
            let mut values: Vec<f32> = Vec::with_capacity(rows.len() * w);
            let mut valid = Vec::with_capacity(rows.len());
            for r in rows {
                match r.body.as_ref().and_then(|b| b.vectors.get(name)) {
                    Some(e) if e.vector.len() == w => {
                        values.extend_from_slice(&e.vector);
                        valid.push(true);
                    }
                    Some(e) => {
                        return Err(Error::Store(format!(
                            "hot_buffer: the instance of {:?} gives {name} {} values; the column is {w} wide",
                            r.node_id,
                            e.vector.len()
                        )))
                    }
                    None => {
                        values.extend(std::iter::repeat(0.0).take(w));
                        valid.push(false);
                    }
                }
            }
            let DataType::FixedSizeList(item, _) = f.data_type() else { unreachable!("a vector column") };
            Arc::new(
                FixedSizeListArray::try_new(item.clone(), *width, Arc::new(Float32Array::from(values)), Some(valid.into()))
                    .map_err(store_err)?,
            )
        } else if let Some(label) = name.strip_suffix("_setup").filter(|l| vectors.contains_key(*l)) {
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|r| r.body.as_ref().and_then(|b| b.vectors.get(label)).and_then(|e| e.setup.clone()))
                    .collect::<Vec<_>>(),
            ))
        } else if let Some(label) = name.strip_suffix("_status").filter(|l| vectors.contains_key(*l)) {
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|r| {
                        r.body.as_ref().and_then(|b| b.vectors.get(label)).map(|e| e.status.as_str().to_string())
                    })
                    .collect::<Vec<_>>(),
            ))
        } else if name == BEAT || name == TILE {
            let DataType::Struct(fields) = f.data_type() else { unreachable!("a struct column") };
            let cells: Vec<Option<Vec<(&str, Val)>>> = rows
                .iter()
                .map(|r| match (name, r.body.as_ref().and_then(|b| b.block.as_ref())) {
                    (BEAT, Some(Block::Beat(b))) => Some(beat_cells(b)),
                    (TILE, Some(Block::Tile(t))) => Some(tile_cells(t)),
                    _ => None,
                })
                .collect();
            Arc::new(struct_of(fields, &cells)?)
        } else if name == LINKS {
            let DataType::List(item) = f.data_type() else { unreachable!("a list column") };
            let DataType::Struct(fields) = item.data_type() else { unreachable!("a list of structs") };
            let mut offsets = vec![0i32];
            let mut cells: Vec<Option<Vec<(&str, Val)>>> = Vec::new();
            for r in rows {
                if let Some(b) = &r.body {
                    for e in &b.edges {
                        cells.push(Some(edge_cells(e)));
                    }
                }
                offsets.push(cells.len() as i32);
            }
            let values = struct_of(fields, &cells)?;
            Arc::new(
                ListArray::try_new(
                    item.clone(),
                    offset_buffer(offsets),
                    Arc::new(values),
                    None,
                )
                .map_err(store_err)?,
            )
        } else {
            let vals: Vec<Val> = rows
                .iter()
                .map(|r| -> Result<Val, Error> {
                    let b = r.body.as_ref();
                    Ok(match name {
                        "instance_id" => Val::Str(Some(r.id.0.clone())),
                        "node_id" => Val::Str(Some(r.node_id.clone())),
                        "status" => Val::Str(Some(status_str(r.status()).to_string())),
                        "ready" => Val::Bool(Some(r.ready)),
                        "deleted" => Val::Bool(Some(r.deleted)),
                        "reason" => Val::Str(b.and_then(|b| b.reason.clone())),
                        "object_kind" => Val::Str(b.and_then(|b| b.object_kind).map(|k| k.as_str().to_string())),
                        "task_type" => Val::Str(Some(r.provenance.task_type.clone())),
                        "setup" => Val::Str(r.provenance.setup.clone()),
                        "writer" => Val::Str(Some(r.provenance.writer.clone())),
                        "written_at" => Val::Str(Some(r.written_at.clone())),
                        other => match b {
                            Some(b) => node_cell(&b.node, other).ok_or_else(|| {
                                Error::Store(format!("hot_buffer has a column the writes do not know: {other}"))
                            })?,
                            None => {
                                if !NODE_CELLS.contains(&other) {
                                    return Err(Error::Store(format!(
                                        "hot_buffer has a column the writes do not know: {other}"
                                    )));
                                }
                                null_of(f.data_type())
                            }
                        },
                    })
                })
                .collect::<Result<_, _>>()?;
            column_of(f, vals)?
        };
        cols.push(col);
    }
    RecordBatch::try_new(schema.clone(), cols).map_err(store_err)
}

/// The node's columns in the buffer: every column of `nodes` but its key.
const NODE_CELLS: [&str; 18] = [
    "category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last", "meta", "run_id",
    "read_by", "block_id", "default_embedding", "x", "y", "x3", "y3", "z3",
];

// ---- decode --------------------------------------------------------------------------------------

fn col<'a, T: 'static>(b: &'a RecordBatch, name: &str) -> Result<&'a T, Error> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<T>())
        .ok_or_else(|| Error::Store(format!("hot_buffer.{name} is missing or not the expected type")))
}

fn child<'a, T: 'static>(s: &'a StructArray, name: &str) -> Result<&'a T, Error> {
    s.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<T>())
        .ok_or_else(|| Error::Store(format!("hot_buffer: the struct field {name} is missing or not the expected type")))
}

fn s_at(a: &StringArray, i: usize) -> Option<String> {
    (!a.is_null(i)).then(|| a.value(i).to_string())
}

fn need<T>(v: Option<T>, what: &str, id: &str) -> Result<T, Error> {
    v.ok_or_else(|| Error::Store(format!("hot_buffer: the instance {id} has no {what}")))
}

fn beat_at(s: &StructArray, i: usize, id: &str) -> Result<Option<BeatRecord>, Error> {
    if s.is_null(i) {
        return Ok(None);
    }
    let st = |n: &str| child::<StringArray>(s, n);
    let it = |n: &str| child::<Int64Array>(s, n);
    let int = |a: &Int64Array| (!a.is_null(i)).then(|| a.value(i));
    Ok(Some(BeatRecord {
        id: need(s_at(st("id")?, i), "beat.id", id)?,
        session: need(s_at(st("session")?, i), "beat.session", id)?,
        fingerprint: need(s_at(st("fingerprint")?, i), "beat.fingerprint", id)?,
        seq: need(int(it("seq")?), "beat.seq", id)?,
        text: need(s_at(st("text")?, i), "beat.text", id)?,
        ts: need(s_at(st("ts")?, i), "beat.ts", id)?,
        first_seq: need(int(it("first_seq")?), "beat.first_seq", id)?,
        last_seq: need(int(it("last_seq")?), "beat.last_seq", id)?,
        run_id: s_at(st("run_id")?, i),
    }))
}

fn tile_at(s: &StructArray, i: usize, id: &str) -> Result<Option<TileRecord>, Error> {
    if s.is_null(i) {
        return Ok(None);
    }
    let st = |n: &str| child::<StringArray>(s, n);
    let it = |n: &str| child::<Int64Array>(s, n);
    let int = |a: &Int64Array| (!a.is_null(i)).then(|| a.value(i));
    let children = child::<ListArray>(s, "children")?;
    let kids = if children.is_null(i) {
        Vec::new()
    } else {
        let v = children.value(i);
        let a = v.as_any().downcast_ref::<StringArray>().ok_or_else(|| Error::Store("tile.children is not text".into()))?;
        (0..a.len()).map(|j| a.value(j).to_string()).collect()
    };
    Ok(Some(TileRecord {
        id: need(s_at(st("id")?, i), "tile.id", id)?,
        session: need(s_at(st("session")?, i), "tile.session", id)?,
        narration_fp: need(s_at(st("narration_fp")?, i), "tile.narration_fp", id)?,
        rollup_fp: need(s_at(st("rollup_fp")?, i), "tile.rollup_fp", id)?,
        rank: need(int(it("rank")?), "tile.rank", id)?,
        seq: need(int(it("seq")?), "tile.seq", id)?,
        lo: need(int(it("lo")?), "tile.lo", id)?,
        hi: need(int(it("hi")?), "tile.hi", id)?,
        text: need(s_at(st("text")?, i), "tile.text", id)?,
        children: kids,
        ts: need(s_at(st("ts")?, i), "tile.ts", id)?,
        run_id: need(s_at(st("run_id")?, i), "tile.run_id", id)?,
    }))
}

fn edges_at(l: &ListArray, i: usize, id: &str) -> Result<Vec<EdgeRecord>, Error> {
    let v = l.value(i);
    let s = v.as_any().downcast_ref::<StructArray>().ok_or_else(|| Error::Store("hot_buffer.edges is not a list of structs".into()))?;
    let st = |n: &str| child::<StringArray>(s, n);
    let ft = |n: &str| child::<Float64Array>(s, n);
    let meta = s.column_by_name("meta").and_then(|c| c.as_any().downcast_ref::<StringArray>());
    let mut out = Vec::with_capacity(s.len());
    for j in 0..s.len() {
        let f = |a: &Float64Array| (!a.is_null(j)).then(|| a.value(j));
        out.push(EdgeRecord {
            id: need(s_at(st("id")?, j), "edge.id", id)?,
            src: need(s_at(st("src")?, j), "edge.src", id)?,
            dst: need(s_at(st("dst")?, j), "edge.dst", id)?,
            relation: need(s_at(st("relation")?, j), "edge.relation", id)?,
            valence: need(f(ft("valence")?), "edge.valence", id)?,
            hot: need(f(ft("hot")?), "edge.hot", id)?,
            central: need(f(ft("central")?), "edge.central", id)?,
            ts: need(s_at(st("ts")?, j), "edge.ts", id)?,
            source_session: need(s_at(st("source_session")?, j), "edge.source_session", id)?,
            // A2 (stage 3.5): a project bucket's links carry their details; the store's own have no such field
            meta: meta.and_then(|m| s_at(m, j)),
        });
    }
    Ok(out)
}

/// Every row of a batch of the buffer's schema.
pub(crate) fn decode(b: &RecordBatch) -> Result<Vec<Row>, Error> {
    let schema = b.schema();
    let vectors = vector_columns(&schema);
    let st = |n: &str| col::<StringArray>(b, n);
    let fl = |n: &str| col::<Float64Array>(b, n);
    let (iid, nid, status, reason) = (st("instance_id")?, st("node_id")?, st("status")?, st("reason")?);
    let ready = col::<BooleanArray>(b, "ready")?;
    let deleted = col::<BooleanArray>(b, "deleted")?;
    let (cat, modality, text, title, asset, project) =
        (st("category")?, st("modality")?, st("text")?, st("title")?, st("asset_ref")?, st("project")?);
    let (first, last, meta, run, read, block, dflt) =
        (st("ts_first")?, st("ts_last")?, st("meta")?, st("run_id")?, st("read_by")?, st("block_id")?, st("default_embedding")?);
    let (x, y, x3, y3, z3) = (fl("x")?, fl("y")?, fl("x3")?, fl("y3")?, fl("z3")?);
    let kind = st("object_kind")?;
    let beat = col::<StructArray>(b, BEAT)?;
    let tile = col::<StructArray>(b, TILE)?;
    let links = col::<ListArray>(b, LINKS)?;
    let (task, setup, writer, at) = (st("task_type")?, st("setup")?, st("writer")?, st("written_at")?);
    let mut per_label = Vec::new();
    for label in vectors.keys() {
        per_label.push((
            label.clone(),
            col::<FixedSizeListArray>(b, label)?,
            st(&format!("{label}_setup"))?,
            st(&format!("{label}_status"))?,
        ));
    }

    let mut out = Vec::with_capacity(b.num_rows());
    for i in 0..b.num_rows() {
        let id = iid.value(i).to_string();
        let provenance = Provenance {
            task_type: task.value(i).to_string(),
            setup: s_at(setup, i),
            writer: writer.value(i).to_string(),
        };
        let is_deleted = deleted.value(i);
        let body = if is_deleted {
            None
        } else {
            let f = |a: &Float64Array| need((!a.is_null(i)).then(|| a.value(i)), "coordinate", &id);
            let m = need(s_at(modality, i), "modality", &id)?;
            let node = NodeRecord {
                id: nid.value(i).to_string(),
                category: need(s_at(cat, i), "category", &id)?,
                modality: Modality::parse(&m)
                    .ok_or_else(|| Error::Store(format!("hot_buffer: the instance {id} has modality {m:?}")))?,
                text: need(s_at(text, i), "text", &id)?,
                title: need(s_at(title, i), "title", &id)?,
                asset_ref: need(s_at(asset, i), "asset_ref", &id)?,
                project: need(s_at(project, i), "project", &id)?,
                ts_first: need(s_at(first, i), "ts_first", &id)?,
                ts_last: need(s_at(last, i), "ts_last", &id)?,
                meta: need(s_at(meta, i), "meta", &id)?,
                run_id: s_at(run, i),
                read_by: s_at(read, i),
                block_id: s_at(block, i),
                default_embedding: need(s_at(dflt, i), "default_embedding", &id)?,
                x: f(x)?,
                y: f(y)?,
                x3: f(x3)?,
                y3: f(y3)?,
                z3: f(z3)?,
            };
            let mut vecs = BTreeMap::new();
            for (label, v, s, t) in &per_label {
                if v.is_null(i) {
                    continue;
                }
                let a = v.value(i);
                let values = a.as_any().downcast_ref::<Float32Array>().expect("a Float32 vector").values().to_vec();
                let status = s_at(t, i).and_then(|t| parse_vector_status(&t)).unwrap_or(VectorStatus::Current);
                vecs.insert(label.clone(), Embedding { vector: values, setup: s_at(s, i), status });
            }
            let block = match (beat_at(beat, i, &id)?, tile_at(tile, i, &id)?) {
                (Some(b), None) => Some(Block::Beat(b)),
                (None, Some(t)) => Some(Block::Tile(t)),
                (None, None) => None,
                (Some(_), Some(_)) => {
                    return Err(Error::Store(format!("hot_buffer: the instance {id} carries both a beat and a tile")))
                }
            };
            let st_text = status.value(i);
            Some(Instance {
                node,
                object_kind: s_at(kind, i).and_then(|k| ObjectKind::parse(&k)),
                vectors: vecs,
                block,
                edges: edges_at(links, i, &id)?,
                status: parse_status(st_text)
                    .ok_or_else(|| Error::Store(format!("hot_buffer: the instance {id} has status {st_text:?}")))?,
                reason: s_at(reason, i),
                ready: ready.value(i),
                provenance: provenance.clone(),
            })
        };
        out.push(Row {
            id: InstanceId(id),
            node_id: nid.value(i).to_string(),
            ready: ready.value(i),
            deleted: is_deleted,
            body,
            provenance,
            written_at: at.value(i).to_string(),
        });
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::hot_buffer::layout::buffer_layouts;
    use crate::{EmbeddingType, VectorStatus};

    pub(crate) fn node(id: &str, category: &str, block_id: Option<&str>) -> NodeRecord {
        NodeRecord {
            id: id.into(),
            category: category.into(),
            modality: Modality::Text,
            text: format!("text of {id}"),
            title: format!("title of {id}"),
            asset_ref: String::new(),
            project: "p".into(),
            ts_first: "2026-09-28T00:00:00+00:00".into(),
            ts_last: "2026-09-28T00:00:01+00:00".into(),
            meta: "{}".into(),
            run_id: Some("run_a".into()),
            read_by: None,
            block_id: block_id.map(Into::into),
            default_embedding: "embedder".into(),
            x: 1.5,
            y: -2.0,
            x3: 0.0,
            y3: 0.25,
            z3: 3.0,
        }
    }

    pub(crate) fn prov() -> Provenance {
        Provenance { task_type: "narrator".into(), setup: Some("setup_a".into()), writer: "test".into() }
    }

    pub(crate) fn emb(v: Vec<f32>) -> BTreeMap<String, Embedding> {
        BTreeMap::from([("embedder".to_string(), Embedding { vector: v, setup: Some("s1".into()), status: VectorStatus::Current })])
    }

    pub(crate) fn beat_instance(session: &str, seq: i64, ready: bool) -> Instance {
        let id = format!("narration:{session}/{seq:06}");
        Instance {
            node: node(&format!("object:{id}"), "object", Some(&id)),
            object_kind: Some(ObjectKind::Beat),
            vectors: emb(vec![1.0, 0.0, 0.0]),
            block: Some(Block::Beat(BeatRecord {
                id: id.clone(),
                session: session.into(),
                fingerprint: "f".into(),
                seq,
                text: "a beat".into(),
                ts: "2026-09-28T00:00:00+00:00".into(),
                first_seq: seq * 2,
                last_seq: seq * 2 + 1,
                run_id: None,
            })),
            edges: vec![EdgeRecord {
                id: format!("object:{id}|mentions|concept:x"),
                src: format!("object:{id}"),
                dst: "concept:x".into(),
                relation: "mentions".into(),
                valence: 0.5,
                hot: 1.0,
                central: 0.25,
                ts: "2026-09-28T00:00:00+00:00".into(),
                source_session: session.into(),
                meta: None,
            }],
            status: Status::Passing,
            reason: None,
            ready,
            provenance: prov(),
        }
    }

    pub(crate) fn tile_instance(session: &str, rank: i64, seq: i64) -> Instance {
        let id = format!("tile:{session}-{rank}-{seq}");
        Instance {
            node: node(&format!("object:{id}"), "object", Some(&id)),
            object_kind: Some(ObjectKind::Tile),
            vectors: emb(vec![0.0, 1.0, 0.0]),
            block: Some(Block::Tile(TileRecord {
                id: id.clone(),
                session: session.into(),
                narration_fp: String::new(),
                rollup_fp: "r".into(),
                rank,
                seq,
                lo: seq * rank,
                hi: seq * rank + 1,
                text: "a partial tile".into(),
                children: vec!["narration:s/000000".into(), "narration:s/000001".into()],
                ts: "t".into(),
                run_id: "run".into(),
            })),
            edges: vec![],
            status: Status::Passing,
            reason: None,
            ready: true,
            provenance: prov(),
        }
    }

    #[test]
    fn rows_encode_and_decode_to_the_same_instances() {
        let schema = buffer_layouts(&[EmbeddingType { label: "embedder".into(), width: 3 }]).unwrap()[0].1.clone();
        let mut missed = beat_instance("s", 3, true);
        missed.status = Status::Missed;
        missed.vectors.clear();
        missed.reason = Some("empty model answer".into());
        missed.edges.clear();
        let mut named = beat_instance("s", 4, false);
        named.node = node("concept:x", "concept", None);
        named.object_kind = None;
        named.block = None;
        named.edges[0].src = "concept:x".into();
        let bodies = [beat_instance("s", 1, false), tile_instance("s", 4, 1), missed, named];
        let mut rows: Vec<Row> = bodies
            .iter()
            .enumerate()
            .map(|(n, b)| Row {
                id: InstanceId(format!("id{n}")),
                node_id: b.node.id.clone(),
                ready: b.ready,
                deleted: false,
                body: Some(b.clone()),
                provenance: b.provenance.clone(),
                written_at: "w".into(),
            })
            .collect();
        rows.push(Row {
            id: InstanceId("id9".into()),
            node_id: "concept:gone".into(),
            ready: true,
            deleted: true,
            body: None,
            provenance: Provenance { task_type: "tool".into(), setup: None, writer: "test".into() },
            written_at: "w".into(),
        });
        let batch = encode(&schema, &rows).unwrap();
        assert_eq!(batch.num_rows(), 5);
        let back = decode(&batch).unwrap();
        assert_eq!(back, rows);
        // a removal carries nothing but its id, node id, state and provenance
        let text = batch.column_by_name("text").unwrap();
        assert!(text.is_null(4) && batch.column_by_name("beat").unwrap().is_null(4));
        assert_eq!(batch.column_by_name("edges").unwrap().as_any().downcast_ref::<ListArray>().unwrap().value(4).len(), 0);
    }
}
