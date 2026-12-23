//! The Hot Buffer's columns and the flush log's (part 6).
//!
//! Every payload column carries the name and type of its home table's column: the node's columns come
//! from `nodes`, the vector columns from the map, the `beat` and `tile` structs from `session_cache`
//! and `narrative_summary`, and each item of `edges` from `edges`, all as [`home_layouts`] gives them.
//! Inside the buffer every payload column is nullable, because a removal carries none of them.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef};

use crate::{
    dimensionless_home_layouts, home_layouts, EmbeddingType, Error, EDGES, NARRATIVE_SUMMARY, NODES, NODE_EMBEDDING,
    SESSION_CACHE,
};

use super::{FLUSH_LOG, HOT_BUFFER};

/// The provenance columns, last.
pub(crate) const PROVENANCE: [&str; 4] = ["task_type", "setup", "writer", "written_at"];
/// The block and link columns.
pub(crate) const BEAT: &str = "beat";
pub(crate) const TILE: &str = "tile";
pub(crate) const LINKS: &str = "edges";

/// `hot_buffer` and `flush_log`, with their columns, for these embedding task types.
///
/// Refuses what `home_layouts` refuses, naming the rule, and a label whose vector, `_setup` or
/// `_status` column would collide with one of the buffer's own columns.
pub fn buffer_layouts(types: &[EmbeddingType]) -> Result<Vec<(&'static str, SchemaRef)>, Error> {
    buffer_layouts_inner(types, false)
}

/// Like [`buffer_layouts`], but accepts an empty `types` slice to declare a dimensionless
/// `hot_buffer` (no vector columns yet) alongside `flush_log` for zero-embedder boots.
pub fn buffer_layouts_optional(types: &[EmbeddingType]) -> Result<Vec<(&'static str, SchemaRef)>, Error> {
    buffer_layouts_inner(types, true)
}

fn buffer_layouts_inner(types: &[EmbeddingType], allow_empty: bool) -> Result<Vec<(&'static str, SchemaRef)>, Error> {
    let (nodes, map_opt, beats, tiles, edges) = if types.is_empty() && allow_empty {
        let home = dimensionless_home_layouts();
        let table = |name: &str| -> SchemaRef {
            home.iter().find(|(n, _)| *n == name).map(|(_, s)| s.clone()).expect("dimensionless home table")
        };
        (table(NODES), None, table(SESSION_CACHE), table(NARRATIVE_SUMMARY), table(EDGES))
    } else {
        let home = home_layouts(types).map_err(|e| match e {
            Error::Config(m) => Error::Config(format!("buffer_layouts: {m}")),
            other => other,
        })?;
        let table = |name: &str| -> SchemaRef {
            home.iter().find(|(n, _)| *n == name).map(|(_, s)| s.clone()).expect("home_layouts names every home table")
        };
        (table(NODES), Some(table(NODE_EMBEDDING)), table(SESSION_CACHE), table(NARRATIVE_SUMMARY), table(EDGES))
    };

    let mut fields: Vec<Field> = vec![
        Field::new("instance_id", DataType::Utf8, false),
        Field::new("node_id", DataType::Utf8, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("ready", DataType::Boolean, false),
        Field::new("deleted", DataType::Boolean, false),
        Field::new("reason", DataType::Utf8, true),
    ];
    // the node: every column of `nodes` but its key, which is `node_id` here
    for f in nodes.fields().iter().filter(|f| f.name() != "id") {
        fields.push(nullable(f));
    }
    // the vector: `object_kind` and each task type's three columns, as the map has them
    let mut own: BTreeMap<String, &'static str> = BTreeMap::new();
    for f in &fields {
        own.insert(f.name().clone(), "a column of the Hot Buffer");
    }
    for extra in ["object_kind", BEAT, TILE, LINKS].iter().chain(PROVENANCE.iter()) {
        own.insert(extra.to_string(), "a column of the Hot Buffer");
    }
    let object_kind_field = match &map_opt {
        Some(map) => nullable(map.field_with_name("object_kind").map_err(|e| Error::Config(e.to_string()))?),
        None => Field::new("object_kind", DataType::Utf8, true),
    };
    fields.push(object_kind_field);
    if let Some(map) = &map_opt {
        for t in types {
            for col in [t.label.clone(), format!("{}_setup", t.label), format!("{}_status", t.label)] {
                if let Some(owner) = own.get(&col) {
                    return Err(Error::Config(format!(
                        "buffer_layouts: the label {:?} makes the column {col:?}, which collides with {owner}",
                        t.label
                    )));
                }
                let f = map.field_with_name(&col).map_err(|e| Error::Config(e.to_string()))?;
                fields.push(nullable(f));
            }
        }
    }
    // the block: at most one of the two, each a struct of its home table's columns
    fields.push(Field::new(BEAT, DataType::Struct(nullable_fields(&beats)), true));
    fields.push(Field::new(TILE, DataType::Struct(nullable_fields(&tiles)), true));
    // the links: a list, never null, of `edges` rows
    let item = Field::new("item", DataType::Struct(nullable_fields(&edges)), true);
    fields.push(Field::new(LINKS, DataType::List(Arc::new(item)), false));
    // provenance
    fields.push(Field::new("task_type", DataType::Utf8, false));
    fields.push(Field::new("setup", DataType::Utf8, true));
    fields.push(Field::new("writer", DataType::Utf8, false));
    fields.push(Field::new("written_at", DataType::Utf8, false));

    let s = |name: &str| Field::new(name, DataType::Utf8, false);
    let log = Schema::new(vec![
        s("flush_id"),
        s("started"),
        s("finished"),
        s("version"),
        s("landed"),
        Field::new("checked_in", DataType::Int64, false),
        s("missed"),
        s("left"),
    ]);
    Ok(vec![(HOT_BUFFER, Arc::new(Schema::new(fields))), (FLUSH_LOG, Arc::new(log))])
}

fn nullable(f: &Field) -> Field {
    Field::new(f.name(), f.data_type().clone(), true)
}

fn nullable_fields(s: &Schema) -> Fields {
    s.fields().iter().map(|f| nullable(f)).collect::<Vec<_>>().into()
}

/// The buffer's vector columns, as its schema has them: label -> width.
pub(crate) fn vector_columns(schema: &Schema) -> BTreeMap<String, i32> {
    schema
        .fields()
        .iter()
        .filter_map(|f| match f.data_type() {
            DataType::FixedSizeList(item, w) if item.data_type() == &DataType::Float32 => Some((f.name().clone(), *w)),
            _ => None,
        })
        .collect()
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
    fn the_buffer_has_the_columns_of_part_6_in_order() {
        let l = buffer_layouts(&[emb("embedder", 2048)]).unwrap();
        assert_eq!(l.iter().map(|(n, _)| *n).collect::<Vec<_>>(), vec![HOT_BUFFER, FLUSH_LOG]);
        let b = &l[0].1;
        assert_eq!(
            names(b),
            [
                "instance_id", "node_id", "status", "ready", "deleted", "reason", "category", "modality", "text",
                "title", "asset_ref", "project", "ts_first", "ts_last", "meta", "run_id", "read_by", "block_id",
                "default_embedding", "x", "y", "x3", "y3", "z3", "object_kind", "embedder", "embedder_setup",
                "embedder_status", "beat", "tile", "edges", "task_type", "setup", "writer", "written_at"
            ]
        );
        for c in ["instance_id", "node_id", "status", "ready", "deleted", "edges", "task_type", "writer", "written_at"] {
            assert!(!b.field_with_name(c).unwrap().is_nullable(), "{c} is not null");
        }
        for c in ["reason", "category", "text", "x", "z3", "object_kind", "embedder", "beat", "tile", "setup"] {
            assert!(b.field_with_name(c).unwrap().is_nullable(), "{c} is nullable");
        }
        assert_eq!(vector_columns(b), BTreeMap::from([("embedder".to_string(), 2048)]));
        let home = home_layouts(&[emb("embedder", 2048)]).unwrap();
        // every payload column has its home column's name and type
        let nodes = &home[0].1;
        for f in nodes.fields().iter().filter(|f| f.name() != "id") {
            assert_eq!(b.field_with_name(f.name()).unwrap().data_type(), f.data_type(), "{}", f.name());
        }
        let beat = b.field_with_name("beat").unwrap();
        let DataType::Struct(bf) = beat.data_type() else { panic!("beat is a struct") };
        assert_eq!(
            bf.iter().map(|f| (f.name().clone(), f.data_type().clone())).collect::<Vec<_>>(),
            home[3].1.fields().iter().map(|f| (f.name().clone(), f.data_type().clone())).collect::<Vec<_>>()
        );
        let tile = b.field_with_name("tile").unwrap();
        let DataType::Struct(tf) = tile.data_type() else { panic!("tile is a struct") };
        assert_eq!(tf.len(), home[4].1.fields().len());
        let DataType::List(item) = b.field_with_name("edges").unwrap().data_type().clone() else { panic!("a list") };
        let DataType::Struct(ef) = item.data_type() else { panic!("of structs") };
        assert_eq!(
            ef.iter().map(|f| f.name().clone()).collect::<Vec<_>>(),
            names(&home[1].1)
        );
    }

    #[test]
    fn the_flush_log_has_its_eight_columns() {
        let l = buffer_layouts(&[emb("embedder", 4)]).unwrap();
        assert_eq!(
            names(&l[1].1),
            ["flush_id", "started", "finished", "version", "landed", "checked_in", "missed", "left"]
        );
    }

    #[test]
    fn a_second_type_adds_its_three_columns_and_no_name_holds_a_model() {
        let l = buffer_layouts(&[emb("embedder", 8), emb("image_embedder", 4)]).unwrap();
        let n = names(&l[0].1);
        for c in ["embedder", "embedder_setup", "embedder_status", "image_embedder", "image_embedder_setup", "image_embedder_status"] {
            assert!(n.contains(&c.to_string()), "{c}");
        }
        for name in n.iter().chain(names(&l[1].1).iter()) {
            for bad in ["qwen", "model", "2048", "fingerprint", "fp"] {
                assert!(!name.contains(bad), "{name} holds {bad}");
            }
        }
    }

    #[test]
    fn the_layouts_refuse_what_home_layouts_refuses_and_a_collision_with_the_buffer() {
        let e = buffer_layouts(&[]).unwrap_err().to_string();
        assert!(e.contains("buffer_layouts") && e.contains("no embedding task types"), "{e}");
        let e = buffer_layouts(&[emb("Embedder", 4)]).unwrap_err().to_string();
        assert!(e.contains("lower-case"), "{e}");
        let e = buffer_layouts(&[emb("embedder", 0)]).unwrap_err().to_string();
        assert!(e.contains("at least 1"), "{e}");
        let e = buffer_layouts(&[emb("embedder", 4), emb("embedder", 4)]).unwrap_err().to_string();
        assert!(e.contains("used twice"), "{e}");
        let e = buffer_layouts(&[emb("setup", 4)]).unwrap_err().to_string();
        assert!(e.contains("\"setup\"") && e.contains("collides"), "{e}");
        let e = buffer_layouts(&[emb("text", 4)]).unwrap_err().to_string();
        assert!(e.contains("\"text\"") && e.contains("collides with a column of the Hot Buffer"), "{e}");
        let e = buffer_layouts(&[emb("deleted", 4)]).unwrap_err().to_string();
        assert!(e.contains("collides with a column of the Hot Buffer"), "{e}");
    }
}
