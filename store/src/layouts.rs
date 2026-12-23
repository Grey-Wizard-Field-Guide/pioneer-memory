//! The store's table layouts, declared once through the catalog.
//!
//! A table-bucket store holds every table by its path, and a table there exists only once it is
//! declared through the catalog ([`declare_table`]). [`store_layouts`] gives every table a store
//! runs on, with its columns: the eight home tables (`home_layouts`) with `status` on the beats and
//! tiles tables, the Hot Buffer and flush log (`buffer_layouts`), `edge_removals`, and the tables
//! written directly by the service and tools (`raw`, `jobs`, `session_stats`, `assets`, and
//! `parse_error`). [`declare_missing`] declares any table a store does not hold yet and leaves every
//! existing table untouched.
//!
//! Nothing here names a model, a width tied to a model, or a setup's key: the vector columns come from
//! the embedding task types the task-type file binds ([`embedding_types`]).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema, SchemaRef};

use crate::{
    buffer_layouts, buffer_layouts_optional, declare_table, dimensionless_home_layouts, home_layouts, open_table,
    session_stats_schema, EmbeddingType, Error, Store, NARRATIVE_SUMMARY, NODE_EMBEDDING, SESSION_CACHE, SESSION_STATS,
};

/// The embedding task types a task-type file binds: every section whose `kind` is `embedding`, by its
/// label, with its `width`. Refuses a file it cannot read, and an embedding section with no whole
/// `width` of at least 1, naming the section.
pub fn embedding_types(roles_file: &Path) -> Result<Vec<EmbeddingType>, Error> {
    let out = embedding_types_optional(roles_file)?;
    if out.is_empty() {
        return Err(Error::Config(format!("the task-type file {} binds no embedding task type", roles_file.display())));
    }
    Ok(out)
}

/// Like [`embedding_types`], but allows zero bound embedding sections (returning an empty `Vec`) and
/// treats a missing file as empty when zero-model Day-1 boot is enabled. Still refuses malformed TOML
/// or an embedding section with an invalid width.
pub fn embedding_types_optional(roles_file: &Path) -> Result<Vec<EmbeddingType>, Error> {
    let text = match std::fs::read_to_string(roles_file) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(Error::Config(format!("the task-type file {}: {e}", roles_file.display()))),
    };
    let doc: toml::Table =
        text.parse().map_err(|e| Error::Config(format!("the task-type file {}: {e}", roles_file.display())))?;
    let mut out = Vec::new();
    for (label, sec) in &doc {
        let Some(sec) = sec.as_table() else { continue };
        if sec.get("kind").and_then(|v| v.as_str()) != Some("embedding") {
            continue;
        }
        let width = match sec.get("width") {
            None => continue,
            Some(toml::Value::Integer(w)) if *w >= 1 && *w <= i32::MAX as i64 => *w as i32,
            other => {
                return Err(Error::Config(format!(
                    "the task-type file {}: [{label}] is an embedding with width {other:?}; it needs a whole width of at least 1",
                    roles_file.display()
                )))
            }
        };
        out.push(EmbeddingType { label: label.clone(), width });
    }
    Ok(out)
}

/// Clean 5-column metadata-only schema for S3-native `assets`.
///
/// Raw bytes live in standard SeaweedFS S3 (`S3_ASSETS_BUCKET/assets/<sha256>`); Lance holds only
/// lightweight metadata + bucket-relative `s3_key` (no `data` column).
pub fn assets_s3_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("sha256", DataType::Utf8, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("mime", DataType::Utf8, false),
        Field::new("byte_len", DataType::Int64, false),
        Field::new("s3_key", DataType::Utf8, true),
    ]))
}

/// The tables the service and the tools write directly, with the columns today's stores give them
/// (`inputs/tools/schema.py`): `raw`, `jobs`, `session_stats`, `assets`, `parse_error`.
pub fn service_layouts() -> Vec<(&'static str, SchemaRef)> {
    service_layouts_for(false)
}

/// Like [`service_layouts`], declaring `assets` as the 5-column S3-native metadata-only schema
/// when `s3_assets` is true (`DT_FLAG_S3_ASSETS=1`).
pub fn service_layouts_for(s3_assets: bool) -> Vec<(&'static str, SchemaRef)> {
    let s = |n: &str| Field::new(n, DataType::Utf8, false);
    let i = |n: &str| Field::new(n, DataType::Int64, false);
    let list = |n: &str| Field::new(n, DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))), false);
    let schema = |f: Vec<Field>| -> SchemaRef { Arc::new(Schema::new(f)) };
    vec![
        (
            "raw",
            schema(vec![
                s("id"),
                s("session"),
                i("seq"),
                s("role"),
                s("text"),
                s("source"),
                s("title"),
                s("kind"),
                s("ts"),
                s("project"),
                s("created"),
                Field::new("is_subagent", DataType::Boolean, false),
                // Fork fingerprint; null for older rows written before tree tracking was populated
                Field::new("tree_fp", DataType::Utf8, true),
            ]),
        ),
        (
            "jobs",
            schema(vec![
                s("id"),
                s("kind"),
                s("session"),
                s("fingerprint"),
                s("status"),
                s("detail"),
                s("started"),
                s("finished"),
                s("host"),
                i("pid"),
                s("token"),
            ]),
        ),
        (SESSION_STATS, session_stats_schema()),
        (
            "assets",
            if s3_assets {
                assets_s3_schema()
            } else {
                schema(vec![s("sha256"), s("kind"), s("mime"), Field::new("data", DataType::Binary, false), i("byte_len")])
            },
        ),
        (
            "parse_error",
            schema(vec![
                s("id"),
                s("ts"),
                s("kind"),
                s("stage"),
                s("session"),
                s("run_id"),
                s("narration_fp"),
                s("rollup_fp"),
                s("model"),
                i("rank"),
                i("seq"),
                i("lo"),
                i("hi"),
                s("tile_id"),
                list("children"),
                i("attempt"),
                i("thinking_budget"),
                i("max_tokens"),
                s("signal"),
                s("verdict"),
                s("text"),
                s("outcome"),
                s("code_version"),
            ]),
        ),
    ]
}

/// The tables whose layouts depend on bound embedding widths (the eight home tables with `status` on
/// blocks, the Hot Buffer + flush log, and `edge_removals`). Separate from [`service_layouts`] so a
/// Day-1 zero-model boot can declare service tables (`raw`, `jobs`, `session_stats`, `assets`,
/// `parse_error`) before any embedder is connected.
pub fn vector_table_layouts(types: &[EmbeddingType]) -> Result<Vec<(&'static str, SchemaRef)>, Error> {
    let mut out = Vec::new();
    for (name, schema) in home_layouts(types)? {
        if name == SESSION_CACHE || name == NARRATIVE_SUMMARY {
            let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
            fields.push(Field::new("status", DataType::Utf8, true));
            out.push((name, Arc::new(Schema::new(fields)) as SchemaRef));
        } else {
            out.push((name, schema));
        }
    }
    out.extend(buffer_layouts(types)?);
    out.push((crate::EDGE_REMOVALS, crate::edge_removal_layout()));
    Ok(out)
}

/// Every table a store runs on, with its columns, for these embedding task types:
/// [`vector_table_layouts`] plus [`service_layouts`]. Refuses what `home_layouts` refuses.
pub fn store_layouts(types: &[EmbeddingType]) -> Result<Vec<(&'static str, SchemaRef)>, Error> {
    store_layouts_for(types, false)
}

/// All dimensionless tables declared on a zero-embedder boot: the seven non-vector home tables
/// (with nullable `status` on beats and tiles), a dimensionless `hot_buffer` + `flush_log`,
/// `edge_removals`, and the service tables (`raw`, `jobs`, `session_stats`, `assets`, `parse_error`).
/// Only `node_embedding` waits for the first embedding width.
pub fn day1_dimensionless_layouts(s3_assets: bool) -> Vec<(&'static str, SchemaRef)> {
    let mut out = Vec::new();
    for (name, schema) in dimensionless_home_layouts() {
        if name == SESSION_CACHE || name == NARRATIVE_SUMMARY {
            let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
            fields.push(Field::new("status", DataType::Utf8, true));
            out.push((name, Arc::new(Schema::new(fields)) as SchemaRef));
        } else {
            out.push((name, schema));
        }
    }
    out.extend(buffer_layouts_optional(&[]).expect("dimensionless buffer layouts"));
    out.push((crate::EDGE_REMOVALS, crate::edge_removal_layout()));
    out.extend(service_layouts_for(s3_assets));
    out
}

/// Inspect the live `node_embedding` table's Arrow schema and return its vector columns (`label -> width`).
/// Returns an empty map if `node_embedding` does not exist yet.
pub async fn read_embedding_widths(store: &Store) -> Result<BTreeMap<String, i32>, Error> {
    let tbl = match open_table(store, NODE_EMBEDDING).await {
        Ok(t) => t,
        Err(Error::Store(m)) if m.starts_with("no table ") || m.contains("was not found") => {
            return Ok(BTreeMap::new());
        }
        Err(e) => return Err(e),
    };
    let schema = tbl.schema().await.map_err(|e| Error::Store(format!("{NODE_EMBEDDING}: schema: {e}")))?;
    Ok(crate::vector_map::vector_columns(&schema))
}

/// Like [`store_layouts`], using the 5-column S3-native `assets` schema when `s3_assets` is true.
pub fn store_layouts_for(types: &[EmbeddingType], s3_assets: bool) -> Result<Vec<(&'static str, SchemaRef)>, Error> {
    let mut out = vector_table_layouts(types)?;
    out.extend(service_layouts_for(s3_assets));
    Ok(out)
}

/// What [`declare_missing`] did with one table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeclaredTable {
    /// It was not there, and is now declared, empty, with the layout's columns.
    Declared(String),
    /// It was there already and was left as it is, whatever its columns.
    AlreadyThere(String),
}

/// Declare, through the catalog, each of `layouts` the store does not hold yet; leave every table it
/// holds untouched (its columns are not compared: a table declared before with other columns is the
/// caller's to see). A table-bucket store only; a plain store is refused, naming the rule.
pub async fn declare_missing(store: &Store, layouts: &[(&str, SchemaRef)]) -> Result<Vec<DeclaredTable>, Error> {
    if !store.is_table_bucket() {
        return Err(Error::Config(
            "declare_missing: the store names no catalog (S3_CATALOG); only a table bucket's tables are declared".into(),
        ));
    }
    let mut out = Vec::new();
    for (name, schema) in layouts {
        match open_table(store, name).await {
            Ok(_) => out.push(DeclaredTable::AlreadyThere(name.to_string())),
            Err(Error::Store(m)) if m.starts_with("no table ") => {
                declare_table(store, name, schema.clone()).await?;
                out.push(DeclaredTable::Declared(name.to_string()));
            }
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

/// Generalized idempotent additive-column evolution (Guard 2b).
///
/// Inspects an existing Lance table's Arrow schema against `expected`:
/// - Any field already present with a **different** `DataType` returns an explicit `Err(Error::Store)`.
/// - Any field missing from the table that is **non-nullable** in `expected` returns an explicit
///   `Err(Error::Store)` (cannot be safely filled with nulls).
/// - Any missing **nullable** fields are appended in a single idempotent `NewColumnTransform::AllNulls`
///   commit, returning the list of added column names.
/// - A table that does not exist yet is a clean no-op returning `Ok(vec![])`.
pub async fn ensure_nullable_columns(
    store: &Store,
    table: &str,
    expected: &SchemaRef,
) -> Result<Vec<String>, Error> {
    let tbl = match store.open_write(table).await {
        Ok(t) => t,
        Err(Error::Store(m)) if m.contains("was not found") || m.starts_with("no table ") => {
            return Ok(Vec::new());
        }
        Err(e) => return Err(e),
    };
    ensure_nullable_columns_on_table(&tbl, table, expected).await
}

pub(crate) async fn ensure_nullable_columns_on_table(
    tbl: &lancedb::Table,
    table: &str,
    expected: &SchemaRef,
) -> Result<Vec<String>, Error> {
    let current = tbl.schema().await.map_err(|e| Error::Store(format!("{table}: schema: {e}")))?;
    let mut missing_fields: Vec<Field> = Vec::new();
    for field in expected.fields() {
        match current.field_with_name(field.name()) {
            Ok(existing) => {
                if existing.data_type() != field.data_type() {
                    return Err(Error::Store(format!(
                        "{table}.{}: column type mismatch (existing {:?}, expected {:?})",
                        field.name(),
                        existing.data_type(),
                        field.data_type()
                    )));
                }
            }
            Err(_) => {
                // Rollback safety: a migrated 5-column S3-native `assets` table intentionally omits
                // legacy `data: Binary` (having `s3_key` instead). Allow booting cleanly even when
                // `DT_FLAG_S3_ASSETS` is toggled off so readers continue serving S3-backed assets.
                if table == "assets" && field.name() == "data" && current.field_with_name("s3_key").is_ok() {
                    continue;
                }
                if !field.is_nullable() {
                    return Err(Error::Store(format!(
                        "{table}.{}: missing required non-nullable column cannot be added with AllNulls",
                        field.name()
                    )));
                }
                missing_fields.push(field.as_ref().clone());
            }
        }
    }
    if missing_fields.is_empty() {
        return Ok(Vec::new());
    }
    let added: Vec<String> = missing_fields.iter().map(|f| f.name().clone()).collect();
    tbl.add_columns()
        .transform(lancedb::table::NewColumnTransform::AllNulls(Arc::new(Schema::new(missing_fields))))
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{table}: adding {added:?}: {e}")))?;
    Ok(added)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn types() -> Vec<EmbeddingType> {
        vec![EmbeddingType { label: "embedder".into(), width: 3 }]
    }

    #[test]
    fn the_store_is_the_home_tables_the_buffer_and_the_direct_ones_with_status_on_blocks() {
        let l = store_layouts(&types()).unwrap();
        let names: Vec<&str> = l.iter().map(|(n, _)| *n).collect();
        for want in [
            "nodes", "edges", "node_embedding", "session_cache", "narrative_summary", "digest_run", "session_summary",
            "narrative_run", "hot_buffer", "flush_log", "edge_removals", "raw", "jobs", "session_stats", "assets", "parse_error",
        ] {
            assert!(names.contains(&want), "{want} is not in {names:?}");
        }
        assert!(!names.contains(&"embed_run"), "embed_run is retired (F6 rule 5)");
        for (n, s) in &l {
            let has = s.field_with_name("status").is_ok();
            let block = *n == "session_cache" || *n == "narrative_summary";
            if block {
                assert!(s.field_with_name("status").unwrap().is_nullable());
            }
            if *n != "jobs" && *n != "hot_buffer" {
                assert_eq!(has, block, "{n}: status only on the block tables");
            }
        }
        // Home tables other than the two block tables match `home_layouts` verbatim
        let home = home_layouts(&types()).unwrap();
        for (n, s) in home.iter().filter(|(n, _)| *n != "session_cache" && *n != "narrative_summary") {
            assert_eq!(&l.iter().find(|(m, _)| m == n).unwrap().1, s);
        }
    }

    #[test]
    fn the_task_type_file_gives_its_embedding_types_and_nothing_else() {
        let dir = std::env::temp_dir().join(format!("layouts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("roles.toml");
        std::fs::write(&f, "[narrator]\nmodel = \"m\"\n[embedder]\nkind = \"embedding\"\nmodel = \"e\"\nwidth = 7\n").unwrap();
        assert_eq!(embedding_types(&f).unwrap(), vec![EmbeddingType { label: "embedder".into(), width: 7 }]);
        std::fs::write(&f, "[embedder]\nkind = \"embedding\"\nwidth = 0\n").unwrap();
        assert!(embedding_types(&f).unwrap_err().to_string().contains("[embedder]"));
        std::fs::write(&f, "[embedder]\nkind = \"embedding\"\nmodel = \"e\"\n").unwrap();
        assert!(embedding_types_optional(&f).unwrap().is_empty());
        assert!(embedding_types(&f).unwrap_err().to_string().contains("no embedding"));
        std::fs::write(&f, "[narrator]\nmodel = \"m\"\n").unwrap();
        assert!(embedding_types(&f).unwrap_err().to_string().contains("no embedding"));
        assert!(embedding_types_optional(&f).unwrap().is_empty());
        assert!(embedding_types_optional(&dir.join("missing.toml")).unwrap().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn day1_dimensionless_layouts_declares_everything_except_node_embedding() {
        let layouts = day1_dimensionless_layouts(true);
        let names: Vec<&str> = layouts.iter().map(|(n, _)| *n).collect();
        for want in [
            "nodes", "edges", "session_cache", "narrative_summary", "digest_run", "session_summary",
            "narrative_run", "hot_buffer", "flush_log", "edge_removals", "raw", "jobs", "session_stats",
            "assets", "parse_error",
        ] {
            assert!(names.contains(&want), "{want} missing from {names:?}");
        }
        assert!(!names.contains(&"node_embedding"));
        let hb = &layouts.iter().find(|(n, _)| *n == "hot_buffer").unwrap().1;
        assert!(hb.field_with_name("embedder").is_err(), "dimensionless hot_buffer has no vector column");
        assert!(hb.field_with_name("object_kind").is_ok());
        assert!(hb.field_with_name("beat").is_ok());
        let assets = &layouts.iter().find(|(n, _)| *n == "assets").unwrap().1;
        assert_eq!(assets.fields().len(), 5, "s3_assets=true uses 5-column assets schema");
    }

    #[tokio::test]
    async fn ensure_nullable_columns_is_idempotent_and_rejects_type_or_nullability_drift() {
        let dir = std::env::temp_dir().join(format!("ensure-cols-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let conn = lancedb::connect(dir.to_str().unwrap()).execute().await.unwrap();
        let initial: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("count", DataType::Int64, true),
        ]));
        let tbl = conn.create_empty_table("sample", initial).execute().await.unwrap();

        let evolved: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("count", DataType::Int64, true),
            Field::new("notes", DataType::Utf8, true),
            Field::new("extra_flag", DataType::Boolean, true),
        ]));
        let added = ensure_nullable_columns_on_table(&tbl, "sample", &evolved).await.unwrap();
        assert_eq!(added, vec!["notes".to_string(), "extra_flag".to_string()]);
        // Idempotent second call adds nothing.
        let added_again = ensure_nullable_columns_on_table(&tbl, "sample", &evolved).await.unwrap();
        assert!(added_again.is_empty());

        // Type mismatch fails loudly.
        let bad_type: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("count", DataType::Utf8, true),
        ]));
        let err = ensure_nullable_columns_on_table(&tbl, "sample", &bad_type).await.unwrap_err().to_string();
        assert!(err.contains("type mismatch"), "{err}");

        // Missing non-nullable column fails loudly.
        let bad_nonnull: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("required_col", DataType::Utf8, false),
        ]));
        let err = ensure_nullable_columns_on_table(&tbl, "sample", &bad_nonnull).await.unwrap_err().to_string();
        assert!(err.contains("non-nullable"), "{err}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn s3_assets_three_state_schema_contracts() {
        // State 1 (legacy flag-OFF): assets has non-null Binary `data` and no `s3_key`.
        let legacy = service_layouts_for(false);
        let legacy_assets = legacy.iter().find(|(n, _)| *n == "assets").unwrap().1.clone();
        assert!(legacy_assets.field_with_name("data").is_ok());
        assert!(!legacy_assets.field_with_name("data").unwrap().is_nullable());
        assert!(legacy_assets.field_with_name("s3_key").is_err());

        // State 2 (clean brand-new / post-migration flag-ON): 5-column metadata-only schema, no `data`.
        let s3_only = service_layouts_for(true);
        let s3_assets = s3_only.iter().find(|(n, _)| *n == "assets").unwrap().1.clone();
        assert!(s3_assets.field_with_name("data").is_err());
        assert!(s3_assets.field_with_name("s3_key").unwrap().is_nullable());
        assert_eq!(s3_assets.fields().len(), 5);

        // State 3 (pre-migration legacy table upgraded with DT_FLAG_S3_ASSETS=1):
        // ensure_nullable_columns adds nullable `s3_key` without failing on existing non-null `data`.
        let dir = std::env::temp_dir().join(format!("assets-3state-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let conn = lancedb::connect(dir.to_str().unwrap()).execute().await.unwrap();
        let tbl = conn.create_empty_table("assets", legacy_assets.clone()).execute().await.unwrap();
        let added = ensure_nullable_columns_on_table(&tbl, "assets", &assets_s3_schema()).await.unwrap();
        assert_eq!(added, vec!["s3_key".to_string()]);
        let evolved = tbl.schema().await.unwrap();
        assert!(evolved.field_with_name("data").is_ok());
        assert!(evolved.field_with_name("s3_key").unwrap().is_nullable());
        // Idempotent second pass adds nothing.
        assert!(ensure_nullable_columns_on_table(&tbl, "assets", &assets_s3_schema()).await.unwrap().is_empty());

        // Rollback safety: a clean 5-column S3-native `assets` table checked against the legacy
        // schema (flag toggled OFF) succeeds cleanly without demanding legacy non-null `data`.
        let tbl_s3 = conn.create_empty_table("assets_s3", s3_assets).execute().await.unwrap();
        assert!(ensure_nullable_columns_on_table(&tbl_s3, "assets", &legacy_assets).await.unwrap().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }
}
