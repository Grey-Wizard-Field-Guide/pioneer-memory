//! A project's table bucket (stage 3.5, the-real-store, request S: A4 and A5).
//!
//! One project = one table bucket, `project-<slug>`, namespace `lance`, on the store's own server, with the
//! store's key and catalog. [`make_project`] declares every table the flush and the live reads need there
//! ([`project_layouts`]), once; [`drop_project`] drops them, the namespace and the bucket; [`list_projects`]
//! names the `project-…` buckets the catalog holds; [`flush_project`] is the maintenance pass for one bucket:
//! S3's flush, then the worker told when rows landed. Every function refuses, before calling anything, a
//! bucket whose name does not start with `project-` ([`check_project_bucket`]).
//!
//! A project bucket's links carry their details (A2): `edges` and each link of `hot_buffer.edges` have a
//! nullable `meta` column. The store's own tables are not changed and have none.

use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema, SchemaRef};

use crate::buckets::{catalog_create_namespace, catalog_drop_namespace, catalog_drop_table, catalog_list_namespaces, catalog_list_tables};
use crate::{
    buffer_layouts, declare_missing, flush, home_layouts, service_layouts, tell_worker, DeclaredTable, EmbeddingType,
    Error, FlushOptions, FlushReport, Store, StoreConfig, WorkerJob, EDGES, EDGE_REMOVALS, HOT_BUFFER,
    NARRATIVE_SUMMARY, SESSION_CACHE,
};

/// Every project bucket's name starts with this.
pub const PROJECT_PREFIX: &str = "project-";
/// The namespace inside a project bucket.
pub const PROJECT_NAMESPACE: &str = "lance";
/// The buffer's links column.
const LINKS: &str = "edges";
/// A bucket name's longest (the server's rule).
const MAX_BUCKET: usize = 63;

/// Refuse a name that is not a project bucket's: it must start with `project-`, have something after it,
/// be at most 63 characters, and hold only lower-case letters, digits and `-`. The store's own buckets
/// (`graph-tables`, `graph-dev-tables`, …) never pass.
pub fn check_project_bucket(name: &str) -> Result<(), Error> {
    let rule = if !name.starts_with(PROJECT_PREFIX) {
        Some(format!("it does not start with {PROJECT_PREFIX:?}"))
    } else if name.len() == PROJECT_PREFIX.len() {
        Some("nothing follows the prefix".to_string())
    } else if name.len() > MAX_BUCKET {
        Some(format!("it is {} characters; a bucket name has at most {MAX_BUCKET}", name.len()))
    } else if !name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') || name.ends_with('-') {
        Some("only lower-case letters, digits and '-' (not at the end) are allowed".to_string())
    } else {
        None
    };
    match rule {
        Some(r) => Err(Error::Config(format!("refused {name:?}: not a project bucket: {r}"))),
        None => Ok(()),
    }
}

/// The tables a project bucket holds, with their columns: the eight home tables (the block tables with
/// their `status`, matching [`store_layouts`](crate::store_layouts)), `edges` with `meta`, the buffer
/// and the flush log (`buffer_layouts`) with `meta` on each link, the edge removals, and `assets` (files by
/// hash). Excludes service intake tables (`raw`, `jobs`, `session_stats`, `parse_error`), which projects do not have.
pub fn project_layouts(types: &[EmbeddingType]) -> Result<Vec<(&'static str, SchemaRef)>, Error> {
    let meta = Field::new("meta", DataType::Utf8, true);
    let mut out: Vec<(&'static str, SchemaRef)> = Vec::new();
    for (name, schema) in home_layouts(types)? {
        let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
        if name == SESSION_CACHE || name == NARRATIVE_SUMMARY {
            fields.push(Field::new("status", DataType::Utf8, true));
        }
        if name == EDGES {
            fields.push(meta.clone());
        }
        out.push((name, Arc::new(Schema::new(fields))));
    }
    for (name, schema) in buffer_layouts(types)? {
        if name != HOT_BUFFER {
            out.push((name, schema));
            continue;
        }
        let fields: Vec<Field> = schema
            .fields()
            .iter()
            .map(|f| {
                if f.name() != LINKS {
                    return f.as_ref().clone();
                }
                let DataType::List(item) = f.data_type() else { unreachable!("the buffer's links are a list") };
                let DataType::Struct(link) = item.data_type() else { unreachable!("of structs") };
                let mut link: Vec<Field> = link.iter().map(|x| x.as_ref().clone()).collect();
                link.push(meta.clone());
                let item = Field::new(item.name(), DataType::Struct(link.into()), item.is_nullable());
                Field::new(f.name(), DataType::List(Arc::new(item)), f.is_nullable())
            })
            .collect();
        out.push((name, Arc::new(Schema::new(fields))));
    }
    out.push((EDGE_REMOVALS, crate::edge_removal_layout()));
    out.extend(service_layouts().into_iter().filter(|(n, _)| *n == "assets"));
    Ok(out)
}

/// The store config for a project bucket: the base's server, key and catalog, the bucket, namespace `lance`.
pub fn project_config(base: &StoreConfig, bucket: &str) -> Result<StoreConfig, Error> {
    check_project_bucket(bucket)?;
    if base.catalog.trim().is_empty() {
        return Err(Error::Config("a project bucket needs the store's catalog (S3_CATALOG)".into()));
    }
    Ok(StoreConfig { bucket: bucket.to_string(), namespace: PROJECT_NAMESPACE.to_string(), ..base.clone() })
}

/// Make `bucket`'s tables exist, each declared once through the catalog (the bucket and its namespace made
/// first when they are not there); a table already there is left as it is. Safe to run again.
pub async fn make_project(base: &StoreConfig, bucket: &str, types: &[EmbeddingType]) -> Result<Vec<DeclaredTable>, Error> {
    let cfg = project_config(base, bucket)?;
    let layouts = project_layouts(types)?;
    // the bucket and its namespace first: a connection to a bucket that is not there fails
    catalog_create_namespace(&cfg, bucket).await?;
    catalog_create_namespace(&cfg, &format!("{bucket}${PROJECT_NAMESPACE}")).await?;
    let store = Store::open(&cfg).await?;
    declare_missing(&store, &layouts).await
}

/// Drop every table of `bucket` the catalog lists, then its namespace, then the bucket. Returns the tables
/// dropped. A bucket that is not there drops nothing and is not an error.
pub async fn drop_project(base: &StoreConfig, bucket: &str) -> Result<Vec<String>, Error> {
    let cfg = project_config(base, bucket)?;
    if !list_projects(base).await?.iter().any(|b| b == bucket) {
        return Ok(vec![]);
    }
    let tables = catalog_list_tables(&cfg, bucket, PROJECT_NAMESPACE).await?;
    for t in &tables {
        catalog_drop_table(&cfg, bucket, PROJECT_NAMESPACE, t).await?;
    }
    catalog_drop_namespace(&cfg, &format!("{bucket}${PROJECT_NAMESPACE}")).await?;
    catalog_drop_namespace(&cfg, bucket).await?;
    Ok(tables)
}

/// The `project-…` table buckets the catalog holds, ordered.
pub async fn list_projects(base: &StoreConfig) -> Result<Vec<String>, Error> {
    let mut out: Vec<String> =
        catalog_list_namespaces(base).await?.into_iter().filter(|b| check_project_bucket(b).is_ok()).collect();
    out.sort();
    Ok(out)
}

/// The maintenance pass for one project bucket: S3's flush, then, when it landed rows and an admin is given,
/// the worker told to compact and fold. The worker's answer is `None` when it was not told.
pub async fn flush_project(
    base: &StoreConfig,
    bucket: &str,
    admin: Option<&str>,
) -> Result<(FlushReport, Option<Result<(), String>>), Error> {
    let cfg = project_config(base, bucket)?;
    let store = Store::open(&cfg).await?;
    let report = flush(&store, &FlushOptions::default()).await?;
    if report.stopped_after.is_none() && report.flush_id.is_none() {
        if let Err(e) = crate::record_version_pin(&store).await {
            eprintln!("project {bucket} :: record_version_pin failed: {e}");
        }
    }
    if let Ok(tables) = catalog_list_tables(&cfg, bucket, PROJECT_NAMESPACE).await {
        const PROJECT_HISTORY_KEEP_HOURS: i64 = 24;
        for table in tables {
            if let Err(e) = store.prune_history(&table, PROJECT_HISTORY_KEEP_HOURS).await {
                eprintln!("project {bucket} :: {table} prune_history failed: {e}");
            }
            let min_age = if matches!(table.as_str(), crate::HOT_BUFFER | crate::EDGE_REMOVALS) {
                crate::ORPHAN_TRANSIENT_MIN_AGE_HOURS
            } else {
                crate::ORPHAN_MIN_AGE_HOURS
            };
            if let Err(e) = store.sweep_aged_orphans(&table, min_age).await {
                eprintln!("project {bucket} :: {table} sweep_aged_orphans failed: {e}");
            }
        }
    }
    let worker = match admin {
        Some(a) if landed_any(&report) => {
            Some(tell_worker(a, &[WorkerJob::Compact, WorkerJob::OptimizeIndices]).await.map_err(|e| e.to_string()))
        }
        _ => None,
    };
    Ok((report, worker))
}

/// Whether a flush landed or removed any row home.
pub fn landed_any(r: &FlushReport) -> bool {
    let l = &r.landed;
    l.nodes + l.vectors + l.beats + l.tiles + l.edges + l.removed_nodes + l.removed_edges > 0
}

/// The base store's config, for the projects on the same server.
pub fn base_config(store: &Store) -> StoreConfig {
    store.config().clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn types() -> Vec<EmbeddingType> {
        vec![EmbeddingType { label: "embedder".into(), width: 2048 }]
    }

    #[test]
    fn only_project_buckets_pass_the_check() {
        for ok in ["project-hello-world", "project-store-check", "project-a1"] {
            assert!(check_project_bucket(ok).is_ok(), "{ok}");
        }
        for bad in [
            "graph-dev-tables", "graph-tables", "graph-spike-tables", "graph", "graph-dev", "graph-spike", "project-",
            "project", "Project-x", "project-X", "project-a_b", "project-a/b", "project-a$b", "project-x-", "",
        ] {
            let e = check_project_bucket(bad).unwrap_err().to_string();
            assert!(e.contains("refused") && e.contains("not a project bucket"), "{bad}: {e}");
        }
        let long = format!("project-{}", "a".repeat(55));
        assert_eq!(long.len(), 63);
        assert!(check_project_bucket(&long).is_ok());
        assert!(check_project_bucket(&format!("{long}a")).unwrap_err().to_string().contains("at most 63"));
    }

    #[test]
    fn a_project_holds_the_home_tables_the_buffer_and_assets_and_its_links_carry_details() {
        let l = project_layouts(&types()).unwrap();
        let names: Vec<&str> = l.iter().map(|(n, _)| *n).collect();
        assert_eq!(
            names,
            [
                "nodes", "edges", "node_embedding", "session_cache", "narrative_summary", "digest_run", "session_summary",
                "narrative_run", "hot_buffer", "flush_log", "edge_removals", "assets"
            ]
        );
        let get = |n: &str| l.iter().find(|(m, _)| *m == n).unwrap().1.clone();
        let edges = get("edges");
        let meta = edges.field_with_name("meta").unwrap();
        assert!(meta.is_nullable() && meta.data_type() == &DataType::Utf8);
        let DataType::List(item) = get("hot_buffer").field_with_name("edges").unwrap().data_type().clone() else { panic!() };
        let DataType::Struct(link) = item.data_type() else { panic!() };
        let link_names: Vec<&str> = link.iter().map(|f| f.name().as_str()).collect();
        let home_names: Vec<&str> = edges.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(link_names, home_names, "each buffered link is an `edges` row, meta included");
        assert!(matches!(get("hot_buffer").field_with_name("embedder").unwrap().data_type(), DataType::FixedSizeList(_, 2048)));
        assert!(get("session_cache").field_with_name("status").is_ok());
        assert!(get("assets").field_with_name("sha256").is_ok());
        // the store's own layouts are unchanged: no meta on its links
        let own = crate::store_layouts(&types()).unwrap();
        assert!(own.iter().find(|(n, _)| *n == "edges").unwrap().1.field_with_name("meta").is_err());
    }

    #[test]
    fn a_project_config_keeps_the_server_and_names_the_bucket_or_refuses() {
        let base = StoreConfig {
            endpoint: "http://127.0.0.1:8333".into(),
            bucket: "graph-dev-tables".into(),
            access_key: "a".into(),
            secret_key: "s".into(),
            region: "us-east-1".into(),
            allow_http: true,
            catalog: "http://127.0.0.1:9101".into(),
            namespace: "lance".into(),
            assets_bucket: None,
        };
        let c = project_config(&base, "project-hello-world").unwrap();
        assert_eq!((c.bucket.as_str(), c.namespace.as_str(), c.endpoint.as_str()), ("project-hello-world", "lance", "http://127.0.0.1:8333"));
        assert!(project_config(&base, "graph-dev-tables").is_err());
        let no_catalog = StoreConfig { catalog: String::new(), ..base };
        assert!(project_config(&no_catalog, "project-x").unwrap_err().to_string().contains("catalog"));
    }
}
