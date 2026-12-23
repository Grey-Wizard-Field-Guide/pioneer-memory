//! `declare_table` and `open_table` against a live table-bucket store.
//!
//! Ignored by default: they need a SeaweedFS server with its catalog and auth enabled, and the
//! store's `S3_*` and `AWS_*` values in the environment. Each run declares tables under fresh names
//! (`test_<nanos>_…`); existing tables are not touched.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use arrow_schema::{DataType, Field, Schema, SchemaRef};
use store::{declare_table, open_table, Error, Store, StoreConfig};

fn fresh(label: &str) -> String {
    let n = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    format!("test_{n}_{label}")
}

fn columns() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("n", DataType::Int64, true),
    ]))
}

async fn store() -> Store {
    let cfg = StoreConfig::from_env().expect("the store's S3_* values");
    assert!(!cfg.catalog.is_empty(), "S3_CATALOG must be set for these tests");
    Store::open(&cfg).await.expect("open the store")
}

#[tokio::test]
#[ignore = "needs a live table-bucket store; run by spikes/the-table-buckets/test-store.sh"]
async fn declare_makes_it_once_and_open_finds_it_empty_with_its_columns() {
    let store = store().await;
    let cfg = StoreConfig::from_env().unwrap();
    let name = fresh("declare");

    let loc = declare_table(&store, &name, columns()).await.expect("declare");
    assert_eq!(loc.0, format!("s3://{}/{}/{}", cfg.bucket, cfg.namespace, name));

    let table = open_table(&store, &name).await.expect("open by path");
    assert_eq!(table.count_rows(None).await.unwrap(), 0);
    let have = table.schema().await.unwrap();
    let got: Vec<(String, DataType, bool)> = have
        .fields()
        .iter()
        .map(|f| (f.name().clone(), f.data_type().clone(), f.is_nullable()))
        .collect();
    assert_eq!(
        got,
        vec![("id".into(), DataType::Utf8, false), ("n".into(), DataType::Int64, true)]
    );
    let versions = table.list_versions().await.unwrap().len();

    // Again: the same location, and no second table.
    let again = declare_table(&store, &name, columns()).await.expect("declare again");
    assert_eq!(again, loc);
    let table = open_table(&store, &name).await.unwrap();
    assert_eq!(table.list_versions().await.unwrap().len(), versions);
}

#[tokio::test]
#[ignore = "needs a live table-bucket store; run by spikes/the-table-buckets/test-store.sh"]
async fn declaring_other_columns_fails_naming_the_difference_and_changes_nothing() {
    let store = store().await;
    let name = fresh("columns");
    declare_table(&store, &name, columns()).await.expect("declare");
    let before = open_table(&store, &name).await.unwrap().version().await.unwrap();

    let other = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("n", DataType::Int32, true),
        Field::new("extra", DataType::Utf8, true),
    ]));
    match declare_table(&store, &name, other).await {
        Err(Error::Store(msg)) => {
            assert!(msg.contains("n is Int64 (nullable) but Int32 (nullable) was asked for"), "{msg}");
            assert!(msg.contains("extra is asked for but not there"), "{msg}");
        }
        other => panic!("expected Error::Store naming the difference, got {other:?}"),
    }
    let table = open_table(&store, &name).await.unwrap();
    assert_eq!(table.version().await.unwrap(), before);
    assert_eq!(table.schema().await.unwrap().fields().len(), 2);
}

#[tokio::test]
#[ignore = "needs a live table-bucket store; run by spikes/the-table-buckets/test-store.sh"]
async fn open_never_creates_a_table() {
    let store = store().await;
    let name = fresh("undeclared");
    for _ in 0..2 {
        match open_table(&store, &name).await {
            Err(Error::Store(msg)) => assert!(msg.contains(&name), "{msg}"),
            Err(e) => panic!("expected Error::Store, got {e}"),
            Ok(_) => panic!("open_table found or made {name}"),
        }
    }
}

/// Through `declare_table` itself: a short name is refused as `Error::Config` naming the rule, before
/// any catalog call. The namespace carries the short name here, because `Store::open` already lists
/// the bucket, and a two-letter bucket fails there first; the bucket and the namespace go through the
/// same check, which `buckets::tests` covers for the bucket.
#[tokio::test]
#[ignore = "needs a live table-bucket store; run by spikes/the-table-buckets/test-store.sh"]
async fn a_short_name_is_refused_before_any_call() {
    let mut cfg = StoreConfig::from_env().unwrap();
    cfg.namespace = "ns".into();
    // Had declare_table called the catalog, the answer would be a declared table or an Error::Store.
    let store = Store::open(&cfg).await.expect("open the store");
    match declare_table(&store, "anything", columns()).await {
        Err(Error::Config(msg)) => assert!(msg.contains("shorter than 3"), "{msg}"),
        other => panic!("expected Error::Config naming the rule, got {other:?}"),
    }
}
