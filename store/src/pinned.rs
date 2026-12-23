//! Pinned snapshot reads: capture each home table's version at a single moment, open every table at
//! that version, and register them in a DataFusion `SessionContext` for consistent joins.
//!
//! A version is one number per table, never a tag. Every table is opened with [`open_table`], by
//! path, then checked out at its number; DataFusion reads it in place through LanceDB's table
//! provider, pushing filters down into each table scan. Nothing is materialized for a join.

use std::collections::BTreeMap;
use std::sync::Arc;

use datafusion::prelude::SessionContext;
use lancedb::table::datafusion::BaseTableAdapter;

use crate::{open_table, store_err, Error, Store, HOME_TABLES};

/// Each home table's version at one moment: one number per table, never a tag.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StoreVersion(pub BTreeMap<String, u64>);

impl StoreVersion {
    /// The newest version of every home table, now. Changes nothing.
    pub async fn current(store: &Store) -> Result<StoreVersion, Error> {
        current_of(store, &HOME_TABLES).await
    }
}

pub(crate) async fn current_of(store: &Store, tables: &[&str]) -> Result<StoreVersion, Error> {
    let mut out = BTreeMap::new();
    for name in tables {
        let t = open_table(store, name).await?;
        out.insert(name.to_string(), t.version().await.map_err(store_err)?);
    }
    Ok(StoreVersion(out))
}

/// Every table in `version`, opened at exactly its version by path and registered in a new
/// `SessionContext` under its own name, for a join. A version that no longer exists fails with
/// [`Error::Store`] naming the table and the version. Stores nothing.
pub async fn read_at(store: &Store, version: &StoreVersion) -> Result<SessionContext, Error> {
    let ctx = SessionContext::new();
    for (name, v) in &version.0 {
        let t = open_table(store, name).await?;
        t.checkout(*v)
            .await
            .map_err(|e| Error::Store(format!("{name} at version {v}: {e}")))?;
        // the checkout is lazy on some paths: reading the version back makes a missing one fail here
        let at = t.version().await.map_err(|e| Error::Store(format!("{name} at version {v}: {e}")))?;
        if at != *v {
            return Err(Error::Store(format!("{name} at version {v}: opened at {at} instead")));
        }
        let provider = BaseTableAdapter::try_new(t.base_table().clone())
            .await
            .map_err(|e| Error::Store(format!("{name} at version {v}: {e}")))?;
        ctx.register_table(name.as_str(), Arc::new(provider))
            .map_err(|e| Error::Store(format!("register {name}: {e}")))?;
    }
    Ok(ctx)
}

/// `read_at` and `StoreVersion` against a live table-bucket store. Ignored by default; requires
/// `S3_*` environment variables. Each test declares its own tables under fresh names.
#[cfg(test)]
mod live {
    use super::*;
    use crate::vector_map::{upsert_nodes_in, upsert_vectors_in};
    use crate::{declare_table, home_layouts, Embedding, EmbeddingType, Modality, NodeRecord, ObjectKind, StoreConfig, VectorRecord, VectorStatus};
    use arrow_array::{Array, Int64Array, StringArray};

    fn fresh(label: &str) -> String {
        let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        format!("test_{n}_{label}")
    }

    async fn store() -> Store {
        let cfg = StoreConfig::from_env().expect("the store's S3_* values");
        Store::open(&cfg).await.expect("open the store")
    }

    fn node(id: &str, title: &str) -> NodeRecord {
        NodeRecord {
            id: id.into(),
            category: "object".into(),
            modality: Modality::Text,
            text: String::new(),
            title: title.into(),
            asset_ref: String::new(),
            project: String::new(),
            ts_first: String::new(),
            ts_last: String::new(),
            meta: "{}".into(),
            run_id: Some("run_a".into()),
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

    fn vrec(id: &str, v: Vec<f32>) -> VectorRecord {
        VectorRecord {
            node_id: id.into(),
            category: "object".into(),
            object_kind: Some(ObjectKind::Beat),
            modality: Modality::Text,
            vectors: [("embedder".to_string(), Embedding { vector: v, setup: None, status: VectorStatus::Current })].into(),
        }
    }

    async fn titles(ctx: &SessionContext, sql: &str) -> Vec<(String, String)> {
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let mut out = Vec::new();
        for b in &batches {
            let a = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let t = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            for i in 0..b.num_rows() {
                out.push((a.value(i).to_string(), t.value(i).to_string()));
            }
        }
        out
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-vector-map/test-store.sh"]
    async fn a_join_at_a_saved_version_gives_the_old_answer_and_at_the_newest_the_new() {
        let store = store().await;
        let tag = fresh("pin");
        let (nodes, map) = (format!("{tag}_nodes"), format!("{tag}_map"));
        let types = [EmbeddingType { label: "embedder".into(), width: 2 }];
        let l = home_layouts(&types).unwrap();
        declare_table(&store, &nodes, l[0].1.clone()).await.unwrap();
        declare_table(&store, &map, l[2].1.clone()).await.unwrap();
        upsert_nodes_in(&store, &nodes, &[node("object:a", "A"), node("object:b", "B")]).await.unwrap();
        upsert_vectors_in(&store, &map, &[vrec("object:a", vec![1.0, 0.0]), vrec("object:b", vec![0.0, 1.0])]).await.unwrap();

        let pinned = current_of(&store, &[&nodes, &map]).await.unwrap();
        assert_eq!(current_of(&store, &[&nodes, &map]).await.unwrap(), pinned, "current changes nothing");

        // change: retitle b, add c
        upsert_nodes_in(&store, &nodes, &[node("object:b", "B, retitled"), node("object:c", "C")]).await.unwrap();
        upsert_vectors_in(&store, &map, &[vrec("object:c", vec![1.0, 1.0])]).await.unwrap();
        let newest = current_of(&store, &[&nodes, &map]).await.unwrap();
        assert!(newest.0[&nodes] > pinned.0[&nodes] && newest.0[&map] > pinned.0[&map]);

        let sql = format!(
            "SELECT n.id, n.title FROM \"{nodes}\" n JOIN \"{map}\" m ON m.node_id = n.id \
             WHERE m.embedder_status = 'current' ORDER BY n.id"
        );
        let old = titles(&read_at(&store, &pinned).await.unwrap(), &sql).await;
        assert_eq!(old, vec![("object:a".into(), "A".into()), ("object:b".into(), "B".into())]);
        let new = titles(&read_at(&store, &newest).await.unwrap(), &sql).await;
        assert_eq!(
            new,
            vec![("object:a".into(), "A".into()), ("object:b".into(), "B, retitled".into()), ("object:c".into(), "C".into())]
        );

        // one table at the saved version and one at the newest: exact counts
        let mixed = StoreVersion([(nodes.clone(), pinned.0[&nodes]), (map.clone(), newest.0[&map])].into());
        let ctx = read_at(&store, &mixed).await.unwrap();
        let b = ctx
            .sql(&format!("SELECT COUNT(*) AS n FROM \"{nodes}\" n JOIN \"{map}\" m ON m.node_id = n.id"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(b[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 2);

        // a filter goes into the scan
        let plan = ctx
            .sql(&format!("EXPLAIN SELECT id FROM \"{nodes}\" WHERE id = 'object:a'"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let text = arrow_array::cast::AsArray::as_string::<i32>(plan[0].column(1)).iter().flatten().collect::<Vec<_>>().join("\n");
        assert!(!text.contains("FilterExec"), "the filter stays in the scan:\n{text}");

        // a version that does not exist fails, naming the table and the version
        let gone = StoreVersion([(nodes.clone(), 999_999)].into());
        match read_at(&store, &gone).await {
            Err(Error::Store(m)) => assert!(m.contains(&nodes) && m.contains("999999"), "{m}"),
            Err(other) => panic!("expected Error::Store, got {other:?}"),
            Ok(_) => panic!("a version that does not exist was opened"),
        }
        assert!(b[0].column(0).len() == 1);
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-vector-map/test-store.sh"]
    async fn current_names_every_home_table() {
        // on the configured namespace, where the loader has declared the eight
        let store = store().await;
        match StoreVersion::current(&store).await {
            Ok(v) => assert_eq!(v.0.keys().cloned().collect::<Vec<_>>(), {
                let mut k: Vec<String> = HOME_TABLES.iter().map(|s| s.to_string()).collect();
                k.sort();
                k
            }),
            Err(e) => panic!("the home tables are declared by `loader load`: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_is_one_number_per_table_as_json() {
        let v = StoreVersion([("edges".to_string(), 4), ("nodes".to_string(), 7)].into());
        let text = serde_json::to_string(&v).unwrap();
        assert_eq!(text, r#"{"edges":4,"nodes":7}"#);
        assert_eq!(serde_json::from_str::<StoreVersion>(&text).unwrap(), v);
    }
}
