//! Edge removals through the Hot Buffer.
//!
//! A node's removal (`delete_nodes`) takes its edges with it, but an edge alone could not be removed:
//! a re-read object's stale readings stayed home, where today's reader re-applies by tag. This is the
//! buffer's way to remove one edge: [`remove_edges`] appends one row per edge id to [`EDGE_REMOVALS`],
//! ready at once. Every live read of edges hides an edge whose newest removal is newer than the copy it
//! would show; the flush takes the removals home in the same one `land` of `edges` that writes the
//! landing edges (one commit per table), unless a newer instance re-asserts the edge, and removes the
//! removal rows it took. Nothing here writes a home table.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::TryStreamExt;
use lancedb::query::ExecutableQuery;

use crate::{open_table, store_err, Error, Store};

use super::rules::{next_id, now_iso};
use super::writes::Tables;
use super::{InstanceId, Provenance};

/// The edge removals' table.
pub const EDGE_REMOVALS: &str = "edge_removals";

/// Its columns: one row per removal of one edge, with who asked.
pub fn edge_removal_layout() -> SchemaRef {
    let s = |n: &str, null: bool| Field::new(n, DataType::Utf8, null);
    Arc::new(Schema::new(vec![
        s("removal_id", false),
        s("edge_id", false),
        s("task_type", false),
        s("setup", true),
        s("writer", false),
        s("written_at", false),
    ]))
}

/// Remove these edges (by id), through the buffer: one row each in one commit, ready at once; from that
/// moment no live read returns them, and the next flush removes them home. Refuses an empty id and an id
/// given twice, before writing. Returns the removals' ids, in the order given.
pub async fn remove_edges(store: &Store, edge_ids: &[String], provenance: &Provenance) -> Result<Vec<InstanceId>, Error> {
    remove_edges_in(store, &Tables::standard(), edge_ids, provenance).await
}

pub(crate) async fn remove_edges_in(
    store: &Store,
    t: &Tables,
    edge_ids: &[String],
    provenance: &Provenance,
) -> Result<Vec<InstanceId>, Error> {
    let mut seen = std::collections::HashSet::new();
    for id in edge_ids {
        if id.trim().is_empty() {
            return Err(Error::Store("remove_edges: an edge id is empty".into()));
        }
        if !seen.insert(id.as_str()) {
            return Err(Error::Store(format!("remove_edges: the edge id {id:?} is given twice")));
        }
    }
    if edge_ids.is_empty() {
        return Ok(Vec::new());
    }
    let tbl = open_table(store, &t.edge_removals).await?;
    let schema = tbl.schema().await.map_err(store_err)?;
    let ids: Vec<InstanceId> = edge_ids.iter().map(|_| next_id()).collect();
    let at = now_iso();
    let n = edge_ids.len();
    let col = |v: Vec<Option<String>>| Arc::new(StringArray::from(v)) as arrow_array::ArrayRef;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            col(ids.iter().map(|i| Some(i.0.clone())).collect()),
            col(edge_ids.iter().map(|e| Some(e.clone())).collect()),
            col(vec![Some(provenance.task_type.clone()); n]),
            col(vec![provenance.setup.clone(); n]),
            col(vec![Some(provenance.writer.clone()); n]),
            col(vec![Some(at); n]),
        ],
    )
    .map_err(|e| Error::Store(format!("remove_edges: {e}")))?;
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema));
    tbl.add(reader).execute().await.map_err(|e| Error::Store(format!("remove_edges: {e}")))?;
    Ok(ids)
}

/// Every removal row: (removal id, edge id). A store whose removals table is not declared has none.
pub(crate) async fn removal_rows(store: &Store, t: &Tables) -> Result<Vec<(InstanceId, String)>, Error> {
    let tbl = match crate::buckets::open_shared(store, &t.edge_removals, None).await {
        Ok(t) => t,
        Err(Error::Store(m)) if m.starts_with("no table ") => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let batches: Vec<RecordBatch> = tbl
        .query()
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.edge_removals)))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{}: {e}", t.edge_removals)))?;
    let mut out = Vec::new();
    for b in &batches {
        let (r, e) = (
            super::writes::str_col(b, &t.edge_removals, "removal_id")?,
            super::writes::str_col(b, &t.edge_removals, "edge_id")?,
        );
        for i in 0..b.num_rows() {
            out.push((InstanceId(r.value(i).to_string()), e.value(i).to_string()));
        }
    }
    Ok(out)
}

/// The newest removal of each edge id.
pub(crate) fn newest(rows: &[(InstanceId, String)]) -> HashMap<String, InstanceId> {
    let mut out: HashMap<String, InstanceId> = HashMap::new();
    for (r, e) in rows {
        match out.get(e) {
            Some(have) if have >= r => {}
            _ => {
                out.insert(e.clone(), r.clone());
            }
        }
    }
    out
}

/// Whether an edge copy is hidden: a removal of its id newer than the copy (a home copy, `None`, is older
/// than every removal).
pub(crate) fn removed(removals: &HashMap<String, InstanceId>, edge_id: &str, copy: Option<&InstanceId>) -> bool {
    match (removals.get(edge_id), copy) {
        (None, _) => false,
        (Some(_), None) => true,
        (Some(r), Some(c)) => r > c,
    }
}

/// Remove the removal rows a flush took.
pub(crate) async fn clear(store: &Store, t: &Tables, taken: &[InstanceId]) -> Result<(), Error> {
    if taken.is_empty() {
        return Ok(());
    }
    let tbl = open_table(store, &t.edge_removals).await?;
    for chunk in taken.chunks(256) {
        let ids: Vec<String> = chunk.iter().map(|i| i.0.clone()).collect();
        tbl.delete(format!("removal_id IN {}", crate::sql_in(&ids)?).as_str())
            .await
            .map_err(|e| Error::Store(format!("{}: removing what the flush took: {e}", t.edge_removals)))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_removal_hides_an_older_copy_and_not_a_newer_one() {
        let r = newest(&[(InstanceId("02".into()), "e".into()), (InstanceId("01".into()), "e".into())]);
        assert_eq!(r["e"].0, "02");
        assert!(removed(&r, "e", None), "home's copy is older than every removal");
        assert!(removed(&r, "e", Some(&InstanceId("01".into()))));
        assert!(!removed(&r, "e", Some(&InstanceId("03".into()))), "a newer instance re-asserts it");
        assert!(!removed(&r, "f", None));
    }
}

/// Live edge-removal tests against a table-bucket store on fresh tables. Ignored by default;
/// requires `S3_*` environment variables.
#[cfg(test)]
mod live {
    use super::*;
    use crate::hot_buffer::flush::flush_in;
    use crate::hot_buffer::reads::live_edges_in;
    use crate::hot_buffer::rows::tests::{beat_instance, node, prov};
    use crate::hot_buffer::writes::live::{fresh, run_live, types, version};
    use crate::hot_buffer::writes::{prepare_in, write_instances_in};
    use crate::hot_buffer::{EdgeRecord, FlushOptions, Instance};

    fn point(id: &str) -> Instance {
        let mut p = beat_instance("s", 0, true);
        p.node = node(id, "concept", None);
        p.object_kind = None;
        p.block = None;
        p.edges.clear();
        p
    }

    fn reading(obj: &str, to: &str) -> EdgeRecord {
        EdgeRecord {
            id: format!("{obj}|grounds|{to}"),
            src: obj.into(),
            dst: to.into(),
            relation: "grounds".into(),
            valence: 0.0,
            hot: 1.0,
            central: 0.5,
            ts: "t".into(),
            source_session: "s|run_a".into(),
            meta: None,
        }
    }

    async fn home_edges(store: &Store, t: &Tables) -> Vec<String> {
        let tbl = open_table(store, &t.edges).await.unwrap();
        let b: Vec<RecordBatch> = tbl.query().execute().await.unwrap().try_collect().await.unwrap();
        let mut out: Vec<String> = b
            .iter()
            .flat_map(|b| {
                let c = b.column_by_name("id").unwrap().as_any().downcast_ref::<StringArray>().unwrap().clone();
                (0..arrow_array::Array::len(&c)).map(move |i| c.value(i).to_string())
            })
            .collect();
        out.sort();
        out
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-migration/test-store.sh"]
    async fn migration_a_re_read_object_leaves_no_stale_reading_at_home() {
        run_live(|store| async move {
            let t = fresh(&store, "reread").await;
            prepare_in(&store, &t, &types()).await.unwrap();
            // an object read once: readings to a and b, flushed home
            let mut obj = beat_instance("s", 1, true);
            let o = obj.node.id.clone();
            obj.edges = vec![reading(&o, "concept:a"), reading(&o, "concept:b")];
            write_instances_in(&store, &t, &[point("concept:a"), point("concept:b"), point("concept:c"), obj.clone()])
                .await
                .unwrap();
            flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
            let first = home_edges(&store, &t).await;
            assert!(first.contains(&reading(&o, "concept:b").id));

            // re-read: b is no longer read, c is; the stale reading is removed through the buffer
            remove_edges_in(&store, &t, &[reading(&o, "concept:b").id], &prov()).await.unwrap();
            let mut again = obj.clone();
            again.edges = vec![reading(&o, "concept:a"), reading(&o, "concept:c")];
            write_instances_in(&store, &t, &[again]).await.unwrap();
            let live: Vec<String> = live_edges_in(&store, &t, &[o.clone()]).await.unwrap().into_iter().map(|e| e.id).collect();
            assert!(!live.contains(&reading(&o, "concept:b").id), "hidden live before the flush: {live:?}");
            assert!(live.contains(&reading(&o, "concept:c").id));
            assert!(home_edges(&store, &t).await.contains(&reading(&o, "concept:b").id), "home not written yet");

            let v = version(&store, &t.edges).await;
            let r = flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
            let home = home_edges(&store, &t).await;
            assert!(!home.contains(&reading(&o, "concept:b").id), "no stale reading at home: {home:?}");
            assert!(home.contains(&reading(&o, "concept:a").id) && home.contains(&reading(&o, "concept:c").id));
            assert_eq!(version(&store, &t.edges).await, v + 1, "the removal and the new edge in one commit");
            assert_eq!(r.landed.removed_edges, 1);
            assert!(removal_rows(&store, &t).await.unwrap().is_empty(), "the flush took the removal");

            // a removal older than an instance that re-asserts the edge does not remove it
            remove_edges_in(&store, &t, &[reading(&o, "concept:a").id], &prov()).await.unwrap();
            let mut third = obj.clone();
            third.edges = vec![reading(&o, "concept:a"), reading(&o, "concept:c")];
            write_instances_in(&store, &t, &[third]).await.unwrap();
            flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
            assert!(home_edges(&store, &t).await.contains(&reading(&o, "concept:a").id));
        })
        .await;
    }
}
