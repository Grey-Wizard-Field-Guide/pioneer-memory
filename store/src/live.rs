//! Live typed reads on a table-bucket store.
//!
//! Every read the service and `dofm` make against the five block-related tables — beats, tiles,
//! nodes, edges, and the vector map — routes through the live Hot Buffer overlay (`live_nodes`,
//! `live_edges`, `live_nearest`, `live_blocks`, `live_nodes_where`, `live_edges_where`,
//! `live_categories`, `live_edge_counts_by_src`) when the store is a table bucket, so newly written
//! blocks are visible immediately rather than waiting for a flush. Other tables (`raw`, `jobs`,
//! `digest_run`, `session_summary`, etc.) are read directly by path at their latest version.
//!
//! Plain (non-table-bucket) stores are read directly by table name.

use std::collections::{HashMap, HashSet};

use crate::hot_buffer::{live_edges, live_nearest, live_nodes, EdgeRecord, LiveNode, Visibility};
use crate::narration::{NarrationBeat, NarrationExtent, NarrationTile};
use crate::{
    live_blocks_with_visibility, live_categories, live_edge_counts_by_src, live_edges_where, live_nodes_where, sql_in,
    BeatRecord, Block, BlockScope, EdgeRow, Error, MapFilter, Neighbour, NodeRecord, NodeRow, ObjectKind, Status, Store,
    TileRecord, TileRow, BeatRow,
};

pub(crate) fn beat_row(b: &BeatRecord) -> BeatRow {
    BeatRow {
        id: b.id.clone(),
        session: b.session.clone(),
        fingerprint: b.fingerprint.clone(),
        seq: b.seq,
        text: b.text.clone(),
        ts: b.ts.clone(),
        first_seq: b.first_seq,
        last_seq: b.last_seq,
    }
}

pub(crate) fn tile_row(t: &TileRecord) -> TileRow {
    TileRow {
        id: t.id.clone(),
        session: t.session.clone(),
        run_id: t.run_id.clone(),
        narration_fp: t.narration_fp.clone(),
        rollup_fp: t.rollup_fp.clone(),
        rank: t.rank,
        seq: t.seq,
        lo: t.lo,
        hi: t.hi,
        text: t.text.clone(),
        ts: t.ts.clone(),
    }
}

pub(crate) fn node_row(n: &NodeRecord) -> NodeRow {
    NodeRow {
        id: n.id.clone(),
        category: n.category.clone(),
        modality: n.modality.as_str().to_string(),
        text: n.text.clone(),
        title: n.title.clone(),
        asset_ref: n.asset_ref.clone(),
        project: n.project.clone(),
        ts_first: n.ts_first.clone(),
        ts_last: n.ts_last.clone(),
        meta: n.meta.clone(),
        run_id: n.run_id.clone(),
        read_by: n.read_by.clone(),
        block_id: n.block_id.clone(),
    }
}

pub(crate) fn edge_row(e: &EdgeRecord) -> EdgeRow {
    EdgeRow {
        id: e.id.clone(),
        src: e.src.clone(),
        dst: e.dst.clone(),
        relation: e.relation.clone(),
        valence: e.valence,
        hot: e.hot,
        central: e.central,
        ts: e.ts.clone(),
        source_session: e.source_session.clone(),
    }
}

/// Beats out of live blocks, in position order, each with its status.
fn beats_of(blocks: Vec<crate::LiveBlock>) -> Vec<NarrationBeat> {
    let mut out: Vec<NarrationBeat> = blocks
        .into_iter()
        .filter_map(|b| match b.block {
            Block::Beat(x) => Some(NarrationBeat { row: beat_row(&x), status: b.status }),
            Block::Tile(_) => None,
        })
        .collect();
    out.sort_by_key(|b| b.row.seq);
    out
}

fn tiles_of(blocks: Vec<crate::LiveBlock>) -> Vec<NarrationTile> {
    blocks
        .into_iter()
        .filter_map(|b| match b.block {
            Block::Tile(x) => Some(NarrationTile { row: tile_row(&x), status: b.status }),
            Block::Beat(_) => None,
        })
        .collect()
}

/// The extent of one session's live beats.
fn extent_of(beats: &[(i64, i64, Status)]) -> NarrationExtent {
    let mut seen: HashSet<i64> = HashSet::new();
    let mut e = NarrationExtent::default();
    for (seq, last, status) in beats {
        if seen.insert(*seq) {
            e.positions += 1;
            e.max_seq = e.max_seq.max(*seq);
            if *status == Status::Passing {
                e.satisfied += 1;
            }
        }
        e.narrated_to = e.narrated_to.max(*last);
    }
    e
}

impl Store {
    // ---- beats and tiles, by position ---------------------------------------------------------

    pub(crate) async fn live_narration_beats_with_visibility(
        &self,
        session: &str,
        seqs: &[i64],
        vis: Visibility,
    ) -> Result<HashMap<i64, NarrationBeat>, Error> {
        let got = live_blocks_with_visibility(self, &BlockScope::BeatsAt(session.to_string(), seqs.to_vec()), true, vis).await?;
        Ok(beats_of(got).into_iter().map(|b| (b.row.seq, b)).collect())
    }

    pub(crate) async fn live_narration_beats_over(&self, session: &str, lo: i64, hi: i64) -> Result<Vec<NarrationBeat>, Error> {
        self.live_narration_beats_over_with_visibility(session, lo, hi, Visibility::ReadyOnly).await
    }

    pub(crate) async fn live_narration_beats_over_with_visibility(
        &self,
        session: &str,
        lo: i64,
        hi: i64,
        vis: Visibility,
    ) -> Result<Vec<NarrationBeat>, Error> {
        Ok(beats_of(
            live_blocks_with_visibility(self, &BlockScope::BeatsOver(session.to_string(), lo, hi), true, vis).await?,
        ))
    }

    pub(crate) async fn live_narration_extent_with_visibility(
        &self,
        session: &str,
        vis: Visibility,
    ) -> Result<NarrationExtent, Error> {
        let got = live_blocks_with_visibility(self, &BlockScope::SessionBeats(session.to_string()), false, vis).await?;
        let beats: Vec<(i64, i64, Status)> = got
            .iter()
            .filter_map(|b| match &b.block {
                Block::Beat(x) => Some((x.seq, x.last_seq, b.status)),
                Block::Tile(_) => None,
            })
            .collect();
        Ok(extent_of(&beats))
    }

    pub(crate) async fn live_narration_extents_with_visibility(
        &self,
        vis: Visibility,
    ) -> Result<HashMap<String, NarrationExtent>, Error> {
        let got = live_blocks_with_visibility(self, &BlockScope::AllBeats, false, vis).await?;
        let mut by: HashMap<String, Vec<(i64, i64, Status)>> = HashMap::new();
        for b in &got {
            if let Block::Beat(x) = &b.block {
                by.entry(x.session.clone()).or_default().push((x.seq, x.last_seq, b.status));
            }
        }
        Ok(by.into_iter().map(|(s, v)| (s, extent_of(&v))).collect())
    }

    pub(crate) async fn live_tiles_at_with_visibility(
        &self,
        run_id: &str,
        places: &[(i64, i64)],
        vis: Visibility,
    ) -> Result<HashMap<(i64, i64), NarrationTile>, Error> {
        let got = live_blocks_with_visibility(self, &BlockScope::TilesAt(run_id.to_string(), places.to_vec()), true, vis).await?;
        Ok(tiles_of(got).into_iter().map(|t| ((t.row.rank, t.row.seq), t)).collect())
    }

    /// `{id: text}` for the named blocks, live; a block that is nowhere is absent.
    pub(crate) async fn live_texts_with_visibility(
        &self,
        ids: &[String],
        vis: Visibility,
    ) -> Result<HashMap<String, String>, Error> {
        let got = live_blocks_with_visibility(self, &BlockScope::BlockIds(ids.to_vec()), true, vis).await?;
        Ok(got
            .into_iter()
            .map(|b| match b.block {
                Block::Beat(x) => (x.id, x.text),
                Block::Tile(x) => (x.id, x.text),
            })
            .collect())
    }

    // ---- runs' tiles ---------------------------------------------------------------------------

    pub(crate) async fn live_tile_counts_with_visibility(
        &self,
        vis: Visibility,
    ) -> Result<HashMap<(String, i64), usize>, Error> {
        let mut out: HashMap<(String, i64), usize> = HashMap::new();
        for b in live_blocks_with_visibility(self, &BlockScope::AllTiles, false, vis).await? {
            if let Block::Tile(t) = b.block {
                *out.entry((t.run_id, t.rank)).or_insert(0) += 1;
            }
        }
        Ok(out)
    }

    pub(crate) async fn live_tiles_of_run_with_visibility(
        &self,
        run_id: &str,
        rank: i64,
        vis: Visibility,
    ) -> Result<Vec<TileRow>, Error> {
        let mut rows: Vec<TileRow> = tiles_of(
            live_blocks_with_visibility(self, &BlockScope::RunRank(run_id.to_string(), rank), true, vis).await?,
        )
        .into_iter()
        .map(|t| t.row)
        .collect();
        rows.sort_by_key(|r| r.seq);
        Ok(rows)
    }

    pub(crate) async fn live_ranks_of_run_with_visibility(
        &self,
        run_id: &str,
        vis: Visibility,
    ) -> Result<Vec<(i64, usize)>, Error> {
        let mut counts: HashMap<i64, usize> = HashMap::new();
        for b in live_blocks_with_visibility(self, &BlockScope::RunTiles(run_id.to_string()), false, vis).await? {
            if let Block::Tile(t) = b.block {
                *counts.entry(t.rank).or_insert(0) += 1;
            }
        }
        let mut out: Vec<(i64, usize)> = counts.into_iter().collect();
        out.sort_by_key(|(r, _)| *r);
        Ok(out)
    }

    pub(crate) async fn live_beats_by_ids_with_visibility(
        &self,
        ids: &[String],
        vis: Visibility,
    ) -> Result<Vec<BeatRow>, Error> {
        Ok(beats_of(live_blocks_with_visibility(self, &BlockScope::BlockIds(ids.to_vec()), true, vis).await?)
            .into_iter()
            .map(|b| b.row)
            .collect())
    }

    pub(crate) async fn live_tiles_by_ids_with_visibility(
        &self,
        ids: &[String],
        vis: Visibility,
    ) -> Result<Vec<TileRow>, Error> {
        Ok(tiles_of(live_blocks_with_visibility(self, &BlockScope::BlockIds(ids.to_vec()), true, vis).await?)
            .into_iter()
            .map(|t| t.row)
            .collect())
    }

    // ---- nodes and edges -----------------------------------------------------------------------

    pub(crate) async fn live_nodes_by_ids(&self, ids: &[String]) -> Result<Vec<NodeRow>, Error> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        Ok(live_nodes(self, ids).await?.iter().map(|n| node_row(&n.node)).collect())
    }

    /// The edges with an end among `ids`, live, kept by `which`.
    async fn live_edges_touching(&self, ids: &[String], which: impl Fn(&EdgeRecord) -> bool) -> Result<Vec<EdgeRow>, Error> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        Ok(live_edges(self, ids).await?.iter().filter(|e| which(e)).map(edge_row).collect())
    }

    pub(crate) async fn live_edges_from_many(&self, srcs: &[String]) -> Result<Vec<EdgeRow>, Error> {
        let want: HashSet<&str> = srcs.iter().map(String::as_str).collect();
        self.live_edges_touching(srcs, |e| want.contains(e.src.as_str())).await
    }

    pub(crate) async fn live_edges_to(&self, dst: &str) -> Result<Vec<EdgeRow>, Error> {
        self.live_edges_touching(&[dst.to_string()], |e| e.dst == dst).await
    }

    pub(crate) async fn live_edges_at_many(&self, times: &[String]) -> Result<Vec<EdgeRow>, Error> {
        let times: Vec<String> = times.iter().filter(|t| !t.is_empty()).cloned().collect();
        if times.is_empty() {
            return Ok(Vec::new());
        }
        let set: HashSet<String> = times.iter().cloned().collect();
        let pred = format!("ts IN {}", sql_in(&times)?);
        Ok(live_edges_where(self, &pred, &|e| set.contains(&e.ts)).await?.iter().map(edge_row).collect())
    }

    pub(crate) async fn live_edge_counts_by_src(&self) -> Result<HashMap<String, usize>, Error> {
        live_edge_counts_by_src(self).await
    }

    pub(crate) async fn live_documents(&self) -> Result<Vec<NodeRow>, Error> {
        let keep = |n: &NodeRecord| n.category == "object" && n.modality.as_str() == "text" && n.block_id.is_none();
        let got: Vec<LiveNode> =
            live_nodes_where(self, Some("category = 'object' AND modality = 'text' AND block_id IS NULL"), &keep).await?;
        Ok(got.iter().filter(|n| n.status == Status::Passing).map(|n| node_row(&n.node)).collect())
    }

    // ---- search --------------------------------------------------------------------------------

    /// The nearest beats and tiles to `vector` in the map's `label` column, live, each named by its
    /// block id (the id `beats_by_ids` and `tiles_by_ids` take), nearest first, `limit` of them. The
    /// distance is the map's: cosine. A missed block has no vector and is never found. A table-bucket
    /// store only.
    pub async fn live_nearest_blocks(&self, label: &str, vector: &[f32], limit: usize) -> Result<Vec<Neighbour>, Error> {
        self.need_table_bucket("a search of the vector map")?;
        let filter = MapFilter { categories: vec![], object_kinds: vec![ObjectKind::Beat, ObjectKind::Tile], modalities: vec![] };
        let hits = live_nearest(self, label, vector, &filter, limit).await?;
        let ids: Vec<String> = hits.iter().map(|h| h.hit.node_id.clone()).collect();
        let block_of: HashMap<String, String> = live_nodes(self, &ids)
            .await?
            .into_iter()
            .filter_map(|n| n.node.block_id.clone().map(|b| (n.node.id.clone(), b)))
            .collect();
        Ok(hits
            .into_iter()
            .filter_map(|h| {
                block_of.get(&h.hit.node_id).map(|b| Neighbour { node_id: b.clone(), distance: h.hit.distance as f64 })
            })
            .collect())
    }

    /// The nearest points (every node whose category is not `object`) to `vector` in the map's `label`
    /// column, live, nearest first, `limit` of them, with their node rows. The categories searched are
    /// the ones the map holds now ([`live_categories`]), less `object`. A table-bucket store only.
    pub async fn live_nearest_points(&self, label: &str, vector: &[f32], limit: usize) -> Result<Vec<(NodeRow, f64)>, Error> {
        self.need_table_bucket("a search of the vector map")?;
        let categories: Vec<String> = live_categories(self).await?.into_iter().filter(|c| c != "object").collect();
        if categories.is_empty() {
            return Ok(Vec::new());
        }
        let filter = MapFilter { categories, object_kinds: vec![], modalities: vec![] };
        let hits = live_nearest(self, label, vector, &filter, limit).await?;
        let ids: Vec<String> = hits.iter().map(|h| h.hit.node_id.clone()).collect();
        let nodes: HashMap<String, NodeRow> =
            live_nodes(self, &ids).await?.iter().map(|n| (n.node.id.clone(), node_row(&n.node))).collect();
        Ok(hits.into_iter().filter_map(|h| nodes.get(&h.hit.node_id).map(|n| (n.clone(), h.hit.distance as f64))).collect())
    }

    fn need_table_bucket(&self, what: &str) -> Result<(), Error> {
        if self.is_table_bucket() {
            Ok(())
        } else {
            Err(Error::Config(format!(
                "{what} needs a table-bucket store (S3_CATALOG): a plain store has no vector map; it is served by today's build"
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_extent_counts_each_position_once_and_its_last_raw_seq() {
        let e = extent_of(&[(0, 3, Status::Passing), (1, 7, Status::Missed), (2, 9, Status::Passing)]);
        assert_eq!(e, NarrationExtent { positions: 3, satisfied: 2, narrated_to: 9, max_seq: 2 });
        assert_eq!(e.span(), 3);
        let gapped = extent_of(&[(0, 2, Status::Passing), (1, 5, Status::Passing), (3, 12, Status::Passing), (4, 15, Status::Passing)]);
        assert_eq!(gapped, NarrationExtent { positions: 4, satisfied: 4, narrated_to: 15, max_seq: 4 });
        assert_eq!(gapped.span(), 5);
        assert_eq!(extent_of(&[]), NarrationExtent::default());
        assert_eq!(extent_of(&[]).span(), 0);
    }
}
