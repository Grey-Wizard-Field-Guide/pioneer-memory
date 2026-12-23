//! Filtered and aggregate live reads over the Hot Buffer and home tables.
//!
//! Follows the same overlay rule as the point-lookup live reads: home tables are read at the version
//! recorded by the last flush (or latest before the first flush), ready Hot Buffer instances are
//! overlaid by node id, and each node's winner decides what shows ([`winners`] and [`resolve`]).
//!
//! * [`pending_nodes`] — not-ready instances in the buffer with the part each lacks, so narration can
//!   detect blocks whose text exists but whose vector failed.
//! * [`live_blocks`] — beats and tiles scoped by session, run, positions, ids, or all rows.
//! * [`live_nodes_where`], [`live_edges_where`] — filtered scans over nodes and edges.
//! * [`live_categories`], [`live_edge_counts_by_src`] — store-wide aggregates for search filters and
//!   the documents view.
//! * [`ready_signals`] — ancestor signals of ready blocks queued for the next flush, used by the
//!   maintenance loop to schedule rebuilds.
//!
//! Nothing here writes. Nothing here names a model, a width tied to a model, or a setup's key.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use arrow_array::{Array, ListArray, RecordBatch, StringArray};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};

use crate::reads::{Ints, Strs};
use crate::{sql_in, sql_str, status_of, EdgeRecord, Error, NodeRecord, ObjectKind, Status, Store};

use super::reads::{all_buffer_rows, decode_edges, home_nodes, ready_rows, resolve, winners, winners_with_visibility, LiveNode, Resolved, Source, Visibility};
use super::rows::Row;
use super::rules::{block_signals, missing_part, ordered};
use super::writes::{home_at, pinned, Tables};
use super::{AncestorSignal, BeatRecord, Block, InstanceId, TileRecord};

/// A block's node id: `object:` followed by the block id.
pub fn block_node_id(block_id: &str) -> String {
    format!("object:{block_id}")
}

// ---- pending_nodes -------------------------------------------------------------------------------

/// A not-ready instance in the buffer: written, not yet complete (or not yet marked ready).
#[derive(Clone, Debug, PartialEq)]
pub struct Pending {
    pub node_id: String,
    pub instance: InstanceId,
    pub node: NodeRecord,
    pub object_kind: Option<ObjectKind>,
    pub block: Option<Block>,
    pub status: Status,
    /// Why it is not ready: the part it lacks, or that it is complete and was never marked ready.
    pub reason: String,
}

/// What an instance that lacks nothing but was written not ready is told.
pub const NOT_MARKED_READY: &str = "complete, not yet marked ready";

/// The buffer's not-ready instances of `ids`, each node at most once, in the order asked, with the reason
/// each is not ready. Only the newest not-ready instance of a node is given, and only when no ready
/// instance of it is newer (an older one is superseded: the next flush removes it). A removal is never
/// pending. No read of home.
pub async fn pending_nodes(store: &Store, ids: &[String]) -> Result<Vec<Pending>, Error> {
    pending_nodes_in(store, &Tables::standard(), ids).await
}

pub(crate) async fn pending_nodes_in(store: &Store, t: &Tables, ids: &[String]) -> Result<Vec<Pending>, Error> {
    let ids = dedupe(ids);
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let rows = super::reads::buffer_rows(store, t, "node_id", &ids).await?;
    Ok(pending_of(&ids, &rows))
}

/// The rule of `pending_nodes`, with no store: `rows` are every buffer row of the nodes asked.
pub(crate) fn pending_of(ids: &[String], rows: &[Row]) -> Vec<Pending> {
    let mut by_node: HashMap<&str, Vec<&Row>> = HashMap::new();
    for r in rows {
        by_node.entry(r.node_id.as_str()).or_default().push(r);
    }
    let mut out = Vec::new();
    for id in ids {
        let Some(rs) = by_node.get(id.as_str()) else { continue };
        let newest_ready = rs.iter().filter(|r| r.ready).map(|r| &r.id).max();
        let newest_pending = rs.iter().filter(|r| !r.ready && !r.deleted && r.body.is_some()).max_by(|a, b| a.id.cmp(&b.id));
        let Some(p) = newest_pending else { continue };
        if newest_ready.is_some_and(|w| *w > p.id) {
            continue;
        }
        let body = p.body.as_ref().expect("filtered on a body");
        out.push(Pending {
            node_id: p.node_id.clone(),
            instance: p.id.clone(),
            node: body.node.clone(),
            object_kind: body.object_kind,
            block: body.block.clone(),
            status: body.status,
            reason: missing_part(body).unwrap_or_else(|| NOT_MARKED_READY.to_string()),
        });
    }
    out
}

// ---- live_blocks ---------------------------------------------------------------------------------

/// Which blocks a [`live_blocks`] read covers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockScope {
    /// Every beat of every session.
    AllBeats,
    /// Every beat of one session.
    SessionBeats(String),
    /// The beats of a session at these positions.
    BeatsAt(String, Vec<i64>),
    /// The beats of a session at positions `lo..hi`.
    BeatsOver(String, i64, i64),
    /// Every tile of every run.
    AllTiles,
    /// Every tile of one run.
    RunTiles(String),
    /// The tiles of one run at one rank.
    RunRank(String, i64),
    /// The tiles of a run at these `(rank, index)` places.
    TilesAt(String, Vec<(i64, i64)>),
    /// Every tile of one session, whatever its run.
    SessionTiles(String),
    /// The beats and tiles with these block ids.
    BlockIds(Vec<String>),
}

impl BlockScope {
    fn wants_beats(&self) -> bool {
        matches!(
            self,
            BlockScope::AllBeats | BlockScope::SessionBeats(_) | BlockScope::BeatsAt(..) | BlockScope::BeatsOver(..) | BlockScope::BlockIds(_)
        )
    }

    fn wants_tiles(&self) -> bool {
        matches!(
            self,
            BlockScope::AllTiles
                | BlockScope::RunTiles(_)
                | BlockScope::RunRank(..)
                | BlockScope::TilesAt(..)
                | BlockScope::SessionTiles(_)
                | BlockScope::BlockIds(_)
        )
    }

    /// The condition on the beats table, `None` for every row.
    fn beat_filter(&self) -> Result<Option<String>, Error> {
        Ok(match self {
            BlockScope::AllBeats => None,
            BlockScope::SessionBeats(s) => Some(format!("session = {}", sql_str(s)?)),
            BlockScope::BeatsAt(s, seqs) => {
                let list: Vec<String> = seqs.iter().map(|q| q.to_string()).collect();
                Some(format!("session = {} AND seq IN ({})", sql_str(s)?, list.join(",")))
            }
            BlockScope::BeatsOver(s, lo, hi) => Some(format!("session = {} AND seq >= {lo} AND seq < {hi}", sql_str(s)?)),
            BlockScope::BlockIds(ids) => Some(format!("id IN {}", sql_in(ids)?)),
            _ => None,
        })
    }

    /// The condition on the tiles table, `None` for every row.
    fn tile_filter(&self) -> Result<Option<String>, Error> {
        Ok(match self {
            BlockScope::AllTiles => None,
            BlockScope::RunTiles(r) => Some(format!("run_id = {}", sql_str(r)?)),
            BlockScope::RunRank(r, rank) => Some(format!("run_id = {} AND rank = {rank}", sql_str(r)?)),
            BlockScope::TilesAt(r, places) => {
                let p: Vec<String> = places.iter().map(|(rank, seq)| format!("(rank = {rank} AND seq = {seq})")).collect();
                Some(format!("run_id = {} AND ({})", sql_str(r)?, p.join(" OR ")))
            }
            BlockScope::SessionTiles(s) => Some(format!("session = {}", sql_str(s)?)),
            BlockScope::BlockIds(ids) => Some(format!("id IN {}", sql_in(ids)?)),
            _ => None,
        })
    }

    /// Whether a block (a buffer instance's) is inside the scope: the same condition, on the record.
    pub(crate) fn keeps(&self, b: &Block) -> bool {
        match (self, b) {
            (BlockScope::AllBeats, Block::Beat(_)) => true,
            (BlockScope::SessionBeats(s), Block::Beat(x)) => &x.session == s,
            (BlockScope::BeatsAt(s, seqs), Block::Beat(x)) => &x.session == s && seqs.contains(&x.seq),
            (BlockScope::BeatsOver(s, lo, hi), Block::Beat(x)) => &x.session == s && x.seq >= *lo && x.seq < *hi,
            (BlockScope::AllTiles, Block::Tile(_)) => true,
            (BlockScope::RunTiles(r), Block::Tile(x)) => &x.run_id == r,
            (BlockScope::RunRank(r, rank), Block::Tile(x)) => &x.run_id == r && x.rank == *rank,
            (BlockScope::TilesAt(r, places), Block::Tile(x)) => &x.run_id == r && places.contains(&(x.rank, x.seq)),
            (BlockScope::SessionTiles(s), Block::Tile(x)) => &x.session == s,
            (BlockScope::BlockIds(ids), Block::Beat(x)) => ids.contains(&x.id),
            (BlockScope::BlockIds(ids), Block::Tile(x)) => ids.contains(&x.id),
            _ => false,
        }
    }

    /// A scope that names nothing: no read is made for it.
    fn is_empty(&self) -> bool {
        match self {
            BlockScope::BeatsAt(_, v) => v.is_empty(),
            BlockScope::TilesAt(_, v) => v.is_empty(),
            BlockScope::BlockIds(v) => v.is_empty(),
            BlockScope::BeatsOver(_, lo, hi) => hi <= lo,
            _ => false,
        }
    }
}

/// A beat or a tile as every read sees it now.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveBlock {
    pub node_id: String,
    pub block: Block,
    pub status: Status,
    pub source: Source,
}

/// The live blocks a scope covers: home's rows (at the last flush's version) with the buffer's ready
/// winners over them, resolved node by node as [`live_nodes`](super::live_nodes) resolves. Ordered
/// beats before tiles, then by session or run, rank and position.
///
/// With `with_text` false the text and a tile's children are not read from home (they come back empty);
/// a home row whose `status` is null has its text read to decide it, as `status_of` does.
pub async fn live_blocks(store: &Store, scope: &BlockScope, with_text: bool) -> Result<Vec<LiveBlock>, Error> {
    live_blocks_in_vis(store, &Tables::standard(), scope, with_text, Visibility::ReadyOnly).await
}

/// Like [`live_blocks`], with explicit [`Visibility`].
pub async fn live_blocks_with_visibility(
    store: &Store,
    scope: &BlockScope,
    with_text: bool,
    vis: Visibility,
) -> Result<Vec<LiveBlock>, Error> {
    live_blocks_in_vis(store, &Tables::standard(), scope, with_text, vis).await
}

#[cfg(test)]
pub(crate) async fn live_blocks_in(
    store: &Store,
    t: &Tables,
    scope: &BlockScope,
    with_text: bool,
) -> Result<Vec<LiveBlock>, Error> {
    live_blocks_in_vis(store, t, scope, with_text, Visibility::ReadyOnly).await
}

pub(crate) async fn live_blocks_in_vis(
    store: &Store,
    t: &Tables,
    scope: &BlockScope,
    with_text: bool,
    vis: Visibility,
) -> Result<Vec<LiveBlock>, Error> {
    if scope.is_empty() {
        return Ok(Vec::new());
    }
    let rows = match vis {
        Visibility::ReadyOnly => ready_rows(store, t).await?,
        Visibility::IncludePlaced => all_buffer_rows(store, t).await?,
    };
    let wins = winners_with_visibility(&rows, vis);
    let pin = pinned(store, t).await?;
    let mut home: Vec<(Block, Status)> = Vec::new();
    if scope.wants_beats() {
        let tbl = home_at(store, &t.beats, &pin).await?;
        home.extend(scan_blocks(&tbl, &t.beats, false, scope.beat_filter()?, with_text).await?);
    }
    if scope.wants_tiles() {
        let tbl = home_at(store, &t.tiles, &pin).await?;
        home.extend(scan_blocks(&tbl, &t.tiles, true, scope.tile_filter()?, with_text).await?);
    }
    Ok(resolve_blocks(scope, home, &wins))
}

/// The rule of `live_blocks`, with no store: home's blocks and the buffer's winners by node id.
pub(crate) fn resolve_blocks(scope: &BlockScope, home: Vec<(Block, Status)>, wins: &BTreeMap<String, &Row>) -> Vec<LiveBlock> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for (b, st) in home {
        let node_id = block_node_id(block_id(&b));
        if !seen.insert(node_id.clone()) {
            continue; // one row per id: a duplicate home row is not a second block
        }
        match resolve(wins.get(&node_id).copied(), Some(st)) {
            Resolved::Buffer(w) => {
                if let Some(body) = &w.body {
                    if let Some(bb) = body.block.as_ref().filter(|bb| scope.keeps(bb)) {
                        out.push(LiveBlock { node_id, block: bb.clone(), status: body.status, source: Source::Buffer(w.id.clone()) });
                    }
                }
            }
            Resolved::Home => out.push(LiveBlock { node_id, block: b, status: st, source: Source::Home }),
            Resolved::Nothing => {}
        }
    }
    for (node_id, w) in wins {
        if seen.contains(node_id) || w.deleted {
            continue;
        }
        let Some(body) = &w.body else { continue };
        let Some(bb) = body.block.as_ref().filter(|bb| scope.keeps(bb)) else { continue };
        if let Resolved::Buffer(w) = resolve(Some(w), None) {
            out.push(LiveBlock { node_id: node_id.clone(), block: bb.clone(), status: body.status, source: Source::Buffer(w.id.clone()) });
        }
    }
    out.sort_by(|a, b| order_key(&a.block).cmp(&order_key(&b.block)));
    out
}

fn block_id(b: &Block) -> &str {
    match b {
        Block::Beat(x) => &x.id,
        Block::Tile(x) => &x.id,
    }
}

fn order_key(b: &Block) -> (u8, String, i64, i64, String) {
    match b {
        Block::Beat(x) => (0, x.session.clone(), 0, x.seq, x.id.clone()),
        Block::Tile(x) => (1, x.run_id.clone(), x.rank, x.seq, x.id.clone()),
    }
}

const BEAT_COLUMNS: [&str; 10] = ["id", "session", "fingerprint", "seq", "text", "ts", "first_seq", "last_seq", "run_id", "status"];
const TILE_COLUMNS: [&str; 13] =
    ["id", "session", "narration_fp", "rollup_fp", "rank", "seq", "lo", "hi", "text", "children", "ts", "run_id", "status"];

/// Every row of a block table matching `filter`, decoded, with its status: the `status` column, or
/// `status_of(text)` where it is null or absent.
async fn scan_blocks(
    tbl: &lancedb::Table,
    table: &str,
    tiles: bool,
    filter: Option<String>,
    with_text: bool,
) -> Result<Vec<(Block, Status)>, Error> {
    let schema = tbl.schema().await.map_err(|e| Error::Store(format!("{table}: {e}")))?;
    let wanted: Vec<&str> = if tiles { TILE_COLUMNS.to_vec() } else { BEAT_COLUMNS.to_vec() };
    let cols: Vec<String> = wanted
        .iter()
        .filter(|c| schema.field_with_name(c).is_ok())
        .filter(|c| with_text || (**c != "text" && **c != "children"))
        .map(|c| c.to_string())
        .collect();
    let batches = query_all(tbl, table, filter.clone(), Some(cols)).await?;
    let mut out: Vec<(Block, Option<Status>)> = Vec::new();
    for b in &batches {
        out.extend(decode_blocks(b, tiles));
    }
    // a null status is decided from the text, which a text-less read must then fetch for those rows
    let undecided: Vec<String> = out.iter().filter(|(_, s)| s.is_none()).map(|(b, _)| block_id(b).to_string()).collect();
    let mut texts: HashMap<String, String> = HashMap::new();
    if !undecided.is_empty() && !with_text {
        for chunk in undecided.chunks(256) {
            let f = format!("id IN {}", sql_in(chunk)?);
            for b in &query_all(tbl, table, Some(f), Some(vec!["id".into(), "text".into()])).await? {
                let (id, text) = (Strs::of(b, "id"), Strs::of(b, "text"));
                for i in 0..b.num_rows() {
                    texts.insert(id.get(i).to_string(), text.get(i).to_string());
                }
            }
        }
    }
    Ok(out
        .into_iter()
        .map(|(b, s)| {
            let s = s.unwrap_or_else(|| match texts.get(block_id(&b)) {
                Some(t) => status_of(t),
                None => status_of(block_text(&b)),
            });
            (b, s)
        })
        .collect())
}

fn block_text(b: &Block) -> &str {
    match b {
        Block::Beat(x) => &x.text,
        Block::Tile(x) => &x.text,
    }
}

async fn query_all(tbl: &lancedb::Table, table: &str, filter: Option<String>, columns: Option<Vec<String>>) -> Result<Vec<RecordBatch>, Error> {
    let mut q = tbl.query().limit(i32::MAX as usize);
    if let Some(f) = filter {
        q = q.only_if(f);
    }
    if let Some(c) = columns {
        q = q.select(Select::Columns(c));
    }
    let t0 = std::time::Instant::now();
    let out: Vec<RecordBatch> = q
        .execute()
        .await
        .map_err(|e| Error::Store(format!("{table}: {e}")))?
        .try_collect()
        .await
        .map_err(|e| Error::Store(format!("{table}: {e}")))?;
    crate::readlog::batches(table, "query", t0, &out, None);
    Ok(out)
}

/// A batch of beats or tiles, each with its `status` column's word (`None` when null or absent).
fn decode_blocks(b: &RecordBatch, tiles: bool) -> Vec<(Block, Option<Status>)> {
    let s = |n: &str| Strs::of(b, n);
    let n = |c: &str| Ints::of(b, c);
    let status = s("status");
    let has_status = b.column_by_name("status").is_some();
    let run = b.column_by_name("run_id").and_then(|c| c.as_any().downcast_ref::<StringArray>().cloned());
    let kids = b.column_by_name("children").and_then(|c| c.as_any().downcast_ref::<ListArray>().cloned());
    let mut out = Vec::with_capacity(b.num_rows());
    for i in 0..b.num_rows() {
        let st = if has_status {
            match status.get(i) {
                "missed" => Some(Status::Missed),
                "passing" => Some(Status::Passing),
                _ => None,
            }
        } else {
            None
        };
        let block = if tiles {
            let children = match &kids {
                Some(k) if !k.is_null(i) => {
                    let v = k.value(i);
                    match v.as_any().downcast_ref::<StringArray>() {
                        Some(a) => (0..a.len()).map(|j| a.value(j).to_string()).collect(),
                        None => Vec::new(),
                    }
                }
                _ => Vec::new(),
            };
            Block::Tile(TileRecord {
                id: s("id").get(i).to_string(),
                session: s("session").get(i).to_string(),
                narration_fp: s("narration_fp").get(i).to_string(),
                rollup_fp: s("rollup_fp").get(i).to_string(),
                rank: n("rank").get(i),
                seq: n("seq").get(i),
                lo: n("lo").get(i),
                hi: n("hi").get(i),
                text: s("text").get(i).to_string(),
                children,
                ts: s("ts").get(i).to_string(),
                run_id: s("run_id").get(i).to_string(),
            })
        } else {
            Block::Beat(BeatRecord {
                id: s("id").get(i).to_string(),
                session: s("session").get(i).to_string(),
                fingerprint: s("fingerprint").get(i).to_string(),
                seq: n("seq").get(i),
                text: s("text").get(i).to_string(),
                ts: s("ts").get(i).to_string(),
                first_seq: n("first_seq").get(i),
                last_seq: n("last_seq").get(i),
                run_id: run.as_ref().and_then(|r| (!r.is_null(i)).then(|| r.value(i).to_string())),
            })
        };
        out.push((block, st));
    }
    out
}

// ---- live_nodes_where, live_edges_where ----------------------------------------------------------

/// The live nodes matching a condition on `nodes`' own columns (`predicate`, SQL, or `None` for every
/// node), as [`live_nodes`](super::live_nodes) gives them. `keep` is the same condition on a record: it
/// decides for the buffer's winners, and for a home node whose winner replaces it.
pub async fn live_nodes_where(
    store: &Store,
    predicate: Option<&str>,
    keep: &(dyn Fn(&NodeRecord) -> bool + Sync),
) -> Result<Vec<LiveNode>, Error> {
    live_nodes_where_in(store, &Tables::standard(), predicate, keep).await
}

pub(crate) async fn live_nodes_where_in(
    store: &Store,
    t: &Tables,
    predicate: Option<&str>,
    keep: &(dyn Fn(&NodeRecord) -> bool + Sync),
) -> Result<Vec<LiveNode>, Error> {
    let rows = ready_rows(store, t).await?;
    let wins = winners(&rows);
    let pin = pinned(store, t).await?;
    let nodes = home_at(store, &t.nodes, &pin).await?;
    let mut ids: Vec<String> = Vec::new();
    for b in &query_all(&nodes, &t.nodes, predicate.map(str::to_string), Some(vec!["id".into()])).await? {
        let id = Strs::of(b, "id");
        for i in 0..b.num_rows() {
            ids.push(id.get(i).to_string());
        }
    }
    let home = home_nodes(store, t, &pin, &ids).await?;
    let mut out = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for id in &ids {
        if !seen.insert(id.as_str()) {
            continue;
        }
        let h = home.get(id);
        match resolve(wins.get(id).copied(), h.map(|h| h.status)) {
            Resolved::Buffer(w) => {
                let b = w.body.as_ref().expect("a passing or missed row has a body");
                if keep(&b.node) {
                    out.push(LiveNode { node: b.node.clone(), object_kind: b.object_kind, status: b.status, block: b.block.clone(), source: Source::Buffer(w.id.clone()) });
                }
            }
            Resolved::Home => {
                let h = h.expect("resolved to home");
                out.push(LiveNode { node: h.node.clone(), object_kind: h.object_kind, status: h.status, block: h.block.clone(), source: Source::Home });
            }
            Resolved::Nothing => {}
        }
    }
    // winners the condition did not find at home: a node home holds under other values is resolved
    // against home as usual, one read for all of them
    let extra: Vec<String> = wins
        .iter()
        .filter(|(id, w)| !seen.contains(id.as_str()) && !w.deleted && w.body.as_ref().is_some_and(|b| keep(&b.node)))
        .map(|(id, _)| id.clone())
        .collect();
    let at_home = home_nodes(store, t, &pin, &extra).await?;
    for id in &extra {
        let w = wins[id];
        let b = w.body.as_ref().expect("filtered on a body");
        if let Resolved::Buffer(w) = resolve(Some(w), at_home.get(id).map(|h| h.status)) {
            out.push(LiveNode {
                node: b.node.clone(),
                object_kind: b.object_kind,
                status: b.status,
                block: b.block.clone(),
                source: Source::Buffer(w.id.clone()),
            });
        }
    }
    Ok(out)
}

/// The live edges matching a condition on `edges`' own columns (`predicate`, SQL), home's and the ready
/// winners' together, each id once, the buffer's copy winning; none with an end whose node is deleted.
/// `keep` is the same condition on a record, for the buffer's edges. Ordered by id.
pub async fn live_edges_where(
    store: &Store,
    predicate: &str,
    keep: &(dyn Fn(&EdgeRecord) -> bool + Sync),
) -> Result<Vec<EdgeRecord>, Error> {
    live_edges_where_in(store, &Tables::standard(), predicate, keep).await
}

pub(crate) async fn live_edges_where_in(
    store: &Store,
    t: &Tables,
    predicate: &str,
    keep: &(dyn Fn(&EdgeRecord) -> bool + Sync),
) -> Result<Vec<EdgeRecord>, Error> {
    let rows = ready_rows(store, t).await?;
    let wins = winners(&rows);
    let pin = pinned(store, t).await?;
    let tbl = home_at(store, &t.edges, &pin).await?;
    let mut home = Vec::new();
    for b in &query_all(&tbl, &t.edges, Some(predicate.to_string()), None).await? {
        home.extend(decode_edges(b, &t.edges)?);
    }
    let removals = super::removals::newest(&super::removals::removal_rows(store, t).await?);
    Ok(merge_edges(home, &wins, keep, &removals))
}

/// Home's edges and the winners' kept edges, each id once, the newest winner's copy first; none with a
/// deleted end.
pub(crate) fn merge_edges(
    home: Vec<EdgeRecord>,
    wins: &BTreeMap<String, &Row>,
    keep: &dyn Fn(&EdgeRecord) -> bool,
    removals: &HashMap<String, InstanceId>,
) -> Vec<EdgeRecord> {
    let deleted: HashSet<&str> = wins.iter().filter(|(_, w)| w.deleted).map(|(n, _)| n.as_str()).collect();
    let mut edges: BTreeMap<String, (Option<InstanceId>, EdgeRecord)> = BTreeMap::new();
    for e in home {
        edges.insert(e.id.clone(), (None, e));
    }
    for w in wins.values() {
        let Some(body) = &w.body else { continue };
        for e in body.edges.iter().filter(|e| keep(e)) {
            let newer = match edges.get(&e.id) {
                Some((Some(have), _)) => w.id > *have,
                _ => true,
            };
            if newer {
                edges.insert(e.id.clone(), (Some(w.id.clone()), e.clone()));
            }
        }
    }
    edges
        .into_values()
        .filter(|(copy, e)| !super::removals::removed(removals, &e.id, copy.as_ref()))
        .map(|(_, e)| e)
        .filter(|e| !deleted.contains(e.src.as_str()) && !deleted.contains(e.dst.as_str()))
        .collect()
}

// ---- the whole store, cheaply --------------------------------------------------------------------

/// Every category the vector map holds a row for, live: home's map at the last flush's version, and the
/// buffer's passing winners that carry a vector. What a search that must pass over one category asks
/// for the rest by.
pub async fn live_categories(store: &Store) -> Result<BTreeSet<String>, Error> {
    live_categories_in(store, &Tables::standard()).await
}

pub(crate) async fn live_categories_in(store: &Store, t: &Tables) -> Result<BTreeSet<String>, Error> {
    let rows = ready_rows(store, t).await?;
    let wins = winners(&rows);
    let pin = pinned(store, t).await?;
    let mut out = BTreeSet::new();
    match home_at(store, &t.map, &pin).await {
        Ok(map) => {
            for b in &query_all(&map, &t.map, None, Some(vec!["category".into()])).await? {
                let c = Strs::of(b, "category");
                for i in 0..b.num_rows() {
                    let v = c.get(i);
                    if !out.contains(v) {
                        out.insert(v.to_string());
                    }
                }
            }
        }
        Err(Error::Store(m)) if m.starts_with("no table ") || m.contains("was not found") => {}
        Err(e) => return Err(e),
    }
    for w in wins.values() {
        if let Some(b) = w.body.as_ref().filter(|b| b.status == Status::Passing && !b.vectors.is_empty()) {
            out.insert(b.node.category.clone());
        }
    }
    Ok(out)
}

/// `src -> how many live edges leave it`, over the whole store, from one column of home and the
/// buffer's winners: home's count, plus each buffered edge home does not hold, less each home edge with
/// a deleted end.
pub async fn live_edge_counts_by_src(store: &Store) -> Result<HashMap<String, usize>, Error> {
    live_edge_counts_by_src_in(store, &Tables::standard()).await
}

pub(crate) async fn live_edge_counts_by_src_in(store: &Store, t: &Tables) -> Result<HashMap<String, usize>, Error> {
    let rows = ready_rows(store, t).await?;
    let wins = winners(&rows);
    let pin = pinned(store, t).await?;
    let tbl = home_at(store, &t.edges, &pin).await?;
    let mut counts: HashMap<String, usize> = HashMap::new();
    for b in &query_all(&tbl, &t.edges, None, Some(vec!["src".into()])).await? {
        let src = Strs::of(b, "src");
        for i in 0..b.num_rows() {
            let s = src.get(i);
            match counts.get_mut(s) {
                Some(n) => *n += 1,
                None => {
                    counts.insert(s.to_string(), 1);
                }
            }
        }
    }
    let deleted: Vec<String> = wins.iter().filter(|(_, w)| w.deleted).map(|(n, _)| n.clone()).collect();
    let removals = super::removals::newest(&super::removals::removal_rows(store, t).await?);
    let buffered = merge_edges(Vec::new(), &wins, &|_| true, &removals);
    let ids: Vec<String> = buffered.iter().map(|e| e.id.clone()).collect();
    let mut at_home: HashSet<String> = HashSet::new();
    for chunk in ids.chunks(256) {
        let f = format!("id IN {}", sql_in(chunk)?);
        for b in &query_all(&tbl, &t.edges, Some(f), Some(vec!["id".into()])).await? {
            let id = Strs::of(b, "id");
            for i in 0..b.num_rows() {
                at_home.insert(id.get(i).to_string());
            }
        }
    }
    for e in &buffered {
        if !at_home.contains(&e.id) {
            *counts.entry(e.src.clone()).or_insert(0) += 1;
        }
    }
    // home edges removed through the buffer and not re-asserted by a buffered copy
    let reasserted: HashSet<&str> = buffered.iter().map(|e| e.id.as_str()).collect();
    let gone: Vec<String> = removals.keys().filter(|e| !reasserted.contains(e.as_str())).cloned().collect();
    for chunk in gone.chunks(256) {
        let f = format!("id IN {}", sql_in(chunk)?);
        for b in &query_all(&tbl, &t.edges, Some(f), Some(vec!["src".into()])).await? {
            let src = Strs::of(b, "src");
            for i in 0..b.num_rows() {
                if let Some(n) = counts.get_mut(src.get(i)) {
                    *n = n.saturating_sub(1);
                }
            }
        }
    }
    for chunk in deleted.chunks(256) {
        let list = sql_in(chunk)?;
        let f = format!("src IN {list} OR dst IN {list}");
        for b in &query_all(&tbl, &t.edges, Some(f), Some(vec!["src".into()])).await? {
            let src = Strs::of(b, "src");
            for i in 0..b.num_rows() {
                if let Some(n) = counts.get_mut(src.get(i)) {
                    *n = n.saturating_sub(1);
                }
            }
        }
    }
    counts.retain(|_, n| *n > 0);
    Ok(counts)
}

// ---- ready_signals -------------------------------------------------------------------------------

/// The ancestor signals of every ready block instance in the buffer — the blocks the next flush would
/// land — each once, ordered: a beat at `seq` signals each rank's tile above it, a tile each tile above
/// it (S3's rule). A removal signals as its block did: the block of the newest ready instance of the
/// node that carries one, else home's. Changes nothing.
pub async fn ready_signals(store: &Store) -> Result<Vec<AncestorSignal>, Error> {
    ready_signals_in(store, &Tables::standard()).await
}

pub(crate) async fn ready_signals_in(store: &Store, t: &Tables) -> Result<Vec<AncestorSignal>, Error> {
    let rows = ready_rows(store, t).await?;
    let (mut signals, removed) = signals_of(&rows);
    if !removed.is_empty() {
        let pin = pinned(store, t).await?;
        for h in home_nodes(store, t, &pin, &removed).await?.values() {
            if let Some(b) = &h.block {
                signals.extend(block_signals(b));
            }
        }
    }
    Ok(ordered(signals))
}

/// The signals of the ready rows, and the removed nodes whose block no ready row carries.
pub(crate) fn signals_of(rows: &[Row]) -> (Vec<AncestorSignal>, Vec<String>) {
    let mut signals = Vec::new();
    let mut newest_block: HashMap<&str, (&InstanceId, &Block)> = HashMap::new();
    for r in rows.iter().filter(|r| r.ready) {
        if let Some(b) = r.body.as_ref().and_then(|b| b.block.as_ref()) {
            signals.extend(block_signals(b));
            let e = newest_block.entry(r.node_id.as_str()).or_insert((&r.id, b));
            if r.id > *e.0 {
                *e = (&r.id, b);
            }
        }
    }
    let mut removed = Vec::new();
    for r in rows.iter().filter(|r| r.ready && r.deleted) {
        match newest_block.get(r.node_id.as_str()) {
            Some((_, b)) => signals.extend(block_signals(b)),
            None => removed.push(r.node_id.clone()),
        }
    }
    removed.sort();
    removed.dedup();
    (signals, removed)
}

fn dedupe(ids: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    ids.iter().filter(|i| seen.insert(i.as_str())).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hot_buffer::rows::tests::{beat_instance, prov, tile_instance};

    fn row(id: &str, ready: bool, deleted: bool, body: Option<crate::Instance>) -> Row {
        let node_id = body.as_ref().map(|b| b.node.id.clone()).unwrap_or_else(|| "object:gone".into());
        Row { id: InstanceId(id.into()), node_id, ready, deleted, body, provenance: prov(), written_at: "w".into() }
    }

    #[test]
    fn a_pending_node_is_its_newest_not_ready_instance_with_the_part_it_lacks() {
        let mut lacking = beat_instance("s", 3, false);
        lacking.vectors.clear();
        let node = lacking.node.id.clone();
        let rows = vec![row("01", false, false, Some(beat_instance("s", 3, false))), row("02", false, false, Some(lacking))];
        let got = pending_of(&[node.clone()], &rows);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].instance.0, "02");
        assert!(got[0].reason.starts_with("no vector in "), "{}", got[0].reason);
        // complete, never marked ready
        let got = pending_of(&[node.clone()], &rows[..1]);
        assert_eq!(got[0].reason, NOT_MARKED_READY);
    }

    #[test]
    fn a_pending_instance_a_newer_ready_one_supersedes_is_not_given() {
        let i = beat_instance("s", 4, false);
        let node = i.node.id.clone();
        let rows = vec![row("01", false, false, Some(i.clone())), row("02", true, false, Some(beat_instance("s", 4, true)))];
        assert!(pending_of(&[node.clone()], &rows).is_empty());
        // but a not-ready instance newer than the ready one is
        let rows = vec![row("01", true, false, Some(beat_instance("s", 4, true))), row("02", false, false, Some(i))];
        assert_eq!(pending_of(&[node.clone()], &rows)[0].instance.0, "02");
        // nothing asked, nothing given; an id with no row, nothing
        assert!(pending_of(&[], &rows).is_empty());
        assert!(pending_of(&["object:else".to_string()], &rows).is_empty());
    }

    #[test]
    fn a_scope_keeps_exactly_the_blocks_its_condition_names() {
        let b = match beat_instance("s", 5, true).block.unwrap() {
            Block::Beat(b) => b,
            _ => unreachable!(),
        };
        let beat = Block::Beat(b.clone());
        assert!(BlockScope::SessionBeats("s".into()).keeps(&beat));
        assert!(!BlockScope::SessionBeats("t".into()).keeps(&beat));
        assert!(BlockScope::BeatsAt("s".into(), vec![5]).keeps(&beat));
        assert!(!BlockScope::BeatsAt("s".into(), vec![4]).keeps(&beat));
        assert!(BlockScope::BeatsOver("s".into(), 5, 6).keeps(&beat));
        assert!(!BlockScope::BeatsOver("s".into(), 0, 5).keeps(&beat));
        assert!(!BlockScope::AllTiles.keeps(&beat));
        assert!(BlockScope::BlockIds(vec![b.id.clone()]).keeps(&beat));
        let t = tile_instance("s", 4, 1).block.unwrap();
        let run = match &t {
            Block::Tile(x) => x.run_id.clone(),
            _ => unreachable!(),
        };
        assert!(BlockScope::RunRank(run.clone(), 4).keeps(&t));
        assert!(!BlockScope::RunRank(run.clone(), 16).keeps(&t));
        assert!(BlockScope::TilesAt(run.clone(), vec![(4, 1)]).keeps(&t));
        assert!(BlockScope::SessionTiles("s".into()).keeps(&t));
        assert!(!BlockScope::AllBeats.keeps(&t));
        assert!(BlockScope::BeatsAt("s".into(), vec![]).is_empty());
    }

    #[test]
    fn a_block_resolves_as_its_node_does() {
        let scope = BlockScope::SessionBeats("s".into());
        let home_beat = |seq: i64, text: &str| -> (Block, Status) {
            let mut b = match beat_instance("s", seq, true).block.unwrap() {
                Block::Beat(b) => b,
                _ => unreachable!(),
            };
            b.text = text.into();
            (Block::Beat(b), status_of(text))
        };
        // a newer passing instance of beat 1 wins over home; beat 2 is removed; beat 3 is home's alone;
        // beat 4 is only in the buffer; a missed instance of beat 5 loses to home's passing row
        let one = beat_instance("s", 1, true);
        let four = beat_instance("s", 4, true);
        let mut five = beat_instance("s", 5, true);
        five.status = Status::Missed;
        five.vectors.clear();
        five.reason = Some("empty model answer".into());
        let two_id = beat_instance("s", 2, true).node.id;
        let mut gone = row("03", true, true, None);
        gone.node_id = two_id;
        let rows = vec![row("01", true, false, Some(one)), gone, row("04", true, false, Some(four)), row("05", true, false, Some(five))];
        let wins = winners(&rows);
        let home = vec![home_beat(1, "old"), home_beat(2, "doomed"), home_beat(3, "kept"), home_beat(5, "fine")];
        let got = resolve_blocks(&scope, home, &wins);
        let seqs: Vec<(i64, bool)> = got
            .iter()
            .map(|b| match &b.block {
                Block::Beat(x) => (x.seq, b.source == Source::Home),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(seqs, vec![(1, false), (3, true), (4, false), (5, true)]);
        assert!(got.iter().all(|b| b.status == Status::Passing));
    }

    #[test]
    fn edges_merge_newest_first_and_drop_a_deleted_end() {
        let mut t = tile_instance("s", 4, 0);
        let e = |id: &str, src: &str, dst: &str, central: f64| EdgeRecord {
            id: id.into(),
            src: src.into(),
            dst: dst.into(),
            relation: "next".into(),
            valence: 1.0,
            hot: 1.0,
            central,
            ts: "t".into(),
            source_session: "s".into(),
            meta: None,
        };
        let me = t.node.id.clone();
        t.edges = vec![e("a", &me, "x", 0.5), e("b", &me, "object:gone", 0.1)];
        let mut gone = row("02", true, true, None);
        gone.node_id = "object:gone".into();
        let rows = vec![row("01", true, false, Some(t)), gone];
        let wins = winners(&rows);
        let home = vec![e("a", &me, "x", 0.0), e("c", "y", "z", 0.0)];
        let got = merge_edges(home, &wins, &|_| true, &HashMap::new());
        let ids: Vec<(&str, f64)> = got.iter().map(|e| (e.id.as_str(), e.central)).collect();
        assert_eq!(ids, vec![("a", 0.5), ("c", 0.0)]);
    }

    #[test]
    fn a_removal_signals_as_the_newest_ready_block_of_its_node() {
        let t = tile_instance("s", 4, 2);
        let node = t.node.id.clone();
        let mut gone = row("02", true, true, None);
        gone.node_id = node.clone();
        let rows = vec![row("01", true, false, Some(t)), gone.clone()];
        let (signals, removed) = signals_of(&rows);
        assert!(removed.is_empty());
        // the tile at r4 #2 signals r16 #0, r64 #0, …, and so does its removal
        assert!(signals.iter().any(|s| s.rank == 16 && s.index == 0));
        assert_eq!(ordered(signals).len(), 4);
        // a removal with no block in the buffer is left to home
        let (signals, removed) = signals_of(&[gone]);
        assert!(signals.is_empty());
        assert_eq!(removed, vec![node]);
    }
}

/// Live scan tests against a table-bucket store on fresh tables. Ignored by default; requires `S3_*`
/// environment variables. Every table uses a `test_…` prefix and is dropped afterward.
#[cfg(test)]
mod live {
    use super::*;
    use crate::hot_buffer::flush::flush_in;
    use crate::hot_buffer::rows::tests::{beat_instance, prov, tile_instance};
    use crate::hot_buffer::writes::live::{fresh, run_live, types};
    use crate::hot_buffer::writes::{delete_nodes_in, prepare_in, write_instances_in};
    use crate::hot_buffer::FlushOptions;

    fn beat(seq: i64, text: &str) -> crate::Instance {
        let mut b = beat_instance("s", seq, true);
        b.edges.clear();
        if let Some(Block::Beat(x)) = b.block.as_mut() {
            x.text = text.into();
        }
        b.node.text = text.into();
        b
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-migration/test-store.sh"]
    async fn migration_the_new_reads_lay_the_buffer_over_home_on_a_table_bucket() {
        run_live(|store| async move {
            let t = fresh(&store, "scans").await;
            prepare_in(&store, &t, &types()).await.unwrap();
            // home: beats 0, 1, 2 and a tile over them, landed by a flush
            let mut tile = tile_instance("s", 4, 0);
            tile.edges.clear();
            let home: Vec<crate::Instance> = vec![beat(0, "zero"), beat(1, "one"), beat(2, "two"), tile];
            write_instances_in(&store, &t, &home).await.unwrap();
            let r = flush_in(&store, &t, &FlushOptions::default()).await.unwrap();
            assert_eq!((r.landed.beats, r.landed.tiles), (3, 1));
            // then, in the buffer: beat 1 again, beat 2 removed, beat 3 new, beat 4 written not ready
            write_instances_in(&store, &t, &[beat(1, "one, again"), beat(3, "three")]).await.unwrap();
            let two = beat(2, "").node.id;
            delete_nodes_in(&store, &t, &[two.clone()], &prov()).await.unwrap();
            let mut four = beat(4, "four, no vector yet");
            four.vectors.clear();
            four.ready = false;
            write_instances_in(&store, &t, &[four.clone()]).await.unwrap();

            let got = live_blocks_in(&store, &t, &BlockScope::SessionBeats("s".into()), true).await.unwrap();
            let seen: Vec<(i64, String, bool)> = got
                .iter()
                .map(|b| match &b.block {
                    Block::Beat(x) => (x.seq, x.text.clone(), b.source == Source::Home),
                    _ => unreachable!(),
                })
                .collect();
            assert_eq!(
                seen,
                vec![(0, "zero".into(), true), (1, "one, again".into(), false), (3, "three".into(), false)]
            );
            // without text: the same blocks, their status from the column
            let slim = live_blocks_in(&store, &t, &BlockScope::SessionBeats("s".into()), false).await.unwrap();
            assert_eq!(slim.len(), 3);
            assert!(slim.iter().all(|b| b.status == Status::Passing));
            let tiles = live_blocks_in(&store, &t, &BlockScope::RunRank("run".into(), 4), true).await.unwrap();
            assert_eq!(tiles.len(), 1);

            let pending = pending_nodes_in(&store, &t, &[four.node.id.clone(), two.clone()]).await.unwrap();
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].reason, "no vector in embedder");

            let signals = ready_signals_in(&store, &t).await.unwrap();
            // beat 1 and beat 3 signal r4 #0; the removal of beat 2 signals r4 #0 from home's block
            assert!(signals.iter().any(|s| s.rank == 4 && s.index == 0));
            assert!(signals.iter().all(|s| s.session == "s"));

            let keep = |n: &NodeRecord| n.category == "object";
            let nodes = live_nodes_where_in(&store, &t, Some("category = 'object'"), &keep).await.unwrap();
            let mut ids: Vec<String> = nodes.iter().map(|n| n.node.id.clone()).collect();
            ids.sort();
            assert_eq!(ids.len(), 4, "beats 0, 1, 3 and the tile: {ids:?}");
            assert!(!ids.contains(&two));

            let cats = live_categories_in(&store, &t).await.unwrap();
            assert_eq!(cats.into_iter().collect::<Vec<_>>(), vec!["object".to_string()]);
        })
        .await;
    }
}
