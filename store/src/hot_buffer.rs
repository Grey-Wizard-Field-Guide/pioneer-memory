// =====================================================================================================
// STANDING PROCEDURE — the Hot Buffer, the flush and data handling: raise any inconsistency or block
// explicitly, with evidence; investigate read-only; make no change to them without discussion and approval
// first. Missing data is not necessarily broken: find why before filling it. Judge by the state of the data,
// not by error types.
// =====================================================================================================

//! The Hot Buffer: the single landing zone for every write.
//!
//! One table, [`HOT_BUFFER`], one row per instance of a node: the node, its vectors (one column per
//! embedding task type, named by its label), its beat or tile, its immediate edges, its status
//! (passing or missed), whether it is ready, whether it is a removal, and who wrote it. Writers append
//! instances with [`write_instances`], mark them ready with [`mark_ready`] and remove a node with
//! [`delete_nodes`]; nothing here writes a home table. [`prepare`] declares the buffer and the flush log
//! and gives the beats and tiles home tables their `status` column.
//!
//! Every table is opened with [`open_table`](crate::open_table), never by name through the
//! connection. Nothing here names a model, a width tied to a model, or a setup's key.

use std::collections::BTreeMap;

use crate::{Embedding, NodeRecord, ObjectKind, Status};

mod flush;
mod layout;
mod reads;
mod removals;
pub(crate) mod rows;
mod rules;
// Filtered and aggregate live scans layered over the Hot Buffer and home tables
mod scans;
mod writes;

pub use flush::{
    flush, land, recent_flush_left_nodes, record_version_pin, tell_worker, worker_last_finished, FlushOptions,
    FlushReport, FlushStep, Landed, Left, Missed, WorkerJob,
};
pub use layout::{buffer_layouts, buffer_layouts_optional};
pub use reads::{
    hot_buffer_rows, hot_buffer_rows_for, last_flush, live_edges, live_nearest, live_nodes, live_nodes_with_visibility,
    live_vectors, LiveHit, LiveNode, Source, Visibility,
};
pub use rows::Row as BufferRow;
pub(crate) use rows::encode as encode_buffer_rows;
pub use rules::is_placed_complete;
pub use writes::{delete_nodes, mark_ready, prepare, write_instances};
pub use removals::{edge_removal_layout, remove_edges, EDGE_REMOVALS};
pub(crate) use rules::now_iso;
pub use scans::{
    block_node_id, live_blocks, live_blocks_with_visibility, live_categories, live_edge_counts_by_src,
    live_edges_where, live_nodes_where, pending_nodes, ready_signals, BlockScope, LiveBlock, Pending, NOT_MARKED_READY,
};

/// The Hot Buffer's table.
pub const HOT_BUFFER: &str = "hot_buffer";
/// The flush log's table: one row per finished flush.
pub const FLUSH_LOG: &str = "flush_log";

/// One instance's id: a UUIDv7 as lower-case text. The newest instance has the greatest id.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct InstanceId(pub String);

impl std::fmt::Display for InstanceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A beat as `session_cache` holds it. `id` is `narration:<session>/<seq, six digits>`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BeatRecord {
    pub id: String,
    pub session: String,
    /// Provenance: the key of the narrator setup that wrote it.
    pub fingerprint: String,
    pub seq: i64,
    pub text: String,
    pub ts: String,
    pub first_seq: i64,
    pub last_seq: i64,
    pub run_id: Option<String>,
}

/// A tile as `narrative_summary` holds it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TileRecord {
    pub id: String,
    pub session: String,
    /// Provenance, as the home table keeps it.
    pub narration_fp: String,
    pub rollup_fp: String,
    pub rank: i64,
    pub seq: i64,
    pub lo: i64,
    /// The last beat it covers: a partial tile is one whose `hi` is short of its span's end.
    pub hi: i64,
    pub text: String,
    pub children: Vec<String>,
    pub ts: String,
    pub run_id: String,
}

/// The block an instance carries, if its node is a beat or a tile.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Block {
    Beat(BeatRecord),
    Tile(TileRecord),
}

/// An edge as `edges` holds it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EdgeRecord {
    pub id: String,
    pub src: String,
    pub dst: String,
    pub relation: String,
    pub valence: f64,
    pub hot: f64,
    pub central: f64,
    pub ts: String,
    pub source_session: String,
    /// A link's details as JSON text (stage 3.5, A2): which door it goes through, when it runs, how it is
    /// written, whether it was removed. Carried by the buffer and landed by the flush unchanged, where the
    /// tables have the column (a project bucket's); `None` where a link has none, and on the store's own.
    pub meta: Option<String>,
}

/// Who made an instance. Recorded on the row; no read decides anything by it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Provenance {
    /// The task type that made the content: `narrator`, `summarizer`, `embedder`, or a tool's name
    /// where no task type did.
    pub task_type: String,
    /// The key of that task type's setup record, when there is one.
    pub setup: Option<String>,
    /// The process that wrote the row.
    pub writer: String,
}

/// One version of one node, with everything that belongs to it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Instance {
    pub node: NodeRecord,
    pub object_kind: Option<ObjectKind>,
    /// By embedding task type label, as `VectorRecord::vectors`.
    pub vectors: BTreeMap<String, Embedding>,
    pub block: Option<Block>,
    /// Its immediate edges: each has the node as one of its ends.
    pub edges: Vec<EdgeRecord>,
    /// Passing or missed: an ordinary status, carried home.
    pub status: Status,
    /// Why a missed block missed. Only on a missed instance, and required there.
    pub reason: Option<String>,
    /// Written complete and ready for flush, or still being built.
    pub ready: bool,
    pub provenance: Provenance,
}

/// A tile above a block that turned ready, by position: queue it for rebuild.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AncestorSignal {
    pub session: String,
    pub rank: i64,
    pub index: i64,
}

/// What a write did.
#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    /// The instances written or marked, in the order given.
    pub instances: Vec<InstanceId>,
    /// The ancestors of every block that became ready in this write, each once, ordered.
    pub signals: Vec<AncestorSignal>,
    /// Ids given to `mark_ready` that the buffer no longer holds: flushed, or superseded.
    pub not_found: Vec<InstanceId>,
    /// The buffer's version after the write.
    pub version: u64,
}
