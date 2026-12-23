//! The typed rows the store hands out. No caller ever sees an Arrow or LanceDB type: every read
//! below returns one of these, or `serde_json::Value` rows for the generic table browser, whose
//! whole point is that its shape is the table's.

use serde::{Deserialize, Serialize};

/// One row of `raw`: a turn-part of a session.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawRow {
    /// `raw:<session>/<seq:06>`.
    #[serde(default)]
    pub id: String,
    /// The session this part belongs to.
    #[serde(default)]
    pub session: String,
    /// Position in the session, from 0, contiguous.
    #[serde(default)]
    pub seq: i64,
    /// `user`, `assistant`, `tool`, `system` or `meta`.
    #[serde(default)]
    pub role: String,
    /// The part's text.
    #[serde(default)]
    pub text: String,
    /// The writer's source name.
    #[serde(default)]
    pub source: String,
    /// The session title, or `""`.
    #[serde(default)]
    pub title: String,
    /// The normalizer's kind.
    #[serde(default)]
    pub kind: String,
    /// The part's own timestamp.
    #[serde(default)]
    pub ts: String,
    /// The project path.
    #[serde(default)]
    pub project: String,
    /// The session's start.
    #[serde(default)]
    pub created: String,
    /// A sub-agent thread.
    #[serde(default)]
    pub is_subagent: bool,
    /// The fork fingerprint: the running fingerprint from the conversation's first message of the person,
    /// bookkeeping lines carrying the one before them; `""` before that message; `None` (null) where it was never
    /// worked out. Written by the save with the row; older tables without this column omit it on write.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tree_fp: Option<String>,
}

/// One row of `session_cache`: a beat.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BeatRow {
    /// `narr:<session>/<fp>/<seq:06>`.
    #[serde(default)]
    pub id: String,
    /// The session narrated.
    #[serde(default)]
    pub session: String,
    /// The narration recipe.
    #[serde(default)]
    pub fingerprint: String,
    /// The beat's index.
    #[serde(default)]
    pub seq: i64,
    /// The narration.
    #[serde(default)]
    pub text: String,
    /// When it was written.
    #[serde(default)]
    pub ts: String,
    /// The first `raw.seq` the beat covers.
    #[serde(default)]
    pub first_seq: i64,
    /// The last `raw.seq` the beat covers.
    #[serde(default)]
    pub last_seq: i64,
}

/// One row of `narrative_summary`: a tile.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TileRow {
    /// `tile:<24 hex>`.
    #[serde(default)]
    pub id: String,
    /// The session.
    #[serde(default)]
    pub session: String,
    /// The run the tile belongs to.
    #[serde(default)]
    pub run_id: String,
    /// The narration recipe under it.
    #[serde(default)]
    pub narration_fp: String,
    /// The rollup recipe that wrote it.
    #[serde(default)]
    pub rollup_fp: String,
    /// How many beats it covers.
    #[serde(default)]
    pub rank: i64,
    /// Its index at that rank.
    #[serde(default)]
    pub seq: i64,
    /// The first beat covered.
    #[serde(default)]
    pub lo: i64,
    /// The last beat covered.
    #[serde(default)]
    pub hi: i64,
    /// The summary.
    #[serde(default)]
    pub text: String,
    /// When it was written.
    #[serde(default)]
    pub ts: String,
}

/// One row of `digest_run`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DigestRunRow {
    /// `run_<12 hex>`.
    #[serde(default)]
    pub run_id: String,
    /// The session analysed.
    #[serde(default)]
    pub session: String,
    /// The narration recipe its beats come from.
    #[serde(default)]
    pub narration_fp: String,
    /// When the run started.
    #[serde(default)]
    pub created: String,
}

/// One row of `session_summary`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SessionSummaryRow {
    /// The session.
    #[serde(default)]
    pub session: String,
    /// The run the title came from.
    #[serde(default)]
    pub run_id: String,
    /// A short title.
    #[serde(default)]
    pub title: String,
    /// One sentence.
    #[serde(default)]
    pub sentence: String,
    /// The tile it was written from.
    #[serde(default)]
    pub top_tile_id: String,
    /// That tile's rank.
    #[serde(default)]
    pub top_rank: i64,
    /// The model that wrote it.
    #[serde(default)]
    pub model: String,
    /// When.
    #[serde(default)]
    pub created: String,
}

/// One row of `nodes`, without its vector.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NodeRow {
    /// The node id.
    #[serde(default)]
    pub id: String,
    /// `concept`, `rule`, …, or `object`.
    #[serde(default)]
    pub category: String,
    /// `text`, `image`, ….
    #[serde(default)]
    pub modality: String,
    /// The node's text.
    #[serde(default)]
    pub text: String,
    /// Its title.
    #[serde(default)]
    pub title: String,
    /// An asset digest, or `""`.
    #[serde(default)]
    pub asset_ref: String,
    /// The project, or for a narration object the session.
    #[serde(default)]
    pub project: String,
    /// First seen.
    #[serde(default)]
    pub ts_first: String,
    /// Last seen.
    #[serde(default)]
    pub ts_last: String,
    /// A JSON string.
    #[serde(default)]
    pub meta: String,
    /// The run that minted it (stored in a dedicated column on table-bucket stores, `meta.minted_by` on legacy plain stores); `None` on a plain store.
    #[serde(default)]
    pub run_id: Option<String>,
    /// The run whose read covered it (the read receipt); `None` on a plain store.
    #[serde(default)]
    pub read_by: Option<String>,
    /// For a beat or tile node, its block's id; `None` on a plain store.
    #[serde(default)]
    pub block_id: Option<String>,
}

/// One row of `edges`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EdgeRow {
    /// `<src>|<relation>|<dst>`.
    #[serde(default)]
    pub id: String,
    /// The edge's source node.
    #[serde(default)]
    pub src: String,
    /// The edge's target node.
    #[serde(default)]
    pub dst: String,
    /// `grounds`, `mentions`, `supersedes`, `proposed_by`, `operates_on`, ….
    #[serde(default)]
    pub relation: String,
    /// Stance, signed, in [-1, 1].
    #[serde(default)]
    pub valence: f64,
    /// Recency, in [0, 1].
    #[serde(default)]
    pub hot: f64,
    /// Closeness of the ends, or -2.0 for "not computed".
    #[serde(default)]
    pub central: f64,
    /// When the edge was written.
    #[serde(default)]
    pub ts: String,
    /// `<session>|<run>` for a reading.
    #[serde(default)]
    pub source_session: String,
}

/// One row of `jobs`: the queue's record of one unit of work.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct JobRow {
    /// `job:<12 hex>`.
    #[serde(default)]
    pub id: String,
    /// The stage. (The column is `kind`.)
    #[serde(default)]
    pub kind: String,
    /// The session, or `""` for a store stage.
    #[serde(default)]
    pub session: String,
    /// A recipe fingerprint, or `""`.
    #[serde(default)]
    pub fingerprint: String,
    /// `pending`, `running`, `done` or `failed`.
    #[serde(default)]
    pub status: String,
    /// The last non-empty line of the log, cut to 200 characters.
    #[serde(default)]
    pub detail: String,
    /// When it started.
    #[serde(default)]
    pub started: String,
    /// When it ended.
    #[serde(default)]
    pub finished: String,
    /// The host the child ran on.
    #[serde(default)]
    pub host: String,
    /// The child's pid.
    #[serde(default)]
    pub pid: i64,
    /// A short opaque token.
    #[serde(default)]
    pub token: String,
}

/// A table's size: rows now, and the version those rows are at.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TableStat {
    /// The table's name.
    pub table: String,
    /// How many rows it holds.
    pub rows: usize,
    /// Its current version.
    pub version: u64,
}

/// One column of a table, as the inspector names it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColumnMeta {
    /// The column's name.
    pub name: String,
    /// Its Arrow type, spelled the way the inspector shows it.
    #[serde(rename = "type")]
    pub type_name: String,
}

/// One page of any table, without the heavy columns.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TablePage {
    /// The table read.
    pub table: String,
    /// Rows matching the filter.
    pub total: usize,
    /// The page's offset.
    pub offset: usize,
    /// The page's size.
    pub limit: usize,
    /// The columns sent.
    pub columns: Vec<ColumnMeta>,
    /// The columns withheld: vectors and blobs.
    pub hidden: Vec<String>,
    /// The rows, long strings cut.
    pub rows: Vec<serde_json::Value>,
    /// The filter used, or `""`.
    pub r#where: String,
    /// Whether the page could be sorted.
    pub sorted: bool,
}

/// What one session looks like from `raw` alone: the light scan's aggregate.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RawSessionStat {
    /// The session id.
    pub session: String,
    /// Its writer's source name.
    pub source: String,
    /// The transcript's own title, or `""`.
    pub title: String,
    /// The session's start.
    pub created: String,
    /// The earliest message timestamp.
    pub first_ts: String,
    /// The latest message timestamp.
    pub last_ts: String,
    /// How many messages the store holds.
    pub messages: usize,
    /// A sub-agent thread.
    pub is_subagent: bool,
    /// What the piece is (B4 D3; capture rules P5): `conversation`, `sub-agent`, `compaction`,
    /// `side-question`, `workflow`, `spawned-thread`, `sdk-run`, `side-file`, `nothing-said`, or
    /// `superseded` (rows set aside by a cut). `""` where the writer said nothing.
    #[serde(default)]
    pub kind: String,
    /// The store session id of the session it belongs to, or `""` for a session of its own.
    #[serde(default)]
    pub parent: String,
    /// Its `user`, `mail` and `assistant` messages, maintained on save. `None` where the
    /// record does not know yet (older rows or cuts): readers fall back to counting `raw`.
    #[serde(default)]
    pub turns: Option<i64>,
    /// Its `assistant` messages, kept beside `turns`.
    #[serde(default)]
    pub replies: Option<i64>,
    /// Count of narratable rows ([`narratable`]), maintained on save. `None` where the record does
    /// not know yet (older rows or cuts): the loose-ends check backfills it once.
    #[serde(default)]
    pub narratable: Option<i64>,
    /// The `seq` of its last row narration narrates, `-1` when it has none; `None` beside an unknown count.
    #[serde(default)]
    pub narratable_last: Option<i64>,
    /// User-assigned conversation name, `""` until named. Wins over every other title wherever
    /// one is shown. Captured directly from name updates rather than distilled.
    #[serde(default)]
    pub given_title: String,
    /// Who gave it: the program that sent the name (the post's writer, such as Pioneer chat); `""` until named.
    #[serde(default)]
    pub given_by: String,
    /// When the name was posted (UTC, RFC 3339); `""` until named.
    #[serde(default)]
    pub given_at: String,
    /// The conversation this one branches from: the earlier conversation sharing the longest prefix from
    /// the first user message. `""` for a conversation that is not a branch.
    #[serde(default)]
    pub origin: String,
    /// The branch point: this conversation's `seq` of the last message shared with its origin. `None` for a
    /// conversation that is not a branch.
    #[serde(default)]
    pub branch_point: Option<i64>,
}

/// Whether narration renders a row: matches `narrate._render` (`inputs/tools/narrate.py`), which keeps a
/// user message or agent mail with text, a response or thinking line with text, and any tool call,
/// dropping tool results, bookkeeping lines (cost, mode, last prompt), injected context, task
/// notifications, and system notices. The store tracks this count so loose-ends checks read
/// `session_stats` instead of scanning `raw`. Both Rust and Python are tested against one shared fixture
/// (`inputs/tools/fixtures/narratable.json`).
pub fn narratable(role: &str, kind: &str, text: &str) -> bool {
    let said = !text.trim().is_empty();
    match kind {
        "message" => role == "user" && said,
        "mail" => role == "mail" && said,
        "response" | "thinking" => said,
        "tool_call" => true,
        _ => false,
    }
}

/// The narratable count and the last narratable `seq` over some rows, `(0, -1)` when none.
pub fn narratable_of<'a>(rows: impl Iterator<Item = (i64, &'a str, &'a str, &'a str)>) -> (i64, i64) {
    rows.fold((0, -1), |(n, last), (seq, role, kind, text)| {
        if narratable(role, kind, text) { (n + 1, last.max(seq)) } else { (n, last) }
    })
}

#[cfg(test)]
mod narratable_tests {
    /// Shared fixture also used by `inputs/tools/test_loose_ends.py` to keep Rust and Python rules in sync.
    #[test]
    fn the_store_counts_what_narration_narrates_on_the_shared_fixture() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../inputs/tools/fixtures/narratable.json");
        let rows: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(rows.len() > 10);
        for r in &rows {
            let s = |k: &str| r[k].as_str().unwrap().to_string();
            assert_eq!(super::narratable(&s("role"), &s("kind"), &s("text")), r["narratable"].as_bool().unwrap(), "{r}");
        }
    }

    #[test]
    fn the_count_and_the_last_narratable_row() {
        let rows = [(3, "user", "message", "hi"), (4, "meta", "cost", "$1"), (7, "assistant", "response", "ok"),
                    (9, "tool", "tool_result", "x")];
        assert_eq!(super::narratable_of(rows.iter().copied()), (2, 7));
        assert_eq!(super::narratable_of(std::iter::empty()), (0, -1));
    }
}

/// One nearest-neighbour hit, before any join.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Neighbour {
    /// The node id the vector belongs to.
    pub node_id: String,
    /// L2 distance; lower is nearer.
    pub distance: f64,
}

/// One `assets` row without its bytes: what the asset door answers with (section 5.1).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssetMeta {
    /// The content address: the sha256 of the bytes, 64 lowercase hex characters.
    pub sha256: String,
    /// What kind of thing it is: `image`, `file`, `pdf`, …
    pub kind: String,
    /// The mime type the writer sent it with.
    pub mime: String,
    /// How many bytes the store holds.
    pub byte_len: i64,
    /// Bucket-relative S3 object key (`assets/<sha256>`) when bytes live in standard SeaweedFS S3;
    /// `None` for legacy pre-migration rows whose bytes still sit inline in `assets.data`.
    #[serde(default)]
    pub s3_key: Option<String>,
}
