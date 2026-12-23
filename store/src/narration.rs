//! The narrator's pull functions: narration beats, read by session and position.
//!
//! Every reader of the memory finds a session's beats here. A read names a session and a position
//! (or a range of them), never a model, a task type or a fingerprint, and the answer carries none:
//! one [`NarrationBeat`] per position, the stored row untouched, with its [`Status`].
//!
//! **The rule at one position** ([`resolve`]): rows are first made one per `id`, the last row read
//! winning. If any passes, the passing row whose provenance record has the latest
//! `narrative_run.created` wins; if none passes, the missed row chosen the same way, marked
//! [`Status::Missed`]. Equal `created` goes to the greater fingerprint; a fingerprint with no
//! `narrative_run` row counts as oldest. `inputs/tools/narration.py` keeps the same rule for the tools.
//!
//! The fingerprint stays on every row as provenance. Only [`Store::narration_beats_over_recipe`]
//! filters by one, and no default read calls it. Tiles are found by run, rank and index, as their id
//! already is.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::reads::{Ints, Strs};
use crate::{sql_str, BeatRow, Error, Store, TileRow};

/// Whether a stored beat or tile carries content.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// It holds content.
    Passing,
    /// It holds nothing: an empty text, or one of the three texts below.
    Missed,
}

/// The three texts a block holds when it produced no content.
pub const NO_OUTPUT: &str = "(no output)";
/// Written where a beat or tile could not be built; recorded in `parse_error`.
pub const GAP: &str = "[gap: this block could not be summarised and is unintelligible — see parse_error]";
/// Written, without a model call, for an exchange that is only an interrupt.
pub const INTERRUPTED: &str = "(interrupted — nothing to narrate)";

/// `Missed` when `text`, trimmed, is empty or is exactly one of the three texts above; else `Passing`.
pub fn status_of(text: &str) -> Status {
    let t = text.trim();
    if t.is_empty() || t == NO_OUTPUT || t == GAP || t == INTERRUPTED {
        Status::Missed
    } else {
        Status::Passing
    }
}

/// A narration beat as a read gets it: the stored row, untouched, and its status.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NarrationBeat {
    /// The row as the store holds it.
    pub row: BeatRow,
    /// Whether it carries content.
    pub status: Status,
}

/// A tile as a read gets it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NarrationTile {
    /// The row as the store holds it.
    pub row: TileRow,
    /// Whether it carries content.
    pub status: Status,
}

/// How far one session's narration reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NarrationExtent {
    /// Distinct positions holding any beat, passing or missed.
    pub positions: usize,
    /// Distinct positions whose resolved beat passes.
    pub satisfied: usize,
    /// The last `raw.seq` any beat of the session covers; -1 when it has none.
    pub narrated_to: i64,
    /// The highest beat position `seq` present in the session; -1 when it has none.
    #[serde(default = "default_neg_one")]
    pub max_seq: i64,
}

fn default_neg_one() -> i64 {
    -1
}

impl Default for NarrationExtent {
    fn default() -> Self {
        NarrationExtent { positions: 0, satisfied: 0, narrated_to: -1, max_seq: -1 }
    }
}

impl NarrationExtent {
    /// The exclusive position span `0..span` covering the highest beat present: `max_seq + 1`, or `0` when empty.
    pub fn span(&self) -> usize {
        if self.max_seq < 0 { 0 } else { (self.max_seq + 1) as usize }
    }
}

/// The order a candidate is ranked by: known before unknown, then `created`, then the fingerprint.
fn rank_key<'a>(fp: &'a str, made_at: &'a HashMap<String, String>) -> (bool, &'a str, &'a str) {
    match made_at.get(fp) {
        Some(c) => (true, c.as_str(), fp),
        None => (false, "", fp),
    }
}

/// Which of several `(fingerprint, passing)` candidates wins, by the rule; `None` for none.
fn pick<'a, I>(cands: I, made_at: &HashMap<String, String>) -> Option<(usize, Status)>
where
    I: IntoIterator<Item = (&'a str, bool)>,
{
    let cands: Vec<(&str, bool)> = cands.into_iter().collect();
    if cands.is_empty() {
        return None;
    }
    let any_pass = cands.iter().any(|(_, p)| *p);
    let status = if any_pass { Status::Passing } else { Status::Missed };
    let best = cands
        .iter()
        .enumerate()
        .filter(|(_, (_, p))| !any_pass || *p)
        .max_by(|(_, (a, _)), (_, (b, _))| rank_key(a, made_at).cmp(&rank_key(b, made_at)))
        .map(|(i, _)| i)?;
    Some((best, status))
}

/// Rows made one per id, the last row read winning, in the order each id was first seen.
fn one_per_id<T, F: Fn(&T) -> &str>(rows: Vec<T>, id: F) -> Vec<T> {
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut out: Vec<T> = Vec::with_capacity(rows.len());
    for r in rows {
        match at.get(id(&r)) {
            Some(&i) => out[i] = r,
            None => {
                at.insert(id(&r).to_string(), out.len());
                out.push(r);
            }
        }
    }
    out
}

/// The beat that satisfies one position, from every row stored there. `made_at` maps a
/// provenance fingerprint to its `narrative_run.created`. `None` for no rows.
pub fn resolve(rows: Vec<BeatRow>, made_at: &HashMap<String, String>) -> Option<NarrationBeat> {
    let rows = one_per_id(rows, |r| r.id.as_str());
    let (i, status) = pick(
        rows.iter().map(|r| (r.fingerprint.as_str(), status_of(&r.text) == Status::Passing)),
        made_at,
    )?;
    Some(NarrationBeat { row: rows.into_iter().nth(i).expect("picked from these rows"), status })
}

/// Rows grouped by position and resolved, in `seq` order.
fn by_position(rows: Vec<BeatRow>, made_at: &HashMap<String, String>) -> Vec<NarrationBeat> {
    let mut groups: std::collections::BTreeMap<i64, Vec<BeatRow>> = std::collections::BTreeMap::new();
    for r in rows {
        groups.entry(r.seq).or_default().push(r);
    }
    groups.into_values().filter_map(|g| resolve(g, made_at)).collect()
}

/// What a whole-session scan keeps of one row: enough to resolve a position without its text.
struct Slim {
    id: String,
    fp: String,
    passing: bool,
}

/// Fold slim rows, grouped by position, into an extent.
fn extent_of(groups: HashMap<i64, Vec<Slim>>, narrated_to: i64, made_at: &HashMap<String, String>) -> NarrationExtent {
    let mut e = NarrationExtent { positions: 0, satisfied: 0, narrated_to, max_seq: -1 };
    for (seq, rows) in groups {
        let rows = one_per_id(rows, |r| r.id.as_str());
        if let Some((_, status)) = pick(rows.iter().map(|r| (r.fp.as_str(), r.passing)), made_at) {
            e.positions += 1;
            e.max_seq = e.max_seq.max(seq);
            if status == Status::Passing {
                e.satisfied += 1;
            }
        }
    }
    e
}

const T_BEATS: &str = "session_cache";
const T_TILES: &str = "narrative_summary";
const T_RECIPES: &str = "narrative_run";
const BEAT_COLS: [&str; 8] = ["id", "session", "fingerprint", "seq", "text", "ts", "first_seq", "last_seq"];
const TILE_COLS: [&str; 11] =
    ["id", "session", "run_id", "narration_fp", "rollup_fp", "rank", "seq", "lo", "hi", "text", "ts"];

fn not_found(e: &Error) -> bool {
    matches!(e, Error::Store(m) if m.contains("was not found") || m.contains("not found"))
}

impl Store {
    /// The provenance order: fingerprint -> `narrative_run.created`. Held by the `Store` and read again
    /// when a fingerprint in `wanted` is not in it.
    async fn made_at(&self, wanted: &HashSet<String>) -> Result<HashMap<String, String>, Error> {
        {
            let held = self.made_at.read().unwrap();
            if let Some(m) = held.as_ref() {
                if wanted.iter().all(|fp| fp.is_empty() || m.contains_key(fp)) {
                    return Ok(m.clone());
                }
            }
        }
        let mut m: HashMap<String, String> = HashMap::new();
        let res = self
            .scan(T_RECIPES, None, &["fingerprint", "created"], |b| {
                let (fp, created) = (Strs::of(b, "fingerprint"), Strs::of(b, "created"));
                for i in 0..b.num_rows() {
                    m.insert(fp.get(i).to_string(), created.get(i).to_string());
                }
            })
            .await;
        match res {
            Ok(()) => {}
            Err(e) if not_found(&e) => {}
            Err(e) => return Err(e),
        }
        *self.made_at.write().unwrap() = Some(m.clone());
        Ok(m)
    }

    /// Every beat row matching a filter, as stored. A missing table reads as no rows.
    async fn beat_rows(&self, filter: &str) -> Result<Vec<BeatRow>, Error> {
        let mut out: Vec<BeatRow> = Vec::new();
        let res = self
            .scan(T_BEATS, Some(filter), &BEAT_COLS, |b| {
                let s = |n| Strs::of(b, n);
                let (id, session, fp, text, ts) = (s("id"), s("session"), s("fingerprint"), s("text"), s("ts"));
                let (seq, first, last) = (Ints::of(b, "seq"), Ints::of(b, "first_seq"), Ints::of(b, "last_seq"));
                for i in 0..b.num_rows() {
                    out.push(BeatRow {
                        id: id.get(i).to_string(),
                        session: session.get(i).to_string(),
                        fingerprint: fp.get(i).to_string(),
                        seq: seq.get(i),
                        text: text.get(i).to_string(),
                        ts: ts.get(i).to_string(),
                        first_seq: first.get(i),
                        last_seq: last.get(i),
                    });
                }
            })
            .await;
        match res {
            Ok(()) => Ok(out),
            Err(e) if not_found(&e) => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }

    async fn resolved(&self, filter: &str) -> Result<Vec<NarrationBeat>, Error> {
        let rows = self.beat_rows(filter).await?;
        let fps: HashSet<String> = rows.iter().map(|r| r.fingerprint.clone()).collect();
        let order = self.made_at(&fps).await?;
        Ok(by_position(rows, &order))
    }

    /// The beat at one position of a session.
    pub async fn narration_beat(&self, session: &str, seq: i64) -> Result<Option<NarrationBeat>, Error> {
        Ok(self.narration_beats(session, &[seq]).await?.remove(&seq))
    }

    /// The beat at one position of a session, with explicit hot-buffer [`crate::Visibility`].
    pub async fn narration_beat_with_visibility(
        &self,
        session: &str,
        seq: i64,
        vis: crate::Visibility,
    ) -> Result<Option<NarrationBeat>, Error> {
        Ok(self.narration_beats_with_visibility(session, &[seq], vis).await?.remove(&seq))
    }

    /// The beats at the named positions, one query; a position with no beat is absent from the map.
    pub async fn narration_beats(&self, session: &str, seqs: &[i64]) -> Result<HashMap<i64, NarrationBeat>, Error> {
        self.narration_beats_with_visibility(session, seqs, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::narration_beats`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn narration_beats_with_visibility(
        &self,
        session: &str,
        seqs: &[i64],
        vis: crate::Visibility,
    ) -> Result<HashMap<i64, NarrationBeat>, Error> {
        if self.is_table_bucket() {
            return self.live_narration_beats_with_visibility(session, seqs, vis).await;
        }
        if seqs.is_empty() {
            return Ok(HashMap::new());
        }
        let list: Vec<String> = seqs.iter().map(|s| s.to_string()).collect();
        let filter = format!("session = {} AND seq IN ({})", sql_str(session)?, list.join(","));
        Ok(self.resolved(&filter).await?.into_iter().map(|b| (b.row.seq, b)).collect())
    }

    /// The beats at positions `lo..hi`, in `seq` order, one per position that holds any beat.
    pub async fn narration_beats_over(&self, session: &str, lo: i64, hi: i64) -> Result<Vec<NarrationBeat>, Error> {
        self.narration_beats_over_with_visibility(session, lo, hi, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::narration_beats_over`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn narration_beats_over_with_visibility(
        &self,
        session: &str,
        lo: i64,
        hi: i64,
        vis: crate::Visibility,
    ) -> Result<Vec<NarrationBeat>, Error> {
        if self.is_table_bucket() {
            return self.live_narration_beats_over_with_visibility(session, lo, hi, vis).await;
        }
        let filter = format!("session = {} AND seq >= {lo} AND seq < {hi}", sql_str(session)?);
        self.resolved(&filter).await
    }

    /// Filtered by provenance: only beats made under fingerprint `recipe`, then the same rule. No
    /// default read calls it.
    pub async fn narration_beats_over_recipe(
        &self,
        session: &str,
        recipe: &str,
        lo: i64,
        hi: i64,
    ) -> Result<Vec<NarrationBeat>, Error> {
        if self.is_table_bucket() {
            let all = self.live_narration_beats_over(session, lo, hi).await?;
            return Ok(all.into_iter().filter(|b| b.row.fingerprint == recipe).collect());
        }
        let filter = format!(
            "session = {} AND fingerprint = {} AND seq >= {lo} AND seq < {hi}",
            sql_str(session)?,
            sql_str(recipe)?
        );
        self.resolved(&filter).await
    }

    /// Scan beats without their text kept: `session -> seq -> rows`, and each session's last `last_seq`.
    async fn slim_scan(
        &self,
        filter: Option<&str>,
    ) -> Result<(HashMap<String, HashMap<i64, Vec<Slim>>>, HashMap<String, i64>, HashSet<String>), Error> {
        let mut groups: HashMap<String, HashMap<i64, Vec<Slim>>> = HashMap::new();
        let mut last: HashMap<String, i64> = HashMap::new();
        let mut fps: HashSet<String> = HashSet::new();
        let res = self
            .scan(T_BEATS, filter, &["id", "session", "fingerprint", "seq", "text", "last_seq"], |b| {
                let (id, session, fp, text) =
                    (Strs::of(b, "id"), Strs::of(b, "session"), Strs::of(b, "fingerprint"), Strs::of(b, "text"));
                let (seq, ls) = (Ints::of(b, "seq"), Ints::of(b, "last_seq"));
                for i in 0..b.num_rows() {
                    let s = session.get(i);
                    if !groups.contains_key(s) {
                        groups.insert(s.to_string(), HashMap::new());
                        last.insert(s.to_string(), -1);
                    }
                    let f = fp.get(i);
                    if !fps.contains(f) {
                        fps.insert(f.to_string());
                    }
                    groups.get_mut(s).expect("inserted above").entry(seq.get(i)).or_default().push(Slim {
                        id: id.get(i).to_string(),
                        fp: f.to_string(),
                        passing: status_of(text.get(i)) == Status::Passing,
                    });
                    let l = last.get_mut(s).expect("inserted above");
                    *l = (*l).max(ls.get(i));
                }
            })
            .await;
        match res {
            Ok(()) => Ok((groups, last, fps)),
            Err(e) if not_found(&e) => Ok((HashMap::new(), HashMap::new(), HashSet::new())),
            Err(e) => Err(e),
        }
    }

    /// How far one session's narration reaches.
    pub async fn narration_extent(&self, session: &str) -> Result<NarrationExtent, Error> {
        self.narration_extent_with_visibility(session, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::narration_extent`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn narration_extent_with_visibility(
        &self,
        session: &str,
        vis: crate::Visibility,
    ) -> Result<NarrationExtent, Error> {
        if self.is_table_bucket() {
            return self.live_narration_extent_with_visibility(session, vis).await;
        }
        let filter = format!("session = {}", sql_str(session)?);
        let (mut groups, last, fps) = self.slim_scan(Some(&filter)).await?;
        let order = self.made_at(&fps).await?;
        Ok(match groups.remove(session) {
            Some(g) => extent_of(g, last.get(session).copied().unwrap_or(-1), &order),
            None => NarrationExtent::default(),
        })
    }

    /// The same for every session, in one scan: the session list and the health endpoint's "behind".
    pub async fn narration_extents(&self) -> Result<HashMap<String, NarrationExtent>, Error> {
        self.narration_extents_with_visibility(crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::narration_extents`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn narration_extents_with_visibility(
        &self,
        vis: crate::Visibility,
    ) -> Result<HashMap<String, NarrationExtent>, Error> {
        if self.is_table_bucket() {
            return self.live_narration_extents_with_visibility(vis).await;
        }
        let (groups, last, fps) = self.slim_scan(None).await?;
        let order = self.made_at(&fps).await?;
        Ok(groups
            .into_iter()
            .map(|(s, g)| {
                let l = last.get(&s).copied().unwrap_or(-1);
                (s, extent_of(g, l, &order))
            })
            .collect())
    }

    /// The tile at `(rank, seq)` of a run.
    pub async fn tile_at(&self, run_id: &str, rank: i64, seq: i64) -> Result<Option<NarrationTile>, Error> {
        Ok(self.tiles_at(run_id, &[(rank, seq)]).await?.remove(&(rank, seq)))
    }

    /// The tiles at the named `(rank, seq)` places of a run, one query.
    pub async fn tiles_at(
        &self,
        run_id: &str,
        blocks: &[(i64, i64)],
    ) -> Result<HashMap<(i64, i64), NarrationTile>, Error> {
        self.tiles_at_with_visibility(run_id, blocks, crate::Visibility::ReadyOnly).await
    }

    /// Like [`Store::tiles_at`], with explicit hot-buffer [`crate::Visibility`].
    pub async fn tiles_at_with_visibility(
        &self,
        run_id: &str,
        blocks: &[(i64, i64)],
        vis: crate::Visibility,
    ) -> Result<HashMap<(i64, i64), NarrationTile>, Error> {
        if self.is_table_bucket() {
            return self.live_tiles_at_with_visibility(run_id, blocks, vis).await;
        }
        if blocks.is_empty() {
            return Ok(HashMap::new());
        }
        let places: Vec<String> = blocks.iter().map(|(r, s)| format!("(rank = {r} AND seq = {s})")).collect();
        let filter = format!("run_id = {} AND ({})", sql_str(run_id)?, places.join(" OR "));
        let mut rows: Vec<TileRow> = Vec::new();
        let res = self
            .scan(T_TILES, Some(&filter), &TILE_COLS, |b| {
                let s = |n| Strs::of(b, n);
                let (id, session, run, nfp, rfp, text, ts) =
                    (s("id"), s("session"), s("run_id"), s("narration_fp"), s("rollup_fp"), s("text"), s("ts"));
                let (rank, seq, lo, hi) = (Ints::of(b, "rank"), Ints::of(b, "seq"), Ints::of(b, "lo"), Ints::of(b, "hi"));
                for i in 0..b.num_rows() {
                    rows.push(TileRow {
                        id: id.get(i).to_string(),
                        session: session.get(i).to_string(),
                        run_id: run.get(i).to_string(),
                        narration_fp: nfp.get(i).to_string(),
                        rollup_fp: rfp.get(i).to_string(),
                        rank: rank.get(i),
                        seq: seq.get(i),
                        lo: lo.get(i),
                        hi: hi.get(i),
                        text: text.get(i).to_string(),
                        ts: ts.get(i).to_string(),
                    });
                }
            })
            .await;
        match res {
            Ok(()) => {}
            Err(e) if not_found(&e) => return Ok(HashMap::new()),
            Err(e) => return Err(e),
        }
        let mut out: HashMap<(i64, i64), NarrationTile> = HashMap::new();
        for r in one_per_id(rows, |r| r.id.as_str()) {
            let status = status_of(&r.text);
            out.insert((r.rank, r.seq), NarrationTile { row: r, status });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN: &str = "eaec5623e8c89337";
    const DEEP: &str = "60e85f432c9c74dd";

    fn beat(fp: &str, seq: i64, text: &str) -> BeatRow {
        BeatRow {
            id: format!("narr:s/{fp}/{seq:06}"),
            session: "s".into(),
            fingerprint: fp.into(),
            seq,
            text: text.into(),
            ..Default::default()
        }
    }

    fn made() -> HashMap<String, String> {
        HashMap::from([
            (QWEN.to_string(), "2026-09-10T00:00:00+00:00".to_string()),
            (DEEP.to_string(), "2026-09-26T00:00:00+00:00".to_string()),
        ])
    }

    #[test]
    fn status_is_decided_from_the_text_alone() {
        for t in ["", "  \n", NO_OUTPUT, " (no output)\n", GAP, INTERRUPTED] {
            assert_eq!(status_of(t), Status::Missed, "{t:?}");
        }
        for t in ["The user asked.", "(no output) and more", "(interrupted)"] {
            assert_eq!(status_of(t), Status::Passing, "{t:?}");
        }
    }

    #[test]
    fn status_serializes_lowercase() {
        assert_eq!(serde_json::to_string(&Status::Passing).unwrap(), "\"passing\"");
        assert_eq!(serde_json::to_string(&Status::Missed).unwrap(), "\"missed\"");
    }

    #[test]
    fn qwen_passing_and_deepseek_passing_gives_deepseeks() {
        let got = resolve(vec![beat(QWEN, 5, "old"), beat(DEEP, 5, "new")], &made()).unwrap();
        assert_eq!((got.row.fingerprint.as_str(), got.status), (DEEP, Status::Passing));
        let got = resolve(vec![beat(DEEP, 5, "new"), beat(QWEN, 5, "old")], &made()).unwrap();
        assert_eq!(got.row.text, "new");
    }

    #[test]
    fn qwen_passing_and_deepseek_missed_gives_qwens() {
        let got = resolve(vec![beat(QWEN, 5, "old"), beat(DEEP, 5, NO_OUTPUT)], &made()).unwrap();
        assert_eq!((got.row.fingerprint.as_str(), got.status), (QWEN, Status::Passing));
    }

    #[test]
    fn both_missed_gives_deepseeks_marked_missed() {
        let got = resolve(vec![beat(QWEN, 5, INTERRUPTED), beat(DEEP, 5, "")], &made()).unwrap();
        assert_eq!((got.row.fingerprint.as_str(), got.status), (DEEP, Status::Missed));
    }

    #[test]
    fn a_fingerprint_with_no_record_counts_as_oldest_and_ties_go_to_the_greater() {
        let got = resolve(vec![beat("ffffffffffffffff", 5, "orphan"), beat(QWEN, 5, "old")], &made()).unwrap();
        assert_eq!(got.row.fingerprint, QWEN);
        let tie = HashMap::from([(QWEN.to_string(), "t".to_string()), (DEEP.to_string(), "t".to_string())]);
        let got = resolve(vec![beat(DEEP, 5, "a"), beat(QWEN, 5, "b")], &tie).unwrap();
        assert_eq!(got.row.fingerprint, QWEN.max(DEEP));
        let got = resolve(vec![beat("0000", 5, "a"), beat("ffff", 5, "b")], &HashMap::new()).unwrap();
        assert_eq!(got.row.fingerprint, "ffff");
    }

    #[test]
    fn rows_are_one_per_id_first_and_the_last_read_wins() {
        let got = resolve(vec![beat(QWEN, 5, "first"), beat(QWEN, 5, "second")], &made()).unwrap();
        assert_eq!(got.row.text, "second");
        let got = resolve(vec![beat(QWEN, 5, "first"), beat(QWEN, 5, NO_OUTPUT)], &made()).unwrap();
        assert_eq!(got.status, Status::Missed);
    }

    #[test]
    fn no_rows_is_none_and_text_is_untouched() {
        assert!(resolve(vec![], &made()).is_none());
        let got = resolve(vec![beat(QWEN, 5, "  spaced  ")], &made()).unwrap();
        assert_eq!(got.row.text, "  spaced  ");
    }

    #[test]
    fn by_position_is_in_seq_order_one_per_position() {
        let rows = vec![beat(QWEN, 2, "q2"), beat(DEEP, 1, "d1"), beat(QWEN, 1, "q1"), beat(QWEN, 0, "q0")];
        let got = by_position(rows, &made());
        let seen: Vec<(i64, &str)> = got.iter().map(|b| (b.row.seq, b.row.text.as_str())).collect();
        assert_eq!(seen, vec![(0, "q0"), (1, "d1"), (2, "q2")]);
    }

    #[test]
    fn an_extent_counts_every_position_and_the_satisfied_ones() {
        let mut g: HashMap<i64, Vec<Slim>> = HashMap::new();
        let slim = |fp: &str, seq: i64, passing: bool| Slim { id: format!("{fp}/{seq}"), fp: fp.into(), passing };
        g.entry(0).or_default().push(slim(QWEN, 0, true));
        g.entry(1).or_default().push(slim(QWEN, 1, false));
        g.entry(1).or_default().push(slim(DEEP, 1, true));
        g.entry(2).or_default().push(slim(QWEN, 2, false));
        let e = extent_of(g, 9, &made());
        assert_eq!(e, NarrationExtent { positions: 3, satisfied: 2, narrated_to: 9, max_seq: 2 });
        assert_eq!(e.span(), 3);
    }

    #[test]
    fn extent_span_covers_highest_beat_across_middle_gaps() {
        let mut g: HashMap<i64, Vec<Slim>> = HashMap::new();
        let slim = |fp: &str, seq: i64| Slim { id: format!("{fp}/{seq}"), fp: fp.into(), passing: true };
        for seq in [0, 1, 3, 4] {
            g.entry(seq).or_default().push(slim(QWEN, seq));
        }
        let e = extent_of(g, 20, &made());
        assert_eq!(e, NarrationExtent { positions: 4, satisfied: 4, narrated_to: 20, max_seq: 4 });
        assert_eq!(e.span(), 5);
        assert_eq!(NarrationExtent::default().span(), 0);
    }
}
