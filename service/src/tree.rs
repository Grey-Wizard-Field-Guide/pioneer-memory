//! Conversation trees: recording fork origins and branch points.
//!
//! - **Each message's fingerprint** ([`fps_for`]): the hourly save works out every message's fork fingerprint as it
//!   writes the messages, carried on from the conversation's previous message, and writes it with them in its one
//!   write to `raw` (`intake::tree_fps` is the rule).
//! - **Origin and branch point** ([`record`]): when a conversation's first message of the person arrives, one lookup
//!   of its first fingerprint finds the conversations holding it; only for those, the same lookup over its next
//!   fingerprints, in growing windows, finds how far each one goes. The origin is the one it shares the most with
//!   among those that started before it (the earliest on a tie); the branch point is this conversation's last
//!   message they share. A conversation that started *later* and shares more with this one than with its own
//!   origin (a fork posted before its origin) now names this one. Both land in the save's one write to the records.
//! - **The one-off fill** ([`fill`]): every message already held gets its fingerprint, worked out from its own
//!   conversation, in one change to `raw`; then every held conversation's origin and branch point by the same rule,
//!   in one write to the records. Run once during a maintenance pause with saves paused.
//!
//! "Started before" is the record's first clock (else its start), then the session id. A Codex
//! fork's copied lines carry the fork's own time, so it sorts after its origin; a Claude Code fork keeps its
//! origin's times, and the session id breaks ties.

use std::collections::{HashMap, HashSet};

use crate::intake::{self, Msg, Spool};

/// How a conversation sorts for "started before": its first clock (else its start), then its id.
pub type Order = (String, String);

/// The order of a record.
pub fn order_of(st: &store::RawSessionStat) -> Order {
    let t = if st.first_ts.is_empty() { st.created.clone() } else { st.first_ts.clone() };
    (t, st.session.clone())
}

/// What one lookup found for one conversation `S`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// Its origin, its branch point (`S`'s seq of the last shared message) and how many messages they share.
    pub origin: Option<(String, i64, usize)>,
    /// Conversations that started after `S` and share with it: each one's seq of the last shared message, and how
    /// many messages they share.
    pub later: Vec<(String, i64, usize)>,
}

/// The rule, on what the lookup read. `fps` is `S`'s fingerprints from its first message of the person, bookkeeping
/// lines left out, as `(seq, fingerprint)` in order; `held` every row of another conversation holding one of them;
/// `order` each conversation's place (a candidate with no place is left out).
pub fn decide(session: &str, own: &Order, fps: &[(i64, String)], held: &[store::TreeRow], order: &HashMap<String, Order>) -> Found {
    let index: HashMap<&str, usize> = fps.iter().enumerate().map(|(i, (_, f))| (f.as_str(), i)).collect();
    // per candidate: the furthest of S's fingerprints it holds, and its own seq there
    let mut reach: HashMap<&str, (usize, i64)> = HashMap::new();
    for r in held {
        if r.session == session || r.role == "meta" {
            continue;
        }
        let Some(i) = r.tree_fp.as_deref().and_then(|f| index.get(f)) else { continue };
        let e = reach.entry(r.session.as_str()).or_insert((*i, r.seq));
        if *i > e.0 {
            *e = (*i, r.seq);
        }
    }
    let mut found = Found::default();
    let mut best: Option<(&str, usize, &Order)> = None;
    let mut later = Vec::new();
    for (c, (i, seq)) in &reach {
        let Some(o) = order.get(*c) else { continue };
        let shared = i + 1;
        if o < own {
            let better = match best {
                None => true,
                Some((_, n, bo)) => shared > n || (shared == n && o < bo),
            };
            if better {
                best = Some((c, shared, o));
            }
        } else if o > own {
            later.push((c.to_string(), *seq, shared));
        }
    }
    if let Some((c, shared, _)) = best {
        found.origin = Some((c.to_string(), fps[shared - 1].0, shared));
    }
    later.sort();
    found.later = later;
    found
}

/// Whether a later conversation `T` (record `t`) should name `S` (place `s_order`) as its origin, given `T` shares
/// with `S` up to its own seq `seq`: when it names none, when `S` reaches further into `T` than its origin does, or as
/// far but `S` started first.
pub fn renames(t: &store::RawSessionStat, s: &str, s_order: &Order, seq: i64, order: &HashMap<String, Order>) -> bool {
    if t.origin.is_empty() || t.branch_point.is_none() {
        return true;
    }
    if t.origin == s {
        return t.branch_point != Some(seq);
    }
    let have = t.branch_point.unwrap_or(-1);
    if seq != have {
        return seq > have;
    }
    match order.get(&t.origin) {
        Some(o) => s_order < o,
        None => true,
    }
}

/// One conversation to look up at a save, and why.
#[derive(Clone, Debug, Default)]
pub struct Item {
    pub session: String,
    /// Its fingerprints from its first message of the person, bookkeeping lines left out: `(seq, fingerprint)`.
    pub fps: Vec<(i64, String)>,
    /// The agent's own fork marker, when the post carried one (B.5): a cross-check only.
    pub marker: String,
}

/// The fingerprints a spool's messages get, and whether the conversation's first message of the person came before
/// them (so the fingerprint was already running).
#[derive(Clone, Debug, Default)]
pub struct SpoolFps {
    pub fps: Vec<String>,
    pub started_before: bool,
}

/// The fingerprints of the messages each spool brings, carried on from each conversation's previous message (read in
/// one batched read of those rows). A previous row whose fingerprint was never worked out (written before the fill)
/// is folded from the conversation's own rows below the spool. `None` when `raw` has no fingerprint column yet (a
/// store before the fill): nothing is worked out, and the save records no tree.
pub async fn fps_for(store: &store::Store, spools: &[&Spool]) -> Result<Option<HashMap<String, SpoolFps>>, String> {
    if !store.raw_has_tree_fp().await.map_err(|e| e.to_string())? {
        return Ok(None);
    }
    let with: Vec<&&Spool> = spools.iter().filter(|sp| !sp.messages.is_empty()).collect();
    let at: Vec<(String, i64)> = with
        .iter()
        .filter(|sp| sp.from > 0 && sp.delete_from.map_or(true, |d| sp.from - 1 < d))
        .map(|sp| (sp.session.clone(), sp.from as i64 - 1))
        .collect();
    let prev = store.raw_tree_fp_at(&at).await.map_err(|e| e.to_string())?;
    let mut out = HashMap::new();
    for sp in with {
        let start: Option<String> = if sp.from == 0 {
            None
        } else {
            match prev.get(&(sp.session.clone(), sp.from as i64 - 1)) {
                Some(Some(fp)) => Some(fp.clone()),
                _ => {
                    // never worked out: the conversation's own rows below the spool, folded from its start
                    let rows = store.raw_chain_rows_from(&sp.session, 0, sp.from).await.map_err(|e| e.to_string())?;
                    let msgs: Vec<Msg> = rows
                        .iter()
                        .map(|r| Msg { seq: r.seq, role: r.role.clone(), kind: r.kind.clone(), text: r.text.clone(), ts: String::new() })
                        .collect();
                    intake::tree_fps(None, &msgs).pop()
                }
            }
        };
        let started_before = start.as_deref().is_some_and(|s| !s.is_empty());
        out.insert(sp.session.clone(), SpoolFps { fps: intake::tree_fps(start.as_deref(), &sp.messages), started_before });
    }
    Ok(Some(out))
}

/// Which conversations of a save are looked up, with their fingerprints: one whose first message of the person
/// arrives in this save (all its fingerprints are then in the spool), and one already recorded as a branch whose
/// shared run this save touches (a cut, or new messages right after its branch point), read back from `raw`.
pub async fn items_for(
    store: &store::Store,
    saved: &[(&Spool, Option<&store::RawSessionStat>)],
    fps: &HashMap<String, SpoolFps>,
) -> Result<Vec<Item>, String> {
    let mut out = Vec::new();
    for (sp, prev) in saved {
        let Some(mine) = fps.get(&sp.session) else { continue };
        let first_here = !mine.started_before && mine.fps.iter().any(|f| !f.is_empty());
        let touches = prev.is_some_and(|p| {
            !p.origin.is_empty() && (sp.delete_from.is_some() || (sp.from as i64) <= p.branch_point.unwrap_or(-1) + 1)
        });
        let fps: Vec<(i64, String)> = if touches {
            store
                .raw_tree_rows(&sp.session)
                .await
                .map_err(|e| e.to_string())?
                .into_iter()
                .filter(|r| r.role != "meta" && r.tree_fp.as_deref().is_some_and(|f| !f.is_empty()))
                .map(|r| (r.seq, r.tree_fp.unwrap_or_default()))
                .collect()
        } else if first_here {
            sp.messages
                .iter()
                .zip(&mine.fps)
                .filter(|(m, f)| m.role != "meta" && !f.is_empty())
                .map(|(m, f)| (m.seq, f.clone()))
                .collect()
        } else {
            continue;
        };
        out.push(Item { session: sp.session.clone(), fps, marker: sp.forked_from.clone() });
    }
    Ok(out)
}

/// The lookups of a save and what they record. `stats` are the records this save writes (each item's own is among
/// them); their origin and branch point are set here. Returns the records of *other* conversations that now name
/// one of these as their origin (a fork posted before its origin), to go into the same one write, and the lines
/// for the save's log.
pub async fn record(
    store: &store::Store,
    items: &[Item],
    stats: &mut [store::RawSessionStat],
) -> Result<(Vec<store::RawSessionStat>, Vec<String>), String> {
    let mut lines = Vec::new();
    let items: Vec<&Item> = items.iter().collect();
    if items.is_empty() {
        return Ok((Vec::new(), lines));
    }
    // 1. one lookup of every item's first fingerprint: the conversations holding it
    let firsts: Vec<String> = {
        let mut seen = HashSet::new();
        items.iter().filter_map(|it| it.fps.first()).map(|(_, f)| f.clone()).filter(|f| seen.insert(f.clone())).collect()
    };
    let first_rows = store.raw_holding(&firsts, None).await.map_err(|e| e.to_string())?;
    let mut lookups = 1usize;
    // 2. for an item with candidates, how far each goes: its next fingerprints, in growing windows, only in them
    let mut held: HashMap<String, Vec<store::TreeRow>> = HashMap::new();
    for it in &items {
        let Some((_, f0)) = it.fps.first() else { continue };
        let mine: Vec<store::TreeRow> =
            first_rows.iter().filter(|r| r.tree_fp.as_deref() == Some(f0.as_str()) && r.session != it.session).cloned().collect();
        if mine.is_empty() {
            continue;
        }
        let cands: Vec<String> = mine.iter().map(|r| r.session.clone()).collect::<HashSet<_>>().into_iter().collect();
        let mut rows = mine;
        let (mut i, mut w) = (1usize, 64usize);
        while i < it.fps.len() {
            let end = (i + w).min(it.fps.len());
            let window: Vec<String> = it.fps[i..end].iter().map(|(_, f)| f.clone()).collect();
            let got = store.raw_holding(&window, Some(&cands)).await.map_err(|e| e.to_string())?;
            lookups += 1;
            let reached_end = got.iter().any(|r| r.tree_fp.as_deref() == Some(it.fps[end - 1].1.as_str()));
            rows.extend(got);
            if !reached_end {
                break;
            }
            i = end;
            w = (w * 8).min(4000);
        }
        held.insert(it.session.clone(), rows);
    }
    // 3. every conversation's place: this save's records, then the store's for the rest
    let mut order: HashMap<String, Order> = stats.iter().map(|st| (st.session.clone(), order_of(st))).collect();
    let others: Vec<String> = held
        .values()
        .flatten()
        .map(|r| r.session.clone())
        .filter(|s| !order.contains_key(s))
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let mut records = store.session_stats_for(&others).await.map_err(|e| e.to_string())?;
    for (s, st) in &records {
        order.insert(s.clone(), order_of(st));
    }
    // 4. the rule, earliest first, so one save's own pairs settle the same way whichever arrives first
    let mut todo: Vec<&Item> = items.clone();
    todo.sort_by(|a, b| order.get(&a.session).cmp(&order.get(&b.session)));
    let mut extra: HashMap<String, store::RawSessionStat> = HashMap::new();
    let (mut branches, mut renamed, mut markers_agree, mut markers_differ) = (0usize, 0usize, 0usize, Vec::new());
    for it in todo {
        let Some(own) = order.get(&it.session).cloned() else { continue };
        let found = match held.get(&it.session) {
            Some(rows) => decide(&it.session, &own, &it.fps, rows, &order),
            None => Found::default(),
        };
        if let Some(st) = stats.iter_mut().find(|st| st.session == it.session) {
            match &found.origin {
                Some((o, bp, _)) => {
                    st.origin = o.clone();
                    st.branch_point = Some(*bp);
                    branches += 1;
                }
                None => {
                    st.origin = String::new();
                    st.branch_point = None;
                }
            }
        }
        if !it.marker.is_empty() {
            let got = found.origin.as_ref().map(|(o, _, _)| o.as_str()).unwrap_or("");
            if got == it.marker {
                markers_agree += 1;
            } else {
                markers_differ.push(format!("{} is marked as forked from {}; the fingerprint finds {}", it.session, it.marker,
                    if got.is_empty() { "none" } else { got }));
            }
        }
        for (t, seq, _) in &found.later {
            let current: Option<store::RawSessionStat> = stats
                .iter()
                .find(|st| &st.session == t)
                .cloned()
                .or_else(|| extra.get(t).cloned())
                .or_else(|| records.get(t).cloned());
            let Some(mut rec) = current else { continue };
            if !renames(&rec, &it.session, &own, *seq, &order) {
                continue;
            }
            rec.origin = it.session.clone();
            rec.branch_point = Some(*seq);
            renamed += 1;
            if let Some(st) = stats.iter_mut().find(|st| &st.session == t) {
                *st = rec;
            } else {
                records.insert(t.clone(), rec.clone());
                extra.insert(t.clone(), rec);
            }
        }
    }
    lines.push(format!(
        "tree :: {} looked up ({} lookups); {branches} recorded as branches; {renamed} later conversations now name one of them",
        items.len(),
        lookups
    ));
    if markers_agree > 0 || !markers_differ.is_empty() {
        lines.push(format!("tree :: fork markers: {markers_agree} agree with the fingerprint, {} differ", markers_differ.len()));
        for d in &markers_differ {
            lines.push(format!("tree :: fork marker differs: {d}"));
        }
    }
    Ok((extra.into_values().collect(), lines))
}

// ---- the one-off fill (B.2) -------------------------------------------------------------------------------------

/// What the fill did.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct FillReport {
    pub conversations: usize,
    pub rows: usize,
    pub rows_with_a_fingerprint: usize,
    pub raw_version: u64,
    pub index: String,
    pub branches: usize,
    pub records_written: usize,
    pub seconds: f64,
}

/// One conversation as the fill keeps it for the origins: its fingerprints from its first message of the person
/// (bookkeeping left out) as `(seq, first 16 bytes)`.
type Line = Vec<(i64, u128)>;

fn bytes32(hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap_or(0);
    }
    out
}

fn lcp(a: &Line, b: &Line) -> usize {
    // chained fingerprints: once two differ they stay different, so the shared run is found by halving
    let (mut lo, mut hi) = (0usize, a.len().min(b.len()));
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if a[mid - 1].1 == b[mid - 1].1 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// The one-off fill: every row's fingerprint, from its own conversation, added to `raw` in one change (and the
/// column's index made); then every conversation's origin and branch point by the save's rule, in one write to the
/// records. The caller makes sure no save runs meanwhile. Refused when `raw` already has the column.
pub async fn fill(store: &store::Store) -> Result<FillReport, String> {
    let t0 = std::time::Instant::now();
    if store.raw_has_tree_fp().await.map_err(|e| e.to_string())? {
        return Err("raw already has its fingerprints; the fill runs once".into());
    }
    let sessions = store.raw_sessions().await.map_err(|e| e.to_string())?;
    println!("tree fill :: {} conversations in raw", sessions.len());
    let mut values: HashMap<u64, Option<[u8; 32]>> = HashMap::new();
    let mut lines: HashMap<String, Line> = HashMap::new();
    let mut report = FillReport { conversations: sessions.len(), ..Default::default() };
    // a few hundred conversations or ~150,000 rows a read, whichever comes first
    let mut chunk: Vec<String> = Vec::new();
    let mut rows_in = 0usize;
    let mut done = 0usize;
    let mut i = 0usize;
    while i <= sessions.len() {
        let flush = i == sessions.len() || (!chunk.is_empty() && (chunk.len() >= 300 || rows_in + sessions[i].1 > 150_000));
        if flush && !chunk.is_empty() {
            let rows = store.raw_fill_rows(&chunk).await.map_err(|e| e.to_string())?;
            let mut at = 0usize;
            while at < rows.len() {
                let s = rows[at].session.clone();
                let end = rows[at..].iter().position(|r| r.session != s).map(|p| at + p).unwrap_or(rows.len());
                let part = &rows[at..end];
                report.rows += part.len();
                if s.contains("__superseded__") {
                    // a piece a cut kept aside: no fingerprint, never found
                    for r in part {
                        values.insert(store::id_key(&r.id), None);
                    }
                } else {
                    let msgs: Vec<Msg> = part
                        .iter()
                        .map(|r| Msg { seq: r.seq, role: r.role.clone(), kind: r.kind.clone(), text: r.text.clone(), ts: String::new() })
                        .collect();
                    let fps = intake::tree_fps(None, &msgs);
                    let mut line = Line::new();
                    for (r, f) in part.iter().zip(&fps) {
                        if f.is_empty() {
                            values.insert(store::id_key(&r.id), None);
                            continue;
                        }
                        let b = bytes32(f);
                        values.insert(store::id_key(&r.id), Some(b));
                        report.rows_with_a_fingerprint += 1;
                        if r.role != "meta" {
                            line.push((r.seq, u128::from_be_bytes(b[..16].try_into().unwrap())));
                        }
                    }
                    if !line.is_empty() {
                        lines.insert(s, line);
                    }
                }
                at = end;
            }
            done += chunk.len();
            println!("tree fill :: {done} of {} conversations worked out ({} rows)", sessions.len(), report.rows);
            chunk.clear();
            rows_in = 0;
        }
        if i < sessions.len() {
            chunk.push(sessions[i].0.clone());
            rows_in += sessions[i].1;
        }
        i += 1;
    }
    report.raw_version = store.add_tree_fp_column(values).await.map_err(|e| e.to_string())?;
    println!("store write :: raw gained tree_fp for {} rows -> version {} (one change)", report.rows, report.raw_version);
    report.index = store.index_tree_fp().await.map_err(|e| e.to_string())?;
    println!("store :: {}", report.index);

    // the origins: grouped by the first fingerprint, the save's rule within each group
    let records = store.all_session_stats().await.map_err(|e| e.to_string())?;
    let order: HashMap<String, Order> = records.iter().map(|st| (st.session.clone(), order_of(st))).collect();
    let mut groups: HashMap<u128, Vec<&str>> = HashMap::new();
    for (s, line) in &lines {
        if order.contains_key(s) {
            groups.entry(line[0].1).or_default().push(s.as_str());
        }
    }
    let mut want: HashMap<&str, (String, Option<i64>)> = HashMap::new();
    for g in groups.values_mut().filter(|g| g.len() > 1) {
        g.sort_by(|a, b| order[*a].cmp(&order[*b]));
        for (j, s) in g.iter().enumerate().skip(1) {
            let mine = &lines[*s];
            let mut best: Option<(&str, usize)> = None;
            for o in &g[..j] {
                let n = lcp(mine, &lines[*o]);
                if n > 0 && best.map_or(true, |(_, b)| n > b) {
                    best = Some((o, n));
                }
            }
            if let Some((o, n)) = best {
                want.insert(s, (o.to_string(), Some(mine[n - 1].0)));
            }
        }
    }
    report.branches = want.len();
    let changed: Vec<store::RawSessionStat> = records
        .into_iter()
        .filter_map(|mut st| {
            let (o, bp) = want.get(st.session.as_str()).cloned().unwrap_or((String::new(), None));
            if st.origin == o && st.branch_point == bp {
                return None;
            }
            st.origin = o;
            st.branch_point = bp;
            Some(st)
        })
        .collect();
    if !changed.is_empty() {
        let (n, version) = store.upsert_session_stats(&changed).await.map_err(|e| e.to_string())?;
        println!("store write :: session_stats {n} rows (origin, branch point) -> version {version} (one write)");
    }
    report.records_written = changed.len();
    report.seconds = t0.elapsed().as_secs_f64();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(seq: i64, role: &str, kind: &str, text: &str) -> Msg {
        Msg { seq, role: role.into(), kind: kind.into(), text: text.into(), ts: String::new() }
    }

    fn line(msgs: &[Msg]) -> Vec<(i64, String)> {
        msgs.iter()
            .zip(intake::tree_fps(None, msgs))
            .filter(|(m, f)| m.role != "meta" && !f.is_empty())
            .map(|(m, f)| (m.seq, f))
            .collect()
    }

    fn held(session: &str, msgs: &[Msg]) -> Vec<store::TreeRow> {
        msgs.iter()
            .zip(intake::tree_fps(None, msgs))
            .map(|(m, f)| store::TreeRow { session: session.into(), seq: m.seq, role: m.role.clone(), tree_fp: Some(f) })
            .collect()
    }

    fn ord(t: &str, s: &str) -> Order {
        (t.into(), s.into())
    }

    /// The fingerprint starts at the first message of the person: lines before it (the agent's own opening, a
    /// bookkeeping line carrying an id) give nothing, so a fork with one line of its own in front still matches.
    #[test]
    fn the_fingerprint_starts_at_the_first_message_and_leaves_bookkeeping_out() {
        let a = [m(0, "system", "injected_context", "opening A"), m(1, "meta", "x", "id=a"), m(2, "user", "message", "hi"),
                 m(3, "assistant", "response", "hello"), m(4, "meta", "cost", "$1"), m(5, "user", "message", "more")];
        let b = [m(0, "system", "injected_context", "fork's own opening"), m(1, "system", "injected_context", "opening A"),
                 m(2, "meta", "x", "id=b"), m(3, "user", "message", "hi"), m(4, "assistant", "response", "hello"),
                 m(5, "user", "message", "other")];
        let (fa, fb) = (intake::tree_fps(None, &a), intake::tree_fps(None, &b));
        assert_eq!(&fa[..2], ["", ""]);
        assert_eq!(fa[2], intake::step(&intake::h0(), "user", "message", "hi"));
        assert_eq!(fa[4], fa[3], "a bookkeeping line carries the one before it");
        assert_eq!(fa[2], fb[3]);
        assert_eq!(fa[3], fb[4]);
        assert_ne!(fa[5], fb[5]);
        // an empty message of the person does not start it
        assert_eq!(intake::tree_fps(None, &[m(0, "user", "message", "")]), [""]);
        // carried on from the previous message, the same as worked out whole
        assert_eq!(intake::tree_fps(Some(&fa[3]), &a[4..]), fa[4..]);
        assert_eq!(intake::tree_fps(Some(""), &a), fa);
    }

    /// The origin is the earlier conversation it shares the most with; the branch point is its own seq of the last
    /// shared message; a later one sharing is reported for the fork-posted-first rule; a non-fork finds none.
    #[test]
    fn the_origin_is_the_earlier_one_sharing_most_and_the_branch_point_its_last_shared_message() {
        let base = [m(0, "user", "message", "q1"), m(1, "assistant", "response", "a1"), m(2, "user", "message", "q2"),
                    m(3, "assistant", "response", "a2"), m(4, "user", "message", "q3")];
        let o1 = &base[..2]; // shares 2
        let o2: Vec<Msg> = base[..4].to_vec(); // shares 4
        let mut s = base[..4].to_vec();
        s.insert(0, m(0, "system", "injected_context", "own opening"));
        for (i, x) in s.iter_mut().enumerate() {
            x.seq = i as i64;
        }
        s.push(m(5, "user", "message", "different"));
        let fps = line(&s);
        let mut rows = held("o1", o1);
        rows.extend(held("o2", &o2));
        rows.extend(held("late", &base));
        let order: HashMap<String, Order> = [("o1", ord("1", "o1")), ("o2", ord("2", "o2")), ("s", ord("3", "s")), ("late", ord("4", "late"))]
            .into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let f = decide("s", &order["s"], &fps, &rows, &order);
        assert_eq!(f.origin, Some(("o2".to_string(), 4, 4)), "o2 shares four messages; s's own seq of the last is 4");
        assert_eq!(f.later, vec![("late".to_string(), 3, 4)]);
        // a tie goes to the earliest
        let rows2: Vec<store::TreeRow> = held("o1", &o2).into_iter().chain(held("o2", &o2)).collect();
        assert_eq!(decide("s", &order["s"], &fps, &rows2, &order).origin.unwrap().0, "o1");
        // nothing held: no origin
        assert_eq!(decide("s", &order["s"], &fps, &[], &order), Found::default());
    }

    #[test]
    fn a_later_conversation_names_an_earlier_arrival_that_reaches_as_far_or_further() {
        let order: HashMap<String, Order> = [("a", ord("1", "a")), ("b", ord("2", "b"))].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let none = store::RawSessionStat { session: "t".into(), ..Default::default() };
        assert!(renames(&none, "a", &order["a"], 3, &order));
        let has = store::RawSessionStat { session: "t".into(), origin: "b".into(), branch_point: Some(5), ..Default::default() };
        assert!(!renames(&has, "a", &order["a"], 4, &order), "b reaches further");
        assert!(renames(&has, "a", &order["a"], 6, &order));
        assert!(renames(&has, "a", &order["a"], 5, &order), "as far, and a started first");
        let by_a = store::RawSessionStat { origin: "a".into(), branch_point: Some(5), ..has.clone() };
        assert!(!renames(&by_a, "b", &order["b"], 5, &order), "as far, but b started later");
    }

    #[test]
    fn the_fill_finds_the_shared_run_by_halving() {
        let a: Line = vec![(0, 1), (1, 2), (2, 3), (3, 4)];
        let b: Line = vec![(5, 1), (6, 2), (7, 9)];
        assert_eq!(lcp(&a, &b), 2);
        assert_eq!(lcp(&a, &a), 4);
        assert_eq!(lcp(&a, &vec![(0, 7)]), 0);
    }
}
