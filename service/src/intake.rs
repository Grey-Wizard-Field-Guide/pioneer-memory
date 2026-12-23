//! Intake: delta validation rules, the spool, and the request log.
//!
//! The rules themselves are pure functions of values — [`h0`], [`step`], [`fold`], [`decide`] —
//! so layer 1 of the tests can prove every branch with no store, no network and no service
//! running. Nothing outside this module computes the running hash or touches a spool file.

use std::collections::HashMap;
use std::io::Write;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::Config;

/// The six roles a message may carry (including structured non-human roles).
pub const ROLES: [&str; 6] = ["user", "assistant", "tool", "system", "meta", "mail"];

/// One message of a delta.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Msg {
    /// Its position in the session.
    pub seq: i64,
    /// `user`, `assistant`, `tool`, `system`, `meta` or `mail`.
    pub role: String,
    /// The normalizer's kind; free text.
    pub kind: String,
    /// The message.
    pub text: String,
    /// Its own timestamp, or `""`.
    #[serde(default)]
    pub ts: String,
}

/// What a writer believes the service holds.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cursor {
    /// How many messages.
    pub count: usize,
    /// The running hash over them, in order.
    pub hash: String,
}

/// The body of `POST /intake/session`.
#[derive(Clone, Debug, Deserialize)]
pub struct Delta {
    /// Who is posting.
    pub writer: String,
    /// The session id.
    pub session: String,
    /// The writer's source name.
    #[serde(default)]
    pub source: String,
    /// The session's title, or `""`.
    #[serde(default)]
    pub title: String,
    /// The project path, or `""`.
    #[serde(default)]
    pub project: String,
    /// The session's start, or `""`.
    #[serde(default)]
    pub created: String,
    /// A sub-agent thread.
    #[serde(default)]
    pub is_subagent: bool,
    /// What the piece is: `conversation`, `sub-agent`, `side-file`, …; `""` from an older writer.
    #[serde(default)]
    pub kind: String,
    /// The store session id of the session it belongs to, or `""`.
    #[serde(default)]
    pub parent: String,
    /// The conversation the agent itself says this one was forked from (e.g. a fork marker, as a store
    /// session id), or `""`. A cross-check on the fingerprint only; nothing is decided by it.
    #[serde(default)]
    pub forked_from: String,
    /// What the writer believes the service holds.
    pub cursor: Cursor,
    /// The `seq` the posted messages start at.
    pub from: usize,
    /// The messages, `from, from+1, …` with no gap.
    #[serde(default)]
    pub messages: Vec<Msg>,
    /// The running hash through the last posted message.
    pub after: String,
}

/// `h_0`: sha256 of the empty string.
pub fn h0() -> String {
    hex::encode(Sha256::digest(b""))
}

/// `h_{i+1} = sha256(h_i + "\x1f" + role + "\x1f" + kind + "\x1f" + text)`, the `h` as 64 lowercase
/// hex characters and the whole concatenation as UTF-8 bytes.
pub fn step(h: &str, role: &str, kind: &str, text: &str) -> String {
    let mut d = Sha256::new();
    d.update(h.as_bytes());
    d.update(b"\x1f");
    d.update(role.as_bytes());
    d.update(b"\x1f");
    d.update(kind.as_bytes());
    d.update(b"\x1f");
    d.update(text.as_bytes());
    hex::encode(d.finalize())
}

/// Fold a run of messages onto a hash, returning `h` after each one, in order.
pub fn fold(start: &str, messages: &[Msg]) -> Vec<String> {
    let mut h = start.to_string();
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        h = step(&h, &m.role, &m.kind, &m.text);
        out.push(h.clone());
    }
    out
}

/// The whole chain `h_0 … h_n` over a session's messages in order.
pub fn chain_of(messages: &[Msg]) -> Vec<String> {
    let mut chain = vec![h0()];
    chain.extend(fold(&h0(), messages));
    chain
}

/// The row id of one message: `raw:<session>/<seq:06>`.
pub fn row_id(session: &str, seq: usize) -> String {
    format!("raw:{session}/{seq:06}")
}

/// What the service will do with a posted delta.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Accept it: delete this tail if any, write these messages, and the cursor becomes this.
    Accept(Plan),
    /// 409: the writer's cursor is not the service's.
    Conflict(Cursor),
    /// 400: the post is malformed or inconsistent, for these reasons.
    Invalid(Vec<String>),
}

/// The accepted shape of a delta: what to delete, what to write, and the cursor after.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Delete `seq >= this` for the session before writing, when the post truncates.
    pub delete_from: Option<usize>,
    /// The `seq` the written messages start at.
    pub from: usize,
    /// How many messages the post carried.
    pub received: usize,
    /// The cursor once the post is written.
    pub cursor: Cursor,
    /// `h_{from+1} … h_{from+received}`: the chain this post extends the session's by.
    pub chain_tail: Vec<String>,
}

/// Decide a post against what the service holds, as the chain `h_0 … h_count`.
///
/// The order is: the shape of the post (400), then the writer's cursor (409), then the hash the
/// writer says it arrived at (400). Nothing is written until all three pass.
pub fn decide(held: &[String], delta: &Delta) -> Decision {
    let mut reasons: Vec<String> = Vec::new();

    if delta.session.contains('\'') || delta.session.contains('"') {
        reasons.push("the session id carries a quote".into());
    }
    if delta.session.trim().is_empty() {
        reasons.push("the session id is empty".into());
    }
    for (i, m) in delta.messages.iter().enumerate() {
        let want = (delta.from + i) as i64;
        if m.seq != want {
            reasons.push(format!("a gap in seq: message {i} is seq {} and should be {want}", m.seq));
            break;
        }
    }
    for m in &delta.messages {
        if !ROLES.contains(&m.role.as_str()) {
            reasons.push(format!("a bad role: {:?}", m.role));
            break;
        }
    }
    if delta.from > delta.cursor.count {
        reasons.push(format!(
            "from {} is past the writer's own cursor count {}",
            delta.from, delta.cursor.count
        ));
    }
    if !reasons.is_empty() {
        return Decision::Invalid(reasons);
    }

    let held_count = held.len().saturating_sub(1);
    let held_hash = held.last().cloned().unwrap_or_else(h0);
    if delta.cursor.count != held_count || delta.cursor.hash != held_hash {
        return Decision::Conflict(Cursor { count: held_count, hash: held_hash });
    }

    // `from <= cursor.count == held_count`, so `h_from` is a hash the service holds.
    let h_from = held[delta.from].clone();
    let tail = fold(&h_from, &delta.messages);
    let after = tail.last().cloned().unwrap_or_else(|| h_from.clone());
    if after != delta.after {
        return Decision::Invalid(vec![format!(
            "after disagrees: the service recomputes {after} from h_{} over {} message(s)",
            delta.from,
            delta.messages.len()
        )]);
    }

    Decision::Accept(Plan {
        delete_from: if delta.from < held_count { Some(delta.from) } else { None },
        from: delta.from,
        received: delta.messages.len(),
        cursor: Cursor { count: delta.from + delta.messages.len(), hash: after },
        chain_tail: tail,
    })
}

/// What every row of a session carries besides the message itself.
#[derive(Clone, Debug, Default)]
pub struct RawMeta {
    /// The session id.
    pub session: String,
    /// The writer's source name.
    pub source: String,
    /// The session's title.
    pub title: String,
    /// The project path.
    pub project: String,
    /// The session's start.
    pub created: String,
    /// A sub-agent thread.
    pub is_subagent: bool,
}

/// Whether a message starts the fork fingerprint — the conversation's first human `user`/`message` or
/// peer-agent `mail`/`mail` with text. Automated `system` rows (`task_notification`, `system_notice`) never start it.
pub fn starts_tree(role: &str, kind: &str, text: &str) -> bool {
    ((role == "user" && kind == "message") || (role == "mail" && kind == "mail")) && !text.is_empty()
}

/// Each message's fork fingerprint, carried on from the message before (`prev`: `None` while the conversation
/// has had no message of the person, else the fingerprint of the message before). Nothing before the first message
/// of the person goes in (`""` there); from it on, each line steps the running fingerprint as the post check does
/// ([`step`], starting from [`h0`]), except a bookkeeping line (`meta`), which carries the one before it.
pub fn tree_fps(prev: Option<&str>, messages: &[Msg]) -> Vec<String> {
    let mut h: Option<String> = prev.filter(|p| !p.is_empty()).map(str::to_string);
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        h = match h {
            None if starts_tree(&m.role, &m.kind, &m.text) => Some(step(&h0(), &m.role, &m.kind, &m.text)),
            None => None,
            Some(p) if m.role == "meta" => Some(p),
            Some(p) => Some(step(&p, &m.role, &m.kind, &m.text)),
        };
        out.push(h.clone().unwrap_or_default());
    }
    out
}

/// The `raw` rows a run of messages becomes: positional ids, the session's own metadata on each.
pub fn raw_rows(meta: &RawMeta, messages: &[Msg]) -> Vec<store::RawRow> {
    raw_rows_with(meta, messages, None)
}

/// [`raw_rows`], with each row's fork fingerprint when the save worked them out (`fps[i]` for `messages[i]`).
pub fn raw_rows_with(meta: &RawMeta, messages: &[Msg], fps: Option<&[String]>) -> Vec<store::RawRow> {
    messages
        .iter()
        .map(|m| store::RawRow {
            id: row_id(&meta.session, m.seq as usize),
            session: meta.session.clone(),
            seq: m.seq,
            role: m.role.clone(),
            text: m.text.clone(),
            source: meta.source.clone(),
            title: meta.title.clone(),
            kind: m.kind.clone(),
            ts: m.ts.clone(),
            project: meta.project.clone(),
            created: meta.created.clone(),
            is_subagent: meta.is_subagent,
            tree_fp: None,
        })
        .zip((0..).map(|i: usize| fps.and_then(|f| f.get(i)).cloned()))
        .map(|(row, fp)| store::RawRow { tree_fp: fp, ..row })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// The spool, the chain cache and the request log: the files the service owns.
// ---------------------------------------------------------------------------------------------

/// A session's accepted-but-unwritten messages, and what writing them means for the store.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Spool {
    /// The session.
    pub session: String,
    /// The writer's `source`, carried onto every row.
    pub source: String,
    /// The session's title.
    pub title: String,
    /// The project path.
    pub project: String,
    /// The session's start.
    pub created: String,
    /// A sub-agent thread.
    pub is_subagent: bool,
    /// The last writer to post into it.
    pub writer: String,
    /// What the piece is, as the last post said; `""` when no post said.
    #[serde(default)]
    pub kind: String,
    /// Its parent session, as the last post said.
    #[serde(default)]
    pub parent: String,
    /// The conversation the agent says it was forked from, as the last post that said one said.
    #[serde(default)]
    pub forked_from: String,
    /// Delete `seq >= this` in the store before writing, if the accepted posts cut the session.
    pub delete_from: Option<usize>,
    /// The `seq` of `messages[0]`.
    pub from: usize,
    /// The messages, contiguous from `from`.
    pub messages: Vec<Msg>,
    /// The running hash through the last message of this spool: the `after` of the last delta
    /// absorbed into it. An intake job verifies against **this**, never against the live cursor,
    /// which may already be ahead of what the job wrote.
    #[serde(default)]
    pub after: String,
    /// The newest name given to the conversation: a post that brings a title and no messages. `""` when
    /// none waits. A later post of messages does not clear it; the hourly save writes it to the record.
    #[serde(default)]
    pub given_title: String,
    /// Who gave it: the writer of that post.
    #[serde(default)]
    pub given_by: String,
    /// When that post arrived.
    #[serde(default)]
    pub given_at: String,
}

/// Whether an accepted post brings only a name: a title, no messages, and no cut. Such a post is a name a
/// person gave the conversation, kept apart from the title a writer sends with its messages.
pub fn names_only(delta: &Delta, plan: &Plan) -> bool {
    delta.messages.is_empty() && plan.delete_from.is_none() && !delta.title.trim().is_empty()
}

impl Spool {
    /// Whether this spool carries nothing but a name: no messages and no cut, so it says nothing about the
    /// conversation's length; the save writes only the name onto the record, and queues no narration.
    pub fn only_a_name(&self) -> bool {
        self.messages.is_empty() && self.delete_from.is_none() && !self.given_title.is_empty()
    }

    /// The cursor count this spool implies, given what the store holds.
    pub fn count(&self, store_count: usize) -> usize {
        if self.messages.is_empty() {
            match self.delete_from {
                Some(cut) => cut.min(store_count),
                None => store_count,
            }
        } else {
            self.from + self.messages.len()
        }
    }

    /// How many messages the session holds once this spool is written: the tail of what the job
    /// writes, which is what it verifies against. `None` when the spool says nothing about the
    /// session's length (no messages and no cut).
    pub fn end(&self) -> Option<usize> {
        if !self.messages.is_empty() {
            Some(self.from + self.messages.len())
        } else {
            self.delete_from
        }
    }
}

/// The earliest and latest non-empty clock over some messages, `("", "")` when none has one.
fn clock_span<'a>(messages: impl Iterator<Item = &'a Msg>) -> (String, String) {
    let (mut first, mut last) = (String::new(), String::new());
    for m in messages {
        if m.ts.is_empty() {
            continue;
        }
        if first.is_empty() || m.ts < first {
            first = m.ts.clone();
        }
        if m.ts > last {
            last = m.ts.clone();
        }
    }
    (first, last)
}

/// A session's `session_stats` row once an intake job has written its spool:
/// the row it had, moved by the rows the job just wrote.
///
/// - **A post** adds what it wrote to the count, and moves `last_ts` (and `first_ts`, for a session
///   whose first clock it carries) by the clocks of the rows it wrote.
/// - **A truncating post** (the spool carries a cut: its `from` was below the count) sets the count
///   to `from` plus what was written — the spool's own tail. A cut can move the last clock
///   backwards, which the written rows alone cannot say, so its first and last times come from
///   `held`: the session's rows below that tail, which the job has just read for its verify.
///
/// The writer's `source`, `title` and `created` replace the row's when the spool carries them;
/// `is_subagent` is kept once set. `None` when the spool says nothing about the session's length.
pub fn next_session_stat(
    prev: Option<&store::RawSessionStat>,
    spool: &Spool,
    held: &[Msg],
) -> Option<store::RawSessionStat> {
    if spool.only_a_name() {
        // A name alone moves nothing but the name. A conversation the store does not hold yet has no record
        // to name; its name waits for its first messages.
        let mut st = prev.cloned()?;
        st.given_title = spool.given_title.clone();
        st.given_by = spool.given_by.clone();
        st.given_at = spool.given_at.clone();
        return Some(st);
    }
    let end = spool.end()?;
    let written = spool.messages.len();
    let mut st = prev.cloned().unwrap_or_default();
    st.session = spool.session.clone();
    if spool.delete_from.is_some() {
        st.messages = end;
        let (first, last) = clock_span(held.iter().filter(|m| (m.seq as usize) < end));
        st.first_ts = first;
        st.last_ts = last;
    } else {
        st.messages = match prev {
            Some(p) => p.messages + written,
            None => spool.from + written,
        };
        let (first, last) = clock_span(spool.messages.iter());
        if !first.is_empty() && (st.first_ts.is_empty() || first < st.first_ts) {
            st.first_ts = first;
        }
        if last > st.last_ts {
            st.last_ts = last;
        }
    }
    for (row, posted) in [
        (&mut st.source, &spool.source),
        (&mut st.title, &spool.title),
        (&mut st.created, &spool.created),
        (&mut st.kind, &spool.kind),
        (&mut st.parent, &spool.parent),
    ] {
        if !posted.is_empty() {
            *row = posted.clone();
        }
    }
    st.is_subagent = st.is_subagent || spool.is_subagent;
    // A name that waited with the messages is written with them; the record's own name is kept otherwise.
    if !spool.given_title.is_empty() {
        st.given_title = spool.given_title.clone();
        st.given_by = spool.given_by.clone();
        st.given_at = spool.given_at.clone();
    }
    // The turns and replies: the record's own plus the new messages', when the record knew its own
    // (or the session is new). On a cut (`delete_from.is_some()`), when `held` carries the full verified session
    // below `end` (which `write_spool` always provides via `VerifyFrom::Full`), recompute directly so a
    // truncate-reset (e.g. `reconcile_from_zero` across a role-label flip) refreshes counts immediately;
    // otherwise leave unknown (`None`) so readers count `raw`.
    let count_turns = |msgs: &[&Msg]| -> (i64, i64) {
        msgs.iter().fold((0i64, 0i64), |(t, r), m| match m.role.as_str() {
            "user" | "mail" => (t + 1, r),
            "assistant" => (t + 1, r + 1),
            _ => (t, r),
        })
    };
    let spool_refs: Vec<&Msg> = spool.messages.iter().collect();
    let (t, r) = count_turns(&spool_refs);
    let known = match prev {
        Some(p) => p.turns.zip(p.replies),
        None if spool.from == 0 => Some((0, 0)),
        None => None,
    };
    let cut_held: Option<Vec<&Msg>> = if spool.delete_from.is_some() {
        let kept: Vec<&Msg> = held.iter().filter(|m| (m.seq as usize) < end).collect();
        (kept.len() == end).then_some(kept)
    } else {
        None
    };
    (st.turns, st.replies) = match (spool.delete_from, &cut_held, known) {
        (Some(_), Some(kept), _) => {
            let (ct, cr) = count_turns(kept);
            (Some(ct), Some(cr))
        }
        (None, _, Some((pt, pr))) => (Some(pt + t), Some(pr + r)),
        _ => (None, None),
    };
    // The rows narration narrates and the last of them, kept the same way: the record's own plus the
    // new messages', when the record knew its own; on a cut with full verified `held`, recomputed directly;
    // otherwise unknown so the loose-ends check has it counted once.
    let (n, last) = store::narratable_of(spool.messages.iter().map(|m| (m.seq, m.role.as_str(), m.kind.as_str(), m.text.as_str())));
    let known_narr = match prev {
        Some(p) => p.narratable.zip(p.narratable_last),
        None if spool.from == 0 => Some((0, -1)),
        None => None,
    };
    (st.narratable, st.narratable_last) = match (spool.delete_from, &cut_held, known_narr) {
        (Some(_), Some(kept), _) => {
            let (cn, cl) =
                store::narratable_of(kept.iter().map(|m| (m.seq, m.role.as_str(), m.kind.as_str(), m.text.as_str())));
            (Some(cn), Some(cl))
        }
        (None, _, Some((pn, pl))) => (Some(pn + n), Some(pl.max(last))),
        _ => (None, None),
    };
    Some(st)
}

/// Where an intake job's verify starts, reading only what changed when a verified point exists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyFrom {
    /// Read the rows from this kept point's count to the job's tail, and fold them from its hash.
    Point(Cursor),
    /// Read the whole session below the tail, for this reason.
    Full(String),
}

/// Decide where a job's verify starts. The kept point is used unless there is none, the job cuts the
/// session (a cut's session row takes its clocks from every row below the cut, so those rows are read),
/// or the point is past the job's own tail. Whether the point then agrees with the store is found by
/// reading from it: see `service::write_spool`.
pub fn verify_from(point: Option<&Cursor>, spool: &Spool) -> VerifyFrom {
    let Some(p) = point else { return VerifyFrom::Full("no kept point".into()) };
    if let Some(cut) = spool.delete_from {
        return VerifyFrom::Full(format!("the post cuts the session at {cut}"));
    }
    let end = spool.end().unwrap_or(p.count);
    if p.count > end {
        return VerifyFrom::Full(format!("the kept point {} is past this job's tail {end}", p.count));
    }
    VerifyFrom::Point(p.clone())
}

/// One line of the request log.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RequestLine {
    /// When the post arrived.
    pub ts: String,
    /// Who posted.
    pub writer: String,
    /// The session.
    pub session: String,
    /// The `from` it carried.
    pub from: usize,
    /// How many messages it carried.
    pub received: usize,
    /// `accepted`, `cursor_mismatch` or `invalid`.
    pub status: String,
    /// Why, when it was not accepted.
    pub reason: String,
    /// The bytes of the request body.
    pub bytes: usize,
}

/// Fold one accepted run of messages into a spool: cut it back to `from`, take the cut with the
/// lowest `seq`, append the messages, and carry the run's own `after` as the spool's.
fn splice(spool: &mut Spool, delete_from: Option<usize>, from: usize, messages: &[Msg], after: &str) {
    if spool.messages.is_empty() {
        spool.from = from;
    } else if from < spool.from {
        spool.messages.clear();
        spool.from = from;
    } else {
        let keep = from - spool.from;
        spool.messages.truncate(keep);
    }
    if let Some(cut) = delete_from {
        spool.delete_from = Some(match spool.delete_from {
            Some(prev) => prev.min(cut),
            None => cut,
        });
    }
    spool.messages.extend(messages.iter().cloned());
    spool.after = after.to_string();
}

/// The intake module's own state: the spools, the chains, and the request log.
pub struct Intake {
    cfg: Config,
    /// `session -> h_0 … h_count`, the effective chain over store plus spool.
    chains: Mutex<HashMap<String, Vec<String>>>,
    /// `session -> spool`, mirrored to `state/spool/<session>.json`.
    spools: Mutex<HashMap<String, Spool>>,
    /// `session -> the count and hash the last intake job verified`, mirrored to
    /// `state/verified/<session>.json`: where the next verify starts reading.
    verified: Mutex<HashMap<String, Cursor>>,
}

impl Intake {
    /// Open the intake state, reading back any spool and chain left on disk.
    pub fn open(cfg: &Config) -> Intake {
        let intake = Intake {
            cfg: cfg.clone(),
            chains: Mutex::new(HashMap::new()),
            spools: Mutex::new(HashMap::new()),
            verified: Mutex::new(HashMap::new()),
        };
        if let Ok(entries) = std::fs::read_dir(cfg.state_dir.join("spool")) {
            for e in entries.flatten() {
                if let Ok(text) = std::fs::read_to_string(e.path()) {
                    if let Ok(sp) = serde_json::from_str::<Spool>(&text) {
                        intake.spools.lock().unwrap().insert(sp.session.clone(), sp);
                    }
                }
            }
        }
        if let Ok(entries) = std::fs::read_dir(cfg.state_dir.join("chain")) {
            for e in entries.flatten() {
                if let Ok(text) = std::fs::read_to_string(e.path()) {
                    if let Ok(c) = serde_json::from_str::<(String, Vec<String>)>(&text) {
                        intake.chains.lock().unwrap().insert(c.0, c.1);
                    }
                }
            }
        }
        intake
    }

    /// The chain the service holds for a session, if it has folded it already.
    pub fn chain(&self, session: &str) -> Option<Vec<String>> {
        self.chains.lock().unwrap().get(session).cloned()
    }

    /// Remember a session's chain, on disk as well as in memory.
    pub fn set_chain(&self, session: &str, chain: Vec<String>) {
        let path = self.cfg.chain(session);
        let body = serde_json::to_string(&(session, &chain)).unwrap_or_default();
        let _ = crate::config::write_private_file(&path, body.as_bytes());
        self.chains.lock().unwrap().insert(session.to_string(), chain);
    }

    /// The count and hash an intake job last verified for a session, from memory or its file.
    pub fn verified_point(&self, session: &str) -> Option<Cursor> {
        if let Some(p) = self.verified.lock().unwrap().get(session) {
            return Some(p.clone());
        }
        let text = std::fs::read_to_string(self.cfg.verified(session)).ok()?;
        let p: Cursor = serde_json::from_str(&text).ok()?;
        self.verified.lock().unwrap().insert(session.to_string(), p.clone());
        Some(p)
    }

    /// Keep a session's last verified point, on disk as well as in memory.
    pub fn set_verified_point(&self, session: &str, point: Cursor) {
        let _ = crate::config::create_private_dir(&self.cfg.state_dir.join("verified"));
        let body = serde_json::to_string(&point).unwrap_or_default();
        let _ = crate::config::write_private_file(&self.cfg.verified(session), body.as_bytes());
        self.verified.lock().unwrap().insert(session.to_string(), point);
    }

    /// Drop a session's kept point, so the next verify reads the whole session.
    pub fn forget_verified_point(&self, session: &str) {
        let _ = std::fs::remove_file(self.cfg.verified(session));
        self.verified.lock().unwrap().remove(session);
    }

    /// A session's spool, if it has one.
    pub fn spool(&self, session: &str) -> Option<Spool> {
        self.spools.lock().unwrap().get(session).cloned()
    }

    /// Every session with something spooled.
    pub fn spooled_sessions(&self) -> Vec<String> {
        self.spools.lock().unwrap().keys().cloned().collect()
    }

    /// Write a spool through to disk.
    pub fn put_spool(&self, spool: Spool) {
        let path = self.cfg.spool(&spool.session);
        let body = serde_json::to_string(&spool).unwrap_or_default();
        let _ = crate::config::write_private_file(&path, body.as_bytes());
        self.spools.lock().unwrap().insert(spool.session.clone(), spool);
    }

    /// Drop a session's spool, on disk as well.
    pub fn clear_spool(&self, session: &str) {
        let _ = std::fs::remove_file(self.cfg.spool(session));
        self.spools.lock().unwrap().remove(session);
    }

    /// Take a session's spool **as it stands**, leaving the session with none.
    ///
    /// This is how an intake job starts: the job owns exactly the
    /// messages that were spooled at that moment, and a post arriving while it writes opens a
    /// fresh spool behind it rather than joining the batch being written or being dropped by the
    /// clear at the end.
    pub fn take_spool(&self, session: &str) -> Option<Spool> {
        let taken = self.spools.lock().unwrap().remove(session);
        if taken.is_some() {
            let _ = std::fs::remove_file(self.cfg.spool(session));
        }
        taken
    }

    /// Put a taken spool back when its job could not write it, under anything spooled since: the
    /// newer posts are folded on top exactly as [`Intake::absorb`] would have folded them.
    pub fn restore_spool(&self, taken: Spool) {
        let mut spool = taken;
        if let Some(newer) = self.spool(&spool.session) {
            if spool.messages.is_empty() && spool.delete_from.is_none() {
                // A taken spool that held only a name goes back under the newer one, which carries the
                // messages and what they say; the newer name, if one came since, wins.
                let mut back = newer;
                if back.given_title.is_empty() {
                    back.given_title = spool.given_title;
                    back.given_by = spool.given_by;
                    back.given_at = spool.given_at;
                }
                self.put_spool(back);
                return;
            }
            splice(&mut spool, newer.delete_from, newer.from, &newer.messages, &newer.after);
            spool.writer = newer.writer.clone();
            if !newer.given_title.is_empty() {
                spool.given_title = newer.given_title.clone();
                spool.given_by = newer.given_by.clone();
                spool.given_at = newer.given_at.clone();
            }
        }
        self.put_spool(spool);
    }

    /// Fold an accepted delta into the session's spool.
    pub fn absorb(&self, delta: &Delta, plan: &Plan) -> Spool {
        self.absorb_at(delta, plan, &crate::queue::now())
    }

    /// [`Intake::absorb`] at a given time: the time a name is recorded as given.
    pub fn absorb_at(&self, delta: &Delta, plan: &Plan, now: &str) -> Spool {
        let mut spool = self.spool(&delta.session).unwrap_or_else(|| Spool {
            session: delta.session.clone(),
            from: plan.from,
            ..Default::default()
        });
        if names_only(delta, plan) {
            // A post with only a name keeps the newest name and changes nothing else the waiting messages
            // carry: their title, source, project, writer and place stay as they were.
            spool.given_title = delta.title.trim().to_string();
            spool.given_by = delta.writer.clone();
            spool.given_at = now.to_string();
            if spool.messages.is_empty() && spool.delete_from.is_none() {
                spool.from = plan.from;
                spool.after = plan.cursor.hash.clone();
            }
            self.put_spool(spool.clone());
            return spool;
        }
        spool.source = delta.source.clone();
        spool.title = delta.title.clone();
        spool.project = delta.project.clone();
        spool.created = delta.created.clone();
        spool.is_subagent = delta.is_subagent;
        spool.writer = delta.writer.clone();
        if !delta.kind.is_empty() {
            spool.kind = delta.kind.clone();
        }
        if !delta.parent.is_empty() {
            spool.parent = delta.parent.clone();
        }
        if !delta.forked_from.is_empty() {
            spool.forked_from = delta.forked_from.clone();
        }

        splice(&mut spool, plan.delete_from, plan.from, &delta.messages, &plan.cursor.hash);
        self.put_spool(spool.clone());
        spool
    }

    /// Append one line to the request log.
    pub fn log_request(&self, line: &RequestLine) {
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(self.cfg.requests()) {
            let _ = writeln!(f, "{}", serde_json::to_string(line).unwrap_or_default());
        }
    }

    /// The request log, newest first.
    pub fn requests(&self, limit: usize) -> Vec<RequestLine> {
        let text = std::fs::read_to_string(self.cfg.requests()).unwrap_or_default();
        let mut lines: Vec<RequestLine> = text
            .lines()
            .filter_map(|l| serde_json::from_str::<RequestLine>(l).ok())
            .collect();
        lines.reverse();
        lines.truncate(limit);
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spool_at(from: usize, n: usize, cut: Option<usize>) -> Spool {
        Spool {
            session: "s".into(),
            source: String::new(),
            title: String::new(),
            project: String::new(),
            created: String::new(),
            is_subagent: false,
            writer: String::new(),
            kind: String::new(),
            parent: String::new(),
            delete_from: cut,
            from,
            messages: (0..n)
                .map(|i| Msg { seq: (from + i) as i64, role: "user".into(), kind: "message".into(), text: format!("m{i}"), ts: String::new() })
                .collect(),
            after: String::new(),
            ..Default::default()
        }
    }

    #[test]
    fn a_post_with_a_kept_point_verifies_from_that_point() {
        let p = Cursor { count: 5, hash: "h5".into() };
        assert_eq!(verify_from(Some(&p), &spool_at(5, 3, None)), VerifyFrom::Point(p.clone()));
    }

    #[test]
    fn no_kept_point_a_cut_or_a_point_past_the_tail_reads_the_whole_session() {
        let p = Cursor { count: 5, hash: "h5".into() };
        assert_eq!(verify_from(None, &spool_at(5, 3, None)), VerifyFrom::Full("no kept point".into()));
        assert!(matches!(verify_from(Some(&p), &spool_at(2, 1, Some(2))), VerifyFrom::Full(w) if w.contains("cuts")));
        assert!(matches!(verify_from(Some(&Cursor { count: 9, hash: "h9".into() }), &spool_at(5, 3, None)), VerifyFrom::Full(w) if w.contains("past")));
    }

    const H0: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    const H2: &str = "35bb135351a8bb355368bc9cc101b67c1082779bc6022882f817a87a5f078c45";
    const H5: &str = "23320020b810007e5259e04f8df3847e4a3aecde9bf3ab4d8b86415834a263c8";
    const H11: &str = "64cfbc572db3662c8bb24dba022964c11850a8351678aec3785b954243e153d0";
    const H14: &str = "0041acc246edea508484f9d10c7c06db5a3b0a80e68e564c24ed338faa307803";

    /// The delta files of `inputs/deltas/`, read as values. No store, no network.
    fn delta(name: &str) -> Delta {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../inputs/deltas/").to_string() + name;
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        serde_json::from_str(&text).unwrap()
    }

    fn msg(seq: i64, role: &str, kind: &str, text: &str) -> Msg {
        Msg { seq, role: role.into(), kind: kind.into(), text: text.into(), ts: String::new() }
    }

    /// A held chain of `n` messages whose last hash is `hash`: only `[from]` and `[count]` are
    /// read by `decide`, so the middle is filled with the marker a test would notice.
    fn held(n: usize, hash: &str) -> Vec<String> {
        let mut c = vec![h0()];
        for i in 1..=n {
            c.push(if i == n { hash.to_string() } else { format!("h{i:064}") });
        }
        c
    }

    #[test]
    fn h_zero_is_the_sha256_of_nothing() {
        assert_eq!(h0(), H0);
    }

    #[test]
    fn the_chain_reproduces_the_worked_example() {
        // h_2 -> h_5 over the first turn's three messages.
        let d = delta("sample-first-turn.json");
        assert_eq!(d.cursor.hash, H2);
        assert_eq!(fold(H2, &d.messages).last().unwrap(), H5);
        assert_eq!(d.after, H5);

        // h_11 -> h_14 over the corrected tail.
        let t = delta("sample-tail.json");
        assert_eq!(t.cursor.hash, H11);
        assert_eq!(fold(H11, &t.messages).last().unwrap(), H14);
        assert_eq!(t.after, H14);

        // The cut posts no messages, so its `after` is h_11 unchanged.
        let c = delta("sample-cut.json");
        assert!(c.messages.is_empty());
        assert_eq!(c.after, H11);

        // And the fresh session folds from h_0 to the hash its writer computed.
        let f = delta("sample-fresh-agent.json");
        assert_eq!(f.cursor.hash, H0);
        assert_eq!(fold(H0, &f.messages).last().unwrap(), &f.after);
    }

    #[test]
    fn every_hash_is_sixty_four_lowercase_hex() {
        let one = step(&h0(), "user", "message", "hello");
        assert_eq!(one.len(), 64);
        assert!(one.chars().all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)));
    }

    #[test]
    fn the_ordinary_append_is_accepted() {
        let d = delta("sample-first-turn.json");
        match decide(&held(2, H2), &d) {
            Decision::Accept(p) => {
                assert_eq!(p.delete_from, None);
                assert_eq!(p.from, 2);
                assert_eq!(p.received, 3);
                assert_eq!(p.cursor, Cursor { count: 5, hash: H5.into() });
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_pure_cut_deletes_the_tail_and_writes_nothing() {
        let d = delta("sample-cut.json");
        let mut chain = held(14, H14);
        chain[11] = H11.into();
        match decide(&chain, &d) {
            Decision::Accept(p) => {
                assert_eq!(p.delete_from, Some(11));
                assert_eq!(p.received, 0);
                assert_eq!(p.cursor, Cursor { count: 11, hash: H11.into() });
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_rewrite_deletes_from_the_divergence_and_writes_the_tail() {
        let d = delta("sample-tail.json");
        // The service holds 11; `from` equals the count, so this is an append, not a cut.
        match decide(&held(11, H11), &d) {
            Decision::Accept(p) => {
                assert_eq!(p.delete_from, None);
                assert_eq!(p.cursor, Cursor { count: 14, hash: H14.into() });
            }
            other => panic!("{other:?}"),
        }
        // Held 14 with the same content, posted from 11 again: a rewrite over the same rows.
        let mut chain = held(14, H14);
        chain[11] = H11.into();
        let mut again = delta("sample-tail.json");
        again.cursor = Cursor { count: 14, hash: H14.into() };
        match decide(&chain, &again) {
            Decision::Accept(p) => {
                assert_eq!(p.delete_from, Some(11));
                assert_eq!(p.cursor.count, 14);
                assert_eq!(p.cursor.hash, H14);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_replay_of_an_identical_post_lands_the_same_rows() {
        let d = delta("sample-first-turn.json");
        let a = decide(&held(2, H2), &d);
        let b = decide(&held(2, H2), &d);
        assert_eq!(a, b);
        if let Decision::Accept(p) = a {
            let ids: Vec<String> = (0..p.received).map(|i| row_id(&d.session, p.from + i)).collect();
            assert_eq!(ids[0], format!("raw:{}/000002", d.session));
            assert_eq!(ids[2], format!("raw:{}/000004", d.session));
        }
    }

    #[test]
    fn the_row_ids_are_positional_and_contiguous() {
        assert_eq!(row_id("s", 0), "raw:s/000000");
        assert_eq!(row_id("s", 41380), "raw:s/041380");
    }

    #[test]
    fn a_stale_cursor_is_a_conflict_with_the_services_own() {
        let d = delta("sample-first-turn.json");
        match decide(&held(14, H14), &d) {
            Decision::Conflict(c) => assert_eq!(c, Cursor { count: 14, hash: H14.into() }),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_unseen_session_has_cursor_zero_and_h_zero() {
        let mut d = delta("sample-fresh-agent.json");
        d.cursor = Cursor { count: 0, hash: h0() };
        match decide(&[h0()], &d) {
            Decision::Accept(p) => {
                assert_eq!(p.delete_from, None);
                assert_eq!(p.from, 0);
                assert_eq!(p.cursor.count, d.messages.len());
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_gap_in_seq_is_invalid() {
        let mut d = delta("sample-first-turn.json");
        d.messages[1].seq = 9;
        match decide(&held(2, H2), &d) {
            Decision::Invalid(r) => assert!(r[0].contains("gap in seq"), "{r:?}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn from_past_the_writers_own_count_is_invalid() {
        let mut d = delta("sample-first-turn.json");
        d.from = 7;
        for (i, m) in d.messages.iter_mut().enumerate() {
            m.seq = 7 + i as i64;
        }
        match decide(&held(2, H2), &d) {
            Decision::Invalid(r) => assert!(r[0].contains("past the writer's own cursor"), "{r:?}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_bad_role_is_invalid() {
        let mut d = delta("sample-first-turn.json");
        d.messages[0].role = "narrator".into();
        match decide(&held(2, H2), &d) {
            Decision::Invalid(r) => assert!(r[0].contains("bad role"), "{r:?}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_after_that_disagrees_is_invalid_and_writes_nothing() {
        let mut d = delta("sample-first-turn.json");
        d.after = h0();
        match decide(&held(2, H2), &d) {
            Decision::Invalid(r) => assert!(r[0].contains("after disagrees"), "{r:?}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_quote_in_the_session_id_is_refused_at_the_door() {
        let mut d = delta("sample-first-turn.json");
        d.session = "bad'; DROP".into();
        match decide(&held(2, H2), &d) {
            Decision::Invalid(r) => assert!(r[0].contains("quote"), "{r:?}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_cut_with_no_messages_must_carry_h_from() {
        let mut chain = held(14, H14);
        chain[11] = H11.into();
        let mut d = delta("sample-cut.json");
        d.after = H14.into();
        match decide(&chain, &d) {
            Decision::Invalid(r) => assert!(r[0].contains("after disagrees"), "{r:?}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_rows_intake_would_write_are_positional_and_carry_the_sessions_metadata() {
        let meta = RawMeta {
            session: "sess".into(), source: "claude-code".into(), title: "t".into(),
            project: "/p".into(), created: "2026-01-01".into(), is_subagent: true,
        };
        let rows = raw_rows(&meta, &[msg(2, "user", "message", "a"), msg(3, "assistant", "response", "b")]);
        assert_eq!(rows[0].id, "raw:sess/000002");
        assert_eq!(rows[1].id, "raw:sess/000003");
        assert_eq!(rows[0].seq, 2);
        assert_eq!(rows[1].role, "assistant");
        assert!(rows[0].is_subagent);
        assert_eq!(rows[1].project, "/p");
    }

    fn at(seq: i64, ts: &str) -> Msg {
        Msg { seq, role: "user".into(), kind: "message".into(), text: format!("m{seq}"), ts: ts.into() }
    }

    fn stat(messages: usize, first: &str, last: &str) -> store::RawSessionStat {
        store::RawSessionStat {
            session: "s".into(), source: "claude-code".into(), title: "t".into(), created: "c".into(),
            first_ts: first.into(), last_ts: last.into(), messages, is_subagent: false,
            ..Default::default()
        }
    }

    #[test]
    fn a_post_adds_to_the_count_and_moves_last_ts() {
        let prev = stat(3, "2026-09-15T10:00", "2026-09-15T10:02");
        let spool = Spool {
            session: "s".into(), from: 3,
            messages: vec![at(3, "2026-09-15T10:03"), at(4, ""), at(5, "2026-09-15T10:05")],
            ..Default::default()
        };
        let st = next_session_stat(Some(&prev), &spool, &[]).unwrap();
        assert_eq!(st.messages, 6, "three held, three written");
        assert_eq!(st.last_ts, "2026-09-15T10:05");
        assert_eq!(st.first_ts, "2026-09-15T10:00", "a later post leaves first_ts alone");
        assert_eq!(st.source, "claude-code", "an empty source in the post keeps the row's");
    }

    #[test]
    fn a_post_carries_its_kind_and_parent_onto_the_row_and_a_post_without_keeps_them() {
        // Piece kind and parent session are preserved on session_stats.
        let spool = Spool {
            session: "p__u__subagents__agent-a".into(), source: "claude-code".into(), is_subagent: true, from: 0,
            kind: "sub-agent".into(), parent: "p__u".into(),
            messages: vec![at(0, "2026-10-04T09:00")],
            ..Default::default()
        };
        let st = next_session_stat(None, &spool, &[]).unwrap();
        assert_eq!((st.kind.as_str(), st.parent.as_str()), ("sub-agent", "p__u"));
        let older = Spool { session: st.session.clone(), from: 1, messages: vec![at(1, "")], ..Default::default() };
        let again = next_session_stat(Some(&st), &older, &[]).unwrap();
        assert_eq!((again.kind.as_str(), again.parent.as_str()), ("sub-agent", "p__u"), "an older writer's post says nothing");
    }

    #[test]
    fn a_delta_without_kind_or_parent_still_reads() {
        let d: Delta = serde_json::from_str(r#"{"writer":"codex","session":"s","cursor":{"count":0,"hash":""},"from":0,"messages":[],"after":""}"#).unwrap();
        assert_eq!((d.kind.as_str(), d.parent.as_str()), ("", ""));
        let d: Delta = serde_json::from_str(r#"{"writer":"codex","session":"s","kind":"spawned-thread","parent":"x","cursor":{"count":0,"hash":""},"from":0,"after":""}"#).unwrap();
        assert_eq!((d.kind.as_str(), d.parent.as_str()), ("spawned-thread", "x"));
    }

    #[test]
    fn a_first_post_makes_the_row() {
        let spool = Spool {
            session: "s".into(), source: "codex".into(), is_subagent: true, from: 0,
            messages: vec![at(0, "2026-09-15T09:00"), at(1, "2026-09-15T09:01")],
            ..Default::default()
        };
        let st = next_session_stat(None, &spool, &[]).unwrap();
        assert_eq!((st.messages, st.first_ts.as_str(), st.last_ts.as_str()), (2, "2026-09-15T09:00", "2026-09-15T09:01"));
        assert_eq!(st.source, "codex");
        assert!(st.is_subagent);
    }

    #[test]
    fn a_truncating_post_sets_the_count_to_from_plus_what_was_written() {
        let prev = stat(5, "2026-09-15T10:00", "2026-09-15T10:04");
        // Cut at 2, write one message at seq 2 whose clock is earlier than the rows it replaced.
        let spool = Spool {
            session: "s".into(), delete_from: Some(2), from: 2,
            messages: vec![at(2, "2026-09-15T10:01:30")],
            ..Default::default()
        };
        let held = vec![at(0, "2026-09-15T10:00"), at(1, "2026-09-15T10:01"), at(2, "2026-09-15T10:01:30")];
        let st = next_session_stat(Some(&prev), &spool, &held).unwrap();
        assert_eq!(st.messages, 3, "from 2 plus 1 written, not 5 + 1");
        assert_eq!(st.last_ts, "2026-09-15T10:01:30", "the cut moved last_ts back");
        assert_eq!(st.first_ts, "2026-09-15T10:00");
    }

    #[test]
    fn the_record_keeps_what_narration_narrates_and_a_cut_or_an_older_record_says_unknown() {
        // A new conversation counts from nothing; a post adds; bookkeeping and tool results do not count
        let first = Spool {
            session: "s".into(), from: 0,
            messages: vec![msg(0, "user", "message", "a question"), msg(1, "assistant", "response", "an answer"),
                           msg(2, "meta", "cost", "$1")],
            ..Default::default()
        };
        let st = next_session_stat(None, &first, &[]).unwrap();
        assert_eq!((st.narratable, st.narratable_last), (Some(2), Some(1)));
        let more = Spool {
            session: "s".into(), from: 3,
            messages: vec![msg(3, "tool", "tool_result", "out"), msg(4, "assistant", "thinking", "hm")],
            ..Default::default()
        };
        let st = next_session_stat(Some(&st), &more, &[]).unwrap();
        assert_eq!((st.narratable, st.narratable_last), (Some(3), Some(4)));
        let older = stat(5, "a", "z");
        assert_eq!(next_session_stat(Some(&older), &more, &[]).unwrap().narratable, None, "a record from before");
        let cut = Spool { session: "s".into(), delete_from: Some(2), from: 2, ..Default::default() };
        assert_eq!(next_session_stat(Some(&st), &cut, &[]).unwrap().narratable_last, None, "a cut");
    }

    #[test]
    fn a_pure_cut_sets_the_count_to_the_cut() {
        let prev = stat(14, "a", "z");
        let spool = Spool { session: "s".into(), delete_from: Some(11), from: 11, ..Default::default() };
        let held: Vec<Msg> = (0..11).map(|i| at(i, &format!("t{i:02}"))).collect();
        let st = next_session_stat(Some(&prev), &spool, &held).unwrap();
        assert_eq!(st.messages, 11);
        assert_eq!(st.last_ts, "t10");
    }

    // ---- A name given alone -------------------------------------------------------------------------------------

    fn intake_in(tag: &str) -> Intake {
        let dir = std::env::temp_dir().join(format!("f20-intake-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("spool")).unwrap();
        std::fs::create_dir_all(dir.join("chain")).unwrap();
        let mut cfg = Config::from_env();
        cfg.state_dir = dir;
        Intake::open(&cfg)
    }

    fn post(session: &str, writer: &str, title: &str, from: usize, msgs: Vec<Msg>) -> (Delta, Plan) {
        let delta = Delta {
            writer: writer.into(), session: session.into(), source: format!("{writer}-source"), title: title.into(),
            project: "p".into(), created: "c".into(), is_subagent: false, kind: String::new(), parent: String::new(),
            forked_from: String::new(),
            cursor: Cursor { count: from, hash: format!("h{from}") }, from, after: String::new(), messages: msgs.clone(),
        };
        let plan = Plan {
            delete_from: None, from, received: msgs.len(),
            cursor: Cursor { count: from + msgs.len(), hash: format!("h{}", from + msgs.len()) },
            chain_tail: Vec::new(),
        };
        (delta, plan)
    }

    #[test]
    fn a_post_with_only_a_name_is_a_given_name_and_changes_nothing_else_the_spool_carries() {
        let ix = intake_in("alone");
        let (d, p) = post("s", "claude-code", "Writer's title", 3, vec![at(3, "t3")]);
        ix.absorb_at(&d, &p, "then");
        let (d, p) = post("s", "pioneer-chat", "  My name  ", 4, vec![]);
        assert!(names_only(&d, &p));
        let sp = ix.absorb_at(&d, &p, "now");
        assert_eq!((sp.given_title.as_str(), sp.given_by.as_str(), sp.given_at.as_str()), ("My name", "pioneer-chat", "now"));
        assert_eq!((sp.title.as_str(), sp.source.as_str(), sp.writer.as_str()), ("Writer's title", "claude-code-source", "claude-code"),
                   "the waiting messages keep their title, source and writer");
        assert_eq!((sp.from, sp.messages.len(), sp.after.as_str()), (3, 1, "h4"), "and their place");
        assert!(!sp.only_a_name(), "a spool with messages is not a name alone");
        // a later post of messages does not clear the name; a second name replaces the first
        let (d, p) = post("s", "claude-code", "Writer's title", 4, vec![at(4, "t4")]);
        let sp = ix.absorb_at(&d, &p, "later");
        assert_eq!(sp.given_title, "My name");
        let (d, p) = post("s", "pioneer-chat", "Second name", 5, vec![]);
        assert_eq!(ix.absorb_at(&d, &p, "last").given_title, "Second name");
    }

    #[test]
    fn a_name_alone_moves_only_the_name_on_the_record() {
        let mut prev = stat(14, "a", "z");
        prev.turns = Some(10);
        prev.narratable = Some(7);
        let spool = Spool {
            session: "s".into(), from: 14, given_title: "Mine".into(), given_by: "pioneer-chat".into(),
            given_at: "now".into(), ..Default::default()
        };
        assert!(spool.only_a_name());
        let st = next_session_stat(Some(&prev), &spool, &[]).unwrap();
        assert_eq!((st.given_title.as_str(), st.given_by.as_str(), st.given_at.as_str()), ("Mine", "pioneer-chat", "now"));
        assert_eq!((st.messages, st.turns, st.narratable, st.title.as_str()), (14, Some(10), Some(7), "t"),
                   "the counts and the writer's title stay the record's");
        assert!(next_session_stat(None, &spool, &[]).is_none(), "no record yet: the name waits for the first messages");
    }

    #[test]
    fn a_record_keeps_its_name_through_later_posts_and_a_waiting_name_lands_with_messages() {
        let mut prev = stat(3, "a", "b");
        prev.given_title = "Mine".into();
        let more = Spool { session: "s".into(), from: 3, title: "Posted".into(), messages: vec![at(3, "c")], ..Default::default() };
        let st = next_session_stat(Some(&prev), &more, &[]).unwrap();
        assert_eq!((st.given_title.as_str(), st.title.as_str(), st.messages), ("Mine", "Posted", 4));
        let first = Spool {
            session: "n".into(), from: 0, messages: vec![at(0, "a")], given_title: "Early".into(), ..Default::default()
        };
        assert_eq!(next_session_stat(None, &first, &[]).unwrap().given_title, "Early");
    }

    #[test]
    fn a_name_alone_put_back_goes_under_newer_messages_and_a_newer_name_wins() {
        let ix = intake_in("restore");
        let name = Spool { session: "s".into(), from: 4, given_title: "Old name".into(), ..Default::default() };
        let (d, p) = post("s", "claude-code", "Posted", 4, vec![at(4, "t4")]);
        ix.absorb_at(&d, &p, "t");
        ix.restore_spool(name.clone());
        let sp = ix.spool("s").unwrap();
        assert_eq!((sp.given_title.as_str(), sp.messages.len(), sp.title.as_str()), ("Old name", 1, "Posted"));
        let (d, p) = post("s", "pioneer-chat", "New name", 5, vec![]);
        ix.absorb_at(&d, &p, "t2");
        let taken = ix.take_spool("s").unwrap();
        let (d, p) = post("s", "pioneer-chat", "Newest name", 5, vec![]);
        ix.absorb_at(&d, &p, "t3");
        ix.restore_spool(taken);
        assert_eq!(ix.spool("s").unwrap().given_title, "Newest name");
    }

    #[test]
    fn the_chain_of_a_session_is_h_zero_then_one_per_message() {
        let msgs = vec![msg(0, "user", "message", "a"), msg(1, "assistant", "response", "b")];
        let c = chain_of(&msgs);
        assert_eq!(c.len(), 3);
        assert_eq!(c[0], h0());
        assert_eq!(c[1], step(&h0(), "user", "message", "a"));
        assert_eq!(c[2], step(&c[1], "assistant", "response", "b"));
    }

    #[test]
    fn decide_accepts_mail_and_structured_system_roles_and_rejects_unknown_roles() {
        let msgs = vec![
            msg(0, "mail", "mail", "Mail for a, from b\n\nfrom: b\nto: a\n\nhello\n\nFile: /tmp/x.md"),
            msg(1, "system", "task_notification", "<task-notification><status>completed</status></task-notification>"),
            msg(2, "system", "system_notice", "<local-command-stdout>ok</local-command-stdout>"),
            msg(3, "assistant", "response", "Handled."),
        ];
        let after = fold(&h0(), &msgs).pop().unwrap();
        let d = Delta {
            writer: "pioneer".into(),
            session: "pio_test".into(),
            source: "claude-code".into(),
            title: String::new(),
            project: String::new(),
            created: String::new(),
            is_subagent: false,
            kind: "conversation".into(),
            parent: String::new(),
            forked_from: String::new(),
            cursor: Cursor { count: 0, hash: h0() },
            from: 0,
            messages: msgs,
            after,
        };
        assert!(matches!(decide(&[h0()], &d), Decision::Accept(_)));

        let bad = Msg { seq: 0, role: "robot".into(), kind: "message".into(), text: "x".into(), ts: String::new() };
        let bad_after = step(&h0(), "robot", "message", "x");
        let bad_delta = Delta { messages: vec![bad], after: bad_after, ..d };
        assert!(matches!(decide(&[h0()], &bad_delta), Decision::Invalid(_)));
    }

    #[test]
    fn starts_tree_and_tree_fps_start_on_mail_and_skip_system_notices() {
        assert!(starts_tree("mail", "mail", "Mail body"));
        assert!(!starts_tree("mail", "mail", ""));
        assert!(!starts_tree("system", "task_notification", "<task-notification>done</task-notification>"));
        assert!(!starts_tree("system", "system_notice", "<system-reminder>hi</system-reminder>"));

        let msgs = vec![
            msg(0, "system", "task_notification", "<task-notification>done</task-notification>"),
            msg(1, "mail", "mail", "Mail for x, from y"),
            msg(2, "assistant", "response", "Got it."),
        ];
        let fps = tree_fps(None, &msgs);
        assert_eq!(fps[0], "", "system task_notification must not start tree_fp");
        assert_eq!(fps[1], step(&h0(), "mail", "mail", "Mail for x, from y"));
        assert_eq!(fps[2], step(&fps[1], "assistant", "response", "Got it."));
    }

    #[test]
    fn next_session_stat_counts_mail_excludes_system_and_refreshes_on_truncate_reset() {
        // Initial legacy capture where task_notification was stored as ("user", "message").
        let legacy = Spool {
            session: "pio_flip".into(),
            from: 0,
            messages: vec![
                msg(0, "user", "message", "<task-notification>done</task-notification>"),
                msg(1, "user", "message", "Mail for a, from b"),
                msg(2, "assistant", "response", "Done."),
            ],
            ..Default::default()
        };
        let prev = next_session_stat(None, &legacy, &[]).unwrap();
        assert_eq!((prev.turns, prev.replies), (Some(3), Some(1)));
        assert_eq!((prev.narratable, prev.narratable_last), (Some(3), Some(2)));

        // Truncate-reset from 0 (reconcile_from_zero after enabling structured roles):
        // seq 0 -> ("system", "task_notification"), seq 1 -> ("mail", "mail"), seq 2 -> ("assistant", "response")
        let flipped_msgs = vec![
            msg(0, "system", "task_notification", "<task-notification>done</task-notification>"),
            msg(1, "mail", "mail", "Mail for a, from b"),
            msg(2, "assistant", "response", "Done."),
        ];
        let reset = Spool {
            session: "pio_flip".into(),
            delete_from: Some(0),
            from: 0,
            messages: flipped_msgs.clone(),
            ..Default::default()
        };
        let after = next_session_stat(Some(&prev), &reset, &flipped_msgs).unwrap();
        assert_eq!(after.messages, 3);
        assert_eq!((after.turns, after.replies), (Some(2), Some(1)), "mail + assistant = 2 turns, 1 reply; task_notification excluded");
        assert_eq!((after.narratable, after.narratable_last), (Some(2), Some(2)), "mail + assistant = 2 narratable rows");
    }
}
