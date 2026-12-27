//! The session list, kept ready.
//!
//! Built at start from `session_stats` and the run tables — `digest_run`, `session_cache`,
//! `narrative_summary` — and `session_summary`, reading **no `raw` row** (one row per
//! session). When `session_stats` does not exist yet it is built once from `raw`, logged, and never
//! again. Refreshed for one session when a job touches it, and only in what that job could have
//! changed: an intake moves the counts and clocks from the
//! `session_stats` row it wrote; a narrate recounts the session's newest run; a summarize rereads the
//! title. Only the newest run of a session is counted; older runs are listed by id.
//!
//! A session's beats are counted by position, whatever made them (`store::narration`): the newest
//! run's `beats` is the session's narration extent, and `narrated_to` how far it reaches.

use std::collections::{HashMap, HashSet};
use std::sync::RwLock;

use serde::{Deserialize, Serialize};
use store::Store;

/// One rank a run holds, and how many blocks it has there.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RankCount {
    /// 4, 16, 64, 256, 1024.
    pub rank: i64,
    /// How many tiles.
    pub count: usize,
}

/// One run of a session, as the list shows it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunInfo {
    /// The run id.
    pub run_id: String,
    /// When it was made.
    pub created: String,
    /// How the run's first beats were made: `digest_run.narration_fp`, provenance only. No count reads it.
    pub narration_fp: String,
    /// How many positions its session's beats fill, whatever made them; counted for the newest run
    /// only, 0 for older runs.
    pub beats: usize,
    /// The ranks it holds; counted for the newest run only, empty for older runs.
    pub ranks: Vec<RankCount>,
}

/// One row of the session list.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SessionRow {
    /// The session id.
    pub session: String,
    /// The writer's source name.
    pub source: String,
    /// The title shown: the name a person gave it, else the generated memory title (`session_summary`), else the
    /// title its writer sent, else the id's readable tail.
    pub title: String,
    /// The name a person gave it, `""` until named; shown first.
    #[serde(default)]
    pub given_title: String,
    /// Who gave it: the program that sent the name.
    #[serde(default)]
    pub given_by: String,
    /// When the name was posted.
    #[serde(default)]
    pub given_at: String,
    /// The generated memory title (`session_summary`), kept beside a given name; `""` before the first title job.
    #[serde(default)]
    pub memory_title: String,
    /// From `session_summary`, else `""`.
    pub sentence: String,
    /// The session's start.
    pub created: String,
    /// The earliest message clock.
    pub first_ts: String,
    /// The latest message clock.
    pub last_ts: String,
    /// How many messages the store holds.
    pub messages: usize,
    /// Beats under the newest run (position span `max_seq + 1` when `DT_FLAG_MEM_RESILIENCE=1`, else position count).
    pub beats: usize,
    /// Distinct positions holding any beat (exposed beside `beats` when `DT_FLAG_MEM_RESILIENCE=1` so gap density stays visible).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beats_present: Option<usize>,
    /// Every run, newest first.
    pub runs: Vec<RunInfo>,
    /// When a writer last posted into it, or `""`.
    pub last_received: String,
    /// The last `raw.seq` any beat of the newest run covers; -1 when there is no run.
    pub narrated_to: i64,
    /// A sub-agent thread.
    pub is_subagent: bool,
    /// Classification kind from `session_stats` (e.g. `conversation`, `side-file`, `superseded`, `sdk-run`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    /// The conversation this one branches from, `""` for none.
    #[serde(default)]
    pub origin: String,
    /// Its own seq of the last message it shares with its origin; `None` for none.
    #[serde(default)]
    pub branch_point: Option<i64>,
}

/// Session kinds explicitly excluded from distillation (`inputs/tools/decisions.toml`).
const EXCLUDED_KINDS: [&str; 9] = [
    "side-file",
    "superseded",
    "nothing-said",
    "sub-agent",
    "compaction",
    "side-question",
    "workflow",
    "spawned-thread",
    "sdk-run",
];

impl SessionRow {
    /// Whether this session is excluded from distillation (sub-agent or excluded `kind`).
    pub fn is_excluded(&self) -> bool {
        self.is_subagent || EXCLUDED_KINDS.contains(&self.kind.as_str())
    }

    /// The readable tail of a session id: what the list shows when nothing named it.
    pub fn fallback_title(session: &str) -> String {
        match session.rsplit("__").next() {
            Some(tail) if !tail.is_empty() => tail.to_string(),
            _ => session.to_string(),
        }
    }
}

/// What one build did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildReport {
    /// Rows in the list.
    pub sessions: usize,
    /// Whether `session_stats` was missing and this build made it from `raw`.
    pub built_stats_from_raw: bool,
}

/// The list, and how it is built.
pub struct SessionIndex {
    rows: RwLock<Vec<SessionRow>>,
    ready: RwLock<bool>,
    /// `Some` while `session_stats` is being built from `raw`: the sessions an intake job wrote in
    /// that window, which the build recounts once the table lands. The intake worker holds this
    /// lock around its own write to the table, so the two never cross.
    stats_gate: tokio::sync::Mutex<Option<HashSet<String>>>,
}

impl Default for SessionIndex {
    fn default() -> Self {
        SessionIndex {
            rows: RwLock::new(Vec::new()),
            ready: RwLock::new(false),
            stats_gate: tokio::sync::Mutex::new(None),
        }
    }
}

impl SessionIndex {
    /// An empty index, before the first scan.
    pub fn new() -> SessionIndex {
        SessionIndex::default()
    }

    /// The lock the intake worker takes around its `session_stats` write.
    pub fn stats_gate(&self) -> &tokio::sync::Mutex<Option<HashSet<String>>> {
        &self.stats_gate
    }

    /// `session_stats` as it stands, building it once from `raw` if it does not exist.
    async fn session_stats(&self, store: &Store) -> Result<(Vec<store::RawSessionStat>, bool), String> {
        let table = store.session_stats_table().to_string();
        if store.session_stats_exists().await.map_err(|e| e.to_string())? {
            return Ok((store.all_session_stats().await.map_err(|e| e.to_string())?, false));
        }

        let t0 = std::time::Instant::now();
        *self.stats_gate.lock().await = Some(HashSet::new());
        let raw = match store.raw_session_index().await {
            Ok(r) => r,
            Err(e) => {
                *self.stats_gate.lock().await = None;
                return Err(e.to_string());
            }
        };
        let mut gate = self.stats_gate.lock().await;
        let created = store.create_session_stats(&raw).await;
        let skipped = gate.take().unwrap_or_default();
        let built = match created {
            Ok(Some(version)) => {
                println!(
                    "store write :: {table} {} rows -> version {version} ({table} was missing: built once \
                     from raw in {:.1} s; every later start reads it and no raw row)",
                    raw.len(),
                    t0.elapsed().as_secs_f64()
                );
                true
            }
            Ok(None) => {
                println!("{table} :: another start built it first; reading it");
                false
            }
            Err(e) => return Err(e.to_string()),
        };
        // Posts that landed while `raw` was being scanned: recount those sessions from their rows.
        let mut recount = Vec::new();
        for s in &skipped {
            if let Some(st) = store.raw_session_stat(s).await.map_err(|e| e.to_string())? {
                recount.push(st);
            }
        }
        if !recount.is_empty() {
            let (n, v) = store.upsert_session_stats(&recount).await.map_err(|e| e.to_string())?;
            println!("store write :: {table} {n} rows -> version {v} (recounted: posted during the build)");
        }
        drop(gate);
        Ok((store.all_session_stats().await.map_err(|e| e.to_string())?, built))
    }

    /// Whether the first scan has finished.
    pub fn ready(&self) -> bool {
        *self.ready.read().unwrap()
    }

    /// Every row, newest `last_ts` first.
    pub fn all(&self) -> Vec<SessionRow> {
        self.rows.read().unwrap().clone()
    }

    /// One session's row.
    /// Every session's message count, by id: what `POST /sessions/cursors` answers from.
    pub fn counts(&self) -> HashMap<String, usize> {
        self.rows.read().unwrap().iter().map(|r| (r.session.clone(), r.messages)).collect()
    }

    pub fn get(&self, session: &str) -> Option<SessionRow> {
        self.rows.read().unwrap().iter().find(|r| r.session == session).cloned()
    }

    /// Put one row in place, or add it, and re-sort.
    pub fn put(&self, row: SessionRow) {
        let mut rows = self.rows.write().unwrap();
        match rows.iter_mut().find(|r| r.session == row.session) {
            Some(slot) => *slot = row,
            None => rows.push(row),
        }
        rows.sort_by(|a, b| b.last_ts.cmp(&a.last_ts).then(b.created.cmp(&a.created)));
    }

    /// Note when a writer last posted into a session, without a store read.
    pub fn set_last_received(&self, session: &str, ts: &str) {
        let mut rows = self.rows.write().unwrap();
        if let Some(slot) = rows.iter_mut().find(|r| r.session == session) {
            slot.last_received = ts.to_string();
        }
    }

    /// The whole build: `session_stats` and four light reads of the run tables, joined.
    pub async fn build(&self, store: &Store) -> Result<BuildReport, String> {
        self.build_with_resilience(store, false).await
    }

    /// Like [`SessionIndex::build`], opting into `IncludePlaced` visibility, `NarrationExtent::span()`,
    /// additive `beats_present`, and Day-1 zero-model missing-table tolerance when `mem_resilience` is true.
    pub async fn build_with_resilience(&self, store: &Store, mem_resilience: bool) -> Result<BuildReport, String> {
        let started = std::time::Instant::now();
        let (raw, built_stats_from_raw) = self.session_stats(store).await?;
        let vis = if mem_resilience { store::Visibility::IncludePlaced } else { store::Visibility::ReadyOnly };
        let missing_ok = |e: &store::Error| {
            let m = e.to_string();
            mem_resilience && (m.contains("was not found") || m.contains("no table "))
        };
        let runs = match store.all_runs().await {
            Ok(v) => v,
            Err(e) if missing_ok(&e) => Vec::new(),
            Err(e) => return Err(e.to_string()),
        };
        let beats = match store.narration_extents_with_visibility(vis).await {
            Ok(v) => v,
            Err(e) if missing_ok(&e) => HashMap::new(),
            Err(e) => return Err(e.to_string()),
        };
        let tiles = match store.tile_counts_with_visibility(vis).await {
            Ok(v) => v,
            Err(e) if missing_ok(&e) => HashMap::new(),
            Err(e) => return Err(e.to_string()),
        };
        let summaries = match store.all_session_summaries().await {
            Ok(v) => v,
            Err(e) if missing_ok(&e) => Vec::new(),
            Err(e) => return Err(e.to_string()),
        };

        let mut by_session: HashMap<String, Vec<&store::DigestRunRow>> = HashMap::new();
        for r in &runs {
            by_session.entry(r.session.clone()).or_default().push(r);
        }
        let summary: HashMap<&str, &store::SessionSummaryRow> =
            summaries.iter().map(|s| (s.session.as_str(), s)).collect();

        let mut rows: Vec<SessionRow> = Vec::with_capacity(raw.len());
        for stat in &raw {
            rows.push(compose(
                stat,
                by_session.get(&stat.session),
                &beats,
                &tiles,
                summary.get(stat.session.as_str()).copied(),
                mem_resilience,
            ));
        }
        // A session with a run but no raw rows still belongs in the list.
        for (session, srs) in &by_session {
            if rows.iter().any(|r| &r.session == session) {
                continue;
            }
            let stat = store::RawSessionStat { session: session.clone(), ..Default::default() };
            rows.push(compose(
                &stat,
                Some(srs),
                &beats,
                &tiles,
                summary.get(session.as_str()).copied(),
                mem_resilience,
            ));
        }
        rows.sort_by(|a, b| b.last_ts.cmp(&a.last_ts).then(b.created.cmp(&a.created)));
        let n = rows.len();
        *self.rows.write().unwrap() = rows;
        *self.ready.write().unwrap() = true;
        println!(
            "sessions :: {n} sessions from {} {} rows, {} runs, in {:.1} s{}",
            raw.len(),
            store.session_stats_table(),
            runs.len(),
            started.elapsed().as_secs_f64(),
            if built_stats_from_raw { " (including the one-time build from raw)" } else { "; no raw row read" }
        );
        Ok(BuildReport { sessions: n, built_stats_from_raw })
    }

    /// Change one row in place under the list's lock, and re-sort. `None` when the list has no such row.
    fn update(&self, session: &str, f: impl FnOnce(&mut SessionRow)) -> Option<SessionRow> {
        let mut rows = self.rows.write().unwrap();
        let slot = rows.iter_mut().find(|r| r.session == session)?;
        f(slot);
        let row = slot.clone();
        rows.sort_by(|a, b| b.last_ts.cmp(&a.last_ts).then(b.created.cmp(&a.created)));
        Some(row)
    }

    /// Put a `session_stats` row's counts and clocks on the list's row, reading nothing: what an intake
    /// job does with the row it just wrote. A session the list does not have yet gets a row with no runs.
    pub fn apply_stat(&self, stat: &store::RawSessionStat) {
        let changed = self.update(&stat.session, |row| {
            row.messages = stat.messages;
            row.first_ts = stat.first_ts.clone();
            if !stat.last_ts.is_empty() {
                row.last_ts = stat.last_ts.clone();
            }
            if !stat.source.is_empty() {
                row.source = stat.source.clone();
            }
            if !stat.created.is_empty() {
                row.created = stat.created.clone();
            }
            row.is_subagent = stat.is_subagent;
            if !stat.kind.is_empty() {
                row.kind = stat.kind.clone();
            }
            row.origin = stat.origin.clone();
            row.branch_point = stat.branch_point;
            // The record carries the given name; it is shown first. Without one, the generated title, else the
            // title the writer sent.
            row.given_title = stat.given_title.clone();
            row.given_by = stat.given_by.clone();
            row.given_at = stat.given_at.clone();
            if !row.given_title.is_empty() {
                row.title = row.given_title.clone();
            } else if !row.memory_title.is_empty() {
                row.title = row.memory_title.clone();
            } else if !stat.title.is_empty() {
                row.title = stat.title.clone();
            }
        });
        if changed.is_none() {
            self.put(compose(stat, None, &HashMap::new(), &HashMap::new(), None, false));
        }
    }

    /// After an intake: the row's counts and clocks from the session's `session_stats` row, and no other
    /// table read. Only a store whose table is not built yet is read from `raw`, as before it existed.
    pub async fn refresh_counts(&self, store: &Store, session: &str) -> Result<SessionRow, String> {
        let kept = match store.session_stats_exists().await {
            Ok(true) => store.session_stat(session).await.map_err(|e| e.to_string())?,
            _ => None,
        };
        let stat = match kept {
            Some(st) => st,
            None => raw_stat(store, session).await?,
        };
        self.apply_stat(&stat);
        self.get(session).ok_or_else(|| format!("{session} is not in the list"))
    }

    /// After a narrate: the session's newest run recounted — its distinct beats, the last `raw.seq` they
    /// cover, its tiles per rank — and no other run. Older runs stay in the row by id, uncounted.
    pub async fn refresh_run(&self, store: &Store, session: &str) -> Result<SessionRow, String> {
        self.refresh_run_with_resilience(store, session, false).await
    }

    /// Like [`SessionIndex::refresh_run`], with resilience visibility and `NarrationExtent::span()`.
    pub async fn refresh_run_with_resilience(
        &self,
        store: &Store,
        session: &str,
        mem_resilience: bool,
    ) -> Result<SessionRow, String> {
        if self.get(session).is_none() {
            self.refresh_counts(store, session).await?;
        }
        let vis = if mem_resilience { store::Visibility::IncludePlaced } else { store::Visibility::ReadyOnly };
        let runs = store.runs_for_session(session).await.map_err(|e| e.to_string())?;
        let (beats, beats_present, narrated_to, infos) = match runs.first() {
            Some(newest) => {
                let ranks = store.ranks_of_run_with_visibility(&newest.run_id, vis).await.map_err(|e| e.to_string())?;
                let extent = store.narration_extent_with_visibility(session, vis).await.map_err(|e| e.to_string())?;
                let beats = if mem_resilience { extent.span() } else { extent.positions };
                let beats_present = if mem_resilience { Some(extent.positions) } else { None };
                let last = extent.narrated_to;
                let infos: Vec<RunInfo> = runs
                    .iter()
                    .enumerate()
                    .map(|(i, r)| RunInfo {
                        run_id: r.run_id.clone(),
                        created: r.created.clone(),
                        narration_fp: r.narration_fp.clone(),
                        beats: if i == 0 { beats } else { 0 },
                        ranks: if i == 0 {
                            ranks.iter().map(|(rank, count)| RankCount { rank: *rank, count: *count }).collect()
                        } else {
                            Vec::new()
                        },
                    })
                    .collect();
                (beats, beats_present, last, infos)
            }
            None => (0, if mem_resilience { Some(0) } else { None }, -1, Vec::new()),
        };
        self.update(session, |row| {
            row.beats = beats;
            row.beats_present = beats_present;
            row.narrated_to = narrated_to;
            row.runs = infos;
        })
        .ok_or_else(|| format!("{session} is not in the list"))
    }

    /// After a summarize: the row's title and sentence from `session_summary`, and no other table read.
    pub async fn refresh_summary(&self, store: &Store, session: &str) -> Result<SessionRow, String> {
        let summary = store.session_summary(session).await.map_err(|e| e.to_string())?;
        self.update(session, |row| {
            if let Some(s) = &summary {
                if !s.title.is_empty() {
                    row.memory_title = s.title.clone();
                    // A given name stays shown over the generated title.
                    if row.given_title.is_empty() {
                        row.title = s.title.clone();
                    }
                }
                row.sentence = s.sentence.clone();
            }
        })
        .ok_or_else(|| format!("{session} is not in the list"))
    }

    /// Sessions whose `raw` rows run past the last beat of their newest narration (`/health`).
    ///
    /// Excluded non-conversation classes (sub-agents, `side-file`, `superseded`, `nothing-said`,
    /// `sdk-run`, etc. — matching `inputs/tools/decisions.toml`) are not counted: they are
    /// deliberately never distilled, so counting them made this number permanently red with
    /// binary/text side-files (`.png`, `.txt`, `.md`) and sub-agent threads.
    pub fn behind(&self) -> Vec<(String, usize, i64)> {
        self.rows
            .read()
            .unwrap()
            .iter()
            .filter(|r| !r.is_excluded())
            .filter(|r| r.messages as i64 > r.narrated_to + 1)
            .map(|r| (r.session.clone(), r.messages, r.narrated_to))
            .collect()
    }

    /// The sessions a catch-up poke should distil: **distilled before, and since fallen behind.**
    ///
    /// Excluded classes (sub-agents, side-files, etc.) are never poked: they are deliberately not
    /// distilled, so a narration queued for one would be paid work nobody asked for.
    ///
    /// `narrated_to` is -1 for a session with no run, so `>= 0` is exactly "has been distilled
    /// before". A session that has never been distilled at all is left alone on purpose: the behind
    /// list is mostly old rollouts, one-off builder runs and small sub-agent transcripts, and
    /// whether those belong in the tree is the owner's decision, not a fault for this job to fix.
    ///
    /// The furthest behind come first, and at most `cap` of them, because each one is a paid call.
    pub fn behind_distilled(&self, cap: usize) -> Vec<String> {
        let mut behind: Vec<(String, i64)> = self
            .rows
            .read()
            .unwrap()
            .iter()
            .filter(|r| !r.is_excluded() && r.narrated_to >= 0 && r.messages as i64 > r.narrated_to + 1)
            .map(|r| (r.session.clone(), r.messages as i64 - r.narrated_to))
            .collect();
        behind.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        behind.into_iter().take(cap).map(|(s, _)| s).collect()
    }

    /// The weekly sweep's arc: **every** distilled session, in id order, starting after `after` and
    /// wrapping round at the end, at most `cap` of them.
    ///
    /// `narrated_to >= 0` is "has been distilled", as it is for the catch-up poke; an excluded
    /// session is never distilled, so it is never swept either. A session that has never been
    /// distilled has no beats for the reader to read.
    ///
    /// The list is the whole circuit, not the sessions that moved — that is the point of the weekly
    /// pass, and it is affordable because the reader skips a session it has already read. `after` is
    /// how the circuit turns: with a cap smaller than the store, a sweep that always started at the
    /// first session would read the same head every week and never reach the tail.
    pub fn distilled_after(&self, after: &str, cap: usize) -> Vec<String> {
        let mut ids: Vec<String> = self
            .rows
            .read()
            .unwrap()
            .iter()
            .filter(|r| !r.is_excluded() && r.narrated_to >= 0)
            .map(|r| r.session.clone())
            .collect();
        ids.sort();
        let split = ids.partition_point(|s| s.as_str() <= after);
        ids[split..].iter().chain(ids[..split].iter()).take(cap).cloned().collect()
    }
}

#[cfg(test)]
mod poke_tests {
    use super::*;

    fn row(session: &str, messages: usize, narrated_to: i64) -> SessionRow {
        SessionRow { session: session.into(), messages, narrated_to, ..Default::default() }
    }

    fn index(rows: Vec<SessionRow>) -> SessionIndex {
        let ix = SessionIndex::new();
        *ix.rows.write().unwrap() = rows;
        ix
    }

    #[test]
    fn the_poke_takes_sessions_that_fell_behind_and_never_ones_that_were_never_distilled() {
        let ix = index(vec![
            row("distilled-and-behind", 100, 90),   // the stuck case: poke it
            row("never-distilled", 9_000, -1),      // an old rollout: leave it alone
            row("up-to-date", 100, 99),             // nothing to do
        ]);
        assert_eq!(ix.behind_distilled(10), vec!["distilled-and-behind".to_string()]);
    }

    #[test]
    fn a_sub_agent_thread_is_neither_counted_behind_nor_poked() {
        let mut sub = row("a-sub-agent-thread", 500, 40);
        sub.is_subagent = true;
        let ix = index(vec![sub, row("a-real-session", 100, 90)]);
        let behind: Vec<String> = ix.behind().into_iter().map(|(s, _, _)| s).collect();
        assert_eq!(behind, vec!["a-real-session".to_string()], "a sub-agent thread is not outstanding work");
        assert_eq!(
            ix.behind_distilled(10),
            vec!["a-real-session".to_string()],
            "and it is never poked, however far behind it looks"
        );
    }

    #[test]
    fn excluded_non_conversation_kinds_are_never_counted_behind_poked_or_swept() {
        let with_kind = |session: &str, kind: &str, messages: usize, narrated_to: i64| {
            let mut r = row(session, messages, narrated_to);
            r.kind = kind.into();
            r
        };
        let ix = index(vec![
            with_kind("proj__s1__tool-results__shot.png", "side-file", 1, -1),
            with_kind("proj__memory__MEMORY.md", "side-file", 1, -1),
            with_kind("proj__s1__superseded__0-10", "superseded", 11, 5),
            with_kind("proj__empty", "nothing-said", 2, -1),
            with_kind("proj__sdk", "sdk-run", 50, 20),
            with_kind("proj__sub", "sub-agent", 30, 10),
            with_kind("proj__compaction", "compaction", 10, -1),
            with_kind("proj__sideq", "side-question", 10, -1),
            with_kind("proj__wf", "workflow", 10, -1),
            with_kind("proj__spawned", "spawned-thread", 10, -1),
            with_kind("real-conv", "conversation", 100, 90),
            with_kind("legacy-unlabelled", "", 50, -1),
        ]);
        let behind: Vec<String> = ix.behind().into_iter().map(|(s, _, _)| s).collect();
        assert_eq!(behind, vec!["real-conv".to_string(), "legacy-unlabelled".to_string()]);
        assert_eq!(ix.behind_distilled(10), vec!["real-conv".to_string()]);
        assert_eq!(ix.distilled_after("", 10), vec!["real-conv".to_string()]);
    }

    #[test]
    fn the_poke_takes_the_furthest_behind_first_and_stops_at_the_cap() {
        let ix = index(vec![
            row("behind-by-2", 100, 98),
            row("behind-by-500", 1_000, 500),
            row("behind-by-50", 100, 50),
            row("never-distilled", 100_000, -1),
        ]);
        assert_eq!(
            ix.behind_distilled(2),
            vec!["behind-by-500".to_string(), "behind-by-50".to_string()],
            "furthest behind first, and only as many as the cap allows"
        );
        assert!(ix.behind_distilled(0).is_empty(), "a cap of none pokes nothing");
        assert_eq!(ix.behind_distilled(99).len(), 3, "and never the one with no run");
    }

    #[test]
    fn the_weekly_arc_takes_every_distilled_session_and_turns_the_circuit() {
        let mut sub = row("sub", 100, 90);
        sub.is_subagent = true;
        let ix = index(vec![
            row("d", 100, 99),          // up to date, and still swept: the weekly is not the poke
            row("b", 100, 90),
            row("a", 100, 99),
            row("never-distilled", 500, -1),
            sub,
        ]);

        // The whole circuit, in id order, when the cap is bigger than the store.
        assert_eq!(
            ix.distilled_after("", 99),
            vec!["a".to_string(), "b".to_string(), "d".to_string()],
            "every distilled session, and neither the undistilled one nor the sub-agent thread"
        );

        // A cap smaller than the store takes an arc, and the next arc starts after it and wraps.
        assert_eq!(ix.distilled_after("", 2), vec!["a".to_string(), "b".to_string()]);
        assert_eq!(ix.distilled_after("b", 2), vec!["d".to_string(), "a".to_string()], "it wraps");
        assert!(ix.distilled_after("", 0).is_empty(), "a cap of none sweeps nothing");

        // A cursor naming a session that has since gone leaves the circuit where it was.
        assert_eq!(ix.distilled_after("c", 1), vec!["d".to_string()]);
    }
}

/// A session's counts and clocks read from `raw`: only for a store whose `session_stats` is not built.
async fn raw_stat(store: &Store, session: &str) -> Result<store::RawSessionStat, String> {
    let messages = store.raw_count(session).await.map_err(|e| e.to_string())?;
    let page = store.raw_page(session, 0, 1).await.map_err(|e| e.to_string())?;
    let last = if messages > 0 {
        store.raw_page(session, messages.saturating_sub(1), 1).await.map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    let head = page.first();
    Ok(store::RawSessionStat {
        session: session.to_string(),
        source: head.map(|r| r.source.clone()).unwrap_or_default(),
        title: head.map(|r| r.title.clone()).unwrap_or_default(),
        created: head.map(|r| r.created.clone()).unwrap_or_default(),
        first_ts: head.map(|r| r.ts.clone()).unwrap_or_default(),
        last_ts: last.first().map(|r| r.ts.clone()).unwrap_or_default(),
        messages,
        is_subagent: head.map(|r| r.is_subagent).unwrap_or(false),
        ..Default::default()
    })
}

/// The title a conversation shows: the name a person gave it, else the generated title, else the title its
/// writer sent, else the readable tail of its id.
pub fn shown_title(given: &str, memory: &str, posted: &str, session: &str) -> String {
    [given, memory, posted]
        .into_iter()
        .find(|t| !t.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| SessionRow::fallback_title(session))
}

fn compose(
    stat: &store::RawSessionStat,
    runs: Option<&Vec<&store::DigestRunRow>>,
    beats: &HashMap<String, store::NarrationExtent>,
    tiles: &HashMap<(String, i64), usize>,
    summary: Option<&store::SessionSummaryRow>,
    mem_resilience: bool,
) -> SessionRow {
    let mut run_infos: Vec<RunInfo> = Vec::new();
    let mut beats_present: Option<usize> = None;
    if let Some(rs) = runs {
        let mut rs: Vec<&store::DigestRunRow> = rs.to_vec();
        rs.sort_by(|a, b| b.created.cmp(&a.created));
        // The newest run is counted; older runs are listed by id, uncounted.
        for (i, r) in rs.into_iter().enumerate() {
            let ext = beats.get(&r.session);
            let n = if i > 0 {
                0
            } else if mem_resilience {
                beats_present = Some(ext.map(|e| e.positions).unwrap_or(0));
                ext.map(|e| e.span()).unwrap_or(0)
            } else {
                ext.map(|e| e.positions).unwrap_or(0)
            };
            let mut ranks: Vec<RankCount> = if i > 0 {
                Vec::new()
            } else {
                tiles
                    .iter()
                    .filter(|((run, _), _)| run == &r.run_id)
                    .map(|((_, rank), count)| RankCount { rank: *rank, count: *count })
                    .collect()
            };
            ranks.sort_by_key(|r| r.rank);
            run_infos.push(RunInfo {
                run_id: r.run_id.clone(),
                created: r.created.clone(),
                narration_fp: r.narration_fp.clone(),
                beats: n,
                ranks,
            });
        }
    }
    let narrated_to = if run_infos.is_empty() {
        -1
    } else {
        beats.get(&stat.session).map(|e| e.narrated_to).unwrap_or(-1)
    };

    let memory_title = summary.map(|s| s.title.clone()).unwrap_or_default();
    SessionRow {
        session: stat.session.clone(),
        source: stat.source.clone(),
        title: shown_title(&stat.given_title, &memory_title, &stat.title, &stat.session),
        given_title: stat.given_title.clone(),
        given_by: stat.given_by.clone(),
        given_at: stat.given_at.clone(),
        memory_title,
        sentence: summary.map(|s| s.sentence.clone()).unwrap_or_default(),
        created: stat.created.clone(),
        first_ts: stat.first_ts.clone(),
        last_ts: if stat.last_ts.is_empty() { stat.created.clone() } else { stat.last_ts.clone() },
        messages: stat.messages,
        beats: run_infos.first().map(|r| r.beats).unwrap_or(0),
        beats_present,
        runs: run_infos,
        last_received: String::new(),
        narrated_to,
        is_subagent: stat.is_subagent,
        kind: stat.kind.clone(),
        origin: stat.origin.clone(),
        branch_point: stat.branch_point,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_with_no_title_falls_back_to_its_readable_tail() {
        assert_eq!(
            SessionRow::fallback_title("-home-user-demo__00000000-0000-4000-8000-000000000001"),
            "00000000-0000-4000-8000-000000000001"
        );
        assert_eq!(SessionRow::fallback_title("plain"), "plain");
    }

    #[test]
    fn the_shown_title_is_the_given_name_then_the_memorys_then_the_writers_then_the_id() {
        assert_eq!(shown_title("Mine", "Memory's", "Posted", "p__x"), "Mine");
        assert_eq!(shown_title("", "Memory's", "Posted", "p__x"), "Memory's");
        assert_eq!(shown_title("", "", "Posted", "p__x"), "Posted");
        assert_eq!(shown_title("", "", "", "p__x"), "x");
    }

    #[test]
    fn a_given_name_shows_after_the_save_and_stays_through_later_title_jobs() {
        let idx = SessionIndex::new();
        let mut st = store::RawSessionStat { session: "s".into(), title: "Posted".into(), messages: 4, ..Default::default() };
        idx.apply_stat(&st);
        assert_eq!(idx.get("s").unwrap().title, "Posted");
        // a title job lands: the memory's title shows while nothing is named
        idx.update("s", |row| row.memory_title = "Memory's".into());
        st.messages = 6;
        idx.apply_stat(&st);
        assert_eq!(idx.get("s").unwrap().title, "Memory's", "the memory's title beats the writer's");
        // the save writes a name: it shows, and the memory's title is kept beside it
        st.given_title = "Mine".into();
        st.given_by = "pioneer-chat".into();
        idx.apply_stat(&st);
        let row = idx.get("s").unwrap();
        assert_eq!((row.title.as_str(), row.memory_title.as_str(), row.given_by.as_str()), ("Mine", "Memory's", "pioneer-chat"));
        // a later save of messages, from a record that keeps the name, still shows it
        st.messages = 9;
        idx.apply_stat(&st);
        assert_eq!(idx.get("s").unwrap().title, "Mine");
    }

    #[test]
    fn the_index_sorts_newest_last_ts_first_and_replaces_in_place() {
        let idx = SessionIndex::new();
        let mk = |s: &str, ts: &str| SessionRow {
            session: s.into(), title: s.into(), created: ts.into(), first_ts: ts.into(), last_ts: ts.into(),
            messages: 1, narrated_to: -1, ..Default::default()
        };
        idx.put(mk("a", "2026-01-01"));
        idx.put(mk("b", "2026-05-01"));
        assert_eq!(idx.all()[0].session, "b");
        idx.put(mk("a", "2026-09-01"));
        assert_eq!(idx.all().len(), 2);
        assert_eq!(idx.all()[0].session, "a");
    }

    #[test]
    fn gapped_session_exposes_span_in_beats_and_density_in_beats_present_when_resilient() {
        let stat = store::RawSessionStat { session: "gap-s".into(), messages: 20, ..Default::default() };
        let run = store::DigestRunRow {
            run_id: "r1".into(),
            session: "gap-s".into(),
            created: "2026-12-01T00:00:00Z".into(),
            narration_fp: "fp".into(),
            ..Default::default()
        };
        let runs = vec![&run];
        let ext = store::NarrationExtent { positions: 4, satisfied: 4, narrated_to: 15, max_seq: 4 };
        let beats = HashMap::from([("gap-s".to_string(), ext)]);
        let tiles = HashMap::new();

        let off = compose(&stat, Some(&runs), &beats, &tiles, None, false);
        assert_eq!(off.beats, 4);
        assert_eq!(off.beats_present, None);

        let on = compose(&stat, Some(&runs), &beats, &tiles, None, true);
        assert_eq!(on.beats, 5, "span covers max_seq + 1 across middle gap");
        assert_eq!(on.beats_present, Some(4));
        assert_eq!(on.runs[0].beats, 5);
    }
}
