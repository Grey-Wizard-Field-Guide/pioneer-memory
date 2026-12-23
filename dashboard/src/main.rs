//! The pipeline, animated.
//!
//! Not a table of numbers: the machine itself, with work visibly moving through it. A message lands
//! in the spool, becomes rows, is distilled, is summarised, is read into the space — and each of
//! those is a station on a track that lights up when something is passing through it.
//!
//! Two feeds, and the split matters:
//!
//!   * **`GET /queue`**, once at load — how deep each station's queue is right now, because a page
//!     that opens mid-cycle must not pretend the backlog is empty.
//!   * **`GET /events`**, for ever after — every job transition, pushed. Told, not polled. A job
//!     going `pending -> running -> done` fires a spark that crosses the station; the core spins;
//!     the counters move. Nothing asks on a timer, so a quiet hour is genuinely quiet and a
//!     maintenance run is visibly a burst.

use dioxus::prelude::*;
use futures_util::StreamExt;
use serde::Deserialize;

const BASE: &str = "";

fn main() {
    dioxus::launch(App);
}

fn wants_live() -> bool {
    let Some(w) = web_sys::window() else { return true };
    let Ok(search) = w.location().search() else { return true };
    !search.contains("live=0")
}

/// The stations, in the order a message passes through them. `read` and `read_batch` share one:
/// the batch IS the read now, one process for the whole list.
const TRACK: [(&str, &str, &str); 5] = [
    ("intake", "INTAKE", "the spool becomes rows"),
    ("narrate", "DISTILL", "a beat per exchange, tiles above"),
    ("summarize", "SUMMARISE", "one paragraph per session"),
    ("read_batch", "READ", "text becomes points and edges"),
    ("optimize", "UPKEEP", "merge · index · free"),
];

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Stage {
    stage: String,
    #[serde(default)] pending: u64,
    #[serde(default)] running: u64,
    #[serde(default)] failed: u64,
    #[serde(default)] paused: bool,
}

#[derive(Deserialize, Clone, Debug, Default)]
struct QueueBody {
    #[serde(default)] stages: Vec<Stage>,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct JobEvent {
    #[serde(default)] job: String,
    #[serde(default)] stage: String,
    #[serde(default)] status: String,
    #[serde(default)] session: String,
    #[serde(default)] table: String,
    #[serde(default)] detail: String,
    #[serde(default)] at: String,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Totals {
    #[serde(default)] bytes: u64,
    #[serde(default)] rows: u64,
    #[serde(default)] files: u64,
    #[serde(default)] fragments_over_threshold: u64,
    #[serde(default)] unindexed_rows: u64,
    #[serde(default)] files_live: u64,
    #[serde(default)] files_seen: u64,
    #[serde(default)] last_cycle_s: u64,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Source {
    #[serde(default)] source: String,
    #[serde(default)] sessions: u64,
    #[serde(default)] messages: u64,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Corpus {
    #[serde(default)] sources: Vec<Source>,
    #[serde(default)] sessions: u64,
    #[serde(default)] messages: u64,
    #[serde(default)] distilled_sessions: u64,
    #[serde(default)] points: u64,
    #[serde(default)] edges: u64,
    #[serde(default)] blocks: u64,
    #[serde(default)] policy: Policy,
}

/// Every session placed against `decisions.toml`. The page shows all of it — what we distil, what we
/// excluded and why, and what is still unclassified — so the summary ratio never hides excluded
/// sessions as undone work.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Policy {
    #[serde(default)] classes: Vec<PolicyClass>,
    #[serde(default)] coverage: Coverage,
    #[serde(default)] against_decision: Vec<Against>,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Coverage {
    #[serde(default)] eligible: u64,
    #[serde(default)] distilled: u64,
    #[serde(default)] remaining: u64,
    #[serde(default)] pct: f64,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct PolicyClass {
    #[serde(default)] name: String,
    #[serde(default)] verdict: String,
    #[serde(default)] reason: String,
    #[serde(default)] summary: String,
    #[serde(default)] sessions: u64,
    #[serde(default)] distilled: u64,
    #[serde(default)] remaining: u64,
    #[serde(default)] bands: Vec<Band>,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Band {
    #[serde(default)] from: u64,
    #[serde(default)] to: Option<u64>,
    #[serde(default)] distilled: u64,
    #[serde(default)] remaining: u64,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Against {
    #[serde(default)] class: String,
    #[serde(default)] sessions: u64,
    #[serde(default)] note: String,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Previous {
    #[serde(default)] at: String,
    #[serde(default)] bytes: u64,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct TableRow {
    table: String,
    #[serde(default)] fragments: i64,
    #[serde(default = "eight")] compact_at: i64,
}
fn eight() -> i64 { 8 }

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct Health {
    #[serde(default)] at: String,
    #[serde(default)] bucket: String,
    #[serde(default)] totals: Totals,
    #[serde(default)] tables: Vec<TableRow>,
    #[serde(default)] previous: Previous,
    #[serde(default)] corpus: Corpus,
    #[serde(default)] cycles: Vec<CycleRec>,
}

/// One hourly cycle, only the part the board shows: what the batch read, and what it wrote.
///
/// Both, because either alone misleads. "76 runs" reads as work done when 75 of them had nothing to
/// do; "wrote nothing" reads as a dead stage when the stage is the one that builds the whole space
/// and simply had nothing new that hour. The station says both.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct CycleRec {
    #[serde(default)] at: String,
    #[serde(default)] runs: u64,
    #[serde(default)] phases: std::collections::HashMap<String, PhaseRec>,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
struct PhaseRec {
    #[serde(default)] writes: std::collections::HashMap<String, u64>,
}

/// One thing crossing a station, drawn as a spark.
#[derive(Clone, PartialEq)]
struct Spark {
    id: u64,
    lane: usize,
    label: String,
    done: bool,
}

#[derive(Clone, Default, PartialEq)]
struct Station {
    pending: u64,
    running: u64,
    done: u64,
    failed: u64,
    paused: bool,
    on: String,
    /// What the station did last cycle, in the unit that station actually works in. READ is one job
    /// however much it reads, so "0 queued / 1 done" said nothing about it while it re-read 76 runs
    /// an hour and wrote nothing. Empty for the stages where a job IS the unit.
    did: String,
}

fn gb(bytes: u64) -> String {
    let g = bytes as f64 / 1e9;
    if g >= 1.0 { format!("{g:.1} GB") } else { format!("{:.0} MB", bytes as f64 / 1e6) }
}

fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 { out.push(','); }
        out.push(c);
    }
    out.chars().rev().collect()
}

/// Which station a stage belongs to. `read` is deliberately absent: the per-session stage is retired
/// and its 804 leftover jobs will never run, so counting them behind the READ station showed a
/// backlog on a station that is idle.
fn lane_of(stage: &str) -> Option<usize> {
    TRACK.iter().position(|(k, _, _)| *k == stage)
}

/// The short name for what a job is working on: a table, or the tail of a session id.
fn subject(e: &JobEvent) -> String {
    if !e.table.is_empty() { return e.table.clone(); }
    if e.session.is_empty() { return String::new(); }
    let s: String = e.session.chars().rev().take(8).collect();
    s.chars().rev().collect()
}

#[component]
fn App() -> Element {
    let mut stations = use_signal(|| vec![Station::default(); TRACK.len()]);
    let mut sparks = use_signal(Vec::<Spark>::new);
    let mut log = use_signal(Vec::<JobEvent>::new);
    let mut health = use_signal(|| None as Option<Health>);
    let mut live = use_signal(|| false);
    let mut seq = use_signal(|| 0_u64);

    let load_health = move || async move {
        if let Ok(r) = gloo_net::http::Request::get(&format!("{BASE}/store/health")).send().await {
            if r.ok() {
                if let Ok(h) = r.json::<Health>().await {
                    // READ works in runs, not jobs: one job covers the whole batch, so the job
                    // counters say nothing about it. Take what the last cycle actually read.
                    if let (Some(i), Some(c)) = (lane_of("read_batch"), h.cycles.last()) {
                        let wrote = c.phases.get("read_batch")
                            .and_then(|p| p.writes.get("nodes")).copied().unwrap_or(0);
                        let runs = c.runs;
                        stations.with_mut(|st| {
                            st[i].did = format!(
                                "{} run{} read · {}",
                                thousands(runs), if runs == 1 { "" } else { "s" },
                                if wrote > 0 { format!("{} new points", thousands(wrote)) }
                                else { "nothing new".to_string() });
                        });
                    }
                    health.set(Some(h));
                }
            }
        }
    };

    // The depth of each queue when the page opens. Once — everything after this is the stream.
    use_future(move || async move {
        load_health().await;
        if let Ok(r) = gloo_net::http::Request::get(&format!("{BASE}/queue")).send().await {
            if let Ok(q) = r.json::<QueueBody>().await {
                stations.with_mut(|st| {
                    for s in &q.stages {
                        if let Some(i) = lane_of(&s.stage) {
                            st[i].pending += s.pending;
                            st[i].running += s.running;
                            st[i].failed += s.failed;
                            st[i].paused = st[i].paused || s.paused;
                        }
                    }
                });
            }
        }
    });

    use_future(move || async move {
        if !wants_live() { return; }
        let Ok(mut es) = gloo_net::eventsource::futures::EventSource::new(&format!("{BASE}/events"))
        else { return };
        let Ok(mut stream) = es.subscribe("job") else { return };
        live.set(true);
        while let Some(Ok((_, msg))) = stream.next().await {
            let Some(text) = msg.data().as_string() else { continue };
            let Ok(ev) = serde_json::from_str::<JobEvent>(&text) else { continue };

            if let Some(i) = lane_of(&ev.stage) {
                stations.with_mut(|st| {
                    let s = &mut st[i];
                    match ev.status.as_str() {
                        "pending" => s.pending += 1,
                        "running" => {
                            s.pending = s.pending.saturating_sub(1);
                            s.running += 1;
                            s.on = subject(&ev);
                        }
                        "done" => {
                            s.running = s.running.saturating_sub(1);
                            s.done += 1;
                            if s.running == 0 { s.on.clear(); }
                        }
                        "failed" => {
                            s.running = s.running.saturating_sub(1);
                            s.failed += 1;
                            if s.running == 0 { s.on.clear(); }
                        }
                        _ => {}
                    }
                });
                // Keyed by a rising id so each spark is a fresh element and its animation runs.
                if ev.status == "running" || ev.status == "done" {
                    let id = seq() + 1;
                    seq.set(id);
                    sparks.with_mut(|v| {
                        v.push(Spark { id, lane: i, label: subject(&ev), done: ev.status == "done" });
                        if v.len() > 24 { v.remove(0); }
                    });
                }
            }

            let finished_upkeep = ev.stage == "optimize" && ev.status == "done";
            log.with_mut(|v| { v.insert(0, ev); v.truncate(40); });
            if finished_upkeep { load_health().await; }
        }
        live.set(false);
    });

    let busy = stations().iter().any(|s| s.running > 0);

    rsx! {
        style { {STYLE} }
        div { class: if busy { "wrap busy" } else { "wrap" },
            Banner { health: health(), live: live(), busy }
            Machine { stations: stations(), sparks: sparks() }
            CorpusPanel { health: health() }
            DecisionsPanel { health: health() }
            Ticker { log: log(), live: live(), busy }
        }
    }
}

#[component]
fn Banner(health: Option<Health>, live: bool, busy: bool) -> Element {
    let h = health.unwrap_or_default();
    let worst = h.tables.iter().filter(|t| t.fragments >= t.compact_at).max_by_key(|t| t.fragments);
    let state = if busy { "WORKING" } else if live { "IDLE" } else { "NO STREAM" };
    rsx! {
        header { class: "banner",
            div { class: "logo",
                div { class: "big", "DREAMING TREE" }
                div { class: "small", "the pipeline · " span { class: "bkt", "{h.bucket}" } }
            }
            div { class: if busy { "state running" } else { "state idle" },
                span { class: if live { "beat on" } else { "beat off" } }
                "{state}"
            }
            div { class: "meters",
                div { class: "meter",
                    div { class: "mv", "{gb(h.totals.bytes)}" }
                    div { class: "ml", "store" }
                }
                div { class: "meter",
                    div { class: "mv", "{thousands(h.totals.rows)}" }
                    div { class: "ml", "rows" }
                }
                if let Some(t) = worst {
                    div { class: "meter alarm",
                        div { class: "mv", "{t.table}" }
                        div { class: "ml", "{thousands(t.fragments.max(0) as u64)} fragments" }
                    }
                }
            }
        }
    }
}

#[component]
fn Machine(stations: Vec<Station>, sparks: Vec<Spark>) -> Element {
    rsx! {
        section { class: "machine",
            div { class: "rail" }
            div { class: "stations",
                for (i, (key, name, blurb)) in TRACK.iter().enumerate() {
                    StationCell {
                        key: "{key}",
                        name: name.to_string(),
                        blurb: blurb.to_string(),
                        st: stations.get(i).cloned().unwrap_or_default(),
                        sparks: sparks.iter().filter(|s| s.lane == i).cloned().collect::<Vec<_>>(),
                        last: i + 1 == TRACK.len(),
                    }
                }
            }
        }
    }
}

#[component]
fn StationCell(name: String, blurb: String, st: Station, sparks: Vec<Spark>, last: bool) -> Element {
    let working = st.running > 0;
    let cls = if working { "cell working" }
        else if st.pending > 0 { "cell waiting" }
        else if st.paused { "cell paused" }
        else { "cell" };
    let pips = st.pending.min(24);
    rsx! {
        div { class: "{cls}",
            // The backlog, as a stack you can see the size of without reading a number.
            div { class: "pips",
                for p in 0..pips {
                    i { class: "pip", style: "animation-delay:{p as f64 * 0.05}s" }
                }
                if st.pending > 24 { span { class: "more", "+{st.pending - 24}" } }
            }
            div { class: "core",
                div { class: "ring" }
                div { class: "hub", "{st.running}" }
                for s in sparks {
                    div { key: "{s.id}", class: if s.done { "spark out" } else { "spark in" }, "{s.label}" }
                }
            }
            div { class: "sname", "{name}" }
            div { class: "sblurb", "{blurb}" }
            div { class: "scount",
                if st.did.is_empty() {
                    span { class: "q", "{st.pending} queued" }
                    span { class: "d", "{st.done} done" }
                } else {
                    span { class: "d", "{st.did}" }
                }
                if st.failed > 0 { span { class: "f", "{st.failed} failed" } }
            }
            if !st.on.is_empty() {
                div { class: "son", "{st.on}" }
            } else if st.paused {
                div { class: "soff", "paused between cycles" }
            }
            if !last { div { class: "arrow", "▶" } }
        }
    }
}


/// What the memory holds. Everything else this page could show is plumbing; this is the corpus.
///
/// The centrepiece is where the conversations come from, together with how many eligible sessions
/// have been distilled.
#[component]
fn CorpusPanel(health: Option<Health>) -> Element {
    let Some(h) = health else { return rsx! {} };
    let c = &h.corpus;
    if c.sessions == 0 { return rsx! {}; }

    let biggest = c.sources.iter().map(|s| s.sessions).max().unwrap_or(1).max(1);
    // Against the classes decisions.toml marks `distil` — NOT against every row in the store. The
    // old ratio counted 4,144 excluded agent transcripts as work left undone.
    let cov = &c.policy.coverage;
    let done_pct = if cov.eligible > 0 { cov.pct } else { 0.0 };

    rsx! {
        section { class: "corpus",
            div { class: "sources",
                div { class: "chead", "where the conversations come from"
                    span { class: "cnote", "{thousands(c.sessions)} sessions · {thousands(c.messages)} messages" }
                }
                for s in c.sources.iter() {
                    div { class: "srow",
                        div { class: "sname2", "{s.source}" }
                        div { class: "strack",
                            div {
                                class: "sfill",
                                style: "width:{(100.0 * s.sessions as f64 / biggest as f64).round()}%",
                            }
                        }
                        div { class: "scount2", "{thousands(s.sessions)}" }
                        div { class: "smsg", "{thousands(s.messages)} messages" }
                    }
                }
            }
            div { class: "facts",
                Fact {
                    label: "distilled".to_string(),
                    value: format!("{:.0}%", done_pct),
                    note: format!("{} of the {} sessions we decided to distil; {} to go. What we \
                                   decided NOT to distil is counted below, not here",
                                  thousands(cov.distilled), thousands(cov.eligible),
                                  thousands(cov.remaining)),
                    frac: done_pct / 100.0,
                    tone: (if done_pct < 75.0 { "warn" } else { "ok" }).to_string(),
                }
                Fact {
                    label: "the space".to_string(),
                    value: thousands(c.points),
                    note: format!("things the reader has named — goals, concepts, constraints, rules, \
                                   findings, features — joined by {} edges", thousands(c.edges)),
                    frac: 0.0,
                    tone: "ok".to_string(),
                }
                Fact {
                    label: "summaries".to_string(),
                    value: thousands(c.blocks),
                    note: "beats and tiles: one per exchange, and the pyramid of tiles above them"
                        .to_string(),
                    frac: 0.0,
                    tone: "ok".to_string(),
                }
            }
        }
    }
}

/// What the memory has DECIDED about each conversation.
///
/// Two rules this panel is built on, both learned by getting it wrong:
///
/// **The bar shows a class against ITSELF.** It used to scale every class to the widest one, which
/// was the excluded 4,190 — so the thing we decided not to do was the biggest object on the page and
/// the progress that matters was squeezed into a third of it. The number that matters is the share of
/// what we decided TO distil, so that is the bar, full width, per class.
///
/// **An excluded class has no progress.** It is a settled quantity, so it gets a count and one line,
/// not a track with a fill implying work outstanding. Still shown, though — never filtered out. A
/// figure that hides what it excluded is the figure this replaced.
#[component]
fn DecisionsPanel(health: Option<Health>) -> Element {
    let Some(h) = health else { return rsx! {} };
    let pol = &h.corpus.policy;
    if pol.classes.is_empty() { return rsx! {}; }

    rsx! {
        section { class: "decisions",
            div { class: "chead", "what gets distilled, and what does not"
                span { class: "cnote", "decisions.toml · every session is in exactly one class" }
            }
            for c in pol.classes.iter() {
                if c.verdict == "distil" {
                    {
                        let pct = 100.0 * c.distilled as f64 / (c.sessions.max(1)) as f64;
                        rsx! {
                            div { class: "dclass distil",
                                div { class: "drow",
                                    span { class: "dverdict distil", "{c.verdict}" }
                                    span { class: "dname", "{c.name}" }
                                    div { class: "dtrack",
                                        div { class: "dfill done", style: "width:{pct.round()}%" }
                                    }
                                    span { class: "dpct", "{pct:.0}%" }
                                    span { class: "dcount", "{thousands(c.distilled)}/{thousands(c.sessions)}" }
                                }
                                div { class: "dreason", "{c.summary}" }
                                if !c.bands.is_empty() {
                                    div { class: "dbands",
                                        for b in c.bands.iter().filter(|b| b.distilled + b.remaining > 0) {
                                            div { class: "dband",
                                                span { class: "bspan",
                                                    {match b.to { Some(t) => format!("{}–{}", b.from, t),
                                                                  None => format!("{}+", b.from) }}
                                                }
                                                span { class: "bdone", "{thousands(b.distilled)} done" }
                                                span {
                                                    class: if b.remaining > 0 { "bleft warn" } else { "bleft" },
                                                    "{thousands(b.remaining)} left"
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    div { class: "dclass quiet",
                        div { class: "qrow",
                            span { class: "dverdict {c.verdict}", "{c.verdict}" }
                            span { class: "dname", "{c.name}" }
                            span { class: "qsummary", "{c.summary}" }
                            span { class: "dcount", "{thousands(c.sessions)}" }
                        }
                    }
                }
            }
            for a in pol.against_decision.iter() {
                div { class: "dconflict",
                    span { class: "dverdict conflict", "conflict" }
                    "{a.note}"
                }
            }
        }
    }
}

#[component]
fn Fact(label: String, value: String, note: String, frac: f64, tone: String) -> Element {
    let pct = (frac * 100.0).round() as i64;
    rsx! {
        div { class: "fact {tone}",
            div { class: "flabel", "{label}" }
            div { class: "fvalue", "{value}" }
            if frac > 0.0 {
                div { class: "ftrack", div { class: "ffill {tone}", style: "width:{pct}%" } }
            }
            div { class: "fnote2", "{note}" }
        }
    }
}

#[component]
fn Ticker(log: Vec<JobEvent>, live: bool, busy: bool) -> Element {
    let note = if !live { "the stream is closed" }
        else if busy { "" }
        else { "nothing runs between cycles — the next one is on the hour" };
    rsx! {
        section { class: "ticker",
            div { class: "thead",
                span { class: if live { "beat on" } else { "beat off" } }
                "activity"
                span { class: "tnote", "{note}" }
            }
            div { class: "tlines",
                for e in log {
                    div { class: "tl",
                        span { class: "tt", "{e.at.get(11..19).unwrap_or_default()}" }
                        span { class: "ts", "{e.stage}" }
                        span { class: "tst {e.status}", "{e.status}" }
                        span { class: "tw", "{subject(&e)}" }
                        span { class: "td", "{e.detail}" }
                    }
                }
            }
        }
    }
}

const STYLE: &str = r#"
*,*::before,*::after{box-sizing:border-box}
:root{
  --bg:#05070c; --panel:#0c1119; --line:#1a2233; --ink:#e9eef7; --dim:#76839a;
  --ok:#3ddc97; --warn:#ffc65c; --bad:#ff5d6c; --flow:#57b0ff;
}
html,body{margin:0;background:var(--bg);color:var(--ink);overflow-x:hidden;
  font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
body::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background:radial-gradient(ellipse at 50% 0%,rgba(87,176,255,.10),transparent 60%),
             repeating-linear-gradient(0deg,rgba(255,255,255,.02) 0 1px,transparent 1px 3px)}
.wrap{position:relative;z-index:1;max-width:1500px;margin:0 auto;padding:18px 18px 40px}

.banner{display:flex;align-items:center;gap:22px;flex-wrap:wrap;padding:14px 18px;
  border:1px solid var(--line);border-radius:14px;background:linear-gradient(180deg,#101726,#0a0e16)}
.logo .big{font-size:18px;font-weight:800;letter-spacing:.18em}
.logo .small{font-size:10.5px;color:var(--dim);letter-spacing:.1em;text-transform:uppercase;margin-top:3px}
.bkt{color:var(--flow);font-family:ui-monospace,Menlo,monospace;text-transform:none}
.state{font-size:12px;font-weight:800;letter-spacing:.16em;padding:6px 14px;border-radius:999px;
  border:1px solid var(--line)}
.state.running{color:var(--warn);border-color:var(--warn);box-shadow:0 0 22px rgba(255,198,92,.25)}
.state.idle{color:var(--dim)}
.beat{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px;vertical-align:middle}
.beat.on{background:var(--ok);box-shadow:0 0 10px var(--ok);animation:beat 1.6s infinite}
.beat.off{background:#3a4658}
@keyframes beat{0%,100%{opacity:1}50%{opacity:.3}}
.meters{display:flex;gap:24px;margin-left:auto}
.meter .mv{font-size:19px;font-weight:800;font-variant-numeric:tabular-nums}
.meter .ml{font-size:9.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.11em;margin-top:2px}
.meter.alarm .mv{color:var(--bad);font-family:ui-monospace,Menlo,monospace;font-size:15px}
.meter.alarm .ml{color:var(--bad)}

.machine{position:relative;margin-top:26px;padding:34px 0 10px}
.rail{position:absolute;left:4%;right:4%;top:106px;height:2px;
  background:linear-gradient(90deg,transparent,#22304a 8%,#22304a 92%,transparent)}
.wrap.busy .rail{background:linear-gradient(90deg,transparent,var(--flow) 8%,var(--flow) 92%,transparent);
  box-shadow:0 0 24px rgba(87,176,255,.45);animation:beat 2.2s infinite}
.stations{display:grid;grid-template-columns:repeat(5,1fr);position:relative}

.cell{position:relative;text-align:center;padding:0 10px}
.pips{height:24px;display:flex;gap:3px;justify-content:center;align-items:flex-end}
.pip{width:4px;height:12px;border-radius:2px;background:#22304a;display:block;animation:rise .5s ease both}
.cell.waiting .pip,.cell.working .pip{background:var(--flow);opacity:.8}
@keyframes rise{from{height:0;opacity:0}to{height:12px;opacity:1}}
.more{font-size:10px;color:var(--flow);margin-left:6px;align-self:center}

.core{position:relative;width:86px;height:86px;margin:8px auto 10px}
.ring{position:absolute;inset:0;border-radius:50%;border:2px solid #22304a}
.cell.working .ring{border-color:var(--warn);border-top-color:transparent;
  animation:spin 1.1s linear infinite;box-shadow:0 0 30px rgba(255,198,92,.35)}
.cell.paused .ring{border-style:dashed;border-color:#2a3446}
@keyframes spin{to{transform:rotate(360deg)}}
.hub{position:absolute;inset:16px;border-radius:50%;background:#0f1726;display:flex;
  align-items:center;justify-content:center;font-size:21px;font-weight:800;
  font-variant-numeric:tabular-nums;color:var(--dim)}
.cell.working .hub{color:var(--warn);background:#1a1710}

.spark{position:absolute;left:50%;top:50%;font-family:ui-monospace,Menlo,monospace;
  font-size:10px;white-space:nowrap;pointer-events:none}
.spark.in{color:var(--flow);animation:sparkin 1.1s ease-out forwards}
.spark.out{color:var(--ok);animation:sparkout 1.4s ease-out forwards}
@keyframes sparkin{0%{opacity:0;transform:translate(-210%,-50%) scale(.8)}
  35%{opacity:1}100%{opacity:0;transform:translate(-50%,-50%) scale(1)}}
@keyframes sparkout{0%{opacity:0;transform:translate(-50%,-50%)}
  25%{opacity:1}100%{opacity:0;transform:translate(110%,-50%) scale(.9)}}

.sname{font-size:12.5px;font-weight:800;letter-spacing:.14em}
.cell.working .sname{color:var(--warn)}
.sblurb{font-size:10px;color:var(--dim);margin-top:4px;min-height:26px}
.scount{font-size:10px;color:#5d6b82;display:flex;gap:10px;justify-content:center;margin-top:4px}
.scount .q{color:var(--flow)} .scount .d{color:var(--ok)} .scount .f{color:var(--bad)}
.son{margin-top:6px;font-family:ui-monospace,Menlo,monospace;font-size:10.5px;color:var(--warn);
  animation:beat 1.4s infinite}
.soff{margin-top:6px;font-size:10px;color:#44506a}
.arrow{position:absolute;right:-7px;top:98px;color:#22304a;font-size:13px}
.wrap.busy .arrow{color:var(--flow)}

.corpus{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:12px;margin-top:26px}
.sources{border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:14px 16px}
.chead{font-size:10px;letter-spacing:.13em;text-transform:uppercase;color:var(--dim);display:flex;gap:10px}
.cnote{margin-left:auto;text-transform:none;letter-spacing:0;color:#5d6b82}
.srow{display:grid;grid-template-columns:96px 1fr 60px 120px;align-items:center;gap:10px;margin-top:11px}
.sname2{font-family:ui-monospace,Menlo,monospace;font-size:11.5px;color:var(--ink)}
.strack{height:9px;border-radius:4px;background:#141d2b;overflow:hidden}
.sfill{height:100%;border-radius:4px;background:linear-gradient(90deg,var(--flow),#7ec8ff)}
.scount2{font-size:14px;font-weight:800;text-align:right;font-variant-numeric:tabular-nums}
.smsg{font-size:10px;color:#5d6b82;text-align:right}
.facts{display:grid;grid-template-rows:repeat(3,1fr);gap:12px}
/* the decisions panel: the decided work gets the room, the excluded gets a line — both are shown */
.decisions{border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:14px 16px;margin-top:12px}
.dclass{margin-top:13px;padding-top:12px;border-top:1px solid #16202e}
.dclass:first-of-type{border-top:0}
.drow{display:grid;grid-template-columns:78px 132px 1fr 52px 108px;align-items:center;gap:10px}
.qrow{display:grid;grid-template-columns:78px 132px 1fr 108px;align-items:center;gap:10px}
.dverdict{font-size:9px;letter-spacing:.11em;text-transform:uppercase;text-align:center;
  padding:3px 0;border-radius:4px;font-weight:800}
.dverdict.distil{background:#10331f;color:#6ee7a0;border:1px solid #1d5c38}
.dverdict.undecided{background:#3a2f10;color:#e8c46a;border:1px solid #6b5518}
.dverdict.exclude{background:#1d2431;color:#8798ad;border:1px solid #2c3a4d}
.dverdict.conflict{background:#3d1a1a;color:#ff9a9a;border:1px solid #6e2b2b}
.dname{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--ink)}
.dtrack{height:13px;border-radius:5px;background:#141d2b;overflow:hidden}
.dfill{height:100%}
.dfill.done{background:linear-gradient(90deg,#1d7a4c,#43d08a)}
.dpct{font-size:15px;font-weight:800;color:#43d08a;text-align:right;font-variant-numeric:tabular-nums}
.dcount{font-size:12.5px;font-weight:700;text-align:right;font-variant-numeric:tabular-nums;color:#8798ad}
.qsummary{font-size:11.5px;color:#7b8ba1}
.dreason{font-size:11.5px;line-height:1.55;color:#93a2b8;margin:7px 0 0 88px;max-width:96ch}
.dbands{margin:9px 0 2px 88px;display:flex;flex-wrap:wrap;gap:6px}
.dband{display:flex;gap:7px;align-items:baseline;font-size:10.5px;background:#111a26;
  border:1px solid #1c2735;border-radius:5px;padding:3px 8px;font-variant-numeric:tabular-nums}
.bspan{color:#6d7d93;font-family:ui-monospace,Menlo,monospace}
.bdone{color:#43d08a}
.bleft{color:#5d6b82}
.bleft.warn{color:#e8c46a}
.dconflict{margin-top:13px;padding-top:12px;border-top:1px solid #16202e;display:grid;
  grid-template-columns:78px 1fr;gap:10px;align-items:center;font-size:11.5px;color:#ffb0b0}
.fact{border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:11px 14px;
  position:relative;overflow:hidden;display:flex;flex-direction:column;justify-content:center}
.fact::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--ok)}
.fact.warn::before{background:var(--warn)}
.flabel{font-size:9.5px;letter-spacing:.13em;text-transform:uppercase;color:var(--dim)}
.fvalue{font-size:24px;font-weight:800;margin-top:3px;font-variant-numeric:tabular-nums;line-height:1}
.fact.warn .fvalue{color:var(--warn)}
.ftrack{height:5px;border-radius:3px;background:#141d2b;margin-top:7px;overflow:hidden}
.ffill{height:100%;border-radius:3px;background:var(--ok)} .ffill.warn{background:var(--warn)}
.fnote2{font-size:10px;color:#5d6b82;margin-top:6px;line-height:1.45}

.ticker{margin-top:22px;border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:12px 14px}
.thead{font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--dim);display:flex;gap:8px}
.tnote{margin-left:auto;text-transform:none;letter-spacing:0;color:#4e5a70}
.tlines{margin-top:9px;font-family:ui-monospace,Menlo,monospace;font-size:11.5px;max-height:260px;overflow:auto}
.tl{display:flex;gap:12px;padding:3px 0;border-bottom:1px solid #111827;align-items:baseline;
  animation:slidein .35s ease both}
@keyframes slidein{from{opacity:0;transform:translateX(-8px)}to{opacity:1;transform:none}}
.tt{color:#4e5a70} .ts{color:var(--flow);min-width:82px}
.tst{min-width:64px;font-weight:700}
.tst.pending{color:#5d6b82} .tst.running{color:var(--warn)}
.tst.done{color:var(--ok)} .tst.failed{color:var(--bad)}
.tw{color:var(--ink);min-width:110px}
.td{color:#4e5a70;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
"#;
