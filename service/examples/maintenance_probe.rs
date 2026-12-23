//! What one maintenance step costs, measured against the store copy (notes.md, turn 11).
//!
//!     cargo run --offline --release --example maintenance_probe -- verify-read <session>
//!     cargo run --offline --release --example maintenance_probe -- verify-read-from <session> <from> <to>
//!     cargo run --offline --release --example maintenance_probe -- refresh-counts|refresh-run <session>
//!     cargo run --offline --release --example maintenance_probe -- narrate <session> <state_dir> <stages_file>
//!
//! A separate process, never the running service: `refresh` is the step a finished job runs on the
//! session list, `verify-read` is the read the intake verify makes, `narrate` runs one narrate job on a
//! queue whose job list is private (no row of the shared `jobs` table is read or written).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use service::queue::EnqueueRequest;

const TABLES: [&str; 6] =
    ["raw", "session_stats", "digest_run", "narrative_summary", "session_cache", "session_summary"];

fn reads(s: &store::Store) -> String {
    TABLES
        .iter()
        .map(|t| format!("{t} {}", s.reads_of(t)))
        .collect::<Vec<_>>()
        .join(", ")
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = dofm::StoreConfig::from_env().expect("the spike's .env");
    let store = dofm::Store::open(&cfg).await.expect("the store copy must open");
    let session = args.get(1).cloned().unwrap_or_default();
    match args.first().map(String::as_str) {
        Some("verify-read") => {
            let t = Instant::now();
            let rows = store.raw_chain_rows(&session).await.expect("the read");
            println!(
                "verify-read (whole session) {session}: {} rows in {:.2} s; tables opened: {}",
                rows.len(),
                t.elapsed().as_secs_f64(),
                reads(&store)
            );
        }
        Some("verify-read-from") => {
            let (from, to): (usize, usize) = (args[2].parse().unwrap(), args[3].parse().unwrap());
            let t = Instant::now();
            let rows = store.raw_chain_rows_from(&session, from, to).await.expect("the read");
            println!(
                "verify-read (from a kept point) {session} [{from}, {to}): {} rows in {:.2} s; rows read {}; tables opened: {}",
                rows.len(),
                t.elapsed().as_secs_f64(),
                store.rows_read_of("raw"),
                reads(&store)
            );
        }
        Some("refresh-counts") | Some("refresh-run") => {
            let idx = service::sessions::SessionIndex::new();
            let t0 = Instant::now();
            // The list has the row before a job refreshes it; build it from session_stats first, uncounted.
            idx.apply_stat(&store.session_stat(&session).await.expect("the row").expect("a session_stats row"));
            let probe = store.with_session_stats_table(store.session_stats_table());
            let t = Instant::now();
            let row = if args[0] == "refresh-counts" {
                idx.refresh_counts(&probe, &session).await.expect("the refresh")
            } else {
                idx.refresh_run(&probe, &session).await.expect("the refresh")
            };
            println!(
                "{} {session}: {} runs listed, newest {} beats, narrated_to {}, messages {}, in {:.2} s (row seeded in {:.2} s); tables opened: {}",
                args[0],
                row.runs.len(),
                row.beats,
                row.narrated_to,
                row.messages,
                t.elapsed().as_secs_f64(),
                (t - t0).as_secs_f64(),
                reads(&probe)
            );
        }
        Some("narrate") => narrate(store, cfg.uri(), &session, &args[2], &args[3]).await,
        _ => eprintln!("usage: maintenance_probe verify-read <session> | verify-read-from <session> <from> <to> | refresh-counts|refresh-run <session> | narrate <session> <state> <stages>"),
    }
}

async fn narrate(store: store::Store, uri: String, session: &str, state: &str, stages: &str) {
    let spike = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let state = PathBuf::from(state);
    std::fs::create_dir_all(&state).expect("the probe's state folder");
    let c = service::config::Config {
        // a one-shot probe: the service's nightly timer has no place in it
        overrides: service::config::EnvOverrides::quiet(),
        sweep_max: service::config::DEFAULT_SWEEP_MAX,
        weekly_max: service::config::DEFAULT_WEEKLY_MAX,
        memory_builder: std::env::var("DT_MEMORY_BUILDER").unwrap_or_else(|_| service::config::DEFAULT_MEMORY_BUILDER.to_string()),
        port: 0,
        state_dir: state,
        stages_file: PathBuf::from(stages),
        web_dir: spike.join("gui/web"),
        roles_file: std::path::PathBuf::from("inputs/tools/llm-roles.toml"),
        embedding_type: "embedder".into(),
        worker_admin: None,
        flush_projects: false,
        index_cache_mb: store::CacheSizes::DEFAULT_INDEX_MB,
        metadata_cache_mb: store::CacheSizes::DEFAULT_METADATA_MB,
        buffer_cache_mb: store::CacheSizes::DEFAULT_BUFFER_MB,
        spike_dir: spike,
    };
    let embedder: Arc<dyn service::search::Embedder> =
        Arc::new(service::search::StubEmbedder { vector: vec![0.0; 4] });
    let app = service::build_parts_with(c, Some(store.clone()), uri, embedder, None)
        .await
        .expect("the probe's service");
    app.queue.spawn_scheduler();

    let before = store.runs_for_session(session).await.expect("runs").len();
    let job = app
        .queue
        .enqueue(EnqueueRequest { stage: "narrate".into(), session: session.into(), ..Default::default() })
        .await;
    let t = Instant::now();
    let done = loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let j = app.queue.job(&job.row.id).expect("the job");
        if j.row.status == "done" || j.row.status == "failed" {
            break j;
        }
        assert!(t.elapsed() < Duration::from_secs(900), "the narrate did not finish");
    };
    let after = store.runs_for_session(session).await.expect("runs").len();
    println!(
        "narrate {session}: {} in {:.1} s; runs before {before}, after {after}",
        done.row.status,
        t.elapsed().as_secs_f64()
    );
    let log = std::fs::read_to_string(app.cfg.job_log(&job.row.id)).unwrap_or_default();
    for line in log.lines().filter(|l| l.starts_with("[queue]") || l.starts_with("digest_forward")) {
        println!("  {line}");
    }
}
