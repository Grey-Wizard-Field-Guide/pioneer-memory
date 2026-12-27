//! What both integration layers need: a service built over a scratch state folder, and a client.
//!
//! Cargo compiles this module once per integration test binary, so a helper only one of them uses
//! reads as dead code in the other. It is not.
#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::Arc;

use service::config::Config;
use service::search::{Embedder, StubEmbedder, TaskTypeEmbedder};
use service::App;

/// The spike folder, from this crate's manifest.
pub fn spike_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// A configuration pointing at the spike folder, with its state in a scratch directory so a test
/// never touches the state the running service keeps.
pub fn test_config(state: &std::path::Path) -> Config {
    let spike = spike_dir();
    Config {
        port: 0,
        state_dir: state.to_path_buf(),
        stages_file: spike.join("stages.toml"),
        web_dir: spike.join("gui/web"),
        roles_file: std::path::PathBuf::from("inputs/tools/llm-roles.toml"),
        embedding_type: "embedder".into(),
        worker_admin: None,
        seaweedfs_master: None,
        flush_projects: false,
        index_cache_mb: store::CacheSizes::DEFAULT_INDEX_MB,
        metadata_cache_mb: store::CacheSizes::DEFAULT_METADATA_MB,
        buffer_cache_mb: store::CacheSizes::DEFAULT_BUFFER_MB,
        // Off: a test must never have the service's own timer enqueue a pass underneath it.
        overrides: service::config::EnvOverrides::quiet(),
        sweep_max: service::config::DEFAULT_SWEEP_MAX,
        weekly_max: service::config::DEFAULT_WEEKLY_MAX,
        memory_builder: service::config::DEFAULT_MEMORY_BUILDER.to_string(),
        mem_resilience: false,
        s3_assets: false,
        assets_bucket: None,
        spike_dir: spike,
    }
}

/// A service over the real store copy. Every caller carries `#[ignore]`.
pub async fn app_with_store(state: &std::path::Path) -> Arc<App> {
    let cfg = dofm::StoreConfig::from_env().expect("the spike's .env must be loaded for this test");
    let uri = cfg.uri();
    let store = dofm::Store::open(&cfg).await.expect("the store copy must open");
    // Read the task-type file's embedding section: tests name no model and no endpoint.
    let roles = std::env::var("DT_LLM_ROLES")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| spike_dir().join("inputs/tools/llm-roles.toml"));
    let embedder: Arc<dyn Embedder> =
        Arc::new(TaskTypeEmbedder::from_file(&roles, "embedder").expect("the task-type file binds [embedder]"));
    service::build_parts(test_config(state), Some(store), uri, embedder)
        .await
        .expect("the service must build")
}

/// A service over the real store copy whose stages come from a file the test wrote, so a stage can
/// be a stand-in that sleeps instead of the real tool. Every caller carries `#[ignore]`.
pub async fn app_with_store_and_stages(
    state: &std::path::Path,
    stages_file: &std::path::Path,
) -> Arc<App> {
    let cfg = dofm::StoreConfig::from_env().expect("the spike's .env must be loaded for this test");
    let uri = cfg.uri();
    let store = dofm::Store::open(&cfg).await.expect("the store copy must open");
    let embedder: Arc<dyn Embedder> = Arc::new(StubEmbedder { vector: vec![0.0; 2048] });
    let mut c = test_config(state);
    c.stages_file = stages_file.to_path_buf();
    // The queue gets no store: its job list is private to this test. The shared `jobs` table holds
    // pending rows of the running service, of the other builder and of every earlier test run, and
    // a scheduling test that inherited them would start their work and they would start its own.
    service::build_parts_with(c, Some(store), uri, embedder, None)
        .await
        .expect("the service must build")
}

/// Like [`app_with_store_and_stages`], with the service's `session_stats` under a test's own table
/// name, so a test of the table never creates, rewrites or drops the running service's.
pub async fn app_with_stats_table(
    state: &std::path::Path,
    stages_file: &std::path::Path,
    table: &str,
) -> Arc<App> {
    let cfg = dofm::StoreConfig::from_env().expect("the spike's .env must be loaded for this test");
    let uri = cfg.uri();
    let store = dofm::Store::open(&cfg).await.expect("the store copy must open").with_session_stats_table(table);
    let embedder: Arc<dyn Embedder> = Arc::new(StubEmbedder { vector: vec![0.0; 2048] });
    let mut c = test_config(state);
    c.stages_file = stages_file.to_path_buf();
    service::build_parts_with(c, Some(store), uri, embedder, None)
        .await
        .expect("the service must build")
}

/// A service with no store and a stub embedder: what the tests that need neither run against.
pub async fn app_without_store(state: &std::path::Path) -> Arc<App> {
    let embedder: Arc<dyn Embedder> = Arc::new(StubEmbedder { vector: vec![0.0; 2048] });
    service::build_parts(test_config(state), None, String::new(), embedder)
        .await
        .expect("the service must build")
}

/// A service with no store whose embedder points at a closed port, for the 502.
pub async fn app_with_a_dead_embedder(state: &std::path::Path) -> Arc<App> {
    // an embedding section of the test's own whose endpoint is a closed port
    let roles = state.join("dead-embedder.toml");
    std::fs::write(
        &roles,
        "[embedder]\nkind = \"embedding\"\nmodel = \"stub\"\nendpoint = \"http://127.0.0.1:9599/v1/embeddings\"\nwidth = 4\n",
    )
    .unwrap();
    let embedder: Arc<dyn Embedder> = Arc::new(TaskTypeEmbedder::from_file(&roles, "embedder").unwrap());
    service::build_parts(test_config(state), None, String::new(), embedder)
        .await
        .expect("the service must build")
}

/// A service with no store whose Memory Builder Service is at `url`.
pub async fn app_with_memory_builder(state: &std::path::Path, url: &str) -> Arc<App> {
    let mut cfg = test_config(state);
    cfg.memory_builder = url.to_string();
    let embedder: Arc<dyn Embedder> = Arc::new(StubEmbedder { vector: vec![0.0; 2048] });
    service::build_parts(cfg, None, String::new(), embedder)
        .await
        .expect("the service must build")
}

/// A service with no store whose GUI files come from a folder the test made.
///
/// The built GUI keeps its files at the web root (`app.css`, `gui.js`, `gui_bg.wasm`), so there is
/// no `gui/web/assets/` to ask for; a test that must see `GET /assets/<file>` answer the file
/// serves a web folder that has one.
pub async fn app_with_web_dir(state: &std::path::Path, web: &std::path::Path) -> Arc<App> {
    let mut cfg = test_config(state);
    cfg.web_dir = web.to_path_buf();
    let embedder: Arc<dyn Embedder> = Arc::new(StubEmbedder { vector: vec![0.0; 2048] });
    service::build_parts(cfg, None, String::new(), embedder)
        .await
        .expect("the service must build")
}

/// Serve an app on a spare port and hand back its base URL. The task lives as long as the test.
pub async fn serve(app: Arc<App>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("a spare port");
    let addr = listener.local_addr().expect("the bound address");
    let router = service::router(app);
    tokio::spawn(async move {
        let _ = axum::serve(listener, router.into_make_service_with_connect_info::<std::net::SocketAddr>()).await;
    });
    format!("http://{addr}")
}

/// One JSON delta from `inputs/deltas/`.
pub fn delta(name: &str) -> serde_json::Value {
    let path = spike_dir().join("inputs/deltas").join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("a delta is JSON")
}

/// One reference file from `inputs/reference/`, as bytes.
pub fn reference(name: &str) -> Vec<u8> {
    let path = spike_dir().join("inputs/reference").join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}
