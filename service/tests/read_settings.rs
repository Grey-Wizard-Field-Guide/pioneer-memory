//! The Datalake Service reading its own settings: the one-time carry-over of the
//! roles file's models, the search embedder bound by `models.embedder` and swapped on a change, a change of its
//! model marking and enqueuing one re-embedding, and the caps read from the settings with the
//! environment's variables winning.
//!
//! No store and no model: the embedder is a stand-in HTTP server on a local port in 8130-8139.

mod common;

use std::sync::{Arc, Mutex};

use axum::http::HeaderMap;
use axum::routing::post;
use axum::{Json, Router};
use common::*;
use serde_json::{json, Value};

/// A roles file shaped like production's: three chat task types at one address, the embedder at another.
const PRODUCTION_ROLES: &str = r#"
[narrator]
model = "narrator-model:cloud"
endpoint = "http://127.0.0.1:8139/v1/chat/completions"
prompt = "prompts/narrator.md"
mode = "lowthink"
temperature = 0.0
view = "signal"

[summarizer]
model = "narrator-model:cloud"
endpoint = "http://127.0.0.1:8139/v1/chat/completions"
prompt = "prompts/summarizer.md"
mode = "lowthink"
temperature = 0.2

[titler]
model = "narrator-model:cloud"
endpoint = "http://127.0.0.1:8139/v1/chat/completions"
prompt = "prompts/titler.md"
mode = "lowthink"
temperature = 0.0

[embedder]
kind = "embedding"
model = "embed-model-a"
endpoint = "http://127.0.0.1:8138/v1/embeddings"
width = 4
normalize = false

[node_miner]
kind = "extraction"
model = "a-local-reader"
"#;

fn config_with(state: &std::path::Path, roles_text: &str) -> service::config::Config {
    let roles = state.join("roles.toml");
    std::fs::write(&roles, roles_text).unwrap();
    let mut cfg = test_config(state);
    cfg.roles_file = roles;
    cfg
}

async fn app(state: &std::path::Path) -> Arc<service::App> {
    let cfg = config_with(state, PRODUCTION_ROLES);
    service::build_parts_with_task_embedder(cfg, None, String::new(), None).await.expect("the service must build")
}

#[tokio::test]
async fn a_store_that_ran_before_carries_its_roles_files_models_over_once() {
    let dir = tempfile::tempdir().unwrap();
    // a store that ran before: it has a request log
    std::fs::write(dir.path().join("requests.jsonl"), "{}\n").unwrap();
    let a = app(dir.path()).await;
    let n = a.settings.one("models.narrator").unwrap();
    assert_eq!(n["set"], true, "{n}");
    assert_eq!(
        n["value"],
        json!({ "protocol": "chat", "url": "http://127.0.0.1:8139/v1/chat/completions", "model": "narrator-model:cloud", "key_env": "" })
    );
    let e = a.settings.one("models.embedder").unwrap();
    assert_eq!(e["value"]["protocol"], "embeddings");
    assert_eq!(e["value"]["model"], "embed-model-a");
    assert_eq!(e["value"]["width"], 4);
    // the Node Miner is a local model with no address: not carried (unset is the local model)
    assert_eq!(a.settings.one("models.node_miner").unwrap()["set"], false);
    // the search embedder is bound by what was carried: the same model at the same address
    assert_eq!(a.task_embedder.as_ref().unwrap().binding().unwrap().model, "embed-model-a");
    assert_eq!(a.embedder.url(), "http://127.0.0.1:8138/v1/embeddings");
    let rev = a.settings.all()["rev"].as_u64().unwrap();
    drop(a);

    // once: a restart writes nothing again, and a value put back to its default stays there
    let a = app(dir.path()).await;
    assert_eq!(a.settings.all()["rev"].as_u64().unwrap(), rev);
    a.settings.write("models.titler", None, Some(&json!("menu")), Some(&json!(rev))).unwrap();
    drop(a);
    let a = app(dir.path()).await;
    assert_eq!(a.settings.one("models.titler").unwrap()["set"], false, "never carried again");
}

#[tokio::test]
async fn a_fresh_install_carries_nothing_and_its_tasks_are_not_connected() {
    let dir = tempfile::tempdir().unwrap();
    let a = app(dir.path()).await;
    for t in ["narrator", "summarizer", "titler", "embedder", "node_miner"] {
        assert_eq!(a.settings.one(&format!("models.{t}")).unwrap()["set"], false, "{t}");
    }
    assert!(a.task_embedder.as_ref().unwrap().binding().is_none());
    let err = a.embedder.embed(vec!["q".into()]).await.unwrap_err();
    assert!(err.contains("not connected"), "{err}");
    // and it never carries later, once it has run
    std::fs::write(dir.path().join("requests.jsonl"), "{}\n").unwrap();
    drop(a);
    let a = app(dir.path()).await;
    assert_eq!(a.settings.one("models.narrator").unwrap()["set"], false);
}

/// A stand-in embedding server on the first free port in 8130-8139: answers `width` zeros per text, and records
/// each request's model and Authorization header.
async fn stand_in(width: usize) -> (u16, Arc<Mutex<Vec<(String, Option<String>)>>>) {
    let seen: Arc<Mutex<Vec<(String, Option<String>)>>> = Default::default();
    let s = seen.clone();
    let router = Router::new().route(
        "/v1/embeddings",
        post(move |headers: HeaderMap, Json(body): Json<Value>| {
            let s = s.clone();
            async move {
                let auth = headers.get("authorization").and_then(|v| v.to_str().ok()).map(String::from);
                s.lock().unwrap().push((body["model"].as_str().unwrap_or("").to_string(), auth));
                let n = body["input"].as_array().map(|a| a.len()).unwrap_or(0);
                let data: Vec<Value> = (0..n).map(|i| json!({ "index": i, "embedding": vec![0.0; width] })).collect();
                Json(json!({ "data": data }))
            }
        }),
    );
    let mut found = None;
    for port in 8130..=8139u16 {
        if let Ok(l) = tokio::net::TcpListener::bind(format!("127.0.0.1:{port}")).await {
            found = Some((port, l));
            break;
        }
    }
    let (port, listener) = found.expect("a free port in 8130-8139");
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (port, seen)
}

async fn put(base: &str, bearer: &str, key: &str, value: Value) -> u16 {
    let http = reqwest::Client::new();
    let rev = http.get(format!("{base}/settings")).send().await.unwrap().json::<Value>().await.unwrap()["rev"].as_u64().unwrap();
    http.put(format!("{base}/settings/{key}"))
        .bearer_auth(bearer)
        .json(&json!({ "value": value, "by": "menu", "base_rev": rev }))
        .send()
        .await
        .unwrap()
        .status()
        .as_u16()
}

/// Wait until the follower has applied a change (it runs on the settings' change stream).
async fn until(mut f: impl FnMut() -> bool) {
    for _ in 0..100 {
        if f() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("the change was not applied");
}

#[tokio::test]
async fn the_embedder_swaps_on_a_change_sends_the_named_key_and_a_model_change_marks_and_enqueues_once() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("requests.jsonl"), "{}\n").unwrap();
    let (port, seen) = stand_in(4).await;
    let url = format!("http://127.0.0.1:{port}/v1/embeddings");
    let a = app(dir.path()).await;
    let secret = a.settings_secret.clone();
    let base = serve(a.clone()).await;
    let e = a.task_embedder.clone().unwrap();

    // the carried binding is remembered as the first setup: nothing waits
    assert!(service::reembed::pending(dir.path()).is_empty());

    // the same model at a new address (the stand-in), with a key named: swapped, nothing marked, no job
    std::env::set_var("MODEL_KEY_READ_SETTINGS_TEST", "k-123");
    let status = put(&base, &secret, "models.embedder", json!({ "protocol": "embeddings", "url": url,
        "model": "embed-model-a", "key_env": "MODEL_KEY_READ_SETTINGS_TEST" })).await;
    assert_eq!(status, 200);
    until(|| e.binding().map(|b| b.url == url).unwrap_or(false)).await;
    let v = a.embedder.embed(vec!["a question".into()]).await.expect("the stand-in answers");
    assert_eq!(v[0].len(), 4);
    assert_eq!(seen.lock().unwrap().last().unwrap(), &("embed-model-a".to_string(), Some("Bearer k-123".to_string())));
    assert!(service::reembed::pending(dir.path()).is_empty(), "an address change marks nothing");

    // another model: one re-embedding job waits for the pass, under the new model's setup
    let status = put(&base, &secret, "models.embedder", json!({ "protocol": "embeddings", "url": url,
        "model": "embed-model-b", "key_env": "" })).await;
    assert_eq!(status, 200);
    until(|| !service::reembed::pending(dir.path()).is_empty()).await;
    let jobs = service::reembed::pending(dir.path());
    assert_eq!(jobs.len(), 1);
    assert_eq!((jobs[0].model.as_str(), jobs[0].from_model.as_str()), ("embed-model-b", "embed-model-a"));
    assert_eq!(jobs[0].setup, e.setup_of(&e.binding().unwrap()));
    // the next question goes to the new model, with no key
    a.embedder.embed(vec!["q".into()]).await.unwrap();
    assert_eq!(seen.lock().unwrap().last().unwrap(), &("embed-model-b".to_string(), None));

    // a key named but not set on this machine: not connected, nothing sent
    let before = seen.lock().unwrap().len();
    put(&base, &secret, "models.embedder", json!({ "protocol": "embeddings", "url": url,
        "model": "embed-model-b", "key_env": "MODEL_KEY_NOBODY_SET_THIS" })).await;
    until(|| e.binding().map(|b| b.key_env == "MODEL_KEY_NOBODY_SET_THIS").unwrap_or(false)).await;
    let err = a.embedder.embed(vec!["q".into()]).await.unwrap_err();
    assert!(err.contains("MODEL_KEY_NOBODY_SET_THIS") && err.contains("not connected"), "{err}");
    assert!(!err.contains("k-123"));
    assert_eq!(seen.lock().unwrap().len(), before);
    assert_eq!(service::reembed::pending(dir.path()).len(), 1, "still one job");
}

#[tokio::test]
async fn the_caps_come_from_the_settings_and_the_environment_wins() {
    let dir = tempfile::tempdir().unwrap();
    let a = app(dir.path()).await;
    let secret = a.settings_secret.clone();
    let base = serve(a.clone()).await;
    // the defaults of the list
    assert_eq!(a.queue.model_call_cap().value, Some(500));
    assert!(a.queue.model_call_cap().source.contains("store.model_call_cap"));
    assert_eq!(a.queue.poke_max().value, 3);
    assert_eq!(a.cfg.search_call_cap(&a.settings).value, None);
    // a change applies from the next job
    assert_eq!(put(&base, &secret, "store.model_call_cap", json!(40)).await, 200);
    assert_eq!(a.queue.model_call_cap().value, Some(40));
    assert_eq!(put(&base, &secret, "store.nightly_poke_max", json!(0)).await, 200);
    assert_eq!(a.queue.poke_max().value, 0);
    assert_eq!(put(&base, &secret, "store.search_call_cap", json!(200)).await, 200);
    assert_eq!(a.cfg.search_call_cap(&a.settings).value, Some(200));
    assert_eq!(a.task_embedder.as_ref().unwrap().cap(), (Some(200), "store.search_call_cap".to_string()));
    assert_eq!(put(&base, &secret, "store.pass.every", json!("off")).await, 200);
    assert_eq!(a.cfg.pass_every(&a.settings).value, None);
    assert_eq!(put(&base, &secret, "store.pass.nightly_hour", json!(5)).await, 200);

    // the environment's values win, each saying so
    let dir2 = tempfile::tempdir().unwrap();
    let mut cfg = config_with(dir2.path(), PRODUCTION_ROLES);
    cfg.overrides = service::config::EnvOverrides::from(&|k: &str| match k {
        "DT_MODEL_CALL_CAP" => Some("7".into()),
        "DT_POKE_MAX" => Some("2".into()),
        "DT_SERVICE_CALL_CAP" => Some("9".into()),
        "DT_NIGHTLY_HOUR" => Some("off".into()),
        _ => None,
    });
    let b = service::build_parts_with_task_embedder(cfg, None, String::new(), None).await.unwrap();
    assert_eq!(b.queue.model_call_cap().value, Some(7));
    assert!(b.queue.model_call_cap().source.contains("DT_MODEL_CALL_CAP"));
    assert_eq!(b.queue.poke_max().value, 2);
    assert_eq!(b.cfg.search_call_cap(&b.settings).value, Some(9));
    assert_eq!(b.cfg.nightly_hour(&b.settings).value, None);
    assert_eq!(b.cfg.pass_every(&b.settings).value, Some(3600), "unset: the setting's default");
}
