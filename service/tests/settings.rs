//! The store's settings API: the five routes on the Datalake
//! Service, their refusals, the base-revision rule, the file that survives a restart, the change stream,
//! and the open list of `models.<task_type>` keys that follows the roles file.
//!
//! No store, no model, no network beyond the service on a spare local port.

mod common;

use std::sync::Arc;

use common::*;
use serde_json::{json, Value};
use service::search::{Embedder, StubEmbedder};
use service::settings::Settings;

struct Client {
    base: String,
    http: reqwest::Client,
    bearer: Option<String>,
}

impl Client {
    async fn call(&self, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
        let url = format!("{}{}", self.base, path);
        let mut req = match method {
            "GET" => self.http.get(url),
            "PUT" => self.http.put(url),
            "DELETE" => self.http.delete(url),
            other => panic!("no {other}"),
        };
        if matches!(method, "PUT" | "DELETE") {
            if let Some(tok) = &self.bearer {
                req = req.bearer_auth(tok);
            }
        }
        if let Some(b) = body {
            req = req.json(&b);
        }
        let r = req.send().await.expect("the service answers");
        let status = r.status().as_u16();
        let text = r.text().await.unwrap_or_default();
        (status, serde_json::from_str(&text).unwrap_or(Value::Null))
    }

    async fn expect(&self, method: &str, path: &str, body: Option<Value>, want: u16) -> Value {
        let (status, v) = self.call(method, path, body).await;
        assert_eq!(status, want, "{method} {path} answered {status}: {v}");
        v
    }

    async fn rev(&self) -> u64 {
        self.expect("GET", "/settings", None, 200).await["rev"].as_u64().unwrap()
    }
}

async fn client_over(app: Arc<service::App>) -> Client {
    let key_path = app.cfg.settings_key_file();
    let bearer = std::fs::read_to_string(&key_path)
        .expect("settings-key must exist on disk")
        .trim()
        .to_string();
    assert_eq!(bearer, app.settings_secret, "on-disk settings-key must match App::settings_secret");
    Client { base: serve(app).await, http: reqwest::Client::new(), bearer: Some(bearer) }
}

/// A service with no store whose roles file is the test's own.
async fn app_with_roles(state: &std::path::Path, roles: &std::path::Path) -> Arc<service::App> {
    let mut cfg = test_config(state);
    cfg.roles_file = roles.to_path_buf();
    let embedder: Arc<dyn Embedder> = Arc::new(StubEmbedder { vector: vec![0.0; 4] });
    service::build_parts(cfg, None, String::new(), embedder).await.expect("the service must build")
}

const ROLES: &str = r#"
[narrator]
model = "m"
endpoint = "http://127.0.0.1:1/v1/chat/completions"
prompt = "prompts/narrator.md"

[summarizer]
model = "m"
endpoint = "http://127.0.0.1:1/v1/chat/completions"

[summarizer.rank.4]
prompt = "prompts/summarizer-rank-4.md"

[embedder]
kind = "embedding"
model = "e"
endpoint = "http://127.0.0.1:1/v1/embeddings"
width = 2048
"#;

fn narrator(url: &str) -> Value {
    json!({ "protocol": "chat", "url": url, "model": "some-model", "key_env": "MODEL_KEY_NARRATOR" })
}

#[tokio::test]
async fn the_list_has_a_key_per_task_type_and_the_store_keys() {
    let tmp = tempfile::tempdir().unwrap();
    let c = client_over(app_without_store(tmp.path()).await).await;
    let v = c.expect("GET", "/settings", None, 200).await;
    assert_eq!(v["list"], 2);
    assert_eq!(v["rev"], 0, "a fresh store has made no change");
    let keys: Vec<&str> = v["settings"].as_object().unwrap().keys().map(|k| k.as_str()).collect();
    for k in [
        "models.narrator",
        "models.summarizer",
        "models.titler",
        "models.embedder",
        "store.model_call_cap",
        "store.search_call_cap",
        "store.nightly_poke_max",
        "store.pass.every",
        "store.pass.nightly_hour",
        "backup.destination",
        "backup.schedule",
        "backup.retention_daily",
        "backup.retention_weekly",
    ] {
        assert!(keys.contains(&k), "{k} is in the list: {keys:?}");
    }
    assert!(!keys.iter().any(|k| k.starts_with("models.summarizer.")), "a sub-table is not a task type: {keys:?}");
    for (k, s) in v["settings"].as_object().unwrap() {
        assert!(s.get("value").is_some() && s.get("default").is_some(), "{k}: {s}");
        assert_eq!(s["set"], false, "{k} holds its default");
    }
    // The release's suggestions are billed (the writers) or absent (the embedder, the Node Miner): every model
    // service is unset ("not connected"); a billed suggestion is offered, never the default.
    for t in ["narrator", "summarizer", "titler"] {
        let s = &v["settings"][format!("models.{t}")];
        assert!(s["value"].is_null() && s["default"].is_null(), "billed: not connected until turned on: {s}");
        assert_eq!(s["suggestion"]["billed"], true, "{s}");
        assert_eq!(s["suggestion"]["protocol"], "chat", "{s}");
        assert_eq!(s["suggestion"]["url"], "http://127.0.0.1:11434/v1/chat/completions", "{s}");
        assert_eq!(s["suggestion"]["model"], "deepseek-v4.1-flash:cloud", "{s}");
        assert_eq!(s["suggestion"]["key_env"], "", "{s}");
    }
    for t in ["embedder", "node_miner"] {
        let s = &v["settings"][format!("models.{t}")];
        assert!(s["value"].is_null() && s.get("suggestion").is_none(), "no suggestion: {s}");
    }
    assert_eq!(v["settings"]["store.model_call_cap"]["default"], 500);
    assert!(v["settings"]["store.search_call_cap"]["default"].is_null());
    assert_eq!(v["settings"]["store.pass.every"]["default"], 3600);
    assert_eq!(v["settings"]["store.pass.nightly_hour"]["default"], 3);
    assert_eq!(v["settings"]["store.nightly_poke_max"]["default"], 3);
}

#[tokio::test]
async fn a_new_task_type_in_the_roles_file_adds_its_key() {
    let tmp = tempfile::tempdir().unwrap();
    let roles = tmp.path().join("roles.toml");
    std::fs::write(&roles, format!("{ROLES}\n[image_narrator]\nmodel = \"v\"\nendpoint = \"http://127.0.0.1:1/x\"\n")).unwrap();
    let c = client_over(app_with_roles(&tmp.path().join("state"), &roles).await).await;
    let v = c.expect("GET", "/settings", None, 200).await;
    let keys: Vec<&str> = v["settings"].as_object().unwrap().keys().map(|k| k.as_str()).collect();
    assert!(keys.contains(&"models.image_narrator"), "{keys:?}");
    assert!(keys.contains(&"models.narrator"), "{keys:?}");
    assert!(!keys.contains(&"models.titler"), "this roles file has no titler: {keys:?}");
    c.expect("PUT", "/settings/models.image_narrator", Some(json!({ "value": narrator("http://127.0.0.1:1/x"), "by": "menu", "base_rev": 0 })), 200).await;
}

#[tokio::test]
async fn get_put_delete_one_setting() {
    let tmp = tempfile::tempdir().unwrap();
    let c = client_over(app_without_store(tmp.path()).await).await;

    let v = c.expect("GET", "/settings/store.model_call_cap", None, 200).await;
    assert_eq!(v, json!({ "key": "store.model_call_cap", "value": 500, "default": 500, "set": false, "rev": 0 }));

    let v = c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 40, "by": "menu", "base_rev": 0 })), 200).await;
    assert_eq!(v, json!({ "key": "store.model_call_cap", "value": 40, "rev": 1 }));
    let v = c.expect("GET", "/settings/store.model_call_cap", None, 200).await;
    assert_eq!(v["value"], 40);
    assert_eq!(v["set"], true);
    assert_eq!(v["default"], 500);

    // A model service, its key percent-encoded as one segment.
    let v = c
        .expect("PUT", "/settings/models%2Enarrator", Some(json!({ "value": narrator("https://models.example/v1/chat/completions"), "by": "editor", "base_rev": 1 })), 200)
        .await;
    assert_eq!(v["rev"], 2);
    let v = c.expect("GET", "/settings/models.narrator", None, 200).await;
    assert_eq!(v["value"]["model"], "some-model");
    assert_eq!(v["set"], true);

    // Back to the default.
    let v = c.expect("DELETE", "/settings/store.model_call_cap", Some(json!({ "by": "gateway", "base_rev": 2 })), 200).await;
    assert_eq!(v, json!({ "key": "store.model_call_cap", "value": 500, "rev": 3 }));
    let v = c.expect("GET", "/settings/store.model_call_cap", None, 200).await;
    assert_eq!(v["set"], false);

    // `off` where a key takes it; null where it is nullable.
    c.expect("PUT", "/settings/store.pass.every", Some(json!({ "value": "off", "by": "menu", "base_rev": 3 })), 200).await;
    c.expect("PUT", "/settings/store.search_call_cap", Some(json!({ "value": null, "by": "menu", "base_rev": 4 })), 200).await;
    c.expect("PUT", "/settings/store.pass.nightly_hour", Some(json!({ "value": 0, "by": "menu", "base_rev": 5 })), 200).await;
}

#[tokio::test]
async fn a_key_not_in_the_list_is_404_no_setting() {
    let tmp = tempfile::tempdir().unwrap();
    let c = client_over(app_without_store(tmp.path()).await).await;
    for (m, body) in [
        ("GET", None),
        ("PUT", Some(json!({ "value": 1, "by": "menu", "base_rev": 0 }))),
        ("DELETE", Some(json!({ "by": "menu", "base_rev": 0 }))),
    ] {
        let v = c.expect(m, "/settings/appearance.ui_px", body.clone(), 404).await;
        assert_eq!(v["error"], "no_setting", "{m}: {v}");
        assert_eq!(v["detail"]["list"], 2, "names the list version: {v}");
        let v = c.expect(m, "/settings/models.dictation", body, 404).await;
        assert_eq!(v["error"], "no_setting", "dictation is the Gateway Service's: {v}");
    }
}

#[tokio::test]
async fn bad_values_are_refused_with_a_plain_reason() {
    let tmp = tempfile::tempdir().unwrap();
    let c = client_over(app_without_store(tmp.path()).await).await;
    let ok = narrator("http://127.0.0.1:11434/v1/chat/completions");
    let with = |field: &str, v: Value| {
        let mut m = ok.clone();
        m[field] = v;
        m
    };
    let cases: Vec<(&str, Value, &str)> = vec![
        ("store.model_call_cap", json!(0), "store.model_call_cap is 0; it must be at least 1"),
        ("store.model_call_cap", json!("lots"), "store.model_call_cap must be a whole number"),
        ("store.model_call_cap", json!(2.5), "store.model_call_cap must be a whole number"),
        ("store.model_call_cap", json!(null), "store.model_call_cap must be a whole number"),
        ("store.pass.nightly_hour", json!(24), "store.pass.nightly_hour is 24; it must be between 0 and 23"),
        ("store.pass.nightly_hour", json!("never"), "store.pass.nightly_hour must be a whole number or off"),
        ("store.pass.every", json!(0), "store.pass.every is 0; it must be at least 1"),
        ("models.narrator", json!("chat"), "models.narrator must be a model service"),
        ("models.narrator", with("protocol", json!("grpc")), "models.narrator protocol is grpc; it must be one of chat, embeddings, gliner2-api"),
        ("models.narrator", with("url", json!("ftp://x/y")), "models.narrator url must start with http:// or https://"),
        ("models.narrator", with("url", json!("https://user:sk-secret@x/y")), "models.narrator url carries a password"),
        ("models.narrator", with("model", json!("")), "models.narrator model must not be empty"),
        ("models.narrator", with("key_env", json!("sk-abc123")), "models.narrator key_env is not a key name"),
        ("models.narrator", with("key_env", json!("1KEY")), "models.narrator key_env is not a key name"),
        ("models.narrator", with("key_env", json!("PIONEER_SERVICE_KEY")), "PIONEER_"),
        ("models.narrator", with("key_env", json!("S3_SECRET_KEY")), "S3_"),
        ("models.narrator", with("api_key", json!("sk-abc")), "models.narrator has no field api_key"),
        // a key name outside MODEL_KEY_: never another service's variable
        ("models.narrator", with("key_env", json!("HF_TOKEN")), "models.narrator key_env must start with MODEL_KEY_"),
        ("models.narrator", with("key_env", json!("OPENAI_API_KEY")), "must start with MODEL_KEY_"),
        ("models.narrator", with("key_env", json!("MODEL_KEY_")), "must start with MODEL_KEY_"),
        // link-local and cloud metadata addresses
        ("models.narrator", with("url", json!("http://169.254.169.254/latest/meta-data")), "models.narrator url is a link-local address"),
        ("models.narrator", with("url", json!("http://169.254.10.1:80/v1")), "link-local"),
        ("models.narrator", with("url", json!("http://[fe80::1]:8080/v1")), "link-local"),
        ("models.narrator", with("url", json!("http://metadata.google.internal/computeMetadata/v1")), "cloud metadata host"),
        ("models.narrator", with("url", json!("http://metadata/computeMetadata")), "cloud metadata host"),
        ("models.embedder", json!({ "protocol": "embeddings", "url": "http://e:8706/v1/embeddings", "model": "x", "key_env": "", "width": 0 }),
            "must be a whole number between 1 and 65536"),
        ("models.embedder", json!({ "protocol": "embeddings", "url": "http://e:8706/v1/embeddings", "model": "x", "key_env": "", "width": 70000 }),
            "must be a whole number between 1 and 65536"),
        ("models.narrator", with("width", json!(2048)), "models.narrator has no field width"),
    ];
    for (key, value, reason) in cases {
        let v = c.expect("PUT", &format!("/settings/{key}"), Some(json!({ "value": value, "by": "menu", "base_rev": 0 })), 400).await;
        assert_eq!(v["error"], "bad_value", "{key} {value}: {v}");
        let msg = v["message"].as_str().unwrap();
        assert!(msg.contains(reason), "{key} {value}: wanted {reason:?}, got {msg:?}");
        assert!(!msg.contains("sk-"), "a refusal never repeats what may be a key: {msg}");
    }
    // Local host, private and Tailscale addresses stay allowed, with a MODEL_KEY_ name.
    for (i, url) in ["http://localhost:11434/v1/chat/completions", "http://10.0.0.1:8000/v1", "http://100.64.0.2:8000/v1",
                     "http://192.0.2.1:1/v1", "http://[::1]:9/v1", "https://api.example.com/v1"].iter().enumerate() {
        let v = c.expect("PUT", "/settings/models.titler", Some(json!({ "value": narrator(url), "by": "menu", "base_rev": i })), 200).await;
        assert_eq!(v["value"]["key_env"], "MODEL_KEY_NARRATOR");
    }
    c.expect("DELETE", "/settings/models.titler", Some(json!({ "by": "menu", "base_rev": 6 })), 200).await;
    let base = c.rev().await;
    // The embedder accepts any valid width (1..=65536), and may name no key.
    let emb_put = c.expect(
        "PUT",
        "/settings/models.embedder",
        Some(json!({ "value": { "protocol": "embeddings", "url": "http://e:8706/v1/embeddings", "model": "x", "key_env": "", "width": 768, "normalize": false }, "by": "menu", "base_rev": base })),
        200,
    )
    .await;
    assert_eq!(emb_put["value"]["width"], 768);
    // The writer and its base revision are part of the write.
    let v = c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 5, "by": "memory-builder", "base_rev": base + 1 })), 400).await;
    assert!(v["message"].as_str().unwrap().contains("by is memory-builder"), "{v}");
    let v = c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 5, "by": "menu" })), 400).await;
    assert!(v["message"].as_str().unwrap().contains("base_rev"), "{v}");
    let v = c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 5, "by": "menu", "base_rev": 99 })), 400).await;
    assert!(v["message"].as_str().unwrap().contains("ahead"), "{v}");
    assert_eq!(c.rev().await, base + 1, "only the allowed writes counted");
    // Nothing refused was kept, and no key value was ever written to the state folder.
    let file = std::fs::read_to_string(tmp.path().join("settings.json")).unwrap();
    assert!(!file.contains("sk-"), "{file}");
}

#[tokio::test]
async fn a_write_behind_its_base_revision_is_refused_as_stale() {
    let tmp = tempfile::tempdir().unwrap();
    let c = client_over(app_without_store(tmp.path()).await).await;
    // Two writers read rev 0.
    c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 40, "by": "menu", "base_rev": 0 })), 200).await;
    let v = c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 80, "by": "editor", "base_rev": 0 })), 409).await;
    assert_eq!(v["error"], "stale");
    assert_eq!(v["detail"]["value"], 40, "the refusal carries the current value: {v}");
    assert_eq!(v["detail"]["rev"], 1);
    let v = c.expect("DELETE", "/settings/store.model_call_cap", Some(json!({ "by": "editor", "base_rev": 0 })), 409).await;
    assert_eq!(v["error"], "stale");
    assert_eq!(c.expect("GET", "/settings/store.model_call_cap", None, 200).await["value"], 40, "never silently overwritten");

    // A change to ANOTHER key does not make a write stale: the rule is per key.
    c.expect("PUT", "/settings/store.nightly_poke_max", Some(json!({ "value": 0, "by": "menu", "base_rev": 0 })), 200).await;
    // A writer that has read rev 1 is not behind store.model_call_cap's change.
    c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 80, "by": "editor", "base_rev": 1 })), 200).await;
    // A delete counts as a change too.
    c.expect("DELETE", "/settings/store.model_call_cap", Some(json!({ "by": "menu", "base_rev": 3 })), 200).await;
    c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 9, "by": "editor", "base_rev": 3 })), 409).await;
}

#[tokio::test]
async fn values_and_rev_survive_a_restart() {
    let tmp = tempfile::tempdir().unwrap();
    {
        let c = client_over(app_without_store(tmp.path()).await).await;
        c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 40, "by": "menu", "base_rev": 0 })), 200).await;
        c.expect("PUT", "/settings/models.titler", Some(json!({ "value": narrator("http://127.0.0.1:11434/v1/chat/completions"), "by": "menu", "base_rev": 1 })), 200).await;
        c.expect("DELETE", "/settings/store.model_call_cap", Some(json!({ "by": "menu", "base_rev": 2 })), 200).await;
    }
    assert!(tmp.path().join("settings.json").exists());
    let c = client_over(app_without_store(tmp.path()).await).await;
    let v = c.expect("GET", "/settings", None, 200).await;
    assert_eq!(v["rev"], 3, "the rev is kept");
    assert_eq!(v["settings"]["models.titler"]["set"], true);
    assert_eq!(v["settings"]["models.titler"]["value"]["key_env"], "MODEL_KEY_NARRATOR");
    assert_eq!(v["settings"]["store.model_call_cap"]["set"], false);
    // and the per-key change revs too: a writer still on rev 1 is behind the delete at rev 3
    c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 7, "by": "menu", "base_rev": 1 })), 409).await;
    let v = c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 7, "by": "menu", "base_rev": 3 })), 200).await;
    assert_eq!(v["rev"], 4);
}

/// The next Server-Sent Event: (event, data).
async fn next_event(r: &mut reqwest::Response, buf: &mut String) -> (String, Value) {
    loop {
        if let Some(end) = buf.find("\n\n") {
            let block: String = buf.drain(..end + 2).collect();
            let mut ev = String::new();
            let mut data = String::new();
            for line in block.lines() {
                if let Some(e) = line.strip_prefix("event:") {
                    ev = e.trim().to_string();
                } else if let Some(d) = line.strip_prefix("data:") {
                    data.push_str(d.trim_start());
                }
            }
            if ev.is_empty() && data.is_empty() {
                continue; // a keep-alive comment
            }
            return (ev, serde_json::from_str(&data).unwrap_or(Value::String(data)));
        }
        let chunk = tokio::time::timeout(std::time::Duration::from_secs(10), r.chunk())
            .await
            .expect("an event within 10 s")
            .expect("the stream reads")
            .expect("the stream stays open");
        buf.push_str(&String::from_utf8_lossy(&chunk));
    }
}

#[tokio::test]
async fn the_change_stream_starts_with_all_then_one_setting_per_change() {
    let tmp = tempfile::tempdir().unwrap();
    let c = client_over(app_without_store(tmp.path()).await).await;
    c.expect("PUT", "/settings/store.nightly_poke_max", Some(json!({ "value": 1, "by": "menu", "base_rev": 0 })), 200).await;

    let mut r = c.http.get(format!("{}/settings/events", c.base)).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let ctype = r.headers().get(reqwest::header::CONTENT_TYPE).unwrap().to_str().unwrap().to_string();
    assert!(ctype.starts_with("text/event-stream"), "{ctype}");
    let mut buf = String::new();

    let (ev, all) = next_event(&mut r, &mut buf).await;
    assert_eq!(ev, "all");
    assert_eq!(all["list"], 2);
    assert_eq!(all["rev"], 1);
    assert_eq!(all["settings"]["store.nightly_poke_max"]["value"], 1);

    c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 12, "by": "gateway", "base_rev": 1 })), 200).await;
    let (ev, s) = next_event(&mut r, &mut buf).await;
    assert_eq!(ev, "setting");
    assert_eq!(s, json!({ "key": "store.model_call_cap", "value": 12, "set": true, "rev": 2, "by": "gateway" }));

    c.expect("DELETE", "/settings/store.model_call_cap", Some(json!({ "by": "editor", "base_rev": 2 })), 200).await;
    let (ev, s) = next_event(&mut r, &mut buf).await;
    assert_eq!(ev, "setting");
    assert_eq!(s, json!({ "key": "store.model_call_cap", "value": 500, "set": false, "rev": 3, "by": "editor" }));

    // A refused write sends nothing: the next event is the next real change.
    c.expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 0, "by": "menu", "base_rev": 3 })), 400).await;
    c.expect("PUT", "/settings/store.pass.every", Some(json!({ "value": 60, "by": "menu", "base_rev": 3 })), 200).await;
    let (_, s) = next_event(&mut r, &mut buf).await;
    assert_eq!(s["key"], "store.pass.every");
    assert_eq!(s["rev"], 4);
}

// --- the list file's suggestions, on the module directly ----------------------------------------------

/// The real list with its shipped suggestions replaced by `table` (the body of `[models.suggestions]`).
fn real_list_suggesting(table: &str) -> String {
    let real = std::fs::read_to_string(spike_dir().join("service/settings-list.toml")).unwrap();
    let from = real.find("[models.suggestions.").expect("the list carries packaging's suggestions");
    let to = real.find("# --- store.*").expect("the store.* part follows the suggestions");
    format!("{}[models.suggestions]\n{table}\n{}", &real[..from], &real[to..])
}

fn list_with_suggestions(dir: &std::path::Path) -> std::path::PathBuf {
    let real = std::fs::read_to_string(spike_dir().join("service/settings-list.toml")).unwrap();
    let filled = real_list_suggesting(
        "narrator = { protocol = \"chat\", url = \"http://127.0.0.1:11434/v1/chat/completions\", model = \"cloud-model\", key_env = \"\", billed = true }\n\
         embedder = { protocol = \"embeddings\", url = \"http://127.0.0.1:8706/v1/embeddings\", model = \"local-embedder\", key_env = \"\", billed = false }\n",
    );
    assert_ne!(real, filled, "the list has a place for packaging's suggestions");
    let p = dir.join("settings-list.toml");
    std::fs::write(&p, filled).unwrap();
    p
}

#[test]
fn an_unbilled_suggestion_is_the_default_and_a_billed_one_is_not_connected() {
    let tmp = tempfile::tempdir().unwrap();
    let roles = tmp.path().join("roles.toml");
    std::fs::write(&roles, ROLES).unwrap();
    let list = list_with_suggestions(tmp.path());
    let s = Settings::open(&list, &roles, &tmp.path().join("settings.json")).expect("opens");
    let all = s.all();
    let emb = &all["settings"]["models.embedder"];
    assert_eq!(emb["default"]["model"], "local-embedder", "unbilled: connects at once: {emb}");
    assert_eq!(emb["value"]["model"], "local-embedder");
    assert_eq!(emb["default"]["width"], 2048, "the width is the task type's");
    let nar = &all["settings"]["models.narrator"];
    assert!(nar["default"].is_null(), "billed: not connected until turned on: {nar}");
    assert!(nar["value"].is_null());
    assert_eq!(nar["suggestion"]["model"], "cloud-model", "the suggestion is offered: {nar}");
    assert_eq!(nar["suggestion"]["billed"], true);
}

#[test]
fn a_broken_suggestion_stops_the_list_from_loading() {
    let tmp = tempfile::tempdir().unwrap();
    let roles = tmp.path().join("roles.toml");
    std::fs::write(&roles, ROLES).unwrap();
    let bad = real_list_suggesting(
        "narrator = { protocol = \"chat\", url = \"ftp://x\", model = \"m\", key_env = \"\", billed = false }\n",
    );
    let list = tmp.path().join("list.toml");
    std::fs::write(&list, bad).unwrap();
    let e = Settings::open(&list, &roles, &tmp.path().join("settings.json")).err().expect("refused");
    assert!(e.contains("models.narrator"), "{e}");
}

/// Settings writes come only from this machine (when `datalake.reachable` is enabled, the service binds every
/// interface, so a write from the network must not change its models). A loopback caller with the launch secret
/// writes; a caller from another address is answered 403 `settings_local_only` on PUT and DELETE, and nothing
/// changes; reading stays open to both.
#[tokio::test]
async fn settings_writes_come_only_from_this_machine() {
    use axum::extract::connect_info::MockConnectInfo;
    use std::net::SocketAddr;

    // the rule itself
    let at = |s: &str| Some(s.parse::<SocketAddr>().unwrap());
    for ok in ["127.0.0.1:5000", "127.1.2.3:5000", "[::1]:5000", "[::ffff:127.0.0.1]:5000"] {
        assert!(service::api::settings_write_allowed(at(ok)), "{ok} is this machine");
    }
    for no in ["192.0.2.10:5000", "10.0.0.2:5000", "0.0.0.0:5000", "[2001:db8::1]:5000", "[::ffff:192.0.2.10]:5000"] {
        assert!(!service::api::settings_write_allowed(at(no)), "{no} is not this machine");
    }
    assert!(!service::api::settings_write_allowed(None), "an unknown caller is refused");

    // from the network: a service whose every caller appears to come from 192.0.2.10
    let tmp = tempfile::tempdir().unwrap();
    let app = app_without_store(tmp.path()).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let remote: SocketAddr = "192.0.2.10:40000".parse().unwrap();
    let router = service::router(app.clone()).layer(MockConnectInfo(remote));
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    let far = Client { base: format!("http://{addr}"), http: reqwest::Client::new(), bearer: Some(app.settings_secret.clone()) };
    let v = far.expect("GET", "/settings/store.model_call_cap", None, 200).await;
    assert_eq!(v["value"], 500, "reading is open: {v}");
    let v = far
        .expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 40, "by": "menu", "base_rev": 0 })), 403)
        .await;
    assert_eq!(v["error"], "settings_local_only", "{v}");
    assert!(v["message"].as_str().unwrap().contains("only from this machine"), "the answer says so: {v}");
    let v = far.expect("DELETE", "/settings/store.model_call_cap", Some(json!({ "by": "menu", "base_rev": 0 })), 403).await;
    assert_eq!(v["error"], "settings_local_only", "{v}");
    assert_eq!(far.expect("GET", "/settings/store.model_call_cap", None, 200).await["value"], 500, "nothing changed");

    // from this machine: the same service, its real caller address (loopback), writes
    let near = client_over(app).await;
    let v = near
        .expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 40, "by": "menu", "base_rev": 0 })), 200)
        .await;
    assert_eq!(v["value"], 40, "{v}");
    assert_eq!(far.expect("GET", "/settings/store.model_call_cap", None, 200).await["value"], 40);
}

#[tokio::test]
async fn dynamic_width_accepts_stripped_roles_auto_probes_and_rejects_stale_before_probe() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use axum::{routing::post, Json, Router};

    let tmp = tempfile::tempdir().unwrap();
    let roles = tmp.path().join("roles.toml");
    // Release-style roles file with width, model, and endpoint stripped from [embedder].
    std::fs::write(
        &roles,
        "[narrator]\n[summarizer]\n[embedder]\nkind = \"embedding\"\nnormalize = true\n",
    )
    .unwrap();

    let mut cfg = common::test_config(tmp.path());
    cfg.roles_file = roles;
    cfg.mem_resilience = true;
    let app = service::build_parts_with_task_embedder(cfg, None, String::new(), None)
        .await
        .expect("builds cleanly with stripped [embedder]");
    let te = app.task_embedder.clone().expect("TaskTypeEmbedder constructed at boot");
    assert_eq!(te.current_width(), None);
    let err = app.embedder.embed(vec!["hello".into()]).await.unwrap_err();
    assert!(err.contains("not connected"), "{err}");

    let hits = std::sync::Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_port = listener.local_addr().unwrap().port();
    let mock_app = Router::new().route(
        "/v1/embeddings",
        post(move |Json(body): Json<Value>| {
            let h = h.clone();
            async move {
                h.fetch_add(1, Ordering::SeqCst);
                let n = body["input"].as_array().map(|a| a.len()).unwrap_or(1);
                let data: Vec<Value> = (0..n)
                    .map(|i| json!({ "index": i, "embedding": vec![0.5_f32; 384] }))
                    .collect();
                Json(json!({ "data": data }))
            }
        }),
    );
    tokio::spawn(async move {
        let _ = axum::serve(listener, mock_app).await;
    });

    let c = client_over(app.clone()).await;
    let url = format!("http://127.0.0.1:{mock_port}/v1/embeddings");

    // 1. Omitted width triggers SSRF-vetted auto-probe, discovers 384, updates TaskTypeEmbedder live.
    let v = c
        .expect(
            "PUT",
            "/settings/models.embedder",
            Some(json!({
                "value": { "protocol": "embeddings", "url": url, "model": "mini-384", "key_env": "" },
                "by": "menu",
                "base_rev": 0
            })),
            200,
        )
        .await;
    assert_eq!(v["value"]["width"], 384, "{v}");
    assert_eq!(te.current_width(), Some(384));
    assert_eq!(hits.load(Ordering::SeqCst), 1, "one probe call discovered width");

    let vecs = app.embedder.embed(vec!["hello".into()]).await.expect("works without restart");
    assert_eq!(vecs[0].len(), 384);

    // 2. Stale base_rev is rejected with 409 BEFORE any network probe.
    let before_stale = hits.load(Ordering::SeqCst);
    let stale = c
        .expect(
            "PUT",
            "/settings/models.embedder",
            Some(json!({
                "value": { "protocol": "embeddings", "url": url, "model": "other", "key_env": "" },
                "by": "menu",
                "base_rev": 0
            })),
            409,
        )
        .await;
    assert_eq!(stale["error"], "stale", "{stale}");
    assert_eq!(hits.load(Ordering::SeqCst), before_stale, "stale write never probes the endpoint");

    // 3. Unreachable endpoint with omitted width returns 400 bad_value promptly.
    let rev = c.rev().await;
    let dead = c
        .expect(
            "PUT",
            "/settings/models.embedder",
            Some(json!({
                "value": { "protocol": "embeddings", "url": "http://127.0.0.1:1/v1/embeddings", "model": "down", "key_env": "" },
                "by": "menu",
                "base_rev": rev
            })),
            400,
        )
        .await;
    assert_eq!(dead["error"], "bad_value", "{dead}");
    assert!(dead["message"].as_str().unwrap().contains("pass width explicitly"), "{dead}");

    // 4. Switching to an explicit new width (1536) succeeds without probing and enqueues one reembed job.
    let before_explicit = hits.load(Ordering::SeqCst);
    let sw = c
        .expect(
            "PUT",
            "/settings/models.embedder",
            Some(json!({
                "value": { "protocol": "embeddings", "url": "http://127.0.0.1:1/v1/embeddings", "model": "wide-1536", "key_env": "", "width": 1536 },
                "by": "menu",
                "base_rev": rev
            })),
            200,
        )
        .await;
    assert_eq!(sw["value"]["width"], 1536, "{sw}");
    assert_eq!(te.current_width(), Some(1536));
    assert_eq!(hits.load(Ordering::SeqCst), before_explicit, "explicit width does not probe");
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let jobs = service::reembed::pending(tmp.path());
    assert_eq!(jobs.len(), 1, "exactly one reembed job queued (no double-enqueue): {jobs:?}");
    assert_eq!(jobs[0].model, "wide-1536");

    // 5. DELETE disconnects the binding without clearing the known width.
    let rev2 = c.rev().await;
    c.expect("DELETE", "/settings/models.embedder", Some(json!({ "by": "menu", "base_rev": rev2 })), 200).await;
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert!(te.binding().is_none());
    assert_eq!(te.current_width(), Some(1536));
}

#[tokio::test]
async fn startup_retry_fails_loud_when_configured_store_is_unreachable() {
    let tmp = tempfile::tempdir().unwrap();
    let roles = tmp.path().join("roles.toml");
    std::fs::write(&roles, "[embedder]\nkind = \"embedding\"\nwidth = 384\n").unwrap();
    let mut cfg = common::test_config(tmp.path());
    cfg.roles_file = roles;
    cfg.mem_resilience = true;
    let settings = service::settings::Settings::open(&cfg.settings_list(), &cfg.roles_path(), &cfg.settings_file())
        .expect("settings open");

    std::env::set_var("DT_STORE_OPEN_TIMEOUT_S", "1");
    let sc = store::StoreConfig {
        endpoint: "http://127.0.0.1:1".into(),
        bucket: "unreachable-test-bucket".into(),
        access_key: "k".into(),
        secret_key: "s".into(),
        region: "us-east-1".into(),
        allow_http: true,
        catalog: "http://127.0.0.1:1".into(),
        namespace: "lance".into(),
        assets_bucket: None,
    };
    let t0 = std::time::Instant::now();
    let err = service::open_and_prepare_store_with_retry(
        &sc,
        store::CacheSizes::default(),
        &cfg,
        &settings,
        "s3://unreachable-test-bucket/lance",
    )
    .await
    .err()
    .expect("unreachable configured store must fail instead of running deaf");
    std::env::remove_var("DT_STORE_OPEN_TIMEOUT_S");
    assert!(err.contains("unreachable after"), "{err}");
    assert!(t0.elapsed() >= std::time::Duration::from_millis(900), "retried across the 1s window");
}

#[tokio::test]
async fn settings_writes_require_owner_only_bearer_token_and_private_permissions() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_without_store(tmp.path()).await;
    let key_path = app.cfg.settings_key_file();
    assert!(key_path.exists(), "settings-key must be written on startup");
    assert_eq!(app.settings_secret.len(), 64, "32 random bytes hex-encoded = 64 hex chars");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = std::fs::metadata(tmp.path()).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, "state_dir must be 0700, got {:o}", dir_mode);
        let key_mode = std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(key_mode, 0o600, "settings-key must be 0600, got {:o}", key_mode);
    }

    let base = serve(app.clone()).await;
    let no_auth = Client { base: base.clone(), http: reqwest::Client::new(), bearer: None };
    let bad_auth = Client { base: base.clone(), http: reqwest::Client::new(), bearer: Some("0".repeat(64)) };
    let good_auth = Client {
        base,
        http: reqwest::Client::new(),
        bearer: Some(std::fs::read_to_string(&key_path).unwrap().trim().to_string()),
    };

    // GET /settings stays open on loopback (Memory Builder reads without bearer).
    let v = no_auth.expect("GET", "/settings", None, 200).await;
    assert_eq!(v["rev"], 0);

    // Loopback PUT/DELETE without bearer or with wrong bearer are rejected 401 unauthorized.
    for client in [&no_auth, &bad_auth] {
        let r = client
            .expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 40, "by": "menu", "base_rev": 0 })), 401)
            .await;
        assert_eq!(r["error"], "unauthorized", "{r}");
        let r = client
            .expect("DELETE", "/settings/store.model_call_cap", Some(json!({ "by": "menu", "base_rev": 0 })), 401)
            .await;
        assert_eq!(r["error"], "unauthorized", "{r}");
    }
    assert_eq!(no_auth.expect("GET", "/settings/store.model_call_cap", None, 200).await["value"], 500);

    // Valid bearer from settings-key succeeds on PUT and DELETE, and writes settings.json with mode 0600.
    let v = good_auth
        .expect("PUT", "/settings/store.model_call_cap", Some(json!({ "value": 40, "by": "menu", "base_rev": 0 })), 200)
        .await;
    assert_eq!(v["value"], 40);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let sf_mode = std::fs::metadata(app.cfg.settings_file()).unwrap().permissions().mode() & 0o777;
        assert_eq!(sf_mode, 0o600, "settings.json must be 0600, got {:o}", sf_mode);
    }
    let rev = good_auth.rev().await;
    good_auth.expect("DELETE", "/settings/store.model_call_cap", Some(json!({ "by": "menu", "base_rev": rev })), 200).await;
}
