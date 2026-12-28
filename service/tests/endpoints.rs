//! Endpoint smoke tests: every route called once against a service started on a spare port,
//! asserting the status code and response shape.
//!
//! The routes that need no store run here with a stub `Embedder` and no store at all; the
//! store-backed ones carry `#[ignore]`, as layer 2 does.

mod common;

use common::*;
use serde_json::{json, Value};
use std::sync::Arc;

const F75: &str = "-home-user-project__f75edf83-e280-43cc-975d-8850fce8b38a";
const RUN: &str = "run_deefcee4b526";
const TILE: &str = "tile:0d9b693519d80340ed013d68";
const POINT: &str = "concept:real-session-transcripts";

struct Client {
    base: String,
    http: reqwest::Client,
}

impl Client {
    async fn call(&self, method: &str, path: &str, body: Option<Value>) -> (u16, String, String) {
        let url = format!("{}{}", self.base, path);
        let mut req = match method {
            "GET" => self.http.get(url),
            "POST" => self.http.post(url),
            "PUT" => self.http.put(url),
            "DELETE" => self.http.delete(url),
            other => panic!("no {other}"),
        };
        if let Some(b) = body {
            req = req.json(&b);
        }
        let r = req.send().await.expect("the service answers");
        let status = r.status().as_u16();
        let ctype = r
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        (status, ctype, r.text().await.unwrap_or_default())
    }

    /// Call a route and assert its status; return the body parsed as JSON.
    async fn expect(&self, method: &str, path: &str, body: Option<Value>, want: u16) -> Value {
        let (status, _ctype, text) = self.call(method, path, body).await;
        assert_eq!(status, want, "{method} {path} answered {status}: {text}");
        serde_json::from_str(&text).unwrap_or(Value::Null)
    }
}

/// Every field a shape names is present.
fn has(v: &Value, fields: &[&str], what: &str) {
    for f in fields {
        assert!(v.get(f).is_some(), "{what} is missing {f}: {v}");
    }
}

#[tokio::test]
async fn every_route_that_needs_no_store() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_without_store(tmp.path()).await;
    let c = Client { base: serve(app).await, http: reqwest::Client::new() };

    // Health
    let v = c.expect("GET", "/health", None, 200).await;
    has(&v, &["ok", "uptime_s", "store", "queue", "embedder", "behind", "pass", "storage_health"], "/health");
    assert_eq!(v["pass"]["running"], false);
    assert!(v["pass"]["kind"].is_null());
    assert!(v["pass"]["started"].is_null());
    assert!(v["pass"]["last"].is_null());
    has(&v["queue"], &["pending", "running", "failed"], "/health.queue");

    // Sessions
    let v = c.expect("GET", "/sessions", None, 200).await;
    has(&v, &["total", "sessions"], "/sessions");
    c.expect("GET", "/sessions/no-such-session", None, 404).await;

    // Queue: every stage name. Upkeep stages (`compact`, `index`, `optimize`, `prune`) are handled
    // automatically by the worker on a table bucket, and the flush runs on the maintenance clock.
    // `read_batch` is the batch read, one process for a list of runs. `collect` keeps its name with no
    // tool behind it: orphan collection is run manually during maintenance.
    let v = c.expect("GET", "/queue", None, 200).await;
    let stages = v["stages"].as_array().expect("stages");
    assert_eq!(stages.len(), 12, "the Manager lists every stage name (F18 B: `loose_ends`)");
    for s in stages {
        has(&s, &["stage", "paused", "has_tool", "parallelism", "pending", "running", "failed", "now", "last"], "a stage row");
    }
    let with_tool: Vec<&str> = stages
        .iter()
        .filter(|s| s["has_tool"].as_bool().unwrap())
        .map(|s| s["stage"].as_str().unwrap())
        .collect();
    // The eight stages declared in stages.toml, in the order STAGE_NAMES lists them.
    assert_eq!(
        with_tool,
        ["intake", "narrate", "title", "read", "read_batch", "measure", "restore_point", "loose_ends"],
        "the stages with a tool: {with_tool:?}"
    );

    // Enqueue: 202 for a stage with a tool, 409 no_tool for one without
    let v = c.expect("POST", "/queue/enqueue", Some(json!({ "stage": "measure" })), 202).await;
    has(&v, &["id", "stage", "source_kind", "status", "host", "token", "writer"], "a Job");
    let job = v["id"].as_str().unwrap().to_string();
    let v = c.expect("POST", "/queue/enqueue", Some(json!({ "stage": "tile" })), 409).await;
    assert_eq!(v["error"], "no_tool");

    // Jobs
    let v = c.expect("GET", "/jobs", None, 200).await;
    has(&v, &["total", "jobs"], "/jobs");
    c.expect("GET", &format!("/jobs/{job}"), None, 200).await;
    c.expect("GET", "/jobs/job:000000000000", None, 404).await;
    let (status, ctype, _) = c.call("GET", &format!("/jobs/{job}/log"), None).await;
    assert_eq!(status, 200);
    assert!(ctype.starts_with("text/plain"), "a log is text/plain, not {ctype}");
    let v = c.expect("POST", &format!("/jobs/{job}/retry"), Some(json!({})), 409).await;
    assert_eq!(v["error"], "not_failed", "a pending job cannot be retried");

    // Pause, resume, retry a stage; reload the stage file
    c.expect("POST", "/queue/narrate/pause", Some(json!({})), 200).await;
    let v = c.expect("GET", "/queue", None, 200).await;
    assert!(v["stages"].as_array().unwrap().iter().any(|s| s["stage"] == "narrate" && s["paused"] == true));
    c.expect("POST", "/queue/narrate/resume", Some(json!({})), 200).await;
    let v = c.expect("POST", "/queue/narrate/retry", Some(json!({})), 200).await;
    has(&v, &["retried"], "/queue/{stage}/retry");
    let v = c.expect("POST", "/queue/reload", Some(json!({})), 200).await;
    assert_eq!(v["stages"].as_array().unwrap().len(), 8, "eight stages have an entry");

    // The maintenance pass needs a table-bucket store: with none, it says so and flushes nothing.
    let v = c.expect("POST", "/maintain", Some(json!({})), 409).await;
    assert_eq!(v["error"], "not_a_table_bucket");

    // Views
    c.expect("GET", "/views", None, 200).await;
    let v = c
        .expect(
            "PUT",
            "/views/a%20smoke%20view",
            Some(json!({ "table": "nodes", "where": "", "order_by": "", "dir": "asc" })),
            200,
        )
        .await;
    assert!(v["views"]["a smoke view"].is_object(), "the view was saved: {v}");
    let v = c.expect("DELETE", "/views/a%20smoke%20view", None, 200).await;
    assert!(v["views"]["a smoke view"].is_null(), "and removed again");

    // Writers
    let v = c.expect("GET", "/writers", None, 200).await;
    has(&v, &["writers"], "/writers");
    let v = c.expect("GET", "/writers/claude-code/requests", None, 200).await;
    has(&v, &["requests"], "/writers/{w}/requests");

    // Tables, with no store open
    let v = c.expect("GET", "/tables", None, 200).await;
    has(&v, &["tables"], "/tables");

    // The GUI itself
    let (status, ctype, body) = c.call("GET", "/", None).await;
    assert_eq!(status, 200);
    assert!(ctype.starts_with("text/html"), "GET / is html, not {ctype}");
    assert!(body.contains("id=\"app\""), "the page mounts the GUI");
}

#[tokio::test]
async fn search_says_502_when_the_embedder_cannot_be_reached() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_with_a_dead_embedder(tmp.path()).await;
    let c = Client { base: serve(app).await, http: reqwest::Client::new() };
    let v = c
        .expect("POST", "/search", Some(json!({ "question": "anything", "scope": "both", "k": 5 })), 502)
        .await;
    assert_eq!(v["error"], "embedder_down");
    has(&v, &["error", "message", "detail"], "an error body");
    assert!(v["detail"]["url"].as_str().unwrap().contains("9599"));
}

#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn every_route_that_needs_the_store() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_with_store(tmp.path()).await;
    // The session list answers from the index, so the smoke test waits for the one scan it needs.
    if let Some(store) = app.store.clone() {
        app.sessions.build(&store).await.expect("the session scan");
    }
    let app_for_reaping = app.clone();
    let c = Client { base: serve(app).await, http: reqwest::Client::new() };

    // Sessions
    let v = c.expect("GET", "/sessions?limit=5", None, 200).await;
    assert!(v["total"].as_u64().unwrap() > 0);
    let row = &v["sessions"][0];
    has(&row, &["session", "source", "title", "sentence", "created", "first_ts", "last_ts",
                "messages", "beats", "runs", "last_received"], "a SessionRow");
    let v = c.expect("GET", &format!("/sessions/{F75}"), None, 200).await;
    has(&v, &["cursor", "runs"], "one session");
    let v = c.expect("GET", &format!("/sessions/{F75}/cursor"), None, 200).await;
    has(&v, &["session", "count", "hash"], "a cursor");
    let v = c.expect("GET", &format!("/sessions/{F75}/messages?limit=3"), None, 200).await;
    has(&v, &["total", "offset", "limit", "rows"], "a message page");

    let corpus = "-home-user-project__88c20d20-2425-44b1-9106-3e53d45bc804";
    let v = c.expect("GET", &format!("/sessions/{corpus}/tiles?rank=16"), None, 200).await;
    has(&v, &["run", "rank", "ranks", "tiles"], "a tile page");
    assert!(!v["tiles"].as_array().unwrap().is_empty());

    // Intake: an accept that writes nothing, a conflict, and a refusal
    let (count, hash) = {
        let v = c.expect("GET", &format!("/sessions/{F75}/cursor"), None, 200).await;
        (v["count"].as_u64().unwrap(), v["hash"].as_str().unwrap().to_string())
    };
    let noop = json!({
        "writer": "smoke-test", "session": F75, "source": "claude-code", "title": "", "project": "",
        "created": "", "is_subagent": false,
        "cursor": { "count": count, "hash": hash }, "from": count, "messages": [], "after": hash
    });
    let v = c.expect("POST", "/intake/session", Some(noop), 202).await;
    has(&v, &["session", "from", "received", "count", "hash", "job"], "an accepted post");
    assert_eq!(v["received"], 0, "the smoke test's post writes no message");
    // The jobs table is shared: reap the row here rather than leave a pending one behind for
    // whichever service is running to pick up.
    app_for_reaping.queue.run_pending_intake(F75).await;

    let mut stale = c
        .expect("GET", &format!("/sessions/{F75}/cursor"), None, 200)
        .await;
    stale = json!({
        "writer": "smoke-test", "session": F75, "source": "claude-code", "title": "", "project": "",
        "created": "", "is_subagent": false,
        "cursor": { "count": 0, "hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
        "from": 0, "messages": [], "after": stale["hash"]
    });
    let v = c.expect("POST", "/intake/session", Some(stale), 409).await;
    assert_eq!(v["error"], "cursor_mismatch");
    has(&v["detail"]["service_cursor"], &["count", "hash"], "the service's cursor");

    let bad = json!({
        "writer": "smoke-test", "session": "has'a quote", "source": "", "title": "", "project": "",
        "created": "", "is_subagent": false, "cursor": { "count": 0, "hash": "x" },
        "from": 0, "messages": [], "after": "x"
    });
    let v = c.expect("POST", "/intake/session", Some(bad), 400).await;
    assert_eq!(v["error"], "invalid");
    assert!(v["detail"]["reasons"].as_array().unwrap().len() > 0);

    // Express
    let v = c.expect("POST", "/express", Some(json!({ "run": RUN, "budget": 3000 })), 200).await;
    has(&v, &["run", "session", "n", "window", "slots", "cover", "text", "served_from", "ms"], "an express");
    c.expect("POST", "/express", Some(json!({ "run": "run_nope", "budget": 3000 })), 404).await;
    c.expect("POST", "/express", Some(json!({ "run": RUN, "budget": 3000, "start": 9000, "end": 9999 })), 400).await;

    // Search
    let (status, _, text) = c.call("POST", "/search", Some(json!({ "question": "memory", "scope": "both", "k": 3 }))).await;
    assert!(status == 200 || status == 502, "search answered {status}: {text}");
    if status == 200 {
        let v: Value = serde_json::from_str(&text).unwrap();
        has(&v, &["question", "scope", "k", "hits", "excluded_empty", "ms"], "a search");
    }

    // Blocks and points
    let v = c.expect("GET", &format!("/block?id={TILE}"), None, 200).await;
    has(&v, &["id", "kind", "run", "session", "rank", "seq", "lo", "hi", "text", "ts", "edges"], "a block");
    c.expect("GET", "/block?id=tile:000000000000000000000000", None, 404).await;
    let v = c.expect("GET", &format!("/point?id={POINT}"), None, 200).await;
    has(&v, &["id", "category", "title", "text", "project", "ts_first", "ts_last", "minted_by", "edges_out", "edges_in"], "a point");
    c.expect("GET", "/point?id=concept:no-such-point-at-all", None, 404).await;

    // Documents
    let v = c.expect("GET", "/documents", None, 200).await;
    let docs = v["documents"].as_array().expect("documents");
    assert!(!docs.is_empty());
    has(&docs[0], &["id", "title", "project", "ts_first", "ts_last", "read_under", "edges"], "a document");
    let id = docs[0]["id"].as_str().unwrap().to_string();
    let v = c.expect("GET", &format!("/document?id={}", urlencoding(&id)), None, 200).await;
    has(&v, &["id", "title", "edges_out"], "one document");
    c.expect("GET", "/document?id=object:docs/no-such-document.md", None, 404).await;

    // Tables
    let v = c.expect("GET", "/tables", None, 200).await;
    assert_eq!(v["tables"].as_array().unwrap().len(), 13, "thirteen tables");
    let v = c.expect("GET", "/table/narrative_summary?limit=3", None, 200).await;
    has(&v, &["table", "total", "offset", "limit", "columns", "hidden", "rows", "where", "sorted"], "a table page");
    let v = c.expect("GET", "/table/nodes?limit=1", None, 200).await;
    assert!(v["hidden"].as_array().unwrap().iter().any(|h| h == "vector"), "the vector column is withheld");
    let v = c.expect("GET", "/table/nodes?where=this%20is%20not%20sql", None, 400).await;
    assert_eq!(v["error"], "bad_where");
    c.expect("GET", "/table/no_such_table", None, 404).await;
}

/// The little of URL encoding a document id needs.
fn urlencoding(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' | '.' | '~' | ':' => c.to_string(),
            other => other.to_string().bytes().map(|b| format!("%{b:02X}")).collect(),
        })
        .collect()
}

/// The asset door's two refusals, and the GUI's files beside it.
///
/// Both refusals are decided before the store is ever asked — a missing `kind` and an empty body
/// are bad requests whether or not the service has a store open — so this layer can see them.
#[tokio::test]
async fn the_asset_door_refuses_a_bad_request_and_does_not_shadow_the_gui() {
    let tmp = tempfile::tempdir().unwrap();
    let web = tempfile::tempdir().unwrap();
    std::fs::write(web.path().join("index.html"), "<!doctype html><title>gui</title>").unwrap();
    std::fs::create_dir_all(web.path().join("assets")).unwrap();
    let css = "/* the GUI's own file, under /assets/ */\n";
    std::fs::write(web.path().join("assets/app.css"), css).unwrap();

    let app = app_with_web_dir(tmp.path(), web.path()).await;
    let base = serve(app).await;
    let http = reqwest::Client::new();

    // No kind: 400 invalid, and the body never reaches the store.
    let r = http
        .post(format!("{base}/intake/asset"))
        .header("content-type", "image/png")
        .body(vec![1u8, 2, 3])
        .send()
        .await
        .expect("the service answers");
    assert_eq!(r.status().as_u16(), 400, "a post with no kind is a bad request");
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["error"], json!("invalid"), "{v}");

    // A kind but no bytes: 400 invalid.
    let r = http
        .post(format!("{base}/intake/asset?kind=image"))
        .header("content-type", "image/png")
        .body(Vec::<u8>::new())
        .send()
        .await
        .expect("the service answers");
    assert_eq!(r.status().as_u16(), 400, "an empty body is a bad request");
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["error"], json!("invalid"), "{v}");

    // `/asset/{sha}` is singular: `/assets/*` is still the GUI's folder.
    let r = reqwest::get(format!("{base}/assets/app.css")).await.expect("the service answers");
    assert_eq!(r.status().as_u16(), 200, "a GUI file under /assets/ still answers");
    assert_eq!(r.text().await.unwrap(), css, "and it is the file, not the page");
}

/// `/express` passes the ask on to the Memory Builder Service and keeps its answer in the express cache; when
/// the Memory Builder Service is not answering it says so, and what the cache holds is still answered.
#[tokio::test]
async fn express_passes_the_ask_on_and_serves_its_cache_when_the_memory_builder_is_down() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    // a stand-in Memory Builder Service: one canned answer, counting the asks it is given
    let asks = Arc::new(AtomicUsize::new(0));
    let seen = asks.clone();
    let stand_in = axum::Router::new().route(
        "/express",
        axum::routing::post(move |axum::Json(ask): axum::Json<Value>| {
            let seen = seen.clone();
            async move {
                seen.fetch_add(1, Ordering::SeqCst);
                if ask["run"] == "run_nope" {
                    return (axum::http::StatusCode::NOT_FOUND, axum::Json(json!({ "error": "no_run", "message": "no run with that id" })));
                }
                (axum::http::StatusCode::OK, axum::Json(json!({
                    "run": ask["run"], "session": "s", "n": 8, "window": [0, 8], "slots": 4,
                    "cover": [{ "rank": 4, "index": 0, "lo": 0, "hi": 3, "id": "tile:x", "tokens": 3, "state": "complete", "start": 0 }],
                    "text": "one", "served_from": "store", "ms": 1, "tokens_asked": ask["budget"], "tokens_returned": 3,
                    "mode_seen": ask["mode"], "build_rank_seen": ask["build_rank"],
                })))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = tokio::spawn(async move {
        let _ = axum::serve(listener, stand_in).await;
    });
    let tmp = tempfile::tempdir().unwrap();
    let c = Client {
        base: serve(app_with_memory_builder(tmp.path(), &format!("http://{addr}")).await).await,
        http: reqwest::Client::new(),
    };
    let ask = json!({ "run": "run_x", "budget": 3000, "mode": "linear" });
    let v = c.expect("POST", "/express", Some(ask.clone()), 200).await;
    has(&v, &["run", "session", "n", "window", "slots", "cover", "text", "served_from", "ms", "tokens_returned"], "an express");
    assert_eq!((v["served_from"].as_str(), v["mode_seen"].as_str()), (Some("store"), Some("uniform")));
    let v = c.expect("POST", "/express", Some(ask.clone()), 200).await;
    assert_eq!(v["served_from"], "cache");
    assert_eq!(asks.load(Ordering::SeqCst), 1, "a repeated ask is the cache's");
    let v = c.expect("POST", "/express", Some(json!({ "run": "run_nope", "budget": 3000 })), 404).await;
    assert_eq!(v["error"], "no_run", "its errors are passed on as they are");
    c.expect("POST", "/express", Some(json!({ "run": "run_x", "budget": 3000, "mode": "sideways" })), 400).await;
    // Rank target: the mode and the rank being built are passed on, and each rank
    // being built is its own cache entry.
    for r in [16, 64] {
        let rt = json!({ "run": "run_x", "budget": 3000, "mode": "rank_target", "build_rank": r, "start": 0, "end": 8 });
        let v = c.expect("POST", "/express", Some(rt), 200).await;
        assert_eq!((v["mode_seen"].as_str(), v["build_rank_seen"].as_u64(), v["served_from"].as_str()),
                   (Some("rank_target"), Some(r), Some("store")));
    }
    let v = c.expect("POST", "/express", Some(json!({ "run": "run_x", "budget": 3000, "mode": "uniform", "build_rank": 16 })), 200).await;
    assert!(v["build_rank_seen"].is_null(), "only Rank target takes a rank being built");

    stop.abort();
    let _ = stop.await;
    let v = c.expect("POST", "/express", Some(json!({ "run": "run_x", "budget": 8000 })), 503).await;
    assert_eq!(v["error"], "memory_builder_down");
    let v = c.expect("POST", "/express", Some(ask), 200).await;
    assert_eq!(v["served_from"], "cache", "the cache is still answered");
}

#[tokio::test]
async fn loopback_browser_protections_reject_rebind_nocors_and_harden_assets() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_without_store(tmp.path()).await;
    let base = serve(app).await;
    let http = reqwest::Client::new();

    // 1. Spoofed Host header (DNS rebinding) is rejected on both GET and PUT routes.
    let r = http
        .get(format!("{base}/health"))
        .header("host", "evil.example:8701")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403, "spoofed Host on GET /health must be 403");

    let r = http
        .put(format!("{base}/settings/models.embedder"))
        .header("host", "localhost.evil.example:8701")
        .header("content-type", "application/json")
        .body(r#"{"value":null,"by":"menu","base_rev":0}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403, "spoofed Host on PUT /settings must be 403");

    // 2. Cross-origin no-cors text/plain POST is rejected.
    let r = http
        .post(format!("{base}/intake/session"))
        .header("origin", "https://evil.example")
        .header("sec-fetch-site", "cross-site")
        .header("content-type", "text/plain;charset=UTF-8")
        .body(r#"{"session":"injected"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403, "cross-origin no-cors POST must be 403");

    // 3. Even without Origin, non-JSON text/plain POST to a JSON mutating route is rejected (415).
    let r = http
        .post(format!("{base}/intake/session"))
        .header("content-type", "text/plain")
        .body(r#"{"session":"injected"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 415, "text/plain POST to /intake/session must be 415");

    // 4. Cross-origin empty-body POST to pause a queue stage is rejected (403).
    let r = http
        .post(format!("{base}/queue/intake/pause"))
        .header("origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403, "cross-origin queue pause must be 403");

    // 5. Uploaded text/html and image/svg+xml assets are served as sandboxed attachment octet-stream,
    //    while allowlisted image/png is served inline with nosniff + sandbox CSP + no-store.
    let pending = tmp.path().join("assets").join("pending");
    std::fs::create_dir_all(&pending).unwrap();

    let html_sha = "a".repeat(64);
    std::fs::write(pending.join(format!("{html_sha}.bin")), b"<script>alert(1)</script>").unwrap();
    std::fs::write(
        pending.join(format!("{html_sha}.json")),
        r#"{"kind":"document","mime":"text/html; charset=utf-8","byte_len":25,"posted":"2026-01-01T00:00:00Z"}"#,
    )
    .unwrap();
    let r = http.get(format!("{base}/asset/{html_sha}")).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(r.headers().get("content-type").unwrap(), "application/octet-stream");
    assert_eq!(r.headers().get("x-content-type-options").unwrap(), "nosniff");
    assert_eq!(r.headers().get("content-security-policy").unwrap(), "default-src 'none'; sandbox");
    assert_eq!(r.headers().get("cache-control").unwrap(), "no-store");
    let disp = r.headers().get("content-disposition").unwrap().to_str().unwrap();
    assert!(disp.starts_with("attachment;"), "HTML asset must force attachment: {disp}");

    let svg_sha = "b".repeat(64);
    std::fs::write(pending.join(format!("{svg_sha}.bin")), b"<svg onload=alert(1)/>").unwrap();
    std::fs::write(
        pending.join(format!("{svg_sha}.json")),
        r#"{"kind":"image","mime":"image/svg+xml","byte_len":22,"posted":"2026-01-01T00:00:00Z"}"#,
    )
    .unwrap();
    let r = http.get(format!("{base}/asset/{svg_sha}")).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(r.headers().get("content-type").unwrap(), "application/octet-stream");
    assert!(
        r.headers().get("content-disposition").unwrap().to_str().unwrap().starts_with("attachment;"),
        "SVG asset must force attachment"
    );

    let png_sha = "c".repeat(64);
    std::fs::write(pending.join(format!("{png_sha}.bin")), b"\x89PNG\r\n\x1a\n").unwrap();
    std::fs::write(
        pending.join(format!("{png_sha}.json")),
        r#"{"kind":"image","mime":"image/png","byte_len":8,"posted":"2026-01-01T00:00:00Z"}"#,
    )
    .unwrap();
    let r = http.get(format!("{base}/asset/{png_sha}")).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(r.headers().get("content-type").unwrap(), "image/png");
    assert_eq!(r.headers().get("content-disposition").unwrap(), "inline");
    assert_eq!(r.headers().get("x-content-type-options").unwrap(), "nosniff");
    assert_eq!(r.headers().get("content-security-policy").unwrap(), "default-src 'none'; sandbox");
    assert_eq!(r.headers().get("cache-control").unwrap(), "no-store");

    // 6. Path traversal in /jobs/:id/progress is rejected and writes nothing outside state/jobs/.
    let r = http
        .post(format!("{base}/jobs/..%2F..%2Fescaped/progress"))
        .header("content-type", "application/json")
        .body(r#"{"phase":"x"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 400, "path traversal job id must be 400");
    assert!(!tmp.path().join("escaped.log").exists());
    assert!(!tmp.path().parent().unwrap().join("escaped.log").exists());

    // 7. Browser-originated GET /work (Sec-Fetch-Site or Origin) is rejected with 403 so a
    //    hostile tab cannot evict the Memory Builder's stream.
    let r = http
        .get(format!("{base}/work"))
        .header("sec-fetch-site", "cross-site")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403, "cross-site GET /work must be 403");

    let r = http
        .get(format!("{base}/work"))
        .header("origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403, "Origin-bearing GET /work must be 403");
}

#[tokio::test]
async fn asset_upload_enforces_streaming_size_cap_and_cleans_spill_file() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_without_store(tmp.path()).await;
    let base = serve(app).await;
    let http = reqwest::Client::new();

    std::env::set_var("DT_MAX_ASSET_BYTES", "64");
    let r = http
        .post(format!("{base}/intake/asset?kind=image"))
        .header("content-type", "application/octet-stream")
        .body(vec![b'x'; 128])
        .send()
        .await
        .unwrap();
    std::env::remove_var("DT_MAX_ASSET_BYTES");

    assert_eq!(r.status().as_u16(), 413, "oversized asset must be rejected with 413");
    let v: serde_json::Value = r.json().await.unwrap();
    assert_eq!(v["error"], "payload_too_large", "{v}");
    let leftovers: Vec<_> = std::fs::read_dir(tmp.path().join("assets"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("part"))
        .collect();
    assert!(leftovers.is_empty(), "spill file must be cleaned up on 413: {leftovers:?}");
}

#[cfg(target_os = "linux")]
#[test]
fn harden_process_disables_dumpable_flag() {
    service::harden_process();
    assert_eq!(service::dumpable_flag(), 0, "PR_GET_DUMPABLE must be 0 after harden_process()");
}

#[tokio::test]
async fn pass_and_cleanup_endpoints_enforce_guards_and_surface_health() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_without_store(tmp.path()).await;
    let base = serve(app.clone()).await;
    let http = reqwest::Client::new();

    // 1. Browser headers (Origin / Sec-Fetch-Site) and bad Host are refused with 403.
    for path in ["/pass/run", "/cleanup/run"] {
        let r = http
            .post(format!("{base}{path}"))
            .header("origin", "https://evil.example")
            .header("content-type", "application/json")
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 403, "Origin-bearing POST {path} must be 403");

        let r = http
            .post(format!("{base}{path}"))
            .header("sec-fetch-site", "same-origin")
            .header("content-type", "application/json")
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 403, "Sec-Fetch-Site POST {path} must be 403");

        let r = http
            .post(format!("{base}{path}"))
            .header("host", "evil.example:8701")
            .header("content-type", "application/json")
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 403, "bad Host POST {path} must be 403");

        let r = http
            .post(format!("{base}{path}"))
            .header("content-type", "text/plain")
            .body("x")
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 415, "non-JSON POST {path} must be 415");

        if path == "/cleanup/run" {
            let unauth = http
                .post(format!("{base}{path}"))
                .header("content-type", "application/json")
                .body("{}")
                .send()
                .await
                .unwrap();
            assert_eq!(unauth.status().as_u16(), 401, "unauthenticated POST /cleanup/run must be 401");
        }

        // Without an open store, server-to-server trigger fails cleanly with 500 no_store.
        let mut req = http
            .post(format!("{base}{path}"))
            .header("content-type", "application/json")
            .body("{}");
        if path == "/cleanup/run" {
            req = req.header("authorization", format!("Bearer {}", app.settings_secret));
        }
        let r = req.send().await.unwrap();
        assert_eq!(r.status().as_u16(), 500, "storeless POST {path} must be 500");
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"], "no_store", "{v}");
    }

    // 2. Model configuration helper transitions cleanly from false to true when a valid binding is set.
    assert!(!service::pass::model_configured(&app.settings, "models.narrator"));
    app.settings
        .write(
            "models.narrator",
            Some(&json!({
                "protocol": "chat",
                "url": "http://127.0.0.1:11434/v1/chat/completions",
                "model": "stub-model",
                "key_env": "",
            })),
            Some(&json!("menu")),
            Some(&json!(0)),
        )
        .expect("set valid models.narrator");
    assert!(service::pass::model_configured(&app.settings, "models.narrator"));

    // 3. Active single-flight pass state surfaces cleanly in GET /health and finishes to `last`.
    let guard = app.pass.try_start("pass", true).unwrap();
    let h: Value = http.get(format!("{base}/health")).send().await.unwrap().json().await.unwrap();
    assert_eq!(h["pass"]["running"], true);
    assert_eq!(h["pass"]["kind"], "pass");
    assert!(h["pass"]["started"].as_str().is_some());
    guard.finish(true, None);
    let h: Value = http.get(format!("{base}/health")).send().await.unwrap().json().await.unwrap();
    assert_eq!(h["pass"]["running"], false);
    assert!(h["pass"]["kind"].is_null());
    assert_eq!(h["pass"]["last"]["kind"], "pass");
    assert_eq!(h["pass"]["last"]["ok"], true);
    assert!(h["pass"]["last"]["error"].is_null());
}

#[tokio::test]
#[ignore]
async fn pass_and_cleanup_endpoints_run_on_real_store() {
    let tmp = tempfile::tempdir().unwrap();
    let stages = tmp.path().join("stages.toml");
    // Fast deterministic distil command that sleeps briefly so we can assert 409 already_running
    // while in-flight, without calling external LLM models during the automated store test.
    std::fs::write(
        &stages,
        "[pass]\ncwd = \".\"\ndistil = [\"sh\", \"-c\", \"sleep 0.5\"]\n",
    )
    .unwrap();

    let cfg = dofm::StoreConfig::from_env().expect("the spike's .env must be loaded for this test");
    let uri = cfg.uri();
    let store = dofm::Store::open(&cfg).await.expect("the store copy must open");
    let embedder: Arc<dyn service::search::Embedder> =
        Arc::new(service::search::StubEmbedder { vector: vec![0.0; 2048] });
    let mut sc = test_config(tmp.path());
    sc.stages_file = stages;
    sc.spike_dir = tmp.path().to_path_buf();
    sc.overrides.pass_distil = Some(true);
    let app = service::build_parts_with(sc, Some(store), uri, embedder, None)
        .await
        .expect("the service must build");
    let base = serve(app.clone()).await;
    let http = reqwest::Client::new();

    // 1. No models configured yet -> POST /pass/run returns 409 no_models_configured.
    let r = http
        .post(format!("{base}/pass/run"))
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 409, "unconfigured models must return 409");
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["error"], "no_models_configured", "{v}");

    // 2. Configure narrator model via settings (in-process write), connect a stub distiller stream
    //    so DT_DISTILL=service never blocks, and trigger POST /pass/run -> 202.
    let _distiller_conn = app.queue.distiller.connect();
    app.settings
        .write(
            "models.narrator",
            Some(&json!({
                "protocol": "chat",
                "url": "http://127.0.0.1:11434/v1/chat/completions",
                "model": "stub-model",
                "key_env": "",
            })),
            Some(&json!("menu")),
            Some(&json!(0)),
        )
        .expect("set models.narrator");
    let r = http
        .post(format!("{base}/pass/run"))
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 202, "first POST /pass/run must return 202");
    let started: Value = r.json().await.unwrap();
    assert_eq!(started["ok"], true);
    assert_eq!(started["kind"], "pass");
    assert_eq!(started["status"], "running");
    assert_eq!(started["distil"], true);

    // 3. Duplicate POST /pass/run and POST /cleanup/run while running both return 409 already_running.
    //    Also verify POST /cleanup/run rejects missing Bearer token with 401.
    let unauth_cleanup = http
        .post(format!("{base}/cleanup/run"))
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_cleanup.status().as_u16(), 401, "POST /cleanup/run without Bearer token must be 401");

    for path in ["/pass/run", "/cleanup/run"] {
        let mut req = http
            .post(format!("{base}{path}"))
            .header("content-type", "application/json")
            .body("{}");
        if path == "/cleanup/run" {
            req = req.header("authorization", format!("Bearer {}", app.settings_secret));
        }
        let r = req.send().await.unwrap();
        assert_eq!(r.status().as_u16(), 409, "concurrent POST {path} must return 409");
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"], "already_running", "{v}");
        assert_eq!(v["detail"]["kind"], "pass", "{v}");
    }

    // 4. Wait for completion and verify GET /health shows idle + last completed pass.
    let mut last_health = Value::Null;
    for _ in 0..80 {
        last_health = http.get(format!("{base}/health")).send().await.unwrap().json().await.unwrap();
        if last_health["pass"]["running"] == false && last_health["pass"]["last"].is_object() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert_eq!(last_health["pass"]["running"], false, "{last_health}");
    assert_eq!(last_health["pass"]["last"]["kind"], "pass", "{last_health}");
    assert_eq!(last_health["pass"]["last"]["ok"], true, "{last_health}");

    // 5. Immediate re-trigger hits 429 cooldown.
    let r = http
        .post(format!("{base}/cleanup/run"))
        .header("authorization", format!("Bearer {}", app.settings_secret))
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 429, "immediate trigger after pass must hit 429 cooldown");
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["error"], "cooldown", "{v}");
    assert_eq!(v["code"], "cooldown", "{v}");
    assert!(v["retry_after_seconds"].as_u64().is_some_and(|n| n >= 1), "{v}");

    // 6. On a fresh zero-model store, POST /cleanup/run succeeds (202) and finishes cleanly.
    let tmp2 = tempfile::tempdir().unwrap();
    let store2 = dofm::Store::open(&cfg).await.expect("second store handle must open");
    let app2 = service::build_parts_with(
        test_config(tmp2.path()),
        Some(store2),
        cfg.uri(),
        Arc::new(service::search::StubEmbedder { vector: vec![0.0; 2048] }),
        None,
    )
    .await
    .expect("second service must build");
    let secret2 = app2.settings_secret.clone();
    let base2 = serve(app2).await;
    let r = http
        .post(format!("{base2}/cleanup/run"))
        .header("authorization", format!("Bearer {secret2}"))
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 202, "POST /cleanup/run must succeed with zero models");
    let started2: Value = r.json().await.unwrap();
    assert_eq!(started2["ok"], true);
    assert_eq!(started2["kind"], "cleanup");
    assert_eq!(started2["status"], "running");
    let mut clean_health = Value::Null;
    for _ in 0..100 {
        clean_health = http.get(format!("{base2}/health")).send().await.unwrap().json().await.unwrap();
        if clean_health["pass"]["running"] == false && clean_health["pass"]["last"].is_object() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert_eq!(clean_health["pass"]["running"], false, "{clean_health}");
    assert_eq!(clean_health["pass"]["last"]["kind"], "cleanup", "{clean_health}");
    assert_eq!(clean_health["pass"]["last"]["ok"], true, "{clean_health}");
}

#[tokio::test]
async fn graceful_shutdown_closes_open_sse_streams_under_one_second() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_without_store(tmp.path()).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");

    let (sig_tx, sig_rx) = tokio::sync::oneshot::channel::<()>();
    let srv = tokio::spawn(service::serve_until(
        listener,
        app.clone(),
        async move {
            let _ = sig_rx.await;
        },
        std::time::Duration::from_secs(5),
    ));

    let http = reqwest::Client::new();
    // Open all three long-lived SSE streams simultaneously (matching Memory Builder + dashboard).
    let mut work_res = http.get(format!("{base}/work")).send().await.unwrap();
    assert_eq!(work_res.status().as_u16(), 200);
    let mut settings_res = http.get(format!("{base}/settings/events")).send().await.unwrap();
    assert_eq!(settings_res.status().as_u16(), 200);
    // Read the initial `all` event so the stream is confirmed active inside its receive loop.
    let first_chunk = settings_res.chunk().await.unwrap().expect("initial settings SSE chunk");
    assert!(!first_chunk.is_empty());
    let mut events_res = http.get(format!("{base}/events")).send().await.unwrap();
    assert_eq!(events_res.status().as_u16(), 200);

    // Wait briefly until /work has registered the connected distiller stream.
    for _ in 0..40 {
        if app.queue.distiller.connected() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(app.queue.distiller.connected(), "/work stream must be connected before shutdown");

    let t0 = std::time::Instant::now();
    let _ = sig_tx.send(());

    // Server must finish cleanly in well under 1 second instead of waiting for SSE streams.
    let srv_res = tokio::time::timeout(std::time::Duration::from_secs(1), srv)
        .await
        .expect("server must shut down in < 1s with open SSE streams")
        .expect("server task must not panic");
    srv_res.expect("serve_until must return Ok(())");
    assert!(t0.elapsed() < std::time::Duration::from_secs(1));

    // All three SSE clients observe clean EOF and /work disconnects cleanly.
    while let Some(_) = work_res.chunk().await.unwrap() {}
    while let Some(_) = settings_res.chunk().await.unwrap() {}
    while let Some(_) = events_res.chunk().await.unwrap() {}
    assert!(!app.queue.distiller.connected(), "/work must disconnect on shutdown");
}

#[tokio::test]
async fn backup_endpoints_enforce_auth_guards_and_settings_validation() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_without_store(tmp.path()).await;
    let secret = app.settings_secret.clone();
    let base = serve(app.clone()).await;
    let http = reqwest::Client::new();

    // 1. GET /backup/status returns non-blocking cached status (< 50 ms) with locked contract fields.
    let t0 = std::time::Instant::now();
    let r = http.get(format!("{base}/backup/status")).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert!(t0.elapsed().as_millis() < 200);
    let st: Value = r.json().await.unwrap();
    assert_eq!(st["running"], false);
    assert!(st["destination"].is_null());
    assert_eq!(st["destination_reachable"], false);
    assert_eq!(st["schedule"], "off");
    assert_eq!(st["retention"]["daily"], 7);
    assert_eq!(st["retention"]["weekly"], 4);
    assert!(st["snapshots"].is_array());

    // 2. Cross-site / cross-origin GET /backup/status is refused with 403.
    let r = http
        .get(format!("{base}/backup/status"))
        .header("sec-fetch-site", "cross-site")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403);
    let r = http
        .get(format!("{base}/backup/status"))
        .header("origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403);

    // 3. POST /backup/run enforces Content-Type: application/json (415), cross-site block (403),
    //    Bearer auth (401), and rejects ad-hoc destination override body (400).
    let r = http
        .post(format!("{base}/backup/run"))
        .header("authorization", format!("Bearer {secret}"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 415, "missing Content-Type on POST /backup/run must be 415");

    let r = http
        .post(format!("{base}/backup/run"))
        .header("sec-fetch-site", "cross-site")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {secret}"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403, "cross-site POST /backup/run must be 403");

    let r = http
        .post(format!("{base}/backup/run"))
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 401, "unauthenticated POST /backup/run must be 401");

    let r = http
        .post(format!("{base}/backup/run"))
        .header("authorization", format!("Bearer {secret}"))
        .header("content-type", "application/json")
        .body(r#"{"destination":"/mnt/usb/other"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 400, "ad-hoc destination override on POST /backup/run must be 400");
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["code"], "invalid_body", "{v}");

    // 4. PUT /settings/backup.* validates destination paths & types strictly before writing.
    let bad_dest = http
        .put(format!("{base}/settings/backup.destination"))
        .header("authorization", format!("Bearer {secret}"))
        .header("content-type", "application/json")
        .body(json!({ "value": "/etc/pioneer-backups", "by": "editor", "base_rev": 0 }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(bad_dest.status().as_u16(), 400, "/etc must be refused on PUT /settings/backup.destination");

    let bad_sched = http
        .put(format!("{base}/settings/backup.schedule"))
        .header("authorization", format!("Bearer {secret}"))
        .header("content-type", "application/json")
        .body(json!({ "value": "hourly", "by": "editor", "base_rev": 0 }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(bad_sched.status().as_u16(), 400, "invalid backup.schedule choice must be 400");

    let ok_sched = http
        .put(format!("{base}/settings/backup.schedule"))
        .header("authorization", format!("Bearer {secret}"))
        .header("content-type", "application/json")
        .body(json!({ "value": "daily", "by": "editor", "base_rev": 0 }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(ok_sched.status().as_u16(), 200);

    let ok_dest = http
        .put(format!("{base}/settings/backup.destination"))
        .header("authorization", format!("Bearer {secret}"))
        .header("content-type", "application/json")
        .body(json!({ "value": "/mnt/usb-backup/pioneer-memory", "by": "editor", "base_rev": 1 }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(ok_dest.status().as_u16(), 200);

    // Status reflects updated schedule, destination, and computed next_scheduled immediately.
    let st2: Value = http.get(format!("{base}/backup/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!(st2["schedule"], "daily");
    assert_eq!(st2["destination"], "/mnt/usb-backup/pioneer-memory");
    assert!(st2["next_scheduled"].as_str().is_some(), "{st2}");
}
#[tokio::test]
async fn health_endpoint_surfaces_injected_pass_and_buffer_failures_and_clears_on_recovery() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_without_store(tmp.path()).await;
    let base = serve(app.clone()).await;
    let c = Client { base, http: reqwest::Client::new() };

    // Clean store -> HTTP 200, status "ok", ok true, empty issues[], path-free backup summary.
    let v = c.expect("GET", "/health", None, 200).await;
    assert_eq!(v["status"], "ok");
    assert_eq!(v["ok"], true);
    assert_eq!(v["issues"].as_array().unwrap().len(), 0);
    assert_eq!(v["backup"]["configured"], false);
    assert!(v["backup"].get("destination").is_none(), "backup health summary must omit raw paths");

    // Inject a failing hourly pass (with sensitive internal text) + 2 consecutive stalled flushes.
    app.pass
        .try_start("pass", false)
        .unwrap()
        .finish(false, Some("vectorize_pre: /private/path node \"object:narration:uuid/001\" failed".into()));
    let ts = chrono::Utc::now().to_rfc3339();
    app.pass.record_flush_outcome(1256, 0, ts.clone());
    app.pass.record_flush_outcome(1256, 0, ts.clone());

    let v_err = c.expect("GET", "/health", None, 200).await;
    assert_eq!(v_err["status"], "error");
    assert_eq!(v_err["ok"], false);
    let issues = v_err["issues"].as_array().unwrap();
    let codes: Vec<&str> = issues.iter().map(|i| i["code"].as_str().unwrap()).collect();
    assert!(codes.contains(&"pass_failed"), "expected pass_failed in {issues:?}");
    assert!(codes.contains(&"hot_buffer_stalled"), "expected hot_buffer_stalled in {issues:?}");
    for issue in issues {
        let s = issue["summary"].as_str().unwrap();
        assert!(!s.contains("/private/path"), "summary must not leak raw path: {s}");
        assert!(!s.contains("uuid"), "summary must not leak internal id: {s}");
    }

    // Recovery: succeeding pass + drained buffer clears back to green ok.
    app.pass.try_start("pass", false).unwrap().finish(true, None);
    app.pass.record_flush_outcome(0, 1256, chrono::Utc::now().to_rfc3339());
    let v_ok = c.expect("GET", "/health", None, 200).await;
    assert_eq!(v_ok["status"], "ok");
    assert_eq!(v_ok["ok"], true);
    assert_eq!(v_ok["issues"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn health_endpoint_ok_with_saved_chats_and_no_models_but_errors_when_configured_embedder_unreachable() {
    // 1. No models configured at all (stripped roles file, no settings) + chats saved -> green ok.
    let tmp_none = tempfile::tempdir().unwrap();
    let roles_none = tmp_none.path().join("roles.toml");
    std::fs::write(&roles_none, "[embedder]\nkind = \"embedding\"\nwidth = 4\n").unwrap();
    let mut cfg_none = common::test_config(tmp_none.path());
    cfg_none.roles_file = roles_none;
    let app_none = service::build_parts_with_task_embedder(cfg_none, None, String::new(), None)
        .await
        .unwrap();
    // Simulate saved chats on the store.
    app_none.sessions.put(service::sessions::SessionRow {
        session: "chat-saved-1".into(),
        messages: 4,
        ..Default::default()
    });
    app_none.sessions.put(service::sessions::SessionRow {
        session: "chat-saved-2".into(),
        messages: 6,
        ..Default::default()
    });
    let base_none = serve(app_none).await;
    let c_none = Client { base: base_none, http: reqwest::Client::new() };

    let v_ok = c_none.expect("GET", "/health", None, 200).await;
    assert_eq!(v_ok["status"], "ok", "{v_ok}");
    assert_eq!(v_ok["ok"], true, "{v_ok}");
    assert_eq!(v_ok["issues"].as_array().unwrap().len(), 0, "{v_ok}");

    // 2. Embedder explicitly configured in settings to an unreachable loopback port -> red error (embedder_down).
    let tmp_dead = tempfile::tempdir().unwrap();
    let roles_dead = tmp_dead.path().join("roles.toml");
    std::fs::write(&roles_dead, "[embedder]\nkind = \"embedding\"\nwidth = 4\n").unwrap();
    std::fs::write(
        tmp_dead.path().join("settings.json"),
        serde_json::json!({
            "rev": 1,
            "values": {
                "models.embedder": {
                    "protocol": "embeddings",
                    "url": "http://127.0.0.1:9599/v1/embeddings",
                    "model": "stub",
                    "key_env": "",
                    "width": 4,
                    "normalize": false
                }
            },
            "changed": {}
        })
        .to_string(),
    )
    .unwrap();
    let mut cfg_dead = common::test_config(tmp_dead.path());
    cfg_dead.roles_file = roles_dead;
    let app_dead = service::build_parts_with_task_embedder(cfg_dead, None, String::new(), None)
        .await
        .unwrap();
    app_dead.sessions.put(service::sessions::SessionRow {
        session: "chat-saved-1".into(),
        messages: 4,
        ..Default::default()
    });
    let base_dead = serve(app_dead).await;
    let c_dead = Client { base: base_dead, http: reqwest::Client::new() };

    let v_err = c_dead.expect("GET", "/health", None, 200).await;
    assert_eq!(v_err["status"], "error", "{v_err}");
    assert_eq!(v_err["ok"], false, "{v_err}");
    let issues = v_err["issues"].as_array().unwrap();
    assert!(
        issues.iter().any(|i| i["code"] == "embedder_down" && i["severity"] == "error"),
        "expected embedder_down error, got {issues:?}"
    );
}
