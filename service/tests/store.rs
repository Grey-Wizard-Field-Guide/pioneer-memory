//! Integration tests against a table-bucket store.
//!
//! Runs against a configured dev namespace, with express references supplied by
//! `DT_EXPRESS_REFERENCES` and an existing narrated session supplied by `DT_TEST_SESSION`.
//!
//! Every one carries `#[ignore]`: without the environment `cargo test --offline` reports them as
//! ignored, never as passed. They drive the service's own core in process — the library crate's
//! router, the `store` and `intake` modules — served on a spare port, never a separate process.
//!
//! **What these tests write.** `raw` rows of sessions they make (deleted at both ends), `jobs` rows,
//! two `assets` rows (deleted), and `session_stats` under names of their own (dropped through the
//! catalog at both ends). Nothing else.

mod common;

use common::*;
use serde_json::{json, Value};

const H0: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// A session the namespace holds, narrated, with a run: `DT_TEST_SESSION`.
fn known_session() -> String {
    std::env::var("DT_TEST_SESSION").expect("DT_TEST_SESSION: a session the namespace holds, with a run")
}

/// The session the cut-and-rewrite case makes and deletes.
const DELTAS: &str = "spike-deltas-cut-and-rewrite";

async fn post(base: &str, path: &str, body: &Value) -> (u16, Value) {
    let r = reqwest::Client::new()
        .post(format!("{base}{path}"))
        .json(body)
        .send()
        .await
        .expect("the service answers");
    let status = r.status().as_u16();
    (status, r.json().await.unwrap_or(Value::Null))
}

async fn get(base: &str, path: &str) -> (u16, Value) {
    let r = reqwest::get(format!("{base}{path}")).await.expect("the service answers");
    let status = r.status().as_u16();
    (status, r.json().await.unwrap_or(Value::Null))
}

/// The cursor the service reports for a session.
async fn cursor(base: &str, session: &str) -> (u64, String) {
    let (s, v) = get(base, &format!("/sessions/{session}/cursor")).await;
    assert_eq!(s, 200, "the cursor endpoint answers");
    (
        v["count"].as_u64().unwrap(),
        v["hash"].as_str().unwrap().to_string(),
    )
}

/// Which `raw` ids a session holds, in `seq` order.
async fn ids(base: &str, session: &str) -> Vec<String> {
    let (s, v) = get(base, &format!("/sessions/{session}/messages?limit=500")).await;
    assert_eq!(s, 200);
    v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap().to_string())
        .collect()
}

/// The rows of a session, by seq.
async fn rows(base: &str, session: &str) -> Vec<Value> {
    let (_, v) = get(base, &format!("/sessions/{session}/messages?limit=500")).await;
    v["rows"].as_array().cloned().unwrap_or_default()
}

#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn the_deltas_land_as_the_rules_say() {
    let tmp = tempfile::tempdir().unwrap();

    // ---- the fresh session: reset to nothing, then land it whole ---------------------------
    let fresh = delta("sample-fresh-agent.json");
    let fresh_id = fresh["session"].as_str().unwrap().to_string();
    {
        let cfg = dofm::StoreConfig::from_env().expect("the spike's .env");
        let store = dofm::Store::open(&cfg).await.unwrap();
        store.delete_raw_from(&fresh_id, 0).await.expect("the reset deletes its rows");
        // And its `session_stats` row, where the table exists: rows deleted by hand would otherwise
        // leave a count the intake worker adds to.
        let _ = store.delete_session_stat(&fresh_id).await;
    }

    let app = app_with_store(tmp.path()).await;
    let base = serve(app.clone()).await;

    assert_eq!(
        cursor(&base, &fresh_id).await,
        (0, H0.to_string()),
        "an unseen session is (0, h_0)"
    );

    let (status, body) = post(&base, "/intake/session", &fresh).await;
    assert_eq!(status, 202, "the fresh delta is accepted: {body}");
    assert_eq!(body["received"], 56);
    assert_eq!(body["count"], 56);
    assert_eq!(body["hash"], fresh["after"]);

    app.queue.run_pending_intake(&fresh_id).await.expect("the intake job ran and was reaped");

    let got = ids(&base, &fresh_id).await;
    assert_eq!(got.len(), 56, "56 rows in raw");
    assert_eq!(got[0], format!("raw:{fresh_id}/000000"));
    assert_eq!(got[55], format!("raw:{fresh_id}/000055"));
    assert!(!got.contains(&format!("raw:{fresh_id}/000056")), "and no more");
    assert_eq!(
        cursor(&base, &fresh_id).await,
        (56, fresh["after"].as_str().unwrap().to_string())
    );

    // ---- a session of fourteen: the cut, then the rewrite, then the refusal -------------------
    reset_raw(DELTAS).await;
    let mut w = TestWriter::new(DELTAS);
    let texts: Vec<String> = (0..14).map(|i| format!("message {i}")).collect();
    let all: Vec<(&str, &str)> = texts.iter().map(|t| (t.as_str(), "2026-09-30T00:00:00Z")).collect();
    let (s, body) = post(&base, "/intake/session", &w.next_at(&all)).await;
    assert_eq!(s, 202, "{body}");
    app.queue.run_pending_intake(DELTAS).await.expect("the intake job ran and was reaped");
    let h14 = w.cursor();
    assert_eq!(cursor(&base, DELTAS).await, h14.clone(), "the session starts at 14 messages");
    let before: Vec<Value> = rows(&base, DELTAS).await;

    // The cut: from 11, no messages. Deletes seq >= 11 and writes nothing.
    let cut = w.rewrite_at(11, &[]);
    let h11 = w.cursor();
    let (s, body) = post(&base, "/intake/session", &cut).await;
    assert_eq!(s, 202, "the cut is accepted: {body}");
    assert_eq!(body["received"], 0);
    assert_eq!(body["count"], 11);
    assert_eq!(body["hash"], json!(h11.1));
    app.queue.run_pending_intake(DELTAS).await.expect("the intake job ran and was reaped");
    let got = ids(&base, DELTAS).await;
    assert_eq!(got.len(), 11, "the cut leaves 11 rows");
    assert!(got.contains(&format!("raw:{DELTAS}/000010")), "seq 10 is still there");
    for gone in [11, 12, 13] {
        assert!(!got.contains(&format!("raw:{DELTAS}/{gone:06}")), "seq {gone} was deleted");
    }
    assert_eq!(cursor(&base, DELTAS).await, h11);

    // The rewrite: the same three messages from 11.
    let (s, body) = post(&base, "/intake/session", &w.next_at(&all[11..])).await;
    assert_eq!(s, 202, "the rewrite is accepted: {body}");
    assert_eq!(body["received"], 3);
    assert_eq!(body["count"], 14);
    assert_eq!(body["hash"], json!(h14.1));
    app.queue.run_pending_intake(DELTAS).await.expect("the intake job ran and was reaped");
    let after: Vec<Value> = rows(&base, DELTAS).await;
    assert_eq!(after.len(), 14, "the session ends at 14 rows");
    assert_eq!(cursor(&base, DELTAS).await, h14.clone(), "and at h_14");
    for seq in [11usize, 12, 13] {
        let a = before.iter().find(|r| r["seq"] == seq).unwrap();
        let b = after.iter().find(|r| r["seq"] == seq).unwrap();
        for field in ["id", "role", "kind", "text", "ts", "source", "project", "created"] {
            assert_eq!(a[field], b[field], "seq {seq}.{field} came back byte-identical");
        }
    }

    // The stale post: a writer that believes the session holds one message. Refused, nothing written.
    let mut stale = TestWriter::new(DELTAS);
    stale.next(&["message 0"]);
    let (s, body) = post(&base, "/intake/session", &stale.next(&["something else"])).await;
    assert_eq!(s, 409, "a stale cursor is a conflict: {body}");
    assert_eq!(body["error"], "cursor_mismatch");
    assert_eq!(body["detail"]["service_cursor"]["count"], 14);
    assert_eq!(body["detail"]["service_cursor"]["hash"], json!(h14.1));
    assert_eq!(ids(&base, DELTAS).await.len(), 14, "and it wrote nothing");

    // A malformed post: refused with reasons, and nothing written.
    let mut bad = w.next(&["x"]);
    bad["messages"][0]["role"] = json!("narrator");
    let (s, body) = post(&base, "/intake/session", &bad).await;
    assert_eq!(s, 400, "a bad role is refused: {body}");
    assert_eq!(body["error"], "invalid");
    assert_eq!(ids(&base, DELTAS).await.len(), 14, "and it wrote nothing");
    reset_raw(DELTAS).await;
    reset_raw(&fresh_id).await;
}

/// Express references generated for this store (`DT_EXPRESS_REFERENCES`, a JSON file
/// produced with `dofm.py`'s `Reader` and `compose_cover`):
/// `{"run", "n", "cases": [{"budget", "mode", "start", "end", "text", "cover": [[rank, index], ...]}]}`.
fn express_references() -> Value {
    let path = std::env::var("DT_EXPRESS_REFERENCES").expect("DT_EXPRESS_REFERENCES: the references file");
    serde_json::from_str(&std::fs::read_to_string(&path).expect("the references file")).expect("JSON")
}

#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn express_is_the_references_byte_for_byte() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_with_store(tmp.path()).await;
    let base = serve(app).await;
    let refs = express_references();
    let run = refs["run"].as_str().unwrap().to_string();
    for case in refs["cases"].as_array().unwrap() {
        let mode = if case["mode"] == "linear" { "uniform" } else { "recent" };
        let mut body = json!({ "run": run, "budget": case["budget"], "mode": mode });
        if !case["start"].is_null() {
            body["start"] = case["start"].clone();
            body["end"] = case["end"].clone();
        }
        let (status, v) = post(&base, "/express", &body).await;
        assert_eq!(status, 200, "{body}: {v}");
        let served = v["text"].as_str().expect("a text");
        let want = case["text"].as_str().unwrap();
        assert_eq!(served.len(), want.len(), "{body}: {} bytes served, {} in the reference", served.len(), want.len());
        assert!(served == want, "{body}: the served text is not the reference byte for byte");
        let got: Vec<Vec<i64>> = v["cover"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| vec![b["rank"].as_i64().unwrap(), b["index"].as_i64().unwrap()])
            .collect();
        let want_cover: Vec<Vec<i64>> = serde_json::from_value(case["cover"].clone()).unwrap();
        assert_eq!(got, want_cover, "{body}: the cover");
        assert_eq!(v["n"], refs["n"]);
        assert_eq!(v["run"], json!(run));
    }

    // And the errors the crate reports, mapped.
    let (s, v) = post(&base, "/express", &json!({ "run": "run_nope", "budget": 3000 })).await;
    assert_eq!((s, v["error"].as_str()), (404, Some("no_run")));
    let (s, v) = post(&base, "/express", &json!({ "run": run, "budget": 3000, "start": 9000, "end": 9999 })).await;
    assert_eq!((s, v["error"].as_str()), (400, Some("bad_window")));
}

#[tokio::test]
#[ignore = "needs the spike's .env, the store copy and the embedder"]
async fn search_answers_by_meaning_or_says_the_embedder_is_down() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_with_store(tmp.path()).await;
    let base = serve(app).await;

    let (status, v) = post(
        &base,
        "/search",
        &json!({
            "question": "positional ids and truncate-and-rewrite for an edited transcript",
            "scope": "both",
            "k": 5
        }),
    )
    .await;

    if status == 502 {
        // A down endpoint is not a defect in the service.
        assert_eq!(v["error"], "embedder_down");
        assert!(v["message"].as_str().unwrap().len() > 0);
        eprintln!("the embedder is down; the 502 body was asserted instead");
        return;
    }

    assert_eq!(status, 200, "{v}");
    let hits = v["hits"].as_array().expect("hits");
    assert!(!hits.is_empty(), "the question finds something");
    assert!(v["excluded_empty"].is_number(), "the excluded count is reported");

    let mut last = f64::MIN;
    let mut seen_block = false;
    for h in hits {
        for field in ["id", "kind", "run", "session", "rank", "seq", "lo", "hi", "text", "distance", "category"] {
            assert!(h.get(field).is_some(), "a hit carries {field}");
        }
        assert_ne!(h["text"].as_str().unwrap(), "(no output)", "no empty block is a hit");
        let kind = h["kind"].as_str().unwrap();
        if kind == "beat" || kind == "tile" {
            assert!(!seen_block || h["distance"].as_f64().unwrap() >= last, "nearest first");
            last = h["distance"].as_f64().unwrap();
            seen_block = true;
            assert!(!h["run"].as_str().unwrap().is_empty(), "a block hit names its run");
            assert!(h["hi"].as_i64().unwrap() >= h["lo"].as_i64().unwrap(), "a span");
        }
    }
    assert!(seen_block, "scope both returns blocks as well as points");

    // A missed block has no vector on a table bucket, so no empty block can be a hit at all:
    // asking for the empty text finds none of them.
    let (status, v) = post(&base, "/search", &json!({ "question": "(no output)", "scope": "tiles", "k": 5 })).await;
    if status == 200 {
        for h in v["hits"].as_array().unwrap() {
            assert_ne!(h["text"].as_str().unwrap(), "(no output)");
            assert_ne!(h["text"].as_str().unwrap(), "(interrupted — nothing to narrate)");
        }
    }
}

/// Deterministic filler: the same bytes every run, so the id is the same every run.
fn filler(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
}

fn sha256_of(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut d = Sha256::new();
    d.update(bytes);
    hex::encode(d.finalize())
}

/// The asset door, against the copy: the same bytes twice cost one row, and a 30 MB body comes
/// back byte for byte.
///
/// This is the one test that writes `assets`. It deletes its two ids before it posts and after it
/// checks, so a run starts and ends with the copy as it found it — a 30 MB row per run would not
/// be a kindness to it.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn the_asset_door_holds_one_row_per_id_and_gives_the_bytes_back() {
    let tmp = tempfile::tempdir().unwrap();
    let app = app_with_store(tmp.path()).await;
    let store = app.store.clone().expect("the store is open");
    let saver = app.clone();
    let base = serve(app).await;
    let http = reqwest::Client::new();

    let small = filler(1024, 7);
    let big = filler(30 * 1024 * 1024, 11);
    let small_id = sha256_of(&small);
    let big_id = sha256_of(&big);
    for id in [&small_id, &big_id] {
        store.delete_asset(id).await.expect("the copy is reset to nothing for these two ids");
    }

    let post_asset = |kind: &'static str, mime: &'static str, bytes: Vec<u8>| {
        let http = http.clone();
        let base = base.clone();
        async move {
            let r = http
                .post(format!("{base}/intake/asset?kind={kind}"))
                .header("content-type", mime)
                .body(bytes)
                .send()
                .await
                .expect("the service answers");
            let status = r.status().as_u16();
            (status, r.json::<Value>().await.unwrap_or(Value::Null))
        }
    };

    // ---- 1 KB, twice: 201 then 200, one id, one row -----------------------------------------
    let (status, v) = post_asset("image", "image/png", small.clone()).await;
    assert_eq!(status, 201, "bytes the store did not hold are new: {v}");
    assert_eq!(v["sha256"], json!(small_id), "the id is the sha256 of the bytes");
    assert_eq!(v["new"], json!(true));
    assert_eq!(v["kind"], json!("image"));
    assert_eq!(v["mime"], json!("image/png"));
    assert_eq!(v["byte_len"], json!(1024));

    let (status, again) = post_asset("image", "image/png", small.clone()).await;
    assert_eq!(status, 200, "the same bytes again are not new: {again}");
    assert_eq!(again["sha256"], json!(small_id), "the same bytes, the same id");
    assert_eq!(again["new"], json!(false));
    assert_eq!(again["byte_len"], json!(1024));

    // Posted bytes wait for the hourly save, served from pending meanwhile; the save writes them.
    let r = reqwest::get(format!("{base}/asset/{small_id}")).await.expect("the service answers");
    assert_eq!(r.bytes().await.unwrap().to_vec(), small, "readable before the save");
    service::save_assets(&saver, &store).await.expect("the save writes what waits");

    let (s, page) = get(&base, &format!("/table/assets?where=sha256 = '{small_id}'")).await;
    assert_eq!(s, 200);
    assert_eq!(page["total"], json!(1), "two posts, one row: {page}");

    let r = reqwest::get(format!("{base}/asset/{small_id}")).await.expect("the service answers");
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(
        r.headers().get("content-type").and_then(|v| v.to_str().ok()),
        Some("image/png"),
        "the bytes come back with the mime they went in under"
    );
    assert_eq!(r.bytes().await.unwrap().to_vec(), small, "byte for byte");

    // ---- 30 MB: no body limit on this route -------------------------------------------------
    let (status, v) = post_asset("image", "image/png", big.clone()).await;
    assert_eq!(status, 201, "a 30 MB body is accepted: {v}");
    assert_eq!(v["sha256"], json!(big_id));
    assert_eq!(v["byte_len"], json!(30 * 1024 * 1024), "the door counted every byte");

    let r = reqwest::get(format!("{base}/asset/{big_id}")).await.expect("the service answers");
    assert_eq!(r.status().as_u16(), 200);
    let back = r.bytes().await.unwrap().to_vec();
    assert_eq!(back.len(), big.len(), "the same length");
    assert_eq!(sha256_of(&back), big_id, "the same bytes");

    // ---- an unknown id ----------------------------------------------------------------------
    let (s, v) = get(&base, &format!("/asset/{}", "0".repeat(64))).await;
    assert_eq!(s, 404, "an id the store does not hold: {v}");

    for id in [&small_id, &big_id] {
        store.delete_asset(id).await.expect("the copy is left as it was found");
    }
}

// ---------------------------------------------------------------------------------------------
// Intake never waits
// ---------------------------------------------------------------------------------------------

/// The session these three tests own. It is not one of the spike's inputs: they make it, post to
/// it and delete its `raw` rows at both ends, so nothing they do touches the reference sessions.
const WAITS: &str = "spike-intake-never-waits";

/// Delete every `raw` row of a session, so a test starts from an unseen one.
async fn reset_raw(session: &str) {
    let cfg = dofm::StoreConfig::from_env().expect("the spike's .env");
    let store = dofm::Store::open(&cfg).await.expect("the store copy must open");
    store.delete_raw_from(session, 0).await.expect("the reset deletes its rows");
    let _ = store.delete_session_stat(session).await;
}

/// A writer that remembers what it has posted, so every delta it builds carries the cursor the
/// service holds and the `after` the service will recompute.
struct TestWriter {
    session: String,
    msgs: Vec<service::intake::Msg>,
}

impl TestWriter {
    fn new(session: &str) -> TestWriter {
        TestWriter { session: session.to_string(), msgs: Vec::new() }
    }

    /// The next delta, appending these messages to what this writer has already posted.
    fn next(&mut self, texts: &[&str]) -> Value {
        let timed: Vec<(&str, &str)> = texts.iter().map(|t| (*t, "")).collect();
        self.next_at(&timed)
    }

    /// The same, each message carrying its own clock.
    fn next_at(&mut self, texts: &[(&str, &str)]) -> Value {
        let from = self.msgs.len();
        self.post_from(from, texts)
    }

    /// A truncating post: the writer's transcript diverged at `from`, so it posts from there with
    /// its cursor still at everything it had posted.
    fn rewrite_at(&mut self, from: usize, texts: &[(&str, &str)]) -> Value {
        self.post_from(from, texts)
    }

    fn post_from(&mut self, from: usize, texts: &[(&str, &str)]) -> Value {
        let (held_count, held_hash) = self.cursor();
        self.msgs.truncate(from);
        let head = service::intake::chain_of(&self.msgs).last().cloned().unwrap();
        let new: Vec<service::intake::Msg> = texts
            .iter()
            .enumerate()
            .map(|(i, (t, ts))| service::intake::Msg {
                seq: (from + i) as i64,
                role: "user".into(),
                kind: "message".into(),
                text: (*t).to_string(),
                ts: (*ts).to_string(),
            })
            .collect();
        let after = service::intake::fold(&head, &new).last().cloned().unwrap_or_else(|| head.clone());
        self.msgs.extend(new.iter().cloned());
        json!({
            "writer": "intake-never-waits",
            "session": self.session,
            "source": "claude-code",
            "title": "intake never waits",
            "project": "",
            "created": "",
            "is_subagent": false,
            "cursor": { "count": held_count, "hash": held_hash },
            "from": from,
            "messages": new,
            "after": after,
        })
    }

    /// The cursor the service should report once everything posted has been written.
    fn cursor(&self) -> (u64, String) {
        (self.msgs.len() as u64, service::intake::chain_of(&self.msgs).last().cloned().unwrap())
    }
}

/// A stages file whose `narrate` is a stand-in that waits for a file instead of narrating, and
/// which has no `summarize` at all, so no real tool of `inputs/tools/` runs. The test ends the
/// narrate by creating `stop`; `timeout_s` is the backstop if it never does.
fn stages_with_a_waiting_narrate(dir: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
    let stop = dir.join("stop");
    let path = dir.join("stages.toml");
    let script = format!(
        "for i in $(seq 1 600); do [ -f '{}' ] && break; sleep 0.2; done; echo 'narrate stand-in: stopped'",
        stop.display()
    );
    std::fs::write(
        &path,
        format!(
            "[stages.intake]\nsource_kind = \"session\"\nparallelism = 1\n\n\
             [stages.narrate]\nsource_kind = \"session\"\nparallelism = 1\ntimeout_s = 180\n\
             command = [\"bash\", \"-c\", {}]\n",
            serde_json::to_string(&script).unwrap()
        ),
    )
    .expect("the test writes its own stages file");
    (path, stop)
}

/// A stages file with intake and nothing else: no narrate is enqueued, so nothing is left pending
/// in the shared `jobs` table for another service on this machine to pick up.
fn stages_with_intake_only(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("stages.toml");
    std::fs::write(&path, "[stages.intake]\nsource_kind = \"session\"\nparallelism = 1\n")
        .expect("the test writes its own stages file");
    path
}

/// How many jobs of a stage this session has in a status.
fn count_jobs(app: &std::sync::Arc<service::App>, stage: &str, status: &str) -> usize {
    app.queue
        .jobs()
        .iter()
        .filter(|j| j.row.kind == stage && j.row.session == WAITS && j.row.status == status)
        .count()
}

/// Wait until a condition holds, or give up after `secs` and fail with what was last seen.
async fn until(secs: f64, what: &str, mut cond: impl FnMut() -> bool) -> std::time::Duration {
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < secs {
        if cond() {
            return t0.elapsed();
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("{what} did not happen within {secs} s");
}

/// A post for a session whose narrate is running lands in `raw` in seconds, and its intake job is
/// done while that narrate is still running. This is the recorded defect: one lock per session put
/// 40 intake jobs behind a two-hour narrate and nothing posted was readable until it ended.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn an_intake_runs_while_its_own_sessions_narrate_runs() {
    let tmp = tempfile::tempdir().unwrap();
    let (stages, stop) = stages_with_a_waiting_narrate(tmp.path());
    reset_raw(WAITS).await;

    let app = app_with_store_and_stages(tmp.path(), &stages).await;
    app.queue.spawn_scheduler();
    let base = serve(app.clone()).await;

    // A narrate for this session, running.
    let (s, v) = post(&base, "/queue/enqueue", &json!({ "stage": "narrate", "session": WAITS })).await;
    assert_eq!(s, 202, "the narrate stand-in is enqueued: {v}");
    let narrate = v["id"].as_str().unwrap().to_string();
    until(10.0, "the narrate starts", || {
        app.queue.job(&narrate).map(|j| j.row.status == "running").unwrap_or(false)
    })
    .await;

    // A post for the same session, while it runs.
    let mut w = TestWriter::new(WAITS);
    let (s, v) = post(&base, "/intake/session", &w.next(&["one", "two", "three"])).await;
    assert_eq!(s, 202, "the post is accepted while the narrate runs: {v}");
    let intake = v["job"].as_str().unwrap().to_string();

    let took = until(5.0, "the intake job finishes", || {
        app.queue.job(&intake).map(|j| j.row.status == "done" || j.row.status == "failed").unwrap_or(false)
    })
    .await;
    let job = app.queue.job(&intake).unwrap();
    assert_eq!(job.row.status, "done", "the intake job is done: {}", job.row.detail);
    assert!(took.as_secs_f64() < 5.0, "it took {took:?}, which is not within the five seconds");

    // And the narrate it ran beside is still running.
    assert_eq!(
        app.queue.job(&narrate).unwrap().row.status,
        "running",
        "the narrate is still running while the intake is already done"
    );

    // The rows are in `raw` and readable.
    let got = ids(&base, WAITS).await;
    assert_eq!(got.len(), 3, "three rows landed in raw while the narrate ran");
    assert_eq!(got[0], format!("raw:{WAITS}/000000"));
    assert_eq!(cursor(&base, WAITS).await, w.cursor(), "and the cursor is the writer's own");

    // Let the stand-in finish, and the narrate the done intake enqueued behind it.
    std::fs::write(&stop, b"stop").unwrap();
    until(30.0, "the queue for this session goes quiet", || {
        count_jobs(&app, "narrate", "running") == 0
            && count_jobs(&app, "narrate", "pending") == 0
            && count_jobs(&app, "intake", "pending") == 0
    })
    .await;

    reset_raw(WAITS).await;
}

/// Three posts in a row while a narrate runs leave exactly one pending narrate: the one that
/// starts after them covers all three.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn three_posts_while_a_narrate_runs_leave_one_pending_narrate() {
    let tmp = tempfile::tempdir().unwrap();
    let (stages, stop) = stages_with_a_waiting_narrate(tmp.path());
    reset_raw(WAITS).await;

    let app = app_with_store_and_stages(tmp.path(), &stages).await;
    app.queue.spawn_scheduler();
    let base = serve(app.clone()).await;

    let (s, v) = post(&base, "/queue/enqueue", &json!({ "stage": "narrate", "session": WAITS })).await;
    assert_eq!(s, 202, "{v}");
    let narrate = v["id"].as_str().unwrap().to_string();
    until(10.0, "the narrate starts", || {
        app.queue.job(&narrate).map(|j| j.row.status == "running").unwrap_or(false)
    })
    .await;

    let mut w = TestWriter::new(WAITS);
    let mut intakes: Vec<String> = Vec::new();
    for texts in [["a1", "a2"], ["b1", "b2"], ["c1", "c2"]] {
        let (s, v) = post(&base, "/intake/session", &w.next(&texts)).await;
        assert_eq!(s, 202, "post {texts:?} is accepted while the narrate runs: {v}");
        intakes.push(v["job"].as_str().unwrap().to_string());
    }

    until(15.0, "all three intake jobs finish", || {
        intakes.iter().all(|id| {
            app.queue.job(id).map(|j| j.row.status == "done" || j.row.status == "failed").unwrap_or(false)
        })
    })
    .await;
    for id in &intakes {
        assert_eq!(app.queue.job(id).unwrap().row.status, "done", "every intake job is done");
    }

    assert_eq!(
        app.queue.job(&narrate).unwrap().row.status,
        "running",
        "the narrate they ran beside is still running"
    );
    assert_eq!(
        count_jobs(&app, "narrate", "pending"),
        1,
        "three intakes leave exactly one narrate waiting, not three"
    );

    let got = ids(&base, WAITS).await;
    assert_eq!(got.len(), 6, "all six messages are in raw before the narrate has even finished");
    assert_eq!(cursor(&base, WAITS).await, w.cursor());

    // The one pending narrate starts when the running one ends, and covers all six messages.
    std::fs::write(&stop, b"stop").unwrap();
    until(60.0, "the queue for this session goes quiet", || {
        count_jobs(&app, "narrate", "running") == 0
            && count_jobs(&app, "narrate", "pending") == 0
            && count_jobs(&app, "intake", "pending") == 0
    })
    .await;
    assert_eq!(count_jobs(&app, "narrate", "done"), 2, "the running one and the one behind it");

    reset_raw(WAITS).await;
}

/// An intake job verifies against the tail of what **it** wrote, not against the live cursor.
///
/// The two halves of the job are played apart here — the take, then the write — with a post in the
/// gap, because that is the interleaving the defect needs and a sleep cannot pin it down. Against
/// the live cursor, the store holds the three messages this job wrote while the cursor already
/// says five, which would cause verify to misreport a clean write as a mismatch.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn an_intake_verifies_against_its_own_spool_tail_not_the_live_cursor() {
    let tmp = tempfile::tempdir().unwrap();
    let stages = stages_with_intake_only(tmp.path());
    reset_raw(WAITS).await;

    let app = app_with_store_and_stages(tmp.path(), &stages).await;
    let base = serve(app.clone()).await;

    let mut w = TestWriter::new(WAITS);
    let (s, v) = post(&base, "/intake/session", &w.next(&["one", "two", "three"])).await;
    assert_eq!(s, 202, "{v}");
    let (three_count, three_hash) = w.cursor();

    // The job starts: it takes the spool as it stands.
    let taken = app.intake.take_spool(WAITS).expect("the job takes the spool as it stands");
    assert_eq!(taken.end(), Some(3), "its own tail is three messages");
    assert_eq!(taken.after, three_hash, "and its own after is the hash at that tail");

    // A second post lands while the job is between its start and its verify.
    let (s, v) = post(&base, "/intake/session", &w.next(&["four", "five"])).await;
    assert_eq!(s, 202, "the second post is accepted while the first job is mid-flight: {v}");
    let (five_count, five_hash) = w.cursor();
    assert_eq!(
        cursor(&base, WAITS).await,
        (five_count, five_hash.clone()),
        "the live cursor has already moved past the job's own tail"
    );

    // The job's second half: write and verify. It verifies clean.
    let detail = service::write_spool(&app, WAITS, &taken)
        .await
        .expect("the job verifies against its own tail, not the cursor");
    assert!(
        detail.contains("3 rows written, 3 messages held"),
        "the detail is the job's own tail, not the session's: {detail}"
    );

    let got = ids(&base, WAITS).await;
    assert_eq!(got.len(), three_count as usize, "the store holds exactly what this job wrote");
    assert_eq!(
        cursor(&base, WAITS).await,
        (five_count, five_hash),
        "and the later post is still spooled, not lost"
    );

    // Reap what is left so no pending row of this test is waiting in the shared jobs table.
    while app.queue.run_pending_intake(WAITS).await.is_some() {}
    reset_raw(WAITS).await;
}

// ---------------------------------------------------------------------------------------------
// Memory bounds: the store connection is opened with its caches sized.
// ---------------------------------------------------------------------------------------------

#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn the_connection_carries_the_configured_cache_sizes() {
    let cfg = dofm::StoreConfig::from_env().expect("the spike's .env");

    // Unset, the connection takes the service's defaults, never LanceDB's 6 GiB and 1 GiB.
    let plain = dofm::Store::open(&cfg).await.expect("the store copy must open");
    assert_eq!(plain.cache_sizes(), store::CacheSizes { index_mb: 256, metadata_mb: 64 });

    // Set, the connection carries exactly what it was given.
    let sizes = store::CacheSizes { index_mb: 32, metadata_mb: 16 };
    let s = dofm::Store::open_with_caches(&cfg, sizes).await.expect("the store copy must open");
    assert_eq!(s.cache_sizes(), sizes);

    // And the session holding those sizes is the one the connection reads through: a read puts
    // table metadata into it, and what it holds stays inside its bound.
    let before = s.cache_use().await;
    s.raw_count(&known_session()).await.expect("a read");
    let after = s.cache_use().await;
    assert!(
        after.metadata_entries > before.metadata_entries,
        "a read went through the sized session: {before:?} -> {after:?}"
    );
    assert!(after.metadata_bytes <= 16 * 1024 * 1024, "the metadata cache is inside 16 MiB: {after:?}");
    assert!(after.index_bytes <= 32 * 1024 * 1024, "the index cache is inside 32 MiB: {after:?}");
}

// ---------------------------------------------------------------------------------------------
// One row per session: `session_stats`.
//
// Every test here keeps the table under a name of its own and drops it at both ends; the running
// service's `session_stats` is never created, written or dropped by the suite (and
// `drop_session_stats` refuses that name).
// ---------------------------------------------------------------------------------------------

async fn open_store() -> store::Store {
    let cfg = dofm::StoreConfig::from_env().expect("the spike's .env");
    dofm::Store::open(&cfg).await.expect("the store copy must open")
}

/// A start with `session_stats` present builds the list from it and reads no `raw` row.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn a_start_with_session_stats_present_reads_no_raw_rows() {
    const T: &str = "session_stats_spike_test_present";
    let made = open_store().await.with_session_stats_table(T);
    made.drop_session_stats().await.unwrap();
    let kept = store::RawSessionStat {
        session: "spike-stats-present".into(),
        source: "claude-code".into(),
        title: "kept, not counted".into(),
        created: "2026-09-15T11:00:00Z".into(),
        first_ts: "2026-09-15T11:00:00Z".into(),
        last_ts: "2026-09-15T12:00:00Z".into(),
        messages: 7,
        is_subagent: false,
        ..Default::default()
    };
    assert!(made.create_session_stats(std::slice::from_ref(&kept)).await.unwrap().is_some());

    // A fresh handle, its read counts at nothing: the start.
    let start = open_store().await.with_session_stats_table(T);
    let index = service::sessions::SessionIndex::new();
    let report = index.build(&start).await.expect("the build");

    assert!(!report.built_stats_from_raw, "the table was there; nothing is built");
    assert_eq!(start.reads_of("raw"), 0, "a start with session_stats present opens raw for no read");
    assert!(start.reads_of(T) >= 1, "and it did read session_stats");
    let row = index.get("spike-stats-present").expect("the kept row is in the list");
    assert_eq!((row.messages, row.last_ts.as_str()), (7, "2026-09-15T12:00:00Z"), "as the table says");
    assert!(report.sessions > 1, "the run tables' sessions are in the list as well");

    // And the counter does see a read of raw when one is made.
    start.raw_count(&known_session()).await.unwrap();
    assert_eq!(start.reads_of("raw"), 1, "the counter counts raw reads");

    made.drop_session_stats().await.unwrap();
}

/// A post moves its session's row: the count goes up by what it wrote and `last_ts` moves.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn a_post_updates_its_sessions_row_count_and_last_ts() {
    const T: &str = "session_stats_spike_test_post";
    let tmp = tempfile::tempdir().unwrap();
    let stages = stages_with_intake_only(tmp.path());
    reset_raw(WAITS).await;

    let app = app_with_stats_table(tmp.path(), &stages, T).await;
    let st = app.store.clone().unwrap();
    st.drop_session_stats().await.unwrap();
    st.create_session_stats(&[]).await.unwrap();
    let base = serve(app.clone()).await;

    let mut w = TestWriter::new(WAITS);
    let (s, v) = post(&base, "/intake/session", &w.next_at(&[
        ("one", "2026-09-15T10:00:00Z"), ("two", "2026-09-15T10:00:01Z"), ("three", "2026-09-15T10:00:02Z"),
    ])).await;
    assert_eq!(s, 202, "{v}");
    app.queue.run_pending_intake(WAITS).await.expect("the intake job ran");

    let row = st.session_stat(WAITS).await.unwrap().expect("the post made its session's row");
    assert_eq!(row.messages, 3);
    assert_eq!(row.first_ts, "2026-09-15T10:00:00Z");
    assert_eq!(row.last_ts, "2026-09-15T10:00:02Z");
    assert_eq!(row.source, "claude-code");

    let (s, v) = post(&base, "/intake/session", &w.next_at(&[
        ("four", "2026-09-15T10:00:03Z"), ("five", "2026-09-15T10:00:04Z"),
    ])).await;
    assert_eq!(s, 202, "{v}");
    let job = app.queue.run_pending_intake(WAITS).await.expect("the intake job ran");
    assert!(
        job.row.detail.contains(&format!("{T} 1 row")),
        "the job's own detail logs the row write: {}",
        job.row.detail
    );

    let row = st.session_stat(WAITS).await.unwrap().unwrap();
    assert_eq!(row.messages, 5, "3 held + 2 written");
    assert_eq!(row.last_ts, "2026-09-15T10:00:04Z", "last_ts moved to the newest clock written");
    assert_eq!(row.first_ts, "2026-09-15T10:00:00Z", "first_ts did not");
    assert_eq!(st.raw_count(WAITS).await.unwrap(), 5, "and it is what raw holds");
    assert_eq!(app.sessions.get(WAITS).map(|r| r.messages), Some(5), "the list's row follows it");

    reset_raw(WAITS).await;
    st.drop_session_stats().await.unwrap();
}

/// A truncating post sets the count to `from` plus the rows written, not the old count plus them.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn a_truncating_post_sets_the_count_to_from_plus_the_rows_written() {
    const T: &str = "session_stats_spike_test_truncate";
    let tmp = tempfile::tempdir().unwrap();
    let stages = stages_with_intake_only(tmp.path());
    reset_raw(WAITS).await;

    let app = app_with_stats_table(tmp.path(), &stages, T).await;
    let st = app.store.clone().unwrap();
    st.drop_session_stats().await.unwrap();
    st.create_session_stats(&[]).await.unwrap();
    let base = serve(app.clone()).await;

    let mut w = TestWriter::new(WAITS);
    let five: Vec<(String, String)> =
        (0..5).map(|i| (format!("m{i}"), format!("2026-09-15T10:00:{:02}Z", 2 * i))).collect();
    let five: Vec<(&str, &str)> = five.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let (s, v) = post(&base, "/intake/session", &w.next_at(&five)).await;
    assert_eq!(s, 202, "{v}");
    app.queue.run_pending_intake(WAITS).await.expect("the intake job ran");
    assert_eq!(st.session_stat(WAITS).await.unwrap().unwrap().messages, 5);

    // The transcript diverged at 2: one message from there (clocks 00 02 04 06 08 held; the new one is
    // 03, earlier than the 04 06 08 it cuts). One clock format throughout: clocks compare as text.
    let (s, v) = post(&base, "/intake/session", &w.rewrite_at(2, &[("m2, again", "2026-09-15T10:00:03Z")])).await;
    assert_eq!(s, 202, "the truncating post is accepted: {v}");
    app.queue.run_pending_intake(WAITS).await.expect("the intake job ran");

    let row = st.session_stat(WAITS).await.unwrap().unwrap();
    assert_eq!(row.messages, 3, "from 2 plus 1 written — not 5 + 1");
    assert_eq!(row.last_ts, "2026-09-15T10:00:03Z", "the cut moved last_ts back from 08 to the rewrite's 03");
    assert_eq!(ids(&base, WAITS).await.len(), 3, "raw holds the same three");
    assert_eq!(cursor(&base, WAITS).await, w.cursor());

    reset_raw(WAITS).await;
    st.drop_session_stats().await.unwrap();
}

/// A start without `session_stats` builds it once from `raw`; the next start does not.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn a_start_without_session_stats_builds_it_once_and_the_next_does_not() {
    const T: &str = "session_stats_spike_test_once";
    let first = open_store().await.with_session_stats_table(T);
    first.drop_session_stats().await.unwrap();
    assert!(!first.session_stats_exists().await.unwrap());

    let one = service::sessions::SessionIndex::new().build(&first).await.expect("the first start");
    assert!(one.built_stats_from_raw, "the table was missing, so this start built it");
    assert!(first.reads_of("raw") > 0, "and it read raw to do it");
    assert!(first.session_stats_exists().await.unwrap(), "the table now exists");
    let rows = first.all_session_stats().await.unwrap();
    assert!(!rows.is_empty(), "one row per session of raw: {}", rows.len());
    let known = known_session();
    let k = rows.iter().find(|r| r.session == known).expect("a known session has its row");
    assert_eq!(k.messages, first.raw_count(&known).await.unwrap(), "counted as raw holds it");

    let second = open_store().await.with_session_stats_table(T);
    let two = service::sessions::SessionIndex::new().build(&second).await.expect("the second start");
    assert!(!two.built_stats_from_raw, "the next start does not build it again");
    assert_eq!(second.reads_of("raw"), 0, "and reads no raw row");
    assert_eq!(two.sessions, one.sessions, "the same list");

    first.drop_session_stats().await.unwrap();
}

// ---------------------------------------------------------------------------------------------
// Maintenance costs what changed, never the whole history.
//
// The two verify tests and the refresh test post into `WAITS` with `session_stats` under a table of
// their own, as the tests above do. The narrate test runs the spike's real narrate command on a
// one-exchange sub-agent session that already has runs: it resumes, builds nothing and calls no model.
// ---------------------------------------------------------------------------------------------

/// A service's whole job log, where the queue writes the in-process stage's full detail.
fn job_log(app: &std::sync::Arc<service::App>, id: &str) -> String {
    std::fs::read_to_string(app.cfg.job_log(id)).unwrap_or_default()
}

/// A post into a session whose last verified point is kept reads only the rows the post added.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn a_post_into_a_session_with_a_kept_point_reads_only_the_new_rows() {
    const T: &str = "session_stats_spike_test_kept_point";
    let tmp = tempfile::tempdir().unwrap();
    let stages = stages_with_intake_only(tmp.path());
    reset_raw(WAITS).await;

    let app = app_with_stats_table(tmp.path(), &stages, T).await;
    let st = app.store.clone().unwrap();
    st.drop_session_stats().await.unwrap();
    st.create_session_stats(&[]).await.unwrap();
    let base = serve(app.clone()).await;

    // The first job has no kept point: it reads the whole session, and keeps the point it verified.
    let mut w = TestWriter::new(WAITS);
    let (s, v) = post(&base, "/intake/session", &w.next(&["one", "two", "three"])).await;
    assert_eq!(s, 202, "{v}");
    let first = app.queue.run_pending_intake(WAITS).await.expect("the intake job ran");
    assert!(job_log(&app, &first.row.id).contains("full reread of 3 rows (no kept point)"), "{}", job_log(&app, &first.row.id));
    assert_eq!(
        app.intake.verified_point(WAITS),
        Some(service::intake::Cursor { count: 3, hash: w.cursor().1 }),
        "the point kept is the count and hash it verified"
    );

    // The second reads the ten rows it added and no other.
    let ten: Vec<String> = (0..10).map(|i| format!("new {i}")).collect();
    let ten: Vec<&str> = ten.iter().map(String::as_str).collect();
    let (s, v) = post(&base, "/intake/session", &w.next(&ten)).await;
    assert_eq!(s, 202, "{v}");
    let before = st.rows_read_of("raw");
    let job = app.queue.run_pending_intake(WAITS).await.expect("the intake job ran");
    let log = job_log(&app, &job.row.id);
    assert_eq!(job.row.status, "done", "{log}");
    assert_eq!(st.rows_read_of("raw") - before, 10, "the verify read the ten new rows and no other: {log}");
    assert!(log.contains("read 10 new rows from the kept point 3 to 13"), "{log}");
    assert!(!log.contains("full reread"), "{log}");
    assert_eq!(app.intake.verified_point(WAITS), Some(service::intake::Cursor { count: 13, hash: w.cursor().1 }));
    assert_eq!(st.session_stat(WAITS).await.unwrap().unwrap().messages, 13);
    assert_eq!(cursor(&base, WAITS).await, w.cursor());

    reset_raw(WAITS).await;
    st.drop_session_stats().await.unwrap();
}

/// A kept point that disagrees with the store triggers one full reread, and the log says so.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn a_kept_point_that_disagrees_with_the_store_triggers_one_full_reread_logged() {
    const T: &str = "session_stats_spike_test_disagrees";
    let tmp = tempfile::tempdir().unwrap();
    let stages = stages_with_intake_only(tmp.path());
    reset_raw(WAITS).await;

    let app = app_with_stats_table(tmp.path(), &stages, T).await;
    let st = app.store.clone().unwrap();
    st.drop_session_stats().await.unwrap();
    st.create_session_stats(&[]).await.unwrap();
    let base = serve(app.clone()).await;

    let mut w = TestWriter::new(WAITS);
    let (s, v) = post(&base, "/intake/session", &w.next(&["one", "two", "three"])).await;
    assert_eq!(s, 202, "{v}");
    app.queue.run_pending_intake(WAITS).await.expect("the intake job ran");

    // The kept point now names a hash the store's three rows never hashed to.
    app.intake.set_verified_point(WAITS, service::intake::Cursor { count: 3, hash: "0".repeat(64) });

    let (s, v) = post(&base, "/intake/session", &w.next(&["four", "five"])).await;
    assert_eq!(s, 202, "{v}");
    let before = st.rows_read_of("raw");
    let job = app.queue.run_pending_intake(WAITS).await.expect("the intake job ran");
    let log = job_log(&app, &job.row.id);
    assert_eq!(job.row.status, "done", "the reread verifies the post: {log}");
    assert_eq!(
        st.rows_read_of("raw") - before,
        2 + 5,
        "the two rows from the kept point, then one full reread of the session's five: {log}"
    );
    assert!(log.contains("full reread of 5 rows (the kept point 3 disagrees with the store"), "{log}");
    assert_eq!(log.matches("full reread").count(), 1, "one reread, not two: {log}");
    assert_eq!(
        app.intake.verified_point(WAITS),
        Some(service::intake::Cursor { count: 5, hash: w.cursor().1 }),
        "and the point kept after it is the reread's"
    );

    reset_raw(WAITS).await;
    st.drop_session_stats().await.unwrap();
}

/// A refresh after an intake reads no run table: the list's row takes its counts from `session_stats`.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn a_refresh_after_an_intake_reads_no_run_table() {
    const T: &str = "session_stats_spike_test_refresh";
    const RUN_TABLES: [&str; 4] = ["digest_run", "narrative_summary", "session_cache", "session_summary"];
    let tmp = tempfile::tempdir().unwrap();
    let stages = stages_with_intake_only(tmp.path());
    reset_raw(WAITS).await;

    let app = app_with_stats_table(tmp.path(), &stages, T).await;
    let st = app.store.clone().unwrap();
    st.drop_session_stats().await.unwrap();
    st.create_session_stats(&[]).await.unwrap();
    let base = serve(app.clone()).await;

    let mut w = TestWriter::new(WAITS);
    let (s, v) = post(&base, "/intake/session", &w.next_at(&[
        ("one", "2026-09-15T10:00:00Z"), ("two", "2026-09-15T10:00:01Z"),
    ])).await;
    assert_eq!(s, 202, "{v}");
    let before: Vec<usize> = RUN_TABLES.iter().map(|t| st.reads_of(t)).collect();
    let job = app.queue.run_pending_intake(WAITS).await.expect("the intake job ran");
    assert_eq!(job.row.status, "done", "{}", job_log(&app, &job.row.id));
    // Whatever the job's end spawned has had its time.
    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    let after: Vec<usize> = RUN_TABLES.iter().map(|t| st.reads_of(t)).collect();
    assert_eq!(before, after, "no run table was opened for a read by the intake or its refresh: {RUN_TABLES:?}");
    let row = app.sessions.get(WAITS).expect("the list has the session's row");
    assert_eq!((row.messages, row.last_ts.as_str()), (2, "2026-09-15T10:00:01Z"), "and the row moved with the post");

    reset_raw(WAITS).await;
    st.drop_session_stats().await.unwrap();
}


/// A narrate job on a session that has a run extends that run: the session's run count is unchanged.
#[tokio::test]
#[ignore = "needs the spike's .env and the store copy"]
async fn a_narrate_job_on_a_session_with_a_run_leaves_the_run_count_unchanged() {
    let tmp = tempfile::tempdir().unwrap();
    // The spike's own narrate entry, exactly as `stages.toml` has it, and no summarize.
    let spike = spike_dir();
    let real = service::queue::read_stages(&spike.join("stages.toml"), &spike).expect("the spike's stages");
    let argv = real["narrate"].command.clone().expect("narrate has a command");
    let stages = tmp.path().join("stages.toml");
    std::fs::write(
        &stages,
        format!(
            "[stages.intake]\nsource_kind = \"session\"\nparallelism = 1\n\n\
             [stages.narrate]\ncwd = \"inputs/tools\"\nsource_kind = \"session\"\nparallelism = 1\ntimeout_s = 600\n\
             command = {}\n",
            serde_json::to_string(&argv).unwrap()
        ),
    )
    .unwrap();
    let app = app_with_store_and_stages(tmp.path(), &stages).await;
    app.queue.spawn_scheduler();
    let st = app.store.clone().unwrap();

    // a session the namespace holds narrated whole: it has a run, and a narrate resumes with nothing to build
    let sub = known_session();
    let runs = st.runs_for_session(&sub).await.unwrap();
    assert!(!runs.is_empty(), "the session has a run to extend");
    let newest = runs[0].run_id.clone();

    let job = app
        .queue
        .enqueue(service::queue::EnqueueRequest { stage: "narrate".into(), session: sub.clone(), ..Default::default() })
        .await;
    let id = job.row.id.clone();
    let q = app.queue.clone();
    until(600.0, "the narrate job ends", || {
        q.job(&id).map(|j| j.row.status == "done" || j.row.status == "failed").unwrap_or(false)
    })
    .await;
    let log = job_log(&app, &id);
    assert_eq!(app.queue.job(&id).unwrap().row.status, "done", "{log}");
    assert!(log.contains(&format!("narrate extends {newest}")), "the queue chose the newest run: {log}");
    assert!(log.contains(&format!("--run {newest}")), "and passed it to the distiller: {log}");
    assert_eq!(st.runs_for_session(&sub).await.unwrap().len(), runs.len(), "no run was minted: {log}");
    assert!(log.contains("model calls: 0"), "and nothing was called: {log}");
}

// ---------------------------------------------------------------------------------------------
// Tile completeness and summary regeneration invariants are covered in the Python test suite:
// * `test_narrate_writes.py` (`test_a_session_grown_by_four_builds_only_its_new_beats_and_the_tiles_whose_spans_changed`)
//   and `test_resume_cost.py` cover incremental narration without dropping valid tiles.
// * `test_live_tools.py` (`test_summarize_reads_the_cover_live_and_writes_its_row_by_path`)
//   covers regenerating summaries only when the highest complete tile changes.
// ---------------------------------------------------------------------------------------------
