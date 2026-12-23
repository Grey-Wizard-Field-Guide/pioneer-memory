//! `project-store`: a project's table bucket, made, dropped, flushed and listed (stage 3.5, the-real-store,
//! request S: A4 and A5). The spike service runs `make` and `drop`; `flush` and `list` are for a person, a
//! check, or a walkthrough line.
//!
//!     project-store make  <bucket>    the bucket, its namespace `lance`, and every table the flush and the live
//!                                     reads need, declared once; safe to run again
//!     project-store drop  <bucket>    every table of it, its namespace, the bucket
//!     project-store flush <bucket>    the maintenance pass for one bucket: the flush, then the worker told when
//!                                     rows landed (`DT_WORKER_ADMIN`)
//!     project-store list              the `project-…` table buckets on the server
//!
//! Settings, from the environment: `S3_ENDPOINT`, `S3_CATALOG`, `S3_ACCESS_KEY`, `S3_SECRET_KEY` (never
//! printed), `S3_REGION` (default `us-east-1`), `S3_ALLOW_HTTP` (default true), `DT_LLM_ROLES` (the task-type
//! file: the vector columns `make` declares), `DT_WORKER_ADMIN` (optional, `flush` only). `S3_BUCKET` and
//! `S3_NAMESPACE` are never read: the bucket is the argument, the namespace `lance`.
//!
//! Every command refuses a bucket not named `project-…` before calling anything. Each prints its report as
//! JSON on stdout and ends 0; on failure it prints `{"error": …}` and the words on stderr, and ends 1 (2 for
//! a refused name or bad arguments).

use std::path::PathBuf;
use std::process::ExitCode;

use serde_json::{json, Value};
use store::{DeclaredTable, StoreConfig};

fn env(k: &str) -> Option<String> {
    std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn need(k: &str) -> Result<String, String> {
    env(k).ok_or_else(|| format!("{k} is not set"))
}

fn base() -> Result<StoreConfig, String> {
    Ok(StoreConfig {
        endpoint: need("S3_ENDPOINT")?,
        // a placeholder the projects' own config replaces; never opened
        bucket: "project-store".into(),
        access_key: need("S3_ACCESS_KEY")?,
        secret_key: need("S3_SECRET_KEY")?,
        region: env("S3_REGION").unwrap_or_else(|| "us-east-1".into()),
        allow_http: !matches!(env("S3_ALLOW_HTTP").map(|v| v.to_ascii_lowercase()).as_deref(), Some("false" | "0" | "no" | "off")),
        catalog: need("S3_CATALOG")?,
        namespace: store::PROJECT_NAMESPACE.into(),
        assets_bucket: env("S3_ASSETS_BUCKET"),
    })
}

fn usage() -> String {
    "usage: project-store make <bucket> | drop <bucket> | flush <bucket> | list".into()
}

async fn run(args: &[String]) -> Result<Value, (u8, String)> {
    let fail = |e: String| (1u8, e);
    let (cmd, bucket) = match args {
        [c] if c == "list" => ("list", None),
        [c, b] if matches!(c.as_str(), "make" | "drop" | "flush") => (c.as_str(), Some(b.as_str())),
        _ => return Err((2, usage())),
    };
    if let Some(b) = bucket {
        store::check_project_bucket(b).map_err(|e| (2, e.to_string()))?;
    }
    let base = base().map_err(fail)?;
    match (cmd, bucket) {
        ("list", _) => {
            let buckets = store::list_projects(&base).await.map_err(|e| fail(e.to_string()))?;
            Ok(json!({"command": "list", "buckets": buckets}))
        }
        ("make", Some(b)) => {
            let roles = PathBuf::from(need("DT_LLM_ROLES").map_err(fail)?);
            let types = store::embedding_types(&roles).map_err(|e| fail(e.to_string()))?;
            let made = store::make_project(&base, b, &types).await.map_err(|e| fail(e.to_string()))?;
            let (mut declared, mut there) = (vec![], vec![]);
            for d in made {
                match d {
                    DeclaredTable::Declared(t) => declared.push(t),
                    DeclaredTable::AlreadyThere(t) => there.push(t),
                }
            }
            Ok(json!({"command": "make", "bucket": b, "namespace": store::PROJECT_NAMESPACE,
                      "declared": declared, "already_there": there,
                      "embedding_types": types.iter().map(|t| json!({"label": t.label, "width": t.width})).collect::<Vec<_>>()}))
        }
        ("drop", Some(b)) => {
            let dropped = store::drop_project(&base, b).await.map_err(|e| fail(e.to_string()))?;
            let left = store::list_projects(&base).await.map_err(|e| fail(e.to_string()))?;
            Ok(json!({"command": "drop", "bucket": b, "tables_dropped": dropped, "bucket_gone": !left.iter().any(|x| x == b)}))
        }
        ("flush", Some(b)) => {
            if !store::list_projects(&base).await.map_err(|e| fail(e.to_string()))?.iter().any(|x| x == b) {
                return Err(fail(format!("no project bucket {b:?} on the server: make it first")));
            }
            let admin = env("DT_WORKER_ADMIN").map(|a| a.trim_end_matches('/').to_string());
            let (r, worker) = store::flush_project(&base, b, admin.as_deref()).await.map_err(|e| fail(e.to_string()))?;
            let mut v = service::maintain::flush_json(&r);
            v["command"] = json!("flush");
            v["bucket"] = json!(b);
            v["worker"] = match worker {
                None if admin.is_none() => json!("not told (DT_WORKER_ADMIN is not set)"),
                None => json!("not told: nothing landed"),
                Some(Ok(())) => json!("told: lance_compact, lance_optimize_indices"),
                Some(Err(e)) => json!(format!("telling it failed: {e}")),
            };
            Ok(v)
        }
        _ => Err((2, usage())),
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args).await {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            ExitCode::SUCCESS
        }
        Err((code, words)) => {
            println!("{}", json!({"error": words}));
            eprintln!("project-store: {words}");
            ExitCode::from(code)
        }
    }
}
