//! An opt-in log of the store service's table reads and spawned subprocesses.
//!
//! Off unless `DT_READ_LOG` names a folder. Off, every function here returns at its first line and
//! [`read_params`] gives `None`, so a table opens exactly as before.
//!
//! On, each table is opened with a counter on its storage (Lance's own `IOTracker`, one per table
//! name), and one JSON line per read goes to `<folder>/rs-<pid>.jsonl`: the table, what was done, rows
//! and bytes returned, the bytes and requests actually read from storage since that table's previous
//! line, and the caller — the chain of our own functions that asked, from a backtrace. Storage bytes no
//! line claimed (a read with no hook below) are written as an `unclaimed` line at the table's next open.
//! The programs the queue starts go to `<folder>/procs-<pid>.jsonl`, one line at start and one at end.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use arrow_array::RecordBatch;
use lance_io::utils::tracking_store::IOTracker as IoStatsHolder;
use serde_json::{json, Value};

struct Log {
    reads: Mutex<File>,
    procs: Mutex<File>,
    io: Mutex<HashMap<String, IoStatsHolder>>,
}

fn log() -> Option<&'static Log> {
    static LOG: OnceLock<Option<Log>> = OnceLock::new();
    LOG.get_or_init(|| {
        let dir = std::env::var("DT_READ_LOG").ok().filter(|d| !d.trim().is_empty())?;
        std::fs::create_dir_all(&dir).ok()?;
        let open = |name: String| {
            std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/{name}")).ok()
        };
        let pid = std::process::id();
        Some(Log {
            reads: Mutex::new(open(format!("rs-{pid}.jsonl"))?),
            procs: Mutex::new(open(format!("procs-{pid}.jsonl"))?),
            io: Mutex::new(HashMap::new()),
        })
    })
    .as_ref()
}

/// Whether the log is on.
pub fn on() -> bool {
    log().is_some()
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Our own functions on the stack, innermost first, from a backtrace: `module::function`, closures and
/// the read log itself left out.
fn callers() -> Vec<String> {
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let mut out: Vec<String> = Vec::new();
    for line in bt.lines() {
        let Some((_, sym)) = line.trim().split_once(": ") else { continue };
        if !(sym.starts_with("store::") || sym.starts_with("service::") || sym.starts_with("<store::")
            || sym.starts_with("<service::"))
            || sym.contains("readlog")
        {
            continue;
        }
        let mut s = sym.replace("::{{closure}}", "");
        if let Some(i) = s.rfind("::h") {
            if s[i + 3..].chars().all(|c| c.is_ascii_hexdigit()) {
                s.truncate(i);
            }
        }
        if out.last() != Some(&s) {
            out.push(s);
        }
        if out.len() >= 6 {
            break;
        }
    }
    out
}

fn write(rec: Value) {
    if let Some(l) = log() {
        let mut f = l.reads.lock().unwrap_or_else(|e| e.into_inner());
        let _ = writeln!(f, "{rec}");
    }
}

/// The storage counter of `table`: bytes and requests since its last line.
fn take_io(table: &str) -> (u64, u64) {
    let Some(l) = log() else { return (0, 0) };
    let holder = l.io.lock().unwrap_or_else(|e| e.into_inner()).get(table).cloned();
    holder.map(|h| {
        let s = h.incremental_stats();
        (s.read_bytes, s.read_iops)
    })
    .unwrap_or((0, 0))
}

/// The read parameters to open `table` with when the log is on: its storage counter attached. `None`
/// when off, so the open is unchanged. Bytes the counter holds that no line claimed are written first.
pub(crate) fn read_params(table: &str) -> Option<lancedb::table::ReadParams> {
    let l = log()?;
    let (b, n) = take_io(table);
    if b > 0 {
        write(json!({"t": now(), "table": table, "op": "unclaimed", "io_bytes": b, "io_reqs": n}));
    }
    let holder = l.io.lock().unwrap_or_else(|e| e.into_inner()).entry(table.to_string()).or_default().clone();
    let mut params = lancedb::table::ReadParams::default();
    params.store_options.get_or_insert_with(Default::default).object_store_wrapper = Some(Arc::new(holder));
    Some(params)
}

/// One read: `op` on `table`, started at `t0`, returning `rows` rows and `bytes` bytes when known.
pub fn read(table: &str, op: &str, t0: Instant, rows: Option<usize>, bytes: Option<usize>, asked: Option<&str>) {
    if !on() {
        return;
    }
    let (io_bytes, io_reqs) = take_io(table);
    let c = callers();
    write(json!({
        "t": now() - t0.elapsed().as_secs_f64(), "part": "store service", "table": table, "op": op,
        "rows": rows, "bytes": bytes, "io_bytes": io_bytes, "io_reqs": io_reqs,
        "ms": (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
        "caller": c.first().cloned().unwrap_or_default(), "why": c.get(1..).map(|r| r.join(" < ")).unwrap_or_default(),
        "filter": asked.map(|a| a.chars().take(200).collect::<String>()),
    }));
}

/// [`read`] for collected batches.
pub fn batches(table: &str, op: &str, t0: Instant, b: &[RecordBatch], asked: Option<&str>) {
    if !on() {
        return;
    }
    let rows = b.iter().map(|x| x.num_rows()).sum();
    let bytes = b.iter().map(|x| x.get_array_memory_size()).sum();
    read(table, op, t0, Some(rows), Some(bytes), asked);
}

/// A program the queue started or saw end: one line, the fields given, with the time.
pub fn proc_event(mut v: Value) {
    let Some(l) = log() else { return };
    if let Value::Object(m) = &mut v {
        m.insert("t".into(), json!(now()));
    }
    let mut f = l.procs.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(f, "{v}");
}
