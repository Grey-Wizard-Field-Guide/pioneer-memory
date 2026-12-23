//! The Datalake Service's bootstrap: where it listens, where it keeps
//! its state, where SeaweedFS is, and its storage keys.
//!
//! Three sources, in this order, the first that has a value winning:
//!
//! 1. **the process environment**: on this machine, the systemd instance file (`instances/<i>.env`, the switch
//!    file) and environment variables (`PORT`, `STATE_DIR`, `S3_*`, `DT_WORKER_ADMIN`, `BIND_ADDR`), so multiple
//!    stores on one machine can each run from their own instance file;
//! 2. **`~/.pioneer/config`** (`PIONEER_CONFIG` names another file): the `[datalake]` and `[seaweedfs]` tables.
//!    A table the file does not hold says nothing, so a file written for the Gateway Service alone changes
//!    nothing here; a table it holds gives its keys' release defaults for the keys it leaves out;
//! 3. **today's defaults**, as `Config::from_env` and the store's `StoreConfig::from_env` have them.
//!
//! The storage keys come from the environment only (`~/.pioneer/secrets`, loaded by systemd):
//! `S3_DATALAKE_ACCESS_KEY` / `S3_DATALAKE_SECRET_KEY`, else today's `S3_ACCESS_KEY` / `S3_SECRET_KEY`.
//!
//! The resolved values are put into the process environment before anything reads it — the store library and
//! every stage the service starts read the same names — and each one's source is printed. A key's value is
//! never printed.

use std::path::{Path, PathBuf};

/// Where a value came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// The process environment (the instance file, or today's variable), under this name.
    Env(String),
    /// `~/.pioneer/config`, this key.
    Config(String),
    /// The secrets, under the new name.
    Secret(String),
    /// Today's name for a key, kept as the fallback.
    OldName(String),
    /// The value the service had before the bootstrap file existed.
    AsBefore,
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Source::Env(n) => write!(f, "the environment ({n})"),
            Source::Config(k) => write!(f, "~/.pioneer/config ({k})"),
            Source::Secret(n) => write!(f, "the secrets ({n})"),
            Source::OldName(n) => write!(f, "today's name {n} (fallback)"),
            Source::AsBefore => write!(f, "as before (no bootstrap value)"),
        }
    }
}

/// One resolved variable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    /// The environment variable the rest of the service reads.
    pub var: String,
    pub value: String,
    pub source: Source,
    /// A key: its value is never printed.
    pub secret: bool,
}

/// The bootstrap file's path: `PIONEER_CONFIG`, else `~/.pioneer/config`.
pub fn config_path(env: &dyn Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(p) = env("PIONEER_CONFIG") {
        return Some(PathBuf::from(p));
    }
    env("HOME").map(|h| Path::new(&h).join(".pioneer").join("config"))
}

/// `~/` at the start of a path is the person's home folder.
pub fn expand_home(p: &str, home: Option<&str>) -> String {
    match (p.strip_prefix("~/"), home) {
        (Some(rest), Some(h)) => Path::new(h).join(rest).display().to_string(),
        _ => p.to_string(),
    }
}

fn table<'a>(doc: &'a toml::Table, name: &str) -> Option<&'a toml::Table> {
    doc.get(name).and_then(|v| v.as_table())
}

fn int(t: &toml::Table, key: &str, default: i64) -> Result<i64, String> {
    match t.get(key) {
        None => Ok(default),
        Some(toml::Value::Integer(n)) => Ok(*n),
        Some(v) => Err(format!("{key} is {v}; a whole number")),
    }
}

fn boolean(t: &toml::Table, key: &str, default: bool) -> Result<bool, String> {
    match t.get(key) {
        None => Ok(default),
        Some(toml::Value::Boolean(b)) => Ok(*b),
        Some(v) => Err(format!("{key} is {v}; true or false")),
    }
}

fn string(t: &toml::Table, key: &str) -> Result<Option<String>, String> {
    match t.get(key) {
        None => Ok(None),
        Some(toml::Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.clone())),
        Some(toml::Value::String(_)) => Ok(None),
        Some(v) => Err(format!("{key} is {v}; a string")),
    }
}

/// The release's default ports.
pub const DATALAKE_PORT: i64 = 8701;
pub const MEMORY_BUILDER_PORT: i64 = 8702;
pub const S3_PORT: i64 = 8703;
pub const CATALOG_PORT: i64 = 8704;
pub const ADMIN_PORT: i64 = 8705;

/// Resolve the Datalake Service's bootstrap from the environment `env` and the bootstrap file's text
/// `config` (None: there is no file). Pure: the caller reads the file and applies the answer.
pub fn resolve_datalake(env: &dyn Fn(&str) -> Option<String>, config: Option<&str>) -> Result<Vec<Resolved>, String> {
    let doc: toml::Table = match config {
        Some(text) => text.parse().map_err(|e| format!("~/.pioneer/config: {e}"))?,
        None => toml::Table::new(),
    };
    let home = env("HOME");
    fn at(k: &'static str) -> impl Fn(String) -> String {
        move |e: String| format!("~/.pioneer/config [{k}] {e}")
    }
    let mut out = Vec::new();
    let mut put = |var: &str, from_file: Option<(String, String)>, before: Option<String>| {
        if let Some(v) = env(var) {
            out.push(Resolved { var: var.into(), value: v, source: Source::Env(var.into()), secret: false });
        } else if let Some((value, key)) = from_file {
            out.push(Resolved { var: var.into(), value, source: Source::Config(key), secret: false });
        } else if let Some(value) = before {
            out.push(Resolved { var: var.into(), value, source: Source::AsBefore, secret: false });
        }
    };

    let datalake = table(&doc, "datalake");
    let seaweed = table(&doc, "seaweedfs");
    let data = match doc.get("data") {
        Some(toml::Value::String(s)) => s.clone(),
        _ => "~/.pioneer/data".to_string(),
    };

    // the port, the state folder, the "reachable" switch, the store's bucket, and the standard S3 assets bucket
    let (port, state, bind, bucket, namespace, assets_bucket) = match datalake {
        Some(t) => (
            Some((int(t, "port", DATALAKE_PORT).map_err(at("datalake"))?.to_string(), "datalake.port".to_string())),
            Some((
                Path::new(&expand_home(&data, home.as_deref())).join("datalake").display().to_string(),
                "data".to_string(),
            )),
            Some((
                if boolean(t, "reachable", false).map_err(at("datalake"))? { "0.0.0.0" } else { "127.0.0.1" }.to_string(),
                "datalake.reachable".to_string(),
            )),
            string(t, "bucket").map_err(at("datalake"))?.map(|b| (b, "datalake.bucket".to_string())),
            string(t, "namespace").map_err(at("datalake"))?.map(|n| (n, "datalake.namespace".to_string())),
            string(t, "assets_bucket").map_err(at("datalake"))?.map(|b| (b, "datalake.assets_bucket".to_string())),
        ),
        None => (None, None, None, None, None, None),
    };
    put("PORT", port, None);
    put("STATE_DIR", state, None);
    // BIND_ADDR: unset with no [datalake] table fails closed to local-only.
    put("BIND_ADDR", bind, Some("127.0.0.1".into()));
    put("S3_BUCKET", bucket, None);
    put("S3_NAMESPACE", namespace, None);
    put("S3_ASSETS_BUCKET", assets_bucket, None);

    // SeaweedFS, always on local host on this machine
    let local = |p: i64| format!("http://127.0.0.1:{p}");
    let (s3, catalog, admin) = match seaweed {
        Some(t) => (
            Some((local(int(t, "s3_port", S3_PORT).map_err(at("seaweedfs"))?), "seaweedfs.s3_port".to_string())),
            Some((local(int(t, "catalog_port", CATALOG_PORT).map_err(at("seaweedfs"))?), "seaweedfs.catalog_port".to_string())),
            Some((local(int(t, "admin_port", ADMIN_PORT).map_err(at("seaweedfs"))?), "seaweedfs.admin_port".to_string())),
        ),
        None => (None, None, None),
    };
    put("S3_ENDPOINT", s3, None);
    put("S3_CATALOG", catalog, None);
    put("DT_WORKER_ADMIN", admin, None);

    // The Memory Builder Service, where express is worked out, found as it finds its own health port:
    // DT_MEMORY_BUILDER as given; else DT_DISTILL_PORT; else the instance's PORT + 10; else [memory_builder].port
    let builder = table(&doc, "memory_builder");
    if let Some(v) = env("DT_MEMORY_BUILDER") {
        out.push(Resolved { var: "DT_MEMORY_BUILDER".into(), value: v, source: Source::Env("DT_MEMORY_BUILDER".into()), secret: false });
    } else if let Some(p) = env("DT_DISTILL_PORT") {
        out.push(Resolved { var: "DT_MEMORY_BUILDER".into(), value: format!("http://127.0.0.1:{}", p.trim()),
                            source: Source::Env("DT_DISTILL_PORT".into()), secret: false });
    } else if let Some(p) = env("PORT").and_then(|p| p.trim().parse::<i64>().ok()) {
        out.push(Resolved { var: "DT_MEMORY_BUILDER".into(), value: local(p + 10), source: Source::Env("PORT + 10".into()),
                            secret: false });
    } else if let Some(t) = builder {
        out.push(Resolved {
            var: "DT_MEMORY_BUILDER".into(),
            value: local(int(t, "port", MEMORY_BUILDER_PORT).map_err(at("memory_builder"))?),
            source: Source::Config("memory_builder.port".into()),
            secret: false,
        });
    }

    // the keys: the Datalake Service's own identity, else today's shared one
    for (var, new) in [("S3_ACCESS_KEY", "S3_DATALAKE_ACCESS_KEY"), ("S3_SECRET_KEY", "S3_DATALAKE_SECRET_KEY")] {
        if let Some(v) = env(new) {
            out.push(Resolved { var: var.into(), value: v, source: Source::Secret(new.into()), secret: true });
        } else if let Some(v) = env(var) {
            out.push(Resolved { var: var.into(), value: v, source: Source::OldName(var.into()), secret: true });
        }
    }
    Ok(out)
}

/// The process environment, a value that is only spaces counting as unset (as `Config::from_env` reads it).
pub fn process_env(key: &str) -> Option<String> {
    match std::env::var(key) {
        Ok(v) if !v.trim().is_empty() => Some(v),
        _ => None,
    }
}

/// Read `~/.pioneer/config`, resolve, put each value into the process environment and print where it came
/// from. Called by `main` before the runtime starts, so no other thread reads the environment meanwhile.
pub fn apply_datalake() -> Result<(), String> {
    let path = config_path(&process_env);
    let text = match &path {
        Some(p) => match std::fs::read_to_string(p) {
            Ok(t) => Some(t),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(format!("{}: {e}", p.display())),
        },
        None => None,
    };
    match (&path, &text) {
        (Some(p), Some(_)) => println!("bootstrap :: {} read", p.display()),
        (Some(p), None) => println!("bootstrap :: {} is not there; the environment and today's defaults", p.display()),
        (None, _) => println!("bootstrap :: no home folder; the environment and today's defaults"),
    }
    for r in resolve_datalake(&process_env, text.as_deref())? {
        if r.secret {
            println!("bootstrap :: {} from {} (set)", r.var, r.source);
        } else {
            println!("bootstrap :: {} = {} from {}", r.var, r.value, r.source);
        }
        if process_env(&r.var).as_deref() != Some(r.value.as_str()) {
            std::env::set_var(&r.var, &r.value);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |k: &str| m.get(k).cloned()
    }

    fn get<'a>(r: &'a [Resolved], var: &str) -> Option<&'a Resolved> {
        r.iter().find(|x| x.var == var)
    }

    const ONE_MACHINE: &str = r#"
format = 1
data = "~/.pioneer/data"
[datalake]
here = true
port = 8701
reachable = false
[memory_builder]
here = true
port = 8702
[seaweedfs]
s3_port = 8703
catalog_port = 8704
admin_port = 8705
"#;

    #[test]
    fn no_file_and_todays_environment_change_nothing() {
        // the running stores here: no ~/.pioneer/config, their instance file's values
        let env = env_of(&[("HOME", "/h"), ("PORT", "8110"), ("STATE_DIR", "/s"), ("S3_ENDPOINT", "http://127.0.0.1:8333"),
                           ("S3_ACCESS_KEY", "a"), ("S3_SECRET_KEY", "b")]);
        let r = resolve_datalake(&env, None).unwrap();
        assert_eq!(get(&r, "PORT").unwrap().source, Source::Env("PORT".into()));
        assert_eq!(get(&r, "BIND_ADDR").unwrap().value, "127.0.0.1", "fails closed to loopback by default");
        assert_eq!(get(&r, "BIND_ADDR").unwrap().source, Source::AsBefore);
        assert!(get(&r, "S3_CATALOG").is_none(), "nothing invented");
        assert_eq!(get(&r, "S3_ACCESS_KEY").unwrap().source, Source::OldName("S3_ACCESS_KEY".into()));
        assert!(get(&r, "S3_ACCESS_KEY").unwrap().secret);
    }

    #[test]
    fn the_file_gives_port_state_seaweedfs_and_reachable_off_binds_local_host() {
        let env = env_of(&[("HOME", "/home/me")]);
        let r = resolve_datalake(&env, Some(ONE_MACHINE)).unwrap();
        assert_eq!(get(&r, "PORT").unwrap().value, "8701");
        assert_eq!(get(&r, "PORT").unwrap().source, Source::Config("datalake.port".into()));
        assert_eq!(get(&r, "STATE_DIR").unwrap().value, "/home/me/.pioneer/data/datalake");
        assert_eq!(get(&r, "BIND_ADDR").unwrap().value, "127.0.0.1");
        assert_eq!(get(&r, "S3_ENDPOINT").unwrap().value, "http://127.0.0.1:8703");
        assert_eq!(get(&r, "S3_CATALOG").unwrap().value, "http://127.0.0.1:8704");
        assert_eq!(get(&r, "DT_WORKER_ADMIN").unwrap().value, "http://127.0.0.1:8705");
    }

    #[test]
    fn reachable_on_binds_every_interface() {
        let text = ONE_MACHINE.replace("reachable = false", "reachable = true");
        let r = resolve_datalake(&env_of(&[("HOME", "/h")]), Some(&text)).unwrap();
        assert_eq!(get(&r, "BIND_ADDR").unwrap().value, "0.0.0.0");
        assert_eq!(get(&r, "BIND_ADDR").unwrap().source, Source::Config("datalake.reachable".into()));
    }

    #[test]
    fn the_instance_files_environment_wins_over_the_file() {
        let env = env_of(&[("HOME", "/h"), ("PORT", "8112"), ("STATE_DIR", "state-dev"), ("BIND_ADDR", "127.0.0.1"),
                           ("S3_BUCKET", "graph-dev-tables")]);
        let r = resolve_datalake(&env, Some(&ONE_MACHINE.replace("reachable = false", "reachable = true"))).unwrap();
        assert_eq!(get(&r, "PORT").unwrap().value, "8112");
        assert_eq!(get(&r, "STATE_DIR").unwrap().value, "state-dev");
        assert_eq!(get(&r, "BIND_ADDR").unwrap().value, "127.0.0.1");
        assert_eq!(get(&r, "S3_BUCKET").unwrap().value, "graph-dev-tables");
        // what the instance does not set comes from the file
        assert_eq!(get(&r, "S3_CATALOG").unwrap().source, Source::Config("seaweedfs.catalog_port".into()));
    }

    #[test]
    fn a_file_for_the_gateway_alone_changes_nothing_here() {
        let text = "format = 1\n[gateway]\nhere = true\nport = 8700\n";
        let r = resolve_datalake(&env_of(&[("HOME", "/h")]), Some(text)).unwrap();
        assert!(get(&r, "PORT").is_none() && get(&r, "STATE_DIR").is_none() && get(&r, "S3_ENDPOINT").is_none());
        assert_eq!(get(&r, "BIND_ADDR").unwrap().source, Source::AsBefore);
    }

    #[test]
    fn a_table_gives_the_release_defaults_for_the_keys_it_leaves_out() {
        let r = resolve_datalake(&env_of(&[("HOME", "/h")]), Some("[datalake]\nhere = true\n[seaweedfs]\n")).unwrap();
        assert_eq!(get(&r, "PORT").unwrap().value, "8701");
        assert_eq!(get(&r, "BIND_ADDR").unwrap().value, "127.0.0.1", "reachable is off unless switched on");
        assert_eq!(get(&r, "S3_ENDPOINT").unwrap().value, "http://127.0.0.1:8703");
    }

    #[test]
    fn the_datalakes_own_key_wins_over_the_shared_one() {
        let env = env_of(&[("S3_DATALAKE_ACCESS_KEY", "own"), ("S3_ACCESS_KEY", "shared"), ("S3_SECRET_KEY", "s")]);
        let r = resolve_datalake(&env, None).unwrap();
        let a = get(&r, "S3_ACCESS_KEY").unwrap();
        assert_eq!((a.value.as_str(), &a.source), ("own", &Source::Secret("S3_DATALAKE_ACCESS_KEY".into())));
        assert_eq!(get(&r, "S3_SECRET_KEY").unwrap().source, Source::OldName("S3_SECRET_KEY".into()));
        // the printed line names the source, never the value
        assert!(!format!("{}", a.source).contains("own"));
    }

    #[test]
    fn the_memory_builder_is_found_as_it_finds_its_own_port() {
        let r = resolve_datalake(&env_of(&[("PORT", "8112")]), Some(ONE_MACHINE)).unwrap();
        assert_eq!(get(&r, "DT_MEMORY_BUILDER").unwrap().value, "http://127.0.0.1:8122", "the instance's PORT + 10");
        let r = resolve_datalake(&env_of(&[("PORT", "8112"), ("DT_DISTILL_PORT", "8199")]), None).unwrap();
        assert_eq!(get(&r, "DT_MEMORY_BUILDER").unwrap().value, "http://127.0.0.1:8199");
        let r = resolve_datalake(&env_of(&[("HOME", "/h")]), Some(ONE_MACHINE)).unwrap();
        assert_eq!(get(&r, "DT_MEMORY_BUILDER").unwrap().value, "http://127.0.0.1:8702");
        assert_eq!(get(&r, "DT_MEMORY_BUILDER").unwrap().source, Source::Config("memory_builder.port".into()));
        let r = resolve_datalake(&env_of(&[("DT_MEMORY_BUILDER", "http://10.0.0.2:9000"), ("PORT", "8112")]), None).unwrap();
        assert_eq!(get(&r, "DT_MEMORY_BUILDER").unwrap().value, "http://10.0.0.2:9000");
        assert!(get(&resolve_datalake(&env_of(&[]), None).unwrap(), "DT_MEMORY_BUILDER").is_none(), "nothing invented");
    }

    #[test]
    fn a_bad_value_in_the_file_is_refused_naming_it() {
        let e = resolve_datalake(&env_of(&[]), Some("[datalake]\nport = \"x\"\n")).unwrap_err();
        assert!(e.contains("[datalake]") && e.contains("port"), "{e}");
    }

    #[test]
    fn assets_bucket_resolves_from_config_and_env_overrides() {
        let cfg = "[datalake]\nhere = true\nbucket = \"pioneer-alice\"\nassets_bucket = \"pioneer-alice-assets\"\n";
        let r = resolve_datalake(&env_of(&[("HOME", "/h")]), Some(cfg)).unwrap();
        let ab = get(&r, "S3_ASSETS_BUCKET").unwrap();
        assert_eq!(ab.value, "pioneer-alice-assets");
        assert_eq!(ab.source, Source::Config("datalake.assets_bucket".into()));

        let r2 = resolve_datalake(&env_of(&[("HOME", "/h"), ("S3_ASSETS_BUCKET", "override-assets")]), Some(cfg)).unwrap();
        let ab2 = get(&r2, "S3_ASSETS_BUCKET").unwrap();
        assert_eq!(ab2.value, "override-assets");
        assert_eq!(ab2.source, Source::Env("S3_ASSETS_BUCKET".into()));
    }
}
