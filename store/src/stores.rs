//! Store picker backend: parses the stores file, builds each entry's config, and provides the two
//! read-only inspector queries — listing tables and reading one page of a table — across both plain
//! and table-bucket layouts.
//!
//! **Reads only.** Nothing in this module writes, declares, creates, drops, compacts or indexes; it
//! holds no call that could. A plain store's answers are exactly `Store::table_stats` and
//! `Store::table_page`; a table-bucket store's tables are listed through its catalog and each opened by
//! path with [`open_table`].
//!
//! Neither function validates store safety: the calling service checks the store config before opening.

use std::path::{Path, PathBuf};

use crate::reads::page_of_table;
use crate::{open_table, store_err, Error, Store, StoreConfig, TablePage, TableStat};

/// How a store lays its tables out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StoreKind {
    /// `.lance` tables under `s3://<bucket>/lance`, listed by the connection, opened by name.
    Plain,
    /// A Lance table bucket: listed through the catalog, each table opened by path.
    TableBucket,
}

/// One entry of the stores file.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StoreEntry {
    /// What the picker shows and `?store=` names. Unique in the file.
    pub name: String,
    pub kind: StoreKind,
    /// The S3 server's URL.
    pub endpoint: String,
    pub bucket: String,
    /// `lance` for a plain store; the table bucket's namespace for a table-bucket store.
    pub namespace: String,
    /// The catalog's base URL. A table-bucket entry only; absent on a plain one.
    #[serde(default)]
    pub catalog: String,
    /// The env file holding the store's key.
    pub env_file: PathBuf,
}

#[derive(serde::Deserialize)]
struct StoresFile {
    #[serde(default)]
    store: Vec<toml::Value>,
}

/// Every entry of the stores file, in the file's order. Reads no env file.
///
/// Refuses, naming the entry and the rule: a name used twice; an unknown `kind`; a plain entry whose
/// `namespace` is not `lance`, or which has a `catalog`; a table-bucket entry with no `catalog`, or a
/// namespace under 3 characters; an `env_file` that is not an absolute path.
pub fn read_stores(path: &Path) -> Result<Vec<StoreEntry>, Error> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::Config(format!("the stores file {}: {e}", path.display())))?;
    parse_stores(&text, path)
}

pub(crate) fn parse_stores(text: &str, path: &Path) -> Result<Vec<StoreEntry>, Error> {
    let file: StoresFile =
        toml::from_str(text).map_err(|e| Error::Config(format!("the stores file {}: {e}", path.display())))?;
    let mut out: Vec<StoreEntry> = Vec::new();
    for (i, raw) in file.store.into_iter().enumerate() {
        let label = raw
            .get("name")
            .and_then(|v| v.as_str())
            .map(|n| format!("entry {n:?}"))
            .unwrap_or_else(|| format!("entry {}", i + 1));
        let refuse = |rule: &str| Error::Config(format!("the stores file {}: {label}: {rule}", path.display()));
        if let Some(k) = raw.get("kind").and_then(|v| v.as_str()) {
            if k != "plain" && k != "table-bucket" {
                return Err(refuse(&format!("kind {k:?} is not known; it is \"plain\" or \"table-bucket\"")));
            }
        }
        let e: StoreEntry = raw.try_into().map_err(|e: toml::de::Error| refuse(&e.message().to_string()))?;
        if e.name.trim().is_empty() {
            return Err(refuse("the name is empty"));
        }
        if out.iter().any(|o| o.name == e.name) {
            return Err(refuse("the name is used twice"));
        }
        match e.kind {
            StoreKind::Plain => {
                if e.namespace != "lance" {
                    return Err(refuse(&format!("a plain store's namespace is \"lance\", not {:?}", e.namespace)));
                }
                if !e.catalog.is_empty() {
                    return Err(refuse("a plain store has no catalog"));
                }
            }
            StoreKind::TableBucket => {
                if e.catalog.trim().is_empty() {
                    return Err(refuse("a table-bucket store needs its catalog"));
                }
                if e.namespace.chars().count() < 3 {
                    return Err(refuse(&format!(
                        "the namespace {:?} is shorter than 3 characters",
                        e.namespace
                    )));
                }
            }
        }
        if !e.env_file.is_absolute() {
            return Err(refuse(&format!("the env_file {} is not an absolute path", e.env_file.display())));
        }
        out.push(e);
    }
    Ok(out)
}

impl StoreEntry {
    /// The config to open this entry's store with: its own fields, and the key from its env file.
    ///
    /// From the env file only `S3_ACCESS_KEY`, `S3_SECRET_KEY` and, when present, `S3_REGION` and
    /// `S3_ALLOW_HTTP` are taken (defaults as `StoreConfig::from_env`); every other line is ignored, so
    /// the entry's bucket wins. Reads no environment variable. An error names the entry and the missing
    /// value, never the key.
    pub fn config(&self) -> Result<StoreConfig, Error> {
        let text = std::fs::read_to_string(&self.env_file).map_err(|e| {
            Error::Config(format!("store {:?}: its env file {} cannot be read: {e}", self.name, self.env_file.display()))
        })?;
        self.config_from(&text)
    }

    pub(crate) fn config_from(&self, text: &str) -> Result<StoreConfig, Error> {
        let mut vals: std::collections::HashMap<&str, String> = std::collections::HashMap::new();
        for line in text.lines() {
            let line = line.trim();
            let line = line.strip_prefix("export ").unwrap_or(line);
            if line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            let k = k.trim();
            if matches!(k, "S3_ACCESS_KEY" | "S3_SECRET_KEY" | "S3_REGION" | "S3_ALLOW_HTTP") {
                let v = v.trim().trim_matches('"').trim_matches('\'').to_string();
                if !v.is_empty() {
                    vals.insert(k, v);
                }
            }
        }
        let need = |k: &str| {
            vals.get(k).cloned().ok_or_else(|| {
                Error::Config(format!("store {:?}: {k} is not in its env file {}", self.name, self.env_file.display()))
            })
        };
        let allow_http = match vals.get("S3_ALLOW_HTTP") {
            None => true,
            Some(v) => match v.to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => true,
                "false" | "0" | "no" | "off" => false,
                _ => {
                    return Err(Error::Config(format!(
                        "store {:?}: S3_ALLOW_HTTP in its env file is {v:?}; expected true or false",
                        self.name
                    )))
                }
            },
        };
        Ok(StoreConfig {
            endpoint: self.endpoint.clone(),
            bucket: self.bucket.clone(),
            access_key: need("S3_ACCESS_KEY")?,
            secret_key: need("S3_SECRET_KEY")?,
            region: vals.get("S3_REGION").cloned().unwrap_or_else(|| "us-east-1".to_string()),
            allow_http,
            catalog: self.catalog.clone(),
            namespace: self.namespace.clone(),
            assets_bucket: vals.get("S3_ASSETS_BUCKET").cloned(),
        })
    }
}

/// Every table the store holds, alphabetically, with its rows and version. Reads only.
///
/// `Plain`: exactly what `Store::table_stats` gives. `TableBucket`: the names the catalog lists for the
/// store's bucket and namespace, every page of it, each table opened with [`open_table`].
pub async fn list_tables(store: &Store, kind: StoreKind) -> Result<Vec<TableStat>, Error> {
    match kind {
        StoreKind::Plain => store.table_stats().await,
        StoreKind::TableBucket => {
            let mut out = Vec::new();
            for name in catalog_tables(store).await? {
                let t = open_table(store, &name).await?;
                let rows = t.count_rows(None).await.map_err(store_err)?;
                let version = t.version().await.map_err(store_err)?;
                out.push(TableStat { table: name, rows, version });
            }
            Ok(out)
        }
    }
}

/// What one page of a table asks for: the inspector's filter, sort and page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageQuery {
    pub filter: String,
    pub order_by: String,
    pub desc: bool,
    pub limit: usize,
    pub offset: usize,
}

/// One page of one table: its columns, the vectors withheld, the rows. Reads only.
///
/// `Plain`: exactly what `Store::table_page` gives. `TableBucket`: the same page, from the table opened
/// with [`open_table`]. A table the store does not list fails with [`Error::Store`] naming it.
pub async fn read_page(store: &Store, kind: StoreKind, table: &str, query: &PageQuery) -> Result<TablePage, Error> {
    let listed = match kind {
        StoreKind::Plain => store.listed_tables().await?,
        StoreKind::TableBucket => catalog_tables(store).await?,
    };
    if !listed.iter().any(|n| n == table) {
        return Err(Error::Store(format!("the store lists no table {table:?}")));
    }
    let q = query;
    match kind {
        StoreKind::Plain => store.table_page(table, &q.filter, &q.order_by, q.desc, q.limit, q.offset).await,
        StoreKind::TableBucket => {
            let t = open_table(store, table).await?;
            page_of_table(&t, table, &q.filter, &q.order_by, q.desc, q.limit, q.offset).await
        }
    }
}

/// The catalog's answer to a table listing, one page of it.
#[derive(serde::Deserialize)]
struct Listing {
    #[serde(default)]
    tables: Vec<String>,
    #[serde(default)]
    page_token: Option<String>,
}

/// The store's tables as its catalog lists them: `GET <catalog>/v1/namespace/<bucket>$<namespace>/table/list`,
/// every page, each id's last part, alphabetically.
async fn catalog_tables(store: &Store) -> Result<Vec<String>, Error> {
    let cfg = store.config();
    if cfg.catalog.trim().is_empty() {
        return Err(Error::Config("this store has no catalog: a table-bucket store needs one".into()));
    }
    let ns = format!("{}${}", cfg.bucket, cfg.namespace);
    let url = format!("{}/v1/namespace/{ns}/table/list", cfg.catalog.trim_end_matches('/'));
    let mut key = reqwest::header::HeaderValue::from_str(&format!("{}:{}", cfg.access_key, cfg.secret_key))
        .map_err(|_| Error::Config("the S3 key does not make a valid x-api-key header".into()))?;
    key.set_sensitive(true);
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| Error::Config(format!("catalog client: {e}")))?;
    let mut names = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..1000 {
        let mut req = http.get(&url).header("x-api-key", key.clone());
        if let Some(t) = &token {
            req = req.query(&[("page_token", t.as_str())]);
        }
        let resp = req.send().await.map_err(|e| Error::Store(format!("catalog GET {url}: {e}")))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(Error::Store(format!("catalog GET {url}: {status} {body}")));
        }
        let page: Listing = serde_json::from_str(&body)
            .map_err(|e| Error::Store(format!("catalog GET {url}: unreadable answer: {e}")))?;
        names.extend(page.tables.iter().map(|id| id.rsplit('$').next().unwrap_or(id).to_string()));
        match page.page_token.filter(|t| !t.is_empty()) {
            Some(t) => token = Some(t),
            None => break,
        }
    }
    names.sort();
    names.dedup();
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = r#"
[[store]]
name = "production"
kind = "plain"
endpoint = "http://localhost:8333"
bucket = "graph"
namespace = "lance"
env_file = "/abs/prod.env"

[[store]]
name = "the table-bucket dev store"
kind = "table-bucket"
endpoint = "http://127.0.0.1:27404"
catalog = "http://127.0.0.1:27405"
bucket = "graph-table-buckets-spike"
namespace = "vectormap"
env_file = "/abs/dev.env"
"#;

    fn parse(t: &str) -> Result<Vec<StoreEntry>, Error> {
        parse_stores(t, Path::new("/x/stores.toml"))
    }

    #[test]
    fn the_file_reads_in_order_with_both_kinds() {
        let s = parse(FILE).unwrap();
        assert_eq!(s.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), ["production", "the table-bucket dev store"]);
        assert_eq!((s[0].kind, s[0].catalog.as_str()), (StoreKind::Plain, ""));
        assert_eq!((s[1].kind, s[1].catalog.as_str()), (StoreKind::TableBucket, "http://127.0.0.1:27405"));
        assert_eq!(serde_json::to_string(&StoreKind::TableBucket).unwrap(), "\"table-bucket\"");
    }

    fn refused(t: &str, words: &[&str]) {
        let e = parse(t).unwrap_err().to_string();
        for w in words {
            assert!(e.contains(w), "{w:?} not in {e}");
        }
    }

    #[test]
    fn a_bad_entry_is_refused_naming_the_entry_and_the_rule() {
        let plain = |extra: &str| format!("[[store]]\nname = \"p\"\nkind = \"plain\"\nendpoint = \"e\"\nbucket = \"b\"\n{extra}");
        refused(&format!("{FILE}\n[[store]]\nname = \"production\"\nkind = \"plain\"\nendpoint = \"e\"\nbucket = \"b\"\nnamespace = \"lance\"\nenv_file = \"/a\"\n"),
            &["\"production\"", "used twice"]);
        refused(&plain("namespace = \"lance\"\nenv_file = \"/a\"\n").replace("\"plain\"", "\"bucketed\""), &["\"p\"", "\"bucketed\"", "not known"]);
        refused(&plain("namespace = \"other\"\nenv_file = \"/a\"\n"), &["\"p\"", "namespace is \"lance\""]);
        refused(&plain("namespace = \"lance\"\ncatalog = \"http://c\"\nenv_file = \"/a\"\n"), &["\"p\"", "no catalog"]);
        refused(&plain("namespace = \"lance\"\nenv_file = \"relative.env\"\n"), &["\"p\"", "not an absolute path"]);
        let tb = "[[store]]\nname = \"t\"\nkind = \"table-bucket\"\nendpoint = \"e\"\nbucket = \"b\"\nenv_file = \"/a\"\n";
        refused(&format!("{tb}namespace = \"vectormap\"\n"), &["\"t\"", "needs its catalog"]);
        refused(&format!("{tb}namespace = \"ns\"\ncatalog = \"http://c\"\n"), &["\"t\"", "shorter than 3"]);
    }

    #[test]
    fn the_config_takes_the_entry_and_only_the_key_from_the_env_file() {
        let e = &parse(FILE).unwrap()[0];
        let env = "# a comment\nS3_ENDPOINT=http://elsewhere:1\nS3_BUCKET=not-this-one\nS3_ACCESS_KEY=ak\nexport S3_SECRET_KEY=\"sk\"\nOTHER=x\n";
        let c = e.config_from(env).unwrap();
        assert_eq!((c.endpoint.as_str(), c.bucket.as_str(), c.namespace.as_str()), ("http://localhost:8333", "graph", "lance"));
        assert_eq!((c.access_key.as_str(), c.secret_key.as_str(), c.region.as_str(), c.allow_http), ("ak", "sk", "us-east-1", true));
        let e2 = &parse(FILE).unwrap()[1];
        let c = e2.config_from("S3_ACCESS_KEY=a\nS3_SECRET_KEY=s\nS3_REGION=eu\nS3_ALLOW_HTTP=false\n").unwrap();
        assert_eq!((c.catalog.as_str(), c.namespace.as_str(), c.region.as_str(), c.allow_http), ("http://127.0.0.1:27405", "vectormap", "eu", false));
        let err = e.config_from("S3_ACCESS_KEY=supersecret\n").unwrap_err().to_string();
        assert!(err.contains("\"production\"") && err.contains("S3_SECRET_KEY") && !err.contains("supersecret"), "{err}");
    }

    #[test]
    fn nothing_in_this_module_can_write() {
        // the module's own source, outside its tests, names no call that writes to a store
        let src = include_str!("stores.rs");
        let code: String = src[..src.find("#[cfg(test)]").unwrap()]
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        for w in [
            ".add(", "merge_insert", ".delete(", ".update(", "create_table", "create_empty_table", "create_index",
            "drop_table", "optimize", "declare_table", "compact", ".post(", ".put(", "add_columns", "drop_columns",
        ] {
            assert!(!code.contains(w), "stores.rs names {w}");
        }
    }
}

/// Read-only picker tests against a live table-bucket store. Ignored by default; requires `S3_*`
/// environment variables.
#[cfg(test)]
mod live {
    use super::*;

    async fn store() -> Store {
        let cfg = StoreConfig::from_env().expect("the store's S3_* values");
        Store::open(&cfg).await.expect("open the store")
    }

    #[tokio::test]
    #[ignore = "needs a live table-bucket store; run by spikes/the-vector-map/test-store.sh"]
    async fn a_table_bucket_store_lists_its_tables_and_pages_one_with_the_vector_withheld() {
        let store = store().await;
        let tables = list_tables(&store, StoreKind::TableBucket).await.unwrap();
        let names: Vec<&str> = tables.iter().map(|t| t.table.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted, "alphabetical");
        for home in crate::HOME_TABLES {
            assert!(names.contains(&home), "{home} is listed");
        }
        let versions_before: Vec<(String, u64)> = tables.iter().map(|t| (t.table.clone(), t.version)).collect();

        let q = PageQuery { filter: "object_kind = 'tile'".into(), order_by: "node_id".into(), desc: false, limit: 5, offset: 0 };
        let page = read_page(&store, StoreKind::TableBucket, "node_embedding", &q).await.unwrap();
        assert_eq!(page.hidden, vec!["embedder".to_string()]);
        assert!(page.columns.iter().any(|c| c.name == "embedder_status"));
        assert_eq!(page.rows.len(), 5);
        assert!(page.sorted);
        assert!(page.rows.iter().all(|r| r["object_kind"] == "tile"));
        let ids: Vec<&str> = page.rows.iter().map(|r| r["node_id"].as_str().unwrap()).collect();
        let mut s = ids.clone();
        s.sort();
        assert_eq!(ids, s);

        let nodes = read_page(&store, StoreKind::TableBucket, "nodes", &PageQuery { limit: 3, ..Default::default() }).await.unwrap();
        assert!(nodes.hidden.is_empty(), "nodes has no vector column");
        assert!(nodes.columns.iter().any(|c| c.name == "block_id"));

        match read_page(&store, StoreKind::TableBucket, "no_such_table", &PageQuery::default()).await {
            Err(Error::Store(m)) => assert!(m.contains("no_such_table"), "{m}"),
            other => panic!("expected Error::Store naming it, got {:?}", other.map(|p| p.table)),
        }

        let after: Vec<(String, u64)> = list_tables(&store, StoreKind::TableBucket)
            .await
            .unwrap()
            .into_iter()
            .map(|t| (t.table, t.version))
            .collect();
        assert_eq!(after, versions_before, "reading changed no version");
    }
}
