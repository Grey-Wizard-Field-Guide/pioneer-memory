//! Table buckets: the store's two doors to server-managed tables.
//!
//! [`declare_table`] makes a table exist, once, through the store's catalog, and creates it there
//! empty with the columns it is given. [`open_table`] opens it by its plain S3 path and never calls
//! the catalog. Nothing above this module names the catalog, the server or its maintenance worker.
//!
//! Neither function checks where it is pointed: they operate on whatever store configuration they
//! are given. Environment safety checks belong in the calling scripts and binaries.

use std::collections::BTreeMap;

use arrow_schema::{DataType, SchemaRef};
use lancedb::database::CreateTableMode;

use crate::{store_err, Error, Store};

/// The delimiter the catalog joins identifier parts with.
const DELIMITER: char = '$';
/// Bucket and namespace names shorter than this fail at the server with a misleading error.
const MIN_NAME: usize = 3;

/// A table's place in the store's table bucket: the `s3://` location the catalog returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableLocation(pub String);

/// Make `name` exist in the store's table bucket, through the catalog, with the store's key, and
/// create it there empty with `schema`'s columns, so `open_table` can open it at once.
/// Creates the bucket and the namespace first if they are not there. Safe to call again:
/// a table already declared returns the same location.
///
/// The catalog calls, each carrying `x-api-key: <access>:<secret>`, in order and only when needed:
/// the declare (`POST /v1/table/<bucket>$<namespace>$<name>/declare`); if the catalog answers that
/// the bucket or namespace is not there, `POST /v1/namespace/<bucket>/create`,
/// `POST /v1/namespace/<bucket>$<namespace>/create` (each "already exists" is taken as done), and
/// the declare again. Then the table is created at the returned location by path, with the S3 key.
///
/// A table already there with other columns fails with [`Error::Store`] naming the difference, and
/// nothing is changed.
pub async fn declare_table(
    store: &Store,
    name: &str,
    schema: SchemaRef,
) -> Result<TableLocation, Error> {
    let cfg = store.config();
    check_names(&cfg.bucket, &cfg.namespace, name)?;
    if cfg.catalog.trim().is_empty() {
        return Err(Error::Config(
            "S3_CATALOG is not set: declaring a table needs the store's catalog".to_string(),
        ));
    }
    let catalog = Catalog::new(&cfg.catalog, &cfg.access_key, &cfg.secret_key)?;
    let expected = layout(&cfg.bucket, &cfg.namespace, name);

    let table_id = join(&[&cfg.bucket, &cfg.namespace, name]);
    let location = match catalog.declare(&table_id).await? {
        Declared::Location(loc) => loc,
        Declared::ParentMissing(why) => {
            catalog.create_namespace(&cfg.bucket).await?;
            catalog
                .create_namespace(&join(&[&cfg.bucket, &cfg.namespace]))
                .await?;
            match catalog.declare(&table_id).await? {
                Declared::Location(loc) => loc,
                Declared::ParentMissing(again) => {
                    return Err(Error::Store(format!(
                        "declare {table_id}: {again} (first: {why}), after creating the bucket and namespace"
                    )))
                }
            }
        }
    };
    if location.trim_end_matches('/') != expected {
        return Err(Error::Store(format!(
            "the catalog put {name} at {location}, not at {expected}; open_table finds tables by \
             {expected}, so the two would disagree"
        )));
    }

    match open_at(store, name, &expected).await? {
        Some(table) => {
            let have = table.schema().await.map_err(store_err)?;
            if let Some(diff) = schema_difference(&have, &schema) {
                return Err(Error::Store(format!(
                    "{name} is already declared at {expected} with other columns: {diff}"
                )));
            }
        }
        None => {
            store
                .conn()
                .create_empty_table(name, schema)
                .location(expected.clone())
                .mode(CreateTableMode::Create)
                .execute()
                .await
                .map_err(store_err)?;
        }
    }
    Ok(TableLocation(expected))
}

/// Open `name` by its plain S3 path, to read and write, with the store's S3 key.
/// Never calls the catalog.
///
/// The path is `s3://<bucket>/<namespace>/<name>`, the catalog's layout, with no `.lance` suffix.
/// A name with no table there fails with [`Error::Store`] naming it; nothing is created.
pub async fn open_table(store: &Store, name: &str) -> Result<lancedb::Table, Error> {
    let cfg = store.config();
    check_names(&cfg.bucket, &cfg.namespace, name)?;
    let location = layout(&cfg.bucket, &cfg.namespace, name);
    open_at(store, name, &location).await?.ok_or_else(|| {
        Error::Store(format!(
            "no table {name} at {location}: declare it with declare_table first"
        ))
    })
}

// ---- one read request: each table opened once, the flush record read once -------------------------

tokio::task_local! {
    static READ_REQUEST: std::sync::Arc<ReadRequest>;
}

type Shared<T> = std::sync::Arc<tokio::sync::OnceCell<T>>;

/// What one read request has opened: each table once (at its newest when first asked, or at one version),
/// and the flush record's version once, shared by every step of the request. Nothing a read returns is
/// kept: only the open handles and the version, and only until the request ends.
#[derive(Default)]
struct ReadRequest {
    tables: std::sync::Mutex<std::collections::HashMap<String, Shared<lancedb::Table>>>,
    pins: std::sync::Mutex<std::collections::HashMap<String, Shared<Option<crate::StoreVersion>>>>,
}

/// Run `f` as one read request: inside it, [`open_shared`] opens each table once and [`pin_shared`] reads
/// the flush record once. Outside one, both open and read afresh every time, as before.
pub async fn read_request<F: std::future::Future>(f: F) -> F::Output {
    READ_REQUEST.scope(std::sync::Arc::new(ReadRequest::default()), f).await
}

/// `name` to read, at version `at` (`None`: its newest), opened once per read request and shared by its
/// steps; outside a read request, opened afresh as [`open_table`] does. The handle at `None` is never
/// checked out: a version is its own handle. A failed open is not kept.
pub(crate) async fn open_shared(store: &Store, name: &str, at: Option<u64>) -> Result<lancedb::Table, Error> {
    let fresh = || async move {
        let tbl = open_table(store, name).await?;
        if let Some(v) = at {
            tbl.checkout(v).await.map_err(|e| Error::Store(format!("{name} at version {v}: {e}")))?;
        }
        Ok::<_, Error>(tbl)
    };
    let Ok(req) = READ_REQUEST.try_with(|r| r.clone()) else { return fresh().await };
    let cfg = store.config();
    let key = format!("{}|{}|{:?}", cfg.endpoint, layout(&cfg.bucket, &cfg.namespace, name), at);
    let cell = req.tables.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_default().clone();
    cell.get_or_try_init(fresh).await.cloned()
}

/// The flush record's version for `flush_log`, read once per read request by `read`; outside one, read
/// every time. A failed read is not kept.
pub(crate) async fn pin_shared<F, Fut>(store: &Store, flush_log: &str, read: F) -> Result<Option<crate::StoreVersion>, Error>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Result<Option<crate::StoreVersion>, Error>>,
{
    pin_shared_of(store.config(), flush_log, read).await
}

async fn pin_shared_of<F, Fut>(cfg: &crate::StoreConfig, flush_log: &str, read: F) -> Result<Option<crate::StoreVersion>, Error>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Result<Option<crate::StoreVersion>, Error>>,
{
    let Ok(req) = READ_REQUEST.try_with(|r| r.clone()) else { return read().await };
    let key = format!("{}|{}", cfg.endpoint, layout(&cfg.bucket, &cfg.namespace, flush_log));
    let cell = req.pins.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_default().clone();
    cell.get_or_try_init(read).await.cloned()
}

/// Open the table at `location` through the store's connection, or `None` when nothing is there.
async fn open_at(store: &Store, name: &str, location: &str) -> Result<Option<lancedb::Table>, Error> {
    let t0 = std::time::Instant::now();
    let mut open = store.conn().open_table(name).location(location.to_string());
    if let Some(params) = crate::readlog::read_params(name) {
        open = open.lance_read_params(params);
    }
    match open.execute().await {
        Ok(table) => {
            crate::readlog::read(name, "open", t0, None, None, None);
            Ok(Some(table))
        }
        Err(lancedb::Error::TableNotFound { .. }) => Ok(None),
        // A location with no dataset under it is reported as not found by the object store.
        Err(e) if is_not_found(&e.to_string()) => Ok(None),
        Err(e) => Err(store_err(e)),
    }
}

fn is_not_found(msg: &str) -> bool {
    msg.contains("was not found") || msg.contains("Not found") || msg.contains("not found")
}

/// `s3://<bucket>/<namespace>/<name>`: where the catalog lays a table out.
fn layout(bucket: &str, namespace: &str, name: &str) -> String {
    format!("s3://{bucket}/{namespace}/{name}")
}

fn join(parts: &[&str]) -> String {
    parts.join(&DELIMITER.to_string())
}

/// The names are checked before any call: the server's own error for a short bucket name misleads,
/// and a delimiter or slash inside a part would name a different table.
fn check_names(bucket: &str, namespace: &str, name: &str) -> Result<(), Error> {
    for (what, value) in [("bucket", bucket), ("namespace", namespace)] {
        if value.chars().count() < MIN_NAME {
            return Err(Error::Config(format!(
                "the {what} name {value:?} is shorter than {MIN_NAME} characters; a table bucket's \
                 {what} name must have at least {MIN_NAME}"
            )));
        }
    }
    for (what, value) in [("bucket", bucket), ("namespace", namespace), ("table", name)] {
        if value.is_empty() || value.contains(DELIMITER) || value.contains('/') {
            return Err(Error::Config(format!(
                "the {what} name {value:?} is empty or holds '{DELIMITER}' or '/'"
            )));
        }
    }
    Ok(())
}

/// What differs between the columns a table has and the columns asked for, or `None`.
/// Compares names, types and nullability; field metadata is ignored.
fn schema_difference(have: &arrow_schema::Schema, want: &arrow_schema::Schema) -> Option<String> {
    let cols = |s: &arrow_schema::Schema| -> BTreeMap<String, (DataType, bool)> {
        s.fields()
            .iter()
            .map(|f| (f.name().clone(), (f.data_type().clone(), f.is_nullable())))
            .collect()
    };
    let (have, want) = (cols(have), cols(want));
    let mut out = Vec::new();
    for (name, w) in &want {
        match have.get(name) {
            None => out.push(format!("{name} is asked for but not there")),
            Some(h) if h != w => out.push(format!(
                "{name} is {} but {} was asked for",
                describe(h),
                describe(w)
            )),
            _ => {}
        }
    }
    for name in have.keys() {
        if !want.contains_key(name) {
            out.push(format!("{name} is there but not asked for"));
        }
    }
    (!out.is_empty()).then(|| out.join("; "))
}

fn describe((ty, nullable): &(DataType, bool)) -> String {
    format!("{ty}{}", if *nullable { " (nullable)" } else { "" })
}

// ---- the catalog calls a project's bucket needs (stage 3.5, A4 and A5) ---------------------------------

#[derive(serde::Deserialize)]
struct Namespaces {
    namespaces: Vec<String>,
}

#[derive(serde::Deserialize)]
struct Tables {
    tables: Vec<String>,
}

fn catalog_of(cfg: &crate::StoreConfig) -> Result<Catalog, Error> {
    if cfg.catalog.trim().is_empty() {
        return Err(Error::Config("S3_CATALOG is not set: the call needs the store's catalog".to_string()));
    }
    Catalog::new(&cfg.catalog, &cfg.access_key, &cfg.secret_key)
}

/// The table buckets (top-level namespaces) the catalog holds.
pub(crate) async fn catalog_list_namespaces(cfg: &crate::StoreConfig) -> Result<Vec<String>, Error> {
    let c = catalog_of(cfg)?;
    let path = format!("/v1/namespace/{DELIMITER}/list");
    let (status, body) = c.get(&path).await?;
    if !status.is_success() {
        return Err(Error::Store(format!("catalog GET {path}: {status} {body}")));
    }
    let n: Namespaces = serde_json::from_str(&body)
        .map_err(|e| Error::Store(format!("catalog GET {path}: unreadable answer {body:?}: {e}")))?;
    Ok(n.namespaces)
}

/// The tables of `<bucket>$<namespace>`, by name.
pub(crate) async fn catalog_list_tables(cfg: &crate::StoreConfig, bucket: &str, namespace: &str) -> Result<Vec<String>, Error> {
    check_names(bucket, namespace, "t")?;
    let c = catalog_of(cfg)?;
    let path = format!("/v1/namespace/{}/table/list", join(&[bucket, namespace]));
    let (status, body) = c.get(&path).await?;
    if status == reqwest::StatusCode::NOT_FOUND {
        return Ok(vec![]);
    }
    if !status.is_success() {
        return Err(Error::Store(format!("catalog GET {path}: {status} {body}")));
    }
    let t: Tables = serde_json::from_str(&body)
        .map_err(|e| Error::Store(format!("catalog GET {path}: unreadable answer {body:?}: {e}")))?;
    Ok(t.tables.into_iter().map(|x| x.rsplit(DELIMITER).next().unwrap_or_default().to_string()).collect())
}

/// Create a namespace (a table bucket, at the top level), through the catalog; one already there is done.
pub(crate) async fn catalog_create_namespace(cfg: &crate::StoreConfig, id: &str) -> Result<(), Error> {
    catalog_of(cfg)?.create_namespace(id).await
}

/// Drop one table through the catalog (its files go with it).
pub(crate) async fn catalog_drop_table(cfg: &crate::StoreConfig, bucket: &str, namespace: &str, name: &str) -> Result<(), Error> {
    check_names(bucket, namespace, name)?;
    let c = catalog_of(cfg)?;
    let path = format!("/v1/table/{}/drop", join(&[bucket, namespace, name]));
    let (status, body) = c.post(&path).await?;
    if status.is_success() || status == reqwest::StatusCode::NOT_FOUND {
        Ok(())
    } else {
        Err(Error::Store(format!("catalog POST {path}: {status} {body}")))
    }
}

/// Drop a namespace (a bucket, at the top level); the catalog refuses one that still holds a table.
pub(crate) async fn catalog_drop_namespace(cfg: &crate::StoreConfig, id: &str) -> Result<(), Error> {
    let c = catalog_of(cfg)?;
    let path = format!("/v1/namespace/{id}/drop");
    let (status, body) = c.post(&path).await?;
    if status.is_success() || status == reqwest::StatusCode::NOT_FOUND {
        Ok(())
    } else {
        Err(Error::Store(format!("catalog POST {path}: {status} {body}")))
    }
}

/// The catalog: its base URL and a client that sends the store's key on every call.
struct Catalog {
    base: String,
    http: reqwest::Client,
}

enum Declared {
    Location(String),
    /// The catalog answered 404: the bucket or the namespace is not there. Carries its message.
    ParentMissing(String),
}

#[derive(serde::Deserialize)]
struct DeclareResponse {
    location: String,
}

impl Catalog {
    fn new(base: &str, access: &str, secret: &str) -> Result<Catalog, Error> {
        let mut key = reqwest::header::HeaderValue::from_str(&format!("{access}:{secret}"))
            .map_err(|_| Error::Config("the S3 key does not make a valid x-api-key header".into()))?;
        key.set_sensitive(true);
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("x-api-key", key);
        let http = reqwest::Client::builder()
            .default_headers(headers)
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|e| Error::Config(format!("catalog client: {e}")))?;
        Ok(Catalog { base: base.trim_end_matches('/').to_string(), http })
    }

    async fn post(&self, path: &str) -> Result<(reqwest::StatusCode, String), Error> {
        let url = format!("{}{path}", self.base);
        let resp = self
            .http
            .post(&url)
            .json(&serde_json::json!({}))
            .send()
            .await
            .map_err(|e| Error::Store(format!("catalog POST {url}: {e}")))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        Ok((status, body))
    }

    async fn get(&self, path: &str) -> Result<(reqwest::StatusCode, String), Error> {
        let url = format!("{}{path}", self.base);
        let resp = self.http.get(&url).send().await.map_err(|e| Error::Store(format!("catalog GET {url}: {e}")))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        Ok((status, body))
    }

    async fn declare(&self, table_id: &str) -> Result<Declared, Error> {
        let path = format!("/v1/table/{table_id}/declare");
        let (status, body) = self.post(&path).await?;
        if status.is_success() {
            let parsed: DeclareResponse = serde_json::from_str(&body).map_err(|e| {
                Error::Store(format!("catalog POST {path}: unreadable answer {body:?}: {e}"))
            })?;
            Ok(Declared::Location(parsed.location))
        } else if status == reqwest::StatusCode::NOT_FOUND {
            Ok(Declared::ParentMissing(body))
        } else {
            Err(Error::Store(format!("catalog POST {path}: {status} {body}")))
        }
    }

    /// Create a namespace (a bucket, at the top level). "Already exists" is done.
    async fn create_namespace(&self, id: &str) -> Result<(), Error> {
        let path = format!("/v1/namespace/{id}/create");
        let (status, body) = self.post(&path).await?;
        if status.is_success() || status == reqwest::StatusCode::CONFLICT {
            Ok(())
        } else {
            Err(Error::Store(format!("catalog POST {path}: {status} {body}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{Field, Schema};

    #[test]
    fn the_layout_has_no_lance_suffix() {
        assert_eq!(
            layout("graph-table-buckets-spike", "lance", "demo"),
            "s3://graph-table-buckets-spike/lance/demo"
        );
        assert_eq!(join(&["b", "ns", "t"]), "b$ns$t");
    }

    #[test]
    fn short_bucket_and_namespace_names_are_refused_naming_the_rule() {
        let e = check_names("ab", "lance", "t").unwrap_err().to_string();
        assert!(e.contains("bucket") && e.contains("shorter than 3"), "{e}");
        let e = check_names("abc", "ns", "t").unwrap_err().to_string();
        assert!(e.contains("namespace") && e.contains("shorter than 3"), "{e}");
        assert!(check_names("abc", "lance", "a$b").is_err());
        assert!(check_names("abc", "lance", "a/b").is_err());
        assert!(check_names("abc", "lance", "").is_err());
        assert!(check_names("abc", "lance", "t").is_ok());
    }

    #[test]
    fn a_schema_difference_names_each_column() {
        let a = Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("n", DataType::Int64, true),
        ]);
        assert_eq!(schema_difference(&a, &a), None);
        let b = Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("n", DataType::Int32, true),
            Field::new("extra", DataType::Utf8, true),
        ]);
        let d = schema_difference(&a, &b).unwrap();
        assert!(d.contains("n is Int64 (nullable) but Int32 (nullable) was asked for"), "{d}");
        assert!(d.contains("extra is asked for but not there"), "{d}");
        let d = schema_difference(&b, &a).unwrap();
        assert!(d.contains("extra is there but not asked for"), "{d}");
    }

    /// Inside one read request the flush record is read once and shared; outside one, and in the next
    /// request, it is read again; a failed read is not kept. Offline: nothing here reaches a store.
    #[tokio::test]
    async fn a_read_request_reads_the_flush_record_once_and_keeps_no_failure() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let cfg = crate::StoreConfig {
            endpoint: "http://127.0.0.1:9".into(),
            bucket: "nowhere".into(),
            access_key: "k".into(),
            secret_key: "s".into(),
            region: "us-east-1".into(),
            allow_http: true,
            catalog: "http://127.0.0.1:9".into(),
            namespace: "lance".into(),
            assets_bucket: None,
        };
        let reads = AtomicUsize::new(0);
        let fail_first = AtomicUsize::new(0);
        let read = || async {
            reads.fetch_add(1, Ordering::SeqCst);
            Ok(Some(crate::StoreVersion([("nodes".to_string(), 7u64)].into_iter().collect())))
        };
        // outside a read request: every time, as before
        pin_shared_of(&cfg, "flush_log", read).await.unwrap();
        pin_shared_of(&cfg, "flush_log", read).await.unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), 2);
        // one read request: once, every step the same answer
        let got = read_request(async {
            let a = pin_shared_of(&cfg, "flush_log", read).await.unwrap();
            let b = pin_shared_of(&cfg, "flush_log", read).await.unwrap();
            let c = pin_shared_of(&cfg, "flush_log", read).await.unwrap();
            assert_eq!(a, b);
            assert_eq!(b, c);
            a
        })
        .await;
        assert_eq!(reads.load(Ordering::SeqCst), 3);
        assert_eq!(got.unwrap().0.get("nodes"), Some(&7));
        // the next request reads it again
        read_request(async { pin_shared_of(&cfg, "flush_log", read).await.unwrap() }).await;
        assert_eq!(reads.load(Ordering::SeqCst), 4);
        // a failure is not kept: the next step of the same request reads again
        read_request(async {
            let flaky = || async {
                if fail_first.fetch_add(1, Ordering::SeqCst) == 0 {
                    Err(Error::Store("flush_log: unreachable".into()))
                } else {
                    Ok(None)
                }
            };
            assert!(pin_shared_of(&cfg, "flush_log", flaky).await.is_err());
            assert_eq!(pin_shared_of(&cfg, "flush_log", flaky).await.unwrap(), None);
            assert_eq!(pin_shared_of(&cfg, "flush_log", flaky).await.unwrap(), None);
        })
        .await;
        assert_eq!(fail_first.load(Ordering::SeqCst), 2);
    }
}
