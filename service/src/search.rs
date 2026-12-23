//! Search: the embedder behind a trait, and the ranking as a pure function over rows already
//! loaded. Nothing here opens the store or calls the network except the one
//! implementation of [`Embedder`].

use std::collections::HashMap;
use std::pin::Pin;

use futures::Future;
use serde::{Deserialize, Serialize};
use store::{BeatRow, Neighbour, NodeRow, TileRow};

/// A block whose text is exactly this is dropped before the k nearest are taken so empty blocks
/// do not crowd search results.
pub const EMPTY_TEXT: &str = "(no output)";

/// Turn text into vectors. One implementation calls the configured embedder; a test passes a
/// stub.
pub trait Embedder: Send + Sync {
    /// Embed each text, in order.
    fn embed(
        &self,
        texts: Vec<String>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>>;
    /// Where this embedder is, for `/health`.
    fn url(&self) -> String;
    /// The width of every vector it gives, when it is known before a call.
    fn width(&self) -> Option<usize> {
        None
    }
    /// Embed for a job (the re-embedding in the pass): counted under the job's own model-call cap, never the
    /// search cap.
    fn embed_job(
        &self,
        texts: Vec<String>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>> {
        self.embed(texts)
    }
}

/// The keys of a task type's section that are not its "other settings" (`narrate.NOT_SETTINGS`): the ones the
/// setup's key hashes by name, the section's `kind` and `rank`, and `max_tokens`.
pub const NOT_SETTINGS: [&str; 9] = ["model", "endpoint", "prompt", "mode", "temperature", "view", "kind", "rank", "max_tokens"];

/// A setup's key, as `narrate._fingerprint` makes it: sha256 over model, mode, temperature, prompt and view
/// (and the settings when there are any), joined by U+001F, the first 16 hex digits. The two must agree: a
/// vector's `_setup` cell is this key, written by the tools and compared here.
pub fn setup_fingerprint(prompt: &str, model: &str, mode: &str, temp: &str, view: &str, settings: &str) -> String {
    use sha2::Digest;
    let mut parts = vec![model, mode, temp, prompt, view];
    if !settings.is_empty() {
        parts.push(settings);
    }
    hex::encode(sha2::Sha256::digest(parts.join("\u{1f}").as_bytes()))[..16].to_string()
}

/// JSON with every object's keys sorted and no spaces: `json.dumps(…, sort_keys=True, separators=(",", ":"))`.
pub fn canonical_json(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let inner: Vec<String> = keys
                .iter()
                .map(|k| format!("{}:{}", serde_json::Value::String((*k).clone()), canonical_json(&m[*k])))
                .collect();
            format!("{{{}}}", inner.join(","))
        }
        serde_json::Value::Array(a) => format!("[{}]", a.iter().map(canonical_json).collect::<Vec<_>>().join(",")),
        other => other.to_string(),
    }
}

/// What fulfils an embedding task type now: the model service a `models.<task_type>` setting names (or, for a
/// store with no settings, its roles-file section).
#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
    pub model: String,
    pub url: String,
    /// The NAME of the key in the secrets (`""`: no key). Its value is read from the environment at each call
    /// and never printed.
    pub key_env: String,
    pub normalize: bool,
}

impl Binding {
    /// A `models.<task_type>` value as the store's settings hold it: `None` when unset (null), or when it is not
    /// an `embeddings` model service ("not connected").
    pub fn from_setting(value: &serde_json::Value, roles_normalize: bool) -> Option<Binding> {
        Self::checked(value, roles_normalize).ok().flatten()
    }

    /// As [`Binding::from_setting`], with the reason a set value is refused at use: not an `embeddings` service,
    /// a key name outside `MODEL_KEY_…` (never read), or an address that may not be called. `Ok(None)`: unset.
    pub fn checked(value: &serde_json::Value, roles_normalize: bool) -> Result<Option<Binding>, String> {
        let Some(m) = value.as_object() else { return Ok(None) };
        if m.get("protocol").and_then(|v| v.as_str()) != Some("embeddings") {
            return Err("not connected: it is not an embeddings model service".into());
        }
        let key_env = m.get("key_env").and_then(|v| v.as_str()).unwrap_or("");
        if !crate::settings::key_env_allowed(key_env) {
            return Err(format!("not connected: a key name must start with {}", crate::settings::MODEL_KEY_PREFIX));
        }
        let url = m.get("url").and_then(|v| v.as_str()).unwrap_or("");
        crate::settings::url_allowed(url).map_err(|e| format!("not connected: the url {e}"))?;
        Ok(Self::unchecked(m, roles_normalize))
    }

    fn unchecked(m: &serde_json::Map<String, serde_json::Value>, roles_normalize: bool) -> Option<Binding> {
        Some(Binding {
            model: m.get("model")?.as_str()?.to_string(),
            url: m.get("url")?.as_str()?.to_string(),
            key_env: m.get("key_env").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            normalize: m.get("normalize").and_then(|v| v.as_bool()).unwrap_or(roles_normalize),
        })
    }
}

/// The embedding task type: the service's question embedding goes through the same
/// task type the tools embed through, so the service names no model and no endpoint. Its width and its other
/// settings are the roles file's section; what fulfils it — model, address, key — is `models.<task_type>` in
/// the store's settings, swapped at once when that setting changes ([`TaskTypeEmbedder::set_binding`]). Unset:
/// "not connected", and a question is refused saying so. One POST per question, OpenAI-shaped; every request
/// counted, and refused past the search cap of the clock hour (`DT_SERVICE_CALL_CAP` when the environment sets
/// it, else `store.search_call_cap`; the count starts again at the top of every hour, local time). (Not the
/// model-call cap: that is each job's.)
pub struct TaskTypeEmbedder {
    /// The section's label: the map's vector column the question is searched in.
    pub label: String,
    /// The active vector width (mutable at runtime when the store is initialized or re-dimensioned).
    width: std::sync::RwLock<Option<usize>>,
    /// The section's other settings (`normalize` given its default), for the setup's key.
    rest: serde_json::Map<String, serde_json::Value>,
    roles_normalize: bool,
    binding: std::sync::RwLock<Option<Binding>>,
    env_cap: Option<u32>,
    cap_rule: std::sync::RwLock<Option<CapRule>>,
    /// The clock hour being counted, and the calls in it.
    window: std::sync::Arc<std::sync::Mutex<(String, u32)>>,
    calls: std::sync::Arc<std::sync::atomic::AtomicU32>,
    resolver: std::sync::RwLock<Resolver>,
}

/// How a model service's host is resolved at use (a test puts its own).
pub type Resolver = std::sync::Arc<
    dyn Fn(String, u16) -> Pin<Box<dyn Future<Output = Result<Vec<std::net::SocketAddr>, String>> + Send>> + Send + Sync,
>;

/// The system's resolver.
pub fn system_resolver() -> Resolver {
    std::sync::Arc::new(|host: String, port: u16| {
        Box::pin(async move {
            tokio::net::lookup_host((host.as_str(), port)).await.map(|i| i.collect()).map_err(|e| e.to_string())
        })
    })
}

/// Vet a model service's address at use: the write-time rules again, then the host resolved and EVERY address
/// it resolves to checked (none link-local, IPv4-mapped forms included). Answers the name and the vetted address
/// the call is pinned to (`None` for an address written as an IP). Refused: the reason, "not connected: …".
pub async fn vet(url: &str, resolve: &Resolver) -> Result<Option<(String, std::net::SocketAddr)>, String> {
    crate::settings::url_allowed(url).map_err(|e| format!("not connected: the url {e}"))?;
    let u = reqwest::Url::parse(url).map_err(|_| "not connected: the url does not read".to_string())?;
    let Some(url::Host::Domain(host)) = u.host() else { return Ok(None) };
    let port = u.port_or_known_default().unwrap_or(80);
    let addrs = resolve(host.to_string(), port).await.map_err(|e| format!("not connected: the url's host does not resolve ({e})"))?;
    if addrs.is_empty() {
        return Err("not connected: the url's host resolves to nothing".into());
    }
    if addrs.iter().any(|a| crate::settings::ip_forbidden(a.ip())) {
        return Err("not connected: the url's host resolves to a link-local address".into());
    }
    Ok(Some((host.to_string(), addrs[0])))
}

/// The client for one model call: no redirect followed, connected to the vetted address when the url names a host.
pub fn pinned_client(pin: &Option<(String, std::net::SocketAddr)>) -> Result<reqwest::Client, String> {
    pinned_client_with_timeout(pin, std::time::Duration::from_secs(120))
}

/// Like [`pinned_client`], with an explicit request timeout (used for interactive width probes).
pub fn pinned_client_with_timeout(
    pin: &Option<(String, std::net::SocketAddr)>,
    timeout: std::time::Duration,
) -> Result<reqwest::Client, String> {
    let mut b = reqwest::Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none());
    if let Some((host, addr)) = pin {
        b = b.resolve(host, *addr);
    }
    b.build().map_err(|e| format!("the model call's client: {e}"))
}

/// Timeout for interactive embedding-width auto-discovery during `PUT /settings/models.<label>`.
pub const PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(12);

/// Send a single SSRF-vetted `"ping"` embedding request to discover the model's vector dimension.
pub async fn probe_embedding_width(
    url: &str,
    model: &str,
    key_env: &str,
    resolver: &Resolver,
) -> Result<usize, String> {
    if !crate::settings::key_env_allowed(key_env) {
        return Err(format!("a key name must start with {}", crate::settings::MODEL_KEY_PREFIX));
    }
    crate::settings::url_allowed(url).map_err(|e| format!("the url {e}"))?;
    let key = if key_env.is_empty() {
        None
    } else {
        match std::env::var(key_env) {
            Ok(k) if !k.is_empty() => Some(k),
            _ => return Err(format!("its key {key_env} is not set on this machine")),
        }
    };
    let pin = vet(url, resolver).await?;
    let client = pinned_client_with_timeout(&pin, PROBE_TIMEOUT)?;
    let body = serde_json::json!({ "model": model, "input": ["ping"] });
    let mut req = client.post(url).json(&body);
    if let Some(k) = key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.map_err(|e| format!("{url}: {}", root_cause(&e)))?;
    if resp.status().is_redirection() {
        return Err(format!("{url}: HTTP {}: a redirect is refused on a model call", resp.status().as_u16()));
    }
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("{url}: HTTP {code} {}", text.chars().take(200).collect::<String>()));
    }
    let parsed: EmbedResponse = resp.json().await.map_err(|e| format!("{url}: {e}"))?;
    let first = parsed
        .data
        .first()
        .ok_or_else(|| format!("{url}: endpoint returned an empty embedding list"))?;
    let dim = first.embedding.len();
    if !(1..=65536).contains(&dim) {
        return Err(format!("{url}: endpoint returned an invalid embedding width {dim} (expected 1..=65536)"));
    }
    Ok(dim)
}

/// Where the search cap comes from when the environment does not set it: asked at each question, so a change to
/// the setting applies from the next one. `(cap, its name for the refusal)`.
pub type CapRule = std::sync::Arc<dyn Fn() -> (Option<u32>, String) + Send + Sync>;

/// The section `label` of the task-type file at `path`, read as the tools read it: an embedding (`kind =
/// "embedding"`) with an optional whole `width` (`1..=65536`) and an optional `normalize`. Answers the
/// optional width, `normalize`, the other settings, and the section's own `model` and `endpoint` when it names them.
fn embedding_section(
    path: &std::path::Path,
    label: &str,
) -> Result<(Option<usize>, bool, serde_json::Map<String, serde_json::Value>, Option<String>, Option<String>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("the task-type file {}: {e}", path.display()))?;
    let doc: toml::Table = text.parse().map_err(|e| format!("the task-type file {}: {e}", path.display()))?;
    let at = || format!("task type [{label}] in {}", path.display());
    let sec = doc.get(label).and_then(|v| v.as_table()).ok_or_else(|| format!("{} is not defined", at()))?;
    if sec.get("kind").and_then(|v| v.as_str()) != Some("embedding") {
        return Err(format!("{} is not an embedding (kind = \"embedding\")", at()));
    }
    let width = match sec.get("width") {
        None => None,
        Some(toml::Value::Integer(w)) if (1..=65536).contains(w) => Some(*w as usize),
        other => return Err(format!("{} has width {other:?}; it must be a whole number of at least 1", at())),
    };
    let normalize = match sec.get("normalize") {
        None => false,
        Some(toml::Value::Boolean(b)) => *b,
        Some(v) => return Err(format!("{} has normalize {v}; true or false", at())),
    };
    let mut rest = serde_json::Map::new();
    for (k, v) in sec {
        if !NOT_SETTINGS.contains(&k.as_str()) {
            rest.insert(k.clone(), serde_json::to_value(v).unwrap_or(serde_json::Value::Null));
        }
    }
    rest.insert("normalize".into(), serde_json::Value::Bool(normalize));
    let s = |k: &str| sec.get(k).and_then(|v| v.as_str()).map(str::to_string);
    Ok((width, normalize, rest, s("model"), s("endpoint")))
}

fn env_cap() -> Result<Option<u32>, String> {
    match std::env::var("DT_SERVICE_CALL_CAP") {
        Ok(v) if !v.trim().is_empty() => {
            Ok(Some(v.trim().parse::<u32>().map_err(|_| format!("DT_SERVICE_CALL_CAP={v} is not a number"))?))
        }
        _ => Ok(None),
    }
}

impl TaskTypeEmbedder {
    fn with(
        path: &std::path::Path,
        label: &str,
        binding: Option<Binding>,
        override_width: Option<usize>,
    ) -> Result<TaskTypeEmbedder, String> {
        let (section_width, normalize, rest, _, _) = embedding_section(path, label)?;
        let width = override_width.or(section_width);
        Ok(TaskTypeEmbedder {
            label: label.to_string(),
            width: std::sync::RwLock::new(width),
            rest,
            roles_normalize: normalize,
            binding: std::sync::RwLock::new(binding),
            env_cap: env_cap()?,
            cap_rule: std::sync::RwLock::new(None),
            window: Default::default(),
            calls: Default::default(),
            resolver: std::sync::RwLock::new(system_resolver()),
        })
    }

    /// Bound by the section's own `model` and `endpoint`: a store, test or tool with no settings. Anything the
    /// tools would refuse is refused, naming the file, the section and the rule.
    pub fn from_file(path: &std::path::Path, label: &str) -> Result<TaskTypeEmbedder, String> {
        let (section_width, normalize, _, model, endpoint) = embedding_section(path, label)?;
        let at = || format!("task type [{label}] in {}", path.display());
        let width = section_width.ok_or_else(|| format!("{} has no \"width\"", at()))?;
        let binding = Binding {
            model: model.ok_or_else(|| format!("{} has no \"model\"", at()))?,
            url: endpoint.ok_or_else(|| format!("{} has no \"endpoint\"", at()))?,
            key_env: String::new(),
            normalize,
        };
        Self::with(path, label, Some(binding), Some(width))
    }

    /// Bound by the store's setting `models.<label>` (`value`; null: not connected). Width is resolved
    /// from `initial_width` (live store schema), else `value.width`, else the roles file section.
    pub fn from_setting(path: &std::path::Path, label: &str, value: &serde_json::Value) -> Result<TaskTypeEmbedder, String> {
        Self::from_setting_with_width(path, label, value, None)
    }

    /// Like [`TaskTypeEmbedder::from_setting`], with an optional authoritative width from the live store schema.
    pub fn from_setting_with_width(
        path: &std::path::Path,
        label: &str,
        value: &serde_json::Value,
        initial_width: Option<usize>,
    ) -> Result<TaskTypeEmbedder, String> {
        let (_, normalize, _, _, _) = embedding_section(path, label)?;
        let setting_width = value
            .get("width")
            .and_then(|v| v.as_u64())
            .filter(|w| (1..=65536).contains(w))
            .map(|w| w as usize);
        Self::with(path, label, Binding::from_setting(value, normalize), initial_width.or(setting_width))
    }

    /// The active vector width, if known.
    pub fn current_width(&self) -> Option<usize> {
        *self.width.read().unwrap()
    }

    /// Update the active vector width at runtime (after store initialization or re-dimensioning).
    pub fn set_width(&self, w: Option<usize>) {
        *self.width.write().unwrap() = w;
    }

    /// The current host resolver.
    pub fn resolver(&self) -> Resolver {
        self.resolver.read().unwrap().clone()
    }

    /// What fulfils it now; `None`: not connected.
    pub fn binding(&self) -> Option<Binding> {
        self.binding.read().unwrap().clone()
    }

    /// Swap what fulfils it, from the next question: `value` is `models.<label>` as the settings hold it.
    /// Answers (before, after).
    pub fn set_binding(&self, value: &serde_json::Value) -> (Option<Binding>, Option<Binding>) {
        let next = Binding::from_setting(value, self.roles_normalize);
        let mut b = self.binding.write().unwrap();
        let before = std::mem::replace(&mut *b, next.clone());
        (before, next)
    }

    /// The key of the setup `b` makes vectors under: the section's other settings, `normalize` the binding's,
    /// and the active `width` when known so Rust and Python setup fingerprints always agree.
    pub fn setup_of(&self, b: &Binding) -> String {
        let mut rest = self.rest.clone();
        rest.insert("normalize".into(), serde_json::Value::Bool(b.normalize));
        if let Some(w) = self.current_width() {
            rest.insert("width".into(), serde_json::json!(w));
        }
        let settings = if rest.is_empty() { String::new() } else { canonical_json(&serde_json::Value::Object(rest)) };
        setup_fingerprint("", &b.model, "", "0.0", "", &settings)
    }

    /// How hosts are resolved at use (a test's stand-in names).
    pub fn set_resolver(&self, r: Resolver) {
        *self.resolver.write().unwrap() = r;
    }

    /// Where the search cap comes from when the environment does not set it.
    pub fn set_cap_rule(&self, rule: CapRule) {
        *self.cap_rule.write().unwrap() = Some(rule);
    }

    /// The cap now, and its name.
    pub fn cap(&self) -> (Option<u32>, String) {
        if let Some(c) = self.env_cap {
            return (Some(c), "DT_SERVICE_CALL_CAP".into());
        }
        match self.cap_rule.read().unwrap().as_ref() {
            Some(rule) => rule(),
            None => (None, "no cap".into()),
        }
    }

    /// Take one call of the clock hour `hour` (`YYYY-MM-DD HH`, local), or refuse it past the cap. A new
    /// hour starts the count again.
    pub fn take_slot(&self, hour: &str) -> Result<(), String> {
        let (cap, name) = self.cap();
        let mut w = self.window.lock().unwrap();
        if w.0 != hour {
            *w = (hour.to_string(), 0);
        }
        if let Some(cap) = cap {
            if w.1 >= cap {
                return Err(format!(
                    "{name}={cap} reached: {} [{}] calls made this hour (it starts again at the top of the hour); this one was not sent",
                    w.1, self.label
                ));
            }
        }
        w.1 += 1;
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    /// Requests sent so far by this process.
    pub fn calls(&self) -> u32 {
        self.calls.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn send(&self, texts: Vec<String>) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>> {
        let label = self.label.clone();
        let Some(b) = self.binding() else {
            return Box::pin(async move {
                Err(format!("[{label}] is not connected: models.{label} is not set in the store's settings"))
            });
        };
        if !crate::settings::key_env_allowed(&b.key_env) {
            return Box::pin(async move {
                Err(format!("[{label}] not connected: a key name must start with {}", crate::settings::MODEL_KEY_PREFIX))
            });
        }
        if let Err(e) = crate::settings::url_allowed(&b.url) {
            return Box::pin(async move { Err(format!("[{label}] not connected: the url {e}")) });
        }
        let key = if b.key_env.is_empty() {
            None
        } else {
            match std::env::var(&b.key_env) {
                Ok(k) if !k.is_empty() => Some(k),
                _ => {
                    let name = b.key_env.clone();
                    return Box::pin(async move {
                        Err(format!("[{label}] is not connected: its key {name} is not set on this machine"))
                    });
                }
            }
        };
        let resolver = self.resolver.read().unwrap().clone();
        let Some(width) = self.current_width() else {
            return Box::pin(async move {
                Err(format!("[{label}] is not connected: embedding width is not configured yet"))
            });
        };
        Box::pin(async move {
            let url = b.url.clone();
            let pin = vet(&url, &resolver).await.map_err(|e| format!("[{label}] {e}"))?;
            let client = pinned_client(&pin)?;
            let body = serde_json::json!({ "model": b.model, "input": texts });
            let mut req = client.post(&url).json(&body);
            if let Some(k) = key {
                req = req.bearer_auth(k);
            }
            let resp = req.send().await.map_err(|e| format!("{url}: {}", root_cause(&e)))?;
            if resp.status().is_redirection() {
                return Err(format!("{url}: HTTP {}: a redirect is refused on a model call", resp.status().as_u16()));
            }
            if !resp.status().is_success() {
                let code = resp.status().as_u16();
                let text = resp.text().await.unwrap_or_default();
                return Err(format!("{url}: HTTP {code} {}", text.chars().take(200).collect::<String>()));
            }
            let mut parsed: EmbedResponse = resp.json().await.map_err(|e| format!("{url}: {e}"))?;
            parsed.data.sort_by_key(|d| d.index);
            let mut out = Vec::with_capacity(parsed.data.len());
            for d in parsed.data {
                let mut v = d.embedding;
                if v.len() != width {
                    return Err(format!("[{label}] sets width = {width}, but the endpoint answered a vector of {}", v.len()));
                }
                if b.normalize {
                    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm > 0.0 {
                        v.iter_mut().for_each(|x| *x /= norm);
                    }
                }
                out.push(v);
            }
            Ok(out)
        })
    }
}

#[derive(Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedItem>,
}

#[derive(Deserialize)]
struct EmbedItem {
    #[serde(default)]
    index: usize,
    embedding: Vec<f32>,
}

impl Embedder for TaskTypeEmbedder {
    fn embed(
        &self,
        texts: Vec<String>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>> {
        let hour = chrono::Local::now().format("%Y-%m-%d %H").to_string();
        if self.binding().is_some() {
            if let Err(e) = self.take_slot(&hour) {
                return Box::pin(async move { Err(e) });
            }
        }
        self.send(texts)
    }

    fn embed_job(
        &self,
        texts: Vec<String>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>> {
        self.send(texts)
    }

    fn url(&self) -> String {
        self.binding().map(|b| b.url).unwrap_or_else(|| format!("not connected (models.{} is not set)", self.label))
    }

    fn width(&self) -> Option<usize> {
        self.current_width()
    }
}

/// The innermost thing that went wrong, so the page says "Connection refused" rather than three
/// layers of the client's own wrapping.
fn root_cause(e: &reqwest::Error) -> String {
    let mut cause: &dyn std::error::Error = e;
    while let Some(next) = cause.source() {
        cause = next;
    }
    cause.to_string()
}

/// An embedder that answers from a table, for the tests that must not reach the network.
pub struct StubEmbedder {
    /// What every call returns.
    pub vector: Vec<f32>,
}

impl Embedder for StubEmbedder {
    fn embed(
        &self,
        texts: Vec<String>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, String>> + Send>> {
        let v = self.vector.clone();
        Box::pin(async move { Ok(texts.iter().map(|_| v.clone()).collect()) })
    }

    fn url(&self) -> String {
        "stub".into()
    }

    fn width(&self) -> Option<usize> {
        Some(self.vector.len())
    }
}

/// One hit of a search.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hit {
    /// The block or node id.
    pub id: String,
    /// `beat`, `tile` or `point`.
    pub kind: String,
    /// The run, for a block.
    pub run: String,
    /// The session, for a block.
    pub session: String,
    /// The block's rank; 0 for a beat or a point.
    pub rank: i64,
    /// The block's index at its rank.
    pub seq: i64,
    /// The first beat covered.
    pub lo: i64,
    /// The last beat covered.
    pub hi: i64,
    /// The block's text, or a point's title.
    pub text: String,
    /// L2 distance; lower is nearer.
    pub distance: f64,
    /// A point's category; `""` for a block.
    pub category: String,
}

/// Join a run of neighbours to the rows they name, drop the empty blocks, keep k.
///
/// Pure: everything it needs is already loaded. Returns the hits and how many empty blocks were
/// dropped on the way.
pub fn rank_blocks(
    neighbours: &[Neighbour],
    beats: &HashMap<String, BeatRow>,
    tiles: &HashMap<String, TileRow>,
    newest_run: &HashMap<String, String>,
    k: usize,
) -> (Vec<Hit>, usize) {
    let mut hits = Vec::new();
    let mut excluded = 0usize;
    for n in neighbours {
        if hits.len() >= k {
            break;
        }
        if let Some(b) = beats.get(&n.node_id) {
            // A missed block is never a hit: on a table bucket it has no vector, and a migrated store
            // can still hold one; decided by the text's status, as the
            // store decides it, not by one text.
            if store::status_of(&b.text) == store::Status::Missed {
                excluded += 1;
                continue;
            }
            hits.push(Hit {
                id: b.id.clone(),
                kind: "beat".into(),
                run: newest_run.get(&b.session).cloned().unwrap_or_default(),
                session: b.session.clone(),
                rank: 0,
                seq: b.seq,
                lo: b.seq,
                hi: b.seq,
                text: b.text.clone(),
                distance: n.distance,
                category: String::new(),
            });
        } else if let Some(t) = tiles.get(&n.node_id) {
            if store::status_of(&t.text) == store::Status::Missed {
                excluded += 1;
                continue;
            }
            hits.push(Hit {
                id: t.id.clone(),
                kind: "tile".into(),
                run: t.run_id.clone(),
                session: t.session.clone(),
                rank: t.rank,
                seq: t.seq,
                lo: t.lo,
                hi: t.hi,
                text: t.text.clone(),
                distance: n.distance,
                category: String::new(),
            });
        }
    }
    (hits, excluded)
}

/// The same for points: a node's title, or its text when the title is empty.
pub fn rank_points(rows: &[(NodeRow, f64)], k: usize) -> Vec<Hit> {
    rows.iter()
        .take(k)
        .map(|(n, d)| Hit {
            id: n.id.clone(),
            kind: "point".into(),
            run: String::new(),
            session: String::new(),
            rank: 0,
            seq: 0,
            lo: 0,
            hi: 0,
            text: if n.title.is_empty() { n.text.clone() } else { n.title.clone() },
            distance: *d,
            category: n.category.clone(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn beat(id: &str, text: &str) -> BeatRow {
        BeatRow { id: id.into(), session: "s".into(), seq: 7, text: text.into(), ..Default::default() }
    }

    #[test]
    fn empty_blocks_are_dropped_before_k_is_taken() {
        let mut beats = HashMap::new();
        beats.insert("a".to_string(), beat("a", EMPTY_TEXT));
        beats.insert("b".to_string(), beat("b", "something"));
        beats.insert("c".to_string(), beat("c", "more"));
        let ns = vec![
            Neighbour { node_id: "a".into(), distance: 0.1 },
            Neighbour { node_id: "b".into(), distance: 0.2 },
            Neighbour { node_id: "c".into(), distance: 0.3 },
        ];
        let mut runs = HashMap::new();
        runs.insert("s".to_string(), "run_x".to_string());
        let (hits, excluded) = rank_blocks(&ns, &beats, &HashMap::new(), &runs, 2);
        assert_eq!(excluded, 1);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "b");
        assert_eq!(hits[0].run, "run_x");
        assert_eq!(hits[0].rank, 0);
        assert_eq!(hits[0].lo, 7);
        assert!(hits[0].distance < hits[1].distance);
    }

    #[test]
    fn the_question_embedder_is_the_task_type_files_section_and_refuses_what_the_tools_refuse() {
        let dir = std::env::temp_dir().join(format!("tte-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("roles.toml");
        std::fs::write(&f, "[embedder]\nkind = \"embedding\"\nmodel = \"m\"\nendpoint = \"http://127.0.0.1:9/v1/embeddings\"\nwidth = 3\n").unwrap();
        let e = TaskTypeEmbedder::from_file(&f, "embedder").unwrap();
        assert_eq!(
            (e.label.as_str(), e.current_width(), e.url().as_str()),
            ("embedder", Some(3), "http://127.0.0.1:9/v1/embeddings")
        );
        assert_eq!(Embedder::width(&e), Some(3));
        assert!(TaskTypeEmbedder::from_file(&f, "narrator").err().unwrap().contains("not defined"));
        std::fs::write(&f, "[embedder]\nmodel = \"m\"\nendpoint = \"e\"\nwidth = 3\n").unwrap();
        assert!(TaskTypeEmbedder::from_file(&f, "embedder").err().unwrap().contains("not an embedding"));
        std::fs::write(&f, "[embedder]\nkind = \"embedding\"\nmodel = \"m\"\nendpoint = \"e\"\n").unwrap();
        assert!(TaskTypeEmbedder::from_file(&f, "embedder").err().unwrap().contains("width"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn a_question_past_the_call_cap_is_not_sent() {
        let dir = std::env::temp_dir().join(format!("tte-cap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("roles.toml");
        // a closed port: the one call under the cap fails to connect; the one past it is never sent
        std::fs::write(&f, "[embedder]\nkind = \"embedding\"\nmodel = \"m\"\nendpoint = \"http://127.0.0.1:9/v1/embeddings\"\nwidth = 3\n").unwrap();
        let mut e = TaskTypeEmbedder::from_file(&f, "embedder").unwrap();
        e.env_cap = Some(1);
        let first = e.embed(vec!["a".into()]).await.unwrap_err();
        assert!(!first.contains("DT_SERVICE_CALL_CAP"), "{first}");
        let second = e.embed(vec!["b".into()]).await.unwrap_err();
        assert!(second.contains("DT_SERVICE_CALL_CAP=1 reached"), "{second}");
        assert_eq!(e.calls(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    fn roles(dir: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("{dir}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("roles.toml");
        std::fs::write(&f, "[embedder]\nkind = \"embedding\"\nmodel = \"Qwen/Qwen3-VL-Embedding-2B\"\nendpoint = \"http://127.0.0.1:9/v1/embeddings\"\nwidth = 2048\n").unwrap();
        f
    }

    #[test]
    fn the_search_cap_comes_from_the_setting_and_starts_again_every_hour() {
        let f = roles("tte-hour");
        let mut e = TaskTypeEmbedder::from_file(&f, "embedder").unwrap();
        e.env_cap = None;
        let cap = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(2));
        let c = cap.clone();
        e.set_cap_rule(std::sync::Arc::new(move || (Some(c.load(std::sync::atomic::Ordering::SeqCst)), "store.search_call_cap".into())));
        assert!(e.take_slot("2026-11-07 10").is_ok());
        assert!(e.take_slot("2026-11-07 10").is_ok());
        let refused = e.take_slot("2026-11-07 10").unwrap_err();
        assert!(refused.contains("store.search_call_cap=2 reached"), "{refused}");
        // the next clock hour starts again
        assert!(e.take_slot("2026-11-07 11").is_ok());
        // a changed setting applies from the next question
        cap.store(1, std::sync::atomic::Ordering::SeqCst);
        assert!(e.take_slot("2026-11-07 11").is_err());
        // the environment's cap wins over the setting
        e.env_cap = Some(5);
        assert!(e.take_slot("2026-11-07 11").is_ok());
    }

    #[tokio::test]
    async fn an_unset_binding_is_not_connected_and_a_set_one_swaps_in() {
        let f = roles("tte-bind");
        let e = TaskTypeEmbedder::from_setting(&f, "embedder", &serde_json::Value::Null).unwrap();
        assert!(e.binding().is_none());
        let err = e.embed(vec!["q".into()]).await.unwrap_err();
        assert!(err.contains("not connected"), "{err}");
        assert!(e.url().contains("not connected"));
        let (before, after) = e.set_binding(&serde_json::json!({"protocol": "embeddings", "url": "http://127.0.0.1:9/v1/embeddings", "model": "x", "key_env": ""}));
        assert!(before.is_none());
        assert_eq!(after.unwrap().model, "x");
        assert_eq!(e.url(), "http://127.0.0.1:9/v1/embeddings");
        // a chat model service is not an embedder: not connected
        e.set_binding(&serde_json::json!({"protocol": "chat", "url": "http://127.0.0.1:9/", "model": "x", "key_env": ""}));
        assert!(e.binding().is_none());
    }

    #[tokio::test]
    async fn a_key_name_outside_model_key_or_a_metadata_address_is_never_used() {
        let f = roles("tte-guard");
        std::env::set_var("HF_TOKEN_TTE_GUARD", "must-never-leave");
        let e = TaskTypeEmbedder::from_file(&f, "embedder").unwrap();
        for (key_env, url) in [
            ("HF_TOKEN_TTE_GUARD", "http://127.0.0.1:9/v1/embeddings"),
            ("", "http://169.254.169.254/latest"),
            ("", "http://metadata.google.internal/v1"),
            ("", "http://[fe80::1]:80/v1"),
        ] {
            let v = serde_json::json!({"protocol": "embeddings", "url": url, "model": "x", "key_env": key_env});
            assert!(Binding::checked(&v, false).unwrap_err().starts_with("not connected"), "{key_env} {url}");
            e.set_binding(&v);
            assert!(e.binding().is_none(), "{key_env} {url}");
        }
        // a binding put in place another way is checked again at use: the variable is never read
        *e.binding.write().unwrap() = Some(Binding { model: "x".into(), url: "http://127.0.0.1:9/v1".into(),
                                                    key_env: "HF_TOKEN_TTE_GUARD".into(), normalize: false });
        let err = e.embed_job(vec!["q".into()]).await.unwrap_err();
        assert!(err.contains("a key name must start with MODEL_KEY_") && !err.contains("must-never-leave"), "{err}");
        // local host, private and Tailscale addresses stay allowed
        for url in ["http://127.0.0.1:8706/v1", "http://localhost:1/v1", "http://10.0.0.1:1/v1", "http://100.64.0.1:1/v1", "http://embeddings:8706/v1"] {
            let v = serde_json::json!({"protocol": "embeddings", "url": url, "model": "x", "key_env": "MODEL_KEY_E"});
            assert!(Binding::checked(&v, false).unwrap().is_some(), "{url}");
        }
    }

    fn fake_dns(table: Vec<(&'static str, Vec<&'static str>)>) -> Resolver {
        let table: std::collections::HashMap<String, Vec<std::net::IpAddr>> =
            table.into_iter().map(|(h, ips)| (h.to_string(), ips.iter().map(|i| i.parse().unwrap()).collect())).collect();
        std::sync::Arc::new(move |host: String, port: u16| {
            let got = table.get(&host).cloned();
            Box::pin(async move {
                got.map(|ips| ips.into_iter().map(|ip| std::net::SocketAddr::new(ip, port)).collect())
                    .ok_or_else(|| format!("{host}: no such name"))
            })
        })
    }

    #[tokio::test]
    async fn a_name_resolving_to_a_link_local_address_is_refused_and_numeric_forms_are_normalised() {
        let dns = fake_dns(vec![
            ("sneaky.test", vec!["127.0.0.1", "169.254.169.254"]),
            ("mapped.test", vec!["::ffff:169.254.1.1"]),
            ("fine.test", vec!["10.0.0.2"]),
        ]);
        for url in ["http://sneaky.test:9/v1", "http://mapped.test/v1", "http://2852039166/v1", "http://0xa9fea9fe/v1",
                    "http://169.254.169.254/v1", "http://[::ffff:a9fe:a9fe]/v1", "http://METADATA.google.internal./x"] {
            let e = vet(url, &dns).await.unwrap_err();
            assert!(e.starts_with("not connected"), "{url}: {e}");
        }
        let pin = vet("http://fine.test:8000/v1", &dns).await.unwrap().unwrap();
        assert_eq!(pin, ("fine.test".to_string(), "10.0.0.2:8000".parse().unwrap()));
        assert_eq!(vet("http://127.0.0.1:9/v1", &dns).await.unwrap(), None, "an IP is checked as written, nothing to resolve");
        // the write-time check normalises numeric forms too
        assert!(crate::settings::url_allowed("http://2852039166/latest").is_err());
        assert!(crate::settings::url_allowed("http://100.64.0.1:1/v1").is_ok(), "Tailscale stays allowed");
    }

    /// A stand-in server on the first free port in 8130-8139 answering every POST with `answer`.
    async fn stand_in(answer: axum::response::Response<axum::body::Body>) -> (u16, std::sync::Arc<std::sync::Mutex<Vec<Option<String>>>>) {
        let seen: std::sync::Arc<std::sync::Mutex<Vec<Option<String>>>> = Default::default();
        let s = seen.clone();
        let status = answer.status();
        let location = answer.headers().get("location").cloned();
        let router = axum::Router::new().fallback(move |headers: axum::http::HeaderMap| {
            let s = s.clone();
            let location = location.clone();
            async move {
                s.lock().unwrap().push(headers.get("host").and_then(|h| h.to_str().ok()).map(String::from));
                let mut r = axum::response::Response::builder().status(status);
                if let Some(l) = location {
                    r = r.header("location", l);
                }
                if status.is_success() {
                    r.header("content-type", "application/json")
                        .body(axum::body::Body::from(r#"{"data":[{"index":0,"embedding":[0.0,0.0,0.0]}]}"#))
                        .unwrap()
                } else {
                    r.body(axum::body::Body::empty()).unwrap()
                }
            }
        });
        for port in 8130..=8139u16 {
            if let Ok(l) = tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
                tokio::spawn(async move {
                    let _ = axum::serve(l, router).await;
                });
                return (port, seen);
            }
        }
        panic!("no free port in 8130-8139");
    }

    fn three_wide(url: &str) -> (TaskTypeEmbedder, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("tte-pin-{}-{}", std::process::id(), url.len()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("roles.toml");
        std::fs::write(&f, format!("[embedder]\nkind = \"embedding\"\nmodel = \"m\"\nendpoint = \"{url}\"\nwidth = 3\n")).unwrap();
        (TaskTypeEmbedder::from_file(&f, "embedder").unwrap(), dir)
    }

    #[tokio::test]
    async fn the_call_goes_to_the_vetted_address_and_never_follows_a_redirect() {
        // a name pinned to the stand-in: the call arrives there with the name as its Host
        let (port, seen) = stand_in(axum::response::Response::builder().status(200).body(axum::body::Body::empty()).unwrap()).await;
        let (e, dir) = three_wide(&format!("http://model-host.test:{port}/v1/embeddings"));
        e.set_resolver(fake_dns(vec![("model-host.test", vec!["127.0.0.1"])]));
        assert_eq!(e.embed_job(vec!["q".into()]).await.unwrap().len(), 1);
        assert_eq!(seen.lock().unwrap().as_slice(), &[Some(format!("model-host.test:{port}"))]);
        std::fs::remove_dir_all(&dir).ok();

        // a 302 is refused; its target is never called
        let (target, target_seen) = stand_in(axum::response::Response::builder().status(200).body(axum::body::Body::empty()).unwrap()).await;
        let (rport, _) = stand_in(
            axum::response::Response::builder()
                .status(302)
                .header("location", format!("http://127.0.0.1:{target}/v1/embeddings"))
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await;
        let (e, dir) = three_wide(&format!("http://127.0.0.1:{rport}/v1/embeddings"));
        let err = e.embed_job(vec!["q".into()]).await.unwrap_err();
        assert!(err.contains("a redirect is refused"), "{err}");
        assert!(target_seen.lock().unwrap().is_empty());
        std::fs::remove_dir_all(&dir).ok();

        // a name resolving link-local: nothing sent
        let (e, dir) = three_wide(&format!("http://sneaky.test:{port}/v1/embeddings"));
        e.set_resolver(fake_dns(vec![("sneaky.test", vec!["169.254.169.254"])]));
        let before = seen.lock().unwrap().len();
        assert!(e.embed_job(vec!["q".into()]).await.unwrap_err().contains("link-local"));
        assert_eq!(seen.lock().unwrap().len(), before);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_setup_key_is_the_tools_own() {
        // narrate._fingerprint("", model, "", 0.0, "", '{"normalize":false,"width":2048}'), computed by the tools
        let f = roles("tte-fp");
        let e = TaskTypeEmbedder::from_file(&f, "embedder").unwrap();
        assert_eq!(e.setup_of(&e.binding().unwrap()), "f7b8af978cb58754");
        let mut other = e.binding().unwrap();
        other.model = "other-model".into();
        assert_eq!(e.setup_of(&other), "a5392cd577a9e271");
        // the address is not in the key
        other.url = "http://elsewhere:1/v1/embeddings".into();
        assert_eq!(e.setup_of(&other), "a5392cd577a9e271");
    }

    #[test]
    fn a_point_shows_its_title_or_its_text() {
        let with = NodeRow { id: "concept:x".into(), category: "concept".into(), title: "x".into(), text: "long".into(), ..Default::default() };
        let without = NodeRow { id: "rule:y".into(), category: "rule".into(), title: String::new(), text: "the rule".into(), ..Default::default() };
        let hits = rank_points(&[(with, 0.5), (without, 0.6)], 5);
        assert_eq!(hits[0].text, "x");
        assert_eq!(hits[1].text, "the rule");
        assert_eq!(hits[0].kind, "point");
        assert_eq!(hits[1].category, "rule");
    }
}
