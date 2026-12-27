//! The store's settings.
//!
//! The list is the release's `service/settings-list.toml` plus one `models.<task_type>` key for every task
//! type the release's roles file defines (an open list: a new task type there adds its key). What a person
//! set is kept in the state folder, `settings.json`, written whole and atomically, with the revision counter
//! and, per key, the revision of its last change — the base-revision rule's memory — so all of it survives a
//! restart.
//!
//! This module keeps and checks settings; the service reads them through [`Settings::value`] and
//! [`Settings::watch`]: the caps, the pass, the search embedder. The Memory Builder Service reads
//! them through `GET /settings` and `GET /settings/events`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::sync::broadcast;

/// Who may write a setting.
pub const WRITERS: [&str; 3] = ["menu", "editor", "gateway"];

/// Who wrote the one-time carry-over ([`Settings::carry_over`]); never accepted from a call.
pub const CARRY_OVER: &str = "carry-over";

/// The names a person never chooses for a key: the install's own.
const RESERVED_KEY_PREFIXES: [&str; 2] = ["PIONEER_", "S3_"];

#[derive(Clone, Debug)]
enum Kind {
    /// A whole number within `min`/`max`; `also` lists words accepted beside a number; `nullable` takes null.
    Integer { min: Option<i64>, max: Option<i64>, also: Vec<String>, nullable: bool },
    /// One of a fixed set of string choices.
    Choice { choices: Vec<String> },
    /// A validated backup destination folder path (or `null` when unset).
    Path { nullable: bool },
    /// `{ protocol, url, model, key_env }`; for an embedding task type (`is_embedding = true`),
    /// `width` (`1..=65536`, optional default from the roles file) and `normalize` may be given.
    ModelService { is_embedding: bool, default_width: Option<i64> },
}

#[derive(Clone, Debug)]
struct Entry {
    kind: Kind,
    default: Value,
    /// The release's suggested model service, with `billed`, when one is defined.
    suggestion: Option<Value>,
}

/// One key's last change.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Change {
    rev: u64,
    by: String,
    at: String,
}

/// What `settings.json` holds.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Stored {
    /// Counts every change.
    rev: u64,
    /// The keys a person set. A key not here holds its default.
    #[serde(default)]
    values: BTreeMap<String, Value>,
    /// Every key ever changed (set or put back), with the revision of that change.
    #[serde(default)]
    changed: BTreeMap<String, Change>,
    /// When the one-time carry-over of the roles file's models was decided (done, or not needed): it is
    /// never decided again (see [`Settings::carry_over`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    carried_over: Option<String>,
}

/// A refused write.
#[derive(Debug)]
pub enum Refused {
    /// The key is not in the list.
    NoSetting,
    /// The value, the writer or the base revision is wrong; the reason in plain words.
    BadValue(String),
    /// The key changed after the writer's base revision. Carries the key as it is now.
    Stale(Value),
    /// The settings file could not be written; nothing changed.
    NotSaved(String),
}

/// The store's settings list and the values set in it.
pub struct Settings {
    list: u64,
    entries: BTreeMap<String, Entry>,
    file: PathBuf,
    path_ctx: crate::backup::PathContext,
    stored: Mutex<Stored>,
    tx: broadcast::Sender<String>,
}

impl Settings {
    /// Read the list (`list_file` and the roles file) and the values kept in `file`. A list that does
    /// not read, or a default or suggestion that its own key would refuse, stops the open, naming why.
    pub fn open(list_file: &Path, roles_file: &Path, file: &Path) -> Result<Settings, String> {
        let state_dir = file.parent().map(Path::to_path_buf);
        let spike_dir = list_file.parent().and_then(Path::parent).map(Path::to_path_buf);
        let ctx = crate::backup::PathContext::from_env(state_dir, spike_dir, None);
        Self::open_with_path_context(list_file, roles_file, file, ctx)
    }

    /// Like [`Settings::open`], with an explicit [`crate::backup::PathContext`] for `backup.destination` validation.
    pub fn open_with_path_context(
        list_file: &Path,
        roles_file: &Path,
        file: &Path,
        path_ctx: crate::backup::PathContext,
    ) -> Result<Settings, String> {
        let at = |e: &dyn std::fmt::Display| format!("the settings list {}: {e}", list_file.display());
        let text = std::fs::read_to_string(list_file).map_err(|e| at(&e))?;
        let doc: toml::Table = text.parse().map_err(|e| at(&e))?;
        let list = match doc.get("list") {
            Some(toml::Value::Integer(n)) if *n >= 1 => *n as u64,
            _ => return Err(at(&"`list` must be the list's version, a whole number of at least 1")),
        };

        let mut entries = BTreeMap::new();

        // models.<task_type>: one per top-level section of the roles file.
        let rtext = std::fs::read_to_string(roles_file)
            .map_err(|e| format!("the task-type file {}: {e}", roles_file.display()))?;
        let roles: toml::Table =
            rtext.parse().map_err(|e| format!("the task-type file {}: {e}", roles_file.display()))?;
        let models = doc.get("models").and_then(|v| v.as_table()).cloned().unwrap_or_default();
        let suggestions = models.get("suggestions").and_then(|v| v.as_table()).cloned().unwrap_or_default();
        for (task, sec) in &roles {
            let Some(sec) = sec.as_table() else { continue };
            let is_embedding = sec.get("kind").and_then(|v| v.as_str()) == Some("embedding");
            let default_width = if is_embedding {
                match sec.get("width") {
                    None => None,
                    Some(toml::Value::Integer(w)) if (1..=65536).contains(w) => Some(*w),
                    other => {
                        return Err(format!(
                            "the task-type file {}: [{task}] is an embedding with invalid width {other:?}",
                            roles_file.display()
                        ))
                    }
                }
            } else {
                None
            };
            let key = format!("models.{task}");
            let kind = Kind::ModelService { is_embedding, default_width };
            let (default, suggestion) = match suggestions.get(task) {
                None => (Value::Null, None),
                Some(s) => {
                    let mut s = toml_to_json(s);
                    let billed = match s.as_object_mut().and_then(|m| m.remove("billed")) {
                        Some(Value::Bool(b)) => b,
                        _ => return Err(at(&format!("the suggestion for {key} needs `billed = true` or `false`"))),
                    };
                    let checked = check(&key, &kind, &s, &path_ctx).map_err(|e| at(&format!("the suggestion for {e}")))?;
                    let mut offered = checked.clone();
                    offered["billed"] = Value::Bool(billed);
                    // An unbilled suggestion connects at once; a billed one waits to be turned on.
                    (if billed { Value::Null } else { checked }, Some(offered))
                }
            };
            entries.insert(key, Entry { kind, default, suggestion });
        }

        // store.* and backup.*: as the list file gives them.
        for (section, prefix) in [("store", "store."), ("backup", "backup.")] {
            let tbl = doc.get(section).and_then(|v| v.as_table()).cloned().unwrap_or_default();
            for (key, spec) in &tbl {
                if !key.starts_with(prefix) {
                    return Err(at(&format!("[{section}.\"{key}\"]: key must start `{prefix}`")));
                }
                let spec = spec.as_table().ok_or_else(|| at(&format!("{key} must be a table")))?;
                let kind = match spec.get("type").and_then(|v| v.as_str()) {
                    Some("integer") => Kind::Integer {
                        min: spec.get("min").and_then(|v| v.as_integer()),
                        max: spec.get("max").and_then(|v| v.as_integer()),
                        also: spec
                            .get("also")
                            .and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(|w| w.as_str().map(String::from)).collect())
                            .unwrap_or_default(),
                        nullable: spec.get("nullable").and_then(|v| v.as_bool()).unwrap_or(false),
                    },
                    Some("choice") => {
                        let choices: Vec<String> = spec
                            .get("choices")
                            .and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(|w| w.as_str().map(String::from)).collect())
                            .unwrap_or_default();
                        if choices.is_empty() {
                            return Err(at(&format!("{key} has type `choice` with no `choices`")));
                        }
                        Kind::Choice { choices }
                    }
                    Some("path") => Kind::Path {
                        nullable: spec.get("nullable").and_then(|v| v.as_bool()).unwrap_or(false),
                    },
                    other => {
                        return Err(at(&format!(
                            "{key} has type {other:?}; the store's list knows `integer`, `choice`, and `path`"
                        )))
                    }
                };
                let default = spec.get("default").map(toml_to_json).unwrap_or(Value::Null);
                let default = check(key, &kind, &default, &path_ctx)
                    .map_err(|e| at(&format!("the default of {e}")))?;
                entries.insert(key.clone(), Entry { kind, default, suggestion: None });
            }
        }

        let stored = match std::fs::read_to_string(file) {
            Ok(t) => serde_json::from_str::<Stored>(&t)
                .map_err(|e| format!("the settings file {}: {e}", file.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Stored::default(),
            Err(e) => return Err(format!("the settings file {}: {e}", file.display())),
        };
        let (tx, _) = broadcast::channel(256);
        Ok(Settings { list, entries, file: file.to_path_buf(), path_ctx, stored: Mutex::new(stored), tx })
    }

    /// The list's version.
    pub fn list_version(&self) -> u64 {
        self.list
    }

    /// The change stream: one JSON `setting` event per change.
    pub fn watch(&self) -> broadcast::Receiver<String> {
        self.tx.subscribe()
    }

    /// `GET /settings`.
    pub fn all(&self) -> Value {
        let stored = self.stored.lock().unwrap();
        let mut settings = Map::new();
        for (key, entry) in &self.entries {
            settings.insert(key.clone(), self.shape(key, entry, &stored, false));
        }
        json!({ "list": self.list, "rev": stored.rev, "settings": settings })
    }

    /// `GET /settings/<key>`.
    pub fn one(&self, key: &str) -> Option<Value> {
        let entry = self.entries.get(key)?;
        let stored = self.stored.lock().unwrap();
        Some(self.shape(key, entry, &stored, true))
    }

    /// The value a task should use now: the set value, else the default. None: not in the list.
    pub fn value(&self, key: &str) -> Option<Value> {
        let entry = self.entries.get(key)?;
        let stored = self.stored.lock().unwrap();
        Some(stored.values.get(key).cloned().unwrap_or_else(|| entry.default.clone()))
    }

    /// Whether `key` is an embedding model setting (`kind = "embedding"` in the roles file).
    pub fn is_embedding_key(&self, key: &str) -> bool {
        matches!(self.entries.get(key).map(|e| &e.kind), Some(Kind::ModelService { is_embedding: true, .. }))
    }

    /// Optional default width from the roles file for an embedding setting.
    pub fn default_width(&self, key: &str) -> Option<i64> {
        match self.entries.get(key).map(|e| &e.kind) {
            Some(Kind::ModelService { default_width, .. }) => *default_width,
            _ => None,
        }
    }

    /// Validate a settings write (`key`, `value`, `by`, and `base_rev` CAS) without writing `settings.json`
    /// or broadcasting an event. Used before network probes or storage mutations so invalid or stale
    /// writes are rejected with zero side effects.
    pub fn preflight_write(
        &self,
        key: &str,
        value: Option<&Value>,
        by: Option<&Value>,
        base_rev: Option<&Value>,
    ) -> Result<Option<Value>, Refused> {
        let entry = self.entries.get(key).ok_or(Refused::NoSetting)?;
        let _by = match by.and_then(|v| v.as_str()) {
            Some(b) if WRITERS.contains(&b) => b.to_string(),
            Some(b) => {
                return Err(Refused::BadValue(format!("by is {b}; it must be one of {}", WRITERS.join(", "))))
            }
            None => return Err(Refused::BadValue(format!("a write names its writer: by, one of {}", WRITERS.join(", ")))),
        };
        let base = base_rev.and_then(|v| v.as_u64()).ok_or_else(|| {
            Refused::BadValue("a write carries base_rev, the rev the writer last read".to_string())
        })?;
        let checked = match value {
            Some(v) => Some(check(key, &entry.kind, v, &self.path_ctx).map_err(Refused::BadValue)?),
            None => None,
        };
        let stored = self.stored.lock().unwrap();
        if base > stored.rev {
            return Err(Refused::BadValue(format!(
                "base_rev {base} is ahead of the store's settings, which are at rev {}",
                stored.rev
            )));
        }
        if let Some(last) = stored.changed.get(key) {
            if base < last.rev {
                let mut now = self.shape(key, entry, &stored, true);
                now["changed_rev"] = json!(last.rev);
                now["changed_by"] = json!(last.by);
                return Err(Refused::Stale(now));
            }
        }
        Ok(checked)
    }

    fn shape(&self, key: &str, entry: &Entry, stored: &Stored, one: bool) -> Value {
        let set = stored.values.get(key);
        let mut v = json!({
            "value": set.cloned().unwrap_or_else(|| entry.default.clone()),
            "default": entry.default,
            "set": set.is_some(),
        });
        if one {
            v["key"] = json!(key);
            v["rev"] = json!(stored.rev);
        }
        if let Some(s) = &entry.suggestion {
            v["suggestion"] = s.clone();
        }
        v
    }

    /// `PUT /settings/<key>` (`value` Some) and `DELETE /settings/<key>` (`value` None, back to the
    /// default). Answers `{ key, value, rev }`.
    pub fn write(&self, key: &str, value: Option<&Value>, by: Option<&Value>, base_rev: Option<&Value>) -> Result<Value, Refused> {
        let entry = self.entries.get(key).ok_or(Refused::NoSetting)?;
        let by = match by.and_then(|v| v.as_str()) {
            Some(b) if WRITERS.contains(&b) => b.to_string(),
            Some(b) => {
                return Err(Refused::BadValue(format!("by is {b}; it must be one of {}", WRITERS.join(", "))))
            }
            None => return Err(Refused::BadValue(format!("a write names its writer: by, one of {}", WRITERS.join(", ")))),
        };
        let base = base_rev.and_then(|v| v.as_u64()).ok_or_else(|| {
            Refused::BadValue("a write carries base_rev, the rev the writer last read".to_string())
        })?;
        let checked = match value {
            Some(v) => Some(check(key, &entry.kind, v, &self.path_ctx).map_err(Refused::BadValue)?),
            None => None,
        };

        let mut stored = self.stored.lock().unwrap();
        if base > stored.rev {
            return Err(Refused::BadValue(format!(
                "base_rev {base} is ahead of the store's settings, which are at rev {}",
                stored.rev
            )));
        }
        if let Some(last) = stored.changed.get(key) {
            if base < last.rev {
                let mut now = self.shape(key, entry, &stored, true);
                now["changed_rev"] = json!(last.rev);
                now["changed_by"] = json!(last.by);
                return Err(Refused::Stale(now));
            }
        }
        let mut next = stored.clone();
        next.rev += 1;
        let set = match &checked {
            Some(v) => {
                next.values.insert(key.to_string(), v.clone());
                true
            }
            None => {
                next.values.remove(key);
                false
            }
        };
        next.changed.insert(
            key.to_string(),
            Change { rev: next.rev, by: by.clone(), at: chrono::Utc::now().to_rfc3339() },
        );
        save(&self.file, &next).map_err(|e| Refused::NotSaved(format!("{}: {e}", self.file.display())))?;
        *stored = next;
        let rev = stored.rev;
        let now = checked.unwrap_or_else(|| entry.default.clone());
        drop(stored);
        let _ = self
            .tx
            .send(json!({ "key": key, "value": now, "set": set, "rev": rev, "by": by }).to_string());
        Ok(json!({ "key": key, "value": now, "rev": rev }))
    }

    /// The carry-over for a store that ran before its settings existed (like the Editor's dictation
    /// carry-over): when no value is set and it was never decided, each `models.<task_type>` whose section in
    /// `roles_file` names a `model` and an `endpoint` is written once as a set value — that model at that
    /// address, no key, `embeddings` for an embedding and `chat` otherwise — so the store narrates exactly as
    /// it did. `ran_before` false (a fresh install) carries nothing: a release's models are suggestions, and a
    /// billed one runs only once the person turns it on. Decided once either way; answers the keys written.
    pub fn carry_over(&self, roles_file: &Path, ran_before: bool) -> Result<Vec<String>, String> {
        let mut stored = self.stored.lock().unwrap();
        if stored.carried_over.is_some() {
            return Ok(Vec::new());
        }
        let mut next = stored.clone();
        let now = chrono::Utc::now().to_rfc3339();
        let mut written = Vec::new();
        let mut events = Vec::new();
        if ran_before && next.values.is_empty() {
            let text = std::fs::read_to_string(roles_file)
                .map_err(|e| format!("the task-type file {}: {e}", roles_file.display()))?;
            let roles: toml::Table =
                text.parse().map_err(|e| format!("the task-type file {}: {e}", roles_file.display()))?;
            for (task, sec) in &roles {
                let Some(sec) = sec.as_table() else { continue };
                let (Some(model), Some(url)) =
                    (sec.get("model").and_then(|v| v.as_str()), sec.get("endpoint").and_then(|v| v.as_str()))
                else {
                    continue;
                };
                let key = format!("models.{task}");
                let Some(entry) = self.entries.get(&key) else { continue };
                let embedding = sec.get("kind").and_then(|v| v.as_str()) == Some("embedding");
                let mut value = json!({
                    "protocol": if embedding { "embeddings" } else { "chat" },
                    "url": url, "model": model, "key_env": "",
                });
                if embedding {
                    if let Some(n) = sec.get("normalize").and_then(|v| v.as_bool()) {
                        value["normalize"] = json!(n);
                    }
                }
                let value = check(&key, &entry.kind, &value, &self.path_ctx)
                    .map_err(|e| format!("the carry-over of {e}"))?;
                next.rev += 1;
                next.values.insert(key.clone(), value.clone());
                next.changed.insert(key.clone(), Change { rev: next.rev, by: CARRY_OVER.into(), at: now.clone() });
                events.push(json!({ "key": key, "value": value, "set": true, "rev": next.rev, "by": CARRY_OVER }).to_string());
                written.push(key);
            }
        }
        next.carried_over = Some(now);
        save(&self.file, &next).map_err(|e| format!("{}: {e}", self.file.display()))?;
        *stored = next;
        drop(stored);
        for e in events {
            let _ = self.tx.send(e);
        }
        Ok(written)
    }
}

/// Write the whole file beside itself with mode 0600, then move it into place.
fn save(file: &Path, stored: &Stored) -> std::io::Result<()> {
    let body = serde_json::to_string_pretty(stored).unwrap_or_default();
    crate::config::write_private_file(file, body.as_bytes())
}

/// Check `value` against `key`'s kind; the value to keep, or the reason in plain words. A reason never
/// repeats a url or key_env the writer sent: either may be a key pasted in the wrong place.
fn check(key: &str, kind: &Kind, value: &Value, path_ctx: &crate::backup::PathContext) -> Result<Value, String> {
    match kind {
        Kind::Choice { choices } => {
            let Some(s) = value.as_str() else {
                return Err(format!("{key} must be one of {}", choices.join(", ")));
            };
            if choices.iter().any(|c| c == s) {
                Ok(json!(s))
            } else {
                Err(format!("{key} is {s}; it must be one of {}", choices.join(", ")))
            }
        }
        Kind::Path { nullable } => {
            if value.is_null() && *nullable {
                return Ok(Value::Null);
            }
            let Some(raw) = value.as_str() else {
                return Err(if *nullable {
                    format!("{key} must be an absolute folder path or null")
                } else {
                    format!("{key} must be an absolute folder path")
                });
            };
            let validated = crate::backup::validate_destination(raw, path_ctx)
                .map_err(|e| format!("{key}: {}", e.message))?;
            Ok(json!(validated.to_string_lossy()))
        }
        Kind::Integer { min, max, also, nullable } => {
            if value.is_null() && *nullable {
                return Ok(Value::Null);
            }
            if let Some(w) = value.as_str() {
                if also.iter().any(|a| a == w) {
                    return Ok(value.clone());
                }
            }
            let Some(n) = value.as_i64() else {
                let mut words: Vec<String> = also.clone();
                if *nullable {
                    words.push("null".into());
                }
                return Err(if words.is_empty() {
                    format!("{key} must be a whole number")
                } else {
                    format!("{key} must be a whole number or {}", words.join(" or "))
                });
            };
            let out = match (min, max) {
                (Some(lo), Some(hi)) if n < *lo || n > *hi => Some(format!("it must be between {lo} and {hi}")),
                (Some(lo), None) if n < *lo => Some(format!("it must be at least {lo}")),
                (None, Some(hi)) if n > *hi => Some(format!("it must be at most {hi}")),
                _ => None,
            };
            match out {
                Some(why) => Err(format!("{key} is {n}; {why}")),
                None => Ok(json!(n)),
            }
        }
        Kind::ModelService { is_embedding, default_width } => {
            let shape = "{ protocol, url, model, key_env }";
            if value.is_null() {
                // unset: the task reports "not connected" (only a default may be null; a write puts one back with DELETE)
                return Err(format!("{key} must be a model service, {shape}; DELETE puts back the default"));
            }
            let Some(m) = value.as_object() else {
                return Err(format!("{key} must be a model service, {shape}"));
            };
            let mut allowed = vec!["protocol", "url", "model", "key_env"];
            if *is_embedding {
                allowed.extend(["width", "normalize"]);
            }
            for f in m.keys() {
                if !allowed.contains(&f.as_str()) {
                    return Err(format!("{key} has no field {f}; a model service is {shape}"));
                }
            }
            let s = |f: &str| -> Result<String, String> {
                m.get(f)
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .ok_or_else(|| format!("{key} needs {f}, a string"))
            };
            let protocol = s("protocol")?;
            let url = s("url")?;
            let model = s("model")?;
            let key_env = s("key_env")?;
            let protocols = ["chat", "embeddings", "gliner2-api"];
            if !protocols.contains(&protocol.as_str()) {
                return Err(format!("{key} protocol is {protocol}; it must be one of {}", protocols.join(", ")));
            }
            check_url(key, &url)?;
            if model.trim().is_empty() {
                return Err(format!("{key} model must not be empty"));
            }
            check_key_env(key, &key_env)?;
            let mut out = json!({ "protocol": protocol, "url": url, "model": model, "key_env": key_env });
            if *is_embedding {
                match m.get("width") {
                    None | Some(Value::Null) => {
                        if let Some(w) = default_width {
                            out["width"] = json!(w);
                        }
                    }
                    Some(v) => match v.as_i64() {
                        Some(w) if (1..=65536).contains(&w) => {
                            out["width"] = json!(w);
                        }
                        _ => {
                            return Err(format!(
                                "{key} width is {v}; it must be a whole number between 1 and 65536"
                            ));
                        }
                    },
                }
                match m.get("normalize") {
                    None => {}
                    Some(Value::Bool(b)) => out["normalize"] = json!(b),
                    Some(_) => return Err(format!("{key} normalize must be true or false")),
                }
            }
            Ok(out)
        }
    }
}

fn check_url(key: &str, url: &str) -> Result<(), String> {
    let lower = url.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
        .ok_or_else(|| format!("{key} url must start with http:// or https://"))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.contains('@') {
        return Err(format!(
            "{key} url carries a password or user name; name the key in key_env and keep it in the secrets file"
        ));
    }
    if authority.is_empty() || url.chars().any(|c| c.is_whitespace()) {
        return Err(format!("{key} url names no host"));
    }
    // parsed as a URL, so every numeric spelling of an address (decimal, hex, short forms) is the address
    let parsed = reqwest::Url::parse(url).map_err(|_| format!("{key} url does not read as a URL"))?;
    if let Some(why) = forbidden_url_host(&parsed) {
        return Err(format!("{key} url {why}"));
    }
    Ok(())
}

/// Whether an address is one a model service is never at: link-local (169.254.0.0/16, fe80::/10), in any
/// IPv4-mapped or IPv4-compatible IPv6 form too.
pub fn ip_forbidden(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_link_local(),
        std::net::IpAddr::V6(v6) => {
            (v6.segments()[0] & 0xffc0) == 0xfe80
                || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_link_local())
                || v6.to_ipv4().is_some_and(|v4| v4.is_link_local())
        }
    }
}

/// The names of cloud metadata services.
pub fn metadata_name(host: &str) -> bool {
    let h = host.trim_end_matches('.').to_ascii_lowercase();
    h == "metadata.google.internal" || h == "metadata" || h.ends_with(".metadata.google.internal")
}

/// Why a parsed URL's host may not be called (a link-local address or a cloud metadata name); `None`: allowed.
/// Local host and private ranges (Tailscale's 100.64.0.0/10 included) stay allowed: our model services live
/// there. A name is checked as a name here; what it resolves to is checked at each use.
pub fn forbidden_url_host(url: &reqwest::Url) -> Option<String> {
    match url.host()? {
        url::Host::Ipv4(v4) if ip_forbidden(v4.into()) => {
            Some("is a link-local address (169.254.0.0/16, where cloud metadata answers); a model service is never there".into())
        }
        url::Host::Ipv6(v6) if ip_forbidden(v6.into()) => {
            Some("is a link-local address (fe80::/10); a model service is never there".into())
        }
        url::Host::Domain(d) if metadata_name(d) => Some("names a cloud metadata host; a model service is never there".into()),
        _ => None,
    }
}

/// Whether a URL may be called as a model service: `http(s)://`, no user or password, not a forbidden host.
/// Checked at each write and again at each use.
pub fn url_allowed(url: &str) -> Result<(), String> {
    check_url("the url", url).map_err(|e| e.trim_start_matches("the url ").to_string())
}

/// The prefix every model service's key name carries: a setting can name only a key the person put in the
/// secrets for a model service, never another service's variable.
pub const MODEL_KEY_PREFIX: &str = "MODEL_KEY_";

/// Whether `name` may be read as a model service's key: empty (no key), or `MODEL_KEY_` then upper case
/// letters, digits and `_`. Checked at each write and again at each use; a refused name is never read.
pub fn key_env_allowed(name: &str) -> bool {
    name.is_empty()
        || name.strip_prefix(MODEL_KEY_PREFIX).is_some_and(|rest| {
            !rest.is_empty() && rest.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        })
}

/// The secrets file's naming rule for a model service's key: `MODEL_KEY_` then upper case letters, digits and `_`;
/// never one of the install's own (`PIONEER_`, `S3_`). Empty: no key.
fn check_key_env(key: &str, name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Ok(());
    }
    let fits = name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && name.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
    if !fits {
        return Err(format!(
            "{key} key_env is not a key name: upper case letters, digits and _, starting with a letter \
             (the name of the key in the secrets file, never the key itself)"
        ));
    }
    if let Some(p) = RESERVED_KEY_PREFIXES.iter().find(|p| name.starts_with(*p)) {
        return Err(format!(
            "{key} key_env starts {p}; names starting {} are the install's own",
            RESERVED_KEY_PREFIXES.join(" or ")
        ));
    }
    if !key_env_allowed(name) {
        return Err(format!(
            "{key} key_env must start with {MODEL_KEY_PREFIX} (e.g. MODEL_KEY_NARRATOR): a model service's key is named \
             MODEL_KEY_ then upper case letters, digits and _"
        ));
    }
    Ok(())
}

fn toml_to_json(v: &toml::Value) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}
