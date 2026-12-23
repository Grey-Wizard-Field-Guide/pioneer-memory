//! Documents: the sister of the Session viewer for the other kind of source. Read-only.

use dioxus::prelude::*;
use serde_json::Value;

use crate::api;
use crate::sessionlist::urlencode;
use crate::ui::{clock, head, n, s, EdgeTable};

/// The Documents tab.
#[component]
pub fn Documents() -> Element {
    let mut docs = use_signal(Vec::<Value>::new);
    let mut picked = use_signal(String::new);
    let mut doc = use_signal(|| Value::Null);
    let mut error = use_signal(String::new);

    use_effect(move || {
        spawn(async move {
            match api::get("/documents").await {
                Ok(v) => docs.set(v.get("documents").and_then(|x| x.as_array()).cloned().unwrap_or_default()),
                Err(e) => error.set(e),
            }
        });
    });

    use_effect(move || {
        let id = picked();
        if id.is_empty() {
            return;
        }
        spawn(async move {
            match api::get(&format!("/document?id={}", urlencode(&id))).await {
                Ok(v) => doc.set(v),
                Err(e) => error.set(e),
            }
        });
    });

    let open = doc();
    let groups: Vec<(String, Vec<Value>)> = open
        .get("edges_out")
        .and_then(|v| v.as_object())
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_array().cloned().unwrap_or_default())).collect())
        .unwrap_or_default();

    rsx! {
        div { class: "two",
            div { class: "sessions",
                p { class: "muted count", "{docs().len()} documents distilled" }
                if !error().is_empty() { p { class: "muted pad", "{error()}" } }
                ul { class: "session-list",
                    for d in docs().iter() {
                        {
                            let id = s(d, "id");
                            let id_click = id.clone();
                            let active = picked() == id;
                            rsx! {
                                li { key: "{id}",
                                    class: if active { "session active" } else { "session" },
                                    onclick: move |_| picked.set(id_click.clone()),
                                    div { class: "session-title", "{head(&s(d, \"title\"), 60)}" }
                                    div { class: "session-meta muted mono",
                                        "read {clock(&s(d, \"ts_first\"))} · {n(d, \"edges\")} edges"
                                        if !s(d, "read_under").is_empty() { " · {s(d, \"read_under\")}" }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            div { class: "middle",
                if open.is_null() {
                    p { class: "muted pad", "pick a document on the left" }
                } else {
                    div { class: "pad",
                        h2 { "{s(&open, \"title\")}" }
                        p { class: "mono muted", "{s(&open, \"id\")}" }
                        p { class: "muted",
                            "first read {clock(&s(&open, \"ts_first\"))} · last {clock(&s(&open, \"ts_last\"))}"
                            if !s(&open, "read_under").is_empty() { " · under {s(&open, \"read_under\")}" }
                        }
                        if !s(&open, "text").is_empty() {
                            pre { class: "doc-text", "{head(&s(&open, \"text\"), 4000)}" }
                        }
                        for (relation, rows) in groups.iter() {
                            div { key: "{relation}", class: "relation-group",
                                h3 { "{relation} · {rows.len()}" }
                                EdgeTable { edges: rows.clone() }
                            }
                        }
                    }
                }
            }
        }
    }
}
