//! The session list the viewer and the Query tab share (section 5.3): searchable, with the title,
//! the source, and the message and beat counts.

use dioxus::prelude::*;
use serde_json::Value;

use crate::api;
use crate::ui::{head, n, s};

/// The list, with the picked session lifted to the caller.
#[component]
pub fn SessionList(picked: Signal<String>) -> Element {
    let mut query = use_signal(String::new);
    let mut rows = use_signal(Vec::<Value>::new);
    let mut total = use_signal(|| 0i64);
    let mut ready = use_signal(|| false);

    use_effect(move || {
        let q = query();
        spawn(async move {
            let url = format!("/sessions?limit=200&q={}", urlencode(&q));
            if let Ok(v) = api::get(&url).await {
                rows.set(v.get("sessions").and_then(|x| x.as_array()).cloned().unwrap_or_default());
                total.set(n(&v, "total"));
                ready.set(v.get("ready").and_then(|x| x.as_bool()).unwrap_or(false));
            }
        });
    });

    rsx! {
        div { class: "sessions",
            input {
                class: "search",
                placeholder: "search sessions by title or id",
                value: "{query()}",
                oninput: move |e| query.set(e.value()),
            }
            p { class: "muted count",
                if ready() { "{rows().len()} of {total()} sessions" } else { "the session scan is still running…" }
            }
            ul { class: "session-list",
                for r in rows().iter() {
                    {
                        let id = s(r, "session");
                        let id_click = id.clone();
                        let active = picked() == id;
                        rsx! {
                            li { key: "{id}",
                                class: if active { "session active" } else { "session" },
                                onclick: move |_| picked.set(id_click.clone()),
                                div { class: "session-title", "{head(&s(r, \"title\"), 64)}" }
                                div { class: "session-meta muted mono",
                                    "{s(r, \"source\")} · {n(r, \"messages\")} msgs · {n(r, \"beats\")} beats"
                                }
                                if !s(r, "origin").is_empty() {
                                    div { class: "session-meta mono",
                                        span { class: "branch-mark", "branch" }
                                        " of …{tail(&s(r, \"origin\"), 22)} at {n(r, \"branch_point\")}"
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The last `max` characters of an id: where two session ids differ.
fn tail(text: &str, max: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    chars[chars.len().saturating_sub(max)..].iter().collect()
}

/// The little of URL encoding a search box needs.
pub fn urlencode(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' | '.' | '~' => c.to_string(),
            ' ' => "+".to_string(),
            other => other
                .to_string()
                .as_bytes()
                .iter()
                .map(|b| format!("%{b:02X}"))
                .collect::<String>(),
        })
        .collect()
}
