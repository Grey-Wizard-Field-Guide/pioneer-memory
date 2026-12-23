//! Reading a `Value` without writing every shape of section 5.1 out twice, and the two small
//! widgets more than one tab needs.

use dioxus::prelude::*;
use serde_json::Value;

/// A string field, or `""`.
pub fn s(v: &Value, key: &str) -> String {
    v.get(key).and_then(|x| x.as_str()).unwrap_or("").to_string()
}

/// An integer field, or 0.
pub fn n(v: &Value, key: &str) -> i64 {
    v.get(key).and_then(|x| x.as_i64()).unwrap_or(0)
}

/// A float field, or 0.
pub fn f(v: &Value, key: &str) -> f64 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or(0.0)
}

/// A boolean field, or false.
pub fn b(v: &Value, key: &str) -> bool {
    v.get(key).and_then(|x| x.as_bool()).unwrap_or(false)
}

/// An array field, or empty.
pub fn arr(v: &Value, key: &str) -> Vec<Value> {
    v.get(key).and_then(|x| x.as_array()).cloned().unwrap_or_default()
}

/// The head of a text, with an ellipsis when it was cut.
pub fn head(text: &str, max: usize) -> String {
    if text.chars().count() > max {
        text.chars().take(max).collect::<String>() + "…"
    } else {
        text.to_string()
    }
}

/// A clock, cut to the minute; the store's ISO strings are long.
pub fn clock(ts: &str) -> String {
    if ts.len() >= 16 {
        ts[..16].replace('T', " ")
    } else {
        ts.to_string()
    }
}

/// Which colour a job state gets. Only a failure is loud.
pub fn status_class(status: &str) -> &'static str {
    match status {
        "failed" => "state state-failed",
        "running" => "state state-running",
        "done" => "state state-done",
        _ => "state",
    }
}

/// One edge value as a bar and a number: valence signed, hot in [0, 1], central or "not computed".
#[component]
pub fn Meter(value: f64, kind: String) -> Element {
    if kind == "central" && value <= -1.5 {
        return rsx! { span { class: "meter-none", "—" } };
    }
    let width = match kind.as_str() {
        "hot" => (value.clamp(0.0, 1.0) * 100.0) as i64,
        _ => (value.abs().clamp(0.0, 1.0) * 100.0) as i64,
    };
    let tone = if kind == "valence" && value < 0.0 { "bar-neg" } else { "bar-pos" };
    rsx! {
        span { class: "meter",
            span { class: "meter-track", span { class: "meter-fill {tone}", style: "width: {width}%" } }
            span { class: "meter-num mono", "{value:.2}" }
        }
    }
}

/// The edge rows both the viewer and the Query tab show: relation, the far end, the three values.
#[component]
pub fn EdgeTable(edges: Vec<Value>) -> Element {
    if edges.is_empty() {
        return rsx! { p { class: "muted", "no edges here" } };
    }
    rsx! {
        table { class: "edges",
            thead {
                tr {
                    th { "relation" } th { "target" } th { "valence" } th { "hot" } th { "central" } th { "when" }
                }
            }
            tbody {
                for (i, e) in edges.iter().enumerate() {
                    {
                        let other = e.get("other").cloned().unwrap_or(Value::Null);
                        let minted = b(&other, "minted");
                        rsx! {
                            tr { key: "{i}",
                                td { class: "rel", "{s(e, \"relation\")}" }
                                td {
                                    span { class: "cat", "{s(&other, \"category\")}" }
                                    span { class: "target", "{head(&s(&other, \"title\"), 60)}" }
                                    span { class: if minted { "chip chip-minted" } else { "chip" },
                                        if minted { "minted" } else { "matched" }
                                    }
                                }
                                td { Meter { value: f(e, "valence"), kind: "valence".to_string() } }
                                td { Meter { value: f(e, "hot"), kind: "hot".to_string() } }
                                td { Meter { value: f(e, "central"), kind: "central".to_string() } }
                                td { class: "mono muted", "{clock(&s(e, \"ts\"))}" }
                            }
                        }
                    }
                }
            }
        }
    }
}
