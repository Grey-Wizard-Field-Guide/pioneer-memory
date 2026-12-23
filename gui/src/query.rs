//! The Query tab: what a client gets back from the service, before any agent is wired to it.
//! Two sub-tabs, because the asks do not share a shape (section 5.3).

use dioxus::prelude::*;
use serde_json::{json, Value};

use crate::api;
use crate::sessionlist::{urlencode, SessionList};
use crate::ui::{arr, f, head, n, s, EdgeTable};
use crate::Nav;

/// The Query tab.
#[component]
pub fn QueryTab() -> Element {
    let nav = use_context::<Nav>();
    let mut sub = nav.query_sub;
    rsx! {
        div { class: "page-full",
            div { class: "subtabs",
                button { class: if sub() == 0 { "pill pill-on" } else { "pill" }, onclick: move |_| sub.set(0), "Express" }
                button { class: if sub() == 1 { "pill pill-on" } else { "pill" }, onclick: move |_| sub.set(1), "Search" }
            }
            if sub() == 0 { Express {} } else { Search {} }
        }
    }
}

/// Express: a session at a budget, a window and a focus, as the client receives it.
#[component]
fn Express() -> Element {
    let nav = use_context::<Nav>();
    let picked = nav.session;
    let mut budget = use_signal(|| "3000".to_string());
    let mut start = use_signal(String::new);
    let mut end = use_signal(String::new);
    let mut mode = use_signal(|| "recent".to_string());
    let mut out = use_signal(|| Value::Null);
    let mut error = use_signal(String::new);
    let mut busy = use_signal(|| false);

    let mut run_express = move || {
        let session = picked();
        if session.is_empty() {
            error.set("pick a session on the left".into());
            return;
        }
        let mut body = json!({
            "session": session,
            "budget": budget().parse::<i64>().unwrap_or(3000),
            "mode": mode(),
        });
        if let Ok(v) = start().parse::<i64>() {
            body["start"] = json!(v);
        }
        if let Ok(v) = end().parse::<i64>() {
            body["end"] = json!(v);
        }
        spawn(async move {
            busy.set(true);
            error.set(String::new());
            match api::post("/express", body).await {
                Ok(v) => out.set(v),
                Err(e) => {
                    out.set(Value::Null);
                    error.set(e);
                }
            }
            busy.set(false);
        });
    };

    let o = out();
    let cover_line = arr(&o, "cover")
        .iter()
        .map(|b| {
            let rank = n(b, "rank");
            if rank == 0 {
                format!("beat {}", n(b, "index"))
            } else {
                format!("R{rank}#{}", n(b, "index"))
            }
        })
        .collect::<Vec<_>>()
        .join(" · ");

    rsx! {
        div { class: "two",
            SessionList { picked }
            div { class: "middle",
                div { class: "controls pad",
                    label { "budget"
                        input { class: "sel num", value: "{budget()}", oninput: move |e| budget.set(e.value()) }
                    }
                    label { "start"
                        input { class: "sel num", placeholder: "0", value: "{start()}", oninput: move |e| start.set(e.value()) }
                    }
                    label { "end"
                        input { class: "sel num", placeholder: "n", value: "{end()}", oninput: move |e| end.set(e.value()) }
                    }
                    label { "focus"
                        select { class: "sel", value: "{mode()}", onchange: move |e| mode.set(e.value()),
                            option { value: "recent", "recent" }
                            option { value: "uniform", "uniform" }
                        }
                    }
                    button { class: "btn btn-go", onclick: move |_| run_express(), "Express" }
                    if busy() { span { class: "muted", "expressing…" } }
                }
                if !error().is_empty() { p { class: "bad pad-x", "{error()}" } }
                if !o.is_null() {
                    div { class: "pad-x",
                        pre { class: "express-text", "{s(&o, \"text\")}" }
                        p { class: "muted mono cover-line",
                            "served from {s(&o, \"served_from\")} · {n(&o, \"ms\")} ms · {n(&o, \"slots\")} slots · window [{arr(&o, \"window\").first().and_then(|v| v.as_i64()).unwrap_or(0)}, {arr(&o, \"window\").get(1).and_then(|v| v.as_i64()).unwrap_or(0)}) of {n(&o, \"n\")} beats"
                        }
                        p { class: "muted mono cover-line", "{cover_line}" }
                        p { class: "muted mono cover-line", "run {s(&o, \"run\")}" }
                    }
                }
            }
        }
    }
}

/// Search: a question by meaning, and the hits with what it takes to open one.
#[component]
fn Search() -> Element {
    let nav = use_context::<Nav>();
    let mut question = use_signal(String::new);
    let mut scope = use_signal(|| "both".to_string());
    let mut k = use_signal(|| "5".to_string());
    let mut result = use_signal(|| Value::Null);
    let mut error = use_signal(String::new);
    let mut opened = use_signal(|| Value::Null);
    let mut busy = use_signal(|| false);

    let ask = move || {
        let body = json!({ "question": question(), "scope": scope(), "k": k().parse::<i64>().unwrap_or(10) });
        spawn(async move {
            busy.set(true);
            error.set(String::new());
            opened.set(Value::Null);
            match api::post("/search", body).await {
                Ok(v) => result.set(v),
                Err(e) => {
                    result.set(Value::Null);
                    error.set(e);
                }
            }
            busy.set(false);
        });
    };

    let r = result();
    let hits = arr(&r, "hits");
    let open = opened();

    rsx! {
        div { class: "two two-wide",
            div { class: "middle",
                div { class: "controls pad",
                    input {
                        class: "sel grow-input",
                        placeholder: "ask by meaning",
                        value: "{question()}",
                        oninput: move |e| question.set(e.value()),
                        onkeydown: move |e| if e.key() == Key::Enter { ask() },
                    }
                    label { "scope"
                        select { class: "sel", value: "{scope()}", onchange: move |e| scope.set(e.value()),
                            option { value: "tiles", "tiles" }
                            option { value: "points", "points" }
                            option { value: "both", "both" }
                        }
                    }
                    label { "k"
                        input { class: "sel num", value: "{k()}", oninput: move |e| k.set(e.value()) }
                    }
                    button { class: "btn btn-go", onclick: move |_| ask(), "Search" }
                    if busy() { span { class: "muted", "asking…" } }
                }
                if !error().is_empty() { p { class: "bad pad-x", "{error()}" } }
                if !r.is_null() {
                    p { class: "muted pad-x",
                        "{hits.len()} hits · {n(&r, \"excluded_empty\")} empty tiles excluded · {n(&r, \"ms\")} ms"
                    }
                }
                div { class: "hits",
                    for (i, h) in hits.iter().enumerate() {
                        {
                            let hit = h.clone();
                            let kind = s(h, "kind");
                            let span_label = if kind == "point" {
                                s(h, "category")
                            } else {
                                format!("R{} · {}–{}", n(h, "rank"), n(h, "lo"), n(h, "hi"))
                            };
                            rsx! {
                                div { key: "{i}", class: "hit",
                                    onclick: move |_| {
                                        let hit = hit.clone();
                                        spawn(async move {
                                            let id = s(&hit, "id");
                                            let url = if s(&hit, "kind") == "point" {
                                                format!("/point?id={}", urlencode(&id))
                                            } else {
                                                format!("/block?id={}", urlencode(&id))
                                            };
                                            match api::get(&url).await {
                                                Ok(v) => opened.set(v),
                                                Err(e) => error.set(e),
                                            }
                                        });
                                    },
                                    div { class: "hit-head mono muted",
                                        span { class: "kind", "{kind}" }
                                        " {span_label} · d {f(h, \"distance\"):.4}"
                                        if !s(h, "run").is_empty() { " · {s(h, \"run\")}" }
                                    }
                                    div { class: "hit-text", "{head(&s(h, \"text\"), 320)}" }
                                }
                            }
                        }
                    }
                }
            }
            div { class: "right right-wide",
                if open.is_null() {
                    p { class: "muted", "pick a hit to open it" }
                } else {
                    h3 { "{s(&open, \"kind\")} {s(&open, \"category\")}" }
                    p { class: "mono muted", "{s(&open, \"id\")}" }
                    if !s(&open, "session").is_empty() {
                        p { class: "mono muted", "{s(&open, \"session\")}" }
                        {
                            let carry = s(&open, "session");
                            rsx! {
                                button { class: "btn",
                                    onclick: move |_| {
                                        let mut session = nav.session;
                                        let mut tab = nav.tab;
                                        session.set(carry.clone());
                                        tab.set(1);
                                    },
                                    "Open in the Session viewer"
                                }
                            }
                        }
                    }
                    if !s(&open, "minted_by").is_empty() {
                        p { class: "mono muted", "minted by {s(&open, \"minted_by\")}" }
                    }
                    if !s(&open, "text").is_empty() {
                        pre { class: "open-text", "{s(&open, \"text\")}" }
                    }
                    if open.get("edges").is_some() {
                        h4 { "Readings" }
                        EdgeTable { edges: arr(&open, "edges") }
                    }
                    if open.get("edges_out").is_some() {
                        h4 { "Edges out" }
                        EdgeTable { edges: arr(&open, "edges_out") }
                        h4 { "Edges in" }
                        EdgeTable { edges: arr(&open, "edges_in") }
                    }
                }
            }
        }
    }
}
