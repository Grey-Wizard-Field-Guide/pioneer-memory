//! The Session viewer: one session at any rank, every block with what the reader took from it,
//! and the picked block's edges on the right (section 5.3).

use dioxus::prelude::*;
use serde_json::Value;

use crate::api;
use crate::sessionlist::{urlencode, SessionList};
use crate::ui::{arr, clock, head, n, s, EdgeTable};
use crate::Nav;

/// The Session viewer tab.
#[component]
pub fn Viewer() -> Element {
    let nav = use_context::<Nav>();
    let picked = nav.session;
    let mut rank = use_signal(|| -1i64); // -1 is `raw`, the messages themselves
    let mut blocks = use_signal(Vec::<Value>::new);
    let mut ranks = use_signal(Vec::<Value>::new);
    let mut messages = use_signal(Vec::<Value>::new);
    let mut run = use_signal(String::new);
    let mut chosen = use_signal(|| 0usize);
    let mut error = use_signal(String::new);
    // The conversation this one branches from, and its own seq of the last message they share
    let mut origin = use_signal(String::new);
    let mut branch_point = use_signal(|| -1i64);

    // A new session resets the picker to whatever it has.
    use_effect(move || {
        let session = picked();
        if session.is_empty() {
            return;
        }
        let one = session.clone();
        spawn(async move {
            origin.set(String::new());
            branch_point.set(-1);
            if let Ok(v) = api::get(&format!("/sessions/{}", urlencode(&one))).await {
                origin.set(s(&v, "origin"));
                branch_point.set(v.get("branch_point").and_then(|x| x.as_i64()).unwrap_or(-1));
            }
        });
        spawn(async move {
            error.set(String::new());
            chosen.set(0);
            match api::get(&format!("/sessions/{}/tiles?rank=0", urlencode(&session))).await {
                Ok(v) => {
                    ranks.set(arr(&v, "ranks"));
                    run.set(s(&v, "run"));
                    rank.set(0);
                }
                Err(e) => {
                    ranks.set(Vec::new());
                    run.set(String::new());
                    rank.set(-1);
                    error.set(e);
                }
            }
        });
    });

    // The blocks at the picked rank, or the messages under `raw`.
    use_effect(move || {
        let session = picked();
        let r = rank();
        if session.is_empty() {
            return;
        }
        spawn(async move {
            chosen.set(0);
            if r < 0 {
                if let Ok(v) = api::get(&format!("/sessions/{}/messages?limit=200", urlencode(&session))).await {
                    messages.set(arr(&v, "rows"));
                }
                blocks.set(Vec::new());
            } else if let Ok(v) = api::get(&format!("/sessions/{}/tiles?rank={r}", urlencode(&session))).await {
                blocks.set(arr(&v, "tiles"));
            }
        });
    });

    let picked_block = blocks().get(chosen()).cloned().unwrap_or(Value::Null);
    let session = picked();

    rsx! {
        div { class: "three",
            SessionList { picked }
            div { class: "middle",
                if session.is_empty() {
                    p { class: "muted pad", "pick a session on the left" }
                } else {
                    div { class: "picker",
                        button {
                            class: if rank() < 0 { "pill pill-on" } else { "pill" },
                            onclick: move |_| rank.set(-1),
                            "raw"
                        }
                        for r in ranks().iter() {
                            {
                                let value = n(r, "rank");
                                let count = n(r, "count");
                                let label = if value == 0 { format!("beats · {count}") } else { format!("R{value} · {count}") };
                                rsx! {
                                    button {
                                        key: "{value}",
                                        class: if rank() == value { "pill pill-on" } else { "pill" },
                                        onclick: move |_| rank.set(value),
                                        "{label}"
                                    }
                                }
                            }
                        }
                        span { class: "grow" }
                        button { class: "btn",
                            onclick: move |_| {
                                let mut tab = nav.tab;
                                let mut sub = nav.query_sub;
                                sub.set(0);
                                tab.set(4);
                            },
                            "Express"
                        }
                        button { class: "btn", disabled: true, title: "the visualizer is out of scope for this spike", "Show in Graph" }
                    }
                    if !origin().is_empty() {
                        div { class: "branch pad-x",
                            span { class: "branch-mark", "branch" }
                            span { "of " }
                            button { class: "btn btn-link mono", title: "{origin()}",
                                onclick: move |_| { let mut p = picked; p.set(origin()) },
                                "{head(&origin(), 72)}"
                            }
                            span { class: "muted", " · shares messages up to {branch_point()}, parts after it" }
                        }
                    }
                    if !run().is_empty() {
                        p { class: "muted mono pad-x", "run {run()}" }
                    }
                    if !error().is_empty() {
                        p { class: "muted pad-x", "no narration yet — {error()}" }
                    }
                    if rank() < 0 {
                        div { class: "blocks",
                            for m in messages().iter() {
                                div { key: "{s(m, \"id\")}", class: "msg",
                                    div { class: "msg-head mono muted",
                                        "{n(m, \"seq\")} · {s(m, \"role\")} · {s(m, \"kind\")} · {clock(&s(m, \"ts\"))}"
                                    }
                                    div { class: "msg-text", "{head(&s(m, \"text\"), 1200)}" }
                                }
                                if !origin().is_empty() && n(m, "seq") == branch_point() {
                                    div { class: "branch-point mono", "branch point · above is shared with the origin, below is this branch's own" }
                                }
                            }
                            if messages().is_empty() {
                                p { class: "muted pad", "no messages held for this session" }
                            }
                        }
                    } else {
                        div { class: "blocks",
                            for (i, blk) in blocks().iter().enumerate() {
                                {
                                    let edges = arr(blk, "edges");
                                    rsx! {
                                        div { key: "{s(blk, \"id\")}",
                                            class: if chosen() == i { "block block-on" } else { "block" },
                                            onclick: move |_| chosen.set(i),
                                            div { class: "block-head mono muted",
                                                if n(blk, "rank") == 0 {
                                                    "beat {n(blk, \"seq\")} · raw {n(blk, \"first_seq\")}–{n(blk, \"last_seq\")}"
                                                } else {
                                                    "R{n(blk, \"rank\")}#{n(blk, \"seq\")} · beats {n(blk, \"lo\")}–{n(blk, \"hi\")}"
                                                }
                                            }
                                            div { class: "block-text", "{s(blk, \"text\")}" }
                                            div { class: "chips",
                                                for e in edges.iter().take(14) {
                                                    {
                                                        let other = e.get("other").cloned().unwrap_or(Value::Null);
                                                        let minted = other.get("minted").and_then(|v| v.as_bool()).unwrap_or(false);
                                                        rsx! {
                                                            span { class: if minted { "chip chip-minted" } else { "chip" },
                                                                span { class: "cat", "{s(&other, \"category\")}" }
                                                                "{head(&s(&other, \"title\"), 34)}"
                                                            }
                                                        }
                                                    }
                                                }
                                                if edges.len() > 14 {
                                                    span { class: "chip muted", "+{edges.len() - 14} more" }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if blocks().is_empty() && error().is_empty() {
                                p { class: "muted pad", "nothing at this rank" }
                            }
                        }
                    }
                }
            }
            div { class: "right",
                h3 { "Readings" }
                if rank() < 0 {
                    p { class: "muted", "the messages themselves; a reading belongs to a block, so pick a rank above" }
                } else if picked_block.is_null() {
                    p { class: "muted", "pick a block in the middle" }
                } else {
                    p { class: "mono muted", "{s(&picked_block, \"id\")}" }
                    EdgeTable { edges: arr(&picked_block, "edges") }
                }
            }
        }
    }
}
