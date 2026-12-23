//! The Manager: four cards, each named for the failure it exists to catch (section 5.3).
//! Everything on it is what the service itself knows. Polls every five seconds while open.

use dioxus::prelude::*;
use serde_json::{json, Value};

use crate::api;
use crate::ui::{arr, b, clock, head, n, s, status_class};

/// The Manager tab.
#[component]
pub fn Manager() -> Element {
    let mut tick = use_signal(|| 0u32);
    let mut queue = use_signal(Vec::<Value>::new);
    let mut jobs = use_signal(Vec::<Value>::new);
    let mut writers = use_signal(Vec::<Value>::new);
    let mut tables = use_signal(Vec::<Value>::new);
    let mut health = use_signal(|| Value::Null);
    let mut note = use_signal(String::new);
    let mut open_log = use_signal(String::new);
    let mut log_text = use_signal(String::new);

    // One poll every five seconds, and one at once.
    use_future(move || async move {
        loop {
            tick += 1;
            api::sleep_ms(5000).await;
        }
    });

    use_effect(move || {
        let _ = tick();
        spawn(async move {
            if let Ok(v) = api::get("/queue").await {
                queue.set(arr(&v, "stages"));
            }
            if let Ok(v) = api::get("/jobs?limit=40").await {
                jobs.set(arr(&v, "jobs"));
            }
            if let Ok(v) = api::get("/writers").await {
                writers.set(arr(&v, "writers"));
            }
            if let Ok(v) = api::get("/tables").await {
                tables.set(arr(&v, "tables"));
            }
            if let Ok(v) = api::get("/health").await {
                health.set(v);
            }
        });
    });

    // The open log follows the job it belongs to while that job is still running.
    use_effect(move || {
        let id = open_log();
        let _ = tick();
        if id.is_empty() {
            log_text.set(String::new());
            return;
        }
        spawn(async move {
            if let Ok(t) = api::get_text(&format!("/jobs/{id}/log")).await {
                log_text.set(t);
            }
        });
    });

    let enqueue = move |stage: &'static str| {
        spawn(async move {
            match api::post("/queue/enqueue", json!({ "stage": stage })).await {
                Ok(v) => note.set(format!("{stage}: {} enqueued", s(&v, "id"))),
                Err(e) => note.set(e),
            }
            tick += 1;
        })
    };

    let total_rows: i64 = tables().iter().map(|t| n(t, "rows")).sum();
    let h = health();

    rsx! {
        div { class: "page",
            if !note().is_empty() {
                div { class: "note", "{note()}" }
            }
            div { class: "grid",
                // ---- Queue ---------------------------------------------------------------
                section { class: "card",
                    h2 { "Queue" }
                    p { class: "muted card-why", "What is waiting and running per stage and per source kind." }
                    table { class: "rows",
                        thead { tr {
                            th { "stage" } th { "source" } th { "waiting" } th { "now" }
                            th { "failed" } th { "state" } th { "" }
                        } }
                        tbody {
                            for st in queue().iter() {
                                {
                                    let stage = s(st, "stage");
                                    let has_tool = b(st, "has_tool");
                                    let paused = b(st, "paused");
                                    let stage_pause = stage.clone();
                                    let stage_retry = stage.clone();
                                    rsx! {
                                        tr { key: "{stage}", class: if has_tool { "" } else { "row-off" },
                                            td { class: "mono", "{stage}" }
                                            td { class: "muted", "{s(st, \"source_kind\")}" }
                                            if has_tool {
                                                td { "{n(st, \"pending\")}" }
                                                td {
                                                    for j in arr(st, "now").iter() {
                                                        span { class: "mono running-pid",
                                                            "{s(j, \"job\")} pid {n(j, \"pid\")}"
                                                        }
                                                    }
                                                    if arr(st, "now").is_empty() { span { class: "muted", "—" } }
                                                }
                                                td { class: if n(st, "failed") > 0 { "cell-failed" } else { "" }, "{n(st, \"failed\")}" }
                                                td {
                                                    if paused { span { class: "state state-paused", "paused" } }
                                                    else if b(st, "in_process") { span { class: "state", "in process" } }
                                                    else { span { class: "state", "×{n(st, \"parallelism\")}" } }
                                                }
                                                td { class: "controls",
                                                    button { class: "btn",
                                                        onclick: move |_| {
                                                            let stage = stage_pause.clone();
                                                            let verb = if paused { "resume" } else { "pause" };
                                                            spawn(async move {
                                                                let _ = api::post(&format!("/queue/{stage}/{verb}"), json!({})).await;
                                                                tick += 1;
                                                            });
                                                        },
                                                        if paused { "resume" } else { "pause" }
                                                    }
                                                    button { class: "btn",
                                                        onclick: move |_| {
                                                            let stage = stage_retry.clone();
                                                            spawn(async move {
                                                                let _ = api::post(&format!("/queue/{stage}/retry"), json!({})).await;
                                                                tick += 1;
                                                            });
                                                        },
                                                        "retry failed"
                                                    }
                                                }
                                            } else {
                                                td { class: "muted", colspan: "5", "no tool" }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // ---- Writers -------------------------------------------------------------
                section { class: "card",
                    h2 { "Writers" }
                    p { class: "muted card-why", "When the service last heard from each writer, and how much it took today." }
                    if writers().is_empty() {
                        p { class: "muted", "no writer has posted yet" }
                    }
                    table { class: "rows",
                        thead { tr {
                            th { "writer" } th { "last received" } th { "requests" } th { "messages" }
                            th { "bytes" } th { "rejected" } th { "health" }
                        } }
                        tbody {
                            for w in writers().iter() {
                                {
                                    let health = s(w, "health");
                                    // Section 5.3: bold colour only where a state demands it.
                                    // A writer that is rejecting is a failure now; one that has
                                    // gone silent is a warning, not the same thing.
                                    let tone = if health == "rejecting" {
                                        "state state-failed"
                                    } else if health.starts_with("silent") {
                                        "state state-silent"
                                    } else {
                                        "state state-done"
                                    };
                                    rsx! {
                                        tr { key: "{s(w, \"writer\")}",
                                            td { class: "mono", "{s(w, \"writer\")}" }
                                            td { class: "mono muted", "{clock(&s(w, \"last_received\"))}" }
                                            td { "{n(w, \"requests_today\")}" }
                                            td { "{n(w, \"messages_today\")}" }
                                            td { "{n(w, \"bytes_today\")}" }
                                            td { class: if n(w, "rejected_today") > 0 { "cell-failed" } else { "" },
                                                "{n(w, \"rejected_today\")}"
                                            }
                                            td { span { class: "{tone}", "{health}" } }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // ---- Store ---------------------------------------------------------------
                section { class: "card",
                    h2 { "Store" }
                    p { class: "muted card-why", "Rows and versions per table, and a way to keep a known-good state." }
                    p { class: "mono muted", "{h.get(\"store\").and_then(|s| s.get(\"uri\")).and_then(|u| u.as_str()).unwrap_or(\"\")}" }
                    div { class: "controls",
                        button { class: "btn", onclick: move |_| { enqueue("intake"); }, "Flush now" }
                        button { class: "btn", onclick: move |_| { enqueue("measure"); }, "Compact" }
                        button { class: "btn", onclick: move |_| { enqueue("restore_point"); }, "Tag restore point" }
                    }
                    table { class: "rows",
                        thead { tr { th { "table" } th { "rows" } th { "version" } } }
                        tbody {
                            for t in tables().iter() {
                                tr { key: "{s(t, \"table\")}",
                                    td { class: "mono", "{s(t, \"table\")}" }
                                    td { "{n(t, \"rows\")}" }
                                    td { class: "mono muted", "{n(t, \"version\")}" }
                                }
                            }
                            tr { class: "total",
                                td { "total" } td { "{total_rows}" } td { "" }
                            }
                        }
                    }
                }

                // ---- Queue history -------------------------------------------------------
                section { class: "card card-wide",
                    h2 { "Queue history" }
                    p { class: "muted card-why", "Every job the queue ran, newest first, with its state, detail and log." }
                    table { class: "rows",
                        thead { tr {
                            th { "job" } th { "stage" } th { "session" } th { "state" }
                            th { "detail" } th { "started" } th { "" }
                        } }
                        tbody {
                            for j in jobs().iter() {
                                {
                                    let id = s(j, "id");
                                    let id_log = id.clone();
                                    let id_retry = id.clone();
                                    let failed = s(j, "status") == "failed";
                                    let session = s(j, "session");
                                    rsx! {
                                        tr { key: "{id}",
                                            td { class: "mono", "{id}" }
                                            td { "{s(j, \"stage\")}" }
                                            td { class: "mono muted", title: "{session}", "{head(&session, 34)}" }
                                            td { span { class: "{status_class(&s(j, \"status\"))}", "{s(j, \"status\")}" } }
                                            td { class: "detail", "{head(&s(j, \"detail\"), 90)}" }
                                            td { class: "mono muted", "{clock(&s(j, \"started\"))}" }
                                            td { class: "controls",
                                                button { class: "btn",
                                                    onclick: move |_| {
                                                        let id = id_log.clone();
                                                        if open_log() == id { open_log.set(String::new()) } else { open_log.set(id) }
                                                    },
                                                    "log"
                                                }
                                                if failed {
                                                    button { class: "btn",
                                                        onclick: move |_| {
                                                            let id = id_retry.clone();
                                                            spawn(async move {
                                                                let _ = api::post(&format!("/jobs/{id}/retry"), json!({})).await;
                                                                tick += 1;
                                                            });
                                                        },
                                                        "retry"
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !open_log().is_empty() {
                        div { class: "log",
                            div { class: "log-head",
                                span { class: "mono", "{open_log()}" }
                                button { class: "btn", onclick: move |_| open_log.set(String::new()), "close" }
                            }
                            pre { class: "log-body", "{log_text()}" }
                        }
                    }
                }
            }
        }
    }
}
