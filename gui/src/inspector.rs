//! The Database inspector: the tables browsed and filtered, a stack of condition chips that
//! compile to one editable `where` line, a click on a header to sort, and saved views.
//!
//! **The store picker**: any store in the service's stores file, chosen above the table list,
//! read-only. Every read carries `store=<chosen>`; with none chosen, reads target the service's
//! default store. Nothing here writes to a store.

use dioxus::prelude::*;
use serde_json::{json, Value};

use crate::api;
use crate::sessionlist::urlencode;
use crate::ui::{arr, head, n, s};

/// One condition of the filter bar.
#[derive(Clone, Debug, PartialEq)]
pub struct Chip {
    /// The column.
    pub field: String,
    /// One of the nine operators.
    pub op: String,
    /// The value, as typed.
    pub value: String,
}

/// The operators the chips offer (section 5.3).
pub const OPS: [&str; 9] = ["=", "!=", "<", "<=", ">", ">=", "contains", "starts with", "is empty"];

/// One chip as a piece of a LanceDB filter.
pub fn chip_sql(c: &Chip) -> String {
    let numeric = c.value.parse::<f64>().is_ok();
    let quoted = if numeric { c.value.clone() } else { format!("'{}'", c.value.replace('\'', "")) };
    match c.op.as_str() {
        "contains" => format!("{} LIKE '%{}%'", c.field, c.value.replace('\'', "")),
        "starts with" => format!("{} LIKE '{}%'", c.field, c.value.replace('\'', "")),
        "is empty" => format!("{} = ''", c.field),
        op => format!("{} {} {}", c.field, op, quoted),
    }
}

/// The whole filter bar as one line.
pub fn chips_sql(chips: &[Chip]) -> String {
    chips.iter().map(chip_sql).collect::<Vec<_>>().join(" AND ")
}

/// One store as `GET /stores` lists it.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct StoreChoice {
    pub name: String,
    pub kind: String,
    pub endpoint: String,
    pub bucket: String,
    pub namespace: String,
    pub owned: bool,
}

/// The store picker: the stores file's entries, each with its kind, bucket and namespace, and
/// "read-only" on every one not owned. Picking one sets `chosen`.
#[component]
pub fn StorePicker(stores: Vec<StoreChoice>, chosen: Signal<String>) -> Element {
    rsx! {
        div { class: "views",
            h3 { "Store" }
            p { class: "muted count", "stores.toml · {stores.len()} entries" }
            ul { class: "session-list",
                for st in stores.iter() {
                    {
                        let name = st.name.clone();
                        let pick = st.name.clone();
                        let active = chosen() == name;
                        let where_ = format!("{} · {}", st.bucket, st.namespace);
                        rsx! {
                            li { key: "{name}",
                                class: if active { "session active" } else { "session" },
                                onclick: move |_| { let mut c = chosen; c.set(pick.clone()); },
                                div { class: "session-title", "{name}" }
                                div { class: "session-meta muted mono",
                                    span { class: if st.kind == "table-bucket" { "chip chip-minted" } else { "chip" }, "{st.kind}" }
                                    " {where_}"
                                    if !st.owned { span { class: "warn", " · read-only" } }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// `?store=<chosen>&`, or nothing when no store is chosen (the service's own).
fn store_q(chosen: &str) -> String {
    if chosen.is_empty() { String::new() } else { format!("store={}&", urlencode(chosen)) }
}

/// The Database inspector tab.
#[component]
pub fn Inspector() -> Element {
    let mut stores = use_signal(Vec::<StoreChoice>::new);
    let chosen = use_signal(String::new);
    let mut tables = use_signal(Vec::<Value>::new);
    let mut table = use_signal(String::new);
    let mut page = use_signal(|| Value::Null);
    let mut chips = use_signal(Vec::<Chip>::new);
    let mut where_line = use_signal(String::new);
    let mut order_by = use_signal(String::new);
    let mut dir = use_signal(|| "asc".to_string());
    let mut offset = use_signal(|| 0usize);
    let mut error = use_signal(String::new);
    let mut views = use_signal(|| Value::Null);
    let mut view_name = use_signal(String::new);
    let mut new_field = use_signal(String::new);
    let mut new_op = use_signal(|| "=".to_string());
    let mut new_value = use_signal(String::new);

    use_effect(move || {
        spawn(async move {
            if let Ok(v) = api::get("/stores").await {
                let list: Vec<StoreChoice> = v
                    .get("stores")
                    .cloned()
                    .and_then(|s| serde_json::from_value(s).ok())
                    .unwrap_or_default();
                stores.set(list);
            }
            if let Ok(v) = api::get("/views").await {
                views.set(v.get("views").cloned().unwrap_or(Value::Null));
            }
        });
    });

    // A change of store clears the table, the filter, the sort and the page, then lists its tables.
    use_effect(move || {
        let c = chosen();
        table.set(String::new());
        page.set(Value::Null);
        chips.set(Vec::new());
        where_line.set(String::new());
        order_by.set(String::new());
        offset.set(0);
        tables.set(Vec::new());
        spawn(async move {
            match api::get(&format!("/tables?{}", store_q(&c))).await {
                Ok(v) => {
                    error.set(String::new());
                    tables.set(arr(&v, "tables"));
                }
                Err(e) => error.set(e),
            }
        });
    });

    use_effect(move || {
        let name = table();
        let w = where_line();
        let ob = order_by();
        let d = dir();
        let off = offset();
        let c = chosen();
        if name.is_empty() {
            return;
        }
        spawn(async move {
            let url = format!(
                "/table/{name}?{}where={}&order_by={}&dir={d}&limit=25&offset={off}",
                store_q(&c),
                urlencode(&w),
                urlencode(&ob)
            );
            match api::get(&url).await {
                Ok(v) => {
                    error.set(String::new());
                    page.set(v);
                }
                Err(e) => error.set(e),
            }
        });
    });

    let p = page();
    let columns = arr(&p, "columns");
    let rows = arr(&p, "rows");
    let hidden = arr(&p, "hidden");
    let saved = views();
    let current = stores().into_iter().find(|st| st.name == chosen());
    let read_only = current.as_ref().map(|st| !st.owned).unwrap_or(false);
    let store_label = match &current {
        Some(st) => format!("{} / {}", st.name, st.namespace),
        None => "the service's own store".to_string(),
    };

    rsx! {
        div { class: "two",
            div { class: "sessions",
                StorePicker { stores: stores(), chosen }
                p { class: "muted count", "{tables().len()} tables" }
                ul { class: "session-list",
                    for t in tables().iter() {
                        {
                            let name = s(t, "table");
                            let name_click = name.clone();
                            let active = table() == name;
                            rsx! {
                                li { key: "{name}",
                                    class: if active { "session active" } else { "session" },
                                    onclick: move |_| {
                                        table.set(name_click.clone());
                                        chips.set(Vec::new());
                                        where_line.set(String::new());
                                        order_by.set(String::new());
                                        offset.set(0);
                                    },
                                    div { class: "session-title mono", "{name}" }
                                    div { class: "session-meta muted mono", "{n(t, \"rows\")} rows · v{n(t, \"version\")}" }
                                }
                            }
                        }
                    }
                }
                if let Some(map) = saved.as_object() {
                    div { class: "views",
                        h3 { "Saved views" }
                        if map.is_empty() { p { class: "muted", "none saved yet" } }
                        for (name, v) in map.iter() {
                            {
                                let name_open = name.clone();
                                let name_del = name.clone();
                                let vv = v.clone();
                                rsx! {
                                    div { key: "{name}", class: "view-row",
                                        button { class: "btn btn-link",
                                            onclick: move |_| {
                                                let mut ch = chosen;
                                                if s(&vv, "store") != chosen() { ch.set(s(&vv, "store")); }
                                                table.set(s(&vv, "table"));
                                                where_line.set(s(&vv, "where"));
                                                order_by.set(s(&vv, "order_by"));
                                                dir.set(if s(&vv, "dir").is_empty() { "asc".into() } else { s(&vv, "dir") });
                                                chips.set(Vec::new());
                                                offset.set(0);
                                                let _ = &name_open;
                                            },
                                            "{name}"
                                        }
                                        button { class: "btn",
                                            onclick: move |_| {
                                                let name = name_del.clone();
                                                spawn(async move {
                                                    if let Ok(v) = api::delete(&format!("/views/{name}")).await {
                                                        views.set(v.get("views").cloned().unwrap_or(Value::Null));
                                                    }
                                                });
                                            },
                                            "×"
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            div { class: "middle",
                if table().is_empty() {
                    p { class: "muted pad", "pick a table on the left" }
                } else {
                    p { class: "pad-x",
                        span { class: "mono", "{table()}" }
                        span { class: "muted", " · {n(&p, \"total\")} rows · {store_label}" }
                        if read_only { span { class: "warn", " · read-only: this service does not own this store" } }
                    }
                    div { class: "filterbar",
                        for (i, c) in chips().iter().enumerate() {
                            {
                                let label = format!("{} {} {}", c.field, c.op, c.value);
                                rsx! {
                                    span { key: "{i}", class: "chip chip-filter",
                                        "{label}"
                                        button { class: "chip-x",
                                            onclick: move |_| {
                                                let mut next = chips();
                                                next.remove(i);
                                                where_line.set(chips_sql(&next));
                                                chips.set(next);
                                                offset.set(0);
                                            },
                                            "×"
                                        }
                                    }
                                }
                            }
                        }
                        select {
                            class: "sel",
                            value: "{new_field()}",
                            onchange: move |e| new_field.set(e.value()),
                            option { value: "", "field" }
                            for c in columns.iter() {
                                option { key: "{s(c, \"name\")}", value: "{s(c, \"name\")}", "{s(c, \"name\")}" }
                            }
                        }
                        select {
                            class: "sel",
                            value: "{new_op()}",
                            onchange: move |e| new_op.set(e.value()),
                            for o in OPS.iter() { option { key: "{o}", value: "{o}", "{o}" } }
                        }
                        input {
                            class: "sel",
                            placeholder: "value",
                            value: "{new_value()}",
                            oninput: move |e| new_value.set(e.value()),
                        }
                        button { class: "btn",
                            onclick: move |_| {
                                if new_field().is_empty() { return; }
                                let mut next = chips();
                                next.push(Chip { field: new_field(), op: new_op(), value: new_value() });
                                where_line.set(chips_sql(&next));
                                chips.set(next);
                                new_value.set(String::new());
                                offset.set(0);
                            },
                            "add condition"
                        }
                    }
                    div { class: "whereline",
                        span { class: "muted", "where" }
                        input {
                            class: "where-input mono",
                            value: "{where_line()}",
                            oninput: move |e| { chips.set(Vec::new()); where_line.set(e.value()); offset.set(0); },
                        }
                        button { class: "btn",
                            onclick: move |_| {
                                let name = if view_name().is_empty() { format!("{} view", table()) } else { view_name() };
                                let body = json!({ "store": chosen(), "table": table(), "where": where_line(), "order_by": order_by(), "dir": dir() });
                                spawn(async move {
                                    if let Ok(v) = api::put(&format!("/views/{name}"), body).await {
                                        views.set(v.get("views").cloned().unwrap_or(Value::Null));
                                    }
                                });
                            },
                            "save view"
                        }
                        input {
                            class: "sel",
                            placeholder: "view name",
                            value: "{view_name()}",
                            oninput: move |e| view_name.set(e.value()),
                        }
                    }
                    if !error().is_empty() { p { class: "bad pad-x", "{error()}" } }
                    p { class: "muted pad-x",
                        "{n(&p, \"total\")} rows match · showing {rows.len()} from {n(&p, \"offset\")}"
                        if !hidden.is_empty() {
                            " · hidden: "
                            for h in hidden.iter() { span { class: "mono", "{h.as_str().unwrap_or(\"\")} " } }
                        }
                        if !order_by().is_empty() && !p.get("sorted").and_then(|v| v.as_bool()).unwrap_or(false) {
                            span { class: "warn", " · too many rows to sort; this page is unsorted" }
                        }
                    }
                    div { class: "tablewrap",
                        table { class: "rows datatable",
                            thead {
                                tr {
                                    for c in columns.iter() {
                                        {
                                            let name = s(c, "name");
                                            let sort_name = name.clone();
                                            let chip_name = name.clone();
                                            let is_sort = order_by() == name;
                                            rsx! {
                                                th { key: "{name}",
                                                    class: if is_sort { "th-sorted" } else { "" },
                                                    onclick: move |e| {
                                                        if e.modifiers().shift() {
                                                            let mut next = chips();
                                                            next.push(Chip { field: chip_name.clone(), op: "=".into(), value: String::new() });
                                                            where_line.set(chips_sql(&next));
                                                            chips.set(next);
                                                        } else if order_by() == sort_name {
                                                            dir.set(if dir() == "asc" { "desc".into() } else { "asc".into() });
                                                        } else {
                                                            order_by.set(sort_name.clone());
                                                            dir.set("asc".into());
                                                        }
                                                        offset.set(0);
                                                    },
                                                    "{name}"
                                                    span { class: "muted", " {s(c, \"type\")}" }
                                                    if is_sort { span { class: "sort-arrow", if dir() == "asc" { " ▲" } else { " ▼" } } }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            tbody {
                                for (i, r) in rows.iter().enumerate() {
                                    tr { key: "{i}",
                                        for c in columns.iter() {
                                            td { key: "{s(c, \"name\")}", class: "mono cell",
                                                "{cell(r, &s(c, \"name\"))}"
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    div { class: "pager",
                        button { class: "btn", disabled: offset() == 0,
                            onclick: move |_| offset.set(offset().saturating_sub(25)), "previous" }
                        button { class: "btn",
                            onclick: move |_| offset.set(offset() + 25), "next" }
                    }
                }
            }
        }
    }
}

fn cell(row: &Value, key: &str) -> String {
    match row.get(key) {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => head(s, 120),
        Some(other) => head(&other.to_string(), 120),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_read_names_the_chosen_store_and_none_names_the_services_own() {
        assert_eq!(store_q(""), "");
        assert_eq!(store_q("the table-bucket dev store"), "store=the+table-bucket+dev+store&");
    }

    #[test]
    fn a_store_choice_reads_what_get_stores_lists() {
        let v = serde_json::json!({ "name": "production", "kind": "plain", "endpoint": "http://localhost:8333",
                                   "bucket": "graph", "namespace": "lance", "owned": false });
        let c: StoreChoice = serde_json::from_value(v).unwrap();
        assert_eq!((c.name.as_str(), c.kind.as_str(), c.owned), ("production", "plain", false));
    }
}
