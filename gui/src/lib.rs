//! Memory service management GUI.
//!
//! Five tabs over the service's HTTP API and nothing else: it never opens the store directly,
//! never reads a file on disk, and never embeds. Its only constant is the relative base URL.
//!
//! No dx CLI and no trunk: a cdylib for wasm32-unknown-unknown, `wasm-bindgen --target web
//! --no-typescript`, and Dioxus launched into `#app` from the `#[wasm_bindgen(start)]` entry.

use dioxus::prelude::*;
use wasm_bindgen::prelude::*;

pub mod api;
pub mod documents;
pub mod inspector;
pub mod manager;
pub mod query;
pub mod sessionlist;
pub mod ui;
pub mod viewer;

/// The five tabs, in order.
const TABS: [&str; 5] = [
    "Manager",
    "Session viewer",
    "Documents",
    "Database inspector",
    "Query",
];

/// What one tab hands to another: the open tab, the carried session, the Query sub-tab.
#[derive(Clone, Copy)]
pub struct Nav {
    /// Which of the five tabs is open.
    pub tab: Signal<usize>,
    /// The session the viewer and Query's Express share.
    pub session: Signal<String>,
    /// 0 for Express, 1 for Search.
    pub query_sub: Signal<usize>,
}

/// wasm entrypoint. `--target web`'s generated `init()` runs this once.
#[wasm_bindgen(start)]
pub fn start() {
    dioxus::LaunchBuilder::new()
        .with_cfg(dioxus::web::Config::new().rootname("app"))
        .launch(App);
}

#[component]
fn App() -> Element {
    let nav = Nav {
        tab: use_signal(|| 0usize),
        session: use_signal(String::new),
        query_sub: use_signal(|| 0usize),
    };
    use_context_provider(|| nav);
    let mut active = nav.tab;

    rsx! {
        nav { class: "tabs",
            for (i, label) in TABS.iter().enumerate() {
                button {
                    key: "{label}",
                    class: if active() == i { "tab tab-active" } else { "tab" },
                    onclick: move |_| active.set(i),
                    "{label}"
                }
            }
            span { class: "grow" }
            span { class: "brand mono", "pioneer-memory" }
        }
        main {
            match active() {
                0 => rsx! { manager::Manager {} },
                1 => rsx! { viewer::Viewer {} },
                2 => rsx! { documents::Documents {} },
                3 => rsx! { inspector::Inspector {} },
                _ => rsx! { query::QueryTab {} },
            }
        }
    }
}
