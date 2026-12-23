#!/usr/bin/env bash
# Builds both crates offline and runs wasm-bindgen into gui/web/.
# Every crate is already in the cargo cache; nothing is fetched.
set -euo pipefail
cd "$(dirname "$0")"

export CARGO_NET_OFFLINE=true

# The build runs inside a fence that binds only the cargo and uv caches, so a
# compiler cache outside them cannot be written. Build without one.

echo "== service (native, release: BRIEF 5.2, memory has a bound)"
cargo build --offline --release -p service

echo "== gui (wasm32-unknown-unknown)"
cargo build --offline -p gui --target wasm32-unknown-unknown

echo "== wasm-bindgen -> gui/web"
wasm-bindgen --target web --no-typescript \
  --out-dir gui/web \
  target/wasm32-unknown-unknown/debug/gui.wasm

echo "== built"
