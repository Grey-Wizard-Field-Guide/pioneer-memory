# Pioneer Memory

Local persistent memory for [Pioneer Engine](https://github.com/Grey-Wizard-Field-Guide/pioneer-engine): saves, summarizes, and searches your AI agent conversation history on your own Linux machine.

<img src="https://pioneer-engine.com/manual/images/10-memory-viewer.png" alt="The Memory viewer: a long chat as layers of summaries, a budget slider, and the summary your agent would read" width="480">

[Website](https://pioneer-engine.com) · [Manual](https://pioneer-engine.com/manual/) · [Latest Release](https://github.com/Grey-Wizard-Field-Guide/pioneer-engine/releases/latest) · [Install via pioneer-engine](https://github.com/Grey-Wizard-Field-Guide/pioneer-engine)

## Install

Install through [pioneer-engine](https://github.com/Grey-Wizard-Field-Guide/pioneer-engine)'s 1-line Linux installer. Runs on **Ubuntu 20.04, Debian 11, or newer** (Linux only in `0.1.0`).

> **Good to know in `0.1.0`:**
> - **Early release (`0.1.0`):** Pioneer Memory is very early software and parts of it will change as it grows. We will do our best to provide migration paths forward for the memory you are building.
> - **No models needed to save chats (schedule & cost limits):** Chats are saved immediately with no model needed. When you connect optional models for summaries and search, new chats are processed hourly. Nightly cleanup at 3 a.m. local time catches up on up to **3 older chats** by default (capped at **500 model calls per job**) so paid APIs do not run away, while separate nightly indexing can embed more conversations. Clicking **Run memory now** is not limited to 3 chats.
> - **Same-machine requirement:** In `0.1.0`, the Memory builder must run on the same machine as the Memory store because it cannot reach remote storage over a network yet.
> - **Local-only storage and shared secrets:** Internal storage ports stay on this computer only (`127.0.0.1`) with no login of their own, and local Pioneer services share `~/.pioneer/secrets`. Only turn on network access for the Memory store over a private network you trust (such as Tailscale), never on public Wi-Fi.

## What's Inside

This repository ships three Apache-2.0 parts:

| Part | What it does |
| --- | --- |
| **Memory store** | Saves every conversation locally, handles search, and runs background maintenance |
| **Memory builder** | Builds layered conversation summaries and search indexes in its own isolated Python environment (no AI model weights bundled) |
| **Memory client (`dt`)** | Command-line tool that captures sessions, searches memory, and hands relevant context back to your agents |

---

## Technical Reference

<details>
<summary><strong>Build from source &amp; prerequisites (Ubuntu 24.04)</strong></summary>

### Platform and glibc floor

- Runs on Linux x86_64 (glibc 2.31+; Ubuntu 20.04, Debian 11, or newer).

### Prerequisites

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential pkg-config protobuf-compiler git ca-certificates
```

- `protobuf-compiler` (`protoc`) is required by the Lance storage crates (`prost-build`) during Cargo builds.
- `build-essential` and `pkg-config` compile native C dependencies. `libssl-dev` is **not** required (TLS uses `rustls`).
- For building release archives with `scripts/release.sh`, also install `zstd` (and `zig` + `cargo-zigbuild` when targeting glibc 2.31 / `aarch64`).

Language toolchains:

- **Rust** via [rustup](https://rustup.rs) (`rust-toolchain.toml` pins channel `1.95.0`).
- **Python & `uv`** via [uv](https://docs.astral.sh/uv/) (`uv sync --frozen` manages the isolated Python `3.14` environments automatically).

### Build

```bash
# Memory store (Datalake Service) release binary
cargo build --release --locked -p service --bin service

# Isolated Python environment for Memory Builder tools, and dt client environment
uv sync --frozen --project release-src
uv sync --project client
```

</details>

<details>
<summary><strong>Offline test suite (no external store or model API required)</strong></summary>

All unit and integration tests run offline with zero external LLM or embedding API calls:

```bash
# Rust unit and integration tests
cargo test --locked -p store --lib
cargo test --locked -p dofm --lib --test covers
cargo test --locked -p service --lib
cargo test --locked -p service --test endpoints --test read_settings --test settings

# Memory Builder Python tool tests
( cd inputs/tools && uv run --project ../../release-src --frozen --with pytest pytest -q \
    test_dynamic_width.py test_mem_resilience.py test_hot_buffer.py test_narrate_writes.py \
    test_structured_roles.py test_loose_ends.py test_express.py test_rank_target.py )

# Release license and metadata checks
uv run --no-project --with pytest pytest -q scripts/test_release_licences.py

# dt client tests
( cd client && PYTHONPATH=src uv run --no-project --with pytest \
    --with pydantic==2.13.5 --with httpx==0.28.1 --with mcp==2.2.0 \
    pytest -q tests/test_structured_roles.py tests/test_claude_code.py tests/test_codex.py \
    tests/test_pioneer.py tests/test_agent_label.py tests/test_chain_models.py )
```

</details>

<details>
<summary><strong>Repository layout &amp; internal service names</strong></summary>

| Path | Internal service / contents |
| --- | --- |
| `service/`, `store/`, `dofm/` | Datalake Service (Memory store), LanceDB-on-SeaweedFS storage layer, and recall engine (Rust) |
| `inputs/tools/` | Memory Builder Service (`distillation_service.py`) summarization, indexing, and maintenance scripts (Python, no bundled weights or `torch`) |
| `client/` | `dt` memory client CLI and MCP server (Python) |
| `release-src/` | Locked `pyproject.toml` / `uv.lock`, systemd user unit templates, third-party adapted notices |
| `scripts/` | Release archive builder (`release.sh`), license collector, and helper scripts |

</details>

## Pioneer Engine Repositories

Pioneer Engine `0.1.0` consists of four Apache-2.0 repositories:

| Repository | Role |
| --- | --- |
| [pioneer-engine](https://github.com/Grey-Wizard-Field-Guide/pioneer-engine) | Front door: 1-line installer, `pioneer` setup menu, and unified releases |
| [pioneer-gateway](https://github.com/Grey-Wizard-Field-Guide/pioneer-gateway) | Browser Editor and local background service for running coding agents side by side |
| [pioneer-memory](https://github.com/Grey-Wizard-Field-Guide/pioneer-memory) *(this repo)* | Local Memory store, Memory builder, and `dt` memory client |
| [pioneer-modelmanager](https://github.com/Grey-Wizard-Field-Guide/pioneer-modelmanager) | Optional local model runner for summaries, search, and voice dictation |

## License

Apache-2.0 ([`LICENSE`](LICENSE)). Third-party notices: [`NOTICE`](NOTICE), [`THIRD-PARTY.md`](THIRD-PARTY.md), [`release-src/THIRD-PARTY-ADAPTED.md`](release-src/THIRD-PARTY-ADAPTED.md), and the notices bundled in each release archive.
