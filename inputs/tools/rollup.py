"""rollup.py — embed-recipe registration (§5c). Retired to just `ensure_embed_recipe`.

The old pairwise binary-tree pyramid builder that lived here has been retired: the powers-of-four grid
model in dofm.py supersedes it. What survives is the embed-recipe primitive — one `embed_run` row per
embedder config — which dofm's Builder (and the forward pass) still imports. Embedder: Qwen3-VL on
the `[embedder]` task type, whatever model and address the store's settings bind it to now.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone

import embed
import store
from schema import EmbedRun

# ---- embed recipe (§5c): which embedder/config made a vector -------------------------------------
EMBED_DIM = 2048
EMBED_NORMALIZE = False              # store raw; the 1e-3 check normalizes at compare time
EMBED_VERSION = "1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _host(endpoint: str) -> str:
    """`host:port` of the embedder's address, as the recipe row has always recorded it."""
    from urllib.parse import urlparse
    u = urlparse(endpoint)
    return u.netloc or endpoint


def _served_ctx(host: str) -> int:
    try:
        d = json.loads(urllib.request.urlopen(f"http://{host}/v1/models", timeout=8).read())
        return int(d["data"][0].get("max_model_len") or 0)
    except Exception:
        return 0


def ensure_embed_recipe(db) -> str:
    """One `embed_run` row per embedder config; returns its embed_fp. Records the live served context so
    the 16K→128K change (and a second embedder) are distinct recipes, not silently mixed."""
    model, host = embed.model(), _host(embed.endpoint())
    ctx = _served_ctx(host) or 131072
    fp = hashlib.sha256("\x1f".join(
        [model, str(EMBED_DIM), str(ctx), str(EMBED_NORMALIZE), EMBED_VERSION]).encode()).hexdigest()[:16]
    existing = store.read_rows(db, "embed_run") if "embed_run" in store.table_names(db) else []
    if not any(r["embed_fp"] == fp for r in existing):
        row = {"embed_fp": fp, "model": model, "dim": EMBED_DIM, "max_model_len": ctx,
               "normalize": EMBED_NORMALIZE, "endpoint": host, "version": EMBED_VERSION,
               "created": _now()}
        store.write_table(db, "embed_run", EmbedRun, existing + [row])
    return fp
