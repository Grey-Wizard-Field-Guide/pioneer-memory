"""Embeddings through the `[embedder]` task type, batched, uncounted (the older path the reader and dofm use for
spans and points; `narrate.llm("embedder").embed` is the counted one).

What fulfils it — model, address, key name — is the store's setting `models.embedder` (packaging stage 1), read
through `narrate.llm("embedder")` at each call, so a change applies from the next one; unset, nothing is sent
(`narrate.NotConnected`). The width is the task type's, from the roles file. stdlib urllib only.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

BATCH = 16
TIMEOUT = 120
TASK_TYPE = "embedder"


def _task():
    import narrate
    e = narrate.llm(TASK_TYPE)
    e._connected()
    return e


def model() -> str:
    """The model that fulfils the embedder now (provenance)."""
    return _task().model


def endpoint() -> str:
    """Where it is now."""
    return _task().endpoint


def _post(texts: list[str]) -> list[list[float]]:
    import narrate
    e = _task()
    payload = json.dumps({"model": e.model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        e.endpoint,
        data=payload,
        headers={"Content-Type": "application/json", **narrate.key_header(e.key_env)},
        method="POST",
    )
    with narrate._send(req, TIMEOUT) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    rows = sorted(body["data"], key=lambda r: r.get("index", 0))
    return [r["embedding"] for r in rows]


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts into the task type's vectors, batched."""
    width = _task().width
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        out.extend(_post(texts[i:i + BATCH]))
    if out:
        expected = width if width > 0 else len(out[0])
        if expected < 1:
            raise RuntimeError("embedding endpoint returned an empty vector")
        for v in out:
            if len(v) != expected:
                raise RuntimeError(f"expected {expected}-d, got {len(v)}")
    return out


if __name__ == "__main__":
    v = embed(["hello world", "a second string"])
    print(f"embedded {len(v)} texts; dim={len(v[0])}; first5={v[0][:5]}")
