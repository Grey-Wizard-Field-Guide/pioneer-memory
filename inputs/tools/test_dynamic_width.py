"""Unit tests for dynamic embedding width, narrate unblock in resilience mode, and release role stripping."""
from __future__ import annotations

import io
import json
import pathlib
import subprocess
import sys
import tomllib

import pytest

TOOLS = pathlib.Path(__file__).resolve().parent
SPIKE = TOOLS.parents[1]
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import distillation_service as ds
import embed
import narrate


class _FakeResp:
    def __init__(self, body: dict):
        self._buf = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._buf

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _vectors_sender(width: int):
    def _send(req, timeout):
        payload = json.loads(req.data.decode("utf-8"))
        n = len(payload["input"])
        return _FakeResp({"data": [{"index": i, "embedding": [1.0] * width} for i in range(n)]})
    return _send


def test_stage_needs_drops_embedder_for_narrate_in_resilience_mode(monkeypatch):
    monkeypatch.setenv("DT_FLAG_MEM_RESILIENCE", "0")
    assert ds.stage_needs("narrate") == ("narrator", "summarizer", "embedder")
    assert ds.stage_needs("read") == ("embedder", "node_miner")
    assert ds.stage_needs("title") == ("titler",)

    monkeypatch.setenv("DT_FLAG_MEM_RESILIENCE", "1")
    assert ds.stage_needs("narrate") == ("narrator", "summarizer")
    assert ds.stage_needs("read") == ("embedder", "node_miner")
    assert ds.stage_needs("title") == ("titler",)


def test_narrate_reads_dynamic_width_from_settings_when_roles_omits_width(tmp_path, monkeypatch):
    roles = tmp_path / "llm-roles.toml"
    roles.write_text('[embedder]\nkind = "embedding"\nnormalize = false\n')
    monkeypatch.setenv("DT_LLM_ROLES", str(roles))
    narrate.CALLS.clear()
    narrate.TOKENS.clear()

    # Dynamic width 768 from settings overrides omitted width in llm-roles.toml.
    monkeypatch.setattr(
        narrate,
        "binding",
        lambda task_type: (
            {
                "protocol": "embeddings",
                "url": "http://127.0.0.1:9/v1/embeddings",
                "model": "nomic-embed",
                "key_env": "",
                "width": 768,
                "normalize": False,
            },
            "",
        ),
    )
    monkeypatch.setattr(narrate, "_send", _vectors_sender(768))
    e = narrate.llm("embedder")
    assert e.width == 768
    assert '"width":768' in e.settings
    vecs = e.embed(["hello", "world"])
    assert len(vecs) == 2 and len(vecs[0]) == 768

    # Switching settings to 1536 works immediately on the next call.
    monkeypatch.setattr(
        narrate,
        "binding",
        lambda task_type: (
            {
                "protocol": "embeddings",
                "url": "http://127.0.0.1:9/v1/embeddings",
                "model": "wide-embed",
                "key_env": "",
                "width": 1536,
                "normalize": False,
            },
            "",
        ),
    )
    monkeypatch.setattr(narrate, "_send", _vectors_sender(1536))
    e2 = narrate.llm("embedder")
    assert e2.width == 1536
    vecs2 = embed.embed(["hello"])
    assert len(vecs2) == 1 and len(vecs2[0]) == 1536

    # Mismatched response width is still refused.
    monkeypatch.setattr(narrate, "_send", _vectors_sender(384))
    with pytest.raises(ValueError, match="1536"):
        e2.embed(["hello"])


def test_narrate_and_embed_allow_unset_width_and_enforce_uniform_batch(tmp_path, monkeypatch):
    roles = tmp_path / "llm-roles.toml"
    roles.write_text(
        '[embedder]\nkind = "embedding"\nmodel = "m"\nendpoint = "http://127.0.0.1:9/v1/embeddings"\n'
    )
    monkeypatch.setenv("DT_LLM_ROLES", str(roles))
    monkeypatch.setattr(narrate, "binding", lambda task_type: ({}, ""))
    monkeypatch.setattr(narrate, "_send", _vectors_sender(384))
    e = narrate.llm("embedder")
    assert e.width == 0
    assert len(e.embed(["a", "b"])[0]) == 384
    assert len(embed.embed(["a", "b"])[0]) == 384


def test_release_forms_strips_width_from_embedder_roles(tmp_path):
    src = SPIKE / "inputs" / "tools" / "llm-roles.toml"
    out = tmp_path / "release-roles.toml"
    res = subprocess.run(
        [sys.executable, str(SPIKE / "scripts" / "release-forms.py"), "roles", str(src), str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    doc = tomllib.loads(out.read_text())
    assert "embedder" in doc
    assert "width" not in doc["embedder"]
    assert "model" not in doc["embedder"]
    assert "endpoint" not in doc["embedder"]
    assert doc["embedder"]["kind"] == "embedding"
