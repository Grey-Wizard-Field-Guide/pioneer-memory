"""Tests for release-licences.py (Gap L4: tiktoken -> MIT) and 0.1.0 Apache-2.0/rename hygiene."""
from __future__ import annotations

import importlib.util
import pathlib
import tomllib

CLAUDE_DIR = pathlib.Path(__file__).resolve().parent.parent


def _client_pyproject() -> pathlib.Path:
    standalone = CLAUDE_DIR / "client" / "pyproject.toml"
    if standalone.is_file():
        return standalone
    if len(CLAUDE_DIR.parents) > 2:
        monorepo = CLAUDE_DIR.parents[2] / "spikes" / "the-plugin" / "harness" / "pyproject.toml"
        if monorepo.is_file():
            return monorepo
    return standalone


def _load_release_licences():
    p = CLAUDE_DIR / "scripts" / "release-licences.py"
    spec = importlib.util.spec_from_file_location("release_licences", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_tiktoken_multiline_license_header_resolves_to_mit_and_writes_file(tmp_path: pathlib.Path):
    rl = _load_release_licences()
    site = tmp_path / "site-packages"
    dist = site / "tiktoken-0.13.0.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\n"
        "Name: tiktoken\n"
        "Version: 0.13.0\n"
        "Home-page: https://github.com/openai/tiktoken\n"
        "License: MIT License\n"
        "        \n"
        "        Copyright (c) 2022 OpenAI, Shantanu Jain\n"
        "        \n"
        "        Permission is hereby granted, free of charge, to any person obtaining a copy\n"
        "        of this software and associated documentation files, to deal without restriction.\n",
        encoding="utf-8",
    )
    lock = tmp_path / "uv.lock"
    lock.write_text(
        'version = 1\n'
        '[[package]]\n'
        'name = "tiktoken"\n'
        'version = "0.13.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n',
        encoding="utf-8",
    )
    out = tmp_path / "out"
    out.mkdir()
    rl.python(site, lock, out)

    md = (out / "THIRD-PARTY-PYTHON.md").read_text(encoding="utf-8")
    assert "| tiktoken | 0.13.0 | MIT |" in md
    assert "not stated" not in md
    lic_file = out / "licences" / "python" / "tiktoken-0.13.0" / "LICENSE"
    assert lic_file.is_file()
    assert "MIT License" in lic_file.read_text(encoding="utf-8")


def test_all_memory_manifests_declare_apache_2_and_root_license_exists():
    lic = CLAUDE_DIR / "LICENSE"
    assert lic.is_file()
    text = lic.read_text(encoding="utf-8")
    assert "Apache License" in text and "Version 2.0, January 2004" in text

    for rel in ("store/Cargo.toml", "service/Cargo.toml", "gui/Cargo.toml", "dashboard/Cargo.toml", "dofm/Cargo.toml"):
        data = tomllib.loads((CLAUDE_DIR / rel).read_text(encoding="utf-8"))
        assert data["package"].get("license") == "Apache-2.0", f"{rel} missing Apache-2.0 license"

    for p in (
        CLAUDE_DIR / "inputs/tools/pyproject.toml",
        CLAUDE_DIR / "release-src/pyproject.toml",
        CLAUDE_DIR / "release-src/client/pyproject.toml",
        _client_pyproject(),
    ):
        data = tomllib.loads(p.read_text(encoding="utf-8"))
        assert data["project"].get("license") == "Apache-2.0", f"{p} missing Apache-2.0 license"


def test_memory_web_titles_use_pioneer_engine():
    assert "<title>Pioneer Engine — Memory</title>" in (CLAUDE_DIR / "gui/web/index.html").read_text(encoding="utf-8")
    assert 'title = "Pioneer Engine — store health"' in (CLAUDE_DIR / "dashboard/Dioxus.toml").read_text(encoding="utf-8")
    assert "<title>Pioneer Engine — store health</title>" in (CLAUDE_DIR / "dashboard/web/index.html").read_text(encoding="utf-8")
    assert "<title>Pioneer Engine — Loose ends</title>" in (CLAUDE_DIR / "service/src/loose_ends.html").read_text(encoding="utf-8")
