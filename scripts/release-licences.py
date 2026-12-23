#!/usr/bin/env python3
"""release-licences.py — the third-party licences of what a release archive carries or installs. Used by
scripts/release.sh; reads metadata and copies licence files, runs nothing.

    release-licences.py rust <cargo-metadata.json> <root package> <out folder>
        Every crate the root package links: its normal dependencies, followed transitively on the resolved
        graph for the target the metadata was taken for (build scripts and dev dependencies left out; crates
        of this repository listed as ours). Writes <out>/THIRD-PARTY-RUST.md and copies each crate's own
        licence and notice files into <out>/licences/rust/<name>-<version>/.

    release-licences.py python <site-packages> <uv.lock> <out folder>
        Every package the locked environment installs, read from its installed metadata (License-Expression,
        else License, else the licence classifiers). Writes <out>/THIRD-PARTY-PYTHON.md and copies each
        package's licence files into <out>/licences/python/<name>-<version>/.
"""
from __future__ import annotations

import email.parser
import json
import pathlib
import shutil
import sys
import tomllib

LICENCE_FILES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT", "AUTHORS", "UNLICENSE")


def licence_files(folder: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.name.upper().startswith(LICENCE_FILES))


def rust(meta_path: pathlib.Path, root_name: str, out: pathlib.Path) -> None:
    meta = json.loads(meta_path.read_text())
    pkgs = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = next(i for i, p in pkgs.items() if p["name"] == root_name and p["source"] is None)
    seen, todo = set(), [root]
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        for d in nodes[i]["deps"]:
            if any(k.get("kind") is None for k in d["dep_kinds"]):
                todo.append(d["pkg"])
    rows, ours = [], []
    for i in sorted(seen, key=lambda i: (pkgs[i]["name"], pkgs[i]["version"])):
        p = pkgs[i]
        if p["source"] is None:
            ours.append(f"{p['name']} {p['version']}")
            continue
        lic = p.get("license") or (f"see {p['license_file']}" if p.get("license_file") else "not stated")
        src = p.get("repository") or p.get("homepage") or ""
        folder = pathlib.Path(p["manifest_path"]).parent
        files = licence_files(folder)
        dest = out / "licences" / "rust" / f"{p['name']}-{p['version']}"
        if files:
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copyfile(f, dest / f.name)
        rows.append((p["name"], p["version"], lic, src, "yes" if files else "no file in the crate"))
    lines = [
        "# Third-party Rust crates linked into the Datalake Service",
        "",
        f"{len(rows)} crates, from the resolved dependency graph of `{root_name}` (normal dependencies, followed",
        "transitively; build-only and dev-only crates left out). Each crate's own licence and notice files are in",
        "`licences/rust/<name>-<version>/` where the crate ships them.",
        "",
        f"This repository's own crates in the program: {', '.join(ours)}.",
        "",
        "| Crate | Version | Licence | Source | Licence file |",
        "|--|--|--|--|--|",
    ] + [f"| {n} | {v} | {l} | {s} | {f} |" for n, v, l, s, f in rows]
    (out / "THIRD-PARTY-RUST.md").write_text("\n".join(lines) + "\n")
    print(f"rust: {len(rows)} crates")


def _license_from_raw_text(raw: str) -> str:
    """Identify a standard SPDX licence when a package embeds full licence text in its `License:` header (e.g. tiktoken)."""
    if not raw:
        return ""
    if "\n" not in raw and len(raw) < 80:
        return raw
    first = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    low_first = first.lower()
    low_all = raw.lower()
    if low_first in ("mit license", "the mit license", "the mit license (mit)", "mit"):
        return "MIT"
    if "permission is hereby granted, free of charge" in low_all and "without restriction" in low_all:
        return "MIT"
    if "apache license" in low_first and ("version 2.0" in low_all or "2.0" in low_first):
        return "Apache-2.0"
    if "bsd 3-clause" in low_first or "3-clause bsd" in low_first:
        return "BSD-3-Clause"
    if "bsd 2-clause" in low_first or "2-clause bsd" in low_first:
        return "BSD-2-Clause"
    if low_first in ("isc license", "isc license (iscl)"):
        return "ISC"
    return ""


def python(site: pathlib.Path, lock: pathlib.Path, out: pathlib.Path) -> None:
    locked = {p["name"] for p in tomllib.loads(lock.read_text())["package"] if p.get("source", {}).get("registry")}
    norm = lambda s: s.lower().replace("_", "-").replace(".", "-")      # noqa: E731
    rows, found = [], set()
    for d in sorted(site.glob("*.dist-info")):
        msg = email.parser.Parser().parsestr((d / "METADATA").read_text(errors="replace"), headersonly=True)
        name, version = msg["Name"], msg["Version"]
        if norm(name) not in {norm(n) for n in locked}:
            continue
        found.add(norm(name))
        raw_lic = (msg.get("License") or "").strip()
        lic = msg.get("License-Expression") or ""
        if not lic:
            lic = _license_from_raw_text(raw_lic)
        if not lic:
            cls = [c.split("::")[-1].strip() for c in msg.get_all("Classifier") or [] if c.startswith("License ::")]
            lic = "; ".join(cls) or "not stated"
        src = ""
        for u in msg.get_all("Project-URL") or []:
            label, _, url = u.partition(",")
            if label.strip().lower() in ("source", "repository", "source code", "code", "homepage"):
                src = url.strip()
                break
        src = src or msg.get("Home-page") or ""
        files = [p for p in (d / "licenses").rglob("*") if p.is_file()] if (d / "licenses").is_dir() else licence_files(d)
        dest = out / "licences" / "python" / f"{name}-{version}"
        if files:
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copyfile(f, dest / f.name)
        elif raw_lic and "\n" in raw_lic:
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "LICENSE").write_text(raw_lic + "\n", encoding="utf-8")
            files = [dest / "LICENSE"]
        rows.append((name, version, lic, src, "yes" if files else "no file in the package"))
    # locked for another platform only (colorama: tqdm's, on Windows): named, not installed on Linux
    missing = sorted({norm(n) for n in locked} - found)
    lines = [
        "# Third-party Python packages the Memory Builder Service's environment installs",
        "",
        f"{len(rows)} packages, every one in `uv.lock`, read from the metadata of the installed packages. They are",
        "not carried in the archive: `uv sync --frozen` downloads them from PyPI at install. Each package's own",
        "licence files are in `licences/python/<name>-<version>/` where the package ships them.",
        "",
        "| Package | Version | Licence | Source | Licence file |",
        "|--|--|--|--|--|",
    ] + [f"| {n} | {v} | {l} | {s} | {f} |" for n, v, l, s, f in rows]
    if missing:
        lines += ["", f"Locked for another platform only, not installed on Linux: {', '.join(missing)}."]
    (out / "THIRD-PARTY-PYTHON.md").write_text("\n".join(lines) + "\n")
    print(f"python: {len(rows)} packages")


def main() -> None:
    if sys.argv[1] == "rust":
        rust(pathlib.Path(sys.argv[2]), sys.argv[3], pathlib.Path(sys.argv[4]))
    elif sys.argv[1] == "python":
        python(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
