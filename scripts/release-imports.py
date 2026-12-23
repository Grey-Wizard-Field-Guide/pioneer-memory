#!/usr/bin/env python3
"""release-imports.py — the Python files a release ships: the entry modules and every module of the tools folder
they import, followed through every import statement (top level and inside functions), and the outside packages
those files name.

    python3 scripts/release-imports.py inputs/tools distillation_service cycle policy

Prints one JSON object: {"local": [file, ...], "external": [top-level name, ...]}. Standard library names are
left out. Used by scripts/release.sh; reads files only, runs none of them.
"""
from __future__ import annotations

import ast
import json
import pathlib
import sys


def imports_of(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def main() -> None:
    folder = pathlib.Path(sys.argv[1])
    todo = list(sys.argv[2:])
    local: set[str] = set()
    external: set[str] = set()
    std = set(sys.stdlib_module_names)
    while todo:
        name = todo.pop()
        if name in local:
            continue
        local.add(name)
        for n in imports_of(folder / f"{name}.py"):
            if (folder / f"{n}.py").exists():
                todo.append(n)
            elif n not in std and n != "__future__":
                external.add(n)
    print(json.dumps({"local": sorted(f"{n}.py" for n in local), "external": sorted(external)}))


if __name__ == "__main__":
    main()
