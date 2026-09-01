"""Check that every pipeline module is whole: it imports, and every name it
calls exists.

This suite exists because of a specific failure. An automated edit matched
the wrong occurrence of a line that appears twice in one file and deleted
everything between the two - a function's tail and the whole of the next
function. The file still PARSED, because the leftover block was valid
Python sitting unreachable after a `continue`, so nothing complained until
a measurement run died with `name 'split_syllables' is not defined`, and
then again with `name 'split_by_columns' is not defined` after the first
was restored. A syntax check cannot see this; only asking whether the names
a module calls actually exist can.

It is deliberately cheap - no images, no OCR, no corpus - so it can be run
after any edit, before spending twenty minutes on a measurement that was
never going to work.

Usage:
    python scripts/verify_modules.py
"""

from __future__ import annotations

import ast
import builtins
import importlib
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PIPELINE = PROJECT_ROOT / "pipeline"

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def bound_names(tree: ast.Module) -> set[str]:
    """Every name the module binds: definitions, imports, assignments, args.

    Assignment TARGETS only. Walking a whole Assign node and taking every
    Name inside it also collects the names on the right-hand side, which
    makes a call to a missing function look like a binding of it - the first
    version of this check did exactly that and reported nothing wrong.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(n.id for n in ast.walk(target)
                             if isinstance(n, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target,
                                                            ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            names.update(n.id for n in ast.walk(node.target)
                         if isinstance(n, ast.Name))
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    names.update(n.id for n in ast.walk(item.optional_vars)
                                 if isinstance(n, ast.Name))
        elif isinstance(node, ast.Global):
            names.update(node.names)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp,
                               ast.GeneratorExp)):
            for generator in node.generators:
                names.update(n.id for n in ast.walk(generator.target)
                             if isinstance(n, ast.Name))
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target,
                                                            ast.Name):
            names.add(node.target.id)
    return names


def main(argv: Sequence[str] | None = None) -> int:
    modules = sorted(p for p in PIPELINE.glob("*.py")
                     if p.name != "__init__.py")

    print(f"checking {len(modules)} pipeline modules\n")

    print("every module parses and every name it calls is defined")
    for path in modules:
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:                          # noqa: PERF203
            check(f"{path.name} parses", False, str(exc))
            continue
        bound = bound_names(tree)
        called = {node.func.id for node in ast.walk(tree)
                  if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name)}
        missing = sorted(name for name in called
                         if name not in bound
                         and not hasattr(builtins, name))
        check(f"{path.name} calls only names it has",
              not missing,
              f"missing: {', '.join(missing)}" if missing else "")

    print("\nevery module imports")
    for path in modules:
        name = f"pipeline.{path.stem}"
        try:
            importlib.import_module(name)
            check(f"import {name}", True)
        except Exception as exc:                            # noqa: BLE001
            check(f"import {name}", False, f"{type(exc).__name__}: {exc}")

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"modules verified — {len(modules)} pipeline modules are whole")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
