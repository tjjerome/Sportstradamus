#!/usr/bin/env python3
"""Pre-commit guard: block the defensive try-blocks audited out (STYLE_GUIDE §5/§11).

Two patterns are rejected:

* Bare ``except:`` and ``except BaseException:`` — swallow everything including
  ``KeyboardInterrupt``; catch the specific exception instead (§11).
* Optional-dependency imports — ``except ImportError`` / ``except
  ModuleNotFoundError``, or the same names passed to ``contextlib.suppress``,
  make a dependency optional (§5). cvxpy / pyyaml / tabulate are core deps now
  and the first-party clv / training.report guards were dead code; a dependency
  is either a core import or it is not used.

Deferred imports for heavy-dependency or cycle isolation are still fine: they
import unconditionally inside the function that needs them and do not catch
``ImportError`` (e.g. the torch-isolation import in ``strategies/``).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

_BANNED_IMPORT = frozenset({"ImportError", "ModuleNotFoundError"})
_CATCH_ALL = "bare `except:` — catch the specific exception (§11)"
_OPTIONAL_IMPORT = "optional import — make the dependency a core top-level import (§5)"


def _exception_names(nodes: list[ast.expr]) -> set[str]:
    """Names as written, with or without a module prefix (``builtins.ImportError``)."""
    names = set()
    for node in nodes:
        for item in node.elts if isinstance(node, ast.Tuple) else [node]:
            if isinstance(item, ast.Name):
                names.add(item.id)
            elif isinstance(item, ast.Attribute):
                names.add(item.attr)
    return names


def _handler_violation(handler: ast.ExceptHandler) -> str | None:
    if handler.type is None:
        return _CATCH_ALL
    names = _exception_names([handler.type])
    if "BaseException" in names:
        return _CATCH_ALL
    return _OPTIONAL_IMPORT if names & _BANNED_IMPORT else None


def _suppress_violation(call: ast.Call) -> str | None:
    if _exception_names([call.func]) != {"suppress"}:
        return None
    return _OPTIONAL_IMPORT if _exception_names(call.args) & _BANNED_IMPORT else None


def _violations(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            msg = _handler_violation(node)
        elif isinstance(node, ast.Call):
            msg = _suppress_violation(node)
        else:
            continue
        if msg:
            out.append((node.lineno, msg))
    return out


def main(paths: list[str]) -> int:
    failed = False
    for raw in paths:
        path = Path(raw)
        if path.suffix != ".py":
            continue
        for lineno, msg in _violations(path):
            print(f"{path}:{lineno}: {msg}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
