"""The package imports only what ``pyproject.toml``'s main group declares.

Production installs the main group alone, so a module that reaches the environment as
another package's dependency, or through the dev group, works here and fails there.
"""

import ast
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "sportstradamus"
# Dev-group modules a hand tool imports inside the function that needs them, so the
# module still imports where the tool's dependency is absent.
LATE_DEV_IMPORTS = {"playwright": "scripts/constellation_art.py rasterises SVG art with chromium"}


def _imported_modules(nodes) -> set[str]:
    found = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.add(node.module.split(".")[0])
    return found - sys.stdlib_module_names - {"sportstradamus"}


def test_the_package_imports_only_what_the_main_group_declares():
    poetry = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["poetry"]
    declared = {name.lower().replace("_", "-") for name in poetry["dependencies"]}
    providers = packages_distributions()
    undeclared, dev_at_import = set(), set()
    for path in PACKAGE.rglob("*.py"):
        # data/ holds no package code, only the owner's untracked research scratch.
        if PACKAGE / "data" in path.parents:
            continue
        tree = ast.parse(path.read_text())
        dev_at_import |= _imported_modules(tree.body) & LATE_DEV_IMPORTS.keys()
        for module in _imported_modules(ast.walk(tree)) - LATE_DEV_IMPORTS.keys():
            distributions = {d.lower().replace("_", "-") for d in providers.get(module, [module])}
            if not distributions & declared:
                undeclared.add(f"{module} ({path.relative_to(ROOT)})")
    assert not undeclared, f"imported but not in [tool.poetry.dependencies]: {sorted(undeclared)}"
    assert not dev_at_import, f"dev-group module imported at module level: {sorted(dev_at_import)}"
