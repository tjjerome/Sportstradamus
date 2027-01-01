"""What the package may import, and ask of what it imports.

Production installs ``pyproject.toml``'s main group alone, so a module that reaches the
environment as another package's dependency, or through the dev group, works here and fails
there. And one advisory CI's audit ignores is ignored on a condition this file pins.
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
# The one module that asks a booster for SHAP contributions, through ``shap.TreeExplainer``.
SHAP_STEP = PACKAGE / "training" / "shap.py"
# LightGBM's names for a contribution or leaf-index prediction: ``Booster.predict``'s keywords
# and the parameter aliases it also takes.
CONTRIBUTION_FLAGS = {
    "pred_contrib",
    "predict_contrib",
    "is_predict_contrib",
    "contrib",
    "pred_leaf",
    "predict_leaf_index",
    "is_predict_leaf_index",
    "leaf_index",
}


def _package_sources() -> list[Path]:
    # data/ holds no package code, only the owner's untracked research scratch.
    return [path for path in PACKAGE.rglob("*.py") if PACKAGE / "data" not in path.parents]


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
    for path in _package_sources():
        tree = ast.parse(path.read_text())
        dev_at_import |= _imported_modules(tree.body) & LATE_DEV_IMPORTS.keys()
        for module in _imported_modules(ast.walk(tree)) - LATE_DEV_IMPORTS.keys():
            distributions = {d.lower().replace("_", "-") for d in providers.get(module, [module])}
            if not distributions & declared:
                undeclared.add(f"{module} ({path.relative_to(ROOT)})")
    assert not undeclared, f"imported but not in [tool.poetry.dependencies]: {sorted(undeclared)}"
    assert not dev_at_import, f"dev-group module imported at module level: {sorted(dev_at_import)}"


def test_only_the_training_shap_step_asks_a_booster_for_contributions():
    """GHSA-fhjh-xqqj-cjf5 (CVE-2026-92786) stays out of reach.

    A crafted LightGBM text model can write out of bounds during a SHAP (contribution)
    prediction, in every release through 4.7.0. CI's audit ignores the advisory because the
    only contribution predictions here are ``training/shap.py``'s, on boosters this box
    trained and pickled itself: no other module imports ``shap``, and none passes a booster
    a contribution or leaf-index flag. Delete this test and the ``--ignore-vuln
    GHSA-fhjh-xqqj-cjf5`` line in ``.github/workflows/ci.yml`` once a fixed LightGBM is pinned.
    """
    shap_importers, flagged = set(), set()
    for path in _package_sources():
        nodes = list(ast.walk(ast.parse(path.read_text())))
        if "shap" in _imported_modules(nodes):
            shap_importers.add(path)
        keywords = {kw.arg for node in nodes if isinstance(node, ast.Call) for kw in node.keywords}
        keys = {
            key.value
            for node in nodes
            if isinstance(node, ast.Dict)
            for key in node.keys
            if isinstance(key, ast.Constant)
        }
        if (keywords | keys) & CONTRIBUTION_FLAGS:
            flagged.add(str(path.relative_to(ROOT)))
    assert shap_importers == {SHAP_STEP}
    assert not flagged, f"asks a booster for contributions or leaf indexes: {sorted(flagged)}"
