"""No module reaches into another module's underscore names.

An underscore name is its module's own. Code or a test that imports one, or reads it as
``module._name``, pins an internal the module is then not free to change. The exception is a
package whose module files are themselves private (``group_conditional_cdf/_fit_affine.py``): its
siblings share names, and nothing outside the package may import from them.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
PACKAGE = "sportstradamus"

# "defining module:name" -> why the reach stays.
ALLOWED = {
    "sportstradamus.training.hyperparams:_BoundedResponseFn": (
        "saved model pickles store the class by module and name, so it cannot be renamed"
    ),
    "sportstradamus.simulation.baseball.live:_scheduled": "a test resets the process-wide cache",
    "sportstradamus.simulation.basketball.live:_scheduled": "a test resets the process-wide cache",
    "sportstradamus.simulation.hockey.live:_scheduled": "a test resets the process-wide cache",
}


def _is_private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _module_of(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _files() -> list[Path]:
    return sorted(
        path
        for folder in ("src", "tests", "scripts")
        for path in (ROOT / folder).rglob("*.py")
        if "data" not in path.relative_to(ROOT).parts
    )


def _package_private(definer: str, importer: Path) -> bool:
    """Whether ``definer`` is a private module file and ``importer`` sits in its package."""
    package, _, leaf = definer.rpartition(".")
    if not _is_private(leaf) or SRC not in importer.parents:
        return False
    return _module_of(importer).startswith(package + ".") or _module_of(importer) == package


def _reaches(path: Path, modules: set[str]) -> set[str]:
    tree = ast.parse(path.read_text())
    aliases: dict[str, str] = {}
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == PACKAGE:
            for alias in node.names:
                submodule = f"{node.module}.{alias.name}"
                if submodule in modules:
                    aliases[alias.asname or alias.name] = submodule
                    definer, name = submodule, ""
                else:
                    definer, name = node.module, alias.name
                private_path = any(_is_private(part) for part in definer.split("."))
                if (_is_private(name) or private_path) and not _package_private(definer, path):
                    if SRC in path.parents and definer == _module_of(path):
                        continue
                    found.add(f"{definer}:{name}" if _is_private(name) else definer)
        elif isinstance(node, ast.Import):
            aliases.update({a.asname: a.name for a in node.names if a.asname and a.name in modules})
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "import_module"
                and call.args
                and isinstance(call.args[0], ast.Constant)
                and call.args[0].value in modules
            ):
                aliases.update(
                    {t.id: call.args[0].value for t in node.targets if isinstance(t, ast.Name)}
                )
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
            and _is_private(node.attr)
            and not _package_private(aliases[node.value.id], path)
        ):
            found.add(f"{aliases[node.value.id]}:{node.attr}")
    return found


def test_no_module_reaches_another_modules_private_name():
    files = _files()
    modules = {_module_of(path) for path in files if SRC in path.parents}
    reached: dict[str, list[str]] = {}
    for path in files:
        for key in _reaches(path, modules):
            reached.setdefault(key, []).append(str(path.relative_to(ROOT)))

    unexpected = {key: where for key, where in reached.items() if key not in ALLOWED}
    assert not unexpected, (
        "a private name is reached from another module: make it public, go through the public "
        f"function, or add it to ALLOWED with the reason: {unexpected}"
    )
    stale = sorted(set(ALLOWED) - set(reached))
    assert not stale, f"ALLOWED lists a name nothing reaches any more: {stale}"
