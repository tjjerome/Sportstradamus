"""Prove a commit range only renamed things: compare each module's syntax tree before and after.

    python rename_proof.py <old-ref> <new-ref> [path]        (run from the repo root; default src)

Prints every pair of identifiers, strings or import sources that differs, every place the trees
differ in shape, and every module that imports a different number of names. For a pure rename
the shape list is empty and each pair is a rename you meant. Read the pairs: a changed file name
or an import pointed at another module is listed there too. Docstrings and comments are not
compared.
"""

import ast
import subprocess
import sys
from collections import Counter, defaultdict

DEFINITIONS = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
IMPORTS = (ast.Import, ast.ImportFrom)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def parse(ref: str, path: str) -> tuple[ast.Module, list[str]]:
    """The module without docstrings or top-level imports, and the source of each imported name:
    isort moves the statements, so only the sources are compared.
    """
    tree = ast.parse(git("show", f"{ref}:{path}"))
    for node in ast.walk(tree):
        if isinstance(node, DEFINITIONS) and ast.get_docstring(node, clean=False) is not None:
            node.body = node.body[1:]
    imported = sorted(
        statement.module or "." if isinstance(statement, ast.ImportFrom) else alias.name
        for statement in tree.body
        if isinstance(statement, IMPORTS)
        for alias in statement.names
    )
    tree.body = [s for s in tree.body if not isinstance(s, IMPORTS)]
    return tree, imported


def compare(old, new, path: str, pairs: dict, shape: list[str]) -> None:
    if type(old) is not type(new):
        shape.append(f"{path}: {type(old).__name__} became {type(new).__name__}")
    elif isinstance(old, ast.AST):
        for field in old._fields:
            compare(getattr(old, field), getattr(new, field), path, pairs, shape)
    elif isinstance(old, list):
        if len(old) != len(new):
            shape.append(f"{path}: a block of {len(old)} became {len(new)}")
        else:
            for before, after in zip(old, new, strict=True):
                compare(before, after, path, pairs, shape)
    elif old != new:
        if isinstance(old, str):
            pairs[old, new].add(path)
        else:
            shape.append(f"{path}: {old!r} became {new!r}")


def main() -> None:
    old_ref, new_ref, root = sys.argv[1], sys.argv[2], (sys.argv[3:] or ["src"])[0]
    pairs: dict[tuple[str, str], set[str]] = defaultdict(set)
    shape: list[str] = []
    for line in git("diff", "--name-status", "-M50", old_ref, new_ref, "--", root).splitlines():
        status, *paths = line.split("\t")
        if not paths[-1].endswith(".py"):
            continue
        if status[0] not in "MR":
            shape.append(f"{paths[-1]}: file {status}")
            continue
        old, old_imports = parse(old_ref, paths[0])
        new, new_imports = parse(new_ref, paths[-1])
        if len(old_imports) != len(new_imports):
            shape.append(f"{paths[-1]}: {len(old_imports)} imports became {len(new_imports)}")
        gone = sorted((Counter(old_imports) - Counter(new_imports)).elements())
        come = sorted((Counter(new_imports) - Counter(old_imports)).elements())
        for before, after in zip(gone, come, strict=False):
            pairs[f"import from {before}", after].add(paths[-1])
        compare(old, new, paths[-1], pairs, shape)
    for (before, after), files in sorted(pairs.items()):
        print(f"{before} -> {after}  ({len(files)} files)")
    print(f"# {len(pairs)} pairs, {len(shape)} shape differences")
    print("\n".join(shape))


if __name__ == "__main__":
    main()
