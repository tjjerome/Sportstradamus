"""List every string literal a diff changed, docstrings left out.

    python changed_strings.py <base-ref> [path ...]        (run from the repo root)

For a rename or a mechanical rewrite: a changed f-string expression or a patched attribute name
is expected; a changed file name, column name, dictionary key or message is a behaviour change
the rewrite made by accident. Read every line this prints.

Run it with the project's Python 3.11: from 3.12 on an f-string is not one STRING token.
"""

import io
import subprocess
import sys
import tokenize


def literals(text: str) -> list[str]:
    tokens = tokenize.generate_tokens(io.StringIO(text).readline)
    strings = (token.string for token in tokens if token.type == tokenize.STRING)
    return [s for s in strings if not s.lstrip("rRbBfFuU").startswith(('"""', "'''"))]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def main() -> None:
    base, paths = sys.argv[1], sys.argv[2:] or ["*.py"]
    changed = 0
    for line in git("diff", "--name-status", "-M", base, "--", *paths).splitlines():
        status, *names = line.split("\t")
        if status.startswith("D") or not names[-1].endswith(".py"):
            continue
        old_text = "" if status.startswith("A") else git("show", f"{base}:{names[0]}")
        with open(names[-1], encoding="utf-8") as handle:
            new_text = handle.read()
        old, new = literals(old_text), literals(new_text)
        if len(old) != len(new):
            print(
                f"{names[-1]}: {len(old)} literals before, {len(new)} after (read this file's diff)"
            )
            continue
        for before, after in zip(old, new, strict=True):
            if before != after:
                changed += 1
                print(f"{names[-1]}: {before[:100]}  =>  {after[:100]}")
    print(f"# {changed} changed literals")


if __name__ == "__main__":
    main()
