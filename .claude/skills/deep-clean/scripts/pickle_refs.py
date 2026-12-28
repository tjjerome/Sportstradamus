"""List the names our saved pickles store by reference, read from opcodes without unpickling.

    python pickle_refs.py <dir> [<dir> ...]

A pickle stores a class or function as (module, name). Rename or move one that is listed here
and every existing file that mentions it stops loading. Run before any rename or move, and
again after: every line must still import.
"""

import pickletools
import sys
from collections import Counter
from pathlib import Path

PACKAGE = "sportstradamus"
SUFFIXES = {".mdl", ".pkl", ".pickle", ".skops"}
TEXT_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"}


def references(path: Path) -> list[tuple[str, str]]:
    found, strings = [], []
    with path.open("rb") as handle:
        for op, arg, _pos in pickletools.genops(handle):
            if op.name in TEXT_OPS:
                strings.append(arg)
            elif op.name == "GLOBAL":
                found.append(tuple(arg.split(" ", 1)))
            elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
                found.append((strings[-2], strings[-1]))
    return [(module, name) for module, name in found if module.split(".")[0] == PACKAGE]


def main() -> None:
    counts: Counter = Counter()
    files = 0
    for root in sys.argv[1:]:
        for path in sorted(Path(root).rglob("*")):
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            files += 1
            try:
                counts.update(set(references(path)))
            except ValueError as exc:  # not a pickle, or cut short: say so and read the rest
                print(f"UNREADABLE {path}: {exc}", file=sys.stderr)
    print(f"# {files} files")
    for (module, name), n in sorted(counts.items()):
        print(f"{module}\t{name}\t{n}")


if __name__ == "__main__":
    main()
