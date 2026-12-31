"""List the names our saved pickles store by reference, read from opcodes without unpickling.

    python pickle_refs.py [--check] <dir> [<dir> ...]

A pickle stores a class or function as (module, name). Rename or move one that is listed here
and every existing file that mentions it stops loading. Run before any rename or move, and
again after with --check, which imports each name from the code on PYTHONPATH and stops with the
import error at the first one that is gone.
"""

import pickletools
import pkgutil
import sys
from collections import Counter
from pathlib import Path

PACKAGE = "sportstradamus"
SUFFIXES = {".mdl", ".pkl", ".pickle", ".skops"}
TEXT_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"}
PUT_OPS = {"PUT", "BINPUT", "LONG_BINPUT"}
GET_OPS = {"GET", "BINGET", "LONG_BINGET"}


def references(path: Path) -> list[tuple[str, str]]:
    # A string used twice is written once and read back from the memo, so the second class of a
    # module arrives as a memo read: following the memo is what finds it.
    found, pushed, memo, last = [], [], {}, None
    with path.open("rb") as handle:
        for op, arg, _pos in pickletools.genops(handle):
            if op.name == "MEMOIZE":
                memo[len(memo)] = last
            elif op.name in PUT_OPS:
                memo[int(arg)] = last
            elif op.name in TEXT_OPS or op.name in GET_OPS:
                last = arg if op.name in TEXT_OPS else memo.get(int(arg))
                pushed.append(last)
            else:
                last = None
                if op.name == "GLOBAL":
                    found.append(tuple(arg.split(" ", 1)))
                elif op.name == "STACK_GLOBAL":
                    found.append((pushed[-2], pushed[-1]))
    return [(module, name) for module, name in found if module.split(".")[0] == PACKAGE]


def main() -> None:
    check = "--check" in sys.argv
    counts: Counter = Counter()
    files = 0
    for root in (arg for arg in sys.argv[1:] if arg != "--check"):
        for path in sorted(Path(root).rglob("*")):
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            files += 1
            try:
                counts.update(set(references(path)))
            except ValueError as exc:  # not a pickle, or cut short: say so and read the rest
                print(f"UNREADABLE {path}: {exc}", file=sys.stderr)
    if not files:
        sys.exit("no pickles found: a worktree has none, so name the main checkout's data folders")
    print(f"# {files} files")
    for (module, name), n in sorted(counts.items()):
        print(f"{module}\t{name}\t{n}", flush=True)
        if check:
            pkgutil.resolve_name(f"{module}:{name}")


if __name__ == "__main__":
    main()
