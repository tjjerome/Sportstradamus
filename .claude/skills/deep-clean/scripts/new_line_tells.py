"""Scan the lines a branch added for the tells review keeps finding.

    python new_line_tells.py <base-ref> [path ...]         (run from the repo root; default src/)

Looks only at added lines, so old code does not drown the report. Every hit is a question, not
a verdict: read it. Zero hits does not mean the diff is clean.
"""

import re
import subprocess
import sys

TELLS = {
    "banner comment": re.compile(r"#\s*[-=#*]{6,}"),
    "note/step narration": re.compile(
        r"#\s*(note:|step \d|first,|next,|then,|finally,|now we)", re.I
    ),
    "history comment": re.compile(
        r"#.*\b(previously|used to|no longer|was changed|refactor(ed)?|legacy|backwards?.compat)",
        re.I,
    ),
    "todo": re.compile(r"#.*\b(TODO|FIXME|XXX|HACK)\b"),
    "commented-out code": re.compile(
        r"^\s*#\s*(def |class |import |from \S+ import |return\b|if .+:$|for .+:$|\w+\(.*\)\s*$|\w+ = \S)"
    ),
    "broad except": re.compile(r"except\s*(Exception|BaseException)?\s*(as \w+)?:"),
    "getattr default / hasattr": re.compile(r"\bgetattr\([^()]+,[^()]+,[^()]+\)|\bhasattr\("),
    "unreasoned suppression": re.compile(
        r"#\s*(noqa(:\s*[A-Z0-9, ]+)?|type:\s*ignore(\[[^\]]*\])?|pylint:\s*disable=[\w,-]+|pragma: no cover)\s*$"
    ),
    "warning switched off": re.compile(
        r"filterwarnings\(\s*[\"']ignore|simplefilter\(\s*[\"']ignore|np\.seterr\("
    ),
    "index loop": re.compile(r"for \w+ in range\(len\("),
    "while True": re.compile(r"^\s*while True:"),
    "float money": re.compile(r"float\([^)]*(stake|bankroll|payout|price_paid|wager)", re.I),
}


def main() -> None:
    base, paths = sys.argv[1], sys.argv[2:] or ["src/"]
    diff = subprocess.run(
        ["git", "diff", "-U0", f"{base}...HEAD", "--", *paths],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    path, line_no, hits = "", 0, 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:]
        elif line.startswith("@@"):
            line_no = int(re.search(r"\+(\d+)", line).group(1))
        elif line.startswith("+"):
            text = line[1:]
            if path.endswith(".py"):
                for name, pattern in TELLS.items():
                    if pattern.search(text):
                        hits += 1
                        print(f"{path}:{line_no}: {name}: {text.strip()[:140]}")
            line_no += 1
    print(f"# {hits} hits")


if __name__ == "__main__":
    main()
