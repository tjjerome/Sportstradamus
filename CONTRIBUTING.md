# Contributing to Sportstradamus

Thanks for your interest in improving Sportstradamus! This guide covers setting
up a development environment, running the test suites, and getting a pull
request merged.

For a map of the codebase — packages, data flow, how to add a league or
market — read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). For install and
runtime usage (API keys, CLI commands, cron), see [README.md](README.md).

Participation in this project is governed by the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Prerequisites

- **Python 3.11** (exact — PyTorch is pinned to a CPU wheel that requires it)
- **Poetry** ≥ 1.7 — [install guide](https://python-poetry.org/docs/#installation)
- **Git**

## Setup

```bash
git clone https://github.com/tjjerome/Sportstradamus.git
cd Sportstradamus
poetry install
poetry run pre-commit install --hook-type pre-commit --hook-type pre-push   # required once

# Puts `sportstradamus` on PATH, which is how the docs spell every CLI example.
ln -sf "$(poetry env info --path)/bin/sportstradamus" ~/.local/bin/sportstradamus
```

`poetry install` pulls PyTorch CPU-only from a custom source; the first install
downloads ~1–2 GB.

The symlink covers the project CLI only — the quality gates below still run
through `poetry run`, since `pytest` and `ruff` stay inside the venv.

### Credential and config stubs

Live scraping needs real API keys (see README §API Keys and Credentials), but
**running the test suites does not**. A few config files are git-ignored
because they hold secrets or learned outputs, and `helpers/config.py` reads
them at import time — so a fresh clone needs the same stubs CI stages:

```bash
mkdir -p src/sportstradamus/creds
cp tests/ci_fixtures/creds/keys.json src/sportstradamus/creds/keys.json
cp tests/ci_fixtures/data/*.json src/sportstradamus/data/config/
```

The creds stub is just empty strings:

```json
{"odds_api": "", "odds_api_plus": "", "scrapeops": "",
 "fantasypoints_email": "", "fantasypoints_password": "",
 "fantasypoints_cookie": "", "fantasypoints_user_agent": ""}
```

`creds/` is git-ignored — real keys never enter the repo.

## Quality gates

```bash
scripts/check.sh          # fast: ruff check + format, the default pytest run
scripts/check.sh --full   # + mypy, vulture, slow tests, integration (fake mode, no network), duplicate-code
```

Run the fast gate as you work; `--full` must pass before a PR is ready (the
pre-push hook and CI run it). The rules for agents and humans alike, test policy
included, are in [AGENTS.md](AGENTS.md).

The test tree, for orientation:

- `tests/` root and `tests/golden/` — the default run: behaviour at the seams a
  production job uses, CLI `--help` snapshots and repo-wide invariants
  (design tokens, imports, the dashboard's archive lock)
- `tests/integration/` — `confer → meditate → prophecize` and the model
  live-path checks on cached fixtures with every external API stubbed; serial
  (`-n0`), since it rewrites shared config files
- `tests/diagnostics/` — dev-only research and sweep tooling; CI runs it
  (`poetry run pytest -m diagnostics`)

Tests over about a second carry `@pytest.mark.slow` and run only in `--full`.

When you name test files by hand, give them in sorted order. pytest drops
`tests/golden/conftest.py`'s fixtures ("fixture not found") when the list goes
from `tests/golden/` to another folder and back; a directory or the default run
never hits this.

A `DeprecationWarning` or `FutureWarning` raised from a `sportstradamus` module
fails the test that reaches it (`filterwarnings` in `pyproject.toml`). Fix the
call; the listed exceptions each wait on a named upgrade.

CI holds none of the gitignored data, so some tests skip there and run on a box
that has it. `tests/ci_skips.txt` lists them. A CI run fails on a skip that is
not listed and on a listed test that ran: change the list in the commit that
changes what skips.

### Mutation runs

`mutmut` changes the code one operator at a time and reruns the tests that
cover it; a change no test notices is a gap. It is a tool for a session on one
module's tests, not a gate. `[tool.mutmut]` in `pyproject.toml` points it at the
payout and entry-pricing arithmetic:

```bash
poetry run mutmut run --max-children 4   # about six minutes on this target
poetry run mutmut results                # the survivors
poetry run mutmut show <name>            # one survivor's diff
```

Read the survivors by function. A cluster in one function means a rule nothing
checks: write the test with an expected value worked out apart from the code.
Lone survivors on clip bounds or `<` against `<=` on a continuous draw change
no output and are left. To test another module's tests, change `source_paths`
and the test selection for the session.

If you intentionally change a CLI flag or add a command, regenerate the
affected snapshot and commit the new fixture with your change:

```bash
REGENERATE_SNAPSHOTS=1 poetry run pytest tests/golden/test_cli_help.py
```

## Style

Code conventions live in [docs/STYLE_GUIDE.md](docs/STYLE_GUIDE.md) — read it
once and cite sections by number (`§N`) in reviews. The posture in one line:
**less code, written for a human to maintain** — no wrappers that only forward
a call, no fallbacks for cases that can't happen, no comments that narrate the
code.

Mechanical enforcement (`ruff format` + `ruff check --fix`, line length 100,
Google docstrings) is configured in `pyproject.toml` and runs via the
pre-commit hook, so a hook-clean commit is already format-compliant.

## Dependencies

```bash
poetry add <package>                # runtime dependency
poetry add --group dev <package>    # dev-only
```

PyTorch must stay CPU-only (the `pytorch_cpu` source in `pyproject.toml`). Do
not change the `torch` pin without verifying the new wheel exists in that
source.

## Pull requests

- **Target the `main` branch.**
- Keep PRs small and focused — one fix or feature per PR. Split unrelated
  changes.
- Work on a topic branch; give it a descriptive name.
- The PR checklist mirrors
  [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md): the
  three quality gates pass, the style guide is followed (no new files over
  ~300 lines), snapshots are regenerated if CLI flags changed, and docs are
  updated where behavior changed (one canonical home per fact).
- For substantial changes — a new league, a new distribution family, a
  training-pipeline rework — open an issue first to discuss the approach.

Model-quality claims need evidence: if your change affects trained-model
behavior, include the relevant before/after rows from
`data/training/model_stats.csv` (or a scorecard A/B run) in the PR
description.

## License

Sportstradamus is [MIT-licensed](LICENSE). By contributing, you agree that
your contributions are licensed under the same terms.
