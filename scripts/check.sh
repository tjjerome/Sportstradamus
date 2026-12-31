#!/usr/bin/env bash
# The quality gate, one home for every agent, human, hook and CI.
#   scripts/check.sh         fast: lint, format, the default pytest run (every change)
#   scripts/check.sh --full  + types, dead code, slow tests, integration (fake mode),
#                            duplicate-code (push, CI)
set -euo pipefail
cd "$(dirname "$0")/.."

poetry run ruff check src/ tests/
poetry run ruff format --check src/ tests/
poetry run pytest

if [[ "${1:-}" == "--full" ]]; then
    # Blocking for every module outside pyproject's [[tool.mypy.overrides]] ratchet list.
    poetry run mypy
    # Configured in pyproject's [tool.vulture]; a real use it cannot see is named there.
    poetry run vulture
    poetry run pytest -m slow
    # -n0: the integration suite rewrites shared config files, so it is not xdist-safe.
    env -u SPORTSTRADAMUS_INTEGRATION_REAL_APIS poetry run pytest -m integration -n0
    poetry run pylint --disable=all --enable=duplicate-code src/sportstradamus/
fi
