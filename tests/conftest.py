"""Repo-wide pytest collection config."""

import os

# Before lightgbm or torch loads: xdist already runs one worker per core, so each worker's
# OpenMP pool oversubscribes the CPU (one small LightGBM fit went from 0.08 s to 93 s).
os.environ.setdefault("OMP_NUM_THREADS", "1")

import collections
from pathlib import Path

import pytest

from sportstradamus.consensus import book_consensus

# The consensus table that weighs every quote alike: a line prices at the plain mean of its
# quotes.
BLANK_CONSENSUS = {"book": {"other": [0.0, 0.0]}, "market": {}}

# CI holds none of the gitignored data, so the tests that skip there are exactly the ones that
# need it. One id a line, as pytest prints it.
CI_SKIPS = set(Path(__file__).with_name("ci_skips.txt").read_text().splitlines())
_skip_drift: list[str] = []


@pytest.fixture
def blank_consensus(monkeypatch) -> None:
    """Every league prices its books with ``BLANK_CONSENSUS``.

    A test that stamps book prices takes it, so a re-fit of the committed table moves none
    of its expected values.
    """
    monkeypatch.setattr(
        book_consensus, "tables", lambda: collections.defaultdict(lambda: BLANK_CONSENSUS)
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark ``tests/integration/`` and ``tests/diagnostics/`` by directory.

    A file there that forgot its ``pytestmark`` would otherwise run in no gate: the default
    run skips the marker and the marker run never selects it.
    """
    for item in items:
        for suite in ("integration", "diagnostics"):
            if suite in item.path.parts:
                item.add_marker(suite)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """In CI, note a test that skipped off the list, or ran while on it."""
    if not os.environ.get("CI"):
        return
    listed = report.nodeid in CI_SKIPS
    # An expected failure also reports as skipped; pytest marks it with ``wasxfail``.
    if report.skipped and not listed and not hasattr(report, "wasxfail"):
        _skip_drift.append(f"skipped, not in tests/ci_skips.txt: {report.nodeid}")
    elif report.when == "call" and report.passed and listed:
        _skip_drift.append(f"ran, still in tests/ci_skips.txt: {report.nodeid}")


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    for line in sorted(_skip_drift):
        terminalreporter.write_line(line, red=True)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """A test that stops running fails the CI run instead of passing as one more skip."""
    if _skip_drift:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
