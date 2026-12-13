"""Repo-wide pytest collection config."""

import os

# Before lightgbm or torch loads: xdist already runs one worker per core, so each worker's
# OpenMP pool oversubscribes the CPU (one small LightGBM fit went from 0.08 s to 93 s).
os.environ.setdefault("OMP_NUM_THREADS", "1")

import collections

import pytest

from sportstradamus.consensus import book_consensus

# The consensus table that weighs every quote alike: a line prices at the plain mean of its
# quotes.
BLANK_CONSENSUS = {"book": {"other": [0.0, 0.0]}, "market": {}}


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
