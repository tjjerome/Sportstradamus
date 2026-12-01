"""Repo-wide pytest collection config."""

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
