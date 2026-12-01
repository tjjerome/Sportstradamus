"""The one rule pinned on ``fit_book_weights`` itself: which books it weighs."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from sportstradamus.training.calibration import fit_book_weights


def test_fit_book_weights_gives_a_pickem_platform_no_weight():
    """A platform's column is the entry being graded, not a book to weigh."""
    dates = pd.date_range("2026-05-01", periods=12).strftime("%Y-%m-%d")
    index = pd.MultiIndex.from_product([dates, ["P"]], names=["date", "player"])
    wide = pd.DataFrame({"fanduel": 4.0, "draftkings": 5.0, "Underdog": 9.0}, index=index)
    stats = SimpleNamespace(
        gamelog=pd.DataFrame({"player": "P", "date": dates, "XMKT": 4.0}),
        log_strings={"player": "player", "date": "date"},
    )
    archive = SimpleNamespace(to_pandas=lambda league, market: wide)

    weights = fit_book_weights("WNBA", "XMKT", stats, archive, {})

    assert set(weights) == {"fanduel", "draftkings"}
