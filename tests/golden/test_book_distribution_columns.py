"""Every scored record carries the books' distribution behind its ``Market EV``.

``Book Base Mean``, ``Book Param``, ``Book Skew`` and ``Book Gate`` are what the scoring run read
the books' over-probability with: the mean ``get_odds`` took, before any gate or display rescale;
the family's shape where a fit set it, NaN for the ``cv`` default; SkewNormal's skew; and the gate
it passed. So a record's columns alone re-read its ``Market EV`` exactly. A row no book quoted
carries none of the four. A component sum's row and a sportsbook-rung row read no single family:
their mean stands in, with no shape. Recording them moves no number the pipeline already made.
"""

from __future__ import annotations

import datetime
import importlib
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import config, get_odds
from sportstradamus.helpers.training_quotes import (
    AUTHENTIC,
    COMBO_SUM_SOURCE,
    ArchivedBookQuote,
    TrainingQuote,
)
from sportstradamus.model import book_quotes, feature_log, offer_records

mp = importlib.import_module("sportstradamus.model.model_prob")

_LEAGUE, _MARKET, _DATE = "NBA", "TESTMKT", "2026-10-04"
_OBSERVED_AT = datetime.datetime(2026, 10, 4, 12, 0, 0)
_BOOK_COLUMNS = ["Book Base Mean", "Book Param", "Book Skew", "Book Gate"]
# The get_odds keyword each family's fitted shape goes to.
_SHAPE_KEYWORD = {"NegBin": "r", "ZINB": "r", "DPO": "phi", "SkewNormal": "sigma"}
_SKEWNORMAL_SHAPE = {"a": 1.3, "b": 1.1, "skew_c": 0.6, "skew_d": -0.1, "n_bins": 9}
_COUNT_SHAPE = {"a": 0.8, "b": 1.1}
_ZERO_RATE = 0.3

_PLAYERS = ["Player A", "Player B", "Player C"]
_MODEL_MEAN = np.array([0.8, 1.6, 1.0])
# (under-probability, line) per quoted player; Player C has no quote.
_QUOTES = {"Player A": (0.55, 1.5), "Player B": (0.45, 2.5)}
_OFFERS = [
    ("Player A", 1.5),
    ("Player A", 2.5),
    ("Player B", 2.5),
    ("Player C", 0.5),
    ("Player C", 1.0),
]
# Only the keys model_prob reads: the booster is stood in for by _booster.
_FILEDICT = {
    "weight": 0.6,
    "temperature": 1.0,
    "dispersion_cal": 1.0,
    "skew_cal": 0.0,
    "shape_ceiling": None,
    "normalized": False,
    "offset_meta": None,
    "target_normalization": "ratio_meanyr",
    "posthoc": "none",
    "posthoc_blob": None,
    "pit_recal_blob": None,
    "model_version": "20260901.none.abc123",
}


class _StubArchive:
    """The book cohort each quoted player's two sportsbooks agree on, and the league totals."""

    default_totals = {_LEAGUE: 220.0}

    def get_training_quote_inputs(self, league, market, date, entities, at=None, levelled=False):
        books = ("fanduel", "draftkings")
        return {
            player: (
                [ArchivedBookQuote(book, None, *_QUOTES[player], _OBSERVED_AT) for book in books],
                _QUOTES[player][1],
            )
            if player in _QUOTES
            else ([], None)
            for player in entities
        }


def _booster(dist):
    """Stand in for the booster's raw parameters, keeping ``_build_prob_params``' category cast."""

    def predict(_filedict, _market, _stat_data, player_stats, *_args):
        for column in ("Home", "Player position"):
            player_stats[column] = player_stats[column].astype("category")
        if dist == "SkewNormal":
            raw = {"loc": [1.1, 0.9, 1.0], "scale": [0.6, 0.5, 0.5], "alpha": [0.8, -0.5, 0.2]}
        elif dist == "DPO":
            raw = {"mu": _MODEL_MEAN, "phi": 0.8}
        else:
            raw = {"total_count": 3.0, "probs": _MODEL_MEAN / (3.0 + _MODEL_MEAN)}
            if dist == "ZINB":
                raw["gate"] = 0.25
        return pd.DataFrame(raw, index=player_stats.index)

    return predict


def _patch_cell(monkeypatch, dist, book_shape):
    """Give the test cell a family and a fitted book shape (``None`` is unfitted)."""
    monkeypatch.setitem(config.stat_dist[_LEAGUE], _MARKET, dist)
    monkeypatch.setitem(config.stat_meta[_LEAGUE], _MARKET, {"book_shape": book_shape})


def _offer(player, line):
    return {
        "Player": player,
        "League": _LEAGUE,
        "Team": "LAL",
        "Opponent": "BOS",
        "Date": _DATE,
        "Market": _MARKET,
        "Market Level": "player",
        "Line": line,
        "Boost": 1.0,
        "Boost_Over": 1.0,
        "Boost_Under": 1.0,
    }


def _serve(monkeypatch, tmp_path, dist, cv, *, step=1, zero_rate=None, book_shape=None):
    """Score ``_OFFERS`` through the real ``model_prob``; return its records."""
    pickle_path = tmp_path / "NBA_TESTMKT.mdl"
    with open(pickle_path, "wb") as outfile:
        pickle.dump(_FILEDICT | {"distribution": dist, "cv": cv, "step": step}, outfile)
    monkeypatch.setattr(feature_log, "FEATURE_LOG_DIR", tmp_path / "feature_log")
    monkeypatch.setattr(mp, "model_pickle_path", lambda _league, _market: str(pickle_path))
    monkeypatch.setattr(mp, "_build_prob_params", _booster(dist))
    monkeypatch.setattr(mp, "stat_zi", {_LEAGUE: {_MARKET: zero_rate}} if zero_rate else {})
    monkeypatch.setattr(book_quotes, "archive", _StubArchive())
    monkeypatch.setattr(offer_records, "archive", _StubArchive())
    _patch_cell(monkeypatch, dist, book_shape)
    player_stats = pd.DataFrame(
        {
            "Avg5": [1.0, 2.0, 1.2],
            "MeanYr": [0.9, 1.7, 1.1],
            "Home": [True, False, True],
            "Player position": [5.0, 4.0, 3.0],
            "Defense avg": [0.1, -0.2, 0.0],
        },
        index=_PLAYERS,
    )
    records = mp.model_prob(
        [_offer(player, line) for player, line in _OFFERS],
        _LEAGUE,
        _MARKET,
        "Underdog",
        SimpleNamespace(league=_LEAGUE),
        player_stats,
    )
    return pd.DataFrame(records)


def _reread(record: dict) -> float:
    """The books' over-probability at the record's line, from its four book columns alone."""
    shape = {}
    if not pd.isna(record["Book Param"]):
        shape[_SHAPE_KEYWORD[record["Dist"]]] = record["Book Param"]
    if not pd.isna(record["Book Skew"]):
        shape["skew_alpha"] = record["Book Skew"]
    gate = None if pd.isna(record["Book Gate"]) else record["Book Gate"]
    under = get_odds(
        record["Line"],
        record["Book Base Mean"],
        record["Dist"],
        record["CV"],
        step=record["Step"],
        gate=gate,
        **shape,
    )
    return 1 - under


def _side(record: dict, over: float) -> float:
    """``over`` as the record's chosen side, flipped the way ``finalize_records`` flips it."""
    return over if record["Bet"] == "Over" else 1 - over


@pytest.mark.parametrize(
    ("dist", "cv", "step", "zero_rate", "book_shape"),
    [
        ("NegBin", 1.0, 1, None, None),
        ("NegBin", 0.5, 1, None, _COUNT_SHAPE),
        ("ZINB", 0.5, 1, _ZERO_RATE, None),
        ("DPO", 0.5, 1, None, _COUNT_SHAPE),
        ("SkewNormal", 0.5, 0.5, None, None),
        ("SkewNormal", 0.5, 0.5, 0.2, _SKEWNORMAL_SHAPE),
    ],
)
def test_a_served_record_rereads_its_market_ev_from_its_book_columns(
    monkeypatch, tmp_path, dist, cv, step, zero_rate, book_shape
):
    served = _serve(
        monkeypatch, tmp_path, dist, cv, step=step, zero_rate=zero_rate, book_shape=book_shape
    )

    quoted = served.loc[~served["Market Prob Implied"]].to_dict("records")
    assert {record["Player"] for record in quoted} == set(_QUOTES)
    for record in quoted:
        assert _side(record, _reread(record)) == record["Market Prob"]
        if dist == "SkewNormal":
            sigma, skew = config.book_skewnormal_shape(
                _LEAGUE, _MARKET, record["Book Base Mean"], cv
            )
            assert (record["Book Param"], record["Book Skew"]) == (float(sigma), float(skew))
        else:
            # The served read of a count family prices off cv, fitted or not.
            assert np.isnan(record["Book Param"]) and np.isnan(record["Book Skew"])
        if dist == "ZINB":
            assert record["Book Gate"] == _ZERO_RATE
            # Market Projection folds the zero rate in; the base mean the read took does not.
            gated = (1 - record["Book Gate"]) * record["Book Base Mean"]
            assert record["Market Projection"] == gated
        else:
            assert np.isnan(record["Book Gate"])
            assert record["Market Projection"] == record["Book Base Mean"]

    unquoted = served.loc[served["Market Prob Implied"]]
    assert set(unquoted["Player"]) == {"Player C"}
    assert unquoted[_BOOK_COLUMNS].isna().all(axis=None)


def test_the_recorded_book_gate_moves_no_served_number(monkeypatch, tmp_path):
    """A zero-inflated cell's blend reads its book gate from ``Book Gate``: the same either way."""
    recorded = _serve(monkeypatch, tmp_path, "ZINB", 0.5, zero_rate=_ZERO_RATE)
    read = offer_records.book_over_prob

    def read_without_the_gate(offer_df, *args):
        over = read(offer_df, *args)
        offer_df.drop(columns="Book Gate", inplace=True)
        return over

    monkeypatch.setattr(mp, "book_over_prob", read_without_the_gate)
    unrecorded = _serve(monkeypatch, tmp_path, "ZINB", 0.5, zero_rate=_ZERO_RATE)

    columns = recorded.columns.difference(_BOOK_COLUMNS)
    pd.testing.assert_frame_equal(recorded[columns], unrecorded[columns], check_exact=True)
    assert unrecorded["Book Gate"].isna().all()


def _quote(line, over, ev, source="book_direct", under_prob_at=None):
    return TrainingQuote(
        line=line,
        over_probability=over,
        ev=ev,
        source=source,
        authenticity=AUTHENTIC,
        synthetic_reason=None,
        observed_at=_OBSERVED_AT,
        book_count=2,
        books=("draftkings", "fanduel"),
        sum_sd=None if under_prob_at is None else 1.0,
        under_prob_at=under_prob_at,
    )


@pytest.mark.parametrize(
    ("dist", "cv", "step", "book_shape"),
    [
        ("NegBin", 0.5, 1, None),
        ("NegBin", 0.5, 1, _COUNT_SHAPE),
        ("ZINB", 0.5, 1, _COUNT_SHAPE),
        ("DPO", 0.5, 1, None),
        ("DPO", 0.5, 1, _COUNT_SHAPE),
        ("SkewNormal", 0.2, 0.5, None),
        ("SkewNormal", 0.2, 0.5, _SKEWNORMAL_SHAPE),
    ],
)
def test_the_fallback_read_records_the_shape_it_priced_every_line_with(
    monkeypatch, dist, cv, step, book_shape
):
    """Exact against the read's own batch: a Double Poisson grid spans every row it prices."""
    _patch_cell(monkeypatch, dist, book_shape)

    def sum_cdf(line):
        return min(line / 6.0, 1.0)

    quotes = {
        "Player A": _quote(1.5, 0.45, 1.4),
        "Player B": _quote(4.5, 0.6, 4.9),
        # Each prices off a component sum's CDF: no single family to record. The book quote
        # re-tailed with the sum's shape still inverts a fitted shape for its mean.
        "Player C": _quote(2.5, 0.5, 2.6, COMBO_SUM_SOURCE, sum_cdf),
        "Player D": _quote(3.5, 0.5, 3.4, under_prob_at=sum_cdf),
    }
    offer_df = pd.DataFrame(
        {"Line": [1.5, 2.5, 4.5, 3.5, 2.5, 3.5]},
        index=pd.Index(["Player A", "Player A", "Player B", "Player B", "Player C", "Player D"]),
    )

    book_quotes.price_offers_at_quotes(offer_df, quotes, _LEAGUE, _MARKET, dist, cv, step)

    single = ~offer_df.index.isin(["Player C", "Player D"])
    read = offer_df.loc[single]
    shape = {}
    if read["Book Param"].notna().all():
        shape[_SHAPE_KEYWORD[dist]] = read["Book Param"].to_numpy()
    if read["Book Skew"].notna().all():
        shape["skew_alpha"] = read["Book Skew"].to_numpy()
    reread = 1 - get_odds(
        read["Line"].to_numpy(), read["Book Base Mean"].to_numpy(), dist, cv=cv, step=step, **shape
    )
    np.testing.assert_array_equal(reread, read["Market EV"].to_numpy())
    np.testing.assert_array_equal(read["Book Base Mean"], read["Market Projection"])
    fitted = dist == "SkewNormal" or book_shape is not None
    assert read["Book Param"].notna().all() == fitted
    assert read["Book Skew"].notna().all() == (dist == "SkewNormal")

    combo = offer_df.loc[~single]
    np.testing.assert_array_equal(combo["Book Base Mean"], combo["Market Projection"])
    assert combo.loc["Player C", "Book Base Mean"] == quotes["Player C"].ev
    assert combo[["Book Param", "Book Skew"]].isna().all(axis=None)


class _Stats:
    league = _LEAGUE

    def get_stats(self, market, offers, date):
        return pd.DataFrame()


def test_a_fallback_record_keeps_the_mean_it_read_before_the_zero_rate_rescale(monkeypatch):
    _patch_cell(monkeypatch, "ZINB", _COUNT_SHAPE)
    monkeypatch.setattr(mp, "stat_dist", {_LEAGUE: {_MARKET: "ZINB"}})
    monkeypatch.setattr(mp, "stat_cv", {_LEAGUE: {_MARKET: 0.5}})
    monkeypatch.setattr(config, "stat_zi", {_LEAGUE: {_MARKET: _ZERO_RATE}})
    monkeypatch.setattr(book_quotes, "archive", _StubArchive())
    monkeypatch.setattr(offer_records, "archive", _StubArchive())

    served = mp.book_fallback_prob(
        [_offer(player, line) for player, line in _OFFERS],
        _LEAGUE,
        _MARKET,
        "Underdog",
        _Stats(),
        datetime.date.fromisoformat(_DATE),
    )

    assert {record["Player"] for record in served} == set(_QUOTES)
    for record in served:
        # The read is ungated; the record's Projection carries the cell's zero rate.
        assert np.isnan(record["Book Gate"]) and record["Hist Gate"] == _ZERO_RATE
        assert record["Market Projection"] == (1 - _ZERO_RATE) * record["Book Base Mean"]
        assert not np.isnan(record["Book Param"]) and np.isnan(record["Book Skew"])
        assert _side(record, _reread(record)) == record["Market Prob"]


class _Ladder:
    def __init__(self, rungs):
        self.rungs = pd.DataFrame(
            rungs, columns=["entity", "book", "line", "p_over", "observed_at"]
        )

    def get_ladder_rungs(self, league, market, date, entities, *, exclude_books=(), at=None):
        return self.rungs[self.rungs["entity"].isin(entities)]


def test_a_rung_row_stands_its_mean_in_with_no_shape(monkeypatch):
    """The rungs' price is no single family's: the leg's mean stands in at the cv default."""
    polled = pd.Timestamp("2026-10-04 15:00")
    ladder = [("a", book, 2.5, p, polled) for book, p in (("fanduel", 0.6), ("draftkings", 0.5))]
    ladder += [("b", book, 2.5, 0.4, polled) for book in ("fanduel", "draftkings")]
    monkeypatch.setattr(book_quotes, "archive", _Ladder(ladder))
    _patch_cell(monkeypatch, "SkewNormal", _SKEWNORMAL_SHAPE)
    offer_df = pd.DataFrame(
        {
            "Player": ["a", "a", "b"],
            "Line": [2.5, 3.5, 2.5],
            "Projection": [2.4, 2.4, 1.0],
            # b has no quote of his own; the rungs price him anyway.
            "Market Projection": [2.0, 2.0, np.nan],
        }
    )
    offer_df["Market EV"] = offer_records.book_over_prob(
        offer_df, "SkewNormal", 0.6, 0.5, None, _LEAGUE, _MARKET
    )
    quote_read = offer_df.loc[1, _BOOK_COLUMNS[:3]].copy()

    dates = {"a": _DATE, "b": _DATE}
    assert (
        book_quotes.apply_rung_book_leg(offer_df, _LEAGUE, _MARKET, "SkewNormal", 0.6, 0.0, dates)
        == 2
    )

    rung = offer_df.loc[[0, 2]]
    np.testing.assert_array_equal(rung["Book Base Mean"], rung["Market Projection"])
    assert rung[["Book Param", "Book Skew"]].isna().all(axis=None)
    stand_in = [
        _reread(record | {"Dist": "SkewNormal", "CV": 0.6, "Step": 0.5, "Book Gate": np.nan})
        for record in rung.to_dict("records")
    ]
    np.testing.assert_allclose(stand_in, rung["Market EV"], atol=1e-6)
    pd.testing.assert_series_equal(offer_df.loc[1, _BOOK_COLUMNS[:3]], quote_read)


def test_a_hurdle_rung_row_records_the_gate_it_solved(monkeypatch):
    ladder = [("a", book, 0.5, 0.42, None) for book in ("fanduel", "draftkings")]
    monkeypatch.setattr(book_quotes, "archive", _Ladder(ladder))
    offer_df = pd.DataFrame(
        {
            "Player": ["a", "a"],
            "Line": [0.5, 1.5],
            "Projection": [0.9, 0.9],
            "Market Projection": [0.8, 0.8],
        }
    )
    offer_df["Market EV"] = offer_records.book_over_prob(
        offer_df, "ZINB", 0.8, 1, _ZERO_RATE, _LEAGUE, _MARKET
    )

    book_quotes.apply_rung_book_leg(
        offer_df, _LEAGUE, _MARKET, "ZINB", 0.8, _ZERO_RATE, {"a": _DATE}
    )

    hurdle, quoted = offer_df.loc[0].to_dict(), offer_df.loc[1].to_dict()
    assert hurdle["Book Base Mean"] == 0.9 and hurdle["Book Gate"] != _ZERO_RATE
    assert np.isnan(hurdle["Book Param"]) and np.isnan(hurdle["Book Skew"])
    stand_in = _reread(hurdle | {"Dist": "ZINB", "CV": 0.8, "Step": 1})
    assert stand_in == pytest.approx(hurdle["Market EV"], abs=1e-12)
    assert (quoted["Book Base Mean"], quoted["Book Gate"]) == (0.8, _ZERO_RATE)
