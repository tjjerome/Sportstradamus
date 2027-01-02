"""Modal-line cohort book fallback + payout-implied unquoted pricing.

``book_fallback_prob`` must price a model-less leg from the same modal-line cohort
quote the training matrix resolves (``resolve_training_quote`` over
``Archive.get_training_quote_inputs``) — never from a cross-line EV average that a
DFS platform's reposted or discounted line can poison — and must price every
offered line with the exact shape used to invert the quote, so
``decode(invert(p)) == p`` at the quote line. Rows nothing real priced never
serve. ``offer_records.finalize_records`` fills a missing ``Market EV`` with the payout-implied
probability of the chosen side (never a flat 0.5) and drops unquoted
rows whose model probability disagrees with that only-available
price beyond ``UNQUOTED_BOOK_DISAGREEMENT_MAX``.

Every scored record carries the books' distribution behind its ``Market EV``: ``Book Base
Mean``, ``Book Param``, ``Book Skew`` and ``Book Gate`` are what the scoring run read the books'
over-probability with, so a record's columns alone re-read its ``Market EV`` exactly. A row no
book quoted carries none of the four; a component sum's row and a sportsbook-rung row read no
single family: their mean stands in, with no shape.
"""

from __future__ import annotations

import contextlib
import datetime
import importlib
import pickle
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import config, get_odds
from sportstradamus.helpers.archive import Archive
from sportstradamus.helpers.distributions import (
    UNDERDOG_BOOST_BASELINE,
    dfs_boost_probs,
    get_ev,
)
from sportstradamus.helpers.training_quotes import (
    AUTHENTIC,
    COMBO_SUM_SOURCE,
    ArchivedBookQuote,
    TrainingQuote,
)
from sportstradamus.model import book_quotes, feature_log, offer_records
from sportstradamus.stats import combo_quote

mp = importlib.import_module("sportstradamus.model.model_prob")

_LEAGUE = "NBA"
_MARKET = "TESTMKT"
_DATE = "2026-06-03"
_PASS_DATE = datetime.date.fromisoformat(_DATE)
_TS = datetime.datetime(2026, 6, 3, 12, 0, 0)
_ZERO_RATE = 0.3


@pytest.fixture
def archive(tmp_path, monkeypatch):
    db_path = tmp_path / "archive.duckdb"
    monkeypatch.setenv("SPORTSTRADAMUS_ARCHIVE_DB", str(db_path))
    if Archive._instance is not None:
        with contextlib.suppress(Exception):
            Archive._instance._connection.close()
        Archive._instance._initialized = False
    a = Archive()
    monkeypatch.setattr(book_quotes, "archive", a)
    # combo_quote resolves its components through its own module's archive binding.
    monkeypatch.setattr(combo_quote, "archive", a)
    yield a
    with contextlib.suppress(Exception):
        a._connection.close()
    Archive._instance._initialized = False


def _insert_odds(a, entity, book, under, line, ev=None, market=_MARKET):
    a._connection.execute(
        "INSERT INTO odds (league, market, game_date, entity, book, ev, under_prob, line, "
        "observed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [_LEAGUE, market, _DATE, entity, book, ev, under, line, _TS],
    )


def _patch_cell(monkeypatch, dist, cv):
    monkeypatch.setattr(mp, "stat_dist", {_LEAGUE: {_MARKET: dist}})
    monkeypatch.setattr(mp, "stat_cv", {_LEAGUE: {_MARKET: cv}})


class _StubStats:
    league = _LEAGUE

    def get_stats(self, market, offers, date):
        return pd.DataFrame()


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
        "Boost_Over": 1.0,
        "Boost_Under": 1.0,
    }


def test_modal_cohort_prices_all_lines_shape_consistently(archive, monkeypatch):
    """The 2-book 33.5 cohort wins; Sleeper's discounted 24.5 line cannot poison it."""
    _patch_cell(monkeypatch, "SkewNormal", 0.2)
    _insert_odds(archive, "Star Guard", "Sleeper", 0.5, 24.5)
    _insert_odds(archive, "Star Guard", "fanduel", 0.60, 33.5)
    _insert_odds(archive, "Star Guard", "draftkings", 0.70, 33.5)

    records = mp.book_fallback_prob(
        [_offer("Star Guard", 33.5), _offer("Star Guard", 24.5)],
        _LEAGUE,
        _MARKET,
        "Underdog",
        _StubStats(),
        _PASS_DATE,
    )

    by_line = {r["Line"]: r for r in records}
    assert set(by_line) == {33.5, 24.5}
    # Round-trip identity at the modal quote line: the served probability IS the
    # cohort's consensus under-probability, decode(invert(p)) == p.
    at_quote = by_line[33.5]
    assert at_quote["Bet"] == "Under"
    assert at_quote["Win Prob"] == pytest.approx(0.65, abs=1e-6)
    assert at_quote["Market Prob"] == pytest.approx(0.65, abs=1e-6)
    # The discounted alternate line prices off the SAME implied mean and lands far
    # over 50/50 — never at the platform's fake coin flip.
    discounted = by_line[24.5]
    assert discounted["Bet"] == "Over"
    assert discounted["Win Prob"] > 0.7


def _insert_components(a, entity):
    for market, under, line in (("A", 0.55, 14.5), ("B", 0.48, 8.5)):
        _insert_odds(a, entity, "fanduel", under, line, market=market)
        _insert_odds(a, entity, "draftkings", under, line, market=market)


def test_component_sum_serves_an_unquoted_combo(archive, monkeypatch):
    """A combo_props market with no quote of its own serves off its components.

    The composite is unpriced, so the sum is the only honest quote available — and
    it prices every offered line off the kernel's CDF rather than the composite
    cell's generic cv.
    """
    _patch_cell(monkeypatch, "NegBin", 0.5)
    monkeypatch.setitem(book_quotes.combo_props, _MARKET, ["A", "B"])
    _insert_components(archive, "Combo Guy")

    records = mp.book_fallback_prob(
        [_offer("Combo Guy", 25.5)], _LEAGUE, _MARKET, "Underdog", _StubStats(), _PASS_DATE
    )

    assert len(records) == 1
    rec = records[0]
    assert rec["Model Version"] == mp.BOOK_FALLBACK_VERSION
    # Means add regardless of correlation, so the served projection is exactly the two
    # component means -- proof the kernel's mean passed through rather than being
    # re-inverted at the composite line under the composite cell's own family.
    expected = sum(
        get_ev(line, under, 1.0, dist="Gamma") for under, line in ((0.55, 14.5), (0.48, 8.5))
    )
    assert rec["Projection"] == pytest.approx(expected, abs=1e-4)
    assert 0.0 < rec["Market Prob"] < 1.0


def test_fantasy_market_never_serves_combo_fallback(archive, monkeypatch):
    """A market outside combo_props (fantasy scores) gets no combo second pass.

    Fantasy specs carry up to 8 weighted components and remain no-served pending
    their own graded verdict, so the kernel is not offered to them here.
    """
    _patch_cell(monkeypatch, "NegBin", 0.5)
    assert _MARKET not in book_quotes.combo_props
    _insert_components(archive, "Bench Guy")

    records = mp.book_fallback_prob(
        [_offer("Bench Guy", 5.5)], _LEAGUE, _MARKET, "Underdog", _StubStats(), _PASS_DATE
    )

    assert records == []


def test_component_sum_beside_a_fitted_double_poisson_quote_serves_both(archive, monkeypatch):
    """A component sum has no fitted dispersion; batched with a quote that has one, both serve.

    NBA RA, 11-16: in a Double Poisson cell with a fitted book shape, the sum's NaN dispersion
    left the batch's grid no span and the whole market went unscored.
    """
    _patch_cell(monkeypatch, "DPO", 0.5)
    # The fitted dispersion reads helpers.config's own tables, not model_prob's: without these
    # two the direct quote has no phi either, and the test passes without the fix.
    monkeypatch.setitem(config.stat_dist[_LEAGUE], _MARKET, "DPO")
    monkeypatch.setitem(config.stat_meta[_LEAGUE], _MARKET, {"book_shape": {"a": 0.8, "b": 1.1}})
    monkeypatch.setitem(book_quotes.combo_props, _MARKET, ["A", "B"])
    _insert_components(archive, "Combo Guy")
    _insert_odds(archive, "Star Guard", "fanduel", 0.55, 24.5)
    _insert_odds(archive, "Star Guard", "draftkings", 0.55, 24.5)

    records = mp.book_fallback_prob(
        [_offer("Combo Guy", 25.5), _offer("Star Guard", 24.5)],
        _LEAGUE,
        _MARKET,
        "Underdog",
        _StubStats(),
        _PASS_DATE,
    )
    alone = mp.book_fallback_prob(
        [_offer("Combo Guy", 25.5)], _LEAGUE, _MARKET, "Underdog", _StubStats(), _PASS_DATE
    )

    by_player = {r["Player"]: r for r in records}
    assert set(by_player) == {"Combo Guy", "Star Guard"}
    assert by_player["Star Guard"]["Market Prob"] == pytest.approx(0.55, abs=1e-4)
    # The sum prices off its own CDF, whatever shares its batch.
    assert by_player["Combo Guy"]["Market Prob"] == pytest.approx(alone[0]["Market Prob"], abs=1e-9)


class _TotalsOnlyArchive:
    default_totals = {_LEAGUE: 220.0}


def _finalize_input(rows):
    df = pd.DataFrame(rows)
    df["League"] = _LEAGUE
    df["Date"] = _DATE
    df["Team"] = "LAL"
    df["Opponent"] = "BOS"
    df["Market"] = _MARKET
    df["Market Level"] = "player"
    df["Projection"] = 1.2
    df["Market Projection"] = 1.2
    df["Push Prob"] = 0.0
    df["Model Weight"] = 0.0
    for col in ("Quote Source", "Quote Authenticity"):
        df[col] = None
    for col in ("Quote Books", "Quote Line"):
        df[col] = np.nan
    df["Quote Observed At"] = pd.NaT
    return df


def test_unquoted_rows_price_payout_implied_and_phantoms_drop(monkeypatch):
    monkeypatch.setattr(offer_records, "archive", _TotalsOnlyArchive())
    monkeypatch.setattr(offer_records, "gated_records", defaultdict(list))
    decimal = 1.55 * UNDERDOG_BOOST_BASELINE
    rows = [
        # Unquoted boosted over at the payout-implied breakeven; model gap 0.1475
        # sits inside the 0.15 tolerance, so the row survives.
        {
            "Player": "Near Miss",
            "Line": 1.5,
            "Model Over": 0.50,
            "Model Under": 0.50,
            "Market EV": np.nan,
            "Boost_Over": 1.55,
            "Boost_Under": np.nan,
        },
        # Same boost, model 0.55: the gap to ~0.3525 exceeds 0.15 — the +51%-edge
        # phantom class — so the row is dropped.
        {
            "Player": "Phantom",
            "Line": 1.5,
            "Model Over": 0.55,
            "Model Under": 0.45,
            "Market EV": np.nan,
            "Boost_Over": 1.55,
            "Boost_Under": np.nan,
        },
        # Quoted twin of the phantom: a real book probability always keeps the row.
        {
            "Player": "Quoted Twin",
            "Line": 1.5,
            "Model Over": 0.55,
            "Model Under": 0.45,
            "Market EV": 0.62,
            "Boost_Over": 1.55,
            "Boost_Under": np.nan,
        },
        # The app sells only the over, so the side named is the one the cap left the rest.
        {
            "Player": "Past The Cap",
            "Line": 1.5,
            "Model Over": 0.04,
            "Model Under": 0.96,
            "Market EV": 0.2,
            "Boost_Over": 1.55,
            "Boost_Under": np.nan,
        },
    ]

    records = offer_records.finalize_records(
        _finalize_input(rows),
        _LEAGUE,
        "Underdog",
        "NegBin",
        0.5,
        1.0,
        None,
        1.0,
        mp.BOOK_FALLBACK_VERSION,
    )

    by_player = {r["Player"]: r for r in records}
    assert set(by_player) == {"Near Miss", "Quoted Twin", "Past The Cap"}
    # The row dropped is handed on whole, for a file of its own.
    (phantom,) = offer_records.gated_records["Underdog"]
    assert (phantom["Player"], phantom["Win Prob"]) == ("Phantom", 0.55)
    assert phantom.keys() == by_player["Near Miss"].keys()
    # The chance before the cap is kept only where the cap moved it.
    capped = by_player["Past The Cap"]
    assert (capped["Win Prob"], capped["Uncut Win Prob"]) == pytest.approx((0.1, 0.04))
    assert np.isnan(by_player["Near Miss"]["Uncut Win Prob"])
    implied = dfs_boost_probs(decimal, 0)[0]
    assert implied == pytest.approx(1 / decimal)
    assert by_player["Near Miss"]["Market Prob"] == pytest.approx(implied)
    assert by_player["Near Miss"]["Market EV"] == pytest.approx(implied * decimal)
    # A quoted probability is never overwritten by the payout-implied one.
    assert by_player["Quoted Twin"]["Market Prob"] == pytest.approx(0.62)
    assert {player: r["Market Prob Implied"] for player, r in by_player.items()} == {
        "Near Miss": True,
        "Quoted Twin": False,
        "Past The Cap": False,
    }
    # This caller sets none of the model path's decision columns, so they read NaN.
    model_cols = ["Standalone Prob", "Served Skew", "Skew Cal", "Hist Gate"]
    assert pd.DataFrame(records)[model_cols].isna().all(axis=None)


def _model_book_leg(offer_df):
    return book_quotes.book_evs_for_players(
        offer_df,
        _LEAGUE,
        _MARKET,
        "NegBin",
        0.5,
        0.0,
        dict.fromkeys(offer_df.index, _DATE),
        _StubStats(),
        offer_df.index,
    )


def test_model_book_leg_reports_the_quote_behind_each_mean(archive, monkeypatch):
    """Each mean comes back with the quote it was inverted from, aligned with ``players``.

    The DFS-only player's platform self-quote backs nothing, so it reports None and its
    provenance columns read None/NaN/NaT beside the cohort player's real quote.
    """
    _patch_cell(monkeypatch, "NegBin", 0.5)
    _insert_odds(archive, "Bench Guy", "Underdog", 0.675, 1.5, ev=1.17)
    _insert_odds(archive, "Star Guard", "fanduel", 0.60, 33.5)
    _insert_odds(archive, "Star Guard", "draftkings", 0.70, 33.5)

    offer_df = pd.DataFrame([_offer("Bench Guy", 1.5), _offer("Star Guard", 33.5)])
    offer_df.index = offer_df.Player
    evs, _, quotes = _model_book_leg(offer_df)
    frame = pd.DataFrame(index=offer_df.index)
    book_quotes.annotate_quote_provenance(frame, quotes)

    assert np.isnan(evs[0]) and quotes[0] is None
    assert quotes[1].books == ("draftkings", "fanduel")
    assert frame.loc["Star Guard"].to_dict() == {
        "Quote Source": "book_direct",
        "Quote Authenticity": "authentic",
        "Quote Books": 2.0,
        "Quote Line": 33.5,
        "Quote Observed At": pd.Timestamp(_TS),
    }
    assert frame.loc["Bench Guy"].isna().all()
    assert pd.api.types.is_float_dtype(frame["Quote Books"])
    assert pd.api.types.is_datetime64_dtype(frame["Quote Observed At"])


_OBSERVED_AT = datetime.datetime(2026, 10, 4, 12, 0, 0)


_BOOK_COLUMNS = ["Book Base Mean", "Book Param", "Book Skew", "Book Gate"]


# The get_odds keyword each family's fitted shape goes to.
_SHAPE_KEYWORD = {"NegBin": "r", "ZINB": "r", "DPO": "phi", "SkewNormal": "sigma"}


_SKEWNORMAL_SHAPE = {"a": 1.3, "b": 1.1, "skew_c": 0.6, "skew_d": -0.1, "n_bins": 9}


_COUNT_SHAPE = {"a": 0.8, "b": 1.1}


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
    """Stand in for the booster's raw parameters, keeping ``build_prob_params``' category cast."""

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


def _patch_shape(monkeypatch, dist, book_shape):
    """Give the test cell a family and a fitted book shape (``None`` is unfitted)."""
    monkeypatch.setitem(config.stat_dist[_LEAGUE], _MARKET, dist)
    monkeypatch.setitem(config.stat_meta[_LEAGUE], _MARKET, {"book_shape": book_shape})


def _serve(monkeypatch, tmp_path, dist, cv, *, step=1, zero_rate=None, book_shape=None):
    """Score ``_OFFERS`` through the real ``model_prob``; return its records."""
    pickle_path = tmp_path / "NBA_TESTMKT.mdl"
    with open(pickle_path, "wb") as outfile:
        pickle.dump(_FILEDICT | {"distribution": dist, "cv": cv, "step": step}, outfile)
    monkeypatch.setattr(feature_log, "FEATURE_LOG_DIR", tmp_path / "feature_log")
    monkeypatch.setattr(mp, "model_pickle_path", lambda _league, _market: str(pickle_path))
    monkeypatch.setattr(mp, "build_prob_params", _booster(dist))
    monkeypatch.setattr(mp, "stat_zi", {_LEAGUE: {_MARKET: zero_rate}} if zero_rate else {})
    monkeypatch.setattr(book_quotes, "archive", _StubArchive())
    monkeypatch.setattr(offer_records, "archive", _StubArchive())
    _patch_shape(monkeypatch, dist, book_shape)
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


# Unfitted and fitted count reads, a gated one, and a fitted SkewNormal under a zero rate.
_SERVED_CASES = [
    ("NegBin", 1.0, 1, None, None),
    ("NegBin", 0.5, 1, None, _COUNT_SHAPE),
    ("ZINB", 0.5, 1, _ZERO_RATE, None),
    ("SkewNormal", 0.5, 0.5, 0.2, _SKEWNORMAL_SHAPE),
]


def test_a_served_record_rereads_its_market_ev_from_its_book_columns(monkeypatch, tmp_path):
    for dist, cv, step, zero_rate, book_shape in _SERVED_CASES:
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


# Unfitted and fitted reads of each family the batch shapes differently.
_FALLBACK_CASES = [
    ("NegBin", 0.5, 1, _COUNT_SHAPE),
    ("DPO", 0.5, 1, None),
    ("DPO", 0.5, 1, _COUNT_SHAPE),
    ("SkewNormal", 0.2, 0.5, _SKEWNORMAL_SHAPE),
]


def test_the_fallback_read_records_the_shape_it_priced_every_line_with(monkeypatch):
    """Exact against the read's own batch: a Double Poisson grid spans every row it prices."""
    for dist, cv, step, book_shape in _FALLBACK_CASES:
        _patch_shape(monkeypatch, dist, book_shape)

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
            index=pd.Index(
                ["Player A", "Player A", "Player B", "Player B", "Player C", "Player D"]
            ),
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
            read["Line"].to_numpy(),
            read["Book Base Mean"].to_numpy(),
            dist,
            cv=cv,
            step=step,
            **shape,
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

    def test_a_fallback_record_keeps_the_mean_it_read_before_the_zero_rate_rescale(monkeypatch):
        _patch_shape(monkeypatch, "ZINB", _COUNT_SHAPE)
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
            _StubStats(),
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
    _patch_shape(monkeypatch, "SkewNormal", _SKEWNORMAL_SHAPE)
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
