"""Unit tests for the live-metrics aggregator added by Stage 0 deliverable 0.2."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import nightly, plays
from sportstradamus.blend import live_fit, pillar_scores
from sportstradamus.consensus import game_line_spread
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE, io
from sportstradamus.helpers.io import read_parquet_safe
from sportstradamus.nightly import (
    LIVE_METRICS_COLUMNS,
    LIVE_METRICS_WINDOWS,
    MIN_BETS_FOR_PRECISION,
    compute_live_metrics,
    precompute_calibration,
    precompute_live_fit,
    precompute_pillar_scores,
    precompute_play_record,
    precompute_realized_by_side,
)
from sportstradamus.realized import REALIZED_BY_SIDE_COLS, settled_offers

NOW = datetime(2026, 5, 20, 12, 0, 0)


def _build_offer(line: float, bet: str, model_p: float, books_p: float) -> dict:
    """Return the offer-level columns for one flat history row (closing trio unfilled)."""
    return {
        "Line": line,
        "Boost": 1.0,
        "Platform": "Underdog",
        "Bet": bet,
        "Win Prob": model_p,
        "Market Prob": books_p,
        "Close Market Prob": float("nan"),
        "Market CLV": float("nan"),
        "Model CLV": float("nan"),
        "Alt Line": False,
        "Market Level": "player",
        "Market Projection": line,
        "Model Version": "test",
        "Payout Over": UNDERDOG_BOOST_BASELINE,
        "Payout Under": UNDERDOG_BOOST_BASELINE,
    }


def _build_history_fixture(now: datetime = NOW, n_per_cell: int = 18) -> pd.DataFrame:
    """3 leagues x 2 markets, ~n_per_cell rows spread over 40 days."""
    rng = np.random.default_rng(2026)
    rows = []
    leagues_markets = [
        ("NBA", "PTS"),
        ("NBA", "REB"),
        ("WNBA", "PTS"),
        ("WNBA", "REB"),
        ("NFL", "rushing_yards"),
        ("NFL", "passing_yards"),
    ]
    for idx in range(n_per_cell):
        for league, market in leagues_markets:
            day_offset = rng.integers(0, 40)
            date = (now - timedelta(days=int(day_offset))).strftime("%Y-%m-%d")
            line = float(rng.uniform(5.0, 25.0))
            bet = rng.choice(["Over", "Under"])
            model_p = float(rng.uniform(0.50, 0.70))
            books_p = float(rng.uniform(0.45, 0.55))
            actual = float(rng.normal(line, line * 0.2))
            rows.append(
                {
                    "Player": f"Player_{league}_{idx}",
                    "League": league,
                    "Team": "HOME",
                    "Date": date,
                    "Market": market,
                    "Projection": line,
                    "Dist": "SkewNormal",
                    "CV": 0.3,
                    "Model Param": line,
                    "Gate": np.nan,
                    "Temperature": 1.0,
                    "Disp Cal": 1.0,
                    "Step": "test",
                    **_build_offer(line, bet, model_p, books_p),
                    "Actual": actual,
                }
            )
    return pd.DataFrame(rows)


def test_compute_live_metrics_schema_and_key_uniqueness():
    history = _build_history_fixture()
    metrics = compute_live_metrics(history, now=NOW)

    assert list(metrics.columns) == list(LIVE_METRICS_COLUMNS)
    assert set(metrics["window_days"].unique()) == set(LIVE_METRICS_WINDOWS)
    key_cols = ["league", "market", "computed_at", "window_days"]
    assert not metrics.duplicated(subset=key_cols).any()
    assert metrics["window_days"].dtype.kind == "i"
    assert metrics["n_settled"].dtype.kind == "i"
    assert metrics["book_bss"].dtype.kind == "f"
    assert metrics["empirical_over_rate"].dtype.kind == "f"
    assert metrics["predicted_over_rate"].dtype.kind == "f"
    assert metrics["top_decile_mae"].dtype.kind == "f"
    assert metrics["profit_sim_yield"].dtype.kind == "f"
    assert (metrics["computed_at"] == pd.Timestamp(NOW)).all()


def test_compute_live_metrics_includes_all_six_cells_in_30d_window():
    history = _build_history_fixture()
    metrics = compute_live_metrics(history, now=NOW)
    cells_30d = metrics.loc[metrics["window_days"] == 30, ["league", "market"]]
    assert len(cells_30d.drop_duplicates()) == 6


def test_compute_live_metrics_handles_empty_window():
    """Cells with no settled rows in the 7d window still appear with n_settled=0."""
    rng = np.random.default_rng(42)
    rows = []
    # Place every offer 20–30 days back so the 7d window is empty but 30d isn't.
    for idx in range(6):
        date = (NOW - timedelta(days=20 + idx)).strftime("%Y-%m-%d")
        line = 10.0
        rows.append(
            {
                "Player": f"Player_{idx}",
                "League": "NBA",
                "Team": "HOME",
                "Date": date,
                "Market": "PTS",
                "Projection": line,
                "Dist": "SkewNormal",
                "CV": 0.3,
                "Model Param": line,
                "Gate": np.nan,
                "Temperature": 1.0,
                "Disp Cal": 1.0,
                "Step": "test",
                **_build_offer(line, "Over", 0.55, 0.50),
                "Actual": float(rng.normal(line, 2.0)),
            }
        )
    history = pd.DataFrame(rows)
    metrics = compute_live_metrics(history, now=NOW)
    row_7d = metrics[(metrics["window_days"] == 7) & (metrics["league"] == "NBA")].iloc[0]
    assert row_7d["n_settled"] == 0
    assert math.isnan(row_7d["book_bss"])
    assert math.isnan(row_7d["profit_sim_yield"])
    assert math.isnan(row_7d["top_decile_mae"])
    row_30d = metrics[(metrics["window_days"] == 30) & (metrics["league"] == "NBA")].iloc[0]
    assert row_30d["n_settled"] == 6


def test_compute_live_metrics_empty_history_returns_empty_schema():
    metrics = compute_live_metrics(pd.DataFrame(), now=NOW)
    assert metrics.empty
    assert list(metrics.columns) == list(LIVE_METRICS_COLUMNS)


def test_compute_live_metrics_no_settled_returns_empty():
    """Every row unresolved (Actual=NaN) → no cells eligible for either window."""
    rows = []
    for idx in range(5):
        rows.append(
            {
                "Player": f"P_{idx}",
                "League": "NBA",
                "Date": NOW.strftime("%Y-%m-%d"),
                "Market": "PTS",
                **_build_offer(10.0, "Over", 0.55, 0.50),
                "Actual": np.nan,
            }
        )
    metrics = compute_live_metrics(pd.DataFrame(rows), now=NOW)
    assert metrics.empty
    assert list(metrics.columns) == list(LIVE_METRICS_COLUMNS)


def test_settled_offers_excludes_legacy_and_push_rows():
    """Legacy NaN-Line rows and pushes never reach the live metrics.

    ~13k pre-flat-schema history rows have Actual filled but Line/Bet/Win Prob
    NaN — their Over/Under outcome is underivable, so counting them deflates
    both over rates and NaN-poisons the Kelly sim. Pushes (Actual == Line) are
    voided by the platforms, so counting them as unders/losses is the same bias.
    """
    date = NOW.strftime("%Y-%m-%d")

    def _row(player, actual, line, bet, model_p, books_p):
        return {
            "Player": player,
            "League": "NBA",
            "Date": date,
            "Market": "PTS",
            "Projection": 10.0,
            **_build_offer(line, bet, model_p, books_p),
            "Actual": actual,
        }

    history = pd.DataFrame(
        [
            _row("Hit_1", 12.0, 10.0, "Over", 0.60, 0.50),
            _row("Hit_2", 12.0, 10.0, "Over", 0.60, 0.50),
            _row("Miss", 8.0, 10.0, "Over", 0.60, 0.50),
            _row("Push", 10.0, 10.0, "Over", 0.60, 0.50),
            _row("Legacy", 22.0, np.nan, np.nan, np.nan, np.nan),
        ]
    )

    metrics = compute_live_metrics(history, now=NOW)
    row_30d = metrics[metrics["window_days"] == 30].iloc[0]
    assert row_30d["n_settled"] == 3
    # 2 Overs of 3 decided; a leaked push or legacy row would give 2/4 or 2/5.
    assert row_30d["empirical_over_rate"] == pytest.approx(2 / 3)
    # All 3 decided bets are Over; a leaked legacy row (Bet NaN) would give 3/4.
    assert row_30d["predicted_over_rate"] == pytest.approx(1.0)
    # Fair-odds 2.0 payout, 2 wins on 3 flat stakes; a push-as-loss would give 0.
    assert row_30d["profit_sim_yield"] == pytest.approx(1 / 3)
    # A leaked NaN Win Prob row would NaN the whole cell's Kelly yield.
    assert row_30d["profit_sim_kelly_yield"] == pytest.approx(1 / 3)


def test_live_metrics_count_a_prop_once_at_the_line_it_last_held():
    """Gate 2 counts the offers Receipts counts: a line the app moved off is not a second bet."""
    now = datetime(2026, 12, 20, 12)
    day = {"Date": "2026-12-18", "Game Market": None, "Game ID": None, "Game Option ID": None}
    moved = [
        _settled_bet("Over", "Over", Line=line, **day, **{"Scored At": pd.Timestamp(scored)})
        for line, scored in [(9.0, "2026-12-18 15:00"), (11.0, "2026-12-18 21:00")]
    ]
    # A game line no model priced is an offer Receipts prices and no measure of the model.
    unpriced = {"Player": "NYK", "Market Level": "game", "Win Prob": np.nan, "Line": 220.5}
    option = {"Game Market": "total", "Game ID": "g", "Game Option ID": "o"}
    history = pd.DataFrame([*moved, moved[1] | unpriced | option | {"Game Result": "win"}])

    metrics = compute_live_metrics(history, now=now)

    cell = metrics[metrics["window_days"] == 30].iloc[0]
    assert cell["n_settled"] == 1
    assert cell["profit_sim_kelly_yield"] == pytest.approx(1.0)


def test_compute_live_metrics_profit_sim_yield_signs():
    """All-winning bets at 50% odds → ~100% yield; all-losing → -100%."""
    rng = np.random.default_rng(7)
    win_rows, lose_rows = [], []
    for idx in range(15):
        date = (NOW - timedelta(days=int(rng.integers(0, 5)))).strftime("%Y-%m-%d")
        line = 10.0
        win_rows.append(
            {
                "Player": f"W_{idx}",
                "League": "NBA",
                "Date": date,
                "Market": "PTS",
                "Projection": line,
                **_build_offer(line, "Over", 0.60, 0.50),
                "Actual": line + 2.0,
            }
        )
        lose_rows.append(
            {
                "Player": f"L_{idx}",
                "League": "WNBA",
                "Date": date,
                "Market": "PTS",
                "Projection": line,
                **_build_offer(line, "Over", 0.60, 0.50),
                "Actual": line - 2.0,
            }
        )
    history = pd.DataFrame(win_rows + lose_rows)
    metrics = compute_live_metrics(history, now=NOW)
    nba_30d = metrics[(metrics["league"] == "NBA") & (metrics["window_days"] == 30)].iloc[0]
    wnba_30d = metrics[(metrics["league"] == "WNBA") & (metrics["window_days"] == 30)].iloc[0]
    assert nba_30d["profit_sim_yield"] == pytest.approx(1.0, abs=1e-6)
    assert wnba_30d["profit_sim_yield"] == pytest.approx(-1.0, abs=1e-6)


def test_grading_turns_stored_unsold_rows_to_the_side_the_app_sold(tmp_path, monkeypatch):
    def row(player, **fields):
        return {
            "Player": player,
            "League": "NBA",
            "Date": "2026-12-01",
            "Market": "PTS",
            "Market Level": "player",
            "Line": 24.5,
            "Platform": "Underdog",
            "Bet": "Under",
            "Boost": 0.0,
            "Win Prob": 0.8,
            "Market Prob": 0.75,
            "Book Prob": np.nan,
            "Sim Prob": 0.7,
            "Model EV": 0.0,
            "Kelly": 0.0,
            # The fit prices no side the app does not sell.
            "Fit Prob": np.nan,
            "Fit Prob Low": np.nan,
            "EV": np.nan,
            "Payout Over": 2.0,
            "Payout Under": 0.0,
            "Actual": np.nan,
        } | fields

    stored = pd.DataFrame(
        [
            row("sold", Bet="Over", Boost=1.0, **{"Payout Over": 1.83, "Payout Under": 1.83}),
            row("turned"),
            # Scored before both payouts were stored: nothing says what the other side paid.
            row("no payout", **{"Payout Over": np.nan, "Payout Under": np.nan}),
            row("game", **{"Market Level": "game", "Game Market": "total", "Bet": "Over"}),
        ]
    )
    path = tmp_path / "history.parquet"
    stored.to_parquet(path)
    monkeypatch.setattr(io, "HISTORY_PATH", path)
    monkeypatch.setattr(nightly, "HISTORY_PATH", path)
    monkeypatch.setattr(nightly, "resolve_history", lambda history, stats: history)

    history, _ = nightly.grade_history({})

    by_player = history.set_index("Player")
    assert list(by_player.index) == ["sold", "turned", "game"]
    turned = by_player.loc["turned"]
    assert turned["Bet"] == "Over"
    assert turned["Boost"] == pytest.approx(2.0 / UNDERDOG_BOOST_BASELINE)
    assert turned[["Win Prob", "Market Prob", "Sim Prob"]].tolist() == pytest.approx(
        [0.2, 0.25, 0.3]
    )
    assert np.isnan(turned["Book Prob"])
    assert turned["Model EV"] == pytest.approx(0.4)
    assert turned["Kelly"] == pytest.approx(-0.6)
    # The file as it stood is kept beside it.
    kept = pd.read_parquet(tmp_path / "history.pre_sold_sides.parquet").set_index("Player")
    assert list(kept.index) == ["sold", "turned", "no payout", "game"]
    untouched = ["sold", "game"]
    pd.testing.assert_frame_equal(by_player.loc[untouched, kept.columns], kept.loc[untouched])


def test_the_gated_offers_are_graded_in_their_own_file(tmp_path, monkeypatch):
    path = tmp_path / "gated_offers.parquet"
    monkeypatch.setattr(nightly, "GATED_OFFERS_PATH", path)
    monkeypatch.setattr(io, "HISTORY_PATH", tmp_path / "history.parquet")
    gamelog = pd.DataFrame({"PLAYER_NAME": ["A"], "GAME_DATE": ["2026-12-01"], "PTS": [31.0]})
    stats = {
        "NBA": SimpleNamespace(
            gamelog=gamelog, log_strings={"player": "PLAYER_NAME", "date": "GAME_DATE"}
        )
    }
    # Until a run's gate has dropped an offer there is no file.
    nightly.grade_gated_offers(stats)
    assert not path.exists()

    offer = {"League": "NBA", "Player": "A", "Market": "PTS", "Date": "2026-12-01", "Line": 24.5}
    io.write_history(pd.DataFrame([offer | {"Actual": np.nan}]), path)
    nightly.grade_gated_offers(stats)

    assert io.read_history(path)["Actual"].tolist() == [31.0]
    assert not (tmp_path / "history.parquet").exists()


def _settled_bet(bet: str, result: str, **offer) -> dict:
    """An NBA PTS history row dated ``NOW``: ``bet`` on a 10.0 line that came in ``result``."""
    return {
        "Player": "P",
        "League": "NBA",
        "Date": NOW.strftime("%Y-%m-%d"),
        "Market": "PTS",
        "Projection": 10.0,
        **_build_offer(10.0, bet, 0.6, 0.5),
        **offer,
        "Actual": 12.0 if result == "Over" else 8.0,
    }


def _cell_metrics(rows: list[dict]) -> pd.Series:
    """The 30-day live-metrics row of one (league, market) cell, each row its own player's."""
    history = pd.DataFrame(rows).assign(Player=[f"P{i}" for i in range(len(rows))])
    metrics = compute_live_metrics(history, now=NOW)
    ((_, cell),) = metrics[metrics["window_days"] == 30].iterrows()
    return cell


def test_profit_sim_yield_prices_the_chosen_side():
    # Market Prob is already the bet side's book probability, so an 0.88 Under favourite
    # pays 1 / 0.88 exactly like an 0.88 Over one.
    for bet in ("Under", "Over"):
        cell = _cell_metrics([_settled_bet(bet, bet, **{"Market Prob": 0.88})])
        assert math.isclose(cell["profit_sim_yield"], 1 / 0.88 - 1)


def test_profit_sim_yields_skip_unoffered_rows():
    # Boost 0 means the platform never posted that side: not a bet, so in neither sim.
    posted = _settled_bet("Under", "Under", **{"Market Prob": 0.55, "Win Prob": 0.62})
    both = _cell_metrics([posted, {**posted, "Boost": 0.0}])
    alone = _cell_metrics([posted])
    assert both["n_settled"] == 1
    assert alone["profit_sim_yield"] == pytest.approx(1 / 0.55 - 1)
    assert both["profit_sim_yield"] == alone["profit_sim_yield"]
    assert both["profit_sim_kelly_yield"] == alone["profit_sim_kelly_yield"]


@pytest.mark.parametrize(
    ("platform", "boost", "fair_payout"),
    [("Sleeper", 1.5, 1 / 0.6), ("Underdog", 1.2, 1.2 / 0.6)],
)
def test_profit_sim_yield_prices_sleeper_at_fair_odds_not_its_payout(platform, boost, fair_payout):
    # Sleeper's Boost is its posted payout: scaling the 1 / 0.6 fair price by it pays 2.5.
    offer = {"Platform": platform, "Boost": boost, "Market Prob": 0.6, "Win Prob": 0.7}
    cell = _cell_metrics([_settled_bet("Over", "Over", **offer)])
    assert cell["profit_sim_yield"] == pytest.approx(fair_payout - 1)
    # A lone winning Kelly bet returns its decimal odds less the stake.
    assert cell["profit_sim_kelly_yield"] == pytest.approx(fair_payout - 1)


def test_side_precision_reports_hit_rate_per_side():
    """Each side's precision is its own bets' hit rate."""
    # 40 Over bets, 24 hit -> precision_over = 0.60.
    # 40 Under bets, 16 hit -> precision_under = 0.40.
    cell = _cell_metrics(
        [_settled_bet("Over", "Over")] * 24
        + [_settled_bet("Over", "Under")] * 16
        + [_settled_bet("Under", "Under")] * 16
        + [_settled_bet("Under", "Over")] * 24
    )
    assert cell["precision_over_live"] == pytest.approx(0.60)
    assert cell["precision_under_live"] == pytest.approx(0.40)


def test_side_precision_returns_nan_when_n_below_threshold():
    """Below `MIN_BETS_FOR_PRECISION`, return NaN — small-n hit rates are noise."""
    n_small = MIN_BETS_FOR_PRECISION - 1
    cell = _cell_metrics(
        [_settled_bet("Over", "Over")] * n_small
        + [_settled_bet("Under", "Under")] * 25
        + [_settled_bet("Under", "Over")] * 25
    )
    assert math.isnan(cell["precision_over_live"])
    assert cell["precision_under_live"] == pytest.approx(0.50)


def test_side_precision_excludes_unposted_rows():
    # Unposted Unders (Boost 0) hit ~83% in history; counting them would mask Under failures.
    def _unders(n_posted: int, n_unposted_hits: int = 10) -> float:
        hits = n_posted // 2
        cell = _cell_metrics(
            [_settled_bet("Under", "Under")] * hits
            + [_settled_bet("Under", "Over")] * (n_posted - hits)
            + [_settled_bet("Under", "Under", Boost=0.0)] * n_unposted_hits
        )
        return cell["precision_under_live"]

    assert _unders(MIN_BETS_FOR_PRECISION) == pytest.approx(0.5)
    assert math.isnan(_unders(MIN_BETS_FOR_PRECISION - 1))


def test_a_sold_side_the_model_read_under_a_half_is_no_bet_of_its_own():
    # The model favoured the unposted Under; the row names the Over its app sold, a long shot.
    picks = [_settled_bet("Over", "Over")] * 20 + [_settled_bet("Over", "Under")] * 20
    long_shot = {"Win Prob": 0.1, "Boost": 6.0, "Payout Over": 10.98, "Payout Under": 0.0}
    long_shots = [_settled_bet("Over", "Under", **long_shot)] * 40

    cell, with_long_shots = _cell_metrics(picks), _cell_metrics(picks + long_shots)

    for measure in ("precision_over_live", "profit_sim_yield", "profit_sim_kelly_yield"):
        assert with_long_shots[measure] == pytest.approx(cell[measure], nan_ok=True)
    # Each long shot is a game the model called Under.
    assert with_long_shots["predicted_over_rate"] == pytest.approx(0.5)


def test_compute_live_metrics_populates_precision_columns():
    """`compute_live_metrics` plumbs precision_{over,under}_live through to the parquet schema."""
    # 120 rows/cell with random 50/50 sides yields ~60 per side — comfortably
    # above MIN_BETS_FOR_PRECISION (30) so both sides report a finite value.
    history = _build_history_fixture(n_per_cell=120)
    metrics = compute_live_metrics(history, now=NOW)
    # 30d window covers the full fixture (rng spans 0-40 days back).
    nba_pts_30d = metrics[
        (metrics["league"] == "NBA") & (metrics["market"] == "PTS") & (metrics["window_days"] == 30)
    ].iloc[0]
    # Both sides should report a finite precision in [0, 1].
    assert 0.0 <= nba_pts_30d["precision_over_live"] <= 1.0
    assert 0.0 <= nba_pts_30d["precision_under_live"] <= 1.0


def test_precompute_realized_by_side_writes_parquet(tmp_path, monkeypatch):
    path = tmp_path / "realized_by_side.parquet"
    monkeypatch.setattr(nightly, "REALIZED_BY_SIDE_PATH", path)
    # Dated off the wall clock: compute_realized_by_side anchors its windows on today.
    precompute_realized_by_side(_build_history_fixture(now=datetime.now()))
    ledger = pd.read_parquet(path)
    assert list(ledger.columns) == REALIZED_BY_SIDE_COLS
    assert not ledger.empty


@pytest.mark.slow
def test_precompute_play_record_writes_the_money_table(tmp_path, monkeypatch):
    path = tmp_path / "play_record.parquet"
    monkeypatch.setattr(nightly, "PLAY_RECORD_PATH", path)
    # Dated off the wall clock: the table covers the trailing window of today.
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    # Rows scored before the EV fit: no price, no pick, and the board named each row's side.
    fitted = ["Offer Fit Prob", "Fit Prob", "Fit Prob Low", "EV", "Fit Median", "Pick", "Board Bet"]
    unpriced = dict.fromkeys(fitted, np.nan) | {"Market Level": "player"}
    history = _build_history_fixture().assign(
        Date=yesterday, Opponent="AWAY", **{"Payout Over": 1.83, "Payout Under": 1.83}, **unpriced
    )

    precompute_play_record(history)

    record = pd.read_parquet(path)
    assert list(record.columns) == plays.PLAY_RECORD_COLS
    every_side = record.set_index(["play", "league", "kind"]).loc[("all", "all", "all")]
    assert every_side["n"] == 2 * len(settled_offers(history))
    assert every_side["last_date"] == yesterday


def _even_pick_history(now: datetime) -> pd.DataFrame:
    """The history fixture as even picks a scoring run posted, dated off the wall clock.

    The fit reads the trailing window of today.
    """
    return _build_history_fixture(now=now - timedelta(days=1), n_per_cell=300).assign(
        **{
            "Market Level": "player",
            "Payout Over": 1.83,
            "Payout Under": 1.83,
            "Book Class": "C",
            "Book Prob": np.nan,
            "Scored At": pd.Timestamp(now),
            "Quote Observed At": pd.NaT,
            "Sim Prob": np.nan,
        }
    )


@pytest.mark.slow
def test_precompute_live_fit_leaves_unpublished_pillars_missing(tmp_path, monkeypatch):
    path = tmp_path / "live_fit.parquet"
    monkeypatch.setattr(nightly, "LIVE_FIT_PATH", path)
    history = _even_pick_history(datetime.now())
    history.loc[0, "Book Class"] = None
    history.loc[1, "Commence"] = history.loc[1, "Scored At"].isoformat()
    original = history.copy()

    recent = precompute_live_fit(history, {})

    pd.testing.assert_frame_equal(history, original)
    assert recent.index.intersection([0, 1]).empty
    table = pd.read_parquet(path)
    assert list(table.columns) == live_fit.FIT_COLS
    assert table[["league", "kind", "book_class"]].to_numpy().tolist() == [
        [league, "underdog_even", "C"] for league in ("NBA", "NFL", "WNBA")
    ]
    assert table["n_legs"].sum() == len(recent)
    assert table[["w_model_change", "w_sim"]].isna().all().all()


@pytest.mark.slow
def test_precompute_live_fit_fits_the_registered_model_changes(tmp_path, monkeypatch):
    path = tmp_path / "live_fit.parquet"
    now = datetime.now()
    change = {"league": "NBA", "date": (now - timedelta(days=10)).strftime("%Y-%m-%d"), "note": ""}
    monkeypatch.setattr(nightly, "LIVE_FIT_PATH", path)
    monkeypatch.setattr(nightly, "write_history", lambda history: None)
    monkeypatch.setattr(nightly, "model_changes", [change])

    precompute_live_fit(_even_pick_history(now), {})

    earned = pd.read_parquet(path).set_index("league")["w_model_change"]
    assert np.isfinite(earned["NBA"])
    assert earned[["NFL", "WNBA"]].isna().all()


@pytest.mark.slow
def test_precompute_live_fit_hands_back_the_settled_window_it_fitted_on(tmp_path, monkeypatch):
    path = tmp_path / "live_fit.parquet"
    now = datetime.now()
    history = _even_pick_history(now)
    stale = (now - timedelta(days=live_fit.FIT_WINDOW_DAYS + 1)).strftime("%Y-%m-%d")
    history.loc[history.index[:60], "Date"] = stale
    monkeypatch.setattr(nightly, "LIVE_FIT_PATH", path)
    monkeypatch.setattr(nightly, "write_history", lambda history: None)
    # The fit's window ends on the game day, a day behind a UTC runner's date until the
    # morning: the day past the window is counted off the same day here.
    monkeypatch.setattr(nightly.simulation, "game_day", lambda _: pd.Timestamp(now).normalize())

    recent = precompute_live_fit(history, {})

    assert recent["Book Class"].eq("C").all()
    assert recent["Date"].gt(stale).all()
    assert len(recent) < len(settled_offers(history))
    assert len(recent) == pd.read_parquet(path)["n_legs"].sum()


def test_precompute_live_fit_gives_pillar_diagnostics_one_pregame_row_per_selection(monkeypatch):
    today = pd.Timestamp("2026-12-16")
    active = today - pd.Timedelta(days=70)
    rows = []
    for option, game, day, hour, result, game_result in (
        ("older", "home-total", active, 14, "Over", "win"),
        ("win", "home-total", active, 15, "Over", "win"),
        ("in-game", "home-total", active, 18, "Over", "win"),
        ("push", "push", active, 15, "Push", "push"),
        ("pending", "pending", active, 15, None, None),
        ("stale", "stale", today - pd.Timedelta(days=366), 15, "Over", "win"),
        ("today", "today", today, 15, None, None),
    ):
        rows.append(
            _build_offer(44.0, "Over", 0.7, 0.55)
            | {
                "Date": day.date().isoformat(),
                "League": "NFL",
                "Market": "game_total",
                "Player": "BUF",
                "Market Level": "game",
                "Model Version": "game-model",
                "Market Projection": 44.0,
                "Scored At": day,
                "Book Class": "C",
                "Game ID": game,
                "Game Option ID": option,
                "Game Market": "total",
                "Game Window": "full",
                "Game Outcome": "over",
                "Game Tie": "push",
                "Game Published At": day + pd.Timedelta(hours=hour),
                "Commence": day + pd.Timedelta(hours=17),
                "Game Result": game_result,
                "Result": result,
            }
        )
    fitted = []

    def fit(offers, **kwargs):
        fitted.append(offers.set_index("Game Option ID"))
        assert kwargs["game_as_of"] == today
        return pd.DataFrame({"n_legs": [1]})

    monkeypatch.setattr(nightly.simulation, "game_day", lambda _: today)
    monkeypatch.setattr(nightly, "write_history", lambda _: None)
    monkeypatch.setattr(nightly, "atomic_write_parquet", lambda *_: None)
    monkeypatch.setattr(live_fit, "fit", fit)

    diagnostics = precompute_live_fit(pd.DataFrame(rows), {})

    [fit_input] = fitted
    assert set(fit_input.index) == {"older", "win", "in-game", "push", "pending"}
    assert pd.isna(fit_input.loc["pending", "Unit"])
    assert fit_input.loc["push", "Unit"] == 0.0
    assert diagnostics["Game Option ID"].tolist() == ["win"]


def _priced_window(n_dates: int = 8) -> pd.DataFrame:
    """Settled even picks of two leagues over ``n_dates`` game dates, every pillar pricing each."""
    rng = np.random.default_rng(2026)
    n_sides = 2 * n_dates
    chances, means = zip(*pillar_scores.PILLARS.values(), strict=True)
    return pd.DataFrame(
        {
            "League": ["NBA", "NHL"] * n_dates,
            "Market": ["PTS", "shots"] * n_dates,
            "Date": [f"2026-11-{day:02d}" for day in range(1, n_dates + 1) for _ in range(2)],
            "Platform": "Underdog",
            "Market Level": "player",
            "Book Class": "A",
            "Payout Over": 1.83,
            "Payout Under": 1.83,
            "Bet": "Over",
            "Hit": rng.random(n_sides) < 0.5,
            "Line": 20.5,
            "Actual": rng.normal(20.5, 4.0, n_sides),
            "Model Version": "v1",
            **{column: rng.uniform(0.3, 0.7, n_sides) for column in chances},
            **{column: rng.normal(20.5, 2.0, n_sides) for column in means},
        }
    )


@pytest.mark.slow
def test_precompute_pillar_scores_writes_the_scorecard_and_its_calibration(tmp_path, monkeypatch):
    scores_path = tmp_path / "pillar_scores.parquet"
    bins_path = tmp_path / "pillar_calibration.parquet"
    monkeypatch.setattr(nightly, "PILLAR_SCORES_PATH", scores_path)
    monkeypatch.setattr(nightly, "PILLAR_CALIBRATION_PATH", bins_path)
    window = _priced_window()

    precompute_pillar_scores(window)

    scores, bins = pd.read_parquet(scores_path), pd.read_parquet(bins_path)
    assert list(scores.columns) == pillar_scores.SCORE_COLS
    assert list(bins.columns) == pillar_scores.CALIBRATION_COLS
    assert set(scores["pillar"]) == set(bins["pillar"]) == set(pillar_scores.PILLARS)
    # The stage's fixed seed: a rerun on the same window prints the same bounds.
    seeded = np.random.default_rng(0)
    pd.testing.assert_frame_equal(scores, pillar_scores.scores(window, seeded))
    pd.testing.assert_frame_equal(bins, pillar_scores.calibration(window))


def test_precompute_pillar_scores_writes_empty_tables_for_a_window_with_no_settled_side(
    tmp_path, monkeypatch
):
    scores_path = tmp_path / "pillar_scores.parquet"
    bins_path = tmp_path / "pillar_calibration.parquet"
    monkeypatch.setattr(nightly, "PILLAR_SCORES_PATH", scores_path)
    monkeypatch.setattr(nightly, "PILLAR_CALIBRATION_PATH", bins_path)

    precompute_pillar_scores(_priced_window().iloc[:0])

    scores, bins = read_parquet_safe(scores_path), read_parquet_safe(bins_path)
    assert scores.empty
    assert list(scores.columns) == pillar_scores.SCORE_COLS
    assert bins.empty
    assert list(bins.columns) == pillar_scores.CALIBRATION_COLS


def test_precompute_calibration_writes_the_realized_summary(tmp_path, monkeypatch):
    path = tmp_path / "calibration_summary.parquet"
    monkeypatch.setattr(nightly, "CALIBRATION_SUMMARY_PATH", path)
    precompute_calibration(_build_history_fixture())
    summary = pd.read_parquet(path)
    assert set(summary["Cohort"]) == {"posted", "recommended"}


def test_refit_book_consensus_writes_the_tables_the_scoring_run_reads(tmp_path, monkeypatch):
    path = tmp_path / "book_consensus.json"
    refitted = {
        "fitted": {"NHL": {"from": "2026-08-30", "through": "2026-11-28", "lines": 9}},
        "leagues": {"NHL": {"book": {"other": [0.25, 0.0]}, "market": {}}},
    }
    asked = []

    def refit(archive, stats):
        asked.append(stats)
        return refitted

    monkeypatch.setattr(nightly, "BOOK_CONSENSUS_PATH", path)
    monkeypatch.setattr(nightly.book_consensus, "refit", refit)

    nightly.refit_book_consensus({"NHL": "the league's stats"})

    assert asked == [{"NHL": "the league's stats"}]
    assert json.loads(path.read_text()) == refitted


def test_refit_game_line_spread_measures_results_about_the_lines_confer_will_read(
    tmp_path, monkeypatch
):
    """Three lined games, one no book quoted and one older than the window."""
    path = tmp_path / "game_line_spread.json"
    monkeypatch.setattr(nightly, "GAME_LINE_SPREAD_PATH", path)
    monkeypatch.setattr(game_line_spread, "GAME_LINE_SPREAD_PATH", path)
    days = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2021-12-04"]
    # Home and away score over their own lines of 112 and 108; the fourth game's are the default.
    errors = [(10, 2), (0, 0), (-10, -2), (90, 0), (90, 0)]
    sides = pd.DataFrame(
        [
            {"game": n, "day": day, "team": team, "home": home, "totals": line, "pts": line + miss}
            for n, (day, misses) in enumerate(zip(days, errors, strict=True))
            for team, home, line, miss in (
                ("LAL", True, 111.667 if n == 3 else 112, misses[0]),
                ("BOS", False, 111.667 if n == 3 else 108, misses[1]),
            )
        ]
    )
    keys = {"game": "game", "date": "day", "team": "team", "home": "home", "score": "pts"}
    stats = SimpleNamespace(
        log_strings=keys,
        # One row a player: both of a team's hold its line.
        # A log joined to a season fetched without ``home`` carries the flag as an object.
        gamelog=pd.concat([sides.drop(columns="pts")] * 2, ignore_index=True).astype(
            {"home": object}
        ),
        teamlog=sides[["day", "team", "pts"]],
    )
    thin = SimpleNamespace(log_strings=keys, gamelog=stats.gamelog[:2], teamlog=stats.teamlog[:2])
    monkeypatch.setattr(game_line_spread, "MIN_GAMES", 3)
    committed = game_line_spread.stored()

    nightly.refit_game_line_spread({"NBA": stats, "NHL": thin})

    game_line_spread.spreads.cache_clear()
    fitted = game_line_spread.spreads()
    game_line_spread.spreads.cache_clear()
    assert fitted["NBA"] == {"total": 12.0, "margin": 8.0}
    # A league with too few games, or none loaded, keeps the spreads it had.
    assert fitted == committed | {"NBA": fitted["NBA"]}


def test_grading_moves_settled_and_stale_slips_to_the_archive_and_keeps_a_slip_locked_mid_run(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(io, "USER_SLIPS_PATH", tmp_path / "user_slips.parquet")
    monkeypatch.setattr(io, "USER_SLIPS_SETTLED_PATH", tmp_path / "user_slips_settled.parquet")
    today = datetime.now().date()

    def slip(slip_id, days_ago):
        leg_date = (today - timedelta(days=days_ago)).isoformat()
        return {"slip_id": slip_id, "status": "pending", "legs": [{"date": leg_date}]}

    io.write_user_slips(pd.DataFrame([slip("settled", 1), slip("pending", 0), slip("stale", 10)]))

    def grade(row, stats, settled):
        # The dashboard's "Lock it in" lands while the night is grading.
        io.upsert_user_slip(slip("locked mid-run", 0))
        return {"status": "won", "payout_realized": 3.0} if row["slip_id"] == "settled" else None

    monkeypatch.setattr(nightly, "_grade_slip", grade)

    assert nightly.resolve_user_slips({}, history_only=False) == (1, 2)

    archive = io.read_settled_slips().set_index("slip_id")["status"].to_dict()
    assert archive == {"settled": "won", "stale": "void"}
    assert sorted(io.read_user_slips()["slip_id"]) == ["locked mid-run", "pending"]
