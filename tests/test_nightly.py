"""Unit tests for the live-metrics aggregator added by Stage 0 deliverable 0.2."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus import nightly, plays
from sportstradamus.blend import live_fit, pillar_scores
from sportstradamus.helpers.io import read_parquet_safe
from sportstradamus.nightly import (
    _MIN_BETS_FOR_PRECISION,
    LIVE_METRICS_COLUMNS,
    LIVE_METRICS_WINDOWS,
    _compute_live_metrics,
    _precompute_calibration,
    _precompute_live_fit,
    _precompute_pillar_scores,
    _precompute_play_record,
    _precompute_realized_by_side,
    _profit_sim_kelly_yield,
    _profit_sim_yield,
    _settled_offers,
    _side_precision,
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
            model_p = float(rng.uniform(0.40, 0.70))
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
                    "Market Projection": line,
                    "Dist": "SkewNormal",
                    "CV": 0.3,
                    "Model Param": line,
                    "Gate": np.nan,
                    "Temperature": 1.0,
                    "Disp Cal": 1.0,
                    "Step": "test",
                    "Model Version": "test",
                    **_build_offer(line, bet, model_p, books_p),
                    "Actual": actual,
                }
            )
    return pd.DataFrame(rows)


def test_compute_live_metrics_schema_and_key_uniqueness():
    history = _build_history_fixture()
    metrics = _compute_live_metrics(history, now=NOW)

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
    metrics = _compute_live_metrics(history, now=NOW)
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
                "Market Projection": line,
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
    metrics = _compute_live_metrics(history, now=NOW)
    row_7d = metrics[(metrics["window_days"] == 7) & (metrics["league"] == "NBA")].iloc[0]
    assert row_7d["n_settled"] == 0
    assert math.isnan(row_7d["book_bss"])
    assert math.isnan(row_7d["profit_sim_yield"])
    assert math.isnan(row_7d["top_decile_mae"])
    row_30d = metrics[(metrics["window_days"] == 30) & (metrics["league"] == "NBA")].iloc[0]
    assert row_30d["n_settled"] == 6


def test_compute_live_metrics_empty_history_returns_empty_schema():
    metrics = _compute_live_metrics(pd.DataFrame(), now=NOW)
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
    metrics = _compute_live_metrics(pd.DataFrame(rows), now=NOW)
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

    settled = _settled_offers(history)
    assert sorted(settled["Player"]) == ["Hit_1", "Hit_2", "Miss"]

    metrics = _compute_live_metrics(history, now=NOW)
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
    metrics = _compute_live_metrics(history, now=NOW)
    nba_30d = metrics[(metrics["league"] == "NBA") & (metrics["window_days"] == 30)].iloc[0]
    wnba_30d = metrics[(metrics["league"] == "WNBA") & (metrics["window_days"] == 30)].iloc[0]
    assert nba_30d["profit_sim_yield"] == pytest.approx(1.0, abs=1e-6)
    assert wnba_30d["profit_sim_yield"] == pytest.approx(-1.0, abs=1e-6)


def test_profit_sim_yield_prices_the_chosen_side():
    # Market Prob is already the bet side's book probability, so an 0.88 Under favourite
    # pays 1 / 0.88 exactly like an 0.88 Over one.
    for bet in ("Under", "Over"):
        row = {
            "Platform": "Underdog",
            "Bet": bet,
            "Result": bet,
            "Hit": 1,
            "Boost": 1.0,
            "Market Prob": 0.88,
        }
        assert math.isclose(_profit_sim_yield(pd.DataFrame([row])), 1 / 0.88 - 1)


def test_profit_sim_yields_skip_unoffered_rows():
    # Boost 0 means the platform never posted that side: not a bet, so in neither sim.
    posted = {
        "Platform": "Underdog",
        "Bet": "Under",
        "Result": "Under",
        "Hit": 1,
        "Boost": 1.0,
        "Market Prob": 0.55,
        "Win Prob": 0.62,
    }
    both = pd.DataFrame([posted, {**posted, "Boost": 0.0}])
    alone = pd.DataFrame([posted])
    assert _profit_sim_yield(alone) == pytest.approx(1 / 0.55 - 1)
    assert _profit_sim_yield(both) == _profit_sim_yield(alone)
    assert _profit_sim_kelly_yield(both) == _profit_sim_kelly_yield(alone)


@pytest.mark.parametrize(
    ("platform", "boost", "fair_payout"),
    [("Sleeper", 1.5, 1 / 0.6), ("Underdog", 1.2, 1.2 / 0.6)],
)
def test_profit_sim_yield_prices_sleeper_at_fair_odds_not_its_payout(platform, boost, fair_payout):
    # Sleeper's Boost is its posted payout: scaling the 1 / 0.6 fair price by it pays 2.5.
    bet = pd.DataFrame(
        [
            {
                "Platform": platform,
                "Bet": "Over",
                "Result": "Over",
                "Hit": 1,
                "Boost": boost,
                "Market Prob": 0.6,
                "Win Prob": 0.7,
            }
        ]
    )
    assert _profit_sim_yield(bet) == pytest.approx(fair_payout - 1)
    # A lone winning Kelly bet returns its decimal odds less the stake.
    assert _profit_sim_kelly_yield(bet) == pytest.approx(fair_payout - 1)


def test_side_precision_reports_hit_rate_per_side():
    """`_side_precision` returns the side-conditional hit rate, NaN when too few bets."""
    # 40 Over bets, 24 hit -> precision_over = 0.60.
    # 40 Under bets, 16 hit -> precision_under = 0.40.
    over_bets = pd.DataFrame(
        {
            "Bet": ["Over"] * 40,
            "Result": (["Over"] * 24) + (["Under"] * 16),
            "Boost": 1.0,
        }
    )
    under_bets = pd.DataFrame(
        {
            "Bet": ["Under"] * 40,
            "Result": (["Under"] * 16) + (["Over"] * 24),
            "Boost": 1.0,
        }
    )
    group = pd.concat([over_bets, under_bets], ignore_index=True)
    assert _side_precision(group, "Over") == pytest.approx(0.60)
    assert _side_precision(group, "Under") == pytest.approx(0.40)


def test_side_precision_returns_nan_when_n_below_threshold():
    """Below `_MIN_BETS_FOR_PRECISION`, return NaN — small-n hit rates are noise."""
    n_small = _MIN_BETS_FOR_PRECISION - 1
    group = pd.DataFrame(
        {
            "Bet": ["Over"] * n_small + ["Under"] * 50,
            "Result": ["Over"] * n_small + ["Under"] * 25 + ["Over"] * 25,
            "Boost": 1.0,
        }
    )
    assert math.isnan(_side_precision(group, "Over"))
    assert _side_precision(group, "Under") == pytest.approx(0.50)


def test_side_precision_excludes_unposted_rows():
    # Unposted Unders (Boost 0) hit ~83% in history; counting them would mask Under failures.
    def _unders(n_posted: int, n_unposted_hits: int = 10) -> pd.DataFrame:
        hits = n_posted // 2
        return pd.DataFrame(
            {
                "Bet": "Under",
                "Result": ["Under"] * hits
                + ["Over"] * (n_posted - hits)
                + ["Under"] * n_unposted_hits,
                "Boost": [1.0] * n_posted + [0.0] * n_unposted_hits,
            }
        )

    assert _side_precision(_unders(_MIN_BETS_FOR_PRECISION), "Under") == pytest.approx(0.5)
    assert math.isnan(_side_precision(_unders(_MIN_BETS_FOR_PRECISION - 1), "Under"))


def test_compute_live_metrics_populates_precision_columns():
    """`_compute_live_metrics` plumbs precision_{over,under}_live through to the parquet schema."""
    # 120 rows/cell with random 50/50 sides yields ~60 per side — comfortably
    # above _MIN_BETS_FOR_PRECISION (30) so both sides report a finite value.
    history = _build_history_fixture(n_per_cell=120)
    metrics = _compute_live_metrics(history, now=NOW)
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
    _precompute_realized_by_side(_build_history_fixture(now=datetime.now()))
    ledger = pd.read_parquet(path)
    assert list(ledger.columns) == REALIZED_BY_SIDE_COLS
    assert not ledger.empty


@pytest.mark.slow
def test_precompute_play_record_writes_the_money_table(tmp_path, monkeypatch):
    path = tmp_path / "play_record.parquet"
    monkeypatch.setattr(nightly, "PLAY_RECORD_PATH", path)
    # Dated off the wall clock: the table covers the trailing window of today.
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    history = _build_history_fixture().assign(
        Date=yesterday, Opponent="AWAY", **{"Payout Over": 1.83, "Payout Under": 1.83}
    )

    _precompute_play_record(history)

    record = pd.read_parquet(path)
    assert list(record.columns) == plays.PLAY_RECORD_COLS
    every_side = record.set_index(["play", "league", "kind"]).loc[("all", "all", "all")]
    assert every_side["n"] == 2 * len(settled_offers(history))
    assert every_side["last_date"] == yesterday


class _EmptyLadder:
    """An archive whose ladder holds no quote: every offer reads class C."""

    def get_ladder_rungs(self, league, market, date, entities, *, exclude_books=(), at=None):
        return pd.DataFrame(columns=["entity", "book", "line", "p_over", "observed_at"])


def _even_pick_history(now: datetime) -> pd.DataFrame:
    """The history fixture as even picks a scoring run posted, dated off the wall clock.

    The fit reads the trailing window of today.
    """
    return _build_history_fixture(now=now, n_per_cell=300).assign(
        **{
            "Market Level": "player",
            "Payout Over": 1.83,
            "Payout Under": 1.83,
            "Scored At": pd.Timestamp(now),
            "Quote Observed At": pd.NaT,
            "Sim Prob": np.nan,
        }
    )


@pytest.mark.slow
@pytest.mark.usefixtures("blank_consensus")
def test_precompute_live_fit_stamps_history_then_writes_the_fit_table(tmp_path, monkeypatch):
    path = tmp_path / "live_fit.parquet"
    written = []
    monkeypatch.setattr(nightly, "LIVE_FIT_PATH", path)
    monkeypatch.setattr(nightly, "Archive", _EmptyLadder)
    monkeypatch.setattr(nightly, "write_history", written.append)
    history = _even_pick_history(datetime.now())

    _precompute_live_fit(history, {})

    [stamped] = written
    assert stamped["Book Class"].eq("C").all()
    table = pd.read_parquet(path)
    assert list(table.columns) == live_fit.FIT_COLS
    assert table[["league", "kind", "book_class"]].to_numpy().tolist() == [
        [league, "underdog_even", "C"] for league in ("NBA", "NFL", "WNBA")
    ]
    assert table["n_legs"].sum() == len(settled_offers(stamped))
    assert table["w_model_change"].isna().all()


@pytest.mark.slow
@pytest.mark.usefixtures("blank_consensus")
def test_precompute_live_fit_fills_the_simulations_price_over_the_fits_window(
    tmp_path, monkeypatch
):
    written, asked = [], []

    def fill_history(history, stats, archive, since):
        asked.append((history["Book Class"].eq("C").all(), stats, archive, since))
        return history.assign(**{"Sim Prob": 0.6})

    monkeypatch.setattr(nightly, "LIVE_FIT_PATH", tmp_path / "live_fit.parquet")
    monkeypatch.setattr(nightly, "Archive", _EmptyLadder)
    monkeypatch.setattr(nightly, "write_history", written.append)
    monkeypatch.setattr(nightly.simulation, "fill_history", fill_history)
    stats = {"NFL": "the league's stats"}

    _precompute_live_fit(_even_pick_history(datetime.now()), stats)

    # The simulation fills the history the books' price is already on.
    [(book_filled, given, archive, since)] = asked
    assert book_filled and given is stats and isinstance(archive, _EmptyLadder)
    window = pd.Timedelta(days=live_fit.FIT_WINDOW_DAYS)
    assert since == pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - window
    [stamped] = written
    assert stamped["Sim Prob"].eq(0.6).all()


@pytest.mark.slow
@pytest.mark.usefixtures("blank_consensus")
def test_precompute_live_fit_fits_the_registered_model_changes(tmp_path, monkeypatch):
    path = tmp_path / "live_fit.parquet"
    now = datetime.now()
    change = {"league": "NBA", "date": (now - timedelta(days=10)).strftime("%Y-%m-%d"), "note": ""}
    monkeypatch.setattr(nightly, "LIVE_FIT_PATH", path)
    monkeypatch.setattr(nightly, "Archive", _EmptyLadder)
    monkeypatch.setattr(nightly, "write_history", lambda history: None)
    monkeypatch.setattr(nightly, "model_changes", [change])

    _precompute_live_fit(_even_pick_history(now), {})

    earned = pd.read_parquet(path).set_index("league")["w_model_change"]
    assert np.isfinite(earned["NBA"])
    assert earned[["NFL", "WNBA"]].isna().all()


@pytest.mark.slow
@pytest.mark.usefixtures("blank_consensus")
def test_precompute_live_fit_hands_back_the_settled_window_it_fitted_on(tmp_path, monkeypatch):
    path = tmp_path / "live_fit.parquet"
    now = datetime.now()
    history = _even_pick_history(now)
    stale = (now - timedelta(days=live_fit.FIT_WINDOW_DAYS + 1)).strftime("%Y-%m-%d")
    history.loc[history.index[:60], "Date"] = stale
    monkeypatch.setattr(nightly, "LIVE_FIT_PATH", path)
    monkeypatch.setattr(nightly, "Archive", _EmptyLadder)
    monkeypatch.setattr(nightly, "write_history", lambda history: None)

    recent = _precompute_live_fit(history, {})

    # The window the fit read, cut from the history the books' price was filled into.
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
        ("stale", "stale", today - pd.Timedelta(days=100), 15, "Over", "win"),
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
                "Game ID": game,
                "Game Option ID": option,
                "Game Market": "total",
                "Game Window": "full",
                "Game Outcome": "over",
                "Game Tie": "push",
                "Game Quote At": day + pd.Timedelta(hours=hour),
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

    monkeypatch.setattr(nightly, "Archive", _EmptyLadder)
    monkeypatch.setattr(nightly.book_stamp, "fill_history", lambda history, *_: history)
    monkeypatch.setattr(nightly.simulation, "fill_history", lambda history, *_: history)
    monkeypatch.setattr(nightly.simulation, "game_day", lambda _: today)
    monkeypatch.setattr(nightly, "write_history", lambda _: None)
    monkeypatch.setattr(nightly, "_atomic_write_parquet", lambda *_: None)
    monkeypatch.setattr(live_fit, "fit", fit)

    diagnostics = _precompute_live_fit(pd.DataFrame(rows), {})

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

    _precompute_pillar_scores(window)

    scores, bins = pd.read_parquet(scores_path), pd.read_parquet(bins_path)
    assert list(scores.columns) == pillar_scores.SCORE_COLS
    assert list(bins.columns) == pillar_scores.CALIBRATION_COLS
    assert set(scores["pillar"]) == set(bins["pillar"]) == set(pillar_scores.PILLARS)
    # Seeded: a rerun on the same window prints the same bounds.
    seeded = np.random.default_rng(nightly._PILLAR_SCORES_SEED)
    pd.testing.assert_frame_equal(scores, pillar_scores.scores(window, seeded))
    pd.testing.assert_frame_equal(bins, pillar_scores.calibration(window))


def test_precompute_pillar_scores_writes_empty_tables_for_a_window_with_no_settled_side(
    tmp_path, monkeypatch
):
    scores_path = tmp_path / "pillar_scores.parquet"
    bins_path = tmp_path / "pillar_calibration.parquet"
    monkeypatch.setattr(nightly, "PILLAR_SCORES_PATH", scores_path)
    monkeypatch.setattr(nightly, "PILLAR_CALIBRATION_PATH", bins_path)

    _precompute_pillar_scores(_priced_window().iloc[:0])

    scores, bins = read_parquet_safe(scores_path), read_parquet_safe(bins_path)
    assert scores.empty
    assert list(scores.columns) == pillar_scores.SCORE_COLS
    assert bins.empty
    assert list(bins.columns) == pillar_scores.CALIBRATION_COLS


def test_reflect_grades_the_pillars_after_the_simulations_steps_on_the_fits_window(monkeypatch):
    history, stats = pd.DataFrame({"League": ["NFL"]}), {"NFL": "the league's stats"}
    window = pd.DataFrame({"League": ["NFL"], "Hit": [True]})
    for step in (
        "_resolve_parlays",
        "_resolve_user_slips",
        "_resolve_ledger",
        "_write_resolve_meta",
        "_atomic_write_parquet",
        "_warn_calibration_divergence",
        "_precompute_realized_by_side",
        "_precompute_live_gap",
        "_precompute_profit_sim",
        "_precompute_calibration",
        "_precompute_play_record",
        "_refit_book_consensus",
        "run_upkeep",
    ):
        monkeypatch.setattr(nightly, step, MagicMock(return_value=0))
    monkeypatch.setattr(nightly, "_load_league_stats", lambda stages, league, skip_update: stats)
    monkeypatch.setattr(nightly, "_grade_history", lambda stats: (history, 0))
    monkeypatch.setattr(nightly, "_close_history", lambda history: history)
    monkeypatch.setattr(nightly, "_compute_live_metrics", lambda history: pd.DataFrame())
    monkeypatch.setattr(nightly, "fold_overlay", lambda: {"pairs": 0, "rakes": 0})
    monkeypatch.setattr(nightly, "Archive", lambda: "the archive")
    steps = MagicMock()
    steps.fit.return_value = window
    monkeypatch.setattr(nightly.simulation, "update", steps.store)
    monkeypatch.setattr(nightly, "_precompute_live_fit", steps.fit)
    monkeypatch.setattr(nightly.pair_links, "update", steps.links)
    monkeypatch.setattr(nightly.monitor, "replay_finished", steps.replay)
    monkeypatch.setattr(nightly.simulation, "refit_due", steps.refit)
    monkeypatch.setattr(nightly.simulation, "prewarm", steps.prewarm)
    monkeypatch.setattr(nightly, "_precompute_pillar_scores", steps.scores)
    steps.health.return_value = "Simulation health: NFL ok"
    monkeypatch.setattr(nightly.health, "check", steps.health)

    result = CliRunner().invoke(nightly.run)

    assert result.exit_code == 0, result.output
    # Newest last: a failure in the scorecard costs the night no other output.
    ran = ["store", "fit", "links", "replay", "refit", "prewarm", "scores", "health"]
    assert [step[0] for step in steps.mock_calls] == ran
    steps.scores.assert_called_once_with(window)


def test_precompute_calibration_writes_the_realized_summary(tmp_path, monkeypatch):
    path = tmp_path / "calibration_summary.parquet"
    monkeypatch.setattr(nightly, "CALIBRATION_SUMMARY_PATH", path)
    _precompute_calibration(_build_history_fixture())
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
    monkeypatch.setattr(nightly, "Archive", _EmptyLadder)
    monkeypatch.setattr(nightly.book_consensus, "refit", refit)

    nightly._refit_book_consensus({"NHL": "the league's stats"})

    assert asked == [{"NHL": "the league's stats"}]
    assert json.loads(path.read_text()) == refitted
