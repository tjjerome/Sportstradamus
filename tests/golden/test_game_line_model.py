"""Weekly releases from earlier games and one coherent law per market."""

import logging
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.model import game_calibration, game_line_model
from sportstradamus.training import game_line_model as weekly


@pytest.mark.slow
def test_weekly_game_model_replays_once_with_the_preceding_fit(monkeypatch, tmp_path):
    rng = np.random.default_rng(12)
    count = weekly.MIN_GAMES + 3
    dates = pd.date_range("2025-08-01", periods=count)
    games = pd.DataFrame(
        {
            "game_id": [f"g{i}" for i in range(count)],
            "date": dates,
            "home": "NYK",
            "away": "BOS",
            "home_score": rng.integers(90, 141, size=count),
            "away_score": rng.integers(90, 141, size=count),
        }
    )
    stats = SimpleNamespace(league="NBA")
    path = tmp_path / "game.pkl"
    for module in (weekly, game_line_model):
        monkeypatch.setattr(module, "artifact_path", lambda league: path)
        monkeypatch.setattr(module, "completed_games", lambda stats: games)
    monkeypatch.setattr(weekly, "settlement_cutoff", lambda now: dates[-4])
    lines = pd.DataFrame(
        {"total": rng.normal(225, 5, size=count), "margin": rng.normal(3, 3, size=count)}
    )
    lines.loc[count - 1] = np.nan
    monkeypatch.setattr(
        weekly, "game_references", lambda league, games, **kw: lines.loc[games.index]
    )
    monkeypatch.setattr(
        game_line_model, "game_references", lambda league, games, now: lines.tail(3)
    )

    weekly.refit(stats)
    # A release from before the winner's slope was dropped still prices, and reads no slope.
    path.write_bytes(pickle.dumps(pickle.loads(path.read_bytes()) | {"slope": 1.5}))
    fixtures = games.iloc[-3:][game_line_model.GAME_KEYS]
    _, prices = game_line_model.model_distributions(
        stats, fixtures, dates[-3] + pd.Timedelta(hours=12)
    )
    assert list(prices) == list(fixtures.game_id)
    for distribution in prices.values():
        for law in (distribution, *distribution.by_market.values()):
            assert (law.weights >= 0).all() and np.isclose(law.weights.sum(), 1)
            assert (law.scores >= 0).all() and (law.scores[:, 0] != law.scores[:, 1]).all()
        winner = distribution.by_market["moneyline"]
        leads, wins = (x.scores[:, 1] > x.scores[:, 0] for x in (distribution, winner))
        assert winner.weights @ wins == pytest.approx(distribution.weights @ leads)
    first, last = prices[fixtures.game_id.iloc[0]], prices[fixtures.game_id.iloc[-1]]
    assert not np.allclose(
        first.weights @ first.scores,
        first.by_market["spread"].weights @ first.by_market["spread"].scores,
    )
    assert last.by_market["spread"].weights is last.weights

    monkeypatch.setattr(weekly, "settlement_cutoff", lambda now: dates[-2])
    weekly.refit(stats)
    history = pd.read_parquet(path.with_suffix(".parquet"))
    # So does the record that release kept beside it.
    history.assign(log_odds=0.1, won=1.0).to_parquet(path.with_suffix(".parquet"))
    weekly.refit(stats)
    history = pd.read_parquet(path.with_suffix(".parquet"))
    assert list(history.index) == list(fixtures.game_id.iloc[:2])
    np.testing.assert_allclose(history[["ref_total", "ref_margin"]], lines.iloc[-3:-1])


def test_a_league_with_no_game_model_file_says_so_and_prices_nothing(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(
        game_line_model, "artifact_path", lambda league: tmp_path / f"{league}_absent.pkl"
    )

    with caplog.at_level(logging.WARNING, logger="log"):
        priced = game_line_model.model_distributions(SimpleNamespace(league="NHL"), pd.DataFrame())

    assert priced == ("", {})
    assert "NHL: no game-line model file NHL_absent.pkl" in caplog.text


def test_football_percentiles_average_over_discrete_outcomes_and_preserve_probability():
    scores = np.array([[17, 14], [17, 17], [17, 20], [20, 21]])
    weights = np.array([0.2, 0.1, 0.4, 0.3])
    result = game_calibration.percentiles(scores, weights, np.array([17, 20]))
    np.testing.assert_allclose(result, [[0.3, 0.7], [0.6, 1.0]])
    fit = game_calibration.fit_percentiles(np.repeat(result[None], 10, axis=0))
    spread, moneyline = game_calibration.apply_percentiles(scores, weights, *fit)
    for adjusted in (spread, moneyline):
        assert adjusted[2] > weights[2] and np.isclose(adjusted.sum(), 1)
    assert not np.allclose(spread, moneyline)
