"""Rough weather's pull on an NFL game's pass calls: which games count, the fit, and its use."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from sportstradamus.simulation.football import weather
from sportstradamus.stats.weather_features import WEATHER_COLUMNS

# A game in the open air on a fair day, forecast the day before.
FAIR = {
    "weather wind": 6.0,
    "weather temp": 55.0,
    "weather precip": 0.0,
    "weather snow": 0.0,
    "weather lead": 1.0,
    "weather indoor": 0.0,
    "weather retractable": 0.0,
}
ROUGH = {"weather wind": 22.0, "weather precip": 5.0, "weather temp": 20.0}
NONE = dict.fromkeys(weather.TERMS, 0.0)
PULLS = {"level": 0.02, "gale": -0.012, "wet": -0.09, "frost": -0.08}


def forecasts(**games: dict) -> pd.DataFrame:
    """One forecast row per game: ``FAIR`` but for what the game names."""
    rows = {game: FAIR | changed for game, changed in games.items()}
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=list(WEATHER_COLUMNS["NFL"]))
    return frame.astype(float)


def test_wind_counts_past_the_calm_in_bands_and_rain_snow_and_frost_past_their_marks():
    terms = weather.conditions(
        forecasts(
            fair={},
            breeze={"weather wind": 12.4},
            wind={"weather wind": 12.6},
            storm={"weather wind": 23.0},
            drizzle={"weather precip": 1.0},
            rain={"weather precip": 1.2},
            flurry={"weather snow": 0.1},
            snow={"weather snow": 0.2},
            chill={"weather temp": 32.0},
            frost={"weather temp": 31.0},
        )
    )

    assert terms.columns.tolist() == list(weather.TERMS)
    assert terms["gale"].to_dict() == dict.fromkeys(terms.index, 0.0) | {"wind": 5.0, "storm": 15.0}
    assert terms.index[terms["wet"] == 1].tolist() == ["rain", "snow"]
    assert terms.index[terms["frost"] == 1].tolist() == ["frost"]


def test_no_weather_counts_under_a_roof_or_on_a_forecast_made_too_long_before():
    unknown = dict.fromkeys(
        ("weather wind", "weather temp", "weather precip", "weather snow"), np.nan
    )
    terms = weather.conditions(
        forecasts(
            open_air=ROUGH,
            at_the_limit=ROUGH | {"weather lead": weather.MAX_LEAD_DAYS},
            dome=ROUGH | {"weather indoor": 1.0},
            retractable=ROUGH | {"weather retractable": 1.0},
            too_early=ROUGH | {"weather lead": weather.MAX_LEAD_DAYS + 0.1},
            # A game past the forecast's horizon: a row, and no weather on it.
            past_the_horizon=unknown,
            not_forecast=dict.fromkeys(FAIR, np.nan),
        )
    )

    rough = {"gale": 10.0, "wet": 1.0, "frost": 1.0}
    assert terms.loc["open_air"].to_dict() == rough
    assert terms.loc["at_the_limit"].to_dict() == rough
    for sheltered in ("dome", "retractable", "too_early", "past_the_horizon", "not_forecast"):
        assert terms.loc[sheltered].to_dict() == NONE


def team_games(held: pd.DataFrame, level: float, pulls: dict[str, float]) -> pd.DataFrame:
    """Two team rows a game whose dropbacks are just what ``level`` and ``pulls`` foretell."""
    terms = weather.conditions(held)
    shift = level + sum(pulls[term] * terms[term] for term in weather.TERMS)
    rows = []
    for at, game_id in enumerate(held.index):
        for side, (plays, rate) in enumerate(((58.0, 0.55), (71.0, 0.64))):
            # No two games alike, so the fit cannot lean on a tie.
            plays, rate = plays + at % 7, rate + 0.01 * (at % 5)
            rows.append(
                {
                    "game_id": game_id,
                    "team": f"T{side}",
                    "scrimmage plays": plays,
                    "expected dropbacks": plays * rate,
                    "dropbacks": plays * expit(logit(rate) + shift[game_id]),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def seasons() -> pd.DataFrame:
    """Sixty forecast games, most of them fair, with every rough term alone and together."""
    kinds = [
        {},
        {},
        {},
        {"weather wind": 16.0},
        {"weather wind": 21.0, "weather temp": 25.0},
        {"weather precip": 4.0},
        {"weather temp": 28.0, "weather snow": 2.0},
        {"weather wind": 26.0, "weather precip": 3.0},
        # Rough, and none of it counts.
        ROUGH | {"weather indoor": 1.0},
        ROUGH | {"weather retractable": 1.0},
    ]
    return forecasts(**{f"g{at}": kinds[at % len(kinds)] for at in range(60)})


def test_the_fit_reads_each_terms_pull_and_the_level_that_balances_them(seasons):
    truth = {"gale": -0.013, "wet": -0.088, "frost": -0.095}
    # What nflverse expected runs high everywhere: the fit must not read that as weather.
    teams = team_games(seasons, -0.03, truth)

    pulls = weather.fit(teams, seasons)

    assert {term: pulls[term] for term in weather.TERMS} == pytest.approx(truth, abs=1e-4)
    shift = weather.conditions(seasons).reindex(teams["game_id"]).to_numpy() @ list(truth.values())
    balance = -np.average(shift, weights=teams["scrimmage plays"])
    assert balance > 0.01
    assert pulls["level"] == pytest.approx(balance, abs=1e-4)


def test_a_game_with_no_forecast_is_left_out_of_the_fit(seasons):
    truth = {"gale": -0.013, "wet": -0.088, "frost": -0.095}
    teams = team_games(seasons, 0.0, truth)
    unforecast = teams.iloc[:2].assign(game_id="no forecast", dropbacks=3.0)

    pulls = weather.fit(pd.concat([teams, unforecast], ignore_index=True), seasons)

    assert pulls == pytest.approx(weather.fit(teams, seasons), abs=1e-9)


def test_with_no_forecast_stored_the_weather_moves_nothing(seasons):
    teams = team_games(seasons, 0.0, {"gale": -0.013, "wet": -0.088, "frost": -0.095})

    assert weather.fit(teams, seasons.iloc[:0]) == {"level": 0.0} | NONE


@dataclass(frozen=True)
class Calls:
    """The two fields of a game's inputs this file reads."""

    pass_odds: np.ndarray
    pace: np.ndarray


def test_a_games_forecast_moves_both_teams_pass_calls_and_fair_weather_moves_them_by_the_level():
    fair = Calls(np.array([0.9, 1.2]), np.array([1.0, 1.1]))
    held = forecasts(storm={"weather wind": 21.0, "weather precip": 3.0}, calm={})

    stormy = weather.in_weather(fair, held, "storm", PULLS)

    assert stormy.pass_odds == pytest.approx(fair.pass_odds * np.exp(0.02 - 0.012 * 10 - 0.09))
    assert stormy.pace is fair.pace
    for game_id in ("calm", "not forecast"):
        calls = weather.in_weather(fair, held, game_id, PULLS)
        assert calls.pass_odds == pytest.approx(fair.pass_odds * np.exp(0.02))
    assert weather.in_weather(fair, held.iloc[:0], "storm", PULLS).pass_odds == pytest.approx(
        fair.pass_odds * np.exp(0.02)
    )
