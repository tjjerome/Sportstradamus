"""Rough weather's pull on an NFL game's play calls.

Wind, rain or snow, and frost each lower the odds a team calls a pass, beyond what the
situation foretells. That is all of the weather a game's inputs carry: its pull on
completions and on field goals did not hold up on seasons the fit had not seen (2021 to
2026, forward by season).
"""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from sportstradamus.simulation.football.inputs import FootballInputs

# What of a forecast moves a game's calls: its wind past the calm, and whether it is wet,
# and freezing.
TERMS = ("gale", "wet", "frost")
# Mean wind over the game's hours (mph) that moves no call. Pass calls ran level with the
# expected up to it and fell away past it; a pull on every mph of wind held up no better
# than none.
CALM_WIND = 10.0
# Wind is read to the nearest of these (mph), so an hourly forecast's wobble leaves a game's
# inputs, and with them its stored simulation, alone.
WIND_BAND = 5.0
# Rain (mm) and snow (cm) over the game's hours past which a game is wet.
WET_RAIN = 1.0
WET_SNOW = 0.1
# Freezing, in the forecast's Fahrenheit.
FROST = 32.0
# The longest a forecast may be made before kickoff, in days. On 2024 to 2026 the pulls
# foretold pass calls better than none from a forecast one, two and three days out, and no
# better from one four or five days out.
MAX_LEAD_DAYS = 3.0


def conditions(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Each game's ``TERMS`` from its forecast, on ``forecasts``' index.

    All three are 0 under a roof, on a forecast made over ``MAX_LEAD_DAYS`` before kickoff,
    and where there is no forecast. A retractable roof counts as a roof: of the 44 games
    under one that a rough forecast met in 2021 to 2026, 42 were played with it shut.

    Args:
        forecasts: Games' ``stats.weather_features`` columns.
    """
    open_air = (forecasts["weather indoor"] == 0) & (forecasts["weather retractable"] == 0)
    counted = open_air & (forecasts["weather lead"] <= MAX_LEAD_DAYS)
    banded = (forecasts["weather wind"] / WIND_BAND).round() * WIND_BAND
    wet = (forecasts["weather precip"] > WET_RAIN) | (forecasts["weather snow"] > WET_SNOW)
    terms = pd.DataFrame(
        {
            "gale": (banded - CALM_WIND).clip(lower=0.0).fillna(0.0),
            "wet": wet.astype(float),
            "frost": (forecasts["weather temp"] < FROST).astype(float),
        }
    )
    return terms.mul(counted, axis=0)


def fit(teams: pd.DataFrame, forecasts: pd.DataFrame) -> dict[str, float]:
    """The pull of each of ``TERMS`` on the log odds of a pass call, and their ``level``.

    Each team's dropbacks in a game are set beside what nflverse expected of its plays, the
    scale a team's own ``pass_odds`` is read on, over every game with a forecast. ``level``
    is what the pulls took off those games' plays on average, given back: the weather moves
    calls between games, and leaves the league's rate where the play tables have it.

    Args:
        teams: ``History.teams``.
        forecasts: ``stats.weather_features.history_weather``'s frame.

    Returns:
        ``level`` and each of ``TERMS``; all 0 where no game has a forecast.
    """
    held = teams[teams["game_id"].isin(forecasts.index)]
    if held.empty:
        return dict.fromkeys(("level", *TERMS), 0.0)
    terms = conditions(forecasts).reindex(held["game_id"]).to_numpy()
    plays = held["scrimmage plays"].to_numpy()
    passes = held["dropbacks"].to_numpy()
    expected = logit(held["expected dropbacks"].to_numpy() / plays)
    # A free constant beside the terms: nflverse's expected rate runs a little off the
    # league's in any one stretch of seasons, and that is not the weather's doing.
    design = np.column_stack([np.ones(len(held)), terms])

    def missed(pulls: np.ndarray) -> tuple[float, np.ndarray]:
        log_odds = expected + design @ pulls
        loss = plays * np.logaddexp(0.0, log_odds) - passes * log_odds
        return loss.sum(), design.T @ (plays * expit(log_odds) - passes)

    pulls = minimize(missed, np.zeros(design.shape[1]), jac=True, method="BFGS").x[1:]
    level = -np.average(terms @ pulls, weights=plays)
    return {"level": float(level), **dict(zip(TERMS, pulls.tolist(), strict=True))}


def in_weather(
    inputs: FootballInputs, forecasts: pd.DataFrame, game_id: str, pulls: Mapping[str, float]
) -> FootballInputs:
    """``inputs`` with both teams' pass calls moved by the game's forecast.

    Args:
        inputs: The game's inputs before the weather (``inputs.build_inputs``).
        forecasts: Games' ``stats.weather_features`` columns by game id. A game they do not
            hold plays in fair weather.
        game_id: The game.
        pulls: ``fit``'s.
    """
    terms = conditions(forecasts.reindex([game_id])).iloc[0]
    shift = pulls["level"] + sum(pulls[term] * terms[term] for term in TERMS)
    return replace(inputs, pass_odds=inputs.pass_odds * np.exp(shift))
