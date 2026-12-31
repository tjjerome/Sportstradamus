"""Pregame corrections fitted on complete scores and applied to linked simulation paths."""

import pickle
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import Booster

from sportstradamus import simulation
from sportstradamus.helpers.io import model_pickle_path
from sportstradamus.model.game_calibration import anchor_score
from sportstradamus.model.game_line_model import completed_games
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import Simulated
from sportstradamus.simulation.score_weights import adjust_bias, adjust_winner, move_score
from sportstradamus.stats.base import Stats
from sportstradamus.stats.game_inputs import game_references, nfl_schedule

# About one month of games per club. Shrink short records toward two neutral games.
FORM_GAMES = {"NBA": 12, "NFL": 4}
FORM_PRIOR = 2
# Ignore stale total errors and cap rest at twice a normal gap between games.
FORM_LIMIT = 30
REST = {"NBA": 2, "NFL": 7}
# Include the prior season's finish in the NFL win record at the start of a new season.
RECENT_DAYS = {"NBA": 90, "NFL": 365}
# The NBA split and both book-conditioned regressions won at half strength.
PARTIAL = 0.5


@dataclass(frozen=True)
class Calibration:
    split: Booster
    conditional: Booster | None
    scoring: np.ndarray
    bias: np.ndarray
    strength: np.ndarray | None
    winner_share: float


@dataclass(frozen=True)
class Forecast:
    calibration: Calibration
    total: float
    margin: float
    move: float
    form: np.ndarray | None
    book_home: float


def artifact_path(league: str) -> Path:
    return model_pickle_path(league, "game-simulation").with_suffix(".pkl")


def split_features(full: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Proxies for pace and competitiveness that exclude the target halftime total."""
    final = full[:, 1] - full[:, 0]
    first = half[:, 1] - half[:, 0]
    return np.column_stack(
        [full.sum(axis=1), final, first, abs(final), abs(first), abs(final - first), first * final]
    )


def conditional_features(
    league: str, full: np.ndarray, half: np.ndarray, total: np.ndarray, margin: np.ndarray
) -> np.ndarray:
    """The NBA lead is learned in both orientations to remove arbitrary sign effects."""
    lead = half[:, 1] - half[:, 0]
    final = full[:, 1] - full[:, 0]
    pace = half.sum(axis=1)
    line, expected, _ = np.broadcast_arrays(total, margin, pace)
    if league == "NFL":
        return np.column_stack(
            [
                line,
                abs(expected),
                pace,
                pace - 0.5 * line,
                abs(lead),
                abs(final),
                abs(final - lead),
                abs(lead - 0.5 * expected),
                np.sign(expected) * lead,
                np.sign(expected) * final,
            ]
        )
    points = full.sum(axis=1)
    return np.vstack(
        [
            np.column_stack(
                [
                    s * final,
                    abs(final),
                    points,
                    pace,
                    pace - 0.5 * points,
                    line,
                    s * expected,
                    abs(expected),
                    s * (final - expected),
                    final * expected,
                ]
            )
            for s in (1, -1)
        ]
    )


def team_form(
    league: str, past: pd.DataFrame, fixtures: pd.DataFrame, *, winner: bool = False
) -> np.ndarray:
    """Last settled team form before each fixture. Totals use sums and wins use differences."""
    teams = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        panel = past[[side, "date"]].rename(columns={side: "club", "date": "last"})
        own, against = past[f"{side}_score"], past[f"{other}_score"]
        if winner:
            panel["differential"] = own - against
            panel["record"] = np.sign(own - against)
        else:
            panel["scored"] = own - 0.5 * (past.total + sign * past.margin)
            panel["allowed"] = against - 0.5 * (past.total - sign * past.margin)
        teams.append(panel)
    panel = pd.concat(teams, ignore_index=True).dropna().sort_values("last")
    fields = ["record", "differential"] if winner else ["scored", "allowed"]
    rolling = panel.groupby("club")[fields].rolling(FORM_GAMES[league], min_periods=1)
    if winner:
        panel[fields] = (rolling.sum() / (rolling.count() + FORM_PRIOR)).droplevel(0)
    else:
        means = rolling.mean().droplevel(0).add_suffix("_mean")
        panel = panel.join(means)
        fields.extend(means.columns)
    sides = []
    for side in ("home", "away"):
        upcoming = (
            fixtures[[side, "date"]]
            .rename(columns={side: "club"})
            .reset_index(drop=True)
            .sort_values("date")
        )
        prior = (
            pd.merge_asof(
                upcoming,
                panel,
                by="club",
                left_on="date",
                right_on="last",
                allow_exact_matches=False,
            )
            .set_axis(upcoming.index)
            .sort_index()
        )
        age = (prior.date - prior["last"]).dt.days
        prior["rest"] = age.clip(upper=2 * REST[league]) - REST[league]
        features = prior[["rest", *fields] if winner else [*fields, "rest"]]
        sides.append(features if winner else features.where(age.le(FORM_LIMIT), 0.0))
    home, away = sides
    if winner:
        return np.column_stack([~fixtures.neutral, (home - away).fillna(0)])
    return (home + away).to_numpy()


def forecasts(stats: Stats, games: list[Game], scored_at: pd.Timestamp) -> dict[str, Forecast]:
    """Prepare the same pregame references for every app and market in a scoring run."""
    if not games:
        return {}
    league = games[0].league
    path = artifact_path(league)
    if not path.exists():
        return {}
    with path.open("rb") as stream:
        fitted = pickle.load(stream)  # noqa: S301 - a model file this box wrote
    fixtures = pd.DataFrame(games).rename(columns={"start": "Commence"})
    fixtures["date"] = fixtures["date"].dt.as_unit("ns")
    refs = game_references(league, fixtures, scored_at)

    prior = completed_games(stats)
    days = (simulation.game_day(scored_at) - prior.date).dt.days
    past = prior.loc[days.between(1, RECENT_DAYS[league])]
    past = past.join(game_references(league, past))
    moves = team_form(league, past, fixtures) @ fitted.scoring
    form = None
    if fitted.strength is not None:
        schedule = nfl_schedule().set_index("game_id")
        fixtures["neutral"] = fixtures.game_id.map(schedule.location).eq("Neutral")
        form = team_form(league, past, fixtures, winner=True)
    return {
        game.game_id: Forecast(
            fitted,
            refs.total.iat[i],
            refs.margin.iat[i],
            moves[i],
            None if form is None else form[i],
            refs.book_home.iat[i] if league == "NBA" else np.nan,
        )
        for i, game in enumerate(games)
    }


def calibrated(simulated: Simulated, forecast: Forecast) -> Simulated:
    """One weight per whole path for full, half and player offers, with no new draws."""
    fitted = forecast.calibration
    full = simulated.draws.score.astype(int)
    half = simulated.draws.first_score.astype(int)
    league = simulated.draws.league
    nba = league == "NBA"
    mass = simulated.weights
    if nba:
        mass = anchor_score(
            full, mass, forecast.book_home, market="moneyline", share=fitted.winner_share
        )
        mass = anchor_score(full, mass, forecast.total)
        if np.isfinite(forecast.book_home):
            mass = anchor_score(full, mass, forecast.margin, market="spread")
    if nba or np.isfinite(forecast.total):
        mass = adjust_bias(mass, full, half, fitted.bias)

    pace, points = half.sum(axis=1), full.sum(axis=1)
    lead, final = half[:, 1] - half[:, 0], full[:, 1] - full[:, 0]
    split = fitted.split.predict(split_features(full, half), num_threads=1)
    change = mass @ (split - pace + 0.5 * points)
    mass = move_score(mass, full, lead, pace, change * (PARTIAL if nba else 1))
    if fitted.conditional is not None and np.isfinite(forecast.total):
        inputs = conditional_features(league, full, half, forecast.total, forecast.margin)
        estimate = fitted.conditional.predict(inputs, num_threads=1)
        if nba:
            a, b = np.split(estimate, 2)
            change = mass @ (0.5 * (a - b) - lead + 0.5 * final)
            mass = move_score(mass, full, pace, lead, PARTIAL * change)
        else:
            change = mass @ (0.5 * forecast.total + estimate + pace - points)
            mass = move_score(mass, half, final, points, PARTIAL * change)
    if fitted.strength is not None:
        mass = adjust_winner(mass, full, half, fitted.strength, forecast.form)
    mass = move_score(mass, half, final, points, forecast.move)
    return replace(simulated, weights=mass)
