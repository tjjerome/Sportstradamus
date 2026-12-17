"""Weekly game-score fitting and calibration on earlier out-of-sample forecasts."""

import pickle
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbmlss.distributions.Gaussian import Gaussian
from lightgbmlss.model import LightGBMLSS

from sportstradamus.helpers.io import _atomic_tmp
from sportstradamus.model import football_centers as nfl
from sportstradamus.model import game_calibration as calibration
from sportstradamus.model.game_line_model import (
    OUTPUTS,
    artifact_path,
    completed_games,
    game_features,
    model_inputs,
    predict_markets,
    read_artifact,
)
from sportstradamus.model.game_thresholds import (
    FIRST_TREE_SEASON,
    LAG,
    PARAMS,
    RATINGS,
    ROUNDS,
    fit_threshold,
    scoring_frequency,
)
from sportstradamus.stats.base import Stats
from sportstradamus.stats.game_inputs import OVERNIGHT, game_references, nfl_schedule

# Require about a full NFL season before producing a league's initial artifact.
MIN_GAMES = 250
RANKS = ["total_left", "total_right", "margin_left", "margin_right"]


def settlement_cutoff(now: datetime) -> pd.Timestamp:
    return pd.Timestamp(now.date()).to_period("W-SUN").start_time - LAG


def refit(stats: Stats) -> None:
    """Release all full-game heads together after the two-day settlement delay."""
    league = stats.league
    now = datetime.now(UTC)
    cutoff = settlement_cutoff(now)
    games = completed_games(stats).sort_values(["date", "game_id"])
    games = games.loc[games.date.le(cutoff)].reset_index(drop=True)
    if len(games) < MIN_GAMES:
        return

    path = artifact_path(league)
    artifact = {"version": now.isoformat(), "cutoff": cutoff}
    schedule = nfl_schedule() if league == "NFL" else pd.DataFrame()
    if not schedule.empty:
        # The roster log drops older games as seasons roll. Keep the validation window intact.
        prior = schedule.loc[
            schedule.season.ge(FIRST_TREE_SEASON) & schedule.gameday.lt(games.date.min())
        ]
        prior = prior.rename(columns={"home_team": "home", "away_team": "away", "gameday": "date"})
        games = pd.concat([prior[games.columns], games], ignore_index=True)
    if league in RATINGS and (league == "NBA" or not schedule.empty):
        artifact.update(_score_models(stats, games, cutoff, path, schedule))
    # The football side models use the original LightGBMLSS scale estimates.
    if league != "NBA":
        features = game_features(games, games)
        home, away = games["home_score"], games["away_score"]
        for target, labels in zip(OUTPUTS, (home + away, home - away), strict=True):
            model = LightGBMLSS(Gaussian(stabilization="L2", loss_fn="crps"))
            model.start_values = [labels.mean(), np.log(labels.std())]
            model.train(PARAMS.copy(), lgb.Dataset(features, label=labels), num_boost_round=ROUNDS)
            artifact[target] = model
    with _atomic_tmp(path) as pending, pending.open("wb") as stream:
        pickle.dump(artifact, stream)


def _history(league, path):
    ledger = path.with_suffix(".parquet")
    fields = (
        ["total", "margin", "power", "error_total", "error_margin", *RANKS]
        if league == "NFL"
        else ["log_odds", "won"]
    )
    fields.extend(["ref_total", "ref_margin"])
    if ledger.exists():
        history = pd.read_parquet(ledger)
    else:
        history = pd.DataFrame(
            columns=["date", *fields], index=pd.Index([], name="game_id")
        ).astype({"date": "datetime64[ns]", **dict.fromkeys(fields, float)})
    return history


def _update(league, games, data, path, cutoff, history):
    # Apply the previous release only to results it couldn't have trained on.
    previous = read_artifact(path)
    if "trees" in previous:
        fresh = games.date.gt(previous["cutoff"]) & ~games.game_id.isin(history.index)
        if fresh.any():
            _, observed = predict_markets(previous, data, games, fresh.to_numpy())
            actual = games.loc[fresh].set_index("game_id")
            if league == "NBA":
                observed["won"] = actual.home_score.gt(actual.away_score).astype(float)
            else:
                observed["error_total"] = actual.home_score + actual.away_score - observed.total
                observed["error_margin"] = actual.home_score - actual.away_score - observed.margin
            observed[["ref_total", "ref_margin"]] = data["lines"][fresh]
            history = pd.concat([history, observed], verify_integrity=True)
            with _atomic_tmp(path.with_suffix(".parquet")) as pending:
                history.to_parquet(pending)
    return history.loc[history.date.le(cutoff)]


def _thresholds(design, offsets, dates, labels, season, ratio, validate):
    covered = np.isfinite(offsets).all(axis=1)
    earlier = covered & dates.lt(season).to_numpy()
    selected = []
    for i, (center, y) in enumerate(zip(offsets.T, labels, strict=True)):
        prior = ratio if i == 0 else None
        rounds = ROUNDS
        if validate and earlier.sum() >= MIN_GAMES:
            boundary = dates[earlier].sort_values().iloc[earlier.sum() * 2 // 3]
            train = earlier & dates.le(boundary - LAG).to_numpy()
            check = earlier & dates.ge(boundary).to_numpy()
            pilot = fit_threshold(design[train], center[train], y[train], rounds, prior)
            rounds = pilot.select_rounds(design[check], center[check], y[check])
        selected.append(fit_threshold(design[covered], center[covered], y[covered], rounds, prior))
    return selected


def _score_models(stats, games, cutoff, path, schedule):
    league = stats.league
    season = cutoff.to_period("Y-JUN").start_time
    history = _history(league, path)
    lines = history.reindex(games.game_id)[["ref_total", "ref_margin"]].to_numpy(float)
    old = games.date.lt(season)
    pending = ~games.game_id.isin(history.index)
    if league == "NFL":
        lines[old] = (
            schedule.set_index("game_id")
            .reindex(games.loc[old, "game_id"])[["total_line", "spread_line"]]
            .to_numpy(float)
        )
        pending &= ~old
    if pending.any():
        refs = game_references(
            league, games.loc[pending], **({"max_age": OVERNIGHT} if league == "NBA" else {})
        )
        lines[pending] = refs[list(OUTPUTS)].to_numpy(float)
    data = model_inputs(stats, games, games, lines)
    past = _update(league, games, data, path, cutoff, history)
    home, away = games.home_score.to_numpy(), games.away_score.to_numpy()
    labels = (home + away, home - away)
    fits = {}
    for name, (design, offsets) in data["designs"].items():
        if name != "ratings" and np.isfinite(offsets).all(axis=1).sum() < MIN_GAMES:
            continue
        prior = scoring_frequency(schedule) if name == "football" else None
        fits[name] = _thresholds(
            design, offsets, games.date, labels, season, prior, name != "ratings"
        )
    if league == "NBA":
        past = past.dropna(subset=["log_odds"])
        return {
            "trees": fits,
            "slope": calibration.fit_slope(past.log_odds.to_numpy(), past.won.to_numpy()),
        }
    intervals = past[RANKS].dropna().to_numpy().reshape(-1, 2, 2)
    return {
        "trees": fits,
        "ranks": calibration.fit_percentiles(intervals),
        "strength": calibration.fit_strength(schedule, season.year),
        "centers": nfl.fit_centers(games, data["football"], past, cutoff),
        "errors": past[["date", "total", "margin", "error_total", "error_margin"]],
    }
