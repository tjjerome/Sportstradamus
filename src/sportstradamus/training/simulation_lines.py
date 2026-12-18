"""Fit the linked game score corrections on completed games each week."""

import pickle
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from sportstradamus.helpers import BOARD_TEAMS
from sportstradamus.helpers.io import SIM_SCORES_PATH, _atomic_tmp, read_parquet_safe
from sportstradamus.model.game_calibration import BOOK_SHARE, FIRST_SEASON, fit_strength
from sportstradamus.model.game_thresholds import PARAMS, ROUNDS
from sportstradamus.simulation.game_lines import (
    Calibration,
    artifact_path,
    conditional_features,
    split_features,
    team_form,
)
from sportstradamus.stats.base import Stats
from sportstradamus.stats.game_inputs import OVERNIGHT, game_references, nfl_schedule
from sportstradamus.stats.game_scores import half_history
from sportstradamus.training.game_line_model import MIN_GAMES, settlement_cutoff

# A season of pseudo-games dampens noisy team total adjustments. A league not named here serves
# its simulated scores as they come: these corrections were never tried on hockey, nor on the
# WNBA, whose first replayed games are those of its 2027 season.
PRIOR = {"NBA": 1230, "NFL": 272}
# Stabilize venue errors until about a month of basketball has been observed.
VENUE_PRIOR = 32
# Pull the NBA winner share toward equal weight when few prices are available.
WIN_PENALTY = 0.5
WIN_HALF_LIFE = 70
# Require several distinct NFL slates, discount old errors and cap the four point shifts.
MIN_BIAS_GAMES, MIN_BIAS_DATES = 30, 8
HALF_LIFE = 56
CAPS = np.array([2.0, 2.0, 1.25, 1.25])


def refit(stats: Stats) -> None:
    """Fit the scoring, split and continuation adjustments in one atomic release."""
    league = stats.league
    cutoff = settlement_cutoff(datetime.now(UTC))
    games = half_history(stats).sort_values("date")
    games = games.loc[games.date.le(cutoff)]
    if len(games) < MIN_GAMES:
        return
    if league == "NBA":
        references = game_references(league, games, max_age=OVERNIGHT)
    else:
        references = game_references(league, games)
    games = games.join(references[["total", "margin"]])
    # Both leagues start their season in the second half of the calendar year.
    season = cutoff.to_period("Y-JUN").start_time
    strength = None
    if league == "NFL":
        games, strength = _football(games, season.year)
    fit = _train(league, games, season, strength, cutoff)
    with _atomic_tmp(artifact_path(league)) as temp, temp.open("wb") as stream:
        pickle.dump(fit, stream)


def _football(games, season):
    schedule = nfl_schedule().rename(
        columns={"gameday": "date", "home_team": "home", "away_team": "away"}
    )
    if schedule.empty:
        return games, None
    prior = schedule.loc[
        schedule.season.between(FIRST_SEASON - 1, season - 1) & schedule.result.notna()
    ].copy()
    prior[["home", "away"]] = prior[["home", "away"]].replace(
        BOARD_TEAMS["NFL"] | {"STL": "LAR", "SD": "LAC"}
    )
    prior["neutral"] = prior.location.eq("Neutral")
    strength = fit_strength(prior, season, team_form("NFL", prior, prior, winner=True))
    history = prior.loc[prior.season.ge(FIRST_SEASON)].assign(
        total=prior.total_line, margin=prior.spread_line
    )
    previous = history[
        ["date", "game_id", "home", "away", "home_score", "away_score", "total", "margin"]
    ]
    previous = previous.merge(
        games[["game_id", "home_first", "away_first"]], on="game_id", how="left"
    )
    return pd.concat(
        [previous, games.loc[~games.game_id.isin(previous.game_id)]], ignore_index=True
    ), strength


def _corrections(league, games, cutoff):
    # Production snapshots replace pre-release replay means as games come in.
    seed = read_parquet_safe(artifact_path(league).with_suffix(".parquet"))
    snapshots = pd.concat([seed, read_parquet_safe(SIM_SCORES_PATH)], ignore_index=True)
    default = np.zeros(2 if league == "NBA" else 4)
    if snapshots.empty:
        return default, BOOK_SHARE
    latest = snapshots.loc[snapshots.league.eq(league)].drop_duplicates("game_id", keep="last")
    known = games.merge(latest, on="game_id", validate="one_to_one")
    if league == "NFL":
        known = known.dropna(subset=["book_total"])
        if len(known) < MIN_BIAS_GAMES or known.date.nunique() < MIN_BIAS_DATES:
            return default, BOOK_SHARE
    final, half = (
        known[[f"away_{period}", f"home_{period}"]].to_numpy()
        - known[[f"sim_away_{period}", f"sim_home_{period}"]].to_numpy()
        for period in ("score", "first")
    )
    if league == "NBA":
        bias = (half - 0.5 * final).sum(axis=0) / (len(known) + 0.5 * VENUE_PRIOR)
        priced = known.dropna(subset=["book_home"])
        gap = priced.book_home - priced.sim_home_win
        error = (priced.home_score > priced.away_score) - priced.sim_home_win
        weights = np.exp2(-(cutoff - priced.date).dt.days / WIN_HALF_LIFE)
        share = (WIN_PENALTY * BOOK_SHARE + (weights * gap) @ error) / (
            WIN_PENALTY + (weights * gap) @ gap
        )
        return bias, float(np.clip(share, 0, 1))
    errors = np.column_stack([v for s in (final, half) for v in (s.sum(axis=1), s[:, 1] - s[:, 0])])
    age = (known.date.max() - known.date).dt.days
    return np.average(errors, axis=0, weights=np.exp2(-age / HALF_LIFE)).clip(
        -CAPS, CAPS
    ), BOOK_SHARE


def _fit_tree(league, games, *, conditional=False):
    full = games[["away_score", "home_score"]].to_numpy(int)
    half = games[["away_first", "home_first"]].to_numpy(int)
    params = PARAMS | {"objective": "regression", "force_col_wise": True}
    if conditional:
        total = games.total.to_numpy()
        x = conditional_features(league, full, half, total, games.margin.to_numpy())
        if league == "NBA":
            params["min_data_in_leaf"] *= 2
            lead = half[:, 1] - half[:, 0] - 0.5 * (full[:, 1] - full[:, 0])
            y = np.r_[lead, -lead]
        else:
            y = full.sum(axis=1) - half.sum(axis=1) - 0.5 * total
    else:
        x = split_features(full, half)
        y = half.sum(axis=1) - 0.5 * full.sum(axis=1)
    return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=ROUNDS)


def _train(league, games, season, strength, cutoff):
    complete = games.dropna(subset=["away_first", "home_first"])
    paired = complete.dropna(subset=["total", "margin"])
    conditional = _fit_tree(league, paired, conditional=True) if len(paired) >= MIN_GAMES else None
    past = games.dropna(subset=["total", "margin"])
    if league == "NBA":
        past = past.loc[
            past.date.between(season - pd.DateOffset(years=1), season, inclusive="left")
        ]
    scoring = np.zeros(5)
    if len(past) >= MIN_GAMES:
        x = team_form(league, past, past)
        scale = x.std(axis=0, ddof=1)
        scale[scale == 0] = 1
        y = past.home_score + past.away_score - past.total
        scoring = Ridge(alpha=PRIOR[league], fit_intercept=False).fit(x / scale, y).coef_ / scale
    bias, share = _corrections(league, complete.loc[complete.date.ge(season)], cutoff)
    return Calibration(
        _fit_tree(league, complete),
        conditional,
        scoring,
        bias,
        strength,
        share,
    )
