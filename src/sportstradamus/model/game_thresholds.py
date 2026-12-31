"""Conditional exceedance curves for integer game totals and margins."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from scipy.special import expit, log_ndtr, logit, ndtr

# Small league histories need shallow trees and few boosting rounds.
PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 7,
    "min_data_in_leaf": 40,
    "num_threads": 2,
    "verbosity": -1,
}
ROUNDS = 80
# Test tree budgets on the final third of earlier seasons after a settlement gap.
BUDGETS = (1, 2, 4, 8, 16, 32, 64, ROUNDS)
LAG = pd.Timedelta(days=2)
# Train around common strikes and include virtually all mass at prediction time.
TRAIN_BAND = 3
TAIL_SIGMAS = 7
# Estimate scoring frequencies on five seasons disjoint from the tree training panel.
FIRST_TREE_SEASON = 2020
SHAPE_SEASONS = 5
# Prior per-team points, rating half-life (days), spread of talent and score noise.
RATINGS = {"NBA": (113, 84, 8, 12), "NFL": (22, 120, 4, 9)}
# League average and home advantage move more slowly than individual clubs.
LEAGUE_SCALES = (4, 3)
YEAR = 365
CONTEXT = ["week", "div_game", "home_rest", "away_rest"]


def ratings(league: str, games: pd.DataFrame) -> np.ndarray:
    """Read each pregame state before updating offense and defense with that day's scores."""
    base, half_life, scale, noise = RATINGS[league]
    labels, team = np.unique(games[["away", "home"]].to_numpy().ravel(), return_inverse=True)
    team = team.reshape(-1, 2)
    clubs = len(labels)
    design = np.eye(clubs)[team]
    site = (1 - games.neutral.to_numpy(float))[:, None] * [-0.5, 0.5]
    design = np.concatenate(
        [np.ones((*team.shape, 1)), site[:, :, None], design, design[:, ::-1]], axis=2
    )
    variance = np.r_[LEAGUE_SCALES, np.full(clubs * 2, scale)] ** 2
    rate = np.r_[YEAR, YEAR, np.full(clubs * 2, half_life)]
    level = np.zeros(len(variance))
    covariance = np.diag(variance)
    played = games.date.to_numpy(dtype="datetime64[D]")
    observed = games[["away_score", "home_score"]].to_numpy(float)
    records = np.empty((len(games), 6))
    timeline = np.unique(played)
    previous = timeline[0]
    for day in timeline:
        decay = np.exp2(-(day - previous).astype(int) / rate)
        level *= decay
        covariance = covariance * np.outer(decay, decay) + np.diag(variance * (1 - decay**2))
        previous = day
        current = played == day
        attack = level[2 : 2 + clubs][team[current]]
        defense = level[2 + clubs :][team[current, ::-1]]
        means = base + design[current] @ level
        records[current] = np.column_stack(
            (
                attack[:, 0],
                defense[:, 0],
                attack[:, 1],
                defense[:, 1],
                means.sum(axis=1),
                means[:, 1] - means[:, 0],
            )
        )
        for i in np.flatnonzero((played == day) & np.isfinite(observed[:, 0])):
            loading = covariance @ design[i].T
            innovation = design[i] @ loading + np.eye(2) * noise**2
            gain = np.linalg.solve(innovation, loading.T).T
            level += gain @ (observed[i] - base - design[i] @ level)
            residual = covariance - gain @ loading.T
            covariance = (residual + residual.T) / 2
    return records


def designs(
    league: str, form: pd.DataFrame, rated: np.ndarray, lines: np.ndarray, games: pd.DataFrame
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pair each model's features with its total and margin offsets."""
    result = {"ratings": (np.column_stack([rated, form]), rated[:, -2:])}
    magnitude = abs(lines[:, 1])
    if league == "NBA":
        compact = np.column_stack([lines, magnitude])
        gap = rated[:, -2:] - lines
        result["compact"] = (compact, lines)
        result["team"] = (np.column_stack([rated, form, compact, gap, abs(gap)]), lines)
    else:
        rest = np.minimum(games.home_rest, games.away_rest)
        result["football"] = (np.column_stack([lines, games[CONTEXT], magnitude, rest]), lines)
    return result


def _normal_bins(center, sd, support):
    z = (support[None, :] - center[:, None]) / sd
    return ndtr(z + 0.5 / sd) - ndtr(z - 0.5 / sd)


def scoring_frequency(schedule: pd.DataFrame) -> np.ndarray:
    earlier = schedule.loc[
        schedule.season.between(FIRST_TREE_SEASON - SHAPE_SEASONS, FIRST_TREE_SEASON - 1)
    ]
    mean = earlier.total_line.to_numpy(float)
    truth = (earlier.home_score + earlier.away_score).to_numpy(int)
    sd = (truth - mean).std(ddof=1)
    support = np.arange(int(np.ceil(mean.max() + TAIL_SIGMAS * sd)) + 1)
    expected = _normal_bins(mean, sd, support).sum(axis=0)
    actual = np.bincount(truth, minlength=len(expected))
    shrink = 1 / earlier.season.nunique()
    return (actual + shrink * expected) / (expected * (1 + shrink))


def _examples(design, center, sd, band, ratio):
    radius = int(np.ceil(band * sd))
    steps = np.arange(-radius, radius + 1)
    grid = np.round(center[:, None]) + steps
    z = (center[:, None] - grid - 0.5) / sd
    inputs = np.column_stack(
        [
            np.repeat(design, len(steps), axis=0),
            grid.ravel(),
            abs(grid.ravel() + 0.5),
            z.ravel(),
            abs(z.ravel()),
        ]
    )
    if ratio is None:
        return inputs, grid, log_ndtr(z) - log_ndtr(-z)

    offset = int(np.ceil(TAIL_SIGMAS * sd))
    support = np.arange(-offset, int(np.ceil(center.max())) + offset + 2)
    density = _normal_bins(center, sd, support)
    valid = (support >= 0) & (support < len(ratio))
    density[:, valid] *= ratio[support[valid]]
    density[:, support < 0] = 0
    density /= density.sum(axis=1, keepdims=True)
    prob = 1 - np.take_along_axis(density.cumsum(axis=1), grid.astype(int) + offset, axis=1)
    eps = np.finfo(float).eps
    return inputs, grid, logit(prob.clip(eps, 1 - eps))


@dataclass
class Threshold:
    tree: lgb.Booster
    sd: float
    ratio: np.ndarray | None

    def _survival(self, inputs, prior, rounds):
        residual = self.tree.predict(inputs, raw_score=True, num_threads=1, num_iteration=rounds)
        prob = expit(prior + residual.reshape(prior.shape))
        return np.stack([isotonic_regression(row, increasing=False).x for row in prob])

    def distribution(self, design: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inputs, grid, prior = _examples(design, center, self.sd, TAIL_SIGMAS, self.ratio)
        survival = self._survival(inputs, prior, None)
        return np.column_stack([grid, grid[:, -1] + 1]), -np.diff(
            survival, axis=1, prepend=1, append=0
        )

    def select_rounds(self, design: np.ndarray, center: np.ndarray, y: np.ndarray) -> int:
        inputs, grid, prior = _examples(design, center, self.sd, TRAIN_BAND, self.ratio)
        truth = y[:, None] > grid
        return min(
            BUDGETS, key=lambda n: np.square(self._survival(inputs, prior, n) - truth).mean()
        )


def fit_threshold(
    design: np.ndarray, center: np.ndarray, y: np.ndarray, rounds: int, ratio: np.ndarray | None
) -> Threshold:
    sd = (y - center).std(ddof=1)
    inputs, grid, prior = _examples(design, center, sd, TRAIN_BAND, ratio)
    labels = y[:, None] > grid
    data = lgb.Dataset(inputs, label=labels.ravel().astype(float), init_score=prior.ravel())
    # Each game contributes a full set of thresholds, so scale the leaf floor accordingly.
    params = PARAMS | {
        "objective": "binary",
        "force_col_wise": True,
        "min_data_in_leaf": PARAMS["min_data_in_leaf"] * grid.shape[1],
    }
    return Threshold(lgb.train(params, data, num_boost_round=rounds), sd, ratio)
