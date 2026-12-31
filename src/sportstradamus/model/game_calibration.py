"""Calibrate full-game forecasts with one earlier observation per game."""

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import legvander
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit

# NFL moneyline coverage in nflverse, and the odds breakpoint for heavy favorites.
FIRST_SEASON = 2007
KNOT = logit(0.75)
# Gaussian priors for standardized NFL predictors and the unscaled NBA slope change.
STRENGTH_SD = 0.1
SLOPE_SD = 0.2
# A uniform prior equivalent to ten observations per decile stabilizes early releases.
BINS = 10
PRIOR = 10
CUTS = np.linspace(0, 1, BINS + 1)
# Four shifted Legendre terms smooth the same ranks for moneylines.
DEGREE = np.arange(1, 5)
NORM = 2 * DEGREE + 1
# Avoid cancellation across tiny probability intervals.
MIN_WIDTH = 1e-8


def _fit(eta, won, predictors, sigma):
    def objective(beta):
        score = eta + predictors @ beta
        loss = (np.logaddexp(0, score) - won * score).sum() + 0.5 * (beta @ beta) / sigma**2
        gradient = predictors.T @ (expit(score) - won) + beta / sigma**2
        return loss, gradient

    return minimize(objective, np.zeros(predictors.shape[1]), jac=True, method="BFGS").x


def fit_slope(log_odds: np.ndarray, won: np.ndarray) -> float:
    return 1 + _fit(log_odds, won, log_odds[:, None], SLOPE_SD)[0]


def _strength(eta, form):
    terms = [eta, np.sign(eta) * np.maximum(0, abs(eta) - KNOT)]
    if form is not None:
        terms.append(form)
    return np.column_stack(terms)


def fit_strength(schedule: pd.DataFrame, season: int, form: np.ndarray | None = None) -> np.ndarray:
    """Fit the correction to no-vig home log odds using only completed earlier seasons."""
    prices = schedule[["away_moneyline", "home_moneyline"]]
    scores = schedule[["away_score", "home_score"]]
    use = (
        schedule.season.between(FIRST_SEASON, season - 1)
        & prices.notna().all(axis=1)
        & scores.notna().all(axis=1)
        & scores.home_score.ne(scores.away_score)
    )
    odds = prices.loc[use].to_numpy(float)
    implied = np.where(odds > 0, 100, -odds) / (100 + abs(odds))
    eta = np.log(implied[:, 1] / implied[:, 0])
    won = scores.home_score.gt(scores.away_score)[use].to_numpy(float)
    features = _strength(eta, form[use.to_numpy()] if form is not None else None)
    rms = np.sqrt((features**2).mean(axis=0))
    return _fit(eta, won, features / rms, STRENGTH_SD) / rms


def adjust_strength(home_chance: float, beta: np.ndarray, form: np.ndarray | None = None) -> float:
    eta = logit(home_chance)
    features = _strength(eta, np.atleast_2d(form) if form is not None else None)
    return float(expit(eta + features[0] @ beta))


def _moments(left, right):
    a, b = (legvander(2 * bounds - 1, DEGREE[-1] + 1) for bounds in (left, right))
    diff = b - a
    width = (right - left)[:, None]
    return np.divide(
        diff[:, DEGREE + 1] - diff[:, DEGREE - 1],
        2 * NORM * width,
        where=width > MIN_WIDTH,
        out=a[:, DEGREE].copy(),
    )


def _coordinates(scores, weights):
    margin = scores[:, 1] - scores[:, 0]
    return scores.sum(axis=1), margin if weights @ margin >= 0 else -margin


def percentiles(scores: np.ndarray, weights: np.ndarray, result: np.ndarray) -> np.ndarray:
    """Return CDF intervals of the realized total and favorite's margin."""
    return np.array(
        [
            [weights[values[:-1] < values[-1]].sum(), weights[values[:-1] <= values[-1]].sum()]
            for values in _coordinates(np.vstack([scores, result]), np.append(weights, 0.0))
        ]
    )


def fit_percentiles(intervals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the decile density and smooth density over earlier game ranks."""
    density, smooth = [], []
    for left, right in intervals.transpose(1, 2, 0):
        width = right - left
        overlap = np.diff(np.clip(CUTS, left[:, None], right[:, None]), axis=1)
        point = np.eye(BINS)[np.minimum((left * BINS).astype(int), BINS - 1)]
        bins = np.divide(overlap, width[:, None], where=width[:, None] > MIN_WIDTH, out=point)
        count = len(left) + PRIOR * BINS
        density.append((bins.sum(axis=0) + PRIOR) * BINS / count)
        smooth.append(_moments(left, right).sum(axis=0) * NORM / count)
    return np.array(density), np.array(smooth)


def apply_percentiles(
    scores: np.ndarray, weights: np.ndarray, density: np.ndarray, smooth: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the fitted densities over each discrete score's percentile interval."""
    spread, winner = weights.copy(), weights.copy()
    for values, bins, beta in zip(_coordinates(scores, weights), density, smooth, strict=True):
        _, group = np.unique(values, return_inverse=True)
        mass = np.bincount(group, weights=weights)
        edges = np.r_[0, np.cumsum(mass)].clip(0, 1)
        adjusted = np.diff(np.interp(edges, CUTS, np.r_[0, bins.cumsum() / BINS]))
        spread *= np.divide(adjusted, mass, where=mass > 1e-12, out=np.ones_like(mass))[group]
        winner *= np.maximum(0, 1 + _moments(edges[:-1], edges[1:]) @ beta)[group]
    return spread / spread.sum(), winner / winner.sum()


# Adjust half the gap to the book, bounded in standard deviations or winner log odds.
BOOK_SHARE = 0.5
TILT_LIMIT = 0.85
WIN_LIMIT = 0.5


def anchor_score(
    scores: np.ndarray,
    weights: np.ndarray,
    target: float,
    *,
    market: str = "total",
    share: float = BOOK_SHARE,
) -> np.ndarray:
    """Move one full-game estimate toward a book without disturbing earlier constraints."""
    if pd.isna(target):
        return weights
    mask = weights > 0
    score, mass = scores[mask], weights[mask]
    total, margin = score.sum(axis=1), score[:, 1] - score[:, 0]
    if market == "total":
        values, fixed = total, margin
    elif market == "spread":
        # Preserve both the total and which team won at every total.
        values, fixed = margin, 3 * total + np.sign(margin)
    else:
        # Used for basketball, whose final score is never tied.
        values, fixed = margin > 0, total
    _, group = np.unique(fixed, return_inverse=True)
    preserve = np.bincount(group, weights=mass)
    mean = mass @ values
    scale = np.sqrt(mass @ (values - mean) ** 2)
    if not scale:
        return weights
    z, limit = (
        (values, WIN_LIMIT) if market == "moneyline" else ((values - mean) / scale, TILT_LIMIT)
    )

    def update(coef):
        shifted = mass * np.exp(coef * z)
        return shifted * (preserve / np.bincount(group, weights=shifted))[group]

    low, high = (update(c) @ values for c in (-limit, limit))
    if high - low <= 1e-11:
        return weights
    desired = np.clip(mean + share * (target - mean), low, high)
    coef = brentq(lambda c: update(c) @ values - desired, -limit, limit)
    result = np.zeros_like(weights)
    result[mask] = update(coef)
    return result
