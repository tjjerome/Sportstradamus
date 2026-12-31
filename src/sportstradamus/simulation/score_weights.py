"""Calibrate scores by changing the weights of whole simulated games."""

import numpy as np

from sportstradamus.model.game_calibration import adjust_strength

# A move smaller than this is invisible in the published score and probability tables.
POINT_TOLERANCE = 1e-7
MASS_TOLERANCE = 1e-11
# Stop at the original law when a thin set of paths cannot meet all constraints.
MAX_SWEEPS = 4000
MAX_STEPS = 12
# Limit a team correction to a quarter of the residual halftime spread.
MAX_HALF_MOVE = 0.25


def _pairs(scores):
    code = scores[:, 0] * (scores[:, 1].max() + 1) + scores[:, 1]
    return np.unique(code, return_inverse=True)[1]


def _balance(mass, groups, targets):
    for _ in range(MAX_SWEEPS):
        for group, target in zip(groups, targets, strict=True):
            actual = np.bincount(group, weights=mass)
            mass *= np.divide(target, actual, out=np.ones_like(actual), where=actual > 0)[group]
        if all(
            np.abs(np.bincount(g, weights=mass) - t).max() < MASS_TOLERANCE
            for g, t in zip(groups[:-1], targets[:-1], strict=True)
        ):
            return mass
    return None


def move_score(
    mass: np.ndarray, fixed: np.ndarray, held: np.ndarray, score: np.ndarray, move: float
) -> np.ndarray:
    """Move one mean, preserving every score pair in fixed and every value of held."""
    if abs(move) < POINT_TOLERANCE:
        return mass
    groups = [_pairs(fixed), held - held.min()]
    targets = [np.bincount(g, weights=mass) for g in groups]
    pair = groups[0]
    # Removing the conditional mean changes no fitted probability and speeds convergence.
    residual = score - np.bincount(pair, weights=mass * score)[pair] / targets[0][pair]
    slope = mass @ residual**2
    tilt = change = 0.0
    for _ in range(MAX_STEPS):
        if slope < POINT_TOLERANCE:
            break
        step = (move - change) / slope
        tilt += step
        if abs(tilt) * np.max(abs(residual)) > np.log(np.finfo(float).max) / 2:
            break
        adjusted = _balance(mass * np.exp(tilt * residual), groups, targets)
        if adjusted is None:
            break
        actual = (adjusted - mass) @ score
        if abs(move - actual) < POINT_TOLERANCE:
            return adjusted
        slope, change = (actual - change) / step, actual
    return mass


def adjust_winner(
    mass: np.ndarray, full: np.ndarray, half: np.ndarray, beta: np.ndarray, form: np.ndarray
) -> np.ndarray:
    """Calibrate the NFL winner without changing ties, totals or first-half scores."""
    outcome = np.sign(full[:, 1] - full[:, 0]) + 1
    groups = [full.sum(axis=1), _pairs(half), outcome]
    targets = [np.bincount(g, weights=mass) for g in groups[:-1]]
    loss, tie, win = np.bincount(outcome, weights=mass, minlength=3)
    if not (win and loss):
        return mass
    target = adjust_strength(win / (win + loss), beta, form)
    targets.append(np.array([(1 - target) * (1 - tie), tie, target * (1 - tie)]))
    adjusted = _balance(mass.copy(), groups, targets)
    return mass if adjusted is None else adjusted


def adjust_bias(
    mass: np.ndarray, full: np.ndarray, half: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    """Correct recurring score errors estimated from the pregame snapshots."""
    if not bias.any():
        return mass
    if len(bias) == 2:
        # NBA venue offsets move first-half team means within each final score.
        group = _pairs(full)
        total = np.bincount(group, weights=mass)
        centers = np.column_stack([np.bincount(group, weights=mass * s) for s in half.T])
        x = half - centers[group] / total[group, None]
        cov = (mass * x.T) @ x
        cap = MAX_HALF_MOVE * np.sqrt(cov.diagonal())
        shift = np.linalg.lstsq(cov, bias.clip(-cap, cap), rcond=None)[0]
        updated = mass * np.exp(x @ shift)
        return updated * total[group] / np.bincount(group, weights=updated)[group]

    # NFL bias is fitted on both totals and margins, so solve for the four moves jointly.
    features = np.column_stack(
        [value for s in (full, half) for value in (s.sum(axis=1), s[:, 1] - s[:, 0])]
    )
    target = mass @ features + bias
    updated = mass
    for _ in range(MAX_STEPS):
        mean = updated @ features
        if abs(target - mean).max() < POINT_TOLERANCE:
            return updated
        x = features - mean
        shift = np.linalg.lstsq((updated * x.T) @ x, target - mean, rcond=None)[0]
        updated = updated * np.exp(x @ shift)
        updated /= updated.sum()
    return mass
