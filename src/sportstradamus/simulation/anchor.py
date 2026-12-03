"""Meeting the book's game line.

The book's implied team totals set the level of a simulated game; the simulation sets
everything else. ``solve_strength`` finds the shift on each team's scoring that makes its mean
score meet its target, before the full simulation. ``reanchor`` then weighs the simulated
games so the means meet a target exactly: the leftover of the solve, and any move of the line
since. The weights change which simulated games count for how much, never a probability read
off them.
"""

from collections.abc import Callable

import numpy as np

# Simulated games of a pilot run: enough to place a team's mean score within about 1 %.
PILOT_SIMS = 2_000
# A mean within this of its target, on the log scale, is met: the weights take out what is
# left, and a miss this size costs them under 1 % of the simulated games.
TOLERANCE = 0.02
# Pilot runs after the first that the solve may take.
MAX_STEPS = 3
# A strength shift is on the log scale of scoring, so the first step takes a score to follow
# it one for one; the pilots' own secant replaces the guess.
FIRST_RESPONSE = 1.0
# A secant slope read off a step shorter than this is noise; the last slope stands.
MIN_STEP = 0.01
# Newton steps of the weights' solve, and the gap (in standard deviations of the score) at
# which it stops; it converges in a handful.
TILT_STEPS = 25
TILT_TOLERANCE = 1e-10


def target_scores(own: np.ndarray, book: np.ndarray | None, book_weight: float) -> np.ndarray:
    """Each team's target mean score: the engine's own and the book's, blended on the log scale.

    Args:
        own: (2,) the engine's mean scores at no strength shift.
        book: (2,) the book's implied team totals, None when no book quotes the game.
        book_weight: Weight on the book, 0 to 1.
    """
    if book is None:
        return own
    return np.exp((1 - book_weight) * np.log(own) + book_weight * np.log(book))


def solve_strength(
    mean_scores: Callable[[np.ndarray], np.ndarray],
    book: np.ndarray | None,
    book_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The strength shift per team at which the pilot's mean scores meet their targets.

    Each pilot runs on the game's own seed, so two of them differ by their strength and not
    by their luck, and a secant step per team closes most of the gap at once.

    Args:
        mean_scores: (2,) mean scores of a pilot run at a given (2,) strength shift.
        book: (2,) the book's implied team totals, None when no book quotes the game.
        book_weight: Weight on the book in the target.

    Returns:
        The (2,) strength shift, and the (2,) mean scores at no shift: the engine's own
        expectation, which ``target_scores`` reads again when the line moves.
    """
    strength = np.zeros(2)
    own = means = mean_scores(strength)
    targets = target_scores(own, book, book_weight)
    slope = np.full(2, FIRST_RESPONSE)
    for _ in range(MAX_STEPS):
        gap = np.log(targets / means)
        if (np.abs(gap) < TOLERANCE).all():
            break
        step = gap / slope
        moved = mean_scores(strength + step)
        secant = np.log(moved / means) / np.where(step == 0, 1.0, step)
        slope = np.where((np.abs(step) > MIN_STEP) & (secant > 0), secant, slope)
        strength, means = strength + step, moved
    return strength, own


def reanchor(scores: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Weights on simulated games under which each team's mean score meets its target.

    The weights are exp(a . score), the least uneven that meet the two means (an exponential
    tilt), found by Newton steps on the convex problem they solve.

    Args:
        scores: (simulations, 2) simulated scores.
        targets: (2,) target mean scores.

    Returns:
        (simulations,) weights summing to 1.
    """
    centered = scores - scores.mean(axis=0)
    spread = centered.std(axis=0)
    scaled = centered / spread
    goal = (targets - scores.mean(axis=0)) / spread
    tilt = np.zeros(2)
    weights = np.full(len(scores), 1 / len(scores))
    for _ in range(TILT_STEPS):
        mean = weights @ scaled
        gap = goal - mean
        if np.abs(gap).max() < TILT_TOLERANCE:
            break
        covariance = (scaled * weights[:, None]).T @ scaled - np.outer(mean, mean)
        tilt += np.linalg.solve(covariance, gap)
        exponent = scaled @ tilt
        weights = np.exp(exponent - exponent.max())
        weights /= weights.sum()
    return weights


def effective_number(weights: np.ndarray) -> float:
    """How many equally weighted simulated games the weighted ones are worth."""
    return float(weights.sum() ** 2 / (weights**2).sum())
