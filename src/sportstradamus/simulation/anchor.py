"""Meeting the book's game line.

The book's implied team totals set the level of a simulated game; the simulation sets
everything else. ``solve_strength`` finds the shift on each team's scoring that brings its
mean score to the book's total, before the full simulation. ``meet_book`` then weighs the
simulated games so they meet the book's line as a book states it (as likely over its total
as under), which takes out the leftover of the solve and any move of the line since. The
weights change which simulated games count for how much, never a probability read off them.
"""

from collections.abc import Callable, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

# Simulated games of a pilot run: enough to place a team's mean score within about 1 %.
PILOT_SIMS = 2_000
# A mean within this of its target, on the log scale, is met: the weights take out what is
# left, and a miss this size costs them under 1 % of the simulated games.
TOLERANCE = 0.02
# Pilot runs after the first that the solve may take.
MAX_STEPS = 3
# A strength shift is on the log scale of scoring, so the first step takes a team's score to
# follow its own shift one for one and the other team's not at all; the pilots correct it.
FIRST_RESPONSE = 1.0
# A response read off a step shorter than this is a fifth pilot luck or more: two pilots on
# one seed still part by about 0.01 on the log scale. The last response stands.
MIN_STEP = 0.05
# A step this many times the widest gap it answers is a response misread: on a true one no
# step is much longer than the gap.
STEP_LIMIT = 2.0
# Newton steps of the weights' solve, and the gap (in standard deviations of the score) at
# which it stops; it converges in a handful.
TILT_STEPS = 25
TILT_TOLERANCE = 1e-10
# Rounds of ``meet_book``. The gap between a game's mean total and its even line moves
# little with the weights: a round leaves a quarter of the miss it found at most, and four
# land the even line within a hundredth of a point of the book's total.
LIFT_ROUNDS = 4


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

    Each pilot runs on the game's own seed, so two of them differ by their strength and
    little by their luck. The two shifts are solved together, because a team's score answers
    the other team's shift as well as its own (a weaker offense hands the ball back sooner),
    and each pilot corrects the response the next step is read off (Broyden's method).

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
    response = FIRST_RESPONSE * np.eye(2)
    for _ in range(MAX_STEPS):
        gap = np.log(targets / means)
        if (np.abs(gap) < TOLERANCE).all():
            break
        limit = STEP_LIMIT * np.abs(gap).max()
        step = np.clip(np.linalg.solve(response, gap), -limit, limit)
        moved = mean_scores(strength + step)
        if step @ step > MIN_STEP**2:
            # The least change to the response that accounts for the pilot just run.
            response += np.outer(np.log(moved / means) - response @ step, step) / (step @ step)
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


def even_line(values: np.ndarray, weights: np.ndarray) -> float:
    """The line a whole-number count is as likely to land over as under, a push split.

    Each whole number's weight is spread over the step around it, which prices a half-point
    line with no push and a whole line with half of it on either side.

    Args:
        values: (simulations,) whole numbers.
        weights: (simulations,) their weights.
    """
    levels, slot = np.unique(values, return_inverse=True)
    mass = np.bincount(slot, weights)
    reached = np.cumsum(mass)
    half = reached[-1] / 2
    at = np.searchsorted(reached, half)
    return float(levels[at] - 0.5 + (half - (reached[at] - mass[at])) / mass[at])


def as_means(book: np.ndarray, total: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """A book's team totals as mean scores.

    A book's total is the line it prices evenly: the game is as likely to go over it as
    under. A game's total runs further over that line than under it, so its mean lies
    above, and each team's book total is lifted by half that gap. The margin is left be:
    played margins lie as far to one side of the book's as to the other.

    Args:
        book: (2,) the book's implied team totals.
        total: (simulations,) simulated total scores.
        weights: (simulations,) their weights, summing to 1.
    """
    return book + (weights @ total - even_line(total, weights)) / 2


def meet_book(
    scores: np.ndarray, own: np.ndarray, book: np.ndarray, book_weight: float
) -> tuple[np.ndarray, np.ndarray]:
    """Target mean scores for a book's team totals, and the weights that meet them.

    The book's totals are read ``as_means`` of the weighted games before ``target_scores``
    weighs the engine's own expectation in. At full weight on the book the weighted games
    go over its total as often as under, and their mean margin is the book's.

    Args:
        scores: (simulations, 2) simulated scores.
        own: (2,) the engine's mean scores at no strength shift.
        book: (2,) the book's implied team totals.
        book_weight: Weight on the book, 0 to 1.

    Returns:
        The (2,) target mean scores, and the (simulations,) weights under which the
        simulated games meet them.
    """
    total = scores.sum(axis=1)
    weights = np.full(len(scores), 1 / len(scores))
    for _ in range(LIFT_ROUNDS):
        targets = target_scores(own, as_means(book, total, weights), book_weight)
        weights = reanchor(scores, targets)
    return targets, weights


def fit_book_weight(pilots: Sequence[np.ndarray], book: np.ndarray, played: np.ndarray) -> float:
    """The weight on the book's team totals under which past scores were best foretold.

    The weight is the one whose blend of the engine's own expectation and the book's totals
    (``target_scores``, the totals ``as_means`` of each game's pilot) misses the scores
    played by the least squares.

    Args:
        pilots: Per game, the (simulations, 2) scores of a pilot run at no strength shift.
        book: (games, 2) the book's team totals at the close.
        played: (games, 2) the scores played.
    """
    own = np.array([scores.mean(axis=0) for scores in pilots])
    lifted = np.array(
        [
            as_means(quote, scores.sum(axis=1), np.full(len(scores), 1 / len(scores)))
            for quote, scores in zip(book, pilots, strict=True)
        ]
    )
    found = minimize_scalar(
        lambda weight: ((played - target_scores(own, lifted, weight)) ** 2).sum(),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    return float(found.x)


def effective_number(weights: np.ndarray) -> float:
    """How many equally weighted simulated games the weighted ones are worth."""
    return float(weights.sum() ** 2 / (weights**2).sum())
