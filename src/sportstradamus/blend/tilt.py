"""The tilt that takes a player-market's pooled pillars to its offers' fitted chances.

``fit`` multiplies the pool (``fit_curve``) by ``exp(θ₁z + θ₂z²)``, ``z`` a bin's standard score
under the pool, so the push-voided chance of each offer's Over comes as near the chance the EV
fit gave it as one curve allows, in log loss with each offer weighing alike. One line says
nothing of spread: there θ₂ is 0 and the tilt meets the offers' mean chance exactly.

Why that factor: it adds a straight line and a parabola to the pool's log-density and nothing
else, the least change to its shape that moves its mean and narrows its spread toward the
offers' (a Normal stays a Normal); at one line the straight line alone (a Poisson stays a
Poisson). It keeps the pool's support, and its straight line is how the simulation already meets
the book's line (``simulation.anchor.weigh``). Rescaling each side of a line instead, the change
nearest in relative entropy, would leave a cliff at every line. On settled history a tilt of the
mean alone priced alternate lines worse under every weighting of the offers, and one that may
narrow priced every kind of line no worse. The owner forbids multiplying or shifting a
probability, so the distribution changes to meet the fit. Pure; the dashboard imports it through
``fit_curve``.
"""

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import logit

# The furthest the tilt's mean term may carry the pool, in its standard deviations. A fit
# further from the pillars than that is no distribution of theirs, and the player-market is
# drawn none.
TILT_SPAN = 3.0
# The spread term's range: it narrows a Normal pool to as little as half its standard
# deviation and never widens it. A parabola that widens outgrows any tail heavier than a
# Normal's and raises a hump at the grid's edge (fit_curve.GRID_SPAN_SD): a back's receiving
# yards drew a median of 12 and a mean of 99. Widening also priced worse on settled history,
# where it mostly fitted two apps that each price their own line near even.
SPREAD_SPAN = (-1.5, 0.0)
# The most the tilt of the mean may miss the log odds of the offers' mean chance: brentq's own
# tolerance leaves ~1e-11 on a pool with any spread, and the dashboard redraws to 1e-9.
_MEET_TOL = 1e-9


def fit(
    log_pool: np.ndarray, centers: np.ndarray, lines: np.ndarray, targets: np.ndarray
) -> np.ndarray | None:
    """The pool tilted to the offers' chances of the Over; None where no tilt is the pillars'.

    First the tilt of the mean alone, solved so the curve gives the offers their mean chance:
    at one line that is the whole tilt. Over two lines or more (θ₁, θ₂) then minimise the
    offers' summed log loss from there, within ``TILT_SPAN`` and ``SPREAD_SPAN``.

    Args:
        log_pool: (bins,) the pool's log mass in each bin, up to a constant; -inf where it
            holds none.
        centers: (bins,) the bin centres, a unit apart.
        lines: Each offer's line.
        targets: Each offer's fitted chance its Over hits, a push voided.

    Returns:
        (bins,) the tilted pool, summing to 1. None where the pool gives one side of a line no
        chance, where no tilt of the mean within ``TILT_SPAN`` meets the offers' mean chance,
        or where the fit's mean term runs to ``TILT_SPAN``.
    """
    pool = np.exp(log_pool - np.logaddexp.reduce(log_pool))
    mean = centers @ pool
    z = (centers - mean) / np.sqrt(pool @ (centers - mean) ** 2)

    def tilted(theta1: float, theta2: float = 0.0) -> np.ndarray:
        return log_pool + theta1 * z + theta2 * z * z

    # Each offer's log chance of its Over and of its Under, a push voided. np.logaddexp.reduce
    # over scipy's logsumexp: a tenth of the cost, called ~30 times a line.
    def sides(log_mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        over = np.array([np.logaddexp.reduce(log_mass[centers > line]) for line in lines])
        under = np.array([np.logaddexp.reduce(log_mass[centers < line]) for line in lines])
        both = np.logaddexp(over, under)
        return over - both, under - both

    # No tilt gives a side of a line any chance where the pool gives it none.
    if not np.isfinite(sides(log_pool)).all():
        return None
    target = logit(targets.mean())

    def excess(theta1: float) -> float:
        over, under = sides(tilted(theta1))
        return np.logaddexp.reduce(over) - np.logaddexp.reduce(under) - target

    if excess(-TILT_SPAN) > 0 or excess(TILT_SPAN) < 0:
        return None
    theta = np.array([brentq(excess, -TILT_SPAN, TILT_SPAN), 0.0])
    # A pool on one value (a served mean of 0) keeps only the floor's mass elsewhere and next to
    # no spread, so the tilt leaps past the target inside brentq's tolerance: a root that misses
    # it is no curve.
    if not abs(excess(theta[0])) <= _MEET_TOL:
        return None
    if len(np.unique(lines)) > 1:

        def loss(theta: np.ndarray) -> float:
            over, under = sides(tilted(*theta))
            return -(targets @ over + (1 - targets) @ under)

        theta = minimize(
            loss, theta, method="L-BFGS-B", bounds=[(-TILT_SPAN, TILT_SPAN), SPREAD_SPAN]
        ).x
        if np.isclose(abs(theta[0]), TILT_SPAN):
            return None
    log_fit = tilted(*theta)
    return np.exp(log_fit - np.logaddexp.reduce(log_fit))
