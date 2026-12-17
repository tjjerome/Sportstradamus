"""The tilt that takes a player-market's pooled pillars to its offers' fitted chances.

``fit`` multiplies the pool (``fit_curve``) by ``exp(θ₁z + θ₂z²)``, ``z`` a bin's standard score
under the pool, so the push-voided chance of each offer's Over comes as near the chance the EV
fit gave it as one curve allows, in log loss with each offer weighing alike. Over two lines or
more the pool may first be stretched: its values spread from its median on a log scale by a
factor ``s`` in ``STRETCH_SPAN``, 0 staying at 0, at a price in log loss of ``STRETCH_PRICE``
for each unit of log ``s``. One line says nothing of spread: there θ₂ is 0, ``s`` is 1 and the
tilt meets the offers' mean chance exactly.

Why that factor: it adds a straight line and a parabola to the pool's log-density and nothing
else, the least change to its shape that moves its mean and narrows its spread toward the
offers' (a Normal stays a Normal); at one line the straight line alone (a Poisson stays a
Poisson). It keeps the pool's support, and its straight line is how the simulation already meets
the book's line (``simulation.anchor.weigh``). Rescaling each side of a line instead, the change
nearest in relative entropy, would leave a cliff at every line. On settled history a tilt of the
mean alone priced alternate lines worse under every weighting of the offers, and one that may
narrow priced every kind of line no worse.

Why the stretch: no factor puts chance where the pool has none, and a log pool follows its
thinnest-tailed pillar, so where an app's alternate ladder runs far past it (a quarterback's
rushing yards) the curve missed the far rungs by up to 33 points. A parabola that widens outgrows
any tail heavier than a Normal's and raised a hump at the grid's edge; moving the values instead
keeps the pool's body and its zero. The price is fixed per unit of log ``s`` rather than growing
with it, so a player-market whose offers say little of spread (two apps near even at adjacent
lines) is not stretched at all, and a stretch goes no further than its offers pay for. The owner
forbids multiplying or shifting a probability, so the distribution changes to meet the fit.
Pure; the dashboard imports it through ``fit_curve``.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize
from scipy.special import logit

# The furthest the tilt's mean term may carry the pool, in its standard deviations. A fit
# further from the pillars than that is no distribution of theirs, and the player-market is
# drawn none.
TILT_SPAN = 3.0
# The spread term's range: it narrows a Normal pool to as little as half its standard
# deviation and never widens it, which the stretch does. A parabola that widens outgrows any
# tail heavier than a Normal's and raises a hump at the grid's edge (fit_curve.GRID_SPAN_SD): a
# back's receiving yards drew a median of 12 and a mean of 99.
SPREAD_SPAN = (-1.5, 0.0)
# The stretch's range: a value k times the pool's median moves to as far as k² times it.
STRETCH_SPAN = (1.0, 2.0)
# The log loss a fit pays per unit of log s. On settled history it stretched about 1 % of the
# NHL's and NBA's ladders, within noise of the narrowing tilt alone, and 11 % of the NFL's, which
# priced better at the posted line; at a lower price the stretch dragged the NHL's main lines
# toward their alternate rungs (docs/handoffs/three-pillars.md §4.1).
STRETCH_PRICE = 0.1
# The least median the stretch spreads from, the top of the bin holding 0 where the lines are
# whole or half: a count whose median sits inside that bin keeps it whole and spreads the rest.
STRETCH_FLOOR = 0.5
# The least mass in a bin, the least normal float: a tail that floating point rounds to nothing,
# or a CDF that dips by an ulp from one edge to the next, never takes a log to -inf. fit_curve
# floors its parametric legs' bins with it too.
TAIL_FLOOR = np.finfo(float).tiny
# The most the tilt of the mean may miss the log odds of the offers' mean chance: brentq's own
# tolerance leaves ~1e-11 on a pool with any spread, and the dashboard redraws to 1e-9.
_MEET_TOL = 1e-9


def fit(
    log_pool: np.ndarray,
    centers: np.ndarray,
    lines: np.ndarray,
    targets: np.ndarray,
    *,
    edges: np.ndarray | None = None,
) -> np.ndarray | None:
    """The pool tilted to the offers' chances of the Over; None where no tilt is the pillars'.

    First the tilt of the mean alone, solved so the curve gives the offers their mean chance:
    at one line that is the whole tilt. Over two lines or more (θ₁, θ₂, s) then minimise the
    offers' summed log loss plus the stretch's price from there, within ``TILT_SPAN``,
    ``SPREAD_SPAN`` and ``STRETCH_SPAN``.

    Args:
        log_pool: (bins,) the pool's log mass in each bin, up to a constant; -inf where it
            holds none.
        centers: (bins,) the bin centres.
        edges: Bin boundaries where the ladder needs finer than unit bins.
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
    if edges is None:
        edges = np.append(centers[0] - 0.5, centers + 0.5)
    below_edges = np.append(0.0, np.cumsum(pool))
    median = max(np.interp(0.5, below_edges, edges), STRETCH_FLOOR)
    # The pool's CDF through its bins' edges, a monotone cubic: read straight across each bin,
    # the stretched bins that share one of the pool's would take equal chances, a staircase.
    cdf = PchipInterpolator(edges, below_edges)

    def tilted(theta1: float, theta2: float = 0.0, stretch: float = 1.0) -> np.ndarray:
        # Unstretched, the pool itself: read back through its CDF, its far tail would round away.
        base = log_pool
        if stretch > 1:
            # Each bin's top edge u takes the pool's CDF at median·(u / median)^(1 / s): the
            # first bin takes all below, and what passes the last bin is dropped.
            below = cdf(median * (edges[1:] / median) ** (1 / stretch))
            base = np.log(np.fmax(np.diff(below, prepend=0.0), TAIL_FLOOR))
        return base + theta1 * z + theta2 * z * z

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
    theta = np.array([brentq(excess, -TILT_SPAN, TILT_SPAN), 0.0, 1.0])
    # A pool on one value (a served mean of 0) keeps only the floor's mass elsewhere and next to
    # no spread, so the tilt leaps past the target inside brentq's tolerance: a root that misses
    # it is no curve.
    if not abs(excess(theta[0])) <= _MEET_TOL:
        return None
    if len(np.unique(lines)) > 1:

        def loss(theta: np.ndarray) -> float:
            over, under = sides(tilted(*theta))
            return STRETCH_PRICE * np.log(theta[2]) - (targets @ over + (1 - targets) @ under)

        bounds = [(-TILT_SPAN, TILT_SPAN), SPREAD_SPAN, STRETCH_SPAN]
        theta = minimize(loss, theta, method="L-BFGS-B", bounds=bounds).x
        if np.isclose(abs(theta[0]), TILT_SPAN):
            return None
    log_fit = tilted(*theta)
    return np.exp(log_fit - np.logaddexp.reduce(log_fit))
