"""The fit's distribution: the pillars' own distributions, tilted to the fit's win chance.

The board's win chance is the EV fit's ``Fit Prob`` (``live_fit``); its projection and the
detail screen's curve come out of one distribution that agrees with it. Its shape is the
pillars' own distributions, the model's, the books' and the simulation's, pooled by the
weights they earned in the EV fit (``shares``): a logarithmic pool, the way ``fused_loc``
already blends the model with the books. The app's price has no distribution of its own; it
enters as the one exponential factor, ``exp(θ(x − line))``, that makes the push-void chance of
the offer's side equal the fit's Win %. ``Fit Mean``, the result's mean, is the board's
projection.

Why that factor: it adds a straight line to the pool's log-density and nothing else, the least
change to its shape that meets the honest fit (a Poisson stays a Poisson, a Normal keeps its
spread); it keeps the pool's support; and it is how the simulation already meets the book's
line (``simulation.anchor.weigh``). Rescaling each side of the line instead, the change
nearest in relative entropy, would leave a cliff at the line. The fit's number is never
touched: the owner forbids multiplying or shifting a probability, so the distribution changes
to meet it.

An offer is binned in whole units with the line on a bin edge, or at the centre of the push
bin when it is whole. The dashboard re-solves a curve from the persisted columns with
``curve``, so ``stamp`` reads its ``Fit Mean`` off the same call. The dashboard imports this
module: nothing here may import the simulation or construct ``Archive()``.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logit

from sportstradamus.blend import live_fit
from sportstradamus.helpers.distributions import apply_cdf_recal, ev_ceiling, predictive_cdf
from sportstradamus.helpers.io import SIM_LEG_KEYS
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION

# What ``stamp`` writes on each offer: the pillars' shares of its pool, then the curve's mean.
COLS: list[str] = ["Model Share", "Book Share", "Sim Share", "Fit Mean"]
# Bins either side of a parametric leg's mean, in its standard deviations: a tilt of
# TILT_SPAN spreads still finds its mass inside them.
GRID_SPAN_SD = 8.0
# The furthest the tilt may carry the pool, in its standard deviations. A fit further from the
# pillars than that is no distribution of theirs, and the offer is drawn none.
TILT_SPAN = 3.0
# One simulated game's share of its leg (1 / ``simulation.run.N_SIMS``). A bin no simulated
# game reached still holds a chance, which the parametric curve puts in its tail; the leg
# borrows one game's worth of that curve.
SIM_GAME_SHARE = 1 / 10_000
# The least mass in a bin of a parametric leg, the least normal float: a tail that floating
# point rounds to nothing, or a CDF that dips by an ulp from one edge to the next, never takes
# the pool to log(0).
_TAIL_FLOOR = np.finfo(float).tiny
# The most the tilted pool's log odds of the side may miss Fit Prob's: brentq's own tolerance
# leaves ~1e-11 on a pool with any spread, and the dashboard redraws to 1e-9.
_MEET_TOL = 1e-9

Record = Mapping[str, object] | pd.Series
# A parametric leg as ``predictive_cdf`` reads it: Dist, base mean, CV, shape, skew and gate.
Shape = tuple[str, float, float, float, float, float]


class Shares(NamedTuple):
    """Each pillar's weight in an offer's pool, summing to 1."""

    model: float
    book: float
    sim: float


@dataclass(frozen=True)
class Curve:
    """One offer's fit distribution on its bins, beside the legs it pools.

    Attributes:
        centers: (bins,) the bin centres, a unit apart.
        model: (bins,) the served model's mass per bin, summing to 1; on a book-fallback row
            the books' leg, the price it served.
        book: (bins,) the books', the same way; zeros where they gave none.
        sim: (bins,) the simulation's, the same way.
        shares: The weights the pool gave the legs: a leg the offer lacks gave its share to
            the rest, and a book-fallback row's model and books, one leg, share one weight.
        fit: (bins,) the tilted pool, summing to 1.
        line: The offer's line.
    """

    centers: np.ndarray
    model: np.ndarray
    book: np.ndarray
    sim: np.ndarray
    shares: Shares
    fit: np.ndarray
    line: float

    @property
    def mean(self) -> float:
        """The fit's mean, the board's projection."""
        return float(self.centers @ self.fit)

    @property
    def push(self) -> float:
        """The fit's chance of landing on the line; 0 unless the line is whole."""
        return float(self.fit[self.centers == self.line].sum())

    def win(self, bet: str) -> float:
        """The chance the side ``bet`` names wins, a push voided."""
        over = self.fit[self.centers > self.line].sum()
        under = self.fit[self.centers < self.line].sum()
        return float((over if bet == "Over" else under) / (over + under))


def _shapes(row: Record) -> tuple[Shape | None, Shape | None]:
    """The served model's and the books' predictive distributions of the offer.

    The served model's base mean is its ``Projection`` before the gate. Either is None where
    the offer lacks it: the first on a book-fallback row, which served no model, the second
    where the books gave no price or their read stopped at ``ev_ceiling``.
    """
    book = None
    # A read at get_ev's ceiling is a bound on the books' price, not their mean: a hurdle cell's
    # gate above their zero chance stops it there, on a tail no book priced.
    if pd.notna(row["Book Base Mean"]) and row["Book Base Mean"] < ev_ceiling(row["Line"]):
        book = (
            row["Dist"],
            row["Book Base Mean"],
            row["CV"],
            row["Book Param"],
            row["Book Skew"],
            row["Book Gate"],
        )
    if row["Model Version"] == BOOK_FALLBACK_VERSION:
        return None, book
    gate = 0.0 if pd.isna(row["Gate"]) else row["Gate"]
    mean = row["Projection"] / (1 - gate)
    return (row["Dist"], mean, row["CV"], row["Model Param"], row["Served Skew"], gate), book


def _reach(shape: Shape) -> tuple[float, float]:
    """The values a parametric leg's mass, and a tilt of it, reach.

    ``GRID_SPAN_SD`` of its spreads either side of its mean, floored at 0 on every family but
    SkewNormal and reaching down to 0 under a gate.
    """
    dist, mean, cv, param, _, gate = shape
    if dist == "SkewNormal":
        # Its skew only narrows a SkewNormal below its sigma.
        spread = mean * cv if pd.isna(param) else param
    elif dist in ("Gamma", "ZAGamma"):
        spread = mean * cv if pd.isna(param) else mean / np.sqrt(param)
    elif pd.isna(param):
        # predictive_cdf's defaults, NegBin's r = 1/cv and DPO's phi = 1/(1 + cv·mean), share
        # this variance.
        spread = np.sqrt(mean * (1 + cv * mean))
    else:
        spread = np.sqrt(mean / param if dist == "DPO" else mean * (1 + mean / param))
    low = mean - GRID_SPAN_SD * spread
    if dist != "SkewNormal":
        low = max(low, 0.0)
    if gate > 0:
        low = min(low, 0.0)
    return low, mean + GRID_SPAN_SD * spread


def _binned(edges: np.ndarray, shape: Shape, blob: object) -> np.ndarray | None:
    """A parametric leg's mass in each bin: its CDF's rise across it.

    The CDF goes through the recal map ``blob`` first, where it is a JSON one. None for a
    family ``predictive_cdf`` cannot rebuild.
    """
    try:
        cdf = predictive_cdf(edges, *shape)
    except ValueError:
        # A Mixture's record keeps no component parameters: the offer falls back on its others.
        return None
    recal = json.loads(blob) if isinstance(blob, str) else None
    rise = np.fmax(np.diff(apply_cdf_recal(recal, cdf)), _TAIL_FLOOR)
    return rise / rise.sum()


def _legs(
    row: Record, leg: Record | None, line: float
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None] | None:
    """The offer's bin centres, and the model's, the books' and the simulation's mass in them.

    A leg the offer lacks is None; with none of the three, the whole is None.
    """
    model, book = _shapes(row)
    reaches = [_reach(shape) for shape in (model, book) if shape is not None]
    if leg is not None:
        reaches.append((np.min(leg["Values"]), np.max(leg["Values"])))
    if not reaches:
        return None
    lows, highs = zip(*reaches, strict=True)
    origin = line if line.is_integer() else line + 0.5
    first, last = np.floor(np.array([min(lows), max(highs)]) - origin + 0.5)
    centers = origin + np.arange(first, last + 1)
    edges = np.append(centers - 0.5, centers[-1] + 0.5)
    book_mass = None if book is None else _binned(edges, book, None)
    # A book-fallback row served the books' price: their leg is its model.
    model_mass = book_mass if model is None else _binned(edges, model, row["Model PIT Recal"])
    if leg is None:
        return centers, model_mass, book_mass, None
    slot = (np.floor(np.asarray(leg["Values"], dtype=float) - origin + 0.5) - first).astype(int)
    drawn = np.bincount(slot, np.asarray(leg["Mass"], dtype=float), len(centers))
    sim_mass = drawn / drawn.sum()
    # A row that lacks the model's curve (the books' on a fallback row) lacks the books' too:
    # its simulation's leg pools alone, with no other leg for an empty bin to zero.
    if model_mass is not None:
        sim_mass = (1 - SIM_GAME_SHARE) * sim_mass + SIM_GAME_SHARE * model_mass
    return centers, model_mass, book_mass, sim_mass


def _tilt(
    log_pool: np.ndarray, centers: np.ndarray, line: float, bet: str, fit_prob: float
) -> np.ndarray | None:
    """The pool tilted until ``bet`` wins with ``fit_prob``, push voided; None where none can.

    ``log_pool`` is the pool's log mass per bin, up to a constant. The tilt is solved in the
    pool's standard deviations, on the log scale.
    """
    over, under = centers > line, centers < line
    if pd.isna(fit_prob) or not (over.any() and under.any()):
        return None
    pool = np.exp(log_pool - np.logaddexp.reduce(log_pool))
    gap = (centers - line) / np.sqrt(pool @ (centers - centers @ pool) ** 2)
    target = logit(fit_prob if bet == "Over" else 1 - fit_prob)

    # np.logaddexp.reduce over scipy's logsumexp: a tenth of the cost, called ~30 times an offer.
    def excess(spreads: float) -> float:
        tilted = log_pool + spreads * gap
        return np.logaddexp.reduce(tilted[over]) - np.logaddexp.reduce(tilted[under]) - target

    if excess(-TILT_SPAN) > 0 or excess(TILT_SPAN) < 0:
        return None
    spreads = brentq(excess, -TILT_SPAN, TILT_SPAN)
    # A pool on one value (a served mean of 0) keeps only the floor's mass elsewhere and next to
    # no spread, so the tilt leaps past Fit Prob inside brentq's tolerance: a root that misses
    # it is no curve.
    if not abs(excess(spreads)) <= _MEET_TOL:
        return None
    tilted = log_pool + spreads * gap
    return np.exp(tilted - np.logaddexp.reduce(tilted))


def curve(row: Record, leg: Record | None) -> Curve | None:
    """One offer's fit distribution: its pillars' log pool, tilted to ``Fit Prob``.

    The bins run whole units over every leg's reach: ``GRID_SPAN_SD`` of a parametric leg's
    spreads either side of its mean (floored at 0 on every family but SkewNormal, and reaching
    down to 0 under a gate), and every value the simulation drew. A parametric leg's mass in a
    bin is its CDF's rise across it, the served model's through its recal map; a family
    ``predictive_cdf`` cannot rebuild gives none. The simulation's is the ``Mass`` of its
    ``Values`` in it, with ``SIM_GAME_SHARE`` of the model's curve mixed in. The pool weighs
    each leg's log mass by the row's share of it. A leg the offer lacks is left out and the
    rest renormalised; a book-fallback row's model is the books' leg, so it takes both shares.
    Where no leg with a share is left, the model has it all.

    Args:
        row: A scored record or a board row: ``Bet``, ``Line``, ``Fit Prob``, the shares
            (``shares``), ``Dist``, ``CV`` and ``Model Version``; the served model's
            ``Projection``, ``Gate``, ``Model Param``, ``Served Skew`` and ``Model PIT Recal``
            (a JSON map or None); and the books' ``Book Base Mean`` (NaN where they gave no
            price), ``Book Param``, ``Book Skew`` and ``Book Gate``.
        leg: The simulation's distribution of the offer's player and market, its ``Values``
            weighted by ``Mass``; None where it priced none.

    Returns:
        None with no leg to pool, with no ``Fit Prob``, with no bin on a side of the line, or
        where no tilt within ``TILT_SPAN`` spreads meets ``Fit Prob``.
    """
    line = float(row["Line"])
    legs = _legs(row, leg, line)
    if legs is None:
        return None
    centers, *masses = legs
    share = np.array([row["Model Share"], row["Book Share"], row["Sim Share"]])
    share = share * [mass is not None for mass in masses]
    if row["Model Version"] == BOOK_FALLBACK_VERSION:
        share = np.array([share[0] + share[1], 0.0, share[2]])
    if share.sum() == 0:
        if masses[0] is None:
            return None
        share = np.array([1.0, 0.0, 0.0])
    share = share / share.sum()
    # A simulation's leg pooled alone keeps its empty bins at 0.
    with np.errstate(divide="ignore"):
        log_pool = sum(
            weight * np.log(mass) for weight, mass in zip(share, masses, strict=True) if weight > 0
        )
    fit = _tilt(log_pool, centers, line, row["Bet"], row["Fit Prob"])
    if fit is None:
        return None
    model, book, sim = (np.zeros(len(centers)) if mass is None else mass for mass in masses)
    return Curve(centers, model, book, sim, Shares(*share), fit, line)


def shares(offers: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Each pillar's share of an offer's pool: its part of the weight the fit earned.

    Per offer, from its stratum's row of ``table``: the model's weight, ``w_model``
    (``w_fb`` on a book-fallback row), the books' ``w_book`` and the simulation's ``w_sim``,
    each over their sum. A pillar counts only where it priced the offer (``Win Prob``,
    ``Book Prob``, ``Sim Prob``); a negative or unfitted weight counts as none. Where nothing
    counts, or ``table`` has no row for the offer's stratum, the model has it all: the model
    alone until the fit earns the pillars weights.

    Args:
        offers: Offers as ``live_fit`` reads them.
        table: A ``live_fit.fit`` table.

    Returns:
        ``Model Share``, ``Book Share`` and ``Sim Share`` on ``offers``' index, each row
        summing to 1.
    """
    served = offers["Model Version"].ne(BOOK_FALLBACK_VERSION).to_numpy()
    priced = offers[["Win Prob", "Book Prob", "Sim Prob"]].notna().to_numpy()
    weight = np.zeros((len(offers), 3))
    for in_stratum, fitted in live_fit.strata(offers, table):
        w_book, w_model, w_fb, w_sim = np.fmax(
            [fitted.w_book, fitted.w_model, fitted.w_fb, fitted.w_sim], 0.0
        )
        earned = np.where(served[in_stratum, None], [w_model, w_book, w_sim], [w_fb, w_book, w_sim])
        weight[in_stratum] = earned * priced[in_stratum]
    weight[weight.sum(axis=1) == 0] = [1.0, 0.0, 0.0]
    return pd.DataFrame(
        weight / weight.sum(axis=1, keepdims=True), index=offers.index, columns=COLS[:3]
    )


def stamp(offers: pd.DataFrame, table: pd.DataFrame, legs: pd.DataFrame) -> pd.DataFrame:
    """``COLS`` for each offer: the pillars' shares of its curve and the curve's mean.

    Args:
        offers: Offers as ``live_fit`` reads them, priced (``Fit Prob``), with the columns
            ``curve`` reads (all but the shares, which ``shares`` adds) and a leg's keys:
            ``Date``, ``Player`` and ``Stat`` (the archive's market name).
        table: The ``live_fit.fit`` table that priced them.
        legs: The simulation's legs, one a ``League``, ``Date``, ``Player`` and ``Stat``,
            each its ``Values`` and their ``Mass``; possibly empty. An offer meets its leg on
            all four keys, by equal values.

    Returns:
        ``COLS`` on ``offers``' index; ``Fit Mean`` is ``curve``'s mean, NaN where it has
        none.
    """
    stamped = shares(offers, table)
    leg_of = {tuple(leg[key] for key in SIM_LEG_KEYS): leg for leg in legs.to_dict("records")}
    rows = offers.assign(**stamped).to_dict("records")
    fits = [curve(row, leg_of.get(tuple(row[key] for key in SIM_LEG_KEYS))) for row in rows]
    return stamped.assign(**{"Fit Mean": [np.nan if fit is None else fit.mean for fit in fits]})
