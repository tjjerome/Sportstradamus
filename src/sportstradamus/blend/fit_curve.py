"""The fit's distribution: one curve a player-market, the pillars tilted to its offers' fit.

The board's win chances and projection come out of one distribution per player-market (a
player's stat on a game date), which every line either app posts of it reads off. Its shape is
the pillars' own distributions, the model's, the books' and the simulation's, pooled by the
weights they earned in the EV fit (``shares``): each offer's logarithmic pool, the way
``fused_loc`` already blends the model with the books, averaged over the player-market's
offers. The app's price has no distribution of its own; it enters as the one exponential
factor (``tilt``) that brings the curve's push-voided chance of each offer's Over nearest that
offer's own fitted chance (``live_fit.score``, which the run keeps as ``Offer Fit Prob``).
Every offer's ``Fit Prob`` is then read off the curve, and the curve's median, ``Fit Median``,
is the board's Projection: it sits on the side the curve favours at every line, where the
mean, ``Fit Mean`` (which ``pillar_scores`` grades), need not.

A player-market is binned in whole units, on one lattice that puts every whole line at the
centre of its push bin and every other line on a bin edge; incompatible ladders split bins at their extra
fractional cuts (e.g. NBA fantasy points at 32.15 and 32.5). The bins start no
lower than the one holding 0, which takes every leg's chance below it: the board shows no
negative yards or fantasy points. The dashboard draws a curve again from the persisted columns
with ``curve``, so ``stamp`` reads its columns off the same call. The dashboard imports this
module: nothing here may import the simulation or construct ``Archive()``.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import compress

import numpy as np
import pandas as pd

from sportstradamus.blend import live_fit, tilt
from sportstradamus.helpers.distributions import (
    apply_cdf_recal,
    ev_ceiling,
    predictive_cdf,
    skewnormal_params_from_moments,
)
from sportstradamus.helpers.io import SIM_LEG_KEYS
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION

# What a scoring run writes on each player offer: the pillars' shares of its pool, then the
# mean and median of its player-market's curve.
COLS: list[str] = ["Model Share", "Book Share", "Sim Share", "Fit Mean", "Fit Median"]
# Bins either side of a parametric leg's mean, in its standard deviations: a tilt of
# tilt.TILT_SPAN spreads still finds its mass inside them.
GRID_SPAN_SD = 8.0
# One simulated game's share of its leg (1 / ``simulation.run.N_SIMS``). A bin no simulated
# game reached still holds a chance, which the parametric curve puts in its tail; the leg
# borrows one game's worth of that curve.
SIM_GAME_SHARE = 1 / 10_000
# A SkewNormal at the skew clamp, at unit variance: its scale and shape. The books' moment match
# clips a skew past the family's bound to it and keeps the variance, which leaves a half-normal
# with a wall no chance passes.
_CLAMP_SCALE, _CLAMP_SHAPE = skewnormal_params_from_moments(1.0, 1.0)

Record = Mapping[str, object] | pd.Series
# A parametric leg as ``predictive_cdf`` reads it: Dist, base mean, CV, shape, skew and gate.
Shape = tuple[str, float, float, float, float, float]


@dataclass(frozen=True)
class Curve:
    """A player-market's fit distribution on its bins, which every line of it reads off.

    Attributes:
        centers: (bins,) the bin centres, none below the bin holding 0.
        fit: (bins,) the tilted pool, summing to 1.
        cuts: Exact boundaries where extra thresholds split a unit bin.
    """

    centers: np.ndarray
    fit: np.ndarray
    cuts: np.ndarray | None = None

    @property
    def edges(self) -> np.ndarray:
        """Exact boundaries including off-grid fantasy score thresholds."""
        if self.cuts is not None:
            return self.cuts
        return np.append(self.centers[0] - 0.5, self.centers + 0.5)

    @property
    def mean(self) -> float:
        """The fit's mean, ``Fit Mean``."""
        return float(self.centers @ self.fit)

    @property
    def median(self) -> float:
        """The fit's median, ``Fit Median``: the board's Projection.

        Read inside the bin where the fit's CDF crosses ½, as if the bin's chance were spread
        evenly across the values it holds, so it lies over a line just when the curve favours
        its Over. The bin holding 0 holds none below it.
        """
        cdf = np.cumsum(self.fit)
        at = int(np.searchsorted(cdf, 0.5))
        edges = self.edges
        high = edges[at + 1]
        width = high - max(edges[at], 0.0)
        return float(high - (cdf[at] - 0.5) / self.fit[at] * width)

    def push(self, line: float) -> float:
        """The fit's chance of landing on ``line``; 0 unless the line is whole."""
        return float(self.fit[self.centers == line].sum())

    def win(self, line: float, bet: str) -> float:
        """The chance the side ``bet`` names wins at ``line``, a push voided."""
        over = self.fit[self.centers > line].sum()
        under = self.fit[self.centers < line].sum()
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
        param, skew = row["Book Param"], row["Book Skew"]
        # The log pool keeps no chance a leg denies, so a wall would cut the curve off where the
        # books priced no tail: a clamped leg is read as the Normal of its mean and spread.
        if np.isclose(abs(skew), _CLAMP_SHAPE):
            param, skew = param / _CLAMP_SCALE, 0.0
        book = (row["Dist"], row["Book Base Mean"], row["CV"], param, skew, row["Book Gate"])
    if row["Model Version"] == BOOK_FALLBACK_VERSION:
        return None, book
    gate = 0.0 if pd.isna(row["Gate"]) else row["Gate"]
    mean = row["Projection"] / (1 - gate)
    return (row["Dist"], mean, row["CV"], row["Model Param"], row["Served Skew"], gate), book


def _reach(shape: Shape) -> tuple[float, float]:
    """The values a parametric leg's mass, and a tilt of it, reach.

    ``GRID_SPAN_SD`` of its spreads either side of its mean, floored at 0, and down to 0 under
    a gate.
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
    low = 0.0 if gate > 0 else max(mean - GRID_SPAN_SD * spread, 0.0)
    return low, mean + GRID_SPAN_SD * spread


def _binned(edges: np.ndarray, shape: Shape, blob: object) -> np.ndarray | None:
    """A parametric leg's mass in each bin: its CDF's rise across it, the first censored.

    The first bin takes all the leg's mass below its upper edge, a SkewNormal's chance below 0
    among it. The CDF goes through the recal map ``blob`` first, where it is a JSON one. None
    for a family ``predictive_cdf`` cannot rebuild.
    """
    try:
        cdf = predictive_cdf(edges, *shape)
    except ValueError:
        # A Mixture's record keeps no component parameters: the offer falls back on its others.
        return None
    recal = json.loads(blob) if isinstance(blob, str) else None
    rise = np.fmax(np.diff(apply_cdf_recal(recal, cdf)[1:], prepend=0.0), tilt.TAIL_FLOOR)
    return rise / rise.sum()


def _origin(lines: np.ndarray) -> float | None:
    """A bin centre of the unit lattice with every whole line a centre and every other an edge.

    None where no unit lattice holds every line.
    """
    whole = lines == np.round(lines)
    origin = lines[whole][0] if whole.any() else lines[0] + 0.5
    steps = lines - origin - np.where(whole, 0.0, 0.5)
    return float(origin) if np.allclose(steps, np.round(steps), rtol=0) else None


def _bins(
    lines: np.ndarray, low: float, high: float, origin: float | None
) -> tuple[np.ndarray, np.ndarray]:
    # Keep every established lattice unchanged. When two apps split a bin differently,
    # insert both cuts and mirror cuts in a push bin to keep its whole score at the centre.
    start = 0.0 if origin is None else origin
    first, last = np.floor(np.array([max(low, 0.0), high]) - start + 0.5)
    centers = start + np.arange(first, last + 1)
    edges = np.append(centers - 0.5, centers[-1] + 0.5)
    if origin is None:
        cuts = lines[(lines != np.round(lines)) & (lines > edges[0]) & (lines < edges[-1])]
        mirror = cuts[np.isin(np.round(cuts), lines)]
        edges = np.unique(np.concatenate([edges, cuts, 2 * np.round(mirror) - mirror]))
        centers = (edges[1:] + edges[:-1]) / 2
    return centers, edges


def _log_pool(
    offer: Record,
    model: Shape | None,
    book: Shape | None,
    edges: np.ndarray,
    drawn: np.ndarray | None,
) -> np.ndarray | None:
    """One offer's log pool of its legs on the player-market's bins, up to a constant.

    A parametric leg's mass in a bin is its CDF's rise across it, the served model's through its
    recal map; a family ``predictive_cdf`` cannot rebuild gives none. The simulation's is
    ``drawn``, the ``Mass`` of its ``Values`` in each bin, with ``SIM_GAME_SHARE`` of the model's
    curve mixed in. The pool weighs each leg's log mass by the offer's share of it. A leg the
    offer lacks is left out and the rest renormalised; a book-fallback row's model is the books'
    leg, so it takes both shares. Where no leg with a share is left, the model has it all; None
    where the offer has no model either.
    """
    book_mass = None if book is None else _binned(edges, book, None)
    # A book-fallback row served the books' price: their leg is its model.
    model_mass = book_mass if model is None else _binned(edges, model, offer["Model PIT Recal"])
    sim_mass = drawn
    # A row that lacks the model's curve (the books' on a fallback row) lacks the books' too:
    # its simulation's leg pools alone, with no other leg for an empty bin to zero.
    if drawn is not None and model_mass is not None:
        sim_mass = (1 - SIM_GAME_SHARE) * drawn + SIM_GAME_SHARE * model_mass
    masses = (model_mass, book_mass, sim_mass)
    share = np.array([offer["Model Share"], offer["Book Share"], offer["Sim Share"]])
    share = share * [mass is not None for mass in masses]
    if offer["Model Version"] == BOOK_FALLBACK_VERSION:
        share = np.array([share[0] + share[1], 0.0, share[2]])
    if share.sum() == 0:
        if model_mass is None:
            return None
        share = np.array([1.0, 0.0, 0.0])
    share = share / share.sum()
    # A simulation's leg pooled alone keeps its empty bins at 0.
    with np.errstate(divide="ignore"):
        return sum(
            weight * np.log(mass) for weight, mass in zip(share, masses, strict=True) if weight > 0
        )


def steers(rows: pd.DataFrame) -> pd.Series:
    """Which rows give their player-market's curve a target.

    A posted side (``Offer Fit Prob`` present) but for a lone one priced under even
    (``live_fit.long_lone``), an alternate rung's long shot, which the EV fit reads high: on
    settled history a curve drawn to those too priced the lines beside them worse, and one that
    read them without a target priced them worse than their own offer's fit. So such a row
    keeps that fit and the curve is drawn without it (docs/handoffs/three-pillars.md 4.1).
    """
    return rows["Offer Fit Prob"].notna() & ~live_fit.long_lone(rows)


def curve(rows: pd.DataFrame, leg: Record | None) -> Curve | None:
    """A player-market's fit distribution: its offers' log pools, averaged and tilted to them.

    Its offers are the rows that steer it (``steers``), one an app and line; each gives the
    chance its Over hits, its two sides' averaged, and a line the app lists at two payouts the
    mean of its listings'. The bins run whole units over every offer's legs'
    reach, from no lower than the bin holding 0: ``GRID_SPAN_SD`` of a parametric leg's spreads
    either side of its mean (floored at 0, and down to 0 under a gate), and every value the
    simulation drew, one below 0 in the bin holding 0. Each offer's log pool (``_log_pool``, a
    listed-twice line's the mean of its listings') weighs alike in the average.

    Args:
        rows: Every row of one player-market, any app, line and side, each a scored record or
            a board row: ``Platform``, ``Line``, ``Bet``, ``Offer Fit Prob`` (NaN on a side the
            app does not post), ``Payout Over`` and ``Payout Under`` (NaN on a board written
            before it kept them), the shares (``shares``), ``Dist``, ``CV`` and
            ``Model Version``; the served model's ``Projection``, ``Gate``, ``Model Param``,
            ``Served Skew`` and ``Model PIT Recal`` (a JSON map or None); and the books'
            ``Book Base Mean`` (NaN where they gave no price), ``Book Param``, ``Book Skew``
            and ``Book Gate``. Read in one order whatever order they come in, so the dashboard
            redraws the run's curve from the board's rows.
        leg: The simulation's distribution of the player-market, its ``Values`` weighted by
            ``Mass``; None where it priced none.

    Returns:
        None with no offer, with no leg to pool, or where no
        tilt of the pool is the pillars' (``tilt.fit``).
    """
    posted = rows[steers(rows)].sort_values(["Platform", "Line", "Bet"])
    if posted.empty:
        return None
    over = posted["Offer Fit Prob"].where(posted["Bet"].eq("Over"), 1 - posted["Offer Fit Prob"])
    by_line = over.groupby([posted["Platform"], posted["Line"]])
    targets = by_line.mean()
    lines = targets.index.get_level_values("Line").to_numpy(dtype=float)
    line_of = by_line.ngroup().to_numpy()
    offers = posted.to_dict("records")
    shapes = [_shapes(offer) for offer in offers]
    reaches = [_reach(shape) for pair in shapes for shape in pair if shape is not None]
    if leg is not None:
        reaches.append((np.min(leg["Values"]), np.max(leg["Values"])))
    if not reaches:
        return None
    lows, highs = zip(*reaches, strict=True)
    origin = _origin(lines)
    centers, edges = _bins(lines, min(lows), max(highs), origin)
    drawn = None
    if leg is not None:
        values = np.asarray(leg["Values"], dtype=float)
        if origin is None:
            slot = np.searchsorted(edges[1:-1], values, side="right")
        else:
            # Keep exact boundary ties on the scoring run's original unit lattice.
            first = np.round(centers[0] - origin)
            slot = np.fmax(np.floor(values - origin + 0.5) - first, 0).astype(int)
        drawn = np.bincount(slot, np.asarray(leg["Mass"], dtype=float), len(centers))
        drawn = drawn / drawn.sum()
    pools = [
        _log_pool(offer, *pair, edges, drawn) for offer, pair in zip(offers, shapes, strict=True)
    ]
    kept = np.array([pool is not None for pool in pools])
    if not kept.any():
        return None
    # A line listed twice pools as the mean of its listings, so no listing's place in the rows
    # picks the curve: the board's rows come in another order than the run's records, and the
    # dashboard redraws from them.
    listings = pd.DataFrame(np.vstack(list(compress(pools, kept))))
    pool = listings.groupby(line_of[kept]).mean().mean().to_numpy()
    cuts = edges if origin is None else None
    fit = tilt.fit(pool, centers, lines, targets.to_numpy(), edges=cuts)
    return None if fit is None else Curve(centers, fit, cuts)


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


def stamp(offers: pd.DataFrame, legs: pd.DataFrame) -> pd.DataFrame:
    """Each offer's read of its player-market's curve: the curve's mean and median, and its side.

    Args:
        offers: Player offers as ``curve`` reads them, any apps, lines and sides, with a leg's
            keys: ``League``, ``Date``, ``Player`` and ``Stat`` (the archive's market name),
            which group them into player-markets.
        legs: The simulation's legs, one a ``League``, ``Date``, ``Player`` and ``Stat``,
            each its ``Values`` and their ``Mass``; possibly empty. A player-market meets its
            leg on all four keys, by equal values.

    Returns:
        On ``offers``' index: ``Fit Mean`` and ``Fit Median``, NaN where the player-market has
        no curve, and ``Curve Prob``, the curve's chance of the row's side at its line with a
        push voided, and the same curve’s ``Push Prob``, both NaN on a row that does not steer
        it (``steers``).
    """
    leg_of = {tuple(leg[key] for key in SIM_LEG_KEYS): leg for leg in legs.to_dict("records")}
    stamped = pd.DataFrame(
        np.nan, index=offers.index, columns=["Fit Mean", "Fit Median", "Curve Prob", "Push Prob"]
    )
    for key, rows in offers.groupby(SIM_LEG_KEYS, sort=False):
        fit = curve(rows, leg_of.get(key))
        if fit is None:
            continue
        stamped.loc[rows.index, "Fit Mean"] = fit.mean
        stamped.loc[rows.index, "Fit Median"] = fit.median
        posted = rows[steers(rows)]
        stamped.loc[posted.index, "Push Prob"] = [fit.push(line) for line in posted["Line"]]
        stamped.loc[posted.index, "Curve Prob"] = [
            fit.win(line, bet) for line, bet in zip(posted["Line"], posted["Bet"], strict=True)
        ]
    return stamped
