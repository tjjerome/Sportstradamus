"""The pair model's fit: a league's table from its settled pairs at posted lines.

``fit`` estimates the constants ``prediction.pair_correlation.correlation`` looks a pair up
by: each market pair's with the roles pooled, then each role cell's around it, each level held
toward zero by its own spread. ``fit_share_slopes`` and ``fit_link_slopes`` put a league's
slopes on top (docs/handoffs/pair-correlation.md section 4). ``training.pair_fit`` builds the
pairs and refits each league's table with these.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from sportstradamus.prediction.joint import bivariate_density, pair_excess
from sportstradamus.prediction.pair_correlation import (
    MAX_ETA,
    MIX_START,
    RHO_MAX,
    ROLE_SHARES,
    LeagueTable,
    Slope,
)

# A cell or market pair with fewer settled pairs than this gets no constant of its own.
MIN_CELL_PAIRS = 30
# The ridge holding a slope at zero, per SD of the value it reads (a role share or a link): the
# penalty is this times the slope squared, heavy enough that only a well-sampled cell or market
# pair moves off its constant.
SLOPE_RIDGE = 300.0
# A cell or market pair gets a slope only with this many pairs, and only where its value's SD
# passes ``MIN_SLOPE_SPREAD``: a value that barely varies tells no slope from the constant.
MIN_SLOPE_PAIRS = 300
MIN_SLOPE_SPREAD = 0.01
# ``fit`` finds its constants by this many scoring steps, none longer than ``_MAX_STEP``, so
# a constant can travel from zero to the bound; the research fit took the same.
_SCORING_STEPS = 10
_MAX_STEP = 0.5
# ``fit`` holds each constant by halving the bound's range this many times, to far finer than
# the four decimals a table keeps.
_HALVINGS = 40
# The fit's floor under an outcome's chance, so no single pair costs an unbounded loss.
_MIN_CHANCE = 1e-9


class _Points(NamedTuple):
    """Settled pairs as the copula scores them: one row a pair, or a support point of many."""

    p_a: np.ndarray
    p_b: np.ndarray
    z_a: np.ndarray
    z_b: np.ndarray
    over_a: np.ndarray
    over_b: np.ndarray


def _keys(pairs: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Each pair's cell and market pair, as a table names them."""
    ordered = np.sort(pairs[["market_a", "market_b"]].to_numpy(str), axis=1)
    side_a = pairs["scope"] + "|" + pairs["role_a"] + "|" + pairs["market_a"]
    return (
        side_a + "|" + pairs["role_b"] + "|" + pairs["market_b"],
        pairs["scope"] + "|" + ordered[:, 0] + "|" + ordered[:, 1],
    )


def _points(pairs: pd.DataFrame) -> _Points:
    p_a, p_b = pairs["p_a"].to_numpy(float), pairs["p_b"].to_numpy(float)
    over_a, over_b = pairs["over_a"].to_numpy(bool), pairs["over_b"].to_numpy(bool)
    return _Points(p_a, p_b, norm.ppf(p_a), norm.ppf(p_b), over_a, over_b)


def _chance_and_score(points: _Points, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each point's outcome chance under the copula at ``RHO_MAX * tanh(eta)``.

    Returns:
        The chances, and each log chance's derivative in ``eta``.
    """
    squashed = np.tanh(eta)
    rho = RHO_MAX * squashed
    both = points.p_a * points.p_b + pair_excess(points.z_a, points.z_b, rho)
    over_a, over_b = points.over_a, points.over_b
    chance = np.select(
        [over_a & over_b, over_a, over_b],
        [both, points.p_a - both, points.p_b - both],
        1 - points.p_a - points.p_b + both,
    )
    chance = np.clip(chance, _MIN_CHANCE, 1)
    # More correlation makes the two outcomes where the legs agree likelier, the others rarer.
    agree = np.where(over_a == over_b, 1.0, -1.0)
    density = bivariate_density(points.z_a, points.z_b, rho)
    return chance, agree * density / chance * RHO_MAX * (1 - squashed**2)


def _coefficient(
    pairs: pd.DataFrame, offset: np.ndarray, design: np.ndarray, ridge: float
) -> float:
    """The ``theta`` that fits some settled pairs best at ``eta = offset + design * theta``.

    A pair lands in one of four outcomes, each leg over or under, and the copula at
    ``RHO_MAX * tanh(eta)`` gives each its chance. ``theta`` maximises the log likelihood of the
    outcomes seen, less ``ridge * theta**2``.
    """
    points = _points(pairs)

    def penalized_loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        chance, score = _chance_and_score(points, offset + design * theta)
        return (
            -np.log(chance).sum() + ridge * theta @ theta,
            -(design * score).sum() + 2 * ridge * theta,
        )

    best = minimize(
        penalized_loss, np.zeros(1), jac=True, method="L-BFGS-B", bounds=[(-MAX_ETA, MAX_ETA)]
    )
    return float(best.x[0])


def _slope(pairs: pd.DataFrame, offset: np.ndarray, values: np.ndarray) -> Slope | None:
    """The slope on ``values`` about their mean that fits ``pairs`` best on top of ``offset``.

    It is fitted a standard deviation of the values at a time and held toward zero by
    ``SLOPE_RIDGE``; a blank value pairs as the mean does. There is none for fewer than
    ``MIN_SLOPE_PAIRS`` pairs, or for values whose deviation does not pass
    ``MIN_SLOPE_SPREAD``.
    """
    if len(pairs) >= MIN_SLOPE_PAIRS:
        center, spread = np.nanmean(values), np.nanstd(values)
        if spread > MIN_SLOPE_SPREAD:
            standardized = np.nan_to_num((values - center) / spread)
            beta = _coefficient(pairs, offset, standardized, SLOPE_RIDGE)
            return {"center": float(center), "slope": beta / spread}
    return None


def _kept(
    points: _Points,
    n: np.ndarray,
    code: np.ndarray,
    names: pd.Index,
    offset: np.ndarray,
    eligible: np.ndarray,
) -> np.ndarray:
    """Each key's constant on top of ``offset``, held toward zero by its scope's spread.

    Each key's best constant comes by scoring steps on every key at once, with its information
    (its points' summed squared scores, ``n`` pairs a point). tau^2, the spread of a scope's
    constants, is found from them by moments: their information-weighted squares, less what
    their noise alone puts there. An ``eligible`` key with ``MIN_CELL_PAIRS`` pairs or more
    keeps the constant that maximises its pairs' log likelihood less eta^2 / (2 tau^2). Where
    the log likelihood is quadratic that is information * tau^2 / (information * tau^2 + 1) of
    its best constant; near the bound, where tanh flattens and the information is small, its
    pairs still rule out a weak correlation. Every other key keeps nothing.

    Args:
        points: The support points.
        n: Each point's pairs.
        code: Each point's key, as an index into ``names``.
        names: The keys, ``scope|...``.
        offset: Each point's eta before this level.
        eligible: Per key, whether it may keep anything.

    Returns:
        Each key's kept constant.
    """
    eta = np.zeros(len(names))
    for _ in range(_SCORING_STEPS):
        _, score = _chance_and_score(points, offset + eta[code])
        total = np.bincount(code, n * score, len(names))
        information = np.bincount(code, n * score**2, len(names))
        step = np.divide(total, information, out=np.zeros(len(names)), where=information > 0)
        eta = np.clip(eta + np.clip(step, -_MAX_STEP, _MAX_STEP), -MAX_ETA, MAX_ETA)
    live = eligible & (np.bincount(code, n, len(names)) >= MIN_CELL_PAIRS) & (information > 0)
    scope = names.str.split("|", n=1).str[0].to_numpy()
    precision = np.zeros(len(names))
    for which in np.unique(scope[live]):
        own = live & (scope == which)
        spread = (information[own] @ eta[own] ** 2 - own.sum()) / information[own].sum()
        if spread > 0:
            precision[own] = 1 / spread
    # The kept constant is where a key's summed score less eta / tau^2 crosses zero.
    low, high = np.full(len(names), -MAX_ETA), np.full(len(names), MAX_ETA)
    for _ in range(_HALVINGS):
        middle = (low + high) / 2
        _, score = _chance_and_score(points, offset + middle[code])
        rising = np.bincount(code, n * score, len(names)) > middle * precision
        low, high = np.where(rising, middle, low), np.where(rising, high, middle)
    return np.where(precision > 0, (low + high) / 2, 0.0)


def fit(counts: pd.DataFrame) -> LeagueTable:
    """A league's table from its settled pairs at posted lines, counted.

    Two levels: each market pair's constant with the roles pooled, then each role cell's
    increment on top of it, each kept by its own level's spread (``_kept``), so a level with
    no spread adds nothing and no league-specific number goes in. A cell alone in its market
    pair is that pair: its increment would only re-fit the pair's shrinkage.

    Args:
        counts: One row a support point: its ``scope``, each side's ``role_*`` and
            ``market_*``, chance to go over ``p_*`` and whether it did ``over_*``, and ``n``
            the pairs that landed there. Side a is the smaller (role, market).

    Returns:
        The league's table: every market pair seen, and the cells that add to theirs.
    """
    points, n = _points(counts), counts["n"].to_numpy(float)
    cell_key, pair_key = _keys(counts)
    pair_code, pairs = pd.factorize(pair_key)
    pair_value = _kept(
        points, n, pair_code, pairs, np.zeros(len(counts)), np.ones(len(pairs), bool)
    )
    base = pair_value[pair_code]
    cell_code, cells = pd.factorize(cell_key)
    pair_of = np.zeros(len(cells), int)
    pair_of[cell_code] = pair_code
    shares_a_pair = np.bincount(pair_of, minlength=len(pairs))[pair_of] > 1
    increment = _kept(points, n, cell_code, cells, base, shares_a_pair)
    return {
        "pairs": dict(zip(pairs, pair_value, strict=True)),
        "cells": {
            cell: pair_value[pair] + step
            for cell, pair, step in zip(cells, pair_of, increment, strict=True)
            if step != 0
        },
    }


def _constants(table: LeagueTable, cell: pd.Series, pair: pd.Series) -> np.ndarray:
    """Each pair's constant: its cell's in ``table``, else its market pair's."""
    return cell.map(table["cells"]).fillna(pair.map(table["pairs"])).fillna(0.0).to_numpy()


def _slopes_on(
    table: LeagueTable, pairs: pd.DataFrame, keys: np.ndarray, values: np.ndarray
) -> dict[str, Slope]:
    """Each key's slope on its pairs' ``values`` (``_slope``), on top of each pair's constant."""
    offset = _constants(table, *_keys(pairs))
    slopes = {}
    for key, rows in pairs.groupby(keys).indices.items():
        slope = _slope(pairs.iloc[rows], offset[rows], values[rows])
        if slope is not None:
            slopes[key] = slope
    return slopes


def fit_share_slopes(table: LeagueTable, pairs: pd.DataFrame, league: str) -> dict[str, Slope]:
    """Each role cell's slope on side b's role share, on top of the league's table.

    Only a cell of a role family ``ROLE_SHARES`` names for the league (its scope and two roles)
    gets one.

    Args:
        table: The league's table (``fit``).
        pairs: Its settled pairs, one row a pair, as ``fit`` takes them uncounted, with each
            one's ``share_b`` (``training.pair_fit.settled_pairs``).
        league: Their league.

    Returns:
        By role cell, the slope ``_slope`` finds and the share it reads.
    """
    families = zip(pairs["scope"], pairs["role_a"], pairs["role_b"], strict=True)
    share = pd.Series([ROLE_SHARES[league].get(family) for family in families], pairs.index)
    named = pairs[share.notna()]
    cell, _ = _keys(named)
    share_of = dict(zip(cell, share.dropna(), strict=True))
    slopes = _slopes_on(table, named, cell.to_numpy(), named["share_b"].to_numpy(float))
    return {key: {"share": share_of[key], **slope} for key, slope in slopes.items()}


def fit_link_slopes(table: LeagueTable, linked: pd.DataFrame) -> dict[str, Slope]:
    """Each linked market pair's slope on its pairs' link, on top of the league's table.

    Args:
        table: The league's table (``fit``).
        linked: Settled pairs of two teammates' legs whose link was read going into their
            game, one row a pair, as ``fit`` takes pairs uncounted, with each one's ``link``.

    Returns:
        By market pair, the slope ``_slope`` finds.
    """
    _, pair = _keys(linked)
    return _slopes_on(table, linked, pair.to_numpy(), linked["link"].to_numpy(float))


def table_eta(table: LeagueTable, pairs: pd.DataFrame) -> np.ndarray:
    """Each settled pair's eta as ``pair_correlation.correlation`` reads it, its slope included.

    Args:
        table: A league's table, its slopes with it.
        pairs: Settled pairs, one row a pair, each with the ``share_b`` and ``link`` a slope
            reads, blank where it has none.
    """
    cell, pair = _keys(pairs)
    slopes = pd.DataFrame.from_dict(
        table.get("slopes", {}), orient="index", columns=["center", "slope"]
    )
    read = slopes.reindex(cell.where(cell.isin(slopes.index), pair))
    value = pairs["share_b"].fillna(pairs["link"]).to_numpy(float)
    moved = read["slope"].to_numpy(float) * (value - read["center"].to_numpy(float))
    return _constants(table, cell, pair) + np.nan_to_num(moved)


def mix_evidence(pairs: pd.DataFrame) -> pd.DataFrame:
    """What settled pairs say of the weights on two estimates' etas, summed by game and scope.

    A sum of scores and of squared scores at ``pair_correlation.MIX_START`` is all
    ``pair_correlation.mix_of`` needs: correlations this small leave the likelihood so near
    quadratic that one step from there lands on its best weights to the second decimal.

    Args:
        pairs: Settled pairs, one row a pair, with the ``game_id``, the ``date`` and what each
            estimate said before the game: ``eta_table`` and ``eta_simulation``.

    Returns:
        ``pair_correlation.EVIDENCE``'s columns, one row a game and scope.
    """
    etas = pairs[["eta_table", "eta_simulation"]].to_numpy(float)
    _, score = _chance_and_score(_points(pairs), MIX_START * etas.sum(axis=1))
    by_table, by_simulation = score * etas.T
    rows = pairs[["date", "game_id", "scope"]].assign(
        pairs=1,
        score_table=by_table,
        score_simulation=by_simulation,
        info_table=by_table**2,
        info_cross=by_table * by_simulation,
        info_simulation=by_simulation**2,
    )
    return rows.groupby(["date", "game_id", "scope"], as_index=False).sum()
