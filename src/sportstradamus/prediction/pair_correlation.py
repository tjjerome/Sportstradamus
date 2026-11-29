"""The pair model: two legs' latent correlation, by what each leg's player is.

The entry search prices two legs of one game with a Gaussian copula (``joint.pair_joint``)
and needs the correlation of every pair of legs. A league's table gives it league-wide
instead of team by team: ``RHO_MAX * tanh(eta)``, where ``eta`` is the constant of the pair's
cell (its scope, and each leg's position and market), shrunk toward the constant of its group
(the same, with markets of one kind pooled), plus, in the groups ``ROLE_SHARES`` names, a
slope on one player's trailing role share. ``fit`` estimates a table from a league's settled
pairs, ``tables`` reads each league's and ``correlation`` looks a pair up
(docs/handoffs/profit-engine.md, correlation).
"""

import functools
import importlib.resources as pkg_resources
import json
import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple, TypedDict

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from sportstradamus import data
from sportstradamus.helpers.io import LEAGUES_DIR
from sportstradamus.prediction.joint import bivariate_density, pair_excess

# No correlation passes this, whatever eta: the pair chance's quadrature holds its 1e-6 only
# up to 0.99 (``joint.pair_joint``).
RHO_MAX = 0.95
# A cell or a group with fewer settled pairs than this gets no constant of its own.
MIN_CELL_PAIRS = 30
# A constant fitted on n pairs keeps n / (n + this) of itself. Held-out loss is flat from a
# third of it to three times it.
SHRINK_PAIRS = 300
# The ridge holding a role slope at zero, per SD of the share: the penalty is this times the
# slope squared, heavy enough that only a well-sampled group moves off a constant.
SLOPE_RIDGE = 300.0
# A group gets a role slope only with this many pairs, and only where the share's SD passes
# ``MIN_SHARE_SPREAD``: a share that barely varies tells no slope from the constant.
MIN_SLOPE_PAIRS = 300
MIN_SHARE_SPREAD = 0.01
# A player's role share is his mean over this many of his latest games, blank until
# ``ROLE_MIN_GAMES`` of them carry a value.
ROLE_WINDOW = 8
ROLE_MIN_GAMES = 3
# Each league's markets by kind. Markets of one kind share a group, so a thin cell reads a
# constant fitted on its kin.
MARKET_TYPES = {
    "NFL": {
        "passing yards": "pass",
        "attempts": "pass",
        "completions": "pass",
        "passing tds": "ptd",
        "interceptions": "int",
        "rushing yards": "rush",
        "carries": "rush",
        "receiving yards": "rec",
        "receptions": "rec",
        "targets": "rec",
        "tds": "td",
        "fantasy points underdog": "fan",
        "fantasy points prizepicks": "fan",
        "yards": "mix",
        "qb yards": "mix",
    }
}
# Per league, the groups (scope, position a, position b) that carry a role slope, and the
# gamelog column of side b's share. Held out, the catcher's target share gains only beside
# his own quarterback; a slope anywhere else loses.
ROLE_SHARES = {"NFL": {("team", "QB", "WR"): "target share", ("team", "QB", "TE"): "target share"}}
# A fitted coefficient stops this far from zero. Pairs that always agree (one player's two
# fantasy scores) have no finite best constant; past this, tanh moves a correlation under 0.005.
MAX_ETA = 3.0
# The fit's floor under an outcome's chance, so no single pair costs an unbounded loss.
_MIN_CHANCE = 1e-9
# A league's table as its weekly refit writes it (``training.pair_fit.refit``), in the
# league's folder beside its other correlation files.
TABLE_FILE = "corr_pairs.json"


class Leg(NamedTuple):
    """One leg of a pair, as the table keys it."""

    position: str
    # The league's own market name, as ``MARKET_TYPES`` spells it.
    market: str
    # The player's trailing role shares by gamelog column (``trailing_shares``); may be empty.
    shares: Mapping[str, float]


class Slope(TypedDict):
    """A group's role slope: what a share away from ``center`` adds to eta."""

    share: str
    center: float
    slope: float


class LeagueTable(TypedDict):
    """One league's table, on the eta scale: a pair it does not name reads zero."""

    # By cell, ``scope|position a|market a|position b|market b``: shrunk toward its group's.
    cells: dict[str, float]
    # By group, ``scope|position a|position b|kind a|kind b``: shrunk toward zero.
    groups: dict[str, float]
    # By group.
    slopes: dict[str, Slope]


@functools.cache
def tables() -> dict[str, LeagueTable]:
    """Every league's table: its last weekly refit's, else the committed one it started from.

    The committed ``data/config/pair_correlation.json`` carries a league's first table to a
    box; the weekly refit's file reaches production with the models (docs/OPERATIONS.md).
    """
    path = pkg_resources.files(data) / "config" / "pair_correlation.json"
    by_league = json.loads(path.read_text())["leagues"]
    for refit_file in LEAGUES_DIR.glob(f"*/{TABLE_FILE}"):
        by_league[refit_file.parent.name.upper()] = json.loads(refit_file.read_text())["table"]
    return by_league


def trailing_shares(
    log: pd.DataFrame, player: str, date: str, columns: Sequence[str]
) -> pd.DataFrame:
    """Each player's trailing role shares through every row of a gamelog.

    A row's value is the player's mean of the column over his last ``ROLE_WINDOW`` games
    through that row, blank until ``ROLE_MIN_GAMES`` of them carry a value. It counts the
    row's own game: the fit shifts it one game back per player, and serving takes each
    player's last row before a date.

    Args:
        log: A gamelog, one row a player's game, in any order.
        player: Its player column.
        date: Its game-date column.
        columns: Its role-share columns.

    Returns:
        ``columns``, indexed like ``log``.
    """
    by_player = log.sort_values(date).groupby(player, sort=False)[list(columns)]
    trailing = by_player.rolling(ROLE_WINDOW, min_periods=ROLE_MIN_GAMES).mean()
    return trailing.droplevel(0).reindex(log.index)


def correlation(table: LeagueTable, league: str, scope: str, one: Leg, other: Leg) -> float:
    """The latent correlation of two legs' outcomes, whichever order they come in.

    Args:
        table: The league's table.
        league: Its league, for the markets' kinds.
        scope: ``player`` for two markets of one player, ``team`` for two teammates, ``opp``
            for two opponents.
        one: A leg.
        other: The other leg.

    Returns:
        A correlation within ``RHO_MAX`` of zero: 0.0 for a pair the table does not name.
    """
    # Side a is the smaller (position, market): the order ``fit``'s pairs come in.
    a, b = sorted((one, other), key=lambda leg: (leg.position, leg.market))
    kinds = MARKET_TYPES[league]
    cell = f"{scope}|{a.position}|{a.market}|{b.position}|{b.market}"
    group = f"{scope}|{a.position}|{b.position}|{kinds.get(a.market)}|{kinds.get(b.market)}"
    eta = table["cells"].get(cell, table["groups"].get(group, 0.0))
    if group in table["slopes"]:
        role = table["slopes"][group]
        eta += np.nan_to_num(role["slope"] * (b.shares.get(role["share"], np.nan) - role["center"]))
    return RHO_MAX * math.tanh(eta)


def _coefficient(
    pairs: pd.DataFrame, offset: np.ndarray | float, design: np.ndarray | float, ridge: float
) -> float:
    """The ``theta`` that fits some settled pairs best at ``eta = offset + design * theta``.

    A pair lands in one of four outcomes, each leg over or under, and the copula at
    ``RHO_MAX * tanh(eta)`` gives each its chance. ``theta`` maximises the likelihood of the
    outcomes seen, less ``ridge * theta**2``.
    """
    p_a, p_b = pairs["p_a"].to_numpy(float), pairs["p_b"].to_numpy(float)
    over_a, over_b = pairs["over_a"].to_numpy(bool), pairs["over_b"].to_numpy(bool)
    z_a, z_b = norm.ppf(p_a), norm.ppf(p_b)
    # More correlation makes the two outcomes where the legs agree likelier, the others rarer.
    agree = np.where(over_a == over_b, 1.0, -1.0)

    def penalized_loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        squashed = np.tanh(offset + design * theta)
        rho = RHO_MAX * squashed
        both = p_a * p_b + pair_excess(z_a, z_b, rho)
        chance = np.select(
            [over_a & over_b, over_a, over_b], [both, p_a - both, p_b - both], 1 - p_a - p_b + both
        )
        chance = np.clip(chance, _MIN_CHANCE, 1)
        by_eta = -agree * bivariate_density(z_a, z_b, rho) / chance * RHO_MAX * (1 - squashed**2)
        return (
            -np.log(chance).sum() + ridge * theta @ theta,
            (design * by_eta).sum() + 2 * ridge * theta,
        )

    best = minimize(
        penalized_loss, np.zeros(1), jac=True, method="L-BFGS-B", bounds=[(-MAX_ETA, MAX_ETA)]
    )
    return float(best.x[0])


def fit(pairs: pd.DataFrame, league: str) -> LeagueTable:
    """A league's table from its settled pairs.

    Args:
        pairs: One row a pair of settled props of one game: its ``scope``; each side's
            ``position_*``, ``market_*``, chance to go over ``p_*`` and whether it did
            ``over_*``; and ``share_b``, side b's role share where ``ROLE_SHARES`` names one
            for the pair, blank elsewhere. Side a is the smaller (position, market).
        league: The pairs' league.

    Returns:
        The league's table.
    """
    types = MARKET_TYPES[league]
    side_a = pairs["scope"] + "|" + pairs["position_a"]
    cell = side_a + "|" + pairs["market_a"] + "|" + pairs["position_b"] + "|" + pairs["market_b"]
    kinds = pairs["market_a"].map(types) + "|" + pairs["market_b"].map(types)
    group = side_a + "|" + pairs["position_b"] + "|" + kinds
    table = {"cells": {}, "groups": {}, "slopes": {}}
    # Each pair's constant so far: zero, then its group's, then its cell's. A level shrinks
    # toward the one before it.
    constant = np.zeros(len(pairs))
    for level, keys in (("groups", group), ("cells", cell)):
        for key, rows in pairs.groupby(keys.to_numpy()).indices.items():
            if len(rows) >= MIN_CELL_PAIRS:
                kept = len(rows) / (len(rows) + SHRINK_PAIRS)
                own = _coefficient(pairs.iloc[rows], offset=0.0, design=1.0, ridge=0.0)
                constant[rows] = table[level][key] = kept * own + (1 - kept) * constant[rows[0]]
    share_b = pairs["share_b"].to_numpy(float)
    for key, rows in pairs.groupby(group.to_numpy()).indices.items():
        column = ROLE_SHARES[league].get(tuple(key.split("|")[:3]))
        if column is None or len(rows) < MIN_SLOPE_PAIRS:
            continue
        share = share_b[rows]
        center, spread = np.nanmean(share), np.nanstd(share)
        if spread > MIN_SHARE_SPREAD:
            standardized = np.nan_to_num((share - center) / spread)
            beta = _coefficient(pairs.iloc[rows], constant[rows], standardized, SLOPE_RIDGE)
            table["slopes"][key] = {
                "share": column,
                "center": float(center),
                "slope": beta / spread,
            }
    return table
