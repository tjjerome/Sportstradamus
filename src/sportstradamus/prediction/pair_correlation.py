"""The pair model: two legs' latent correlation, by what each leg's player is.

The entry search prices two legs of one game with a Gaussian copula (``joint.pair_joint``)
and needs the correlation of every pair of legs. A league's table gives it league-wide
instead of team by team: ``RHO_MAX * tanh(eta)``, where ``eta`` is the constant of the pair's
cell (its scope, and each leg's role and market), else of its market pair (the same with the
roles pooled), else zero. ``roles`` names a leg's role, ``fit`` estimates a table from a
league's settled pairs, ``tables`` reads each league's and ``correlation`` looks a pair up
(docs/handoffs/pair-correlation.md). Two teammates' legs of markets ``LINK_MARKETS`` names
move off that constant by a slope on their play-by-play link (``fit_link_slopes``). The
NFL's table is still in its first form: cells shrunk toward groups of market kinds, with a slope
on the catcher's role share (``fit_kind_groups``).
"""

import functools
import importlib.resources as pkg_resources
import json
import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple, NotRequired, TypedDict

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
# A cell, market pair or kind group with fewer settled pairs than this gets no constant of its own.
MIN_CELL_PAIRS = 30
# The kind-group form: a constant fitted on n pairs keeps n / (n + this) of itself. Held-out
# loss is flat from a third of it to three times it.
SHRINK_PAIRS = 300
# The ridge holding a slope at zero, per SD of the value it reads (a role share or a link): the
# penalty is this times the slope squared, heavy enough that only a well-sampled group moves
# off a constant.
SLOPE_RIDGE = 300.0
# A group or market pair gets a slope only with this many pairs, and only where its value's SD
# passes ``MIN_SLOPE_SPREAD``: a value that barely varies tells no slope from the constant.
MIN_SLOPE_PAIRS = 300
MIN_SLOPE_SPREAD = 0.01
# A player's role share is his mean over this many of his latest games, blank until
# ``ROLE_MIN_GAMES`` of them carry a value.
ROLE_WINDOW = 8
ROLE_MIN_GAMES = 3
# The kind-group form's markets by kind. Markets of one kind share a group, so a thin cell
# reads a constant fitted on its kin.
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
# Per league, the groups (scope, role a, role b) that carry a role slope, and the gamelog
# column of side b's share. Held out, the catcher's target share gains only beside his own
# quarterback; a slope anywhere else loses.
ROLE_SHARES = {"NFL": {("team", "QB", "WR"): "target share", ("team", "QB", "TE"): "target share"}}
# Per league, the gamelog share columns its pair model reads, each a player's trailing mean
# (``trailing_shares``): what its role is cut from and what its slopes read.
SHARE_COLUMNS = {"NFL": sorted(set(ROLE_SHARES["NFL"].values())), "NHL": ["powerPlayShare"]}
# An NHL skater's power-play unit, from his share of his team's power-play time: the first
# unit plays about half of it or more, the second a sixth or more.
PP_FIRST = 0.45
PP_SECOND = 0.15
# Per league, the (leading, following) markets: two teammates' legs read a slope on their link
# (``stats.pair_links.trailing``) when side a's market leads and side b's follows, the link read
# from side a's player to side b's. The NHL's, the goals two linemates shared off the power play,
# joins any two of its point markets. The NBA's, the passes from one teammate to another, runs
# from the assists leg's player to the scorer: with the NBA's one role, "AST" sorts to side a.
# The NHL's cleared its held-out read; the NBA's read neutral and the owner kept it
# (docs/handoffs/pair-correlation.md §5, "The links").
_NHL_POINTS = frozenset(
    {"assists", "goals", "points", "powerPlayPoints", "skater fantasy points underdog"}
)
LINK_MARKETS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "NBA": (frozenset({"AST"}), frozenset({"FG3M", "PTS"})),
    "NHL": (_NHL_POINTS, _NHL_POINTS),
}
# A fitted coefficient stops this far from zero. Pairs that always agree (one player's two
# fantasy scores) have no finite best constant; past this, tanh moves a correlation under 0.005.
MAX_ETA = 3.0
# ``fit`` finds its constants by this many scoring steps, none longer than ``_MAX_STEP``, so
# a constant can travel from zero to the bound; the research fit took the same.
_SCORING_STEPS = 10
_MAX_STEP = 0.5
# The fit's floor under an outcome's chance, so no single pair costs an unbounded loss.
_MIN_CHANCE = 1e-9
# A league's table as its weekly refit writes it (``training.pair_fit.refit``), in the
# league's folder beside its other correlation files.
TABLE_FILE = "corr_pairs.json"


class Leg(NamedTuple):
    """One leg of a pair, as the table keys it."""

    # The player's role in his league's table (``roles``).
    role: str
    # The league's own market name, as ``training.markets.ALL_MARKETS`` spells it.
    market: str
    # The player's trailing role shares by gamelog column (``trailing_shares``); may be empty.
    shares: Mapping[str, float]
    # The player, as the gamelog spells him: what a link is looked up by.
    player: str = ""


class Slope(TypedDict):
    """What a value away from ``center`` adds to eta.

    A role group's or role cell's slope reads side b's ``share``; a linked market pair's, with
    no ``share``, reads the pair's link.
    """

    share: NotRequired[str]
    center: float
    slope: float


class LeagueTable(TypedDict):
    """One league's table, on the eta scale: a pair it does not name reads zero."""

    # By cell, ``scope|role a|market a|role b|market b``, side a the smaller (role, market).
    cells: dict[str, float]
    # By market pair, ``scope|market|market`` with the markets in order.
    pairs: NotRequired[dict[str, float]]
    # The kind-group form: by group, ``scope|role a|role b|kind a|kind b``.
    groups: NotRequired[dict[str, float]]
    # By the key they ride on: the group in the kind-group form; in the other, the role cell for
    # a share and the market pair for a link.
    slopes: NotRequired[dict[str, Slope]]


class _Points(NamedTuple):
    """Settled pairs as the copula scores them: one row a pair, or a support point of many."""

    p_a: np.ndarray
    p_b: np.ndarray
    z_a: np.ndarray
    z_b: np.ndarray
    over_a: np.ndarray
    over_b: np.ndarray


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


def roles(league: str, position: pd.Series, shares: pd.DataFrame) -> np.ndarray:
    """Each leg's role in its league's table.

    The NFL keys a leg by its listed position, the NHL by forward or defenseman and the
    skater's power-play unit (``PP_FIRST``, ``PP_SECOND``; the goalie apart), MLB by the lineup
    slot (``B1`` to ``B9``, ``P``). The NBA and WNBA have one role: no role read beat the market
    pair between two of their players.

    Args:
        league: The legs' league.
        position: Each leg's listed position, or MLB's slot. The entry search's usage rank
            (``WR1``) is not part of a role.
        shares: Each leg's player's trailing shares (``SHARE_COLUMNS``), in ``position``'s order.

    Returns:
        One role a leg.
    """
    if league == "MLB":
        return position.to_numpy(str)
    listed = position.str.replace(r"[0-9]", "", regex=True).to_numpy(str)
    if league in ("NBA", "WNBA"):
        return np.full(len(listed), "")
    if league == "NHL":
        share = shares["powerPlayShare"].to_numpy(float)
        unit = np.select([share >= PP_FIRST, share >= PP_SECOND], ["1", "2"], "0")
        return np.where(listed == "G", "G", np.char.add(np.where(listed == "D", "D", "F"), unit))
    return listed


def correlation(
    table: LeagueTable,
    league: str,
    scope: str,
    one: Leg,
    other: Leg,
    links: Mapping[tuple[str, str], float],
) -> float:
    """The latent correlation of two legs' outcomes, whichever order they come in.

    Args:
        table: The league's table.
        league: Its league, for the kind-group form's market kinds.
        scope: ``player`` for two markets of one player, ``team`` for two teammates, ``opp``
            for two opponents.
        one: A leg.
        other: The other leg.
        links: Each pair of teammates' link going into the game, by ``(player, teammate)``
            (``stats.pair_links.trailing``), read from side a's player to side b's; may be
            empty.

    Returns:
        A correlation within ``RHO_MAX`` of zero: 0.0 for a pair the table does not name.
    """
    # Side a is the smaller (role, market): the order ``fit``'s pairs come in.
    a, b = sorted((one, other), key=lambda leg: (leg.role, leg.market))
    cell = f"{scope}|{a.role}|{a.market}|{b.role}|{b.market}"
    if "groups" in table:
        kinds = MARKET_TYPES[league]
        key = f"{scope}|{a.role}|{b.role}|{kinds.get(a.market)}|{kinds.get(b.market)}"
        eta = table["cells"].get(cell, table["groups"].get(key, 0.0))
    else:
        low, high = sorted((a.market, b.market))
        key = f"{scope}|{low}|{high}"
        eta = table["cells"].get(cell, table["pairs"].get(key, 0.0))
    slopes = table.get("slopes", {})
    slope = slopes.get(cell, slopes.get(key))
    if slope is None:
        return RHO_MAX * math.tanh(eta)
    if "share" in slope:
        value = b.shares.get(slope["share"], np.nan)
    else:
        value = links.get((a.player, b.player), np.nan)
    return RHO_MAX * math.tanh(eta + np.nan_to_num(slope["slope"] * (value - slope["center"])))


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
    pairs: pd.DataFrame, offset: np.ndarray | float, design: np.ndarray | float, ridge: float
) -> float:
    """The ``theta`` that fits some settled pairs best at ``eta = offset + design * theta``.

    A pair lands in one of four outcomes, each leg over or under, and the copula at
    ``RHO_MAX * tanh(eta)`` gives each its chance. ``theta`` maximises the likelihood of the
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
    """Each key's constant on top of ``offset``, kept by its scope's spread of constants.

    The constants come by scoring steps on every key at once, each with its information (its
    points' summed squared scores, ``n`` pairs a point). An ``eligible`` key with
    ``MIN_CELL_PAIRS`` pairs or more keeps information * tau^2 / (information * tau^2 + 1) of
    itself, tau^2 the spread of its scope's constants found by moments: their
    information-weighted squares, less what their noise alone puts there. Every other key
    keeps nothing.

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
    kept_fraction = np.zeros(len(names))
    for which in np.unique(scope[live]):
        own = live & (scope == which)
        spread = max((information[own] @ eta[own] ** 2 - own.sum()) / information[own].sum(), 0.0)
        kept_fraction[own] = information[own] * spread / (information[own] * spread + 1)
    return eta * kept_fraction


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


def fit_kind_groups(pairs: pd.DataFrame, league: str) -> LeagueTable:
    """A league's table in the kind-group form, from its settled pairs.

    Args:
        pairs: One row a pair of settled props of one game: its ``scope``; each side's
            ``role_*``, ``market_*``, chance to go over ``p_*`` and whether it did
            ``over_*``; and ``share_b``, side b's role share where ``ROLE_SHARES`` names one
            for the pair, blank elsewhere. Side a is the smaller (role, market).
        league: The pairs' league.

    Returns:
        The league's table.
    """
    types = MARKET_TYPES[league]
    side_a = pairs["scope"] + "|" + pairs["role_a"]
    cell = side_a + "|" + pairs["market_a"] + "|" + pairs["role_b"] + "|" + pairs["market_b"]
    kinds = pairs["market_a"].map(types) + "|" + pairs["market_b"].map(types)
    group = side_a + "|" + pairs["role_b"] + "|" + kinds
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
        if column is None:
            continue
        slope = _slope(pairs.iloc[rows], constant[rows], share_b[rows])
        if slope is not None:
            table["slopes"][key] = {"share": column, **slope}
    return table


def _slopes_on(
    table: LeagueTable, pairs: pd.DataFrame, keys: np.ndarray, values: np.ndarray
) -> dict[str, Slope]:
    """Each key's slope on its pairs' ``values`` (``_slope``), on top of each pair's constant.

    A pair's constant is its cell's in ``table``, else its market pair's.
    """
    cell, pair = _keys(pairs)
    offset = cell.map(table["cells"]).fillna(pair.map(table["pairs"])).fillna(0.0).to_numpy()
    slopes = {}
    for key, rows in pairs.groupby(keys).indices.items():
        slope = _slope(pairs.iloc[rows], offset[rows], values[rows])
        if slope is not None:
            slopes[key] = slope
    return slopes


def fit_share_slopes(table: LeagueTable, pairs: pd.DataFrame, league: str) -> dict[str, Slope]:
    """Each role cell's slope on side b's role share, where ``ROLE_SHARES`` names one for the
    cell's scope and roles, on top of the league's table.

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
    cell = _keys(named)[0]
    share_of = dict(zip(cell, share[share.notna()], strict=True))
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
    pair = _keys(linked)[1].to_numpy()
    return _slopes_on(table, linked, pair, linked["link"].to_numpy(float))
