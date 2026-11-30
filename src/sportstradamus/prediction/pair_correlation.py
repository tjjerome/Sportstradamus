"""The pair model: two legs' latent correlation, by what each leg's player is.

The entry search prices two legs of one game with a Gaussian copula (``joint.pair_joint``)
and needs the correlation of every pair of legs. A league's table gives it league-wide
instead of team by team: ``RHO_MAX * tanh(eta)``, where ``eta`` is the constant of the pair's
cell (its scope, and each leg's role and market), else of its market pair (the same with the
roles pooled), else zero. ``roles`` names a leg's role, ``tables`` reads each league's table
(``training.pair_table`` fits them) and ``correlation`` looks a pair up
(docs/handoffs/pair-correlation.md). A role cell ``ROLE_SHARES`` names moves off that
constant by a slope on side b's trailing share, and two teammates' legs of markets
``LINK_MARKETS`` names by a slope on their play-by-play link. The lookup also reads the NFL's
first form, cells shrunk toward groups of market kinds, which a refit from before the NFL
moved writes.
"""

import functools
import importlib.resources as pkg_resources
import json
import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple, NotRequired, TypedDict

import numpy as np
import pandas as pd

from sportstradamus import data
from sportstradamus.helpers.io import LEAGUES_DIR

# No correlation passes this, whatever eta: the pair chance's quadrature holds its 1e-6 only
# up to 0.99 (``joint.pair_joint``).
RHO_MAX = 0.95
# A player's role share is his mean over this many of his latest games, blank until
# ``ROLE_MIN_GAMES`` of them carry a value.
ROLE_WINDOW = 8
ROLE_MIN_GAMES = 3
# The kind-group form's markets by kind: a table in that form keys a pair's group by them.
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
# Per league, the role families (scope, role a, role b) whose cells carry a slope on side b's
# share, and that share's gamelog column. Held out, the catcher's target share gains only
# beside his own quarterback; a slope anywhere else loses.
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
    # Side a is the smaller (role, market), as ``training.pair_fit.settled_pairs`` orders a pair.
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
