"""The pair model: two legs' latent correlation, by what each leg's player is.

The entry search prices two legs of one game with a Gaussian copula (``joint.pair_joint``)
and needs the correlation of every pair of legs. A league's table gives it league-wide
instead of team by team: ``RHO_MAX * tanh(eta)``, where ``eta`` is the constant of the pair's
cell (its scope, and each leg's role and market), else of its market pair (the same with the
roles pooled), else zero. ``roles`` names a leg's role, ``tables`` reads each league's table
(``training.pair_table`` fits them) and ``correlation`` looks a pair up
(docs/handoffs/pair-correlation.md). ``mixed`` then weighs the table's read of two players'
legs against the game's own simulated games. A role cell ``ROLE_SHARES`` names moves off that
constant by a slope on side b's trailing share, and two teammates' legs of markets
``LINK_MARKETS`` names by a slope on their play-by-play link.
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
from sportstradamus.helpers.io import LEAGUES_DIR, PAIR_MIX_PATH, read_parquet_safe
from sportstradamus.prediction import team_legs
from sportstradamus.prediction.joint import implied_rho

# No correlation passes this, whatever eta: the pair chance's quadrature holds its 1e-6 only
# up to 0.99 (``joint.pair_joint``).
RHO_MAX = 0.95
# No eta passes this: beyond it tanh moves a correlation under 0.005.
MAX_ETA = 3.0
# A simulation reads two legs together where each one's chance is this far from 0 and 1 and
# this many effective simulated games have both live. Past either its read is mostly noise.
_SIM_CHANCE = 0.03
_SIM_GAMES = 2_000
# A player's role share is his mean over this many of his latest games, blank until
# ``ROLE_MIN_GAMES`` of them carry a value.
ROLE_WINDOW = 8
ROLE_MIN_GAMES = 3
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
# The mix of the table and the simulation starts from equal parts, and the start counts as much
# as this many dates of games. Weights fitted on a few weeks move a tenth or more with one
# date's games; from equal parts the mix beat or matched the table alone in every league.
MIX_START = 0.5
_MIX_START_DATES = 20
# What ``training.pair_mix`` keeps of each finished game and scope: the scores and squared
# scores of the two weights at ``MIX_START``.
EVIDENCE = [
    "league",
    "date",
    "game_id",
    "scope",
    "pairs",
    "score_table",
    "score_simulation",
    "info_table",
    "info_cross",
    "info_simulation",
]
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

    A role cell's slope reads side b's ``share``; a linked market pair's, with no ``share``,
    reads the pair's link.
    """

    share: NotRequired[str]
    center: float
    slope: float


class Mix(TypedDict):
    """What each estimate's eta counts for in the mix of the two."""

    table: float
    simulation: float


class LeagueTable(TypedDict):
    """One league's table, on the eta scale: a pair it does not name reads zero."""

    # By cell, ``scope|role a|market a|role b|market b``, side a the smaller (role, market).
    cells: dict[str, float]
    # By market pair, ``scope|market|market`` with the markets in order.
    pairs: dict[str, float]
    # By the key they ride on: the role cell for a share, the market pair for a link.
    slopes: NotRequired[dict[str, Slope]]


@functools.cache
def tables() -> dict[str, LeagueTable]:
    """Every league's table: its last weekly refit's, else the committed one it started from."""
    return {league: table for league, (table, _) in _held_tables().items()}


def fitted_through(league: str) -> str:
    """The last date of the props a league's table was fitted on."""
    return _held_tables()[league][1]


def _held_tables() -> dict[str, tuple[LeagueTable, str]]:
    """Each league's table and the last date it was fitted on.

    The committed ``data/config/pair_correlation.json`` carries a league's first table to a
    box; the weekly refit's file reaches production with the models (docs/OPERATIONS.md).
    """
    path = pkg_resources.files(data) / "config" / "pair_correlation.json"
    first = json.loads(path.read_text())
    held = {
        league: (table, first["fitted"][league]["through"])
        for league, table in first["leagues"].items()
    }
    for refit_file in LEAGUES_DIR.glob(f"*/{TABLE_FILE}"):
        refit = json.loads(refit_file.read_text())
        held[refit_file.parent.name.upper()] = (refit["table"], refit["fitted"]["through"])
    return held


@functools.cache
def mixes() -> dict[str, dict[str, Mix]]:
    """Every league's weights by scope, ``team`` or ``opp``, on the evidence kept so far."""
    held = read_parquet_safe(PAIR_MIX_PATH).reindex(columns=EVIDENCE)
    by_league: dict[str, dict[str, Mix]] = {}
    for (league, scope), games in held.groupby(["league", "scope"]):
        by_league.setdefault(league, {})[scope] = mix_of(games)
    return by_league


def mix_of(games: pd.DataFrame) -> Mix:
    """The weights that fit some games' outcomes best, held toward ``MIX_START``.

    Both weights are fitted at once, by one scoring step from the point the evidence was
    summed at. Neither goes below zero: an estimate is never read backwards.
    """
    sums = games[EVIDENCE[5:]].sum()
    info = [
        [sums["info_table"], sums["info_cross"]],
        [sums["info_cross"], sums["info_simulation"]],
    ]
    score = [sums["score_table"], sums["score_simulation"]]
    # Where the two estimates only ever said the same thing, the shortest step from the start.
    step, *_ = np.linalg.lstsq(info, score, rcond=None)
    fitted = MIX_START + step
    for low, kept in ((0, 1), (1, 0)):
        # An estimate held at zero leaves the other to fit alone.
        if fitted[low] < 0:
            fitted[kept] = MIX_START + (score[kept] + MIX_START * info[0][1]) / info[kept][kept]
    fitted = np.clip(fitted, 0.0, None)
    dates = games["date"].nunique()
    table, simulation = (dates * fitted + _MIX_START_DATES * MIX_START) / (dates + _MIX_START_DATES)
    return {"table": float(table), "simulation": float(simulation)}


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
    pair between two of their players. A team, matchup or game leg's role is its slot
    (``team_legs.SLOTS``) in every league.

    Args:
        league: The legs' league.
        position: Each leg's listed position, or MLB's slot. The entry search's usage rank
            (``WR1``) is not part of a role.
        shares: Each leg's player's trailing shares (``SHARE_COLUMNS``), in ``position``'s order.

    Returns:
        One role a leg.
    """
    listed = position.str.replace(r"[0-9]", "", regex=True).to_numpy(str)
    if league == "MLB":
        role = position.to_numpy(str)
    elif league in ("NBA", "WNBA"):
        role = np.full(len(listed), "")
    elif league == "NHL":
        share = shares["powerPlayShare"].to_numpy(float)
        unit = np.select([share >= PP_FIRST, share >= PP_SECOND], ["1", "2"], "0")
        role = np.where(listed == "G", "G", np.char.add(np.where(listed == "D", "D", "F"), unit))
    else:
        role = listed
    return np.where(np.isin(listed, list(team_legs.SLOTS.values())), listed, role)


def correlation(
    table: LeagueTable,
    scope: str,
    one: Leg,
    other: Leg,
    links: Mapping[tuple[str, str], float],
    *,
    unseen: float = 0.0,
) -> float:
    """The latent correlation of two legs' outcomes, whichever order they come in.

    Args:
        table: The league's table.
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
    low, high = sorted((a.market, b.market))
    pair = f"{scope}|{low}|{high}"
    eta = table["cells"].get(cell, table["pairs"].get(pair, unseen))
    slopes = table.get("slopes", {})
    slope = slopes.get(cell, slopes.get(pair))
    if slope is None:
        return RHO_MAX * math.tanh(eta)
    if "share" in slope:
        value = b.shares.get(slope["share"], np.nan)
    else:
        value = links.get((a.player, b.player), np.nan)
    return RHO_MAX * math.tanh(eta + np.nan_to_num(slope["slope"] * (value - slope["center"])))


def simulated_eta(
    one: np.ndarray, other: np.ndarray, both: np.ndarray, effective: np.ndarray
) -> np.ndarray:
    """What a game's simulated games read each two legs' eta as, NaN where they cannot.

    Args:
        one: The first leg's chance of a win (``simulation.scripts.pair_chances``).
        other: The second's.
        both: The chance both win.
        effective: The effective number of simulated games both are live in.
    """
    chances = np.stack([one, other])
    readable = (effective >= _SIM_GAMES) & (np.abs(chances - 0.5) <= 0.5 - _SIM_CHANCE).all(axis=0)
    eta = np.full(len(one), np.nan)
    eta[readable] = _eta(implied_rho(one[readable], other[readable], both[readable], RHO_MAX))
    return eta


def mixed(table_rho: np.ndarray, sim_eta: np.ndarray, mix: Mix) -> np.ndarray:
    """The correlation the table's and the simulation's reads of some pairs make together."""
    return RHO_MAX * np.tanh(mix["table"] * _eta(table_rho) + mix["simulation"] * sim_eta)


def _eta(rho: np.ndarray) -> np.ndarray:
    limit = math.tanh(MAX_ETA)
    return np.arctanh(np.clip(rho / RHO_MAX, -limit, limit))
