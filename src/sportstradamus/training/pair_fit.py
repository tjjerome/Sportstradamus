"""The pair model's weekly refit: a league's settled props, paired by game, and its table.

Every settled prop the cached training matrices hold at a posted line (a sportsbook's or an
app's) is paired with every other such prop of its game: two markets of one player, two
teammates, two opponents. ``pair_table.fit`` estimates the league's table from those
pairs, counted (``pair_counts``). In a league ``pair_correlation.ROLE_SHARES`` names, the role
cells it names take a slope on side b's trailing share; in a league
``pair_correlation.LINK_MARKETS`` names, two teammates' legs of the linked markets take a slope
on their play-by-play link, fit on ``linked_pairs``. ``refit`` writes the table to the league's
folder, where ``pair_correlation.tables`` reads it. A pass of ``meditate`` over whole leagues calls
``refit`` once every league has trained, on the matrices it just refreshed.
"""

from __future__ import annotations

import importlib.resources as pkg_resources
import json

import click
import numpy as np
import pandas as pd

from sportstradamus import data
from sportstradamus.helpers.io import (
    LEAGUES_DIR,
    _atomic_write_json,
    market_file_slug,
    read_gamelog,
    read_history,
)
from sportstradamus.helpers.training_quotes import PRICED_AUTHENTICITY
from sportstradamus.prediction import pair_correlation, team_legs
from sportstradamus.stats import Stats, pair_links
from sportstradamus.stats.base import is_mlb_pitcher_market
from sportstradamus.training import pair_table
from sportstradamus.training.markets import ALL_MARKETS

# A table's values are written to this many places: a correlation moves under 1e-4.
_PLACES = 4
# A prop's chance to go over is the over rate of its market's props in the same tenth of the
# stored price. The stored price itself runs off the outcomes in the markets near even, and a
# marginal that is off shows up as correlation.
_PRICE_BANDS = 10
# A market with no more distinct stored prices than this is one band: the apps' fantasy
# scores carry a handful.
_MIN_DISTINCT_PRICES = 20
# No band's rate is taken closer to 0 or 1 than this: the copula scores a chance by its
# normal quantile.
_CHANCE_CLIP = 0.02
# A market with fewer posted, settled props than this is left out: its bands' over rates
# would be noise, which the fit reads as correlation. The research reads used the same floor.
_MIN_MARKET_PROPS = 200
# Game predicates need results from this many independent games before fitting a table entry.
_MIN_GAME_RESULTS = 30
# All a pair's outcome chance depends on, and so all ``pair_counts`` keeps of a pair.
_SUPPORT = ["scope", "role_a", "market_a", "role_b", "market_b", "p_a", "p_b", "over_a", "over_b"]
# MLB's gamelog columns a prop's place in its game's lineup is read from: its matrices number no
# position.
_LINEUP = ["battingOrder", "starting batter", "starting pitcher"]


def settled_props(stat_data: Stats) -> pd.DataFrame:
    """A league's settled props at posted lines, one row a player, game and market.

    A row carries its ``game``, ``team``, ``player``, listed ``position`` (MLB's: the player's
    place in that game's lineup, ``_lineup_slots``), ``role`` (what the table keys a leg by,
    ``pair_correlation.roles``), ``market``, ``date``, whether it went ``over``, its chance
    ``p`` of going over, and the player's role shares going into the game (one column a share
    ``SHARE_COLUMNS`` names). A push, a stand-in line, a prop whose game the gamelog does not
    hold, a player's props on a date he played twice and an MLB prop whose player had no place
    in the lineup its market prices are left out, and so is a market with fewer posted, settled
    props than ``_MIN_MARKET_PROPS``.
    """
    frames = []
    for market in ALL_MARKETS[stat_data.league]:
        matrix = pd.read_parquet(
            pkg_resources.files(data)
            / "training_data"
            / f"{market_file_slug(stat_data.league, market)}.parquet",
            columns=[
                "Date",
                "Player",
                "Line",
                "Odds",
                "Result",
                "QuoteAuthenticity",
                "Player position",
            ],
        )
        posted = matrix[matrix["QuoteAuthenticity"].isin(PRICED_AUTHENTICITY)]
        frames.append(posted.assign(market=market, Date=posted["Date"].dt.strftime("%Y-%m-%d")))
    return in_games(pd.concat(frames, ignore_index=True), stat_data)


def in_games(posted: pd.DataFrame, stat_data: Stats) -> pd.DataFrame:
    """``settled_props`` of any posted lines with their results.

    Args:
        posted: One row a player, date and market: ``Player``, ``Date`` (an ISO day), ``market``,
            ``Line``, ``Result``, the stored price ``Odds`` and the listed ``Player position``.
        stat_data: The league's ``Stats``.
    """
    league, keys = stat_data.league, stat_data.log_strings
    shares = pair_correlation.SHARE_COLUMNS.get(league, [])
    # From disk, not ``stat_data.gamelog``: a meditate pass cuts that to the training window
    # (``trim_gamelog``) before the refit runs.
    log = read_gamelog(league.lower())["gamelog"].sort_values([keys["player"], keys["date"]])
    through = pair_correlation.trailing_shares(log, keys["player"], keys["date"], shares)
    # The shares join one game back: a prop is priced before its own game is played.
    games = pd.DataFrame(
        {
            "player": log[keys["player"]],
            # The day alone: the NBA's gamelog writes 2026-11-21T00:00:00.
            "date": log[keys["date"]].astype(str).str[:10],
            "game": log[keys["game"]].astype(str),
            "team": log[keys["team"]],
        }
    ).join(through.groupby(log[keys["player"]]).shift(1))
    if league == "MLB":
        games = games.join(log[_LINEUP])
    # A prop does not say which of a player's two games on one date it was for.
    games = games[games.groupby(["player", "date"])["game"].transform("nunique") == 1]

    settled = posted[posted["Result"] != posted["Line"]]
    settled = settled[settled.groupby("market")["Line"].transform("size") >= _MIN_MARKET_PROPS]
    over = settled["Result"] > settled["Line"]
    band = settled.groupby("market")["Odds"].transform(_price_band)
    rate = over.groupby([settled["market"], band]).transform("mean")
    props = pd.DataFrame(
        {
            "player": settled["Player"],
            "date": settled["Date"],
            "position": settled["Player position"],
            "market": settled["market"],
            "over": over,
            "p": rate.clip(_CHANCE_CLIP, 1 - _CHANCE_CLIP),
        }
    ).merge(games, on=["player", "date"])
    if league == "MLB":
        props["position"] = _lineup_slots(props)
        props = props.dropna(subset="position")
    else:
        # The matrix numbers a position by its place in the league's list, from 1.
        props["position"] = props["position"].map(lambda slot: stat_data.positions[int(slot) - 1])
    props["role"] = pair_correlation.roles(league, props["position"], props)
    return props


def _price_band(price: pd.Series) -> pd.Series:
    """Each prop's tenth of its market's stored prices, one band where they are few."""
    if price.nunique() > _MIN_DISTINCT_PRICES:
        return pd.qcut(price.rank(method="first"), _PRICE_BANDS, labels=False)
    return pd.Series(0, index=price.index)


def settled_game_props(league: str) -> pd.DataFrame:
    """One posted pregame line with an exact sportsbook probability per game and predicate."""
    history = read_history()
    if "Game Result" not in history or "Game ID" not in history:
        return pd.DataFrame()
    games = history.loc[
        history["League"].eq(league)
        & history["Game ID"].notna()
        & history["Game Result"].isin(["win", "loss"])
        & history["Book Prob"].between(0, 1, inclusive="neither")
        & history["Boost"].gt(0)
    ].copy()
    if games.empty:
        return games
    games["market"] = [team_legs.pair_market(row) for row in games.to_dict("records")]
    games["distance"] = games["Book Prob"].sub(0.5).abs()
    games = (
        games.loc[games["market"].ne("")]
        .sort_values(["distance", "Scored At"], ascending=[True, False])
        .drop_duplicates(["Game ID", "market"])
    )
    games = games.loc[games.groupby("market")["Game ID"].transform("size") >= _MIN_GAME_RESULTS]
    return pd.DataFrame(
        {
            "game": games["Game ID"].astype(str),
            "team": games["Team"],
            "player": "|" + games["Game ID"].astype(str),
            "role": games["Market Level"].map(team_legs.SLOTS),
            "market": games["market"],
            "date": games["Date"].astype(str).str[:10],
            "over": games["Game Result"].eq("win"),
            "p": games["Book Prob"].clip(_CHANCE_CLIP, 1 - _CHANCE_CLIP),
        }
    )


def _lineup_slots(props: pd.DataFrame) -> pd.Series:
    """Each MLB prop's place in its game's lineup: ``B1`` to ``B9``, ``P``, or blank.

    A batter market's prop takes a starting batter's slot and a pitcher market's the starting
    pitcher's ``P``; any other prop's player had no place in the lineup that market prices.
    """
    pitcher = props["market"].map(is_mlb_pitcher_market)
    slot = "B" + props["battingOrder"].astype(str)
    conditions = [pitcher & props["starting pitcher"], ~pitcher & props["starting batter"]]
    placed = np.select(conditions, ["P", slot], None)
    return pd.Series(placed, index=props.index)


def settled_pairs(props: pd.DataFrame, league: str) -> pd.DataFrame:
    """Every pair of one game's props, one row a pair.

    ``pair_counts`` counts them for ``pair_table.fit`` and ``pair_table.fit_share_slopes`` takes
    them uncounted. Side a is the leg with the smaller ``(role, market)``, the order
    ``pair_correlation.correlation`` reads a pair in. ``share_b`` is the side-b player's role
    share where ``ROLE_SHARES`` names one for the pair's scope and roles, blank elsewhere;
    ``player_a`` and ``player_b`` name each side's player.
    """
    role_shares = pair_correlation.ROLE_SHARES.get(league, {})
    side = [
        "game",
        "team",
        "player",
        "role",
        "market",
        "p",
        "over",
        *sorted(set(role_shares.values())),
    ]
    pairs = (
        props[side]
        .add_suffix("_a")
        .merge(props[side].add_suffix("_b"), left_on="game_a", right_on="game_b")
    )
    # NUL sorts below every name character, so a key orders as its (role, market) tuple does:
    # the order ``pair_correlation.correlation`` reads a pair in.
    key_a = pairs["role_a"] + "\0" + pairs["market_a"]
    key_b = pairs["role_b"] + "\0" + pairs["market_b"]
    # The merge holds each pair in both orders and each prop against itself. One order stays:
    # the smaller key first, and two players on one key by name.
    pairs = pairs[
        (key_a < key_b) | ((key_a == key_b) & (pairs["player_a"] < pairs["player_b"]))
    ].copy()
    game_slot = pairs[["role_a", "role_b"]].isin(team_legs.SLOTS.values())
    pairs = pairs.loc[~game_slot.all(axis=1)]
    pairs["scope"] = np.select(
        [
            pairs["role_a"].eq("GAME") | pairs["role_b"].eq("GAME"),
            pairs["player_a"] == pairs["player_b"],
            pairs["team_a"] == pairs["team_b"],
        ],
        ["game", "player", "team"],
        "opp",
    )
    pairs["share_b"] = np.nan
    for (scope, role_a, role_b), share in role_shares.items():
        named = (
            (pairs["scope"] == scope) & (pairs["role_a"] == role_a) & (pairs["role_b"] == role_b)
        )
        pairs.loc[named, "share_b"] = pairs.loc[named, f"{share}_b"]
    return pairs[[*_SUPPORT, "share_b", "player_a", "player_b"]].reset_index(drop=True)


def pair_counts(props: pd.DataFrame, league: str) -> pd.DataFrame:
    """Every pair of one game's props, counted, as ``pair_table.fit`` takes them.

    A pair's outcome chance depends only on its scope and each side's role, market, chance and
    outcome, so one row a support point of those, with ``n`` the pairs that landed there, loses
    nothing. The pairs are built a date at a time, so no league's are held whole: MLB's run to
    81 million.
    """
    counts = []
    for _, day in props.groupby("date"):
        counts.append(settled_pairs(day, league).value_counts(_SUPPORT))
        # Within a date nearly every pair is a point of its own, so every date's counts kept
        # apart would come near the pairs' own size. Folding the new counts into the total once
        # they outnumber it holds no more than about twice the league's points.
        if sum(map(len, counts[1:])) >= len(counts[0]):
            counts = [pd.concat(counts).groupby(level=_SUPPORT).sum()]
    return pd.concat(counts).groupby(level=_SUPPORT).sum().rename("n").reset_index()


def linked_pairs(props: pd.DataFrame, league: str, links: pd.DataFrame) -> pd.DataFrame:
    """The settled pairs a league's link slopes fit on, each with its link going into its game.

    A pair is two teammates' legs, side a's of a leading market and side b's of a following one
    (``pair_correlation.LINK_MARKETS``), and its link the last row of ``links`` from side a's
    player to side b's dated before the game. A pair with none is left out. The pairs are built
    a date at a time from the linked markets' props alone.

    Args:
        props: The league's settled props (``settled_props``).
        league: Their league.
        links: Its teammates' links through each game together (``pair_links.trailing``).

    Returns:
        ``settled_pairs``' columns, the game's ``date`` and the pair's ``link``, one row a pair.
    """
    leads, follows = pair_correlation.LINK_MARKETS[league]
    pairs = pairs_by_date(props[props["market"].isin(leads | follows)], league)
    pairs = pairs[
        (pairs["scope"] == "team") & pairs["market_a"].isin(leads) & pairs["market_b"].isin(follows)
    ]
    return with_links(pairs, links).dropna(subset="link")


def pairs_by_date(props: pd.DataFrame, league: str) -> pd.DataFrame:
    """``settled_pairs`` of ``props``, built a date at a time, with each pair's ``date``."""
    return pd.concat(
        [settled_pairs(of_day, league).assign(date=day) for day, of_day in props.groupby("date")],
        ignore_index=True,
    )


def with_links(pairs: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Dated pairs with each one's ``link`` going into its game, blank where it has none."""
    read = links.rename(columns={"one": "player_a", "two": "player_b"})
    return pd.merge_asof(
        pairs.assign(date=pd.to_datetime(pairs["date"])).sort_values("date"),
        read.assign(date=pd.to_datetime(read["date"])).sort_values("date"),
        on="date",
        by=["player_a", "player_b"],
        allow_exact_matches=False,
    )


def refit(stat_data: Stats) -> None:
    """Fit a league's pair model on its settled props at posted lines and write its table.

    The table is fitted on the pairs' counts (``pair_table.fit``), whatever form the league's
    current one has. It adds, in a league ``pair_correlation.ROLE_SHARES`` names, the slopes
    ``pair_table.fit_share_slopes`` finds on its settled pairs and, in a league
    ``pair_correlation.LINK_MARKETS`` names, the slopes ``pair_table.fit_link_slopes`` finds on
    its ``linked_pairs``.
    """
    league = stat_data.league
    props = settled_props(stat_data)
    game_props = settled_game_props(league)
    combined = props if game_props.empty else pd.concat([props, game_props], ignore_index=True)
    counts = pair_counts(combined, league)
    table = pair_table.fit(counts)
    if league in pair_correlation.ROLE_SHARES:
        pairs = settled_pairs(props, league)
        table["slopes"] = pair_table.fit_share_slopes(table, pairs, league)
    if league in pair_correlation.LINK_MARKETS:
        # From disk, as ``settled_props`` reads it.
        log = read_gamelog(league.lower())["gamelog"]
        links = pair_links.trailing(league, log, stat_data.log_strings)
        linked = linked_pairs(props, league, links)
        table["slopes"] = pair_table.fit_link_slopes(table, linked)
    by_scope = counts.groupby("scope")["n"].sum()
    fitted = {
        "from": props["date"].min(),
        "through": props["date"].max(),
        "pairs": int(by_scope.sum()),
    }
    rounded = json.loads(json.dumps(table), parse_float=lambda text: round(float(text), _PLACES))
    _atomic_write_json(
        {"fitted": fitted, "table": rounded},
        LEAGUES_DIR / league.lower() / pair_correlation.TABLE_FILE,
    )
    sizes = ", ".join(f"{key} {len(entries):,}" for key, entries in table.items())
    click.echo(
        f"[{league}] pair model: {len(props):,} props, {fitted['from']} to {fitted['through']}; "
        f"{fitted['pairs']:,} pairs ({by_scope.to_dict()}); table {sizes}"
    )
