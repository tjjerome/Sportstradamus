"""Pairwise correlation scoring and parlay-construction entry point.

:func:`find_correlation` takes the flat list of scored offers produced by
:func:`process_offers`, groups them by game, looks up each game's leg-pair
correlations, and annotates each offer with its most correlated team-mate and
opponent legs.  A league with a pair table reads them from the pair model
(:mod:`sportstradamus.prediction.pair_correlation`); the others read the per-team
stratified matrices (``leagues/{league}/corr_same_team.parquet`` and
``leagues/{league}/corr_opposing.parquet``).  It also calls
:func:`sportstradamus.prediction.parlay.beam_search_parlays` to enumerate the
top parlay combinations.
"""

from __future__ import annotations

import importlib.resources as pkg_resources
import re
import warnings
from itertools import combinations
from typing import Literal

import line_profiler
import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus import data
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE, banned, stat_map
from sportstradamus.prediction import pair_correlation
from sportstradamus.prediction.ev_stamp import EV_STAMP_COLS
from sportstradamus.prediction.joint import pair_joint
from sportstradamus.prediction.offer_records import SCORED_RECORD_COLS
from sportstradamus.prediction.parlay import (
    GameArrays,
    GameScoringContext,
    beam_search_parlays,
    leg_market_map,
    resolve_leg_stat,
)
from sportstradamus.prediction.payouts import SLEEPER_FULL_REFUND_MAX_SIZE, payout_curve_for
from sportstradamus.spiderLogger import logger
from sportstradamus.stats import pair_links
from sportstradamus.stats.base import earliest_last

# Legacy weighting from the unified-matrix era: same-team and cross pairs
# (where the team is the offensive actor) are weighted higher than the
# team's view of the opposing team's same-team pairs.
_OFFENSIVE_PAIR_WEIGHT: float = 0.75
_DEFENSIVE_PAIR_WEIGHT: float = 1.0 - _OFFENSIVE_PAIR_WEIGHT

# Boost-product caps for the parlay search (consumed by ``beam_search_parlays``
# via the ``max_boost`` arg). Underdog promo stacking is tighter than the rest.
_MAX_BOOST_UNDERDOG: float = 2.5
_MAX_BOOST_OTHER: float = 60.0


# Caps on a game's pool, the legs its beam search and story menu draw from. A ranked pool
# always fills to its cap, and the search's cost grows with it: 24 legs cost about 1.4 s a game.
_MAX_OFFERS_PER_PLAYER: int = 2
_MAX_OFFERS_PER_TEAM: int = 12
_MAX_OFFERS_PER_GAME: int = 24

# A pool leg is listed as an offer's correlated partner above this correlation.
_DISPLAY_CORR_FLOOR: float = 0.05

# Per-league player-position resolution (consumed by _resolve_player_positions):
# the usage-profile stat that ranks players within a (team, position) group, its
# tiebreaker column, and the depth-chart position labels indexed by lineup slot.
# MLB is absent — it ranks by batting order instead.
_LEAGUE_USAGE_STAT = {"NBA": "MIN", "WNBA": "MIN", "NFL": "snap pct", "NHL": "TimeShare"}
_LEAGUE_USAGE_TIEBREAKER = {
    "NBA": "USG_PCT short",
    "WNBA": "USG_PCT short",
    "NFL": "route participation short",
    "NHL": "Fenwick short",
}
_LEAGUE_POSITIONS = {
    "NBA": ["P", "C", "F", "W", "B"],
    "NFL": ["QB", "WR", "RB", "TE"],
    "NHL": ["C", "W", "D", "G"],
    "WNBA": ["G", "F", "C"],
}

# The MLB correlation matrices key hitters B1..B9, so a leg whose resolved slot
# falls outside the lineup — a pitcher, or a hitter get_depth could not place —
# takes the pitcher label.
_MLB_LINEUP_SLOTS: int = 9


def _team_slice(corr_df: pd.DataFrame, team: str) -> pd.Series:
    """Return the R series for one team from a stratified correlation DataFrame.

    Args:
        corr_df: Stratified correlation DataFrame with MultiIndex
            ``(team, market_a, market_b)`` and a single ``R`` column.
        team: Team abbreviation to look up.

    Returns:
        A Series indexed by ``(market_a, market_b)`` for the requested team,
        empty if the team has no entries.
    """
    try:
        return corr_df.loc[team]["R"]
    except KeyError:
        return pd.Series([], dtype=float)


def _build_game_corr_map(
    team: str,
    opp: str,
    c_same: pd.DataFrame,
    c_opp: pd.DataFrame,
) -> dict[tuple[str, str], float]:
    """Combine same-team and opposing matrices into one pair-keyed lookup.

    Keys preserve the legacy ``_OPP_`` prefix convention so the rest of
    :func:`find_correlation` can keep using string-keyed lookups:

    * ``(a, b)`` — same-team pair on ``team``.
    * ``(_OPP_a, _OPP_b)`` — same-team pair on ``opp`` (i.e. ``team`` faces it).
    * ``(a, _OPP_b)`` — cross pair where ``a`` is on ``team`` and ``b`` on ``opp``.

    Cross pairs are summed across the two perspectives (team's gamelog and
    opp's gamelog) to mirror the legacy unified-matrix arithmetic.
    """
    c_map: dict[tuple[str, str], float] = {}

    for (a, b), r in _team_slice(c_same, team).items():
        key = (a, b)
        c_map[key] = c_map.get(key, 0.0) + r * _OFFENSIVE_PAIR_WEIGHT

    for (a, b), r in _team_slice(c_same, opp).items():
        key = (f"_OPP_{a}", f"_OPP_{b}")
        c_map[key] = c_map.get(key, 0.0) + r * _DEFENSIVE_PAIR_WEIGHT

    for (a, b), r in _team_slice(c_opp, team).items():
        key = (a, f"_OPP_{b}")
        c_map[key] = c_map.get(key, 0.0) + r * _OFFENSIVE_PAIR_WEIGHT

    for (a, b), r in _team_slice(c_opp, opp).items():
        # opp file convention: level 1 is opp's market, level 2 is team's market.
        key = (b, f"_OPP_{a}")
        c_map[key] = c_map.get(key, 0.0) + r * _OFFENSIVE_PAIR_WEIGHT

    return c_map


def _team_tables(league: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A league's per-team correlation tables: its same-team pairs, then its opposing pairs."""
    league_dir = pkg_resources.files(data) / "leagues" / league.lower()
    tables = []
    for name in ("corr_same_team.parquet", "corr_opposing.parquet"):
        table = pd.read_parquet(league_dir / name)
        table.rename_axis(["team", "market", "correlation"], inplace=True)
        table.columns = ["R"]
        tables.append(table)
    return tables[0], tables[1]


def _role_shares(league: str, stat_data) -> pd.DataFrame:
    """Each player's trailing role shares through each of his games on record, oldest first.

    One row a player's game: ``player``, ``date`` (as the gamelog writes it, an ISO day)
    and the gamelog's share columns the league's pair model reads, if any
    (``pair_correlation.SHARE_COLUMNS``).
    """
    keys = stat_data.log_strings
    columns = pair_correlation.SHARE_COLUMNS.get(league, [])
    log = stat_data.gamelog
    shares = pair_correlation.trailing_shares(log, keys["player"], keys["date"], columns)
    return shares.assign(player=log[keys["player"]], date=log[keys["date"]]).sort_values("date")


def _links(league: str, stat_data) -> pd.DataFrame:
    """Each pair of teammates' link through each of their games together on record.

    As ``pair_links.trailing`` reads it, and only in a league whose table slopes on it
    (``pair_correlation.LINK_MARKETS``): none elsewhere.
    """
    if league in pair_correlation.LINK_MARKETS:
        return pair_links.trailing(league, stat_data.gamelog, stat_data.log_strings)
    return pd.DataFrame(columns=["one", "two", "date", "link"])


def _model_corr_map(
    game_df: pd.DataFrame,
    date: str,
    league: str,
    table: pair_correlation.LeagueTable,
    role_shares: pd.DataFrame,
    links: pd.DataFrame,
) -> dict[tuple[str, str], float]:
    """One game's token-pair correlations from the league's pair model.

    Keyed as :func:`_build_game_corr_map` keys a game's, so :func:`_leg_pair_corr_boost`
    reads either: a pair of ``position.market`` tokens, the opponent's ``_OPP_``-prefixed.
    Two tokens of one side are a player's own two markets when they share a slot and two
    teammates' otherwise, and both teams read the one table at full strength. A leg's role
    (``pair_correlation.roles``) is cut from its slot and its player's trailing shares
    through his last game before ``date``, and two teammates' link (``links``, as
    ``pair_links.trailing`` reads it) through their last game together before it.
    """
    latest = role_shares[role_shares["date"] < date].groupby("player").tail(1)
    shares = latest.set_index("player").drop(columns="date")
    # The game's players first: a league's links run to a million rows.
    mates = links[links["one"].isin(game_df["Player"])]
    latest_links = mates[mates["date"] < date].groupby(["one", "two"]).tail(1)
    link_of = dict(
        zip(
            zip(latest_links["one"], latest_links["two"], strict=True),
            latest_links["link"],
            strict=True,
        )
    )
    player_of = {
        token: player
        for player, tokens in zip(game_df["Player"], game_df["cMarket"], strict=True)
        for token in tokens
    }
    slots, markets = zip(*(token.split(".", 1) for token in player_of), strict=True)
    positions = pd.Series(slots).str.replace("_OPP_", "")
    roles = pair_correlation.roles(league, positions, shares.reindex(list(player_of.values())))
    by_player = shares.to_dict("index")
    legs = {
        token: (slot, pair_correlation.Leg(role, market, by_player.get(player, {}), player))
        for (token, player), slot, market, role in zip(
            player_of.items(), slots, markets, roles, strict=True
        )
    }
    c_map = {}
    for (x, (slot_x, leg_x)), (y, (slot_y, leg_y)) in combinations(legs.items(), 2):
        if ("_OPP_" in slot_x) != ("_OPP_" in slot_y):
            scope = "opp"
        else:
            scope = "player" if slot_x == slot_y else "team"
        c_map[x, y] = pair_correlation.correlation(table, league, scope, leg_x, leg_y, link_of)
    return c_map


def _leg_bets(player: str, bet: str, n_markets: int) -> list[str]:
    """Per-cMarket Over/Under labels for a leg; the 2nd flips for ``vs.`` props."""
    bets = [bet] * n_markets
    if "vs." in player:
        bets[1] = "Under" if bet == "Over" else "Over"
    return bets


def _leg_pair_corr_boost(leg1, leg2, c_map, team_mod_map, opp_mod_map):
    """Correlation and boost modifier for one leg pair (the cm1×cm2 inner loops).

    Returns ``(rho, boost)`` with ``rho`` already averaged over the two cMarket
    lists, ready to drop symmetrically into the game's C and M matrices.
    """
    cm1 = leg1["cMarket"]
    cm2 = leg2["cMarket"]
    b1 = _leg_bets(leg1["Player"], leg1["Bet"], len(cm1))
    b2 = _leg_bets(leg2["Player"], leg2["Bet"], len(cm2))
    n1 = leg1["Player"]
    n2 = leg2["Player"]

    distinct = not (n1 in n2 or n2 in n1)
    rho = 0
    boost = 1 if distinct else 0
    for xi, x in enumerate(cm1):
        for yi, y in enumerate(cm2):
            # Two players resolved to one position key (MLB's modal batting-slot
            # fallback before lineups post) would read the slot's own block — a
            # within-player correlation that says nothing about the pair.
            if distinct and x.split(".", 1)[0] == y.split(".", 1)[0]:
                increment = 0
            else:
                increment = c_map.get((x, y), c_map.get((y, x), 0))
            if b1[xi] != b2[yi]:
                increment = -increment
            rho += increment

            mod_map = team_mod_map if ("_OPP_" in x) == ("_OPP_" in y) else opp_mod_map

            x_key = re.sub(r"[0-9]", "", x).replace("_OPP_", "")
            y_key = re.sub(r"[0-9]", "", y).replace("_OPP_", "")

            modifier = mod_map.get(frozenset([x_key, y_key]), [1, 1])
            boost *= modifier[0] if b1[xi] == b2[yi] else modifier[1]

    return rho / len(cm1) / len(cm2), boost


def _leg_opp_boost(game_df, platform):
    """Opposite-side payout multiplier per leg — Sleeper Flex devig input only.

    ``Boost_Over``/``Boost_Under`` mean different things per platform: for
    Sleeper they are raw decimal odds (books/sleeper.py::get_sleeper); for Underdog
    they are baseline-scaled promo components (model_prob.py's
    UNDERDOG_BOOST_BASELINE multiply). Gate on platform explicitly rather
    than column presence alone, or Underdog's values would silently feed
    no_vig_odds as if they were fair decimal odds.
    """
    if platform != "Sleeper" or "Boost_Over" not in game_df.columns:
        return np.full(len(game_df), np.nan)
    return np.where(
        game_df["Bet"].to_numpy() == "Over",
        game_df["Boost_Under"].to_numpy(),
        game_df["Boost_Over"].to_numpy(),
    )


def _build_correlation_matrices(game_df, game_dict, c_map, team_mod_map, opp_mod_map, platform):
    """Per-game leg×leg correlation (C) / boost (M) matrices and the pair-value grid.

    Returns a :class:`GameArrays` bundling the symmetric leg matrices ``C``/``M``,
    the pair grid ``EV`` beam search ranks leg sets by (the copula's chance both legs
    hit, scaled by the legs' boosts and ``M``), the ``lift`` the partner columns show
    (that chance over the legs' independent product), and the per-leg probability /
    boost vectors beam search consumes. ``EV`` and ``lift`` are built on each leg's
    lead chance: the fitted one, and the model's for a leg the fit did not price.
    """
    C = np.eye(len(game_dict))
    M = np.zeros([len(game_dict), len(game_dict)])
    p_model = game_df["Win Prob"].to_numpy()
    p_fit = game_df["Fit Prob"].to_numpy()
    p_lead = np.where(np.isnan(p_fit), p_model, p_fit)
    p_books = game_df["Market Prob"].to_numpy()
    # ``Push Prob`` is added by :func:`model_prob` for integer-line discrete markets;
    # missing for combo legs etc. — fill 0.0 so the analytical mvn.cdf path runs.
    if "Push Prob" in game_df.columns:
        p_push = game_df["Push Prob"].fillna(0.0).to_numpy()
    else:
        p_push = np.zeros(len(game_df), dtype=float)
    boosts = game_df["Boost"].to_numpy()
    opp_boost = _leg_opp_boost(game_df, platform)
    for i, j in combinations(range(len(game_dict)), 2):
        rho, boost = _leg_pair_corr_boost(
            game_dict[i], game_dict[j], c_map, team_mod_map, opp_mod_map
        )
        C[i, j] = C[j, i] = rho
        M[i, j] = M[j, i] = boost

    both = pair_joint(p_lead, C)
    # No payout scales EV: it only ranks leg sets, and a Flex-only list pays 0 at 2 picks.
    EV = both * (boosts.reshape(len(boosts), 1) * M * boosts)
    return GameArrays(
        C=C,
        M=M,
        EV=EV,
        lift=both / np.outer(p_lead, p_lead),
        p_model=p_model,
        p_fit=p_fit,
        p_books=p_books,
        p_push=p_push,
        boosts=boosts,
        opp_boost=opp_boost,
    )


def _resolve_player_positions(league_df, league, stat_data):
    """Label each leg with the position+rank the correlation matrices are keyed by.

    Non-MLB: drop combo / ``vs.`` legs, rank players within (team, position) by
    the league's usage profile, and suffix the rank (``G1``/``G2``/...). MLB:
    re-resolve the batting order through ``stat_data`` and label the slot
    ``B1``..``B9``, or ``P`` for a pitcher or an unresolved hitter. Returns the
    updated ``league_df`` (the non-MLB branch drops rows, so the caller must
    rebind).
    """
    if league != "MLB":
        league_df["Player position"] = league_df["Player position"].apply(
            lambda x: (
                _LEAGUE_POSITIONS[league][x - 1]
                if isinstance(x, int)
                else [_LEAGUE_POSITIONS[league][i - 1] for i in x]
            )
        )
        combo_df = league_df.loc[league_df.Player.str.contains(r"\+|vs.")]
        league_df = league_df.loc[~league_df.index.isin(combo_df.index)]
        player_df = league_df[["Player", "Team", "Player position"]]
        player_df.drop_duplicates(inplace=True)
        stat_data.profile_market(_LEAGUE_USAGE_STAT[league])
        usage = pd.DataFrame(
            stat_data.playerProfile[
                [_LEAGUE_USAGE_STAT[league] + " short", _LEAGUE_USAGE_TIEBREAKER[league]]
            ]
        )
        usage.reset_index(inplace=True)
        usage.rename(
            columns={
                "player display name": "Player",
                "playerName": "Player",
                "PLAYER_NAME": "Player",
            },
            inplace=True,
        )
        player_df = player_df.merge(usage, how="left").fillna(0).infer_objects(copy=False)
        ranks = (
            player_df.sort_values(_LEAGUE_USAGE_TIEBREAKER[league], ascending=False)
            .groupby(["Team", "Player position"])
            .rank(ascending=False, method="first")[_LEAGUE_USAGE_STAT[league] + " short"]
            .astype(int)
        )
        player_df["Player position"] = player_df["Player position"] + ranks.astype(str)
        player_df.index = player_df.Player
        player_df = player_df["Player position"].to_dict()
        league_df["Player position"] = league_df.Player.map(player_df)
    else:
        # The offer column is 0 on every MLB leg — playerProfile["position"] is filled
        # only for non-MLB leagues — and base_profile has since rebuilt playerProfile
        # from scratch for this date, zeroing the depth process_offers resolved.
        # Re-resolve it here, one record a leg: get_depth raises on a combo leg listed twice.
        # The leg's earliest game is the one kept, the game its feature row is built on.
        records = earliest_last(league_df[["Player", "Team", "Date"]].to_dict("records"))
        stat_data.get_depth(list({record["Player"]: record for record in records}.values()))
        depth = stat_data.playerProfile["depth"].to_dict()
        slot_labels = []
        for player in league_df.Player:
            # find_correlation has already collapsed a " vs. " leg's Team to one
            # abbreviation, so its second component carries that player's modal slot
            # rather than the slot his own team posted.
            slots = [depth.get(p, 0) for p in player.replace(" vs. ", " + ").split(" + ")]
            labels = [f"B{int(s)}" if 1 <= s <= _MLB_LINEUP_SLOTS else "P" for s in slots]
            slot_labels.append(labels[0] if len(labels) == 1 else labels)
        league_df["Player position"] = pd.Series(slot_labels, index=league_df.index, dtype=object)
    return league_df


def _build_cmarket(league_df, league, platform):
    """Add ``cMarket``, each leg's key into the league's correlation matrices.

    One ``position.market`` token per leg — a list, for multi-position combo
    legs — with the market under the league's own name, the one its correlation
    matrices are keyed by.
    """
    stat_by_label = leg_market_map(league, platform)
    league_df["cMarket"] = league_df.apply(
        lambda x: (
            [x["Player position"] + "." + resolve_leg_stat(x["Market"], stat_by_label)]
            if isinstance(x["Player position"], str)
            else [
                p + "." + resolve_leg_stat(x["Market"], stat_by_label) for p in x["Player position"]
            ]
        ),
        axis=1,
    )
    return league_df


def _assemble_game_frame(date_df, team):
    """Concatenate a team's legs with its opponent's and any split (combo) legs.

    ``date_df`` is one game date's legs. Opponent and split legs get their
    ``cMarket`` tokens ``_OPP_``-prefixed so the correlation lookup can tell the
    two sides of the matchup apart. Returns ``(game_df, opp)``.
    """
    team_df = date_df.loc[date_df["Team"] == team]
    opp = team_df.Opponent.mode().values[0]
    opp_df = date_df.loc[date_df["Team"] == opp]
    if not opp_df.empty:
        opp_df["cMarket"] = opp_df.apply(lambda x: ["_OPP_" + c for c in x["cMarket"]], axis=1)
    split_df = date_df.loc[
        date_df["Team"].str.contains("/")
        & (date_df["Team"].str.contains(team) | date_df["Team"].str.contains(opp))
    ]
    if not split_df.empty:
        split_df["cMarket"] = split_df.apply(
            lambda x: [
                ("_OPP_" + c) if (x["Team"].split("/")[d] == opp) else c
                for d, c in enumerate(x["cMarket"])
            ],
            axis=1,
        )
    game_df = pd.concat([team_df, opp_df, split_df])
    game_df.drop_duplicates(subset=["Player", "Market", "Bet", "Line"], inplace=True)
    return game_df, opp


def _game_frames(league_df):
    """Yield ``(game_df, team, opp, date)`` for each game of a league's slate.

    One frame per game date: a team with offers on two dates (an MLB series, an
    NBA back-to-back) plays two games, and their legs do not parlay together. The
    earliest date comes first, because the stored correlation slice and
    pair-modifier file keep the first of two rows for one game and leg pair, and
    both games of a series carry the same ``Game`` key.
    """
    # groupby sorts its keys, and an ISO date string sorts by date.
    for date, date_df in league_df.groupby("Date"):
        checked_teams = set()
        for team in date_df.Team.unique():
            if "/" in team or team in checked_teams:
                continue
            game_df, opp = _assemble_game_frame(date_df, team)
            checked_teams.update((team, opp))
            yield game_df, team, opp, date


def _select_bet_offers(game_df):
    """The game's pool, the legs its entries and stories are built from.

    The legs the fit priced, highest ``EV`` first: one side of a line, then as many as the
    per-player, per-team and per-game caps allow. No floor applies, so a game whose every
    leg sits under break-even still fills its pool.
    """
    ranked = (
        game_df.dropna(subset="EV")
        .sort_values("EV", ascending=False, kind="stable")
        .drop_duplicates(subset=["Player", "Team", "Market", "Line"])
    )
    ranked = ranked.groupby("Player").head(_MAX_OFFERS_PER_PLAYER)
    return ranked.groupby("Team").head(_MAX_OFFERS_PER_TEAM).head(_MAX_OFFERS_PER_GAME)


def _corr_partners(legs: pd.DataFrame, market_map: dict[str, str]) -> list[dict]:
    """One structured record per correlated partner: player/market/bet/line/league/mult.

    ``market`` is the board's name for it (``market_map`` mirrors the remap ``cli``
    applies after ``process_offers``), so the deep dive finds the partner's row in
    ``current_offers.parquet``; ``league`` is what ``leg_label`` needs to show that
    name the way the board does.
    """
    return [
        {
            "player": r["Player"],
            "market": market_map.get(r["Market"], r["Market"]),
            "bet": r["Bet"],
            "line": float(r["Line"]),
            "league": r["League"],
            "mult": round(float(r["Corr Mult"]), 2),
        }
        for _, r in legs.iterrows()
    ]


def _annotate_correlation_columns(df, game_df, pool, g, market_map):
    """Fill each offer's ``Corr Same`` / ``Corr Opp`` correlated-partner columns in ``df``.

    Every leg of the game, in the pool or not, gets its same-team and opponent
    partners: the legs of ``pool`` it correlates with above ``_DISPLAY_CORR_FLOOR``
    and can share an entry with, best multiplier first, one per player. Each partner
    is a structured record (player/market/bet/line/league/mult), not a display
    string — ``leg_schema.leg_label`` renders it on demand.
    """
    C, M, lift = g.C, g.M, g.lift
    in_pool = game_df.index.isin(pool.index)
    for i, offer in game_df.iterrows():
        # M is 0 on the leg itself, on its player's other legs and on a banned pair.
        indices = in_pool & (C[:, i] > _DISPLAY_CORR_FLOOR) & (M[:, i] > 0)
        corr = game_df.loc[indices].copy()
        corr["Corr Mult"] = lift[indices, i]
        corr = corr.sort_values("Corr Mult", ascending=False).groupby("Player").head(1)
        same = corr.loc[corr["Team"] == offer["Team"]]
        other = corr.loc[corr["Team"] != offer["Team"]]
        # A (Player, Market) pair can span more than one row (Sleeper alt lines), and
        # the same pair plays again on a series' next date, which is another game.
        # Every matched row gets the list, assigned as a same-length Series: a bare
        # list is cast to a 2D array, which mis-shapes on an empty partner list.
        mask = (
            (df["Player"] == offer["Player"])
            & (df["Market"] == offer["Market"])
            & (df["Date"] == offer["Date"])
        )
        same_partners = _corr_partners(same, market_map)
        other_partners = _corr_partners(other, market_map)
        df.loc[mask, "Corr Same"] = pd.Series([same_partners] * mask.sum(), index=df.index[mask])
        df.loc[mask, "Corr Opp"] = pd.Series([other_partners] * mask.sum(), index=df.index[mask])


def _collect_game_corr(game_df, C, M, platform, league, game_label, market_map):
    """Per-game upper-triangle correlation + pair-modifier slice for the dashboard.

    Emits one row per distinct leg pair, keyed by ``Player|Market|Bet`` with the
    canonical ``Market`` code (``market_map`` mirrors the post-``process_offers``
    remap ``cli`` applies) so the slice joins ``current_offers.parquet``. ``C``/``M``
    are positionally aligned to ``game_df`` (the caller reset its index). Correlation
    is line-independent, so same-key pairs at different lines collapse on the
    caller's dedup. ``modifier`` is carried through exactly as prophecize priced the
    pair, including 0.0 for a same-player pair — the dashboard uses those rows to
    mark a slip player's other markets as mutually exclusive, the same way the DFS
    apps refuse them.
    """
    players = game_df["Player"].to_numpy()
    markets = game_df["Market"].to_numpy()
    bets = game_df["Bet"].to_numpy()
    rows = []
    for i, j in combinations(range(len(game_df)), 2):
        leg_i = f"{players[i]}|{market_map.get(markets[i], markets[i])}|{bets[i]}"
        leg_j = f"{players[j]}|{market_map.get(markets[j], markets[j])}|{bets[j]}"
        if leg_i == leg_j:
            continue
        leg_a, leg_b = sorted((leg_i, leg_j))
        rows.append(
            {
                "Platform": platform,
                "League": league,
                "Game": game_label,
                "leg_a": leg_a,
                "leg_b": leg_b,
                "rho": float(C[i, j]),
                "modifier": float(M[i, j]),
            }
        )
    return rows


def _append_story_context(
    story_sink, platform, league, game, date, g, bet_df, pool, search_payouts, full_payouts
):
    """Capture one game's scoring bundle for the story-menu generator.

    No-op unless ``story_sink`` is provided (the pickem variant-sweep caller and
    beam-search-only runs leave it None) and the game's pool holds a leg. The
    bundle lets the generator price story subsets beam search never enumerates.
    """
    if story_sink is None or pool.empty:
        return
    story_sink.append(
        GameScoringContext(
            platform=platform,
            league=league,
            game=game,
            date=str(date),
            g=g,
            bet_df=bet_df,
            leg_indices=tuple(sorted(pool.index.to_numpy())),
            full_payouts=full_payouts,
            payout_base_by_size={
                s: search_payouts[s - 2] for s in range(2, len(search_payouts) + 2)
            },
            # The search list, not the payout table: Underdog's table runs to
            # sizes the engine does not build.
            max_size=len(search_payouts) + 1,
        )
    )


@line_profiler.profile
def _process_league_games(
    df,
    league_df,
    league,
    platform,
    stat_data,
    team_mod_map,
    opp_mod_map,
    search_payouts,
    full_payouts,
    parlay_df,
    corr_sink,
    story_sink,
    market_map,
):
    """Annotate correlations and beam-search parlays for every game in a league.

    For each game frame (:func:`_game_frames`): build the correlation / boost
    matrices, annotate ``df``'s display columns, collect the per-game correlation
    slice into ``corr_sink`` (when not None), and — unless the platform/league is
    parlay-ineligible — capture the game's scoring bundle into ``story_sink``
    (when not None) and beam-search parlays onto ``parlay_df`` (returned). A game's
    correlations come from the league's pair table where it has one, else from its
    per-team tables.
    """
    table = pair_correlation.tables().get(league)
    if table is None:
        c_same, c_opp = _team_tables(league)
    else:
        role_shares = _role_shares(league, stat_data)
        links = _links(league, stat_data)
    # Listed up front so the bar has a total.
    for game_df, team, opp, date in tqdm(
        list(_game_frames(league_df)), desc=f"Checking {league} games", unit="game"
    ):
        c_map = (
            _build_game_corr_map(team, opp, c_same, c_opp)
            if table is None
            else _model_corr_map(game_df, date, league, table, role_shares, links)
        )
        game_df.reset_index(drop=True, inplace=True)
        game_dict = game_df.to_dict("index")
        pool = _select_bet_offers(game_df)
        bet_df = pool.to_dict("index")

        g = _build_correlation_matrices(
            game_df, game_dict, c_map, team_mod_map, opp_mod_map, platform
        )
        _annotate_correlation_columns(df, game_df, pool, g, market_map)

        game = "/".join(sorted([team, opp]))
        if corr_sink is not None:
            corr_sink.extend(
                _collect_game_corr(
                    game_df,
                    g.C,
                    g.M,
                    platform,
                    league,
                    game,
                    market_map,
                )
            )

        if platform in ["Chalkboard", "ParlayPlay"] and league == "MLB":
            continue
        info = {
            "Game": game,
            "Date": date,
            "League": league,
            "Platform": platform,
        }
        max_boost = _MAX_BOOST_UNDERDOG if platform == "Underdog" else _MAX_BOOST_OTHER
        full_refund_below_size = SLEEPER_FULL_REFUND_MAX_SIZE if platform == "Sleeper" else None
        _append_story_context(
            story_sink,
            platform,
            league,
            game,
            date,
            g,
            bet_df,
            pool,
            search_payouts,
            full_payouts,
        )
        best_bets = beam_search_parlays(
            pool,
            g,
            search_payouts,
            full_payouts,
            max_boost,
            bet_df,
            info,
            team,
            opp,
            full_refund_below_size=full_refund_below_size,
        )
        if best_bets:
            parlay_df = pd.concat(
                [parlay_df, pd.DataFrame(best_bets).drop(columns="Bet ID")], ignore_index=True
            )
    return parlay_df


@line_profiler.profile
def find_correlation(
    offers,
    stats,
    platform,
    *,
    contest_variant: Literal["pooled", "power", "flex"] = "pooled",
    corr_sink: list | None = None,
    story_sink: list | None = None,
):
    """Annotate offers with correlation info and build parlay candidates.

    Groups scored offers by game, reads each game's leg-pair correlations (the league's
    pair table, else its per-team parquets), computes pairwise boost modifiers, fills
    ``Corr Same`` / ``Corr Opp`` columns, and calls :func:`beam_search_parlays` for each
    game.

    Args:
        offers: List of scored offer dicts from :func:`process_offers`.
        stats: ``{league: Stats}`` dict for active leagues.
        platform: DFS platform name (e.g. ``"Underdog"``).
        contest_variant: Underdog or Sleeper payout pool. Default ``"pooled"``
            combines ``power`` (sizes 2-3) and ``flex`` (sizes 4-6) into one
            pool; the single-variant names are accepted for the
            ``bet pickem`` path. The legacy single-payout platforms ignore it.
        corr_sink: When provided, each game appends its upper-triangle
            correlation + pair-modifier slice (``Platform, League, Game, leg_a,
            leg_b, rho, modifier``) to this list for the dashboard rail/
            constellation, where ``modifier`` is the exact pair payout multiplier
            priced in (0.0 for a banned/same-player pair). The pickem
            variant-sweep caller leaves it None.
        story_sink: When provided, each game appends a
            :class:`~sportstradamus.prediction.parlay.GameScoringContext` to this
            list so the story-menu generator can price story subsets. The pickem
            variant-sweep caller leaves it None.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(offer_df, parlay_df)`` where
            ``offer_df`` is the full scored slate, the legs the fit priced first by
            ``EV`` and the rest after them by ``Model EV``, and ``parlay_df`` has each
            game's kept entries. An empty ``offers`` list returns empty frames
            carrying the same offer columns.
    """
    if not offers:
        # cli.py maps Market and divides Boost before it checks .empty, so a platform
        # whose every league was skipped still has to hand back the full schema.
        empty_cols = [
            *SCORED_RECORD_COLS,
            *EV_STAMP_COLS,
            "Corr Same",
            "Corr Opp",
            "Position",
            "Game",
        ]
        return pd.DataFrame(columns=empty_cols), pd.DataFrame()

    logger.info("Finding Correlations")

    warnings.simplefilter("ignore")

    df = pd.DataFrame(offers)
    versus_mask = df["Player"].str.contains(" vs. ")
    if versus_mask.any():
        df.loc[versus_mask, "Team"] = df.loc[versus_mask].apply(
            lambda x: x["Team"].split("/")[0 if x["Bet"] == "Over" else 1], axis=1
        )
        df.loc[versus_mask, "Opponent"] = df.loc[versus_mask].apply(
            lambda x: x["Opponent"].split("/")[0 if x["Bet"] == "Over" else 1], axis=1
        )

    combo_mask = df["Team"].apply(lambda x: len(set(x.split("/"))) == 1)
    df.loc[combo_mask, "Team"] = df.loc[combo_mask, "Team"].apply(lambda x: x.split("/")[0])
    df.loc[combo_mask, "Opponent"] = df.loc[combo_mask, "Opponent"].apply(lambda x: x.split("/")[0])

    df["Corr Same"] = None
    df["Corr Opp"] = None
    # Depth-chart labels resolved per league below; combo legs keep "".
    df["Position"] = ""
    # Canonical matchup key shared by offers, parlays, and the corr slice so the
    # dashboard joins them. Distinct from the "Team vs Opp · Date" display label.
    df["Game"] = [
        "/".join(sorted([t, o])) for t, o in zip(df["Team"], df["Opponent"], strict=False)
    ]
    parlay_df = pd.DataFrame(
        columns=[
            "Game",
            "Date",
            "League",
            "Platform",
            "EV",
            "Model EV",
            "Market EV",
            "Boost",
            "Rec Bet",
            "legs",
            "Bet ID",
            "P",
            "PB",
            "Bet Size",
            "Corr Pairs",
            "Boost Pairs",
            "Indep P",
            "Indep PB",
        ]
    )
    # ``search_payouts`` is the single-multiplier-per-size list the beam search prices each
    # size at (0.0 where the variant offers none); ``full_payouts`` is the per-(size,
    # miss-count) lookup driving push-aware EV and the display Boost column.
    search_payouts, full_payouts = payout_curve_for(platform, contest_variant)

    for league in ["NFL", "NBA", "WNBA", "MLB", "NHL"]:
        league_df = df.loc[df["League"] == league]
        if league_df.empty:
            continue
        stat_data = stats.get(league)
        team_mod_map = banned[platform][league]["team"]
        opp_mod_map = banned[platform][league]["opponent"]
        if platform == "Underdog":
            league_df["Boost"] = league_df["Boost"] / UNDERDOG_BOOST_BASELINE

        league_df = _resolve_player_positions(league_df, league, stat_data)
        # _resolve_player_positions returns a slice the function otherwise drops;
        # persist the depth-chart labels onto the returned frame so
        # build_game_context can read Position. Combo legs keep "" — outside MLB
        # they are absent from the slice, and inside it they carry one label per
        # component, which pyarrow refuses to mix with the plain strings when
        # persist writes the offers parquet.
        df.loc[league_df.index, "Position"] = league_df["Player position"].map(
            lambda p: p if isinstance(p, str) else ""
        )
        league_df = _build_cmarket(league_df, league, platform)
        parlay_df = _process_league_games(
            df,
            league_df,
            league,
            platform,
            stat_data,
            team_mod_map,
            opp_mod_map,
            search_payouts,
            full_payouts,
            parlay_df,
            corr_sink,
            story_sink,
            stat_map[platform],
        )

    scored = df.dropna(subset="Model EV")
    return scored.sort_values(["EV", "Model EV"], ascending=False), parlay_df
