"""Pairwise correlation scoring and parlay-construction entry point.

:func:`find_correlation` takes the flat list of scored offers produced by
:func:`process_offers`, groups them by game, reads each game's leg-pair
correlations from the league's pair model
(:mod:`sportstradamus.prediction.pair_correlation`) mixed with the game's own simulated
games (:mod:`sportstradamus.prediction.game_correlation`), and annotates each offer with
its most correlated team-mate and opponent legs.  It also calls
:func:`sportstradamus.prediction.parlay.beam_search_parlays` to enumerate the
top parlay combinations.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus import simulation
from sportstradamus.blend import live_fit
from sportstradamus.blend.ev_stamp import EV_STAMP_COLS
from sportstradamus.game_lines import GAME_FIELDS
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE, banned, stat_map
from sportstradamus.helpers.distributions import EVEN_PICK_PAYOUT
from sportstradamus.helpers.plain_log import logger
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.prediction import pair_correlation, team_legs
from sportstradamus.prediction.game_correlation import with_simulation
from sportstradamus.prediction.joint import pair_joint
from sportstradamus.prediction.parlay import (
    GameArrays,
    GameScoringContext,
    beam_search_parlays,
    leg_market_map,
    mixed_entry_candidates,
    resolve_leg_stat,
)
from sportstradamus.prediction.payouts import MAX_PRODUCT_BOOST, payout_curve_for
from sportstradamus.stats import pair_links
from sportstradamus.stats.base import earliest_last

# Caps on a game's pool, the legs its beam search and story menu draw from. A ranked pool
# always fills to its cap, and the search's cost grows with it: 40 legs cost about 2.3 s a game,
# 24 about 1.1 s, no cap 6.4 s. Legs middling alone but strong together need the room.
_MAX_OFFERS_PER_PLAYER: int = 4
_MAX_OFFERS_PER_TEAM: int = 24
_MAX_OFFERS_PER_GAME: int = 40

# A pool leg is listed as an offer's correlated partner above this correlation.
_DISPLAY_CORR_FLOOR: float = 0.05

# Per-league player-position resolution (consumed by _resolve_player_positions):
# the usage-profile stat that ranks players within a (team, position) group, and
# its tiebreaker column. MLB is absent — it ranks by batting order instead.
_LEAGUE_USAGE_STAT = {"NBA": "MIN", "WNBA": "MIN", "NFL": "snap pct", "NHL": "TimeShare"}
_LEAGUE_USAGE_TIEBREAKER = {
    "NBA": "USG_PCT short",
    "WNBA": "USG_PCT short",
    "NFL": "route participation short",
    "NHL": "Fenwick short",
}

# The MLB pair table's roles are the lineup slots B1..B9 and P, so a leg whose
# resolved slot falls outside the lineup — a pitcher, or a hitter get_depth could
# not place — takes the pitcher label.
_MLB_LINEUP_SLOTS: int = 9

# An entry's columns (``parlay.beam_search_parlays``) and what each holds. The frame the
# games' entries are appended to starts empty, and pandas types a column appended to an
# untyped empty one by a rule it is retiring: stated here, a number stays a number.
_ENTRY_DTYPES: dict[str, type] = {
    "Game": object,
    "Date": object,
    "League": object,
    "Platform": object,
    "EV": float,
    "Model EV": float,
    "Market EV": float,
    "Boost": float,
    "Rec Bet": float,
    "legs": object,
    "Bet ID": object,
    "P": float,
    "PB": float,
    "Bet Size": int,
    "Corr Pairs": object,
    "Boost Pairs": object,
    "Fit Indep P": float,
    "Indep PB": float,
}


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

    Keyed by a pair of ``position.market`` tokens, the opponent's ``_OPP_``-prefixed, as
    :func:`_leg_pair_corr_boost` reads them. Two tokens of one side are a player's own two
    markets when they share a slot and two teammates' otherwise. A leg's role
    (``pair_correlation.roles``) is cut from its slot and its player's trailing shares
    through his last game before ``date``, and two teammates' link (``links``, as
    ``pair_links.trailing`` reads it) through their last game together before it.
    """
    latest = role_shares[role_shares["date"] < date].groupby("player").tail(1)
    shares = latest.set_index("player").drop(columns="date")
    # The game's players first: a league's links run to a million rows.
    mates = links[links["one"].isin(game_df["Player"])]
    latest_links = mates[mates["date"] < date].groupby(["one", "two"]).tail(1)
    pairs = zip(latest_links["one"], latest_links["two"], strict=True)
    link_of = dict(zip(pairs, latest_links["link"], strict=True))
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
        scope = _pair_scope(slot_x, slot_y)
        is_mixed = leg_x.market.startswith("game/") != leg_y.market.startswith("game/")
        c_map[x, y] = pair_correlation.correlation(
            table, scope, leg_x, leg_y, link_of, unseen=np.nan if is_mixed else 0.0
        )
    return c_map


def _pair_scope(one: str, other: str) -> str:
    if "GAME" in {one.removeprefix("_OPP_"), other.removeprefix("_OPP_")}:
        return "game"
    if one.startswith("_OPP_") != other.startswith("_OPP_"):
        return "opp"
    return "player" if one == other else "team"


def _leg_pair_corr_boost(leg1, leg2, c_map, team_mod_map, opp_mod_map):
    """Correlation and boost modifier for one leg pair (the cm1×cm2 inner loops).

    Returns ``(rho, boost)`` with ``rho`` already averaged over the two cMarket
    lists, ready to drop symmetrically into the game's C and M matrices.
    """
    cm1 = leg1["cMarket"]
    cm2 = leg2["cMarket"]
    same_side = leg1["Bet"] == leg2["Bet"]
    distinct = not team_legs.same_subject(leg1, leg2)
    rho = 0
    boost = 1 if distinct else 0
    for x in cm1:
        for y in cm2:
            # Two players resolved to one position key (MLB's modal batting-slot
            # fallback before lineups post) would read as one player's own two
            # markets — a within-player correlation that says nothing about the pair.
            if distinct and x.split(".", 1)[0] == y.split(".", 1)[0]:
                increment = 0
            else:
                increment = c_map.get((x, y), c_map.get((y, x), 0))
            if not same_side:
                increment = -increment
            rho += increment

            mod_map = team_mod_map if ("_OPP_" in x) == ("_OPP_" in y) else opp_mod_map

            x_key = re.sub(r"[0-9]", "", x).replace("_OPP_", "")
            y_key = re.sub(r"[0-9]", "", y).replace("_OPP_", "")

            modifier = mod_map.get(frozenset([x_key, y_key]), [1, 1])
            boost *= modifier[0] if same_side else modifier[1]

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


def _build_correlation_matrices(
    game_df, game_dict, c_map, team_mod_map, opp_mod_map, platform, simulated, mix
):
    """Per-game leg×leg correlation (C) / boost (M) matrices and the pair-value grid.

    Returns a :class:`GameArrays` bundling the symmetric leg matrices ``C``/``M``,
    the pair grid ``EV`` beam search ranks leg sets by (the copula's chance both legs
    hit, scaled by the legs' boosts and ``M``), the ``lift`` the partner columns show
    (that chance over the legs' independent product), and the per-leg probability /
    boost vectors beam search consumes. ``EV`` and ``lift`` are built on each leg's
    lead chance: the fitted one, and the model's for a leg the fit did not price. A
    line's model chance is its fitted one: no model scores a line, so an entry holding
    one claims the model's chances on its player legs alone.
    """
    C = np.eye(len(game_dict))
    M = np.zeros([len(game_dict), len(game_dict)])
    p_fit = game_df["Fit Prob"].to_numpy()
    model = game_df["Win Prob"].to_numpy()
    p_model = np.where((game_df["Market Level"] != "player") & np.isnan(model), p_fit, model)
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

    if simulated is not None:
        C = with_simulation(C, game_df, simulated, mix)
    C = np.nan_to_num(C)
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
    """Label each leg with its slot: the position+rank that tells teammates apart.

    Non-MLB: drop combo (``A + B``) legs, rank players within (team, position) by
    the league's usage profile, and suffix the rank (``G1``/``G2``/...). MLB:
    re-resolve the batting order through ``stat_data`` and label the slot
    ``B1``..``B9``, or ``P`` for a pitcher or an unresolved hitter. A line takes
    its level's slot (``team_legs.SLOTS``) and follows the player legs. Returns the
    updated ``league_df`` (the non-MLB branch drops rows, so the caller must
    rebind).
    """
    is_line = league_df["Market Level"] != "player"
    lines = league_df[is_line]
    league_df = league_df[~is_line].copy()
    if league != "MLB":
        league_df["Player position"] = league_df["Player position"].apply(
            # A float code: a line record's NaN position turns the whole column float.
            lambda x: (
                stat_data.positions[int(x) - 1]
                if isinstance(x, int | float)
                else [stat_data.positions[i - 1] for i in x]
            )
        )
        combo_df = league_df.loc[league_df.Player.str.contains(" + ", regex=False)]
        league_df = league_df.loc[~league_df.index.isin(combo_df.index)].copy()
        player_df = league_df[["Player", "Team", "Player position"]].drop_duplicates()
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
            slots = [depth.get(p, 0) for p in player.split(" + ")]
            labels = [f"B{int(s)}" if 1 <= s <= _MLB_LINEUP_SLOTS else "P" for s in slots]
            slot_labels.append(labels[0] if len(labels) == 1 else labels)
        league_df["Player position"] = pd.Series(slot_labels, index=league_df.index, dtype=object)
    line_slots = lines["Market Level"].map(team_legs.SLOTS)
    return pd.concat([league_df, lines.assign(**{"Player position": line_slots})])


def _build_cmarket(league_df, league, platform):
    """Add ``cMarket``, each leg's key into the game's correlation map (:func:`_model_corr_map`).

    One ``position.market`` token per leg — a list, for multi-position combo
    legs — with the market under the league's own name, the one its pair table
    is keyed by.
    """
    stat_by_label = leg_market_map(league, platform)
    rows = league_df.to_dict("records")
    tokens = []
    canonical = []
    for row in rows:
        market = resolve_leg_stat(row["Market"], stat_by_label)
        pair_market = team_legs.pair_market(row) or market
        positions = row["Player position"]
        if isinstance(positions, str):
            positions = [positions]
        tokens.append([position + "." + pair_market for position in positions])
        canonical.append(market)
    return league_df.assign(cMarket=tokens, Stat=canonical)


def _assemble_game_frame(date_df, team):
    """Concatenate a team's legs with its opponent's and any split (combo) legs.

    ``date_df`` is one game date's legs. Opponent and split legs get their
    ``cMarket`` tokens ``_OPP_``-prefixed so the correlation lookup can tell the
    two sides of the matchup apart. Returns ``(game_df, opp)``.
    """
    team_df = date_df.loc[date_df["Team"] == team]
    opp = team_df.Opponent.mode().values[0]
    opp_df = date_df.loc[date_df["Team"] == opp].copy()
    if not opp_df.empty:
        opp_df["cMarket"] = opp_df.apply(lambda x: ["_OPP_" + c for c in x["cMarket"]], axis=1)
    split_df = date_df.loc[
        date_df["Team"].str.contains("/")
        & (date_df["Team"].str.contains(team) | date_df["Team"].str.contains(opp))
    ].copy()
    if not split_df.empty:
        split_df["cMarket"] = split_df.apply(
            lambda x: [
                ("_OPP_" + c) if (x["Team"].split("/")[d] == opp) else c
                for d, c in enumerate(x["cMarket"])
            ],
            axis=1,
        )
    game_df = pd.concat([team_df, opp_df, split_df])
    keys = ["Player", "Market", "Bet", "Line"]
    keys.extend(key for key in ("Game ID", "Game Option ID") if key in game_df.columns)
    game_df.drop_duplicates(subset=keys, inplace=True)
    return game_df, opp


def _game_frames(league_df):
    """Yield ``(game_df, team, opp, date)`` for each game of a league's slate.

    One frame per game date: a team with offers on two dates (an MLB series, an
    NBA back-to-back) plays two games, and their legs do not parlay together.
    """
    # groupby sorts its keys, and an ISO date string sorts by date.
    for date, date_df in league_df.groupby("Date"):
        yield from _date_game_frames(date_df, date)


def _date_game_frames(date_df, date):
    checked_teams = set()
    for team in date_df.Team.unique():
        if "/" in team or team in checked_teams:
            continue
        game_df, opp = _assemble_game_frame(date_df, team)
        checked_teams.update((team, opp))
        ids = game_df.get("Game ID", pd.Series(dtype=str)).dropna()
        known = ids[ids.ne("")]
        if known.nunique() > 1:
            for _, match in game_df.loc[known.index].groupby("Game ID"):
                yield match, team, opp, date
        else:
            yield game_df, team, opp, date


def select_bet_offers(game_df):
    """The game's pool, the legs its entries and stories are built from.

    The legs that may play (``live_fit.playable``), highest ``EV`` first: one side of a line,
    then as many player legs as the per-player, per-team and per-game caps allow, and beside
    them the game's best ``team_legs.MAX_GAME_LINES`` team, matchup and game legs. Only main rungs enter (no
    entry suggests an alternate line). No floor applies, so a game whose every leg sits under
    break-even still fills its pool.
    """
    keys = ["Player", "Team", "Market", "Line"]
    if "Game Option ID" in game_df.columns:
        keys.append("Game Option ID")
    ranked = (
        game_df.loc[game_df["Main Line"] & live_fit.playable(game_df)]
        .sort_values("EV", ascending=False, kind="stable")
        .drop_duplicates(subset=keys)
    )
    is_line = ranked["Market Level"] != "player"
    pool = ranked[~is_line].groupby("Player").head(_MAX_OFFERS_PER_PLAYER)
    pool = pool.groupby("Team").head(_MAX_OFFERS_PER_TEAM).head(_MAX_OFFERS_PER_GAME)
    return pd.concat([pool, ranked[is_line].head(team_legs.MAX_GAME_LINES)])


def corr_partners(legs: pd.DataFrame, market_map: dict[str, str]) -> list[dict]:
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
            **{
                field: str(r[column])
                for field, column in GAME_FIELDS.items()
                if pd.notna(r.get("Game Market")) and pd.notna(r.get(column))
            },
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
    # A (Player, Market) pair can span more than one row (Sleeper alt lines), and
    # the same pair plays again on a series' next date, which is another game.
    # Grouped once a game, not masked once a leg: the board holds thousands of rows.
    board_rows = df.groupby(["Player", "Market", "Date"], sort=False).indices
    no_rows = np.array([], dtype=np.intp)
    partners: dict[int, tuple[list[dict], list[dict]]] = {}
    for i, offer in game_df.iterrows():
        # M is 0 on the leg itself, on its player's other legs and on a banned pair.
        indices = in_pool & (C[:, i] > _DISPLAY_CORR_FLOOR) & (M[:, i] > 0)
        corr = game_df.loc[indices].copy()
        corr["Corr Mult"] = lift[indices, i]
        corr = corr.sort_values("Corr Mult", ascending=False).groupby("Player").head(1)
        same = corr.loc[corr["Team"] == offer["Team"]]
        other = corr.loc[corr["Team"] != offer["Team"]]
        rows = board_rows.get((offer["Player"], offer["Market"], offer["Date"]), no_rows)
        for key in ("Game ID", "Game Option ID"):
            if pd.notna(offer.get(key)) and offer[key]:
                rows = rows[df[key].iloc[rows].eq(offer[key]).to_numpy()]
        # A later leg of the same rows has the last word.
        pair = corr_partners(same, market_map), corr_partners(other, market_map)
        partners.update(dict.fromkeys(rows.tolist(), pair))
    # Rows were found by position and are written by position, a cell at a time: a label
    # can repeat on a frame stacked from two platforms, and a list assigned to several cells
    # at once is cast to a 2D array, which mis-shapes on an empty partner list.
    for column, side in (("Corr Same", 0), ("Corr Opp", 1)):
        cells = df[column].to_numpy(dtype=object, copy=True)
        for row, pair in partners.items():
            cells[row] = pair[side]
        df[column] = cells


def _collect_game_corr(game_df, C, M, platform, league, date, game_label, market_map):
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
    offers = game_df.to_dict("records")
    keys = [team_legs.corr_key(leg, market_map.get(leg["Market"], leg["Market"])) for leg in offers]
    mixed_keys = [
        team_legs.corr_key(leg, market_map.get(leg["Market"], leg["Market"]), explicit_line=True)
        for leg in offers
    ]
    lines = [bool(team_legs.pair_market(leg)) for leg in offers]
    rows = []
    for i, j in combinations(range(len(game_df)), 2):
        pair_keys = mixed_keys if lines[i] != lines[j] else keys
        leg_i, leg_j = pair_keys[i], pair_keys[j]
        if leg_i == leg_j:
            continue
        leg_a, leg_b = sorted((leg_i, leg_j))
        rows.append(
            {
                "Platform": platform,
                "League": league,
                "Date": str(date)[:10],
                "Game": game_label,
                "leg_a": leg_a,
                "leg_b": leg_b,
                "rho": float(C[i, j]),
                "modifier": float(M[i, j]),
            }
        )
    return rows


def _append_story_context(
    story_sink, platform, league, game, date, g, pool, search_payouts, full_payouts
):
    """Capture one game's scoring bundle for the story-menu generator.

    No-op unless ``story_sink`` is provided (the pickem variant-sweep caller and
    beam-search-only runs leave it None) and the game's pool holds a player leg. The
    bundle lets the generator price story subsets beam search never enumerates.
    """
    if story_sink is None or not pool["Market Level"].eq("player").any():
        return
    story_sink.append(
        GameScoringContext(
            platform=platform,
            league=league,
            game=game,
            date=str(date),
            g=g,
            bet_df=pool.to_dict("index"),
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


def _game_simulation(game_df, league, date, game, scored_at):
    """The game's simulated games: by its ID where a game line carries one, else its matchup."""
    if scored_at is None:
        return None
    if "Game Market" in game_df:
        ids = game_df.loc[game_df["Game Market"].notna(), "Game ID"].dropna().unique()
        if len(ids) == 1:
            return simulation.game_draws(scored_at, league, ids[0])
    return simulation.board_draws(scored_at).get((league, str(date), game))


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
    scored_at,
):
    """Annotate correlations and beam-search parlays for every game in a league.

    For each game frame (:func:`_game_frames`): build the correlation / boost
    matrices, annotate ``df``'s display columns, collect the per-game correlation
    slice into ``corr_sink`` (when not None), capture the game's scoring bundle into
    ``story_sink`` (when not None) and beam-search parlays onto ``parlay_df``
    (returned). A game's correlations come from the league's pair table
    (:func:`_model_corr_map`) and its simulated games (:func:`with_simulation`).
    """
    table = pair_correlation.tables()[league]
    mix = pair_correlation.mixes().get(league, {})
    role_shares = _role_shares(league, stat_data)
    links = _links(league, stat_data)
    # Listed up front so the bar has a total.
    for game_df, team, opp, date in tqdm(
        list(_game_frames(league_df)), desc=f"Checking {league} games", unit="game"
    ):
        c_map = _model_corr_map(game_df, date, league, table, role_shares, links)
        game_df.reset_index(drop=True, inplace=True)
        game_dict = game_df.to_dict("index")
        pool = select_bet_offers(game_df)
        bet_df = pool.to_dict("index")

        game = "/".join(sorted([team, opp]))
        simulated = _game_simulation(game_df, league, date, game, scored_at)
        g = _build_correlation_matrices(
            game_df,
            game_dict,
            c_map,
            team_mod_map,
            opp_mod_map,
            platform,
            simulated,
            mix,
        )
        _annotate_correlation_columns(df, game_df, pool, g, market_map)

        if corr_sink is not None:
            corr_sink.extend(
                _collect_game_corr(game_df, g.C, g.M, platform, league, date, game, market_map)
            )

        info = {"Game": game, "Date": date, "League": league, "Platform": platform}
        max_boost = MAX_PRODUCT_BOOST[platform]
        _append_story_context(
            story_sink, platform, league, game, date, g, pool, search_payouts, full_payouts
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
        )
        if corr_sink is not None:
            best_bets += mixed_entry_candidates(g, bet_df, info, len(search_payouts) + 1)
        if best_bets:
            parlay_df = pd.concat(
                [parlay_df, pd.DataFrame(best_bets).drop(columns="Bet ID", errors="ignore")],
                ignore_index=True,
            )
    return parlay_df


def find_correlation(
    offers,
    stats,
    platform,
    *,
    contest_variant: Literal["pooled", "power", "flex"] = "pooled",
    corr_sink: list | None = None,
    story_sink: list | None = None,
    scored_at: pd.Timestamp | None = None,
):
    """Annotate offers with correlation info and build parlay candidates.

    Groups scored offers by game, reads each game's leg-pair correlations from the
    league's pair table, computes pairwise boost modifiers, fills ``Corr Same`` /
    ``Corr Opp`` columns, and calls :func:`beam_search_parlays` for each game.

    Args:
        offers: List of scored offer dicts from :func:`process_offers`.
        stats: ``{league: Stats}`` dict for active leagues.
        platform: DFS platform name (e.g. ``"Underdog"``).
        contest_variant: Underdog or Sleeper payout pool. Default ``"pooled"``
            combines ``power`` (sizes 2-4) and ``flex`` (sizes 5-6) into one
            pool; the single-variant names are accepted for the
            ``bet pickem`` path.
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
            ``offer_df`` is the scored slate (the legs a model scored and the lines
            the fit priced), the legs the fit priced first by ``EV`` and the rest
            after them by ``Model EV``, and ``parlay_df`` has each game's kept
            entries. An empty ``offers`` list returns empty frames carrying the same
            offer columns.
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

    df = pd.DataFrame(offers)
    combo_mask = df["Team"].apply(lambda x: len(set(x.split("/"))) == 1)
    df.loc[combo_mask, "Team"] = df.loc[combo_mask, "Team"].apply(lambda x: x.split("/")[0])
    df.loc[combo_mask, "Opponent"] = df.loc[combo_mask, "Opponent"].apply(lambda x: x.split("/")[0])

    df["Opp Boost"] = _leg_opp_boost(df, platform)
    df["Corr Same"] = None
    df["Corr Opp"] = None
    # Depth-chart labels resolved per league below; combo legs keep "".
    df["Position"] = ""
    # Canonical matchup key shared by offers, parlays, and the corr slice so the
    # dashboard joins them. Distinct from the "Team vs Opp · Date" display label.
    df["Game"] = [
        "/".join(sorted([t, o])) for t, o in zip(df["Team"], df["Opponent"], strict=False)
    ]
    # The board shows a ladder's main rung only; its alternates are still scored and kept.
    df["Main Line"] = team_legs.main_line(df, EVEN_PICK_PAYOUT[platform])
    parlay_df = pd.DataFrame(columns=list(_ENTRY_DTYPES)).astype(_ENTRY_DTYPES)
    # ``search_payouts`` is the single-multiplier-per-size list the beam search prices each
    # size at (0.0 where the variant offers none); ``full_payouts`` is the per-(size,
    # miss-count) lookup driving push-aware EV and the display Boost column.
    search_payouts, full_payouts = payout_curve_for(platform, contest_variant)

    for league in ["NFL", "NBA", "WNBA", "MLB", "NHL"]:
        league_df = df.loc[df["League"] == league].copy()
        if league_df.empty:
            continue
        stat_data = stats.get(league)
        team_mod_map = banned[platform][league]["team"]
        opp_mod_map = banned[platform][league]["opponent"]
        if platform == "Underdog":
            player = (
                league_df["Market Level"].eq("player")
                | ~league_df.get(
                    "Game Market", pd.Series(index=league_df.index, dtype=object)
                ).notna()
            )
            league_df.loc[player, "Boost"] = (
                league_df.loc[player, "Boost"] / UNDERDOG_BOOST_BASELINE
            )

        league_df = _resolve_player_positions(league_df, league, stat_data)
        # _resolve_player_positions returns a slice the function otherwise drops;
        # persist the depth-chart labels onto the returned frame so the story
        # lead and lineup clauses can read Position. Combo legs keep "" — outside MLB
        # they are absent from the slice, and inside it they carry one label per
        # component, which pyarrow refuses to mix with the plain strings when
        # persist writes the offers parquet. A line keeps "" too: its slot is no
        # depth chart's.
        df.loc[league_df.index, "Position"] = (
            league_df["Player position"]
            .map(lambda p: p if isinstance(p, str) else "")
            .where(league_df["Market Level"] == "player", "")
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
            scored_at,
        )

    # No model scores a line, so the board lists one the fit priced.
    scored = df[df["Model EV"].notna() | ((df["Market Level"] != "player") & df["EV"].notna())]
    return scored.sort_values(["EV", "Model EV"], ascending=False), parlay_df
