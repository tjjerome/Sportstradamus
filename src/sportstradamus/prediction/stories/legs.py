"""Parlay-leg parsing, stat-category vocabulary, and offer enrichment.

``enrich_legs`` joins canonical lowercase-keyed legs (from ``lower_leg`` here
or ``sportstradamus.leg_schema.build_leg``) back to the scored offers, through
their ``offer_index``, to attach each leg's canonical market, game, team, and
depth-chart position — the fields the archetype engine routes on.
``_stat_category`` maps a market to the coarse category the phrase bank is
keyed by, and ``narrative_side`` reads the market valence the same table sets:
both live here because the negative-market list is the one place that knowledge
is written down.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

import pandas as pd

from sportstradamus.prediction import team_legs
from sportstradamus.prediction.parlay import resolve_leg_stat
from sportstradamus.prediction.stories.context import Leg

# Bet-Under is the thriving side for these markets (mistake / damage-allowed
# counts), so narrative valence flips relative to the bet direction. Exact
# lowercase internal slugs; batter "walks" and "pitcher strikeouts" stay positive.
_NEGATIVE_MARKETS: frozenset[str] = frozenset(
    {
        "tov",
        "interceptions",
        "sacks taken",
        "fumbles lost",
        "goalsagainst",
        "walks allowed",
        "runs allowed",
        "hits allowed",
        "1st inning hits allowed",
        "batter strikeouts",
    }
)

# Map a leg market to a coarse stat category so the bank can pick imagery that
# fits the stat. Needles cover every leg vocabulary in play: canonical codes
# ("PRA", "FG3M"), Underdog display names ("Pts + Rebs + Asts"), and Sleeper
# snake keys ("pts_reb_ast"), across NBA/WNBA/NFL/NHL/MLB.
_STAT_CATEGORY = {
    "scoring": (
        "point",
        "pts",
        "pra",
        "pr",
        "pa",
        "p+",
        "3-p",
        "3pt",
        "three",
        "threes",
        "fg3",
        "fgm",
        "fga",
        "fg_",
        "ftm",
        "free throw",
        "pass yd",
        "passing yards",
        "pass_yds",
        "pass td",
        "passing td",
        "rush yd",
        "rushing yards",
        "rush_yds",
        "rec yd",
        "receiving yards",
        "rec_yds",
        "kicking points",
        "goal",
        "shots on goal",
        "sog",
        "total bases",
        "hits",
        "rbi",
        "runs",
    ),
    "boards": ("rebound", "reb", "board", "ra", "pr"),
    "playmaking": (
        "assist",
        "ast",
        "pa",
        "playmak",
        "dish",
        "completions",
        "pass att",
        "receptions",
        "targets",
    ),
    "stops": (
        "steal",
        "stl",
        "block",
        "blk",
        "blst",
        "stocks",
        "tackle",
        "sack",
        "interception",
        "blocked",
    ),
    "k's": (
        "strikeout",
        "pitcher strikeouts",
        "pitcher_strikeouts",
        "ks",
        "_k",
        "strikeouts",
        "saves",
        "outs",
    ),
}

# Offer columns kept per offer_index record, beyond its match key — read by
# enrich_legs, the story dek's anchor clauses ("Avg 5", "DVPOA", "Opp Hand", and
# "Lineup" exist only for the latter; the dek says which batting slot and against
# which hand, never the hitter's side), and the menu's lead seeding ("Star").
_OFFER_ENRICH_COLS = (
    "Date",
    "Game",
    "Team",
    "Position",
    "Fit Prob",
    "Avg 5",
    "DVPOA",
    "Opp Hand",
    "Lineup",
    "Star",
)

# What names one offer. The market is part of it: a player posts two markets at one line
# (goals and assists at 0.5), and a name repeats across leagues. ``Stat`` is the league's
# own key for the market, the one a leg's ``stat`` carries; ``Market`` is the board's name.
_OFFER_KEY = ("League", "Player", "Stat", "Bet", "Line")


def _stat_category(market: str) -> str:
    m = (market or "").lower()
    # Negative markets resolve first: their substrings ("goal", "runs", "hits",
    # "interception", ...) would otherwise collide with thriving-stat needles.
    if m in _NEGATIVE_MARKETS:
        return "mistakes"
    for cat, needles in _STAT_CATEGORY.items():
        if any(n in m for n in needles):
            return cat
    return "production"


def narrative_side(leg: Leg) -> str:
    """The leg's thriving direction: its bet, flipped on a negative market."""
    if not leg.negative:
        return leg.bet
    return "Under" if leg.bet == "Over" else "Over"


def lower_leg(row: Mapping, stat_by_label: dict, league: str = "") -> dict:
    """Map a canonical uppercase-keyed leg row to the lowercase keys ``enrich_legs`` wants.

    ``stat_by_label`` is the platform's display-name → slug map (``parlay.leg_market_map``);
    ``stat`` is the slug behind the display ``Market``, the offers frame's ``Stat``, so
    with ``league`` it finds the leg's offer. Pass ``{}`` and no league where only the
    display fields are read.
    """
    return {
        "league": league,
        "player": row["Player"],
        "bet": row["Bet"],
        "line": row["Line"],
        "market": row["Market"],
        "stat": resolve_leg_stat(row["Market"], stat_by_label),
    }


def offer_key(leg: Mapping) -> tuple:
    """A lowercase-keyed leg's key into :func:`offer_index`."""
    return (leg["league"], leg["player"], leg["stat"], leg["bet"], leg["line"])


def enrich_legs(parsed: list[dict], index: Mapping[tuple, Mapping]) -> list[Leg]:
    """Attach each leg's offer context (date, game, team, position).

    Joins through ``index``, the board's :func:`offer_index`, which the caller builds
    once; ``parsed`` legs carry the canonical lowercase schema keys
    (``league``/``player``/``bet``/``line``, plus the ``stat`` slug both ``lower_leg``
    and ``leg_schema.build_leg`` resolve). The leg's market is that slug, never its
    platform display name, because both tables above key on the slug: "INTs Thrown"
    would categorize as ``production`` and lose the valence flip ``narrative_side``
    reads off it. A leg with no matching offer carries no date/game/team/position (it
    simply can't anchor a unit/stack). A team, matchup or game leg tells no story and
    is left out.
    """
    out: list[Leg] = []
    for leg in parsed:
        if team_legs.is_line(leg):
            continue
        match = index.get(offer_key(leg), {})
        market = leg["stat"]
        fit_prob = match.get("Fit Prob")
        out.append(
            Leg(
                player=leg["player"],
                bet=leg["bet"],
                line=leg["line"],
                market=market,
                league=leg["league"],
                date=str(match.get("Date", "")),
                game=match.get("Game"),
                team=match.get("Team"),
                position=match.get("Position"),
                category=_stat_category(market),
                negative=market.lower() in _NEGATIVE_MARKETS,
                fit_prob=None if fit_prob is None or pd.isna(fit_prob) else float(fit_prob),
            )
        )
    return out


def offer_index(offers: pd.DataFrame) -> dict[tuple, dict]:
    """Map ``(League, Player, Stat, Bet, Line)`` to its first matching offer record.

    Both :func:`enrich_legs` and the story dek's anchor lookup in ``why.py`` read
    it through :func:`offer_key`, so a caller builds it once a board. ``setdefault``
    keeps the first offer where two platforms post one line.
    """
    if offers is None or offers.empty:
        return {}
    keep = [*_OFFER_KEY, *(c for c in _OFFER_ENRICH_COLS if c in offers.columns)]
    idx: dict[tuple, dict] = {}
    for rec in offers[keep].to_dict("records"):
        idx.setdefault(tuple(rec[col] for col in _OFFER_KEY), rec)
    return idx


def validate_parlay_legs(
    legs: Sequence[Mapping], *, require_both_teams: bool = True, platform: str = "Underdog"
) -> tuple[bool, str]:
    """Whether a same-game leg-set is a valid DFS entry; ``(ok, reason_if_not)``.

    Underdog/Sleeper reject a same-game parlay that repeats a player (two markets on
    one name, or a combo beside its player) or sits entirely on one team, and Underdog
    refuses a line unless a player of each of its teams sits beside it. Two lines keyed
    on one team never share an entry either (``team_legs.same_subject``), and only
    player legs count toward the sides. Shared by the dashboard slip editor's lock-in
    gate and the story-menu preset generator, so a seeded preset is valid by
    construction. A leg is either a canonical lowercase leg or a raw uppercase
    ``current_offers`` row (``leg_field``); a leg without a team can't satisfy the
    both-sides rule on its own.

    ``require_both_teams=False`` relaxes only the both-sides rule (never the
    distinct-subject or line rules): the menu sets it for a game whose story legs all
    sit on one team, so it can still offer that team's preset — the user adds the
    second team from another game (a satellite leg) in the editor.
    """
    for one, other in combinations(legs, 2):
        if team_legs.same_subject(one, other):
            if team_legs.is_line(one):
                return False, "Two legs are lines of one team or game — keep one."
            return False, "Two legs share a player — each leg needs a distinct player."
    has_line = any(map(team_legs.is_line, legs))
    if require_both_teams and not has_line and len(team_legs.player_teams(legs)) < 2:
        return False, "Add a leg from the other team — a parlay needs both sides."
    if not team_legs.lines_allowed(legs, platform):
        if platform == "Sleeper":
            return False, "A Sleeper Combo needs one Team Pick and at least two Player Picks."
        return False, "A game line needs a player of each of its teams beside it."
    return True, ""
