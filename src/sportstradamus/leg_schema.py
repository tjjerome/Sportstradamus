"""Canonical structured-leg schema shared by prediction, grading, and dashboard.

One leg = one dict with LEG_FIELDS keys; stored in parquet as list<struct>
columns (pandas cells of list[dict]). Replaces the retired Desc string
round-trip — display strings are rendered on demand via leg_label, never stored.
"""

from collections.abc import Mapping

import pandas as pd

from sportstradamus.game_lines import GAME_FIELDS, WINDOW_LABELS
from sportstradamus.helpers import market_display_name

LEG_FIELDS = (
    "player",
    "team",
    "market",
    "stat",
    "bet",
    "line",
    "league",
    "game",
    "date",
    "platform",
    "win_prob",
    "boost",
    "opp_boost",
    "push_prob",
    "kelly",
    # The EV stamp's read of the leg (blend/ev_stamp.py): the fitted win chance and
    # its EV, None on a leg the fit did not price, and whether the board called it a pick.
    # Nothing reads a leg's `pick` back; it stays so the stored list<struct> keeps one shape.
    "fit_prob",
    "ev",
    "pick",
    # The record's Market Level: player, team, matchup or game (``leg_level``).
    "level",
    *GAME_FIELDS,
    "game_combinable",
)

# Only the fields the dual-shape helpers below actually read off a raw offer
# row — league among them, because the constellation resolves a board's display
# name for its labels, hovers and cards off raw candidate rows as readily as off
# slip legs; the platform, fit_prob and ev too, because a star's size and card
# read them off either shape; level and game because the engine's identity and
# line rules (prediction.team_legs) run on either. The rest of LEG_FIELDS
# (stat/date/push_prob/kelly/pick) is canonical-only: every call site that
# needs one of those only ever holds a canonical leg, never a raw offer row, so it
# indexes directly (leg["date"]) instead of going through leg_field.
_FIELD_TO_OFFER_COL = {
    "player": "Player",
    "team": "Team",
    "market": "Market",
    "bet": "Bet",
    "line": "Line",
    "league": "League",
    "game": "Game",
    "platform": "Platform",
    "win_prob": "Win Prob",
    "boost": "Boost",
    "fit_prob": "Fit Prob",
    "ev": "EV",
    "level": "Market Level",
    **GAME_FIELDS,
    "game_combinable": "Game Combinable",
}

# The fields ``build_leg`` snapshots as text.
_OFFER_KEYS = {
    field: _FIELD_TO_OFFER_COL[field]
    for field in ("player", "team", "market", "bet", "league", "game", "platform")
}


def leg_field(leg: Mapping, field: str, default=None):
    """Read one leg field off either a canonical leg (lowercase) or a raw
    current_offers row (Title-Case) — the shared identity/display helpers
    (corr_key, find_offer_idx, validate_parlay_legs, the constellation's node
    fields) run on both a slip's own legs and not-yet-added offer-row
    candidates from the same pool.
    """
    if field in leg:
        return leg[field]
    return leg.get(_FIELD_TO_OFFER_COL[field], default)


def leg_field_float(leg: Mapping, field: str, default: float = 0.0) -> float:
    """``leg_field`` as a float, coalescing a missing/``None``/falsy read to ``default``.

    A leg present in the mapping with an explicit ``None`` bypasses
    ``leg_field``'s own default (it only applies when the key is absent), so
    the ``or default`` here is load-bearing, not decorative.
    """
    return float(leg_field(leg, field, default) or default)


# What names one game: its league, date and ``Game`` label. The label alone names none:
# team codes repeat across leagues (an NBA and an NHL ``TOR/WAS`` share a slate) and a
# matchup repeats across dates.
GameKey = tuple[str, str, str]


def game_key(leg: Mapping) -> GameKey:
    """A canonical leg's game, the key of the pair tables."""
    return leg["league"], leg["date"], leg["game"]


def leg_level(leg: Mapping) -> str:
    """A leg's Market Level off either shape: player, team, matchup or game.

    A leg or row stored before legs carried one reads blank, and is a player's.
    """
    level = leg_field(leg, "level")
    return level if isinstance(level, str) else "player"


def line_teams(leg: Mapping) -> tuple[str, str, str | None]:
    """A line's own team, its game's other team and the team its bet backs, off either shape.

    A team line is keyed on its own team, which it backs; a matchup or a game line on the home
    team, so the other is the away team. A matchup's Over backs the home team, whose handicap
    the line is, and its Under the away team. A game line backs neither, so its third is
    ``None``.
    """
    team = str(leg_field(leg, "team"))
    other = next(code for code in str(leg_field(leg, "game")).split("/") if code != team)
    level = leg_level(leg)
    side = leg_field(leg, "game_outcome")
    if level == "game" or side in {"draw", "not_draw"}:
        backed = None
    elif side in {"home", "not_away"}:
        backed = team
    elif side in {"away", "not_home"}:
        backed = other
    elif level == "matchup":
        backed = team if leg_field(leg, "bet") == "Over" else other
    else:
        backed = team
    return team, other, backed


def is_priced(leg: Mapping) -> bool:
    """Whether the EV fit priced the leg — the star-vs-the-rest split the constellation
    draws on. Runs on either a canonical leg or a raw current_offers row via leg_field;
    a leg stored before the fit priced it reads as not priced.
    """
    return bool(pd.notna(leg_field(leg, "ev")))


def _numeric_or_default(row: Mapping, col: str, default: float | None) -> float | None:
    """Read a numeric offer column, treating a missing key or NaN as default."""
    value = row.get(col, default)
    return default if pd.isna(value) else float(value)


def build_leg(row: Mapping) -> dict:
    """Snapshot an offer row (dict or Series) into one canonical leg record.

    A blank text field reads ``""``, and a line's blank model chance ``None``.
    """
    leg = {field: "" if pd.isna(row[col]) else str(row[col]) for field, col in _OFFER_KEYS.items()}
    stat = row.get("Stat")
    leg["stat"] = str(stat) if pd.notna(stat) and stat else str(row["Market"])
    leg["date"] = str(row["Date"])[:10]
    leg["line"] = float(row["Line"])
    leg["win_prob"] = _numeric_or_default(row, "Win Prob", None)
    leg["boost"] = _numeric_or_default(row, "Boost", 1.0)
    leg["opp_boost"] = _numeric_or_default(row, "Opp Boost", None)
    leg["push_prob"] = _numeric_or_default(row, "Push Prob", 0.0)
    leg["kelly"] = _numeric_or_default(row, "Kelly", 0.0)
    leg["fit_prob"] = _numeric_or_default(row, "Fit Prob", None)
    leg["ev"] = _numeric_or_default(row, "EV", None)
    pick = row.get("Pick")
    leg["pick"] = bool(pd.notna(pick) and pick)
    leg["level"] = leg_level(row)
    for field, column in GAME_FIELDS.items():
        value = row.get(column)
        leg[field] = str(value) if pd.notna(value) else ""
    allowed = row.get("Game Combinable")
    leg["game_combinable"] = bool(allowed) if pd.notna(allowed) else None
    return leg


def leg_label(leg: Mapping) -> str:
    """Human display string for a leg. Render-only — never parsed back.

    A matchup names the side it backs (``line_teams``) at that side's own line: the stored
    line is the home team's, so the away team's is its negation. A game names both teams,
    away first.
    """
    market = market_display_name(leg.get("league", ""), leg["market"])
    level = leg_level(leg)
    if leg.get("game_market"):
        return _game_leg_label(leg)
    if level in ("player", "team"):
        return f"{leg['player']} {leg['bet']} {leg['line']:.10g} {market}"
    home, away, backed = line_teams(leg)
    if level == "game":
        return f"{away} @ {home} {leg['bet']} {leg['line']:.10g} {market}"
    line = leg["line"] if backed == home else -leg["line"]
    # A moneyline's line is the scraper's placeholder; Underdog names MLB's inning-range
    # moneylines "_ml".
    if "moneyline" in leg["market"] or leg["market"].endswith("_ml"):
        return f"{backed} {market}"
    return f"{backed} {line:+.10g} {market}"


def _game_leg_label(leg: Mapping) -> str:
    home, away, _ = line_teams(leg)
    kind, side = leg["game_market"], leg["game_outcome"]
    window = WINDOW_LABELS[leg["game_window"]]
    matchup = f"{away} @ {home}"
    if kind == "total":
        label = f"{matchup} {side.title()} {leg['line']:.10g} total"
    elif kind == "spread":
        team, line = (home, leg["line"]) if side == "home" else (away, -leg["line"])
        label = f"{team} {line:+.10g} spread"
    else:
        label = {
            "home": f"{home} to win",
            "away": f"{away} to win",
            "draw": f"{matchup} draw",
            "not_home": f"{home} not to win",
            "not_away": f"{away} not to win",
            "not_draw": f"{matchup} no draw",
        }[side]
    return f"{label} · {window}"
