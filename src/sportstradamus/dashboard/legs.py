"""Leg helpers every surface shares.

The offer row, the subject an offer reads under, the correlation key and the model cell.
"""

from collections.abc import Mapping

import pandas as pd

from sportstradamus.dashboard.narrative import game_date_mask
from sportstradamus.helpers import archive_market, market_display_name
from sportstradamus.leg_schema import build_leg, leg_field, leg_label
from sportstradamus.prediction.team_legs import corr_key, is_line

__all__ = [
    "bet_word",
    "find_offer_idx",
    "fixture_offers",
    "last_name",
    "leg_cell_market",
    "market_name",
    "offer_subject",
]

_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def last_name(player: str) -> str:
    parts = player.split()
    while len(parts) > 1 and parts[-1].rstrip(".").lower() in _NAME_SUFFIXES:
        parts.pop()
    return parts[-1] if parts else player


def bet_word(bet) -> str:
    return "Over" if str(bet).lower().startswith("o") else "Under"


def market_name(leg: Mapping) -> str:
    """The Board's name for this leg's market, resolved per leg.

    The *wider* lens can put two leagues' games on one map, and the same slug
    reads differently in each.
    """
    return market_display_name(
        str(leg_field(leg, "league", "") or ""), str(leg_field(leg, "market"))
    )


def offer_subject(row: Mapping) -> str:
    """The name an offer row reads under: its player, or a line's whole label.

    A line's ``Player`` is a team code (the home team's on a matchup or game line), which
    names neither a game total nor the side a matchup backs, so it reads its ``leg_label``.
    """
    return leg_label(build_leg(row)) if is_line(row) else row["Player"]


def display_correlations(
    stars: Mapping[str, Mapping], rho: Mapping[frozenset[str], float]
) -> dict[frozenset[str], float]:
    """Project rung-specific mixed correlations onto the actual rungs drawn in the map."""
    line_keys = {corr_key(leg, explicit_line=True): key for key, leg in stars.items()}
    return dict(rho) | {
        frozenset(line_keys[k] for k in pair): value
        for pair, value in rho.items()
        if pair <= line_keys.keys()
    }


def leg_cell_market(leg: Mapping) -> str:
    """The league's own name for a canonical leg's market: the name its model cell goes by.

    ``market`` is the name the platform or the board gives the leg (NHL ``AST``), so the
    cell is read off ``stat``. That holds the league's key (``assists``), or the board's
    name on a leg saved while the board's ``Stat`` copied its ``Market``; folding through
    :func:`~sportstradamus.helpers.archive_market` brings either to the league's key.
    ``market`` stands in for a leg with no ``stat``.
    """
    return archive_market(leg["league"], leg.get("stat") or leg["market"])


def fixture_offers(leg: Mapping, offers: pd.DataFrame) -> pd.DataFrame:
    """Keep a stored selection tied to its game across app and board refreshes."""
    return offers[
        offers.League.eq(leg["league"]) & game_date_mask(offers, leg["game"], leg["date"])
    ]


def find_offer_idx(leg: Mapping, offers: pd.DataFrame, platform: str | None = None) -> int | None:
    """Find the offers-frame index for a leg, or ``None`` if it moved.

    ``leg`` is a canonical lowercase leg (already carrying the canonical
    market code, via ``build_leg``) or a raw uppercase ``current_offers`` row;
    ``leg_field`` reads player/bet/market/line off either shape. ``platform``
    is the parlay's book; it pins the match to that book — the same (player,
    market, line) trades on both Underdog and Sleeper with different payout
    multipliers, so a platform-blind match would snapshot the wrong book's
    ``Boost`` and misprice the slip.
    """
    if not leg or offers.empty:
        return None
    mask = (
        (offers["Player"] == leg_field(leg, "player"))
        & (offers["Bet"] == leg_field(leg, "bet"))
        & (offers["Market"] == leg_field(leg, "market"))
        & (pd.to_numeric(offers["Line"], errors="coerce") == leg_field(leg, "line"))
    )
    id_filters = [
        (column, leg_field(leg, field))
        for field, column in (("game_id", "Game ID"), ("game_option_id", "Game Option ID"))
        if column in offers.columns
    ]
    for column, value in id_filters:
        if isinstance(value, str) and value:
            mask &= offers[column].eq(value)
    if platform is not None:
        mask &= offers["Platform"] == platform
    matches = offers.index[mask]
    return int(matches[0]) if len(matches) else None
