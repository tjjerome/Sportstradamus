"""Leg helpers every surface shares.

The offer row, the subject an offer reads under, the correlation key, the model cell and the
picks' record line.
"""

from collections.abc import Mapping

import pandas as pd

from sportstradamus.helpers import archive_market
from sportstradamus.leg_schema import build_leg, leg_field, leg_label
from sportstradamus.prediction.team_legs import corr_key, is_line

__all__ = ["find_offer_idx", "leg_cell_market", "offer_subject", "record_line"]

# How the record line names each kind of the play record (``helpers.leg_kind``) to a bettor.
_KIND_WORDS = {
    "sleeper": "Sleeper",
    "underdog_even": "even",
    "underdog_raised": "raised-payout",
    "underdog_cut": "reduced-payout",
}


def record_line(record: pd.DataFrame, league: str, kind: str) -> tuple[str, str | None]:
    """The board's picks' record in ``league`` and ``kind`` as one line, and its hover text.

    ``record`` is ``play_record.parquet``; only its ``ev_pick`` row counts, so a league and
    kind with no pick settled yet reads "0 legs yet" with no hover, never another play's
    record.
    """
    title = f"{league} {_KIND_WORDS[kind]} picks"
    picks = record[
        record["play"].eq("ev_pick") & record["league"].eq(league) & record["kind"].eq(kind)
    ]
    if picks.empty:
        return f"{title}: 0 legs yet", None
    row = picks.iloc[0]
    hover = (
        f"Settled {row['first_date']} to {row['last_date']}: won {row['hit_rate']:.1%} against "
        f"the {row['breakeven_rate']:.1%} their payouts needed. Return per $1 on each leg "
        f"{row['roi']:+.1%}, 95% range {row['roi_lo']:+.1%} to {row['roi_hi']:+.1%}."
    )
    plural = "s" if row["n"] != 1 else ""
    return f"{title}: {row['n']:,} leg{plural}, {row['roi']:+.1%}", hover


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
