"""Board views use the chosen entry's payout and preserve each offer's fitted probability."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from sportstradamus.helpers import archive_market, platform_payout
from sportstradamus.leg_schema import leg_level
from sportstradamus.prediction.entry_pricing import contextual_ev

# "Sharp edges": about the fit's top leg in fifteen...
_SHARP_EV = 0.923
# ...that the book's own price also puts near the top.
_SHARP_MARKET_EV = 0.95
# "Consensus" and "Contrarian" read further down the fit's ranking, about its top leg in nine:
# just over 0.915, what an even Underdog pick returns at the app's own fair price.
_RANKED_EV = 0.916
_EV_BREAK_EVEN = 1.0
# "Contrarian": the book's own return sits under this, well below the fit's floor.
_CONTRARIAN_MARKET_EV = 0.88
# "Longshots": the side pays at least double.
_LONGSHOT_PAYOUT = 2.0
# Sides that pay double rank lower on EV as a group, so their floor sits lower.
_LONGSHOT_EV = 0.86


def price_board(offers: pd.DataFrame, size: int) -> pd.DataFrame:
    """Price player legs in a common contest context. Game contracts keep their own quotes."""
    board = offers.copy()
    player = board["Market Level"].eq("player")
    rows = board.loc[player]
    for target, source in (
        ("EV", "Fit Prob"),
        ("Model EV", "Win Prob"),
        ("Market EV", "Book Prob"),
    ):
        # Older boards lack a sportsbook quote at this line. Never imply consensus from the app.
        board.loc[player, target] = (
            contextual_ev(rows, size, source) if source in rows else float("nan")
        )
    return board


def unlocked(offers: pd.DataFrame, slips: pd.DataFrame, edit_id: str | None) -> pd.DataFrame:
    """Match each locked player-stat on its slate across apps, alternate lines and sides."""
    if slips.empty:
        return offers
    used = {
        (
            leg["date"],
            leg["league"],
            leg["player"],
            archive_market(leg["league"], leg.get("stat") or leg["market"]),
        )
        for slip in slips.itertuples()
        if slip.slip_id != edit_id
        for leg in slip.legs
        if leg_level(leg) == "player"
    }
    stats = offers["Stat"].fillna(offers["Market"]) if "Stat" in offers else offers["Market"]
    keys = zip(
        offers["Date"].astype(str).str[:10],
        offers["League"],
        offers["Player"],
        map(archive_market, offers["League"], stats.fillna("")),
        strict=True,
    )
    return offers.loc[offers["Market Level"].ne("player") | [key not in used for key in keys]]


def _sharp(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["EV"] >= _SHARP_EV) & (df["Market EV"] >= _SHARP_MARKET_EV)]


def _longshots(df: pd.DataFrame) -> pd.DataFrame:
    payout = platform_payout(df["Boost"], df["Platform"])
    return df[(payout >= _LONGSHOT_PAYOUT) & (df["EV"] >= _LONGSHOT_EV)]


def _contrarian(df: pd.DataFrame) -> pd.DataFrame:
    """A sportsbook prices the leg well under break-even and the fit still ranks it high.

    Restrict the label to rows with a sportsbook line and price.
    """
    return df[
        (df["EV"] >= _RANKED_EV)
        & df["Consensus Line"].notna()
        & (df["Market EV"] < _CONTRARIAN_MARKET_EV)
    ]


def _consensus(df: pd.DataFrame) -> pd.DataFrame:
    """The book itself scores the leg over break-even, and the fit ranks it high."""
    return df[(df["EV"] >= _RANKED_EV) & (df["Market EV"] > _EV_BREAK_EVEN)]


def _tonight(df: pd.DataFrame) -> pd.DataFrame:
    """The soonest slate date in the frame — avoids wall-clock/timezone parsing
    entirely and degrades gracefully when the board spans more than one date.
    """
    if "Date" not in df.columns:
        return df
    return df[df["Date"] == df["Date"].min()]


LENSES: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "All": lambda df: df,
    "Positive EV": lambda df: df[df["EV"] > _EV_BREAK_EVEN],
    "Picks": lambda df: df[df["Pick"]],
    "Game lines": lambda df: df[df["Game Market"].notna()],
    "Tonight": _tonight,
    "Sharp edges": _sharp,
    "Longshots": _longshots,
    "Contrarian": _contrarian,
    "Consensus": _consensus,
}
