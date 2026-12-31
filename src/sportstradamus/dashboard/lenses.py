"""Board views use the chosen entry's payout and preserve each offer's fitted probability."""

from __future__ import annotations

import pandas as pd

from sportstradamus.dashboard.columns import EV_BREAK_EVEN
from sportstradamus.helpers import archive_market
from sportstradamus.leg_schema import leg_level
from sportstradamus.prediction.entry_pricing import contextual_ev

# Every page prices a player leg as one pick of a 3-pick Power entry (owner, 12-24); only the
# astrolabe reads the slip's own size.
BOARD_ENTRY_SIZE = 3


def price_board(offers: pd.DataFrame) -> pd.DataFrame:
    """Price player legs as picks of a ``BOARD_ENTRY_SIZE`` Power entry; game contracts keep
    their own quotes.

    ``Kelly`` is restated from the Board's own price, ``strategies.kelly.kelly_edge`` at the
    payout ``EV / Fit Prob`` implies, so it ranks what ``EV`` ranks: the snapshot's prices
    ``Model EV`` at the raw boost. An unpriced leg, or one at or under break-even, stakes 0.
    """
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
            contextual_ev(rows, BOARD_ENTRY_SIZE, source) if source in rows else float("nan")
        )
    payout = board["EV"] / board["Fit Prob"]
    kelly = (board["EV"] - EV_BREAK_EVEN) / (payout - 1)
    board["Kelly"] = kelly.where(payout > 1).clip(lower=0).fillna(0.0)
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
    free = pd.Series([key not in used for key in keys], index=offers.index)
    return offers.loc[offers["Market Level"].ne("player") | free]
