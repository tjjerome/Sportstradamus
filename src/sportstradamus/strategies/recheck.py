"""Require a second observation of both prices before locking the earlier forecast."""

import pandas as pd

from sportstradamus.strategies import entry_boards
from sportstradamus.strategies._ledger_selection import Entry, candidates

# Keep eligibility fixed to the replay, even if new sports or platforms launch.
_LEAGUES = ("NBA", "NFL", "NHL")
_APPS = ("Underdog", "Sleeper")
LEG = ["Platform", "League", "Game", "Player", "Stat", "Line", "Bet", "Boost"]
# Opp Boost can be blank on Underdog. Both original prices are on the Board.
_PRICES = ["Boost_Over", "Boost_Under"]


def players(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[
        frame.League.isin(_LEAGUES)
        & frame.Platform.isin(_APPS)
        & frame["Market Level"].eq("player")
    ]


def repeated(
    board: pd.DataFrame, later: pd.DataFrame, stamp: pd.Timestamp, now: pd.Timestamp
) -> pd.DataFrame:
    """Match unambiguous quotes on successive Boards while retaining only the earlier scores."""

    def quotes(frame):
        return frame[frame[_PRICES].gt(0).all(axis=1) & ~frame.duplicated(LEG, keep=False)]

    cutoff = now + entry_boards.BET_MARGIN
    previous = quotes(board[board.Kickoff.ge(cutoff)])
    fresh = quotes(later[later["Scored At"].gt(stamp) & later.Kickoff.ge(cutoff)])
    keys = LEG + _PRICES
    return previous.merge(fresh[keys], on=keys, how="inner", validate="1:1")


def pool(frame: pd.DataFrame) -> list[Entry]:
    # A second observation cannot verify pair modifiers or estimated tiers.
    return [e for e in candidates(frame, pd.DataFrame()) if not e.approximate]
