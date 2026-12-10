"""History grading in :func:`analysis.resolve_history`, against the lookup it replaced.

``resolve_history`` parses each league's gamelog dates once and indexes the rows by
(player, date); it used to filter the whole log, re-parsing its dates, for every pending
row. The synthetic MLB log below carries every case that lookup decided: a doubleheader
(the first game's value), a NaN value, a player with no game, a combo needing both
players, a market with no gamelog column, and rows the pending filter leaves alone.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sportstradamus.analysis import resolve_history

_LS = {"date": "gameDate", "player": "playerName", "team": "team"}
_TODAY = date.today().isoformat()


def _stats() -> dict:
    # Ace's doubleheader rows are apart and the index is not positional, so a lookup that
    # took the last game, or read labels as positions, would grade differently.
    gamelog = pd.DataFrame(
        {
            "gameDate": [
                "2025-06-01",
                "2025-06-01",
                "2025-06-01",
                "2025-06-01",
                "2025-06-02",
                "2025-06-02",
                "2025-06-02",
                _TODAY,
            ],
            "playerName": ["Ace", "Bo", "Cy", "Ace", "Ace", "Dee", "Dee", "Bo"],
            "team": ["NYY", "BOS", "BOS", "NYY", "NYY", "TOR", "TOR", "BOS"],
            "hits": [2.0, 3.0, np.nan, 1.0, 4.0, 1.0, np.nan, 5.0],
        },
        index=[40, 7, 22, 3, 15, 31, 9, 50],
    )
    return {"MLB": SimpleNamespace(gamelog=gamelog, log_strings=_LS)}


# (League, Player, Market, Date, Actual already held) -> the Actual grading leaves.
_CASES = [
    ("MLB", "Ace", "hits", "2025-06-01", np.nan, 2.0),  # doubleheader: first game
    ("MLB", "Bo", "hits", "2025-06-01", np.nan, 3.0),
    ("MLB", "Cy", "hits", "2025-06-01", np.nan, np.nan),  # NaN value
    ("MLB", "Zed", "hits", "2025-06-01", np.nan, np.nan),  # no game that date
    ("MLB", "Ace + Bo", "hits", "2025-06-01", np.nan, 5.0),
    ("MLB", "Bo + Zed", "hits", "2025-06-01", np.nan, np.nan),  # combo lacks a player
    ("MLB", "Bo + Cy", "hits", "2025-06-01", np.nan, np.nan),  # combo with a NaN value
    ("MLB", "Bo", "steals", "2025-06-01", np.nan, np.nan),  # no gamelog column
    ("MLB", "Zed + Bo", "steals", "2025-06-01", np.nan, np.nan),
    ("MLB", "Dee", "hits", "2025-06-02", np.nan, np.nan),  # one of two rows NaN
    ("MLB", "Ace", "hits", "2025-06-02", np.nan, 4.0),
    ("MLB", "Bo", "hits", "2025-06-01", 9.0, 9.0),  # already graded
    ("NBA", "Bo", "hits", "2025-06-01", np.nan, np.nan),  # league not loaded
    ("MLB", "Bo", "hits", _TODAY, np.nan, np.nan),  # not yet past
    ("MLB", "Bo", "hits", "TBD", np.nan, np.nan),  # unparseable date
]


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        [case[:5] for case in _CASES],
        columns=["League", "Player", "Market", "Date", "Actual"],
        index=range(100, 100 + len(_CASES)),
    )


def _naive_value(gamelog, ls, player, market, day):
    rows = gamelog.loc[
        (gamelog[ls["player"]] == player) & (pd.to_datetime(gamelog[ls["date"]]).dt.date == day)
    ]
    if rows.empty or rows[market].isna().any():
        return None
    return rows.iloc[0][market]


def _naive_resolve(history, stats):
    """The per-row lookup: every pending row filters, and re-parses, its league's log."""
    out = history.copy()
    days = pd.to_datetime(out["Date"], errors="coerce").dt.date
    for i, row in out.loc[out["Actual"].isna() & (days < date.today())].iterrows():
        if row["League"] not in stats:
            continue
        stat_obj = stats[row["League"]]
        day = pd.to_datetime(row["Date"]).date()
        try:
            values = [
                _naive_value(stat_obj.gamelog, stat_obj.log_strings, name, row["Market"], day)
                for name in row["Player"].split(" + ")
            ]
        except KeyError:
            continue
        if None not in values:
            out.at[i, "Actual"] = sum(values)
    return out


def test_resolve_history_grades_as_the_per_row_lookup_did():
    expected = _naive_resolve(_history(), _stats())
    resolved = resolve_history(_history(), _stats())

    pd.testing.assert_series_equal(resolved["Actual"], expected["Actual"])
    pd.testing.assert_series_equal(
        resolved["Actual"],
        pd.Series([case[5] for case in _CASES], index=_history().index, name="Actual"),
    )
