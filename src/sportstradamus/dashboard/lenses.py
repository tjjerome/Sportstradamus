"""Board prophecy lenses — one-click preset filter views over the offers frame.

"Picks" is the board's picks (``Pick``, set by ``live_fit.picks``) and the Board's default.
The rest are views of a leg's standing. You play against DFS, so both columns they read are
returns per $1 at the app's payout: ``EV`` from the fitted win chance and ``Market EV`` from
the consensus book's. A stance lens keeps the legs that meet its stance (the book's return near
or over break-even, well under it, or a side that pays double) and lists each slate's best of
them on each side by ``EV``. The app's cut leaves ``EV`` under 1.00 on nearly every leg and
the apps' lines lean to the Under, so a cut on ``EV``'s level lists nothing at break-even and
nearly all Unders below it (docs/handoffs/profit-engine.md §5.3, "Lenses"). The manual
filters apply after a lens. Pure: each ``LENSES`` entry returns a filtered frame; the registry
order is the control's display order.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from sportstradamus.helpers import platform_payout

# A stance lens lists this many legs a side for each slate (a league's game date on one app).
# Walk-forward, five a side lists 23 to 58 legs a date, by lens.
_PLACES_A_SIDE = 5
_SLATE = ["League", "Platform", "Date"]
# "Sharp edges": the book's own price puts the leg near the top.
_SHARP_MARKET_EV = 0.95
# "Consensus": the book itself scores the leg over break-even.
_EV_BREAK_EVEN = 1.0
# "Contrarian": the book's own return sits under this.
_CONTRARIAN_MARKET_EV = 0.88
# "Longshots": the side pays at least double.
_LONGSHOT_PAYOUT = 2.0


def _best_of_each_side(stance: pd.DataFrame) -> pd.DataFrame:
    """Each slate's best legs on each side by ``EV`` among ``stance``, the legs a lens kept.

    A side short of its places leaves them empty (``live_fit.in_turns`` hands them to the other
    side), so a lens leans only as far as its stance does. A leg the fit did not price takes
    no place.
    """
    best_first = stance[stance["EV"].notna()].sort_values("EV", ascending=False, kind="stable")
    return best_first.groupby([*_SLATE, "Bet"], sort=False).head(_PLACES_A_SIDE)


def _sharp(df: pd.DataFrame) -> pd.DataFrame:
    return _best_of_each_side(df[df["Market EV"] >= _SHARP_MARKET_EV])


def _longshots(df: pd.DataFrame) -> pd.DataFrame:
    payout = platform_payout(df["Boost"], df["Platform"])
    return _best_of_each_side(df[payout >= _LONGSHOT_PAYOUT])


def _contrarian(df: pd.DataFrame) -> pd.DataFrame:
    """A sportsbook prices the leg well under break-even.

    Without a book line ``Market EV`` is the app's own price, which says nothing against
    the leg, so those legs stay out.
    """
    against = df["Consensus Line"].notna() & (df["Market EV"] < _CONTRARIAN_MARKET_EV)
    return _best_of_each_side(df[against])


def _consensus(df: pd.DataFrame) -> pd.DataFrame:
    return _best_of_each_side(df[df["Market EV"] > _EV_BREAK_EVEN])


def _tonight(df: pd.DataFrame) -> pd.DataFrame:
    """The soonest slate date in the frame — avoids wall-clock/timezone parsing
    entirely and degrades gracefully when the board spans more than one date.
    """
    if "Date" not in df.columns:
        return df
    return df[df["Date"] == df["Date"].min()]


LENSES: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "Picks": lambda df: df[df["Pick"]],
    "All": lambda df: df,
    "Tonight": _tonight,
    "Sharp edges": _sharp,
    "Longshots": _longshots,
    "Contrarian": _contrarian,
    "Consensus": _consensus,
}
