"""The offer-detail dialog's Model tab: a player-market's fit curve as an alt-line explorer.

A player-market (a player's stat on a game date) has one fit distribution (``blend.fit_curve``),
which every line either app posts of it reads off. ``deep_dive.show_detail`` hands the tab the
offer's board row, every snapshot row of its player-market (any app, line and side: the curve
fits off them all) and its leg in the ``current_sim_legs`` sidecar. The tab draws the curve in
``line_slider_component``, whose white line the user drags across it: the readout follows with
each side's win chance and the least boost that makes the side +EV as a pick of the Board's
3-pick Power entry, and a button per line the offer's app posts loads that line and its boosts.

Every number is computed here; the component only looks them up. The drag snaps to ``stops``:
each half unit across the drawn bins and each line the app posts, where the readout prints the
Board's own stamped Win % (a redraw from the board's rows can land a hair off the run's stamp).
"""

import math

import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus.blend import fit_curve
from sportstradamus.dashboard.components.deep_dive_model import curve_bars
from sportstradamus.dashboard.components.line_slider_component import render_line_slider
from sportstradamus.dashboard.lenses import BOARD_ENTRY_SIZE, price_board
from sportstradamus.dashboard.viewport import is_mobile
from sportstradamus.prediction.entry_pricing import power_root

# The apps post player lines on whole and half units; the drag snaps to them between the
# posted lines, a fantasy score's fractional ones among them.
_STEP = 0.5

_PREDATES = "No curve yet."
_UNPOSTED = "Side not posted."
_UNMET = "No curve for this stat."


def render_model_tab(row: pd.Series, rows: pd.DataFrame, leg: pd.Series | None) -> None:
    """The player-market's fit curve with a draggable line and the offer app's posted rungs.

    A row with no curve gets one caption saying why: a snapshot from before the curve, a side
    the app does not post, or a player-market no tilt of the pillars fits.

    Args:
        row: The offer's board row: ``Platform``, ``Line``, ``Bet``, ``Offer Fit Prob``,
            ``Fit Prob``, ``Fit Median``, ``Market`` and ``Consensus Line`` (NaN where no
            sportsbook posts one).
        rows: Every snapshot row of the offer's player-market, any app, line and side, the
            offer's own among them: every column ``fit_curve.curve`` and
            ``lenses.price_board`` read, ``Boost`` too.
        leg: The player-market's leg in the ``current_sim_legs`` sidecar; None where the
            simulation priced none.
    """
    curve = None
    # A Fit Median can still miss: the dashboard restarts only when a pull moves its own code,
    # so it can redraw a run stamped by another fit_curve, or beside a newer run's legs.
    if pd.notna(row["Fit Median"]) and pd.notna(row["Fit Prob"]):
        curve = fit_curve.curve(rows, leg)
    if curve is None:
        if rows["Offer Fit Prob"].isna().all():
            st.caption(_PREDATES)
        elif pd.isna(row["Offer Fit Prob"]):
            st.caption(_UNPOSTED)
        else:
            st.caption(_UNMET)
        return
    key = f"line_slider_{row['Platform']}_{row['Player']}_{row['Market']}_{row['Date']}"
    render_line_slider(slider_payload(row, rows, curve, is_mobile()), key=key)


def slider_payload(
    row: pd.Series, rows: pd.DataFrame, curve: fit_curve.Curve, mobile: bool
) -> dict:
    """The component's JSON: the curve's bins, the snap stops' numbers and the app's rungs.

    Args:
        row: The offer's board row, as ``render_model_tab`` takes it.
        rows: Every snapshot row of its player-market, as ``render_model_tab`` takes them.
        curve: The player-market's fit curve, drawn from ``rows``.
        mobile: Whether to lay the explorer out for a phone.
    """
    line, consensus = float(row["Line"]), row["Consensus Line"]
    bins = curve_bars(curve, line, consensus)
    posted = price_board(rows.loc[rows["Platform"].eq(row["Platform"])])
    root = power_root(row["Platform"], BOARD_ENTRY_SIZE)
    # The stamped chance of the Over at each posted line: either side's row gives it.
    priced = posted.dropna(subset=["Fit Prob"])
    over = priced["Fit Prob"].where(priced["Bet"].eq("Over"), 1 - priced["Fit Prob"])
    stamped = dict(zip(priced["Line"].astype(float), over, strict=True))
    low, high = bins["Low"].min(), bins["High"].max()
    grid = np.arange(math.ceil(low / _STEP) * _STEP, high, _STEP)
    stops = sorted({*map(float, grid), *map(float, posted["Line"])})
    return {
        "market": str(row.get("Market Display", row["Market"])),
        "mobile": mobile,
        "line": line,
        "projection": float(row["Fit Median"]),
        "consensus": float(consensus) if pd.notna(consensus) else None,
        "bins": bins[["Low", "High", "Chance"]].astype(float).values.round(5).tolist(),
        "stops": [_stop(curve, at, stamped.get(at), root) for at in stops],
        "rungs": _rungs(posted),
    }


def _stop(curve: fit_curve.Curve, line: float, stamped_over: float | None, root: float) -> dict:
    """Each side's push-voided win chance at ``line`` and the least boost that clears 1.0 EV."""
    over = curve.win(line, "Over") if stamped_over is None else stamped_over
    sides = {"over": over, "under": 1 - over}
    return {
        "line": line,
        "push": round(curve.push(line), 4),
        **{side: round(p, 4) for side, p in sides.items()},
        **{f"min_{side}": round(1 / (p * root), 3) if p > 0 else None for side, p in sides.items()},
    }


def _rungs(posted: pd.DataFrame) -> list[dict]:
    """The app's posted lines of the player-market, each side's boost and Board EV.

    A side the app does not post (``Boost == 0``) carries neither.
    """
    rungs = []
    for line, sides in posted.groupby("Line", sort=True):
        rung = {"line": float(line)}
        for bet in ("Over", "Under"):
            side = sides.loc[sides["Bet"].eq(bet) & sides["Boost"].gt(0)]
            rung[bet.lower()] = (
                {"boost": float(side["Boost"].iloc[0]), "ev": round(float(side["EV"].iloc[0]), 4)}
                if not side.empty and pd.notna(side["EV"].iloc[0])
                else None
            )
        rungs.append(rung)
    return rungs
