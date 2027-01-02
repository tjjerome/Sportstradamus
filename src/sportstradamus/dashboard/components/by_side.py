"""Realized-by-side panel: the model's recommended Over and Under legs at the platforms' payouts.

Folded into the Receipts surface (``surfaces/receipts.py``) under the skeptic checks. The page
hands it ``realized.by_split`` of its window's recommended legs, and of those a book priced,
so the sport switch, the sidebar filters and the page window all reach it. It shows a headline Over / Under ROI pair
and a themed grid under one split. ``by_side_grid`` is the pure shaping step;
``render_by_side`` draws the split control and the grid.
"""

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.components.grid import render_themed_grid
from sportstradamus.dashboard.components.hero import Stat, empty_mark, stat_strip

# ``by_split`` split -> control label, also the grid's first-column header. The side split
# (key "all") is labelled "All": its own name would collide with the Over / Under column.
_SPLIT_LABELS = {
    "side": "All",
    "league": "League",
    "platform": "Platform",
    "alt_line": "Alt line",
    "payout_band": "Payout band",
    "cell": "Cell",
    "model_version": "Model version",
    "quote": "Quote",
}
_SIDE_ORDER = ["Over", "Under"]
# Under a two-point claim over the book, Edge captured is a ratio of noise (real cells read
# −60 at a half-point floor).
_EDGE_CLAIM_MIN = 0.02
_EDGE_CAPTURED_HELP = (
    "The share of the model's claimed edge over the book that came true, counted on the legs a "
    "sportsbook priced: 1 means the claim was right, 0 means the book was."
)


def by_side_grid(stats: pd.DataFrame, priced: pd.DataFrame, split: str) -> pd.DataFrame:
    """``stats`` (a ``realized.by_split`` result) under ``split``, shaped for the themed grid.

    One row per (key, side), keys ascending, Over before Under and a game line's other sides
    (Away, Home) after them. The first column is the split's label and holds the ``key``;
    ``Hit%`` / ``Breakeven%`` / ``Model%`` / ``Book%`` / ``ROI`` are the fractions in
    percentage points. ``Edge captured`` is ``(hit_rate -
    book_rate) / (pred_rate - book_rate)`` read from ``priced``, ``by_split`` of the same legs
    less those no book priced, so all three rates are of one set of legs. It is NaN (a blank
    cell) where no leg has a book price or the model claims less than ``_EDGE_CLAIM_MIN`` over
    the book. Empty in, empty out with the same columns.
    """
    rows = stats[stats["split"] == split].merge(
        priced[["split", "key", "side", "hit_rate", "pred_rate"]],
        on=["split", "key", "side"],
        how="left",
        suffixes=("", "_priced"),
    )
    sides = [*_SIDE_ORDER, *sorted(set(rows["side"]).difference(_SIDE_ORDER))]
    rows = (
        rows.assign(side=pd.Categorical(rows["side"], sides))
        .sort_values(["key", "side"])
        .reset_index(drop=True)
    )
    claimed = rows["pred_rate_priced"] - rows["book_rate"]
    return pd.DataFrame(
        {
            _SPLIT_LABELS[split]: rows["key"],
            "Side": rows["side"].astype(str),
            "Bets": rows["n"],
            # The themed grid's percent formatter expects percentage points, not fractions.
            "Hit%": rows["hit_rate"] * 100,
            "Breakeven%": rows["breakeven_rate"] * 100,
            "Model%": rows["pred_rate"] * 100,
            "Book%": rows["book_rate"] * 100,
            "Edge captured": ((rows["hit_rate_priced"] - rows["book_rate"]) / claimed).where(
                claimed.abs() >= _EDGE_CLAIM_MIN
            ),
            "Units": rows["units"].round(1),
            "ROI": rows["roi"] * 100,
        }
    )


def render_by_side(stats: pd.DataFrame, priced: pd.DataFrame) -> None:
    """Split control, the headline Over / Under ROI pair and the themed grid over ``stats``.

    ``priced`` is :func:`by_side_grid`'s.
    """
    if stats.empty:
        empty_mark("No recommended legs settled in this window")
        return
    split = st.segmented_control(
        "Split",
        list(_SPLIT_LABELS),
        default="side",
        required=True,
        format_func=_SPLIT_LABELS.get,
        key="receipts_by_side_split",
        label_visibility="collapsed",
    )

    headline = stats[stats["split"] == "side"].set_index("side")
    # Losers are shown, never hidden: a side's losing units read red.
    stat_strip(
        [
            Stat(
                f"{side} ROI",
                f"{headline.at[side, 'roi']:+.1%}",
                f"{headline.at[side, 'units']:+.1f}u · {headline.at[side, 'n']:,} bets",
                good=bool(headline.at[side, "units"] >= 0),
            )
            if side in headline.index
            else Stat(f"{side} ROI", "—")
            for side in _SIDE_ORDER
        ]
    )

    render_themed_grid(
        by_side_grid(stats, priced, split),
        numeric_cols=[
            "Bets",
            "Hit%",
            "Breakeven%",
            "Model%",
            "Book%",
            "Edge captured",
            "Units",
            "ROI",
        ],
        heatmap_col="ROI",
        heatmap_center=0.0,
        header_help={"Edge captured": _EDGE_CAPTURED_HELP},
        percent_cols=["Hit%", "Breakeven%", "Model%", "Book%", "ROI"],
        decimal_cols=["Edge captured"],
        height=320,
        key="receipts_by_side_grid",
    )
