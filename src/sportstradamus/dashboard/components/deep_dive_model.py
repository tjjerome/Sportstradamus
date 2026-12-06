"""The Model tab of the offer-detail dialog: the fit's distribution behind the board's numbers.

A player-market (a player's stat on a game date) has one fit distribution (``blend.fit_curve``),
which every line either app posts of it reads off: the served model's, the books' and the game
simulation's distributions of the stat, pooled by the shares each pillar earned in the EV fit
and tilted to its offers' fitted chances. An offer's Win % (``Fit Prob``) is the curve's chance
of its side at its line, and the board's Projection is the curve's median (``Fit Median``).
``deep_dive.show_detail`` hands the tab the offer's board row, every snapshot row of its
player-market and the player-market's leg in the ``current_sim_legs`` sidecar; the tab draws
the curve again from them, its chance in each bin as bars split at the offer's line, and prints
the board's own Win % and Projection beside it.
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus.blend import fit_curve
from sportstradamus.dashboard.components.deep_dive_charts import SIDE_COLOR, app_line_rule, side
from sportstradamus.dashboard.theme import GRAY

# The chart leaves out the fit's tails past this chance at either end: the curve's bins span
# fit_curve.GRID_SPAN_SD of every leg's spreads, which drawn whole is mostly empty tail.
_TAIL = 0.001
# The projection's mark on the x axis, in square pixels, and its label's gap from it (px).
_PROJECTION_SIZE = 90
_LABEL_GAP = 8

_PREDATES = (
    "This snapshot predates the fit's one curve for each player and market; the next scoring "
    "run draws it."
)
_UNPOSTED = (
    "The app does not post this side, so the fit gave it no Win %. The Model tab of its posted "
    "side draws the curve."
)
_UNMET = (
    "No tilt of the pillars fits this player and market's lines, so there is no curve to draw. "
    "Two apps' lines that no whole-unit grid holds, such as 32.15 and 32.5, never fit."
)
_KEY = (
    ":green[over] / :red[under] mass at this line · app line (dashed white) · "
    ":gray[consensus line (solid)] · projection, the median (white point) · one curve for the "
    "player and market, the same on every line and app"
)


def render_model_tab(row: pd.Series, rows: pd.DataFrame, leg: pd.Series | None) -> None:
    """The player-market's fit distribution, split at the offer's line, with the board's numbers.

    A row with no curve gets one caption saying why: a snapshot from before the curve, a side
    the app does not post, or a player-market no tilt of the pillars fits.

    Args:
        row: The offer's board row: ``Line``, ``Bet``, ``Fit Prob``, ``Fit Median``,
            ``Market`` and ``Consensus Line`` (NaN where no sportsbook posts one).
        rows: Every snapshot row of the offer's player-market, any app, line and side, the
            offer's own among them: every column ``fit_curve.curve`` reads.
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
        elif pd.isna(row["Fit Prob"]):
            st.caption(_UNPOSTED)
        else:
            st.caption(_UNMET)
        return
    line, consensus = row["Line"], row["Consensus Line"]
    # The Games page's offers carry no Market Display; the dialog's header falls back alike.
    market = row.get("Market Display", row["Market"])
    st.altair_chart(_chart(curve, line, consensus, market, row["Fit Median"]), width="stretch")
    # The Board's own numbers, formatted as its grid prints them: the run fits a ladder's tilt
    # to the optimizer's tolerance, so the redraw can land a hair off the stamp (0.007 in a
    # quarterback's median yards on prod's first curve board).
    numbers = [
        ("Win %", f"{row['Fit Prob']:.1%}"),
        ("Projection", f"{row['Fit Median']:.2f}"),
    ]
    if line.is_integer():
        numbers.append(("Push", f"{curve.push(line):.1%}"))
    for column, (label, value) in zip(st.columns(len(numbers)), numbers, strict=True):
        column.metric(label, value)
    st.caption(_KEY)


def _bars(curve: fit_curve.Curve, line: float, consensus: float) -> pd.DataFrame:
    """The fit's bars on the bins the chart shows, each on its side of ``line``.

    Those run from the fit's ``_TAIL`` quantile to its ``1 - _TAIL`` one, widened to the line
    and the consensus line, and a bin further each way, so a line on a bin's edge stands inside.
    """
    reach = [
        *curve.centers[np.searchsorted(np.cumsum(curve.fit), [_TAIL, 1 - _TAIL])],
        line,
        consensus,
    ]
    shown = (curve.centers >= np.nanmin(reach) - 1) & (curve.centers <= np.nanmax(reach) + 1)
    centers = curve.centers[shown]
    return pd.DataFrame(
        {
            # The bin holding 0 can centre below it, where no value of the stat falls.
            "Value": np.fmax(centers, 0.0),
            "Low": centers - 0.5,
            "High": centers + 0.5,
            "Chance": curve.fit[shown],
            "Side": side(centers, line),
        }
    )


def _chart(
    curve: fit_curve.Curve, line: float, consensus: float, market: str, median: float
) -> alt.LayerChart:
    """The fit's bars, the two lines as rules, and the board's median as a white point."""
    fit = (
        alt.Chart(_bars(curve, line, consensus))
        .mark_bar()
        .encode(
            # Unniced: the axis would otherwise open on a negative value no bin holds, below
            # the low edge of the bin holding 0.
            x=alt.X(
                "Low:Q",
                title=market,
                axis=alt.Axis(tickMinStep=1),
                scale=alt.Scale(nice=False, zero=False),
            ),
            x2="High:Q",
            y=alt.Y("Chance:Q", title="Chance", axis=alt.Axis(format="%")),
            # A bar ranged on x is a horizontal one unless its height is ranged too.
            y2=alt.datum(0),
            color=SIDE_COLOR,
            tooltip=[
                alt.Tooltip("Value:Q", title=market),
                alt.Tooltip("Chance:Q", format=".1%"),
                "Side:N",
            ],
        )
    )
    rules = []
    if pd.notna(consensus):
        rules.append(
            alt.Chart(pd.DataFrame({"Consensus": [consensus]}))
            .mark_rule(color=GRAY, strokeWidth=2)
            .encode(x="Consensus:Q")
        )
    projection = alt.Chart(
        pd.DataFrame({"Projection": [median], "Chance": [0.0], "Label": [f"proj {median:.2f}"]})
    )
    point = projection.mark_point(
        shape="triangle-up", filled=True, opacity=1, size=_PROJECTION_SIZE, color="#FFFFFF"
    ).encode(
        x="Projection:Q",
        y="Chance:Q",
        tooltip=[alt.Tooltip("Projection:Q", format=".2f")],
    )
    # The label reads off the side of the point away from the app line, which it would cross.
    above = median >= line
    label = projection.mark_text(
        align="left" if above else "right",
        baseline="bottom",
        dx=_LABEL_GAP if above else -_LABEL_GAP,
        color="#FFFFFF",
        font="IBM Plex Mono",
    ).encode(x="Projection:Q", y="Chance:Q", text="Label:N")
    return alt.layer(fit, *rules, app_line_rule(line, "x"), point, label)
