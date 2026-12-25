"""The Movement tab of the offer-detail dialog: how the app has moved this offer's line.

``deep_dive.show_detail`` matches the offer's ``current_line_movement`` row on
``LINE_MOVEMENT_KEYS`` and hands it here. Two chips lead, each line's open → close beside a
swatch of its step, and the chart draws the row's per-poll ``changes`` as two steps through
time. The fair line takes the Board trace's color. It is where the app's price would be even
money, so a multiplier move shows while the posted line holds. The posted main line is gray.
The dashed rule is the offer's own line, which on a Sleeper alt rung sits off the main line
the steps follow. ``spark_svg.movement_summary``, the wording every surface uses for a move,
rides in the chips' hover title.
"""

import json

import altair as alt
import pandas as pd
import streamlit as st

from sportstradamus.dashboard.components.deep_dive_charts import app_line_rule
from sportstradamus.dashboard.components.deep_dive_tabs import empty_mark
from sportstradamus.dashboard.components.spark_svg import (
    FAIR_DECIMALS,
    move_color,
    movement_summary,
)
from sportstradamus.dashboard.theme import GRAY


def movement_chart(changes: list[dict], line: float, bet: str) -> alt.Chart:
    """The fair and posted lines as steps through time, against this offer's dashed line.

    Each step holds until the next logged poll (``step-after``), since ``changes`` lists
    only the polls where a line moved, plus the first and the last. Times go in as
    tz-aware UTC, so Vega parses each as an instant and shows it in the viewer's own zone.

    Args:
        changes: The movement row's decoded ``changes``, oldest first: ``t`` (ISO-8601
            with its UTC offset), the posted ``line``, its implied ``p_over`` and the
            ``fair`` line, both lines in stat units.
        line: The offer's own line, drawn as the dashed rule.
        bet: The offer's side, which colors the fair step through :func:`move_color`.

    Returns:
        The layered chart, with no legend: the tab's chips carry each step's swatch.
    """
    polls = pd.DataFrame(changes)
    polls["t"] = pd.to_datetime(polls["t"], utc=True)
    fair_color = move_color(polls["fair"].iloc[-1] - polls["fair"].iloc[0], bet)
    x = alt.X("t:T", title="")
    # Off zero: a 250.5 passing-yards line would otherwise flatten against the baseline.
    y_scale = alt.Scale(zero=False)
    base = alt.Chart(polls)
    posted = base.mark_line(interpolate="step-after", color=GRAY, strokeWidth=2).encode(
        x=x, y=alt.Y("line:Q", title="Line", scale=y_scale)
    )
    fair = base.mark_line(interpolate="step-after", color=fair_color, strokeWidth=2).encode(
        x=x, y=alt.Y("fair:Q", title="Line", scale=y_scale)
    )
    points = base.mark_circle(color=fair_color, size=40).encode(
        x=x,
        y="fair:Q",
        tooltip=[
            alt.Tooltip("t:T", title="Time", format="%b %-d, %-I:%M %p"),
            alt.Tooltip("line:Q", title="Posted line"),
            alt.Tooltip("p_over:Q", title="Implied over", format=".1%"),
            alt.Tooltip("fair:Q", title="Fair line"),
        ],
    )
    return posted + fair + app_line_rule(line, "y") + points


def _move_chip(series: list[float], color: str, title: str, *, dot: bool) -> str:
    """One line's open → close beside a swatch of its step (the fair step's with its poll dot),
    the summary on hover.
    """
    mark = f'<circle cx="8" cy="4" r="3" fill="{color}"/>' if dot else ""
    swatch = (
        f'<svg viewBox="0 0 16 8" width="16" height="8"><line x1="0" y1="4" x2="16" y2="4" '
        f'stroke="{color}" stroke-width="2"/>{mark}</svg>'
    )
    return (
        f'<span class="detail-chip" title="{title}">{swatch}'
        f"{round(series[0], FAIR_DECIMALS):.10g} → {round(series[-1], FAIR_DECIMALS):.10g}</span>"
    )


def render_movement_tab(movement: pd.Series | None, row: pd.Series) -> None:
    """The fair and posted lines' open → close as chips, then the step chart.

    A missing row reads as no history. So does a row from a snapshot written before the
    fair-line columns existed, whose ``changes`` stays blank until the next
    ``prophecize``; the Board treats it the same way. An offer polled once gets its chips
    but no chart. ``movement_summary``'s words ride in the chips' hover title.
    """
    if movement is None or not isinstance(movement["changes"], str):
        empty_mark("No line history yet")
        return
    fair = json.loads(movement["fair_series"])
    posted = json.loads(movement["series"])
    summary = movement_summary(
        fair,
        posted,
        n_moves=int(movement["n_moves"]),
        n_price_moves=int(movement["n_price_moves"]),
    )
    fair_color = move_color(fair[-1] - fair[0], row["Bet"])
    st.markdown(
        f'<div class="detail-strip">{_move_chip(fair, fair_color, summary, dot=True)}'
        f"{_move_chip(posted, GRAY, summary, dot=False)}</div>",
        unsafe_allow_html=True,
    )
    changes = json.loads(movement["changes"])
    if len(changes) > 1:
        st.altair_chart(movement_chart(changes, row["Line"], row["Bet"]), width="stretch")
