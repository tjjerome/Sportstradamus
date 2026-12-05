"""The Model tab of the offer-detail dialog: the fit's distribution behind the board's numbers.

A scored player offer's Win % and Projection come out of one distribution
(``blend.fit_curve``): the served model's, the books' and the game simulation's distributions
of the stat, pooled by the shares each pillar earned in the EV fit and tilted until the chance
of the offer's side is the fit's Win % (``Fit Prob``). Its mean is the board's Projection
(``Fit Mean``). ``deep_dive.show_detail`` hands the tab the board row and the offer's leg in
the ``current_sim_legs`` sidecar; the tab draws the curve again from them, the fit's chance in
each bin as bars under each pillar's own distribution, and prints the board's numbers off it.
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus.blend import fit_curve
from sportstradamus.dashboard.components.deep_dive_charts import SIDE_COLOR, app_line_rule, side
from sportstradamus.dashboard.theme import GRAY, PILLAR_COLORS
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION

# The chart leaves out the fit's tails past this chance at either end: the curve's bins span
# fit_curve.GRID_SPAN_SD of every leg's spreads, which drawn whole is mostly empty tail.
_TAIL = 0.001
# The fit's bars sit under the pillars' outlines, dim enough that every outline reads on them.
_BAR_OPACITY = 0.55
# The projection's mark on the x axis, in square pixels, and its label's gap from it (px).
_PROJECTION_SIZE = 90
_LABEL_GAP = 8

_PREDATES = "This snapshot predates the fit's distribution; the next scoring run draws it."
_UNPRICED = "The fit did not price this side, so it has no distribution to draw."
_UNMET = "No distribution of the pillars meets this side's Win %, so the fit has none to draw."
_KEY = (
    ":green[over] / :red[under] mass of the fit's distribution · app line (dashed white) · "
    ":gray[consensus line (solid)] · projection (white point) · outlines: each pillar's own "
    "distribution, which the bars pool by its share and tilt to the fit's Win %"
)


def render_model_tab(row: pd.Series, leg: pd.Series | None) -> None:
    """The fit's distribution under the pillars' own, with the board's numbers read off it.

    A row with no curve gets one caption saying why: a snapshot from before the fit's
    distribution, a side the fit did not price, or a Win % no distribution of the pillars meets.

    Args:
        row: The offer's board row: every column ``fit_curve.curve`` reads, ``Fit Mean``,
            ``Market`` and ``Consensus Line`` (NaN where no sportsbook posts one).
        leg: The offer's leg in the ``current_sim_legs`` sidecar; None where the simulation
            priced none.
    """
    # A Fit Mean can still miss: the dashboard restarts only when a pull moves its own code, so
    # it can redraw a run stamped by another fit_curve, or beside a newer run's legs.
    curve = None if pd.isna(row["Fit Mean"]) else fit_curve.curve(row, leg)
    if curve is None:
        if pd.isna(row["Model Share"]):
            st.caption(_PREDATES)
        elif pd.isna(row["Fit Prob"]):
            st.caption(_UNPRICED)
        else:
            st.caption(_UNMET)
        return
    legs = _pillar_legs(curve, row)
    bars, outlines = _chart_frames(curve, legs, row["Consensus Line"])
    # The Games page's offers carry no Market Display; the dialog's header falls back alike.
    market = row.get("Market Display", row["Market"])
    st.altair_chart(_chart(bars, outlines, curve, row["Consensus Line"], market), width="stretch")
    # Formatted as the Board's grid prints Win % and Projection, so the two read alike.
    numbers = [("Win %", f"{curve.win(row['Bet']):.1%}"), ("Projection", f"{curve.mean:.2f}")]
    if curve.line.is_integer():
        numbers.append(("Push", f"{curve.push:.1%}"))
    numbers += [(f"{name} share", f"{share:.0%}") for name, (_, share) in legs.items()]
    for column, (label, value) in zip(st.columns(len(numbers)), numbers, strict=True):
        column.metric(label, value)
    st.caption(_KEY)


def _pillar_legs(curve: fit_curve.Curve, row: pd.Series) -> dict[str, tuple[np.ndarray, float]]:
    """Each pillar's own distribution the offer has, by name, with its share of the pool.

    A withheld cell's row served the books' price as its model, and the fit pools that one leg
    in the model's place under both shares: it is drawn once, as the books'.
    """
    legs = {
        "Model": (curve.model, curve.shares.model),
        "Books": (curve.book, curve.shares.book),
        "Simulation": (curve.sim, curve.shares.sim),
    }
    if row["Model Version"] == BOOK_FALLBACK_VERSION:
        legs["Books"] = legs.pop("Model")
    return {name: (mass, share) for name, (mass, share) in legs.items() if mass.any()}


def _chart_frames(
    curve: fit_curve.Curve, legs: dict[str, tuple[np.ndarray, float]], consensus: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The fit's bars and the legs' outlines, on the bins the chart shows.

    Those run from the fit's ``_TAIL`` quantile to its ``1 - _TAIL`` one, widened to the line
    and the consensus line, and a bin further each way, so a line on a bin's edge stands inside.
    An outline holds each bin's chance from its low edge, and its last bin's to its high one.
    """
    reach = [
        *curve.centers[np.searchsorted(np.cumsum(curve.fit), [_TAIL, 1 - _TAIL])],
        curve.line,
        consensus,
    ]
    shown = (curve.centers >= np.nanmin(reach) - 1) & (curve.centers <= np.nanmax(reach) + 1)
    centers = curve.centers[shown]
    bars = pd.DataFrame(
        {
            "x": centers,
            "Low": centers - 0.5,
            "High": centers + 0.5,
            "Chance": curve.fit[shown],
            "Side": side(centers, curve.line),
        }
    )
    edges = np.append(bars["Low"], bars["High"].iloc[-1])
    outlines = pd.concat(
        [
            pd.DataFrame({"x": edges, "Chance": np.append(mass[shown], mass[shown][-1])}).assign(
                Pillar=name
            )
            for name, (mass, _) in legs.items()
        ],
        ignore_index=True,
    )
    return bars, outlines


def _chart(
    bars: pd.DataFrame,
    outlines: pd.DataFrame,
    curve: fit_curve.Curve,
    consensus: float,
    market: str,
) -> alt.LayerChart:
    """The fit's bars under the legs' step outlines, the two lines as rules, the projection
    as a white point on the x axis.

    The bars' Side and the outlines' Pillar each keep their own color scale: shared, one
    scale would deal the pillars the sides' hues.
    """
    names = list(dict.fromkeys(outlines["Pillar"]))
    fit = (
        alt.Chart(bars)
        .mark_bar(opacity=_BAR_OPACITY)
        .encode(
            # Unniced: a count's axis would otherwise open on negative values no bin holds.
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
                alt.Tooltip("x:Q", title=market),
                alt.Tooltip("Chance:Q", format=".1%"),
                "Side:N",
            ],
        )
    )
    pillars = (
        alt.Chart(outlines)
        .mark_line(interpolate="step-after", strokeWidth=2)
        .encode(
            x="x:Q",
            y="Chance:Q",
            color=alt.Color(
                "Pillar:N",
                scale=alt.Scale(domain=names, range=[PILLAR_COLORS[name] for name in names]),
                legend=alt.Legend(title=None, orient="top", symbolType="stroke"),
            ),
            tooltip=["Pillar:N"],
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
        pd.DataFrame(
            {"Projection": [curve.mean], "Chance": [0.0], "Label": [f"proj {curve.mean:.2f}"]}
        )
    )
    point = projection.mark_point(
        shape="triangle-up", filled=True, opacity=1, size=_PROJECTION_SIZE, color="#FFFFFF"
    ).encode(
        x="Projection:Q",
        y="Chance:Q",
        tooltip=[alt.Tooltip("Projection:Q", format=".2f")],
    )
    # The label reads off the side of the point away from the app line, which it would cross.
    above = curve.mean >= curve.line
    label = projection.mark_text(
        align="left" if above else "right",
        baseline="bottom",
        dx=_LABEL_GAP if above else -_LABEL_GAP,
        color="#FFFFFF",
        font="IBM Plex Mono",
    ).encode(x="Projection:Q", y="Chance:Q", text="Label:N")
    layers = [fit, pillars, *rules, app_line_rule(curve.line, "x"), point, label]
    return alt.layer(*layers).resolve_scale(color="independent")
