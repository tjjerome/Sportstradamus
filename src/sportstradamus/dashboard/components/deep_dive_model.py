"""The distributions the offer-detail dialog draws with Altair: a line's simulation, a game's.

A game selection draws its fitted score distribution. Other lines draw their distribution
over its game's simulated scores from the ``current_sim_games`` snapshot
(``render_line_simulation``), or the "coming" scar where the snapshot cannot give it. A
player-market's fit curve draws in ``deep_dive_ladder``, whose bins come from ``curve_bars``.
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus.blend import fit_curve
from sportstradamus.dashboard.components.deep_dive_charts import SIDE_COLOR, app_line_rule, side
from sportstradamus.dashboard.components.scars import coming_scar
from sportstradamus.dashboard.narrative import bet_arrow
from sportstradamus.dashboard.theme import GRAY, PILLAR_COLORS, TEXT
from sportstradamus.game_lines import WINDOW_PREFIX
from sportstradamus.helpers import market_display_name
from sportstradamus.leg_schema import line_teams

# The chart leaves out the fit's tails past this chance at either end: the curve's bins span
# fit_curve.GRID_SPAN_SD of every leg's spreads, which drawn whole is mostly empty tail.
_TAIL = 0.001
# The projection's mark on the x axis, in square pixels, and its label's gap from it (px).
_PROJECTION_SIZE = 90
_LABEL_GAP = 8


# The line of a game's simulated scores each app label reads, by Underdog's appearance type and
# stat slug (docs/underdog_api.md §7.6), which a line keeps as its ``Market``. A label outside
# them has no distribution in the snapshot: a moneyline, a quarter, a team's yards.
_FULL_GAME_LINES = {
    "match points": "Total",
    "match spread": "Spread",
    "team team_total_points": "Team",
}
# The same of a league's first segment, which goes by the league's own slugs: the NFL's first
# half is its periods 1 and 2, which are no league's first period.
_FIRST_SEGMENT_LINES = {
    "NFL": {
        "match period_1_2_points": "Total",
        "match period_1_2_spread": "Spread",
        "team nfl_team_total_1h": "Team",
    }
}
_SIM_LANE = "The simulation's distribution for this line lands with the three-pillars lane."
# A game selection's prices, by source: the pillars' own hues, and the app's fair price gray.
_SOURCES = {
    "Model": "Win Prob",
    "Books": "Book Prob",
    "Simulation": "Sim Prob",
    "App": "Game Fair Prob",
}


def render_line_simulation(row: pd.Series, game: pd.Series | None) -> None:
    """A team, matchup or game line over its game's simulated scores, or the "coming" scar.

    The scar stands where the snapshot holds no row of the line's game, as in a league with no
    engine yet, and where the simulated scores hold no such line (``_FULL_GAME_LINES``). A
    total or a team total is drawn at the app's line. A spread is drawn as the margin of the
    team the row's bet backs, with the app's line at the margin that team must beat.

    Args:
        row: The line's board row: ``League``, ``Market``, ``Market Level``, ``Team``,
            ``Game``, ``Bet`` and ``Line``.
        game: The game's row of the ``current_sim_games`` snapshot; None where it holds none.
    """
    market = row["Market"]
    kind, segment = _FULL_GAME_LINES.get(market), ""
    if kind is None:
        kind, segment = _FIRST_SEGMENT_LINES.get(row["League"], {}).get(market), "First "
    if game is None or kind is None:
        coming_scar("Game simulation", _SIM_LANE)
        return
    line, sign = row["Line"], 1
    title = market_display_name(row["League"], market)
    if kind == "Spread":
        # The snapshot's spread is the home score less the away score, and the row's line the
        # home team's handicap: a team covers when its own margin beats its handicap, negated.
        backed = line_teams(row)[2]
        sign = 1 if backed == game["Home"] else -1
        line, title = -sign * line, f"{backed} margin"
    elif kind == "Team":
        kind = "Home" if row["Team"] == game["Home"] else "Away"
    curve = _score_curve(game, f"{segment}{kind}", sign)
    _draw(_chart(curve, line, np.nan, title, curve.mean), curve, line)


def _score_curve(game: pd.Series, field: str, sign: int = 1) -> fit_curve.Curve:
    values = sign * np.asarray(game[f"{field} Values"])
    centers = np.arange(values.min(), values.max() + 1.0)
    chance = np.zeros(len(centers))
    chance[(values - values.min()).astype(int)] = game[f"{field} Mass"]
    return fit_curve.Curve(centers, chance)


def render_game_forecast(row: pd.Series, game: pd.Series | None) -> None:
    """Draw the same window and home-oriented threshold as the scoring run."""
    chips = "".join(
        f'<span class="detail-chip" title="{label}">'
        f'<span class="team-dot" style="background:{PILLAR_COLORS.get(label, GRAY)}"></span>'
        f"{label[0]} {row[key]:.1%}</span>"
        for label, key in _SOURCES.items()
        if pd.notna(row.get(key))
    )
    if chips:
        st.markdown(f'<div class="detail-strip">{chips}</div>', unsafe_allow_html=True)
    if game is None or pd.isna(row["Fit Median"]):
        return
    total = row["Game Market"] == "total"
    field = WINDOW_PREFIX[row["Game Window"]] + ("Total" if total else "Spread")
    curve = _score_curve(game, field)
    line = row["Line"] if total else -row["Line"]
    title = "Total" if total else f"{game['Home']} margin"
    _draw(_chart(curve, line, np.nan, title, row["Fit Median"]), curve, line)


def _draw(chart: alt.LayerChart, curve: fit_curve.Curve, line: float) -> None:
    """A distribution's chart over each side's chance at ``line``: ▼ under, the line, over ▲.

    A whole line's push chance sits under it behind an equals sign.
    """
    st.altair_chart(chart, width="stretch")
    push = ""
    if float(line).is_integer():
        push = f'<div class="dim" title="Push">= {curve.push(line):.1%}</div>'
    st.markdown(
        '<div class="detail-readout">'
        f'<div title="Under">{bet_arrow("Under")}<span class="win">'
        f"{curve.win(line, 'Under'):.1%}</span></div>"
        f'<div class="mid"><div class="lv">{line:.10g}</div>{push}</div>'
        f'<div class="over" title="Over"><span class="win">{curve.win(line, "Over"):.1%}</span>'
        f"{bet_arrow('Over')}</div></div>",
        unsafe_allow_html=True,
    )


def curve_bars(curve: fit_curve.Curve, line: float, consensus: float) -> pd.DataFrame:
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
            # A player's bin holding 0 can centre below it, where no value of the stat falls.
            # A margin's bins below 0 are whole numbers of its own.
            "Value": np.where((centers > -0.5) & (centers < 0), 0.0, centers),
            "Low": curve.edges[:-1][shown],
            "High": curve.edges[1:][shown],
            "Chance": curve.fit[shown],
            "Side": side(centers, line),
        }
    )


def _chart(
    curve: fit_curve.Curve, line: float, consensus: float, market: str, median: float
) -> alt.LayerChart:
    """The fit's bars, the two lines as rules, and the board's median as a point in the text token."""
    fit = (
        alt.Chart(curve_bars(curve, line, consensus))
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
        shape="triangle-up", filled=True, opacity=1, size=_PROJECTION_SIZE, color=TEXT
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
        color=TEXT,
        font="IBM Plex Mono",
    ).encode(x="Projection:Q", y="Chance:Q", text="Label:N")
    return alt.layer(fit, *rules, app_line_rule(line, "x"), point, label)
