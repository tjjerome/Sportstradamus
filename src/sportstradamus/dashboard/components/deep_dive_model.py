"""The distributions the offer-detail dialog draws: a player-market's fit, a line's simulation.

A player-market (a player's stat on a game date) has one fit distribution (``blend.fit_curve``),
which every line either app posts of it reads off: the served model's, the books' and the game
simulation's distributions of the stat, pooled by the shares each pillar earned in the EV fit
and tilted to its offers' fitted chances. An offer's Win % (``Fit Prob``) is the curve's chance
of its side at its line, and the board's Projection is the curve's median (``Fit Median``).
``deep_dive.show_detail`` hands the tab the offer's board row, every snapshot row of its
player-market and the player-market's leg in the ``current_sim_legs`` sidecar; the tab draws
the curve again from them, its chance in each bin as bars split at the offer's line, and prints
the board's own Win % and Projection under it.

A game selection draws its fitted score distribution. Other lines draw their distribution
over its game's simulated scores from the ``current_sim_games`` snapshot
(``render_line_simulation``), or the "coming" scar where the snapshot cannot give it.
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus.blend import fit_curve
from sportstradamus.dashboard.components.deep_dive_charts import SIDE_COLOR, app_line_rule, side
from sportstradamus.dashboard.components.scars import coming_scar
from sportstradamus.dashboard.theme import GRAY
from sportstradamus.game_lines import WINDOW_PREFIX
from sportstradamus.helpers import market_display_name
from sportstradamus.leg_schema import line_teams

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
_SIM_KEY = (
    ":green[over] / :red[under] mass at this line · app line (dashed white) · projection, the "
    "simulation's mean (white point) · the game's simulated scores, weighed to the books' team "
    "totals"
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
    # A ladder's tilt is fit only to the optimizer's tolerance, so a redraw from the board's rows
    # can land a hair off the run's stamp: print the stamp, formatted as the Board's grid does.
    numbers = [
        ("Win %", f"{row['Fit Prob']:.1%}"),
        ("Projection", f"{row['Fit Median']:.2f}"),
    ]
    _draw(_chart(curve, line, consensus, market, row["Fit Median"]), curve, line, numbers, _KEY)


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
    line, bet, sign = row["Line"], row["Bet"], 1
    title = market_display_name(row["League"], market)
    if kind == "Spread":
        # The snapshot's spread is the home score less the away score, and the row's line the
        # home team's handicap: a team covers when its own margin beats its handicap, negated.
        backed = line_teams(row)[2]
        sign = 1 if backed == game["Home"] else -1
        line, bet, title = -sign * line, "Over", f"{backed} margin"
    elif kind == "Team":
        kind = "Home" if row["Team"] == game["Home"] else "Away"
    curve = _score_curve(game, f"{segment}{kind}", sign)
    numbers = [("Sim win %", f"{curve.win(line, bet):.1%}"), ("Sim mean", f"{curve.mean:.2f}")]
    _draw(_chart(curve, line, np.nan, title, curve.mean), curve, line, numbers, _SIM_KEY)


def _score_curve(game: pd.Series, field: str, sign: int = 1) -> fit_curve.Curve:
    values = sign * np.asarray(game[f"{field} Values"])
    centers = np.arange(values.min(), values.max() + 1.0)
    chance = np.zeros(len(centers))
    chance[(values - values.min()).astype(int)] = game[f"{field} Mass"]
    return fit_curve.Curve(centers, chance)


def render_game_forecast(row: pd.Series, game: pd.Series | None) -> None:
    """Draw the same window and home-oriented threshold as the scoring run."""
    sources = {
        "Model": "Win Prob",
        "Books": "Book Prob",
        "Simulation": "Sim Prob",
        "App": "Game Fair Prob",
    }
    prices = [f"{label} {row[key]:.1%}" for label, key in sources.items() if pd.notna(row.get(key))]
    if prices:
        st.caption(" · ".join(prices))
    if game is None or pd.isna(row["Fit Median"]):
        return
    total = row["Game Market"] == "total"
    field = WINDOW_PREFIX[row["Game Window"]] + ("Total" if total else "Spread")
    curve = _score_curve(game, field)
    line = row["Line"] if total else -row["Line"]
    title = "Total" if total else f"{game['Home']} margin"
    median = row["Fit Median"]
    numbers = [(title, f"{median:.2f}")]
    key = ":green[above] / :red[below] the dashed threshold · median (white point)"
    _draw(
        _chart(curve, line, np.nan, title, median),
        curve,
        line,
        numbers,
        key,
        "At line" if total else "At margin",
    )


def _draw(
    chart: alt.LayerChart,
    curve: fit_curve.Curve,
    line: float,
    numbers: list[tuple[str, str]],
    key: str,
    equal_label: str = "Push",
) -> None:
    """A distribution's chart over its ``numbers``, a whole line's push chance and the key."""
    st.altair_chart(chart, width="stretch")
    if float(line).is_integer():
        numbers = [*numbers, (equal_label, f"{curve.push(line):.1%}")]
    for column, (label, value) in zip(st.columns(len(numbers)), numbers, strict=True):
        column.metric(label, value)
    st.caption(key)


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
