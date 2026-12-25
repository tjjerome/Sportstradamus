"""Lab Diagnostics' Pillars section: each pillar's price read against the app's.

``blend.pillar_scores`` grades the books' consensus, the model, the game simulation and the EV
fit (the board's Win %) on the EV fit's settled window, and reflect writes its scores and
calibration bins each night. ``render_pillar_diagnostics`` draws them in four tabs for the
league the sport switch names, every league pooled under All.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from sportstradamus.blend.live_fit import FIT_WINDOW_DAYS
from sportstradamus.dashboard import theme
from sportstradamus.dashboard.columns import market_titles
from sportstradamus.dashboard.components.hero import empty_mark, reading, section
from sportstradamus.dashboard.data import load_pillar_calibration, load_pillar_scores

_WINDOW = f"EV fit's last {FIT_WINDOW_DAYS} days of settled posted offers"
# Each pillar's row on a chart, top to bottom.
_PLACE = {pillar: place for place, pillar in enumerate(theme.PILLAR_COLORS)}
_GAINS = {"brier": "Brier gain on the app's price", "log_loss": "Log-loss gain on the app's price"}
# Chart sizes (px): a score's marker; a pillar's row on the gain and bias charts (two lines of
# label) and in a market's panel (one); the room above a chart for its zero line's name or first
# titles and below it for its x axis; between two markets' panels; and the reliability chart.
_DOT_PX = 10
_ROW_PX = 36
_MARKET_ROW_PX = 20
_TOP_PX = 32
_BOTTOM_PX = 64
_MARKET_GAP_PX = 64
_RELIABILITY_PX = 440
_MAE_TITLE = "Mean absolute error, the line's in gray"
# A calibration bin's bubble grows in area with its legs: the biggest bin is this wide (px),
# and a bin of a few legs stays visible at the floor.
_BIN_MAX_PX = 26
_BIN_MIN_PX = 4


def render_pillar_diagnostics() -> None:
    """Draw the nightly pillar scores in four tabs, for the league the sport switch names.

    Against the app and Head-to-head show each pillar's Brier and log-loss gain on the app's
    price, on the rows it priced and on the rows every pillar priced; Calibration shows its
    binned chances beside their hit rates, and its bias; Mean error its mean's error per market.
    """
    section(
        "Pillars",
        hint="Each pillar's price read against the app's: the books' consensus, the model, the "
        "game simulation and the EV fit (the board's Win %).",
    )
    scores = load_pillar_scores()
    if scores.empty:
        empty_mark("No pillar scores yet: reflect has not written them.")
        return
    sport = st.session_state.get("sport", "All")
    league = "all" if sport == "All" else sport
    scores = scores.loc[scores["league"] == league]
    if scores.empty:
        empty_mark(f"No pillar scores for {sport}: none of its offers is in the {_WINDOW}.")
        return
    scope = "Every league" if league == "all" else league
    priced = scores.loc[scores["rows"] == "priced"]
    common = scores.loc[scores["rows"].eq("common") & scores["metric"].isin(list(_GAINS))]
    bins = load_pillar_calibration()

    against, calibration, head_to_head, mean_error = st.tabs(
        ["Against the app", "Calibration", "Head-to-head", "Mean error"]
    )
    with against:
        reading(
            f"{scope}: each pillar on the rows it priced in the {_WINDOW}. A dot is the app's "
            "Brier score or log loss less the pillar's, so right of zero beats the app's price; "
            "its bar is the 95% range over resampled game dates."
        )
        st.plotly_chart(_dots(priced, _GAINS, "App"), key="pillars_against")
    with calibration:
        reading(
            f"{scope}: each pillar's chances on the rows it priced in the {_WINDOW}, in tenths, "
            "beside how often those sides hit; on the diagonal a chance is its hit rate. Below, "
            "its bias, its mean chance less its hit rate: right of zero reads high."
        )
        st.plotly_chart(_reliability(bins.loc[bins["league"] == league]), key="pillars_reliability")
        st.plotly_chart(
            _dots(priced, {"bias": "Bias: mean chance less hit rate"}, "Calibrated"),
            key="pillars_bias",
        )
    with head_to_head:
        if common.empty:
            empty_mark(
                f"{scope}: no offer in the {_WINDOW} was priced by all four pillars, so there is "
                "no head-to-head yet."
            )
        else:
            reading(
                f"{scope}: the gains on the {common['n_legs'].max():,} legs every pillar priced "
                f"in the {_WINDOW}, so all four are read on one population. Right of zero beats "
                "the app's price."
            )
            st.plotly_chart(_dots(common, _GAINS, "App"), key="pillars_head_to_head")
    with mean_error:
        reading(
            f"{scope}: each pillar's mean of the stat on the rows it priced in the {_WINDOW}, "
            "by market. Left, its mean less the result with the 95% range: right of zero runs "
            "high. Right, its mean absolute error beside the line's (gray) on the same rows."
        )
        st.plotly_chart(
            _mean_error(priced.loc[priced["metric"] == "mean_error"], league),
            key="pillars_mean_error",
        )


def _dot(cell, place: int, hover: str) -> go.Scatter:
    """A score cell as a dot in its pillar's colour on row ``place``, whiskers to its 95% bounds.

    ``cell`` is a row of the scores as ``itertuples`` yields it.
    """
    color = theme.PILLAR_COLORS[cell.pillar]
    return go.Scatter(
        x=[cell.estimate],
        y=[place],
        name=cell.pillar,
        mode="markers",
        marker={"color": color, "size": _DOT_PX},
        error_x={
            "type": "data",
            "symmetric": False,
            "array": [cell.hi - cell.estimate],
            "arrayminus": [cell.estimate - cell.lo],
            "color": color,
        },
        hovertemplate=f"{hover}<extra></extra>",
    )


def _dots(cells: pd.DataFrame, panels: dict[str, str], zero: str) -> go.Figure:
    """Each pillar's estimate of each metric in ``panels`` (its axis title) beside a zero line.

    The zero line is named ``zero`` above the plot, clear of the pillars near it. A pillar's
    row names its legs and coverage on the first panel's metric; a pillar with no cell keeps
    its row, empty.
    """
    fig = make_subplots(rows=1, cols=len(panels), shared_yaxes=True)
    for col, (metric, title) in enumerate(panels.items(), start=1):
        for cell in cells.loc[cells["metric"] == metric].itertuples():
            hover = (
                f"{cell.pillar}: {cell.estimate:+.4f}<br>95%: {cell.lo:+.4f} to {cell.hi:+.4f}"
                f"<br>pillar {cell.score:.4f}, app {cell.app_score:.4f}"
            )
            fig.add_trace(_dot(cell, _PLACE[cell.pillar], hover), row=1, col=col)
        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color=theme.GRAY,
            annotation_text=zero,
            annotation_position="top",
            row=1,
            col=col,
        )
        fig.update_xaxes(title_text=title, row=1, col=col)
    first = cells.loc[cells["metric"] == next(iter(panels))].set_index("pillar")
    labels = [
        f"{pillar}<br>{first.at[pillar, 'n_legs']:,} legs · {first.at[pillar, 'coverage']:.1%}"
        if pillar in first.index
        else f"{pillar}<br>no legs"
        for pillar in _PLACE
    ]
    fig.update_yaxes(
        tickvals=list(_PLACE.values()), ticktext=labels, range=[len(_PLACE) - 0.5, -0.5]
    )
    fig.update_layout(
        height=_ROW_PX * len(_PLACE) + _TOP_PX + _BOTTOM_PX,
        margin={"t": _TOP_PX, "b": _BOTTOM_PX},
        showlegend=False,
    )
    return fig


def _reliability(bins: pd.DataFrame) -> go.Figure:
    """Each pillar's binned chances against how often their sides hit, beside the diagonal."""
    fig = go.Figure(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line={"dash": "dash", "color": theme.GRAY},
            hoverinfo="skip",
        )
    )
    sizeref = 2 * bins["n_legs"].max() / _BIN_MAX_PX**2
    for pillar, part in bins.groupby("pillar"):
        color = theme.PILLAR_COLORS[pillar]
        fig.add_trace(
            go.Scatter(
                x=part["said"],
                y=part["hit"],
                name=pillar,
                legendrank=_PLACE[pillar],
                mode="lines+markers",
                line={"color": color},
                marker={
                    "color": color,
                    "size": part["n_legs"],
                    "sizemode": "area",
                    "sizeref": sizeref,
                    "sizemin": _BIN_MIN_PX,
                },
                text=[
                    f"{lo:.1f}–{hi:.1f}"
                    for lo, hi in zip(part["bin_lo"], part["bin_hi"], strict=True)
                ],
                customdata=part["n_legs"],
                hovertemplate=(
                    f"{pillar}, chances %{{text}}<br>said %{{x:.3f}}, hit %{{y:.3f}}"
                    "<br>%{customdata:,} legs<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        xaxis_title="The pillar's chance of the side",
        yaxis_title="How often the side hit",
        height=_RELIABILITY_PX,
        margin={"t": _TOP_PX},
    )
    return fig


def _mean_error(cells: pd.DataFrame, league: str) -> go.Figure:
    """Per market, each pillar's mean error and its interval, and its MAE beside the line's.

    Every market pooled leads, then the markets by their best-priced pillar's legs, each titled
    by ``columns.market_titles``. A market's error is in its own units, so each has its own
    axes.
    """
    legs = cells.groupby("market")["n_legs"].max()
    markets = sorted(legs.index, key=lambda market: (market != "all", -legs[market], market))
    titles = [
        "All markets" if market == "all" else title
        for market, title in zip(markets, market_titles(league, markets), strict=True)
    ]
    # The right column's title heads its first panel alone.
    right = [_MAE_TITLE, *[""] * (len(markets) - 1)]
    # A pillar with no mean in the league takes no row: one empty on every market is noise.
    priced = set(cells["pillar"])
    places = {pillar: place for place, pillar in enumerate(p for p in _PLACE if p in priced)}
    plot_px = len(markets) * _MARKET_ROW_PX * len(places) + (len(markets) - 1) * _MARKET_GAP_PX
    fig = make_subplots(
        rows=len(markets),
        cols=2,
        shared_yaxes=True,
        subplot_titles=[text for pair in zip(titles, right, strict=True) for text in pair],
        # A lone market has no gap, and its short panel would ask plotly for a spacing over 1.
        vertical_spacing=_MARKET_GAP_PX / plot_px if len(markets) > 1 else 0,
    )
    for row, (market, title) in enumerate(zip(markets, titles, strict=True), start=1):
        for cell in cells.loc[cells["market"] == market].itertuples():
            hover = (
                f"{cell.pillar}, {title}: {cell.estimate:+.3f}<br>95%: {cell.lo:+.3f} to "
                f"{cell.hi:+.3f}<br>{cell.n_legs:,} legs"
            )
            fig.add_trace(_dot(cell, places[cell.pillar], hover), row=row, col=1)
            fig.add_trace(
                go.Scatter(
                    x=[cell.app_score, cell.score],
                    y=[places[cell.pillar]] * 2,
                    mode="lines+markers",
                    line={"color": theme.BORDER},
                    marker={
                        "color": [theme.GRAY, theme.PILLAR_COLORS[cell.pillar]],
                        "symbol": ["line-ns-open", "circle"],
                        "size": _DOT_PX,
                    },
                    hovertemplate=(
                        f"{cell.pillar}, {title}: MAE {cell.score:.3f}, "
                        f"the line's {cell.app_score:.3f}<extra></extra>"
                    ),
                ),
                row=row,
                col=2,
            )
        fig.add_vline(x=0, line_dash="dash", line_color=theme.GRAY, row=row, col=1)
    fig.update_yaxes(
        tickvals=list(places.values()), ticktext=list(places), range=[len(places) - 0.5, -0.5]
    )
    fig.update_layout(
        height=plot_px + _TOP_PX + _BOTTOM_PX,
        margin={"t": _TOP_PX, "b": _BOTTOM_PX},
        showlegend=False,
    )
    return fig
