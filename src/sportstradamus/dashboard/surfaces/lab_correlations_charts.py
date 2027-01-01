"""Chart/aggregation builders for the Lab Correlations surface (P8 Task B3)."""

import pandas as pd
import plotly.graph_objects as go

from sportstradamus.dashboard import theme
from sportstradamus.helpers import market_display_name

# Market pairs aggregated from fewer than this many (team x rank-prefix) rows
# are too thin to trust — masked out of the heatmap rather than shown.
MIN_PAIR_OBSERVATIONS = 3

# Sizes (px): a market's row, the least the figure takes, and its top and bottom margins. The
# matrix has no title, so plotly's default room for one stood empty: above, it keeps the height
# of plotly's hover toolbar, which otherwise sits on the top corner cell; under it the axis
# grows the margin to fit its own labels.
_ROW_PX = 40
_MIN_PX = 320
_TOP_PX = 32
_BOTTOM_PX = 16

# theme.DIVERGING_COLORS is light-centred (cream at rho ~ 0) for white backgrounds; on the
# app's dark surface a full grid of near-zero cells reads as a jarring bright block. Re-anchor
# the ramp's neutral at the page background so rho ~ 0 blends into the dark theme and only real
# +/- correlations pick up red/blue — the "near-neutral stays dark" the board grid gets by
# leaving those cells unpainted. Ends reuse the committed diverging tokens.
_DARK_CENTERED_DIVERGING = [
    [0.0, theme.DIVERGING_COLORS[0]],
    [0.25, theme.DIVERGING_COLORS[2]],
    [0.5, theme.BACKGROUND],
    [0.75, theme.DIVERGING_COLORS[7]],
    [1.0, theme.DIVERGING_COLORS[9]],
]


def corr_heatmap(summary: pd.DataFrame, league: str, scope: str) -> go.Figure:
    """Diverging market x market correlation heatmap for one league/scope.

    ``summary`` is a :func:`~sportstradamus.dashboard.data.load_corr_market_summary`
    frame (``market_a, market_b, rho_mean, n_teams, scope``). Pairs with
    ``n_teams < 3`` are masked (rendered as gaps, not a value) rather than
    shown — too few observations to trust. Market slugs are routed through
    :func:`~sportstradamus.helpers.market_display_name` for the axis labels.

    Empirical-vs-model rho overlay is the §6.4 follow-up — not built here.
    """
    scoped = summary.loc[summary["scope"] == scope]
    thin = scoped["n_teams"] < MIN_PAIR_OBSERVATIONS
    pivot = scoped.assign(rho_mean=scoped["rho_mean"].mask(thin)).pivot(
        index="market_b", columns="market_a", values="rho_mean"
    )
    column_labels = [market_display_name(league, slug) for slug in pivot.columns]
    row_labels = [market_display_name(league, slug) for slug in pivot.index]

    # Cells sit at their slugs and the axes print the names: Plotly places a cell by its label,
    # and each app's fantasy points both read "Fantasy Points", so one hid the other.
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.to_numpy(),
            x=list(pivot.columns),
            y=list(pivot.index),
            text=[[f"{column} vs {row}" for column in column_labels] for row in row_labels],
            colorscale=_DARK_CENTERED_DIVERGING,
            zmid=0,
            zmin=-1,
            zmax=1,
            hovertemplate="%{text}: %{z:.2f}<extra></extra>",
            colorbar={"title": "ρ"},
        )
    )
    fig.update_layout(
        xaxis={"title": "Market", "tickvals": list(pivot.columns), "ticktext": column_labels},
        yaxis={"title": "Market", "tickvals": list(pivot.index), "ticktext": row_labels},
        height=max(_MIN_PX, len(column_labels) * _ROW_PX),
        margin={"t": _TOP_PX, "b": _BOTTOM_PX},
    )
    return fig
