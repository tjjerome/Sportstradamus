"""Lab Diagnostics' Simulation health panel: whether the game simulation needs someone, and why.

``reflect`` judges each simulated league nightly (``simulation.health``) and keeps every night's
checks; each weekly refit records the settings its fits chose. ``render_sim_health`` draws, for
the league the sport switch names and every simulated league under All, tonight's worst verdict
as a banner naming each check at it, then three tabs: tonight's checks, each market's posted
bias night by night and each setting refit by refit.
"""

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from sportstradamus.dashboard import theme
from sportstradamus.dashboard.columns import market_titles
from sportstradamus.dashboard.components.grid import render_themed_grid
from sportstradamus.dashboard.components.hero import empty_mark, legend_mark, reading, section
from sportstradamus.dashboard.data import format_ts, load_sim_fits, load_sim_health, sport_filtered
from sportstradamus.dashboard.viewport import is_mobile

# reflect checks every league nightly, so a league's newest check this old means one was missed.
_STALE_HOURS = 36
# Each status as the page words it, worst first. Waiting (too few rows to judge) and info (never
# judged) are no verdicts: they follow them and never lower the banner.
_STATUSES = {
    "developer": "Needs a developer",
    "watch": "Watch",
    "ok": "OK",
    "waiting": "Waiting",
    "info": "Info",
}
# The banner's alert and icon, by tonight's worst verdict.
_BANNERS = {
    "developer": (st.error, ":material/error:"),
    "watch": (st.warning, ":material/visibility:"),
    "ok": (st.success, ":material/check_circle:"),
}
# What markdown would read as markup: a failure's sentence quotes its exception's message.
_MARKDOWN = re.compile(r"([\\`*_\[\]<>#$~|])")
_RAILS = {_STATUSES["developer"]: theme.RED, _STATUSES["watch"]: theme.ORANGE}
_HELP = {
    "Status": "Each league's newest check, worst first. Waiting has too few rows to judge yet; "
    "Info is shown and never judged.",
    "Value": "What the check measured. A drift value is signed and its limit bounds its size.",
    "z": "A drift value's standard errors from 0: past its limit, it counts only where this is "
    "large too.",
    "Rows": "The rows behind the value: lines, games, offers or refits, by check.",
}
# A point's colour and shape: on a bias trend by that night's status, on a setting by whether
# that refit's search ran to an end of its range.
_NIGHT_MARKS = {
    "developer": (theme.RED, "diamond"),
    "watch": (theme.ORANGE, "triangle-up"),
    "ok": (theme.GREEN, "circle"),
    "waiting": (theme.GRAY, "circle-open"),
}
_REFIT_MARKS = {False: (theme.GRAY, "circle"), True: (theme.ORANGE, "diamond")}
# Each plotly marker as the legend beside a chart draws it.
_GLYPHS = {"diamond": "◆", "triangle-up": "▲", "circle": "●", "circle-open": "○"}
# The checks table's height (px): the alarms and the first of the rest, then it scrolls.
_TABLE_PX = 440
# Its columns' widths (px), shared out in these proportions: words past one run onto more lines.
_COLUMN_PX = {
    "Status": 112,
    "Check": 210,
    "Value": 92,
    "Limit": 90,
    "z": 60,
    "Rows": 84,
    "Detail": 390,
}
# On a phone the seven leave a word no room, so the table keeps these three, at these widths: a
# drift check's sentence states its value against its limit.
_PHONE_COLUMN_PX = {"Status": 110, "Check": 110, "Detail": 170}
# How far a date axis reaches back from its newest point, and past it. Over a shorter span plotly
# ticks by the hour, and every tick reads as the same day; with no room past it, a point on an
# axis widened that way is drawn half off the edge.
_DATES_BACK = pd.Timedelta(days=6)
_DATES_PAST = pd.Timedelta(days=1)
# Panel charts: panels across; in px, a panel's plot height, the room between two rows for one's
# dates and the next's titles, a point, and the figure's margins; the gap across as a share.
_PANEL_COLUMNS = 4
_PANEL_PX = 120
_PANEL_GAP_PX = 64
_DOT_PX = 9
_TOP_PX = 32
_BOTTOM_PX = 32
_PANEL_SPACING = 0.05
_TITLE_PT = 12
# Cached settings figures kept: one per sport switch value.
_FIGURE_CACHE_ENTRIES = 6


def render_sim_health() -> None:
    """Draw the game simulation's health, for the league the sport switch names.

    A league's tonight is its newest check. Above the tabs stand tonight's worst verdict, as a
    banner naming each check at it, and a warning for a league whose newest check is over
    ``_STALE_HOURS`` old.
    """
    section(
        "Simulation health",
        hint="Whether the game simulation needs someone: tonight's worst verdict, each market's "
        "posted bias night by night, and each setting refit by refit.",
    )
    checks = load_sim_health()
    if checks.empty:
        empty_mark("No simulation health check yet: reflect writes one nightly.")
        return
    simulated = ", ".join(sorted(checks["league"].unique()))
    checks = sport_filtered(checks)
    if checks.empty:
        empty_mark(
            f"{st.session_state['sport']} has no game simulation: the checks cover {simulated}."
        )
        return
    newest = checks.groupby("league")["checked_at"].transform("max")
    tonight = checks[checks["checked_at"] == newest]
    _banner(tonight)
    _warn_stale(tonight)

    table, trend, settings = st.tabs(["Tonight's checks", "Posted bias", "Settings by refit"])
    with table:
        _checks_grid(tonight)
    with trend:
        _bias_trend(checks[checks["check"] == "posted bias"])
    with settings:
        _setting_history(sport_filtered(load_sim_fits()))


def _banner(tonight: pd.DataFrame) -> None:
    """Tonight's worst verdict in its colour and words, each check at it named below."""
    found = set(tonight["status"])
    worst = next((status for status in ("developer", "watch") if status in found), "ok")
    if worst == "ok":
        body = f"**{_STATUSES[worst]}**: nothing needs you."
    else:
        named = [_named(row) for row in tonight[tonight["status"] == worst].itertuples()]
        body = "\n".join([f"**{_STATUSES[worst]}**", "", *named])
    alert, icon = _BANNERS[worst]
    alert(body, icon=icon)


def _named(row) -> str:
    """A check as the banner lists it: its name and its sentence, which follows its value
    against its limit for a plumbing check that holds one (a drift sentence says both).

    ``row`` is a row of the checks as ``itertuples`` yields it.
    """
    against = ""
    if row.family == "plumbing" and not np.isnan(row.value):
        against = f"{row.value:.3g} against a limit of {row.limit:g}. "
    return f"- **{_as_text(_check_name(row))}**: {against}{_as_text(row.detail)}"


def _check_name(row) -> str:
    """A check as the page names it: its league, its name and, where it has one, its scope.

    ``row`` is a row of the checks as ``itertuples`` yields it.
    """
    scope = f" ({row.scope})" if row.scope else ""
    return f"{row.league} · {row.check}{scope}"


def _as_text(message: str) -> str:
    """``message`` on one line, with nothing markdown would read as markup."""
    return _MARKDOWN.sub(r"\\\1", " ".join(message.split()))


def _warn_stale(tonight: pd.DataFrame) -> None:
    """One warning naming each league whose newest check is over ``_STALE_HOURS`` old."""
    checked = tonight.groupby("league")["checked_at"].max()
    cutoff = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(hours=_STALE_HOURS)
    stale = [
        f"{league} {format_ts(f'{at.isoformat()}Z')}"
        for league, at in checked[checked < cutoff].items()
    ]
    if stale:
        st.warning(
            f"Newest check more than {_STALE_HOURS} hours ago, so reflect has stopped or failed "
            f"({'; '.join(stale)}).",
            icon=":material/schedule:",
        )


def _checks_grid(tonight: pd.DataFrame) -> None:
    rows = tonight.sort_values(
        "status", key=lambda status: status.map(list(_STATUSES).index), kind="stable"
    )
    table = pd.DataFrame(
        {
            "Status": rows["status"].map(_STATUSES),
            "Check": [_check_name(row) for row in rows.itertuples()],
            "Value": rows["value"].round(3),
            "Limit": rows["limit"],
            "z": rows["z"].round(1),
            "Rows": rows["n"],
            "Detail": rows["detail"],
        }
    )
    widths = _PHONE_COLUMN_PX if is_mobile() else _COLUMN_PX
    render_themed_grid(
        table[list(widths)],
        numeric_cols=["Value", "Limit", "z", "Rows"],
        dash_cols=["Value", "Limit", "z"],
        header_help=_HELP,
        col_widths=widths,
        rail_col="Status",
        rail_colors=_RAILS,
        height=_TABLE_PX,
        key="sim_health_checks",
    )


def _bias_trend(bias: pd.DataFrame) -> None:
    """Each market's posted bias night by night between its limits, tonight's worst first."""
    if bias.empty:
        empty_mark("No posted line has been replayed yet.")
        return
    reading(
        "Each market's simulated over chance less how often its posted lines went over, between "
        "its limits (dashed).",
        "".join(
            legend_mark(_GLYPHS[shape], color, _STATUSES[status])
            for status, (color, shape) in _NIGHT_MARKS.items()
        ),
    )
    nights = dict(iter(bias.sort_values("checked_at").groupby(["league", "scope"])))
    latest = pd.DataFrame([market.iloc[-1] for market in nights.values()])
    latest = latest.assign(rank=latest["status"].map(list(_STATUSES).index))
    latest = latest.sort_values(["rank", "n"], ascending=[True, False])
    several = latest["league"].nunique() > 1
    titles = {
        (league, market): f"{league} {title}" if several else title
        for league, markets in latest.groupby("league")["scope"]
        for market, title in zip(markets, market_titles(league, list(markets)), strict=True)
    }
    keys = list(zip(latest["league"], latest["scope"], strict=True))
    fig, cells = _panels([titles[key] for key in keys], bias["checked_at"].max(), shared_y=True)
    # One layout write for every limit line: add_hline per panel re-walks the whole subplot
    # grid each call, seconds over a few dozen panels.
    limits = []
    for key, (row, col) in zip(keys, cells, strict=True):
        market = nights[key]
        hover = [
            f"{titles[key]}, {night.checked_at:%b %-d}: {night.value:+.3f} over {night.n:,} "
            f"lines<br>{_STATUSES[night.status]}"
            for night in market.itertuples()
        ]
        marks = [_NIGHT_MARKS[status] for status in market["status"]]
        fig.add_trace(
            _series(market["checked_at"], market["value"], marks, hover), row=row, col=col
        )
        limit = market["limit"].iloc[-1]
        axes = fig.get_subplot(row, col)
        limits += [
            {
                "type": "line",
                "xref": f"{axes.xaxis.plotly_name.replace('axis', '')} domain",
                "x0": 0,
                "x1": 1,
                "yref": axes.yaxis.plotly_name.replace("axis", ""),
                "y0": bound,
                "y1": bound,
                "line": {"dash": "dash", "color": theme.ORANGE},
            }
            for bound in (-limit, limit)
        ]
    fig.update_layout(shapes=limits)
    fig.update_yaxes(tickformat="+.2f")
    st.plotly_chart(fig, key="sim_health_bias")


def _setting_history(fits: pd.DataFrame) -> None:
    """Each setting's value refit by refit, those the last left at an end of their range first."""
    if fits.empty:
        empty_mark("No refit has recorded its settings yet.")
        return
    reading(
        "Each setting the weekly refit chose, refit by refit.",
        legend_mark(
            _GLYPHS[_REFIT_MARKS[True][1]],
            _REFIT_MARKS[True][0],
            "Its search ran to an end of its range",
        ),
    )
    st.plotly_chart(_settings_figure(fits), key="sim_health_settings")


# Cached on the refit log: a grid of a few dozen panels takes seconds to lay out, and the log
# changes once a week.
@st.cache_data(max_entries=_FIGURE_CACHE_ENTRIES, show_spinner=False)
def _settings_figure(fits: pd.DataFrame) -> go.Figure:
    keys = ["league", "setting", "group"]
    refits = dict(iter(fits.sort_values("time").groupby(keys)))
    # In the order the refit writes them, those it last left at an end moved to the front.
    latest = fits.sort_values("time").drop_duplicates(keys, keep="last").sort_index()
    latest = latest.sort_values("at_bound", ascending=False, kind="stable")
    several = latest["league"].nunique() > 1
    titles = []
    for last in latest.itertuples():
        title = f"{last.setting} · {last.group}" if last.group else last.setting
        title = f"{last.league} {title}" if several else title
        titles.append(f"{title} (at an end)" if last.at_bound else title)
    fig, cells = _panels(titles, fits["time"].max(), shared_y=False)
    for title, key, (row, col) in zip(
        titles, latest[keys].itertuples(index=False), cells, strict=True
    ):
        setting = refits[tuple(key)]
        hover = [
            f"{title}: {refit.value:.4g}<br>refit {refit.time:%b %-d}, games through "
            f"{refit.through}, code {refit.git_sha}"
            + ("<br>at an end of its range" if refit.at_bound else "")
            for refit in setting.itertuples()
        ]
        marks = [_REFIT_MARKS[at_bound] for at_bound in setting["at_bound"]]
        fig.add_trace(_series(setting["time"], setting["value"], marks, hover), row=row, col=col)
    return fig


def _series(
    times: pd.Series, values: pd.Series, marks: list[tuple[str, str]], hover: list[str]
) -> go.Scatter:
    """One panel's values over time, each point in the colour and shape ``marks`` gives it."""
    colours, shapes = zip(*marks, strict=True)
    return go.Scatter(
        x=times,
        y=values,
        mode="lines+markers",
        line={"color": theme.GRAY, "width": 1},
        marker={"color": colours, "symbol": shapes, "size": _DOT_PX},
        text=hover,
        hovertemplate="%{text}<extra></extra>",
    )


def _panels(
    titles: list[str], newest: pd.Timestamp, *, shared_y: bool
) -> tuple[go.Figure, list[tuple[int, int]]]:
    """An empty figure of a panel under each title, ``_PANEL_COLUMNS`` across, and each panel's
    ``(row, column)``. Every panel's dates cover ``_DATES_BACK`` before ``newest`` and
    ``_DATES_PAST`` after it.
    """
    columns = min(_PANEL_COLUMNS, len(titles))
    cells = [(place // columns + 1, place % columns + 1) for place in range(len(titles))]
    rows = cells[-1][0]
    plot_px = rows * _PANEL_PX + (rows - 1) * _PANEL_GAP_PX
    fig = make_subplots(
        rows=rows,
        cols=columns,
        specs=[
            [{} if (row, col) in cells else None for col in range(1, columns + 1)]
            for row in range(1, rows + 1)
        ],
        subplot_titles=titles,
        shared_yaxes="all" if shared_y else False,
        horizontal_spacing=_PANEL_SPACING,
        vertical_spacing=_PANEL_GAP_PX / plot_px if rows > 1 else 0,
    )
    fig.update_annotations(font_size=_TITLE_PT)
    fig.update_xaxes(
        tickformat="%b %-d",
        nticks=4,
        autorangeoptions={"include": [newest - _DATES_BACK, newest + _DATES_PAST]},
    )
    fig.update_layout(
        height=plot_px + _TOP_PX + _BOTTOM_PX,
        margin={"t": _TOP_PX, "b": _BOTTOM_PX},
        showlegend=False,
    )
    return fig, cells
