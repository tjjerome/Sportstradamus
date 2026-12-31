"""The focus game's lines on the Games page, or the scar that stands in for them.

The panel shows the focus game's forecast, or its row of the ``current_sim_games`` snapshot, as
the simulation's read of the game (scores, win chance, total and spread, full game and first
segment). The app's own team, matchup and game lines are stars on the constellation, not cards
here. A game with game-market lines but no simulated scores shows the "Game simulation" scar;
one with neither lines nor scores shows the "Game lines" scar (``scars.coming_scar``), which
gives way by itself the night a league's engine serves or its app's lines are priced.
"""

from __future__ import annotations

import html
import math

import pandas as pd
import streamlit as st
from plotly.colors import hex_to_rgb

from sportstradamus.dashboard.columns import number_text
from sportstradamus.dashboard.components.hero import kicker_stat
from sportstradamus.dashboard.components.scars import LINES_LANE, coming_scar
from sportstradamus.dashboard.narrative import game_mask
from sportstradamus.dashboard.theme import (
    BORDER,
    GOLD,
    GRAY,
    GRAY_SECONDARY,
    TEXT,
    team_colors,
)
from sportstradamus.helpers.io import SIM_GAME_KEYS

# What a league's first segment is called where it is not a half.
_FIRST_SEGMENT = {"NHL": "First period", "MLB": "First inning"}
# A tie chance under this prints as 0 %, so it is left out: a full game seldom ends level.
_TIE_SHOWN = 0.005
# Two team primaries closer than this in RGB read as one colour side by side: Atlanta's and
# Chicago's reds are 45 apart, Boston's and Milwaukee's greens 56.
_CLOSE_COLORS = 60


def render_game_lines(
    offers: pd.DataFrame,
    sim_games: pd.DataFrame,
    strip: dict | None,
    *,
    platform: str,
    league: str,
    game: str,
    date: str,
    forecasts: pd.DataFrame | None = None,
) -> None:
    """The focus game's simulated lines, or the scar.

    ``sim_games`` is the ``current_sim_games`` snapshot, which holds a game by ``league``,
    ``date`` and ``game``; ``offers`` on ``platform`` say whether the game has lines. The scar
    shows the book's Total, Spread and favorite from ``strip``, the hero's
    ``narrative.context_strip`` read, which is ``None`` for a game with no context row.
    """
    # style: allow-complexity — the forecast or snapshot cards and both scars' conditions together.
    keys = sim_games[SIM_GAME_KEYS].astype(str)
    simulated = sim_games.loc[(keys == [league, str(date), game]).all(axis=1)]
    slate = offers.loc[game_mask(offers, league, game, date) & offers["Platform"].eq(platform)]
    lines = slate.loc[slate["Market Level"].ne("player")]
    fitted = (
        forecasts.loc[
            (forecasts[SIM_GAME_KEYS].astype(str) == [league, str(date), game]).all(axis=1)
        ]
        if forecasts is not None
        else pd.DataFrame()
    )
    if not fitted.empty:
        for n, (_, forecast) in enumerate(fitted.iterrows()):
            _render_simulated(forecast, f"game_forecast_{n}", fitted=True)
    elif not simulated.empty:
        _render_simulated(simulated.iloc[0], "game_forecast_sim")
    has_market = "Game Market" in lines and lines["Game Market"].notna().any()
    has_forecast = not fitted.empty and fitted["Sim Available"].any()
    if simulated.empty and not has_forecast and (not fitted.empty or has_market):
        coming_scar("Game simulation", "No simulated scores are available for this game yet.")
    if not (simulated.empty and fitted.empty and lines.empty):
        return
    facts = ""
    if strip:
        facts = (
            f"Total `{number_text(strip['game_total'], '.1f')}` · "
            f"Spread `{number_text(strip['spread'], '.1f')}` · "
            f"Favorite `{strip['fav_team'] or '—'}`"
        )
    coming_scar("Game lines", LINES_LANE, facts)


def _render_simulated(sim: pd.Series, key: str, *, fitted: bool = False) -> None:
    """One game's snapshot row as a card: the full game, then its first segment.

    Each window reads as a scoreboard (the mean scores, the books' team totals beside the
    full game's where one quotes them), a win-chance bar, and the even-money total and the
    home team's spread at the mean margin. ``key`` starts ``game_forecast``, the class the
    theme gives an opaque ground: the starfield is never behind a stat grid (DESIGN §3).
    """
    first = _FIRST_SEGMENT.get(sim["League"], "First half")
    book = ""
    if pd.notna(sim.get("Book Away")):
        book = f"Books: {sim['Away']} {sim['Book Away']:.1f} · {sim['Home']} {sim['Book Home']:.1f}"
    windows = (("Game", "", book), (first, "First ", ""), ("First five innings", "F5 ", ""))
    heading = sim.get("Forecast Source", "Game forecasts") if fitted else "Simulated lines"
    with st.container(border=True, key=key):
        st.html(f'<div class="celestial-kicker">◈ {heading}</div>')
        for label, segment, quoted in windows:
            card = _window_html(sim, label, segment, quoted)
            if card:
                st.markdown(card, unsafe_allow_html=True)


def _side_html(code: str, score, *, align: str) -> str:
    return (
        f'<div style="text-align:{align}"><div style="font-family:\'Cinzel\',serif;font-size:11px;'
        f'letter-spacing:.14em;color:{GRAY}">{html.escape(code)}</div>'
        f"<div style=\"font-family:'IBM Plex Mono',monospace;font-size:28px;font-weight:600;"
        f'line-height:1.15">{score:.1f}</div></div>'
    )


def _win_bar_html(league, home, away, home_win, tie) -> str:
    """Away, tie and home chances as a bar of parted sides, each in its team's colour.

    Where the two teams' colours are close the away side takes the text token's neutral, so
    two reds do not read as one bar.
    """
    away_color, home_color = team_colors(league, away)[0], team_colors(league, home)[0]
    if math.dist(hex_to_rgb(away_color), hex_to_rgb(home_color)) < _CLOSE_COLORS:
        away_color = TEXT
    tie = tie if pd.notna(tie) and tie >= _TIE_SHOWN else 0.0
    away_win = 1 - home_win - tie
    mono = "font-family:'IBM Plex Mono',monospace;font-size:12px"
    tie_label = f'<span style="color:{GRAY}">Tie {tie:.0%}</span>' if tie else ""
    sides = "".join(
        f'<div style="flex:{share:.3f};background:{color}"></div>'
        for share, color in ((away_win, away_color), (tie, GRAY_SECONDARY), (home_win, home_color))
        if share
    )
    return (
        f'<div style="display:flex;justify-content:space-between;{mono};margin-top:12px">'
        f"<span>{html.escape(away)} {away_win:.0%}</span>{tie_label}"
        f"<span>{html.escape(home)} {home_win:.0%}</span></div>"
        f'<div style="display:flex;gap:4px;height:6px;margin-top:4px">{sides}</div>'
    )


def _window_html(sim, label, segment, quoted) -> str:
    """One window's scoreboard card, or ``""`` where the snapshot holds nothing for it."""
    home_score, away_score, total, home_win, spread, tie = (
        sim.get(f"{segment}{column}")
        for column in ("Home Score", "Away Score", "Total", "Home Win", "Spread", "Tie")
    )
    home, away, league = sim["Home"], sim["Away"], sim["League"]
    if pd.isna(spread) and pd.notna(home_score):
        spread = away_score - home_score
    body = ""
    if pd.notna(home_score):
        body += (
            '<div style="display:flex;justify-content:space-between;align-items:flex-end;'
            f'gap:12px;margin-top:8px">{_side_html(away, away_score, align="left")}'
            f'<span style="color:{GRAY};padding-bottom:4px">@</span>'
            f"{_side_html(home, home_score, align='right')}</div>"
        )
        if quoted:
            body += f'<div style="color:{GRAY};font-size:12px;margin-top:4px">{html.escape(quoted)}</div>'
    if pd.notna(home_win):
        body += _win_bar_html(league, home, away, home_win, tie)
    stats = [
        kicker_stat(name, value)
        for name, value in (
            ("Total", None if pd.isna(total) else f"{total:.1f}"),
            ("Spread", None if pd.isna(spread) else f"{home} {spread:+.1f}"),
        )
        if value
    ]
    if stats:
        body += f'<div style="display:flex;flex-wrap:wrap;gap:12px 24px;margin-top:12px">{"".join(stats)}</div>'
    if not body:
        return ""
    return (
        f'<div style="border-top:1px solid {BORDER};padding:12px 0 4px">'
        f"<div style=\"font-family:'Cinzel',serif;font-size:11px;letter-spacing:.14em;"
        f'text-transform:uppercase;color:{GOLD}">{html.escape(label)}</div>{body}</div>'
    )
