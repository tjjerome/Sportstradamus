"""The focus game's lines on the Games page, or the scar that stands in for them.

The panel feature-detects two things of the focus game and shows each that exists: its row of
the ``current_sim_games`` snapshot, as the simulation's read of the game (scores, win chance,
total and spread, full game and first segment), and the app's own team, matchup and game lines
(``Market Level`` not player), as offer cards. The scar (``scars.coming_scar``) stands only
while the game has neither, so it gives way by itself: to a league's simulated lines the night
its engine serves, and to the cards the night the app's lines are priced.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.columns import add_market_display, number_text
from sportstradamus.dashboard.components.game_quote import (
    render_game_quote,
    render_sleeper_selection,
)
from sportstradamus.dashboard.components.hero import kicker_stat
from sportstradamus.dashboard.components.offer_cards import render_offer_cards
from sportstradamus.dashboard.components.scars import LINES_LANE, coming_scar
from sportstradamus.dashboard.components.slip_state import add_leg
from sportstradamus.dashboard.narrative import game_date_mask
from sportstradamus.dashboard.theme import BORDER, GOLD, GRAY, GRAY_SECONDARY, team_colors
from sportstradamus.game_lines import EARLY_WINDOWS, WINDOW_PREFIX
from sportstradamus.helpers.io import SIM_GAME_KEYS

# What a league's first segment is called where it is not a half.
_FIRST_SEGMENT = {"NHL": "First period", "MLB": "First inning"}
# A tie chance under this prints as 0 %, so it is left out: a full game seldom ends level.
_TIE_SHOWN = 0.005
_SIM_NOTE = (
    "Over the game's simulated box scores: mean scores, the even-money total and the home "
    "team's spread at the mean margin."
)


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
    """The focus game's simulated lines and its lines on ``platform`` as offer cards, or the scar.

    ``sim_games`` is the ``current_sim_games`` snapshot, which holds a game by ``league``,
    ``date`` and ``game``. Add puts a line on the Games slip beside the stars. The scar shows
    the book's Total, Spread and favorite from ``strip``, the hero's
    ``narrative.context_strip`` read, which is ``None`` for a game with no context row.
    """
    # style: allow-complexity — render the snapshot, quote controls, and empty state together.
    keys = sim_games[SIM_GAME_KEYS].astype(str)
    simulated = sim_games.loc[(keys == [league, str(date), game]).all(axis=1)]
    slate = offers.loc[game_date_mask(offers, game, date) & offers["Platform"].eq(platform)]
    lines = slate.loc[slate["Market Level"].ne("player")]
    fitted = (
        forecasts.loc[
            (forecasts[SIM_GAME_KEYS].astype(str) == [league, str(date), game]).all(axis=1)
        ]
        if forecasts is not None
        else pd.DataFrame()
    )
    if not fitted.empty:
        for _, forecast in fitted.iterrows():
            _render_simulated(forecast, fitted=True)
    elif not simulated.empty:
        _render_simulated(simulated.iloc[0])
    has_market = "Game Market" in lines and lines["Game Market"].notna().any()
    has_forecast = not fitted.empty and fitted["Sim Available"].any()
    if simulated.empty and not has_forecast and (not fitted.empty or has_market):
        coming_scar("Game simulation", "No simulated scores are available for this game yet.")
    if not lines.empty:
        render_offer_cards(add_market_display(lines), add_leg=add_leg)
        render_game_quote(lines, platform)
    if platform == "Sleeper":
        _sleeper_selection(slate, fitted, simulated, league, date)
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


def _sleeper_selection(slate, fitted, simulated, league, date):
    if not fitted.empty:
        fixture = fitted.iloc[0]
        home, away = fixture["Home"], fixture["Away"]
    else:
        hosts = slate.loc[slate["Home"].eq(True)]
        if hosts.empty:
            return
        fixture = hosts.iloc[0]
        home, away = fixture["Team"], fixture["Opponent"]
    segments = pd.concat([simulated, fitted]).reindex(columns=["First Total", "F5 Total"])
    windows = ["full"] + [
        window
        for window in sorted(EARLY_WINDOWS[league])
        if segments[WINDOW_PREFIX[window] + "Total"].notna().any()
    ]
    start = fixture.get("Commence")
    render_sleeper_selection(
        home, away, str(start) if pd.notna(start) else "", league, date, windows
    )


def _render_simulated(sim: pd.Series, *, fitted: bool = False) -> None:
    """One game's snapshot row as a card: the full game, then its first segment.

    Each window reads as a scoreboard (the mean scores, the books' team totals beside the
    full game's where one quotes them), a win-chance bar, and the even-money total and the
    home team's spread at the mean margin.
    """
    first = _FIRST_SEGMENT.get(sim["League"], "First half")
    book = ""
    if pd.notna(sim.get("Book Away")):
        book = f"Books: {sim['Away']} {sim['Book Away']:.1f} · {sim['Home']} {sim['Book Home']:.1f}"
    windows = (("Game", "", book), (first, "First ", ""), ("First five innings", "F5 ", ""))
    heading = sim.get("Forecast Source", "Game forecasts") if fitted else "Simulated lines"
    with st.container(border=True):
        st.html(f'<div class="celestial-kicker">◈ {heading}</div>')
        for label, segment, quoted in windows:
            card = _window_html(sim, label, segment, quoted)
            if card:
                st.markdown(card, unsafe_allow_html=True)
        if not fitted:
            st.caption(_SIM_NOTE)


def _side_html(code: str, score, *, align: str) -> str:
    return (
        f'<div style="text-align:{align}"><div style="font-family:\'Cinzel\',serif;font-size:11px;'
        f'letter-spacing:.14em;color:{GRAY}">{html.escape(code)}</div>'
        f"<div style=\"font-family:'IBM Plex Mono',monospace;font-size:28px;font-weight:600;"
        f'line-height:1.15">{score:.1f}</div></div>'
    )


def _win_bar_html(league, home, away, home_win, tie) -> str:
    """Away, tie and home chances as one bar, each side in its team's colour."""
    away_color, home_color = team_colors(league, away)[0], team_colors(league, home)[0]
    if away_color == home_color:
        home_color = team_colors(league, home)[1]
    tie = tie if pd.notna(tie) and tie >= _TIE_SHOWN else 0.0
    away_win = 1 - home_win - tie
    mono = "font-family:'IBM Plex Mono',monospace;font-size:12px"
    tie_label = f'<span style="color:{GRAY}">Tie {tie:.0%}</span>' if tie else ""
    return (
        f'<div style="display:flex;justify-content:space-between;{mono};margin-top:10px">'
        f"<span>{html.escape(away)} {away_win:.0%}</span>{tie_label}"
        f"<span>{html.escape(home)} {home_win:.0%}</span></div>"
        f'<div style="display:flex;height:6px;border-radius:2px;overflow:hidden;'
        f'background:{BORDER};margin-top:4px">'
        f'<div style="width:{away_win:.1%};background:{away_color}"></div>'
        f'<div style="width:{tie:.1%};background:{GRAY_SECONDARY}"></div>'
        f'<div style="width:{home_win:.1%};background:{home_color}"></div></div>'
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
            f'gap:12px;margin-top:6px">{_side_html(away, away_score, align="left")}'
            f'<span style="color:{GRAY};padding-bottom:6px">@</span>'
            f"{_side_html(home, home_score, align='right')}</div>"
        )
        if quoted:
            body += f'<div style="color:{GRAY};font-size:12px;margin-top:2px">{html.escape(quoted)}</div>'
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
        body += f'<div style="display:flex;flex-wrap:wrap;gap:12px 22px;margin-top:12px">{"".join(stats)}</div>'
    if not body:
        return ""
    return (
        f'<div style="border-top:1px solid {BORDER};padding:10px 0 4px">'
        f"<div style=\"font-family:'Cinzel',serif;font-size:11px;letter-spacing:.14em;"
        f'text-transform:uppercase;color:{GOLD}">{html.escape(label)}</div>{body}</div>'
    )
