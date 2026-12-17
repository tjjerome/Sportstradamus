"""The focus game's lines on the Games page, or the scar that stands in for them.

The panel feature-detects two things of the focus game and shows each that exists: its row of
the ``current_sim_games`` snapshot, as the simulation's read of the game (scores, win chance,
total and spread, full game and first segment), and the app's own team, matchup and game lines
(``Market Level`` not player), as offer cards. The scar (``scars.coming_scar``) stands only
while the game has neither, so it gives way by itself: to a league's simulated lines the night
its engine serves, and to the cards the night the app's lines are priced.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.columns import add_market_display, number_text
from sportstradamus.dashboard.components.game_quote import (
    render_game_quote,
    render_sleeper_selection,
)
from sportstradamus.dashboard.components.offer_cards import render_offer_cards
from sportstradamus.dashboard.components.scars import LINES_LANE, coming_scar
from sportstradamus.dashboard.components.slip_state import add_leg
from sportstradamus.dashboard.narrative import game_date_mask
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
    """One game's snapshot row as two lines: the full game, then its first segment.

    The full game's mean scores stand beside the books' team totals its simulated games were
    weighed to, where a book quotes it. The spread is the home team's, as a matchup line reads.
    """
    away, home = sim["Away"], sim["Home"]
    book = ""
    if pd.notna(sim.get("Book Away")):
        book = f" (book `{sim['Book Away']:.1f}` @ `{sim['Book Home']:.1f}`)"
    first = _FIRST_SEGMENT.get(sim["League"], "First half")
    with st.container(border=True):
        heading = sim.get("Forecast Source", "Game forecasts") if fitted else "Simulated lines"
        st.html(f'<div class="celestial-kicker">◈ {heading}</div>')
        windows = (("Game", "", book), (first, "First ", ""), ("First five innings", "F5 ", ""))
        for label, segment, quoted in windows:
            fields = _window_readout(sim, home, away, segment, quoted)
            if fields:
                st.markdown(" · ".join([f"**{label}**", *fields]))
        if not fitted:
            st.caption(_SIM_NOTE)


def _window_readout(sim, home, away, segment, quoted):
    home_score, away_score, total, home_win, spread, tie = (
        sim.get(f"{segment}{column}")
        for column in ("Home Score", "Away Score", "Total", "Home Win", "Spread", "Tie")
    )
    fields = []
    if pd.notna(home_score):
        fields.append(f"{away} `{away_score:.1f}` @ {home} `{home_score:.1f}`{quoted}")
        if pd.isna(spread):
            spread = away_score - home_score
    if pd.notna(home_win):
        fields.append(f"{home} win `{home_win:.0%}`")
    if pd.notna(tie) and tie >= _TIE_SHOWN:
        fields.append(f"Tie `{tie:.0%}`")
    if pd.notna(total):
        fields.append(f"Total `{total:.1f}`")
    if pd.notna(spread):
        fields.append(f"Spread `{home} {spread:+.1f}`")
    return fields
