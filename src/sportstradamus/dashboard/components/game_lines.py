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
from sportstradamus.dashboard.components.offer_cards import render_offer_cards
from sportstradamus.dashboard.components.scars import LINES_LANE, coming_scar
from sportstradamus.dashboard.components.slip_state import add_leg
from sportstradamus.dashboard.narrative import game_date_mask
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
) -> None:
    """The focus game's simulated lines and its lines on ``platform`` as offer cards, or the scar.

    ``sim_games`` is the ``current_sim_games`` snapshot, which holds a game by ``league``,
    ``date`` and ``game``. Add puts a line on the Games slip beside the stars. The scar shows
    the book's Total, Spread and favorite from ``strip``, the hero's
    ``narrative.context_strip`` read, which is ``None`` for a game with no context row.
    """
    keys = sim_games[SIM_GAME_KEYS].astype(str)
    simulated = sim_games.loc[(keys == [league, str(date), game]).all(axis=1)]
    lines = offers.loc[
        game_date_mask(offers, game, date)
        & (offers["Platform"] == platform)
        & (offers["Market Level"] != "player")
    ]
    if not simulated.empty:
        _render_simulated(simulated.iloc[0])
    if not lines.empty:
        render_offer_cards(add_market_display(lines), add_leg=add_leg)
    if not (simulated.empty and lines.empty):
        return
    facts = ""
    if strip:
        facts = (
            f"Total `{number_text(strip['game_total'], '.1f')}` · "
            f"Spread `{number_text(strip['spread'], '.1f')}` · "
            f"Favorite `{strip['fav_team'] or '—'}`"
        )
    coming_scar("Game lines", LINES_LANE, facts)


def _render_simulated(sim: pd.Series) -> None:
    """One game's snapshot row as two lines: the full game, then its first segment.

    The full game's mean scores stand beside the books' team totals its simulated games were
    weighed to, where a book quotes it. The spread is the home team's, as a matchup line reads.
    """
    away, home = sim["Away"], sim["Home"]
    book = ""
    if pd.notna(sim["Book Away"]):
        book = f" (book `{sim['Book Away']:.1f}` @ `{sim['Book Home']:.1f}`)"
    first = _FIRST_SEGMENT.get(sim["League"], "First half")
    with st.container(border=True):
        st.html('<div class="celestial-kicker">◈ Simulated lines</div>')
        for label, segment, quoted in (("Game", "", book), (first, "First ", "")):
            away_score, home_score = sim[f"{segment}Away Score"], sim[f"{segment}Home Score"]
            tie = sim[f"{segment}Tie"]
            tie_text = f"Tie `{tie:.0%}` · " if tie >= _TIE_SHOWN else ""
            st.markdown(
                f"**{label}** · {away} `{away_score:.1f}` @ {home} `{home_score:.1f}`{quoted} · "
                f"{home} win `{sim[f'{segment}Home Win']:.0%}` · {tie_text}"
                f"Total `{sim[f'{segment}Total']:.1f}` · "
                f"Spread `{home} {away_score - home_score:+.1f}`"
            )
        st.caption(_SIM_NOTE)
