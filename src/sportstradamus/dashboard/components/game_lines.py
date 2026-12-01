"""Team, matchup and game lines on the Games page, and the "coming" scar the surfaces show
until the three-pillars lane lands them.

A line (``Market Level`` team, matchup or game) has no model, and no simulation yet. Where a
surface would show what a line lacks, it shows the scar instead: a gold kicker (the page
hero's idiom) over a quiet caption naming the lane. Each surface feature-detects its rows,
so the scar gives way by itself the night the lines arrive.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.columns import add_market_display, number_text
from sportstradamus.dashboard.components.offer_cards import render_offer_cards
from sportstradamus.dashboard.components.slip_state import _LEGS
from sportstradamus.leg_schema import build_leg

LINES_LANE = "Team, matchup and game lines land with the three-pillars lane."


def coming_scar(feature: str, lane: str, facts: str = "") -> None:
    """The panel standing in for ``feature``: its kicker, ``facts`` already known, the lane."""
    with st.container(border=True):
        st.html(f'<div class="celestial-kicker">◈ {feature} — coming</div>')
        if facts:
            st.markdown(facts)
        st.caption(lane)


def render_game_lines(
    offers: pd.DataFrame, strip: dict | None, *, platform: str, game: str, date: str
) -> None:
    """The focus game's lines on ``platform`` and ``date`` as offer cards, or the scar.

    Add puts a line on the Games slip beside the stars. The scar shows the book's Total,
    Spread and favorite from ``strip``, the hero's ``narrative.context_strip`` read, which is
    ``None`` for a game with no context row.
    """
    lines = offers.loc[
        (offers["Game"] == game)
        & (offers["Date"].astype(str) == date)
        & (offers["Platform"] == platform)
        & (offers["Market Level"] != "player")
    ]
    if not lines.empty:
        render_offer_cards(
            add_market_display(lines),
            add_leg=lambda row: st.session_state[_LEGS].append(build_leg(row)),
        )
        return
    facts = ""
    if strip:
        facts = (
            f"Total `{number_text(strip['game_total'], '.1f')}` · "
            f"Spread `{number_text(strip['spread'], '.1f')}` · "
            f"Favorite `{strip['fav_team'] or '—'}`"
        )
    coming_scar("Game lines", LINES_LANE, facts)
