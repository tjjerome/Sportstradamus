"""The "coming" scar: the panel a surface shows for what the three-pillars lane lands later.

A team, matchup or game line has no model, and no simulation yet. Where a surface would show
what a line lacks, it shows the scar instead: a gold kicker (the page hero's idiom) over a quiet
caption naming the lane. Each surface feature-detects its rows, so the scar gives way by itself
the night the lines arrive.
"""

import streamlit as st

LINES_LANE = "Team, matchup and game lines land with the three-pillars lane."


def coming_scar(feature: str, lane: str, facts: str = "") -> None:
    """The panel standing in for ``feature``: its kicker, ``facts`` already known, the lane."""
    with st.container(border=True):
        st.html(f'<div class="celestial-kicker">◈ {feature} — coming</div>')
        if facts:
            st.markdown(facts)
        st.caption(lane)
