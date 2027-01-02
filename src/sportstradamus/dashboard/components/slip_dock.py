"""Mobile slip dock — a fixed bottom bar that expands into the slip sheet.

The phone replacement for the sidebar rail's ambient visibility (Phase M spec
§3): collapsed, a one-line summary of the active slip rides the bottom of the
viewport on every surface; expanded, the sheet lists the legs with remove
controls, prices the slip through the same ``score_slip`` path the builders
use, and carries the bankroll + Lock it in! controls. Renders nothing without
legs, so desktop (which never mounts it) and an empty phone session are
unaffected. Money is ``Decimal``; scoring reuses slip_state/slip_builder
helpers — no duplicated math.
"""

from __future__ import annotations

import html
from collections.abc import Sequence

import streamlit as st

from sportstradamus.dashboard.components.mixed_quote import (
    active_mixed_quote,
    active_payout_tiers,
    render_entry_quote,
)
from sportstradamus.dashboard.components.pair_note import render_pair_note
from sportstradamus.dashboard.components.slip_builder import render_lock_in, slip_shrinkage
from sportstradamus.dashboard.components.slip_readout import ev_text, rail_lines
from sportstradamus.dashboard.components.slip_state import (
    BANKROLL,
    LEGS,
    PLATFORM,
    bankroll_input,
    remove_leg,
)
from sportstradamus.dashboard.data import load_pair_modifiers, load_pair_rho
from sportstradamus.dashboard.theme import SURFACE, TEXT
from sportstradamus.leg_schema import leg_label
from sportstradamus.prediction.stories.legs import validate_parlay_legs
from sportstradamus.strategies.slip_engine import SlipScore, score_slip

_OPEN = "slip_dock_open"

# Fixed-bottom chrome for the .st-key-slip_dock container, on the surface token under a
# hairline of the gold one.
# The main-container bottom padding keeps the last page row tappable above the bar.
_DOCK_CSS = """
<style>
.st-key-slip_dock{position:fixed;left:0;right:0;bottom:0;z-index:400;
  background:__SURFACE__;border-top:1px solid rgba(201,162,39,.42);border-radius:4px 4px 0 0;
  box-shadow:0 -4px 18px rgba(0,0,0,.45);padding:8px 12px 12px !important;
  max-height:70vh;overflow-y:auto;overflow-x:hidden}
.st-key-slip_dock [data-testid="stVerticalBlock"]{gap:4px}
/* Streamlit stacks st.columns under ~640px (each column goes flex-basis:100%); the
   summary+chevron bar must stay one row, so pin the row nowrap and re-flex the columns:
   text column grows, control columns shrink to content. */
.st-key-slip_dock [data-testid="stHorizontalBlock"]{flex-wrap:nowrap;align-items:center}
.st-key-slip_dock [data-testid="stColumn"]{flex:0 0 auto;width:auto !important;min-width:0}
.st-key-slip_dock [data-testid="stColumn"]:first-child{flex:1 1 auto}
/* The toggle's label is its name for a screen reader; the chevron alone shows. */
.st-key-slip_dock_toggle button [data-testid="stMarkdownContainer"]{position:absolute;width:1px;
  height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
.slip-dock-line{font-family:'IBM Plex Mono',monospace;font-size:13px;color:__TEXT__;margin:4px 0;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
[data-testid="stMainBlockContainer"]{padding-bottom:120px}
</style>
""".replace("__TEXT__", TEXT).replace("__SURFACE__", SURFACE)


def render_slip_dock() -> None:
    """Render the bar (and, when toggled open, the sheet) for a non-empty slip."""
    legs = st.session_state[LEGS]
    if not legs:
        return
    st.markdown(_DOCK_CSS, unsafe_allow_html=True)
    score = _price(legs)
    with st.container(key="slip_dock"):
        bar_col, toggle_col = st.columns([5, 1])
        bar_col.markdown(
            f'<div class="slip-dock-line">{_summary(legs, score)}</div>',
            unsafe_allow_html=True,
        )
        opened = st.session_state.get(_OPEN, False)
        says = "Close the slip" if opened else "Open the slip"
        if toggle_col.button(
            says,
            icon=":material/expand_more:" if opened else ":material/expand_less:",
            key="slip_dock_toggle",
            help=says,
        ):
            st.session_state[_OPEN] = not opened
            st.rerun()
        if opened:
            _render_sheet(legs, score)


def _price(legs: Sequence[dict]) -> SlipScore | None:
    """SlipScore for ≥2 legs, else None — the same gate the builders apply."""
    if len(legs) < 2:
        return None
    return score_slip(
        legs,
        load_pair_rho(),
        load_pair_modifiers(),
        platform=st.session_state[PLATFORM],
        bankroll=st.session_state[BANKROLL],
        shrinkage=slip_shrinkage(legs),
        mixed_quote=active_mixed_quote(legs, st.session_state[PLATFORM]),
        payout_tiers=active_payout_tiers(legs, st.session_state[PLATFORM]),
    )


def _summary(legs: Sequence[dict], score: SlipScore | None) -> str:
    if score is None:
        return f"{len(legs)} leg · add another to price"
    if score.banned:
        return f"{len(legs)} legs · won't pair · $0"
    if score.play_type == "Combo" and score.ev is None and score.joint_p is not None:
        return f"{len(legs)} legs · joint {score.joint_p:.1%}"
    prefix = "" if score.ev is not None else "not priced · "
    return f"{len(legs)} legs · {prefix}{ev_text(score.ev, score.model_ev)} · ${score.stake}"


def _render_sheet(legs: Sequence[dict], score: SlipScore | None) -> None:
    for i, leg in enumerate(legs):
        text_col, rm_col = st.columns([8, 1])
        text_col.markdown(
            f'<div class="slip-dock-line">{html.escape(leg_label(leg))} · '
            f"{html.escape(str(leg['league']))}</div>",
            unsafe_allow_html=True,
        )
        if rm_col.button(
            "Remove leg", icon=":material/close:", key=f"slip_dock_rm_{i}", help="Remove leg"
        ):
            remove_leg(i)
            st.rerun()
    bankroll_input(key="_bankroll_dock")
    if score is None:
        return
    platform = st.session_state[PLATFORM]
    valid, reason = validate_parlay_legs(legs, platform=platform)
    if not valid:
        st.warning(reason)
    else:
        render_entry_quote(legs, platform, key="slip_dock")
        score = _price(legs)
    render_pair_note(score, legs, st.session_state[PLATFORM])
    for line in rail_lines(score, legs):
        st.caption(line)
    render_lock_in(score, "", slip_shrinkage(legs), "slip_dock", can_lock=valid and score.lockable)
