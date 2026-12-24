"""The Board's mobile card list — one bordered card per offer (Phase M spec §4.3).

The phone replacement for the Board's AG-Grid, which can't fit a 390px
viewport. Each card carries the row's read (a player's market and side of the line, or a
line's own label, tagged "alt" off its ladder's main rung; Win %, EV, Kelly, the fit's
projection, a player's team, league, platform, the time to the start, any line movement) with
numerals in the mono code face, plus the grid's two actions: Detail (the deep-dive dialog,
via the shared ``detail_stack``) and Add to slip (the same ``add_to_simple_slip`` path the
grid selection uses). A card that pairs with the slip glows and says so. Pages
``_PAGE_SIZE`` at a time — a slate can run hundreds of offers and phone DOM is the constraint.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from sportstradamus.dashboard import columns
from sportstradamus.dashboard.assets import headshot_disc, headshot_uris
from sportstradamus.dashboard.components.constellation_slate import MIN_EDGE_RHO
from sportstradamus.dashboard.components.slip_state import add_to_simple_slip
from sportstradamus.dashboard.legs import offer_subject
from sportstradamus.prediction.team_legs import is_line

# Cards rendered before the "Show more" button extends the list; sized so a full
# slate stays scrollable without flooding the phone DOM.
_PAGE_SIZE = 30
_SHOWN = "offer_cards_shown"


def render_offer_cards(offers: pd.DataFrame, *, can_add: bool = True) -> None:
    """Render the paged card list over a filtered, scored offers frame.

    ``Fit Prob`` and ``Kelly`` arrive as raw 0–1 fractions, ``EV`` as the return per $1,
    ``Fit Median``, the Board's projection, in the line's units, ``Starts`` in minutes and
    ``Slip Corr`` as the row's strongest ρ with the slip.
    """
    shown = st.session_state.setdefault(_SHOWN, _PAGE_SIZE)
    page = offers.head(shown)
    shots = headshot_uris(page)
    for idx, row in page.iterrows():
        _render_card(idx, row, shots, can_add)
    if len(offers) > shown and st.button(
        f"Show more ({len(offers) - shown} left)", key="offer_cards_more"
    ):
        st.session_state[_SHOWN] = shown + _PAGE_SIZE
        st.rerun()


def _price_text(row: pd.Series) -> str:
    chance = f"Win `{row['Fit Prob']:.0%}`" if pd.notna(row["Fit Prob"]) else ""
    edge = f"EV `{row['EV']:.3f}`" if pd.notna(row["EV"]) else "No EV"
    kelly = f"Kelly `{row['Kelly']:.1%}`" if pd.notna(row["EV"]) else ""
    projection = f"Proj `{columns.number_text(row['Fit Median'], '.2f')}`"
    if pd.notna(row.get("Game Market")):
        gap = row.get("App gap")
        projection = f"App gap `{gap:+.1%}`" if pd.notna(gap) else ""
    return " · ".join(part for part in (chance, edge, kelly, projection) if part)


def _start_text(minutes: float) -> str:
    if pd.isna(minutes):
        return ""
    return f"starts `{columns.format_countdown(minutes)}`" if minutes > 0 else "live"


def _render_card(idx, row: pd.Series, shots: dict[str, str], can_add: bool) -> None:
    heading = f"**{html.escape(offer_subject(row))}**"
    face = "" if is_line(row) else headshot_disc(row["Player"], shots)
    # A line's label already names its side, its line, its market and its teams; its stored
    # line beside it would read a matchup's home handicap on the away side its Under backs.
    team = ""
    if not is_line(row):
        arrow = "▲ " if str(row.get("Bet", "")).lower().startswith("o") else "▼ "
        market = row.get("Market Display") or row.get("Market", "")
        heading += f" · {market} {arrow}`{row['Line']:.10g}`"
        team = row["Team"]
    if not row["Main Line"]:
        heading += " · alt"
    facts = (_price_text(row), team, row["League"], row["Platform"], _start_text(row["Starts"]))
    # A 78px sparkline is unreadable at 390px, so the phone reads the posted line's move as
    # text instead — and reads nothing when that line held, which on a same-day board is
    # most of it.
    move_text = row.get(columns.MOVE_TEXT)
    moved = f"  \n{move_text}" if move_text else ""
    corr = row["Slip Corr"]
    paired = corr >= MIN_EDGE_RHO
    tag = f"  \n∿ pairs `{corr:+.2f}` with slip" if paired else ""
    with st.container(border=True, key=f"offer_card_corr_{idx}" if paired else None):
        st.markdown(
            f"{face}{heading}  \n{' · '.join(part for part in facts if part)}{moved}{tag}",
            unsafe_allow_html=True,
        )
        detail_col, add_col = st.columns(2)
        if detail_col.button("Detail", key=f"offer_card_detail_{idx}"):
            st.session_state.detail_stack = [idx]
        if add_col.button("Add to slip", key=f"offer_card_add_{idx}", disabled=not can_add):
            add_to_simple_slip(row.to_dict())
            st.rerun()
