"""The Board's mobile card list — one bordered card per offer (Phase M spec §4.3).

The phone replacement for the Board's AG-Grid, which can't fit a 390px
viewport. Each card carries the row's read (a player's market and side of the line, or a
line's own label; Win %, EV, the fit's projection, platform, any line movement) with
numerals in the mono code face, plus the grid's two actions: Detail (the deep-dive dialog,
via the shared ``detail_stack``) and Add to slip (by default the same ``add_to_simple_slip``
path the grid selection uses). Pages ``_PAGE_SIZE`` at a time — a slate can run hundreds of
offers and phone DOM is the constraint.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Mapping

import pandas as pd
import streamlit as st

from sportstradamus.dashboard import columns
from sportstradamus.dashboard.assets import headshot_disc, headshot_uris
from sportstradamus.dashboard.components.slip_state import add_to_simple_slip
from sportstradamus.dashboard.legs import offer_subject
from sportstradamus.prediction.team_legs import is_line

# Cards rendered before the "Show more" button extends the list; sized so a full
# slate stays scrollable without flooding the phone DOM.
_PAGE_SIZE = 30
_SHOWN = "offer_cards_shown"


def render_offer_cards(
    offers: pd.DataFrame,
    *,
    add_leg: Callable[[Mapping], None] = add_to_simple_slip,
    can_add: bool = True,
) -> None:
    """Render the paged card list over a filtered, scored offers frame.

    ``Fit Prob`` arrives as the raw 0–1 probability, ``EV`` as the return per $1 and
    ``Fit Median``, the Board's projection, in the line's units. ``add_leg`` takes the row of a
    card's Add to slip: the Board's cross-game slip, or the slip of the page that shows the
    cards.
    """
    shown = st.session_state.setdefault(_SHOWN, _PAGE_SIZE)
    page = offers.head(shown)
    shots = headshot_uris(page)
    for idx, row in page.iterrows():
        _render_card(idx, row, shots, add_leg, can_add)
    if len(offers) > shown and st.button(
        f"Show more ({len(offers) - shown} left)", key="offer_cards_more"
    ):
        st.session_state[_SHOWN] = shown + _PAGE_SIZE
        st.rerun()


def _price_text(row: pd.Series) -> str:
    chance = f"Win `{row['Fit Prob']:.0%}`" if pd.notna(row["Fit Prob"]) else ""
    edge = f"EV `{row['EV']:.3f}`" if pd.notna(row["EV"]) else "No EV"
    projection = f"Proj `{columns.number_text(row['Fit Median'], '.2f')}`"
    if pd.notna(row.get("Game Market")):
        gap = row.get("App gap")
        projection = f"App gap `{gap:+.1%}`" if pd.notna(gap) else ""
    return " · ".join(part for part in (chance, edge, projection) if part)


def _render_card(
    idx, row: pd.Series, shots: dict[str, str], add_leg: Callable[[Mapping], None], can_add: bool
) -> None:
    heading = f"**{html.escape(offer_subject(row))}**"
    face = "" if is_line(row) else headshot_disc(row["Player"], shots)
    # A line's label already names its side, its line and its market; its stored line beside
    # it would read a matchup's home handicap on the away side its Under backs.
    if not is_line(row):
        arrow = "▲ " if str(row.get("Bet", "")).lower().startswith("o") else "▼ "
        market = row.get("Market Display") or row.get("Market", "")
        heading += f" · {market} {arrow}`{row['Line']:.10g}`"
    # A 78px sparkline is unreadable at 390px, so the phone reads the posted line's move as
    # text instead — and reads nothing when that line held, which on a same-day board is
    # most of it.
    move_text = row.get(columns.MOVE_TEXT)
    moved = f"  \n{move_text}" if move_text else ""
    with st.container(border=True):
        st.markdown(
            f"{face}{heading}  \n{_price_text(row)} · {row.get('Platform', '')} · {row.get('League', '')}{moved}",
            unsafe_allow_html=True,
        )
        detail_col, add_col = st.columns(2)
        if detail_col.button("Detail", key=f"offer_card_detail_{idx}"):
            st.session_state.detail_stack = [idx]
        if add_col.button("Add to slip", key=f"offer_card_add_{idx}", disabled=not can_add):
            add_leg(row.to_dict())
            st.rerun()
