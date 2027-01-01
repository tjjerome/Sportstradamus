"""The Board's mobile card list — one bordered card per offer (Phase M spec §4.3).

The phone replacement for the Board's AG-Grid, which can't fit a 390px viewport. Each card
reads by symbol (DESIGN §3, show, don't label): the player's face, name, market and a colored
side arrow on the line (a line's own label instead, tagged "alt" off its ladder's main rung),
then one strip — the omen ring filled to the fitted Win % beside the EV, the team's dot, the
time to the start, a moved posted line, and the gold ∿ of a slip pairing. Kelly, the fit's
projection and the app gap ride the ring's hover title and open under it on a tap. Two icon
buttons carry the grid's two actions: Detail (the deep-dive dialog, via the shared
``detail_stack``) and Add to slip (the same ``add_to_simple_slip`` path the grid selection
uses). Pages ``_PAGE_SIZE`` at a time — a slate can run hundreds of offers and phone DOM is
the constraint.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from sportstradamus.dashboard import columns
from sportstradamus.dashboard.assets import headshot_disc, headshot_uris
from sportstradamus.dashboard.components.constellation_slate import MIN_EDGE_RHO
from sportstradamus.dashboard.components.deep_dive import omen_ring
from sportstradamus.dashboard.components.glyphs import countdown_mark
from sportstradamus.dashboard.components.hero import empty_mark
from sportstradamus.dashboard.components.slip_state import add_to_simple_slip, notify
from sportstradamus.dashboard.legs import offer_subject
from sportstradamus.dashboard.narrative import bet_arrow, team_mark
from sportstradamus.prediction.team_legs import is_line

# Cards rendered before the show-more button extends the list; sized so a full slate stays
# scrollable without flooding the phone DOM.
_PAGE_SIZE = 30
_SHOWN = "offer_cards_shown"
# The card's EV ring, sized to the strip's mono numerals.
_RING_PX = 20


def render_offer_cards(offers: pd.DataFrame, *, can_add: bool = True) -> None:
    """Render the paged card list over a filtered, scored offers frame.

    ``Fit Prob`` and ``Kelly`` arrive as raw 0–1 fractions, ``EV`` as the return per $1,
    ``Fit Median``, the Board's projection, in the line's units, ``Starts`` in minutes and
    ``Slip Corr`` as the row's strongest ρ with the slip.
    """
    if offers.empty:
        empty_mark("No offers match")
        return
    shown = st.session_state.setdefault(_SHOWN, _PAGE_SIZE)
    page = offers.head(shown)
    shots = headshot_uris(page)
    for idx, row in page.iterrows():
        _render_card(idx, row, shots, can_add)
    left = len(offers) - shown
    if left > 0 and st.button(
        f":material/expand_more: {left}", key="offer_cards_more", help="Show more offers"
    ):
        st.session_state[_SHOWN] = shown + _PAGE_SIZE
        st.rerun()


def _more_prices(row: pd.Series) -> tuple[list[str], list[str]]:
    """The prices the card leaves to its hover title, and those of them that hold a value."""
    held = []
    if pd.notna(row["EV"]):
        held.append(f"Kelly {row['Kelly']:.1%}")
    if pd.notna(row.get("Game Market")):
        gap = row.get("App gap")
        if pd.notna(gap):
            held.append(f"App gap {gap:+.1%}")
        return held, held
    proj = columns.number_text(row["Fit Median"], ".2f")
    if pd.isna(row["Fit Median"]):
        return [*held, f"Proj {proj}"], held
    held.append(f"Proj {proj}")
    return held, held


def _price_html(row: pd.Series) -> str:
    """The omen ring and EV, with Win % beside it and every other price in the hover title.

    A phone shows no hover title, so the ring is a disclosure: a tap, or Enter on it, opens
    the prices that hold a value under it. The browser's own marker is the cue.
    """
    ev, win = row["EV"], row["Fit Prob"]
    titled, held = _more_prices(row)
    tip = [f"EV {columns.number_text(ev, '.3f')}", f"Win {columns.number_text(win, '.1%')}"]
    price = (
        f'<span class="oc-price" style="vertical-align:middle" '
        f'title="{" · ".join(tip + titled)}">{omen_ring(ev, win, _RING_PX)}'
        f"<b>{columns.number_text(ev, '.3f')}</b>{columns.number_text(win, '.0%')}</span>"
    )
    if not held:
        return price
    return f"<details><summary>{price}</summary><div>{' · '.join(held)}</div></details>"


def _head_html(row: pd.Series, shots: dict[str, str]) -> str:
    """Face, name, and the market with its side arrow on the line; a line's label alone.

    A line's label already names its side, its line, its market and its teams; its stored line
    beside it would read a matchup's home handicap on the away side its Under backs.
    """
    alt = "" if row["Main Line"] else '<span class="oc-alt">alt</span>'
    if is_line(row):
        return f'<div class="oc-title">{html.escape(offer_subject(row))}{alt}</div>'
    market = html.escape(str(row.get("Market Display") or row.get("Market", "")))
    bet = str(row.get("Bet", ""))
    return (
        f'<div class="oc-head">{headshot_disc(row["Player"], shots)}<div>'
        f'<div class="oc-title">{html.escape(str(row["Player"]))}</div>'
        f'<div class="oc-sub">{market}<span class="detail-chip" title="{html.escape(bet)}">'
        f"{bet_arrow(bet)}{row['Line']:.10g}</span>{alt}</div></div></div>"
    )


def _strip_html(row: pd.Series, paired: bool) -> str:
    cells = [_price_html(row)]
    if not is_line(row):
        cells.append(f"<span>{team_mark(row['League'], row['Team'])}</span>")
    if pd.notna(row["Starts"]):
        cells.append(countdown_mark(row["Starts"]))
    # A 78px sparkline is unreadable at 390px, so the phone reads the posted line's move as
    # text instead, and reads nothing when that line held, which on a same-day board is most
    # of it.
    if move := row.get(columns.MOVE_TEXT):
        cells.append(f'<span title="Posted line moved">{move}</span>')
    if paired:
        corr = row["Slip Corr"]
        cells.append(
            f'<span class="oc-corr" title="Pairs {corr:+.2f} with the slip">∿ {corr:+.2f}</span>'
        )
    return f'<div class="detail-strip">{"".join(cells)}</div>'


def _render_card(idx, row: pd.Series, shots: dict[str, str], can_add: bool) -> None:
    paired = row["Slip Corr"] >= MIN_EDGE_RHO
    key = f"offer_card_corr_{idx}" if paired else f"offer_tile_{idx}"
    # The read on the left, the two actions side by side at the card's right edge: a horizontal
    # container never stacks on a phone the way st.columns does. Held to one row, a long strip
    # wraps inside the read; left to wrap, it pushed the actions onto a row of their own.
    with st.container(
        border=True, key=key, horizontal=True, wrap=False, vertical_alignment="center"
    ):
        st.markdown(
            _head_html(row, shots) + _strip_html(row, paired),
            unsafe_allow_html=True,
            width="stretch",
        )
        with st.container(horizontal=True, width="content", gap="small"):
            _card_actions(idx, row, can_add)


def _card_actions(idx, row: pd.Series, can_add: bool) -> None:
    # A screen reader hears the label, so each is its word; the theme hides the word of these
    # keys and leaves the icon.
    if st.button(
        "Detail",
        icon=":material/open_in_full:",
        key=f"offer_card_detail_{idx}",
        help="Detail",
        type="tertiary",
    ):
        st.session_state.detail_stack = [idx]
    if st.button(
        "Add to slip",
        icon=":material/add:",
        key=f"offer_card_add_{idx}",
        help="Add to slip",
        type="tertiary",
        disabled=not can_add,
    ):
        if not add_to_simple_slip(row.to_dict()):
            notify(f"{offer_subject(row)} is already in the slip")
        st.rerun()
