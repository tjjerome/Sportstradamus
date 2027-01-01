"""The sidebar locked-slip shelf — mounted once on every surface.

Reads ``user_slips.parquet`` (the slips "locked in" from either builder) and
lists them compactly under the global bankroll control. Each entry carries the
payout / EV / stake / status at a glance (a slip locked before the fit priced
slips shows its Model EV instead) under its headline in the prophecy voice, and three
icon buttons: view (a dialog that lays out every leg, the reminder you read while placing
the bet in the Underdog/Sleeper app), edit (reopens it in its builder, on a second press
where that replaces legs not yet locked) and delete, which always takes a second press.
Grading status is filled in by nightly ``reflect``. A **Float slips**
toggle mounts ``slip_float_component``, which floats the slips' summaries over the app they
are entered in.
"""

from __future__ import annotations

import html
from collections.abc import Mapping

import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus.dashboard.components.hero import Stat, empty_mark, section, stat_strip
from sportstradamus.dashboard.components.slip_float_component import render_slip_float
from sportstradamus.dashboard.components.slip_readout import ev_metrics, ev_text
from sportstradamus.dashboard.components.slip_state import (
    armed,
    bankroll_input,
    disarm,
    load_slip,
    notify,
    press_to_replace,
    press_twice,
    replace_confirmed,
    show_notice,
)
from sportstradamus.dashboard.data import load_current_offers, load_user_slips
from sportstradamus.helpers.io import delete_user_slip
from sportstradamus.leg_schema import leg_label

# Headline characters shown before truncation in the narrow sidebar.
_SHELF_HEADLINE_CHARS = 48
# An armed Edit's words: the sidebar cut the Games page's "Press again to replace your slip"
# to an ellipsis, and Delete's armed words, a letter shorter than these, fit.
_EDIT_ARMED_LABEL = "Press again to replace"


def render_locked_shelf() -> None:
    """Render the bankroll control + the user's locked slips (newest first)."""
    show_notice()
    section("Your slips")
    bankroll_input()
    slips = load_user_slips()
    if slips.empty:
        empty_mark("No locked slips")
        return
    slips = slips.sort_values("saved_at", ascending=False)
    offers = load_current_offers()
    if st.toggle(
        "Float slips", key="shelf_float", help="Float a slip's summary over the app you enter it in"
    ):
        render_slip_float(slips, offers)
    for row in slips.to_dict("records"):
        _render_shelf_entry(row, offers)


def _press_delete(slip_id: str) -> None:
    """Arm the slip's Delete, or delete the slip once armed."""
    if press_twice(f"delete {slip_id}"):
        delete_user_slip(slip_id)
        notify("Slip deleted")


def _render_shelf_entry(row: Mapping, offers: pd.DataFrame) -> None:
    with st.container(border=True):
        headline = (row.get("headline") or "Custom slip")[:_SHELF_HEADLINE_CHARS]
        st.markdown(
            f'<div class="celestial-headline" style="font-size:15px">{html.escape(headline)}</div>',
            unsafe_allow_html=True,
        )
        st.write(
            f"{int(row['bet_size'])} legs · {row['platform']} {row.get('play_type', '')}".rstrip()
        )
        st.caption(
            f"{_fnum(row.get('payout_multiplier')):.2f}x · "
            f"{ev_text(row.get('ev'), row['model_ev'])} · "
            f"${row['stake']:,.2f} · {row.get('status') or 'pending'}"
        )
        with st.container(horizontal=True, gap="small"):
            slip_id = row["slip_id"]
            # A screen reader hears the label, so each is its word; the theme hides the word
            # of these keys and leaves the icon. An armed button shows its words, so it is
            # keyed apart.
            view = st.button(
                "View",
                icon=":material/visibility:",
                key=f"shelf_view_{slip_id}",
                help="View",
                type="tertiary",
                on_click=disarm,
            )
            edit, delete = f"edit {slip_id}", f"delete {slip_id}"
            st.button(
                _EDIT_ARMED_LABEL if armed(edit) else "Edit",
                icon=":material/edit:",
                key=f"shelf_confirm_edit_{slip_id}" if armed(edit) else f"shelf_edit_{slip_id}",
                help="Edit",
                type="tertiary",
                on_click=press_to_replace,
                args=(edit,),
            )
            st.button(
                "Press again to delete" if armed(delete) else "Delete",
                icon=":material/delete:",
                key=f"shelf_confirm_del_{slip_id}" if armed(delete) else f"shelf_del_{slip_id}",
                help="Delete",
                type="tertiary",
                on_click=_press_delete,
                args=(slip_id,),
            )
        if view:
            _slip_dialog(row)
        target = (
            "surfaces/games.py" if row["builder_type"] == "constellation" else "surfaces/board.py"
        )
        if replace_confirmed(edit):
            load_slip(row, offers)
            st.switch_page(target)


@st.dialog("◈", width="large")
def _slip_dialog(row: Mapping) -> None:
    """The bet-placement reminder: every leg + the slip's numbers in one popup."""
    if row.get("headline"):
        st.markdown(
            f'<div class="celestial-headline" style="font-size:20px">'
            f"{html.escape(row['headline'])}</div>",
            unsafe_allow_html=True,
        )
    st.write(
        f"**{row['platform']} {row.get('play_type', '')}** · "
        f"{int(row['bet_size'])} legs · {row.get('status') or 'pending'}".replace("  ", " ")
    )
    for leg in row["legs"]:
        st.write(f"- {leg_label(leg)}  ·  {leg.get('league', '')}")
    metrics = [
        ("Payout", f"{_fnum(row.get('payout_multiplier')):.2f}x"),
        *ev_metrics(row.get("ev"), row["model_ev"]),
        ("Stake", f"${row['stake']:,.2f}"),
    ]
    stat_strip([Stat(label, value) for label, value in metrics])
    tiers = row.get("payout_tiers")
    if row.get("play_type") == "Flex" and isinstance(tiers, (list, tuple, np.ndarray)):
        st.caption(
            " · ".join(
                f"{len(row['legs']) - m}/{len(row['legs'])} {amount:.2f}x"
                for m, amount in enumerate(tiers)
            )
        )


def _fnum(value) -> float:
    return float(value) if pd.notna(value) else 0.0
