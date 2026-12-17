"""The sidebar locked-slip shelf — mounted once on every surface.

Reads ``user_slips.parquet`` (the slips "locked in" from either builder) and
lists them compactly under the global bankroll control. Each entry carries the
payout / EV beside Model EV / stake / status at a glance (a slip locked before the fit
priced slips shows its Model EV alone), a **View** dialog that lays out every
leg (the reminder you read while placing the bet in the Underdog/Sleeper app),
an **Edit** that reopens it in its builder, and a **Delete**. Grading status is
filled in by nightly ``reflect``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus.dashboard.components.slip_readout import ev_metrics, ev_text
from sportstradamus.dashboard.components.slip_state import bankroll_input, load_slip
from sportstradamus.dashboard.data import load_current_offers, load_user_slips
from sportstradamus.helpers.io import delete_user_slip
from sportstradamus.leg_schema import leg_label

# Headline characters shown before truncation in the narrow sidebar.
_SHELF_HEADLINE_CHARS = 48


def render_locked_shelf() -> None:
    """Render the bankroll control + the user's locked slips (newest first)."""
    st.markdown("### Your slips")
    bankroll_input()
    slips = load_user_slips()
    if slips.empty:
        st.caption("Lock in a slip to track it here.")
        return
    offers = load_current_offers()
    for row in slips.sort_values("saved_at", ascending=False).to_dict("records"):
        _render_shelf_entry(row, offers)


def _render_shelf_entry(row: Mapping, offers: pd.DataFrame) -> None:
    with st.container(border=True):
        st.caption((row.get("headline") or "Custom slip")[:_SHELF_HEADLINE_CHARS])
        st.write(
            f"{int(row['bet_size'])} legs · {row['platform']} {row.get('play_type', '')}".rstrip()
        )
        st.caption(
            f"{_fnum(row.get('payout_multiplier')):.2f}x · "
            f"{ev_text(row.get('ev'), row['model_ev'])} · "
            f"${_fnum(row.get('stake')):,.2f} · {row.get('status') or 'pending'}"
        )
        # Content-sized buttons: in three equal columns the sidebar is too narrow for
        # "Delete", and Streamlit truncates a label that overflows its column.
        with st.container(horizontal=True, gap="xsmall", horizontal_alignment="distribute"):
            view = st.button("View", key=f"shelf_view_{row['slip_id']}")
            edit = st.button("Edit", key=f"shelf_edit_{row['slip_id']}")
            delete = st.button("Delete", key=f"shelf_del_{row['slip_id']}")
        if view:
            _slip_dialog(row)
        target = (
            "surfaces/games.py" if row["builder_type"] == "constellation" else "surfaces/board.py"
        )
        if edit:
            load_slip(row, offers)
            st.switch_page(target)
        if delete:
            delete_user_slip(row["slip_id"])
            st.rerun()


@st.dialog("Slip detail", width="large")
def _slip_dialog(row: Mapping) -> None:
    """The bet-placement reminder: every leg + the slip's numbers in one popup."""
    if row.get("headline"):
        st.markdown(f"#### {row['headline']}")
    st.write(
        f"**{row['platform']} {row.get('play_type', '')}** · "
        f"{int(row['bet_size'])} legs · {row.get('status') or 'pending'}".replace("  ", " ")
    )
    for leg in row["legs"]:
        st.write(f"- {leg_label(leg)}  ·  {leg.get('league', '')}")
    metrics = [
        ("Payout", f"{_fnum(row.get('payout_multiplier')):.2f}x"),
        *ev_metrics(row.get("ev"), row["model_ev"]),
        ("Stake", f"${_fnum(row.get('stake')):,.2f}"),
    ]
    for col, (label, value) in zip(st.columns(len(metrics)), metrics, strict=True):
        col.metric(label, value)
    tiers = row.get("payout_tiers")
    if row.get("play_type") == "Flex" and isinstance(tiers, (list, tuple, np.ndarray)):
        st.caption(
            " · ".join(
                f"{len(row['legs']) - m}/{len(row['legs'])} {amount:.2f}x"
                for m, amount in enumerate(tiers)
            )
        )
    if row.get("payout_approximate"):
        st.caption("Estimated payout. Verify the tiers in the app.")


def _fnum(value) -> float:
    return float(value) if pd.notna(value) else 0.0
