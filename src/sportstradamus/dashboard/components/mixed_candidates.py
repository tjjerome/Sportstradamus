"""The game's modeled Combo candidates beside the slip builder."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.components.slip_state import seed_from_story
from sportstradamus.dashboard.data import load_current_parlays
from sportstradamus.leg_schema import leg_label

# The editor shows a short list; the snapshot keeps the best candidates at each entry size.
_SHOWN = 3


def render_mixed_candidates(
    offers: pd.DataFrame, *, game: str, platform: str, key_prefix: str
) -> None:
    """Offer precomputed mixed slips with their all-hit probability and break-even payout."""
    rows = load_current_parlays()
    if "Entry Type" not in rows:
        return
    combos = rows.loc[
        rows["Entry Type"].eq("Combo") & rows["Game"].eq(game) & rows["Platform"].eq(platform)
    ]
    if combos.empty:
        return
    with st.expander("Combo candidates"):
        for i, row in enumerate(combos.nlargest(_SHOWN, "Joint Prob").to_dict("records")):
            legs = row["legs"]
            st.write(" · ".join(leg_label(leg) for leg in legs))
            st.caption(
                f"{row['Date']} · Joint win {row['Joint Prob']:.1%} · "
                f"all-hit break-even {row['Break-even Payout']:.2f}x"
            )
            if st.button("Add to slip", key=f"{key_prefix}_combo_{i}"):
                seed_from_story(legs, platform, offers)
                st.rerun()
