"""A manual, selection-bound payout quote for a mixed entry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from hashlib import sha256

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.data import load_current_offers
from sportstradamus.dashboard.legs import find_offer_idx
from sportstradamus.prediction.mixed_entries import QUOTE_GAME_RESULTS, MixedQuote
from sportstradamus.prediction.team_legs import lines_allowed

MIXED_QUOTE_KEY = "mixed_entry_quote"


def _signature(legs: Sequence[Mapping], platform: str) -> tuple:
    picks = sorted(
        (
            leg["league"],
            leg.get("game_id") or leg["game"],
            leg.get("game_option_id") or "",
            leg["player"],
            leg["market"],
            leg["bet"],
            float(leg["line"]),
            leg.get("commence") or "",
        )
        for leg in legs
    )
    return platform, tuple(picks)


def _current(legs: Sequence[Mapping], platform: str) -> bool:
    offers = load_current_offers()
    now = pd.Timestamp.now(tz="UTC")
    for leg in legs:
        idx = find_offer_idx(leg, offers, platform)
        if idx is None:
            return False
        commence = pd.to_datetime(offers.loc[idx].get("Commence"), utc=True, errors="coerce")
        if pd.isna(commence) or commence <= now:
            return False
        option_id = leg.get("game_option_id")
        if option_id and option_id != offers.loc[idx].get("Game Option ID"):
            return False
    return True


def active_mixed_quote(legs: Sequence[Mapping], platform: str) -> MixedQuote | None:
    """Return a captured quote while all selected offers are still posted and unlocked."""
    saved = st.session_state.get(MIXED_QUOTE_KEY)
    if saved is None:
        return None
    signature, quote = saved
    if signature == _signature(legs, platform) and _current(legs, platform):
        return quote
    st.session_state.pop(MIXED_QUOTE_KEY, None)
    return None


def _payouts(all_hit: str, tiers: str, players: int) -> MixedQuote:
    won = Decimal(all_hit)
    if not won.is_finite() or won <= 0:
        raise ValueError("Enter the app's full payout as a positive multiple.")
    payouts = {("win", 0, 0): won}
    for line in filter(str.strip, tiers.splitlines()):
        result, losses, pushes, payout = map(str.strip, line.split(","))
        lost, pushed, amount = int(losses), int(pushes), Decimal(payout)
        key = result, lost, pushed
        if result not in QUOTE_GAME_RESULTS or min(lost, pushed) < 0 or lost + pushed > players:
            raise ValueError("A payout tier contains an invalid result or pick count.")
        if key in payouts or not amount.is_finite() or amount < 0:
            raise ValueError("Enter each payout tier once with a nonnegative payout.")
        payouts[key] = amount
    return MixedQuote(payouts)


def render_mixed_quote(legs: Sequence[Mapping], platform: str, *, key: str) -> None:
    """Capture a current quote after confirming that the listed tiers cover its terms."""
    if not lines_allowed(legs, platform) or not _current(legs, platform):
        return
    signature = _signature(legs, platform)
    edit_key = f"{key}_{sha256(repr(signature).encode()).hexdigest()[:12]}"
    with st.expander("Enter in-app Combo quote"):
        with st.form(edit_key):
            all_hit = st.text_input("Gross all-hit payout multiple")
            tiers = st.text_area(
                "Additional payout tiers",
                help=(
                    "One per line, in this order: game result, player losses, player pushes, "
                    "gross payout multiple. Use win, loss, push, half or void for the game result."
                ),
                placeholder="win, 1, 0, 1.25",
            )
            complete = st.checkbox("I verified that every unlisted outcome pays $0.")
            submitted = st.form_submit_button("Use quote")
        if submitted:
            if not complete:
                st.warning("Confirm the remaining payouts before using the quote.")
                return
            try:
                quote = _payouts(all_hit, tiers, len(legs) - 1)
            except (InvalidOperation, ValueError) as exc:
                st.error(str(exc) or "Use the payout tier format shown.")
                return
            st.session_state[MIXED_QUOTE_KEY] = signature, quote
