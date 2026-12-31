"""Selection-bound quotes for mixed entries and player slips."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from hashlib import sha256

import pandas as pd
import streamlit as st

from sportstradamus.clv import known_commence_times
from sportstradamus.dashboard import data
from sportstradamus.dashboard.legs import find_offer_idx, fixture_offers
from sportstradamus.helpers.config import OWNER_ZONE
from sportstradamus.prediction.mixed_entries import QUOTE_GAME_RESULTS, MixedQuote
from sportstradamus.prediction.payouts import POWER_MAX_SIZE, UNDERDOG_FLEX_CAP
from sportstradamus.prediction.team_legs import is_line, lines_allowed

MIXED_QUOTE_KEY = "mixed_entry_quote"
_TIERS_KEY = "entry_payout_tiers"
# Without a clock, trust only a player's current hourly prophecize snapshot.
_BOARD_MAX_AGE = pd.Timedelta(hours=1)


def clear_quotes() -> None:
    """Any edit invalidates the app's quote, even when the same leg is re-added."""
    st.session_state.pop(MIXED_QUOTE_KEY, None)
    st.session_state.pop(_TIERS_KEY, None)


def _signature(legs: Sequence[Mapping], platform: str) -> tuple:
    picks = sorted(
        (
            leg["league"],
            leg["date"],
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


def _open_offer(leg: Mapping, game: pd.DataFrame, platform: str, now: pd.Timestamp) -> bool:
    idx = find_offer_idx(leg, game, platform)
    if idx is None:
        return False
    option_id = leg.get("game_option_id")
    if option_id and option_id != game.loc[idx].get("Game Option ID"):
        return False
    commence = pd.to_datetime(game.loc[idx].get("Commence"), utc=True, errors="coerce")
    if pd.notna(commence):
        return commence > now
    if is_line(leg):
        return False
    kickoff = known_commence_times(game).loc[idx]
    if pd.notna(kickoff):
        return kickoff > now.tz_localize(None)
    updated = pd.Timestamp(data.CURRENT_OFFERS_PATH.stat().st_mtime, unit="s", tz="UTC")
    today = now.tz_convert(OWNER_ZONE).date().isoformat()
    return leg["date"] >= today and now - _BOARD_MAX_AGE <= updated <= now


def _current(legs: Sequence[Mapping], platform: str) -> bool:
    offers = data.load_current_offers()
    now = pd.Timestamp.now(tz="UTC")
    return all(_open_offer(leg, fixture_offers(leg, offers), platform, now) for leg in legs)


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
    """The typed quote, or a ``ValueError`` whose message tells the user what to fix."""
    positive = "Enter the app's full payout as a positive multiple."
    try:
        won = Decimal(all_hit)
    except InvalidOperation as exc:
        raise ValueError(positive) from exc
    if not won.is_finite() or won <= 0:
        raise ValueError(positive)
    payouts = {("win", 0, 0): won}
    for line in filter(str.strip, tiers.splitlines()):
        try:
            result, losses, pushes, payout = map(str.strip, line.split(","))
            lost, pushed, amount = int(losses), int(pushes), Decimal(payout)
        except (ValueError, InvalidOperation) as exc:
            raise ValueError("Use the payout tier format shown.") from exc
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
            except ValueError as exc:
                st.error(str(exc))
                return
            st.session_state[MIXED_QUOTE_KEY] = signature, quote
            st.rerun()


def active_payout_tiers(legs: Sequence[Mapping], platform: str) -> tuple[float, ...] | None:
    saved = st.session_state.get(_TIERS_KEY)
    if saved is None:
        return None
    signature, tiers = saved
    if signature == _signature(legs, platform) and _current(legs, platform):
        return tiers
    st.session_state.pop(_TIERS_KEY, None)
    return None


def render_entry_quote(legs: Sequence[Mapping], platform: str, *, key: str) -> None:
    """Quote the exact selected entry, including each supported partial payout."""
    if any(map(is_line, legs)):
        render_mixed_quote(legs, platform, key=key)
        return
    n = len(legs)
    if (
        n > UNDERDOG_FLEX_CAP
        or n < POWER_MAX_SIZE
        or (n == POWER_MAX_SIZE and platform == "Underdog")
    ):
        return
    if not _current(legs, platform):
        return
    signature = _signature(legs, platform)
    edit_key = f"{key}_tiers_{sha256(repr(signature).encode()).hexdigest()[:12]}"
    tiers = _tier_form(n, platform, edit_key)
    if tiers is not None:
        st.session_state[_TIERS_KEY] = signature, tiers
        st.rerun()
    if active_payout_tiers(legs, platform) is not None and st.button(
        "Remove payout quote", key=f"{key}_remove_quote"
    ):
        clear_quotes()
        st.rerun()


def _tier_form(n: int, platform: str, edit_key: str) -> tuple[float, ...] | None:
    labels = ["All hit"]
    if n > POWER_MAX_SIZE:
        labels.append("One miss")
        if n == UNDERDOG_FLEX_CAP or platform == "Sleeper":
            labels.append("Two misses")
    with st.expander("Enter in-app payout"), st.form(edit_key):
        fields = [st.text_input(label) for label in labels]
        submitted = st.form_submit_button("Use payout")
    if not submitted:
        return None
    try:
        values = tuple(Decimal(field) for field in fields)
    except InvalidOperation:
        st.error("Enter a number for each tier.")
        return None
    if any(not x.is_finite() or x <= 0 for x in values) or list(values) != sorted(
        values, reverse=True
    ):
        st.error("Enter positive payouts from largest to smallest.")
        return None
    return tuple(map(float, values))
