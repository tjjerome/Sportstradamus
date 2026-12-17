"""The slip-state API — the session-state contract both builders read and write.

Plain (non-widget) ``st.session_state`` keys hold the active slip: its legs,
platform, builder type, bankroll, and the id of the locked slip being edited.
This module owns seeding (from a story or a locked slip), the
add/remove/clear primitives, and the **Lock it in!** persistence to
``user_slips.parquet``. The render layer lives in ``slip_builder``; the rail and
surfaces drive these functions. Money is ``Decimal`` at the scoring boundary;
legs are snapshotted from ``current_offers`` at seed/add time so scoring never
re-reads the frame.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.components.mixed_quote import MIXED_QUOTE_KEY
from sportstradamus.dashboard.legs import find_offer_idx, leg_cell_market
from sportstradamus.dashboard.slip_engine import SlipScore
from sportstradamus.helpers import archive_market
from sportstradamus.helpers.io import upsert_user_slip
from sportstradamus.leg_schema import build_leg

_LEGS = "slip_legs"
_PLATFORM = "slip_platform"
_BUILDER = "slip_builder"  # "constellation" | "simple"
_BANKROLL = "slip_bankroll"
_EDIT_ID = "edit_slip_id"


def init_slip_state() -> None:
    """Seed the plain (non-widget) slip-state keys once per session."""
    ss = st.session_state
    ss.setdefault(_LEGS, [])
    ss.setdefault(_PLATFORM, "Underdog")
    ss.setdefault(_BUILDER, "constellation")
    ss.setdefault(_BANKROLL, 1000.0)
    ss.setdefault(_EDIT_ID, None)


def bankroll_input(key: str = "_bankroll_widget") -> None:
    """Render the one global bankroll control; mirror it onto the plain slip key.

    Follows the app's widget-key→plain-key convention so the builders read a
    stable non-widget key (``slip_bankroll``) that every Kelly stake scales to.
    ``key`` exists because the mobile slip dock renders a second instance in the
    same run as the sidebar shelf's — two widgets can't share one key.
    """
    value = st.number_input(
        "Bankroll ($)",
        min_value=0.0,
        value=float(st.session_state[_BANKROLL]),
        step=50.0,
        key=key,
    )
    st.session_state[_BANKROLL] = value


def _legs_from_records(
    records: Sequence[Mapping], platform: str, offers: pd.DataFrame
) -> list[dict]:
    """Re-resolve stored canonical legs against current offers, dropping any that moved.

    Refreshes every field (win_prob, fit_prob and boost drift as the market moves) from the
    live offer row rather than trusting the stored snapshot, matching the
    seed/add-time snapshot semantics everywhere else in this module.
    """
    # An absent offers snapshot loads as a frame with no ``League`` or ``Market`` column.
    if offers.empty:
        return []
    # A leg is matched under the league's own market name (``leg_cell_market``) and the board
    # names a market by its platform's map (NHL ``AST``), so the board's side folds too.
    # A label its platform's map lacks reaches the board with no ``Market``: no leg matches it.
    league_keyed = offers.assign(
        Market=list(map(archive_market, offers["League"], offers["Market"].fillna("")))
    )
    out: list[dict] = []
    for record in records:
        market = leg_cell_market(record)
        idx = find_offer_idx({**record, "market": market}, league_keyed, platform)
        if idx is not None:
            out.append(build_leg(offers.loc[idx]))
    return out


def seed_from_story(story_legs: Sequence[Mapping], platform: str, offers: pd.DataFrame) -> None:
    """Populate the constellation builder from a story objective's leg list.

    ``story_legs`` is ``current_game_stories.parquet``'s ``legs`` cell — a list of canonical
    structured legs (``leg_schema.build_leg`` output), not a JSON string.
    """
    st.session_state.pop(MIXED_QUOTE_KEY, None)
    st.session_state[_LEGS] = _legs_from_records(story_legs, platform, offers)
    st.session_state[_PLATFORM] = platform
    st.session_state[_BUILDER] = "constellation"
    st.session_state[_EDIT_ID] = None


def load_slip(slip_row: Mapping, offers: pd.DataFrame) -> None:
    """Reopen a locked slip in its builder for editing (re-lock updates in place)."""
    platform = slip_row["platform"]
    st.session_state.pop(MIXED_QUOTE_KEY, None)
    st.session_state[_LEGS] = _legs_from_records(slip_row["legs"], platform, offers)
    st.session_state[_PLATFORM] = platform
    st.session_state[_BUILDER] = slip_row["builder_type"]
    st.session_state[_EDIT_ID] = slip_row["slip_id"]


def add_to_simple_slip(row: Mapping) -> None:
    """Board entry point: append an offer row to the cross-game simple slip.

    Starts a fresh simple slip when one isn't active; ignores a row off the
    slip's platform (a slip is single-platform).
    """
    ss = st.session_state
    if ss[_BUILDER] != "simple" or not ss[_LEGS]:
        ss[_LEGS] = []
        ss[_BUILDER] = "simple"
        ss[_EDIT_ID] = None
        ss[_PLATFORM] = row["Platform"]
    if row["Platform"] != ss[_PLATFORM]:
        return
    add_leg(row)


def add_leg(row: Mapping) -> None:
    """Append an offer row to the active slip as it stands, whichever builder holds it."""
    st.session_state.pop(MIXED_QUOTE_KEY, None)
    st.session_state[_LEGS].append(build_leg(row))


def remove_leg(i: int) -> None:
    legs = st.session_state[_LEGS]
    if 0 <= i < len(legs):
        st.session_state.pop(MIXED_QUOTE_KEY, None)
        legs.pop(i)


def clear_slip() -> None:
    st.session_state.pop(MIXED_QUOTE_KEY, None)
    st.session_state[_LEGS] = []
    st.session_state[_EDIT_ID] = None


def lock_in(score: SlipScore, headline: str, shrinkage: float) -> None:
    """Persist the active slip (pending) and reset the builder; the shelf re-reads it.

    ``legs`` is stored as the canonical structured-leg records themselves (the
    same shape ``nightly._grade_slip`` reads back for grading), not a
    display-string projection. ``ev`` (the fitted value, ``None`` on a slip the fit did
    not price) is stored beside ``model_ev`` (the model's claim).
    """
    legs = st.session_state[_LEGS]
    games = {leg["game"] for leg in legs}
    leagues = {leg["league"] for leg in legs}
    row = {
        "slip_id": st.session_state[_EDIT_ID] or str(uuid.uuid4()),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "builder_type": st.session_state[_BUILDER],
        "platform": st.session_state[_PLATFORM],
        "League": leagues.pop() if len(leagues) == 1 else "MULTI",
        "Game": games.pop() if len(games) == 1 else "MULTI",
        "legs": legs,
        "bet_size": int(score.bet_size),
        "play_type": score.play_type,
        "indep_p": score.indep_p,
        "joint_p": score.joint_p,
        "payout_multiplier": score.payout,
        "payout_approximate": score.payout_approximate,
        "ev": score.ev,
        "model_ev": score.model_ev,
        "bankroll": float(st.session_state[_BANKROLL]),
        "stake": float(score.stake),
        "shrinkage": shrinkage,
        "headline": headline,
        "status": "pending",
    }
    if score.quote is not None:
        row["mixed_payouts"] = score.quote.records()
    upsert_user_slip(row)
    clear_slip()
    st.rerun()
