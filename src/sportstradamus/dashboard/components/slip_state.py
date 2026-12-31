"""The slip-state API — the session-state contract both builders read and write.

Plain (non-widget) ``st.session_state`` keys hold the active slip: its legs,
platform, builder type, bankroll, and the id of the locked slip being edited.
This module owns reopening a locked slip or a game script's preset, the
add/remove/clear primitives, and the **Lock it in!** persistence to
``user_slips.parquet``. The render layer lives in ``slip_builder``; the rail and
surfaces drive these functions. Money is ``Decimal`` from the bankroll widget to
the saved slip; legs are snapshotted from ``current_offers`` at seed/add time so
scoring never re-reads the frame.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.components.mixed_quote import active_payout_tiers, clear_quotes
from sportstradamus.dashboard.legs import find_offer_idx, fixture_offers, leg_cell_market
from sportstradamus.helpers import archive_market
from sportstradamus.helpers.io import upsert_user_slip
from sportstradamus.leg_schema import build_leg, game_key
from sportstradamus.prediction.team_legs import corr_key
from sportstradamus.strategies.slip_engine import SlipScore

LEGS = "slip_legs"
PLATFORM = "slip_platform"
BUILDER = "slip_builder"  # "constellation" | "simple"
BANKROLL = "slip_bankroll"
# The number widget hands back a float; the bankroll is cut to the cent as it comes in.
_CENT = Decimal("0.01")
EDIT_ID = "edit_slip_id"
# The press waiting on its second, as "<what> <which>" ("delete <slip id>", "edit <slip id>",
# "load <story> <preset>"): one that deletes a locked slip, or replaces legs the builder holds
# unlocked, only arms on its first.
_ARMED = "slip_press_armed"
# The replacing press that went through, for the run after it to carry out.
_CONFIRMED = "slip_press_confirmed"
# An armed Edit's and Load's label; an armed button shows its words.
REPLACE_ARMED_LABEL = "Press again to replace your slip"
_NOTICE = "slip_notice"
# The app every page opens on (owner, 12-24): its button leads the platform toggle.
DEFAULT_PLATFORM = "Underdog"


def init_slip_state() -> None:
    """Seed the plain (non-widget) slip-state keys once per session."""
    ss = st.session_state
    ss.setdefault(LEGS, [])
    ss.setdefault(PLATFORM, DEFAULT_PLATFORM)
    ss.setdefault(BUILDER, "constellation")
    ss.setdefault(BANKROLL, Decimal("1000"))
    ss.setdefault(EDIT_ID, None)


def notify(text: str) -> None:
    """Leave ``text`` for the next run to show: a toast sent just before a rerun can be dropped
    with the run that sent it.
    """
    st.session_state[_NOTICE] = text


def show_notice() -> None:
    """Show and forget what ``notify`` left. The shelf calls it, so it runs on every page."""
    if notice := st.session_state.pop(_NOTICE, None):
        st.toast(notice)


def bankroll_input(key: str = "_bankroll_widget") -> None:
    """Render the one global bankroll control; mirror it onto the plain slip key.

    Follows the app's widget-key→plain-key convention so the builders read a
    stable non-widget key (``slip_bankroll``) that every Kelly stake scales to.
    ``key`` exists because the mobile slip dock renders a second instance in the
    same run as the sidebar shelf's — two widgets can't share one key. Each instance
    shows the plain key and writes to it only when its own figure is edited, so the
    two never disagree.
    """
    ss = st.session_state

    def store() -> None:
        ss[BANKROLL] = Decimal(str(ss[key])).quantize(_CENT)

    ss[key] = float(ss[BANKROLL])
    st.number_input("Bankroll ($)", min_value=0.0, step=50.0, key=key, on_change=store)


def platform_toggle(platforms: Sequence[str], key: str, *, locked: bool = False) -> str:
    """The Underdog | Sleeper toggle an offer page filters by; one app's lines at a time.

    Opens on the app last chosen on any page (``entry_platform``), else the slip's, and stores
    the choice back there. ``locked`` shows the buttons but refuses a switch, as the Games page
    does while its slip holds legs.
    """
    ss = st.session_state
    options = sorted(platforms, key=lambda app: (app != DEFAULT_PLATFORM, app))
    preferred = ss.get("entry_platform", ss[PLATFORM])
    if preferred not in options:
        preferred = options[0]
    ss.entry_platform = st.segmented_control(
        "Platform",
        options,
        default=preferred,
        required=True,
        key=key,
        disabled=locked,
        label_visibility="collapsed",
    )
    return ss.entry_platform


def offer_indices(
    records: Sequence[Mapping], platform: str, offers: pd.DataFrame
) -> list[int | None]:
    """Each stored canonical leg's row in current offers, ``None`` where it moved or is gone."""
    # An absent offers snapshot loads as a frame with no ``League`` or ``Market`` column.
    if offers.empty:
        return [None] * len(records)
    # A leg is matched under the league's own market name (``leg_cell_market``) and the board
    # names a market by its platform's map (NHL ``AST``), so the board's side folds too.
    # A label its platform's map lacks reaches the board with no ``Market``: no leg matches it.
    league_keyed = offers.assign(
        Market=list(map(archive_market, offers["League"], offers["Market"].fillna("")))
    )
    return [
        find_offer_idx(
            {**record, "market": leg_cell_market(record)},
            fixture_offers(record, league_keyed),
            platform,
        )
        for record in records
    ]


def _legs_from_records(
    records: Sequence[Mapping], platform: str, offers: pd.DataFrame
) -> list[dict]:
    """Re-resolve stored canonical legs against current offers, dropping any that moved and
    telling the user how many.

    Refreshes every field (win_prob, fit_prob and boost drift as the market moves) from the
    live offer row rather than trusting the stored snapshot, matching the
    seed/add-time snapshot semantics everywhere else in this module.
    """
    legs = [
        build_leg(offers.loc[idx])
        for idx in offer_indices(records, platform, offers)
        if idx is not None
    ]
    if gone := len(records) - len(legs):
        notify(f"Dropped {gone} of {len(records)} legs no longer on the board")
    return legs


def disarm() -> None:
    """Stand down an armed press, so its next one only arms it again."""
    st.session_state.pop(_ARMED, None)


def armed(action: str) -> bool:
    return st.session_state.get(_ARMED) == action


def press_twice(action: str) -> bool:
    """Whether this press of ``action`` acts: the first arms it and the next one acts.

    Armed by what it does and to which slip: a deleted slip's place is taken by the next
    one's button, which a double click would otherwise press.
    """
    if armed(action):
        disarm()
        return True
    st.session_state[_ARMED] = action
    return False


def press_to_replace(action: str) -> None:
    """``on_click`` of a button that replaces the active slip's legs.

    Over an empty slip the press goes through; over legs it takes a second. The run that
    follows carries it out where ``replace_confirmed`` says so: a callback cannot change
    the page.
    """
    if not st.session_state[LEGS] or press_twice(action):
        st.session_state[_CONFIRMED] = action


def replace_confirmed(action: str) -> bool:
    """Whether the press before this run was ``action`` going through; read once."""
    if st.session_state.get(_CONFIRMED) != action:
        return False
    del st.session_state[_CONFIRMED]
    return True


def _slip_changed() -> None:
    clear_quotes()
    disarm()


def load_slip(slip_row: Mapping, offers: pd.DataFrame) -> None:
    """Reopen a locked slip in its builder for editing (re-lock updates in place)."""
    platform = slip_row["platform"]
    _slip_changed()
    st.session_state[LEGS] = _legs_from_records(slip_row["legs"], platform, offers)
    st.session_state[PLATFORM] = platform
    st.session_state.entry_platform = platform
    st.session_state[BUILDER] = slip_row["builder_type"]
    st.session_state[EDIT_ID] = slip_row["slip_id"]


def load_story(story_legs: Sequence[Mapping], platform: str, offers: pd.DataFrame) -> None:
    """Start a fresh constellation slip from a game script's preset.

    ``story_legs`` is ``current_game_stories.parquet``'s ``legs`` cell: canonical legs
    (``leg_schema.build_leg`` output), re-resolved against the live board.
    """
    _slip_changed()
    st.session_state[LEGS] = _legs_from_records(story_legs, platform, offers)
    st.session_state[PLATFORM] = platform
    st.session_state[BUILDER] = "constellation"
    st.session_state[EDIT_ID] = None


def holds_other_app(platform: str) -> bool:
    """Whether the slip already holds legs from an app other than ``platform``."""
    ss = st.session_state
    return bool(ss[LEGS]) and platform != ss[PLATFORM]


def add_to_simple_slip(row: Mapping) -> bool:
    """Carry an active slip between the two builders without replacing selected legs.

    Returns whether ``row`` joined the slip: a leg already on it, which a double click sends
    again, is not added twice. A caller offers no add while ``holds_other_app`` is true.
    """
    ss = st.session_state
    if not ss[LEGS]:
        ss[EDIT_ID] = None
        ss[PLATFORM] = row["Platform"]
    ss[BUILDER] = "simple"
    if _identity(build_leg(row)) in map(_identity, ss[LEGS]):
        return False
    add_leg(row)
    return True


def _identity(leg: Mapping) -> tuple:
    return game_key(leg), corr_key(leg, explicit_line=True)


def add_leg(row: Mapping) -> None:
    """Append an offer row to the active slip as it stands, whichever builder holds it."""
    _slip_changed()
    st.session_state[LEGS].append(build_leg(row))


def remove_leg(i: int) -> None:
    legs = st.session_state[LEGS]
    if 0 <= i < len(legs):
        _slip_changed()
        legs.pop(i)


def clear_slip() -> None:
    _slip_changed()
    st.session_state[LEGS] = []
    st.session_state[EDIT_ID] = None


def lock_in(score: SlipScore, headline: str, shrinkage: float) -> None:
    """Persist the active slip (pending) and reset the builder; the shelf re-reads it.

    ``legs`` is stored as the canonical structured-leg records themselves (the
    same shape ``nightly._grade_slip`` reads back for grading), not a
    display-string projection. ``ev`` (the fitted value, ``None`` on a slip the fit did
    not price) is stored beside ``model_ev`` (the model's claim).
    """
    legs = st.session_state[LEGS]
    games = set(map(game_key, legs))
    leagues = {leg["league"] for leg in legs}
    # The slip takes its id before the save: a second click can cut this run off between the
    # save and the clear, and the lock it repeats must replace the row, not add another.
    st.session_state[EDIT_ID] = st.session_state[EDIT_ID] or str(uuid.uuid4())
    row = {
        "slip_id": st.session_state[EDIT_ID],
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "builder_type": st.session_state[BUILDER],
        "platform": st.session_state[PLATFORM],
        "League": leagues.pop() if len(leagues) == 1 else "MULTI",
        "Game": legs[0]["game"] if len(games) == 1 else "MULTI",
        "legs": legs,
        "bet_size": int(score.bet_size),
        "play_type": score.play_type,
        "indep_p": score.indep_p,
        "joint_p": score.joint_p,
        "payout_multiplier": score.payout,
        "pricing_version": "entry_v1",
        "pair_modifier": math.prod(modifier for _, _, modifier in score.pair_mods),
        "payout_tiers": list(score.tiers),
        "payout_quoted": active_payout_tiers(legs, st.session_state[PLATFORM]) is not None,
        "payout_approximate": score.payout_approximate,
        "ev": score.ev,
        "model_ev": score.model_ev,
        "bankroll": st.session_state[BANKROLL],
        "stake": score.stake,
        "shrinkage": shrinkage,
        "headline": headline,
        "status": "pending",
    }
    if score.quote is not None:
        row["mixed_payouts"] = score.quote.records()
    upsert_user_slip(row)
    clear_slip()
    notify("Slip locked")
    st.rerun()
