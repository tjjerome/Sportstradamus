"""The slip's UI: the constellation builder's map value, the rails, the dock, the shelf, cards.

The constellation builder renders alone in a minimal script with the map's
``{seq, lit, detail}`` value landed in its session-state slot, as the component leaves it;
``slip_state.load_story`` and ``load_slip`` find a story's or a saved slip's stored legs on
the board again under the league's own market name, and ``slip_shrinkage`` reads a leg's
model cell. ``rail_lines`` reads a priced slip's EV before
its payout check, and ``slip_headline`` is a pure function of the canonical leg set. AppTests
render each component alone in a minimal script: the mobile dock refuses a pair the app
refuses and locks a priced slip with its fitted EV; the Board's simple builder
says why it won't lock; the locked-slip shelf shows a slip's EV and hands
its slips to the floating window; and the
mobile cards lead with the fitted win and EV, their Add seeding the simple slip.
"""

from __future__ import annotations

import json
import os
import re
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sportstradamus.dashboard.components import slip_state
from sportstradamus.dashboard.components.slip_builder import slip_shrinkage
from sportstradamus.dashboard.components.slip_readout import rail_lines
from sportstradamus.dashboard.components.slip_state import LEGS, load_slip, load_story
from sportstradamus.helpers.io import PAIR_MODIFIER_COLS
from sportstradamus.leg_schema import build_leg
from sportstradamus.prediction.team_legs import corr_key
from sportstradamus.strategies.kelly import NO_EVIDENCE_SHRINKAGE
from sportstradamus.strategies.slip_engine import SlipScore, modifier_map, slip_headline


def _offer(player, market, bet, line, game, team, platform, ev, pick=True):
    return {
        "Player": player,
        "Market": market,
        "Bet": bet,
        "Line": line,
        "Game": game,
        "Team": team,
        "Platform": platform,
        "Kelly": 0.0,
        "League": "NBA",
        "Date": "2026-06-14",
        "Win Prob": 0.6,
        "Boost": 2.0,
        "Fit Prob": ev / 2.0,
        "EV": ev,
        "Offer Fit Prob": ev / 2.0,
        "Fit Median": 11.0,
        "Pick": pick,
        "Main Line": True,
        "Market Level": "player",
    }


def _pool_df(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def setup_function() -> None:
    # A bare (no ScriptRunContext) st.session_state is a genuine process-wide global —
    # xdist reuses one worker process across several tests in this file, so the slip a
    # test loads into it must be reset here or a later test inherits it.
    st.session_state[LEGS] = []


_cb_SCRIPT = """
import streamlit as st
from sportstradamus.dashboard.components.slip_builder import render_constellation_builder
from sportstradamus.dashboard.components.slip_state import init_slip_state

init_slip_state()
render_constellation_builder(
    st.session_state["offers"], {}, {}, focus=("NBA", "2026-06-14", "NYK/SAS")
)
"""


def _star_map(offers: pd.DataFrame, **lenses: bool) -> AppTest:
    """The constellation builder over ``offers``, on NYK/SAS, under the lenses switched on."""
    at = AppTest.from_string(_cb_SCRIPT, default_timeout=15)
    at.session_state["offers"] = offers
    for lens, on in lenses.items():
        at.session_state[lens] = on
    at.run()
    assert not at.exception
    return at


def _overlays(at: AppTest) -> dict[str, list[str]]:
    """Each lens overlay the map draws, as the star keys on it."""
    [star_map] = [
        component
        for component in at.get("component_instance")
        if component.proto.component_name.endswith(".constellation")
    ]
    figure = json.loads(json.loads(star_map.proto.json_args)["figure_json"])
    return {
        trace["name"]: [card[0] for card in trace["customdata"]]
        for trace in figure["data"]
        if trace.get("name") in ("deep", "wider")
    }


# The focus game holds a leg the fit priced and one it did not; another game holds a priced leg.
_TWO_GAMES = _pool_df(
    _offer("A", "PTS", "Over", 25.5, "NYK/SAS", "NYK", "Underdog", 0.3),
    _offer("D", "REB", "Over", 8.5, "NYK/SAS", "SAS", "Underdog", 0.2)
    | {"EV": None, "Fit Prob": None},
    _offer("B", "AST", "Over", 6.5, "MIA/ORL", "MIA", "Underdog", 0.4),
)


def test_look_deeper_alone_draws_the_games_unpriced_leg_and_no_other_game():
    assert _overlays(_star_map(_TWO_GAMES, lens_deep=True, lens_wider=False)) == {
        "deep": ["D|REB|Over"]
    }


def test_look_wider_alone_draws_the_other_games_leg_and_no_deep_tier():
    assert _overlays(_star_map(_TWO_GAMES, lens_deep=False, lens_wider=True)) == {
        "wider": ["B|AST|Over"]
    }


def _emit(at: AppTest, seq: int, lit: dict[str, bool], detail: str | None = None) -> None:
    """Land a map value in the map's session-state slot and run the builder over it."""
    at.session_state["cb_constellation"] = {"seq": seq, "lit": lit, "detail": detail}
    at.run()
    assert not at.exception


def _players(at: AppTest) -> list[str]:
    return [leg["player"] for leg in at.session_state[LEGS]]


def test_apply_ignores_a_value_at_or_below_the_applied_seq():
    # The map's on_change and the apply right after the map both see each value.
    at = _star_map(_pool_df(_offer("A", "PTS", "Over", 25.5, "NYK/SAS", "NYK", "Underdog", 0.3)))
    assert not _players(at) and "cb_constellation_seq" not in at.session_state
    _emit(at, 5, {"A|PTS|Over": True})
    assert at.session_state["cb_constellation_seq"] == 5
    # Were either applied, it would take the star back out of the slip.
    for seq in (5, 4):
        _emit(at, seq, {"A|PTS|Over": False})
        assert _players(at) == ["A"]


def test_apply_lands_every_intent_one_value_carries():
    # Streamlit keeps only the newest value when it coalesces reruns, so quick clicks
    # arrive as one value.
    at = _star_map(
        _pool_df(
            _offer("A", "PTS", "Over", 25.5, "NYK/SAS", "NYK", "Underdog", 0.3),
            _offer("C", "REB", "Over", 8.5, "NYK/SAS", "SAS", "Underdog", 0.2),
        )
    )
    _emit(at, 1, {"A|PTS|Over": True})
    _emit(at, 2, {"A|PTS|Over": False, "C|REB|Over": True})
    assert _players(at) == ["C"]


def _no_dialog(monkeypatch) -> None:
    """Leave the offer dialog undrawn: an opened offer is read off the detail stack."""
    monkeypatch.setattr(
        "sportstradamus.dashboard.components.slip_builder.show_detail", lambda row, pool: None
    )


def test_apply_lands_intents_and_opens_detail_from_one_value(monkeypatch):
    _no_dialog(monkeypatch)
    offers = _pool_df(
        _offer("A", "PTS", "Over", 25.5, "NYK/SAS", "NYK", "Underdog", 0.3),
        _offer("C", "REB", "Over", 8.5, "NYK/SAS", "SAS", "Underdog", 0.2),
    )
    at = _star_map(offers)
    _emit(at, 1, {"A|PTS|Over": True}, detail="C|REB|Over")
    assert _players(at) == ["A"]
    assert offers.loc[at.session_state["detail_stack"][-1], "Player"] == "C"


def test_a_click_on_an_alternate_star_adds_that_rung_and_one_on_the_main_adds_the_main():
    # The alternate leads the pool, as an EV-sorted snapshot can put it.
    alt = {
        **_offer("A", "PTS", "Over", 23.5, "NYK/SAS", "NYK", "Underdog", 0.4),
        "Main Line": False,
    }
    at = _star_map(
        _pool_df(alt, _offer("A", "PTS", "Over", 25.5, "NYK/SAS", "NYK", "Underdog", 0.3))
    )
    _emit(at, 1, {"A|PTS|Over|23.5": True})
    assert [leg["line"] for leg in at.session_state[LEGS]] == [23.5]
    _emit(at, 2, {"A|PTS|Over|23.5": False, "A|PTS|Over": True})
    assert [leg["line"] for leg in at.session_state[LEGS]] == [25.5]


def test_open_offer_detail_resolves_a_wider_dot_against_the_full_offers_frame(monkeypatch):
    # A sky star's row carries no frame index: the wider lens hands the map plain records.
    _no_dialog(monkeypatch)
    at = _star_map(_TWO_GAMES, lens_wider=True)
    _emit(at, 1, {}, detail="B|AST|Over")
    assert _TWO_GAMES.loc[at.session_state["detail_stack"][-1], "Player"] == "B"


def _board_row(player: str, market: str | None, league: str, platform: str) -> dict:
    return _offer(player, market, "Over", 0.5, "AAA/BBB", "AAA", platform, 0.1) | {"League": league}


def test_slip_shrinkage_reads_a_legs_cell_under_the_leagues_own_market_name(monkeypatch):
    # model_stats names a cell by the league's key and a leg names its market as the board does.
    cells = pd.DataFrame(
        [("NHL", "assists", 0.4), ("NBA", "fantasy points prizepicks", 0.25), ("NBA", "PTS", 0.9)],
        columns=["league", "market", "kelly_shrinkage"],
    )
    monkeypatch.setattr(
        "sportstradamus.dashboard.components.slip_builder.load_model_stats", lambda: cells
    )
    skater = _board_row("Skater", "AST", "NHL", "Underdog")
    guard = _board_row("Guard", "fantasy points underdog", "NBA", "Underdog")
    wing = _board_row("Wing", "PTS", "NBA", "Underdog")

    assert slip_shrinkage([build_leg(skater | {"Stat": "assists"})]) == 0.4
    # A leg saved while the board's Stat copied its Market holds the board's name in both.
    assert slip_shrinkage([build_leg(skater)]) == 0.4
    assert slip_shrinkage([build_leg(guard), build_leg(wing)]) == 0.25


def _stored_leg(player: str, label: str, stat: str, league: str, platform: str) -> dict:
    """A leg as a story or a saved slip stores it: the platform's label, the league's key."""
    return build_leg(_board_row(player, label, league, platform) | {"Stat": stat})


def _story_slip(legs: list[dict], platform: str, board: pd.DataFrame) -> list[dict]:
    """The slip a story's stored ``legs`` seed against ``board``."""
    load_story(legs, platform, board)
    return st.session_state[LEGS]


def test_stored_legs_find_their_board_row_under_the_leagues_own_market_name():
    # The board names a market by its platform's map and a stored leg by its league's own
    # key: NHL assists is AST on the board and assists on the leg, so matched name for name
    # a story's leg was dropped as it seeded the slip.
    board = _pool_df(
        _board_row("Skater", "AST", "NHL", "Underdog"),
        _board_row("Winger", "PTS", "NHL", "Sleeper"),
        _board_row("Guard", "fantasy points underdog", "NBA", "Underdog"),
    )
    underdog = [
        _stored_leg("Skater", "Assists", "assists", "NHL", "Underdog"),
        _stored_leg("Guard", "Fantasy Points", "fantasy points prizepicks", "NBA", "Underdog"),
        _stored_leg("Skater", "Goals", "goals", "NHL", "Underdog"),  # no such row on the board
        _stored_leg("Winger", "Points", "points", "NHL", "Underdog"),  # Sleeper's row only
    ]
    sleeper = [_stored_leg("Winger", "points", "points", "NHL", "Sleeper")]

    # Each leg comes back as the board's own row, under the board's name for the market.
    assert [(leg["player"], leg["market"]) for leg in _story_slip(underdog, "Underdog", board)] == [
        ("Skater", "AST"),
        ("Guard", "fantasy points underdog"),
    ]
    assert [(leg["player"], leg["market"]) for leg in _story_slip(sleeper, "Sleeper", board)] == [
        ("Winger", "PTS")
    ]
    # A saved slip's legs were snapshotted from the board, so they carry its names already.
    saved = [build_leg(row) for row in board.to_dict("records") if row["Platform"] == "Underdog"]
    assert _story_slip(saved, "Underdog", board) == saved
    assert not _story_slip(saved, "Underdog", board.assign(Date="2026-06-15"))


def test_a_reopened_slip_reads_the_fit_off_the_board():
    """A slip locked before the fit stored legs with no fit_prob, ev or pick; reopening it
    for edit rebuilds each leg from its board row, so the slip prices on the fit."""
    board = _pool_df(
        _offer("A", "PTS", "Over", 25.5, "NYK/SAS", "NYK", "Underdog", 0.96),
        _offer("B", "REB", "Over", 8.5, "NYK/SAS", "SAS", "Underdog", 0.9, pick=False),
    )
    stored = [
        {k: v for k, v in build_leg(row).items() if k not in ("fit_prob", "ev", "pick")}
        for row in board.to_dict("records")
    ]
    slip = {"platform": "Underdog", "legs": stored, "builder_type": "constellation"}
    load_slip(slip | {"slip_id": "s1"}, board)
    assert [(leg["fit_prob"], leg["ev"], leg["pick"]) for leg in st.session_state[LEGS]] == [
        (0.48, 0.96, True),
        (0.45, 0.9, False),
    ]


def test_slip_shrinkage_without_a_cell_is_the_no_evidence_prior(monkeypatch):
    # No stats, a stats frame without the leg's cell, and a cell whose skill is unmeasured all
    # read as "no evidence": the Kelly prior that stakes near zero, never full trust.
    leg = build_leg(_board_row("Wing", "PTS", "NBA", "Underdog"))
    columns = ["league", "market", "kelly_shrinkage"]
    for cells in (
        pd.DataFrame(),
        pd.DataFrame([("NHL", "assists", 0.4)], columns=columns),
        pd.DataFrame([("NBA", "PTS", float("nan"))], columns=columns),
    ):
        monkeypatch.setattr(
            "sportstradamus.dashboard.components.slip_builder.load_model_stats",
            lambda cells=cells: cells,
        )
        assert slip_shrinkage([leg]) == NO_EVIDENCE_SHRINKAGE


def _leg(player: str, fit_prob: float | None) -> dict:
    return {
        "player": player,
        "market": "PTS",
        "bet": "Over",
        "line": 25.5,
        "league": "NBA",
        "date": "2026-07-16",
        "game": "NYK/BOS",
        "fit_prob": fit_prob,
    }


def _score(ev: float | None, joint_p: float | None, *, pair_mods: tuple = ()) -> SlipScore:
    return SlipScore(
        ev=ev,
        indep_p=joint_p,
        joint_p=joint_p,
        payout=3.5,
        model_ev=1.204,
        bet_size=2,
        play_type="Power",
        stake=Decimal("0"),
        payout_approximate=False,
        pair_mods=pair_mods,
    )


def test_a_priced_slip_leads_with_ev_then_checks_the_payout():
    legs = [_leg("Jalen Brunson", 0.52), _leg("Jayson Tatum", 0.5)]
    assert rail_lines(_score(0.946, 0.27), legs) == [
        "EV 0.95 · Kelly stake $0 · joint 27%",
        "Worth a bet if the app pays at least 3.70x (we assume 3.50x).",
        "Legs here share a game, so this value is unproven until you check the app's payout "
        "against that number.",
    ]


_OFFERS = pd.DataFrame(
    [
        {
            "Player": "Jayson Tatum",
            "Bet": "Over",
            "Line": 28.5,
            "Market": "PTS",
            "Game": "BOS/PHI",
            "Team": "BOS",
            "Opponent": "PHI",
            "Position": "F1",
        },
        {
            "Player": "Jayson Tatum",
            "Bet": "Over",
            "Line": 8.5,
            "Market": "REB",
            "Game": "BOS/PHI",
            "Team": "BOS",
            "Opponent": "PHI",
            "Position": "F1",
        },
        {
            "Player": "Joel Embiid",
            "Bet": "Under",
            "Line": 30.5,
            "Market": "PTS",
            "Game": "BOS/PHI",
            "Team": "PHI",
            "Opponent": "BOS",
            "Position": "C1",
        },
        {
            "Player": "Nikola Jokic",
            "Bet": "Over",
            "Line": 9.5,
            "Market": "AST",
            "Game": "DEN/MIA",
            "Team": "DEN",
            "Opponent": "MIA",
            "Position": "C1",
        },
        {
            "Player": "Nikola Jokic",
            "Bet": "Over",
            "Line": 12.5,
            "Market": "REB",
            "Game": "DEN/MIA",
            "Team": "DEN",
            "Opponent": "MIA",
            "Position": "C1",
        },
    ]
).assign(League="NBA", Date="2026-06-13")
_OFFERS["Stat"] = _OFFERS["Market"]


def _hd_leg(player, bet, line, market):
    return {
        "league": "NBA",
        "player": player,
        "bet": bet,
        "line": line,
        "market": market,
        "stat": market,
    }


# A: a Tatum-driven BOS/PHI slip.
_SLIP_A = [
    _hd_leg("Jayson Tatum", "Over", 28.5, "PTS"),
    _hd_leg("Jayson Tatum", "Over", 8.5, "REB"),
    _hd_leg("Joel Embiid", "Under", 30.5, "PTS"),
]


# B: a different leg-set entirely (Jokic in DEN/MIA) → a different subject/string.
_SLIP_B = [
    _hd_leg("Nikola Jokic", "Over", 9.5, "AST"),
    _hd_leg("Nikola Jokic", "Over", 12.5, "REB"),
]


def test_headline_path_independent():
    h_a = slip_headline(_SLIP_A, _OFFERS)
    assert h_a  # the Tatum family headlines — a real, non-empty string
    h_b = slip_headline(_SLIP_B, _OFFERS)
    assert h_b != h_a  # editing to a different leg-set changes the story
    h_a_again = slip_headline(_SLIP_A, _OFFERS)
    assert h_a_again == h_a  # ...and editing back reproduces it byte-for-byte


def test_headline_order_independent():
    h_a = slip_headline(_SLIP_A, _OFFERS)
    assert slip_headline(list(reversed(_SLIP_A)), _OFFERS) == h_a


_SCRIPT = """
import streamlit as st
from sportstradamus.dashboard.components.slip_dock import render_slip_dock
from sportstradamus.dashboard.components.slip_state import init_slip_state

init_slip_state()
render_slip_dock()
"""


def _dk_leg(player: str, market: str, team: str) -> dict:
    return {
        "player": player,
        "team": team,
        "market": market,
        "stat": market,
        "bet": "Over",
        "line": 25.5,
        "league": "NBA",
        "game": "NYK/BOS",
        "date": "2026-07-16",
        "platform": "Underdog",
        "win_prob": 0.60,
        "boost": 1.0,
        "push_prob": 0.0,
        "kelly": 0.05,
        "fit_prob": 0.55,
        "ev": 0.95,
        "pick": False,
    }


def _dock_test(legs: list[dict], *, open_sheet: bool = False) -> AppTest:
    at = AppTest.from_string(_SCRIPT, default_timeout=15)
    at.session_state["slip_legs"] = legs
    if open_sheet:
        at.session_state["slip_dock_open"] = True
    at.run()
    assert not at.exception
    return at


def test_refused_pair_blocks_the_lock(monkeypatch, tmp_path):
    """A pair Underdog refuses: the bar says so, the sheet warns, and the lock is off."""
    legs = [_dk_leg("Jalen Brunson", "PTS", "NYK"), _dk_leg("Jayson Tatum", "PTS", "BOS")]
    mods = tmp_path / "current_pair_modifiers.parquet"
    pd.DataFrame(
        [["Underdog", "NBA", "2026-07-16", "NYK/BOS", *sorted(corr_key(leg) for leg in legs), 0.0]],
        columns=PAIR_MODIFIER_COLS,
    ).to_parquet(mods)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_PAIR_MODIFIERS_PATH", mods)

    at = _dock_test(legs, open_sheet=True)
    assert "won't pair" in " ".join(m.value for m in at.markdown)
    assert any("won't pair" in w.value for w in at.warning)
    assert at.button(key="slip_dock_lock").disabled


def test_the_slip_says_when_it_is_a_locked_one_reopened():
    """Locking a reopened slip replaces it, and nothing on the slip said it was one."""
    notice = "Editing a locked slip · locking replaces it"
    at = _dock_test(
        [_dk_leg("Jalen Brunson", "PTS", "NYK"), _dk_leg("Jayson Tatum", "PTS", "BOS")],
        open_sheet=True,
    )
    assert notice not in [caption.value for caption in at.caption]
    at.session_state["edit_slip_id"] = "s1"
    at.run()
    assert notice in [caption.value for caption in at.caption]


def test_the_dock_toggle_says_what_its_press_does():
    """In its hover title and, for a screen reader, in its label: the chevron is its icon."""
    at = _dock_test([_dk_leg("Jalen Brunson", "PTS", "NYK")])
    for says, chevron in (("Open the slip", "expand_less"), ("Close the slip", "expand_more")):
        toggle = at.button(key="slip_dock_toggle")
        assert (toggle.help, toggle.label) == (says, says)
        assert toggle.proto.icon == f":material/{chevron}:"
        toggle.click().run()
        if says == "Open the slip":
            remove = at.button(key="slip_dock_rm_0")
            assert (remove.label, remove.proto.icon) == ("Remove leg", ":material/close:")


def test_lock_stores_the_fitted_ev_beside_the_model_ev(monkeypatch, tmp_path):
    """A priced slip locks with its ev and its model_ev; an unpriced one with no ev."""
    path = tmp_path / "user_slips.parquet"
    monkeypatch.setattr("sportstradamus.helpers.io.USER_SLIPS_PATH", path)
    priced = [_dk_leg("Jalen Brunson", "PTS", "NYK"), _dk_leg("Jayson Tatum", "PTS", "BOS")]
    unpriced = [priced[0], priced[1] | {"fit_prob": None, "ev": None}]
    for legs in (priced, unpriced):
        at = _dock_test(legs, open_sheet=True)
        at.button(key="slip_dock_lock").click().run()
        assert not at.exception
    slips = pd.read_parquet(path)
    assert slips["pricing_version"].eq("entry_v1").all()
    assert slips.iloc[0]["payout_tiers"].tolist() == [3.5]
    assert slips.iloc[0]["pair_modifier"] == 1
    assert slips["ev"].tolist()[0] == pytest.approx(3.5 * 0.55**2)
    assert pd.isna(slips["ev"].tolist()[1])
    assert slips["model_ev"].tolist() == pytest.approx([3.5 * 0.6**2] * 2)


def test_a_typed_bankroll_and_its_stake_are_saved_to_the_cent(monkeypatch, tmp_path):
    """The bankroll typed into the widget and the stake the bar shows reach the saved slip as
    dollars and cents, never as floats."""
    path = tmp_path / "user_slips.parquet"
    monkeypatch.setattr("sportstradamus.helpers.io.USER_SLIPS_PATH", path)
    legs = [_dk_leg("Jalen Brunson", "PTS", "NYK"), _dk_leg("Jayson Tatum", "PTS", "BOS")]
    at = _dock_test([leg | {"fit_prob": 0.62} for leg in legs], open_sheet=True)
    at.number_input(key="_bankroll_dock").set_value(2500.5).run()
    shown = next(m.value for m in at.markdown if "slip-dock-line" in m.value and "legs" in m.value)
    at.button(key="slip_dock_lock").click().run()
    assert not at.exception
    assert at.session_state["slip_bankroll"] == Decimal("2500.50")
    stored = pq.read_schema(path)
    assert [str(stored.field(col).type) for col in ("bankroll", "stake")] == [
        "decimal128(12, 2)"
    ] * 2
    [slip] = pd.read_parquet(path).to_dict("records")
    assert str(slip["bankroll"]) == "2500.50"
    assert slip["stake"] > 0
    assert str(slip["stake"]) == shown.rsplit("$", 1)[1].removesuffix("</div>")


def test_a_second_click_on_lock_it_in_saves_the_slip_once(monkeypatch, tmp_path):
    """Streamlit cuts a run off at its next session-state read when another click arrives, so
    the second half of a double click can land between the save and the slip's clearing."""
    path = tmp_path / "user_slips.parquet"
    monkeypatch.setattr("sportstradamus.helpers.io.USER_SLIPS_PATH", path)
    at = _dock_test(
        [_dk_leg("Jalen Brunson", "PTS", "NYK"), _dk_leg("Jayson Tatum", "PTS", "BOS")],
        open_sheet=True,
    )
    with monkeypatch.context() as cut:
        cut.setattr(slip_state, "clear_slip", st.rerun)
        at.button(key="slip_dock_lock").click().run()
    assert len(pd.read_parquet(path)) == 1
    at.button(key="slip_dock_lock").click().run()
    assert not at.exception
    assert len(pd.read_parquet(path)) == 1
    assert at.session_state["slip_legs"] == []
    assert at.session_state["edit_slip_id"] is None


def test_locking_clearing_and_deleting_a_slip_each_say_so(monkeypatch, tmp_path):
    """On a phone the shelf is folded away, so a locked slip and a cleared one look the same:
    the dock goes. The notice is read once and names what was done."""
    path = tmp_path / "user_slips.parquet"
    monkeypatch.setattr("sportstradamus.helpers.io.USER_SLIPS_PATH", path)
    monkeypatch.setattr("sportstradamus.dashboard.data.USER_SLIPS_PATH", path)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", tmp_path / "absent")
    st.cache_data.clear()
    legs = [_dk_leg("Jalen Brunson", "PTS", "NYK"), _dk_leg("Jayson Tatum", "PTS", "BOS")]
    at = AppTest.from_string(
        _sh_SCRIPT + _SCRIPT.replace("init_slip_state()", ""), default_timeout=15
    )
    at.session_state["slip_dock_open"] = True

    def press(key: str) -> list[str]:
        at.button(key=key).click().run()
        assert not at.exception
        return [toast.value for toast in at.toast]

    for key, said in (("slip_dock_clear", "Slip cleared"), ("slip_dock_lock", "Slip locked")):
        at.session_state["slip_legs"] = list(legs)
        at.run()
        assert not at.toast
        assert press(key) == [said]
    [slip_id] = pd.read_parquet(path)["slip_id"]
    assert press(f"shelf_del_{slip_id}") == []
    assert press(f"shelf_confirm_del_{slip_id}") == ["Slip deleted"]
    at.run()
    assert not at.toast


def test_the_bankroll_typed_in_the_dock_and_in_the_sidebar_is_one_number(monkeypatch, tmp_path):
    """A phone draws the bankroll twice, in the sidebar shelf and in the dock's sheet. A
    figure typed in either shows in both and sizes the stake on the bar and in the sheet."""
    monkeypatch.setattr("sportstradamus.dashboard.data.USER_SLIPS_PATH", tmp_path / "absent")
    st.cache_data.clear()
    at = AppTest.from_string(
        _sh_SCRIPT + _SCRIPT.replace("init_slip_state()", ""), default_timeout=15
    )
    at.session_state["slip_legs"] = [
        _dk_leg("Jalen Brunson", "PTS", "NYK") | {"fit_prob": 0.62},
        _dk_leg("Jayson Tatum", "PTS", "BOS") | {"fit_prob": 0.62},
    ]
    at.session_state["slip_dock_open"] = True
    at.run()

    def bar_stake() -> str:
        bar = next(
            m.value for m in at.markdown if "slip-dock-line" in m.value and "legs" in m.value
        )
        return bar.rsplit("$", 1)[1].removesuffix("</div>")

    stakes = {}
    for typed_in, other, bankroll in (
        ("_bankroll_dock", "_bankroll_widget", 2000.0),
        ("_bankroll_widget", "_bankroll_dock", 500.0),
    ):
        at.number_input(key=typed_in).set_value(bankroll).run()
        assert not at.exception
        assert at.number_input(key=other).value == bankroll
        assert at.session_state["slip_bankroll"] == bankroll
        stakes[bankroll] = Decimal(bar_stake())
    # Each stake is rounded to the cent, so the two are four to one only nearly.
    assert float(stakes[2000.0] / stakes[500.0]) == pytest.approx(4, rel=0.05)


_sm_SCRIPT = """
import pandas as pd
import streamlit as st
from sportstradamus.dashboard.components.slip_builder import render_simple_builder
from sportstradamus.dashboard.components.slip_state import init_slip_state

init_slip_state()
render_simple_builder({}, st.session_state["mods"])
"""


def _sm_leg(player: str, market: str, team: str) -> dict:
    return {
        "player": player,
        "team": team,
        "market": market,
        "stat": market,
        "bet": "Over",
        "line": 25.5,
        "league": "NBA",
        "game": "NYK/BOS",
        "date": "2026-07-16",
        "platform": "Underdog",
        "win_prob": 0.60,
        "boost": 1.0,
        "push_prob": 0.0,
        "kelly": 0.05,
        "fit_prob": 0.55,
        "ev": 0.95,
        "pick": False,
    }


def _refused(*legs: dict) -> dict:
    return modifier_map(
        pd.DataFrame(
            [
                [
                    "Underdog",
                    "NBA",
                    "2026-07-16",
                    "NYK/BOS",
                    *sorted(corr_key(leg) for leg in legs),
                    0.0,
                ]
            ],
            columns=PAIR_MODIFIER_COLS,
        )
    )


def _builder(legs: list[dict], mods: dict) -> AppTest:
    at = AppTest.from_string(_sm_SCRIPT, default_timeout=15)
    at.session_state["slip_legs"] = legs
    at.session_state["slip_builder"] = "simple"
    at.session_state["mods"] = mods
    at.run()
    assert not at.exception
    return at


def test_same_player_slip_says_why_it_cannot_lock():
    """prophecize refuses a player paired with himself; the pair note skips that pair,
    so the distinct-player warning is the reason on screen."""
    legs = [_sm_leg("Jalen Brunson", "PTS", "NYK"), _sm_leg("Jalen Brunson", "AST", "NYK")]
    at = _builder(legs, _refused(*legs))
    assert [w.value for w in at.warning] == [
        "Two legs share a player — each leg needs a distinct player."
    ]
    assert at.button(key="sb_lock").disabled


def test_a_line_without_a_player_of_each_team_says_why_it_cannot_lock():
    """The Board relaxes the both-teams rule, never the line rule; the line has no model
    chance, so the slip prices on its fit."""
    records = json.loads(Path("tests/golden/fixtures/team_leg_records.json").read_text())
    line = build_leg(records[0] | {"Platform": "Underdog", "Game": "BOS/NYK"})
    tatum = _sm_leg("Jayson Tatum", "PTS", "BOS") | {"game": "BOS/NYK", "date": "2026-12-04"}
    at = _builder([tatum, line], {})
    assert [w.value for w in at.warning] == [
        "A game line needs a player of each of its teams beside it."
    ]
    assert at.button(key="sb_lock").disabled
    assert at.caption[0].value.startswith("EV ")


_sh_SCRIPT = """
from sportstradamus.dashboard.components.locked_shelf import render_locked_shelf
from sportstradamus.dashboard.components.slip_state import init_slip_state

init_slip_state()
render_locked_shelf()
"""


_LEG = {"player": "Jalen Brunson", "market": "PTS", "bet": "Over", "line": 25.5, "league": "NBA"}


def _slip(slip_id: str, **overrides) -> dict:
    return {
        "slip_id": slip_id,
        "saved_at": f"2026-11-2{slip_id[-1]}T12:00:00",
        "builder_type": "constellation",
        "platform": "Underdog",
        "legs": [_LEG, _LEG | {"player": "Jayson Tatum"}],
        "bet_size": 2,
        "play_type": "Power",
        "payout_multiplier": 3.5,
        "model_ev": 1.2,
        "stake": 12.0,
        "headline": "",
        "status": "pending",
    } | overrides


def _shelf(monkeypatch, tmp_path, slips: list[dict], board: pd.DataFrame | None = None) -> AppTest:
    """The shelf over ``slips``; with no ``board`` the offers snapshot is absent."""
    path = tmp_path / "user_slips.parquet"
    pd.DataFrame(slips).to_parquet(path)
    offers_path = tmp_path / "offers.parquet"
    if board is not None:
        board.to_parquet(offers_path)
    monkeypatch.setattr("sportstradamus.helpers.io.USER_SLIPS_PATH", path)
    monkeypatch.setattr("sportstradamus.dashboard.data.USER_SLIPS_PATH", path)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", offers_path)
    st.cache_data.clear()
    at = AppTest.from_string(_sh_SCRIPT, default_timeout=15)
    at.run()
    assert not at.exception
    return at


def test_shelf_shows_the_model_ev_only_on_a_slip_with_no_fitted_ev(monkeypatch, tmp_path):
    """The newer slip (s2, listed first) carries its ev; the older one predates the fit."""
    at = _shelf(monkeypatch, tmp_path, [_slip("s1"), _slip("s2", ev=0.97, stake=0.0)])
    numbers = [c.value for c in at.caption if c.value.startswith("3.50x")]
    assert numbers == [
        "3.50x · EV 0.97 · $0.00 · pending",
        "3.50x · Model EV 1.20 · $12.00 · pending",
    ]


def test_slip_detail_shows_the_fitted_ev_alone(monkeypatch, tmp_path):
    at = _shelf(monkeypatch, tmp_path, [_slip("s1"), _slip("s2", ev=0.97)])
    at.button(key="shelf_view_s2").click().run()
    assert not at.exception
    strip = next(m.value for m in at.markdown if 'class="stat-strip"' in m.value)
    cells = re.findall(r'stat-label">([^<]*)</div><div class="stat-value">([^<]*)<', strip)
    assert cells == [("Payout", "3.50x"), ("EV", "0.97"), ("Stake", "$12.00")]


def test_reopening_a_slip_says_how_many_legs_left_the_board(monkeypatch, tmp_path):
    """Relocking a reopened slip replaces it, so legs the board no longer posts must not go
    missing without a word. A slip the board still holds whole reopens silently."""
    game = ("NYK/SAS", "NYK")
    board = _pool_df(_offer("Jalen Brunson", "PTS", "Over", 25.5, *game, "Underdog", 0.96))
    posted = build_leg(board.iloc[0])
    gone = build_leg(_offer("Josh Hart", "AST", "Over", 4.5, *game, "Underdog", 0.9))
    slips = [_slip("s1", legs=[posted, gone]), _slip("s2", legs=[posted])]
    monkeypatch.setattr(st, "switch_page", lambda _page: st.rerun())
    at = _shelf(monkeypatch, tmp_path, slips, board)
    dropped = "Dropped 1 of 2 legs no longer on the board"
    for slip_id, said in (("s1", [dropped]), ("s2", [])):
        at.session_state[LEGS] = []
        at.run()
        at.button(key=f"shelf_edit_{slip_id}").click().run()
        assert not at.exception
        assert [leg["player"] for leg in at.session_state[LEGS]] == ["Jalen Brunson"]
        assert [toast.value for toast in at.toast] == said


def test_reopening_a_slip_over_legs_not_yet_locked_takes_a_second_press(monkeypatch, tmp_path):
    """Edit replaces the builder's legs, which it once did without a word. Over an empty
    builder one press reopens the slip; over legs the first only arms, as the shelf's Delete
    does."""
    game = ("NYK/SAS", "NYK")
    board = _pool_df(
        _offer("Jalen Brunson", "PTS", "Over", 25.5, *game, "Underdog", 0.96),
        _offer("Josh Hart", "AST", "Over", 4.5, *game, "Underdog", 0.9),
    )
    brunson, hart = (build_leg(row) for row in board.to_dict("records"))
    monkeypatch.setattr(st, "switch_page", lambda _page: st.rerun())
    at = _shelf(monkeypatch, tmp_path, [_slip("s1", legs=[brunson])], board)

    def press(key: str) -> tuple[list[str], str | None]:
        at.button(key=key).click().run()
        assert not at.exception
        return [leg["player"] for leg in at.session_state[LEGS]], at.session_state["edit_slip_id"]

    at.session_state[LEGS] = [hart]
    at.run()
    assert press("shelf_edit_s1") == (["Josh Hart"], None)
    # Short enough for the sidebar's width, which cut the Games page's longer wording.
    assert at.button(key="shelf_confirm_edit_s1").label == "Press again to replace"
    assert press("shelf_confirm_edit_s1") == (["Jalen Brunson"], "s1")


def test_a_shelf_slip_is_deleted_on_the_second_press_of_its_own_button(monkeypatch, tmp_path):
    """A delete moves the next slip's button under the pointer. The first press only arms, for
    its own slip: a double press takes one slip and leaves the next, and arming another slip,
    viewing one or reopening one stands the first down."""
    monkeypatch.setattr(st, "switch_page", lambda _page: st.rerun())
    at = _shelf(monkeypatch, tmp_path, [_slip(f"s{i}") for i in range(1, 5)])

    def press(button: str, slip_id: str) -> tuple[list[str], list[str]]:
        """The slips whose delete is armed after a press, and the slips left."""
        at.button(key=f"shelf_{button}_{slip_id}").click().run()
        assert not at.exception
        armed = [b.key[-2:] for b in at.button if b.label == "Press again to delete"]
        return armed, list(pd.read_parquet(tmp_path / "user_slips.parquet")["slip_id"])

    # Each button's label is its word, for a screen reader; the symbol is its icon.
    named = {(b.key[6:-3], b.label, b.proto.icon) for b in at.button if b.key.endswith("_s4")}
    assert named == {
        ("view", "View", ":material/visibility:"),
        ("edit", "Edit", ":material/edit:"),
        ("del", "Delete", ":material/delete:"),
    }
    everything, rest = ["s1", "s2", "s3", "s4"], ["s1", "s2", "s3"]
    assert press("del", "s4") == (["s4"], everything)
    assert at.button(key="shelf_confirm_del_s4").proto.icon == ":material/delete:"
    assert press("confirm_del", "s4") == ([], rest)
    assert press("del", "s3") == (["s3"], rest)
    assert press("del", "s2") == (["s2"], rest)
    assert press("view", "s1") == ([], rest)
    assert press("del", "s2") == (["s2"], rest)
    assert press("edit", "s1") == ([], rest)


def test_shelf_floats_each_apps_slips_and_names_a_line_only_off_the_main_one(monkeypatch, tmp_path):
    """The floating window reads a leg as last name, market and side. The app opens a market
    on its main line, so a line is named only on an alternate and on a leg the board no
    longer holds; a game line reads as the slip names it. The default app leads, each app's
    slips newest first as the shelf lists them."""
    game = ("NYK/SAS", "NYK")
    board = _pool_df(
        _offer("Jalen Brunson", "PTS", "Over", 25.5, *game, "Underdog", 0.96),
        _offer("Jaren Jackson Jr.", "REB", "Under", 6.5, *game, "Underdog", 0.9)
        | {"Main Line": False},
        _offer("Jalen Brunson", "PTS", "Over", 24.5, *game, "Sleeper", 0.96),
    )
    brunson, jackson, sleeper = (build_leg(row) for row in board.to_dict("records"))
    gone = build_leg(_offer("Josh Hart", "AST", "Over", 4.5, *game, "Underdog", 0.9))
    records = json.loads(Path("tests/golden/fixtures/team_leg_records.json").read_text())
    line = build_leg(records[0] | {"Platform": "Underdog", "Game": "BOS/NYK"})
    slips = [
        _slip("s1", legs=[brunson, jackson, gone, line], play_type="Flex", stake=7.5),
        _slip("s2", legs=[brunson]),
        _slip("s3", platform="Sleeper", legs=[sleeper]),
    ]
    at = _shelf(monkeypatch, tmp_path, slips, board)
    assert not at.get("component_instance")

    at.toggle(key="shelf_float").set_value(True).run()
    assert not at.exception
    [drawn] = at.get("component_instance")
    payload = json.loads(drawn.proto.json_args)["payload"]
    main = {"label": "Brunson Points", "side": "O", "line": ""}
    assert list(payload) == ["Underdog", "Sleeper"]
    assert payload == {
        "Underdog": [
            {"head": "Power · $12.00", "legs": [main]},
            {
                "head": "Flex · $7.50",
                "legs": [
                    main,
                    {"label": "Jackson Rebounds", "side": "U", "line": "6.5"},
                    {"label": "Hart Assists", "side": "O", "line": "4.5"},
                    {"label": "BOS Under 114.5 Points", "side": "", "line": ""},
                ],
            },
        ],
        "Sleeper": [{"head": "Power · $12.00", "legs": [main]}],
    }


_oc_SCRIPT = """
import pandas as pd
import streamlit as st
from sportstradamus.dashboard.components.deep_dive import init_detail_state
from sportstradamus.dashboard.components.offer_cards import render_offer_cards
from sportstradamus.dashboard.components.slip_state import init_slip_state

init_slip_state()
init_detail_state()
df = pd.DataFrame(st.session_state["_fixture_rows"])
render_offer_cards(df)
"""


def _rows(n: int) -> list[dict]:
    return [
        {
            "League": "NBA",
            "Match": "NYK vs BOS",
            "Player": f"Player {i}",
            "Market": "PTS",
            "Stat": "PTS",
            "Market Display": "Points",
            "Bet": "Over",
            "Line": 20.5 + i,
            "Boost": 1.0,
            "Win Prob": 0.55,
            "Fit Prob": 0.52,
            "EV": 0.95,
            "Pick": True,
            "Consensus Edge": 2.0,
            "Platform": "Underdog",
            "Game": "NYK/BOS",
            "Team": "NYK",
            "Date": "2026-07-16",
            "Model EV": 1.05,
            "Projection": 23.456,
            "Fit Mean": 23.412,
            "Fit Median": 22.987,
            "Kelly": 0.03,
            "Push Prob": 0.0,
            "Main Line": True,
            "Starts": float("nan"),
            "Slip Corr": float("nan"),
        }
        for i in range(n)
    ]


def _card_test(rows: list[dict]) -> AppTest:
    at = AppTest.from_string(_oc_SCRIPT, default_timeout=15)
    at.session_state["_fixture_rows"] = rows
    at.run()
    assert not at.exception
    return at


def test_add_seeds_simple_slip_and_a_second_click_adds_nothing():
    at = _card_test(_rows(3))
    for added, offer in enumerate((0, 0, 1)):
        at.button(key=f"offer_card_add_{offer}").click().run()
        assert not at.exception
        assert [leg["player"] for leg in at.session_state["slip_legs"]] == (
            ["Player 0", "Player 1"][: added or 1]
        )
    assert at.session_state["slip_builder"] == "simple"


def test_card_leads_with_the_fitted_win_and_ev_and_shows_the_fits_projection():
    """The ring's numerals read the fitted EV and Win %; a leg the fit did not price shows a
    dash. The hover title carries Kelly and the projection, the median of the fit's
    distribution, the one the deep dive draws, not its mean nor the model's own, "—" where none
    was drawn."""
    rows = _rows(3)
    rows[1] |= {"Fit Prob": None, "EV": None, "Pick": False, "Fit Median": None}
    rows[2] |= {"Fit Median": None}
    priced, unpriced, undrawn = (m.value for m in _card_test(rows).markdown)
    assert 'title="EV 0.950 · Win 52.0% · Kelly 3.0% · Proj 22.99"' in priced
    assert "</svg><b>0.950</b>52%</span>" in priced
    assert 'title="EV — · Win — · Proj —"' in unpriced
    assert "</svg><b>—</b>—</span>" in unpriced
    assert 'title="EV 0.950 · Win 52.0% · Kelly 3.0% · Proj —"' in undrawn
    assert "Model EV" not in priced + unpriced
    # A phone shows no hover title, so the ring is a disclosure: a tap, or Enter on it, opens
    # the figures the card does not show under it, and a card with none has nothing to open.
    assert "</span></summary><div>Kelly 3.0% · Proj 22.99</div></details>" in priced
    assert "<div>Kelly 3.0%</div></details>" in undrawn
    assert "<details>" in priced and "<details>" not in unpriced


def test_a_player_card_wears_the_cached_face_or_the_initials_and_a_line_card_neither(
    monkeypatch,
):
    """The face rides as a data URI where this box cached one, the player's initials where it
    did not, and a line, whose ``Player`` is a team code, wears no disc."""
    rows = _rows(3)
    rows[2] |= {
        "Market Level": "game",
        "Game Market": "total",
        "Game Window": "full",
        "Player": "NYK",
    }
    monkeypatch.setattr(
        "sportstradamus.dashboard.components.offer_cards.headshot_uris",
        lambda page: {"Player 0": "data:image/png;base64,AAAA"},
    )
    cards = _card_test(rows).markdown
    assert all(card.allow_html for card in cards)
    face, initials, line = (card.value for card in cards)
    assert '<img class="shot" alt="" src="data:image/png;base64,AAAA"><div>' in face
    assert '<span class="shot">P1</span><div><div class="oc-title">Player 1</div>' in initials
    assert 'class="shot"' not in line


@pytest.mark.slow
def test_max_quote_is_bound_to_selected_legs_and_five_uses_flex(monkeypatch, tmp_path):
    legs = [
        _sm_leg(f"Player {i}", "PTS", ("NYK", "BOS")[i % 2])
        | {"platform": "Sleeper", "boost": 1.8, "opp_boost": 1.8}
        for i in range(5)
    ]
    offers = tmp_path / "offers.parquet"
    players = pd.DataFrame([{key.title(): value for key, value in leg.items()} for leg in legs])
    clocks = players.iloc[:2].assign(Platform="Underdog", Commence="2099-07-16 20:00:00+00:00")
    pd.concat([players, clocks], ignore_index=True).to_parquet(offers)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", offers)
    at = AppTest.from_string(_sm_SCRIPT, default_timeout=15)
    at.session_state["slip_legs"] = legs
    at.session_state["slip_platform"] = "Sleeper"
    at.session_state["mods"] = {}
    at.run()
    assert not at.exception
    assert any("5/5" in c.value and "3/5" in c.value for c in at.caption)
    at.button(key="sb_rm_4").click().run()
    assert at.button(key="sb_lock").disabled
    assert any("Max" in c.value for c in at.caption)
    at.text_input[0].set_value("11")
    next(b for b in at.button if b.label == "Use payout").click().run()
    assert not at.exception
    assert not at.button(key="sb_lock").disabled
    assert any("11.00x" in c.value for c in at.caption)
    at.button(key="sb_rm_3").click().run()
    assert not any("11.00x" in c.value for c in at.caption)


@pytest.mark.slow
def test_no_clock_requires_a_fresh_board_and_never_overrides_a_known_start(monkeypatch, tmp_path):
    legs = [
        _sm_leg(f"Player {i}", "PTS", ("NYK", "BOS")[i % 2])
        | {"platform": "Sleeper", "date": "2099-07-16", "boost": 1.8}
        for i in range(4)
    ]
    offers = tmp_path / "offers.parquet"
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", offers)
    players = pd.DataFrame([{key.title(): value for key, value in leg.items()} for leg in legs])
    players.to_parquet(offers)
    at = AppTest.from_string(_sm_SCRIPT, default_timeout=15)
    at.session_state["slip_legs"] = legs
    at.session_state["slip_platform"] = "Sleeper"
    at.session_state["mods"] = {}
    at.run()
    assert not at.exception
    assert any(b.label == "Use payout" for b in at.button)
    os.utime(offers, (0, 0))
    at.run()
    assert not any(b.label == "Use payout" for b in at.button)
    started = players.iloc[:1].assign(Platform="Underdog", Commence="2000-01-01T01:00:00Z")
    pd.concat([players, started], ignore_index=True).to_parquet(offers)
    at.run()
    assert not at.exception
    assert not any(b.label == "Use payout" for b in at.button)
    players.assign(Game="NYK/CHI").to_parquet(offers)
    at.run()
    assert not at.exception
    assert not any(b.label == "Use payout" for b in at.button)


def _combo_slip(monkeypatch, tmp_path) -> list[dict]:
    """A game total beside a player of each team, every one still on the board."""
    line = _sm_leg("NYK", "match points", "NYK") | {
        "line": 221.5,
        "level": "game",
        "game_market": "total",
        "game_window": "full",
        "game_outcome": "over",
        "game_tie": "loss",
        "game_option_id": "over-221.5",
        "boost": 1.85,
    }
    legs = [line, _sm_leg("Jalen Brunson", "PTS", "NYK"), _sm_leg("Jayson Tatum", "PTS", "BOS")]
    offers = tmp_path / "offers.parquet"
    board = pd.DataFrame([{key.title(): value for key, value in leg.items()} for leg in legs])
    board = board.rename(columns={"Game_Option_Id": "Game Option ID", "Level": "Market Level"})
    board.assign(Commence="2099-07-16 20:00:00+00:00").to_parquet(offers)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", offers)
    return legs


@pytest.mark.slow
def test_a_typed_combo_quote_prices_the_slip_and_a_malformed_one_says_what_to_fix(
    monkeypatch, tmp_path
):
    legs = _combo_slip(monkeypatch, tmp_path)
    at = AppTest.from_string(_sm_SCRIPT, default_timeout=15)
    at.session_state["slip_legs"] = legs
    at.session_state["slip_platform"] = "Underdog"
    at.session_state["mods"] = {}
    at.run()
    assert not at.exception

    def submit(all_hit: str, tiers: str, verified: bool = True) -> None:
        at.text_input[0].set_value(all_hit)
        at.text_area[0].set_value(tiers)
        at.checkbox[0].set_value(verified)
        next(b for b in at.button if b.label == "Use quote").click().run()
        assert not at.exception

    def estimated() -> bool:
        return any(c.value.startswith("Estimated payout") for c in at.caption)

    submit("6.5", "", verified=False)
    assert [w.value for w in at.warning] == [
        "Confirm the remaining payouts before using the quote."
    ]
    assert estimated()

    positive = "Enter the app's full payout as a positive multiple."
    layout = "Use the payout tier format shown."
    picks = "A payout tier contains an invalid result or pick count."
    once = "Enter each payout tier once with a nonnegative payout."
    refused = [
        ("abc", "", positive),
        ("-2", "", positive),
        ("6.5", "win, 1, 0", layout),
        ("6.5", "win, one, 0, 1.25", layout),
        ("6.5", "win, 1, 0, a lot", layout),
        ("6.5", "win, 3, 0, 1.25", picks),
        ("6.5", "tie, 1, 0, 1.25", picks),
        ("6.5", "win, 1, 0, 1.25\nwin, 1, 0, 1.5", once),
        ("6.5", "win, 1, 0, -1", once),
    ]
    for all_hit, tiers, message in refused:
        submit(all_hit, tiers)
        assert [e.value for e in at.error] == [message], (all_hit, tiers)
        assert estimated()

    submit("6.5", "win, 1, 0, 1.25")
    assert not at.error
    # Every leg is fitted at 0.55 and no pair is on record: all three hit, or the line and
    # one player.
    ev = 0.55**3 * 6.5 + 0.55 * 2 * 0.55 * 0.45 * 1.25
    assert f"Quoted payout 6.50x · EV {ev:.2f}" in [c.value for c in at.caption]


def test_a_combo_quote_entered_in_the_docks_sheet_prices_the_bar_above_it(monkeypatch, tmp_path):
    """The bar is drawn before the sheet's form is read, so the quote has to redraw it."""
    at = _dock_test(_combo_slip(monkeypatch, tmp_path), open_sheet=True)

    def bar() -> str:
        return next(
            m.value for m in at.markdown if "slip-dock-line" in m.value and "legs" in m.value
        )

    # Every leg is fitted at 0.55 and no pair is on record.
    quoted = f"3 legs · EV {0.55**3 * 13:.2f} · "
    assert quoted not in bar()
    at.text_input[0].set_value("13")
    at.checkbox[0].set_value(True)
    next(b for b in at.button if b.label == "Use quote").click().run()
    assert not at.exception
    assert quoted in bar()
    assert at.button(key="slip_dock_lock")
