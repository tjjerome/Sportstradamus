"""The fit's distribution from a scoring run to the dashboard, which draws each curve again.

A run prices each player offer alone, then draws one curve a player-market across every line
both apps post of it (``blend/fit_curve``) and reads each offer's ``Fit Prob`` off it, with the
curve's ``Fit Mean`` and ``Fit Median``. The board snapshot and the simulation's legs sidecar
must carry all that curve reads, so the dashboard's own loaders hand ``fit_curve.curve`` the
same curve back. The made-up league of the simulation's tests plays the games
(``simulation_world``).
"""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from sportstradamus import simulation
from sportstradamus.blend import ev_stamp, fit_curve, live_fit
from sportstradamus.blend.ev_stamp import price_curves, stamp_records
from sportstradamus.dashboard import data as dashboard_data
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.helpers.io import SIM_LEG_KEYS
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.prediction import cli, persist
from sportstradamus.simulation import store
from tests.golden.simulation_world import RUN, World
from tests.golden.test_ev_stamp import _Ladder

pytestmark = pytest.mark.usefixtures("blank_consensus")

SEASON = {"NFL": SimpleNamespace(more_games=[])}
EARLY_DAY, LATE_DAY = "2026-12-06", "2026-12-07"
# The served model's and the books' distributions as a scored record carries them: a SkewNormal
# for a back's yards, and a NegBin for his carries, which no book quotes, warped by the recal
# map of a cdf_recal_isotonic cell.
_YARDS = {
    "Dist": "SkewNormal",
    "CV": 0.25,
    "Projection": 70.0,
    "Model Param": 17.0,
    "Served Skew": 0.6,
    "Book Base Mean": 68.0,
    "Book Param": 16.0,
    "Book Skew": 0.3,
}
_CARRIES = {
    "Dist": "NegBin",
    "CV": 0.3,
    "Projection": 6.5,
    "Model Param": 12.0,
    "Model PIT Recal": json.dumps({"x": [0.0, 0.5, 1.0], "y": [0.0, 0.6, 1.0]}),
}
_KICKER = _YARDS | {"Projection": 9.0, "Model Param": 4.0, "Book Base Mean": 9.5, "Book Param": 4.0}
_WITHHELD = _YARDS | {"Model Version": BOOK_FALLBACK_VERSION, "Projection": 66.0}
# Each app's payouts of an even pick.
_PAYOUT = {"Underdog": UNDERDOG_BOOST_BASELINE, "Sleeper": 1.85}
_OFFERS = {
    # Player, team, game date, the app's label, line, side, the model's chance of it, shapes.
    "Underdog": [
        ("home back", "HOM", EARLY_DAY, "Rushing Yards", 72.5, "Over", 0.47, _YARDS),
        ("home back", "HOM", EARLY_DAY, "Rushing Yards", 72.5, "Under", 0.53, _YARDS),
        ("home back", "HOM", EARLY_DAY, "Rushing Attempts", 7.0, "Over", 0.48, _CARRIES),
        ("near back", "NEAR", LATE_DAY, "Rushing Yards", 69.5, "Over", 0.51, _YARDS),
        # The game lists no kicker: the simulation prices him nothing.
        ("home kicker", "HOM", EARLY_DAY, "Rushing Yards", 10.5, "Over", 0.45, _KICKER),
        ("far back", "FAR", LATE_DAY, "Rushing Yards", 64.5, "Under", 0.52, _WITHHELD),
    ],
    # Sleeper posts the home back's yards and carries at lines of its own.
    "Sleeper": [
        ("home back", "HOM", EARLY_DAY, "rushing_yards", 66.5, "Under", 0.44, _YARDS),
        ("home back", "HOM", EARLY_DAY, "rushing_attempts", 6.5, "Over", 0.55, _CARRIES),
    ],
}
_QUOTED = RUN - pd.Timedelta(minutes=10)
_RUNGS = ["entity", "book", "line", "p_over", "observed_at"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    made_up = World()
    monkeypatch.setattr(store, "SIM_DRAWS_DIR", tmp_path / "sim_draws")
    monkeypatch.setattr(simulation, "LEAGUES", {"NFL": made_up})
    simulation._run.cache_clear()
    return made_up


@pytest.fixture(autouse=True)
def fit_table(tmp_path, monkeypatch):
    """The nightly table: every pillar earns a weight in each stratum the offers sit in."""
    weights = {
        "A": {"w_book": 0.5, "w_model": 0.4, "w_fb": 0.3, "w_sim": 0.6},
        "C": {"w_model": 0.4, "w_sim": 0.6},
    }
    stratum = {"league": "NFL", "kind": "underdog_even", "level": "player"}
    rows = [
        dict.fromkeys(live_fit.FIT_COLS, np.nan)
        | stratum
        | terms
        | {"book_class": book_class, "cov": (0.01 * np.eye(len(terms))).ravel().tolist()}
        for book_class, terms in weights.items()
    ]
    path = tmp_path / "live_fit.parquet"
    pd.DataFrame(rows).to_parquet(path)
    monkeypatch.setattr(ev_stamp, "LIVE_FIT_PATH", path)


def _records(platform: str) -> list[dict]:
    """One app's offers as ``finalize_records`` hands them to the stamp: even picks."""
    payout = _PAYOUT[platform]
    return [
        dict.fromkeys(SCORED_RECORD_COLS, np.nan)
        | {
            "League": "NFL",
            "Market Level": "player",
            "Player": player,
            "Team": team,
            "Date": day,
            "Market": label,
            "Line": line,
            "Bet": bet,
            "Boost": payout,
            "Boost_Over": payout,
            "Boost_Under": payout,
            "Win Prob": win_prob,
            "Model EV": win_prob * payout,
            "Model Version": "nfl.v1",
        }
        | shapes
        for player, team, day, label, line, bet, win_prob, shapes in _OFFERS[platform]
    ]


def _stamped(world: World) -> dict[str, list[dict]]:
    """Each app's records with one run's offer stamp: a sportsbook quotes Underdog's yards."""
    early = [("home back", "dk", 72.5, 0.45, _QUOTED), ("home kicker", "dk", 10.5, 0.40, _QUOTED)]
    late = [("near back", "dk", 69.5, 0.50, _QUOTED), ("far back", "dk", 64.5, 0.55, _QUOTED)]
    ladder = _Ladder(
        {
            ("NFL", "rushing yards", EARLY_DAY): pd.DataFrame(early, columns=_RUNGS),
            ("NFL", "rushing yards", LATE_DAY): pd.DataFrame(late, columns=_RUNGS),
        }
    )
    archive = SimpleNamespace(
        get_ladder_rungs=ladder.get_ladder_rungs, get_team_quotes=world.get_team_quotes
    )
    records = {platform: _records(platform) for platform in _OFFERS}
    for platform, stamped in records.items():
        stamp_records(stamped, platform, RUN, archive, SEASON)
    return records


def _frame(records: dict[str, list[dict]]) -> pd.DataFrame:
    return pd.concat([pd.DataFrame(stamped) for stamped in records.values()], ignore_index=True)


def _board(
    tmp_path, monkeypatch, records: dict[str, list[dict]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Persist the records as prophecize does; read both files back through the dashboard."""
    for module in (persist, dashboard_data):
        for name in [n for n in vars(module) if n.startswith("CURRENT_") and n.endswith("_PATH")]:
            monkeypatch.setattr(module, name, tmp_path / getattr(module, name).name)
    offers = pd.concat(
        [
            cli._name_markets(pd.DataFrame(stamped), platform).assign(Platform=platform)
            for platform, stamped in records.items()
        ],
        ignore_index=True,
    )
    persist.write_current_sim_legs(simulation.legs(RUN), offers)
    persist.write_current_offers(offers, pd.DataFrame(), ["NFL"], list(records))
    st.cache_data.clear()
    return dashboard_data.load_current_offers(), dashboard_data.load_current_sim_legs()


def test_the_dashboard_draws_each_player_markets_curve_again_from_the_snapshot_and_its_legs(
    world, tmp_path, monkeypatch
):
    records = _stamped(world)
    price_curves(records, RUN)
    board, legs = _board(tmp_path, monkeypatch, records)

    legs = legs.set_index(SIM_LEG_KEYS)
    assert len(board) == sum(map(len, _OFFERS.values()))
    assert board[["Fit Prob", "Fit Mean", "Fit Median"]].notna().all(axis=None)
    for key, rows in board.groupby(SIM_LEG_KEYS):
        curve = fit_curve.curve(rows, legs.loc[key] if key in legs.index else None)
        reads = [curve.win(line, bet) for line, bet in zip(rows["Line"], rows["Bet"], strict=True)]
        np.testing.assert_allclose(reads, rows["Fit Prob"], atol=1e-9)
        np.testing.assert_allclose(rows["Fit Mean"], curve.mean, atol=1e-9)
        np.testing.assert_allclose(rows["Fit Median"], curve.median, atol=1e-9)
    # Both apps' lines of the home back's yards and carries are read off one curve each, which
    # moved their prices off each offer's own.
    both_apps = board[board["Player"].eq("home back")].groupby("Stat")
    assert both_apps["Platform"].nunique().tolist() == [2, 2]
    assert both_apps["Fit Median"].nunique().tolist() == [1, 1]
    moved = board.loc[board["Player"].eq("home back"), ["Fit Prob", "Offer Fit Prob"]]
    assert not np.allclose(moved["Fit Prob"], moved["Offer Fit Prob"])
    # Every pillar shares in some curve, the simulation through a leg the sidecar kept.
    found = [key in legs.index for key in board[SIM_LEG_KEYS].itertuples(index=False, name=None)]
    assert (board[["Model Share", "Book Share"]] > 0).any().all()
    assert (board.loc[found, "Sim Share"] > 0).any()
    # The game lists no kicker: he has no leg, and the simulation no share of his curve.
    unlisted = board.loc[~np.array(found), ["Player", "Sim Share"]]
    assert unlisted.to_numpy().tolist() == [["home kicker", 0.0]]
    # An offer's two sides are read off one curve, so their chances are complements.
    sides = board.pivot_table(
        values="Fit Prob", index=["Player", "Market", "Line", "Platform"], columns="Bet"
    ).dropna()
    assert len(sides) == 1
    assert sides.sum(axis=1).tolist() == pytest.approx([1.0], abs=1e-12)


def test_a_curve_that_fails_leaves_every_offer_its_own_price_and_pick(world, monkeypatch, caplog):
    records = _stamped(world)
    stamped = _frame(records)

    def broken(offers, legs):
        raise RuntimeError("no curve")

    monkeypatch.setattr(fit_curve, "stamp", broken)
    with caplog.at_level(logging.ERROR, logger="log"):
        price_curves(records, RUN)

    pd.testing.assert_frame_equal(_frame(records), stamped)
    assert stamped[["Fit Mean", "Fit Median"]].isna().all(axis=None)
    assert stamped["Fit Prob"].tolist() == stamped["Offer Fit Prob"].tolist()
    (logged,) = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert logged.exc_info


def test_the_legs_sidecar_keeps_the_legs_the_boards_offers_name_on_all_four_keys(
    tmp_path, monkeypatch
):
    path = tmp_path / "current_sim_legs.parquet"
    monkeypatch.setattr(persist, "CURRENT_SIM_LEGS_PATH", path)
    named = ("NFL", EARLY_DAY, "home back", "rushing yards")
    # The leg the offer names, then one off it on each key: a platform that failed after its
    # stamp leaves such legs behind.
    keys = [
        named,
        ("NHL", *named[1:]),
        ("NFL", LATE_DAY, *named[2:]),
        ("NFL", EARLY_DAY, "near back", "rushing yards"),
        (*named[:3], "carries"),
    ]
    values, mass = np.array([60.0, 75.5, 81.25]), np.array([0.25, 0.5, 0.25])
    legs = pd.DataFrame(keys, columns=SIM_LEG_KEYS).assign(
        Values=[values] * len(keys), Mass=[mass] * len(keys)
    )
    offers = pd.DataFrame([named, named], columns=SIM_LEG_KEYS).assign(Bet=["Over", "Under"])

    persist.write_current_sim_legs(legs, offers)

    written = pd.read_parquet(path)
    assert written.columns.tolist() == [*SIM_LEG_KEYS, "Values", "Mass"]
    assert written[SIM_LEG_KEYS].to_numpy().tolist() == [list(named)]
    np.testing.assert_array_equal(written.at[0, "Values"], values)
    np.testing.assert_array_equal(written.at[0, "Mass"], mass)

    # A run whose every platform failed hands over no offer frame at all.
    persist.write_current_sim_legs(legs, pd.DataFrame())

    empty = pd.read_parquet(path)
    assert empty.empty and empty.columns.tolist() == [*SIM_LEG_KEYS, "Values", "Mass"]
