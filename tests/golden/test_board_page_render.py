"""AppTest for the Board: it opens on all offers ranked by contextual EV.

The offers mix two picks with legs the board did not pick. The pick the model likes more
(Model EV 1.10, the only positive Kelly among the picks) has the lower EV, and the leg with
the highest EV is no pick, so a Board that ranks or filters on the model's claim, or on EV
alone, comes out in a different order.

The grid's Projection is the median of the fit's distribution (``Fit Median``), the one the
deep dive draws, and a click opens the very offer clicked, read back by its hidden
``Offer Row``. Its Model tab draws the curve of the offer's whole player-market, every line on
either app, whatever the board's filters leave in view.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sportstradamus.blend import fit_curve
from sportstradamus.helpers.io import SIM_LEG_KEYS

_APP = Path("src/sportstradamus/dashboard/app.py").resolve()


_LINE_RECORDS = Path("tests/golden/fixtures/team_leg_records.json")


_BASE = {
    "League": "NBA",
    "Date": "2026-07-04",
    "Team": "NYK",
    "Opponent": "SAS",
    "Home": False,
    "Game": "NYK/SAS",
    "Market": "PTS",
    "Stat": "points",
    "Platform": "Underdog",
    "Bet": "Over",
    "Line": 20.5,
    "Consensus Line": 20.5,
    "Boost": 1.0,
    "Win Prob": 0.55,
    "Projection": 23.456,
    "Fit Mean": 22.413,
    "Fit Median": 21.987,
    # The record's shapes and shares its curve was drawn from, which the deep dive draws again:
    # the served model's alone, the books having priced none.
    "Model Version": "nba.v1",
    "Dist": "SkewNormal",
    "CV": 0.25,
    "Gate": np.nan,
    "Model Param": np.nan,
    "Served Skew": 0.3,
    "Model PIT Recal": None,
    "Book Base Mean": np.nan,
    "Book Param": np.nan,
    "Book Skew": np.nan,
    "Book Gate": np.nan,
    "Model Share": 1.0,
    "Book Share": 0.0,
    "Sim Share": 0.0,
    # The Knicks' moneyline chance, which the dialog's context strip prints.
    "Moneyline": 0.38,
    "Market EV": 1.0,
    "Kelly": 0.0,
    "Star": 1.0,
}


def _offer(player: str, fit: float, ev: float, model_ev: float, *, pick: bool = False) -> dict:
    return {
        **_BASE,
        "Player": player,
        "Offer Fit Prob": fit,
        "Fit Prob": fit,
        "Fit Prob Low": fit - 0.04,
        "EV": ev,
        "Model EV": model_ev,
        "Pick": pick,
    }


_OFFERS = [
    _offer("C. Unpriced", np.nan, np.nan, 1.20),
    _offer("B. Pick", 0.50, 0.915, 1.10, pick=True) | {"Kelly": 0.05, "Fit Median": np.nan},
    _offer("D. Unpriced", np.nan, np.nan, 0.90),
    _offer("A. Pick", 0.52, 0.95, 1.02, pick=True),
    _offer("E. Passed", 0.54, 0.99, 0.85),
]


# Two lines of one player's market on one app; the higher line's higher EV ranks it first.
_TWO_LINES = [
    _offer("A. Pick", 0.54, 0.99, 1.10, pick=True) | {"Line": 22.5},
    _offer("A. Pick", 0.52, 0.95, 1.02, pick=True),
]


# The fixture's team, matchup and game lines as the snapshot carries them, beside the
# player rows (the writer stamps every row's level).
_LINES = [
    row | {"Platform": "Underdog", "Game": "BOS/NYK"}
    for row in json.loads(_LINE_RECORDS.read_text())
]


_MIXED = [row | {"Market Level": "player"} for row in _OFFERS] + _LINES


def _board(monkeypatch, tmp_path, snapshot=_OFFERS, *, mobile: bool = False) -> AppTest:
    offers = tmp_path / "current_offers.parquet"
    pd.DataFrame(snapshot).to_parquet(offers)
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", offers)
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    if mobile:
        at.session_state["_force_mobile"] = True
    at.run()
    at.switch_page("surfaces/board.py")
    at.run()
    assert not at.exception
    return at


def _grids(at: AppTest) -> list:
    return [c for c in at.get("component_instance") if "AgGrid" in c.proto.component_name]


def _grid_rows(at: AppTest) -> pd.DataFrame:
    rows = next(arg for arg in _grids(at)[0].proto.special_args if arg.key == "data")
    return pa.ipc.open_stream(rows.arrow_dataframe.data.data).read_all().to_pandas()


def _grid_defs(at: AppTest) -> dict[str, dict]:
    """The grid's column definitions by field, a ``JsCode`` as its ``::JSCODE::`` text."""
    options = json.loads(_grids(at)[0].proto.json_args)["gridOptions"]
    return {column["field"]: column for column in options["columnDefs"]}


def _markets(at: AppTest, level: str) -> AppTest:
    """The board over every lens's rows (the lines are no picks) at ``level``."""
    at.selectbox(key="board_lens").set_value("All")
    at.segmented_control(key="board_level").set_value(level).run()
    assert not at.exception
    return at


def test_board_opens_on_all_in_ev_order_and_can_filter_to_picks(monkeypatch, tmp_path):
    at = _board(monkeypatch, tmp_path)
    assert at.selectbox(key="board_lens").value == "All"
    assert _grid_rows(at)["Player"].tolist()[:3] == ["E. Passed", "A. Pick", "B. Pick"]
    at.selectbox(key="board_lens").set_value("Picks").run()
    assert _grid_rows(at)["Player"].tolist() == ["A. Pick", "B. Pick"]


def test_board_projection_is_the_fits_median_between_the_line_and_the_payout(monkeypatch, tmp_path):
    """The projection is the median of the fit's distribution, in the line's own units: not a
    second EV, not the distribution's mean and not the model's own served mean; a row with no
    fit distribution reads "—"."""
    at = _board(monkeypatch, tmp_path)
    rows = _grid_rows(at).set_index("Player", drop=False)
    assert list(rows.columns).count("Projection") == 1
    assert rows.loc["A. Pick", "Projection"] == 21.99
    assert np.isnan(rows.loc["B. Pick", "Projection"])
    assert not {"Fit Mean", "Fit Median"} & set(rows.columns)
    order = list(rows.columns)
    assert order.index("Line") < order.index("Projection") < order.index("Boost")
    assert "'—'" in _grid_defs(at)["Projection"]["valueFormatter"]
    assert "Model EV" not in [slider.label for slider in at.slider]


def _priced(rows: list[dict]) -> pd.DataFrame:
    """The rows priced off their player-market's one curve, as a scoring run stamps them."""
    offers = pd.DataFrame(rows)
    curves = fit_curve.stamp(offers, pd.DataFrame(columns=[*SIM_LEG_KEYS, "Values", "Mass"]))
    return offers.assign(
        **{
            "Fit Prob": curves["Curve Prob"],
            "Fit Mean": curves["Fit Mean"],
            "Fit Median": curves["Fit Median"],
        }
    )


def test_a_picks_model_tab_draws_its_player_markets_curve_over_both_apps(monkeypatch, tmp_path):
    """The platform filter shows Underdog alone, yet the dialog draws the one curve of its
    player-market from every line in the snapshot, Sleeper's too: the tab's Win % is the
    board's 52 %, read off that curve, not the 54 % the fit gave the Underdog offer alone."""
    snapshot = _priced(
        [
            _offer("A. Pick", 0.54, 0.95, 1.02, pick=True),
            _offer("A. Pick", 0.50, 0.92, 1.00) | {"Platform": "Sleeper", "Boost": 1.8},
        ]
    )
    at = _board(monkeypatch, tmp_path, snapshot)
    assert _grid_rows(at)["Platform"].tolist() == ["Underdog"]
    at.session_state["detail_stack"] = [0]
    at.session_state["corr_nav"] = True
    at.run()
    assert not at.exception

    numbers = {m.label: m.value for m in at.metric if m.label in ("Win %", "Projection")}
    assert numbers == {"Win %": "52.0%", "Projection": f"{snapshot.at[0, 'Fit Median']:.2f}"}


@pytest.mark.parametrize("as_returned", [float, str])
def test_a_click_opens_the_offer_clicked_not_another_line_of_its_market(
    monkeypatch, tmp_path, as_returned
):
    """A click on the lower of two lines of one player's market opens that line, with the EV
    and Win % the board showed on its row, and offers that line to the slip. The grid hands
    the hidden Offer Row back through JSON, which may not keep it an int."""
    grid_module = importlib.import_module("sportstradamus.dashboard.components.grid")

    def click_the_lower_line(df, **_):
        return [
            row | {"Offer Row": as_returned(row["Offer Row"])}
            for row in df.loc[df["Line"] == 20.5].to_dict("records")
        ]

    monkeypatch.setattr(grid_module, "render_themed_grid", click_the_lower_line)
    at = _board(monkeypatch, tmp_path, _TWO_LINES)
    assert at.session_state["detail_stack"] == [1]
    assert at.session_state["last_grid_key"] == 1
    badges = [m.value for m in at.markdown if m.value.startswith("**EV ")]
    assert len(badges) == 1 and badges[0].startswith("**EV 0.973** · Win 52%")
    assert at.button(key="board_add_slip").label == "Add A. Pick Over 20.5 to slip"


def test_a_selected_line_adds_to_the_slip_under_its_label(monkeypatch, tmp_path):
    """The slip takes the row the grid hands back, its own team code under Player."""
    grid_module = importlib.import_module("sportstradamus.dashboard.components.grid")
    monkeypatch.setattr(
        grid_module,
        "render_themed_grid",
        lambda df, **_: df.loc[df["Market Level"] == "matchup"].to_dict("records"),
    )
    at = _markets(_board(monkeypatch, tmp_path, _MIXED), "Teams")
    add = at.button(key="board_add_slip")
    assert add.label == "Add NYK +4.5 Spread to slip"
    add.click().run()
    assert not at.exception
    assert [(leg["player"], leg["level"]) for leg in at.session_state["slip_legs"]] == [
        ("BOS", "matchup")
    ]


@pytest.mark.slow
def test_unquoted_game_lens_opens_the_fitted_first_half(monkeypatch, tmp_path):
    from tests.golden.sim_game_rows import sim_games

    snapshot = tmp_path / "current_game_forecasts.parquet"
    sim_games().assign(**{"Game ID": "g1"}).to_parquet(snapshot)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_GAME_FORECASTS_PATH", snapshot)
    selection = _offer("BOS", 0.3, np.nan, np.nan) | {
        "Game": "BOS/NYK",
        "Date": "2026-12-04",
        "Team": "BOS",
        "Home": True,
        "Opponent": "NYK",
        "Game ID": "g1",
        "Market Level": "matchup",
        "Market": "1h moneyline draw win",
        "Game Market": "moneyline",
        "Game Window": "1h",
        "Game Outcome": "draw",
        "Game Tie": "win",
        "Game Fair Prob": 0.2,
        "Fit Median": 0.0,
        "Win Prob": np.nan,
        "Sim Prob": 0.3,
        "Line": 0.0,
        "Boost": 0.0,
        "Market EV": np.nan,
    }
    at = _board(monkeypatch, tmp_path, [*_OFFERS, selection], mobile=True)
    at.selectbox(key="board_lens").set_value("Game lines").run()
    assert not at.exception
    assert any(
        "NYK @ BOS draw · First half" in m.value and "+10.0%" in m.value for m in at.markdown
    )
    at.button(key="offer_card_detail_0").click().run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["At margin"] == "30.0%"
    assert any("Simulation 30.0%" in c.value for c in at.caption)


@pytest.mark.slow
def test_contextual_ev_uses_the_selected_payout_and_all_posted_players(monkeypatch, tmp_path):
    other = _OFFERS[-1] | {"Platform": "Sleeper", "Boost": 1.9}
    at = _board(monkeypatch, tmp_path, [*_OFFERS, other])
    assert at.selectbox(key="board_platform").value == "Underdog"
    assert not any(e.label == "Pick record" for e in at.expander)
    assert at.selectbox(key="board_size").options == [
        "2 · Power",
        "3 · Power",
        "4 · Power",
        "5 · Flex",
        "6 · Flex",
    ]
    at.selectbox(key="board_lens").set_value("Positive EV").run()
    assert _grid_rows(at)["Player"].tolist() == ["E. Passed"]
    assert _grid_rows(at).iloc[0]["EV"] == pytest.approx(0.54 * 3.5**0.5)
    at.selectbox(key="board_lens").set_value("All")
    at.selectbox(key="board_size").set_value(4).run()
    row = _grid_rows(at).iloc[0]
    assert row["Win %"] == 54 and row["EV"] == pytest.approx(0.54 * 12**0.25)
    at.selectbox(key="board_platform").set_value("Sleeper").run()
    assert not at.exception
    assert _grid_rows(at)["EV"].isna().all()
    assert any("Four-pick Max" in c.value for c in at.caption)


def test_locked_stat_filters_both_apps_without_hiding_other_stats(monkeypatch, tmp_path):
    locked = {
        "date": _BASE["Date"],
        "league": "NBA",
        "player": "A. Pick",
        "market": "PTS",
        "stat": "points",
        "platform": "Sleeper",
        "line": 21.5,
        "bet": "Under",
    }
    slips = tmp_path / "locked.parquet"
    pd.DataFrame(
        [
            {
                "slip_id": "s1",
                "legs": [locked],
                "saved_at": "2026-07-04",
                "builder_type": "simple",
                "platform": "Sleeper",
                "bet_size": 2,
                "model_ev": 1.01,
            }
        ]
    ).to_parquet(slips)
    monkeypatch.setattr(
        importlib.import_module("sportstradamus.dashboard.data"), "USER_SLIPS_PATH", slips
    )
    monkeypatch.setattr("sportstradamus.helpers.io.USER_SLIPS_PATH", slips)
    rebound = _TWO_LINES[0] | {"Market": "REB", "Stat": "rebounds"}
    at = _board(monkeypatch, tmp_path, [*_TWO_LINES, rebound], mobile=True)
    assert [b.key for b in at.button if b.key and b.key.startswith("offer_card_add_")] == [
        "offer_card_add_0"
    ]
    at.session_state["edit_slip_id"] = "s1"
    at.run()
    assert len([b for b in at.button if b.key and b.key.startswith("offer_card_add_")]) == 3
    at.session_state["edit_slip_id"] = None
    at.toggle(key="board_hide_locked").set_value(False).run()
    assert len([b for b in at.button if b.key and b.key.startswith("offer_card_add_")]) == 3
