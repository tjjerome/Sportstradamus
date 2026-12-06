"""AppTest for the Board: it opens on the board's picks, ranks by EV and shows their record.

The offers mix two picks with legs the board did not pick. The pick the model likes more
(Model EV 1.10, the only positive Kelly among the picks) has the lower EV, and the leg with
the highest EV is no pick, so a Board that ranks or filters on the model's claim, or on EV
alone, comes out in a different order.

The Markets control composes with any lens: Players keeps the player rows, Teams the team,
matchup and game lines, and Teams on a board with no line shows the "coming" scar instead.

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
_SCAR = '<div class="celestial-kicker">◈ Game lines — coming</div>'
_LINES_LANE = "Team, matchup and game lines land with the three-pillars lane."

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

# Each app's fantasy points, which the Board names alike, beside a player's points.
_FANTASY = [
    _offer("A. Pick", 0.52, 0.95, 1.02, pick=True),
    _offer("U. Fantasy", 0.53, 0.97, 1.0) | {"Market": "fantasy points underdog"},
    _offer("S. Fantasy", 0.53, 0.97, 1.0)
    | {"Market": "fantasy points prizepicks", "Platform": "Sleeper"},
]

_RECORD_ROW = {
    "dates": 30,
    "first_date": "2026-09-01",
    "last_date": "2026-11-25",
    "hit_rate": 0.561,
    "breakeven_rate": 0.546,
}
_RECORD = [
    {**_RECORD_ROW, "play": "model_edge", "league": "NBA", "kind": "underdog_even", "n": 900}
    | {"roi": -0.081, "roi_lo": -0.12, "roi_hi": -0.04},
    {**_RECORD_ROW, "play": "ev_pick", "league": "NBA", "kind": "underdog_even", "n": 269}
    | {"roi": 0.027, "roi_lo": -0.041, "roi_hi": 0.096},
]


def _board(monkeypatch, tmp_path, snapshot=_OFFERS, *, mobile: bool = False) -> AppTest:
    offers, record = tmp_path / "current_offers.parquet", tmp_path / "play_record.parquet"
    pd.DataFrame(snapshot).to_parquet(offers)
    pd.DataFrame(_RECORD).to_parquet(record)
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", offers)
    monkeypatch.setattr(data_module, "PLAY_RECORD_PATH", record)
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


def _html(at: AppTest) -> str:
    return " ".join(block.body for block in at.get("html"))


def _markets(at: AppTest, level: str) -> AppTest:
    """The board over every lens's rows (the lines are no picks) at ``level``."""
    at.segmented_control(key="board_lens").set_value("All")
    at.segmented_control(key="board_level").set_value(level).run()
    assert not at.exception
    return at


def test_board_opens_on_the_picks_in_ev_order(monkeypatch, tmp_path):
    at = _board(monkeypatch, tmp_path)
    assert at.segmented_control(key="board_lens").value == "Picks"
    assert _grid_rows(at)["Player"].tolist() == ["A. Pick", "B. Pick"]


def test_the_picks_view_needs_only_the_columns_it_reads(monkeypatch, tmp_path):
    """A snapshot without a column only another lens reads still opens on the picks."""
    snapshot = pd.DataFrame(_OFFERS).drop(columns="Consensus Line")
    at = _board(monkeypatch, tmp_path, snapshot)
    assert _grid_rows(at)["Player"].tolist() == ["A. Pick", "B. Pick"]


def test_legs_with_no_ev_list_after_the_ranked_legs_by_model_ev(monkeypatch, tmp_path):
    at = _board(monkeypatch, tmp_path)
    at.segmented_control(key="board_lens").set_value("All").run()
    rows = _grid_rows(at)
    assert rows["Player"].tolist() == [
        "E. Passed",
        "A. Pick",
        "B. Pick",
        "C. Unpriced",
        "D. Unpriced",
    ]
    assert {"Win %", "EV"} <= set(rows.columns)
    assert not {"Model win %", "Model EV", "Model Edge"} & set(rows.columns)


def test_board_projection_is_the_fits_median_between_the_line_and_the_payout(monkeypatch, tmp_path):
    """The projection is the median of the fit's distribution, in the line's own units: not a
    second EV, not the distribution's mean and not the model's own served mean; a row with no
    fit distribution reads "—"."""
    at = _board(monkeypatch, tmp_path)
    rows = _grid_rows(at)
    assert list(rows.columns).count("Projection") == 1
    assert rows["Projection"].iloc[0] == 21.99
    assert np.isnan(rows["Projection"].iloc[1])
    assert not {"Fit Mean", "Fit Median"} & set(rows.columns)
    order = list(rows.columns)
    assert order.index("Line") < order.index("Projection") < order.index("Boost")
    assert "'—'" in _grid_defs(at)["Projection"]["valueFormatter"]
    assert "Model EV" not in [slider.label for slider in at.slider]


def test_board_shows_the_picks_record_for_their_league_and_kind(monkeypatch, tmp_path):
    at = _board(monkeypatch, tmp_path)
    record = next(c for c in at.caption if c.value.startswith("NBA even picks"))
    assert record.value == "NBA even picks: 269 legs, +2.7%"
    assert "-4.1% to +9.6%" in record.proto.help


def test_a_picks_detail_leads_with_its_ev_and_carries_its_record(monkeypatch, tmp_path):
    at = _board(monkeypatch, tmp_path)
    # The Board keeps an open dialog's stack across a rerun only on a correlation hop.
    at.session_state["detail_stack"] = [0]
    at.session_state["corr_nav"] = True
    at.run()
    assert not at.exception
    assert any(m.value.startswith("**EV 0.95** · Win 52%") for m in at.markdown)
    assert [c.value for c in at.caption].count("NBA even picks: 269 legs, +2.7%") == 2
    assert any("<span>NYK 38% win prob</span>" in m.value for m in at.markdown)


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
    """The Picks lens shows the Underdog pick alone, yet its dialog draws the one curve of its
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
    assert len(badges) == 1 and badges[0].startswith("**EV 0.95** · Win 52%")
    assert at.button(key="board_add_slip").label == "Add A. Pick Over 20.5 to slip"


def test_the_markets_control_offers_all_players_or_teams(monkeypatch, tmp_path):
    level = _board(monkeypatch, tmp_path).segmented_control(key="board_level")
    assert (level.label, level.options, level.value) == (
        "Markets",
        ["All", "Players", "Teams"],
        "All",
    )


def test_teams_on_a_board_with_no_line_shows_the_scar_in_the_grids_place(monkeypatch, tmp_path):
    at = _markets(_board(monkeypatch, tmp_path), "Teams")
    assert not _grids(at)
    assert _SCAR in _html(at)
    assert _LINES_LANE in [c.value for c in at.caption]


def test_teams_on_a_phone_with_no_line_shows_the_scar_in_the_cards_place(monkeypatch, tmp_path):
    at = _board(monkeypatch, tmp_path, mobile=True)
    assert any((b.key or "").startswith("offer_card_") for b in at.button)
    at = _markets(at, "Teams")
    assert not any((b.key or "").startswith("offer_card_") for b in at.button)
    assert _SCAR in _html(at)


def test_teams_keeps_the_lines_and_players_hides_them(monkeypatch, tmp_path):
    """A team or game total's chip names its level, or its "Points" would share the player's
    chip."""
    at = _markets(_board(monkeypatch, tmp_path, _MIXED), "Teams")
    chips = next(m for m in at.multiselect if m.label == "Market")
    assert chips.options == ["Points", "Game Points", "Spread", "Team Points"]
    assert _grid_rows(at)["Market Level"].tolist() == ["team", "game", "matchup"]
    assert _SCAR not in _html(at)
    players = _grid_rows(_markets(at, "Players"))
    assert players["Player"].tolist() == [
        "E. Passed",
        "A. Pick",
        "B. Pick",
        "C. Unpriced",
        "D. Unpriced",
    ]
    assert set(players["Market Level"]) == {"player"}
    assert len(_grid_rows(_markets(at, "All"))) == len(_MIXED)


def test_markets_the_board_names_alike_share_one_chip_and_keep_their_offers(monkeypatch, tmp_path):
    """Each app's fantasy points read "Fantasy Points", as do an NHL goalie's and a skater's.
    Streamlit keys a chip by its text, so a chip apiece selected as one after any click and
    dropped the other markets' offers from the Board; one chip now stands for every market of
    its name."""
    at = _board(monkeypatch, tmp_path, _FANTASY)
    at.segmented_control(key="board_lens").set_value("All").run()
    chips = next(m for m in at.multiselect if m.label == "Market")
    assert chips.options == ["Points", "Fantasy Points"]
    chips.unselect("Points").run()
    assert not at.exception
    assert sorted(_grid_rows(at)["Player"]) == ["S. Fantasy", "U. Fantasy"]


def test_a_line_row_reads_its_label_and_a_matchup_line_cell_stays_blank(monkeypatch, tmp_path):
    """The label is display-only: the row keeps its team code under Player, and its level
    rides hidden for the arrow renderer. A matchup's stored line is the home team's handicap,
    so its Line cell shows nothing (its label names the backed side's own line); its value
    stays for the sort."""
    at = _markets(_board(monkeypatch, tmp_path, _MIXED), "Teams")
    rows = _grid_rows(at)
    assert rows["Player"].tolist() == ["BOS", "BOS", "BOS"]
    assert rows["Subject"].tolist() == [
        "BOS Under 114.5 Points",
        "NYK @ BOS Over 221.5 Points",
        "NYK +4.5 Spread",
    ]
    defs = _grid_defs(at)
    assert defs["Market Level"]["hide"] and defs["Subject"]["hide"]
    assert "params.data['Subject']" in defs["Player"]["valueFormatter"]
    assert "p.data['Market Level']==='matchup'?'':(" in defs["Line"]["cellRenderer"]
    assert "'—'" in defs["Projection"]["valueFormatter"]
    players = _grid_rows(_markets(at, "Players"))
    assert players["Subject"].tolist() == players["Player"].tolist()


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
