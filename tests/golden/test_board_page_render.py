"""AppTest for the Board: it opens on today's main lines ranked by contextual EV.

The offers mix two picks with legs the board did not pick. The pick the model likes more
(Model EV 1.10) has the lower EV, and the leg with the highest EV is no pick, so a Board that
ranks on the model's claim comes out in a different order. Sort by reorders the grid and the
phone cards alike (Win %, the Board's own Kelly, the soonest start), and every filter (Today,
alt lines, Lines, Side, the player-or-team search, Correlated with slip) cuts the same frame,
so any combination layers.

The grid's Projection is the median of the fit's distribution (``Fit Median``), the one the
deep dive draws, and a click opens the very offer clicked, read back by its hidden
``Offer Row``. Its Model tab draws the curve of the offer's whole player-market, every line on
either app, whatever the board's filters leave in view.
"""

from __future__ import annotations

import html
import importlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sportstradamus.blend import fit_curve
from sportstradamus.helpers.io import SIM_LEG_KEYS
from sportstradamus.leg_schema import build_leg

_APP = Path("src/sportstradamus/dashboard/app.py").resolve()


_LINE_RECORDS = Path("tests/golden/fixtures/team_leg_records.json")


# The Board opens on the owner's today, so the fixture's slate is dated then.
_TODAY = pd.Timestamp.now("America/Chicago").date().isoformat()


_BASE = {
    "League": "NBA",
    "Date": _TODAY,
    "Main Line": True,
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
    row | {"Platform": "Underdog", "Game": "BOS/NYK", "Date": _TODAY, "Main Line": True}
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
    """The board at ``level``."""
    at.segmented_control(key="board_level").set_value(level).run()
    assert not at.exception
    return at


def _starting_in(hours: float) -> str:
    return (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=hours)).isoformat()


# Each player's start: B first, then D, A and E; C's start is unknown and sorts last. The
# model's chances order the tiebreak, Model EV: C, B, A, E, D.
_STARTS = {"A. Pick": 3, "B. Pick": 1, "D. Unpriced": 2, "E. Passed": 5}
_CLAIMS = {"C. Unpriced": 0.6, "B. Pick": 0.58, "A. Pick": 0.56, "E. Passed": 0.55}
_TIMED = [
    row
    | {
        "Commence": _starting_in(_STARTS[row["Player"]]) if row["Player"] in _STARTS else None,
        "Win Prob": _CLAIMS.get(row["Player"], 0.5),
    }
    for row in _OFFERS
]


def _card_players(at: AppTest) -> list[str]:
    titles = (re.search(r'class="oc-title">([^<]*)<', m.value) for m in at.markdown)
    return [html.unescape(title.group(1)) for title in titles if title]


@pytest.mark.slow
def test_sort_by_orders_the_grid_and_the_cards_alike(monkeypatch, tmp_path):
    """EV leads, the model's own EV breaking ties and ordering the unpriced; Kelly stakes only
    the one leg over break-even, so the rest follow by Model EV; Starts runs soonest first."""
    orders = {
        "EV": ["E. Passed", "A. Pick", "B. Pick", "C. Unpriced", "D. Unpriced"],
        "Win %": ["E. Passed", "A. Pick", "B. Pick", "C. Unpriced", "D. Unpriced"],
        "Kelly": ["E. Passed", "C. Unpriced", "B. Pick", "A. Pick", "D. Unpriced"],
        "Starts": ["B. Pick", "D. Unpriced", "A. Pick", "E. Passed", "C. Unpriced"],
    }
    at = _board(monkeypatch, tmp_path, _TIMED)
    assert not any(s.label == "Lens" for s in at.selectbox)
    assert at.segmented_control(key="board_sort").value == "EV"
    phone = _board(monkeypatch, tmp_path, _TIMED, mobile=True)
    for key, order in orders.items():
        at.segmented_control(key="board_sort").set_value(key).run()
        phone.segmented_control(key="board_sort").set_value(key).run()
        assert _grid_rows(at)["Player"].tolist() == order, key
        assert _card_players(phone) == order, key
    kelly = _grid_rows(at).set_index("Player")["Kelly"]
    assert kelly["E. Passed"] > 0 and (kelly.drop("E. Passed") == 0).all()
    assert _grid_defs(at)["Starts"]["valueFormatter"].count("Live")


@pytest.mark.slow
def test_a_phone_card_names_the_players_team_and_its_start(monkeypatch, tmp_path):
    at = _board(monkeypatch, tmp_path, _TIMED, mobile=True)
    card = next(m.value for m in at.markdown if 'class="oc-title">B. Pick<' in m.value)
    assert "Kelly 0.0%" in card
    assert '<span class="team-dot"' in card and "</span>NYK</span>" in card
    assert 'title="Locks in"><svg class="hourglass"' in card
    # One row, never two: a long strip wraps inside the card and its buttons stay beside it.
    tiles = [b.proto for b in at.get("flex_container") if "offer_tile_" in b.proto.id]
    assert tiles and not any(tile.flex_container.wrap for tile in tiles)
    # A screen reader hears a button's label, so each is its word and the symbol is its icon.
    named = {
        (b.key.rsplit("_", 1)[0], b.label, b.proto.icon) for b in at.button if "offer_card" in b.key
    }
    assert named == {
        ("offer_card_detail", "Detail", ":material/open_in_full:"),
        ("offer_card_add", "Add to slip", ":material/add:"),
    }
    [snapshot] = at.get("popover")
    popover = snapshot.proto.popover
    assert (popover.label, popover.icon) == ("Snapshot info", ":material/data_object:")


_SPUR = _offer("Z. Spur", 0.51, 0.93, 1.0) | {"Team": "SAS", "Opponent": "NYK", "Home": True}


@pytest.mark.slow
def test_a_team_search_lists_its_players_and_its_games_lines_and_layers(monkeypatch, tmp_path):
    """Searching the Knicks by name lists every Knick and every line of the Knicks' games, not
    a Spur who plays them; the Celtics, who play the Knicks in the lines' game, list only those
    lines. Lines and Side cut the search's rows further."""
    at = _board(monkeypatch, tmp_path, [*_MIXED, _SPUR | {"Market Level": "player"}])
    knicks = [row["Player"] for row in _OFFERS]
    at.text_input(key="board_search").set_value("knicks").run()
    assert sorted(_grid_rows(at)["Player"]) == sorted([*knicks, "BOS", "BOS", "BOS"])
    at.text_input(key="board_search").set_value("Celtics").run()
    assert _grid_rows(at)["Player"].tolist() == ["BOS", "BOS", "BOS"]
    at.text_input(key="board_search").set_value("NYK").run()
    _markets(at, "Teams").segmented_control(key="board_side").set_value("Under").run()
    assert sorted(_grid_rows(at)["Subject"]) == ["BOS Under 114.5 Points", "NYK +4.5 Spread"]


@pytest.mark.slow
def test_the_boards_sort_search_and_filters_are_still_set_on_the_way_back(monkeypatch, tmp_path):
    """Streamlit drops a widget's value when another page opens, whatever its key, so a look
    at Games cost the Board its sort, its search and every filter chosen."""
    at = _board(monkeypatch, tmp_path, _MIXED)
    chosen = {
        "board_sort": ("segmented_control", "Win %"),
        "board_search": ("text_input", "NYK"),
        "board_today": ("toggle", False),
        "board_alts": ("toggle", True),
        "board_level": ("segmented_control", "Players"),
        "board_side": ("segmented_control", "Over"),
        "board_leagues": ("multiselect", ["NBA"]),
        "board_markets": ("multiselect", ["Points"]),
    }
    for key, (kind, value) in chosen.items():
        getattr(at, kind)(key=key).set_value(value).run()
        assert not at.exception
    chosen = {key: value for key, (_, value) in chosen.items()}
    rows = _grid_rows(at)["Subject"].tolist()
    assert rows

    for page in ("games", "board"):
        at.switch_page(f"surfaces/{page}.py")
        at.run()
        assert not at.exception
    assert {key: at.session_state[key] for key in chosen} == chosen
    assert _grid_rows(at)["Subject"].tolist() == rows


@pytest.mark.slow
def test_the_board_opens_on_today_and_main_lines_and_tags_an_alt(monkeypatch, tmp_path):
    yesterday = (pd.Timestamp(_TODAY) - pd.Timedelta(days=1)).date().isoformat()
    snapshot = [
        *_TWO_LINES[1:],
        _TWO_LINES[0] | {"Main Line": False},
        _offer("Y. Yesterday", 0.6, 1.1, 1.0) | {"Date": yesterday},
    ]
    at = _board(monkeypatch, tmp_path, snapshot)
    assert _grid_rows(at)["Subject"].tolist() == ["A. Pick"]
    at.toggle(key="board_alts").set_value(True).run()
    assert _grid_rows(at)["Subject"].tolist() == ["A. Pick · alt", "A. Pick"]
    at.toggle(key="board_today").set_value(False).run()
    assert _grid_rows(at)["Subject"].tolist() == ["Y. Yesterday", "A. Pick · alt", "A. Pick"]
    phone = _board(monkeypatch, tmp_path, snapshot, mobile=True)
    phone.toggle(key="board_alts").set_value(True).run()
    assert any(
        'class="oc-title">A. Pick<' in m.value
        and 'Points<span class="detail-chip" title="Over">' in m.value
        and '22.5</span><span class="oc-alt">alt</span>' in m.value
        for m in phone.markdown
    )


@pytest.mark.slow
def test_rows_that_pair_with_the_slip_glow_and_the_toggle_keeps_only_them(monkeypatch, tmp_path):
    """The slip holds A. Pick's points. E. Passed pairs above the edge floor and glows; B. Pick
    pairs under it and a Spur against it, so neither does; A. Pick is the slip's own leg."""
    corr = tmp_path / "current_game_corr.parquet"
    pd.DataFrame(
        {
            "League": "NBA",
            "Date": _TODAY,
            "Game": "NYK/SAS",
            "leg_a": "A. Pick|PTS|Over",
            "leg_b": ["E. Passed|PTS|Over", "B. Pick|PTS|Over", "Z. Spur|PTS|Over"],
            "rho": [0.2, 0.03, -0.3],
        }
    ).to_parquet(corr)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_GAME_CORR_PATH", corr)
    snapshot = [*_OFFERS, _SPUR]
    at = _board(monkeypatch, tmp_path, snapshot)
    assert at.toggle(key="board_corr").disabled
    at.session_state["slip_legs"] = [build_leg(pd.Series(_OFFERS[3]))]
    at.run()
    rows = _grid_rows(at).set_index("Player")
    assert rows.loc["E. Passed", "Subject"] == "∿ E. Passed"
    assert rows["Slip Corr"].tolist() == [p == "E. Passed" for p in rows.index]
    assert _grids(at)[0].proto.json_args.count("row-corr")
    at.toggle(key="board_corr").set_value(True).run()
    assert _grid_rows(at)["Player"].tolist() == ["E. Passed"]
    phone = _board(monkeypatch, tmp_path, snapshot, mobile=True)
    phone.session_state["slip_legs"] = [build_leg(pd.Series(_OFFERS[3]))]
    phone.run()
    glowing = [
        b.proto.id.rsplit("-", 1)[1]
        for b in phone.get("flex_container")
        if "offer_card_corr_" in b.proto.id
    ]
    assert any('title="Pairs +0.20 with the slip">∿ +0.20<' in m.value for m in phone.markdown)
    assert glowing == ["offer_card_corr_0"]


def test_board_projection_is_the_fits_median_between_the_line_and_the_payout(monkeypatch, tmp_path):
    """The projection is the median of the fit's distribution, in the line's own units: not a
    second EV, not the distribution's mean and not the model's own served mean; a row with no
    fit distribution reads "—"."""
    at = _board(monkeypatch, tmp_path)
    rows = _grid_rows(at).set_index("Player", drop=False)
    assert list(rows.columns).count("Proj") == 1
    assert rows.loc["A. Pick", "Proj"] == 21.99
    assert np.isnan(rows.loc["B. Pick", "Proj"])
    assert not {"Fit Mean", "Fit Median"} & set(rows.columns)
    order = list(rows.columns)
    assert order.index("Line") < order.index("Proj") < order.index("Boost")
    assert "'—'" in _grid_defs(at)["Proj"]["valueFormatter"]
    assert "Model EV" not in [slider.label for slider in at.slider]


def test_a_leg_no_book_prices_reads_a_dash_for_its_consensus_edge(monkeypatch, tmp_path):
    """The books' edge is their own chance at the board's payout; the app's price never stands
    in for it, and the blank it leaves prints as a dash."""
    priced = _offer("F. Quoted", 0.5, 0.9, 1.0) | {"Book Prob": 0.56}
    at = _board(monkeypatch, tmp_path, [*_OFFERS, priced])
    edge = _grid_rows(at).set_index("Player")["Cons Edge"]
    assert edge["F. Quoted"] == pytest.approx((0.56 * 6.5 ** (1 / 3) - 1) * 100, abs=0.05)
    assert edge.drop("F. Quoted").isna().all()
    assert "'—'" in _grid_defs(at)["Cons Edge"]["valueFormatter"]


def _priced(rows: list[dict]) -> pd.DataFrame:
    """The rows priced off their player-market's one curve, as a scoring run stamps them."""
    offers = pd.DataFrame(rows).assign(**{"Payout Over": 1.83, "Payout Under": 1.83})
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

    [slider] = [c for c in at.get("component_instance") if "line_slider" in c.proto.component_name]
    payload = json.loads(slider.proto.json_args)["payload"]
    [stop] = [stop for stop in payload["stops"] if stop["line"] == snapshot.at[0, "Line"]]
    assert stop[snapshot.at[0, "Bet"].lower()] == pytest.approx(0.52)
    assert payload["projection"] == pytest.approx(snapshot.at[0, "Fit Median"])
    assert {rung["line"] for rung in payload["rungs"]} == {snapshot.at[0, "Line"]}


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
    seals = [m.value for m in at.markdown if 'class="omen-seal"' in m.value]
    assert len(seals) == 1 and 'title="EV 0.970 · Win 52' in seals[0]
    assert at.button(key="board_add_slip").label == "Add A. Pick Over 20.5 to slip"


def test_the_grid_stays_the_same_grid_as_the_clock_moves(monkeypatch, tmp_path):
    """Streamlit knows the grid by what it holds, and a changed one comes back blank: a
    countdown written into its rows forgot every click before the click could open an offer."""
    at = _board(monkeypatch, tmp_path, _TIMED)
    [before] = _grids(at)
    at.run()
    [after] = _grids(at)
    assert after.proto.id == before.proto.id
    starts = _grid_rows(at).set_index("Player")["Starts"]
    assert starts["A. Pick"] == pytest.approx(
        pd.Timestamp(_TIMED[3]["Commence"]).timestamp() * 1000
    )
    assert starts.isna()["C. Unpriced"]


def test_the_grid_reruns_the_page_for_a_row_click_alone_and_fits_its_width(monkeypatch, tmp_path):
    """A sort or a filter in the grid is the browser's own work and reruns nothing; the columns
    share the grid's width."""
    at = _board(monkeypatch, tmp_path)
    drawn = json.loads(_grids(at)[0].proto.json_args)
    assert drawn["update_on"] == ["selectionChanged"]
    assert drawn["gridOptions"]["autoSizeStrategy"] == {"type": "fitGridWidth"}


def test_the_grid_spends_no_column_on_what_a_row_already_says(monkeypatch, tmp_path):
    """A line's label names its market, so its Market cell is blank where a player's names
    his; League, the same on every row once one sport or one league is chosen, is hidden
    then; and the Move trace is drawn narrower than the hover card's so its column is."""
    at = _board(monkeypatch, tmp_path, _MIXED)
    rows = _grid_rows(at)
    lines = rows["Market Level"].ne("player")
    assert lines.sum() == len(_LINES) and rows.loc[lines, "Market"].eq("").all()
    assert rows.loc[~lines, "Market"].eq("Points").all()
    assert "hide" not in _grid_defs(at)["League"]
    assert _grid_defs(at)["Move"]["width"] == _grid_defs(at)["Move"]["minWidth"] == 108
    drawn = json.loads(_grids(at)[0].proto.json_args)
    assert drawn["custom_css"][".spark svg"] == {"width": "48px"}
    assert "this.eGui.className='spark'" in _grid_defs(at)["Move"]["cellRenderer"]
    at.multiselect(key="board_leagues").set_value(["NBA"]).run()
    assert _grid_defs(at)["League"]["hide"] is True
    at.multiselect(key="board_leagues").set_value([]).run()
    assert "hide" not in _grid_defs(at)["League"]
    at.segmented_control(key="_sport_widget").set_value("NBA").run()
    assert _grid_defs(at)["League"]["hide"] is True


def test_every_column_fits_the_page_at_1440px(monkeypatch, tmp_path):
    """With every league shown the grid is 1011px wide at 1440 beside a classic scrollbar (read
    in a browser), and AG Grid scrolls sideways once its columns' least widths pass that. A
    line's label can outrun its column, so its tooltip is the label, not the team code under it."""
    at = _board(monkeypatch, tmp_path, [row | {"Game Fair Prob": 0.5} for row in _MIXED])
    shown = [c for c in _grid_defs(at).values() if not c.get("hide")]
    assert len(shown) == 14 and sum(c["minWidth"] for c in shown) <= 1011
    assert _grid_defs(at)["Player"]["tooltipField"] == "Subject"


def test_a_closed_offer_stays_closed_while_its_row_is_still_selected(monkeypatch, tmp_path):
    """The grid keeps the row selected behind the dialog, for the add button below it; a second
    click on that row opens the offer again."""
    deep_dive = importlib.import_module("sportstradamus.dashboard.components.deep_dive")
    grid_module = importlib.import_module("sportstradamus.dashboard.components.grid")
    monkeypatch.setattr(
        grid_module, "render_themed_grid", lambda df, **_: df.head(1).to_dict("records")
    )
    at = _board(monkeypatch, tmp_path)
    assert at.session_state["detail_stack"] != []

    def dismiss_then_draw(df, **_):
        deep_dive.close_detail()
        return df.head(1).to_dict("records")

    monkeypatch.setattr(grid_module, "render_themed_grid", dismiss_then_draw)
    at.run()
    assert at.session_state["detail_stack"] == []
    assert at.button(key="board_add_slip")

    monkeypatch.setattr(
        grid_module,
        "render_themed_grid",
        lambda df, **_: df.head(1).assign(Clicks=2).to_dict("records"),
    )
    at.run()
    assert at.session_state["detail_stack"] != []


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
    at = _board(monkeypatch, tmp_path, [*_MIXED[: len(_OFFERS)], selection], mobile=True)
    at.toggle(key="board_today").set_value(False).run()
    _markets(at, "Teams")
    assert any(
        "NYK @ BOS draw · First half" in m.value and "+10.0%" in m.value for m in at.markdown
    )
    at.button(key="offer_card_detail_0").click().run()
    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert '<div class="dim" title="Push">= 30.0%</div>' in shown
    assert 'title="Simulation"' in shown and "S 30.0%</span>" in shown


@pytest.mark.slow
def test_the_board_prices_every_leg_as_a_three_pick_power_pick(monkeypatch, tmp_path):
    other = _OFFERS[-1] | {"Platform": "Sleeper", "Boost": 1.9}
    at = _board(monkeypatch, tmp_path, [*_OFFERS, other])
    toggle = at.segmented_control(key="board_platform")
    assert toggle.value == "Underdog" and toggle.options == ["Underdog", "Sleeper"]
    assert not any(e.label == "Pick record" for e in at.expander)
    assert not any(box.label == "Entry size" for box in at.selectbox)
    row = _grid_rows(at).iloc[0]
    assert row["Player"] == "E. Passed"
    assert row["Win %"] == 54 and row["EV"] == pytest.approx(0.54 * 6.5 ** (1 / 3))
    # A second click on a lit segment would clear it while the page went on filtering by it.
    for key in ("board_platform", "board_sort", "board_level", "board_side"):
        assert at.segmented_control(key=key).proto.required, key
    at.segmented_control(key="board_platform").set_value("Sleeper").run()
    assert not at.exception
    [sleeper] = _grid_rows(at).to_dict("records")
    assert sleeper["Platform"] == "Sleeper"
    assert sleeper["EV"] == pytest.approx(other["Fit Prob"] * 1.9 * 1.0797 ** (1 / 3))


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
                "stake": 0.0,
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
