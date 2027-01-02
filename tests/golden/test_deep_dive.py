"""The deep-dive dialog: its shell, History, Model, Movement and Correlated tabs.

A player's dialog, rendered whole beside stubbed snapshots (the detail sidecar joined on its
five keys, the omen seal, the context strip's win cell, the case); a line's dialog, which
opens on the Movement tab under the line's simulated distribution; the History chart's push on an integer line; the Model tab, which draws a player-market's one fit curve (``blend/fit_curve``) whichever
line's row opens it and reads the board's numbers off it; the Movement tab's step chart, whose
times must reach Vega as UTC instants; and the Correlated tab's ranking of partners by their
pair's fitted EV, then its lines by lift, and its platform-pinned ``Corr Same``/``Corr Opp`` →
``find_offer_idx`` lookup.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import streamlit as st
from scipy.stats import norm, poisson
from streamlit.testing.v1 import AppTest

from sportstradamus.blend import fit_curve, live_fit
from sportstradamus.dashboard.components import deep_dive_charts
from sportstradamus.dashboard.components.deep_dive_charts import build_recent_history, history_chart
from sportstradamus.dashboard.components.deep_dive_movement import (
    movement_chart,
    render_movement_tab,
)
from sportstradamus.dashboard.components.deep_dive_tabs import (
    ranked_partners,
    render_comps_tab,
    render_other_stats_tab,
)
from sportstradamus.dashboard.legs import find_offer_idx
from sportstradamus.dashboard.theme import DIVERGING_COLORS, GRAY, GREEN, RED, RED_TEXT, TEXT
from sportstradamus.helpers import stat_map
from sportstradamus.helpers.io import LINE_MOVEMENT_COLS, SIM_LEG_KEYS
from sportstradamus.leg_schema import build_leg, leg_label
from sportstradamus.prediction.correlation import corr_partners
from sportstradamus.strategies.slip_engine import rho_map, score_slip
from tests.golden.sim_game_rows import sim_games

_SIM_SCAR = '<div class="celestial-kicker">◈ Game simulation — coming</div>'


# The fixture's lines of New York at Boston: Boston's team total, the spread (the home team's
# handicap, its Under backing New York at +4.5) and the game total.
_TEAM_TOTAL, _SPREAD, _TOTAL = (
    record | {"Platform": "Underdog", "Game": "BOS/NYK"}
    for record in json.loads(Path("tests/golden/fixtures/team_leg_records.json").read_text())
)


NAN = float("nan")


# An Underdog even pick (its 1.0 multiplier pays 1.83) on a player's assists, with every
# column the dialog reads off a board row. No curve is stamped on it.
_PLAYER = {
    "League": "NBA",
    "Date": "2026-06-15",
    "Game": "MIA/BOS",
    "Team": "MIA",
    "Opponent": "BOS",
    "Player": "A. One",
    "Market": "AST",
    "Stat": "AST",
    "Bet": "Over",
    "Line": 7.5,
    "Platform": "Underdog",
    "Boost": 1.0,
    "Win Prob": 0.60,
    "Model EV": 1.10,
    "EV": 1.098,
    "Fit Prob": 0.60,
    "Fit Median": NAN,
    "Offer Fit Prob": NAN,
    "Moneyline": 0.5,
}


_CONTEXT = pd.DataFrame(
    [["NBA", "MIA/BOS", "2026-06-15", 228.5, 4.0, "BOS", "shootout", 220.0]],
    columns=[
        "League",
        "Game",
        "Date",
        "game_total",
        "spread",
        "fav_team",
        "shape",
        "baseline_total",
    ],
)


def _offer(**fit) -> pd.Series:
    """The pick as the dialog receives it: one row of the offers frame, so its numbers ride
    in an object Series."""
    return pd.DataFrame([_PLAYER | fit]).iloc[0]


def _detail():  # an AppTest script body: it runs without this module's imports
    import pandas as pd
    import streamlit as st

    from sportstradamus.dashboard.components.deep_dive import init_detail_state, show_detail

    init_detail_state()
    row = st.session_state["offer"]
    show_detail(row, pd.DataFrame([row]))


_COMPONENTS = "sportstradamus.dashboard.components"


def _player_dialogs(
    monkeypatch, *rows: pd.Series, details: pd.DataFrame | None = None
) -> list[list[str]]:
    """Each player offer's dialog as the markdown blocks it draws, in order.

    ``rows`` are the offers snapshot, ``_CONTEXT`` the game's context and ``details`` the ``current_offer_details`` sidecar;
    every other snapshot is empty. One app runs them all: starting an AppTest costs more than
    the dialog does.
    """
    for snapshot in ("line_movement", "sim_legs"):
        monkeypatch.setattr(f"{_COMPONENTS}.deep_dive.load_current_{snapshot}", pd.DataFrame)
    monkeypatch.setattr(f"{_COMPONENTS}.deep_dive.load_current_game_context", lambda: _CONTEXT)
    sidecar = pd.DataFrame() if details is None else details
    monkeypatch.setattr(f"{_COMPONENTS}.deep_dive.load_current_offer_details", lambda: sidecar)
    monkeypatch.setattr(
        f"{_COMPONENTS}.deep_dive.load_current_offers", lambda: pd.DataFrame(list(rows))
    )
    monkeypatch.setattr(deep_dive_charts, "load_gamelog", lambda _league: pd.DataFrame())
    for pairs in ("rho", "modifiers"):
        monkeypatch.setattr(f"{_COMPONENTS}.deep_dive_tabs.load_pair_{pairs}", dict)
    at = AppTest.from_function(_detail, default_timeout=15)
    drawn = []
    for row in rows:
        at.session_state["offer"] = row
        at.run()
        assert not at.exception
        drawn.append([block.value for block in at.markdown])
    return drawn


def _one(blocks: list[str], mark: str) -> str:
    """The one markdown block of a dialog that holds ``mark``."""
    [block] = [block for block in blocks if mark in block]
    return block


def test_detail_row_five_key_join(monkeypatch):
    """The Other-stats tab draws the sidecar's row of the offer's own market, and its empty
    mark for an offer the sidecar holds no row of; a snapshot with no rows joins to nothing."""
    key = {"League": "NBA", "Date": "2026-06-15", "Player": "A. One", "Opponent": "BOS"}
    trends = {"PTS": {"stat": "Shots", "value": 14.0}, "AST": {"stat": "Passes", "value": 52.0}}
    details = pd.DataFrame(
        [key | {"Market": market, "volume_trend": json.dumps(trends[market])} for market in trends]
    )

    hit, miss = _player_dialogs(
        monkeypatch, _offer(Market="AST"), _offer(Market="REB"), details=details
    )

    stats = _one(hit, "stat-row")
    assert "Passes" in stats and "Shots" not in stats
    assert _one(miss, 'class="empty-mark" title="No supporting stats"')
    assert _one(hit, 'class="empty-mark" title="No line history yet"')


def _seal(blocks: list[str]) -> str:
    """The omen seal out of a dialog's header."""
    return re.search(r'<div class="omen-seal".*?</svg></div>', blocks[0]).group()


def test_the_seal_fills_its_ring_to_the_fitted_win_and_ticks_the_models(monkeypatch):
    """The ring fills to the fitted win in the EV's sign color; the model's own numbers ride
    in the hover title, its win a gray tick across the ring. The lower bound (0.56 at a 1.83
    payout) once earned a "+EV" mark; the seal is the fitted number alone."""
    seal, losing, unpriced = map(
        _seal,
        _player_dialogs(
            monkeypatch,
            _offer(**{"Fit Prob": 0.60, "Fit Prob Low": 0.56, "EV": 1.098}),
            _offer(**{"Fit Prob": 0.50, "EV": 0.915}),
            _offer(**{"Fit Prob": NAN, "EV": NAN}),
        ),
    )
    assert 'title="EV 1.098 · Win 60.0% · Model EV 1.10 · Model win 60%"' in seal
    assert f'stroke="{GREEN}" stroke-width="5" pathLength="100" stroke-dasharray="60.0 100"' in seal
    assert f'stroke="{GRAY}" stroke-width="2"' in seal and ">1.098<" in seal

    assert f'stroke="{RED}"' in losing and 'stroke-dasharray="50.0 100"' in losing

    assert "stroke-dasharray" not in unpriced and ">—<" in unpriced


def _win_cell(blocks: list[str]) -> str:
    """The win cell out of a dialog's context strip."""
    strip = _one(blocks, 'class="detail-strip"')
    return re.search(r'<span title="[^"]* win chance">.*?</span>', strip).group()


def test_the_strips_shape_glyph_has_a_name(monkeypatch):
    """The glyph has no other text, so a screen reader needs the hover title as its name."""
    [blocks] = _player_dialogs(monkeypatch, _offer())
    assert 'role="img" aria-label="Shootout: ' in _one(blocks, 'class="detail-strip"')


def test_each_mark_of_the_strip_opens_its_words(monkeypatch):
    """A phone shows no hover title and a keyboard reaches none, so a tap, or Enter, on a mark
    opens the same words under it."""
    [blocks] = _player_dialogs(monkeypatch, _offer(Team="MIA", Moneyline=0.1, DVPOA=0.05))
    strip = _one(blocks, 'class="detail-strip"')
    notes = re.findall(r'<summary><span title="([^"]*)".*?</summary><div>(.*?)</div>', strip)
    assert len(notes) == 4 and all(title == note for title, note in notes)
    assert [note.split(":")[0] for _, note in notes][1:] == [
        "MIA win chance",
        "Shootout",
        "Opponent defense vs position",
    ]


def test_a_lean_against_the_bet_reads_in_the_red_set_for_small_text(monkeypatch):
    """Red is 4.31:1 on the dialog's panel, under AA for the strip's small figures: a lean
    against the bet takes the lighter red, and one toward it stays green."""
    against, toward = (
        _one(blocks, 'class="detail-strip"')
        for blocks in _player_dialogs(
            monkeypatch, _offer(Bet="Over", DVPOA=-0.05), _offer(Bet="Under", DVPOA=-0.05)
        )
    )
    assert f'<span style="color:{RED_TEXT}">-5.0%</span>' in against
    assert f'<span style="color:{GREEN}">-5.0%</span>' in toward


def test_the_win_cell_reads_the_players_own_team_and_its_moneyline_chance(monkeypatch):
    """The strip once printed the game favourite's chance unlabelled, so a Miami player's
    dialog read "90% win prob" off Denver's moneyline. It reads the row's own team now,
    escaped, since the strip is raw HTML."""
    miami, escaped, unquoted = map(
        _win_cell,
        _player_dialogs(
            monkeypatch,
            _offer(Team="MIA", Moneyline=0.1),
            _offer(Team="A&M", Moneyline=0.55),
            # No book quoted the moneyline.
            _offer(Team="MIA", Moneyline=NAN),
        ),
    )
    assert 'title="MIA win chance"' in miami and 'stroke-dasharray="10.0 100"' in miami
    assert miami.endswith("10%</span>")
    assert 'title="A&amp;M win chance"' in escaped
    assert unquoted == '<span title="MIA win chance">◯ —</span>'


def _line_detail(monkeypatch, line: dict, sim: pd.DataFrame) -> AppTest:
    """The dialog on a line, beside ``sim`` as the ``current_sim_games`` snapshot."""
    row = pd.Series(line, name=0)
    for snapshot in ("game_context", "line_movement", "offer_details"):
        monkeypatch.setattr(f"{_COMPONENTS}.deep_dive.load_current_{snapshot}", pd.DataFrame)
    monkeypatch.setattr(f"{_COMPONENTS}.deep_dive.load_current_sim_games", lambda: sim)
    at = AppTest.from_function(_detail, default_timeout=15)
    at.session_state["offer"] = row
    at.run()
    assert not at.exception
    assert [tab.label for tab in at.tabs] == [":material/timeline:"]
    return at


def _html(at: AppTest) -> str:
    return " ".join(block.body for block in at.get("html"))


def _readout(at: AppTest) -> tuple[str, str]:
    """Each side's chance in the distribution's readout: (under, over)."""
    [readout] = [m.value for m in at.markdown if "detail-readout" in m.value]
    under = readout.split('class="win">')[1].split("<")[0]
    over = readout.split('class="win">')[2].split("<")[0]
    return under, over


def _chart_frames(at: AppTest) -> tuple[list[pd.DataFrame], dict]:
    """The page's one chart: the frames behind its layers, and its spec."""
    [chart] = at.get("vega_lite_chart")
    frames = [
        pa.ipc.open_stream(data.data.data).read_all().to_pandas() for data in chart.proto.datasets
    ]
    return frames, json.loads(chart.proto.spec)


def _drawn(at: AppTest) -> tuple[pd.DataFrame, float, str]:
    """The dialog's one chart: its bars that hold any chance, its dashed line and its x title."""
    frames, spec = _chart_frames(at)
    [bars] = [frame for frame in frames if "Side" in frame]
    [rule] = [frame for frame in frames if "Line" in frame]
    bars = bars.loc[bars["Chance"] > 0, ["Value", "Chance", "Side"]]
    return (
        bars,
        rule["Line"].item(),
        spec["layer"][0]["encoding"]["x"]["title"],
    )


def test_the_case_shows_the_figures_its_prose_leaves_out(monkeypatch):
    """The case speaks in words alone, so an offer whose script read names a script shows
    the simulated chance overall and inside it; one with no script shows the prose alone."""
    why = "The road ahead leans hard toward the over."
    read = {"Sim Prob": 0.61, "Script Prob": 0.7, "Script Mark": NAN, "Script Team": "NYK"}

    scripted, plain = _player_dialogs(
        monkeypatch, _offer(Why=why, Script="wins", **read), _offer(Why=why, Script="", **read)
    )

    assert why in _one(scripted, "oracle-scroll")
    stats = _one(scripted, "Sim chance")
    assert "61%" in stats and "If NYK wins" in stats and "70%" in stats

    assert why in _one(plain, "oracle-scroll")
    assert not any("Sim chance" in block for block in plain)


def test_the_header_of_a_player_wears_their_face_and_a_lines_wears_none(monkeypatch):
    player = _offer(Player="A. One", Market="REB", Bet="Over", Line=7.5, Team="NYK")
    monkeypatch.setattr(
        "sportstradamus.dashboard.components.deep_dive.headshot_uris",
        lambda pool: {"A. One": "data:image/png;base64,AAAA"},
    )
    [blocks] = _player_dialogs(monkeypatch, player)
    assert '<img class="shot" alt="" src="data:image/png;base64,AAAA">' in blocks[0]

    at = _line_detail(monkeypatch, _TOTAL, sim_games())
    assert 'class="shot"' not in " ".join(m.value for m in at.markdown)


def test_a_spread_backing_the_away_team_draws_that_teams_margin(monkeypatch):
    """The snapshot's spread is Boston's score less New York's: New York at +4.5 covers
    wherever its own margin beats -4.5, which is every simulated game but Boston's win by 7."""
    at = _line_detail(monkeypatch, _SPREAD, sim_games())

    bars, line, title = _drawn(at)
    assert bars["Value"].tolist() == [-7, -4, -3, 3]
    assert bars["Chance"].tolist() == pytest.approx([0.2, 0.3, 0.4, 0.1])
    assert bars["Side"].tolist() == ["Under", "Over", "Over", "Over"]
    assert (line, title) == (-4.5, "NYK margin")
    assert _readout(at) == ("20.0%", "80.0%")
    assert _SIM_SCAR not in _html(at)


def test_a_first_half_line_draws_the_first_segments_scores(monkeypatch):
    """The NFL's first half is Underdog's periods 1 and 2. Three in ten first halves stay
    under 19.5; no full game does."""
    half = _TOTAL | {
        "League": "NFL",
        "Market": "match period_1_2_points",
        "Line": 19.5,
        "Bet": "Under",
    }
    at = _line_detail(monkeypatch, half, sim_games("NFL"))

    assert _drawn(at)[0]["Value"].tolist() == [17, 20, 28]
    assert _readout(at) == ("30.0%", "70.0%")


# Over green, under red, push gray — the one Side scale the deep-dive charts share.
_SIDE_SCALE = {"domain": ["Over", "Under", "Push"], "range": [GREEN, RED, GRAY]}


def _side_scale(chart) -> dict:
    """The Side color scale (domain and range), wherever it sits in the layer tree."""
    spec = chart.to_dict()
    stack = list(spec.get("layer", [spec]))
    while stack:
        node = stack.pop()
        if "layer" in node:
            stack.extend(node["layer"])
        scale = node.get("encoding", {}).get("color", {}).get("scale")
        if isinstance(scale, dict) and "range" in scale:
            return scale
    raise AssertionError("no Side color scale found")


_GAMELOG = pd.DataFrame(
    {
        "PLAYER_NAME": ["Star"] * 3,
        "GAME_DATE": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "PTS": [22.0, 20.0, 18.0],
    }
)


_SCHEMA = {"player": "PLAYER_NAME", "date": "GAME_DATE"}


def test_history_reads_a_game_on_an_integer_line_as_a_push(monkeypatch):
    """A tie pushes and the stake comes back, so the game is neither an Over nor an Under
    and its bar is neither green nor red."""
    monkeypatch.setattr(deep_dive_charts, "load_gamelog", lambda _league: _GAMELOG)
    df = build_recent_history(pd.Series({"Player": "Star"}), "NBA", "PTS", 20.0, _SCHEMA)
    assert df["Side"].tolist() == ["Over", "Push", "Under"]
    assert _side_scale(history_chart(df, 20.0)) == _SIDE_SCALE


def test_the_deep_dive_charts_draw_no_mark_in_pure_white(monkeypatch):
    """DESIGN §2 has no pure white: the offer's line and the projection take the text token."""
    monkeypatch.setattr(deep_dive_charts, "load_gamelog", lambda _league: _GAMELOG)
    history = build_recent_history(pd.Series({"Player": "Star"}), "NBA", "PTS", 20.0, _SCHEMA)
    model = _chart_frames(_line_detail(monkeypatch, _TOTAL, sim_games()))[1]
    drawn = json.dumps([model, history_chart(history, 20.0).to_dict()]).lower()
    assert "#ffffff" not in drawn and '"white"' not in drawn
    marks = {layer["mark"]["type"]: layer["mark"]["color"] for layer in model["layer"][-3:]}
    assert marks == {"rule": TEXT, "point": TEXT, "text": TEXT}


def _history():  # an AppTest script body: it runs without this module's imports
    import pandas as pd
    import streamlit as st

    from sportstradamus.dashboard.components.deep_dive_tabs import render_history_tab

    # The page hands the tab a new row object on every run. Holding each one keeps two runs'
    # rows from landing on one address, as they do by chance in a live session.
    row = pd.Series(st.session_state["offer"])
    st.session_state.setdefault("rows", []).append(row)
    render_history_tab(row)
    st.button("rerun")


def test_the_opponent_filter_on_the_history_tab_keeps_its_choice(monkeypatch):
    """Choosing the opponent's games narrows the chart, and the choice holds on the next run."""
    gamelog = _GAMELOG.assign(OPP=["BOS", "LAL", "BOS"])
    monkeypatch.setattr(deep_dive_charts, "load_gamelog", lambda _league: gamelog)
    at = AppTest.from_function(_history, default_timeout=15)
    at.session_state["offer"] = {
        "Player": "Star",
        "League": "NBA",
        "Stat": "PTS",
        "Line": 19.5,
        "Opponent": "BOS",
    }
    at.run()

    def games() -> int:
        [bars] = [frame for frame in _chart_frames(at)[0] if "Side" in frame]
        return len(bars)

    assert games() == 3
    assert at.segmented_control[0].proto.required
    at.segmented_control[0].set_value("vs BOS").run()
    assert games() == 2
    at.button[0].click().run()
    assert not at.exception
    assert at.segmented_control[0].value == "vs BOS"
    assert games() == 2


_DATE = "2026-12-06"


_CATCHES = np.arange(0.0, 13.0)


_YARDS = np.arange(10.0, 141.0)


# The simulation's legs as the sidecar holds them: a tight end's catches and a back's yards.
_LEGS = pd.DataFrame(
    [
        ("NFL", _DATE, "home end", "receptions", _CATCHES, poisson.pmf(_CATCHES, 5.1)),
        ("NFL", _DATE, "home back", "rushing yards", _YARDS, norm.pdf(_YARDS, 71.0, 18.0)),
    ],
    columns=[*SIM_LEG_KEYS, "Values", "Mass"],
).assign(Mass=lambda legs: [mass / mass.sum() for mass in legs["Mass"]])


_BASE = {
    "League": "NFL",
    "Date": _DATE,
    "Payout Over": 1.83,
    "Payout Under": 1.83,
    "Book Class": "A",
    "Market Level": "player",
    "Model Version": "nfl.v1",
    "Gate": NAN,
    "Served Skew": NAN,
    "Model PIT Recal": None,
    "Book Param": NAN,
    "Book Skew": NAN,
    "Book Gate": NAN,
}


# The served model's and the books' shapes of each player-market, as a scored record carries
# them.
_RECEPTIONS = {
    "Player": "home end",
    "Stat": "receptions",
    "Market": "Receptions",
    "Dist": "NegBin",
    "CV": 0.4,
    "Projection": 4.9,
    "Model Param": 9.0,
    "Book Base Mean": 4.6,
    "Consensus Line": 4.5,
}


_RUSHING = {
    "Player": "home back",
    "Stat": "rushing yards",
    "Market": "Rushing Yards",
    "Dist": "SkewNormal",
    "CV": 0.25,
    "Projection": 70.0,
    "Model Param": 17.0,
    "Served Skew": 0.6,
    "Book Base Mean": 68.0,
    "Book Param": 16.0,
    "Book Skew": 0.3,
    "Consensus Line": 70.5,
}


# A back's fantasy points, skewed right. A line at 10.15 puts the bins' centres at x.65, so the
# bin holding 0 runs from -0.85 to 0.15.
_FANTASY = {
    "Player": "home back",
    "Stat": "fantasy points",
    "Market": "Fantasy Points",
    "Dist": "SkewNormal",
    "CV": 0.6,
    "Projection": 10.5,
    "Model Param": 7.0,
    "Served Skew": 2.0,
    "Book Base Mean": 10.0,
    "Book Param": 7.0,
    "Book Skew": 2.0,
    "Consensus Line": NAN,
}


_SPLIT = _FANTASY | {"Player": "slot back", "Projection": 32.0, "Book Base Mean": 31.0}


_OFFERS = {
    # Shapes, app, line, side, then the model's, the books' and the simulation's chance of the
    # side, and the EV fit's chance of it at the offer alone, NaN where the app does not post
    # it. Four offers of the catches on three lines and two apps: no one curve meets them all.
    "catches": (_RECEPTIONS, "Underdog", 4.5, "Over", 0.56, 0.52, 0.55, 0.54),
    "catches under": (_RECEPTIONS, "Underdog", 4.5, "Under", 0.44, 0.48, 0.45, 0.46),
    "whole": (_RECEPTIONS, "Sleeper", 5.0, "Under", 0.52, 0.5, 0.53, 0.53),
    "low": (_RECEPTIONS, "Sleeper", 3.5, "Over", 0.7, 0.68, 0.72, 0.71),
    "yards": (_RUSHING, "Underdog", 72.5, "Over", 0.45, 0.43, 0.47, 0.45),
    "unposted": (_RUSHING, "Underdog", 72.5, "Under", 0.55, 0.57, 0.53, NAN),
    "sleeper yards": (_RUSHING, "Sleeper", 66.5, "Under", 0.42, 0.4, 0.41, 0.42),
    # The Under favoured where the curve's mean sits over the line: the owner's 2026-12-05
    # report, a back's projection over his line while the pick was his Under at 51.4 %.
    "fantasy": (_FANTASY, "Underdog", 10.15, "Under", 0.5, 0.5, NAN, 0.514),
    "fantasy over": (_FANTASY, "Underdog", 10.15, "Over", 0.5, 0.5, NAN, 0.486),
    # Two apps split a fantasy score bin at different points.
    "split": (_SPLIT, "Underdog", 32.15, "Over", 0.5, 0.5, NAN, 0.5),
    "split sleeper": (_SPLIT, "Sleeper", 32.5, "Over", 0.5, 0.5, NAN, 0.5),
}


_CATCHES_GROUP = ["catches", "catches under", "whole", "low"]


_STRATUM = {"league": "NFL", "kind": "underdog_even", "book_class": "A", "level": "player"}


_WEIGHTS = {"w_book": 0.5, "w_model": 0.4, "w_fb": 0.3, "w_sim": 0.6}


@pytest.fixture(scope="module")
def board() -> pd.DataFrame:
    """The offers as the board snapshot carries them: priced off their player-market's curve,
    with its mean and median, as ``ev_stamp.price_curves`` leaves them."""
    offers = pd.DataFrame(
        [
            _BASE
            | shapes
            | {"Platform": app, "Line": line, "Bet": bet, "Win Prob": model, "Book Prob": books}
            | {"Sim Prob": sim, "Offer Fit Prob": fit}
            # Boost 0 marks a side the app does not post.
            | {"Boost": 1.0 if pd.notna(fit) else 0.0}
            for shapes, app, line, bet, model, books, sim, fit in _OFFERS.values()
        ],
        index=list(_OFFERS),
    )
    table = pd.DataFrame([_STRATUM | _WEIGHTS]).reindex(columns=live_fit.FIT_COLS)
    offers = offers.join(fit_curve.shares(offers, table))
    curves = fit_curve.stamp(offers, _LEGS)
    return offers.join(curves.rename(columns={"Curve Prob": "Fit Prob"}))


def _rows(row: pd.Series, frame: pd.DataFrame) -> pd.DataFrame:
    """``frame``'s rows of the offer's player-market: what the dialog hands the tab."""
    return frame[frame[SIM_LEG_KEYS].eq(row[SIM_LEG_KEYS]).all(axis=1)]


def _leg(row: pd.Series) -> pd.Series | None:
    """The player-market's leg in the sidecar; None where the simulation priced none."""
    legs = _rows(row, _LEGS)
    return None if legs.empty else legs.iloc[0]


def _curve(row: pd.Series, board: pd.DataFrame) -> fit_curve.Curve | None:
    return fit_curve.curve(_rows(row, board), _leg(row))


def _model_tab(row, rows, leg):  # an AppTest script body: it runs without this module's imports
    from sportstradamus.dashboard.components.deep_dive_ladder import render_model_tab

    render_model_tab(row, rows, leg)


def _render(row: pd.Series, board: pd.DataFrame) -> AppTest:
    at = AppTest.from_function(
        _model_tab, args=(row, _rows(row, board), _leg(row)), default_timeout=15
    )
    at.run()
    assert not at.exception
    return at


def _payload(at: AppTest) -> dict | None:
    """The payload the tab hands the line-slider component; None where it draws none."""
    drawn = [c for c in at.get("component_instance") if "line_slider" in c.proto.component_name]
    return json.loads(drawn[0].proto.json_args)["payload"] if drawn else None


def _stop(payload: dict, line: float) -> dict:
    [stop] = [stop for stop in payload["stops"] if stop["line"] == line]
    return stop


def _win_text(payload: dict, row: pd.Series) -> str:
    """The readout's win chance of the row's side at its line, as main.js prints it."""
    return f"{_stop(payload, row['Line'])[row['Bet'].lower()] * 100:.1f}%"


def _board_text(row: pd.Series) -> str:
    """The Board's Win % for ``row``: the grid's percentage points to one decimal."""
    return f"{round(row['Fit Prob'] * 100, 1):.1f}%"


@pytest.mark.slow
def test_every_line_on_either_app_draws_the_player_markets_one_curve(board):
    """Each row of the catches, on Underdog or Sleeper, opens on the same bins and the same
    Projection, its line where the drag starts; its Win % is the board's, read off that curve,
    not the EV fit's chance of its offer alone, which no one curve of the four offers meets."""
    assert set(board.loc[_CATCHES_GROUP, "Platform"]) == {"Underdog", "Sleeper"}
    payloads = {offer: _payload(_render(board.loc[offer], board)) for offer in _CATCHES_GROUP}

    first = payloads["catches"]
    for offer, payload in payloads.items():
        row = board.loc[offer]
        assert payload["bins"] == first["bins"]
        assert payload["projection"] == pytest.approx(board.at["catches", "Fit Median"])
        assert payload["line"] == row["Line"]
        assert _win_text(payload, row) == _board_text(row)
        assert _win_text(payload, row) != f"{row['Offer Fit Prob']:.1%}"


def test_the_projection_is_the_median_on_the_favoured_side_where_the_mean_is_not(board):
    row = board.loc["fantasy"]
    curve = _curve(row, board)

    payload = _payload(_render(row, board))

    assert _win_text(payload, row) == "51.4%"
    assert curve.mean > row["Line"] > curve.median
    assert payload["projection"] == pytest.approx(curve.median)


def test_the_explorer_prices_each_stop_and_lists_only_the_offers_apps_lines(board):
    """Off its posted lines the drag reads the curve itself; each side's least +EV boost is
    a 3-pick Power pick's break-even, and the buttons hold only the offer's app's lines, a
    side the app does not post with no boost."""
    row = board.loc["yards"]
    curve = _curve(row, board)
    payload = _payload(_render(row, board))

    off = _stop(payload, 80.0)
    assert off["over"] == pytest.approx(curve.win(80.0, "Over"), abs=1e-4)
    assert off["min_under"] == pytest.approx(1 / (off["under"] * 6.5 ** (1 / 3)), abs=1e-3)
    [rung] = payload["rungs"]
    assert rung["line"] == 72.5 and rung["under"] is None
    assert rung["over"]["ev"] == pytest.approx(row["Fit Prob"] * 6.5 ** (1 / 3), abs=1e-4)


def test_a_posted_side_without_a_shared_price_is_distinct_from_an_unposted_side(board):
    snapshot = board.copy()
    snapshot.loc[["split", "split sleeper"], ["Fit Mean", "Fit Median"]] = NAN

    for offer, reason in [
        ("split", "No curve for this stat."),
        ("unposted", "Side not posted."),
    ]:
        at = _render(snapshot.loc[offer], snapshot)
        assert [c.value for c in at.caption] == [reason]
        assert _payload(at) is None


def test_a_fit_median_the_redraw_cannot_meet_says_so_and_draws_nothing(board):
    # A snapshot stamped by another version of fit_curve, or read beside a newer run's legs.
    snapshot = board.copy()
    snapshot.loc[["split", "split sleeper"], "Fit Median"] = 32.0
    snapshot.loc[["split", "split sleeper"], "Offer Fit Prob"] = 1 - 1e-12
    row = snapshot.loc["split"]
    assert _curve(row, snapshot) is None

    at = _render(row, snapshot)

    assert [c.value for c in at.caption] == ["No curve for this stat."]
    assert _payload(at) is None


# A Sleeper main rung that went 4.5 -> 5.5, its price moving first; the offer is the 3.5
# alt rung. The fair line rises 4.5 -> 5.44: away from an Over, toward an Under.
_CHANGES = [
    {"t": "2026-09-06T15:00:00+00:00", "line": 4.5, "p_over": 0.5, "fair": 4.5},
    {"t": "2026-09-06T19:00:00+00:00", "line": 4.5, "p_over": 0.562, "fair": 4.83},
    {"t": "2026-09-07T01:30:00+00:00", "line": 5.5, "p_over": 0.481, "fair": 5.44},
]


_ALT_LINE = 3.5


def _values(spec: dict, layer: dict) -> list[dict]:
    """A layer's rows; Altair hoists every inline frame into the top-level ``datasets``."""
    return spec["datasets"][layer.get("data", spec["data"])["name"]]


def _rule(spec: dict) -> dict:
    [rule] = [lyr for lyr in spec["layer"] if lyr["mark"]["type"] == "rule"]
    return rule


def test_times_reach_vega_as_utc_instants():
    spec = movement_chart(_CHANGES, _ALT_LINE, "Over").to_dict()
    [polls] = [rows for rows in spec["datasets"].values() if "t" in rows[0]]
    stamps = [pd.Timestamp(poll["t"]) for poll in polls]
    assert all(stamp.tzinfo is not None for stamp in stamps)
    assert stamps == [pd.Timestamp(change["t"]) for change in _CHANGES]


def _movement_row(changes: list[dict], n_moves: int, n_price_moves: int) -> pd.Series:
    return pd.Series(
        {
            "series": json.dumps([change["line"] for change in changes]),
            "fair_series": json.dumps([change["fair"] for change in changes]),
            "n_moves": n_moves,
            "n_price_moves": n_price_moves,
            "changes": json.dumps(changes),
        }
    ).reindex(LINE_MOVEMENT_COLS)


def _mv_render(monkeypatch, movement: pd.Series | None) -> list[tuple[str, object]]:
    shown: list[tuple[str, object]] = []
    monkeypatch.setattr(st, "markdown", lambda body, **_: shown.append(("markdown", body)))
    monkeypatch.setattr(st, "altair_chart", lambda chart, **_: shown.append(("chart", chart)))
    render_movement_tab(movement, pd.Series({"Line": _ALT_LINE, "Bet": "Over"}))
    return shown


def test_render_draws_both_lines_moves_then_chart_at_the_rows_line(monkeypatch):
    shown = _mv_render(monkeypatch, _movement_row(_CHANGES, n_moves=1, n_price_moves=1))
    assert [kind for kind, _ in shown] == ["markdown", "chart"]
    chips = shown[0][1]
    assert 'title="Fair 4.5 → 5.44 (+0.94) · line 4.5 → 5.5"' in chips
    # The fair line rose: away from the Over, so its swatch is red.
    assert f'stroke="{RED}"' in chips and "4.5 → 5.44</span>" in chips
    assert "4.5 → 5.5</span>" in chips
    spec = shown[1][1].to_dict()
    assert _values(spec, _rule(spec)) == [{"Line": _ALT_LINE}]


def _corr_fixture() -> tuple[pd.DataFrame, dict, dict]:
    """A focus offer (idx 10) + two candidates (11, 12) on a non-0-based index, plus the
    pair map carrying their positive rho — the shape ``ranked_partners``
    resolves against. The fit and the claim rank the two pairs in opposite orders."""
    filtered = pd.DataFrame(
        {
            "Player": ["A. Wilson", "J. Young", "A. Boston"],
            "Team": ["LVA", "LVA", "IND"],
            "Market": ["PTS", "3PM", "PTS"],
            "Stat": ["PTS", "3PM", "PTS"],
            "Bet": ["Over", "Over", "Over"],
            "Line": [23.5, 2.5, 18.5],
            "League": ["WNBA", "WNBA", "WNBA"],
            "Game": ["LVA/IND", "LVA/IND", "LVA/IND"],
            "Date": ["2026-07-05", "2026-07-05", "2026-07-05"],
            "Platform": ["Underdog", "Underdog", "Underdog"],
            "Win Prob": [0.61, 0.58, 0.55],
            "Fit Prob": [0.5, 0.4, 0.46],
            "Boost": [1.0, 1.0, 1.0],
            "Push Prob": [0.0, 0.0, 0.0],
            "Kelly": [0.02, 0.03, 0.01],
        },
        index=[10, 11, 12],
    )
    focus_leg = build_leg(filtered.loc[10])
    corr = pd.DataFrame(
        {
            "League": "WNBA",
            "Date": "2026-07-05",
            "Game": ["LVA/IND", "LVA/IND"],
            "leg_a": ["A. Wilson|PTS|Over", "A. Wilson|PTS|Over"],
            "leg_b": ["J. Young|3PM|Over", "A. Boston|PTS|Over"],
            "rho": [0.4, 0.3],
        }
    )
    return filtered, focus_leg, rho_map(corr)


_NO_MODS: dict = {}


def _item(player: str, market: str, line: float) -> dict:
    return {"player": player, "market": market, "bet": "Over", "line": line, "mult": 1.1}


_YOUNG, _BOSTON = _item("J. Young", "3PM", 2.5), _item("A. Boston", "PTS", 18.5)


def test_ranked_partners_list_every_priced_pair_best_ev_first():
    """Both pairs price under 1 and still show, by the fitted EV: the claim would put
    J. Young first."""
    filtered, focus_leg, pair_rho = _corr_fixture()
    ranked = ranked_partners([_YOUNG, _BOSTON], filtered, focus_leg, pair_rho, _NO_MODS, "Underdog")

    assert [(item["player"], idx) for item, idx, _pair in ranked] == [
        ("A. Boston", 12),
        ("J. Young", 11),
    ]
    pairs = [
        score_slip(
            [focus_leg, build_leg(filtered.loc[idx])],
            pair_rho,
            _NO_MODS,
            platform="Underdog",
            bankroll=Decimal("0"),
        )
        for idx in (12, 11)
    ]
    assert [pair.ev for *_, pair in ranked] == pytest.approx([pair.ev for pair in pairs])
    assert [pair.model_ev for *_, pair in ranked] == pytest.approx(
        [pair.model_ev for pair in pairs]
    )
    assert all(pair.ev < 1 for pair in pairs)
    assert pairs[1].model_ev > pairs[0].model_ev


def test_line_partners_follow_the_priced_pairs_by_lift():
    """A team line enters no two-leg entry, so it has no pair price; it still lists, after
    the priced player pairs, the higher lift first, and the cap counts it."""
    filtered, focus_leg, pair_rho = _corr_fixture()
    team_line = {
        "Team": "LVA",
        "Market": "Points",
        "Bet": "Over",
        "League": "WNBA",
        "Game": "LVA/IND",
        "Date": "2026-07-05",
        "Platform": "Underdog",
        "Market Level": "team",
        "EV": 0.97,
    }
    lines = pd.DataFrame(
        [team_line | {"Player": "LVA", "Line": 88.5}, team_line | {"Player": "IND", "Line": 81.5}],
        index=[13, 14],
    )
    filtered = pd.concat([filtered, lines])
    lva = {"player": "LVA", "market": "Points", "bet": "Over", "line": 88.5, "mult": 1.08}
    ind = {"player": "IND", "market": "Points", "bet": "Over", "line": 81.5, "mult": 1.15}

    ranked = ranked_partners(
        [lva, _YOUNG, ind, _BOSTON], filtered, focus_leg, pair_rho, _NO_MODS, "Underdog"
    )
    assert [(idx, pair is None) for _item, idx, pair in ranked] == [
        (12, False),
        (11, False),
        (14, True),
        (13, True),
    ]

    extra = [_item(f"P{i}", "PTS", 10.5) for i in range(3)]
    extra_rows = pd.DataFrame(
        [
            filtered.loc[11].to_dict() | {"Player": item["player"], "Market": "PTS", "Line": 10.5}
            for item in extra
        ],
        index=[15, 16, 17],
    )
    capped = ranked_partners(
        [lva, ind, _YOUNG, _BOSTON, *extra],
        pd.concat([filtered, extra_rows]),
        focus_leg,
        pair_rho,
        _NO_MODS,
        "Underdog",
    )
    assert len(capped) == 5
    assert all(pair is not None for *_, pair in capped)


def _correlated():  # an AppTest script body: it runs without this module's imports
    import streamlit as st

    from sportstradamus.dashboard.components.deep_dive_tabs import render_corr_tab
    from sportstradamus.dashboard.components.slip_state import init_slip_state, show_notice

    init_slip_state()
    # As app.py draws them: the shelf's notice and the slip's count ahead of the page.
    show_notice()
    st.caption(f"{len(st.session_state['slip_legs'])} in the slip")
    render_corr_tab(st.session_state["offer"], st.session_state["offers"])


def test_a_partners_add_button_reports_what_it_did(monkeypatch, tmp_path):
    """The first press adds the partner and says so, and the count drawn ahead of the tab
    reads the new slip; a second says it is there already; and the button is off while the
    slip holds another app's legs, which no press could join."""
    for name in ("CURRENT_GAME_CORR_PATH", "CURRENT_PAIR_MODIFIERS_PATH"):
        monkeypatch.setattr(f"sportstradamus.dashboard.data.{name}", tmp_path / "absent")
    offers, focus_leg, _rho = _corr_fixture()
    offers = offers.assign(Opponent="IND")
    offer = pd.concat([offers.loc[10], pd.Series({"Corr Same": [_YOUNG], "Corr Opp": None})])
    at = AppTest.from_function(_correlated, default_timeout=15)
    at.session_state["offer"], at.session_state["offers"] = offer, offers
    at.run()
    assert at.caption[0].value == "0 in the slip"
    for said in ("Added J. Young to slip", "J. Young is already in the slip"):
        at.button(key="corr_same_slip_0").click().run()
        assert not at.exception
        assert [toast.value for toast in at.toast] == [said]
        assert [leg["player"] for leg in at.session_state["slip_legs"]] == ["J. Young"]
        assert at.caption[0].value == "1 in the slip"

    at.session_state["slip_legs"] = [focus_leg | {"platform": "Sleeper"}]
    at.session_state["slip_platform"] = "Sleeper"
    at.run()
    assert at.button(key="corr_same_slip_0").disabled


def _detail_among():  # an AppTest script body: it runs without this module's imports
    import streamlit as st

    from sportstradamus.dashboard.components.deep_dive import init_detail_state, show_detail
    from sportstradamus.dashboard.components.slip_state import init_slip_state

    init_detail_state()
    init_slip_state()
    show_detail(st.session_state["offer"], st.session_state["offers"])


def test_the_dialog_reopens_on_the_correlated_tab_after_an_add_there(monkeypatch, tmp_path):
    """The add reruns the whole page, which builds the dialog anew; it opened on its first
    tab, so a second partner meant finding the Correlated tab again."""
    for name in ("CURRENT_GAME_CORR_PATH", "CURRENT_PAIR_MODIFIERS_PATH"):
        monkeypatch.setattr(f"sportstradamus.dashboard.data.{name}", tmp_path / "absent")
    for snapshot in ("line_movement", "sim_legs", "offer_details"):
        monkeypatch.setattr(f"{_COMPONENTS}.deep_dive.load_current_{snapshot}", pd.DataFrame)
    monkeypatch.setattr(f"{_COMPONENTS}.deep_dive.load_current_game_context", lambda: _CONTEXT)
    monkeypatch.setattr(deep_dive_charts, "load_gamelog", lambda _league: pd.DataFrame())
    offers, _leg, _rho = _corr_fixture()
    # The whole dialog reads more of a row than the tab does.
    rest = {col: value for col, value in _PLAYER.items() if col not in offers.columns}
    offers = offers.assign(**rest)
    monkeypatch.setattr(f"{_COMPONENTS}.deep_dive.load_current_offers", lambda: offers)
    offer = pd.concat([offers.loc[10], pd.Series({"Corr Same": [_YOUNG], "Corr Opp": None})])
    at = AppTest.from_function(_detail_among, default_timeout=15)
    at.session_state["offer"], at.session_state["offers"] = offer, offers

    def opens_on() -> str:
        assert not at.exception
        [tabs] = at.get("tab_container")
        return at.tabs[tabs.proto.tab_container.default_tab_index].label

    at.session_state["detail_stack"] = [11, 10]
    at.run()
    assert opens_on() == ":material/history:"
    # A screen reader hears a button's label, so each is its word and the symbol is its icon.
    assert {(b.label, b.proto.icon) for b in at.button} == {
        ("Back", ":material/arrow_back:"),
        ("Open", ":material/arrow_forward:"),
        ("Add to slip", ":material/add:"),
    }
    at.button(key="corr_same_slip_0").click().run()
    assert [leg["player"] for leg in at.session_state["slip_legs"]] == ["J. Young"]
    assert opens_on() == ":material/hub:"


def _extract_corr_items(raw):
    """Mirrors ``render_corr_tab``'s ``Corr Same``/``Corr Opp`` extraction."""
    return [] if raw is None else list(raw)


_MOCKUP_COMPS = [
    {"comp": "N. Ogwumike", "n_games": 4, "avg_vs_opp": 21.8, "pct_diff": 0.14},
    {"comp": "B. Griner", "n_games": 6, "avg_vs_opp": 19.2, "pct_diff": 0.06},
    {"comp": "A. Thomas", "n_games": 3, "avg_vs_opp": 17.5, "pct_diff": 0.01},
    {"comp": "J. Jones", "n_games": 5, "avg_vs_opp": 14.9, "pct_diff": -0.09},
]


def _tab_markdown(monkeypatch) -> list[str]:
    """Every markdown block a tab renderer writes from here on."""
    drawn: list[str] = []
    monkeypatch.setattr(st, "markdown", lambda body, **_: drawn.append(body))
    return drawn


def test_comps_rows_bar_each_deviation_in_its_ramp_bucket(monkeypatch):
    """DESIGN §4: the ramp's tails take a hue and the near-neutral middle stays gray; the
    games and the comp's average sit in the row's hover title."""
    drawn = _tab_markdown(monkeypatch)
    detail = pd.Series({"comps_vs_opp": json.dumps(_MOCKUP_COMPS)})
    render_comps_tab(detail, pd.Series({"League": "WNBA", "Opponent": "IND"}))
    [html] = drawn
    rows = html.split('<div class="detail-row"')[1:]
    assert 'title="4 games · 21.8 vs IND"' in rows[0] and "+14%" in rows[0]
    fills = [row.split('fill="')[1].split('"')[0] for row in rows]
    assert fills == [DIVERGING_COLORS[7], DIVERGING_COLORS[6], GRAY, DIVERGING_COLORS[1]]
    assert "-9%" in rows[3]


def test_meter_fill_width_is_the_percentile(monkeypatch):
    drawn = _tab_markdown(monkeypatch)
    stats = [
        {"stat": "Minutes", "value": 31.0, "percentile": 0.81},
        {"stat": "Usage", "value": 0.22, "percentile": 0.29},
    ]
    render_other_stats_tab(
        pd.Series({"other_stats": json.dumps(stats)}), pd.Series({"League": "WNBA"})
    )
    [html] = drawn
    high, low = html.split('class="detail-row stat-row"')[1:]
    assert 'width="89.1"' in high and 'width="31.9"' in low


def test_corr_same_opp_none_safe_extraction():
    """A ``None`` cell (an offer with no correlated partners on that side) must
    degrade to an empty list, not crash on ``_render_corr_cards``'s
    ``if not survivors: return`` guard."""
    row = pd.Series({"Corr Same": None, "Corr Opp": None, "Team": "NYK", "Opponent": "SAS"})
    assert _extract_corr_items(row.get("Corr Same")) == []
    assert _extract_corr_items(row.get("Corr Opp")) == []

    populated = pd.Series({"Corr Same": [{"player": "X"}], "Corr Opp": None})
    assert _extract_corr_items(populated.get("Corr Same")) == [{"player": "X"}]
    assert _extract_corr_items(populated.get("Corr Opp")) == []


def test_corr_items_survive_parquet_ndarray_roundtrip(tmp_path):
    """Regression: a list<struct> cell decodes to a numpy ndarray after a parquet
    round-trip, not a Python list — every real dashboard read of ``current_offers``
    goes through exactly this round-trip. ``x or []`` raises ValueError ("truth value
    of an array with more than one element is ambiguous") the moment an offer has 2+
    correlated partners on one side, which is the common case, not an edge case —
    caught here by actually writing+reading parquet rather than constructing an
    in-memory list that would mask the bug."""
    partners = [{"player": "A", "mult": 1.1}, {"player": "B", "mult": 1.2}]
    path = tmp_path / "corr_roundtrip.parquet"
    pd.DataFrame({"Corr Same": [partners], "Corr Opp": [None]}).to_parquet(path)
    row = pd.read_parquet(path).iloc[0]

    assert isinstance(row.get("Corr Same"), np.ndarray)  # confirms the round-trip shape
    assert _extract_corr_items(row.get("Corr Same")) == partners
    assert _extract_corr_items(row.get("Corr Opp")) == []


def test_corr_partner_lookup_pins_platform_across_markets_and_lines():
    """Regression for the retired ``_find_corr_row_idx``: it matched a correlated
    partner back to an offer row by player-name substring alone, with no market/line
    check — two different props on the same player would collide (and, since
    ``filtered`` can hold both platforms at once on Board, so could two books' rows).
    The structured partner record now carries player/market/bet/line, and
    ``ranked_partners`` resolves it via ``find_offer_idx`` pinned to the *displayed
    offer's own* platform — the fix threaded through in this task."""
    filtered = pd.DataFrame(
        {
            "Player": ["Mitchell Robinson", "Mitchell Robinson", "Mitchell Robinson"],
            "Market": ["PRA", "REB", "PRA"],
            "Bet": ["Over", "Over", "Over"],
            "Line": [9.5, 5.5, 9.5],
            "Platform": ["Underdog", "Underdog", "Sleeper"],
            "Boost": [1.03, 1.06, 1.85],
        }
    )
    partner = {"player": "Mitchell Robinson", "market": "PRA", "bet": "Over", "line": 9.5}

    # Same player, same market/line, but two different books at different Boosts —
    # the platform-blind old code would grab whichever row's index came first.
    assert find_offer_idx(partner, filtered, platform="Underdog") == 0
    assert find_offer_idx(partner, filtered, platform="Sleeper") == 2

    # Same player, different market (REB vs PRA) — a substring match on "Mitchell
    # Robinson Over ... " alone (the old _find_corr_row_idx logic) couldn't tell
    # these apart; the structured lookup must not resolve the REB row for a PRA partner.
    reb_partner = {"player": "Mitchell Robinson", "market": "REB", "bet": "Over", "line": 5.5}
    assert find_offer_idx(reb_partner, filtered, platform="Underdog") == 1
    assert find_offer_idx(partner, filtered, platform="Underdog") != 1


def test_stored_partner_resolves_on_a_board_renamed_through_the_platform_map():
    """Scoring runs under the platform's labels and the board run then renames ``Market``
    through the platform's map, so a partner is stored under the mapped name. Stored
    under the label ("Receiving Yards") no Underdog partner met its board row, and every
    pairing card came up empty. The mapped name is the board's and not the league's own
    key: an NHL assists row is ``AST`` there."""
    scored = pd.DataFrame(
        {
            "League": ["NFL", "NHL"],
            "Player": ["Travis Kelce", "Connor McDavid"],
            "Market": ["Receiving Yards", "Assists"],
            "Bet": ["Over", "Under"],
            "Line": [60.5, 1.5],
            "Corr Mult": [1.08, 1.04],
        }
    )
    board = scored.assign(Market=scored["Market"].map(stat_map["Underdog"]), Platform="Underdog")

    partners = corr_partners(scored, stat_map["Underdog"])

    assert [find_offer_idx(partner, board, platform="Underdog") for partner in partners] == [0, 1]
    assert [leg_label(partner) for partner in partners] == [
        "Travis Kelce Over 60.5 Receiving Yards",
        # The display map names NHL assists by the league's key, and the label is read under it.
        "Connor McDavid Under 1.5 Assists",
    ]
