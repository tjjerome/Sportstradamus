"""The Model tab: a player-market's one fit distribution, and the board's numbers read off it.

A scoring run draws one curve a player-market (``blend/fit_curve``) over every line both apps
post of it, reads each offer's ``Fit Prob`` off it and stamps its median, ``Fit Median``, as the
board's Projection. The tab draws that curve again from the board's rows of the player-market
and its leg in the simulation's sidecar: whichever line's row opens it, on either app, it draws
the same bars, and the numbers under them read what the board reads for the row. A row with no
curve says why in one caption and draws nothing.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from scipy.stats import norm, poisson
from streamlit.testing.v1 import AppTest

from sportstradamus.blend import fit_curve, live_fit
from sportstradamus.dashboard.columns import number_text
from sportstradamus.dashboard.components import deep_dive_model
from sportstradamus.dashboard.components.deep_dive import _detail_row, _detail_rows
from sportstradamus.dashboard.theme import GOLD, GRAY, GREEN, RED
from sportstradamus.helpers.io import SIM_LEG_KEYS

NAN = float("nan")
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
    # Two apps' lines that no unit lattice holds: the player-market has no curve.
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
            for shapes, app, line, bet, model, books, sim, fit in _OFFERS.values()
        ],
        index=list(_OFFERS),
    )
    table = pd.DataFrame([_STRATUM | _WEIGHTS]).reindex(columns=live_fit.FIT_COLS)
    offers = offers.join(fit_curve.shares(offers, table))
    curves = fit_curve.stamp(offers, _LEGS)
    return offers.join(curves[["Fit Mean", "Fit Median"]]).assign(
        **{"Fit Prob": curves["Curve Prob"].fillna(offers["Offer Fit Prob"])}
    )


def _rows(row: pd.Series, board: pd.DataFrame) -> pd.DataFrame:
    """The board's rows of the offer's player-market, found the way the dialog finds them."""
    return _detail_rows(row, board, SIM_LEG_KEYS)


def _leg(row: pd.Series) -> pd.Series | None:
    """The player-market's leg, found the way the dialog finds it."""
    return _detail_row(row, _LEGS, SIM_LEG_KEYS)


def _curve(row: pd.Series, board: pd.DataFrame) -> fit_curve.Curve | None:
    return fit_curve.curve(_rows(row, board), _leg(row))


def _model_tab(row, rows, leg):  # an AppTest script body: it runs without this module's imports
    from sportstradamus.dashboard.components.deep_dive_model import render_model_tab

    render_model_tab(row, rows, leg)


def _render(row: pd.Series, board: pd.DataFrame) -> AppTest:
    at = AppTest.from_function(
        _model_tab, args=(row, _rows(row, board), _leg(row)), default_timeout=15
    )
    at.run()
    assert not at.exception
    return at


def _numbers(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.metric}


def _drawn_bars(at: AppTest) -> pd.DataFrame:
    """The bars of the tab's chart, as the chart's data carries them."""
    [chart] = at.get("vega_lite_chart")
    frames = [pa.ipc.open_stream(data.data.data).read_all() for data in chart.proto.datasets]
    [bars] = [frame.to_pandas() for frame in frames if "Side" in frame.column_names]
    return bars


def _board_text(row: pd.Series) -> tuple[str, str]:
    """The Board's Win % and Projection for ``row``: the grid's percentage points to one
    decimal, and the projection to two, as the grid rounds it and the cards print it."""
    return f"{round(row['Fit Prob'] * 100, 1):.1f}%", number_text(row["Fit Median"], ".2f")


def _spec(row: pd.Series, board: pd.DataFrame) -> dict:
    chart = deep_dive_model._chart(
        _curve(row, board), row["Line"], row["Consensus Line"], row["Market"], row["Fit Median"]
    )
    return chart.to_dict()


def _layers(spec: dict, mark: str) -> list[dict]:
    return [layer for layer in spec["layer"] if layer["mark"]["type"] == mark]


def test_every_line_on_either_app_draws_the_player_markets_one_curve(board):
    """Each row of the catches, on Underdog or Sleeper, opens on the same bars, split at its
    own line, and the same Projection; its Win % is the board's, read off that curve, not the
    EV fit's chance of its offer alone, which no one curve of the four offers meets."""
    assert set(board.loc[_CATCHES_GROUP, "Platform"]) == {"Underdog", "Sleeper"}
    renders = {offer: _render(board.loc[offer], board) for offer in _CATCHES_GROUP}

    drawn = {offer: _drawn_bars(at) for offer, at in renders.items()}
    first = drawn["catches"][["Low", "High", "Chance"]]
    for offer, bars in drawn.items():
        pd.testing.assert_frame_equal(bars[["Low", "High", "Chance"]], first)
        under, over = (bars.loc[bars["Side"].eq(name)] for name in ("Under", "Over"))
        assert under["High"].max() <= board.at[offer, "Line"] <= over["Low"].min()
    numbers = {offer: _numbers(at) for offer, at in renders.items()}
    projection = number_text(board.at["catches", "Fit Median"], ".2f")
    assert {read["Projection"] for read in numbers.values()} == {projection}
    for offer, read in numbers.items():
        assert read["Win %"] == _board_text(board.loc[offer])[0]
        assert read["Win %"] != f"{board.at[offer, 'Offer Fit Prob']:.1%}"


@pytest.mark.parametrize("offer", ["catches", "whole", "yards", "sleeper yards", "fantasy"])
def test_the_tab_reads_the_boards_win_and_projection_off_the_curve_it_draws(board, offer):
    row = board.loc[offer]
    curve = _curve(row, board)
    at = _render(row, board)

    numbers = _numbers(at)
    assert (f"{curve.win(row['Line'], row['Bet']):.1%}", f"{curve.median:.2f}") == _board_text(row)
    assert (numbers["Win %"], numbers["Projection"]) == _board_text(row)
    # The curve's numbers alone: no pillar's share of it.
    assert list(numbers) == ["Win %", "Projection", *(["Push"] if offer == "whole" else [])]
    assert [c.value for c in at.caption] == [deep_dive_model._KEY]


def test_the_tab_prints_the_boards_own_numbers_where_its_redraw_lands_a_hair_off(board):
    # The run fits a ladder's tilt to the optimizer's tolerance, so a redraw from the board's
    # rows can land a hair off the stamp: on prod's first curve board, a quarterback's yards by
    # 0.007 in its median. The tab prints what the Board prints and marks the Board's median.
    snapshot = board.copy()
    snapshot.loc[_CATCHES_GROUP, "Fit Median"] += 0.05
    snapshot.loc["catches", "Fit Prob"] += 0.004
    row = snapshot.loc["catches"]
    curve = _curve(row, snapshot)
    assert f"{curve.median:.2f}" != number_text(row["Fit Median"], ".2f")

    numbers = _numbers(_render(row, snapshot))
    [point] = _layers(_spec(row, snapshot), "point")

    assert (numbers["Win %"], numbers["Projection"]) == _board_text(row)
    assert numbers["Win %"] != f"{curve.win(row['Line'], row['Bet']):.1%}"
    [projection] = _spec(row, snapshot)["datasets"][point["data"]["name"]]
    assert projection["Projection"] == row["Fit Median"]


def test_the_projection_is_the_median_on_the_favoured_side_where_the_mean_is_not(board):
    row = board.loc["fantasy"]
    curve = _curve(row, board)

    numbers = _numbers(_render(row, board))

    assert numbers["Win %"] == "51.4%"
    assert curve.mean > row["Line"] > curve.median
    assert numbers["Projection"] == f"{curve.median:.2f}" != f"{curve.mean:.2f}"


def test_a_whole_line_reads_its_push_and_a_half_line_has_none(board):
    whole, half = board.loc["whole"], board.loc["catches"]
    push = _curve(whole, board).push(whole["Line"])
    assert push > 0
    assert _numbers(_render(whole, board))["Push"] == f"{push:.1%}"
    assert "Push" not in _numbers(_render(half, board))


@pytest.mark.parametrize(
    ("offer", "blanked", "caption"),
    [
        # A snapshot from before the one curve per player-market reads its columns blank on
        # every row; one from before the EV stamp has no Fit Prob either, and still predates
        # the curve first.
        ("catches", ["Offer Fit Prob", "Fit Mean", "Fit Median"], deep_dive_model._PREDATES),
        (
            "catches",
            ["Offer Fit Prob", "Fit Mean", "Fit Median", "Fit Prob"],
            deep_dive_model._PREDATES,
        ),
        # A side the app does not post has no Win %, though its player-market's curve gives
        # it a Projection.
        ("unposted", [], deep_dive_model._UNPOSTED),
        ("split", [], deep_dive_model._UNMET),
    ],
    ids=["predates", "predates-the-stamp", "unposted", "unmet"],
)
def test_a_row_without_a_curve_says_why_and_draws_nothing(board, offer, blanked, caption):
    snapshot = board.copy()
    snapshot[blanked] = NAN
    row = snapshot.loc[offer]

    at = _render(row, snapshot)

    assert [c.value for c in at.caption] == [caption]
    assert not at.get("vega_lite_chart")
    assert not at.metric


def test_a_fit_median_the_redraw_cannot_meet_says_so_and_draws_nothing(board):
    # A snapshot stamped by another version of fit_curve, or read beside a newer run's legs.
    snapshot = board.copy()
    snapshot.loc[["split", "split sleeper"], "Fit Median"] = 32.0
    row = snapshot.loc["split"]
    assert _curve(row, snapshot) is None

    at = _render(row, snapshot)

    assert [c.value for c in at.caption] == [deep_dive_model._UNMET]
    assert not at.get("vega_lite_chart")
    assert not at.metric


def test_each_bar_takes_its_side_of_the_line_and_the_push_bin_is_on_it(board):
    row = board.loc["whole"]
    bars = deep_dive_model._bars(_curve(row, board), row["Line"], row["Consensus Line"])

    sides = bars.groupby("Side")["Value"].agg(["min", "max"])
    assert sides.at["Under", "max"] < row["Line"] < sides.at["Over", "min"]
    assert sides.loc["Push"].tolist() == [row["Line"]] * 2
    half = board.loc["catches"]
    halved = deep_dive_model._bars(_curve(half, board), half["Line"], half["Consensus Line"])
    assert set(halved["Side"]) == {"Over", "Under"}


@pytest.mark.parametrize(
    ("line", "consensus"),
    [(72.5, NAN), (72.5, 70.5), (72.5, 140.5), (72.5, 5.5), (150.5, NAN)],
    # The fit's mass runs 16 to 128 yards: a line on a bin's edge past either end needs the
    # bin beyond it to stand inside.
    ids=["no-consensus", "consensus-inside", "consensus-above", "consensus-below", "line-above"],
)
def test_the_x_range_holds_the_fits_mass_and_both_lines_and_drops_the_empty_tail(
    board, line, consensus
):
    curve = _curve(board.loc["yards"], board)

    bars = deep_dive_model._bars(curve, line, consensus)

    assert bars["Chance"].sum() > 1 - 2 * deep_dive_model._TAIL
    assert curve.centers[0] < bars["Value"].min() and bars["Value"].max() < curve.centers[-1]
    shown = [line] if np.isnan(consensus) else [line, consensus]
    assert all(bars["Low"].min() < value < bars["High"].max() for value in shown)
    assert (bars["High"] - bars["Low"]).eq(1).all()


@pytest.mark.parametrize("offer", ["fantasy", "catches"])
def test_no_value_on_the_chart_reads_below_zero(board, offer):
    """The bins start at the one holding 0, whose low edge sits under it, and on fantasy
    points' 10.15 lattice its centre too: its tooltip reads 0, and the axis, unniced in whole
    steps over values all above -1, has no whole tick below 0."""
    row = board.loc[offer]
    curve = _curve(row, board)
    assert -1 < curve.centers[0] - 0.5 < 0
    spec = _spec(row, board)

    [bars] = _layers(spec, "bar")
    tooltips = bars["encoding"]["tooltip"]
    [shown] = [tip["field"] for tip in tooltips if tip.get("title") == row["Market"]]
    values = pd.DataFrame(spec["datasets"][bars["data"]["name"]])
    assert values[shown].min() == 0
    assert (values[shown] >= 0).all()
    x = bars["encoding"]["x"]
    assert x["scale"]["nice"] is False and x["axis"]["tickMinStep"] == 1
    on_x = [
        record[encoding["field"]]
        for layer in spec["layer"]
        for channel, encoding in layer["encoding"].items()
        if channel in ("x", "x2")
        for record in spec["datasets"][layer["data"]["name"]]
    ]
    assert min(on_x) > -1


@pytest.mark.parametrize("consensus", [NAN, 70.5])
def test_the_chart_is_the_curves_bars_the_lines_and_the_projection_and_no_mark_is_gold(
    board, consensus
):
    row = board.loc["yards"].copy()
    row["Consensus Line"] = consensus
    curve = _curve(row, board)

    spec = _spec(row, board)

    assert GOLD.lower() not in json.dumps(spec).lower()
    consensus_rule = [] if np.isnan(consensus) else ["rule"]
    assert [layer["mark"]["type"] for layer in spec["layer"]] == [
        "bar",
        *consensus_rule,
        "rule",
        "point",
        "text",
    ]
    [bars] = _layers(spec, "bar")
    assert bars["encoding"]["color"]["scale"] == {
        "domain": ["Over", "Under", "Push"],
        "range": [GREEN, RED, GRAY],
    }
    assert "resolve" not in spec
    [point] = _layers(spec, "point")
    assert point["mark"]["color"] == "#FFFFFF"
    [projection] = spec["datasets"][point["data"]["name"]]
    assert projection["Projection"] == curve.median and projection["Chance"] == 0
    rules = _layers(spec, "rule")
    app = [rule for rule in rules if rule["mark"].get("strokeDash")]
    assert len(app) == 1 and app[0]["mark"]["color"] == "#FFFFFF"
    consensus_rules = [rule for rule in rules if not rule["mark"].get("strokeDash")]
    assert [rule["mark"]["color"] for rule in consensus_rules] == [GRAY] * len(consensus_rule)


def test_the_axis_names_the_market_by_its_label_where_the_row_has_one(board):
    row = board.loc["yards"]
    labelled = row.copy()
    labelled["Market Display"] = "Rush Yards"

    titles = [
        json.loads(_render(offer, board).get("vega_lite_chart")[0].proto.spec)["layer"][0][
            "encoding"
        ]["x"]["title"]
        for offer in (row, labelled)
    ]

    assert titles == ["Rushing Yards", "Rush Yards"]


@pytest.mark.parametrize("offer", ["catches", "fantasy"])
def test_the_projections_label_reads_off_the_side_away_from_the_app_line(board, offer):
    row = board.loc[offer]
    curve = _curve(row, board)

    [label] = _layers(_spec(row, board), "text")

    away = np.sign(curve.median - row["Line"])
    assert away != 0
    assert np.sign(label["mark"]["dx"]) == away
    assert label["mark"]["align"] == ("left" if away > 0 else "right")
