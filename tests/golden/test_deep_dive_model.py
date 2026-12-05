"""The Model tab: the fit's distribution, and the board's Win % and Projection read off it.

A scoring run stamps each player offer's ``Fit Mean`` off its curve (``blend/fit_curve``): its
pillars pooled by their shares and tilted until its side's chance is ``Fit Prob``. The tab
draws that curve again from the board row and the offer's leg in the simulation's sidecar, so
the numbers under the chart must read what the board reads for the row. A row with no
``Fit Mean`` says why in one caption and draws nothing.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, poisson
from streamlit.testing.v1 import AppTest

from sportstradamus.blend import fit_curve, live_fit
from sportstradamus.dashboard.columns import number_text
from sportstradamus.dashboard.components import deep_dive_model
from sportstradamus.dashboard.components.deep_dive import _detail_row
from sportstradamus.dashboard.theme import GOLD, GRAY, GREEN, PILLAR_COLORS, RED
from sportstradamus.helpers.io import SIM_LEG_KEYS
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION

NAN = float("nan")
_DATE = "2026-12-06"
_CATCHES = np.arange(0.0, 13.0)
_YARDS = np.arange(10.0, 141.0)
# The simulation's legs as the sidecar holds them: a tight end's catches, two backs' yards.
_LEGS = pd.DataFrame(
    [
        ("NFL", _DATE, "home end", "receptions", _CATCHES, poisson.pmf(_CATCHES, 5.1)),
        ("NFL", _DATE, "home back", "rushing yards", _YARDS, norm.pdf(_YARDS, 71.0, 18.0)),
        ("NFL", _DATE, "far back", "rushing yards", _YARDS, norm.pdf(_YARDS, 63.0, 16.0)),
    ],
    columns=[*SIM_LEG_KEYS, "Values", "Mass"],
).assign(Mass=lambda legs: [mass / mass.sum() for mass in legs["Mass"]])
_BASE = {
    "League": "NFL",
    "Date": _DATE,
    "Platform": "Underdog",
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
# The served model's and the books' shapes of each market, as a scored record carries them.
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
_WITHHELD = _RUSHING | {
    "Player": "far back",
    "Model Version": BOOK_FALLBACK_VERSION,
    "Projection": 64.0,
    "Book Base Mean": 64.0,
    "Book Param": 15.0,
    "Book Skew": 0.2,
    "Consensus Line": 64.5,
}
_OFFERS = {
    # Shapes, line, side, then the model's, the books', the simulation's and the fit's chance
    # of the side. The last two the fit priced nothing and past any tilt: a count cannot
    # fall below 0, so no tilt leaves an Under that sure.
    "catches": (_RECEPTIONS, 4.5, "Over", 0.56, 0.52, 0.55, 0.54),
    "whole": (_RECEPTIONS, 5.0, "Under", 0.49, 0.5, 0.47, 0.48),
    "yards": (_RUSHING, 72.5, "Under", 0.55, 0.57, 0.53, 0.55),
    "fallback": (_WITHHELD, 64.5, "Over", 0.47, 0.47, 0.5, 0.49),
    "unpriced": (_RUSHING, 72.5, "Over", 0.45, 0.43, 0.47, NAN),
    "unmet": (_RECEPTIONS, 4.5, "Under", 0.44, 0.48, 0.45, 1 - 1e-6),
}
_STRATUM = {"league": "NFL", "kind": "underdog_even", "book_class": "A", "level": "player"}
_WEIGHTS = {"w_book": 0.5, "w_model": 0.4, "w_fb": 0.3, "w_sim": 0.6}


@pytest.fixture(scope="module")
def board() -> pd.DataFrame:
    """The offers as the board snapshot carries them, stamped with their curves' shares and means."""
    offers = pd.DataFrame(
        [
            _BASE
            | shapes
            | {"Line": line, "Bet": bet, "Win Prob": model, "Book Prob": books}
            | {"Sim Prob": sim, "Fit Prob": fit}
            for shapes, line, bet, model, books, sim, fit in _OFFERS.values()
        ],
        index=list(_OFFERS),
    )
    table = pd.DataFrame([_STRATUM | _WEIGHTS]).reindex(columns=live_fit.FIT_COLS)
    return offers.join(fit_curve.stamp(offers, table, _LEGS))


def _leg(row: pd.Series) -> pd.Series | None:
    """The offer's leg, found the way the dialog finds it."""
    return _detail_row(row, _LEGS, SIM_LEG_KEYS)


def _model_tab(row, leg):  # an AppTest script body: it runs without this module's imports
    from sportstradamus.dashboard.components.deep_dive_model import render_model_tab

    render_model_tab(row, leg)


def _render(row: pd.Series) -> AppTest:
    at = AppTest.from_function(_model_tab, args=(row, _leg(row)), default_timeout=15)
    at.run()
    assert not at.exception
    return at


def _numbers(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.metric}


def _specs(at: AppTest) -> list[dict]:
    return [json.loads(chart.proto.spec) for chart in at.get("vega_lite_chart")]


def _pillars(spec: dict) -> list[str]:
    """The outlines the chart draws, in its legend's order."""
    [domain] = [
        layer["encoding"]["color"]["scale"]["domain"]
        for layer in spec["layer"]
        if layer["encoding"].get("color", {}).get("field") == "Pillar"
    ]
    return domain


def _board_text(row: pd.Series) -> tuple[str, str]:
    """The Board's Win % and Projection for ``row``: the grid's percentage points to one
    decimal, and the projection to two, as the grid rounds it and the cards print it."""
    return f"{round(row['Fit Prob'] * 100, 1):.1f}%", number_text(row["Fit Mean"], ".2f")


@pytest.mark.parametrize(
    ("offer", "pillars"),
    [
        ("catches", ["Model", "Books", "Simulation"]),
        ("whole", ["Model", "Books", "Simulation"]),
        ("yards", ["Model", "Books", "Simulation"]),
        # A withheld cell served the books' price: its model leg is the books', drawn once.
        ("fallback", ["Books", "Simulation"]),
    ],
)
def test_the_tab_reads_the_boards_win_and_projection_off_the_curve_it_draws(board, offer, pillars):
    row = board.loc[offer]
    curve = fit_curve.curve(row, _leg(row))
    at = _render(row)

    numbers = _numbers(at)
    assert (f"{curve.win(row['Bet']):.1%}", f"{curve.mean:.2f}") == _board_text(row)
    assert (numbers["Win %"], numbers["Projection"]) == _board_text(row)
    [spec] = _specs(at)
    assert _pillars(spec) == pillars
    shares = [label.removesuffix(" share") for label in numbers if label.endswith(" share")]
    assert shares == pillars
    assert [c.value for c in at.caption] == [deep_dive_model._KEY]


def test_each_share_is_the_pools_weight_on_its_leg(board):
    served, withheld = board.loc["yards"], board.loc["fallback"]
    curve = fit_curve.curve(served, _leg(served))
    assert sum(curve.shares) == pytest.approx(1.0) and min(curve.shares) > 0
    numbers = _numbers(_render(served))
    assert [numbers[f"{name} share"] for name in ("Model", "Books", "Simulation")] == [
        f"{share:.0%}" for share in curve.shares
    ]
    # The fit pools a withheld row's one book leg under its model's and its books' shares.
    curve = fit_curve.curve(withheld, _leg(withheld))
    assert curve.shares.book == 0
    assert _numbers(_render(withheld))["Books share"] == f"{curve.shares.model:.0%}"


def test_a_whole_line_reads_its_push_and_a_half_line_has_none(board):
    whole, half = board.loc["whole"], board.loc["catches"]
    push = fit_curve.curve(whole, _leg(whole)).push
    assert push > 0
    assert _numbers(_render(whole))["Push"] == f"{push:.1%}"
    assert "Push" not in _numbers(_render(half))


def _blank(row: pd.Series, columns: list[str]) -> pd.Series:
    blanked = row.copy()
    blanked[columns] = NAN
    return blanked


@pytest.mark.parametrize(
    ("offer", "blanked", "caption"),
    [
        # A snapshot from before the fit's distribution reads its columns blank; one from
        # before the EV stamp too has no Fit Prob, and still predates the curve first.
        ("catches", fit_curve.COLS, deep_dive_model._PREDATES),
        ("catches", [*fit_curve.COLS, "Fit Prob"], deep_dive_model._PREDATES),
        ("unpriced", [], deep_dive_model._UNPRICED),
        ("unmet", [], deep_dive_model._UNMET),
    ],
    ids=["predates", "predates-the-stamp", "unpriced", "unmet"],
)
def test_a_row_without_a_fit_mean_says_why_and_draws_nothing(board, offer, blanked, caption):
    row = _blank(board.loc[offer], blanked)
    assert np.isnan(row["Fit Mean"])

    at = _render(row)

    assert [c.value for c in at.caption] == [caption]
    assert not _specs(at)
    assert not at.metric


def test_a_fit_mean_the_redraw_cannot_meet_says_so_and_draws_nothing(board):
    # A snapshot stamped by another version of fit_curve, or read beside a newer run's legs.
    row = board.loc["unmet"].copy()
    row["Fit Mean"] = 4.0
    assert fit_curve.curve(row, _leg(row)) is None

    at = _render(row)

    assert [c.value for c in at.caption] == [deep_dive_model._UNMET]
    assert not _specs(at)
    assert not at.metric


def _frames_of(row: pd.Series, leg: pd.Series | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    curve = fit_curve.curve(row, leg)
    legs = deep_dive_model._pillar_legs(curve, row)
    return deep_dive_model._chart_frames(curve, legs, row["Consensus Line"])


def test_each_bar_takes_its_side_of_the_line_and_the_push_bin_is_on_it(board):
    row = board.loc["whole"]
    bars, _ = _frames_of(row, _leg(row))

    sides = bars.groupby("Side")["x"].agg(["min", "max"])
    assert sides.at["Under", "max"] < row["Line"] < sides.at["Over", "min"]
    assert sides.loc["Push"].tolist() == [row["Line"]] * 2
    half, _ = _frames_of(board.loc["catches"], _leg(board.loc["catches"]))
    assert set(half["Side"]) == {"Over", "Under"}


@pytest.mark.parametrize(
    ("line", "consensus"),
    [(72.5, NAN), (72.5, 70.5), (72.5, 125.5), (72.5, 15.5), (140.5, NAN)],
    # The fit's mass runs 20 to 121 yards: a line on a bin's edge past either end needs the
    # bin beyond it to stand inside.
    ids=["no-consensus", "consensus-inside", "consensus-above", "consensus-below", "line-above"],
)
def test_the_x_range_holds_the_fits_mass_and_both_lines_and_drops_the_empty_tail(
    board, line, consensus
):
    row = board.loc["yards"]
    curve = dataclasses.replace(fit_curve.curve(row, _leg(row)), line=line)

    bars, outlines = deep_dive_model._chart_frames(
        curve, deep_dive_model._pillar_legs(curve, row), consensus
    )

    assert bars["Chance"].sum() > 1 - 2 * deep_dive_model._TAIL
    assert len(bars) < len(curve.centers) / 2
    shown = [line] if np.isnan(consensus) else [line, consensus]
    assert all(bars["Low"].min() < line < bars["High"].max() for line in shown)
    assert (bars["High"] - bars["Low"]).eq(1).all()
    edges = [*bars["Low"], bars["High"].iloc[-1]]
    for _, outline in outlines.groupby("Pillar"):
        assert outline["x"].tolist() == edges


@pytest.mark.parametrize(
    ("offer", "columns", "with_leg", "pillars"),
    [
        ("yards", {}, True, ["Model", "Books", "Simulation"]),
        ("yards", {}, False, ["Model", "Books"]),
        ("yards", {"Book Base Mean": NAN}, True, ["Model", "Simulation"]),
        ("fallback", {}, True, ["Books", "Simulation"]),
        ("fallback", {"Book Base Mean": NAN}, True, ["Simulation"]),
    ],
    ids=["three", "no-simulation", "no-books", "fallback", "fallback-without-books"],
)
def test_the_outlines_are_the_legs_the_offer_has(board, offer, columns, with_leg, pillars):
    row = board.loc[offer].copy()
    for column, value in columns.items():
        row[column] = value

    _, outlines = _frames_of(row, _leg(row) if with_leg else None)

    assert list(dict.fromkeys(outlines["Pillar"])) == pillars


def _spec_of(row: pd.Series) -> tuple[fit_curve.Curve, dict]:
    curve = fit_curve.curve(row, _leg(row))
    bars, outlines = _frames_of(row, _leg(row))
    chart = deep_dive_model._chart(bars, outlines, curve, row["Consensus Line"], row["Market"])
    return curve, chart.to_dict()


@pytest.mark.parametrize("consensus", [NAN, 70.5])
def test_the_projection_is_a_white_point_on_the_axis_and_no_mark_is_gold(board, consensus):
    row = board.loc["yards"].copy()
    row["Consensus Line"] = consensus

    curve, spec = _spec_of(row)

    assert GOLD.lower() not in json.dumps(spec).lower()
    [point] = [layer for layer in spec["layer"] if layer["mark"]["type"] == "point"]
    assert point["mark"]["color"] == "#FFFFFF"
    [projection] = spec["datasets"][point["data"]["name"]]
    assert projection["Projection"] == curve.mean and projection["Chance"] == 0
    rules = [layer for layer in spec["layer"] if layer["mark"]["type"] == "rule"]
    app = [rule for rule in rules if rule["mark"].get("strokeDash")]
    assert len(app) == 1 and app[0]["mark"]["color"] == "#FFFFFF"
    consensus_rules = [rule for rule in rules if not rule["mark"].get("strokeDash")]
    assert [rule["mark"]["color"] for rule in consensus_rules] == (
        [] if np.isnan(consensus) else [GRAY]
    )


def test_the_bars_take_the_sides_colors_and_the_outlines_the_pillars(board):
    _, spec = _spec_of(board.loc["whole"])

    scales = {
        layer["mark"]["type"]: layer["encoding"]["color"]["scale"]
        for layer in spec["layer"]
        if "color" in layer["encoding"]
    }
    assert scales["bar"] == {"domain": ["Over", "Under", "Push"], "range": [GREEN, RED, GRAY]}
    names = ["Model", "Books", "Simulation"]
    assert scales["line"] == {"domain": names, "range": [PILLAR_COLORS[name] for name in names]}
    assert spec["resolve"] == {"scale": {"color": "independent"}}


def test_the_axis_names_the_market_by_its_label_where_the_row_has_one(board):
    row = board.loc["yards"]
    labelled = row.copy()
    labelled["Market Display"] = "Rush Yards"

    titles = [
        _specs(_render(offer))[0]["layer"][0]["encoding"]["x"]["title"] for offer in (row, labelled)
    ]

    assert titles == ["Rushing Yards", "Rush Yards"]


@pytest.mark.parametrize("offer", ["catches", "yards"])
def test_the_projections_label_reads_off_the_side_away_from_the_app_line(board, offer):
    curve, spec = _spec_of(board.loc[offer])

    [label] = [layer for layer in spec["layer"] if layer["mark"]["type"] == "text"]
    away = np.sign(curve.mean - curve.line)
    assert away != 0
    assert np.sign(label["mark"]["dx"]) == away
    assert label["mark"]["align"] == ("left" if away > 0 else "right")
