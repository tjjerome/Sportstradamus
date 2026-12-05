"""AppTest for Lab Diagnostics' Pillars section: the nightly pillar scores in four tabs.

The scores and calibration bins reach the page through their loaders, from parquet files
written here. History is pointed at a missing file, so the page stops below the section:
the section must not need it. Lab pages need ``AppTest._page_hash`` set after
``switch_page`` (see ``test_dashboard_render_smoke.py``'s module docstring).
"""

from __future__ import annotations

import importlib
import json
import tomllib
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from sportstradamus.blend import pillar_scores
from sportstradamus.blend.live_fit import FIT_WINDOW_DAYS
from sportstradamus.dashboard import theme

_APP = Path("src/sportstradamus/dashboard/app.py").resolve()
_CONFIG = Path(".streamlit/config.toml").resolve()
_PILLARS = list(pillar_scores.PILLARS)
_TABS = ["Against the app", "Calibration", "Head-to-head", "Mean error"]
_WINDOW = f"last {FIT_WINDOW_DAYS} days of settled posted offers"


def _cell(league, pillar, rows, metric, estimate, *, market="all", n_legs=1200) -> dict:
    return {
        "league": league,
        "market": market,
        "pillar": pillar,
        "rows": rows,
        "metric": metric,
        "n_legs": n_legs,
        "n_dates": 30,
        "coverage": n_legs / 3000,
        "score": 0.231,
        "app_score": 0.233,
        "estimate": estimate,
        "lo": estimate - 0.002,
        "hi": estimate + 0.001,
    }


def _scores() -> pd.DataFrame:
    """Every league pooled and the NFL with all four pillars; the NBA without the simulation."""
    cells = []
    for league in ("all", "NFL"):
        for i, pillar in enumerate(_PILLARS):
            cells += [
                _cell(league, pillar, "priced", "brier", 0.001 * (i - 1)),
                _cell(league, pillar, "priced", "log_loss", 0.002 * (i - 1)),
                _cell(league, pillar, "priced", "bias", -0.01 * i),
                _cell(league, pillar, "common", "brier", 0.0005 * i, n_legs=1835),
                _cell(league, pillar, "common", "log_loss", 0.0007 * i, n_legs=1835),
                _cell(league, pillar, "common", "bias", 0.003 * i, n_legs=1835),
            ]
    # Written out of order, so neither the file's order nor the alphabet sorts them.
    for market, n_legs in (("attempts", 200), ("receptions", 1450), ("rushing yards", 4904)):
        for i, pillar in enumerate(_PILLARS):
            cells.append(
                _cell("NFL", pillar, "priced", "mean_error", 0.4 * i, market=market, n_legs=n_legs)
            )
    for league in ("all", "NFL"):
        for i, pillar in enumerate(_PILLARS):
            cells.append(_cell(league, pillar, "priced", "mean_error", -0.5 * i))
    for i, pillar in enumerate(["Books", "Model", "Fit"]):
        cells += [
            _cell("NBA", pillar, "priced", metric, 0.001 * i)
            for metric in ("brier", "log_loss", "bias", "mean_error")
        ]
    return pd.DataFrame(cells)


def _bins() -> pd.DataFrame:
    # The edges as pillar_scores cuts them: linspace leaves float noise on 0.6 and 0.7.
    edges = pillar_scores.CAL_BIN_EDGES
    rows = [
        {
            "league": league,
            "pillar": pillar,
            "bin_lo": edges[k],
            "bin_hi": edges[k + 1],
            "n_legs": 100 * (k + i),
            "said": edges[k] + 0.05,
            "hit": edges[k] + 0.04 + 0.01 * i,
        }
        for league in ("all", "NFL", "NBA")
        for i, pillar in enumerate(_PILLARS)
        for k in (5, 6)
    ]
    return pd.DataFrame(rows)


def _section(monkeypatch, tmp_path, scores, bins, *, sport: str = "All") -> AppTest:
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    io_module = importlib.import_module("sportstradamus.helpers.io")
    for name, frame in (("PILLAR_SCORES_PATH", scores), ("PILLAR_CALIBRATION_PATH", bins)):
        path = tmp_path / f"{name}.parquet"
        if frame is not None:
            frame.to_parquet(path)
        monkeypatch.setattr(data_module, name, path)
    # The simulation panel above the section would add tabs and charts of its own.
    monkeypatch.setattr(data_module, "SIM_HEALTH_PATH", tmp_path / "no_sim_health.parquet")
    missing = tmp_path / "no_history.parquet"
    monkeypatch.setattr(io_module, "HISTORY_PATH", missing)
    monkeypatch.setattr(data_module, "HISTORY_PATH", missing)
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/lab_diagnostics.py")
    at._page_hash = calc_hash("lab-diagnostics")
    at.run()
    if sport != "All":
        at.segmented_control(key="_sport_widget").set_value(sport).run()
    assert not at.exception
    return at


def _figures(block) -> list[dict]:
    return [json.loads(chart.proto.spec) for chart in block.get("plotly_chart")]


def _panel(figure: dict, axis: str) -> list[dict]:
    return [trace for trace in figure["data"] if trace.get("xaxis", "x") == axis]


def _market_titles(figure: dict) -> list[str]:
    """The left column's panel titles, top to bottom: one market each."""
    notes = [note for note in figure["layout"]["annotations"] if note["x"] < 0.5]
    return [note["text"] for note in sorted(notes, key=lambda note: -note["y"])]


def _rows(figure: dict) -> dict:
    """Each row's label, by its place on the shared y axis."""
    axis = figure["layout"]["yaxis"]
    return dict(zip(axis["tickvals"], axis["ticktext"], strict=True))


def test_each_pillar_wears_a_categorical_chart_colour_that_is_not_win_loss_or_gold():
    with _CONFIG.open("rb") as fh:
        palette = tomllib.load(fh)["theme"]["chartCategoricalColors"]
    colours = list(theme.PILLAR_COLORS.values())
    assert list(theme.PILLAR_COLORS) == _PILLARS
    assert set(colours) <= set(palette) - {theme.GREEN, theme.RED}
    assert len(set(colours)) == len(colours)
    assert theme.GOLD not in colours


def test_four_tabs_each_name_the_window_and_the_rows_they_read(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins())
    assert [tab.label for tab in at.tabs] == _TABS
    captions = [tab.caption[0].value for tab in at.tabs]
    assert all(_WINDOW in caption for caption in captions)
    assert "rows it priced" in captions[0]
    assert "rows it priced" in captions[1]
    assert "every pillar priced" in captions[2]
    assert "rows it priced" in captions[3]
    # The page's own data is missing; the section rendered above the page's stop.
    assert any("No prediction history" in warning.value for warning in at.warning)


def test_against_the_app_draws_each_pillars_gains_with_intervals_in_its_colour(
    monkeypatch, tmp_path
):
    at = _section(monkeypatch, tmp_path, _scores(), _bins())
    against = at.tabs[0]
    assert "right of zero beats the app" in against.caption[0].value
    (figure,) = _figures(against)
    scores = _scores()
    priced = scores[(scores["league"] == "all") & (scores["rows"] == "priced")]
    rows = _rows(figure)
    assert [rows[place].split("<br>")[0] for place in sorted(rows)] == _PILLARS
    assert rows[min(rows)] == "Books<br>1,200 legs · 40.0%"
    for axis, metric in (("x", "brier"), ("x2", "log_loss")):
        traces = _panel(figure, axis)
        assert sorted(trace["name"] for trace in traces) == sorted(_PILLARS)
        cells = priced[priced["metric"] == metric].set_index("pillar")
        for trace in traces:
            cell = cells.loc[trace["name"]]
            assert rows[trace["y"][0]].startswith(trace["name"])
            assert trace["marker"]["color"] == theme.PILLAR_COLORS[trace["name"]]
            assert trace["x"] == pytest.approx([cell["estimate"]])
            assert trace["error_x"]["array"] == pytest.approx([cell["hi"] - cell["estimate"]])
            assert trace["error_x"]["arrayminus"] == pytest.approx([cell["estimate"] - cell["lo"]])
    assert [shape["x0"] for shape in figure["layout"]["shapes"]] == [0, 0]


def test_a_league_the_simulation_does_not_price_shows_its_row_empty(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins(), sport="NBA")
    (figure,) = _figures(at.tabs[0])
    assert sorted(trace["name"] for trace in _panel(figure, "x")) == ["Books", "Fit", "Model"]
    assert "Simulation<br>no legs" in _rows(figure).values()


def test_calibration_draws_formatted_bins_beside_the_diagonal_and_each_bias(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins())
    reliability, bias = _figures(at.tabs[1])
    diagonal, *pillars = reliability["data"]
    assert (diagonal["x"], diagonal["y"]) == ([0, 1], [0, 1])
    assert sorted(trace["name"] for trace in pillars) == sorted(_PILLARS)
    for trace in pillars:
        assert trace["marker"]["color"] == theme.PILLAR_COLORS[trace["name"]]
        assert trace["text"] == ["0.5–0.6", "0.6–0.7"]
    assert "0.6000000000000001" not in json.dumps(reliability)
    scores = _scores()
    cells = scores[(scores["league"] == "all") & (scores["rows"] == "priced")]
    cells = cells[cells["metric"] == "bias"].set_index("pillar")["estimate"]
    assert {trace["name"]: trace["x"][0] for trace in bias["data"]} == pytest.approx(
        cells.to_dict()
    )


def test_head_to_head_reads_the_rows_every_pillar_priced(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins(), sport="NFL")
    head_to_head = at.tabs[2]
    assert "1,835 legs" in head_to_head.caption[0].value
    (figure,) = _figures(head_to_head)
    gains = {trace["name"]: trace["x"][0] for trace in _panel(figure, "x")}
    assert gains == pytest.approx(dict(zip(_PILLARS, [0.0, 0.0005, 0.001, 0.0015], strict=True)))


def test_head_to_head_without_common_rows_says_so_instead_of_drawing(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins(), sport="NBA")
    head_to_head = at.tabs[2]
    assert "priced by all four pillars" in head_to_head.caption[0].value
    assert not head_to_head.get("plotly_chart")


def test_mean_error_puts_every_market_first_then_the_most_legs(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins(), sport="NFL")
    (figure,) = _figures(at.tabs[3])
    # Titled as the Board names each market: NFL "attempts" are a passer's.
    titles = ["All markets", "Rushing Yards", "Receptions", "Pass Attempts"]
    assert _market_titles(figure) == titles
    dots = [trace for trace in _panel(figure, "x") if trace.get("error_x")]
    assert {trace["name"]: trace["marker"]["color"] for trace in dots} == theme.PILLAR_COLORS


def test_mean_error_keeps_the_slugs_of_markets_the_board_names_alike(monkeypatch, tmp_path):
    # The Board calls a goalie's and a skater's fantasy points both "Fantasy Points".
    markets = (
        ("shots", 1200),
        ("skater fantasy points underdog", 900),
        ("goalie fantasy points underdog", 300),
    )
    cells = [
        _cell("NHL", pillar, "priced", metric, 0.001)
        for pillar in _PILLARS
        for metric in ("brier", "log_loss", "bias")
    ] + [
        _cell("NHL", pillar, "priced", "mean_error", 0.2, market=market, n_legs=n_legs)
        for market, n_legs in markets
        for pillar in _PILLARS
    ]
    scores = pd.concat([_scores(), pd.DataFrame(cells)], ignore_index=True)
    at = _section(monkeypatch, tmp_path, scores, _bins(), sport="NHL")
    (figure,) = _figures(at.tabs[3])
    assert _market_titles(figure) == [
        "Shots on Goal",
        "skater fantasy points underdog",
        "goalie fantasy points underdog",
    ]


def test_mean_error_gives_rows_only_to_the_pillars_that_priced_a_mean(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins(), sport="NBA")
    (figure,) = _figures(at.tabs[3])
    rows = _rows(figure)
    assert [rows[place] for place in sorted(rows)] == ["Books", "Model", "Fit"]
    for trace in _panel(figure, "x"):
        assert rows[trace["y"][0]] == trace["name"]


def test_mean_error_over_every_league_shows_every_market_alone(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins())
    (figure,) = _figures(at.tabs[3])
    assert _market_titles(figure) == ["All markets"]


def test_no_pillar_mark_is_gold(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins(), sport="NFL")
    figures = [figure for tab in at.tabs for figure in _figures(tab)]
    assert len(figures) == 5
    assert theme.GOLD.lower() not in json.dumps(figures).lower()


@pytest.mark.parametrize(
    "scores",
    [None, pd.DataFrame(columns=pillar_scores.SCORE_COLS)],
    ids=["before the first night", "an empty file"],
)
def test_before_reflect_writes_the_scores_one_caption_says_so(monkeypatch, tmp_path, scores):
    at = _section(monkeypatch, tmp_path, scores, None)
    assert not at.tabs
    assert any("reflect has not written them" in c.value for c in at.caption)


def test_a_league_with_no_settled_offers_in_the_window_says_so(monkeypatch, tmp_path):
    at = _section(monkeypatch, tmp_path, _scores(), _bins(), sport="WNBA")
    assert not at.tabs
    (caption,) = (c.value for c in at.caption if "No pillar scores for WNBA" in c.value)
    assert _WINDOW in caption
