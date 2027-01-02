"""The pillars' evidence: the nightly scorecard, its Lab page, and training's blend floor.

``blend.pillar_scores`` reads each pillar against what happened and against the app's
price. Lab Diagnostics' Pillars section draws those scores from parquet in AppTest; history
points at a missing file so the page stops below the section, and Lab pages need
``AppTest._page_hash`` set after ``switch_page`` (see ``test_dashboard_render_smoke.py``).
Last, the evidence floor on training's model/book blend-weight fit.
"""

from __future__ import annotations

import html
import importlib
import logging
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from sportstradamus.blend import pillar_scores
from sportstradamus.blend.live_fit import FIT_WINDOW_DAYS
from sportstradamus.dashboard import theme
from sportstradamus.training import book_evidence, fusion

_DEFAULTS = {
    "League": "NBA",
    "Market": "PTS",
    "Date": "2026-11-01",
    "Platform": "Underdog",
    "Market Level": "player",
    "Book Class": "A",
    # An even pick: the app's fair price of either side is one half.
    "Payout Over": 1.83,
    "Payout Under": 1.83,
    "Bet": "Over",
    "Result": "Over",
    "Line": 20.5,
    "Actual": 25.0,
    "Model Version": "v1",
    **dict.fromkeys([column for pair in pillar_scores.PILLARS.values() for column in pair], np.nan),
}


def _settled(**columns) -> pd.DataFrame:
    """Settled posted sides: ``columns`` as lists, every other column at its default."""
    frame = pd.DataFrame(_DEFAULTS | columns)
    return frame.assign(Hit=frame["Bet"].eq(frame["Result"]))


def _board() -> pd.DataFrame:
    """Five sides over two leagues and two game dates, the app's price one half on each.

    NBA's fantasy points are one archive market under Underdog's label and Sleeper's. The
    third side is a withheld cell's, its model number the books'; the simulation did not
    price the fourth.
    """
    return _settled(
        League=["NBA", "NBA", "NBA", "NHL", "NHL"],
        Date=["2026-11-01", "2026-11-02", "2026-11-02", "2026-11-01", "2026-11-02"],
        Platform=["Underdog", "Sleeper", "Underdog", "Underdog", "Underdog"],
        Market=["fantasy points underdog", "fantasy points prizepicks", "PTS", "shots", "shots"],
        Bet=["Over", "Under", "Over", "Under", "Over"],
        Result=["Over", "Over", "Under", "Under", "Over"],
        Line=[30.5, 40.5, 20.5, 2.5, 3.5],
        Actual=[36.0, 44.0, 18.0, 1.0, 5.0],
        **{
            "Model Version": ["v1", "v1", "book_fallback", "v1", "v1"],
            "Book Prob": [0.8, 0.4, 0.65, 0.55, 0.5],
            "Win Prob": [0.9, 0.55, 0.65, 0.65, 0.8],
            "Sim Prob": [0.75, 0.25, 0.35, np.nan, 0.9],
            "Fit Prob": [0.85, 0.45, 0.55, 0.62, 0.75],
            "Market Projection": [33.0, 42.0, 21.0, 2.4, 3.6],
            "Projection": [34.0, 39.0, 21.0, 2.2, 3.8],
            "Sim Mean": [35.0, 43.0, 19.0, np.nan, 4.0],
            "Fit Mean": [34.5, 41.0, 20.0, 2.3, 3.9],
        },
    )


def _cell(table, pillar, metric, *, league="all", market="all", rows="priced") -> pd.Series:
    cell = table[
        (table["league"] == league)
        & (table["market"] == market)
        & (table["pillar"] == pillar)
        & (table["rows"] == rows)
        & (table["metric"] == metric)
    ]
    assert len(cell) == 1
    return cell.iloc[0]


def test_a_pillar_right_where_the_app_is_wrong_beats_it_on_brier_and_log_loss():
    # The app prices the Over at .4 (2.4 against 1.6) and the Over hits: the books lean to it
    # on both sides' rows, the model away from it.
    settled = _settled(
        Bet=["Over", "Under"],
        **{
            "Payout Over": 2.4,
            "Payout Under": 1.6,
            "Book Prob": [0.7, 0.3],
            "Win Prob": [0.2, 0.8],
        },
    )

    table = pillar_scores.scores(settled, np.random.default_rng(0))

    assert table.columns.tolist() == pillar_scores.SCORE_COLS
    books = _cell(table, "Books", "brier")
    assert (books["score"], books["app_score"]) == pytest.approx((0.09, 0.36))
    assert books["estimate"] == pytest.approx(0.27)
    assert _cell(table, "Books", "log_loss")["estimate"] == pytest.approx(np.log(0.7 / 0.4))
    assert _cell(table, "Model", "brier")["estimate"] == pytest.approx(0.36 - 0.64)
    assert _cell(table, "Model", "log_loss")["estimate"] == pytest.approx(-np.log(2))


@pytest.mark.slow
def test_each_pillar_is_read_on_the_rows_it_priced():
    table = pillar_scores.scores(_board(), np.random.default_rng(0))

    brier = table[(table["metric"] == "brier") & (table["rows"] == "priced")]
    by_pillar = brier.set_index(["league", "pillar"])
    # The model's number on the withheld cell's side is the books', so the model is read on
    # served sides alone; the simulation did not price NHL's Under.
    assert by_pillar["n_legs"].to_dict() == {
        ("NBA", "Books"): 3,
        ("NBA", "Model"): 2,
        ("NBA", "Simulation"): 3,
        ("NBA", "Fit"): 3,
        ("NHL", "Books"): 2,
        ("NHL", "Model"): 2,
        ("NHL", "Simulation"): 1,
        ("NHL", "Fit"): 2,
        ("all", "Books"): 5,
        ("all", "Model"): 4,
        ("all", "Simulation"): 4,
        ("all", "Fit"): 5,
    }
    assert by_pillar.at[("NBA", "Model"), "coverage"] == pytest.approx(2 / 3)
    assert by_pillar.at[("NHL", "Simulation"), "coverage"] == pytest.approx(0.5)
    assert by_pillar.at[("all", "Model"), "coverage"] == pytest.approx(0.8)
    assert by_pillar.at[("all", "Model"), "n_dates"] == 2
    assert by_pillar.at[("NHL", "Simulation"), "n_dates"] == 1
    assert set(brier["market"]) == {"all"}


@pytest.mark.slow
def test_bounds_resample_whole_game_dates():
    table = pillar_scores.scores(_board(), np.random.default_rng(0))

    books = _cell(table, "Books", "brier", league="NBA")
    # Each side's app Brier less the books': .21 on the first date, .09 and -.1725 on the
    # second. Drawn whole, two dates give three means: .21, .0425 and -.04125.
    assert books["estimate"] == pytest.approx(0.0425)
    assert (books["lo"], books["hi"]) == pytest.approx((-0.04125, 0.21))


def test_a_sure_price_that_missed_costs_a_bounded_log_loss():
    # The simulation called the Under certain; the Over hit.
    settled = _settled(Bet=["Under"], **{"Sim Prob": 1.0})

    table = pillar_scores.scores(settled, np.random.default_rng(0))

    assert _cell(table, "Simulation", "log_loss")["score"] == pytest.approx(np.log(1000))


def test_calibration_bins_each_pillars_priced_rows():
    board = _board()
    board.loc[4, "Sim Prob"] = 1.0

    table = pillar_scores.calibration(board)

    assert table.columns.tolist() == pillar_scores.CALIBRATION_COLS
    books = table[(table["league"] == "all") & (table["pillar"] == "Books")]
    # Chances .8, .4, .65, .55 and .5; the sides they named hit, missed, missed, hit, hit.
    assert books["bin_lo"].tolist() == pytest.approx([0.4, 0.5, 0.6, 0.8])
    assert books["bin_hi"].tolist() == pytest.approx([0.5, 0.6, 0.7, 0.9])
    assert books["n_legs"].tolist() == [1, 2, 1, 1]
    assert books["said"].tolist() == pytest.approx([0.4, 0.525, 0.65, 0.8])
    assert books["hit"].tolist() == pytest.approx([0.0, 1.0, 0.0, 1.0])
    model = table[(table["league"] == "all") & (table["pillar"] == "Model")]
    # The withheld side's .65 that missed is the books' number, not the model's.
    sixties = model[np.isclose(model["bin_lo"], 0.6)]
    assert (sixties["n_legs"].tolist(), sixties["hit"].tolist()) == ([1], [1.0])
    top = table[(table["league"] == "all") & (table["pillar"] == "Simulation")].iloc[-1]
    assert (top["bin_lo"], top["bin_hi"], top["said"]) == pytest.approx((0.9, 1.0, 1.0))
    nhl = table[(table["league"] == "NHL") & (table["pillar"] == "Books")]
    assert (nhl["n_legs"].tolist(), nhl["said"].tolist()) == ([2], [pytest.approx(0.525)])


def test_empty_input_comes_back_empty_with_the_columns():
    empty = _board().iloc[:0]

    table = pillar_scores.scores(empty, np.random.default_rng(0))
    bins = pillar_scores.calibration(empty)

    assert table.empty
    assert table.columns.tolist() == pillar_scores.SCORE_COLS
    assert bins.empty
    assert bins.columns.tolist() == pillar_scores.CALIBRATION_COLS


_APP = Path("src/sportstradamus/dashboard/app.py").resolve()


_CONFIG = Path(".streamlit/config.toml").resolve()


_PILLARS = list(pillar_scores.PILLARS)


_TABS = ["Against the app", "Calibration", "Head-to-head", "Mean error"]


_WINDOW = f"last {FIT_WINDOW_DAYS} days of settled posted offers"


def _score_row(league, pillar, rows, metric, estimate, *, market="all", n_legs=1200) -> dict:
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
                _score_row(league, pillar, "priced", "brier", 0.001 * (i - 1)),
                _score_row(league, pillar, "priced", "log_loss", 0.002 * (i - 1)),
                _score_row(league, pillar, "priced", "bias", -0.01 * i),
                _score_row(league, pillar, "common", "brier", 0.0005 * i, n_legs=1835),
                _score_row(league, pillar, "common", "log_loss", 0.0007 * i, n_legs=1835),
                _score_row(league, pillar, "common", "bias", 0.003 * i, n_legs=1835),
            ]
    # Written out of order, so neither the file's order nor the alphabet sorts them.
    for market, n_legs in (("attempts", 200), ("receptions", 1450), ("rushing yards", 4904)):
        for i, pillar in enumerate(_PILLARS):
            cells.append(
                _score_row(
                    "NFL", pillar, "priced", "mean_error", 0.4 * i, market=market, n_legs=n_legs
                )
            )
    for league in ("all", "NFL"):
        for i, pillar in enumerate(_PILLARS):
            cells.append(_score_row(league, pillar, "priced", "mean_error", -0.5 * i))
    for i, pillar in enumerate(["Books", "Model", "Fit"]):
        cells += [
            _score_row("NBA", pillar, "priced", metric, 0.001 * i)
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


def _section(monkeypatch, tmp_path, scores, bins, *, sport: str = "All", replay=None) -> AppTest:
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    io_module = importlib.import_module("sportstradamus.helpers.io")
    for name, frame in (
        ("PILLAR_SCORES_PATH", scores),
        ("PILLAR_CALIBRATION_PATH", bins),
        ("GAME_APP_REPLAY_SCORECARD_PATH", replay),
    ):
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
    # Each tab's reading rides the hover title of its seal.
    captions = [
        html.unescape(re.search(r'title="([^"]*)"', tab.markdown[0].value).group(1))
        for tab in at.tabs
    ]
    assert all(_WINDOW in caption for caption in captions)
    assert "rows it priced" in captions[0]
    assert "rows it priced" in captions[1]
    assert "every pillar priced" in captions[2]
    assert "rows it priced" in captions[3]
    # The page's own data is missing; the section rendered above the page's stop.
    assert any("No prediction history" in warning.value for warning in at.warning)


@pytest.mark.slow
def test_game_replay_pairs_shared_scores_with_pooled_prices_before_history_loads(
    monkeypatch, tmp_path, printed_cells
):
    row = {
        "League": "NFL",
        "Game Window": "full",
        "Game Market": "spread",
        "Pillar": "Model",
        "Horizon": "14d",
        "Price Source": "Published forecast",
        "Brier": 0.18,
        "Lines": 58,
    }
    prices = row | {
        "Price Source": "Pooled prices",
        "Brier": None,
        "Lines": None,
        "ROI": -0.15,
        "Wagers": 4,
        "Pending": 1,
    }
    replay = pd.DataFrame(
        [
            row,
            prices,
            row | {"Pillar": "Fit"},
            row | {"League": "NBA"},
            row | {"Pillar": "Simulation", "Game Window": "1h", "Horizon": "3mo"},
        ]
    )
    at = _section(monkeypatch, tmp_path, None, None, sport="NFL", replay=replay)
    recent = at.dataframe[0].value
    assert recent["Pillar"].tolist() == ["Model"]
    assert recent.loc[0, ["Brier", "ROI", "Wagers", "Pending"]].tolist() == [0.18, -0.15, 4, 1]
    period = at.segmented_control(key="game_replay_horizon")
    assert period.proto.required
    period.set_value("3mo").run()
    assert not at.exception
    long = at.dataframe[0].value
    assert long.loc[0, ["Game Window", "Pillar", "Brier"]].tolist() == [
        "First half",
        "Simulation",
        0.18,
    ]
    assert pd.isna(long.loc[0, "ROI"]) and long.loc[0, "Wagers"] == 0
    # No week of the long window has settled: its return prints a dash, where it read "None".
    assert printed_cells(at.dataframe[0]).loc[0, ["Brier", "ROI"]].tolist() == ["0.1800", "—"]


CV = 0.35


TEST_INDEX = pd.Index([100, 101, 102])


TEST_AUTHENTICITY = ["authentic", "synthetic", "authentic"]


MODEL_EV = np.array([4.0, 4.0, 4.0])


BOOK_EV = np.array([6.0, 6.0, 6.0])


SN_SIGMA = np.array([2.0, 2.0, 2.0])


SN_ALPHA = np.array([0.5, 0.5, 0.5])


FLOOR_WARNING = "blend weight not fit: 2 authentic validation rows over 2 clusters (floor 10)"


def _splits(n_validation: int, *, players=None, dates=None, authenticity=None) -> dict:
    index = pd.RangeIndex(n_validation)
    return {
        "B_test": pd.DataFrame(
            {"Line": [5.0, 6.0, 7.0], "Odds": [0.5, 0.5, 0.5], "EV": BOOK_EV},
            index=TEST_INDEX,
        ),
        "B_validation": pd.DataFrame(
            {
                "Line": np.full(n_validation, 5.0),
                "Odds": np.full(n_validation, 0.5),
                "EV": np.full(n_validation, 6.0),
            },
            index=index,
        ),
        "y_validation": pd.DataFrame({"Result": np.linspace(1.0, 9.0, n_validation)}, index=index),
        "quote_authenticity_test": pd.Series(TEST_AUTHENTICITY, index=TEST_INDEX),
        "quote_authenticity_validation": pd.Series(
            authenticity or ["authentic"] * n_validation, index=index
        ),
        "players_validation": None if players is None else pd.Series(players, index=index),
        "dates_validation": None if dates is None else pd.Series(dates, index=index),
    }


def _fuse_skewnormal(splits: dict) -> dict:
    n = len(splits["B_validation"])
    decoded = {
        "ev": MODEL_EV,
        "ev_validation": np.full(n, 4.0),
        "sn_sigma_test": SN_SIGMA,
        "sn_sigma_val": np.full(n, 2.0),
        "sn_alpha_test": SN_ALPHA,
        "sn_alpha_val": np.full(n, 0.5),
        "gate_test": None,
        "gate_validation": None,
    }
    return fusion.step_fuse_predictions(decoded, splits, "SkewNormal", CV, 0.0, "crps_1se")


def _fuse_dpo(splits: dict) -> dict:
    n = len(splits["B_validation"])
    decoded = {
        "ev": MODEL_EV,
        "ev_validation": np.full(n, 4.0),
        "phi": np.ones(3),
        "phi_validation": np.ones(n),
    }
    return fusion.step_fuse_predictions(decoded, splits, "DPO", CV, 0.0, "crps")


def _fuse_zinb(splits: dict, hist_gate: float) -> dict:
    n = len(splits["B_validation"])
    decoded = {
        "ev": MODEL_EV,
        "ev_validation": np.full(n, 4.0),
        "alpha_validation": None,
        "r": np.full(3, 5.0),
        "r_validation": np.full(n, 5.0),
        "gate_test": np.full(3, 0.4),
        "gate_validation": np.full(n, 0.4),
    }
    return fusion.step_fuse_predictions(decoded, splits, "ZINB", CV, hist_gate, "nll")


def test_zero_inflated_weight_is_fitted_on_the_gate_it_is_applied_with():
    """A cell that never saw a zero still blends its model's gate, so its weight's fit must too."""
    splits = _splits(40, players=[f"player-{i}" for i in range(40)])

    never_zero, barely_zero = _fuse_zinb(splits, 0.0), _fuse_zinb(splits, 1e-9)

    assert never_zero["model_weight"] == pytest.approx(barely_zero["model_weight"], abs=1e-4)
    np.testing.assert_allclose(
        never_zero["gate_blend_test"], barely_zero["gate_blend_test"], atol=1e-4
    )


@pytest.mark.parametrize(
    ("fuse", "fitter"),
    [(_fuse_skewnormal, "fit_blend_weight"), (_fuse_dpo, "fit_dpo_weight")],
    ids=["skewnormal", "dpo"],
)
def test_two_authentic_clusters_serve_model_only(monkeypatch, caplog, fuse, fitter):
    """The DPO branch bypasses ``fit_blend_weight``, so the floor lives in the pipeline and every
    fuse branch inherits it."""
    monkeypatch.setattr(
        fusion.calibration,
        fitter,
        lambda *args, **kwargs: pytest.fail("blend weight fit on two clusters"),
    )

    with caplog.at_level(logging.WARNING, logger=book_evidence.logger.name):
        fused = fuse(_splits(2, players=["ana", "bo"]))

    assert fused["model_weight"] == 1.0
    np.testing.assert_allclose(fused["weighted_mean"], MODEL_EV)
    assert FLOOR_WARNING in caplog.text


def test_clusters_align_by_label_when_metadata_order_differs(monkeypatch):
    """``players_validation`` keeps the Date-sorted split order while ``B_validation`` (and the
    authenticity mask built over its index) were index-sorted in ``step_predict_splits``. A
    positional pick would credit the ten synthetic rows' distinct players to the authentic rows."""
    monkeypatch.setattr(
        fusion.calibration,
        "fit_blend_weight",
        lambda *args, **kwargs: pytest.fail("blend weight fit on two clusters"),
    )
    splits = _splits(20, authenticity=["authentic"] * 10 + ["synthetic"] * 10)
    players = ["ana", "bo"] * 5 + [f"player-{i}" for i in range(10)]
    splits["players_validation"] = pd.Series(players, index=pd.RangeIndex(20))[::-1]
    mask = book_evidence.split_quote_authenticity_mask(splits, "validation")

    assert book_evidence.blend_fit_cluster_count(splits, mask) == 2
    assert _fuse_skewnormal(splits)["model_weight"] == 1.0


def test_pickem_validation_rows_are_not_blend_evidence():
    """A pick'em-only line is real but priced at the platform's even payout, so the mask
    accepts the label and keeps the row out of the blend fit."""
    splits = _splits(3, authenticity=["authentic", "pickem", "authentic"])

    mask = book_evidence.split_quote_authenticity_mask(splits, "validation")

    assert mask.tolist() == [True, False, True]
