"""The Model Lab: its charts, its cell filters and the EV-fit panel.

The Correlations page's value-add scatter plots the copula-adjusted joint, its heat map masks
thin pairs and keeps markets that share a display name apart. Diagnostics' bias bar names its
buckets and its coverage bar groups every nominal level. Training's lifecycle funnel keeps its stage order. The filters
narrow cells across axes and keep a history row named by its platform under its model cell;
``load_stat_meta`` fills its sparse defaults. The EV-fit panel shows each weight beside its
standard error.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from sportstradamus.dashboard import theme
from sportstradamus.dashboard.components.lab_filters import apply_lab_filters
from sportstradamus.dashboard.data import load_stat_meta
from sportstradamus.dashboard.surfaces.lab_correlations_charts import (
    corr_heatmap,
)
from sportstradamus.dashboard.surfaces.lab_diagnostics_charts import (
    bias_bar,
    bss_bar,
    coverage_bar,
    reliability_diagram,
)
from sportstradamus.dashboard.surfaces.lab_training_charts import lifecycle_funnel
from sportstradamus.plays import PLAY_RECORD_COLS

_LAB_CORRELATIONS_SRC = Path(
    "src/sportstradamus/dashboard/surfaces/lab_correlations.py"
).read_text()


def test_value_add_scatter_plots_correlation_adjusted_prob_not_the_independence_prescreen():
    """The Correlation Value-Add scatter must plot the copula-adjusted joint probability
    (``EV / Boost``) against the independent one (``Fit Indep P / Boost``), both at the fitted
    chances. A payout-scaled independence price on both axes draws a perfect y=x line.
    """
    src = _LAB_CORRELATIONS_SRC
    assert "p_corr" in src and "p_indep" in src
    assert 'resolved["EV"] / resolved["Boost"]' in src
    assert 'y="p_corr"' in src, "value-add scatter no longer plots the correlation-adjusted prob"


_SUMMARY = pd.DataFrame(
    [
        {
            "market_a": "AST",
            "market_b": "AST",
            "rho_mean": 1.0,
            "n_teams": 30,
            "scope": "same_team",
        },
        {
            "market_a": "AST",
            "market_b": "PTS",
            "rho_mean": 0.42,
            "n_teams": 28,
            "scope": "same_team",
        },
        {
            "market_a": "PTS",
            "market_b": "AST",
            "rho_mean": 0.42,
            "n_teams": 28,
            "scope": "same_team",
        },
        {
            "market_a": "PTS",
            "market_b": "PTS",
            "rho_mean": 1.0,
            "n_teams": 30,
            "scope": "same_team",
        },
        {"market_a": "AST", "market_b": "TOV", "rho_mean": 0.9, "n_teams": 2, "scope": "same_team"},
        {"market_a": "TOV", "market_b": "AST", "rho_mean": 0.9, "n_teams": 2, "scope": "same_team"},
        {"market_a": "TOV", "market_b": "TOV", "rho_mean": 1.0, "n_teams": 2, "scope": "same_team"},
        {
            "market_a": "AST",
            "market_b": "PTS",
            "rho_mean": -0.1,
            "n_teams": 15,
            "scope": "opposing",
        },
        {
            "market_a": "PTS",
            "market_b": "AST",
            "rho_mean": -0.1,
            "n_teams": 15,
            "scope": "opposing",
        },
        {"market_a": "AST", "market_b": "AST", "rho_mean": 1.0, "n_teams": 30, "scope": "opposing"},
        {"market_a": "PTS", "market_b": "PTS", "rho_mean": 1.0, "n_teams": 30, "scope": "opposing"},
    ]
)


def test_corr_heatmap_masks_thin_pairs_below_n_teams_floor():
    """AST-TOV/TOV-AST have n_teams=2 (< 3) — must be masked (NaN), not plotted."""
    fig = corr_heatmap(_SUMMARY, "NBA", "same_team")
    heat = fig.data[0]
    z = pd.DataFrame(heat.z, index=list(heat.y), columns=list(heat.x))
    assert pd.isna(z.loc["AST", "TOV"])
    assert pd.isna(z.loc["TOV", "AST"])
    # TOV-TOV (self pair, n_teams=2) is also thin and must be masked too.
    assert pd.isna(z.loc["TOV", "TOV"])


def test_corr_heatmap_keeps_markets_of_one_name_apart():
    """Each app's fantasy points read "Fantasy Points". Plotly places a heatmap's cells by
    their labels, so two columns of one label shared a place and one hid the other: each market
    keeps its own row and column, and its axis and hover still print the Board's name."""
    slugs = ["PTS", "fantasy points prizepicks", "fantasy points underdog"]
    summary = pd.DataFrame(
        [
            {"market_a": a, "market_b": b, "rho_mean": 0.3, "n_teams": 30, "scope": "same_team"}
            for a in slugs
            for b in slugs
        ]
    )
    fig = corr_heatmap(summary, "NBA", "same_team")
    heat = fig.data[0]
    assert list(heat.x) == list(heat.y) == slugs
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        assert list(axis.tickvals) == slugs
        assert list(axis.ticktext) == ["Points", "Fantasy Points", "Fantasy Points"]
    assert heat.text[0][1] == "Fantasy Points vs Points"


_BIAS_DF = pd.DataFrame(
    {
        "League": ["NBA", "NBA", "NBA"],
        "Market": ["PTS", "AST", "REB"],
        "Label": ["NBA - PTS", "NBA - AST", "NBA - REB"],
        "Balance": [0.01, 0.05, 0.09],
        "Color": ["green", "orange", "red"],
    }
)


def test_bias_bar_shows_a_legend_naming_the_three_buckets():
    """Bars are colored by calibration bucket; a legend is the only way to read that."""
    fig = bias_bar(_BIAS_DF)
    assert fig.layout.showlegend is not False
    trace_names = {t.name for t in fig.data}
    assert len(trace_names) == 3
    # Raw hex-name strings ("green"/"orange"/"red") are not a legend a reader can use —
    # the fix maps them to descriptive category labels.
    assert trace_names.isdisjoint({"green", "orange", "red"})


_COV_DF = pd.DataFrame(
    {
        "League": ["NBA", "NBA", "WNBA", "WNBA"],
        "Nominal": [0.8, 0.9, 0.8, 0.9],
        "Actual": [0.78, 0.87, 0.82, 0.91],
    }
)


def test_coverage_bar_groups_every_nominal_level_per_league():
    """``color="Nominal"`` on a raw float column makes ``px.bar`` treat it as continuous
    -> a single trace, one bar per League, and the ``barmode="group"`` has nothing to
    group (the second nominal level per league silently overplots the first). Casting
    to a discrete label fixes both the grouping and gives the legend real names.
    """
    fig = coverage_bar(_COV_DF)
    total_bars = sum(len(trace.x) for trace in fig.data)
    assert total_bars == len(_COV_DF)


def test_reference_lines_wear_the_gray_token(subtests):
    """Plotly reads the word "gray" as #808080, a shade off the token every other mark uses."""
    bins = pd.DataFrame({"Predicted": [0.55, 0.65], "Actual": [0.5, 0.7], "Count": [40, 60]})
    figures = {"bias": bias_bar(_BIAS_DF), "coverage": coverage_bar(_COV_DF)}
    for name, fig in figures.items():
        with subtests.test(name):
            assert {shape.line.color for shape in fig.layout.shapes} == {theme.GRAY}
    assert reliability_diagram(bins).data[0].line.color == theme.GRAY


def test_a_skill_bar_at_zero_keeps_a_colour_of_its_side():
    """The diverging ramp's middle is cream, so a market with no skill either way drew a pale
    bar that read as a value gone missing."""
    skill = pd.DataFrame({"Label": ["NBA - PTS", "NBA - AST", "NBA - REB"], "BSS": [-0.2, 0, 0.1]})
    axis = bss_bar(skill).layout.coloraxis
    assert axis.cmid == 0
    pale = set(theme.DIVERGING_COLORS[3:7])
    assert not pale & {colour for _, colour in axis.colorscale}
    # Either side of zero starts on its own first step: no blend through the middle.
    middle = [colour for place, colour in axis.colorscale if place == 0.5]
    assert middle == [theme.DIVERGING_COLORS[2], theme.DIVERGING_COLORS[7]]


def test_lifecycle_funnel_stage_values_in_order_monotonic_case():
    # The realistic/intended case: strictly decreasing counts.
    fig = lifecycle_funnel(trained=40, g1_pass=30, all_gates=10, graduated=5)
    funnel_trace = next(t for t in fig.data if isinstance(t, go.Funnel))
    assert list(funnel_trace.x) == [40, 30, 10, 5]
    assert list(funnel_trace.y) == [
        "Trained",
        "G1 pass",
        "All gates (ship)",
        "Graduated live",
    ]


def test_the_funnel_and_the_pair_matrix_keep_no_title_band(subtests):
    """Neither chart has a title, and each kept plotly's room for one above it and under it.
    Above, what stays is the height of plotly's hover toolbar, which otherwise sits on the
    first bar and the matrix's top corner."""
    figures = {
        "funnel": lifecycle_funnel(trained=40, g1_pass=30, all_gates=10, graduated=5),
        "pair matrix": corr_heatmap(_SUMMARY, "NBA", "same_team"),
    }
    for name, fig in figures.items():
        with subtests.test(name):
            assert (fig.layout.margin.t, fig.layout.margin.b) == (32, 16)
    # The funnel's stages keep their height: the figure lost the bands alone.
    assert figures["funnel"].layout.height == 4 * 36 + 32 + 16


_META = pd.DataFrame(
    [
        {
            "league": "NBA",
            "market": "AST",
            "dist": "SkewNormal",
            "target_normalization": "centered_additive_mean10",
            "posthoc": "none",
            "blending": "crps",
            "hpo_selection": "none",
            "count_dispersion_objective": "none",
            "zinb_mode": "none",
            "shipped": "devel",
        },
        {
            "league": "NBA",
            "market": "PTS",
            "dist": "SkewNormal",
            "target_normalization": "none",
            "posthoc": "roe_mean",
            "blending": "none",
            "hpo_selection": "calibrated",
            "count_dispersion_objective": "none",
            "zinb_mode": "none",
            "shipped": "withheld",
        },
        {
            "league": "WNBA",
            "market": "FTM",
            "dist": "ZINB",
            "target_normalization": "none",
            "posthoc": "none",
            "blending": "none",
            "hpo_selection": "none",
            "count_dispersion_objective": "pit_ks",
            "zinb_mode": "hurdle",
            "shipped": "devel",
        },
        {
            "league": "MLB",
            "market": "H",
            "dist": "ZINB",
            "target_normalization": "ratio_meanyr",
            "posthoc": "cdf_recal_isotonic",
            "blending": "none",
            "hpo_selection": "none",
            "count_dispersion_objective": "none",
            "zinb_mode": "none",
            "shipped": "withheld",
        },
    ]
)


def _offers_lower() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"league": "NBA", "market": "AST", "row": 1},
            {"league": "NBA", "market": "PTS", "row": 2},
            {"league": "WNBA", "market": "FTM", "row": 3},
            {"league": "MLB", "market": "H", "row": 4},
        ]
    )


def test_multiple_axes_and_the_constraints():
    sel = {"dist": ["ZINB"], "zinb_mode": ["hurdle"]}
    df = apply_lab_filters(_offers_lower(), _META, sel)
    assert sorted(zip(df["league"], df["market"], strict=True)) == [("WNBA", "FTM")]


def test_history_row_named_by_its_platform_stays_under_its_model_cell():
    # History keeps Underdog's name for NBA and WNBA fantasy points; stat_meta names the
    # cell by the league's own key.
    meta = pd.concat(
        [_META, _META.iloc[[1]].assign(market="fantasy points prizepicks", dist="Gamma")],
        ignore_index=True,
    )
    history = pd.DataFrame(
        [
            {"League": "NBA", "Market": "fantasy points underdog", "row": 1},
            {"League": "NBA", "Market": "PTS", "row": 2},
        ]
    )
    assert apply_lab_filters(history, meta, {})["row"].tolist() == [1, 2]
    assert apply_lab_filters(history, meta, {"dist": ["Gamma"]}).to_dict("records") == [
        {"League": "NBA", "Market": "fantasy points underdog", "row": 1}
    ]


def test_load_stat_meta_shape_and_no_nulls():
    meta = load_stat_meta()
    assert len(meta) == 93
    assert list(meta.columns) == [
        "league",
        "market",
        "dist",
        "target_normalization",
        "posthoc",
        "blending",
        "hpo_selection",
        "count_dispersion_objective",
        "zinb_mode",
        "shipped",
    ]
    assert not meta.isna().any().any()


_APP = Path("src/sportstradamus/dashboard/app.py").resolve()


def _open(at: AppTest, page: str) -> None:
    at.switch_page(f"surfaces/{page}.py")
    at._page_hash = calc_hash(page.replace("_", "-"))
    at.run()
    assert not at.exception


# A table as the nightly job wrote it before market levels and the simulation's weight.
_FIT = [
    {
        "league": "NHL",
        "kind": "underdog_even",
        "book_class": "A",
        "n_legs": 802,
        "n_dates": 40,
        "first_date": "2026-09-01",
        "last_date": "2026-11-25",
        "prior_legs": 4000,
        "a1": np.nan,
        "w_book": 0.31,
        "w_model": 0.08,
        "w_fb": np.nan,
        "se_a1": np.nan,
        "se_w_book": 0.05,
        "se_w_model": 0.03,
        "se_w_fb": np.nan,
        "cov": "[]",
    }
]


_RECORD = [
    dict.fromkeys(PLAY_RECORD_COLS, np.nan) | row
    for row in (
        {"play": "model_edge", "league": "NHL", "kind": "underdog_even", "n": 900, "roi": -0.081},
        {"play": "ev_pick", "league": "NHL", "kind": "underdog_even", "n": 269, "roi": 0.027},
    )
]


def _lab(monkeypatch, tmp_path, *, fit: list[dict], record: list[dict]) -> AppTest:
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    for name, rows in (("LIVE_FIT_PATH", fit), ("PLAY_RECORD_PATH", record)):
        path = tmp_path / f"{name}.parquet"
        if rows:
            pd.DataFrame(rows).to_parquet(path)
        monkeypatch.setattr(data_module, name, path)
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/lab_ev_fit.py")
    at._page_hash = calc_hash("lab-ev-fit")
    at.run()
    assert not at.exception
    return at


def test_lab_shows_each_weight_its_standard_error_a_fold_below_and_the_whole_record(
    monkeypatch, tmp_path
):
    """Beside one another the weights and their standard errors, and the record and its bounds,
    ran each table off its right edge with no sign that it scrolled; so did the record's dates
    and all ten bounds in one expander."""
    fit = [_FIT[0] | {"level": "game", "w_sim": 0.12, "se_w_sim": 0.04}]
    at = _lab(monkeypatch, tmp_path, fit=fit, record=_RECORD)
    weights, errors, record, bounds, entry_bounds = (frame.value for frame in at.dataframe)
    cell = ["League", "Pick kind", "Class", "Level"]
    terms = ["App price", "Books", "Model", "Book stand-in", "Simulation"]
    assert weights.columns.tolist() == [*cell, "Legs", *terms]
    assert errors.columns.tolist() == [*cell, *(f"{term} SE" for term in terms)]
    assert [fold.label for fold in at.expander] == [
        "Standard errors",
        "Dates and bounds",
        "Power entry bounds",
    ]
    assert weights.loc[0, ["Level", "Books", "Simulation"]].tolist() == ["game", 0.31, 0.12]
    assert errors.loc[0, ["Level", "Books SE", "Simulation SE"]].tolist() == ["game", 0.05, 0.04]
    assert record[["Play", "Legs"]].values.tolist() == [["model_edge", 900], ["ev_pick", 269]]
    assert record.columns.tolist() == [
        "Play",
        "League",
        "Pick kind",
        "Legs",
        "Dates",
        "Claim",
        "Hit",
        "Break-even",
        "Excess",
        "ROI",
        "Power 2 ROI",
        "Power 3 ROI",
        "Power 4 ROI",
    ]
    assert bounds.columns.tolist() == [
        "Play",
        "League",
        "Pick kind",
        "From",
        "To",
        "Excess lo",
        "Excess hi",
        "ROI lo",
        "ROI hi",
    ]
    assert entry_bounds.columns.tolist() == [
        "Play",
        "League",
        "Pick kind",
        "Power 2 lo",
        "Power 2 hi",
        "Power 3 lo",
        "Power 3 hi",
        "Power 4 lo",
        "Power 4 hi",
    ]


def test_lab_prints_a_blank_weight_or_rate_as_a_dash(monkeypatch, tmp_path, printed_cells):
    """A weight a fit has no term for, and a rate no leg settled, printed "None"."""
    at = _lab(monkeypatch, tmp_path, fit=_FIT, record=_RECORD)
    weights, errors, record, *_ = map(printed_cells, at.dataframe)
    assert weights.loc[0, ["App price", "Books", "Simulation"]].tolist() == ["—", "0.310", "—"]
    assert errors.loc[0, ["App price SE", "Books SE"]].tolist() == ["—", "0.050"]
    assert record.loc[0, ["Legs", "Claim", "ROI"]].tolist() == ["900", "—", "-0.081"]
