"""Per-cell training diagnostics from the latest `meditate` run.

Renders the wide one-row-per-`(league, market)` schema written by
``training.report.report()`` with the lifecycle state and the selected-tail
read joined in at read time via ``training.graduation.lifecycle_table()``
(the tail columns are monitors, never a gate). Tabs split the slate
by metric family; each column carries a one-line help string indicating
whether higher or lower is better (or that the field is informational).
"""

import datetime as dt

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.components.gate_matrix import gate_matrix_frame, render_gate_matrix
from sportstradamus.dashboard.components.hero import (
    Stat,
    desk_only_notice,
    empty_mark,
    page_hero,
    reading,
    section,
    stat_strip,
)
from sportstradamus.dashboard.components.lab_filters import apply_lab_filters, render_lab_filters
from sportstradamus.dashboard.data import (
    format_ts,
    load_model_stats,
    load_stat_meta,
    sport_filtered,
)
from sportstradamus.dashboard.surfaces.lab_training_charts import lifecycle_funnel
from sportstradamus.helpers.io import LIVE_METRICS_PATH, MODEL_STATS_PATH
from sportstradamus.training.gate_thresholds import (
    GATE1_NONINF_MARGIN,
    GATE2_STAR_Z_MAX,
    GATE5_ECE_MAX,
    GATE6_MARGIN,
)
from sportstradamus.training.graduation import lifecycle_table

# Single source of truth for the per-column direction help strings rendered
# through Streamlit's ``column_config``. Columns absent from this map don't
# get an annotation.
HIGHER = "↑ higher is better"
LOWER = "↓ lower is better"
INFO = "informational"
DIRECTIONS: dict[str, str] = {
    # Scoring rules
    "brier_book": LOWER,
    "brier_model": LOWER,
    "brier_skill_score": HIGHER,
    "log_loss_book": LOWER,
    "log_loss_model": LOWER,
    "nll": LOWER,
    "ece_equal_mass": LOWER,
    "ece_debiased": LOWER,
    # Discrimination
    "roc_auc": HIGHER,
    "accuracy": HIGHER,
    "precision_over": HIGHER,
    "precision_under": HIGHER,
    "prediction_std": INFO,
    # Rates
    "predicted_over_rate": INFO,
    "empirical_over_rate": INFO,
    "frac_ev_gt_line": INFO,
    "over_pct_ev_gt": HIGHER,
    "over_pct_ev_lt": LOWER,
    # EV & lines
    "model_ev": INFO,
    "mean_line": INFO,
    "result_mean": INFO,
    "mean_ev_diff": HIGHER,
    "median_ev_diff": HIGHER,
    # Kelly & blending
    "kelly_shrinkage": HIGHER,
    "model_weight": INFO,
    # Dispersion
    "model_shape": INFO,
    "empirical_shape": INFO,
    "shape_ratio": INFO,
    "marginal_shape": INFO,
    "dispersion_cal": INFO,
    "skew_cal": INFO,
    # Ship gates
    "g1_brier_diff_mean": LOWER,
    "g1_brier_diff_ci_lo": LOWER,
    "g1_brier_diff_ci_hi": LOWER,
    "g2_star_z": LOWER,
    "g3_bench_z": LOWER,
    "g4_iqr_ratio": INFO,
    "g5_ece_debiased": LOWER,
    "g6_star_ci_hi": HIGHER,
    "g6_star_ref": INFO,
    "g6_recent_corr": INFO,
    "g1_pass": INFO,
    "g2_pass": INFO,
    "g3_pass": INFO,
    "g4_pass": INFO,
    "g5_pass": INFO,
    "g6_pass": INFO,
    "ship": INFO,
    # Hyperparameters
    "hp_rounds": INFO,
    "hp_leaves": INFO,
    "hp_lr": INFO,
    "hp_min_child": INFO,
    "hp_l1": INFO,
    "hp_l2": INFO,
    "cv": INFO,
    "std": INFO,
    "historical_zero_rate": INFO,
    # Lifecycle / identity
    "lifecycle_state": INFO,
    "n_validation": INFO,
    # Selected-tail read (read - hit on the recommended legs; decision D2 bar)
    "tail_state": INFO,
    "tail_gap": LOWER,
    "live_gap": LOWER,
}

# Name pieces a column label spells in capitals once its underscores become spaces.
_ACRONYMS = {"auc", "ci", "cv", "ece", "ev", "hp", "iqr", "l1", "l2", "lr", "nll", "roc"}

ID_COLS = ["league", "market", "distribution", "shipped", "lifecycle_state", "tail_state"]
# What lifecycle_table() contributes beside the model_stats columns.
LIFECYCLE_COLS = ["lifecycle_state", "tail_state", "tail_gap", "live_gap"]

TAB_COLUMNS: dict[str, list[str]] = {
    "Overview": [
        "n_validation",
        "brier_skill_score",
        "kelly_shrinkage",
        "ship",
        "tail_gap",
        "live_gap",
    ],
    "Scoring rules": [
        "brier_book",
        "brier_model",
        "brier_skill_score",
        "log_loss_book",
        "log_loss_model",
        "nll",
        "ece_equal_mass",
        "ece_debiased",
    ],
    "Discrimination": [
        "roc_auc",
        "accuracy",
        "precision_over",
        "precision_under",
        "prediction_std",
    ],
    "Rates": [
        "predicted_over_rate",
        "empirical_over_rate",
        "frac_ev_gt_line",
        "over_pct_ev_gt",
        "over_pct_ev_lt",
    ],
    "EV & lines": [
        "model_ev",
        "mean_line",
        "result_mean",
        "mean_ev_diff",
        "median_ev_diff",
    ],
    "Kelly & blending": ["kelly_shrinkage", "model_weight", "brier_skill_score"],
    "Dispersion": [
        "model_shape",
        "empirical_shape",
        "shape_ratio",
        "marginal_shape",
        "dispersion_cal",
        "skew_cal",
    ],
    "Ship gates": [
        "g1_brier_diff_mean",
        "g1_brier_diff_ci_lo",
        "g1_brier_diff_ci_hi",
        "g2_star_z",
        "g3_bench_z",
        "g4_iqr_ratio",
        "g5_ece_debiased",
        "g6_star_ci_hi",
        "g6_star_ref",
        "g6_recent_corr",
        "g1_pass",
        "g2_pass",
        "g3_pass",
        "g4_pass",
        "g5_pass",
        "g6_pass",
        "ship",
    ],
    "Hyperparameters": [
        "hp_rounds",
        "hp_leaves",
        "hp_lr",
        "hp_min_child",
        "hp_l1",
        "hp_l2",
        "cv",
        "std",
        "historical_zero_rate",
    ],
}

TAB_CAPTIONS: dict[str, str] = {
    "Overview": (
        "One row per (league, market). `tail_state` reads the selected tail — read minus hit"
        " on the recommended legs, offline (`tail_gap`) and over the live 30-day window"
        " (`live_gap`) — against the pre-registered bar; a monitor, never a gate."
        " Columns are annotated ↑/↓/informational."
    ),
    "Scoring rules": (
        "Proper scoring rules on the validation set. The model's `*_model` column"
        " should beat the `*_book` baseline; the derived `brier_skill_score` is the"
        " single-number gate the kelly chain reads. Columns are annotated ↑/↓/informational."
    ),
    "Discrimination": (
        "How well the model separates winners from losers. Columns are annotated ↑/↓/informational."
    ),
    "Rates": (
        "Rates and conditional Over% slices. Compare `predicted_over_rate` to"
        " `empirical_over_rate` for bias; `over_pct_ev_gt` / `over_pct_ev_lt` show"
        " whether EV-positive picks actually win at higher rates."
        " Columns are annotated ↑/↓/informational."
    ),
    "EV & lines": (
        "Expected-value diagnostics vs. the bookmaker line. Mean/median EV diffs are"
        " the model's edge over the line. Columns are annotated ↑/↓/informational."
    ),
    "Kelly & blending": (
        "Skill score relative to the book and the derived Kelly shrinkage."
        " `kelly_shrinkage = clip(brier_skill_score, 0, 1)`."
        " Columns are annotated ↑/↓/informational."
    ),
    "Dispersion": (
        "Shape calibration diagnostics. `shape_ratio≈1.0` means model dispersion"
        " matches the empirical outcome dispersion. Columns are informational."
    ),
    "Ship gates": (
        "Six offline ship gates (training.gate_rows.compute_gates). G1 = paired"
        f" Brier CI vs book, passing at ci_hi < {GATE1_NONINF_MARGIN}, a tie or better"
        " (ci_hi < 0 ⇒ model wins). G2/G3 = top-decile/bottom-quartile bias-over-spread"
        f" z, each under {GATE2_STAR_Z_MAX}. G4 = PIT-KS under the cell's own bar, with no"
        " column here; the IQR ratio (≈1.0 ideal) is reported, not tested. G5 ="
        f" Roelofs-debiased equal-mass ECE under {GATE5_ECE_MAX}. G6 = anti-shrinkage"
        f" (recent-form CI no more than {GATE6_MARGIN} under its reference, and two outcome"
        " checks with no column here). `ship` is the AND of all six gates."
    ),
    "Hyperparameters": (
        "Optuna-tuned LightGBMLSS hyperparameters and per-market scale references."
        " Informational only."
    ),
}


def _label(col: str) -> str:
    """``col`` as a header: words for its underscores, capitals for its acronyms and gates."""
    words = [
        word.upper() if word in _ACRONYMS or (word[0] == "g" and word[1:].isdigit()) else word
        for word in col.split("_")
    ]
    return " ".join(words)[:1].upper() + " ".join(words)[1:]


def _column_config(view: pd.DataFrame, cols: list[str]) -> dict[str, st.column_config.Column]:
    """Streamlit column_config: a readable header on every column, a 3-decimal NumberColumn
    for float metric columns, and the ↑/↓ direction help where one is known. Float detection
    is by dtype, so integer counts and boolean gate flags keep their natural rendering.
    """
    config: dict[str, st.column_config.Column] = {}
    for c in cols:
        help_str = DIRECTIONS.get(c)
        if pd.api.types.is_float_dtype(view[c]):
            config[c] = st.column_config.NumberColumn(_label(c), help=help_str, format="%.3f")
        else:
            config[c] = st.column_config.Column(_label(c), help=help_str)
    return config


def _render_tab(tab_name: str, metric_cols: list[str], view: pd.DataFrame) -> None:
    reading(TAB_CAPTIONS[tab_name])
    cols = [c for c in ID_COLS + metric_cols if c in view.columns]
    st.dataframe(
        view[cols].sort_values(["league", "market"]),
        width="stretch",
        height=560,
        hide_index=True,
        column_config=_column_config(view, cols),
    )


mtime = (
    format_ts(
        dt.datetime.fromtimestamp(MODEL_STATS_PATH.stat().st_mtime).isoformat(timespec="seconds")
    )
    if MODEL_STATS_PATH.is_file()
    else "no meditate run on record"
)
page_hero("TRAINING", mtime)
desk_only_notice()


stats = load_model_stats()
if stats.empty:
    st.info(
        "No model stats found. Run `sportstradamus meditate` to generate `model_stats.parquet`."
    )
    st.stop()

# The global sport switch narrows every other surface; apply it here too so the training
# board follows the selected league (stats carries the lowercase `league` column).
stats = sport_filtered(stats)
if stats.empty:
    empty_mark("No model stats for the selected sport.")
    st.stop()

# Lifecycle state joins offline Gate-1 (this parquet) with live Gate-2
# (live_metrics_per_market.parquet, written daily by `reflect`); the selected-tail
# read (tail_scorecard.parquet + live_gap_per_cell.parquet) rides along. Computed
# at read time so the lifecycle classification reflects today's live data
# rather than whatever it was at the last meditate run.
lifecycle = lifecycle_table(MODEL_STATS_PATH, LIVE_METRICS_PATH)
if not lifecycle.empty:
    stats = stats.merge(
        lifecycle[["league", "market", *LIFECYCLE_COLS]],
        on=["league", "market"],
        how="left",
    )
else:
    stats[LIFECYCLE_COLS] = pd.NA

# Leagues and markets filter through the shared Lab panel (rendered below). Only the
# Lifecycle axis is filtered here; it isn't a stat_meta config dimension that panel covers.
lifecycle_states = sorted(stats["lifecycle_state"].dropna().unique())
sel_lifecycle = (
    st.multiselect(
        "Lifecycle",
        lifecycle_states,
        default=lifecycle_states,
        key="lab_lifecycle",
        label_visibility="collapsed",
    )
    if lifecycle_states
    else []
)
view = stats
if sel_lifecycle:
    view = stats.loc[stats["lifecycle_state"].isin(sel_lifecycle)]

stat_meta = load_stat_meta()
lab_sel = render_lab_filters(stat_meta, collapsed=True)
view = apply_lab_filters(view, stat_meta, lab_sel)
if view.empty:
    empty_mark("No trained cell matches the current filters.")
    st.stop()

matrix = gate_matrix_frame(view)
one_gate_short = int((matrix["n_fails"] == 1).sum())

section("Run at a glance", hint="The latest meditate run over the cells the filters keep.")
stat_strip(
    [
        Stat("Cells trained", f"{len(view):,}"),
        Stat("Shipping", f"{int(view['ship'].eq(True).sum()):,}", title="Passing all six gates"),
        Stat("One gate short", f"{one_gate_short:,}"),
        Stat("Withheld", f"{int(view['shipped'].eq('withheld').sum()):,}"),
    ]
)

st.plotly_chart(
    lifecycle_funnel(
        trained=len(view),
        g1_pass=int(view["g1_pass"].eq(True).sum()),
        all_gates=int(view["ship"].eq(True).sum()),
        graduated=int(view["lifecycle_state"].eq("graduated").sum()),
    ),
    width="stretch",
)

section(
    "Gate matrix",
    hint="Cells by gate, one gate short first, then the most fails, then the lowest BSS. "
    "● passes, ○ fails or was never graded.",
)
render_gate_matrix(matrix)

tabs = st.tabs(list(TAB_COLUMNS.keys()))
for tab, name in zip(tabs, TAB_COLUMNS.keys(), strict=True):
    with tab:
        _render_tab(name, TAB_COLUMNS[name], view)
