"""Training report generation: reads saved model pickles and writes model_stats.{parquet,csv}.

One row per ``(league, market)`` cell. The parquet is the authoritative
artifact (read by the dashboard, the graduation gate, and the ship-config
promoter); the CSV mirror at :data:`MODEL_STATS_CSV_PATH` is rewritten
alongside the parquet on every run so the same numbers are browseable from
VSCode without a parquet viewer extension.

Columns owned by ``meditate`` cover the validation-set metrics produced by
``training.fit_diagnostics._compute_metrics`` (model + book baseline + brier skill
score), the per-cell diagnostics (model_weight, EV vs line, shape
calibration), and the trained hyperparameters. Columns owned by
``training.gate_rows.compute_gates`` (``ece_*``, ``g1_*`` … ``g6_*``,
``ship``) populate as a side effect of ``compute_gates`` running over
the test-set CSV for the same cell, and the report-only ``book_*`` level
columns are read off that CSV too; before then they hold NaN / pd.NA.
"""

import importlib.resources as pkg_resources
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sportstradamus import data
from sportstradamus.helpers import get_logger
from sportstradamus.helpers.io import (
    MODEL_STATS_CSV_PATH,
    MODEL_STATS_PATH,
    atomic_write_csv,
    atomic_write_parquet,
    market_file_slug,
)
from sportstradamus.helpers.training_quotes import AUTHENTIC
from sportstradamus.training.config import (
    load_shipped_config,
    load_zi_config,
    save_cv_std_config,
    save_zi_config,
)
from sportstradamus.training.gate_mean import star_reference
from sportstradamus.training.gate_rows import SHIP_PRED_COL, compute_gates
from sportstradamus.training.gate_thresholds import recent_form_fired
from sportstradamus.training.labels import over_label
from sportstradamus.training.model_strategy import (
    ArtifactIdentity,
    resolve_report_identity,
    validate_strategy_frame,
)
from sportstradamus.training.testset import ACTUAL_COL, load_test_set

logger = get_logger(__name__)

# Tri-state ship-gate columns. Cast at the parquet boundary to the pandas
# nullable BooleanDtype so a missing scorecard run round-trips as pd.NA
# instead of decaying into False.
_GATE_PASS_COLS = (
    "g1_pass",
    "g1_has_edge",
    "g1_book_thin",
    "g2_pass",
    "g3_pass",
    "g4_pass",
    "g5_pass",
    "g6_pass",
    "ship",
)

# ``training.gate_rows.compute_gates`` reads per-cell test-set CSVs from this
# directory. ``meditate`` dumps them (``training.artifacts.step_persist_artifacts``)
# at the end of every cell-training run.
_TEST_SETS_DIR = pkg_resources.files(data) / "test_sets"

# Minimum denominator for the empirical_shape division in _wide_row; guards
# against divide-by-zero when empirical_shape is near zero on sparse markets.
_SHAPE_DENOM_FLOOR: float = 0.01

# model_stats column -> ArtifactIdentity attribute. The two names diverge because the
# parquet prefixes what the identity spells bare (`signature` -> `strategy_signature`).
IDENTITY_COLUMNS = {
    "strategy_slug": "strategy_slug",
    "structural_strategy": "structural_strategy",
    "strategy_signature": "signature",
    "strategy_implementation_version": "implementation_version",
    "artifact_schema_version": "artifact_schema_version",
    "strategy_status": "status",
    "strategy_controls_json": "controls_json",
    "strategy_corner_fingerprint": "corner_fingerprint",
    "strategy_matrix_hash": "matrix_hash",
    "strategy_split_fingerprint": "split_fingerprint",
}

# model_stats column -> the gate layer's name for the same value. The table has shown these
# seven under its own names since before the gates were numbered; the Lab and the ship-gate
# guide read them there.
GATE_TWIN_COLUMNS = {
    "ece_equal_mass": "g5_ece",
    "ece_null_bias": "g5_ece_null_bias",
    "ece_debiased": "g5_ece_debiased",
    "g1_ci_lo": "g1_brier_diff_ci_lo",
    "g1_ci_hi": "g1_brier_diff_ci_hi",
    "g1_ci_lo_oracle": "g1_brier_diff_ci_lo_oracle",
    "g1_ci_hi_oracle": "g1_brier_diff_ci_hi_oracle",
}

# Report-only book level by I6d levelling class (column suffix -> QuoteSource); no gate reads them.
_BOOK_LEVEL_CLASSES = {
    "native": "book_direct",
    "redecoded": "book_redecoded",
    "ladder": "book_ladder_repaired",
}
_BOOK_LEVEL_COLUMNS = (
    "book_citl_offline",
    *(f"book_citl_{name}" for name in _BOOK_LEVEL_CLASSES),
    *(f"book_share_{name}" for name in _BOOK_LEVEL_CLASSES),
)


def report() -> None:
    """Build per-cell training stats from saved model pickles and persist parquet + CSV."""
    model_list = sorted(
        f.name for f in (pkg_resources.files(data) / "models/").iterdir() if ".mdl" in f.name
    )
    # cv/std/zi live in stat_calibration.json (gitignored, runtime-recomputed);
    # shipped lives in stat_meta.json (committed). stat_meta's dist is an INPUT
    # this function must never write back: a pickle-derived dist sync here once
    # reverted a pending family flip off a stale pickle mid-campaign.
    stat_shipped = load_shipped_config()
    stat_zi_local = load_zi_config()
    _cal_path = pkg_resources.files(data) / "config" / "stat_calibration.json"
    if _cal_path.is_file():
        with open(_cal_path) as f:
            _cal = json.load(f)
    else:
        _cal = {}
    stat_cv = {
        lg: {m: cell.get("cv", 1.0) for m, cell in mkts.items()} for lg, mkts in _cal.items()
    }
    stat_std = {lg: {m: cell.get("std") for m, cell in mkts.items()} for lg, mkts in _cal.items()}

    league_models: dict[str, dict[str, dict]] = {}
    for model_str in model_list:
        with open(pkg_resources.files(data) / f"models/{model_str}", "rb") as infile:
            model = pickle.load(infile)  # noqa: S301 - a model file this box wrote

        name = model_str.split("_")
        cv = model["cv"]
        league = name[0]
        market = name[1].replace("-", " ").replace(".mdl", "")

        league_models.setdefault(league, {})[market] = model
        stat_cv.setdefault(league, {})[market] = float(cv)
        # A legacy pickle lacks these two; the stored calibration stands for it.
        if "std" in model:
            stat_std.setdefault(league, {})[market] = float(model["std"])
        if "hist_gate" in model:
            stat_zi_local.setdefault(league, {})[market] = model["hist_gate"]

    save_cv_std_config(stat_cv, stat_std)
    save_zi_config(stat_zi_local)

    write_model_stats(league_models, stat_cv, stat_std, stat_shipped)


def _identity_block(model: dict, league: str, market: str) -> tuple[dict, ArtifactIdentity | None]:
    """The row's strategy-identity columns, and the identity that binds its test set.

    A pickle whose identity no longer validates yields all-``None`` columns and a ``None``
    identity rather than raising. ``report`` rescans every cell on disk after each one
    trains, so a pickle written before its strategy's canonical signature changed would
    otherwise abort the very run that is retraining it — the same rule
    :func:`_layer_gates_from_test_set` applies on the test-set side. That cell's own
    retrain restamps the identity and the columns fill back in.
    """
    try:
        identity = resolve_report_identity(model, league=league, market=market)
    except ValueError as e:
        logger.warning(
            "scorecard skip %s/%s: %s; retrain this cell to restamp its identity",
            league,
            market,
            e,
        )
        identity = None
    return {
        col: getattr(identity, attr) if identity else None for col, attr in IDENTITY_COLUMNS.items()
    }, identity


def _wide_row(
    model: dict,
    league: str,
    market: str,
    shipped: str,
    stat_cv: dict,
    stat_std: dict,
) -> tuple[dict, ArtifactIdentity | None]:
    """Flatten one model and retain its validated identity for test-set binding.

    The identity is ``None`` when the pickle's own identity no longer validates, which
    leaves the row's ship gates on their placeholders.
    """
    metrics_block = model.get("metrics") or {}
    model_m = metrics_block.get("model") or {}
    book_m = metrics_block.get("book_baseline") or {}
    diag = model.get("diagnostics") or {}
    params = model.get("params") or {}
    identity_cols, strategy_identity = _identity_block(model, league, market)
    has_book = bool(book_m)

    def _safe_float(value) -> float:
        # dict.get(k, default) returns the stored None when key is present-but-None,
        # bypassing the default — so float(None) raises TypeError. Collapse to NaN.
        return float(value) if value is not None else float("nan")

    emp_shape = _safe_float(diag.get("empirical_shape"))
    mod_shape = _safe_float(diag.get("model_shape"))
    shape_ratio = (
        mod_shape / max(emp_shape, _SHAPE_DENOM_FLOOR) if not np.isnan(emp_shape) else float("nan")
    )

    def _book(key: str) -> float:
        return _safe_float(book_m.get(key)) if has_book else float("nan")

    def _model_val(key: str) -> float:
        return _safe_float(model_m.get(key))

    def _diag(key: str) -> float:
        return _safe_float(diag.get(key))

    def _param(key: str) -> float:
        return _safe_float(params.get(key))

    row = {
        # Identity
        "league": league,
        "market": market,
        "distribution": model.get("distribution"),
        **identity_cols,
        "shipped": shipped,
        # Sample
        "n_validation": float("nan"),  # populated by training.gate_rows.compute_gates
        "historical_zero_rate": _safe_float(model.get("hist_gate")),
        # Scoring rules
        "brier_book": _book("brier_score"),
        "brier_model": _model_val("brier_score"),
        "brier_skill_score": _safe_float(metrics_block.get("brier_skill_score")),
        "log_loss_book": _book("log_loss"),
        "log_loss_model": _model_val("log_loss"),
        "nll": _model_val("nll"),
        # Calibration ECE — populated by training.gate_rows.compute_gates.
        "ece_equal_mass": float("nan"),
        "ece_null_bias": float("nan"),
        "ece_debiased": float("nan"),
        # Discrimination
        "roc_auc": _model_val("roc_auc"),
        "accuracy": _model_val("accuracy"),
        "precision_over": _model_val("precision_over"),
        "precision_under": _model_val("precision_under"),
        "prediction_std": _model_val("prediction_std"),
        # Over rates
        "predicted_over_rate": _model_val("predicted_over_rate"),
        "empirical_over_rate": _model_val("empirical_over_rate"),
        "over_pct_ev_gt": _diag("over_pct_ev_gt"),
        "over_pct_ev_lt": _diag("over_pct_ev_lt"),
        # EV / line
        "model_ev": _diag("model_ev"),
        "mean_line": _diag("mean_line"),
        "result_mean": _diag("result_mean"),
        "mean_ev_diff": _diag("ev_minus_line"),
        "median_ev_diff": _diag("median_ev_diff"),
        "frac_ev_gt_line": _diag("frac_ev_gt_line"),
        # Plain baseline (training/plain_baseline.py); NaN for a pickle trained before it.
        "plain_mse_ratio": _diag("plain_mse_ratio"),
        "plain_mse_ratio_priced": _diag("plain_mse_ratio_priced"),
        "plain_rounds": _diag("plain_rounds"),
        # Kelly & blending
        "kelly_shrinkage": _safe_float(metrics_block.get("kelly_shrinkage")),
        "model_weight": _diag("model_weight"),
        "n_authentic_validation": _diag("n_authentic_validation"),
        "n_blend_fit_clusters": _diag("n_blend_fit_clusters"),
        # Book level — populated from the test-set CSV by _book_level_columns.
        **dict.fromkeys(_BOOK_LEVEL_COLUMNS, float("nan")),
        # Shape
        "model_shape": float(mod_shape),
        "empirical_shape": float(emp_shape),
        "shape_ratio": float(shape_ratio),
        "marginal_shape": _diag("marginal_shape"),
        "dispersion_cal": _diag("dispersion_cal"),
        "skew_cal": _diag("skew_cal"),
        "temperature": _safe_float(model.get("temperature")),
        # Ship gates — populated by training.gate_rows.compute_gates.
        "g1_brier_diff_mean": float("nan"),
        "g1_ci_lo": float("nan"),
        "g1_ci_hi": float("nan"),
        "g1_brier_diff_mean_oracle": float("nan"),
        "g1_ci_lo_oracle": float("nan"),
        "g1_ci_hi_oracle": float("nan"),
        "g1_brier_diff_ci_hi_standalone": float("nan"),
        "g2_star_z": float("nan"),
        "g2_star_z_oracle": float("nan"),
        "g2_star_z_raw": float("nan"),
        "g3_bench_z": float("nan"),
        "g3_bench_z_oracle": float("nan"),
        "g3_bench_z_raw": float("nan"),
        "g4_pit_ks": float("nan"),
        "g4_pit_ks_max": float("nan"),
        "g4_tail_pit_ks": float("nan"),
        "g4_iqr_ratio": float("nan"),
        "g4_iqr_ratio_oracle": float("nan"),
        "central50_coverage": float("nan"),
        "central80_coverage": float("nan"),
        "g5_ece_debiased": float("nan"),
        "g1_pass": pd.NA,
        "g1_has_edge": pd.NA,
        "g1_book_thin": pd.NA,
        "g2_pass": pd.NA,
        "g3_pass": pd.NA,
        "g4_pass": pd.NA,
        "g5_pass": pd.NA,
        "g6_pass": pd.NA,
        "ship": pd.NA,
        # Hyperparameters
        "hp_rounds": _param("opt_rounds"),
        "hp_leaves": _param("num_leaves"),
        "hp_lr": _param("learning_rate"),
        "hp_min_child": _param("min_child_samples"),
        "hp_l1": _param("lambda_l1"),
        "hp_l2": _param("lambda_l2"),
        # Refit-carry (training/refit.py), report-only: blank while the cell serves its 70 % fit,
        # whose gates every column above describes either way.
        "refit_through": model.get("refit_through"),
        "refit_rows": _safe_float(model.get("refit_rows")),
        "refit_rounds": _safe_float((model.get("refit_rounds") or {}).get("model")),
        # Per-cell calibration
        "cv": float(stat_cv.get(league, {}).get(market, float("nan"))),
        "std": _safe_float(stat_std.get(league, {}).get(market)),
    }
    return row, strategy_identity


def _load_prior_g6_fired() -> dict[tuple[str, str], bool]:
    """Map ``(league, market) -> recent-form leg fired last run``, read once from the existing
    ``model_stats.parquet`` before this run overwrites it. Seeds Gate-6 anchor hysteresis; empty on
    the first ever run (every cell then judges at the fire-on threshold).
    """
    if not MODEL_STATS_PATH.is_file():
        return {}
    prior = pd.read_parquet(MODEL_STATS_PATH)
    return {
        (str(r["league"]), str(r["market"])): recent_form_fired(r) for r in prior.to_dict("records")
    }


def _book_level_columns(df: pd.DataFrame) -> dict[str, float]:
    """Book calibration-in-the-large on the test half's sportsbook rows, by levelling class.

    CITL = mean(book P(over) - y), y = 1 over, 0 under, 0.5 at a push; the test CSV's
    ``Odds`` is the book under-probability. Shares are each class's fraction of the
    authentic rows. ``docs/handoffs/i6d-decode-preregistration.md`` §13(iv) reads these;
    no gate does.
    """
    out = dict.fromkeys(_BOOK_LEVEL_COLUMNS, float("nan"))
    if not {"Odds", "Line", ACTUAL_COL, "QuoteAuthenticity"} <= set(df.columns):
        return out
    rows = df[df["QuoteAuthenticity"].eq(AUTHENTIC)]
    rows = rows[np.isfinite(rows[["Odds", "Line", ACTUAL_COL]]).all(axis=1)]
    if rows.empty:
        return out
    gap = (1.0 - rows["Odds"].to_numpy(float)) - over_label(rows[ACTUAL_COL], rows["Line"])
    out["book_citl_offline"] = float(gap.mean())
    if "QuoteSource" not in rows.columns:
        return out
    for name, source in _BOOK_LEVEL_CLASSES.items():
        mask = rows["QuoteSource"].eq(source).to_numpy()
        out[f"book_share_{name}"] = float(mask.mean())
        if mask.any():
            out[f"book_citl_{name}"] = float(gap[mask].mean())
    return out


def _layer_gates_from_test_set(
    row: dict,
    expected_identity: ArtifactIdentity | None,
    league: str,
    market: str,
    *,
    prior_g6_fired: bool | None = None,
) -> None:
    """Overwrite the placeholder ship-gate and book-level columns on ``row`` from the test-set CSV.

    Gates layer only when the CSV's strategy identity matches the model's: generic
    identities must match exactly, and identity-absent legacy artifacts are accepted only
    as a pair. A pair that disagrees — a killed ``meditate``, or a confirm walk interrupted
    between its pickle copy and its CSV copy — warns naming the cell and leaves the
    placeholders in place, rather than aborting the run that is training every other cell.
    Retraining that cell realigns the two artifacts.

    Skips silently when ``expected_identity`` is ``None`` (the pickle's own identity
    already failed to resolve and warned in :func:`_identity_block`), when the CSV is
    missing (the cell trained but its test_set wasn't dumped), or when it is empty
    (degenerate frame would crash ``pd.qcut``). Warns when the CSV is unreadable or
    fails identity validation. The row is mutated in place.
    """
    test_set_path = Path(str(_TEST_SETS_DIR / f"{market_file_slug(league, market)}.csv"))
    if expected_identity is None or not test_set_path.is_file():
        return
    mismatch = ""
    try:
        test_identity, _spec = validate_strategy_frame(
            pd.read_csv(test_set_path), league=league, market=market
        )
    except ValueError as e:
        # Every rejection here subclasses ValueError: pandas' ParserError/EmptyDataError on a
        # half-written CSV (whose text ends in the newline stripped below, so the warning stays
        # one greppable line), and the stale-identity family. That includes
        # InactiveStrategyArtifactError — a cell whose structural experiment self-killed to its
        # pooled fallback is a legitimate training outcome, and the serving path
        # (model.model_prob) still refuses to serve it.
        mismatch = str(e).strip()
    else:
        model_is_legacy = expected_identity.controls_json is None
        test_set_is_legacy = test_identity is None
        if model_is_legacy != test_set_is_legacy:
            mismatch = "mixed legacy/generic strategy artifacts"
        elif not model_is_legacy and test_identity != expected_identity:
            mismatch = "model/test-set strategy identity mismatch"
    if mismatch:
        logger.warning(
            "scorecard skip %s/%s: %s; retrain this cell to realign pickle and test set",
            league,
            market,
            mismatch,
        )
        return
    try:
        df = load_test_set(test_set_path, SHIP_PRED_COL)
    except (ValueError, KeyError) as e:
        logger.warning("scorecard skip %s/%s: %s", league, market, e)
        return
    if df.empty:
        return
    row.update(_book_level_columns(df))
    gates = compute_gates(
        df,
        league=league,
        market=market,
        pred_col=SHIP_PRED_COL,
        prior_g6_fired=prior_g6_fired,
    )
    row.update(gates)
    # NaN, not the gate layer's None: these columns stay float when no cell can fill them.
    row.update(
        {
            column: float("nan") if gates[source] is None else gates[source]
            for column, source in GATE_TWIN_COLUMNS.items()
        }
    )


def write_model_stats(
    league_models: dict,
    stat_cv: dict,
    stat_std: dict,
    stat_shipped: dict | None = None,
) -> None:
    """Persist one wide row per ``(league, market)`` cell to parquet + CSV mirror.

    Args:
        league_models: ``{league: {market: model_dict}}`` keyed by trained cell.
        stat_cv: ``{league: {market: cv}}`` from stat_calibration.
        stat_std: ``{league: {market: std}}`` from stat_calibration.
        stat_shipped: ``{league: {market: shipped}}`` from stat_meta. Defaults
            to an empty dict so callers (tests) that don't care about the
            shipping column don't have to supply one; cells absent from the
            map fall back to ``"withheld"``.
    """
    shipped_map = stat_shipped or {}
    prior_g6 = _load_prior_g6_fired()
    # This run's training has rewritten matrices an earlier report measured.
    star_reference.cache_clear()
    rows = []
    for league, markets in league_models.items():
        for market, model in markets.items():
            shipped = shipped_map.get(league, {}).get(market, "withheld")
            row, strategy_identity = _wide_row(model, league, market, shipped, stat_cv, stat_std)
            _layer_gates_from_test_set(
                row,
                strategy_identity,
                league,
                market,
                prior_g6_fired=prior_g6.get((league, market)),
            )
            rows.append(row)

    df = pd.DataFrame(rows)
    for col in _GATE_PASS_COLS:
        if col in df.columns:
            df[col] = df[col].astype("boolean")
    # Deployable (ship) vs actually-staking (kelly_shrinkage > 0). A non-inferiority
    # tie cell ships but is sized to ~0 until it proves live edge, so breadth and
    # betting volume diverge — surface both rather than conflate them.
    if {"ship", "kelly_shrinkage"} <= set(df.columns):
        df["betting_active"] = df["ship"].fillna(False).astype(bool) & (
            df["kelly_shrinkage"].fillna(0.0) > 0
        )
    atomic_write_parquet(df, MODEL_STATS_PATH)
    atomic_write_csv(df, MODEL_STATS_CSV_PATH)
