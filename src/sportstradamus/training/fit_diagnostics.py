"""Score a fitted model on its validation and test rows: skill, mode accuracy, shape checks."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, precision_score, roc_auc_score

from sportstradamus.helpers import get_logger, get_odds
from sportstradamus.helpers.distributions import _DP_PHI_CEILING, _DP_PHI_FLOOR
from sportstradamus.training.book_evidence import (
    _blend_fit_cluster_count,
    _split_quote_authenticity_mask,
)
from sportstradamus.training.decode import _mixture_moments
from sportstradamus.training.distribution_selection import _COUNT_BRANCH_R_CAP
from sportstradamus.training.labels import PUSH, over_label

logger = get_logger(__name__)


# Equal-width bins for expected_calibration_error per Phase 3 §4.b.
_ECE_BINS = 10
# Avoid divide-by-zero when the bookmaker baseline Brier is degenerate.
_BRIER_SKILL_DENOM_FLOOR = 1e-9
# Probability clip used so log_loss / Brier never see exact 0 or 1.
_PROBA_CLIP = 1e-6
# Confidence cutoff for the mode-stats and diagnostic masks: only rows where
# the model's top-class probability exceeds this are counted in precision /
# accuracy / over% statistics. A training-side convention that no live path
# applies; the calibration scripts under scripts/ use the same 0.54.
_MODE_CONFIDENCE_THRESHOLD: float = 0.54
# Minimum rows in an EV-conditioned, confidence-masked subset before its over-
# rate is reported; thinner slices give a noisy mean, so the diagnostic is NaN.
_MIN_DIAGNOSTIC_ROWS: int = 10


def _expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = _ECE_BINS) -> float:
    """10-bin equal-width ECE: weighted |avg_pred - avg_actual| across bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(probs, edges) - 1, 0, n_bins - 1)
    total = len(probs)
    if total == 0:
        return float("nan")
    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        n = int(mask.sum())
        if n == 0:
            continue
        ece += (n / total) * abs(float(probs[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def _compute_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Over/under metrics: a tie is half an Over in the means, no row in the hit-or-miss stats."""
    probs = np.clip(np.asarray(probs, dtype=float), _PROBA_CLIP, 1 - _PROBA_CLIP)
    y = np.asarray(y, dtype=float)
    pred = (probs > 0.5).astype(int)
    settled = y != PUSH
    hit, hit_probs, hit_pred = y[settled].astype(int), probs[settled], pred[settled]
    n_classes = len(np.unique(hit))
    over_n = int((hit_pred == 1).sum())
    under_n = int((hit_pred == 0).sum())
    return {
        "brier_score": float(np.mean((probs - y) ** 2)),
        "log_loss": float(log_loss(hit, hit_probs, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(hit, hit_probs)) if n_classes > 1 else float("nan"),
        "expected_calibration_error": _expected_calibration_error(probs, y),
        "accuracy": float(accuracy_score(hit, hit_pred)),
        "precision_over": (
            float(precision_score(hit, hit_pred, pos_label=1, zero_division=0))
            if over_n
            else float("nan")
        ),
        "precision_under": (
            float(precision_score(hit, hit_pred, pos_label=0, zero_division=0))
            if under_n
            else float("nan")
        ),
        "predicted_over_rate": float(pred.mean()),
        "empirical_over_rate": float(y.mean()),
        "prediction_std": float(probs.std()),
        "nll": float(log_loss(hit, hit_probs, labels=[0, 1])),
    }


def _step_compute_skill_metrics(
    val_calibrated: np.ndarray,
    y_class_val: np.ndarray,
    val_book_proba: np.ndarray,
    league: str,
    market: str,
) -> dict:
    """Compute model + book metrics, brier_skill_score, kelly_shrinkage.

    Returns:
        Dict with: ``model_metrics``, ``book_metrics`` (or None),
        ``brier_skill_score``, ``kelly_shrinkage``.
    """
    if len(val_book_proba) == 0:
        metric_names = (
            "brier_score",
            "log_loss",
            "roc_auc",
            "expected_calibration_error",
            "accuracy",
            "precision_over",
            "precision_under",
            "predicted_over_rate",
            "empirical_over_rate",
            "prediction_std",
            "nll",
        )
        logger.warning(
            "no authentic book evidence for %s/%s; skill metrics set to nan",
            league,
            market,
        )
        return {
            "model_metrics": dict.fromkeys(metric_names, float("nan")),
            "book_metrics": None,
            "brier_skill_score": float("nan"),
            "kelly_shrinkage": float("nan"),
        }
    book_proba_available = np.isfinite(val_book_proba).all()
    model_metrics = _compute_metrics(val_calibrated, y_class_val)
    if book_proba_available:
        book_metrics = _compute_metrics(val_book_proba, y_class_val)
        brier_skill_score = 1 - (
            model_metrics["brier_score"]
            / max(book_metrics["brier_score"], _BRIER_SKILL_DENOM_FLOOR)
        )
    else:
        logger.warning(
            "book baseline unavailable for %s/%s; skill score set to nan",
            league,
            market,
        )
        book_metrics = None
        brier_skill_score = float("nan")
    kelly_shrinkage = (
        float(np.clip(brier_skill_score, 0.0, 1.0))
        if np.isfinite(brier_skill_score)
        else float("nan")
    )
    return {
        "model_metrics": model_metrics,
        "book_metrics": book_metrics,
        "brier_skill_score": float(brier_skill_score),
        "kelly_shrinkage": kelly_shrinkage,
    }


def _step_compute_mode_stats(
    y_proba_raw: np.ndarray,
    y_proba_no_filt: np.ndarray,
    y_proba_filt: np.ndarray,
    y_class: np.ndarray,
) -> dict:
    """Compute the legacy prec/acc/sharp/ll/over_pct/under_prec arrays (length-3).

    Index 0 = raw, 1 = no_filt (post-blend, pre-temp), 2 = filt (post-temp).
    Confidence mask is ``max(proba) > _MODE_CONFIDENCE_THRESHOLD``; tie rows are left out.
    """
    settled = y_class != PUSH
    y_class = y_class[settled].astype(int)
    prec = np.zeros(3)
    acc = np.zeros(3)
    sharp = np.zeros(3)
    ll = np.zeros(3)
    over_pct = np.zeros(3)
    under_prec = np.zeros(3)
    for i, y_proba in enumerate(p[settled] for p in (y_proba_raw, y_proba_no_filt, y_proba_filt)):
        y_pred = (y_proba > 0.5).astype(int)[:, 1]
        mask = np.max(y_proba, axis=1) > _MODE_CONFIDENCE_THRESHOLD
        prec[i] = precision_score(y_class[mask], y_pred[mask])
        acc[i] = accuracy_score(y_class[mask], y_pred[mask])
        sharp[i] = np.std(y_proba[:, 1])
        ll[i] = log_loss(y_class, y_proba[:, 1])
        over_pct[i] = y_pred[mask].mean() / mask.mean() if mask.sum() > 0 else np.nan
        under_mask = mask & (y_pred == 0)
        under_prec[i] = (y_class[under_mask] == 0).mean() if under_mask.sum() > 0 else np.nan
    return {
        "prec": prec,
        "acc": acc,
        "sharp": sharp,
        "ll": ll,
        "over_pct": over_pct,
        "under_prec": under_prec,
    }


def _zero_inflated_outcome_mean(
    base_mean: np.ndarray, dist: str, gate: np.ndarray | None
) -> np.ndarray:
    """E[Y] = (1-π)·μ for zero-adjusted cells; the base mean otherwise.

    ZINB/ZAGamma store the base-distribution mean — the betting convention factors
    the gate out and reapplies it in ``get_odds``. The EV/bias diagnostics compare
    against zero-INCLUSIVE outcomes (Result, Line), so they must reapply it. Gated
    SkewNormal is also trained on positive rows and carries a historical gate; plain
    SkewNormal, NegBin, and Gamma pass through. Mirrors
    ``training.scorecard._zero_inflated_mean``.
    """
    if dist in ("ZINB", "ZAGamma", "SkewNormal") and gate is not None:
        return base_mean * (1.0 - gate)
    return base_mean


def _diag_shape(
    dist,
    cv,
    prob_params,
    test_mean_yr,
    test_std_yr,
    strategy,
    X_test,
    denom_col,
    y_test,
    player_stats,
):
    """(shape_label, start_shape, model_shape, empirical_shape) for the cell's family.

    Continuous families report sigma over sigma: ``model_shape`` is the mean predictive
    sigma decoded through the strategy's own ``decode_scale`` (identity for additive
    normalizations, per-row denominator multiply for ratio_*) and ``empirical_shape`` is
    the marginal outcome SD, so ``shape_ratio`` separates converged fits (~0.6-2.5) from
    diverged ones (>=25) — researcher_hpo_objective_alignment brief, finding 3.
    """
    if dist in ("SkewNormal", "Mixture"):
        diag_start_shape = float(cv)
        if dist == "SkewNormal":
            sigma_norm = prob_params["scale"].to_numpy(dtype=float)
        else:
            _, sigma_norm = _mixture_moments(
                prob_params["mix_prob_1"].to_numpy(dtype=float),
                prob_params["loc_1"].to_numpy(dtype=float),
                prob_params["scale_1"].to_numpy(dtype=float),
                prob_params["loc_2"].to_numpy(dtype=float),
                prob_params["scale_2"].to_numpy(dtype=float),
            )
        diag_model_shape = float(strategy.decode_scale(sigma_norm, X_test, denom_col).mean())
        diag_empirical_shape = float(y_test["Result"].to_numpy().std())
        diag_shape_label = "scale"
    elif dist in ("Gamma", "ZAGamma"):
        diag_start_shape = float(np.clip((test_mean_yr / max(test_std_yr, 1e-6)) ** 2, 0.1, 100))
        diag_model_shape = float(prob_params["concentration"].mean())
        per_player_emp_alpha = (player_stats.mean() / np.maximum(player_stats.std(), 0.01)) ** 2
        diag_empirical_shape = float(np.median(per_player_emp_alpha))
        diag_shape_label = "alpha"
    elif dist in ("NegBin", "ZINB"):
        diag_start_shape = float(
            np.clip(
                test_mean_yr**2 / max(test_std_yr**2 - test_mean_yr, 1e-6),
                1,
                _COUNT_BRANCH_R_CAP,
            )
        )
        diag_model_shape = float(prob_params["total_count"].mean())
        per_player_emp_r = player_stats.mean() ** 2 / np.maximum(
            player_stats.var() - player_stats.mean(), 0.01
        )
        per_player_emp_r = np.minimum(per_player_emp_r, _COUNT_BRANCH_R_CAP)
        diag_empirical_shape = float(np.median(per_player_emp_r))
        diag_shape_label = "r"
    elif dist == "DPO":
        # Moment estimator: var = mu/phi ⇒ phi = mu/var, clipped to the family's hard bounds.
        diag_start_shape = float(
            np.clip(test_mean_yr / max(test_std_yr**2, 1e-6), _DP_PHI_FLOOR, _DP_PHI_CEILING)
        )
        diag_model_shape = float(prob_params["phi"].mean())
        per_player_emp_phi = player_stats.mean() / np.maximum(player_stats.var(), 0.01)
        per_player_emp_phi = np.minimum(per_player_emp_phi, _DP_PHI_CEILING)
        diag_empirical_shape = float(np.median(per_player_emp_phi))
        diag_shape_label = "phi"
    return diag_shape_label, diag_start_shape, diag_model_shape, diag_empirical_shape


def _diag_over_pcts(y_class, ev_minus_line_arr, y_proba_no_filt):
    """Realized over-rate among confident EV>line / EV<=line picks (NaN below the floor)."""
    ev_gt_mask = ev_minus_line_arr > 0
    ev_lt_mask = ev_minus_line_arr <= 0
    conf_mask = np.max(y_proba_no_filt, axis=1) > _MODE_CONFIDENCE_THRESHOLD
    over_pct_ev_gt = (
        float(y_class[ev_gt_mask & conf_mask].mean())
        if (ev_gt_mask & conf_mask).sum() > _MIN_DIAGNOSTIC_ROWS
        else float("nan")
    )
    over_pct_ev_lt = (
        float(y_class[ev_lt_mask & conf_mask].mean())
        if (ev_lt_mask & conf_mask).sum() > _MIN_DIAGNOSTIC_ROWS
        else float("nan")
    )
    return over_pct_ev_gt, over_pct_ev_lt


def _diag_cf_over_pct(dist, diag_empirical_shape, weighted_mean, B_test, gate_blend_test, step):
    """Counterfactual over-rate if the model used the empirical (not fitted) shape.

    NaN for SkewNormal/Mixture (no counterfactual shape) and when the empirical shape
    is unusable (NaN or non-positive) or too few confident rows clear the floor.
    """
    if dist in ("SkewNormal", "Mixture"):
        return float("nan")
    if np.isnan(diag_empirical_shape) or diag_empirical_shape <= 0:
        return float("nan")
    emp_shape = np.full_like(weighted_mean, diag_empirical_shape)
    if dist in ("NegBin", "ZINB"):
        cf_under = get_odds(
            B_test["Line"].to_numpy(),
            weighted_mean,
            dist,
            r=emp_shape,
            gate=gate_blend_test,
        )
    elif dist == "DPO":
        cf_under = get_odds(B_test["Line"].to_numpy(), weighted_mean, dist, phi=emp_shape)
    else:
        cf_under = get_odds(
            B_test["Line"].to_numpy(),
            weighted_mean,
            dist,
            alpha=emp_shape,
            step=step,
            gate=gate_blend_test,
        )
    cf_over = 1 - cf_under
    cf_pred = (cf_over > 0.5).astype(int)
    cf_mask = np.maximum(cf_under, cf_over) > _MODE_CONFIDENCE_THRESHOLD
    return (
        float(cf_pred[cf_mask].mean() / cf_mask.mean())
        if cf_mask.sum() > _MIN_DIAGNOSTIC_ROWS
        else float("nan")
    )


def _step_compute_diagnostics(
    splits: dict,
    prob_params: pd.DataFrame,
    weighted_mean: np.ndarray,
    y_proba_no_filt: np.ndarray,
    y_class: np.ndarray,
    gate_blend_test: np.ndarray | None,
    dist: str,
    cv: float,
    denom_col: str,
    strategy,
    player_stats,
    step,
) -> dict:
    """Compute the diag_* values written into ``filedict["diagnostics"]``.

    Returns:
        Dict matching the diagnostics keys (``shape_label``, ``start_shape``,
        ``model_shape``, ``empirical_shape``, ``start_mean``, ``model_ev``,
        ``mean_line``, ``ev_minus_line``, ``result_mean``, ``median_ev_diff``,
        ``frac_ev_gt_line``, ``over_pct_ev_gt``, ``over_pct_ev_lt``,
        ``cf_over_pct``, ``ev_meanyr_corr``, ``result_meanyr_corr``,
        ``n_authentic_validation``, ``n_blend_fit_clusters``).
    """
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    B_test = splits["B_test"]
    authentic_val = _split_quote_authenticity_mask(splits, "validation")

    test_mean_yr = X_test["MeanYr"].mean()
    test_std_yr = X_test["STDYr"].mean()

    diag_shape_label, diag_start_shape, diag_model_shape, diag_empirical_shape = _diag_shape(
        dist,
        cv,
        prob_params,
        test_mean_yr,
        test_std_yr,
        strategy,
        X_test,
        denom_col,
        y_test,
        player_stats,
    )

    diag_start_mean = float(test_mean_yr)
    # E[Y] = (1-π)·μ — the EV/bias diagnostics below compare against zero-INCLUSIVE
    # outcomes (Result, Line), so zero-inflated count cells reapply the gate that
    # weighted_mean (base-μ betting convention) factors out. The get_odds/cf path
    # further down keeps using weighted_mean and reapplies the gate itself.
    ev_full = _zero_inflated_outcome_mean(weighted_mean, dist, gate_blend_test)
    diag_model_ev = float(ev_full.mean())
    diag_mean_line = float(B_test["Line"].mean())
    diag_ev_minus_line = float((ev_full - B_test["Line"].to_numpy()).mean())
    diag_result_mean = float(y_test["Result"].mean())

    _meanyr_arr = X_test["MeanYr"].to_numpy()
    _result_arr = y_test["Result"].to_numpy()
    diag_ev_meanyr_corr = float(np.corrcoef(_meanyr_arr, ev_full - _meanyr_arr)[0, 1])
    diag_result_meanyr_corr = float(np.corrcoef(_meanyr_arr, _result_arr - _meanyr_arr)[0, 1])

    ev_minus_line_arr = ev_full - B_test["Line"].to_numpy()
    diag_median_ev_diff = float(np.median(ev_minus_line_arr))
    diag_frac_ev_gt_line = float((ev_minus_line_arr > 0).mean())

    diag_over_pct_ev_gt, diag_over_pct_ev_lt = _diag_over_pcts(
        y_class, ev_minus_line_arr, y_proba_no_filt
    )
    diag_cf_over_pct = _diag_cf_over_pct(
        dist, diag_empirical_shape, weighted_mean, B_test, gate_blend_test, step
    )

    return {
        "shape_label": diag_shape_label,
        "start_shape": diag_start_shape,
        "model_shape": diag_model_shape,
        "empirical_shape": diag_empirical_shape,
        "start_mean": diag_start_mean,
        "model_ev": diag_model_ev,
        "mean_line": diag_mean_line,
        "ev_minus_line": diag_ev_minus_line,
        "result_mean": diag_result_mean,
        "median_ev_diff": diag_median_ev_diff,
        "frac_ev_gt_line": diag_frac_ev_gt_line,
        "over_pct_ev_gt": diag_over_pct_ev_gt,
        "over_pct_ev_lt": diag_over_pct_ev_lt,
        "cf_over_pct": diag_cf_over_pct,
        "ev_meanyr_corr": diag_ev_meanyr_corr,
        "result_meanyr_corr": diag_result_meanyr_corr,
        "n_authentic_validation": int(authentic_val.sum()),
        "n_blend_fit_clusters": _blend_fit_cluster_count(splits, authentic_val),
    }


def _step_evaluate_served(
    splits: dict,
    served: dict,
    dist_info: dict,
    *,
    league: str,
    market: str,
    dist: str,
    cv: float,
    step: float,
) -> tuple[dict, dict, dict]:
    """Skill against the book, mode accuracy and shape diagnostics of the served probabilities."""
    prob_params = served["prob_params"]
    fused = served["fused"]
    y_proba_no_filt = served["y_proba_no_filt"]
    val_calibrated = served["val_calibrated"]
    y_class_val = served["y_class_val"]
    y_proba_filt = served["y_proba_filt"]
    y_proba_raw = served["y_proba_raw"]

    val_book_proba = splits["B_validation"]["Odds"].to_numpy(dtype=float)
    authentic_val = _split_quote_authenticity_mask(splits, "validation")
    if fused["model_weight"] == 1.0:
        # The evidence floor refused the blend fit (a fit never returns 1.0; the cap is
        # calibration._MODEL_WEIGHT_MAX), so the same rows have no book evidence to score
        # skill or Kelly shrinkage against either.
        authentic_val = np.zeros_like(authentic_val)
    skill = _step_compute_skill_metrics(
        val_calibrated[authentic_val],
        y_class_val[authentic_val],
        val_book_proba[authentic_val],
        league,
        market,
    )
    y_class = over_label(splits["y_test"]["Result"], splits["B_test"]["Line"])

    mode_stats = _step_compute_mode_stats(y_proba_raw, y_proba_no_filt, y_proba_filt, y_class)
    served_weighted_mean = fused["weighted_mean"]
    diag = _step_compute_diagnostics(
        splits,
        prob_params,
        served_weighted_mean,
        y_proba_no_filt,
        y_class,
        fused["gate_blend_test"],
        dist,
        cv,
        dist_info["denom_col"],
        dist_info["target_normalization"],
        dist_info["player_stats"],
        step,
    )
    return skill, mode_stats, diag
