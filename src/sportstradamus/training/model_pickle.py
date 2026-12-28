"""Assemble the model pickle a fit saves: the version stamp and every field serving reads."""

import hashlib
from datetime import UTC, datetime

import lightgbm as lgb

from sportstradamus.training.model_strategy import (
    BASE_STRUCTURAL_STRATEGY,
    MODEL_STRATEGY_MODEL_KEY,
    build_artifact_identity,
)


def _model_version(
    trained_at: str,
    opt_params: dict,
    dist: str,
    cv: float,
    step,
    norm: str,
    *,
    structural_strategy: str = BASE_STRUCTURAL_STRATEGY,
) -> str:
    """Deterministic ``{yyyymmdd}.{norm-slug}.{sha8}`` identity for a trained model.

    ``sha8`` is a sha1 over the sorted repr of the model's stable identity
    (hyperparams + distribution + cv + step), so re-running :func:`train_market`
    on the same data and config reproduces the same version. WS-1 joins live
    reads on this string to attribute predictions to the model that made them.
    """
    identity_fields = [
        *opt_params.items(),
        ("distribution", dist),
        ("cv", cv),
        ("step", step),
    ]
    if structural_strategy != BASE_STRUCTURAL_STRATEGY:
        identity_fields.append(("structural_strategy", structural_strategy))
    identity = repr(sorted(identity_fields))
    sha8 = hashlib.sha1(identity.encode(), usedforsecurity=False).hexdigest()[:8]
    return f"{trained_at[:10].replace('-', '')}.{norm or 'none'}.{sha8}"


def _build_filedict(
    *,
    model,
    step,
    mode_stats: dict,
    skill: dict,
    diag: dict,
    c_opt: float,
    skew_cal: float,
    shape_ceiling,
    marginal_shape,
    opt_params: dict,
    dist: str,
    cv: float,
    y,
    T_opt: float,
    model_weight,
    model_calib,
    hist_gate: float,
    normalize: bool,
    strategy,
    global_mean,
    denom_col: str,
    target_normalization: str,
    posthoc_slug: str,
    posthoc_blob: dict | None,
    pit_recal_blob: dict | None,
    zinb_mode: str,
    sn_param: str,
    X,
    league: str,
    market: str,
    matrix_hash: str,
    selected_controls: dict[str, str],
    structural_strategy: str = BASE_STRUCTURAL_STRATEGY,
    algorithm_payload: dict | None = None,
    expert_models: dict[int, object] | None = None,
    mean_anchor: lgb.Booster | None = None,
    book_pull: float | None = None,
) -> dict:
    """Assemble the model pickle dict. Key order is load-bearing for byte parity."""
    trained_at = datetime.now(UTC).isoformat()
    filedict = {
        "model": model,
        "step": step,
        "stats": {
            "Accuracy": mode_stats["acc"],
            "Over Prec": mode_stats["prec"],
            "Under Prec": mode_stats["under_prec"],
            "Over%": mode_stats["over_pct"],
            "Sharpness": mode_stats["sharp"],
            "NLL": mode_stats["ll"],
        },
        "metrics": {
            "model": skill["model_metrics"],
            "book_baseline": skill["book_metrics"],
            "brier_skill_score": skill["brier_skill_score"],
            "kelly_shrinkage": skill["kelly_shrinkage"],
        },
        "diagnostics": {
            "model_weight": model_weight,
            "model_calib": model_calib,
            "brier_skill_score": skill["brier_skill_score"],
            "kelly_shrinkage": skill["kelly_shrinkage"],
            "shape_label": diag["shape_label"],
            "start_shape": diag["start_shape"],
            "model_shape": diag["model_shape"],
            "empirical_shape": diag["empirical_shape"],
            "start_mean": diag["start_mean"],
            "model_ev": diag["model_ev"],
            "mean_line": diag["mean_line"],
            "ev_minus_line": diag["ev_minus_line"],
            "result_mean": diag["result_mean"],
            "dispersion_cal": c_opt,
            "skew_cal": skew_cal,
            "median_ev_diff": diag["median_ev_diff"],
            "frac_ev_gt_line": diag["frac_ev_gt_line"],
            "over_pct_ev_gt": diag["over_pct_ev_gt"],
            "over_pct_ev_lt": diag["over_pct_ev_lt"],
            "cf_over_pct": diag["cf_over_pct"],
            "ev_meanyr_corr": diag["ev_meanyr_corr"],
            "result_meanyr_corr": diag["result_meanyr_corr"],
            "shape_ceiling": shape_ceiling,
            "marginal_shape": marginal_shape,
            "n_authentic_validation": diag["n_authentic_validation"],
            "n_blend_fit_clusters": diag["n_blend_fit_clusters"],
        },
        "params": opt_params,
        "distribution": dist,
        "cv": cv,
        "std": y.Result.std(),
        "temperature": T_opt,
        "dispersion_cal": c_opt,
        "skew_cal": skew_cal,
        "weight": model_weight,
        "r_book": None,
        "hist_gate": hist_gate,
        "shape_ceiling": shape_ceiling,
        "normalized": normalize,
        "offset_meta": (
            strategy.offset_meta(global_mean, denom_col) if strategy is not None else None
        ),
        "target_normalization": target_normalization,
        "posthoc": posthoc_slug,
        "posthoc_blob": posthoc_blob,
        "pit_recal_blob": pit_recal_blob,
        "zinb_mode": zinb_mode,
        "sn_param": sn_param,
        "is_hurdle": bool(getattr(model, "is_hurdle", False)),
        "expected_columns": list(X.columns),
        "trained_at": trained_at,
        "model_version": _model_version(
            trained_at,
            opt_params,
            dist,
            cv,
            step,
            target_normalization,
            structural_strategy=structural_strategy,
        ),
    }
    if algorithm_payload is not None:
        filedict["structural_calibration"] = algorithm_payload
    strategy_slug = structural_strategy if structural_strategy != BASE_STRUCTURAL_STRATEGY else dist
    filedict[MODEL_STRATEGY_MODEL_KEY] = build_artifact_identity(
        strategy_slug,
        league,
        market,
        selected_controls,
        algorithm_payload,
        matrix_hash=matrix_hash,
    ).as_model_blob()
    if expert_models is not None:
        filedict["expert_models"] = expert_models
    if mean_anchor is not None:
        filedict["mean_anchor"] = mean_anchor
    if book_pull is not None:
        filedict["book_pull"] = float(book_pull)
    return filedict
