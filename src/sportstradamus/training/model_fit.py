"""Build a market's LightGBMLSS model, fit it and predict every split."""

import numpy as np
import pandas as pd
from lightgbmlss.model import LightGBMLSS

from sportstradamus.helpers import set_model_start_values
from sportstradamus.training.hyperparams import _BoundedResponseFn
from sportstradamus.training.lss_fit import (
    fit_hurdle_model,
    fit_lss_model,
    predict_hurdle_params,
    predict_lss_params,
)
from sportstradamus.training.structural_strategies import AFFINE_EXPERT_EXPERIMENTS

# Fixed RNG seed for --deterministic runs (debug/eval only).
DETERMINISTIC_SEED = 1234


def _step_build_lss_model(
    dist: str,
    dist_obj,
    X_train,
    shape_ceiling,
    *,
    normalize: bool,
    offset_mode: bool,
    use_hurdle: bool,
    sn_param: str,
):
    """Apply the bounded shape response and build an unfit LightGBMLSS model.

    Returns ``None`` for the hurdle path (the model is built+fit later by
    ``fit_hurdle_model``).
    """
    if use_hurdle:
        return None
    # Bound shape response function (safety net) — hurdle applies it internally.
    if dist in ("NegBin", "ZINB"):
        dist_obj.param_dict["total_count"] = _BoundedResponseFn(
            dist_obj.param_dict["total_count"], shape_ceiling
        )
    elif dist in ("Gamma", "ZAGamma"):
        dist_obj.param_dict["concentration"] = _BoundedResponseFn(
            dist_obj.param_dict["concentration"], shape_ceiling
        )

    model = LightGBMLSS(dist_obj)
    set_model_start_values(
        model,
        dist,
        X_train,
        shape_ceiling=shape_ceiling,
        normalized=normalize,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )
    return model


def _step_fit_model(
    dist: str,
    dist_obj,
    X_train,
    y_train_labels,
    opt_params: dict,
    *,
    use_hurdle: bool,
    normalize: bool,
    offset_mode: bool,
    shape_ceiling,
    deterministic: bool,
    sn_param: str,
):
    """Dispatch ``fit_hurdle_model`` vs ``fit_lss_model`` based on ``use_hurdle``."""
    seed = DETERMINISTIC_SEED if deterministic else None
    if use_hurdle:
        return fit_hurdle_model(
            X_train, y_train_labels, opt_params, shape_ceiling=shape_ceiling, seed=seed
        )
    return fit_lss_model(
        dist_obj,
        dist,
        X_train,
        y_train_labels,
        opt_params,
        normalized=normalize,
        shape_ceiling=shape_ceiling,
        seed=seed,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )


def _kill_experiment_context(context: dict, splits: dict, reason: str) -> dict:
    """Mark a research candidate killed and route every split to its pooled fallback."""
    return {
        **context,
        "status": "killed_fallback",
        "kill_reason": reason,
        "routes": {
            split: pd.Series(
                "pooled_fallback",
                index=splits[f"X_{split}"].index,
                dtype="object",
            )
            for split in ("train", "validation", "test")
        },
    }


def _step_fit_affine_experts(
    context: dict,
    *,
    dist: str,
    dist_obj,
    splits: dict,
    opt_params: dict,
    use_hurdle: bool,
    normalize: bool,
    offset_mode: bool,
    shape_ceiling,
    deterministic: bool,
    sn_param: str,
) -> tuple[dict[int, object], dict]:
    """Fit one expert per discovered position with the pooled columns, labels, and params."""
    if context["status"] != "active":
        return {}, context

    X_train = splits["X_train"]
    positions = pd.to_numeric(X_train["Player position"], errors="coerce")
    y_train_labels = np.asarray(splits["y_train_labels"])
    expert_models: dict[int, object] = {}
    for code in context["experts"]:
        mask = positions.eq(code).to_numpy()
        if not mask.any():
            return {}, _kill_experiment_context(
                context,
                splits,
                f"missing eligible train rows for position code {code}",
            )
        expert_models[code] = _step_fit_model(
            dist,
            dist_obj,
            X_train.loc[positions.eq(code)],
            y_train_labels[mask],
            opt_params,
            use_hurdle=use_hurdle,
            normalize=normalize,
            offset_mode=offset_mode,
            shape_ceiling=shape_ceiling,
            deterministic=deterministic,
            sn_param=sn_param,
        )
        if expert_models[code] is None:
            return {}, _kill_experiment_context(
                context,
                splits,
                f"missing fitted expert for position code {code}",
            )
    return expert_models, context


def _predict_split_params(
    predict_model,
    dist: str,
    X_part: pd.DataFrame,
    *,
    normalize: bool,
    offset_mode: bool,
    sn_param: str,
) -> pd.DataFrame:
    """Raw distribution params for one split, routing hurdle vs LSS heads."""
    if getattr(predict_model, "is_hurdle", False):
        return predict_hurdle_params(predict_model, X_part)
    return predict_lss_params(
        predict_model,
        dist,
        X_part,
        normalized=normalize,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )


def _stitch_one_split(
    split: str,
    pooled: pd.DataFrame,
    X_part: pd.DataFrame,
    routes: pd.Series,
    experts: dict[int, object],
    labels: dict[int, str],
    dist: str,
    *,
    normalize: bool,
    offset_mode: bool,
    sn_param: str,
) -> pd.DataFrame:
    """Overlay each discovered position's expert params onto one pooled split."""
    stitched = pooled.copy()
    position = pd.to_numeric(X_part["Player position"], errors="coerce")
    eligible_fallback = position.isin(labels) & routes.eq("pooled_fallback")
    if eligible_fallback.any():
        raise ValueError(f"eligible expert fallback rows on {split}")

    for code in experts:
        eligible_index = X_part.index[position.eq(code)]
        expert_params = _predict_split_params(
            experts[code],
            dist,
            X_part.loc[eligible_index],
            normalize=normalize,
            offset_mode=offset_mode,
            sn_param=sn_param,
        )
        valid = (
            not expert_params.index.has_duplicates
            and expert_params.index.equals(eligible_index)
            and list(expert_params.columns) == list(pooled.columns)
            and np.isfinite(expert_params.to_numpy(dtype=float)).all()
        )
        if not valid:
            raise ValueError(f"invalid {labels[code]} expert parameters on {split}")
        stitched.loc[eligible_index, :] = expert_params.to_numpy()
    return stitched


def _stitch_affine_expert_params(
    pooled_params: dict[str, pd.DataFrame],
    dist: str,
    splits: dict,
    context: dict | None,
    experts: dict[int, object],
    *,
    normalize: bool,
    offset_mode: bool,
    sn_param: str,
) -> tuple[dict[str, pd.DataFrame], dict | None]:
    """Overlay each discovered position's expert params onto the pooled predictions.

    Returns ``(stitched_params, context)``. When the candidate is not an active
    affine experiment, the pooled params pass through unchanged. A missing
    expert or an invalid stitch kills the experiment and routes every split to
    its pooled fallback.
    """
    if (
        context is None
        or context.get("slug") not in AFFINE_EXPERT_EXPERIMENTS
        or context["status"] != "active"
    ):
        return pooled_params, context
    labels: dict[int, str] = context["experts"]
    if any(code not in experts for code in labels):
        return pooled_params, _kill_experiment_context(
            context,
            splits,
            "missing fitted expert for a discovered position",
        )

    try:
        stitched = {
            split: _stitch_one_split(
                split,
                pooled_params[split],
                splits[f"X_{split}"],
                context["routes"][split].reindex(splits[f"X_{split}"].index),
                experts,
                labels,
                dist,
                normalize=normalize,
                offset_mode=offset_mode,
                sn_param=sn_param,
            )
            for split in ("train", "validation", "test")
        }
    except ValueError as exc:
        return pooled_params, _kill_experiment_context(context, splits, str(exc))
    return stitched, context


def _step_predict_splits(
    model,
    dist: str,
    splits: dict,
    *,
    normalize: bool,
    offset_mode: bool,
    sn_param: str,
    expert_models: dict[int, object] | None = None,
    structural_context: dict | None = None,
) -> dict:
    """Predict raw distribution params on train/validation/test splits.

    Also sorts indices on every split + the B_* frames + replaces ``Odds == 0``
    with 0.5 in B_*. Mutates ``splits`` to keep the sorted views consistent.

    Returns:
        Dict with: ``prob_params_train``, ``prob_params_validation``, ``prob_params``.
    """
    experts = expert_models or {}
    pooled_params = {
        split: _predict_split_params(
            model,
            dist,
            splits[f"X_{split}"],
            normalize=normalize,
            offset_mode=offset_mode,
            sn_param=sn_param,
        )
        for split in ("train", "validation", "test")
    }
    stitched_params, context = _stitch_affine_expert_params(
        pooled_params,
        dist,
        splits,
        structural_context,
        experts,
        normalize=normalize,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )

    prob_params_train = stitched_params["train"]
    prob_params_validation = stitched_params["validation"]
    prob_params = stitched_params["test"]

    prob_params_train.sort_index(inplace=True)
    prob_params_train["result"] = splits["y_train"]["Result"]
    prob_params_validation.sort_index(inplace=True)
    prob_params_validation["result"] = splits["y_validation"]["Result"]
    prob_params.sort_index(inplace=True)
    prob_params["result"] = splits["y_test"]["Result"]
    for key in (
        "X_train",
        "B_train",
        "y_train",
        "X_test",
        "B_test",
        "y_test",
        "X_validation",
        "B_validation",
        "y_validation",
    ):
        splits[key].sort_index(inplace=True)
    for key in ("B_train", "B_test", "B_validation"):
        splits[key].loc[splits[key]["Odds"] == 0, "Odds"] = 0.5

    return {
        "prob_params_train": prob_params_train,
        "prob_params_validation": prob_params_validation,
        "prob_params": prob_params,
        "structural_context": context,
    }
