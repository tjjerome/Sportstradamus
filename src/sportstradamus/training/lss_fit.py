"""Fit and predict primitives for one LightGBMLSS or hurdle model. Pure: no disk writes."""

import random

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from lightgbmlss.model import LightGBMLSS

from sportstradamus.helpers import set_model_start_values
from sportstradamus.hurdle import HurdleZINB

# LightGBM guardrails for the mixture fit: a near-dead component's rows carry ~zero
# hessian, so an unregularized Newton leaf step (-G/(H+lambda)) explodes on any leaf
# dominated by them — observed as loc heads at +-1e4 in normalized space. Floor the
# per-leaf hessian mass and the L2 term; both floors sit inside the HPO search range,
# so a searched corner is only ever tightened, never loosened.
_MIXTURE_MIN_CHILD_WEIGHT: float = 0.1
_MIXTURE_LAMBDA_L2_FLOOR: float = 1.0


# The LightGBM params that make a fit bit-reproducible; --deterministic merges them into the
# distributional fit (seed_everything) and the plain baseline's.
LGB_DETERMINISM: dict[str, bool | int] = {
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,  # multi-thread histogram reductions are not bit-reproducible
}


def seed_everything(seed: int) -> dict[str, int | bool]:
    """Pin Python/NumPy/Torch RNGs and return LightGBM determinism kwargs.

    DEBUGGING / OFFLINE-EVAL USE ONLY. Never publish a model produced while
    these knobs are active — fixed seeds + fixed hyperparameters cripple model
    quality on purpose; the point is bit-identical re-runs, not accuracy.

    Args:
        seed: RNG seed applied to ``random``, ``numpy``, and ``torch``. Also
            used as the value for all three LightGBM seed params.

    Returns:
        LightGBM training params to merge into the params dict: ``seed``,
        ``bagging_seed``, ``feature_fraction_seed`` (all == ``seed``),
        ``deterministic`` (True), ``force_row_wise`` (True), ``num_threads``
        (1 -- overrides the default 8 so histogram reductions stay bit-reproducible).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(
        True
    )  # process-global; later non-deterministic torch ops in-process will raise
    return {
        "seed": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
        **LGB_DETERMINISM,
    }


def fit_lss_model(
    dist_obj,
    dist: str,
    X_train: pd.DataFrame,
    y_train_labels: np.ndarray,
    params: dict,
    *,
    normalized: bool,
    shape_ceiling: float,
    seed: int | None = None,
    offset_mode: bool = False,
    sn_param: str = "direct",
) -> LightGBMLSS:
    """Build + train a LightGBMLSS model. Pure (no disk writes).

    When ``seed`` is not None, RNGs are pinned and LightGBM determinism kwargs
    are merged into ``params`` (DEBUG/eval only — never a production model).
    Builds its own ``lgb.Dataset`` from ``X_train``/``y_train_labels``; callers do not pre-construct one.

    Args:
        dist_obj: Distribution object (already shape-bounded by the caller).
        dist: Distribution name string (e.g. ``"NegBin"``, ``"Gamma"``).
        X_train: Training feature matrix.
        y_train_labels: Training target labels for ``lgb.Dataset``.
        params: LightGBM training params; ``opt_rounds`` is read as
            ``num_boost_round``.
        normalized: Whether start values are computed in normalized space.
        shape_ceiling: Upper bound on the distribution shape parameter.
        seed: If not None, pin RNGs and merge determinism kwargs into
            ``params`` (DEBUG/offline-eval only).
        offset_mode: SkewNormal-only — targets are an additive centered
            residual. Forwarded to ``set_model_start_values``; ignored for
            other distributions.
        sn_param: SkewNormal-only head parametrization for start-value
            seeding — ``"direct"`` or ``"centered"``. Must match
            ``dist_obj``'s parametrization; forwarded to
            ``set_model_start_values`` (no-op for other distributions).

    Returns:
        A trained ``LightGBMLSS`` model.
    """
    if seed is not None:
        params = {**params, **seed_everything(seed)}
    if dist == "Mixture":
        params = {
            **params,
            "min_child_weight": max(params.get("min_child_weight", 0.0), _MIXTURE_MIN_CHILD_WEIGHT),
            "lambda_l2": max(params.get("lambda_l2", 0.0), _MIXTURE_LAMBDA_L2_FLOOR),
        }
    dtrain = lgb.Dataset(X_train, label=y_train_labels)
    model = LightGBMLSS(dist_obj)
    set_model_start_values(
        model,
        dist,
        X_train,
        shape_ceiling=shape_ceiling,
        normalized=normalized,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )
    model.train(params, dtrain, num_boost_round=params["opt_rounds"])
    return model


def predict_lss_params(
    model: LightGBMLSS,
    dist: str,
    X: pd.DataFrame,
    *,
    normalized: bool,
    offset_mode: bool = False,
    sn_param: str = "direct",
) -> pd.DataFrame:
    """Predict raw distribution parameters for X, preserving its index.

    Safe to call on the same X that was just fit — ``set_model_start_values`` is idempotent.

    Args:
        model: A trained ``LightGBMLSS`` model.
        dist: Distribution name string.
        X: Feature matrix to predict on.
        normalized: Whether start values are computed in normalized space.
        offset_mode: SkewNormal-only — targets are an additive centered
            residual. Forwarded to ``set_model_start_values``; ignored for
            other distributions.
        sn_param: SkewNormal-only head parametrization — ``"direct"`` or
            ``"centered"``. Must match how the model was trained; the seeds
            are per-row predict-time margins, so a mismatch shifts the skew
            head. Forwarded to ``set_model_start_values``.

    Returns:
        DataFrame of raw predicted distribution parameters, indexed like ``X``.
    """
    set_model_start_values(
        model, dist, X, normalized=normalized, offset_mode=offset_mode, sn_param=sn_param
    )
    preds = model.predict(X, pred_type="parameters")
    preds.index = X.index
    return preds


def fit_predict_params(
    dist_obj,
    dist: str,
    X_train: pd.DataFrame,
    y_train_labels: np.ndarray,
    X_predict: pd.DataFrame,
    params: dict,
    *,
    normalized: bool,
    shape_ceiling: float,
    seed: int | None = None,
    offset_mode: bool = False,
    sn_param: str = "direct",
) -> pd.DataFrame:
    """Fit one LightGBMLSS model and return raw predicted params for X_predict.

    Pure: no disk writes, no Optuna. When ``seed`` is not None, RNGs are pinned
    and LightGBM determinism kwargs are merged into ``params`` (DEBUG/eval only).

    Args:
        dist_obj: Distribution object (already shape-bounded by the caller).
        dist: Distribution name string.
        X_train: Training feature matrix.
        y_train_labels: Training target labels for ``lgb.Dataset``.
        X_predict: Feature matrix to predict on after fitting.
        params: LightGBM training params; ``opt_rounds`` is read as
            ``num_boost_round``.
        normalized: Whether start values are computed in normalized space.
        shape_ceiling: Upper bound on the distribution shape parameter.
        seed: If not None, pin RNGs and merge determinism kwargs into
            ``params`` (DEBUG/offline-eval only).
        offset_mode: SkewNormal-only — targets are an additive centered
            residual. Forwarded to ``set_model_start_values``; ignored for
            other distributions.
        sn_param: SkewNormal-only head parametrization — ``"direct"`` or
            ``"centered"``. Forwarded to both the fit and predict seeding.

    Returns:
        DataFrame of raw predicted distribution parameters for ``X_predict``.
    """
    model = fit_lss_model(
        dist_obj,
        dist,
        X_train,
        y_train_labels,
        params,
        normalized=normalized,
        shape_ceiling=shape_ceiling,
        seed=seed,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )
    return predict_lss_params(
        model, dist, X_predict, normalized=normalized, offset_mode=offset_mode, sn_param=sn_param
    )


def fit_hurdle_model(
    X_train: pd.DataFrame,
    y_train_labels: np.ndarray,
    params: dict,
    *,
    shape_ceiling: float | None = None,
    seed: int | None = None,
) -> HurdleZINB:
    """Build + train a HurdleZINB model. Pure (no disk writes).

    Parallel to ``fit_lss_model`` for the ZINB-hurdle path. When ``seed`` is
    not None, ``HurdleZINB.fit`` pins RNGs internally — caller doesn't merge
    determinism kwargs into ``params``.

    Args:
        X_train: Training feature matrix.
        y_train_labels: Training target labels (may contain zeros).
        params: LightGBM training params; ``opt_rounds`` is read as
            ``num_boost_round``.
        shape_ceiling: Upper bound on NegBin ``total_count`` shape.
        seed: If not None, pin RNGs for bit-reproducible training (DEBUG /
            offline-eval only).

    Returns:
        A trained ``HurdleZINB``.
    """
    rounds = int(params["opt_rounds"])
    model = HurdleZINB()
    model.fit(
        X_train, y_train_labels, hp=params, rounds=rounds, shape_ceiling=shape_ceiling, seed=seed
    )
    return model


def predict_hurdle_params(model: HurdleZINB, X: pd.DataFrame) -> pd.DataFrame:
    """Predict ZINB-compatible parameters from a HurdleZINB, preserving index.

    Args:
        model: A fitted ``HurdleZINB``.
        X: Feature matrix to predict on.

    Returns:
        DataFrame with columns ``["total_count", "probs", "gate"]``,
        indexed like ``X``.
    """
    preds = model.predict(X, pred_type="parameters")
    preds.index = X.index
    return preds


def fit_predict_hurdle_params(
    X_train: pd.DataFrame,
    y_train_labels: np.ndarray,
    X_predict: pd.DataFrame,
    params: dict,
    *,
    shape_ceiling: float | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Fit one HurdleZINB and return its predicted params for X_predict.

    Convenience wrapper mirroring ``fit_predict_params`` for the hurdle path.

    Args:
        X_train: Training feature matrix.
        y_train_labels: Training target labels.
        X_predict: Feature matrix to predict on after fitting.
        params: LightGBM training params; ``opt_rounds`` is read as rounds.
        shape_ceiling: Upper bound on NegBin ``total_count`` shape.
        seed: If not None, pin RNGs (DEBUG/eval only).

    Returns:
        DataFrame of predicted distribution parameters for ``X_predict``.
    """
    model = fit_hurdle_model(
        X_train,
        y_train_labels,
        params,
        shape_ceiling=shape_ceiling,
        seed=seed,
    )
    return predict_hurdle_params(model, X_predict)
