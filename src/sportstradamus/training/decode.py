"""Decode a model's raw distribution parameters into served-space values.

Also the decoded-mixture arithmetic (moments, shift, scale) the fusion, dispersion and
diagnostic steps share.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from sportstradamus.helpers.distributions import DecodedParams
from sportstradamus.training import baselines
from sportstradamus.training.ship_config import TARGET_NORM_NONE


def _mixture_moments(w1, loc1, scale1, loc2, scale2):
    """Mean and sd of a 2-component Gaussian mixture (same-length arrays)."""
    mean = w1 * loc1 + (1 - w1) * loc2
    second = w1 * (scale1**2 + loc1**2) + (1 - w1) * (scale2**2 + loc2**2)
    return mean, np.sqrt(np.clip(second - mean**2, 1e-12, None))


def _decode_mixture_frame(prob_params, X, strategy, global_mean, denom_col) -> dict:
    """Decode raw Mixture params to EV-space ``{w1, loc1, scale1, loc2, scale2}``.

    Both component locations/scales run through the same strategy registry decode
    the SkewNormal branch uses, so the mixture is expressed in the space the
    gates and the betting path price.
    """
    return {
        "w1": prob_params["mix_prob_1"].to_numpy(dtype=float),
        "loc1": strategy.decode_loc(
            prob_params["loc_1"].to_numpy(dtype=float), X, global_mean, denom_col
        ),
        "scale1": strategy.decode_scale(prob_params["scale_1"].to_numpy(dtype=float), X, denom_col),
        "loc2": strategy.decode_loc(
            prob_params["loc_2"].to_numpy(dtype=float), X, global_mean, denom_col
        ),
        "scale2": strategy.decode_scale(prob_params["scale_2"].to_numpy(dtype=float), X, denom_col),
    }


def _shift_mixture(mix: dict, shift: np.ndarray) -> dict:
    """Location-shift a decoded mixture dict (blend moves the mean, shape stays)."""
    return {**mix, "loc1": mix["loc1"] + shift, "loc2": mix["loc2"] + shift}


def _scale_mixture(mix: dict, c: float) -> dict:
    """Dispersion-calibrate a decoded mixture dict (both component scales by ``c``)."""
    return {**mix, "scale1": mix["scale1"] * c, "scale2": mix["scale2"] * c}


def _step_decode_predictions(
    prob_params: pd.DataFrame,
    prob_params_validation: pd.DataFrame,
    X_test,
    X_validation,
    dist: str,
    strategy,
    global_mean: float,
    denom_col: str,
    hist_gate: float,
    mean_anchor: lgb.Booster | None,
) -> dict:
    """Decode raw distribution parameters to per-row EVs and shape vectors.

    Every family but Mixture decodes through :func:`baselines.decode_model_params`, the
    decode serving runs, with the normalization the pickle persists — so the mean and shape
    the calibration chain fits on are the ones the cell is priced with, re-centred on
    ``mean_anchor`` when the cell trains with one. Mixture decodes its two components here.

    Returns:
        Dict with: ``ev``, ``ev_validation``, ``gate_test``, ``gate_validation``,
        ``sn_sigma_test``, ``sn_sigma_val``, ``sn_alpha_test``, ``sn_alpha_val``,
        ``r``, ``r_validation``, ``phi``, ``phi_validation``, ``alpha``,
        ``alpha_validation``, ``mix_test``, ``mix_val``. Fields the family lacks are None.
    """
    if dist == "Mixture":
        mix_test = _decode_mixture_frame(prob_params, X_test, strategy, global_mean, denom_col)
        mix_val = _decode_mixture_frame(
            prob_params_validation, X_validation, strategy, global_mean, denom_col
        )
        decoded_test = DecodedParams(ev=_mixture_moments(**mix_test)[0])
        decoded_val = DecodedParams(ev=_mixture_moments(**mix_val)[0])
    else:
        mix_test = mix_val = None
        offset_meta = None if strategy is None else strategy.offset_meta(global_mean, denom_col)
        settings = {
            "hist_gate": hist_gate,
            "offset_meta": offset_meta,
            "target_normalization": TARGET_NORM_NONE if strategy is None else strategy.slug,
            "mean_anchor": mean_anchor,
        }
        decoded_test = baselines.decode_model_params(prob_params, dist, X_test, **settings)
        decoded_val = baselines.decode_model_params(
            prob_params_validation, dist, X_validation, **settings
        )
    return {
        "ev": decoded_test.ev,
        "ev_validation": decoded_val.ev,
        "gate_test": decoded_test.gate,
        "gate_validation": decoded_val.gate,
        "sn_sigma_test": decoded_test.sigma,
        "sn_sigma_val": decoded_val.sigma,
        "sn_alpha_test": decoded_test.skew,
        "sn_alpha_val": decoded_val.skew,
        "r": decoded_test.r,
        "r_validation": decoded_val.r,
        "phi": decoded_test.phi,
        "phi_validation": decoded_val.phi,
        "alpha": decoded_test.alpha,
        "alpha_validation": decoded_val.alpha,
        "mix_test": mix_test,
        "mix_val": mix_val,
    }
