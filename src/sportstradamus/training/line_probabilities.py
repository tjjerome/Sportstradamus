"""Over/under probabilities at each row's posted line, and the temperature fit on them."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from sportstradamus.helpers import apply_cdf_recal, apply_temperature, get_odds
from sportstradamus.helpers.distributions import LOGIT_CLIP_EPS
from sportstradamus.training.labels import over_label


def _build_y_proba_raw(B_test, decoded: dict, dist: str, step) -> np.ndarray:
    """Compute the pre-blend, pre-calibration test probabilities (Nx2)."""
    line = B_test["Line"].to_numpy()
    ev = decoded["ev"]
    gate_test = decoded["gate_test"]
    if dist == "SkewNormal":
        under = get_odds(
            line,
            ev,
            "SkewNormal",
            sigma=decoded["sn_sigma_test"],
            skew_alpha=decoded["sn_alpha_test"],
            step=step,
            gate=gate_test,
        )
    elif dist == "Mixture":
        under = get_odds(line, ev, dist, mix=decoded["mix_test"])
    elif dist in ("NegBin", "ZINB"):
        under = get_odds(line, ev, dist, r=decoded["r"], gate=gate_test)
    elif dist == "DPO":
        under = get_odds(line, ev, dist, phi=decoded["phi"])
    else:
        under = get_odds(line, ev, dist, alpha=decoded["alpha"], step=step, gate=gate_test)
    under = np.clip(under, 0, 1)
    return np.array([under, 1 - under]).transpose()


def _brier_temperature_loss(T: float, val_logits: np.ndarray, y_class_val: np.ndarray) -> float:
    """Brier score at temperature ``T``, deliberately with no penalty toward ``T = 1``.

    A fixed-weight penalty stops the fit short of the Brier minimum at every row count
    (docs/archive/researcher_temperature_ridge.md).
    """
    cal = expit(val_logits / T)
    return np.mean((cal - y_class_val) ** 2)


def _step_compute_test_probabilities(
    fused: dict,
    calibrated: dict,
    splits: dict,
    decoded: dict,
    dist: str,
    step,
) -> np.ndarray:
    """Compute ``y_proba_no_filt`` (Nx2) for the test set after dispersion calibration.

    Columns are ``[P(under), P(over)]``, before temperature scaling. SkewNormal and the Gamma
    families pass the cell's ``step`` so an integer-line push is priced under the same bin
    width ``model_prob`` serves.
    """
    line = splits["B_test"]["Line"].to_numpy()
    weighted_mean = fused["weighted_mean"]
    if dist == "SkewNormal":
        under = get_odds(
            line,
            weighted_mean,
            "SkewNormal",
            sigma=calibrated["sn_sigma_blend_test"],
            skew_alpha=calibrated["sn_alpha_blend_test"],
            step=step,
            gate=fused["gate_blend_test"],
        )
    elif dist == "Mixture":
        under = get_odds(
            line,
            weighted_mean,
            dist,
            mix=calibrated["mix_blend_test"],
        )
    elif dist in ("NegBin", "ZINB"):
        under = get_odds(
            line,
            weighted_mean,
            dist,
            r=calibrated["r_test"],
            gate=fused["gate_blend_test"],
        )
    elif dist == "DPO":
        under = get_odds(line, weighted_mean, dist, phi=calibrated["phi_test"])
    else:
        under = get_odds(
            line,
            weighted_mean,
            dist,
            alpha=calibrated["alpha_blend"],
            step=step,
            gate=fused["gate_blend_test"],
        )
    # §6.1 Rung C: serve the recalibrated CDF F*=g∘F, so the persisted over-prob (Gate 1/5)
    # matches what model_prob serves. Identity (no copy) for a cell without a map.
    under = apply_cdf_recal(calibrated.get("pit_recal_blob"), under)
    return np.array([under, 1 - under]).transpose()


# Search interval for the temperature T in expit(logit(p) / T). T >= 1 can only flatten an
# over-probability toward 0.5, never sharpen it.
_TEMPERATURE_BOUNDS: tuple[float, float] = (1.0, 10.0)


def _step_calibrate_temperature(
    fused: dict,
    calibrated: dict,
    splits: dict,
    decoded: dict,
    dist: str,
    step,
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Fit temperature ``T_opt`` on the validation split.

    Returns:
        ``(T_opt, val_calibrated, model_calib, y_class_val)``: ``T_opt`` within
        ``_TEMPERATURE_BOUNDS``, the temperature-scaled over-probability of each validation
        row, ``model_calib`` = 1 - Brier of those, and the push-aware over labels (a push is
        0.5) the Brier is scored against.
    """
    B_validation = splits["B_validation"]
    y_class_val = over_label(splits["y_validation"]["Result"], B_validation["Line"])
    line = B_validation["Line"].to_numpy()

    if dist == "SkewNormal":
        val_raw_under = get_odds(
            line,
            calibrated["val_weighted_mean_val"],
            "SkewNormal",
            sigma=calibrated["sn_sigma_blend_val"],
            skew_alpha=calibrated["sn_alpha_blend_val"],
            step=step,
            gate=fused["gate_blend_val"],
        )
    elif dist == "Mixture":
        val_raw_under = get_odds(
            line,
            calibrated["val_weighted_mean_val"],
            dist,
            mix=calibrated["mix_blend_val"],
        )
    else:
        _r_val = calibrated["r_blend_val"] if dist in ("NegBin", "ZINB") else None
        _alpha_val = calibrated["alpha_blend_val"] if dist in ("Gamma", "ZAGamma") else None
        _gate_val = fused["gate_blend_val"] if dist in ("ZINB", "ZAGamma") else None
        _phi_val = calibrated["phi_blend_val"] if dist == "DPO" else None
        val_raw_under = get_odds(
            line,
            calibrated["val_weighted_mean"],
            dist,
            alpha=_alpha_val,
            step=step,
            r=_r_val,
            gate=_gate_val,
            phi=_phi_val,
        )
    # §6.1 Rung C: temperature calibrates the SERVED over-prob, so fit it on the warped CDF.
    val_raw_under = apply_cdf_recal(calibrated.get("pit_recal_blob"), val_raw_under)
    val_raw_over_clipped = np.clip(1 - val_raw_under, LOGIT_CLIP_EPS, 1 - LOGIT_CLIP_EPS)
    val_logits = logit(val_raw_over_clipped)
    T_opt = minimize_scalar(
        lambda T: _brier_temperature_loss(T, val_logits, y_class_val),
        bounds=_TEMPERATURE_BOUNDS,
        method="bounded",
    ).x
    val_calibrated = apply_temperature(1 - val_raw_under, T_opt)
    model_calib = 1 - np.mean((val_calibrated - y_class_val) ** 2)
    return T_opt, val_calibrated, model_calib, y_class_val
