"""Dispersion calibration of the fused predictive: one scalar per family, fit on validation."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from sportstradamus.helpers import (
    dp_crps,
    gamma_crps,
    get_logger,
    negbin_crps,
    skewnormal_loc_from_mean,
)
from sportstradamus.helpers.distributions import _DP_PHI_CEILING, _dp_mu_from_mean
from sportstradamus.training import posthoc
from sportstradamus.training.decode import _scale_mixture
from sportstradamus.training.gate_shape import _randomized_pit_draws, _randomized_pit_ks
from sportstradamus.training.ship_config import TARGET_NORM_NONE
from sportstradamus.training.skewnorm_dispersion import (
    _DISPERSION_C_BOUNDS,
    fit_skewnorm_dispersion_skew,
)

logger = get_logger(__name__)

# Every family's scalar fit searches the SkewNormal range; a shape ceiling can only lower the cap.
_C_FLOOR, _C_CAP = _DISPERSION_C_BOUNDS
# Weight of the log(c)² brake both count objectives add, so a flat objective cannot drive
# ``c`` to an extreme.
_LOG_C_PENALTY: float = 0.01


def _dispersion_crps_loss(
    c: float,
    *,
    dist: str,
    y_val_arr: np.ndarray,
    val_weighted_mean: np.ndarray,
    gate_blend_val: np.ndarray | None,
    r_blend_val: np.ndarray | None = None,
    alpha_blend_val: np.ndarray | None = None,
    phi_blend_val: np.ndarray | None = None,
) -> float:
    """CRPS-style dispersion calibration loss for a single scaling factor ``c``.

    Pure: no closures over module state. Used by ``minimize_scalar`` inside
    ``_step_calibrate_dispersion``.

    Args:
        c: Multiplicative scale on the model shape (NegBin r, Gamma α, DPO φ —
            var = μ/φ, so c > 1 narrows the predictive, same direction as r·c).
        dist: Distribution name.
        y_val_arr: Validation outcomes (1-D).
        val_weighted_mean: Per-row blended mean on the validation split.
        gate_blend_val: Per-row gate when ZI; None otherwise.
        r_blend_val: NegBin/ZINB ``r`` per row; None for other families.
        alpha_blend_val: Gamma α per row; None for other families.
        phi_blend_val: DPO φ per row; None for other families.

    Returns:
        CRPS + log-c² regularization.
    """
    if dist == "DPO":
        phi_cal = phi_blend_val * c
        # dp_crps takes the natural (mu, phi) — re-invert mu at each c so the
        # served mean is held fixed while only the dispersion moves.
        crps = dp_crps(y_val_arr, _dp_mu_from_mean(val_weighted_mean, phi_cal), phi_cal)
    elif dist in ("NegBin", "ZINB"):
        r_cal = r_blend_val * c
        p_cal = r_cal / (r_cal + val_weighted_mean)
        crps = negbin_crps(y_val_arr, r_cal, p_cal, gate=gate_blend_val)
    else:
        alpha_cal = alpha_blend_val * c
        scale_cal = val_weighted_mean / alpha_cal
        crps = gamma_crps(y_val_arr, alpha_cal, scale_cal, gate=gate_blend_val)
    reg = _LOG_C_PENALTY * np.log(c) ** 2
    return np.mean(crps) + reg


def _count_pit_frame(
    dist: str,
    c: float,
    val_weighted_mean: np.ndarray,
    gate_blend_val: np.ndarray | None,
    r_blend_val: np.ndarray | None = None,
    alpha_blend_val: np.ndarray | None = None,
    phi_blend_val: np.ndarray | None = None,
) -> pd.DataFrame:
    """Scorecard param frame of the count/gamma predictive at dispersion scale ``c``.

    Shared by the dispersion fit's KS objective and the Lever-1 per-trial evaluator: the
    mean is held fixed while the family shape (NegBin ``r``, Gamma ``alpha``, DPO ``phi``)
    scales by ``c``.
    """
    if dist == "DPO":
        phi_cal = phi_blend_val * c
        # DP_MU/DP_PHI is the scorecard's DPO param-frame contract; natural mu is
        # re-inverted at each c so the served mean stays fixed (like NB_P below).
        params = pd.DataFrame(
            {"DP_MU": _dp_mu_from_mean(val_weighted_mean, phi_cal), "DP_PHI": phi_cal}
        )
    elif dist in ("NegBin", "ZINB"):
        r_cal = r_blend_val * c
        # `_pred_cdf_pmf` reads NB_P as the failure prob (scipy success = 1 − NB_P), so the
        # served mean is r·NB_P/(1−NB_P); hold it at val_weighted_mean ⇒ NB_P = mean/(r+mean).
        # (The CRPS path's `p_cal = r/(r+mean)` is `negbin_crps`'s reciprocal convention.)
        nb_p = val_weighted_mean / (r_cal + val_weighted_mean)
        params = pd.DataFrame({"R": r_cal, "NB_P": nb_p})
    else:
        params = pd.DataFrame({"Alpha": alpha_blend_val * c, "EV": val_weighted_mean})
    if gate_blend_val is not None:
        params["Gate"] = gate_blend_val
    return params


def _dispersion_pit_ks_loss(
    c: float,
    *,
    dist: str,
    y_val_arr: np.ndarray,
    val_weighted_mean: np.ndarray,
    gate_blend_val: np.ndarray | None,
    r_blend_val: np.ndarray | None = None,
    alpha_blend_val: np.ndarray | None = None,
    phi_blend_val: np.ndarray | None = None,
) -> float:
    """Gate-4 randomized-PIT KS dispersion loss for one count-branch scale ``c`` (Lever 2).

    The PIT-KS counterpart of :func:`_dispersion_crps_loss`: it minimizes the exact statistic
    Gate 4 scores instead of CRPS, mirroring the SkewNormal branch (which already fits its
    scale on the served PIT-KS). The same ``_LOG_C_PENALTY·log(c)²`` brake as the CRPS path keeps a
    flat objective from driving ``c`` to an extreme (research brief open-question 2 guard).
    """
    params = _count_pit_frame(
        dist, c, val_weighted_mean, gate_blend_val, r_blend_val, alpha_blend_val, phi_blend_val
    )
    ks = _randomized_pit_ks(params, dist, y_val_arr, strategy=TARGET_NORM_NONE)
    reg = _LOG_C_PENALTY * np.log(c) ** 2
    return ks + reg


def _blended_val_pit(fused: dict, y_val: np.ndarray) -> np.ndarray:
    """Per-row served PIT ``F(y)`` of the RAW blended SkewNormal validation predictive.

    The Rung C fit input: builds the same served-space df as :func:`_served_sn_pit_ks`
    (so the map is fit on the exact predictive Gate 4 scores) and averages the
    randomized-PIT draws to one value per row (a single ``F(y)`` for the continuous head).
    """
    mean = fused["weighted_mean_val"]
    scale = fused["sn_sigma_blend_val"]
    alpha = fused["sn_alpha_blend_val"]
    params = pd.DataFrame(
        {
            "SN_Loc": skewnormal_loc_from_mean(mean, scale, alpha),
            "SN_Scale": scale,
            "SN_Alpha": alpha,
        }
    )
    if fused.get("gate_blend_val") is not None:
        params["Gate"] = fused["gate_blend_val"]
    # A gated continuous head has a genuine atom at zero. Averaging randomized draws
    # would collapse that jump back to a non-uniform mid-PIT. Preserve a draw-by-row
    # matrix so Rung C can keep every row's draws together in cross-validation.
    draws = _randomized_pit_draws(params, "SkewNormal", y_val, strategy=TARGET_NORM_NONE)
    return draws[0] if len(draws) == 1 else np.stack(draws)


def _mixture_pit_frame(mix: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "MIX_Loc1": mix["loc1"],
            "MIX_Scale1": mix["scale1"],
            "MIX_Loc2": mix["loc2"],
            "MIX_Scale2": mix["scale2"],
            "MIX_W1": mix["w1"],
        }
    )


def _calibrate_mixture_dispersion(out: dict, fused: dict, y_val_arr: np.ndarray) -> dict:
    """Mixture scalar dispersion fit: hold both locs, scale both component scales by ``c``.

    Objective is the served Gate-4 randomized-PIT KS of the blended validation
    predictive — the mixture has no closed-form CRPS, and g4 is the gate the family
    exists to clear. One shared ``c`` preserves the fitted component structure
    (separation and weights); per-component scaling would let the optimizer trade
    tail mass between modes and undo the mixture fit.
    """
    mix_val = fused["mix_blend_val"]

    def _served_pit_ks(c: float) -> float:
        return _randomized_pit_ks(
            _mixture_pit_frame(_scale_mixture(mix_val, c)),
            "Mixture",
            y_val_arr,
            strategy=TARGET_NORM_NONE,
        )

    disp_result = minimize_scalar(_served_pit_ks, bounds=_DISPERSION_C_BOUNDS, method="bounded")
    c_opt = disp_result.x
    out["c_opt"] = c_opt
    out["mix_blend_test"] = _scale_mixture(fused["mix_blend_test"], c_opt)
    out["mix_blend_val"] = _scale_mixture(mix_val, c_opt)
    out["val_weighted_mean_val"] = fused["weighted_mean_val"]
    return out


def _calibrate_dpo_dispersion(
    out: dict, fused: dict, y_val_arr: np.ndarray, count_dispersion_objective: str
) -> dict:
    """DPO scalar dispersion fit: hold the blended mean, scale ``phi`` by ``c``.

    Same objective pair (CRPS / Gate-4 PIT-KS) as the NB/Gamma branch; ``c > 1``
    NARROWS the predictive (var = μ/φ), the same direction as NegBin ``r·c``. The
    bracket caps ``c`` so the scaled ``phi`` stays inside the family's hard
    ceiling (``phi_max·c ≤ _DP_PHI_CEILING``) — the NB shape_ceiling does not apply.
    """
    phi_blend_val = fused["phi_blend_val"]
    val_weighted_mean = fused["weighted_mean_val"]
    upper_bound = min(_C_CAP, _DP_PHI_CEILING / float(np.max(phi_blend_val)))
    disp_loss = (
        _dispersion_pit_ks_loss if count_dispersion_objective == "pit_ks" else _dispersion_crps_loss
    )
    disp_result = minimize_scalar(
        lambda c: disp_loss(
            c,
            dist="DPO",
            y_val_arr=y_val_arr,
            val_weighted_mean=val_weighted_mean,
            gate_blend_val=None,
            phi_blend_val=phi_blend_val,
        ),
        bounds=(_C_FLOOR, upper_bound),
        method="bounded",
    )
    c_opt = disp_result.x
    out["c_opt"] = c_opt
    out["phi_test"] = fused["phi_test"] * c_opt
    out["phi_blend_val"] = phi_blend_val * c_opt
    out["val_weighted_mean"] = val_weighted_mean
    return out


def _calibrate_count_dispersion(
    out: dict,
    fused: dict,
    dist: str,
    y_val_arr: np.ndarray,
    shape_ceiling,
    count_dispersion_objective: str,
) -> dict:
    """NegBin/ZINB/Gamma scalar dispersion fit: scale ``r``/``alpha`` by ``c``."""
    r_blend_val = fused["r_blend_val"]
    alpha_blend_val = fused["alpha_blend_val"]
    gate_blend_val = fused["gate_blend_val"]
    val_weighted_mean = fused["weighted_mean_val"]

    mean_shape = np.mean(r_blend_val) if dist in ("NegBin", "ZINB") else np.mean(alpha_blend_val)
    max_c = shape_ceiling / mean_shape if mean_shape > 0 else _C_CAP
    upper_bound = min(_C_CAP, max_c)

    # Lever 2: minimize the served Gate-4 PIT-KS instead of CRPS when opted in. Same
    # signature, so the objective is a drop-in swap; default keeps the CRPS production path.
    disp_loss = (
        _dispersion_pit_ks_loss if count_dispersion_objective == "pit_ks" else _dispersion_crps_loss
    )
    disp_result = minimize_scalar(
        lambda c: disp_loss(
            c,
            dist=dist,
            y_val_arr=y_val_arr,
            val_weighted_mean=val_weighted_mean,
            gate_blend_val=gate_blend_val,
            r_blend_val=r_blend_val,
            alpha_blend_val=alpha_blend_val,
        ),
        bounds=(_C_FLOOR, upper_bound),
        method="bounded",
    )
    c_opt = disp_result.x

    if dist in ("NegBin", "ZINB"):
        out["r_test"] = fused["r_test"] * c_opt
        out["r_blend_val"] = r_blend_val * c_opt
    else:
        out["alpha_blend"] = fused["alpha_blend"] * c_opt
        out["alpha_blend_val"] = alpha_blend_val * c_opt
        out["beta_blend_val"] = (alpha_blend_val * c_opt) / val_weighted_mean
    out["c_opt"] = c_opt
    out["val_weighted_mean"] = val_weighted_mean
    return out


def _step_calibrate_dispersion(
    decoded: dict,
    fused: dict,
    splits: dict,
    dist: str,
    cv: float,
    hist_gate: float,
    shape_ceiling,
    model_weight,
    *,
    count_dispersion_objective: str = "crps",
    posthoc_slug: str = "none",
) -> dict:
    """Fit dispersion scaling factor ``c_opt`` and apply it to blended params.

    Pure: returns a new dict with updated ``r_test``, ``r_blend_val``,
    ``alpha_blend``, ``alpha_blend_val``, ``beta_blend_val``, ``c_opt``,
    ``val_weighted_mean`` (count branch) or ``sn_sigma_blend_test`` (= blended
    test sigma × ``c_opt``), ``skew_cal`` + ``sn_alpha_blend_{test,val}`` (= blended
    alpha + ``skew_cal``) + ``val_weighted_mean_val`` (SkewNormal). The SkewNormal
    branch fits ``(c_opt, skew_cal)`` jointly (Lever 1 scale + Lever 4a additive skew
    shift) to minimize the Gate-4 randomized-PIT KS of the served (blended) predictive;
    ``skew_cal = 0`` recovers pure scale calibration. The count branch minimizes CRPS.
    Hurdle ZINB participates via the NegBin branch — gate passed through as ``gate_blend_val``.
    DPO scales the blended ``phi_test``/``phi_blend_val`` instead (mean held fixed).
    """
    y_val_arr = splits["y_validation"]["Result"].to_numpy()

    out = {
        "c_opt": 1.0,
        "skew_cal": 0.0,
        "r_test": fused["r_test"],
        "r_blend_val": fused["r_blend_val"],
        "alpha_blend": fused["alpha_blend"],
        "alpha_blend_val": fused["alpha_blend_val"],
        "beta_blend_val": fused["beta_blend_val"],
        "phi_test": fused["phi_test"],
        "phi_blend_val": fused["phi_blend_val"],
        "sn_sigma_blend_test": fused["sn_sigma_blend_test"],
        "sn_sigma_blend_val": fused["sn_sigma_blend_val"],
        "sn_alpha_blend_test": fused["sn_alpha_blend_test"],
        "sn_alpha_blend_val": fused["sn_alpha_blend_val"],
        "mix_blend_test": fused["mix_blend_test"],
        "mix_blend_val": fused["mix_blend_val"],
        "val_weighted_mean": None,
        "val_weighted_mean_val": None,
        "pit_recal_blob": None,
    }

    # §6.1 Rung C (posthoc CDF_STAGE) replaces the scalar (c, skew_cal): serve the RAW
    # blended params (c=1, s=0, already in `out`) and recalibrate the whole CDF via a
    # monotone PIT map fit — cross-fit lambda — on the validation PIT. Count families keep
    # the scalar (their port is deferred, plan §Out of scope), so the slug never breaks them.
    if posthoc_slug in posthoc.CDF_STAGE and dist == "SkewNormal":
        # The scalar (c, skew) is bypassed, but the temperature + test-prob steps still read
        # the served val mean off this dict — the raw sigma/alpha are already set above.
        out["val_weighted_mean_val"] = fused["weighted_mean_val"]
        blob, cv_ks = posthoc.select_pit_recal(_blended_val_pit(fused, y_val_arr))
        out["pit_recal_blob"] = blob
        if blob is not None:
            logger.info("Rung C: lambda=%.2f cross-fit pit_ks=%.4f", blob["lam"], cv_ks)
        return out

    if dist == "SkewNormal":
        # Fit c (Lever 1, scale) and s (Lever 4a, additive skew shift) jointly against the
        # served (blended) predictive — the exact thing inference prices and Gate 4 scores:
        # mean held fixed at the blended val mean, scale scaled by c, shape shifted by s.
        # Reuses the gate's own randomized-PIT KS (no PIT-math dup); s = 0 ⇒ pure Lever 1.
        c_opt, s_opt = fit_skewnorm_dispersion_skew(
            fused["weighted_mean_val"],
            fused["sn_sigma_blend_val"],
            fused["sn_alpha_blend_val"],
            y_val_arr,
            gate=fused["gate_blend_val"],
        )
        out["c_opt"] = c_opt
        out["skew_cal"] = s_opt
        out["sn_sigma_blend_test"] = fused["sn_sigma_blend_test"] * c_opt
        out["sn_sigma_blend_val"] = fused["sn_sigma_blend_val"] * c_opt
        out["sn_alpha_blend_test"] = fused["sn_alpha_blend_test"] + s_opt
        out["sn_alpha_blend_val"] = fused["sn_alpha_blend_val"] + s_opt
        out["val_weighted_mean_val"] = fused["weighted_mean_val"]
        return out

    if dist == "Mixture":
        return _calibrate_mixture_dispersion(out, fused, y_val_arr)

    if dist == "DPO":
        return _calibrate_dpo_dispersion(out, fused, y_val_arr, count_dispersion_objective)
    return _calibrate_count_dispersion(
        out, fused, dist, y_val_arr, shape_ceiling, count_dispersion_objective
    )
