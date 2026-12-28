"""Fuse the model's decoded predictions with the book's.

One branch per family: fit the blend weight on the validation rows that carry book evidence,
then pool model and book on the validation and test splits.
"""

import numpy as np

from sportstradamus.helpers import GATE_PUBLISH_THRESHOLD, fused_loc
from sportstradamus.training import calibration
from sportstradamus.training.book_evidence import (
    _blend_fit_clusters,
    _blend_fit_supported,
    _split_quote_authenticity_mask,
)
from sportstradamus.training.decode import _mixture_moments, _shift_mixture


def _fuse_skewnormal(out, decoded, splits, cv, hist_gate, blending):
    """SkewNormal branch: fit model_weight, blend sigma / skew on test + validation."""
    ev = decoded["ev"]
    ev_validation = decoded["ev_validation"]
    book_ev_test = splits["B_test"]["EV"].to_numpy()
    book_ev_val = splits["B_validation"]["EV"].to_numpy()
    y_val_result = splits["y_validation"]["Result"].to_numpy()
    authentic_test = _split_quote_authenticity_mask(splits, "test")
    authentic_val = _split_quote_authenticity_mask(splits, "validation")

    # SkewNormal book EVs are archived without a zero gate. The external hurdle
    # belongs to the positive-only model head, so the two blend endpoints are
    # model_gate and zero. This preserves the ungated sportsbook endpoint at w=0.
    _fit_gate_kwargs = (
        {"gate_model": decoded["gate_validation"], "gate_book": 0.0}
        if hist_gate > GATE_PUBLISH_THRESHOLD and decoded["gate_validation"] is not None
        else {}
    )
    if _blend_fit_supported(splits, authentic_val):
        model_weight = calibration.fit_blend_weight(
            blending,
            ev_validation[authentic_val],
            book_ev_val[authentic_val],
            y_val_result[authentic_val],
            "SkewNormal",
            cv=cv,
            model_sigma=decoded["sn_sigma_val"][authentic_val],
            model_skew_alpha=decoded["sn_alpha_val"][authentic_val],
            clusters=_blend_fit_clusters(splits, authentic_val),
            **{
                key: (value[authentic_val] if isinstance(value, np.ndarray) else value)
                for key, value in _fit_gate_kwargs.items()
            },
        )
    else:
        model_weight = 1.0
    _test_gate_kwargs = (
        {"gate_model": decoded["gate_test"], "gate_book": 0.0}
        if hist_gate > GATE_PUBLISH_THRESHOLD and decoded["gate_test"] is not None
        else {}
    )
    _val_gate_kwargs = (
        {"gate_model": decoded["gate_validation"], "gate_book": 0.0}
        if hist_gate > GATE_PUBLISH_THRESHOLD and decoded["gate_validation"] is not None
        else {}
    )
    test_weight = np.where(authentic_test, model_weight, 1.0)
    val_weight = np.where(authentic_val, model_weight, 1.0)
    weighted_mean, sn_sigma_blend_test, sn_alpha_blend_test, gate_blend_test = fused_loc(
        test_weight,
        ev,
        book_ev_test,
        cv,
        "SkewNormal",
        sigma=decoded["sn_sigma_test"],
        skew_alpha=decoded["sn_alpha_test"],
        **_test_gate_kwargs,
    )
    weighted_mean_val, sn_sigma_blend_val, sn_alpha_blend_val, gate_blend_val = fused_loc(
        val_weight,
        ev_validation,
        book_ev_val,
        cv,
        "SkewNormal",
        sigma=decoded["sn_sigma_val"],
        skew_alpha=decoded["sn_alpha_val"],
        **_val_gate_kwargs,
    )
    out.update(
        {
            "model_weight": model_weight,
            "weighted_mean": weighted_mean,
            "weighted_mean_val": weighted_mean_val,
            "gate_blend_test": gate_blend_test,
            "gate_blend_val": gate_blend_val,
            "sn_sigma_blend_test": sn_sigma_blend_test,
            "sn_sigma_blend_val": sn_sigma_blend_val,
            "sn_alpha_blend_test": sn_alpha_blend_test,
            "sn_alpha_blend_val": sn_alpha_blend_val,
        }
    )
    return out


def _fuse_mixture(out, decoded, splits, cv, blending):
    """Mixture branch: fit model_weight on moment-matched normals, blend by location shift.

    The weight fit scores blended means through the SkewNormal machinery with the
    mixture's per-row sd and zero skew — a moment-matched normal approximation used
    ONLY to pick the scalar blend weight. The served predictive keeps the full
    mixture shape: the blend moves both component locations by the pooled-mean
    delta and leaves scales/weight untouched.
    """
    ev = decoded["ev"]
    ev_validation = decoded["ev_validation"]
    book_ev_test = splits["B_test"]["EV"].to_numpy()
    book_ev_val = splits["B_validation"]["EV"].to_numpy()
    y_val_result = splits["y_validation"]["Result"].to_numpy()
    _, mix_sd_val = _mixture_moments(**decoded["mix_val"])
    _, mix_sd_test = _mixture_moments(**decoded["mix_test"])
    authentic_test = _split_quote_authenticity_mask(splits, "test")
    authentic_val = _split_quote_authenticity_mask(splits, "validation")

    if _blend_fit_supported(splits, authentic_val):
        model_weight = calibration.fit_blend_weight(
            blending,
            ev_validation[authentic_val],
            book_ev_val[authentic_val],
            y_val_result[authentic_val],
            "SkewNormal",
            cv=cv,
            model_sigma=mix_sd_val[authentic_val],
            model_skew_alpha=np.zeros(int(authentic_val.sum()), dtype=float),
            clusters=_blend_fit_clusters(splits, authentic_val),
        )
    else:
        model_weight = 1.0
    weighted_mean, _, _, _ = fused_loc(
        np.where(authentic_test, model_weight, 1.0),
        ev,
        book_ev_test,
        cv,
        "SkewNormal",
        sigma=mix_sd_test,
        skew_alpha=np.zeros_like(mix_sd_test),
    )
    weighted_mean_val, _, _, _ = fused_loc(
        np.where(authentic_val, model_weight, 1.0),
        ev_validation,
        book_ev_val,
        cv,
        "SkewNormal",
        sigma=mix_sd_val,
        skew_alpha=np.zeros_like(mix_sd_val),
    )
    out.update(
        {
            "model_weight": model_weight,
            "weighted_mean": weighted_mean,
            "weighted_mean_val": weighted_mean_val,
            "mix_blend_test": _shift_mixture(decoded["mix_test"], weighted_mean - ev),
            "mix_blend_val": _shift_mixture(decoded["mix_val"], weighted_mean_val - ev_validation),
        }
    )
    return out


def _fit_nonsn_weight(out, decoded, splits, base_dist, dist, cv, hist_gate, blending):
    """Fit model_weight for the NegBin / Gamma families (shared preamble)."""
    book_ev_val = splits["B_validation"]["EV"].to_numpy()
    y_val_result = splits["y_validation"]["Result"].to_numpy()
    authentic_val = _split_quote_authenticity_mask(splits, "validation")

    _zi_kwargs = {}
    if dist in ("ZINB", "ZAGamma") and hist_gate > 0:
        _zi_kwargs = {"gate_model": decoded["gate_validation"], "gate_book": hist_gate}
    if _blend_fit_supported(splits, authentic_val):
        model_weight = calibration.fit_blend_weight(
            blending,
            decoded["ev_validation"][authentic_val],
            book_ev_val[authentic_val],
            y_val_result[authentic_val],
            base_dist,
            model_alpha=(
                decoded["alpha_validation"][authentic_val]
                if decoded["alpha_validation"] is not None
                else None
            ),
            model_r=(
                decoded["r_validation"][authentic_val]
                if decoded["r_validation"] is not None
                else None
            ),
            cv=cv,
            clusters=_blend_fit_clusters(splits, authentic_val),
            **{
                key: (value[authentic_val] if isinstance(value, np.ndarray) else value)
                for key, value in _zi_kwargs.items()
            },
        )
    else:
        model_weight = 1.0
    out["model_weight"] = model_weight
    return model_weight


def _fuse_negbin(out, decoded, splits, model_weight, cv, hist_gate, dist):
    """NegBin / ZINB branch: blend r + derive p on test + validation."""
    ev = decoded["ev"]
    ev_validation = decoded["ev_validation"]
    book_ev_test = splits["B_test"]["EV"].to_numpy()
    book_ev_val = splits["B_validation"]["EV"].to_numpy()
    test_weight = np.where(_split_quote_authenticity_mask(splits, "test"), model_weight, 1.0)
    val_weight = np.where(_split_quote_authenticity_mask(splits, "validation"), model_weight, 1.0)

    _zi_test = (
        {"gate_model": decoded["gate_test"], "gate_book": hist_gate} if dist == "ZINB" else {}
    )
    _zi_val = (
        {"gate_model": decoded["gate_validation"], "gate_book": hist_gate} if dist == "ZINB" else {}
    )
    r_blend_test, p_test, gate_blend_test = fused_loc(
        test_weight,
        ev,
        book_ev_test,
        cv,
        "NegBin",
        r=decoded["r"],
        **_zi_test,
    )
    r_blend_val, p_val, gate_blend_val = fused_loc(
        val_weight,
        ev_validation,
        book_ev_val,
        cv,
        "NegBin",
        r=decoded["r_validation"],
        **_zi_val,
    )
    out.update(
        {
            "weighted_mean": r_blend_test * (1 - p_test) / p_test,
            "weighted_mean_val": r_blend_val * (1 - p_val) / p_val,
            "r_test": r_blend_test,
            "r_blend_val": r_blend_val,
            "gate_blend_test": gate_blend_test,
            "gate_blend_val": gate_blend_val,
        }
    )
    return out


def _fuse_dpo(out, decoded, splits, cv, blending):
    """DPO branch: fit the blend weight, then log-pool exact mean + phi on test + validation.

    Gate-free by design (no ZI kwargs), mirroring plain NegBin; ``fused_loc`` returns the
    blended MEAN directly — ``get_odds`` re-inverts mean → ``mu`` internally.
    """
    book_ev_test = splits["B_test"]["EV"].to_numpy()
    book_ev_val = splits["B_validation"]["EV"].to_numpy()
    y_val_result = splits["y_validation"]["Result"].to_numpy()
    authentic_test = _split_quote_authenticity_mask(splits, "test")
    authentic_val = _split_quote_authenticity_mask(splits, "validation")

    if _blend_fit_supported(splits, authentic_val):
        model_weight = calibration.fit_dpo_weight(
            decoded["ev_validation"][authentic_val],
            book_ev_val[authentic_val],
            y_val_result[authentic_val],
            decoded["phi_validation"][authentic_val],
            cv,
            blending,
            clusters=_blend_fit_clusters(splits, authentic_val),
        )
    else:
        model_weight = 1.0
    weighted_mean, phi_blend_test, _ = fused_loc(
        np.where(authentic_test, model_weight, 1.0),
        decoded["ev"],
        book_ev_test,
        cv,
        "DPO",
        phi=decoded["phi"],
    )
    weighted_mean_val, phi_blend_val, _ = fused_loc(
        np.where(authentic_val, model_weight, 1.0),
        decoded["ev_validation"],
        book_ev_val,
        cv,
        "DPO",
        phi=decoded["phi_validation"],
    )
    out.update(
        {
            "model_weight": model_weight,
            "weighted_mean": weighted_mean,
            "weighted_mean_val": weighted_mean_val,
            "phi_test": phi_blend_test,
            "phi_blend_val": phi_blend_val,
        }
    )
    return out


def _fuse_gamma(out, decoded, splits, model_weight, cv, hist_gate, dist):
    """Gamma / ZAGamma branch: blend alpha + beta on test + validation."""
    ev = decoded["ev"]
    ev_validation = decoded["ev_validation"]
    book_ev_test = splits["B_test"]["EV"].to_numpy()
    book_ev_val = splits["B_validation"]["EV"].to_numpy()
    test_weight = np.where(_split_quote_authenticity_mask(splits, "test"), model_weight, 1.0)
    val_weight = np.where(_split_quote_authenticity_mask(splits, "validation"), model_weight, 1.0)

    _zi_test = (
        {"gate_model": decoded["gate_test"], "gate_book": hist_gate} if dist == "ZAGamma" else {}
    )
    _zi_val = (
        {"gate_model": decoded["gate_validation"], "gate_book": hist_gate}
        if dist == "ZAGamma"
        else {}
    )
    alpha_blend, beta_blend, gate_blend_test = fused_loc(
        test_weight,
        ev,
        book_ev_test,
        cv,
        "Gamma",
        alpha=decoded["alpha"],
        **_zi_test,
    )
    alpha_blend_val, beta_blend_val, gate_blend_val = fused_loc(
        val_weight,
        ev_validation,
        book_ev_val,
        cv,
        "Gamma",
        alpha=decoded["alpha_validation"],
        **_zi_val,
    )
    out.update(
        {
            "weighted_mean": alpha_blend / beta_blend,
            "weighted_mean_val": alpha_blend_val / beta_blend_val,
            "alpha_blend": alpha_blend,
            "alpha_blend_val": alpha_blend_val,
            "beta_blend_val": beta_blend_val,
            "gate_blend_test": gate_blend_test,
            "gate_blend_val": gate_blend_val,
        }
    )
    return out


def _step_fuse_predictions(
    decoded: dict,
    splits: dict,
    dist: str,
    cv: float,
    hist_gate: float,
    blending: str = calibration.DEFAULT_BLENDING,
) -> dict:
    """Fit model_weight, then fuse model+book predictions on test and validation.

    Args:
        decoded: Output of ``_step_decode_predictions``.
        splits: Output of ``_step_build_splits`` (post-prediction sorted).
        dist: Distribution name.
        cv: Coefficient of variation from ``_step_select_distribution``.
        hist_gate: Historical zero rate.
        blending: Blending loss slug forwarded to ``calibration.fit_blend_weight``.

    Returns:
        Dict with: ``model_weight``, ``weighted_mean``, ``weighted_mean_val``,
        ``gate_blend_test``, ``gate_blend_val``, ``r_test``, ``r_blend_val``,
        ``phi_test``, ``phi_blend_val``, ``alpha_blend``, ``alpha_blend_val``,
        ``beta_blend_val``, ``sn_sigma_blend_test``, ``sn_sigma_blend_val``,
        ``sn_alpha_blend_test``, ``sn_alpha_blend_val``, ``mix_blend_test``,
        ``mix_blend_val``. Unused fields are None.
    """
    base_dist = (
        "SkewNormal"
        if dist == "SkewNormal"
        else ("NegBin" if dist in ("NegBin", "ZINB") else "Gamma")
    )

    out = {
        "model_weight": None,
        "weighted_mean": None,
        "weighted_mean_val": None,
        "gate_blend_test": None,
        "gate_blend_val": None,
        "r_test": None,
        "r_blend_val": None,
        "phi_test": None,
        "phi_blend_val": None,
        "alpha_blend": None,
        "alpha_blend_val": None,
        "beta_blend_val": None,
        "sn_sigma_blend_test": None,
        "sn_sigma_blend_val": None,
        "sn_alpha_blend_test": None,
        "sn_alpha_blend_val": None,
        "mix_blend_test": None,
        "mix_blend_val": None,
    }

    if dist == "Mixture":
        return _fuse_mixture(out, decoded, splits, cv, blending)
    if dist == "SkewNormal":
        return _fuse_skewnormal(out, decoded, splits, cv, hist_gate, blending)
    if dist == "DPO":
        return _fuse_dpo(out, decoded, splits, cv, blending)

    model_weight = _fit_nonsn_weight(out, decoded, splits, base_dist, dist, cv, hist_gate, blending)
    if dist in ("NegBin", "ZINB"):
        return _fuse_negbin(out, decoded, splits, model_weight, cv, hist_gate, dist)
    return _fuse_gamma(out, decoded, splits, model_weight, cv, hist_gate, dist)
