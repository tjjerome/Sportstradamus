"""Per-row predictive distribution of a test-set frame: quantiles, CDF and PMF.

A test-set row carries the parameters of the family its cell was trained with. These functions
name that family from the columns present, decode the parameters back to outcome scale, and
evaluate the distribution's quantiles and its CDF/PMF at the realized outcome. The shape gate
and the dispersion diagnostics are built on them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gamma as _scipy_gamma
from scipy.stats import nbinom as _scipy_nbinom
from scipy.stats import norm as _scipy_norm
from scipy.stats import skewnorm as _scipy_skewnorm

from sportstradamus.helpers.distributions import _dp_cdf_pmf, _dp_ppf
from sportstradamus.training.baselines import get_target_normalization
from sportstradamus.training.testset import (
    ACTUAL_COL,
    COMPONENT_SUM_COLUMNS,
    COMPONENT_SUM_DIST,
    COMPONENT_SUM_QUANTILE_COLUMNS,
)


def _iqr(values: np.ndarray) -> float:
    """Inter-quartile range (75th - 25th percentile) of ``values``."""
    p75, p25 = np.percentile(np.asarray(values, dtype=float), [75, 25])
    return float(p75 - p25)


# Gate 4 analytical IQR (Operation Ship 75 Step 0.2) — Outcome B of the
# Gate 4 research audit. The old gate computed IQR(point_pred) / IQR(actual),
# a sharpness-vs-calibration category error (Gneiting & Raftery 2007): point
# predictions are conditional means and always lose to realized-outcome
# spread on the IQR. The fix is to compute the pooled IQR of the predictive
# distribution per-row, by inverting the per-row CDF at q = 0.25 / 0.75, then
# taking the IQR of the concatenated bag. Validated against sample-based IQR
# with M=1000 on five real cells: agrees to <=0.001 on ZINB, within 10% on
# SkewNormal.


# torch's NegativeBinomial(probs=p) treats p as "probability of success" and
# counts FAILURES; scipy.stats.nbinom(n, p) treats p the same way but counts
# successes-needed before n failures, so the per-trial parameter is mirrored:
# scipy_p = 1 - torch_probs.
def _zinb_ppf(q: float, r: np.ndarray, nb_p: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """Vectorized inverse CDF for ZINB(``gate``, ``r``, ``nb_p``).

    Mixture: ``F(k) = π + (1−π)·F_NB(k; r, p)`` where ``π = gate``. Quantiles
    at ``q ≤ π`` land at 0; above the gate, rescale to the conditional NB.
    NegBin params follow PyTorch / LightGBMLSS (``probs``); scipy uses the
    mirrored ``1 − probs`` for its second argument.
    """
    r = np.asarray(r, dtype=float)
    nb_p = np.asarray(nb_p, dtype=float)
    gate = np.asarray(gate, dtype=float)
    # q <= π: quantile in the structural-zero point mass.
    in_gate = q <= gate
    scaled_q = np.where(in_gate, 0.0, (q - gate) / np.maximum(1.0 - gate, 1e-12))
    nb_q = _scipy_nbinom.ppf(scaled_q, r, 1.0 - nb_p)
    return np.where(in_gate, 0.0, nb_q)


def _mix_cdf(
    y: np.ndarray,
    w1: np.ndarray,
    loc1: np.ndarray,
    scale1: np.ndarray,
    loc2: np.ndarray,
    scale2: np.ndarray,
) -> np.ndarray:
    """CDF of the 2-component Gaussian mixture: ``w1·Φ₁(y) + (1−w1)·Φ₂(y)``."""
    return w1 * _scipy_norm.cdf(y, loc=loc1, scale=scale1) + (1.0 - w1) * _scipy_norm.cdf(
        y, loc=loc2, scale=scale2
    )


# Mixture-quantile bisection: every quantile lies within ±8·max(scale) of the component
# locs (normal mass beyond 8σ ≈ 6e-16, under float64 CDF resolution), and 80 halvings
# shrink that bracket past any further float64 refinement.
_MIX_PPF_BRACKET_SIGMAS: float = 8.0
_MIX_PPF_BISECT_ITERS: int = 80


def _mix_ppf(
    q: float,
    w1: np.ndarray,
    loc1: np.ndarray,
    scale1: np.ndarray,
    loc2: np.ndarray,
    scale2: np.ndarray,
) -> np.ndarray:
    """Vectorized inverse CDF for the 2-component Gaussian mixture.

    A mixture quantile has no closed form; the CDF is continuous and strictly
    increasing, so bisect per row inside the ±8σ bracket around the components.
    """
    smax = np.maximum(scale1, scale2)
    lo = np.minimum(loc1, loc2) - _MIX_PPF_BRACKET_SIGMAS * smax
    hi = np.maximum(loc1, loc2) + _MIX_PPF_BRACKET_SIGMAS * smax
    for _ in range(_MIX_PPF_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        below = _mix_cdf(mid, w1, loc1, scale1, loc2, scale2) < q
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def _infer_dist_from_columns(df: pd.DataFrame) -> str | None:
    """Identify the distribution family from per-row parameter columns.

    Returns one of :data:`COMPONENT_SUM_DIST`, ``"Mixture"``, ``"SkewNormal"``,
    ``"NegBin"`, ``"ZINB"``, ``"DPO"``, ``"Gamma"``, ``"ZAGamma"`` based on which
    params ``training/pipeline.py`` ``_step_persist_artifacts`` dumped into the
    test-set CSV (~lines 1191-1212). ``None`` for legacy / synthetic frames
    missing every distribution param — those keep the back-compat point-IQR
    semantics.

    The endpoint family is checked first because the endpoints fully describe what
    was priced: a component-sum candidate assembled from an incumbent's CSV can
    still carry that model's params, and they no longer describe the predictive.
    """
    cols = set(df.columns)
    if cols >= COMPONENT_SUM_COLUMNS:
        return COMPONENT_SUM_DIST
    if {"MIX_Loc1", "MIX_Loc2", "MIX_Scale1", "MIX_Scale2", "MIX_W1"} <= cols:
        return "Mixture"
    if {"SN_Loc", "SN_Scale", "SN_Alpha"} <= cols:
        return "SkewNormal"
    if {"DP_MU", "DP_PHI"} <= cols:
        return "DPO"
    if {"Alpha", "EV"} <= cols and "R" not in cols:
        return "ZAGamma" if "Gate" in cols else "Gamma"
    if {"R", "NB_P"} <= cols:
        return "ZINB" if "Gate" in cols else "NegBin"
    return None


# SkewNormal (and Mixture) strategies the gate can decode from the dumped params. ``ratio_meanyr``,
# ``ratio_projvol``, and ``centered_additive_mean10`` ignore ``GlobalMean``;
# ``ratio_projvol`` multiplies by the persisted ``DenomCol`` (a projected-volume column,
# with the same per-row MeanYr fallback the served path uses);
# ``centered_additive_eb_meanyr_k10`` re-adds ``GlobalMean`` from the persisted column
# (fallback 0.0).
_SN_DECODE_STRATEGIES: frozenset[str] = frozenset(
    {
        "ratio_meanyr",
        "ratio_projvol",
        "centered_additive_mean10",
        "centered_additive_eb_meanyr_k10",
    }
)


def _decode_sn_loc_scale(df: pd.DataFrame, strategy: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode raw SkewNormal ``loc`` / ``scale`` to EV-space per strategy.

    Dispatches through the canonical ``baselines`` registry so the gate scores the
    same absolute predictive that ``model.model_prob`` prices, rather than a
    hand-rolled mirror that can drift. ``ratio_meanyr`` multiplies both by the cell's
    denominator; ``centered_additive_mean10`` re-adds the Mean10 baseline to ``loc`` —
    irrelevant for the location-free IQR but load-bearing for the PIT, which is where
    the old hand-rolled mirror silently dropped the offset. ``centered_additive_eb_meanyr_k10``
    re-adds an empirical-Bayes prior that shrinks toward ``global_mean``, which the
    pipeline persists per-row as the constant ``GlobalMean`` column; without it the
    prior shrinks toward 0 and the decode silently corrupts the PIT. Ratio/Mean10
    decodes ignore ``global_mean``, so the legacy 0.0 fallback is correct for them.

    The denominator must match the one the cell encoded (and serves) with: a
    zero-inflated SkewNormal cell uses ``MeanYr_nonzero``, not ``MeanYr``, so the
    pipeline persists the choice as the constant ``DenomCol`` column. Decoding a
    nonzero-denominator cell against ``MeanYr`` mis-scales its dispersion and fails
    Gate 4 on a predictive the betting path never priced.
    """
    raw_loc = df["SN_Loc"].to_numpy(dtype=float)
    raw_scale = df["SN_Scale"].to_numpy(dtype=float)
    if strategy not in _SN_DECODE_STRATEGIES:
        return raw_loc, raw_scale
    global_mean = float(df["GlobalMean"].iloc[0]) if "GlobalMean" in df.columns else 0.0
    denom_col = str(df["DenomCol"].iloc[0]) if "DenomCol" in df.columns else "MeanYr"
    strat = get_target_normalization(strategy)
    return (
        strat.decode_loc(raw_loc, df, global_mean, denom_col),
        strat.decode_scale(raw_scale, df, denom_col),
    )


def _decode_mix_params(
    df: pd.DataFrame, strategy: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode 2-component Gaussian-mixture params to EV space per strategy.

    Returns ``(w1, loc1, scale1, loc2, scale2)``. The pipeline persists the MIX
    locs/scales in the cell's NORMALIZED space exactly like ``SN_Loc`` /
    ``SN_Scale``, so both component locs run through ``decode_loc`` and both
    scales through ``decode_scale`` with the same ``GlobalMean`` / ``DenomCol``
    fallbacks as :func:`_decode_sn_loc_scale`. The component weight is a
    probability — scale-free, returned as-is.
    """
    w1 = df["MIX_W1"].to_numpy(dtype=float)
    loc1 = df["MIX_Loc1"].to_numpy(dtype=float)
    scale1 = df["MIX_Scale1"].to_numpy(dtype=float)
    loc2 = df["MIX_Loc2"].to_numpy(dtype=float)
    scale2 = df["MIX_Scale2"].to_numpy(dtype=float)
    if strategy not in _SN_DECODE_STRATEGIES:
        return w1, loc1, scale1, loc2, scale2
    global_mean = float(df["GlobalMean"].iloc[0]) if "GlobalMean" in df.columns else 0.0
    denom_col = str(df["DenomCol"].iloc[0]) if "DenomCol" in df.columns else "MeanYr"
    strat = get_target_normalization(strategy)
    return (
        w1,
        strat.decode_loc(loc1, df, global_mean, denom_col),
        strat.decode_scale(scale1, df, denom_col),
        strat.decode_loc(loc2, df, global_mean, denom_col),
        strat.decode_scale(scale2, df, denom_col),
    )


def _pred_ppf(df: pd.DataFrame, dist: str, q: float, *, strategy: str) -> np.ndarray:
    """Per-row inverse CDF ``F⁻¹(q)`` of the predictive distribution.

    Shared by the Gate-4 pooled IQR and the PIT / coverage over-dispersion
    diagnostics so both read the same per-row params the training pipeline
    dumped into the test-set CSV. ``q`` is a scalar in ``(0, 1)``; the ZINB /
    ZAGamma mixtures invert through the custom routines (a quantile at or below
    the zero gate lands on 0).

    Raises:
        ValueError: If ``dist`` is unknown, or if a component sum was asked for a
            quantile it did not persist — an unpersisted endpoint is a missing
            input, not something to interpolate.
    """
    # style: allow-complexity — flat per-family quantile dispatch; each branch is one
    # family's inversion, so splitting would only scatter them behind thin forwarders.
    if dist == COMPONENT_SUM_DIST:
        column = COMPONENT_SUM_QUANTILE_COLUMNS.get(q)
        if column is None:
            raise ValueError(f"{COMPONENT_SUM_DIST} persists no endpoint for quantile {q!r}")
        return df[column].to_numpy(dtype=float)
    if dist == "SkewNormal":
        loc, scale = _decode_sn_loc_scale(df, strategy)
        alpha = df["SN_Alpha"].to_numpy(dtype=float)
        if "Gate" not in df.columns:
            return _scipy_skewnorm.ppf(q, alpha, loc=loc, scale=scale)

        # Exact inverse of the served zero-adjusted predictive.  The positive-component
        # SkewNormal still has mathematical support below zero, so its CDF contributes to
        # the left limit at the zero atom.  Quantiles inside that jump are exactly zero;
        # quantiles on either side invert the appropriately rescaled base CDF.
        gate = np.clip(df["Gate"].to_numpy(dtype=float), 0.0, 1.0)
        base_at_zero = _scipy_skewnorm.cdf(0.0, alpha, loc=loc, scale=scale)
        left = (1.0 - gate) * base_at_zero
        right = left + gate
        denom = np.maximum(1.0 - gate, 1e-12)
        base_q = np.where(q < left, q / denom, (q - gate) / denom)
        base_q = np.clip(base_q, 0.0, 1.0)
        base_ppf = _scipy_skewnorm.ppf(base_q, alpha, loc=loc, scale=scale)
        return np.where((q >= left) & (q <= right), 0.0, base_ppf)
    if dist == "Mixture":
        return _mix_ppf(q, *_decode_mix_params(df, strategy))
    if dist == "NegBin":
        r = df["R"].to_numpy(dtype=float)
        p = df["NB_P"].to_numpy(dtype=float)
        return _scipy_nbinom.ppf(q, r, 1.0 - p)
    if dist == "ZINB":
        r = df["R"].to_numpy(dtype=float)
        p = df["NB_P"].to_numpy(dtype=float)
        gate = df["Gate"].to_numpy(dtype=float)
        return _zinb_ppf(q, r, p, gate)
    if dist == "DPO":
        mu = df["DP_MU"].to_numpy(dtype=float)
        phi = df["DP_PHI"].to_numpy(dtype=float)
        return _dp_ppf(q, mu, phi)
    if dist == "Gamma":
        # rate = concentration / EV; scale = 1 / rate = EV / concentration.
        a = df["Alpha"].to_numpy(dtype=float)
        ev = df["EV"].to_numpy(dtype=float)
        return _scipy_gamma.ppf(q, a, scale=ev / np.maximum(a, 1e-12))
    if dist == "ZAGamma":
        # Mixture of point-mass at 0 (gate) + Gamma on Y>0. Per-row inversion
        # mirrors _zinb_ppf: q ≤ π → 0, else rescaled Gamma quantile.
        a = df["Alpha"].to_numpy(dtype=float)
        ev = df["EV"].to_numpy(dtype=float)
        gate = df["Gate"].to_numpy(dtype=float)
        scale = ev / np.maximum(a, 1e-12)
        rescaled = np.where(gate >= q, 0.0, (q - gate) / np.maximum(1 - gate, 1e-12))
        return np.where(gate >= q, 0.0, _scipy_gamma.ppf(rescaled, a, scale=scale))
    raise ValueError(f"Unknown distribution family for analytical IQR: {dist!r}")


def _iqr_pred_analytical(df: pd.DataFrame, dist: str, *, strategy: str) -> float:
    """Pooled analytical IQR of the predicted distribution across all rows.

    Per-row ``q25 = F⁻¹(0.25)`` and ``q75 = F⁻¹(0.75)`` (via :func:`_pred_ppf`)
    are concatenated and the bag's ``percentile(75) − percentile(25)`` is the
    pooled IQR — a discrete approximation to the mixture-predictive IQR,
    validated against sample-based pooled IQR to ≤ 0.001 on count families.
    """
    q25 = _pred_ppf(df, dist, 0.25, strategy=strategy)
    q75 = _pred_ppf(df, dist, 0.75, strategy=strategy)
    return _iqr(np.concatenate([q25, q75]))


def _pred_cdf_pmf(
    df: pd.DataFrame, dist: str, y: np.ndarray, *, strategy: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row predictive CDF ``F(y)`` and outcome point-mass ``P(Y=y)``.

    The point mass is 0 everywhere for the continuous families (SkewNormal,
    Mixture, Gamma) and the per-row probability of the realized integer for the
    count / zero-inflated families. The zero-inflated mixtures fold the gate into
    both terms.

    Raises:
        ValueError: If ``dist`` is unknown, or if a component sum is evaluated
            anywhere but at its own realized outcome — its endpoints were sampled
            once, at ``Result``, so any other ``y`` would grade a wrong CDF.
    """
    # style: allow-complexity — flat per-family dispatch; each branch is one family's
    # CDF/PMF pair, so splitting would only scatter them behind thin forwarders.
    y = np.asarray(y, dtype=float)
    if dist == COMPONENT_SUM_DIST:
        if not np.allclose(y, df[ACTUAL_COL].to_numpy(dtype=float)):
            raise ValueError(f"{COMPONENT_SUM_DIST} endpoints hold only at the row's own Result")
        return (
            df["SUM_CDF"].to_numpy(dtype=float),
            df["SUM_PMF"].to_numpy(dtype=float),
        )
    if dist == "SkewNormal":
        loc, scale = _decode_sn_loc_scale(df, strategy)
        alpha = df["SN_Alpha"].to_numpy(dtype=float)
        cdf = _scipy_skewnorm.cdf(y, alpha, loc=loc, scale=scale)
        if "Gate" not in df.columns:
            return cdf, np.zeros_like(y)

        # SkewNormal yardage cells above the historical-zero threshold are trained on
        # positive rows and served as gate·delta_0 + (1-gate)·SkewNormal.  For y >= 0 this
        # is exactly the CDF used by helpers.get_odds; below zero the point mass has not
        # occurred yet.  Randomizing the atom at y == 0 is required for an exact PIT.
        gate = np.clip(df["Gate"].to_numpy(dtype=float), 0.0, 1.0)
        cdf = np.where(y < 0.0, (1.0 - gate) * cdf, gate + (1.0 - gate) * cdf)
        pmf = np.where(np.isclose(y, 0.0), gate, 0.0)
        return cdf, pmf
    if dist == "Mixture":
        return _mix_cdf(y, *_decode_mix_params(df, strategy)), np.zeros_like(y)
    if dist in ("NegBin", "ZINB"):
        r = df["R"].to_numpy(dtype=float)
        p = df["NB_P"].to_numpy(dtype=float)
        cdf = _scipy_nbinom.cdf(y, r, 1.0 - p)
        pmf = _scipy_nbinom.pmf(y, r, 1.0 - p)
        if dist == "ZINB":
            gate = df["Gate"].to_numpy(dtype=float)
            cdf = gate + (1.0 - gate) * cdf
            pmf = np.where(y == 0, gate + (1.0 - gate) * pmf, (1.0 - gate) * pmf)
        return cdf, pmf
    if dist == "DPO":
        mu = df["DP_MU"].to_numpy(dtype=float)
        phi = df["DP_PHI"].to_numpy(dtype=float)
        return _dp_cdf_pmf(y, mu, phi)
    if dist in ("Gamma", "ZAGamma"):
        a = df["Alpha"].to_numpy(dtype=float)
        ev = df["EV"].to_numpy(dtype=float)
        cdf = _scipy_gamma.cdf(y, a, scale=ev / np.maximum(a, 1e-12))
        if dist == "ZAGamma":
            gate = df["Gate"].to_numpy(dtype=float)
            cdf = np.where(y == 0, gate, gate + (1.0 - gate) * cdf)
            return cdf, np.where(y == 0, gate, 0.0)
        return cdf, np.zeros_like(y)
    raise ValueError(f"Unknown distribution family for PIT: {dist!r}")
