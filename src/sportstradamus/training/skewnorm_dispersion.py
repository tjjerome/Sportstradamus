"""Fit the post-hoc SkewNormal dispersion scale and skew shift on validation rows.

Training calls these after the booster is fit: they search the scale ``c`` (and the additive
skew shift ``s``) that minimizes the randomized-PIT KS of the served SkewNormal, the same
statistic ship gate 4 scores on the test set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from sportstradamus.helpers.distributions import skewnormal_loc_from_mean
from sportstradamus.training.gate_shape import _randomized_pit_ks
from sportstradamus.training.ship_config import TARGET_NORM_NONE

# Search range for the dispersion scalar c: the SkewNormal fit here, the count and mixture fits
# (dispersion.py) and the per-trial search fits (calibrated_search.py). The lower bound permits
# tightening an over-wide cell.
_DISPERSION_C_BOUNDS: tuple[float, float] = (0.1, 10.0)
# Clamp on the Lever-4a additive skew shift s (fit_skewnorm_dispersion_skew). Heavy-tail
# yards cells rail the fit at |s| = 3 and still fail Gate 4; the measured PIT-KS transfer
# is monotone in the bound and saturates near |s| = 8 (NFL receiving yards 0.0568 -> 0.0453,
# screen matching the full-HPO ledger within +/-0.0007 — docs/archive/researcher_studentt_head.md).
# Overfit control (the skewness MLE is only n^(1/4)-consistent near alpha=0, Hallin & Ley
# 2014) now rests on _DISPERSION_SKEW_MIN_GAIN's val->test discount, not the clamp.
_DISPERSION_SKEW_BOUNDS: tuple[float, float] = (-8.0, 8.0)
# Deterministic warm starts for the joint (c, s) fit. The objective has a flat-gradient
# Fisher singularity at s = 0, so a single Nelder-Mead seeded there stalls; spanning negative,
# zero, and positive skew lets the arg-min escape it for either skew direction.
_DISPERSION_SKEW_STARTS: tuple[float, ...] = (-1.5, 0.0, 1.5, 3.0, 6.0)
# Minimum PIT-KS improvement (vs scale-only) for the skew shift to be kept; below it the fit
# returns the pure Lever-1 (c, 0), byte-identical. Set to the measured val->test discount: a
# skew gain smaller than the discount is finite-sample noise that won't survive to the test
# gate, and on an already-calibrated cell the flat surface yields a spurious gain ~0.004.
_DISPERSION_SKEW_MIN_GAIN: float = 0.008


def _served_sn_pit_ks(
    mean: np.ndarray,
    sigma: np.ndarray,
    skew: np.ndarray,
    y: np.ndarray,
    c: float,
    s: float,
    gate: np.ndarray | float | None = None,
) -> float:
    """Gate-4 randomized-PIT KS of the served SkewNormal under scale ``c`` and skew shift ``s``.

    Holds the (blended) mean fixed and re-derives ``loc`` per row through the shared
    :func:`helpers.distributions.skewnormal_loc_from_mean` — the same formula the betting
    path uses — so the fit optimizes the exact gate statistic the test-set CSV is later
    scored against; no re-derived PIT math. ``c`` scales the scale, ``s`` shifts the shape
    (``alpha + s``). The Lever-1 and Lever-4a fits both minimize this.
    """
    scale = sigma * c
    alpha = skew + s
    df = pd.DataFrame(
        {
            "SN_Loc": skewnormal_loc_from_mean(mean, scale, alpha),
            "SN_Scale": scale,
            "SN_Alpha": alpha,
        }
    )
    if gate is not None:
        df["Gate"] = gate
    return _randomized_pit_ks(df, "SkewNormal", y, strategy=TARGET_NORM_NONE)


def fit_skewnorm_dispersion_c(
    mean: np.ndarray,
    sigma: np.ndarray,
    skew: np.ndarray,
    y: np.ndarray,
    *,
    bounds: tuple[float, float] = _DISPERSION_C_BOUNDS,
    gate: np.ndarray | float | None = None,
) -> float:
    """Fit the scale multiplier ``c`` that minimizes the Gate-4 randomized-PIT KS (Lever 1).

    The served SkewNormal predictive holds the (blended) mean fixed and scales the scale by
    ``c`` (shape left untouched). See :func:`_served_sn_pit_ks` for the shared objective.
    """
    mean = np.asarray(mean, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    skew = np.asarray(skew, dtype=float)
    y = np.asarray(y, dtype=float)

    return float(
        minimize_scalar(
            lambda c: _served_sn_pit_ks(mean, sigma, skew, y, c, 0.0, gate),
            bounds=bounds,
            method="bounded",
        ).x
    )


def fit_skewnorm_dispersion_skew(
    mean: np.ndarray,
    sigma: np.ndarray,
    skew: np.ndarray,
    y: np.ndarray,
    *,
    bounds: tuple[float, float] = _DISPERSION_C_BOUNDS,
    skew_bounds: tuple[float, float] = _DISPERSION_SKEW_BOUNDS,
    joint: bool = True,
    gate: np.ndarray | float | None = None,
) -> tuple[float, float]:
    """Fit the scale ``c`` and additive skew shift ``s`` minimizing the Gate-4 KS (Lever 4a).

    The served SkewNormal collapses to ``alpha ≈ 0`` (the Fisher-information singularity at the
    symmetric point — Hallin & Ley 2014, *Bernoulli* 20(3)), so a multiplicative skew adjustment
    injects nothing; the shift is additive, ``alpha + s``.

    Two fit orders, selected by ``joint``:

    * ``joint=True`` (default) — ``c`` and ``s`` are optimized *together* by multi-start
      Nelder-Mead. They are coupled (the scale-only optimum widens once skew is admitted), and the
      objective is flat at ``s = 0``, so the fit is restarted across :data:`_DISPERSION_SKEW_STARTS`
      and the arg-min taken. The scale is free to move off its scale-only value.
    * ``joint=False`` — *sequential* "dispersion then skew": the Lever-1 scale ``c`` is fit and
      frozen, then ``s`` is fit alone on top by a 1-D bounded search. The returned ``c`` is exactly
      the scale-only optimum.

    Both warm-start from the scale-only ``c`` and apply the same opt-in margin: a calibrated
    ``(c, s)`` that fails to beat scale-only by at least :data:`_DISPERSION_SKEW_MIN_GAIN` returns
    ``(c0, 0.0)`` — the pure Lever-1 result. ``s = 0`` recovers scale-only either way.
    """
    mean = np.asarray(mean, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    skew = np.asarray(skew, dtype=float)
    y = np.asarray(y, dtype=float)
    c0 = fit_skewnorm_dispersion_c(mean, sigma, skew, y, bounds=bounds, gate=gate)
    ks_scale_only = _served_sn_pit_ks(mean, sigma, skew, y, c0, 0.0, gate)

    if joint:

        def _ks(params: np.ndarray) -> float:
            c, s = params
            if not (bounds[0] <= c <= bounds[1] and skew_bounds[0] <= s <= skew_bounds[1]):
                return 1.0
            return _served_sn_pit_ks(mean, sigma, skew, y, c, s, gate)

        best = min(
            (
                minimize(
                    _ks,
                    x0=np.array([c0, s0]),
                    method="Nelder-Mead",
                    options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400},
                )
                for s0 in _DISPERSION_SKEW_STARTS
            ),
            key=lambda r: r.fun,
        )
        c, s = float(np.clip(best.x[0], *bounds)), float(np.clip(best.x[1], *skew_bounds))
    else:
        s_seq = minimize_scalar(
            lambda s: _served_sn_pit_ks(mean, sigma, skew, y, c0, s, gate),
            bounds=skew_bounds,
            method="bounded",
        ).x
        c, s = c0, float(np.clip(s_seq, *skew_bounds))

    ks_cal = _served_sn_pit_ks(mean, sigma, skew, y, c, s, gate)
    if ks_cal > ks_scale_only - _DISPERSION_SKEW_MIN_GAIN:
        return c0, 0.0
    return c, s
