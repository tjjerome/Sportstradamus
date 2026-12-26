"""Joint-probability math for correlated slips — the Gaussian-copula / Σ seam.

Σ is assembled in ``correlation.py`` as ``GameArrays``; joint slip pricing is
consumed only through :func:`parlay_payout_prob`, and a pair's chance through
:func:`pair_joint` (``training.pair_table.fit`` reads its two pieces, :func:`pair_excess`
and :func:`bivariate_density`).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal, norm

from sportstradamus.prediction.payouts import PRICING_SEED, expected_payout_with_pushes

# PSD repair: floor on minimum eigenvalue. Sub-floor matrices are projected
# to the nearest PSD instead of dropped (audit §2.1, finding bullet 3).
_PSD_EIG_TOLERANCE: float = 1e-4

# Push-handling thresholds.
# Below this, a leg's push prob is treated as zero so the fast (analytical)
# mvn.cdf path runs. Set just above floating-point noise from ``get_push_prob``.
_PUSH_PROB_FLOOR: float = 1e-6

# Gauss-Legendre rule on [0, 1] for the pair chance. At this order the integral over the
# correlation is good to 1e-6 up to |rho| = 0.99; the nodes sit strictly inside the interval,
# so a correlation of exactly 1 (a leg against itself) stays finite.
_PAIR_QUADRATURE_ORDER: int = 24
_PAIR_NODES, _PAIR_WEIGHTS = np.polynomial.legendre.leggauss(_PAIR_QUADRATURE_ORDER)
_PAIR_NODES, _PAIR_WEIGHTS = (_PAIR_NODES + 1) / 2, _PAIR_WEIGHTS / 2

# Twelve halvings resolve ``implied_rho`` to under 0.0005, far inside the simulations' noise.
_RHO_HALVINGS: int = 12


def _nearest_psd(sigma: np.ndarray, tol: float = _PSD_EIG_TOLERANCE) -> np.ndarray:
    """Project a symmetric matrix to the nearest PSD via eigenvalue clipping.

    Symmetrize, clip eigenvalues at ``tol``, then rescale the diagonal back to
    1 so single-leg variances stay unit (the inputs are correlation matrices).

    Args:
        sigma: Symmetric ``(n, n)`` matrix from ``C[bet_id, bet_id]``.
        tol: Eigenvalue floor; matches the PSD acceptance threshold elsewhere.

    Returns:
        np.ndarray: PSD ``(n, n)`` matrix with unit diagonal.
    """
    sigma = (sigma + sigma.T) / 2
    eigvals, eigvecs = np.linalg.eigh(sigma)
    eigvals = np.clip(eigvals, tol, None)
    repaired = (eigvecs * eigvals) @ eigvecs.T
    diag_scale = 1.0 / np.sqrt(np.diag(repaired))
    return repaired * diag_scale[:, None] * diag_scale[None, :]


def psd_or_none(SIG):
    """Gate a leg-correlation matrix on the PSD floor, repairing it when needed.

    A sub-floor matrix is projected to the nearest PSD via :func:`_nearest_psd`
    instead of dropped.
    """
    min_eig = np.min(np.linalg.eigvalsh(SIG))
    if min_eig < _PSD_EIG_TOLERANCE:
        return _nearest_psd(SIG)
    return SIG


def bivariate_density(a: np.ndarray, b: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Standard bivariate normal density at ``(a, b)`` under correlation ``rho``, elementwise.

    By Plackett's identity it is also how fast the chance that both normals fall below
    ``(a, b)`` moves with ``rho``. ``rho`` must lie inside (-1, 1): the density is
    undefined at ±1.
    """
    spread = 1 - rho * rho
    return np.exp(-(a * a - 2 * a * b * rho + b * b) / (2 * spread)) / (2 * np.pi * np.sqrt(spread))


def pair_excess(a: np.ndarray, b: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """How far the chance both normals fall below ``(a, b)`` sits above the independent product.

    Plackett's identity: :func:`bivariate_density` integrated over the correlation from 0 to
    ``rho``. The three arrays broadcast, so a game's leg-by-leg matrix (:func:`pair_joint`)
    and a run of separate pairs (``training.pair_table.fit``) read one rule.
    """
    r = rho[..., None] * _PAIR_NODES
    return rho * (bivariate_density(a[..., None], b[..., None], r) @ _PAIR_WEIGHTS)


def implied_rho(one: np.ndarray, other: np.ndarray, both: np.ndarray, limit: float) -> np.ndarray:
    """The copula correlation, within ``limit`` of zero, that gives two legs' chance of ``both``.

    Args:
        one: The first leg's chance, strictly between 0 and 1.
        other: The second's.
        both: The chance both hit.
        limit: The largest correlation read.
    """
    a, b, target = norm.ppf(one), norm.ppf(other), both - one * other
    low = np.full(len(target), -limit)
    high = -low
    for _ in range(_RHO_HALVINGS):
        middle = (low + high) / 2
        below = pair_excess(a, b, middle) < target
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return (low + high) / 2


def pair_joint(p: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Chance that both legs of every pair hit, under the Gaussian copula.

    Entry ``(i, j)`` is the bivariate normal orthant at the two legs' thresholds: the
    independent product plus :func:`pair_excess` at ``rho[i, j]``. It is the two-leg case
    of what :func:`parlay_payout_prob` prices, vectorized over a game's leg-by-leg matrix.

    Args:
        p: Each leg's chance, strictly between 0 and 1, shape ``(n,)``.
        rho: Leg-by-leg correlation, shape ``(n, n)``; clipped to [-1, 1].

    Returns:
        np.ndarray: ``(n, n)`` pair chances.
    """
    z = norm.ppf(p)
    return np.outer(p, p) + pair_excess(z[:, None], z[None, :], np.clip(rho, -1.0, 1.0))


def parlay_payout_prob(
    p,
    push_legs,
    SIG,
    bet_size,
    boost,
    payout,
    full_payouts,
    payout_base,
    *,
    full_refund_below_size=None,
    pair_modifier=1.0,
):
    """Expected payout for a parlay, routing to the analytical or push-aware path.

    The fast analytical ``mvn.cdf`` path only ever gives P(all hit), so any
    curve with a payout at more than one miss-count (Underdog flex) or any leg
    with a non-floor push probability must route to the Monte-Carlo
    :func:`expected_payout_with_pushes` path instead.

    ``boost`` may be the per-leg ``np.ndarray`` of pick multipliers (see
    :func:`expected_payout_with_pushes`) as well as a scalar;
    ``full_refund_below_size`` and ``pair_modifier`` pass straight through to
    that function. The analytical path needs neither: ``payout`` already
    includes the pair modifier and no push can refund.
    """
    has_pushes = bool(np.any(push_legs > _PUSH_PROB_FLOOR))
    # Curves with payouts at multiple miss-counts (e.g. Underdog flex) need the
    # MC path even with zero pushes — the analytical mvn.cdf only gives
    # P(all hit), discarding the partial-hit tiers.
    curve = full_payouts.get(bet_size, [payout_base, 0.0])
    multi_tier = sum(1 for v in curve if v > 0) > 1
    if has_pushes or multi_tier:
        return expected_payout_with_pushes(
            p,
            push_legs,
            SIG,
            bet_size,
            boost=boost,
            payout_curve=full_payouts,
            full_refund_below_size=full_refund_below_size,
            pair_modifier=pair_modifier,
        )
    return payout * multivariate_normal.cdf(norm.ppf(p), np.zeros(bet_size), SIG, rng=PRICING_SEED)
