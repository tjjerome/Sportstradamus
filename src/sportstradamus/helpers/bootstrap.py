"""Percentile bootstrap intervals, by row and by whole cluster.

The ship gates, the blend fit, the play replay and the simulation drift check all put a
confidence interval on a mean the same way. Rows from one game date share game-level shocks,
so the clustered forms resample whole clusters and keep every row of a drawn cluster together.
The resample count, seed and percentile bounds are fixed so an interval is reproducible.
"""

from __future__ import annotations

import numpy as np

# Gate 1 / supersede-S2 paired bootstrap: resample count, RNG seed (fixed so the CI
# is reproducible — the repo has a determinism gate), and the 95% two-sided
# percentile bounds.
_GATE1_N_BOOT: int = 2000
_GATE1_SEED: int = 1729
_CI_LOW_PCT: float = 2.5
_CI_HIGH_PCT: float = 97.5


def _bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator, n_boot: int = _GATE1_N_BOOT
) -> tuple[float, float, float]:
    """Percentile bootstrap of the mean of ``values``: ``(mean, ci_lo, ci_hi)``.

    Resamples ``values`` with replacement ``n_boot`` times (seeded ``rng`` for a
    reproducible CI) and returns the point mean plus the 95% two-sided percentile
    bounds, specialized to the mean of an already-computed per-event statistic
    (Gate 1's row bound, supersede S2's paired Brier difference). Returns
    ``(nan, nan, nan)`` when ``values`` is empty after dropping non-finites.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draws[i] = values[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(draws, [_CI_LOW_PCT, _CI_HIGH_PCT])
    return float(values.mean()), float(lo), float(hi)


def _bootstrap_mean_ci_clustered(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = _GATE1_N_BOOT,
    percentiles: tuple[float, float] = (_CI_LOW_PCT, _CI_HIGH_PCT),
) -> tuple[float, float, float]:
    """Cluster (player or game date) block bootstrap of the mean of ``values``.

    Resamples whole clusters with replacement, so within-cluster correlation is
    preserved and the CI is not anti-conservative on repeated-player panels or on
    rows that share a slate. ``n_boot`` defaults to :data:`_GATE1_N_BOOT`; ``percentiles``
    is the (low, high) CI-bound pair on ``np.percentile``'s 0-100 scale (default: the 95%
    two-sided bounds). Returns ``(mean, ci_lo, ci_hi)``; ``(nan, nan, nan)`` if empty.
    """
    values = np.asarray(values, dtype=float)
    cluster_ids = np.asarray(cluster_ids)
    finite = np.isfinite(values)
    values, cluster_ids = values[finite], cluster_ids[finite]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(_cluster_bootstrap_means(values, cluster_ids, rng, n_boot), percentiles)
    return float(values.mean()), float(lo), float(hi)


def _cluster_bootstrap_means(
    values: np.ndarray, cluster_ids: np.ndarray, rng: np.random.Generator, n_boot: int
) -> np.ndarray:
    """``n_boot`` means of ``values`` (finite, non-empty) over clusters drawn with replacement."""
    uniq = np.unique(cluster_ids)
    groups = [values[cluster_ids == c] for c in uniq]
    n_clusters = len(uniq)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        pick = rng.integers(0, n_clusters, n_clusters)
        draws[i] = np.concatenate([groups[j] for j in pick]).mean()
    return draws


def _bootstrap_ratio_ci_clustered(
    num: np.ndarray,
    den: np.ndarray,
    cluster_ids: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = _GATE1_N_BOOT,
) -> tuple[float, float, float]:
    """Cluster (player) block bootstrap of the ratio of sums ``Σnum / Σden``.

    The ratio-of-sums is robust to the tiny denominators a mean-of-ratios blows up on (a
    bench player's ``Mean10`` of 1-2); resampling whole player clusters keeps repeated-player
    correlation from under-counting the CI. Returns ``(ratio, ci_lo, ci_hi)``;
    ``(nan, nan, nan)`` if empty.
    """
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    cluster_ids = np.asarray(cluster_ids)
    finite = np.isfinite(num) & np.isfinite(den)
    num, den, cluster_ids = num[finite], den[finite], cluster_ids[finite]
    if len(num) == 0 or den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    uniq = np.unique(cluster_ids)
    groups = {c: np.where(cluster_ids == c)[0] for c in uniq}
    n_clusters = len(uniq)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        pick = np.concatenate([groups[uniq[j]] for j in rng.integers(0, n_clusters, n_clusters)])
        draws[i] = num[pick].sum() / den[pick].sum()
    lo, hi = np.percentile(draws, [_CI_LOW_PCT, _CI_HIGH_PCT])
    return float(num.sum() / den.sum()), float(lo), float(hi)
