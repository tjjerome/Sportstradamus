"""Ship gate 4: is the predictive distribution's shape right?

The gate statistic is the KS distance of the randomized PIT from Uniform, the worst-case
probability error across every alt line. The over-tail KS, the IQR spread ratio and the
dispersion diagnostics are reported beside it and do not gate. See ``docs/ship_gate.md``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sportstradamus.helpers.distributions import apply_cdf_recal
from sportstradamus.helpers.integer_distribution import RANDOMIZED_PIT_DRAWS, RANDOMIZED_PIT_SEED
from sportstradamus.training.group_conditional_cdf import ks_supremum, two_part_cdf_endpoints
from sportstradamus.training.model_strategy import BASE_STRUCTURAL_STRATEGY, validate_strategy_frame
from sportstradamus.training.predictive import _iqr, _iqr_pred_analytical, _pred_cdf_pmf, _pred_ppf
from sportstradamus.training.structural_strategies import AFFINE_STRATEGY, TWO_PART_STRATEGY
from sportstradamus.training.testset import _two_part_contract

# Gate 4 is the predictive-shape gate: KS distance of the randomized PIT from Uniform.
# PIT-KS = sup|F_model - F_true| = the worst-case probability error across all quantiles =
# the worst-case alt-line mispricing. δ = 0.05 is the effect-size floor (worst-case
# mispricing at most ~the house vig, the scale below which the model's own error is smaller
# than the edge it hunts); 1.358/√n is the per-cell KS α=0.05 critical value, so a cell is
# never failed below the miscalibration its sample size can resolve. The threshold is the
# larger of the two. The old IQR-ratio compression proxy was retired here: it conflated
# between- vs within-player spread and was fiat-blind on count cells (IQR(Result)=0).
_GATE4_PIT_KS_DELTA: float = 0.05
_GATE4_KS_NOISE_COEF: float = 1.358

# Reported (not a ship term): the over-tail of the same randomized PIT, restricted to
# u >= _TAIL_PIT_FLOOR. The global Gate-4 KS is a sup over the whole CDF, so it nets
# compensating directional errors and a cell can pass g4 while mispricing the alt-OVER
# tail (receiving-tds: -4% at the standard over, +2% at the deep alt-over, ~0 net KS).
# This surfaces that blind spot for the fix-queue; it does not gate — the deep tail is
# too sample-starved per-cell to threshold without gaming the cutoff.
_TAIL_PIT_FLOOR: float = 0.80


def _ks_uniform(values: np.ndarray) -> float:
    ordered = np.sort(np.clip(values, 0.0, 1.0))
    if len(ordered) == 0:
        return float("nan")
    return ks_supremum(ordered)


def _tail_ks_uniform(values: np.ndarray, floor: float = _TAIL_PIT_FLOOR) -> float:
    """KS distance from Uniform restricted to the over-tail ``u >= floor`` of the PIT.

    The empirical CDF is the global one (the sub-``floor`` mass still counts toward each
    tail point's rank); only the supremum is taken over the over-tail. Reads as the
    worst-case alt-OVER mispricing — the region where boosted parlay legs live, which the
    whole-CDF Gate-4 KS can net to zero.
    """
    u = np.sort(np.clip(values, 0.0, 1.0))
    n = len(u)
    if n == 0:
        return float("nan")
    mask = u >= floor
    if not np.any(mask):
        return 0.0
    idx = np.arange(1, n + 1)
    d_plus = float(np.max(idx[mask] / n - u[mask]))
    d_minus = float(np.max(u[mask] - (idx[mask] - 1) / n))
    return max(d_plus, d_minus)


def _two_part_cdf_endpoints(
    df: pd.DataFrame,
    dist: str,
    y: np.ndarray,
    *,
    strategy: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Rebuild and transform the two outcome CDF endpoints for the two-part strategy."""
    contract = _two_part_contract(df)
    if contract is None:
        return None
    if dist != "SkewNormal":
        raise ValueError("two-part scorecard contract requires SkewNormal row parameters")
    if "PITRecalKnots" in df.columns:
        raise ValueError("two-part must use StructuralCalibration, not PITRecalKnots")

    blobs, payloads, persisted_f0, roles, positions = contract
    raw_f0, _ = _pred_cdf_pmf(
        df,
        dist,
        np.zeros(len(df), dtype=float),
        strategy=strategy,
    )
    if not np.allclose(persisted_f0, raw_f0, rtol=1e-12, atol=1e-12):
        raise ValueError("StructuralF0 does not match the persisted served SkewNormal shape")

    raw_upper, raw_mass = _pred_cdf_pmf(df, dist, y, strategy=strategy)
    raw_lower = raw_upper - raw_mass
    lower = np.empty(len(df), dtype=float)
    upper = np.empty(len(df), dtype=float)
    # Each distinct payload applies only to the rows it was fitted without: one pass on a
    # full-HPO artifact, one per fold on a cross-fit one.
    for payload, blob in blobs.items():
        rows = payloads.eq(payload).to_numpy()
        lower[rows], upper[rows] = two_part_cdf_endpoints(
            blob,
            raw_lower[rows],
            raw_upper[rows],
            persisted_f0[rows],
            roles[rows],
            positions[rows],
        )
    return lower, upper


def _apply_pit_recal_by_row(df: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Apply either one cell-level PIT map or auditable row-routed maps."""
    array = np.asarray(values, dtype=float)
    if "PITRecalKnots" not in df.columns:
        return array
    payloads = df["PITRecalKnots"]
    if payloads.isna().any():
        raise ValueError("PITRecalKnots must be present on every scored row")
    out = np.empty_like(array)
    payload_strings = payloads.astype(str)
    for payload in payload_strings.unique():
        mask = payload_strings.eq(payload).to_numpy()
        blob = json.loads(payload)
        out[mask] = apply_cdf_recal(blob, array[mask])
    return out


def _randomized_pit_draws(
    df: pd.DataFrame, dist: str, y: np.ndarray, *, strategy: str
) -> list[np.ndarray]:
    """Seeded randomized-PIT samples used by Gate 4 and its over-tail diagnostic.

    Each integer's probability jump is spread by ``V ~ U(0,1)``:
    ``F(y−1) + V·P(Y=y) = F(y) − (1−V)·P(Y=y)``, exactly Uniform(0, 1) under calibration
    for any discrete family (Brockwell 2007). Continuous families have ``P(Y=y)=0`` so a
    single deterministic PIT ``F(y)`` is returned; the count families return
    :data:`RANDOMIZED_PIT_DRAWS` seeded draws so the statistics built on them stay
    reproducible.
    """
    identity, _ = validate_strategy_frame(df)
    structural_strategy = (
        identity.structural_strategy if identity is not None else BASE_STRUCTURAL_STRATEGY
    )
    if structural_strategy == TWO_PART_STRATEGY:
        receiving_endpoints = _two_part_cdf_endpoints(df, dist, y, strategy=strategy)
        assert receiving_endpoints is not None
        lower, upper = receiving_endpoints
        rng = np.random.default_rng(RANDOMIZED_PIT_SEED)
        return [
            lower + rng.random(len(lower)) * (upper - lower) for _ in range(RANDOMIZED_PIT_DRAWS)
        ]
    if structural_strategy not in {
        BASE_STRUCTURAL_STRATEGY,
        AFFINE_STRATEGY,
    }:
        raise ValueError(f"no scorecard adapter for structural strategy {structural_strategy!r}")

    cdf, pmf = _pred_cdf_pmf(df, dist, y, strategy=strategy)
    # §6.1 Rung C: warp each PIT draw through the served whole-CDF map g (identity unless the
    # cell persisted a PITRecalKnots column), so Gate 4 scores the recalibrated predictive.
    upper = _apply_pit_recal_by_row(df, cdf)
    if not np.any(pmf > 0):
        return [upper]
    # For F*=g∘F, map the two sides of a discrete jump before randomizing it:
    # F*(y-) + V[P*(Y=y)] = g(F(y)-p) + V[g(F(y))-g(F(y)-p)].  Applying g after
    # randomization is not equivalent when g is nonlinear across the atom.
    lower = _apply_pit_recal_by_row(df, cdf - pmf)
    rng = np.random.default_rng(RANDOMIZED_PIT_SEED)
    n = len(cdf)
    return [lower + rng.random(n) * (upper - lower) for _ in range(RANDOMIZED_PIT_DRAWS)]


def _randomized_pit_ks(df: pd.DataFrame, dist: str, y: np.ndarray, *, strategy: str) -> float:
    """Whole-CDF KS distance from Uniform of the randomized PIT — the Gate-4 statistic.

    One KS threshold spans continuous and count cells because the randomized PIT (see
    :func:`_randomized_pit_draws`) is exactly Uniform under calibration for either; the
    non-randomized mid-PIT would fail well-calibrated count cells on discreteness alone.
    Averaged over the seeded draws so the gate is reproducible.
    """
    draws = _randomized_pit_draws(df, dist, y, strategy=strategy)
    return float(np.mean([_ks_uniform(u) for u in draws]))


def _gate4_pit_ks_threshold(n: int) -> float:
    """Per-cell Gate-4 bound: ``max(δ, 1.358/√n)`` — the larger of the effect-size floor
    (worst-case alt-line mispricing ``δ`` ≈ the vig) and the cell's KS α=0.05 critical
    value (never fail a cell below the miscalibration its ``n`` can resolve).
    """
    if n <= 0:
        return float("nan")
    return max(_GATE4_PIT_KS_DELTA, _GATE4_KS_NOISE_COEF / float(np.sqrt(n)))


def _dispersion_diagnostics(
    df: pd.DataFrame, dist: str, actual: np.ndarray, *, strategy: str
) -> tuple[float, float, float, float]:
    """Gate-4 statistic + reported triple: ``(pit_ks, tail_pit_ks, central50, central80)``.

    ``pit_ks`` is the whole-CDF randomized-PIT KS distance from Uniform — the Gate-4 ship
    statistic (the worst-case alt-line mispricing). ``tail_pit_ks`` is the same statistic
    restricted to the over-tail (:func:`_tail_ks_uniform`): reported, not a ship term, it
    names the alt-OVER mispricing the whole-CDF sup can net away. The two central-interval
    coverages name the *direction* a KS cannot: a coverage below its nominal level
    (0.50 / 0.80) means the predictive is too narrow (under-dispersed), above means too
    wide. Coverage is nominal-lumpy on the discrete count families (integer-quantile
    endpoints), exact on the continuous SkewNormal / Mixture cells.
    """
    draws = _randomized_pit_draws(df, dist, actual, strategy=strategy)
    pit_ks = float(np.mean([_ks_uniform(u) for u in draws]))
    tail_pit_ks = float(np.mean([_tail_ks_uniform(u) for u in draws]))
    lo50 = _pred_ppf(df, dist, 0.25, strategy=strategy)
    hi50 = _pred_ppf(df, dist, 0.75, strategy=strategy)
    lo80 = _pred_ppf(df, dist, 0.10, strategy=strategy)
    hi80 = _pred_ppf(df, dist, 0.90, strategy=strategy)
    cov50 = float(np.mean((actual >= lo50) & (actual <= hi50)))
    cov80 = float(np.mean((actual >= lo80) & (actual <= hi80)))
    return pit_ks, tail_pit_ks, cov50, cov80


def _gate4_iqr_spread(
    actual: np.ndarray,
    pred: np.ndarray,
    *,
    df: pd.DataFrame | None = None,
    dist: str | None = None,
    strategy: str | None = None,
) -> tuple[float, float, float]:
    """Gate 4 — IQR spread (compression) over the full population.

    When ``df`` + ``dist`` are supplied (the typical real-cell call from
    :func:`gate_row`), the predicted IQR is the **pooled analytical IQR** of
    the per-row predictive distribution — `_iqr_pred_analytical`. Without them
    (oracle row, legacy synthetic frames) the predicted IQR falls back to the
    point estimator ``_iqr(pred)`` so the oracle (`pred = actual`) keeps
    returning ``ratio = 1.0``.

    Degenerate handling (Ship 75 Step 0.4): when ``iqr_true = 0``, the
    ``iqr_pred = 0`` cell gets ``ratio = 1.0`` (perfectly-matched degenerate
    truth), but ``iqr_pred > 0`` gets ``ratio = inf`` (the gate fails — model
    spreads where truth is point-mass).
    """
    iqr_true = _iqr(actual)
    if df is not None and dist is not None:
        iqr_pred = _iqr_pred_analytical(df, dist, strategy=strategy or _DECODE_FALLBACK_STRATEGY)
    else:
        iqr_pred = _iqr(pred)
    if iqr_true == 0:  # noqa: SIM108 — doubly-nested ternary is unreadable here
        ratio = 1.0 if iqr_pred == 0 else float("inf")
    else:
        ratio = iqr_pred / iqr_true
    return iqr_pred, iqr_true, ratio


_DECODE_FALLBACK_STRATEGY: str = "ratio_meanyr"
