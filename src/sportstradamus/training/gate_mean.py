"""Ship gates 2, 3 and 6: is the predicted mean right for stars, the bench and stable players?

Gates 2 and 3 compare the mean bias in the top-mean decile and the bottom-mean quartile with
that segment's outcome spread. Gate 6 is the anti-shrinkage check: a stable high-volume
player's prediction against trailing form, plus the calibration-in-the-large and count-bench
legs. See ``docs/ship_gate.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sportstradamus.helpers.bootstrap import _GATE1_SEED, _bootstrap_ratio_ci_clustered
from sportstradamus.training.predictive import _infer_dist_from_columns
from sportstradamus.training.testset import ACTUAL_COL, DECILE_COL, N_DECILES

# Bottom-mean QUARTILE = the bench segment (Gate 3); the top-mean DECILE (N_DECILES)
# is the star segment (Gate 2). Bench is pooled coarser on purpose — low-volume
# players generalize more than stars.
BOTTOM_QUARTILE_FRAC: float = 0.25

# Gate 6 (anti-shrinkage) — a sixth ship term applied to every cell. It catches a stable-star
# regression toward the global mean that the outcome-scored gates (g1-g5) can miss. The first
# case was the ratio_meanyr cohort: dividing the target by a 365-day MeanYr that conflates "high
# historical average" with "will regress" teaches a high-volume regression real games don't show,
# and g1-g5 — all scored against that same holdout — match its own suppressed stars (top-decile
# pred/Result ~ 1.0), blind to it. But the blind spot is general: g2's bias z divides by the
# outcome sigma, so on a high-variance stat a real proportional star shrinkage launders into a
# tiny z and passes. Gate 6 instead scores the model's STABLE top-MeanYr prediction against
# recent form (Mean10) — the one yardstick these artifacts don't suppress — and fails the cell
# when it sits below the causal real-game floor. The corr anchor (not the normalization or
# family) scopes it. [research-analyst brief, 2026-06-19; scope widened to all cells 2026-06-21]
# A "stable" player = recent form within this band of the season baseline; real production
# tracks recent form for them (noisy windows mean-revert, stable ones don't).
_GATE6_STABLE_BAND: float = 0.12  # |Mean10/MeanYr - 1| <= this
# corr(Mean10, Result) anchor with hysteresis: recent form is a valid yardstick only above it
# (exempts MIN ~0.3-0.5 and bursty counts, retains FGA/PR/PRA ~0.6). Two thresholds form a
# deadband so a near-0.55 cell can't flip ship state on a retrain wobble: a fresh cell starts
# being judged at FIRE_ON; a cell whose recent-form leg fired last run keeps being judged down to
# KEEP_ON. Below KEEP_ON (or no prior fire) the recent-form leg is exempt.
_GATE6_FIRE_ON: float = 0.58
_GATE6_KEEP_ON: float = 0.52
# Over-leg guard: count/ZINB bench over-prediction is only testable where the stable bench's
# realized mean clears this — below it Σ Result → 0 and the ratio is discreteness, not a defect.
_GATE6_OVER_MIN_MEAN: float = 1.0

# Below this many stable stars the cell is too sparse to test -> auto-pass (tiny NFL cells).
_GATE6_MIN_STAR_ROWS: int = 30
# Stable-form star floor the gate enforces: a stable high-volume player's served EV as a
# fraction of trailing-10 form. The causal value from the league gamelogs (6 WNBA / NBA / NFL
# seasons) runs ~0.99 and stat-invariant across basketball, but the gate floor sits below it to
# tolerate ~5% star shrinkage before failing (owner call 2026-06-21); NFL position-mixed yardage
# runs ~0.94. Recompute the causal value when the gamelog grows by a season.
_GATE6_STAR_REF_BASKETBALL: float = 0.95
_GATE6_STAR_REF_NFL: float = 0.94


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation, NaN-safe for degenerate (zero-variance) inputs."""
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _segment_masks(df: pd.DataFrame, n_deciles: int = N_DECILES) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(star_mask, bench_mask)`` boolean arrays over ``df`` rows by ``MeanYr``.

    ``star`` = the top-mean decile (value-quantile threshold, ties included); ``bench``
    = the bottom-mean quartile (:data:`BOTTOM_QUARTILE_FRAC`, rank-based equal-frequency
    so it is never empty on tiny frames). Shared by ``scorecard.scorecard`` and the segment
    gates (:func:`_gate23_segment_match`) so both slice players identically.
    """
    star_mask = (df[DECILE_COL] >= df[DECILE_COL].quantile(1 - 1 / n_deciles)).to_numpy()
    rank = df[DECILE_COL].rank(method="first").to_numpy()
    n_bottom = max(1, int(np.ceil(BOTTOM_QUARTILE_FRAC * len(df))))
    bench_mask = rank <= n_bottom
    return star_mask, bench_mask


def _gate23_segment_match(
    pred: np.ndarray, actual: np.ndarray, mask: np.ndarray
) -> tuple[float, float, float, float, float]:
    """Gates 2/3 — bias-vs-spread match of predicted vs true mean on one segment.

    Returns ``(pred_mean, true_mean, abs_diff, sigma, z)`` where ``sigma =
    std(actual[mask], ddof=1)`` is the within-segment spread of true outcomes and
    ``z = abs_diff / sigma`` measures the bias in units of that spread. The
    denominator is the segment's STANDARD DEVIATION, not its standard error
    (``sigma / sqrt(N)``) — Gate 3's bench segment has hundreds-to-thousands of
    low-variance rows, so SE collapses to ~0 and the gate would fire on a negligible
    bias; sigma keeps the yardstick at "what a typical event in the segment looks
    like" regardless of N. ``sigma`` / ``z`` are ``nan`` for an empty or zero-variance
    segment.
    """
    seg_pred = pred[mask]
    seg_actual = actual[mask]
    n = len(seg_actual)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    pred_mean = float(seg_pred.mean())
    true_mean = float(seg_actual.mean())
    abs_diff = abs(pred_mean - true_mean)
    sigma = float(np.std(seg_actual, ddof=1)) if n > 1 else float("nan")
    z = abs_diff / sigma if sigma and np.isfinite(sigma) and sigma > 0 else float("nan")
    return pred_mean, true_mean, abs_diff, sigma, z


def _raw_segment_z(
    df: pd.DataFrame, actual: np.ndarray, star_mask: np.ndarray, bench_mask: np.ndarray
) -> tuple[float | None, float | None]:
    """Star/bench bias z's computed on the raw model mean ``EV`` — reported beside the
    fused ship gates.

    Gates 2/3 score the fused ``Blended_EV`` (what the parlay actually drafts); this is the
    same z on the raw ``EV``, the model-compression view book fusion masks, so a passing
    cell shows whether the model itself is uncompressed or the book is carrying it. Returns
    ``(None, None)`` for a frame without an ``EV`` column.
    """
    if "EV" not in df.columns:
        return None, None
    raw = _zero_inflated_mean(df, df["EV"].to_numpy(dtype=float))
    return (
        _gate23_segment_match(raw, actual, star_mask)[4],
        _gate23_segment_match(raw, actual, bench_mask)[4],
    )


def _zero_inflated_mean(df: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    """Recover E[Y] = (1 - π)·μ for the bias gates on zero-inflated count cells.

    ZINB/ZAGamma and gated SkewNormal store the BASE-distribution mean in ``EV``: the betting path factors
    the zero-inflation gate out of EV and reapplies it only when pricing over/under
    probabilities (``get_odds``). Gates 2/3 compare the predicted mean against the
    zero-INCLUSIVE empirical mean, so they must reapply the gate too — otherwise the
    prediction is overstated by ``1/(1-π)``, inflating the bias most where the gate is
    large (bench players; star goal-line backs). An ungated SkewNormal has no ``Gate``
    column and therefore remains unchanged.
    """
    if _infer_dist_from_columns(df) in ("ZINB", "ZAGamma", "SkewNormal") and "Gate" in df:
        return pred * (1.0 - df["Gate"].to_numpy(dtype=float))
    return pred


def _gate6_anchored(corr: float, prior_g6_fired: bool | None) -> bool:
    if not np.isfinite(corr):
        return False
    if corr >= _GATE6_FIRE_ON:
        return True
    return corr >= _GATE6_KEEP_ON and bool(prior_g6_fired)


_GATE6_BLANK_LEGS: dict[str, float | None] = {
    "g6_recent_corr": None,
    "g6_star_ratio": None,
    "g6_star_ci_hi": None,
    "g6_star_ref": None,
    "g6_citl_ratio": None,
    "g6_citl_ci_hi": None,
    "g6_over_ratio": None,
    "g6_over_ci_lo": None,
}


def _gate6_legs(
    df: pd.DataFrame,
    pred_col: str,
    *,
    league: str,
    prior_g6_fired: bool | None = None,
) -> dict[str, float | None]:
    """Gate 6 (anti-shrinkage): three one-sided legs on the stable top/bottom-MeanYr segments.

    Each leg reads the served ``pred_col`` (so all are normalization- and family-agnostic):

    * **recent-form** (star vs ``Mean10``): the original leg, gated by the corr anchor with
      hysteresis — catches the ``ratio_meanyr`` holdout-corruption class CITL is blind to.
    * **CITL-under** (star vs ``Result``): calibration-in-the-large, run on *every* cell (the
      outcome is a valid yardstick without the anchor) — catches outcome under-shrinkage that
      Gate 2's σ-normalization launders.
    * **over** (bench vs ``Result``): count/ZINB bench over-prediction, guarded by a realized
      segment-mean floor so it can't fire on degenerate rare counts.

    Returns the ``g6_*`` measurement subset; a leg's keys are ``None`` where it can't or shouldn't
    test (the gate auto-passes a blank leg).
    """
    if not {"Mean10", "Player"}.issubset(df.columns):
        return dict(_GATE6_BLANK_LEGS)
    work = df[(df[DECILE_COL] > 0) & (df["Mean10"] > 0)]
    meanyr = work[DECILE_COL].to_numpy()
    mean10 = work["Mean10"].to_numpy()
    result = work[ACTUAL_COL].to_numpy()
    pred = _zero_inflated_mean(work, work[pred_col].to_numpy(dtype=float))
    players = work["Player"].to_numpy()
    rng = np.random.default_rng(_GATE1_SEED)
    out = dict(_GATE6_BLANK_LEGS)

    corr = _corr(mean10, result)
    out["g6_recent_corr"] = corr if np.isfinite(corr) else None

    stable = np.abs(mean10 / meanyr - 1.0) <= _GATE6_STABLE_BAND
    star = stable & (meanyr >= np.quantile(meanyr, 1.0 - BOTTOM_QUARTILE_FRAC))
    if int(star.sum()) >= _GATE6_MIN_STAR_ROWS:
        citl, _, citl_hi = _bootstrap_ratio_ci_clustered(
            pred[star], result[star], players[star], rng
        )
        out["g6_citl_ratio"], out["g6_citl_ci_hi"] = citl, citl_hi
        if _gate6_anchored(corr, prior_g6_fired):
            ratio, _, ratio_hi = _bootstrap_ratio_ci_clustered(
                pred[star], mean10[star], players[star], rng
            )
            out["g6_star_ratio"], out["g6_star_ci_hi"] = ratio, ratio_hi
            out["g6_star_ref"] = (
                _GATE6_STAR_REF_NFL if league == "NFL" else _GATE6_STAR_REF_BASKETBALL
            )

    if _infer_dist_from_columns(df) in ("NegBin", "ZINB", "DPO"):
        bench = stable & (meanyr <= np.quantile(meanyr, BOTTOM_QUARTILE_FRAC))
        if (
            int(bench.sum()) >= _GATE6_MIN_STAR_ROWS
            and result[bench].mean() >= _GATE6_OVER_MIN_MEAN
        ):
            over, over_lo, _ = _bootstrap_ratio_ci_clustered(
                pred[bench], result[bench], players[bench], rng
            )
            out["g6_over_ratio"], out["g6_over_ci_lo"] = over, over_lo
    return out
