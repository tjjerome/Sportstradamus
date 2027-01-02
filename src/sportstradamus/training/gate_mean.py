"""Ship gates 2, 3 and 6: is the predicted mean right for stars, the bench and stable players?

Gates 2 and 3 compare the mean bias in the top-mean decile and the bottom-mean quartile with
that segment's outcome spread. Gate 6 is the anti-shrinkage check: a stable high-volume
player's prediction against trailing form, plus the calibration-in-the-large and count-bench
legs. See ``docs/ship_gate.md``.
"""

from __future__ import annotations

import functools
import importlib.resources as pkg_resources
from pathlib import Path

import numpy as np
import pandas as pd

from sportstradamus import data
from sportstradamus.helpers.bootstrap import GATE_SEED, bootstrap_ratio_ci_clustered
from sportstradamus.training.predictive import infer_dist_from_columns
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
GATE6_STABLE_BAND: float = 0.12  # |Mean10/MeanYr - 1| <= this
# corr(Mean10, Result) anchor with hysteresis: recent form is a valid yardstick only above it
# (exempts MIN ~0.3-0.5 and bursty counts, retains FGA/PR/PRA ~0.6). Two thresholds form a
# deadband so a near-0.55 cell can't flip ship state on a retrain wobble: a fresh cell starts
# being judged at FIRE_ON; a cell whose recent-form leg fired last run keeps being judged down to
# KEEP_ON. Below KEEP_ON (or no prior fire) the recent-form leg is exempt.
GATE6_FIRE_ON: float = 0.58
_GATE6_KEEP_ON: float = 0.52
# Over-leg guard: count/ZINB bench over-prediction is only testable where the stable bench's
# realized mean clears this — below it Σ Result → 0 and the ratio is discreteness, not a defect.
_GATE6_OVER_MIN_MEAN: float = 1.0

# Below this many stable stars the cell is too sparse to test -> auto-pass (tiny NFL cells).
_GATE6_MIN_STAR_ROWS: int = 30
# The cached training matrices, a file a cell: recent games with the form a player brought to each.
MATRIX_DIR = Path(str(pkg_resources.files(data) / "training_data"))
_FORM_COLUMNS = ["Mean10", DECILE_COL, ACTUAL_COL]
# Star shrinkage the gate allows below what a league's stable stars keep of their form (owner call
# 2026-06-21, basketball's 0.98 held to 0.95). The NFL's reference has always been the kept share
# itself: position-mixed yardage regresses more, and an allowance on top would loosen its gate.
_GATE6_STAR_ALLOWANCE: float = 0.03
_GATE6_NO_ALLOWANCE: frozenset[str] = frozenset({"NFL"})


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation, NaN-safe for degenerate (zero-variance) inputs."""
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def segment_masks(df: pd.DataFrame, n_deciles: int = N_DECILES) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(star_mask, bench_mask)`` boolean arrays over ``df`` rows by ``MeanYr``.

    ``star`` = the top-mean decile (value-quantile threshold, ties included); ``bench``
    = the bottom-mean quartile (:data:`BOTTOM_QUARTILE_FRAC`, rank-based equal-frequency
    so it is never empty on tiny frames). Shared by ``scorecard.scorecard`` and the segment
    gates (:func:`gate23_segment_match`) so both slice players identically.
    """
    star_mask = (df[DECILE_COL] >= df[DECILE_COL].quantile(1 - 1 / n_deciles)).to_numpy()
    rank = df[DECILE_COL].rank(method="first").to_numpy()
    n_bottom = max(1, int(np.ceil(BOTTOM_QUARTILE_FRAC * len(df))))
    bench_mask = rank <= n_bottom
    return star_mask, bench_mask


def gate23_segment_match(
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


def raw_segment_z(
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
    raw = zero_inflated_mean(df, df["EV"].to_numpy(dtype=float))
    return (
        gate23_segment_match(raw, actual, star_mask)[4],
        gate23_segment_match(raw, actual, bench_mask)[4],
    )


def zero_inflated_mean(df: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    """Recover E[Y] = (1 - π)·μ for the bias gates on zero-inflated count cells.

    ZINB/ZAGamma and gated SkewNormal store the BASE-distribution mean in ``EV``: the betting path factors
    the zero-inflation gate out of EV and reapplies it only when pricing over/under
    probabilities (``get_odds``). Gates 2/3 compare the predicted mean against the
    zero-INCLUSIVE empirical mean, so they must reapply the gate too — otherwise the
    prediction is overstated by ``1/(1-π)``, inflating the bias most where the gate is
    large (bench players; star goal-line backs). An ungated SkewNormal has no ``Gate``
    column and therefore remains unchanged.
    """
    if infer_dist_from_columns(df) in ("ZINB", "ZAGamma", "SkewNormal") and "Gate" in df:
        return pred * (1.0 - df["Gate"].to_numpy(dtype=float))
    return pred


def _gate6_anchored(corr: float, prior_g6_fired: bool | None) -> bool:
    if not np.isfinite(corr):
        return False
    if corr >= GATE6_FIRE_ON:
        return True
    return corr >= _GATE6_KEEP_ON and bool(prior_g6_fired)


def _stable(meanyr: np.ndarray, mean10: np.ndarray) -> np.ndarray:
    return np.abs(mean10 / meanyr - 1.0) <= GATE6_STABLE_BAND


def _stable_stars(meanyr: np.ndarray, mean10: np.ndarray) -> np.ndarray:
    """Mask of the stable players in the top-MeanYr quartile, the recent-form leg's segment."""
    return _stable(meanyr, mean10) & (meanyr >= np.quantile(meanyr, 1.0 - BOTTOM_QUARTILE_FRAC))


@functools.cache
def star_reference(league: str) -> float | None:
    """The least a stable star of ``league`` may be served at, as a share of trailing-10 form.

    Measured on the league's training matrices: over the gate's own segment, the games' results
    summed over the form brought to them, averaged by star games over the markets recent form
    tracks, less the shrinkage the owner allows. ``None`` where the league has no such market.
    Cached: a run that rewrites matrices clears it (``report.write_model_stats``).
    """
    markets = []
    for path in sorted(MATRIX_DIR.glob(f"{league}_*.parquet")):
        if path.stem == f"{league}_corr":
            continue
        matrix = pd.read_parquet(path, columns=_FORM_COLUMNS)
        matrix = matrix[(matrix[DECILE_COL] > 0) & (matrix["Mean10"] > 0)]
        mean10, result = matrix["Mean10"].to_numpy(), matrix[ACTUAL_COL].to_numpy()
        star = _stable_stars(matrix[DECILE_COL].to_numpy(), mean10)
        corr = pearson_corr(mean10, result)
        if corr >= _GATE6_KEEP_ON and star.sum() >= _GATE6_MIN_STAR_ROWS:
            markets.append((corr, result[star].sum() / mean10[star].sum(), star.sum()))
    # A league whose best market slips under FIRE_ON still needs a yardstick: its cell is judged
    # down to KEEP_ON when it fired last run.
    markets = [m for m in markets if m[0] >= GATE6_FIRE_ON] or markets
    if not markets:
        return None
    _, kept, games = zip(*markets, strict=True)
    allowance = 0.0 if league in _GATE6_NO_ALLOWANCE else _GATE6_STAR_ALLOWANCE
    return float(np.average(kept, weights=games)) - allowance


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


def gate6_legs(
    df: pd.DataFrame,
    pred_col: str,
    *,
    league: str,
    prior_g6_fired: bool | None = None,
) -> dict[str, float | None]:
    """Gate 6 (anti-shrinkage): three one-sided legs on the stable top/bottom-MeanYr segments.

    Each leg reads the served ``pred_col`` (so all are normalization- and family-agnostic):

    * **recent-form** (star vs ``Mean10``): the original leg, gated by the corr anchor with
      hysteresis and held to :func:`star_reference` — catches the ``ratio_meanyr``
      holdout-corruption class CITL is blind to.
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
    pred = zero_inflated_mean(work, work[pred_col].to_numpy(dtype=float))
    players = work["Player"].to_numpy()
    rng = np.random.default_rng(GATE_SEED)
    out = dict(_GATE6_BLANK_LEGS)

    corr = pearson_corr(mean10, result)
    out["g6_recent_corr"] = corr if np.isfinite(corr) else None

    star = _stable_stars(meanyr, mean10)
    if int(star.sum()) >= _GATE6_MIN_STAR_ROWS:
        citl, _, citl_hi = bootstrap_ratio_ci_clustered(
            pred[star], result[star], players[star], rng
        )
        out["g6_citl_ratio"], out["g6_citl_ci_hi"] = citl, citl_hi
        star_ref = star_reference(league) if _gate6_anchored(corr, prior_g6_fired) else None
        if star_ref is not None:
            ratio, _, ratio_hi = bootstrap_ratio_ci_clustered(
                pred[star], mean10[star], players[star], rng
            )
            out["g6_star_ratio"], out["g6_star_ci_hi"] = ratio, ratio_hi
            out["g6_star_ref"] = star_ref

    if infer_dist_from_columns(df) in ("NegBin", "ZINB", "DPO"):
        bench = _stable(meanyr, mean10) & (meanyr <= np.quantile(meanyr, BOTTOM_QUARTILE_FRAC))
        if (
            int(bench.sum()) >= _GATE6_MIN_STAR_ROWS
            and result[bench].mean() >= _GATE6_OVER_MIN_MEAN
        ):
            over, over_lo, _ = bootstrap_ratio_ci_clustered(
                pred[bench], result[bench], players[bench], rng
            )
            out["g6_over_ratio"], out["g6_over_ci_lo"] = over, over_lo
    return out
