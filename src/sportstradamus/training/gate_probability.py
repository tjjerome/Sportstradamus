"""Ship gates 1 and 5: does the over-probability match the book and is it calibrated?

Gate 1 is the paired Brier difference against the sportsbook quote, with a bootstrap interval
over whole game dates. Gate 5 is the equal-mass expected calibration error, debiased for its
finite-sample offset. Both score the probability at the posted line. See ``docs/ship_gate.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sportstradamus.helpers.bootstrap import (
    _GATE1_SEED,
    _bootstrap_mean_ci,
    _bootstrap_mean_ci_clustered,
)
from sportstradamus.helpers.training_quotes import AUTHENTIC, AUTHENTICITY_VALUES
from sportstradamus.training.calibration import _ONE_SE_MIN_CLUSTERS
from sportstradamus.training.labels import over_label
from sportstradamus.training.testset import ACTUAL_COL

# Gate 5 ECE bins. EQUAL-MASS (qcut) — distinct from the equal-WIDTH bins in
# training/fit_diagnostics.py:_expected_calibration_error; betting cares about calibration
# where the predicted-probability mass actually sits, so equal-mass is the right cut.
_ECE_BINS: int = 10

# Gate 5 debias — Roelofs (2022) "Mitigating Bias in Calibration Error
# Estimation". Equal-mass ECE is positively biased at finite N; the bias
# scales O(1/sqrt(N_bin)) and falsely fails ~45% of perfectly calibrated
# NFL-N≈240 cells per the lifecycle gate audit.
# Fix: bootstrap-estimate the null bias by drawing y ~ Bernoulli(p_model)
# and subtracting the mean of those null ECEs from the raw ECE.
_GATE5_DEBIAS_RESAMPLES: int = 200
# Distinct from _GATE1_SEED so the null draws don't correlate with the
# Gate-1 paired-Brier bootstrap on the same probabilities.
_GATE5_DEBIAS_SEED: int = 9173

# Probability clip mirrors training/pipeline.py:_PROBA_CLIP so Brier never sees
# exact 0 or 1 from either model or book.
_PROBA_CLIP: float = 1e-6


def _calibration_inputs(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(p_model, y)`` for the model-only calibration gate (Gate 5).

    Needs ``P`` (calibrated model over-probability), ``Line`` (the posted prop line)
    and ``Result`` to derive ``y`` (1 over, 0 under, 0.5 at a tie). Independent of the book's
    ``Odds`` — Gate 5 only asks whether the MODEL's own probabilities are calibrated
    to outcomes; it does not compare against the book. Returns ``None`` when ``P`` or
    ``Line`` is missing or every row is non-finite.
    """
    needed = {"P", "Line"}
    if not needed.issubset(df.columns):
        return None
    sub = df[["P", "Line", ACTUAL_COL]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) == 0:
        return None
    y = over_label(sub[ACTUAL_COL], sub["Line"])
    p_model = np.clip(sub["P"].to_numpy(), _PROBA_CLIP, 1 - _PROBA_CLIP)
    return p_model, y


def _sportsbook_rows(df: pd.DataFrame) -> pd.DataFrame | None:
    """Finite priced rows; on a provenance-bearing dump, explicit ``authentic`` quotes only."""
    if not {"P", "Odds", "Line"}.issubset(df.columns):
        return None
    columns = ["P", "Odds", "Line", ACTUAL_COL]
    if "QuoteAuthenticity" in df.columns:
        columns.append("QuoteAuthenticity")
    sub = df[columns].replace([np.inf, -np.inf], np.nan).dropna()
    if "QuoteAuthenticity" in sub.columns:
        if not sub["QuoteAuthenticity"].isin(AUTHENTICITY_VALUES).all():
            raise ValueError("scorecard received invalid quote authenticity")
        sub = sub.loc[sub["QuoteAuthenticity"].eq(AUTHENTIC)].drop(columns="QuoteAuthenticity")
    return sub if len(sub) else None


def _below_cluster_floor(df: pd.DataFrame, sub: pd.DataFrame) -> bool:
    key = "Player" if "Player" in df.columns else "Date"
    return df.loc[sub.index, key].nunique() < _ONE_SE_MIN_CLUSTERS


def _priced_rows(df: pd.DataFrame) -> pd.DataFrame | None:
    """Rows usable for the priced Brier gates: sportsbook-priced, finite book evidence.

    The single source of truth for which test rows enter Gate 1, so ancillary
    columns (Date and Player for the clustered bootstraps) align to the same rows.
    Provenance-bearing artifacts fail closed to explicit ``authentic`` quotes — a
    ``pickem`` quote is a real line priced at the platform's even payout, so beating
    it is beating a coin flip; legacy artifacts without provenance retain their
    historical finite-price behavior. A one-row book is no book: below
    :data:`~sportstradamus.training.calibration._ONE_SE_MIN_CLUSTERS` distinct
    players (dates when the dump has no ``Player``, as team markets cluster), the
    authentic set is too thin to score Gate 1 against — the same floor the blend-weight
    fit applies to its priced rows — and :func:`_book_thin` fails the gate instead.
    """
    sub = _sportsbook_rows(df)
    if sub is None or ("QuoteAuthenticity" in df.columns and _below_cluster_floor(df, sub)):
        return None
    return sub


def _book_thin(df: pd.DataFrame) -> bool:
    """Sportsbook rows priced the cell, but too few clusters to score Gate 1 against them.

    I6d's w guard (owner, 2026-10-27): such a cell fails Gate 1 instead of passing as
    book-less, because levelling can thin a quoted cell's book below the floor and a blank
    Gate 1 would then grant it full trust (the blend weight falls to 1.0 on the same floor).
    A cell with no authentic row at all, such as a pick'em-only fantasy cell, keeps the blank
    pass.
    """
    if "QuoteAuthenticity" not in df.columns:
        return False
    sub = _sportsbook_rows(df)
    return sub is not None and _below_cluster_floor(df, sub)


def _brier_inputs(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Index] | None:
    """Return ``(p_model, p_book, y, index)`` for the priced Brier gates, or None.

    Layers the book's ``Odds`` (book under-probability ⇒ book over = ``1 - Odds``) on
    top of :func:`_calibration_inputs`. The row set is re-filtered to drop rows with
    non-finite ``Odds`` (so the Brier and ECE row sets can differ when some events
    have a posted line but no book quote). Returns ``None`` when ``Odds`` is missing
    entirely, every priced row is non-finite, or the priced rows fall below the
    cluster floor. Shared by :func:`_brier_skill_score` and Gate 1
    (:func:`_gate1_brier_ci`); ``index`` is the surviving-row index so callers can align
    ancillary columns (Date, Player) to the same rows without re-deriving the filter.
    """
    sub = _priced_rows(df)
    if sub is None:
        return None
    y = over_label(sub[ACTUAL_COL], sub["Line"])
    p_model = np.clip(sub["P"].to_numpy(), _PROBA_CLIP, 1 - _PROBA_CLIP)
    p_book = np.clip(1.0 - sub["Odds"].to_numpy(), _PROBA_CLIP, 1 - _PROBA_CLIP)
    return p_model, p_book, y, sub.index


def _brier_skill_score(df: pd.DataFrame) -> float | None:
    """1 - brier(model_P) / brier(book_over) on the test set, or None if cols absent.

    Informational summary kept on the :class:`Scorecard` / run log; the Gate-1 ship
    signal is the paired bootstrap CI in :func:`_gate1_brier_ci`, not this ratio.
    """
    inputs = _brier_inputs(df)
    if inputs is None:
        return None
    p_model, p_book, y, _ = inputs
    brier_model = float(np.mean((p_model - y) ** 2))
    brier_book = float(np.mean((p_book - y) ** 2))
    if brier_book <= 0:
        return None
    return 1.0 - brier_model / brier_book


def _standalone_g1_hi(
    df: pd.DataFrame, p_book: np.ndarray, y: np.ndarray, index: pd.Index, dates: np.ndarray
) -> float | None:
    """Gate-1 CI upper bound for the *pre-blend* model probabilities (``P_standalone``).

    Scored on the same priced rows as the fused gate (``index`` from
    :func:`_brier_inputs`) against the same book, resampling the same game ``dates``,
    so the two upper bounds are directly comparable: it shows whether the standalone
    model or the book carries the fused pass. Report-only — never a ship term.
    ``None`` when the column is absent (CSVs predating the dump).
    """
    if "P_standalone" not in df.columns:
        return None
    p_sa = np.clip(df.loc[index, "P_standalone"].to_numpy(), _PROBA_CLIP, 1 - _PROBA_CLIP)
    return _gate1_brier_ci(p_sa, p_book, y, dates)[2]


def _gate1_brier_ci(
    p_model: np.ndarray, p_book: np.ndarray, y: np.ndarray, dates: np.ndarray
) -> tuple[float, float, float]:
    """Gate 1's ship CI of the per-event (model - book) Brier difference.

    ``d_i = (p_model_i - y_i)^2 - (p_book_i - y_i)^2``. Lower Brier is better, so a
    bootstrap-mean CI entirely below 0 means the model beats the book. One slate's rows
    share game-level shocks, so resampling whole game ``dates`` widens the bound where
    dates are few. Over very few dates that bootstrap collapses instead (three dates allow
    ten distinct resamples) and can read narrower than the row bootstrap, so the interval
    with the larger upper bound decides. Returns ``(mean, ci_lo, ci_hi)``.
    """
    d = (p_model - y) ** 2 - (p_book - y) ** 2
    by_rows = _bootstrap_mean_ci(d, np.random.default_rng(_GATE1_SEED))
    by_dates = _bootstrap_mean_ci_clustered(d, dates, np.random.default_rng(_GATE1_SEED))
    return max(by_rows, by_dates, key=lambda ci: ci[2])


def _gate1_brier_ci_clustered(
    p_model: np.ndarray, p_book: np.ndarray, y: np.ndarray, cluster_ids: np.ndarray
) -> tuple[float, float, float]:
    """Gate 1 paired Brier CI under a player-clustered bootstrap (reported, never decisive)."""
    d = (p_model - y) ** 2 - (p_book - y) ** 2
    return _bootstrap_mean_ci_clustered(d, cluster_ids, np.random.default_rng(_GATE1_SEED))


def _gate5_ece_equal_mass(p_model: np.ndarray, y: np.ndarray, n_bins: int = _ECE_BINS) -> float:
    """Gate 5 — equal-mass expected calibration error.

    Bins ``p_model`` into ``n_bins`` equal-mass bins (``pd.qcut``) and returns the
    mass-weighted ``sum_b (n_b / N) * |mean(p_model in b) - mean(y in b)|``. Equal
    MASS (not equal width as in training/fit_diagnostics.py) so the bins track where the
    predicted-probability mass actually sits. Returns ``nan`` for an empty input.
    """
    total = len(p_model)
    if total == 0:
        return float("nan")
    # duplicates="drop" collapses ties (e.g. a spike of identical probabilities, or
    # the oracle's 0 / 0.5 / 1 label) into fewer bins rather than raising. A fully
    # degenerate vector (all probabilities equal) leaves no valid edges -> qcut
    # returns all-NaN; fall back to a single bin over every row.
    bins = np.asarray(pd.qcut(p_model, n_bins, labels=False, duplicates="drop"), dtype=float)
    valid = ~np.isnan(bins)
    if not valid.any():
        return abs(float(p_model.mean()) - float(y.mean()))
    ece = 0.0
    for b in np.unique(bins[valid]):
        m = bins == b
        n = int(m.sum())
        ece += (n / total) * abs(float(p_model[m].mean()) - float(y[m].mean()))
    return float(ece)


def _ece_debias_offset(
    p_model: np.ndarray,
    *,
    n_resamples: int = _GATE5_DEBIAS_RESAMPLES,
    rng: np.random.Generator | None = None,
) -> float:
    """Roelofs (2022) Monte-Carlo bias correction for the equal-mass ECE.

    The binned ECE estimator is positively biased at finite N — even a
    perfectly calibrated model produces ``_gate5_ece_equal_mass > 0``
    because sampling noise in each bin's mean-``y`` inflates
    ``|mean_p - mean_y|``. Per the lifecycle gate audit this falsely fails up
    to 44.6 % of perfectly calibrated NFL-N≈240 cells.

    The fix: estimate the bias as the expected ECE under the null
    hypothesis that ``p_model`` IS the calibration, by drawing
    ``y ~ Bernoulli(p_model)`` ``n_resamples`` times and averaging the
    resulting ECEs. Subtract that offset from the raw ECE in
    :func:`_gate5_ece_debiased`. Returns ``nan`` on empty input.
    """
    if rng is None:
        rng = np.random.default_rng(_GATE5_DEBIAS_SEED)
    p = np.clip(np.asarray(p_model, dtype=float), 0.0, 1.0)
    if len(p) == 0:
        return float("nan")
    eces = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        y_null = (rng.uniform(size=len(p)) < p).astype(float)
        eces[i] = _gate5_ece_equal_mass(p, y_null)
    return float(np.nanmean(eces))


def _gate5_ece_debiased(
    p_model: np.ndarray,
    y: np.ndarray,
    *,
    n_resamples: int = _GATE5_DEBIAS_RESAMPLES,
    rng: np.random.Generator | None = None,
) -> float:
    """Raw equal-mass ECE minus the Roelofs (2022) null-distribution offset.

    ``raw_ECE - mean_null_ECE`` removes the binning-noise floor while
    preserving genuine miscalibration signal. Falls back to the raw ECE
    if either term is non-finite (degenerate inputs).
    """
    raw = _gate5_ece_equal_mass(p_model, y)
    if not np.isfinite(raw):
        return raw
    offset = _ece_debias_offset(p_model, n_resamples=n_resamples, rng=rng)
    if not np.isfinite(offset):
        return raw
    return float(raw - offset)
