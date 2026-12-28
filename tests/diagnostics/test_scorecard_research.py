"""Research-brief pins for ``training.scorecard``, moved out of the golden gate.

The analytical Gate-4 IQR audit (``/tmp/researcher_g4_audit.md``), the debiased-ECE and
Memmel paired-Sharpe work from the lifecycle gate audit, the supersede gate's S1-S3 research
path, the SkewNormal dispersion-skew fits, ``min_gate_slack`` (the sweep's objective), the
structural receiving-v3 scorecard contract and the Mixture family. ``test_scorecard.py``
keeps one representative per gate family.
"""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from scipy.stats import kstest

from sportstradamus.training import group_conditional_cdf as receiving
from sportstradamus.training.gate_probability import (
    ece_debias_offset,
    gate5_ece_debiased,
    gate5_ece_equal_mass,
)
from sportstradamus.training.gate_rows import compute_gates, decode_strategy_for_frame, gate_row
from sportstradamus.training.gate_shape import (
    gate4_iqr_spread,
    randomized_pit_draws,
    randomized_pit_ks,
)
from sportstradamus.training.gate_thresholds import apply_thresholds, min_gate_slack
from sportstradamus.training.model_strategy import (
    STRATEGY_SIGNATURE_CSV_COLUMN,
    STRATEGY_STATUS_CSV_COLUMN,
    STRUCTURAL_STRATEGY_CSV_COLUMN,
    artifact_identity_columns,
    build_artifact_identity,
    get_strategy,
    strategy_controls,
)
from sportstradamus.training.predictive import (
    infer_dist_from_columns,
    iqr_pred_analytical,
    pred_cdf_pmf,
    pred_ppf,
)
from sportstradamus.training.scorecard import main
from sportstradamus.training.ship_config import TARGET_NORM_NONE
from sportstradamus.training.skewnorm_dispersion import (
    fit_skewnorm_dispersion_c,
    fit_skewnorm_dispersion_skew,
)
from sportstradamus.training.structural_strategies import TWO_PART_STRATEGY
from sportstradamus.training.supersede import (
    _memmel_sharpe_z,
    _supersede_paired_brier_ci,
    _supersede_paired_sharpe,
    _test_set_to_bet_frame,
    supersede_verdict,
)
from sportstradamus.training.testset import load_test_set

# The one-sided 5 % normal critical value the S3 paired Sharpe test is read against.
_S3_Z_MIN = 1.645
# The two-part calibrator's fixed probability pool, as a fitted blob persists it.
_FIXED_POOL = {
    "kind": "fixed_linear_probability_pool",
    "model_weight": 0.2,
    "book_weight": 0.8,
    "source": "policy_prior",
    "estimated": False,
    "authenticity": "Archived==True and Odds_synthetic is explicitly False",
    "missing_book": "unpooled_model_fallback",
}


def _game_dates(n: int) -> np.ndarray:
    """``n`` rows dealt round-robin over 100 game dates, written as the dumps write them."""
    return np.resize(pd.date_range("2025-10-01", periods=100).strftime("%Y-%m-%d"), n)


# Gate 4 analytical IQR (Operation Ship 75 Step 0.2) — pooled per-row q25/q75
# from the predicted distribution; replaces the broken point-IQR estimator on
# probabilistic markets. Brief at /tmp/researcher_g4_audit.md (Outcome B).


def _zinb_ppf(q, r, nb_p, gate):
    """The ZINB quantile the scorecard reads off a dump's ``R`` / ``NB_P`` / ``Gate`` columns."""
    frame = pd.DataFrame({"R": r, "NB_P": nb_p, "Gate": gate})
    return pred_ppf(frame, "ZINB", q, strategy="ratio_meanyr")


def test_zinb_ppf_zero_inflated_quantile_clips_to_zero():
    """Quantiles below the zero-inflation gate land at 0."""
    r = np.array([5.0, 5.0])
    nb_p = np.array([0.4, 0.4])
    gate = np.array([0.4, 0.4])  # 40% structural zeros
    # q=0.25 is well below π=0.4, so all rows return 0.
    out = _zinb_ppf(0.25, r, nb_p, gate)
    assert out.tolist() == [0.0, 0.0]


def test_zinb_ppf_above_gate_matches_rescaled_nbinom():
    """Above the gate the quantile inverts the rescaled NB tail."""
    from scipy.stats import nbinom

    r = np.array([5.0, 10.0])
    nb_p = np.array([0.4, 0.6])  # torch "probs"
    gate = np.array([0.2, 0.3])
    q = 0.75
    out = _zinb_ppf(q, r, nb_p, gate)
    # Reference: rescaled NB quantile per row.
    expected = np.array(
        [
            nbinom.ppf((q - 0.2) / (1 - 0.2), 5.0, 1.0 - 0.4),
            nbinom.ppf((q - 0.3) / (1 - 0.3), 10.0, 1.0 - 0.6),
        ]
    )
    assert np.allclose(out, expected)


def test_zinb_ppf_no_gate_matches_plain_nbinom():
    """gate=0 reduces ZINB to plain NB at every quantile."""
    from scipy.stats import nbinom

    r = np.array([5.0, 8.0, 12.0])
    nb_p = np.array([0.3, 0.5, 0.7])
    gate = np.zeros(3)
    for q in (0.25, 0.5, 0.75):
        out = _zinb_ppf(q, r, nb_p, gate)
        ref = nbinom.ppf(q, r, 1.0 - nb_p)
        assert np.allclose(out, ref), f"mismatch at q={q}"


def test_iqr_pred_analytical_negbin_matches_pooled_quantiles():
    """NegBin analytical IQR = IQR(concat(q25_per_row, q75_per_row))."""
    from scipy.stats import nbinom

    n = 500
    df = pd.DataFrame(
        {
            "R": np.full(n, 10.0),
            "NB_P": np.full(n, 0.5),
        }
    )
    iqr = iqr_pred_analytical(df, "NegBin", strategy="ratio_meanyr")
    # All rows identical → pooled IQR equals the per-row IQR.
    q25 = nbinom.ppf(0.25, 10.0, 0.5)
    q75 = nbinom.ppf(0.75, 10.0, 0.5)
    assert iqr == pytest.approx(q75 - q25, abs=1e-9)


def test_iqr_pred_analytical_zinb_brief_worked_example():
    """ZINB(π=0.3, r=5, p=0.4) — pooled IQR matches the manual computation.

    F_ZINB(0) = 0.3 + 0.7 * (1-0.4)^5 = 0.3 + 0.7 * 0.07776 = 0.3544
    F_ZINB(1) = 0.3 + 0.7 * nbinom.cdf(1, 5, 0.6) per scipy convention.
    Since q25=0.25 < 0.3544 the per-row q25 = 0.
    q75=0.75 → (0.75 - 0.3)/0.7 = 0.6429 → nbinom.ppf(0.6429, 5, 0.6).
    """
    from scipy.stats import nbinom

    n = 1000
    df = pd.DataFrame(
        {
            "R": np.full(n, 5.0),
            "NB_P": np.full(n, 0.4),
            "Gate": np.full(n, 0.3),
        }
    )
    iqr = iqr_pred_analytical(df, "ZINB", strategy="ratio_meanyr")
    q25 = 0.0
    q75 = float(nbinom.ppf((0.75 - 0.3) / (1 - 0.3), 5.0, 1.0 - 0.4))
    assert iqr == pytest.approx(q75 - q25, abs=1e-9)


def test_iqr_pred_analytical_skewnormal_ratio_strategy():
    """SkewNormal under ratio_meanyr: decoded_scale = SN_Scale * MeanYr."""
    from scipy.stats import skewnorm

    n = 500
    raw_loc = 1.0
    raw_scale = 0.5
    alpha = 2.0
    meanyr_value = 4.0
    df = pd.DataFrame(
        {
            "SN_Loc": np.full(n, raw_loc),
            "SN_Scale": np.full(n, raw_scale),
            "SN_Alpha": np.full(n, alpha),
            "MeanYr": np.full(n, meanyr_value),
            "Result": np.zeros(n),
            "EV": np.zeros(n),
        }
    )
    iqr = iqr_pred_analytical(df, "SkewNormal", strategy="ratio_meanyr")
    decoded_loc = raw_loc * meanyr_value
    decoded_scale = raw_scale * meanyr_value
    q25 = float(skewnorm.ppf(0.25, alpha, loc=decoded_loc, scale=decoded_scale))
    q75 = float(skewnorm.ppf(0.75, alpha, loc=decoded_loc, scale=decoded_scale))
    assert iqr == pytest.approx(q75 - q25, abs=1e-6)


def test_iqr_pred_analytical_skewnormal_centered_strategy_passes_scale_through():
    """centered_additive_* strategies leave SN_Scale alone (no MeanYr multiply)."""
    from scipy.stats import skewnorm

    n = 500
    raw_loc = 1.5
    raw_scale = 2.0
    alpha = -1.0
    df = pd.DataFrame(
        {
            "SN_Loc": np.full(n, raw_loc),
            "SN_Scale": np.full(n, raw_scale),
            "SN_Alpha": np.full(n, alpha),
            "Mean10": np.full(n, 4.0),  # location offset re-added to loc; IQR is location-free
            "MeanYr": np.full(n, 4.0),  # would change result under ratio_meanyr
        }
    )
    iqr = iqr_pred_analytical(df, "SkewNormal", strategy="centered_additive_mean10")
    q25 = float(skewnorm.ppf(0.25, alpha, loc=raw_loc, scale=raw_scale))
    q75 = float(skewnorm.ppf(0.75, alpha, loc=raw_loc, scale=raw_scale))
    assert iqr == pytest.approx(q75 - q25, abs=1e-6)


def test_iqr_pred_analytical_gamma_recovers_rate_from_ev():
    """Gamma analytical IQR uses scipy.stats.gamma; rate = Alpha / EV."""
    from scipy.stats import gamma as scipy_gamma

    n = 500
    a = 4.0
    rate = 2.0
    ev = a / rate
    df = pd.DataFrame(
        {
            "Alpha": np.full(n, a),
            "EV": np.full(n, ev),
        }
    )
    iqr = iqr_pred_analytical(df, "Gamma", strategy="ratio_meanyr")
    q25 = float(scipy_gamma.ppf(0.25, a, scale=1.0 / rate))
    q75 = float(scipy_gamma.ppf(0.75, a, scale=1.0 / rate))
    assert iqr == pytest.approx(q75 - q25, abs=1e-6)


def test_gate4_iqr_spread_back_compat_point_iqr_without_df():
    """Old signature (no df / dist / strategy) keeps point-IQR semantics — the
    oracle row (pred = actual) still returns ratio = 1.0 so existing assertions
    on `g4_iqr_ratio_oracle` carry over.
    """
    x = np.arange(100, dtype=float)
    _, _, ratio = gate4_iqr_spread(x, x)
    assert ratio == pytest.approx(1.0)


def test_gate4_iqr_spread_analytical_replaces_point_on_zinb():
    """When df + dist supplied, predicted IQR is the analytical pooled IQR.

    For a calibrated ZINB-like population, analytical IQR should match the
    actuals' IQR closely — the new gate stops measuring the point-prediction
    smoothing artifact.
    """
    from scipy.stats import nbinom

    rng = np.random.default_rng(1729)
    n = 4000
    r_arr = np.full(n, 5.0)
    p_arr = np.full(n, 0.4)
    gate_arr = np.zeros(n)
    # Calibrated actuals drawn from the matching NB.
    actuals = nbinom.rvs(5.0, 1.0 - 0.4, size=n, random_state=rng).astype(float)
    pred = np.full(n, float(actuals.mean()))  # point pred — smooth, deliberately
    df = pd.DataFrame({"Result": actuals, "EV": pred, "R": r_arr, "NB_P": p_arr, "Gate": gate_arr})
    iqr_pred, iqr_true, ratio = gate4_iqr_spread(
        actuals, pred, df=df, dist="ZINB", strategy="ratio_meanyr"
    )
    assert iqr_true > 0
    # Analytical pooled q75 - q25 on the matching NB should equal the actuals' IQR
    # (integer support; pooled bag of identical per-row q25/q75 gives that exact diff).
    expected_q25 = float(nbinom.ppf(0.25, 5.0, 1.0 - 0.4))
    expected_q75 = float(nbinom.ppf(0.75, 5.0, 1.0 - 0.4))
    assert iqr_pred == pytest.approx(expected_q75 - expected_q25, abs=1e-9)
    assert ratio > 0.5  # passes the gate


def test_gate4_iqr_spread_degenerate_zero_over_zero_ships():
    """IQR_true = 0 AND IQR_pred = 0 → ratio 1.0 (the 0/0 convention)."""
    n = 200
    actuals = np.zeros(n)
    # ZINB with extreme structural zeros → IQR_pred also 0.
    df = pd.DataFrame(
        {
            "Result": actuals,
            "EV": np.zeros(n),
            "R": np.full(n, 1.0),
            "NB_P": np.full(n, 0.01),  # tiny mass on >0
            "Gate": np.full(n, 0.99),  # 99% structural zeros
        }
    )
    iqr_pred, iqr_true, ratio = gate4_iqr_spread(
        actuals, np.zeros(n), df=df, dist="ZINB", strategy="ratio_meanyr"
    )
    assert iqr_true == 0.0
    assert iqr_pred == 0.0
    assert ratio == pytest.approx(1.0)


def test_gate4_iqr_spread_degenerate_nonzero_pred_zero_true_fails():
    """IQR_pred > 0 but IQR_true = 0 → ratio = inf (the gate fails)."""
    from scipy.stats import nbinom

    n = 200
    actuals = np.zeros(n)  # truth is fully zero
    df = pd.DataFrame(
        {
            "Result": actuals,
            "EV": np.full(n, 1.0),
            "R": np.full(n, 5.0),
            "NB_P": np.full(n, 0.5),
            "Gate": np.zeros(n),
        }
    )
    iqr_pred, iqr_true, ratio = gate4_iqr_spread(
        actuals, np.full(n, 1.0), df=df, dist="ZINB", strategy="ratio_meanyr"
    )
    assert iqr_true == 0.0
    assert iqr_pred > 0
    # NB(5, 0.5) actuals at NB_P=0.5 have IQR > 0; pred can't match a degenerate truth.
    assert np.isinf(ratio)
    # Confirm scipy NB IQR is non-zero for this parameterization (sanity).
    assert nbinom.ppf(0.75, 5.0, 0.5) > nbinom.ppf(0.25, 5.0, 0.5)


def test_infer_dist_from_columns_dispatches_by_param_columns():
    """Distribution family inferred from the per-row param columns present."""
    sn = pd.DataFrame({"SN_Loc": [1.0], "SN_Scale": [0.5], "SN_Alpha": [0.0]})
    nb = pd.DataFrame({"R": [5.0], "NB_P": [0.4]})
    zinb = pd.DataFrame({"R": [5.0], "NB_P": [0.4], "Gate": [0.2]})
    gamma = pd.DataFrame({"Alpha": [4.0], "EV": [2.0]})
    zagamma = pd.DataFrame({"Alpha": [4.0], "EV": [2.0], "Gate": [0.3]})
    bare = pd.DataFrame({"Result": [0.0], "EV": [1.0]})
    assert infer_dist_from_columns(sn) == "SkewNormal"
    assert infer_dist_from_columns(nb) == "NegBin"
    assert infer_dist_from_columns(zinb) == "ZINB"
    assert infer_dist_from_columns(gamma) == "Gamma"
    assert infer_dist_from_columns(zagamma) == "ZAGamma"
    assert infer_dist_from_columns(bare) is None


def test_gate_row_uses_analytical_g4_when_dist_columns_present():
    """gate_row auto-detects ZINB columns and routes G4 through the analytical path.

    On a synthetic calibrated ZINB-like frame, the analytical g4_iqr_pred should
    differ from the point IQR of EV (which is degenerate at the mean).
    """
    from scipy.stats import nbinom

    rng = np.random.default_rng(31)
    n = 4000
    actuals = nbinom.rvs(5.0, 1.0 - 0.4, size=n, random_state=rng).astype(float)
    point_pred = np.full(n, float(actuals.mean()))
    df = pd.DataFrame(
        {
            "MeanYr": np.full(n, float(actuals.mean())),
            "Result": actuals,
            "EV": point_pred,
            "R": np.full(n, 5.0),
            "NB_P": np.full(n, 0.4),
            "Gate": np.zeros(n),
        }
    )
    row = gate_row(df, "EV", league="NBA", market="REB", strategy="ratio_meanyr")
    # Analytical replaces point on dist-aware rows: analytical pred IQR is the
    # integer NB IQR (non-zero), not the (==0) point IQR of a constant EV column.
    assert row["g4_iqr_pred"] > 0.0
    # Sanity: point IQR of the EV column truly is 0, so any non-zero g4_iqr_pred
    # proves the gate switched from the point estimator to the analytical one.
    point_iqr = float(np.percentile(point_pred, 75) - np.percentile(point_pred, 25))
    assert point_iqr == 0.0


# Gate 5 debiased ECE (Ship 75 Step 0.5) — Roelofs 2022 correction for the
# N-dependent upward binning bias documented in
# /tmp/researcher_lifecycle_gate_audit.md. The raw ECE estimator falsely
# fails up to 44.6% of perfectly calibrated NFL-N=240 cells; the debiased
# variant subtracts the null-distribution mean per cell.


def test_ece_debias_offset_returns_positive_finite():
    """The null-ECE bias is strictly positive for finite N (Roelofs 2022)."""
    rng = np.random.default_rng(0)
    p_model = rng.uniform(0.05, 0.95, 300)
    offset = ece_debias_offset(p_model, n_resamples=50, rng=np.random.default_rng(1729))
    assert offset > 0
    assert np.isfinite(offset)


def test_ece_debias_offset_decreases_with_n():
    """Binning bias shrinks as N grows — matches the audit's N-dependence table."""
    rng = np.random.default_rng(0)
    p_small = rng.uniform(0.05, 0.95, 240)
    p_large = rng.uniform(0.05, 0.95, 2000)
    off_small = ece_debias_offset(p_small, n_resamples=80, rng=np.random.default_rng(1729))
    off_large = ece_debias_offset(p_large, n_resamples=80, rng=np.random.default_rng(1729))
    assert off_small > off_large  # smaller N → larger bias


def test_ece_debias_offset_deterministic_under_seed():
    """Same seed → byte-identical offset (no determinism gate breakage)."""
    rng = np.random.default_rng(0)
    p_model = rng.uniform(0.05, 0.95, 500)
    a = ece_debias_offset(p_model, n_resamples=40, rng=np.random.default_rng(1729))
    b = ece_debias_offset(p_model, n_resamples=40, rng=np.random.default_rng(1729))
    assert a == b


def test_gate5_ece_debiased_preserves_real_miscalibration():
    """A confidently-wrong model still has nonzero debiased ECE — the bias
    correction subtracts the null floor, not the genuine signal.
    """
    y = np.zeros(1000)
    p_model = np.full(1000, 0.9)
    raw = gate5_ece_equal_mass(p_model, y)
    debiased = gate5_ece_debiased(p_model, y, n_resamples=40, rng=np.random.default_rng(1729))
    assert raw == pytest.approx(0.9, abs=1e-9)
    # Null bias on a degenerate constant-p stream is small; debiased ≈ raw.
    assert abs(debiased - raw) < 0.05


# Supersede S3 — Memmel 2003 paired Sharpe inference. Replaces the bare
# `sharpe_candidate > sharpe_baseline` rule, which had ~50% Type-I rate per
# the audit. Per Memmel: z = (SR_c - SR_b) / SE(SR_diff) with closed-form
# variance using the paired correlation; one-sided ship at z > 1.645.


def test_memmel_sharpe_z_identical_returns_zero():
    """Two identical return streams → SR_diff = 0 → z exactly 0."""
    rng = np.random.default_rng(7)
    r = rng.normal(0.001, 0.02, 500)
    sr_b, sr_c, z = _memmel_sharpe_z(r, r.copy())
    assert sr_b == pytest.approx(sr_c)
    assert z == pytest.approx(0.0, abs=1e-9)


def test_memmel_sharpe_z_near_identical_models_under_critical():
    """Two near-identical models (tiny iid noise) — z should sit well below
    1.645 the vast majority of the time, fixing the audit's coin-flip rate.
    """
    rng = np.random.default_rng(11)
    base = rng.normal(0.001, 0.02, 1000)
    type1_rejects = 0
    for i in range(40):
        rng_i = np.random.default_rng(100 + i)
        b = base + rng_i.normal(0, 1e-4, 1000)
        c = base + rng_i.normal(0, 1e-4, 1000)
        _, _, z = _memmel_sharpe_z(b, c)
        if z > _S3_Z_MIN:
            type1_rejects += 1
    # Under one-sided α=0.05, expected ~2 of 40. The audit's bare-comparison
    # rule rejects ~20 of 40 (50%). Tolerate up to 6 for sample-size noise.
    assert type1_rejects <= 6


def test_memmel_sharpe_z_correlation_tightens_se():
    """Highly-correlated paired returns yield a smaller SE than uncorrelated
    pairs at the same per-series SR — the whole point of using paired inference.
    """
    rng = np.random.default_rng(17)
    n = 1000
    common = rng.normal(0, 0.02, n)
    # Correlated pair: shared common signal + tiny independent noise.
    b_corr = common + rng.normal(0.0005, 0.001, n)
    c_corr = common + rng.normal(0.0006, 0.001, n)  # tiny mean shift
    # Independent pair: same marginals but no shared shock.
    b_ind = rng.normal(common.mean(), common.std(), n) + rng.normal(0.0005, 0.001, n)
    c_ind = rng.normal(common.mean(), common.std(), n) + rng.normal(0.0006, 0.001, n)
    _, _, z_corr = _memmel_sharpe_z(b_corr, c_corr)
    _, _, z_ind = _memmel_sharpe_z(b_ind, c_ind)
    # Same expected SR difference, but correlated pair gets a sharper z.
    assert abs(z_corr) > abs(z_ind)


def test_memmel_sharpe_z_handles_zero_variance_returns():
    """A zero-variance return series (Sharpe undefined) returns z=0 gracefully."""
    rng = np.random.default_rng(19)
    flat = np.zeros(200)
    r = rng.normal(0.001, 0.02, 200)
    _, _, z = _memmel_sharpe_z(flat, r)
    assert np.isfinite(z) or z == 0.0  # implementation must not crash


# Supersede gate — S1 + S2 + S3 (research -> devel, supersede an incumbent)


def _stamp_generic_identity(
    frame: pd.DataFrame,
    slug: str,
    controls: dict[str, str],
    *,
    league: str = "NBA",
    market: str = "PTS",
) -> pd.DataFrame:
    identity = build_artifact_identity(
        slug,
        league,
        market,
        controls,
        matrix_hash="e" * 64,
    )
    stamped = frame.copy()
    for column, value in artifact_identity_columns(identity.as_model_blob()).items():
        stamped[column] = value
    return stamped


def _encode_signed_skew_candidate(frame: pd.DataFrame, normalization: str) -> pd.DataFrame:
    encoded = frame.copy()
    if normalization == "ratio_meanyr":
        encoded["SN_Loc"] /= encoded["MeanYr"]
        encoded["SN_Scale"] /= encoded["MeanYr"]
    elif normalization == "centered_additive_mean10":
        encoded["Mean10"] = encoded["MeanYr"]
        encoded["SN_Loc"] -= encoded["Mean10"]
    else:
        raise ValueError(f"unsupported test normalization {normalization!r}")
    spec = get_strategy("SkewNormal")
    controls = next(
        corner for corner in strategy_controls(spec) if corner["normalization"] == normalization
    )
    return _stamp_generic_identity(encoded, spec.slug, controls)


def _supersede_pair(
    n: int = 800,
    seed: int = 42,
    candidate_calibration_noise: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (baseline, candidate) test-set frames sharing the same events.

    Set-up: outcomes are continuous ``Result ~ Normal(MeanYr, scale)`` (a SkewNormal with
    ``alpha=0``), so the frames carry the per-row distribution params real test-set CSVs do
    and Gate 4's randomized PIT can score predictive shape. The **line** sits at the
    ``1 − p_true`` quantile, making the book's flat over-prob 0.5 wrong by ``p_true − 0.5``.
    The **candidate** predicts the true distribution (calibrated: ``EV = MeanYr``,
    ``P = p_true``, params matching the draw) so it clears all five gates. The **baseline**
    perturbs ``EV`` (bets the wrong side sometimes) and mid-regresses ``P``.
    ``candidate_calibration_noise > 0`` swamps the candidate's ``P`` to invert the win.
    """
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    meanyr = rng.uniform(2, 30, n)
    scale = 4.0
    p_true = rng.uniform(0.20, 0.80, n)
    result = rng.normal(meanyr, scale)
    line = norm.ppf(1.0 - p_true, loc=meanyr, scale=scale)  # ⇒ P(Result > line) = p_true
    odds = np.full(n, 0.5)
    # Baseline bets the wrong side of the line on ~30% of rows (uniformly, not just the
    # low-edge ones) → its Kelly stakes lose there → lower Sharpe than the candidate, which
    # always sides with MeanYr. ``2·line − MeanYr`` reflects MeanYr across the line.
    flip = rng.random(n) < 0.30
    baseline_ev = np.where(flip, 2.0 * line - meanyr, meanyr) + rng.normal(0, 0.5, n)
    baseline_p = 0.5 + 0.4 * (p_true - 0.5)  # mid-regressed prob
    candidate_p = np.clip(p_true + rng.normal(0, candidate_calibration_noise, n), 1e-3, 1.0 - 1e-3)
    dist_cols = {"SN_Loc": meanyr, "SN_Scale": np.full(n, scale), "SN_Alpha": np.zeros(n)}
    event_cols = {
        "Player": [f"P{i % 80}" for i in range(n)],
        "Date": pd.date_range("2020-01-01", periods=n, freq="D"),
    }
    b_df = pd.DataFrame(
        {
            **event_cols,
            "MeanYr": meanyr,
            "Result": result,
            "EV": baseline_ev,
            "Line": line,
            "Odds": odds,
            "P": baseline_p,
            **dist_cols,
        }
    )
    c_df = pd.DataFrame(
        {
            **event_cols,
            "MeanYr": meanyr,
            "Result": result,
            "EV": meanyr.copy(),
            "Line": line,
            "Odds": odds,
            "P": candidate_p,
            **dist_cols,
        }
    )
    return b_df, c_df


def test_paired_brier_ci_positive_when_candidate_beats_baseline():
    # Candidate is well-calibrated; baseline is regressed toward 0.5 → candidate
    # Brier strictly lower per event ⇒ d_i > 0 ⇒ CI lo > 0. Need a decent N for
    # the bootstrap CI to be tight enough to strictly exclude 0.
    b_df, c_df = _supersede_pair(n=4000)
    res = _supersede_paired_brier_ci(b_df, c_df)
    assert res is not None
    n, mean, ci_lo, _ci_hi = res
    assert n == len(b_df)
    assert mean > 0
    assert ci_lo > 0


def test_paired_brier_ci_negative_when_baseline_beats_candidate():
    # Add enough noise to the candidate's P that it's WORSE than the baseline's
    # mid-regressed-but-still-signal P. Needs n large + noise large for the CI
    # to land strictly below 0.
    b_df, c_df = _supersede_pair(n=4000, candidate_calibration_noise=0.8)
    res = _supersede_paired_brier_ci(b_df, c_df)
    assert res is not None
    _, mean, _ci_lo, ci_hi = res
    assert mean < 0
    assert ci_hi < 0


def test_paired_brier_scores_a_tie_as_half_an_over():
    b_df, c_df = _supersede_pair(n=50)
    for frame in (b_df, c_df):
        frame["Result"] = frame["Line"]
    _, mean, _, _ = _supersede_paired_brier_ci(b_df, c_df)
    assert mean == pytest.approx(np.mean((b_df["P"] - 0.5) ** 2 - (c_df["P"] - 0.5) ** 2))


def test_paired_brier_ci_returns_none_when_inputs_lack_p():
    df = pd.DataFrame({"MeanYr": [1.0], "Result": [1.0], "EV": [1.0], "Line": [1.0]})
    assert _supersede_paired_brier_ci(df, df) is None


def test_paired_brier_ci_returns_none_on_disjoint_events():
    b_df, c_df = _supersede_pair(n=50)
    c_df["Player"] = "different-" + c_df["Player"]
    assert _supersede_paired_brier_ci(b_df, c_df) is None


def test_supersede_pairing_ignores_row_order_and_range_index():
    b_df, c_df = _supersede_pair(n=500)
    expected_brier = _supersede_paired_brier_ci(b_df, c_df)
    expected_sharpe = _supersede_paired_sharpe(b_df, c_df, "EV")
    reordered = c_df.sample(frac=1.0, random_state=9).reset_index(drop=True)
    b_df.index = b_df.index + 5000

    actual_brier = _supersede_paired_brier_ci(b_df, reordered)
    actual_sharpe = _supersede_paired_sharpe(b_df, reordered, "EV")

    assert actual_brier == pytest.approx(expected_brier)
    assert actual_sharpe == pytest.approx(expected_sharpe)


def test_supersede_pairing_keeps_exact_shared_event_intersection():
    b_df, c_df = _supersede_pair(n=60)
    b_subset = b_df.iloc[:40].reset_index(drop=True)
    c_subset = c_df.iloc[20:].sample(frac=1.0, random_state=4).reset_index(drop=True)

    brier = _supersede_paired_brier_ci(b_subset, c_subset)
    sharpe = _supersede_paired_sharpe(b_subset, c_subset, "EV")

    assert brier is not None and brier[0] == 20
    shared = slice(20, 40)
    assert sharpe == pytest.approx(
        _supersede_paired_sharpe(b_df.iloc[shared], c_df.iloc[shared], "EV")
    )


@pytest.mark.parametrize("column", ["Player", "Date", "Line", "Result"])
def test_supersede_pairing_holds_when_event_identity_is_missing(column):
    b_df, c_df = _supersede_pair(n=50)
    c_df = c_df.drop(columns=[column])

    assert _supersede_paired_brier_ci(b_df, c_df) is None
    assert _supersede_paired_sharpe(b_df, c_df, "EV") is None


def test_supersede_pairing_does_not_pair_mismatched_outcomes():
    b_df, c_df = _supersede_pair(n=50)
    c_df["Result"] += 1.0

    assert _supersede_paired_brier_ci(b_df, c_df) is None
    assert _supersede_paired_sharpe(b_df, c_df, "EV") is None


def test_supersede_pairing_holds_on_ambiguous_duplicate_event_identity():
    b_df, c_df = _supersede_pair(n=50)
    b_df = pd.concat([b_df, b_df.iloc[[0]]], ignore_index=True)
    c_df = pd.concat([c_df, c_df.iloc[[0]]], ignore_index=True)

    assert _supersede_paired_brier_ci(b_df, c_df) is None
    assert _supersede_paired_sharpe(b_df, c_df, "EV") is None


def test_test_set_to_bet_frame_picks_ev_side_and_decimal_payout():
    # EV > Line ⇒ bet over ⇒ Hit = (Result > Line); payout = 1/(1-Odds).
    df = pd.DataFrame(
        {
            "MeanYr": [10.0, 10.0, 10.0],
            "Result": [12.0, 8.0, 10.0],
            "EV": [11.0, 11.0, 11.0],  # every EV > Line ⇒ every row bets over
            "Line": [10.0, 10.0, 10.0],
            "Odds": [0.4, 0.4, 0.4],  # book under-prob 0.4 ⇒ over-prob 0.6
            "P": [0.6, 0.6, 0.6],
        }
    )
    bets = _test_set_to_bet_frame(df, "EV")
    # Row 2 ties its line: a push returns the stake, so it is no bet row.
    assert len(bets) == 2
    assert (bets["Platform"] == "Sleeper").all()
    # Boost = decimal odds = 1 / book_over_prob = 1 / 0.6 ≈ 1.667
    assert bets["Boost"].iloc[0] == pytest.approx(1.0 / 0.6)
    # Hit: row 0 Result > Line ⇒ True; row 1 ⇒ False.
    assert bool(bets["Hit"].iloc[0]) is True
    assert bool(bets["Hit"].iloc[1]) is False


def test_test_set_to_bet_frame_returns_empty_without_odds():
    df = pd.DataFrame({"MeanYr": [1.0], "Result": [1.0], "EV": [1.0], "Line": [1.0], "P": [0.5]})
    bets = _test_set_to_bet_frame(df, "EV")
    assert bets.empty


def test_test_set_to_bet_frame_picks_under_when_ev_below_line():
    # EV < Line ⇒ bet under ⇒ Hit when Result < Line; book_under_prob = Odds.
    df = pd.DataFrame(
        {
            "MeanYr": [10.0],
            "Result": [8.0],
            "EV": [9.0],  # EV < Line ⇒ bet under
            "Line": [10.0],
            "Odds": [0.55],  # book under-prob 0.55 ⇒ decimal odds = 1/0.55
            "P": [0.4],
        }
    )
    bets = _test_set_to_bet_frame(df, "EV")
    assert bets["Boost"].iloc[0] == pytest.approx(1.0 / 0.55)
    # Hit: Result (8) < Line (10) ⇒ under wins.
    assert bool(bets["Hit"].iloc[0]) is True
    # Model probability on the UNDER side = 1 - P = 0.6.
    assert bets["Win Prob"].iloc[0] == pytest.approx(0.6)


def test_paired_sharpe_returns_finite_pair():
    b_df, c_df = _supersede_pair()
    res = _supersede_paired_sharpe(b_df, c_df, "EV")
    assert res is not None
    sb, sc, z = res
    assert np.isfinite(sb)
    assert np.isfinite(sc)
    assert np.isfinite(z)


def test_paired_sharpe_candidate_higher_when_better_calibrated():
    # Calibrated candidate vs regressed baseline ⇒ candidate Kelly stakes are
    # more aligned with true win probability ⇒ higher long-run Sharpe AND a
    # positive Memmel z (the paired-inference test that supersedes the bare
    # ``sc > sb`` rule).
    b_df, c_df = _supersede_pair(n=2000)
    res = _supersede_paired_sharpe(b_df, c_df, "EV")
    assert res is not None
    sb, sc, z = res
    assert sc > sb
    assert z > 0


def test_paired_sharpe_returns_none_on_disjoint_events():
    b_df, c_df = _supersede_pair(n=20)
    c_df["Date"] = c_df["Date"] + pd.Timedelta(days=1000)
    assert _supersede_paired_sharpe(b_df, c_df, "EV") is None


def test_supersede_verdict_ships_when_all_three_pass():
    # A clean calibrated candidate that clears all 5 gates outright + beats a
    # regressed-toward-0.5 baseline on paired Brier + has higher Sharpe ⇒ ship.
    b_df, c_df = _supersede_pair(n=4000, seed=11)
    v = supersede_verdict(b_df, c_df, "EV", strategy="cand")
    assert v["s1_pass"] is True
    assert v["s2_pass"] is True
    assert v["s3_pass"] is True
    assert v["ship"] is True


def test_supersede_verdict_holds_when_candidate_worse():
    # Candidate worse than baseline ⇒ S2 fails (paired Brier CI negative) and
    # S3 fails (lower Sharpe). The verdict is HOLD even if S1 happens to pass.
    b_df, c_df = _supersede_pair(n=2000, seed=13, candidate_calibration_noise=0.4)
    v = supersede_verdict(b_df, c_df, "EV", strategy="cand")
    assert v["s2_pass"] is False
    assert v["ship"] is False


@pytest.mark.parametrize(
    "normalization",
    ["ratio_meanyr", "centered_additive_mean10"],
)
def test_supersede_verdict_decodes_signed_candidate_normalization(normalization):
    baseline, candidate = _supersede_pair(n=1600, seed=31)
    signed_candidate = _encode_signed_skew_candidate(candidate, normalization)

    raw = apply_thresholds(
        gate_row(
            signed_candidate,
            "EV",
            league="NBA",
            market="PTS",
            strategy="candidate",
            decode_strategy=TARGET_NORM_NONE,
        )
    )
    verdict = supersede_verdict(
        baseline,
        signed_candidate,
        "EV",
        league="NBA",
        market="PTS",
        strategy="candidate",
    )

    assert raw["g4_pass"] is False
    assert verdict["s1_pass"] is True


def test_supersede_verdict_decodes_signed_centered_mixture():
    baseline, candidate = _supersede_pair(n=1600, seed=43)
    candidate = candidate.drop(columns=["SN_Loc", "SN_Scale", "SN_Alpha"])
    candidate["Mean10"] = candidate["MeanYr"]
    candidate["MIX_Loc1"] = 0.0
    candidate["MIX_Loc2"] = 0.0
    candidate["MIX_Scale1"] = 4.0
    candidate["MIX_Scale2"] = 4.0
    candidate["MIX_W1"] = 0.5
    spec = get_strategy("Mixture")
    controls = next(
        corner
        for corner in strategy_controls(spec)
        if corner["normalization"] == "centered_additive_mean10"
    )
    signed_candidate = _stamp_generic_identity(candidate, spec.slug, controls)

    raw = apply_thresholds(
        gate_row(
            signed_candidate,
            "EV",
            league="NBA",
            market="PTS",
            strategy="candidate",
            decode_strategy=TARGET_NORM_NONE,
        )
    )
    verdict = supersede_verdict(
        baseline,
        signed_candidate,
        "EV",
        league="NBA",
        market="PTS",
        strategy="candidate",
    )

    assert raw["g4_pass"] is False
    assert verdict["s1_pass"] is True


def test_supersede_verdict_legacy_candidate_uses_cell_stat_meta_decode(monkeypatch):
    from sportstradamus.training import gate_rows

    baseline, candidate = _supersede_pair(n=1600, seed=41)
    candidate["SN_Loc"] /= candidate["MeanYr"]
    candidate["SN_Scale"] /= candidate["MeanYr"]
    decode_calls = []

    def ratio_decode(league, market):
        decode_calls.append((league, market))
        return "ratio_meanyr"

    monkeypatch.setattr(gate_rows, "_resolve_decode_strategy", ratio_decode)
    verdict = supersede_verdict(
        baseline,
        candidate,
        "EV",
        league="NBA",
        market="PTS",
        strategy="candidate",
    )

    assert decode_calls == [("NBA", "PTS")]
    assert verdict["s1_pass"] is True


def test_compute_gates_identity_absent_frame_uses_stat_meta_decode(monkeypatch):
    from sportstradamus.training import gate_rows

    _, candidate = _supersede_pair(n=800, seed=53)
    candidate["SN_Loc"] /= candidate["MeanYr"]
    candidate["SN_Scale"] /= candidate["MeanYr"]
    decode_calls = []

    def ratio_decode(league, market):
        decode_calls.append((league, market))
        return "ratio_meanyr"

    monkeypatch.setattr(gate_rows, "_resolve_decode_strategy", ratio_decode)
    computed = compute_gates(candidate, league="NBA", market="PTS", pred_col="EV")

    assert decode_calls == [("NBA", "PTS")]
    assert computed["g4_pass"] is True


def test_diff_cli_preprint_passes_signed_decode_strategy(monkeypatch, tmp_path):
    import sportstradamus.training.scorecard as sc

    baseline, candidate = _supersede_pair(n=600, seed=47)
    baseline = _encode_signed_skew_candidate(baseline, "centered_additive_mean10")
    candidate = _encode_signed_skew_candidate(candidate, "centered_additive_mean10")
    baseline_path = tmp_path / "baseline.csv"
    candidate_path = tmp_path / "candidate.csv"
    baseline.to_csv(baseline_path, index=False)
    candidate.to_csv(candidate_path, index=False)
    decodes = []
    original_gate_row = sc.gate_row

    def capture_decode(*args, **kwargs):
        decodes.append(kwargs.get("decode_strategy"))
        return original_gate_row(*args, **kwargs)

    monkeypatch.setattr(sc, "gate_row", capture_decode)
    result = CliRunner().invoke(
        main,
        [
            "--baseline",
            str(baseline_path),
            "--candidate",
            str(candidate_path),
            "--pred-col",
            "EV",
        ],
    )

    assert result.exit_code == 0, result.output
    assert decodes[:2] == ["centered_additive_mean10", "centered_additive_mean10"]


def test_signed_count_identity_uses_no_target_normalization():
    spec = get_strategy("DPO")
    frame = _stamp_generic_identity(pd.DataFrame(index=[0]), spec.slug, strategy_controls(spec)[0])

    assert decode_strategy_for_frame(frame) == TARGET_NORM_NONE


def _sn_pit_ks(mean, sigma, skew, y, c, s):
    from sportstradamus.helpers.distributions import skewnormal_loc_from_mean
    from sportstradamus.training.ship_config import TARGET_NORM_NONE

    scale = sigma * c
    alpha = skew + s
    df = pd.DataFrame(
        {
            "SN_Loc": skewnormal_loc_from_mean(mean, scale, alpha),
            "SN_Scale": scale,
            "SN_Alpha": alpha,
        }
    )
    return randomized_pit_ks(df, "SkewNormal", y, strategy=TARGET_NORM_NONE)


def test_fit_skewnorm_dispersion_skew_recovers_underskew():
    """Lever 4a: a served predictive that collapsed to symmetry (``alpha = 0``) on
    right-skewed truth cannot be calibrated by scale alone — the joint ``(c, s)`` fit
    must inject a positive additive skew shift that materially beats the scale-only KS.
    """
    from scipy import stats as st

    rng = np.random.default_rng(0)
    a_true, n = 4.0, 4000
    y = st.skewnorm.rvs(a_true, size=n, random_state=rng)
    mean = np.full(n, float(y.mean()))
    sigma = np.full(n, float(y.std()))
    skew0 = np.zeros(n)

    c_only = fit_skewnorm_dispersion_c(mean, sigma, skew0, y)
    c, s = fit_skewnorm_dispersion_skew(mean, sigma, skew0, y)

    assert s > 1.0
    from sportstradamus.training.skewnorm_dispersion import DISPERSION_SKEW_BOUNDS

    assert DISPERSION_SKEW_BOUNDS[0] <= s <= DISPERSION_SKEW_BOUNDS[1]
    assert (
        _sn_pit_ks(mean, sigma, skew0, y, c, s)
        < _sn_pit_ks(mean, sigma, skew0, y, c_only, 0.0) - 0.02
    )


def test_fit_skewnorm_dispersion_skew_noop_on_calibrated():
    """No-op on an already-calibrated symmetric cell: the skew knob must not manufacture
    spurious asymmetry, so it returns ``c ~ 1``, ``s ~ 0`` and does not worsen the PIT.
    """
    rng = np.random.default_rng(1)
    mu, sd, n = 5.0, 2.0, 4000
    y = rng.normal(mu, sd, n)
    mean, sigma, skew0 = np.full(n, mu), np.full(n, sd), np.zeros(n)

    c, s = fit_skewnorm_dispersion_skew(mean, sigma, skew0, y)

    assert s == 0.0  # opt-in: a sub-margin gain falls back to the pure Lever-1 (c, 0)
    assert abs(c - 1.0) < 0.15
    assert _sn_pit_ks(mean, sigma, skew0, y, c, s) < 0.04


def test_fit_skewnorm_dispersion_skew_is_bit_reproducible():
    """The joint ``(c, s)`` fit must be bit-identical run-to-run — deterministic Nelder-Mead
    from fixed starts over the seeded randomized PIT. The dumped ``SN_Alpha`` carries ``s``,
    so the determinism gate's SkewNormal bit-identity depends on this fit being reproducible.
    """
    from scipy import stats as st

    rng = np.random.default_rng(2)
    y = st.skewnorm.rvs(3.0, size=3000, random_state=rng)
    mean, sigma, skew0 = (
        np.full(3000, float(y.mean())),
        np.full(3000, float(y.std())),
        np.zeros(3000),
    )

    assert fit_skewnorm_dispersion_skew(mean, sigma, skew0, y) == fit_skewnorm_dispersion_skew(
        mean, sigma, skew0, y
    )


def test_fit_skewnorm_dispersion_skew_sequential_freezes_scale_then_fits_skew():
    """Sequential variant (``joint=False``): fit the Lever-1 scale first, freeze it, then fit the
    additive skew on top by a 1-D search. With the served predictive carrying a *wrong-direction*
    base skew that scale cannot fix, the returned ``c`` is exactly the scale-only optimum (the joint
    fit may instead move ``c``) and the additive shift still materially beats scale-only.
    """
    from scipy import stats as st

    rng = np.random.default_rng(7)
    y = st.skewnorm.rvs(4.0, size=4000, random_state=rng)
    mean = np.full(4000, float(y.mean()))
    sigma = np.full(4000, float(y.std()))
    base = np.full(4000, -3.0)  # model fit a negative skew on right-skewed truth

    c_only = fit_skewnorm_dispersion_c(mean, sigma, base, y)
    c, s = fit_skewnorm_dispersion_skew(mean, sigma, base, y, joint=False)

    assert c == c_only  # scale frozen at the Lever-1 optimum, not re-optimized with s
    assert s > 0.0
    assert (
        _sn_pit_ks(mean, sigma, base, y, c, s)
        < _sn_pit_ks(mean, sigma, base, y, c_only, 0.0) - 0.01
    )


def test_fit_skewnorm_dispersion_skew_sequential_noop_on_calibrated():
    """The sequential variant must also reject a sub-margin skew on an already-calibrated cell,
    falling back to the pure Lever-1 ``(c, 0)`` like the joint fit does.
    """
    rng = np.random.default_rng(1)
    mu, sd, n = 5.0, 2.0, 4000
    y = rng.normal(mu, sd, n)
    mean, sigma, skew0 = np.full(n, mu), np.full(n, sd), np.zeros(n)

    c, s = fit_skewnorm_dispersion_skew(mean, sigma, skew0, y, joint=False)

    assert s == 0.0
    assert abs(c - 1.0) < 0.15


def test_joint_skew_fit_dominates_sequential_on_alpha_collapse():
    """Pins the coupling finding behind keeping the joint fit as the production default: on an
    ``alpha≈0`` collapsed predictive over right-skewed truth, the scale-only optimum sits at a ``c``
    where the skew gradient vanishes, so sequential (freeze that ``c``, then fit ``s``) is a no-op,
    while the joint fit co-moves ``c`` upward and injects the skew the cell needs. Joint must clear
    Gate-4 KS strictly below what sequential can reach here.
    """
    from scipy import stats as st

    rng = np.random.default_rng(0)
    y = st.skewnorm.rvs(4.0, size=4000, random_state=rng)
    mean = np.full(4000, float(y.mean()))
    sigma = np.full(4000, float(y.std()))
    skew0 = np.zeros(4000)

    c_seq, s_seq = fit_skewnorm_dispersion_skew(mean, sigma, skew0, y, joint=False)
    c_j, s_j = fit_skewnorm_dispersion_skew(mean, sigma, skew0, y, joint=True)

    assert s_seq == 0.0  # frozen at a skew-dead scale → sequential cannot help
    assert s_j > 1.0
    assert _sn_pit_ks(mean, sigma, skew0, y, c_j, s_j) < _sn_pit_ks(
        mean, sigma, skew0, y, c_seq, s_seq
    )


def test_min_gate_slack_is_the_binding_gate_headroom_when_all_pass():
    """The ship-margin scalar is the minimum per-gate headroom, each normalized to its own
    threshold; when every gate passes it is the tightest gate's fractional headroom (here Gate 4).
    """
    row = {
        "g1_brier_diff_ci_hi": 0.0,  # (0.005-0)/0.005 = 1.0
        "g2_star_z": 0.25,  # (0.5-0.25)/0.5 = 0.5
        "g3_bench_z": 0.0,  # 1.0
        "g4_pit_ks": 0.04,
        "g4_pit_ks_max": 0.05,  # (0.05-0.04)/0.05 = 0.2  <- binding
        "g5_ece_debiased": 0.05,  # (0.075-0.05)/0.075 = 0.333
    }
    assert min_gate_slack(row) == pytest.approx(0.2)


def test_min_gate_slack_negative_when_gate4_fails():
    """A failing gate drives the scalar below zero — the search must rank a non-shipping combo
    under a shipping one.
    """
    row = {
        "g1_brier_diff_ci_hi": 0.0,
        "g2_star_z": 0.25,
        "g3_bench_z": 0.0,
        "g4_pit_ks": 0.06,  # (0.05-0.06)/0.05 = -0.2
        "g4_pit_ks_max": 0.05,
        "g5_ece_debiased": 0.05,
    }
    assert min_gate_slack(row) < 0


def test_min_gate_slack_g1_blank_does_not_bind():
    """A blank Gate 1 (no book) auto-passes, so it must not bind the minimum — the scalar stays
    positive and equals the tightest *computed* gate (Gate 4 here), not a -inf from the blank.
    """
    row = {
        "g1_brier_diff_ci_hi": None,  # no Odds → auto-pass, non-binding
        "g2_star_z": 0.0,
        "g3_bench_z": 0.0,
        "g4_pit_ks": 0.04,
        "g4_pit_ks_max": 0.05,
        "g5_ece_debiased": 0.03,
    }
    assert min_gate_slack(row) == pytest.approx(0.2)


def test_min_gate_slack_binds_on_a_book_thin_gate1():
    """A book-thin Gate 1 is just as blank but fails, so it binds the minimum at -inf."""
    row = {
        "g1_brier_diff_ci_hi": None,
        "g1_book_thin": True,
        "g2_star_z": 0.0,
        "g3_bench_z": 0.0,
        "g4_pit_ks": 0.04,
        "g4_pit_ks_max": 0.05,
        "g5_ece_debiased": 0.03,
    }
    assert min_gate_slack(row) == -np.inf


# 2-component Gaussian mixture — MIX_Loc1/MIX_Loc2/MIX_Scale1/MIX_Scale2/MIX_W1
# in the cell's NORMALIZED space plus the same constant DenomCol/GlobalMean
# columns SkewNormal uses, so both locs and both scales must decode through the
# target-normalization registry before evaluating.

# All frames encode against ratio_meanyr: decoded loc/scale = raw * MeanYr
# (MeanYr kept well above the 0.5 decode floor so the multiply is exact).
_MIX_STRATEGY = "ratio_meanyr"
_MIX_COLS = {"MIX_Loc1", "MIX_Loc2", "MIX_Scale1", "MIX_Scale2", "MIX_W1"}


def _mix_frame(n: int = 200, seed: int = 4) -> pd.DataFrame:
    """Calibrated Mixture frame: ``Result`` drawn from each row's own decoded
    mixture (component picked ~Bernoulli(w1)), a ``Line`` near the mixture
    median, and a coin-flip book so the priced gates all compute.
    """
    rng = np.random.default_rng(seed)
    meanyr = rng.uniform(2.0, 10.0, n)
    w1 = rng.uniform(0.3, 0.9, n)
    raw_loc1 = rng.uniform(0.7, 0.9, n)
    raw_loc2 = rng.uniform(1.1, 1.4, n)
    raw_scale1 = rng.uniform(0.12, 0.22, n)
    raw_scale2 = rng.uniform(0.22, 0.35, n)
    loc1, loc2 = raw_loc1 * meanyr, raw_loc2 * meanyr
    scale1, scale2 = raw_scale1 * meanyr, raw_scale2 * meanyr
    from_first = rng.random(n) < w1
    result = np.where(from_first, rng.normal(loc1, scale1), rng.normal(loc2, scale2))
    df = pd.DataFrame(
        {
            "MeanYr": meanyr,
            "Result": result,
            "EV": w1 * loc1 + (1.0 - w1) * loc2,
            "MIX_Loc1": raw_loc1,
            "MIX_Loc2": raw_loc2,
            "MIX_Scale1": raw_scale1,
            "MIX_Scale2": raw_scale2,
            "MIX_W1": w1,
            "DenomCol": "MeanYr",
            "Date": _game_dates(n),
        }
    )
    median = pred_ppf(df, "Mixture", 0.5, strategy=_MIX_STRATEGY)
    df["Line"] = np.round(median) + 0.5
    cdf_at_line, _ = pred_cdf_pmf(df, "Mixture", df["Line"].to_numpy(), strategy=_MIX_STRATEGY)
    df["P"] = 1.0 - cdf_at_line
    df["Odds"] = 0.5
    return df


def test_infer_dist_and_load_test_set_keep_mix_columns(tmp_path):
    df = _mix_frame(50)
    assert infer_dist_from_columns(df) == "Mixture"
    csv = tmp_path / "NBA_PTS.csv"
    df.to_csv(csv, index=False)
    loaded = load_test_set(csv, "EV")
    assert set(loaded.columns) >= _MIX_COLS
    assert infer_dist_from_columns(loaded) == "Mixture"


def test_mixture_pit_uniform_pins_decode_and_cdf_composition():
    """Result is drawn from each row's own decoded mixture, so its PIT must be
    ~Uniform(0, 1); a decode that dropped the MeanYr denominator or scored only
    one component would blow the KS well past this bound (KS at n=200: E ≈ 0.06,
    α=0.05 critical ≈ 0.096). Zero point mass routes the randomized PIT down the
    single-deterministic-draw (continuous) branch.
    """
    df = _mix_frame()
    pit, pmf = pred_cdf_pmf(df, "Mixture", df["Result"].to_numpy(), strategy=_MIX_STRATEGY)
    np.testing.assert_array_equal(pmf, np.zeros(len(df)))
    assert kstest(pit, "uniform").statistic < 0.08


def test_mixture_degenerate_w1_reproduces_plain_normal_cdf():
    """w1=1 collapses the mixture to component 1: the CDF must equal the plain
    normal at the decoded loc/scale, with the dead component's params inert."""
    from scipy.stats import norm

    n = 64
    meanyr = np.linspace(2.0, 8.0, n)
    df = pd.DataFrame(
        {
            "MeanYr": meanyr,
            "MIX_Loc1": np.full(n, 1.1),
            "MIX_Loc2": np.full(n, 3.0),
            "MIX_Scale1": np.full(n, 0.2),
            "MIX_Scale2": np.full(n, 0.9),
            "MIX_W1": np.ones(n),
            "DenomCol": "MeanYr",
        }
    )
    y = 1.1 * meanyr + np.linspace(-1.0, 1.0, n)
    cdf, _ = pred_cdf_pmf(df, "Mixture", y, strategy=_MIX_STRATEGY)
    np.testing.assert_allclose(cdf, norm.cdf(y, loc=1.1 * meanyr, scale=0.2 * meanyr), atol=1e-12)


def test_gate_row_end_to_end_mixture():
    """gate_row auto-detects MIX columns: analytical G4 + coverage populate and
    the calibrated frame clears the shape/bias gates through apply_thresholds."""
    row = apply_thresholds(
        gate_row(_mix_frame(600, seed=2), "EV", league="NBA", market="PTS", strategy=_MIX_STRATEGY)
    )
    assert row["g4_pit_ks"] < row["g4_pit_ks_max"]
    assert row["g4_iqr_pred"] > 0.0
    # Nominal coverage within three binomial standard errors at 600 rows.
    assert row["central50_coverage"] == pytest.approx(0.5, abs=0.06)
    assert row["central80_coverage"] == pytest.approx(0.8, abs=0.05)
    assert row["g2_pass"] and row["g3_pass"] and row["g4_pass"]
    assert isinstance(row["ship"], bool)


# Official-scorecard parity guards for the NFL receiving-yards v3 two-part head.

_MATRIX_HASH = "a" * 64
_SPLIT_FINGERPRINT = "b" * 64


def _strategy_identity_columns() -> dict[str, object]:
    spec = get_strategy(TWO_PART_STRATEGY)
    legacy_payload = {
        "schema_version": receiving.TWO_PART_SCHEMA_VERSION,
        "status": "active",
        "validation_audit": {"split_fingerprint_sha256": _SPLIT_FINGERPRINT},
    }
    identity = build_artifact_identity(
        spec.slug,
        "NFL",
        "receiving yards",
        strategy_controls(spec)[0],
        legacy_payload,
        matrix_hash=_MATRIX_HASH,
    )
    return artifact_identity_columns(identity.as_model_blob())


def _identity_map(lam: float) -> dict[str, object]:
    return {
        "kind": "isotonic_pit",
        "lam": lam,
        "x": [0.0, 1.0],
        "y": [0.0, 1.0],
    }


def _calibration_blob() -> dict[str, object]:
    curved = {
        "kind": "isotonic_pit",
        "lam": 1.0,
        "x": [0.0, 0.4, 1.0],
        "y": [0.0, 0.2, 1.0],
    }
    return {
        "kind": TWO_PART_STRATEGY,
        "schema_version": receiving.TWO_PART_SCHEMA_VERSION,
        "line_probability_only": True,
        "temperature_fit_scope": "pre_map_raw_endpoint_settlement",
        "temperature": 1.4,
        "cdf": {
            "kind": "role_position_two_part_cdf",
            "role_boundary": {
                role: {
                    "kind": "two_part_role_boundary",
                    "intercept": -0.3 if role == "low" else 0.2,
                    "nonpositive": _identity_map(0.75),
                }
                for role in receiving.ROLE_VALUES
            },
            "positive": {
                f"{role}_pos{position}": curved.copy()
                for role in receiving.ROLE_VALUES
                for position in receiving.TWO_PART_POSITION_CODES
            },
            "rb_boundary_residual": 0.25,
            "boundary_residual_positions": [3],
        },
        "probability_pool": dict(_FIXED_POOL),
    }


def _candidate_frame() -> pd.DataFrame:
    from scipy.stats import skewnorm

    result = np.array([0.0, 4.0, 8.0, 12.0, 20.0, 30.0])
    loc = np.array([6.0, 8.0, 10.0, 12.0, 18.0, 24.0])
    scale = np.array([5.0, 5.5, 6.0, 6.5, 8.0, 9.0])
    alpha = np.array([1.0, 1.3, 1.6, 1.9, 1.2, 0.8])
    gate = np.array([0.25, 0.20, 0.15, 0.10, 0.08, 0.05])
    base_f0 = skewnorm.cdf(0.0, alpha, loc=loc, scale=scale)
    f0 = gate + (1.0 - gate) * base_f0
    frame = pd.DataFrame(
        {
            "MeanYr": np.array([8.0, 10.0, 12.0, 15.0, 22.0, 28.0]),
            "Result": result,
            "Blended_EV": np.array([7.0, 9.0, 11.0, 14.0, 20.0, 26.0]),
            "Line": np.array([5.5, 7.5, 9.5, 11.5, 19.5, 27.5]),
            "P": np.array([0.53, 0.57, 0.51, 0.49, 0.55, 0.52]),
            "P_PrePool": np.array([0.58, 0.61, 0.54, 0.46, 0.60, 0.56]),
            "SN_Loc": loc,
            "SN_Scale": scale,
            "SN_Alpha": alpha,
            "Gate": gate,
            "StructuralAdapterStrategy": TWO_PART_STRATEGY,
            "StructuralRoute": np.array(["low", "low", "high", "high", "low", "high"]),
            "StructuralFallback": False,
            "StructuralCalibration": receiving.serialize_two_part_calibration(_calibration_blob()),
            "StructuralRole": np.array(["low", "low", "high", "high", "low", "high"]),
            "StructuralPosition": np.array([2, 3, 4, 2, 3, 4]),
            "StructuralF0": f0,
        }
    )
    for column, value in _strategy_identity_columns().items():
        frame[column] = value
    return frame


def test_receiving_v3_gate4_transforms_outcome_endpoints_before_randomization():
    frame = _candidate_frame()
    actual = frame["Result"].to_numpy(dtype=float)
    raw_upper, raw_mass = pred_cdf_pmf(frame, "SkewNormal", actual, strategy="none")
    expected = receiving.two_part_randomized_pit(
        _calibration_blob(),
        raw_upper - raw_mass,
        raw_upper,
        frame["StructuralF0"].to_numpy(dtype=float),
        frame["StructuralRole"].to_numpy(),
        frame["StructuralPosition"].to_numpy(),
    )

    scored = np.asarray(randomized_pit_draws(frame, "SkewNormal", actual, strategy="none"))
    np.testing.assert_array_equal(scored, expected)

    different_lines = frame.assign(Line=np.linspace(100.5, 600.5, len(frame)))
    rescored = np.asarray(
        randomized_pit_draws(different_lines, "SkewNormal", actual, strategy="none")
    )
    np.testing.assert_array_equal(rescored, expected)


def test_load_test_set_retains_and_validates_receiving_v3_contract(tmp_path):
    path = tmp_path / "NFL_receiving-yards.csv"
    _candidate_frame().to_csv(path, index=False)

    loaded = load_test_set(path, "Blended_EV")

    assert {
        "StructuralAdapterStrategy",
        "StructuralCalibration",
        "StructuralRole",
        "StructuralPosition",
        "StructuralF0",
        "P_PrePool",
    }.issubset(loaded.columns)
    assert set(_strategy_identity_columns()).issubset(loaded.columns)
    assert loaded["StructuralCalibration"].nunique() == 1


def test_load_test_set_rejects_partial_or_identity_absent_receiving_contract(tmp_path):
    partial = _candidate_frame().drop(columns=STRATEGY_SIGNATURE_CSV_COLUMN)
    partial_path = tmp_path / "partial-identity.csv"
    partial.to_csv(partial_path, index=False)
    with pytest.raises(ValueError, match="StrategySignature"):
        load_test_set(partial_path, "Blended_EV")

    adapter_only = _candidate_frame().drop(columns=list(_strategy_identity_columns()))
    adapter_path = tmp_path / "adapter-only.csv"
    adapter_only.to_csv(adapter_path, index=False)
    with pytest.raises(ValueError, match="adapter strategy columns require generic"):
        load_test_set(adapter_path, "Blended_EV")


def test_load_test_set_rejects_inactive_or_mismatched_structural_identity(tmp_path):
    inactive = _candidate_frame()
    inactive[STRATEGY_STATUS_CSV_COLUMN] = "killed_fallback"
    inactive_path = tmp_path / "inactive.csv"
    inactive.to_csv(inactive_path, index=False)
    with pytest.raises(ValueError, match="inactive strategy artifact"):
        load_test_set(inactive_path, "Blended_EV")

    mismatched = _candidate_frame()
    mismatched[STRUCTURAL_STRATEGY_CSV_COLUMN] = "none"
    mismatched_path = tmp_path / "mismatched.csv"
    mismatched.to_csv(mismatched_path, index=False)
    with pytest.raises(ValueError, match="stale, mismatched, or wrong-cell"):
        load_test_set(mismatched_path, "Blended_EV")


def test_load_test_set_rejects_missing_or_wrong_schema_receiving_blob(tmp_path):
    frame = _candidate_frame()
    frame.loc[0, "StructuralAdapterStrategy"] = "none"
    path = tmp_path / "nonconstant-experiment.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="one constant nonmissing StructuralAdapterStrategy"):
        load_test_set(path, "Blended_EV")

    frame = _candidate_frame()
    frame.loc[0, "StructuralCalibration"] = None
    path = tmp_path / "missing-payload.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="nonmissing JSON value on every row"):
        load_test_set(path, "Blended_EV")

    frame = _candidate_frame()
    blob = json.loads(frame["StructuralCalibration"].iloc[0])
    blob["schema_version"] = 99
    frame["StructuralCalibration"] = json.dumps(blob)
    path = tmp_path / "wrong-schema.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unknown two-part calibration blob kind or schema"):
        load_test_set(path, "Blended_EV")


@pytest.mark.parametrize(
    ("column", "bad_value", "message"),
    [
        ("StructuralRole", "slot", "only nonmissing low/high"),
        ("StructuralPosition", 2.5, "integer league roster codes"),
        ("StructuralF0", 1.2, "finite probabilities"),
        ("SN_Scale", 0.0, "strictly positive"),
        ("P_PrePool", np.nan, "P_PrePool must be finite"),
    ],
)
def test_load_test_set_rejects_invalid_receiving_v3_row_fields(
    tmp_path, column, bad_value, message
):
    frame = _candidate_frame().astype({column: object})
    frame.loc[0, column] = bad_value
    path = tmp_path / f"invalid-{column}.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        load_test_set(path, "Blended_EV")


def test_load_test_set_rejects_partial_receiving_v3_contract(tmp_path):
    frame = _candidate_frame().drop(columns="StructuralF0")
    path = tmp_path / "partial.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match=r"artifact missing required columns.*StructuralF0"):
        load_test_set(path, "Blended_EV")


def test_receiving_v3_gate4_rejects_f0_shape_drift():
    frame = _candidate_frame()
    frame["StructuralF0"] += 1e-4

    with pytest.raises(ValueError, match="does not match the persisted served SkewNormal shape"):
        randomized_pit_draws(
            frame,
            "SkewNormal",
            frame["Result"].to_numpy(dtype=float),
            strategy="none",
        )


def test_receiving_v3_scorecard_contract_is_cell_scoped():
    with pytest.raises(ValueError, match="does not match the generic model-strategy identity"):
        gate_row(
            _candidate_frame(),
            "Blended_EV",
            league="NBA",
            market="PTS",
            strategy="none",
        )


def test_diff_cli_routes_explicit_cell_identity_to_receiving_v3_gate(tmp_path):
    path = tmp_path / "receiving-v3.csv"
    _candidate_frame().to_csv(path, index=False)

    result = CliRunner().invoke(
        main,
        [
            "--baseline",
            str(path),
            "--candidate",
            str(path),
            "--league",
            "NFL",
            "--market",
            "receiving-yards",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "supersede:" in result.output

    inferred = CliRunner().invoke(
        main,
        ["--baseline", str(path), "--candidate", str(path)],
    )
    assert inferred.exit_code == 0, inferred.output


def test_diff_cli_rejects_mixed_legacy_and_generic_identity(tmp_path):
    candidate = _candidate_frame()
    candidate_path = tmp_path / "candidate.csv"
    candidate.to_csv(candidate_path, index=False)

    legacy = candidate.drop(
        columns=[
            *list(_strategy_identity_columns()),
            "StructuralAdapterStrategy",
            "StructuralRoute",
            "StructuralFallback",
            "StructuralCalibration",
            "StructuralF0",
            "StructuralRole",
            "StructuralPosition",
        ]
    )
    legacy_path = tmp_path / "legacy.csv"
    legacy.to_csv(legacy_path, index=False)

    result = CliRunner().invoke(
        main,
        ["--baseline", str(legacy_path), "--candidate", str(candidate_path)],
    )

    assert result.exit_code != 0
    assert "cannot mix legacy and generic strategy identities" in result.output


def test_row_specific_calibration_payloads_score_each_row_against_its_own_fold_map():
    """A cross-fit artifact carries one payload per fold; each row is scored under its own.

    Splitting the frame's rows across two maps must reproduce, row for row, what scoring each
    half under its own constant-payload frame produces — that is what makes a cross-fit board
    row and a full-HPO one the same statistic.
    """
    frame = _candidate_frame()
    actual = frame["Result"].to_numpy(dtype=float)
    flat = _calibration_blob()
    flat["cdf"]["positive"] = {group: _identity_map(0.0) for group in flat["cdf"]["positive"]}
    payloads = np.where(
        np.arange(len(frame)) < 3,
        frame["StructuralCalibration"].iloc[0],
        receiving.serialize_two_part_calibration(flat),
    )
    mixed = frame.assign(StructuralCalibration=payloads)

    scored = np.asarray(randomized_pit_draws(mixed, "SkewNormal", actual, strategy="none"))
    curved = np.asarray(randomized_pit_draws(frame, "SkewNormal", actual, strategy="none"))
    flat_only = np.asarray(
        randomized_pit_draws(
            frame.assign(StructuralCalibration=payloads[-1]), "SkewNormal", actual, strategy="none"
        )
    )

    np.testing.assert_array_equal(scored[:, :3], curved[:, :3])
    np.testing.assert_array_equal(scored[:, 3:], flat_only[:, 3:])
    assert not np.array_equal(curved[:, 3:], flat_only[:, 3:])


def test_row_specific_payloads_load_and_validate_every_distinct_blob(tmp_path):
    """Load-time validation is per payload, so a bad fold map fails closed like a bad constant."""
    frame = _candidate_frame()
    broken = json.loads(frame["StructuralCalibration"].iloc[0])
    broken["schema_version"] = 99
    frame["StructuralCalibration"] = np.where(
        np.arange(len(frame)) < 3, frame["StructuralCalibration"], json.dumps(broken)
    )
    path = tmp_path / "one-bad-fold.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="unknown two-part calibration blob kind or schema"):
        load_test_set(path, "Blended_EV")
