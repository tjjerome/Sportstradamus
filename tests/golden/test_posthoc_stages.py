"""Pins for the post-hoc stages ``training/posthoc.py`` fits and serving applies.

The probability stage's two Platt correctors: the intercept-penalised ``prob_recal_platt_cv``
and the book-anchored ``prob_recal_book_citl``, whose one intercept equates the mean served
over-probability to the mean book over-probability without consulting outcomes. The whole-CDF
isotonic-PIT map (``cdf_recal_isotonic``, §6.1 Rung C) and the training seams that apply it.
And the mean stage, which sits on the fused side of the model-book pool: a logarithmic opinion
pool is not mean-preserving, so a corrector fitted before it is multiplied straight back down
by ``rho^(1-w)`` (Ranjan & Gneiting 2010 Thm 1: recalibrate the combination). The serve-side
seams are pinned by ``tests/test_posthoc_inference_parity.py`` and the integration live paths.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

from sportstradamus.helpers.distributions import fused_loc
from sportstradamus.training import line_probabilities, posthoc
from sportstradamus.training.dispersion import step_calibrate_dispersion
from sportstradamus.training.line_probabilities import (
    build_y_proba_raw,
    step_calibrate_temperature,
    step_compute_test_probabilities,
)
from sportstradamus.training.model_strategy import get_strategy, registered_strategies

_CITL = "prob_recal_book_citl"
_PLATT_CV = "prob_recal_platt_cv"


def _ks_uniform(u: np.ndarray) -> float:
    return float(stats.kstest(u, "uniform").statistic)


def _platt_synthetic(n: int, seed: int, slope: float = 0.6, offset: float = 0.0):
    """Candidate probs with a miscalibrated slope and a small base-rate offset vs truth."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.2, n)
    y = (rng.random(n) < expit(z)).astype(float)
    return expit(slope * z + offset), y


def test_platt_cv_lambda_corners(monkeypatch):
    """lambda=0 reproduces ``prob_recal_platt`` exactly; lambda=inf is intercept-free."""
    x, y = _platt_synthetic(300, seed=7)
    # A one-point grid leaves the selection nothing to choose, so the fit is that corner's.
    monkeypatch.setattr(posthoc, "_PLATT_CV_LAMBDA_GRID", (0.0,))
    unpenalised = posthoc.fit_posthoc(_PLATT_CV, x, y)
    plain = posthoc.fit_posthoc("prob_recal_platt", x, y)
    assert (unpenalised["a"], unpenalised["b"]) == (plain["a"], plain["b"])

    monkeypatch.setattr(posthoc, "_PLATT_CV_LAMBDA_GRID", (math.inf,))
    intercept_free = posthoc.fit_posthoc(_PLATT_CV, x, y)
    assert intercept_free["b"] == 0.0
    assert math.isfinite(intercept_free["a"]) and intercept_free["a"] > 0.0


def test_a_platt_map_that_would_invert_the_ordering_is_refused():
    for slug in ("prob_recal_platt", _PLATT_CV):
        reversed_x, y = _platt_synthetic(300, seed=7, slope=-0.6)
        assert posthoc.fit_posthoc(slug, reversed_x, y) is None, slug
        assert posthoc.fit_posthoc(slug, *_platt_synthetic(300, seed=7))["a"] > 0.0, slug


def test_small_n_base_rate_noise_selects_positive_penalty():
    x, y = _platt_synthetic(250, seed=11, offset=0.15)
    blob = posthoc.fit_posthoc(_PLATT_CV, x, y)
    assert blob["lam"] > 0.0
    # The penalty it chose is on the intercept, so the served map's sits nearer zero than the
    # unpenalised fit's.
    assert abs(blob["b"]) < abs(posthoc.fit_posthoc("prob_recal_platt", x, y)["b"])


def test_platt_cv_stays_registered_but_out_of_the_sweep():
    assert _PLATT_CV in posthoc.PROB_STAGE
    assert _PLATT_CV in posthoc.POSTHOC_SLUGS
    # Out of the sweep axis pool after the 2026-08-27 live kill (specs._POSTHOC comment);
    # the slug stays registered so a stat_meta cell carrying it still fits and serves.
    assert _PLATT_CV not in get_strategy("SkewNormal").axes["posthoc"]
    assert _PLATT_CV not in get_strategy("NegBin").axes["posthoc"]


def _citl_synthetic(n: int, seed: int, offset: float = 0.3):
    """Served probs sitting ``offset`` logits above the book's quotes on the same rows."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, n)
    book = expit(z + rng.normal(0.0, 0.2, n))
    x = expit(z + offset)
    y = (rng.random(n) < book).astype(float)
    return x, y, book


def test_book_citl_intercept_equates_mean_served_to_mean_book():
    x, y, book = _citl_synthetic(2000, seed=7, offset=0.3)
    blob = posthoc.fit_posthoc(_CITL, x, y, book=book)
    assert blob["a"] == 1.0
    corrected = posthoc.apply_posthoc(_CITL, blob, x)
    assert corrected.mean() == pytest.approx(book.mean(), abs=1e-6)
    # The planted logit shift is what the intercept undoes.
    assert blob["b"] == pytest.approx(-0.3, abs=0.05)


def test_book_citl_fits_on_quoted_rows_only():
    x, y, book = _citl_synthetic(600, seed=3)
    quoted = np.ones(x.size, dtype=bool)
    quoted[::3] = False
    mixed = np.where(quoted, book, np.nan)
    assert posthoc.fit_posthoc(_CITL, x, y, book=mixed) == posthoc.fit_posthoc(
        _CITL, x[quoted], y[quoted], book=book[quoted]
    )

    # Too few quoted rows is identity.
    x, y, book = _citl_synthetic(60, seed=5)
    sparse = np.full(x.size, np.nan)
    sparse[: posthoc._MIN_FIT_ROWS - 1] = book[: posthoc._MIN_FIT_ROWS - 1]
    assert posthoc.fit_posthoc(_CITL, x, y, book=sparse) is None
    sparse[posthoc._MIN_FIT_ROWS - 1] = book[posthoc._MIN_FIT_ROWS - 1]
    assert posthoc.fit_posthoc(_CITL, x, y, book=sparse) is not None


def test_book_citl_never_consults_outcomes():
    x, y, book = _citl_synthetic(300, seed=13)
    blob = posthoc.fit_posthoc(_CITL, x, y, book=book)
    rng = np.random.default_rng(0)
    for other_y in (rng.permutation(y), 1.0 - y, np.zeros_like(y)):
        assert posthoc.fit_posthoc(_CITL, x, other_y, book=book) == blob


def test_book_citl_is_offered_on_every_searchable_family():
    assert _CITL in posthoc.PROB_STAGE
    assert _CITL in posthoc.POSTHOC_SLUGS
    for spec in registered_strategies():
        if spec.axes:
            assert _CITL in spec.axes["posthoc"], spec.slug


def test_isotonic_pit_map_flattens_under_dispersed_pit():
    # Beta(0.5, 0.5) is U-shaped: the PIT signature of an UNDER-dispersed predictive. The
    # recalibration map is that PIT's own CDF, so applying it should uniformize.
    rng = np.random.default_rng(0)
    pit = rng.beta(0.5, 0.5, size=4000)
    blob = posthoc.fit_isotonic_pit(pit)
    recal = posthoc.apply_cdf_recal(blob, pit)
    assert _ks_uniform(recal) < 0.05 < _ks_uniform(pit)


def test_isotonic_pit_blob_round_trips_through_json():
    # The map is persisted as a stringified-JSON CSV column and a pickle key; it must
    # be plain-typed (lists/floats) and reproduce the same transform after a round-trip.
    rng = np.random.default_rng(1)
    blob = posthoc.fit_isotonic_pit(rng.beta(0.6, 1.4, size=2000))
    reloaded = json.loads(json.dumps(blob))
    u = np.linspace(0.0, 1.0, 101)
    np.testing.assert_allclose(
        posthoc.apply_cdf_recal(reloaded, u), posthoc.apply_cdf_recal(blob, u)
    )


def test_isotonic_pit_map_is_a_valid_cdf_transform():
    rng = np.random.default_rng(2)
    blob = posthoc.fit_isotonic_pit(rng.beta(0.5, 0.5, size=3000))
    u = np.linspace(0.0, 1.0, 201)
    g = posthoc.apply_cdf_recal(blob, u)
    assert np.all(np.diff(g) >= -1e-12)
    assert g[0] == 0.0 and g[-1] == 1.0
    assert g.min() >= 0.0 and g.max() <= 1.0


def test_isotonic_pit_map_does_not_duplicate_terminal_atom():
    # Discrete predictives can put an entire final equal-mass bin at PIT=1. The bin itself
    # then supplies the endpoint, so the explicit CDF anchor must not append a second 1.0 knot.
    pit = np.concatenate((np.linspace(0.01, 0.89, 90), np.ones(10)))
    blob = posthoc.fit_isotonic_pit(pit)

    assert blob is not None
    assert np.all(np.diff(blob["x"]) > 0.0)
    assert blob["x"][-2] == np.nextafter(1.0, 0.0)
    assert blob["y"][-2] < 1.0
    assert blob["x"][-1] == 1.0
    assert blob["y"][-1] == 1.0


def test_isotonic_pit_lambda_zero_is_identity():
    # g_lambda = lambda*g + (1-lambda)*identity: the pipeline's cross-fit selects lambda from a
    # grid, so lambda=0 being a pure no-op is load-bearing.
    rng = np.random.default_rng(4)
    pit = rng.beta(0.5, 0.5, size=2000)
    u = np.linspace(0.0, 1.0, 101)
    g0 = posthoc.apply_cdf_recal(posthoc.fit_isotonic_pit(pit, lam=0.0), u)
    np.testing.assert_allclose(g0, u, atol=1e-9)

    terminal_pit = np.concatenate((np.linspace(0.01, 0.89, 90), np.ones(10)))
    terminal_blob = posthoc.fit_isotonic_pit(terminal_pit, lam=0.0)
    left_of_one = np.nextafter(1.0, 0.0)
    assert posthoc.apply_cdf_recal(terminal_blob, np.array([left_of_one]))[0] == left_of_one


def test_select_pit_recal_cross_fit_ks_is_honest_not_in_sample():
    # cv_ks is an out-of-fold estimate, so it can never be better than the in-sample fit it
    # would otherwise flatter. This is what stops a high-DOF map false-shipping a knife-edge cell.
    rng = np.random.default_rng(6)
    pit = rng.beta(0.5, 0.5, size=800)
    blob, cv_ks = posthoc.select_pit_recal(pit)
    assert blob is not None and blob["lam"] > 0.0
    assert cv_ks < _ks_uniform(pit)
    assert cv_ks >= _ks_uniform(posthoc.apply_cdf_recal(blob, pit))


def test_crossfit_keeps_randomized_draws_grouped_by_source_row(monkeypatch):
    n = 50
    row_value = (np.arange(n) + 1.0) / (n + 2.0)
    draws = np.vstack([row_value, row_value + 1e-5])
    seen_train: list[np.ndarray] = []
    real_fit = posthoc.fit_isotonic_pit

    def recording_fit(pit, **kwargs):
        seen_train.append(np.asarray(pit))
        return real_fit(pit, **kwargs)

    monkeypatch.setattr(posthoc, "fit_isotonic_pit", recording_fit)
    posthoc.select_pit_recal(draws, lambdas=(0.5,), k=5)

    # Five fold fits, then the served map on every row.
    assert len(seen_train) == 6
    for train in seen_train[:5]:
        for first, second in zip(draws[0], draws[1], strict=True):
            assert np.any(np.isclose(train, first, atol=1e-12, rtol=0.0)) == np.any(
                np.isclose(train, second, atol=1e-12, rtol=0.0)
            )


def test_calibrate_dispersion_rung_c_hands_served_val_params_downstream():
    # Rung C bypasses the scalar (c, skew) fit, but step_calibrate_temperature and
    # step_compute_test_probabilities still read the served (raw) val/test params off the
    # returned dict; leaving any None crashes get_odds (ev=None). Pins that contract.
    rng = np.random.default_rng(9)
    n = 500
    mean, sigma, alpha = np.full(n, 6.0), np.full(n, 3.0), np.full(n, 2.0)
    fused = {
        "r_test": None,
        "r_blend_val": None,
        "alpha_blend": None,
        "alpha_blend_val": None,
        "beta_blend_val": None,
        "phi_test": None,
        "phi_blend_val": None,
        "weighted_mean": mean,
        "weighted_mean_val": mean,
        "sn_sigma_blend_test": sigma,
        "sn_sigma_blend_val": sigma,
        "sn_alpha_blend_test": alpha,
        "sn_alpha_blend_val": alpha,
        "mix_blend_test": None,
        "mix_blend_val": None,
    }
    splits = {"y_validation": pd.DataFrame({"Result": rng.gamma(2.0, 3.0, n)})}
    out = step_calibrate_dispersion(
        fused, splits, "SkewNormal", 100.0, posthoc_slug="cdf_recal_isotonic"
    )
    for key in (
        "val_weighted_mean_val",
        "sn_sigma_blend_val",
        "sn_alpha_blend_val",
        "sn_sigma_blend_test",
        "sn_alpha_blend_test",
    ):
        assert out[key] is not None, f"Rung C left {key} None — downstream get_odds will crash"
    assert out["c_opt"] == 1.0 and out["skew_cal"] == 0.0
    assert np.all(np.diff(out["pit_recal_blob"]["y"]) >= 0.0)


def _skewnormal_inputs():
    n = 300
    rng = np.random.default_rng(8)
    fused = {"weighted_mean": np.full(n, 18.0), "gate_blend_test": None}
    splits = {"B_test": pd.DataFrame({"Line": rng.uniform(8.0, 30.0, n)})}
    base = {"sn_sigma_blend_test": np.full(n, 5.0), "sn_alpha_blend_test": np.full(n, 2.0)}
    blob = posthoc.fit_isotonic_pit(rng.beta(0.5, 0.5, size=3000))
    return fused, splits, base, blob


def test_step_compute_test_probabilities_warps_over_through_g():
    # Gate 1 (Brier-skill) and Gate 5 (ECE) read the persisted ``P`` column, and a Rung-C
    # cell is *served* with the whole-CDF map applied, so the test-set over-prob the
    # pipeline records must be ``1 − g(F(line))``. A no-blob run must stay an exact no-op.
    fused, splits, base, blob = _skewnormal_inputs()
    raw = step_compute_test_probabilities(
        fused, {**base, "pit_recal_blob": None}, splits, {}, "SkewNormal", 1
    )
    rerun = step_compute_test_probabilities(
        fused, {**base, "pit_recal_blob": None}, splits, {}, "SkewNormal", 1
    )
    np.testing.assert_array_equal(raw, rerun)
    warped = step_compute_test_probabilities(
        fused, {**base, "pit_recal_blob": blob}, splits, {}, "SkewNormal", 1
    )
    np.testing.assert_allclose(warped[:, 1], 1.0 - posthoc.apply_cdf_recal(blob, raw[:, 0]))
    assert not np.allclose(warped[:, 1], raw[:, 1])


def test_skewnormal_probabilities_price_pushes_at_the_cell_step(monkeypatch):
    # Serving prices a SkewNormal integer line through get_odds(..., step=step), so the
    # test-set P and the temperature fit must hand get_odds the same step or the half-point
    # band around a push differs from the one the pickle serves (honest-receipts §6, I6a).
    fused, splits, base, _ = _skewnormal_inputs()
    n = len(splits["B_test"])
    fused["gate_blend_val"] = None
    splits["B_validation"] = splits["B_test"].round()
    splits["y_validation"] = pd.DataFrame(
        {"Result": np.random.default_rng(10).normal(18.0, 5.0, n)}
    )
    calibrated = {
        **base,
        "pit_recal_blob": None,
        "val_weighted_mean_val": fused["weighted_mean"],
        "sn_sigma_blend_val": base["sn_sigma_blend_test"],
        "sn_alpha_blend_val": base["sn_alpha_blend_test"],
    }
    steps_seen = []
    real_get_odds = line_probabilities.get_odds

    def recording_get_odds(*args, **kwargs):
        steps_seen.append(kwargs.get("step"))
        return real_get_odds(*args, **kwargs)

    monkeypatch.setattr(line_probabilities, "get_odds", recording_get_odds)
    step_compute_test_probabilities(fused, calibrated, splits, {}, "SkewNormal", 0.5)
    step_calibrate_temperature(fused, calibrated, splits, {}, "SkewNormal", 0.5)
    decoded = {
        "ev": fused["weighted_mean"],
        "gate_test": fused["gate_blend_test"],
        "sn_sigma_test": base["sn_sigma_blend_test"],
        "sn_alpha_test": base["sn_alpha_blend_test"],
    }
    build_y_proba_raw(splits["B_test"], decoded, "SkewNormal", 0.5)
    assert steps_seen == [0.5, 0.5, 0.5]


_MEAN_SLUG = "roe_mean"
_MEAN_BLOB = {"kind": "affine", "a": 0.15, "b": 1.25}
_EV_MODEL = np.array([0.20, 0.55, 1.10, 2.40, 4.75])
_EV_BOOK = np.array([0.05, 0.30, 1.60, 1.90, 6.10])
_CV = 0.8


def _fused_mean(dist, weight, ev_model):
    """The blended mean each family's ``fused_loc`` branch reports."""
    if dist == "SkewNormal":
        mean, _, _, _ = fused_loc(
            weight, ev_model, _EV_BOOK, _CV, dist, sigma=ev_model * 0.6, skew_alpha=np.full(5, 0.4)
        )
        return mean
    if dist == "NegBin":
        r, p, _ = fused_loc(weight, ev_model, _EV_BOOK, _CV, dist, r=np.full(5, 3.0))
        return r * (1 - p) / p
    if dist == "DPO":
        mean, _, _ = fused_loc(weight, ev_model, _EV_BOOK, _CV, dist, phi=np.full(5, 1.4))
        return mean
    alpha, beta, _ = fused_loc(weight, ev_model, _EV_BOOK, _CV, "Gamma", alpha=np.full(5, 2.0))
    return alpha / beta


def test_mean_correction_survives_the_pool():
    for dist in ("SkewNormal", "NegBin", "DPO", "Gamma"):
        # No authentic validation quote fuses at w = 1, where the fused mean IS the model mean,
        # so pre-fusion and post-fusion correction must agree bit for bit.
        pre = _fused_mean(dist, 1.0, posthoc.apply_posthoc(_MEAN_SLUG, _MEAN_BLOB, _EV_MODEL))
        post = posthoc.correct_fused_mean(
            _MEAN_SLUG, _MEAN_BLOB, _fused_mean(dist, 1.0, _EV_MODEL), None
        )
        assert np.allclose(pre, post, rtol=1e-12, atol=0.0), dist

        # At w < 1 a pre-fusion correction is discounted by the pool, so it under-delivers
        # exactly where the two legs disagree.
        pre = _fused_mean(dist, 0.9, posthoc.apply_posthoc(_MEAN_SLUG, _MEAN_BLOB, _EV_MODEL))
        fused = _fused_mean(dist, 0.9, _EV_MODEL)
        post = posthoc.correct_fused_mean(_MEAN_SLUG, _MEAN_BLOB, fused, None)
        assert np.allclose(post, posthoc.apply_posthoc(_MEAN_SLUG, _MEAN_BLOB, fused)), dist
        assert not np.allclose(pre, post), dist


def test_correct_fused_mean_applies_the_gate_exactly_once():
    # The mis-contract this replaces fit the corrector on the gate-EXCLUDED base mean
    # against the zero-INCLUSIVE Result, then let the gate hit the corrected value a
    # second time downstream. Here the corrector sees the served mean and the gate
    # divides straight back out, so the served mean is the corrected served mean.
    base = np.array([0.4, 1.2, 2.0, 3.1])
    gate = np.array([0.0, 0.25, 0.5, 0.75])
    blob = {"kind": "affine", "a": 0.1, "b": 1.4}
    corrected_base = posthoc.correct_fused_mean(_MEAN_SLUG, blob, base, gate)
    served_in = posthoc.served_mean(base, gate)
    assert np.allclose(
        posthoc.served_mean(corrected_base, gate),
        posthoc.apply_posthoc(_MEAN_SLUG, blob, served_in),
    )
    assert np.isclose(corrected_base[0], posthoc.apply_posthoc(_MEAN_SLUG, blob, base[:1])[0])
    # A prob-stage slug never touches the mean path.
    assert np.allclose(posthoc.correct_fused_mean("prob_recal_platt", blob, base, None), base)
