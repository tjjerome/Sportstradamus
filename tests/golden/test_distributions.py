"""Golden pins for the serve-path distribution kernels in ``helpers.distributions``.

The numpy kernels here and the torch training heads are deliberately separate
implementations (the serve import graph stays torch-free), so the DPO and centered
SkewNormal pins assert they agree: any convention drift between training and serving
fails loudly. ``predictive_cdf`` is the distribution ``get_odds`` prices from, and the
identities that tie the two are pinned. Also pinned: the integer PIT and line settlement, the per-row CRPS
integrands the dispersion calibration and the crps blend weight share, the power de-vig,
the mean/SD -> shape inversion the volume serving path reads, every family's start
values, and each family's price, CDF and moments against scipy.
"""

from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gamma as gamma_dist
from scipy.stats import nbinom, norm, poisson, skewnorm

from sportstradamus.helpers import DecodedParams, predictive_std, shape_from_moments
from sportstradamus.helpers import integer_distribution as integer
from sportstradamus.helpers.distributions import (
    DP_PHI_CEILING,
    DP_PHI_FLOOR,
    ONE_SIDED_JUICE,
    SN_CENTERED_GAMMA1_BOUND,
    decode_predictive_mean,
    dp_crps,
    dp_log_pmf_grid,
    dp_mu_from_mean,
    dp_ppf,
    fused_loc,
    gamma_crps,
    get_ev,
    get_odds,
    get_push_prob,
    negbin_crps,
    no_vig_odds,
    predictive_cdf,
    set_model_start_values,
    skewnorm_crps,
    skewnormal_loc_from_mean,
    skewnormal_params_from_moments,
)


class _Model:
    start_values = None


def _start_values(dist, x, **kwargs):
    model = _Model()
    set_model_start_values(model, dist, x, **kwargs)
    return model.start_values


def test_dpo_numpy_kernel_matches_the_torch_kernel():
    torch = pytest.importorskip("torch")
    from sportstradamus.double_poisson import DoublePoissonTorch

    for mu, phi in [(0.5, 0.5), (0.5, 2.0), (1.5, 1.0), (2.0, 2.0), (6.0, 0.5)]:
        grid, log_pmf = dp_log_pmf_grid(mu, phi)
        torch_dist = DoublePoissonTorch(torch.tensor([mu]), torch.tensor([phi]))
        torch_lp = torch_dist.log_prob(torch.tensor(grid, dtype=torch.float32).unsqueeze(-1))
        np.testing.assert_allclose(
            log_pmf[:, 0], torch_lp.squeeze(-1).numpy(), atol=1e-4, err_msg=f"{mu=} {phi=}"
        )


def test_dpo_get_odds_get_ev_round_trip():
    # Pairs stay inside get_ev's SN_MAX_MEAN_FACTOR·line implied-mean cap.
    for line, true_ev in [(0.5, 0.4), (0.5, 1.2), (1.5, 0.4), (1.5, 2.6), (2.5, 1.2), (2.5, 2.6)]:
        under = get_odds(line, true_ev, "DPO", cv=0.8)
        assert 0.0 < under < 1.0
        assert get_ev(line, under, cv=0.8, dist="DPO") == pytest.approx(true_ev, rel=1e-3)


def test_dpo_push_prob_integer_and_half_lines():
    push_int = get_push_prob(2.0, 1.8, "DPO", cv=0.5)
    push_half = get_push_prob(2.5, 1.8, "DPO", cv=0.5)
    assert 0.0 < push_int < 1.0
    assert push_half == 0.0
    _, log_pmf = dp_log_pmf_grid(
        dp_mu_from_mean(np.array([1.8]), np.array([1.0 / (1.0 + 0.5 * 1.8)])),
        np.array([1.0 / (1.0 + 0.5 * 1.8)]),
    )
    assert push_int == pytest.approx(np.exp(log_pmf[2, 0]), rel=1e-9)


def test_fused_loc_dpo_endpoints_and_missing_model_phi():
    ev_model = np.array([2.0, 0.8])
    phi_model = np.array([2.0, 1.5])
    ev_book = np.array([1.6, 1.0])
    cv = 0.7
    mean_w1, phi_w1, gate = fused_loc(1.0, ev_model, ev_book, cv, "DPO", phi=phi_model)
    np.testing.assert_allclose(mean_w1, ev_model, rtol=1e-9)
    np.testing.assert_allclose(phi_w1, phi_model, rtol=1e-9)
    assert gate is None
    mean_w0, phi_w0, _ = fused_loc(0.0, ev_model, ev_book, cv, "DPO", phi=phi_model)
    np.testing.assert_allclose(mean_w0, ev_book, rtol=1e-9)
    np.testing.assert_allclose(phi_w0, 1.0 / (1.0 + cv * ev_book), rtol=1e-9)

    # A missing model phi collapses to the book's.
    phi_book = 1.0 / (1.0 + cv * ev_book)
    _, phi_none, _ = fused_loc(0.6, ev_model, ev_book, cv, "DPO", phi=None)
    _, phi_explicit, _ = fused_loc(0.6, ev_model, ev_book, cv, "DPO", phi=phi_book)
    np.testing.assert_allclose(phi_none, phi_book, rtol=1e-9)
    np.testing.assert_allclose(phi_none, phi_explicit, rtol=1e-9)


def test_decode_predictive_mean_dpo():
    params = pd.DataFrame({"mu": [0.5, 2.0], "phi": [2.0, 0.5]})
    decoded = decode_predictive_mean(params, "DPO")
    assert isinstance(decoded, DecodedParams)
    # The exact mean is the pmf-weighted sum over the support, not ``mu``.
    grid, log_pmf = dp_log_pmf_grid(params["mu"], params["phi"])
    np.testing.assert_allclose(decoded.ev, grid @ np.exp(log_pmf), rtol=1e-9)
    np.testing.assert_allclose(decoded.phi, params["phi"], rtol=1e-9)
    assert decoded.gate is None and decoded.r is None


def test_dp_crps_prefers_calibrated_dispersion():
    rng = np.random.default_rng(11)
    y = rng.poisson(2.0, size=400).astype(float)
    mu = np.full(400, 2.0)
    crps_right = dp_crps(y, mu, np.full(400, 1.0)).mean()
    crps_too_wide = dp_crps(y, mu, np.full(400, 0.1)).mean()
    crps_too_narrow = dp_crps(y, mu, np.full(400, 20.0)).mean()
    assert crps_right < crps_too_wide
    assert crps_right < crps_too_narrow


def test_get_odds_routes_mixture_to_kernel_and_never_pushes():
    mix = {
        "w1": np.array([0.6, 0.4]),
        "loc1": np.array([10.0, 8.0]),
        "scale1": np.array([2.0, 1.5]),
        "loc2": np.array([16.0, 12.0]),
        "scale2": np.array([3.0, 2.0]),
    }
    got = get_odds(12.5, np.array([12.4, 9.6]), "Mixture", mix=mix)
    # Default step=1 puts (high, low) at (13.0, 12.0) for a 12.5 line; the kernel
    # splits the mass between them evenly, so it is the mean of the two mixture CDFs.
    expected = np.mean(
        [
            mix["w1"] * norm.cdf(edge, mix["loc1"], mix["scale1"])
            + (1 - mix["w1"]) * norm.cdf(edge, mix["loc2"], mix["scale2"])
            for edge in (13.0, 12.0)
        ],
        axis=0,
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert np.all((got > 0.0) & (got < 1.0))
    assert get_push_prob(3.0, 3.4, "Mixture") == 0.0


def test_observation_points_and_seeded_randomized_pit():
    lower, upper = integer.observation_cdf_points(np.array([0.0, 1.0, 4.0]))
    np.testing.assert_array_equal(lower, [-1, 0, 3])
    np.testing.assert_array_equal(upper, [0, 1, 4])

    outcomes = np.array([0.0, 2.0, 5.0])
    lower = np.array([0.0, 0.2, 0.8])
    upper = np.array([0.3, 0.55, 0.8])
    expected_uniforms = np.random.default_rng(integer.RANDOMIZED_PIT_SEED).random(
        (integer.RANDOMIZED_PIT_DRAWS, 3)
    )
    expected = lower[None, :] + expected_uniforms * (upper - lower)[None, :]

    first = integer.randomized_pit(outcomes, lower, upper)
    second = integer.randomized_pit(outcomes, lower, upper)

    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, first)
    assert np.all((first[:, 0] >= 0.0) & (first[:, 0] <= 0.3))
    assert np.all((first[:, 1] >= 0.2) & (first[:, 1] <= 0.55))
    np.testing.assert_array_equal(first[:, 2], np.full(integer.RANDOMIZED_PIT_DRAWS, 0.8))


def test_whole_and_half_lines_use_exact_integer_settlement_points():
    lines = np.array([0.0, 0.5, 2.0, 2.5])
    lower_points, upper_points = integer.line_cdf_points(lines)

    np.testing.assert_array_equal(lower_points, [-1, 0, 1, 2])
    np.testing.assert_array_equal(upper_points, [0, 0, 2, 2])

    settled = integer.settlement_probabilities(
        lines,
        lower_cdf=np.array([0.0, 0.2, 0.6, 0.85]),
        upper_cdf=np.array([0.2, 0.2, 0.85, 0.85]),
    )

    np.testing.assert_allclose(settled.under, [0.0, 0.2, 0.6, 0.85])
    np.testing.assert_allclose(settled.push, [0.2, 0.0, 0.25, 0.0])
    np.testing.assert_allclose(settled.over, [0.8, 0.8, 0.15, 0.15])
    np.testing.assert_allclose(settled.under + settled.push + settled.over, 1.0)

    # A line below zero respects the nonnegative support.
    below = integer.settlement_probabilities(
        np.array([-0.5]), lower_cdf=np.array([0.0]), upper_cdf=np.array([0.0])
    )
    np.testing.assert_array_equal(below.under, [0.0])
    np.testing.assert_array_equal(below.push, [0.0])
    np.testing.assert_array_equal(below.over, [1.0])


def test_integer_kernels_reject_invalid_inputs():
    for outcomes, message in [
        (np.array([np.nan]), "finite"),
        (np.array([-1.0]), "nonnegative"),
        (np.array([1.5]), "integers"),
    ]:
        with pytest.raises(ValueError, match=message):
            integer.observation_cdf_points(outcomes)
    for lower, upper, message in [
        (np.array([np.nan]), np.array([0.2]), "finite"),
        (np.array([-0.1]), np.array([0.2]), r"\[0, 1\]"),
        (np.array([0.1]), np.array([1.1]), r"\[0, 1\]"),
        (np.array([0.7]), np.array([0.6]), "monotone"),
        (np.array([0.1]), np.array([0.2]), "nonnegative support"),
    ]:
        with pytest.raises(ValueError, match=message):
            integer.randomized_pit(np.array([0.0]), lower, upper)
    with pytest.raises(ValueError, match="match the observation or line shape"):
        integer.randomized_pit(
            np.array([1.0, 2.0]), lower_cdf=np.array([0.2]), upper_cdf=np.array([0.4, 0.7])
        )
    with pytest.raises(ValueError, match="whole or half"):
        integer.line_cdf_points(np.array([1.25]))
    with pytest.raises(ValueError, match="finite"):
        integer.line_cdf_points(np.array([np.inf]))
    with pytest.raises(ValueError, match="half-line"):
        integer.settlement_probabilities(
            np.array([1.5]), lower_cdf=np.array([0.4]), upper_cdf=np.array([0.5])
        )
    with pytest.raises(ValueError, match="nonnegative support"):
        integer.settlement_probabilities(
            np.array([0.0]), lower_cdf=np.array([0.1]), upper_cdf=np.array([0.4])
        )


def test_crps_integrands_match_independent_oracles():
    # SkewNormal at zero skew against the Gaussian closed form (Gneiting & Raftery 2007). Grid
    # resolution (500 pts, left-Riemann sum·dx matching _dispersion_crps_loss) bounds the
    # absolute accuracy at ~2-3%; the fit only needs the arg-min, which is grid-invariant.
    rng = np.random.default_rng(0)
    loc, scale, y = rng.uniform(5, 25, 50), rng.uniform(1, 5, 50), rng.uniform(0, 30, 50)
    z = (y - loc) / scale
    gaussian = scale * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    assert np.allclose(skewnorm_crps(y, loc, scale, np.zeros(50)), gaussian, rtol=3e-2, atol=0.05)

    # NegBin against a brute-force support sum.
    r, p, y = np.array([4.0, 8.0]), np.array([0.4, 0.6]), np.array([3.0, 5.0])
    k = np.arange(0, 400)
    want = np.array([np.sum((nbinom.cdf(k, r[i], p[i]) - (y[i] <= k)) ** 2) for i in range(2)])
    assert np.allclose(negbin_crps(y, r, p), want, rtol=1e-6)

    # Gamma's closed form against a fine-grid integral of the same CDF.
    alpha, scale, y = np.array([2.0, 5.0]), np.array([3.0, 1.5]), np.array([4.0, 8.0])
    x = np.linspace(0, 200, 60000)
    dx = x[1] - x[0]
    want = np.array(
        [
            np.sum((gamma_dist.cdf(x, alpha[i], scale=scale[i]) - (y[i] <= x)) ** 2) * dx
            for i in range(2)
        ]
    )
    assert np.allclose(gamma_crps(y, alpha, scale), want, rtol=1e-2, atol=1e-2)


def test_skewnorm_crps_gate_shrinks_zero_outcome_crps():
    # More correctly-placed gate mass at zero lowers a zero outcome's CRPS.
    y = np.array([0.0])
    loc, scale, alpha = np.array([8.0]), np.array([3.0]), np.array([2.0])
    hi = skewnorm_crps(y, loc, scale, alpha, gate=np.array([0.9]))
    lo = skewnorm_crps(y, loc, scale, alpha, gate=np.array([0.1]))
    assert hi[0] < lo[0]


def test_crps_integrands_accept_scalar_gate():
    # A no-zero-inflation cell (e.g. SkewNormal AST) blends to a *scalar* gate, not a
    # per-row array. Each integrand must broadcast that constant to all rows — the same
    # value as passing a full array of it — not crash indexing a 0-d array.
    y = np.array([1.0, 2.0, 3.0, 0.0])
    cases = (
        (skewnorm_crps, (y, np.full(4, 1.5), np.full(4, 1.0), np.full(4, 2.0))),
        (negbin_crps, (y, np.full(4, 5.0), np.full(4, 0.5))),
        (gamma_crps, (y, np.full(4, 2.0), np.full(4, 1.0))),
    )
    for fn, args in cases:
        scalar = fn(*args, gate=0.2)
        array = fn(*args, gate=np.full(4, 0.2))
        assert scalar.shape == (4,)
        assert np.allclose(scalar, array)


def test_power_devig_corrects_only_lopsided_quotes():
    """``method="power"`` raises each raw implied probability to a common exponent solving
    ``o**k + u**k == 1`` (Clarke, Kovalchik & Ingram 2017), only on lopsided quotes
    (``|p_over - 0.5| > 0.3``); on the body it is the proportional default.
    """
    assert no_vig_odds(1.909, 1.909, method="power") == pytest.approx([0.5, 0.5], abs=1e-9)

    over_dec, under_dec = 1.2, 5.0  # raw implied 0.8333 / 0.2 -> |p-0.5| > 0.3
    p_over, p_under = no_vig_odds(over_dec, under_dec, method="power")
    assert p_over + p_under == pytest.approx(1.0, abs=1e-9)
    o_raw, u_raw = 1 / over_dec, 1 / under_dec
    k_over = np.log(p_over) / np.log(o_raw)
    k_under = np.log(p_under) / np.log(u_raw)
    assert k_over == pytest.approx(k_under, abs=1e-6)  # one common power
    assert p_over != pytest.approx(o_raw / (o_raw + u_raw), abs=1e-3)

    assert no_vig_odds(1.8, 2.1, method="power") == pytest.approx(no_vig_odds(1.8, 2.1), abs=1e-12)


def test_a_price_of_100_or_more_is_a_long_shot_not_american_odds():
    """Every caller passes decimal prices, and 200 to 1 posts as 201.0.

    Read as American +201 it priced .31: every rung a book quoted at 100.0 or longer was
    archived near a third, where the book says under one in a hundred.
    """
    assert no_vig_odds(201.0)[0] == pytest.approx(1 / 201.0 / ONE_SIDED_JUICE)
    assert no_vig_odds(151.0, 1.004)[0] == pytest.approx((1 / 151.0) / (1 / 151.0 + 1 / 1.004))


def test_shape_from_moments_round_trips_through_predictive_std():
    """The volume serving path reads a market's budget-rescaled mean/SD and needs its family's
    shape back for ``fused_loc``. A missing shape raises in DPO's clip and silently blends
    ``nan`` in every other family.
    """
    # Every std exceeds sqrt(mean), inside NegBin's over-dispersed support.
    mean = np.array([3.0, 10.0, 28.5, 62.0])
    std = np.array([2.0, 4.0, 8.25, 12.0])
    for dist, field, column in [
        ("NegBin", "r", "Model R"),
        ("ZINB", "r", "Model R"),
        ("DPO", "phi", "Model Phi"),
        ("Gamma", "alpha", "Model Alpha"),
        ("ZAGamma", "alpha", "Model Alpha"),
        ("SkewNormal", "sigma", "Model Sigma"),
    ]:
        recovered = shape_from_moments(dist, mean, std)
        assert recovered is not None, dist
        assert recovered[0] == column
        back = predictive_std(dist, DecodedParams(ev=mean, **{field: recovered[1]}))
        np.testing.assert_allclose(back, std, rtol=1e-9, err_msg=dist)

    assert shape_from_moments("Poisson", mean, std) is None
    assert shape_from_moments("Mixture", mean, std) is None


def test_shape_from_moments_stays_inside_each_kernels_support():
    # fused_loc clips phi to the same bounds; pin it at the source where the log-pool reads it.
    assert shape_from_moments("DPO", np.array([100.0]), np.array([0.01]))[1][0] == DP_PHI_CEILING
    assert shape_from_moments("DPO", np.array([1.0]), np.array([500.0]))[1][0] == DP_PHI_FLOOR
    # var < mean is outside NegBin's support: the floor keeps r finite, the Poisson limit.
    mean = np.array([10.0])
    _, r = shape_from_moments("NegBin", mean, np.array([1.0]))
    assert np.isfinite(r).all()
    np.testing.assert_allclose(
        predictive_std("NegBin", DecodedParams(ev=mean, r=r)), np.sqrt(mean), rtol=1e-6
    )


def test_zero_dispersion_row_borrows_the_batch_median():
    """A one-game player (``STDYr = 0``) seeds the batch's typical scale, not the clip floor.

    The ``1e-6`` floor handed the NLL a near-zero sigma whose gradient blew the scale head up
    for every row sharing its leaves: the deterministic WNBA PA fit in
    ``tests/integration/test_centered_sn_live_path.py`` drifted from a scale of 6.5 after one
    round to 62 after thirty, and its mean from 12.3 to 8.5, on 25 such rows in 2,800.
    """
    batch = pd.DataFrame(
        {"MeanYr": [12.0, 20.0, 8.0, 15.0], "STDYr": [4.0, 6.0, 0.0, 5.0], "ZeroYr": 0.0}
    )
    for kwargs, expected_scale in [
        ({}, [4.0, 6.0, 5.0, 5.0]),
        ({"offset_mode": True}, [4.0, 6.0, 5.0, 5.0]),
        ({"normalized": True}, [4.0 / 12.0, 6.0 / 20.0, 5.0 / 8.0, 5.0 / 15.0]),
    ]:
        sv = _start_values("SkewNormal", batch, **kwargs)
        np.testing.assert_allclose(sv[:, 1], np.log(expected_scale), err_msg=str(kwargs))


_SN_X = pd.DataFrame(
    {"MeanYr": [5.0, 12.0, 0.5, 25.0], "STDYr": [3.0, 4.0, 1.0, 6.0], "ZeroYr": [0.1, 0, 0.6, 0.05]}
)


def test_centered_skewnormal_seed_matches_the_direct_mean_and_sd():
    """``sn_param="centered"`` seeds ``(mean, log sd, atanh(gamma1/bound))``. The direct alpha
    seed is 0, so its loc/scale seeds are already the predictive mean/sd and the centered seeds
    must match them bit for bit.
    """
    sv = _start_values("SkewNormal", _SN_X, sn_param="centered")
    assert sv.shape == (len(_SN_X), 3)
    np.testing.assert_allclose(sv[:, 0], _SN_X["MeanYr"])
    np.testing.assert_allclose(np.exp(sv[:, 1]), _SN_X["STDYr"])
    # gamma1 starts just off zero, where the CP-to-DP inversion's gradient is finite.
    np.testing.assert_allclose(SN_CENTERED_GAMMA1_BOUND * np.tanh(sv[:, 2]), 0.05)
    for branch in ({}, {"offset_mode": True}, {"normalized": True}):
        direct = _start_values("SkewNormal", _SN_X, sn_param="direct", **branch)
        centered = _start_values("SkewNormal", _SN_X, sn_param="centered", **branch)
        assert np.all(direct[:, 2] == 0.0)
        np.testing.assert_array_equal(centered[:, :2], direct[:, :2], err_msg=str(branch))


def test_gamma1_bound_cross_pin():
    """``helpers.distributions`` duplicates the training head's bound to stay torch-free."""
    pytest.importorskip("torch")
    from sportstradamus import skew_normal_centered

    assert SN_CENTERED_GAMMA1_BOUND == skew_normal_centered.GAMMA1_MAX


def test_dpo_start_values_shape_and_space():
    x = pd.DataFrame({"MeanYr": [1.5, 0.6], "STDYr": [1.0, 1.2], "ZeroYr": [0.1, 0.4]})
    sv = _start_values("DPO", x)
    assert sv.shape == (2, 2)
    softplus = np.log1p(np.exp(sv))
    np.testing.assert_allclose(softplus[:, 0], x["MeanYr"], rtol=1e-3)
    assert np.all(softplus[:, 1] >= 0.25) and np.all(softplus[:, 1] <= 4.0)


NAN = float("nan")
# The get_odds keyword each family's shape travels in, as model_prob passes a record's.
SHAPE_KWARG = {
    "NegBin": "r",
    "ZINB": "r",
    "DPO": "phi",
    "SkewNormal": "sigma",
    "Gamma": "alpha",
    "ZAGamma": "alpha",
}

# (dist, mean, cv, param, gate): a NaN param reads the cv default, a NaN gate none.
COUNT_CELLS = [
    ("NegBin", 2.4, 0.6, 3.0, NAN),
    ("NegBin", 2.4, 0.6, NAN, NAN),
    ("ZINB", 1.8, 0.6, 2.5, 0.35),
    ("ZINB", 1.8, 0.6, NAN, 0.35),
    # A cell missing from the calibration reads cv 1, which get_odds prices as a Poisson.
    ("NegBin", 2.4, 1.0, NAN, NAN),
    ("ZINB", 1.8, 1.0, NAN, 0.35),
    ("DPO", 2.1, 0.5, 1.4, NAN),
    ("DPO", 0.4, 0.5, NAN, NAN),
]
# (dist, mean, cv, param, skew, gate).
CONTINUOUS_CELLS = [
    ("SkewNormal", 61.0, 0.4, 22.0, 1.5, NAN),
    ("SkewNormal", 61.0, 0.4, 22.0, -6.0, 0.06),
    ("SkewNormal", 61.0, 0.4, NAN, NAN, NAN),
    ("SkewNormal", 61.0, 0.4, NAN, NAN, 0.06),
    ("Gamma", 61.0, 0.4, 5.5, NAN, NAN),
    ("Gamma", 61.0, 0.4, NAN, NAN, NAN),
    ("ZAGamma", 61.0, 0.4, 5.5, NAN, 0.06),
    ("ZAGamma", 61.0, 0.4, NAN, NAN, 0.06),
]
# (line, step, high, low): the step points get_odds averages a continuous family's CDF at.
STEP_POINTS = [
    (0.5, 1.0, 1.0, 0.0),
    (60.5, 1.0, 61.0, 60.0),
    (61.0, 1.0, 62.0, 60.0),
    (60.5, 0.5, 61.0, 60.0),
    (61.0, 0.5, 61.5, 60.5),
    (12.55, 1.0, 13.0, 12.0),
]


def _odds(line, dist, mean, cv, param, skew, gate, step=1.0):
    """get_odds as model_prob feeds it a record's columns."""
    shape = {} if np.isnan(param) else {SHAPE_KWARG[dist]: param}
    return get_odds(
        line,
        mean,
        dist,
        cv,
        step=step,
        skew_alpha=None if np.isnan(skew) else skew,
        gate=None if np.isnan(gate) else gate,
        **shape,
    )


def test_count_half_line_is_the_cdf_at_the_line():
    for (dist, mean, cv, param, gate), line in product(COUNT_CELLS, [0.5, 1.5, 2.5, 4.5]):
        under = _odds(line, dist, mean, cv, param, NAN, gate)
        cdf = predictive_cdf(line, dist, mean, cv, param, NAN, gate)
        assert cdf == pytest.approx(under, abs=1e-12), (dist, mean, cv, param, gate, line)


def test_count_whole_line_counts_half_the_push():
    for (dist, mean, cv, param, gate), line in product(COUNT_CELLS, [0.0, 1.0, 2.0, 3.0]):
        under = _odds(line, dist, mean, cv, param, NAN, gate)
        cdf = predictive_cdf(np.array([line, line - 1]), dist, mean, cv, param, NAN, gate)
        assert cdf.mean() == pytest.approx(under, abs=1e-12), (dist, mean, cv, param, gate, line)


def test_a_continuous_family_is_the_mean_of_its_step_points():
    for cell, (line, step, high, low) in product(CONTINUOUS_CELLS, STEP_POINTS):
        dist, mean, cv, param, skew, gate = cell
        under = _odds(line, dist, mean, cv, param, skew, gate, step)
        cdf = predictive_cdf(np.array([high, low]), dist, mean, cv, param, skew, gate)
        assert cdf.mean() == pytest.approx(under, abs=1e-12), (cell, line, step)


def test_the_gate_is_an_atom_at_zero():
    edges = np.array([-0.5, 0.5])
    below, through = predictive_cdf(edges, "ZINB", 1.8, 0.6, 2.5, NAN, 0.35)
    assert below == 0.0
    r = 2.5
    assert through == pytest.approx(0.35 + 0.65 * nbinom.pmf(0, r, r / (r + 1.8)), abs=1e-12)


def test_families_get_odds_never_gates_ignore_the_gate():
    x = np.arange(-0.5, 8.5)
    for dist in ["NegBin", "DPO", "Gamma"]:
        gated = predictive_cdf(x, dist, 2.0, 0.5, NAN, NAN, 0.4)
        np.testing.assert_array_equal(gated, predictive_cdf(x, dist, 2.0, 0.5, NAN, NAN, NAN))


def test_a_zero_gate_is_none():
    x = np.arange(-0.5, 8.5)
    zero = predictive_cdf(x, "ZINB", 2.0, 0.5, 3.0, NAN, 0.0)
    np.testing.assert_array_equal(zero, predictive_cdf(x, "ZINB", 2.0, 0.5, 3.0, NAN, NAN))


def test_a_family_a_record_cannot_rebuild_raises():
    with pytest.raises(ValueError, match="Mixture"):
        predictive_cdf(1.5, "Mixture", 2.0, 0.5, NAN, NAN, NAN)


def _scipy_under(cdf, line):
    """P(X < line) plus half of P(X == line) on the integer lattice, from a scipy CDF."""
    below = cdf(np.ceil(line) - 1)
    return below + (cdf(np.floor(line)) - below) / 2


def test_count_prices_match_scipy_at_half_and_whole_lines():
    """An under is everything below the line plus half the push, in scipy's (n, p)."""
    r, mean, gate = 3.0, 2.4, 0.3
    p = r / (r + mean)
    assert nbinom.mean(r, p) == pytest.approx(mean)

    def zinb_cdf(k):
        return gate + (1 - gate) * nbinom.cdf(k, r, p)

    for line in [0.5, 1.0, 2.5, 3.0, 7.5]:
        cases = [
            (get_odds(line, mean, "NegBin", r=r), lambda k: nbinom.cdf(k, r, p)),
            (get_odds(line, mean, "ZINB", r=r, gate=gate), zinb_cdf),
            (get_odds(line, mean, "Poisson"), lambda k: poisson.cdf(k, mean)),
            # Double Poisson at phi = 1 is the Poisson, and its mu is then the exact mean.
            (get_odds(line, mean, "DPO", phi=1.0), lambda k: poisson.cdf(k, mean)),
        ]
        for got, cdf in cases:
            assert got == pytest.approx(_scipy_under(cdf, line), abs=1e-9), line
        whole = float(line).is_integer()
        assert get_push_prob(line, mean, "NegBin", r=r) == pytest.approx(
            nbinom.pmf(line, r, p) if whole else 0.0
        )
        assert get_push_prob(line, mean, "ZINB", r=r, gate=gate) == pytest.approx(
            (1 - gate) * nbinom.pmf(line, r, p) if whole else 0.0
        )
    # The gate's whole mass pushes at a line of zero.
    assert get_push_prob(0.0, mean, "ZINB", r=r, gate=gate) == pytest.approx(
        gate + (1 - gate) * nbinom.pmf(0, r, p)
    )


def test_double_poisson_at_unit_precision_is_the_poisson():
    mu = np.array([0.4, 2.0, 9.5])
    grid, log_pmf = dp_log_pmf_grid(mu, 1.0)
    np.testing.assert_allclose(np.exp(log_pmf), poisson.pmf(grid[:, None], mu), atol=1e-12)
    unit = pd.DataFrame({"mu": mu, "phi": 1.0})
    np.testing.assert_allclose(decode_predictive_mean(unit, "DPO").ev, mu, rtol=1e-12)
    for q in [0.05, 0.5, 0.95]:
        np.testing.assert_array_equal(dp_ppf(q, mu, np.ones(3)), poisson.ppf(q, mu))


def test_continuous_prices_match_scipy():
    mean, cv, sigma, skew, gate = 61.0, 0.4, 22.0, 1.5, 0.06
    alpha = 1 / cv**2
    loc = skewnormal_loc_from_mean(mean, sigma, skew)
    assert skewnorm.mean(skew, loc=loc, scale=sigma) == pytest.approx(mean)
    x = np.array([-40.0, 0.0, 35.5, 61.0, 140.0])

    def gamma_cdf(v):
        return gamma_dist.cdf(v, alpha, scale=mean / alpha)

    def skew_cdf(v):
        return skewnorm.cdf(v, skew, loc=loc, scale=sigma)

    np.testing.assert_allclose(
        predictive_cdf(x, "Gamma", mean, cv, NAN, NAN, NAN), gamma_cdf(x), atol=1e-12
    )
    # Owen's T closed form against scipy's numerical integral of the density.
    np.testing.assert_allclose(
        predictive_cdf(x, "SkewNormal", mean, cv, sigma, skew, NAN), skew_cdf(x), atol=1e-9
    )
    for line, step, high, low in STEP_POINTS:
        assert get_odds(line, mean, "Gamma", cv, step=step) == pytest.approx(
            (gamma_cdf(high) + gamma_cdf(low)) / 2, abs=1e-12
        )
        assert get_odds(
            line, mean, "SkewNormal", sigma=sigma, skew_alpha=skew, gate=gate, step=step
        ) == pytest.approx(gate + (1 - gate) * (skew_cdf(high) + skew_cdf(low)) / 2, abs=1e-9)
        # A Normal ignores the skew it is handed: a game line inverts symmetrically.
        assert get_odds(
            line, mean, "Normal", sigma=sigma, skew_alpha=skew, step=step
        ) == pytest.approx((norm.cdf(high, mean, sigma) + norm.cdf(low, mean, sigma)) / 2)


def test_moment_maps_match_scipy():
    # A target skew past the SkewNormal bound keeps the variance and the largest skew it has.
    for var, target, reached in [
        (4.0, 0.5, 0.5),
        (9.0, -0.8, -0.8),
        (2.0, 0.0, 0.0),
        (5.0, 2.0, 0.9952),
    ]:
        sigma, alpha = skewnormal_params_from_moments(var, target)
        got_var, got_skew = skewnorm.stats(alpha, scale=sigma, moments="vs")
        assert (got_var, got_skew) == pytest.approx((var, reached), abs=1e-9)

    r, mean, alpha, sigma, skew = 3.0, 2.4, 5.5, 22.0, -1.5
    for dist, decoded, want in [
        (
            "NegBin",
            DecodedParams(ev=np.array([mean]), r=np.array([r])),
            nbinom.std(r, r / (r + mean)),
        ),
        (
            "Gamma",
            DecodedParams(ev=np.array([mean]), alpha=np.array([alpha])),
            gamma_dist.std(alpha, scale=mean / alpha),
        ),
        (
            "SkewNormal",
            DecodedParams(ev=np.array([mean]), sigma=np.array([sigma]), skew=np.array([skew])),
            skewnorm.std(skew, scale=sigma),
        ),
    ]:
        assert predictive_std(dist, decoded)[0] == pytest.approx(want), dist

    # LightGBMLSS hands torch's success probability, the complement of scipy's.
    params = pd.DataFrame({"total_count": [3.0, 8.0], "probs": [0.4, 0.15]})
    np.testing.assert_allclose(
        decode_predictive_mean(params, "NegBin").ev,
        nbinom.mean(params["total_count"], 1 - params["probs"]),
    )


def test_get_ev_inverts_a_scipy_price():
    r, alpha = 3.0, 1 / 0.4**2
    for kwargs, under, mean in [
        ({"dist": "Poisson"}, poisson.cdf(2, 3.2), 3.2),
        ({"dist": "NegBin", "r": r}, nbinom.cdf(2, r, r / (r + 3.2)), 3.2),
        # A continuous family prices a half line as the mean of its CDF at the whole numbers
        # either side.
        (
            {"dist": "Gamma", "cv": 0.4},
            gamma_dist.cdf([2, 3], alpha, scale=3.2 / alpha).mean(),
            3.2,
        ),
        # An even price on a symmetric family is the line itself.
        ({"dist": "Normal", "cv": 0.05}, 0.5, 2.5),
    ]:
        assert get_ev(2.5, under, **kwargs) == pytest.approx(mean, rel=1e-4), kwargs
