"""predictive_cdf is the distribution get_odds prices from: the identities that tie the two."""

import numpy as np
import pytest
from scipy.stats import nbinom

from sportstradamus.helpers.distributions import get_odds, predictive_cdf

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


@pytest.mark.parametrize(("dist", "mean", "cv", "param", "gate"), COUNT_CELLS)
@pytest.mark.parametrize("line", [0.5, 1.5, 2.5, 4.5])
def test_count_half_line_is_the_cdf_at_the_line(dist, mean, cv, param, gate, line):
    under = _odds(line, dist, mean, cv, param, NAN, gate)
    assert predictive_cdf(line, dist, mean, cv, param, NAN, gate) == pytest.approx(under, abs=1e-12)


@pytest.mark.parametrize(("dist", "mean", "cv", "param", "gate"), COUNT_CELLS)
@pytest.mark.parametrize("line", [1.0, 2.0, 3.0])
def test_count_whole_line_counts_half_the_push(dist, mean, cv, param, gate, line):
    under = _odds(line, dist, mean, cv, param, NAN, gate)
    cdf = predictive_cdf(np.array([line, line - 1]), dist, mean, cv, param, NAN, gate)
    assert cdf.mean() == pytest.approx(under, abs=1e-12)


@pytest.mark.parametrize(("dist", "mean", "cv", "param", "skew", "gate"), CONTINUOUS_CELLS)
@pytest.mark.parametrize(("line", "step", "high", "low"), STEP_POINTS)
def test_a_continuous_family_is_the_mean_of_its_step_points(
    dist, mean, cv, param, skew, gate, line, step, high, low
):
    under = _odds(line, dist, mean, cv, param, skew, gate, step)
    cdf = predictive_cdf(np.array([high, low]), dist, mean, cv, param, skew, gate)
    assert cdf.mean() == pytest.approx(under, abs=1e-12)


def test_the_gate_is_an_atom_at_zero():
    edges = np.array([-0.5, 0.5])
    below, through = predictive_cdf(edges, "ZINB", 1.8, 0.6, 2.5, NAN, 0.35)
    assert below == 0.0
    r = 2.5
    assert through == pytest.approx(0.35 + 0.65 * nbinom.pmf(0, r, r / (r + 1.8)), abs=1e-12)


@pytest.mark.parametrize("dist", ["NegBin", "DPO", "Gamma"])
def test_families_get_odds_never_gates_ignore_the_gate(dist):
    x = np.arange(-0.5, 8.5)
    gated = predictive_cdf(x, dist, 2.0, 0.5, NAN, NAN, 0.4)
    np.testing.assert_array_equal(gated, predictive_cdf(x, dist, 2.0, 0.5, NAN, NAN, NAN))


def test_a_zero_gate_is_none():
    x = np.arange(-0.5, 8.5)
    zero = predictive_cdf(x, "ZINB", 2.0, 0.5, 3.0, NAN, 0.0)
    np.testing.assert_array_equal(zero, predictive_cdf(x, "ZINB", 2.0, 0.5, 3.0, NAN, NAN))


def test_a_family_a_record_cannot_rebuild_raises():
    with pytest.raises(ValueError, match="Mixture"):
        predictive_cdf(1.5, "Mixture", 2.0, 0.5, NAN, NAN, NAN)
