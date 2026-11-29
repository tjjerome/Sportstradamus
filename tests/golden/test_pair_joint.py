"""The copula's pair chance: both legs of a pair hitting, read off the bivariate normal."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from sportstradamus.prediction.joint import pair_joint

_CHANCES = np.array([0.05, 0.30, 0.50, 0.70, 0.95])


@pytest.mark.parametrize("rho", [-0.8, -0.3, 0.2, 0.5, 0.8])
def test_pair_joint_is_the_bivariate_normal_orthant(rho: float) -> None:
    """Every pair of chances agrees with SciPy's bivariate normal at the legs' thresholds."""
    n = len(_CHANCES)
    corr = np.full((n, n), rho)

    joint = pair_joint(_CHANCES, corr)

    z = norm.ppf(_CHANCES)
    for i in range(n):
        for j in range(n):
            exact = multivariate_normal.cdf([z[i], z[j]], cov=[[1.0, rho], [rho, 1.0]])
            assert joint[i, j] == pytest.approx(exact, abs=1e-4)


def test_pair_joint_matches_the_closed_form_at_even_chances() -> None:
    """At two even chances the orthant is 1/4 + asin(rho) / 2 pi, exactly."""
    rho = np.array([[0.0, 0.4], [-0.6, 0.9]])

    joint = pair_joint(np.array([0.5, 0.5]), rho)

    assert joint == pytest.approx(0.25 + np.arcsin(rho) / (2 * np.pi), abs=1e-6)


def test_pair_joint_of_unlinked_legs_is_the_product_and_stays_inside_its_bounds() -> None:
    """No correlation gives the independent product; any correlation stays between the
    Frechet bounds, so a pair is never likelier than its rarer leg."""
    n = len(_CHANCES)
    product = np.outer(_CHANCES, _CHANCES)

    assert pair_joint(_CHANCES, np.zeros((n, n))) == pytest.approx(product, abs=1e-12)

    # At |rho| = 1 the quadrature stops short of the Frechet bound (up to 0.004 inside it) and
    # strays past it by less than 1e-7, so a slack of 1e-6 covers it.
    for rho in (-1.0, -0.95, 0.95, 1.0):
        joint = pair_joint(_CHANCES, np.full((n, n), rho))
        assert np.isfinite(joint).all()
        assert (joint <= np.minimum.outer(_CHANCES, _CHANCES) + 1e-6).all()
        assert (joint >= np.maximum(np.add.outer(_CHANCES, _CHANCES) - 1, 0) - 1e-6).all()
        assert ((joint > product) == (rho > 0)).all()
