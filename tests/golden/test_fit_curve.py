"""The fit's distribution: one curve a player-market, its offers' pillars pooled and tilted."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import gamma, nbinom, poisson

from sportstradamus.blend import fit_curve, live_fit, tilt
from sportstradamus.helpers.distributions import (
    apply_cdf_recal,
    ev_ceiling,
    predictive_cdf,
    skewnormal_params_from_moments,
)
from sportstradamus.helpers.io import SIM_LEG_KEYS
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION
from sportstradamus.simulation import run

NAN = float("nan")
LEG = {"Values": np.arange(7.0), "Mass": np.array([0.1, 0.15, 0.2, 0.2, 0.15, 0.1, 0.1])}
# A leg no simulated game put at 2.
GAPPED = {"Values": np.array([0.0, 1.0, 3.0, 4.0]), "Mass": np.array([0.3, 0.3, 0.2, 0.2])}
# A book-fallback row the books never priced: it has no parametric leg at all.
NO_PARAMETRIC = {"Model Version": BOOK_FALLBACK_VERSION, "Book Base Mean": NAN}
WEIGHTS = {"a1": 0.1, "w_book": 0.5, "w_model": 0.3, "w_fb": 0.2, "w_sim": 0.4}
# One pillar alone in the pool, which is then that pillar's leg.
MODEL_ALONE = {"Model Share": 1.0, "Book Share": 0.0, "Sim Share": 0.0}
BOOKS_ALONE = {"Model Share": 0.0, "Book Share": 1.0, "Sim Share": 0.0}
SIM_ALONE = {"Model Share": 0.0, "Book Share": 0.0, "Sim Share": 1.0}
# A bin with less of the pool than this is left out of a tilt's regression: its log is rounding.
REAL = 1e-12
# A served mean of 0 puts the model's whole leg on 0, so the pool has no spread to tilt.
MODEL_ON_ZERO = {"Projection": 0.0, "Bet": "Under", "Line": 1.5, "Offer Fit Prob": 0.87}
POOL_ON_ZERO = {"Projection": 0.0, "Bet": "Under", "Line": 0.5, "Offer Fit Prob": 0.62}
FANTASY = {"Dist": "SkewNormal", "Projection": 31.0, "Model Param": 9.0, "Served Skew": 0.5}


def _row(**columns) -> dict:
    """A served NegBin record, its Over at 2.5 on Underdog, priced by the books and given every share."""
    return {
        "League": "NFL",
        "Platform": "Underdog",
        "Bet": "Over",
        "Line": 2.5,
        "Dist": "NegBin",
        "CV": 0.6,
        "Projection": 2.4,
        "Gate": NAN,
        "Model Param": 3.0,
        "Served Skew": NAN,
        "Model PIT Recal": None,
        "Model Version": "nfl.v1",
        "Book Base Mean": 2.0,
        "Book Param": NAN,
        "Book Skew": NAN,
        "Book Gate": NAN,
        "Win Prob": 0.47,
        "Book Prob": 0.45,
        "Sim Prob": 0.5,
        "Offer Fit Prob": 0.52,
        "Model Share": 0.3,
        "Book Share": 0.3,
        "Sim Share": 0.4,
    } | columns


def _curve(*rows: dict, leg=None) -> fit_curve.Curve | None:
    return fit_curve.curve(pd.DataFrame(rows), leg)


def _edges(curve: fit_curve.Curve) -> np.ndarray:
    return np.append(curve.centers - 0.5, curve.centers[-1] + 0.5)


def _binned(cdf: np.ndarray) -> np.ndarray:
    """A leg's mass in each bin, the first taking all of it below its upper edge."""
    rise = np.diff(cdf[1:], prepend=0.0)
    return rise / rise.sum()


def _over(mass: np.ndarray, centers: np.ndarray, line: float) -> float:
    over, under = mass[centers > line].sum(), mass[centers < line].sum()
    return over / (over + under)


def _z(curve: fit_curve.Curve, pool: np.ndarray) -> np.ndarray:
    mean = curve.centers @ pool
    return (curve.centers - mean) / np.sqrt(pool @ (curve.centers - mean) ** 2)


def _tilt(curve: fit_curve.Curve, pool: np.ndarray, terms: int = 2) -> np.ndarray:
    """θ₁ (and θ₂ at three ``terms``) of the tilt that takes ``pool`` to the curve's fit.

    Asserts that the fit is ``pool`` times exp(θ₁z + θ₂z²) and nothing else, on every bin the
    pool gives a real chance.
    """
    real = pool > REAL
    design = np.vander(_z(curve, pool)[real], terms, increasing=True)
    ratio = np.log(curve.fit[real] / pool[real])
    coef = np.linalg.lstsq(design, ratio, rcond=None)[0]
    np.testing.assert_allclose(design @ coef, ratio, atol=1e-8)
    return coef[1:]


def test_a_legs_mass_below_zero_is_censored_into_the_bin_holding_zero():
    # A back's rushing yards near a line of 5.5: a SkewNormal with a third of its mass below 0.
    shape = {"Projection": 6.0, "Model Param": 14.0, "Served Skew": 0.0, "Book Base Mean": NAN}
    curve = _curve(_row(Dist="SkewNormal", Line=5.5, **shape, **MODEL_ALONE))

    cdf = predictive_cdf(_edges(curve), "SkewNormal", 6.0, 0.6, 14.0, 0.0, 0.0)
    assert curve.centers[0] == 0.0
    assert cdf[0] > 0.3
    _tilt(curve, _binned(cdf))


def test_a_count_starts_at_zero_and_a_gate_keeps_its_zero_however_far_the_mean():
    count = _curve(_row())
    far = {"Model Param": 20.0, "Book Base Mean": NAN, **MODEL_ALONE}
    gated = _curve(_row(Dist="SkewNormal", Line=249.5, Projection=237.5, Gate=0.05, **far))

    assert count.centers[0] == 0.0
    assert gated.centers[0] == 0.0
    pool = _binned(predictive_cdf(_edges(gated), "SkewNormal", 250.0, 0.6, 20.0, NAN, 0.05))
    assert pool[0] == pytest.approx(0.05, abs=1e-9)
    _tilt(gated, pool)


def test_a_simulated_value_below_zero_lands_in_the_bin_holding_zero():
    # The yards a back loses on his carries: the simulation's leg holds real negative values.
    leg = {"Values": np.array([-4.0, -1.5, 0.0, 3.0, 5.0]), "Mass": np.array([1, 1, 2, 3, 3]) / 10}
    curve = _curve(_row(**NO_PARAMETRIC), leg=leg)

    pool = np.zeros(len(curve.centers))
    pool[np.searchsorted(curve.centers, [0.0, 3.0, 5.0])] = [0.4, 0.3, 0.3]
    assert curve.centers[0] == 0.0
    np.testing.assert_array_equal(curve.fit == 0, pool == 0)
    _tilt(curve, pool)


def test_a_log_pool_of_two_identical_legs_is_that_leg():
    shape = {"Book Base Mean": 2.4, "Book Param": 3.0}
    shares = {"Model Share": 0.5, "Book Share": 0.5, "Sim Share": 0.0}
    curve = _curve(_row(**shape, **shares))

    _tilt(curve, _binned(predictive_cdf(_edges(curve), "NegBin", 2.4, 0.6, 3.0, NAN, 0.0)))


def test_a_leg_with_no_share_is_left_out_of_the_pool():
    shares = {"Model Share": 0.6, "Book Share": 0.0, "Sim Share": 0.4}
    unshared = _curve(_row(**shares), leg=LEG)
    without = _curve(_row(**shares, **{"Book Base Mean": NAN}), leg=LEG)

    np.testing.assert_array_equal(unshared.centers, without.centers)
    np.testing.assert_allclose(unshared.fit, without.fit, atol=1e-12)


def test_the_model_takes_the_whole_pool_where_no_leg_with_a_share_is_left():
    row = _row(**{"Book Base Mean": NAN, "Model Share": 0.0, "Book Share": 0.5, "Sim Share": 0.5})
    np.testing.assert_allclose(_curve(row).fit, _curve(row | MODEL_ALONE).fit, atol=1e-15)


def test_a_fallback_rows_model_leg_is_its_book_leg_and_their_shares_add():
    books = {"Dist": "ZINB", "Line": 0.5, "Model Param": NAN, "Book Gate": 0.4}
    fallback = _row(
        **books,
        **{
            "Model Version": BOOK_FALLBACK_VERSION,
            "Model PIT Recal": json.dumps({"x": [0.0, 0.5, 1.0], "y": [0.0, 0.7, 1.0]}),
            "Book Base Mean": 1.5,
            "Model Share": 0.2,
            "Book Share": 0.3,
            "Sim Share": 0.5,
        },
    )
    # A served row whose model is that same leg, unwarped, at the two shares' sum.
    served = _row(
        **books,
        Projection=0.6 * 1.5,
        Gate=0.4,
        **{"Book Base Mean": NAN, "Model Share": 0.5, "Book Share": 0.0, "Sim Share": 0.5},
    )

    np.testing.assert_allclose(
        _curve(fallback, leg=LEG).fit, _curve(served, leg=LEG).fit, atol=1e-12
    )


@pytest.mark.parametrize(
    ("model", "book", "missing"),
    [
        (
            {"Dist": "SkewNormal", "Line": 61.5, "Projection": 58.0, "Gate": 0.05},
            ("SkewNormal", 63.0, 20.0, -0.8, 0.05),
            1e-12,
        ),
        # A Gamma's tail is heavier than its spreads suggest.
        (
            {"Dist": "ZAGamma", "Line": 40.5, "Projection": 36.0, "Gate": 0.1},
            ("ZAGamma", 42.0, NAN, NAN, 0.1),
            1e-4,
        ),
    ],
    ids=["skewnormal", "zagamma"],
)
def test_the_book_leg_reads_the_book_columns_and_the_bins_hold_its_mass(model, book, missing):
    dist, mean, param, skew, gate = book
    columns = {"Book Base Mean": mean, "Book Param": param, "Book Skew": skew, "Book Gate": gate}
    shape = {"Model Param": 23.0, "Served Skew": 1.2, "Offer Fit Prob": 0.48}
    curve = _curve(_row(**model, **columns, **shape, **BOOKS_ALONE))

    cdf = predictive_cdf(_edges(curve), dist, mean, 0.6, param, skew, gate)
    _tilt(curve, _binned(cdf))
    assert curve.centers[0] == 0.0
    assert cdf[-1] > 1 - missing


def test_a_books_skewnormal_at_the_skew_clamp_reads_as_a_normal_of_its_mean_and_spread():
    # The books' moment match clips a skew past the SkewNormal's bound and keeps the variance:
    # a half-normal with no chance past its wall, which the log pool would then forbid.
    scale, alpha = skewnormal_params_from_moments(1.0, 1.0)
    model = {"Dist": "SkewNormal", "Line": 61.5, "Projection": 58.0, "Gate": 0.05}
    columns = {"Book Base Mean": 63.0, "Book Param": 20.0, "Book Skew": -alpha, "Book Gate": 0.05}
    shape = {"Model Param": 23.0, "Served Skew": 1.2, "Offer Fit Prob": 0.48}
    curve = _curve(_row(**model, **columns, **shape, **BOOKS_ALONE))

    _tilt(
        curve,
        _binned(predictive_cdf(_edges(curve), "SkewNormal", 63.0, 0.6, 20.0 / scale, 0.0, 0.05)),
    )


@pytest.mark.parametrize(("base_mean", "has_leg"), [(ev_ceiling(0.5), False), (2.4, True)])
def test_a_book_read_at_get_evs_ceiling_is_no_leg(base_mean, has_leg):
    # A hurdle cell's gate above the books' zero chance clamps their read at the cap: a bound,
    # not their mean, so the model takes the books' share.
    columns = {"Model Param": 40.0, "Book Gate": 0.85, "Offer Fit Prob": 0.4}
    row = _row(Dist="ZINB", Line=0.5, Projection=0.6, Gate=0.6, **columns)
    curve = _curve(row | {"Book Base Mean": base_mean})
    without = _curve(row | {"Book Base Mean": NAN})

    same = len(curve.fit) == len(without.fit) and np.allclose(curve.fit, without.fit, atol=1e-12)
    assert same != has_leg


def test_a_gamma_legs_bins_reach_its_own_spread():
    # Past a CV of 1 a Gamma spreads wider than a count of its mean and CV would.
    alpha = 1 / 1.2**2
    row = _row(
        Dist="ZAGamma",
        CV=1.2,
        Line=40.5,
        **{"Model Version": BOOK_FALLBACK_VERSION, "Book Base Mean": 42.0, "Book Gate": 0.1},
    )
    curve = _curve(row)

    reach = 42.0 + fit_curve.GRID_SPAN_SD * gamma.std(alpha, scale=42.0 / alpha)
    assert curve.centers[-1] + 0.5 >= reach


def test_the_simulation_borrows_one_game_of_the_model_curve():
    curve = _curve(_row(**SIM_ALONE), leg=GAPPED)

    drawn = np.zeros(len(curve.centers))
    drawn[np.searchsorted(curve.centers, GAPPED["Values"])] = GAPPED["Mass"]
    model = _binned(predictive_cdf(_edges(curve), "NegBin", 2.4, 0.6, 3.0, NAN, 0.0))
    game = fit_curve.SIM_GAME_SHARE
    _tilt(curve, (1 - game) * drawn + game * model)
    # Pooled with the other legs, the bin no game reached keeps a real part of the pool.
    pooled = _curve(_row(), leg=GAPPED)
    assert pooled.fit[pooled.centers == 2] > 1e-3


def test_the_simulation_alone_keeps_the_games_it_drew():
    row = _row(**NO_PARAMETRIC)
    curve = _curve(row, leg=GAPPED)

    assert curve.fit[curve.centers == 2] == 0.0
    assert curve.win(row["Line"], row["Bet"]) == pytest.approx(row["Offer Fit Prob"], abs=1e-9)


def test_a_simulated_game_is_one_of_the_simulations_games():
    assert fit_curve.SIM_GAME_SHARE == 1 / run.N_SIMS


@pytest.mark.parametrize("line", [2.5, 3.0, 12.55])
def test_the_line_is_a_bin_edge_or_the_push_centre(line):
    curve = _curve(_row(Line=line, Projection=6.0), leg=LEG)

    if line == 3.0:
        assert line in curve.centers
        assert curve.push(line) == curve.fit[curve.centers == line].sum() > 0
    else:
        assert np.isclose(_edges(curve), line).any()
        assert curve.push(line) == 0.0


def test_a_groups_lattice_puts_its_whole_lines_on_centres_and_the_rest_on_edges():
    curve = _curve(
        _row(Line=2.0, **{"Offer Fit Prob": 0.6}),
        _row(Line=3.5, Bet="Under", **{"Offer Fit Prob": 0.7}),
        _row(Platform="Sleeper", Line=5.0, **{"Offer Fit Prob": 0.1}),
        leg=LEG,
    )

    assert {2.0, 5.0} <= set(curve.centers)
    assert np.isclose(_edges(curve), 3.5).any()
    assert curve.push(2.0) > 0 and curve.push(5.0) > 0 and curve.push(3.5) == 0


def test_the_two_sides_win_chances_sum_to_one():
    curve = _curve(_row(Line=3.0), leg=LEG)
    assert curve.win(3.0, "Over") + curve.win(3.0, "Under") == pytest.approx(1.0, abs=1e-12)
    assert curve.push(3.0) > 0


def test_one_line_on_two_apps_reads_the_mean_of_their_offers_over_chances():
    curve = _curve(
        _row(**{"Offer Fit Prob": 0.56}),
        # The Under of the same offer says 0.54 over: one offer, one chance of the Over, 0.55.
        _row(Bet="Under", **{"Offer Fit Prob": 0.46}),
        _row(Platform="Sleeper", Bet="Under", **{"Offer Fit Prob": 0.48}),
        leg=LEG,
    )

    assert curve.win(2.5, "Over") == pytest.approx((0.55 + 0.52) / 2, abs=1e-9)


def test_a_line_an_app_lists_twice_pools_both_listings_whatever_their_order():
    # Two payouts of one Underdog line, each priced alone: their shares differ with their prices.
    first = _row(**MODEL_ALONE, **{"Offer Fit Prob": 0.56})
    second = _row(**BOOKS_ALONE, **{"Offer Fit Prob": 0.50})
    ladder = _row(Platform="Sleeper", Line=3.5, Bet="Under", **{"Offer Fit Prob": 0.6})
    # The line counts once: its chance and its pool the mean of its listings' (a log pool is
    # linear in its shares).
    merged = _row(
        **{"Model Share": 0.5, "Book Share": 0.5, "Sim Share": 0.0, "Offer Fit Prob": 0.53}
    )

    curve = _curve(first, second, ladder, leg=LEG)
    np.testing.assert_allclose(_curve(second, first, ladder, leg=LEG).fit, curve.fit, atol=1e-12)
    np.testing.assert_allclose(_curve(merged, ladder, leg=LEG).fit, curve.fit, atol=1e-9)


def test_a_ladder_tilts_the_pools_spread_to_its_offers_and_beats_the_mean_alone():
    # The model's NegBin leg alone, wider than the Poisson the offers' chances come from.
    shape = {"Projection": 3.5, "Book Base Mean": NAN, **MODEL_ALONE}
    ladder = [("Underdog", 2.5, "Over"), ("Sleeper", 3.0, "Under"), ("Underdog", 5.5, "Over")]
    lines = np.array([line for _, line, _ in ladder])
    over = poisson.sf(lines, 3.5) / (1 - poisson.pmf(lines, 3.5))
    sides = np.where(lines == 3.0, 1 - over, over)
    rows = [
        _row(Platform=platform, Line=line, Bet=bet, **shape, **{"Offer Fit Prob": chance})
        for (platform, line, bet), chance in zip(ladder, sides, strict=True)
    ]
    curve = _curve(*rows)

    pool = _binned(predictive_cdf(_edges(curve), "NegBin", 3.5, 0.6, 3.0, NAN, 0.0))
    _, spread = _tilt(curve, pool, terms=3)
    assert tilt.SPREAD_SPAN[0] < spread < -0.1

    def loss(reads):
        return -(over * np.log(reads) + (1 - over) * np.log(1 - reads)).sum()

    def mean_alone(theta1):
        tilted = pool * np.exp(theta1 * _z(curve, pool))
        return loss(np.array([_over(tilted, curve.centers, line) for line in lines]))

    span = (-tilt.TILT_SPAN, tilt.TILT_SPAN)
    best = minimize_scalar(mean_alone, bounds=span, method="bounded").fun
    reads = np.array([curve.win(line, "Over") for line in lines])
    assert loss(reads) < best
    # The board's Projection sits on the side the curve favours at every line of its group.
    assert ((curve.median > lines) == (reads > 0.5)).all()


def test_two_lines_near_even_say_too_little_of_spread_to_stretch_the_pool():
    # Two apps each price their own line near even, two yards apart: what that says of spread is
    # worth less than the stretch's price, so the curve is the pool times exp(θ₁z) alone.
    shape = {"Projection": 15.0, "Model Param": 1.5, "Book Base Mean": NAN, **MODEL_ALONE}
    curve = _curve(
        _row(Line=12.5, **shape, **{"Offer Fit Prob": 0.495}),
        _row(Platform="Sleeper", Line=14.5, Bet="Under", **shape, **{"Offer Fit Prob": 0.519}),
    )

    pool = _binned(predictive_cdf(_edges(curve), "NegBin", 15.0, 0.6, 1.5, NAN, 0.0))
    _, spread = _tilt(curve, pool, terms=3)
    assert spread == pytest.approx(0.0, abs=1e-8)
    # Past its mode the curve only falls.
    assert (np.diff(curve.fit[np.argmax(curve.fit) :]) <= 0).all()


def test_a_ladder_wider_than_its_pool_stretches_it_and_keeps_one_body():
    # The model's leg alone, a Normal the far rungs outrun: their chances come from a Gamma of
    # about its median and a far heavier tail, a quarterback's rushing yards against his model.
    shape = {"Dist": "SkewNormal", "Projection": 8.0, "Model Param": 3.0, "Book Base Mean": NAN}
    lines = np.array([7.5, 14.5, 24.5])
    over = gamma.sf(lines, 3.0, scale=3.0)
    rows = [
        _row(Line=line, **shape, **MODEL_ALONE, **{"Offer Fit Prob": chance})
        for line, chance in zip(lines, over, strict=True)
    ]
    curve = _curve(*rows)

    pool = _binned(predictive_cdf(_edges(curve), "SkewNormal", 8.0, 0.6, 3.0, NAN, 0.0))

    def loss(reads):
        return -(over * np.log(reads) + (1 - over) * np.log(1 - reads)).sum()

    def narrowed(theta):
        tilted = pool * np.exp(theta[0] * _z(curve, pool) + theta[1] * _z(curve, pool) ** 2)
        return loss(np.array([_over(tilted, curve.centers, line) for line in lines]))

    span = [(-tilt.TILT_SPAN, tilt.TILT_SPAN), tilt.SPREAD_SPAN]
    best = minimize(narrowed, [0.0, 0.0], method="L-BFGS-B", bounds=span).fun
    assert loss(np.array([curve.win(line, "Over") for line in lines])) < best - 0.1
    # Still a shape of the pillars': one body as tall as half the pool's, none of it piled at
    # the top of the grid.
    peak = np.argmax(curve.fit)
    assert (np.diff(curve.fit[: peak + 1]) >= 0).all()
    assert (np.diff(curve.fit[peak:]) <= 0).all()
    assert curve.fit.max() > pool.max() / 2
    top = curve.centers > curve.centers[0] + 0.9 * (curve.centers[-1] - curve.centers[0])
    assert curve.fit[top].sum() < 0.01


def test_the_median_reads_inside_the_bin_where_the_chance_crosses_half():
    curve = fit_curve.Curve(np.arange(3.0), np.array([0.1, 0.6, 0.3]))

    # Half the chance lies below 0.5, the low edge of bin 1, and 0.4 / 0.6 of the way across it.
    assert curve.median == pytest.approx(0.5 + 0.4 / 0.6)
    assert curve.mean == pytest.approx(1.2)


def test_a_median_in_the_bin_holding_zero_reads_across_its_values_from_zero():
    # Fantasy points posted at x.15 put the bin holding 0 on -0.85 to 0.15: it holds 0 to 0.15.
    curve = fit_curve.Curve(np.arange(3.0) - 0.35, np.array([0.8, 0.15, 0.05]))

    assert curve.median == pytest.approx(0.15 - 0.3 / 0.8 * 0.15)


def test_the_median_sits_on_the_favoured_side_of_every_line_where_the_mean_need_not():
    centers = np.arange(40.0)
    skewed = gamma.pdf(centers, 2, scale=5)
    curve = fit_curve.Curve(centers, skewed / skewed.sum())

    assert curve.mean > 9.5 > curve.median
    assert curve.win(9.5, "Under") > 0.5
    for line in np.arange(0.5, 39.0, 0.5):
        assert (curve.median > line) == (curve.win(line, "Over") > 0.5)


@pytest.mark.parametrize(
    ("columns", "leg"),
    [
        ({}, LEG),
        ({"Bet": "Under", "Offer Fit Prob": 0.41, "Line": 3.0}, LEG),
        (
            {
                "Dist": "ZINB",
                "Gate": 0.5,
                "Projection": 1.2,
                "Line": 0.5,
                "Book Base Mean": 2.2,
                "Book Gate": 0.45,
                "Offer Fit Prob": 0.43,
            },
            None,
        ),
        (
            {
                "Dist": "DPO",
                "Model Param": 1.3,
                "Book Param": 1.1,
                "Line": 2.0,
                "Offer Fit Prob": 0.38,
            },
            LEG,
        ),
        (
            {
                "Dist": "SkewNormal",
                "Projection": 58.0,
                "Model Param": 23.0,
                "Served Skew": 1.2,
                "Gate": 0.05,
                "Book Base Mean": 63.0,
                "Book Param": 20.0,
                "Book Skew": -0.8,
                "Book Gate": 0.05,
                "Line": 61.5,
                "Bet": "Under",
                "Offer Fit Prob": 0.57,
            },
            {"Values": np.arange(0.0, 140.0), "Mass": np.full(140, 1 / 140)},
        ),
        (
            {
                "Dist": "ZAGamma",
                "Projection": 36.0,
                "Gate": 0.1,
                "Model Param": 3.0,
                "Book Base Mean": 42.0,
                "Book Gate": 0.1,
                "Line": 35.5,
                "Offer Fit Prob": 0.47,
            },
            None,
        ),
        ({"Model Version": BOOK_FALLBACK_VERSION}, LEG),
        (NO_PARAMETRIC, LEG),
    ],
    ids=[
        "three-legs",
        "under-whole-line",
        "zinb-gated",
        "dpo",
        "skewnormal",
        "zagamma",
        "fallback",
        "sim",
    ],
)
def test_one_offers_win_chance_is_met(columns, leg):
    row = _row(**columns)
    curve = _curve(row, leg=leg)

    assert curve.win(row["Line"], row["Bet"]) == pytest.approx(row["Offer Fit Prob"], abs=1e-9)
    assert curve.fit.sum() == pytest.approx(1.0, abs=1e-12)
    assert curve.mean == pytest.approx(curve.centers @ curve.fit, abs=1e-12)


@pytest.mark.parametrize(
    ("rows", "leg"),
    [
        ([NO_PARAMETRIC], {"Values": np.array([4.0, 6.0]), "Mass": np.ones(2)}),
        ([NO_PARAMETRIC], None),
        ([NO_PARAMETRIC | {"Sim Share": 0.0}], LEG),
        ([{"Offer Fit Prob": NAN}], LEG),
        ([{"Offer Fit Prob": 1 - 1e-9}], None),
        ([MODEL_ON_ZERO | {"Book Share": 0.0}], None),
        ([POOL_ON_ZERO], None),
        ([POOL_ON_ZERO, MODEL_ON_ZERO | {"Platform": "Sleeper"}], None),
        # Fantasy points posted at 32.15 on one app and 32.5 on the other.
        ([FANTASY | {"Line": 32.15}, FANTASY | {"Platform": "Sleeper", "Line": 32.5}], None),
        # Chances off a Normal half the pool's spread, centred a spread above it: once its
        # spread is fitted the tilt's mean term runs past tilt.TILT_SPAN.
        (
            [
                {
                    "Dist": "SkewNormal",
                    "Projection": 60.0,
                    "Model Param": 10.0,
                    "Book Base Mean": NAN,
                    "Line": line,
                    "Offer Fit Prob": chance,
                    **MODEL_ALONE,
                }
                for line, chance in [(63.5, 0.9032), (69.5, 0.5398), (75.5, 0.1357)]
            ],
            None,
        ),
    ],
    ids=[
        "one-side-empty",
        "no-leg",
        "no-share-left",
        "no-fit-prob",
        "no-root-in-bracket",
        "model-on-zero",
        "pool-on-zero",
        "pool-on-zero-two-lines",
        "no-unit-lattice",
        "mean-term-past-its-span",
    ],
)
def test_no_curve(rows, leg):
    assert _curve(*(_row(**row) for row in rows), leg=leg) is None


def test_a_served_row_reads_its_gate_from_gate():
    base_mean, gate = 2.0, 0.6
    projection = (1 - gate) * base_mean
    row = _row(Dist="ZINB", Line=0.5, Projection=projection, Gate=gate, **MODEL_ALONE)
    curve = _curve(row)

    r, edges = row["Model Param"], _edges(curve)
    cdf = gate * (edges >= 0) + (1 - gate) * nbinom.cdf(edges, r, r / (r + base_mean))
    _tilt(curve, _binned(cdf))


def test_a_recal_blob_warps_the_model_leg_and_never_the_books():
    blob = {"x": [0.0, 0.5, 1.0], "y": [0.0, 0.7, 1.0]}
    columns = {"Model PIT Recal": json.dumps(blob), "Book Base Mean": 2.4, "Book Param": 3.0}
    model = _curve(_row(**columns, **MODEL_ALONE))
    books = _curve(_row(**columns, **BOOKS_ALONE))

    cdf = predictive_cdf(_edges(model), "NegBin", 2.4, 0.6, 3.0, NAN, 0.0)
    _tilt(model, _binned(apply_cdf_recal(blob, cdf)))
    _tilt(books, _binned(cdf))


def _offers(**columns) -> pd.DataFrame:
    """Offers as ``stamp`` reads them: ``_row``'s record in one NFL Underdog even-pick stratum."""
    n = len(next(iter(columns.values())))
    base = _row() | {
        "Payout Over": 1.83,
        "Payout Under": 1.83,
        "Book Class": "A",
        "Market Level": "player",
        "Date": "2026-12-06",
        "Player": "Sam LaPorta",
        "Stat": "receptions",
    }
    return pd.DataFrame({key: [value] * n for key, value in base.items()} | columns)


def _table(**weights) -> pd.DataFrame:
    stratum = {"league": "NFL", "kind": "underdog_even", "book_class": "A", "level": "player"}
    return pd.DataFrame([stratum | weights]).reindex(columns=live_fit.FIT_COLS)


def test_shares_split_the_weight_each_pillar_earned_where_it_priced_the_offer():
    offers = _offers(
        League=["NFL"] * 5 + ["NHL"],
        **{
            "Win Prob": [0.47, 0.47, 0.47, 0.47, NAN, 0.47],
            "Book Prob": [0.45, 0.45, NAN, 0.45, 0.45, 0.45],
            "Sim Prob": [0.5, NAN, 0.5, 0.5, 0.5, 0.5],
            "Model Version": ["nfl.v1"] * 3 + [BOOK_FALLBACK_VERSION, "nfl.v1", "nhl.v1"],
        },
    ).set_axis([4, 5, 6, 7, 8, 9])

    split = fit_curve.shares(offers, _table(**WEIGHTS))

    assert list(split.columns) == ["Model Share", "Book Share", "Sim Share"]
    assert list(split.index) == [4, 5, 6, 7, 8, 9]
    expected = [
        np.array([0.3, 0.5, 0.4]) / 1.2,
        np.array([0.3, 0.5, 0.0]) / 0.8,
        np.array([0.3, 0.0, 0.4]) / 0.7,
        np.array([0.2, 0.5, 0.4]) / 1.1,
        np.array([0.0, 0.5, 0.4]) / 0.9,
        [1.0, 0.0, 0.0],
    ]
    np.testing.assert_allclose(split.to_numpy(), expected, atol=1e-15)


@pytest.mark.parametrize(
    ("weights", "split"),
    [
        ({"w_book": -0.5, "w_model": NAN, "w_fb": 0.2, "w_sim": 0.4}, [0.0, 0.0, 1.0]),
        ({"w_book": 0.5, "w_model": 0.3, "w_fb": 0.2, "w_sim": -0.4}, [0.375, 0.625, 0.0]),
        ({"w_book": -0.5, "w_model": NAN, "w_fb": 0.2, "w_sim": NAN}, [1.0, 0.0, 0.0]),
    ],
)
def test_shares_count_a_negative_or_unfitted_weight_as_none(weights, split):
    shared = fit_curve.shares(_offers(Bet=["Over"]), _table(**weights))
    np.testing.assert_allclose(shared.to_numpy(), [split], atol=1e-15)


def test_stamp_draws_one_curve_per_player_market_and_reads_each_row_off_it():
    brown = "Amon-Ra St. Brown"
    offers = _offers(
        Player=[brown] * 4 + ["Sam LaPorta"] * 2 + ["Jahmyr Gibbs"] * 2,
        Platform=["Underdog", "Underdog", "Sleeper", "Underdog", *["Underdog"] * 3, "Sleeper"],
        Line=[2.5, 2.5, 3.5, 3.5, 2.5, 2.5, 32.15, 32.5],
        Bet=["Over", "Under", "Over", "Under", "Over", "Under", "Over", "Over"],
        # Underdog does not post St. Brown's Under at 3.5, nor LaPorta's Under.
        **{"Offer Fit Prob": [0.6, 0.4, 0.35, NAN, 0.55, NAN, 0.5, 0.5]},
    ).set_axis(range(10, 18))
    # St. Brown's leg, then one off LaPorta's on each key.
    legs = pd.DataFrame(
        [
            ("NFL", "2026-12-06", brown, "receptions"),
            ("NFL", "2026-12-07", "Sam LaPorta", "receptions"),
            ("NFL", "2026-12-06", "Sam LaPorta", "receiving yards"),
            ("NHL", "2026-12-06", "Sam LaPorta", "receptions"),
        ],
        columns=SIM_LEG_KEYS,
    ).assign(Values=[LEG["Values"]] * 4, Mass=[LEG["Mass"]] * 4)

    stamped = fit_curve.stamp(offers, legs)

    assert list(stamped.columns) == ["Fit Mean", "Fit Median", "Curve Prob"]
    assert list(stamped.index) == list(offers.index)
    both_apps = fit_curve.curve(offers.loc[10:13], LEG)
    laporta = fit_curve.curve(offers.loc[14:15], None)
    reads = [
        both_apps.win(2.5, "Over"),
        both_apps.win(2.5, "Under"),
        both_apps.win(3.5, "Over"),
        NAN,
        laporta.win(2.5, "Over"),
        NAN,
    ]
    # Gibbs's two apps post lines no unit lattice holds: his player-market has no curve.
    np.testing.assert_array_equal(stamped["Curve Prob"], [*reads, NAN, NAN])
    for column, read in (("Fit Mean", "mean"), ("Fit Median", "median")):
        expected = [getattr(both_apps, read)] * 4 + [getattr(laporta, read)] * 2 + [NAN] * 2
        np.testing.assert_array_equal(stamped[column], expected)
    assert reads[0] + reads[1] == pytest.approx(1.0, abs=1e-12)


def test_a_mixture_row_stamps_on_its_other_legs_without_raising():
    offers = _offers(Dist=["Mixture", "Mixture"], Player=["Amon-Ra St. Brown", "Sam LaPorta"])
    legs = pd.DataFrame(
        [("NFL", "2026-12-06", "Amon-Ra St. Brown", "receptions", LEG["Values"], LEG["Mass"])],
        columns=[*SIM_LEG_KEYS, "Values", "Mass"],
    )

    stamped = fit_curve.stamp(offers, legs)

    # The record keeps no Mixture's components: the simulation's leg pools alone.
    alone = _curve(_row(**NO_PARAMETRIC), leg=LEG)
    assert stamped.at[0, "Fit Mean"] == pytest.approx(alone.mean, abs=1e-12)
    assert stamped.loc[1].isna().all()
