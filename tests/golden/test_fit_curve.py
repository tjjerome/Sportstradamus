"""The fit's distribution: the pillars' log pool, tilted until its side's chance is Fit Prob."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gamma, nbinom

from sportstradamus.blend import fit_curve, live_fit
from sportstradamus.helpers.distributions import apply_cdf_recal, ev_ceiling, predictive_cdf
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


def _row(**columns) -> dict:
    """A served NegBin record, its Over at 2.5, priced by the books and given every share."""
    return {
        "League": "NFL",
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
        "Fit Prob": 0.52,
        "Model Share": 0.3,
        "Book Share": 0.3,
        "Sim Share": 0.4,
    } | columns


def _edges(curve: fit_curve.Curve) -> np.ndarray:
    return np.append(curve.centers - 0.5, curve.centers[-1] + 0.5)


def _binned(cdf: np.ndarray) -> np.ndarray:
    return np.diff(cdf) / np.diff(cdf).sum()


def _pool(curve: fit_curve.Curve) -> np.ndarray:
    """The curve's legs pooled by its shares, untilted."""
    legs = (curve.model, curve.book, curve.sim)
    log_pool = sum(
        share * np.log(leg) for share, leg in zip(curve.shares, legs, strict=True) if share > 0
    )
    pool = np.exp(log_pool - log_pool.max())
    return pool / pool.sum()


def _own_chance(mass: np.ndarray, centers: np.ndarray, line: float) -> float:
    over, under = mass[centers > line].sum(), mass[centers < line].sum()
    return over / (over + under)


def test_fit_is_the_pool_when_fit_prob_is_its_own_chance():
    first = fit_curve.curve(_row(), LEG)
    pool = _pool(first)
    own = _own_chance(pool, first.centers, first.line)

    untilted = fit_curve.curve(_row(**{"Fit Prob": own}), LEG)

    np.testing.assert_allclose(untilted.fit, pool, atol=1e-9)
    assert untilted.mean == pytest.approx(first.centers @ pool, abs=1e-8)


def test_a_log_pool_of_two_identical_legs_is_that_leg():
    shape = {"Book Base Mean": 2.4, "Book Param": 3.0}
    row = _row(**shape, **{"Model Share": 0.5, "Book Share": 0.5, "Sim Share": 0.0})
    first = fit_curve.curve(row, None)
    own = _own_chance(first.model, first.centers, first.line)

    untilted = fit_curve.curve(row | {"Fit Prob": own}, None)

    np.testing.assert_array_equal(untilted.book, untilted.model)
    np.testing.assert_allclose(untilted.fit, untilted.model, atol=1e-9)
    assert not untilted.sim.any()


def test_a_leg_with_no_share_is_left_out_of_the_pool():
    shares = {"Model Share": 0.6, "Book Share": 0.0, "Sim Share": 0.4}
    unshared = fit_curve.curve(_row(**shares), LEG)
    without = fit_curve.curve(_row(**shares, **{"Book Base Mean": NAN}), LEG)

    np.testing.assert_array_equal(unshared.centers, without.centers)
    np.testing.assert_allclose(unshared.fit, without.fit, atol=1e-12)
    assert unshared.book.any()
    assert not without.book.any()
    assert unshared.shares == without.shares == pytest.approx((0.6, 0.0, 0.4))


def test_the_model_takes_the_whole_pool_where_no_leg_with_a_share_is_left():
    row = _row(**{"Book Base Mean": NAN, "Model Share": 0.0, "Book Share": 0.5, "Sim Share": 0.5})
    assert fit_curve.curve(row, None).shares == (1.0, 0.0, 0.0)


def test_a_fallback_rows_model_leg_is_its_book_leg_and_their_shares_add():
    row = _row(
        Dist="ZINB",
        Line=0.5,
        Projection=0.9,
        **{
            "Model Version": BOOK_FALLBACK_VERSION,
            "Model Param": NAN,
            "Model PIT Recal": json.dumps({"x": [0.0, 0.5, 1.0], "y": [0.0, 0.7, 1.0]}),
            "Book Base Mean": 1.5,
            "Book Gate": 0.4,
            "Model Share": 0.2,
            "Book Share": 0.3,
            "Sim Share": 0.5,
        },
    )
    curve = fit_curve.curve(row, LEG)

    cdf = predictive_cdf(_edges(curve), "ZINB", 1.5, 0.6, NAN, NAN, 0.4)
    np.testing.assert_allclose(curve.book, _binned(cdf), atol=1e-12)
    # Its cv-default shape's long tail, too, lies on the bins.
    assert cdf[-1] > 1 - 1e-4
    np.testing.assert_array_equal(curve.model, curve.book)
    assert curve.shares == pytest.approx((0.5, 0.0, 0.5))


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
    row = _row(**model, **columns, **{"Model Param": 23.0, "Served Skew": 1.2, "Fit Prob": 0.48})
    curve = fit_curve.curve(row, None)

    cdf = predictive_cdf(_edges(curve), dist, mean, 0.6, param, skew, gate)
    np.testing.assert_allclose(curve.book, _binned(cdf), atol=1e-12)
    assert cdf[0] < missing
    assert cdf[-1] > 1 - missing


@pytest.mark.parametrize(("base_mean", "has_leg"), [(ev_ceiling(0.5), False), (2.4, True)])
def test_a_book_read_at_get_evs_ceiling_is_no_leg(base_mean, has_leg):
    # A hurdle cell's gate above the books' zero chance clamps their read at the cap: a bound,
    # not their mean, so the model takes the books' share.
    columns = {"Model Param": 40.0, "Book Base Mean": base_mean, "Book Gate": 0.85}
    row = _row(Dist="ZINB", Line=0.5, Projection=0.6, Gate=0.6, **columns, **{"Fit Prob": 0.4})
    curve = fit_curve.curve(row, None)

    assert curve.book.any() == has_leg
    assert (curve.shares.book > 0) == has_leg


def test_a_gamma_legs_bins_reach_its_own_spread():
    # Past a CV of 1 a Gamma spreads wider than a count of its mean and CV would.
    alpha = 1 / 1.2**2
    row = _row(
        Dist="ZAGamma",
        CV=1.2,
        Line=40.5,
        **{"Model Version": BOOK_FALLBACK_VERSION, "Book Base Mean": 42.0, "Book Gate": 0.1},
    )
    curve = fit_curve.curve(row, None)

    reach = 42.0 + fit_curve.GRID_SPAN_SD * gamma.std(alpha, scale=42.0 / alpha)
    assert curve.centers[-1] + 0.5 >= reach


def test_a_count_starts_at_zero_and_a_gate_keeps_its_zero_however_far_the_mean():
    count = fit_curve.curve(_row(), None)
    far = {"Model Param": 20.0, "Book Base Mean": NAN}
    gated = fit_curve.curve(
        _row(Dist="SkewNormal", Line=249.5, Projection=237.5, Gate=0.05, **far), None
    )

    assert count.centers[0] == 0.0
    assert gated.centers[0] == 0.0
    assert gated.model[0] == pytest.approx(0.05, abs=1e-9)


def test_the_simulation_borrows_one_game_of_the_model_curve():
    curve = fit_curve.curve(_row(), GAPPED)

    drawn = np.zeros(len(curve.centers))
    drawn[np.searchsorted(curve.centers, GAPPED["Values"])] = GAPPED["Mass"]
    game = fit_curve.SIM_GAME_SHARE
    np.testing.assert_allclose(curve.sim, (1 - game) * drawn + game * curve.model, atol=1e-15)
    # The bin no game reached keeps a real part of the pool.
    assert curve.fit[curve.centers == 2] > 1e-3


def test_the_simulation_alone_keeps_the_games_it_drew():
    row = _row(**NO_PARAMETRIC)
    curve = fit_curve.curve(row, GAPPED)

    assert curve.sim[curve.centers == 2] == 0.0
    assert curve.fit[curve.centers == 2] == 0.0
    assert curve.win(row["Bet"]) == pytest.approx(row["Fit Prob"], abs=1e-9)


def test_a_simulated_game_is_one_of_the_simulations_games():
    assert fit_curve.SIM_GAME_SHARE == 1 / run.N_SIMS


@pytest.mark.parametrize("line", [2.5, 3.0, 12.55])
def test_the_line_is_a_bin_edge_or_the_push_centre(line):
    curve = fit_curve.curve(_row(Line=line, Projection=6.0), LEG)

    if line == 3.0:
        assert line in curve.centers
        assert curve.push == curve.fit[curve.centers == line].sum() > 0
    else:
        assert np.isclose(_edges(curve), line).any()
        assert curve.push == 0.0


def test_the_two_sides_win_chances_sum_to_one():
    curve = fit_curve.curve(_row(Line=3.0), LEG)
    assert curve.win("Over") + curve.win("Under") == pytest.approx(1.0, abs=1e-12)
    assert curve.push > 0


@pytest.mark.parametrize(
    ("columns", "leg"),
    [
        ({}, LEG),
        ({"Bet": "Under", "Fit Prob": 0.41, "Line": 3.0}, LEG),
        (
            {
                "Dist": "ZINB",
                "Gate": 0.5,
                "Projection": 1.2,
                "Line": 0.5,
                "Book Base Mean": 2.2,
                "Book Gate": 0.45,
                "Fit Prob": 0.43,
            },
            None,
        ),
        (
            {"Dist": "DPO", "Model Param": 1.3, "Book Param": 1.1, "Line": 2.0, "Fit Prob": 0.38},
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
                "Fit Prob": 0.57,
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
                "Fit Prob": 0.47,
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
def test_fit_prob_is_met(columns, leg):
    row = _row(**columns)
    curve = fit_curve.curve(row, leg)
    assert curve.win(row["Bet"]) == pytest.approx(row["Fit Prob"], abs=1e-9)
    assert curve.fit.sum() == pytest.approx(1.0, abs=1e-12)
    assert curve.mean == pytest.approx(curve.centers @ curve.fit, abs=1e-12)


@pytest.mark.parametrize(
    ("columns", "leg"),
    [
        (NO_PARAMETRIC, {"Values": np.array([4.0, 6.0]), "Mass": np.ones(2)}),
        (NO_PARAMETRIC, None),
        (NO_PARAMETRIC | {"Sim Share": 0.0}, LEG),
        ({"Fit Prob": NAN}, LEG),
        ({"Fit Prob": 1 - 1e-9}, None),
        # A served mean of 0 puts the model's whole leg on 0, so the pool has no spread to tilt.
        (
            {"Projection": 0.0, "Bet": "Under", "Line": 1.5, "Fit Prob": 0.87, "Book Share": 0.0},
            None,
        ),
        ({"Projection": 0.0, "Bet": "Under", "Line": 0.5, "Fit Prob": 0.62}, None),
    ],
    ids=[
        "one-side-empty",
        "no-leg",
        "no-share-left",
        "no-fit-prob",
        "no-root-in-bracket",
        "model-on-zero",
        "pool-on-zero",
    ],
)
def test_no_curve(columns, leg):
    assert fit_curve.curve(_row(**columns), leg) is None


def test_a_served_row_reads_its_gate_from_gate():
    base_mean, gate = 2.0, 0.6
    row = _row(Dist="ZINB", Line=0.5, Projection=(1 - gate) * base_mean, Gate=gate)
    curve = fit_curve.curve(row, None)

    r, edges = row["Model Param"], _edges(curve)
    cdf = gate * (edges >= 0) + (1 - gate) * nbinom.cdf(edges, r, r / (r + base_mean))
    np.testing.assert_allclose(curve.model, _binned(cdf), atol=1e-12)
    assert curve.model[curve.centers == 0] > gate


def test_a_recal_blob_warps_the_model_leg_and_never_the_books():
    blob = {"x": [0.0, 0.5, 1.0], "y": [0.0, 0.7, 1.0]}
    plain = fit_curve.curve(_row(), None)
    warped = fit_curve.curve(_row(**{"Model PIT Recal": json.dumps(blob)}), None)

    cdf = predictive_cdf(_edges(warped), "NegBin", 2.4, 0.6, 3.0, NAN, NAN)
    np.testing.assert_allclose(warped.model, _binned(apply_cdf_recal(blob, cdf)), atol=1e-12)
    assert not np.allclose(warped.model, plain.model, atol=1e-3)
    np.testing.assert_array_equal(warped.book, plain.book)


def _offers(**columns) -> pd.DataFrame:
    """Offers as ``stamp`` reads them: ``_row``'s record in one NFL Underdog even-pick stratum."""
    n = len(next(iter(columns.values())))
    base = {key: value for key, value in _row().items() if key not in fit_curve.COLS} | {
        "Platform": "Underdog",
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


def test_stamp_matches_each_offer_to_its_leg_and_tilts_both_sides_of_an_offer_alike():
    offers = _offers(
        Bet=["Over", "Under", "Over"],
        **{"Fit Prob": [0.6, 0.4, 0.55]},
        Player=["Amon-Ra St. Brown", "Amon-Ra St. Brown", "Sam LaPorta"],
    ).set_axis([10, 11, 12])
    # The one leg of the first two rows' offer, then one off the third row's on each key.
    legs = pd.DataFrame(
        [
            ("NFL", "2026-12-06", "Amon-Ra St. Brown", "receptions"),
            ("NFL", "2026-12-07", "Sam LaPorta", "receptions"),
            ("NFL", "2026-12-06", "Sam LaPorta", "receiving yards"),
            ("NHL", "2026-12-06", "Sam LaPorta", "receptions"),
        ],
        columns=SIM_LEG_KEYS,
    ).assign(Values=[LEG["Values"]] * 4, Mass=[LEG["Mass"]] * 4)
    table = _table(**WEIGHTS)

    stamped = fit_curve.stamp(offers, table, legs)

    assert list(stamped.columns) == fit_curve.COLS
    pd.testing.assert_frame_equal(stamped[fit_curve.COLS[:3]], fit_curve.shares(offers, table))
    rows = offers.join(stamped).to_dict("records")
    assert stamped["Fit Mean"].tolist() == [
        fit_curve.curve(rows[0], LEG).mean,
        fit_curve.curve(rows[1], LEG).mean,
        fit_curve.curve(rows[2], None).mean,
    ]
    assert stamped.at[10, "Fit Mean"] == pytest.approx(stamped.at[11, "Fit Mean"], abs=1e-9)


def test_stamp_without_a_stratum_or_legs_takes_the_model_alone():
    offers = _offers(**{"Fit Prob": [0.55, NAN]})
    legs = pd.DataFrame(columns=[*SIM_LEG_KEYS, "Values", "Mass"])

    stamped = fit_curve.stamp(offers, pd.DataFrame(columns=live_fit.FIT_COLS), legs)

    alone = {"Model Share": 1.0, "Book Share": 0.0, "Sim Share": 0.0}
    assert stamped[list(alone)].to_dict("records") == [alone, alone]
    expected = fit_curve.curve(_row(**alone, **{"Fit Prob": 0.55}), None)
    assert expected.shares == (1.0, 0.0, 0.0)
    assert stamped.at[0, "Fit Mean"] == expected.mean
    assert np.isnan(stamped.at[1, "Fit Mean"])


def test_a_mixture_row_stamps_on_its_other_legs_without_raising():
    offers = _offers(Dist=["Mixture", "Mixture"], Player=["Amon-Ra St. Brown", "Sam LaPorta"])
    legs = pd.DataFrame(
        [("NFL", "2026-12-06", "Amon-Ra St. Brown", "receptions", LEG["Values"], LEG["Mass"])],
        columns=[*SIM_LEG_KEYS, "Values", "Mass"],
    )

    stamped = fit_curve.stamp(offers, _table(**WEIGHTS), legs)

    curve = fit_curve.curve(offers.join(stamped).to_dict("records")[0], LEG)
    assert curve.shares == (0.0, 0.0, 1.0)
    assert not (curve.model.any() or curve.book.any())
    assert stamped.at[0, "Fit Mean"] == curve.mean
    assert np.isnan(stamped.at[1, "Fit Mean"])
