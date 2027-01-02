"""The fit's distribution: one curve a player-market, its offers' pillars pooled and tilted.

A run prices each player offer alone, then draws one curve a player-market across every line
both apps post of it (``blend/fit_curve``) and reads each offer's ``Fit Prob`` off it, with the
curve's ``Fit Mean`` and ``Fit Median``. The board snapshot and the simulation's legs sidecar
must carry all that curve reads, so the dashboard's own loaders hand ``fit_curve.curve`` the
same curve back; the made-up league of the simulation's tests plays those games
(``simulation_world``).
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from scipy.optimize import minimize_scalar
from scipy.stats import gamma, poisson

from sportstradamus import simulation
from sportstradamus.blend import ev_stamp, fit_curve, live_fit, tilt
from sportstradamus.blend.ev_stamp import price_curves, stamp_records
from sportstradamus.dashboard import data as dashboard_data
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE, cell_market, stat_map
from sportstradamus.helpers.config import OWNER_ZONE
from sportstradamus.helpers.distributions import (
    apply_cdf_recal,
    predictive_cdf,
)
from sportstradamus.helpers.io import SIM_LEG_KEYS
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.prediction import persist
from sportstradamus.simulation import store
from sportstradamus.strategies import entry_boards
from tests.golden.simulation_world import RUN, World
from tests.golden.test_ev_stamp import _Ladder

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
    """A served NegBin record, its Over at 2.5 on Underdog, book-priced and given every share."""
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
        "Payout Over": 1.83,
        "Payout Under": 1.83,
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


def test_a_log_pool_of_two_identical_legs_is_that_leg():
    shape = {"Book Base Mean": 2.4, "Book Param": 3.0}
    shares = {"Model Share": 0.5, "Book Share": 0.5, "Sim Share": 0.0}
    curve = _curve(_row(**shape, **shares))

    _tilt(curve, _binned(predictive_cdf(_edges(curve), "NegBin", 2.4, 0.6, 3.0, NAN, 0.0)))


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


def test_the_line_is_a_bin_edge_or_the_push_centre(subtests):
    for line in [2.5, 3.0, 12.55]:
        with subtests.test(line=line):
            curve = _curve(_row(Line=line, Projection=6.0), leg=LEG)

            if line == 3.0:
                assert line in curve.centers
                assert curve.push(line) == curve.fit[curve.centers == line].sum() > 0
            else:
                assert np.isclose(_edges(curve), line).any()
                assert curve.push(line) == 0.0


def test_the_two_sides_win_chances_sum_to_one():
    curve = _curve(_row(Line=3.0), leg=LEG)
    assert curve.win(3.0, "Over") + curve.win(3.0, "Under") == pytest.approx(1.0, abs=1e-12)
    assert curve.push(3.0) > 0


def test_a_lone_side_priced_under_even_gives_the_curve_no_target():
    main = _row()
    # An alternate rung the app sells the Over of alone, at 6x.
    long_shot = _row(Line=6.5, **{"Offer Fit Prob": 0.12, "Payout Over": 6.0, "Payout Under": 0.0})

    np.testing.assert_array_equal(_curve(main, long_shot).fit, _curve(main).fit)
    assert _curve(long_shot) is None
    stamped = fit_curve.stamp(
        pd.DataFrame([main, long_shot]).assign(Date="2026-12-06", Player="Ann", Stat="receptions"),
        pd.DataFrame(columns=[*SIM_LEG_KEYS, "Values", "Mass"]),
    )
    assert stamped["Curve Prob"].notna().tolist() == [True, False]
    assert stamped["Fit Median"].notna().all()


def test_one_line_on_two_apps_reads_the_mean_of_their_offers_over_chances():
    curve = _curve(
        _row(**{"Offer Fit Prob": 0.56}),
        # The Under of the same offer says 0.54 over: one offer, one chance of the Over, 0.55.
        _row(Bet="Under", **{"Offer Fit Prob": 0.46}),
        _row(Platform="Sleeper", Bet="Under", **{"Offer Fit Prob": 0.48}),
        leg=LEG,
    )

    assert curve.win(2.5, "Over") == pytest.approx((0.55 + 0.52) / 2, abs=1e-9)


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


def test_the_median_sits_on_the_favoured_side_of_every_line_where_the_mean_need_not():
    centers = np.arange(40.0)
    skewed = gamma.pdf(centers, 2, scale=5)
    curve = fit_curve.Curve(centers, skewed / skewed.sum())

    assert curve.mean > 9.5 > curve.median
    assert curve.win(9.5, "Under") > 0.5
    for line in np.arange(0.5, 39.0, 0.5):
        assert (curve.median > line) == (curve.win(line, "Over") > 0.5)


def test_one_offers_win_chance_is_met(subtests):
    for case, (columns, leg) in zip(
        [
            "three-legs",
            "under-whole-line",
            "zinb-gated",
            "dpo",
            "skewnormal",
            "zagamma",
            "fallback",
            "sim",
        ],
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
        strict=True,
    ):
        with subtests.test(case=case):
            row = _row(**columns)
            curve = _curve(row, leg=leg)

            assert curve.win(row["Line"], row["Bet"]) == pytest.approx(
                row["Offer Fit Prob"], abs=1e-9
            )
            assert curve.fit.sum() == pytest.approx(1.0, abs=1e-12)
            assert curve.mean == pytest.approx(curve.centers @ curve.fit, abs=1e-12)


def test_no_curve(subtests):
    for case, (rows, leg) in zip(
        [
            "one-side-empty",
            "no-leg",
            "no-share-left",
            "no-fit-prob",
            "no-root-in-bracket",
            "model-on-zero",
            "pool-on-zero",
            "pool-on-zero-two-lines",
            "mean-term-past-its-span",
        ],
        [
            ([NO_PARAMETRIC], {"Values": np.array([4.0, 6.0]), "Mass": np.ones(2)}),
            ([NO_PARAMETRIC], None),
            ([NO_PARAMETRIC | {"Sim Share": 0.0}], LEG),
            ([{"Offer Fit Prob": NAN}], LEG),
            ([{"Offer Fit Prob": 1 - 1e-9}], None),
            ([MODEL_ON_ZERO | {"Book Share": 0.0}], None),
            ([POOL_ON_ZERO], None),
            ([POOL_ON_ZERO, MODEL_ON_ZERO | {"Platform": "Sleeper"}], None),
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
        strict=True,
    ):
        with subtests.test(case=case):
            assert _curve(*(_row(**row) for row in rows), leg=leg) is None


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

    assert list(stamped.columns) == ["Fit Mean", "Fit Median", "Curve Prob", "Push Prob"]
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
    # Both lines fall beyond the support of Gibbs’s synthetic count model.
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


pytestmark = pytest.mark.usefixtures("blank_consensus")


SEASON = {"NFL": SimpleNamespace(more_games=[])}


EARLY_DAY, LATE_DAY = "2026-12-06", "2026-12-07"


# The served model's and the books' distributions as a scored record carries them: a SkewNormal
# for a back's yards, and a NegBin for his carries, which no book quotes, warped by the recal
# map of a cdf_recal_isotonic cell.
_YARDS = {
    "Dist": "SkewNormal",
    "CV": 0.25,
    "Projection": 70.0,
    "Model Param": 17.0,
    "Served Skew": 0.6,
    "Book Base Mean": 68.0,
    "Book Param": 16.0,
    "Book Skew": 0.3,
}


_CARRIES = {
    "Dist": "NegBin",
    "CV": 0.3,
    "Projection": 6.5,
    "Model Param": 12.0,
    "Model PIT Recal": json.dumps({"x": [0.0, 0.5, 1.0], "y": [0.0, 0.6, 1.0]}),
}


_KICKER = _YARDS | {"Projection": 9.0, "Model Param": 4.0, "Book Base Mean": 9.5, "Book Param": 4.0}


_WITHHELD = _YARDS | {"Model Version": BOOK_FALLBACK_VERSION, "Projection": 66.0}


# Each app's payouts of an even pick.
_PAYOUT = {"Underdog": UNDERDOG_BOOST_BASELINE, "Sleeper": 1.85}


_OFFERS = {
    # Player, team, game date, the app's label, line, side, the model's chance of it, shapes.
    "Underdog": [
        ("home back", "HOM", EARLY_DAY, "Rushing Yards", 72.5, "Over", 0.47, _YARDS),
        ("home back", "HOM", EARLY_DAY, "Rushing Yards", 72.5, "Under", 0.53, _YARDS),
        ("home back", "HOM", EARLY_DAY, "Rushing Attempts", 7.0, "Over", 0.48, _CARRIES),
        ("near back", "NEAR", LATE_DAY, "Rushing Yards", 69.5, "Over", 0.51, _YARDS),
        # The game lists no kicker: the simulation prices him nothing.
        ("home kicker", "HOM", EARLY_DAY, "Rushing Yards", 10.5, "Over", 0.45, _KICKER),
        ("far back", "FAR", LATE_DAY, "Rushing Yards", 64.5, "Under", 0.52, _WITHHELD),
    ],
    # Sleeper posts the home back's yards and carries at lines of its own.
    "Sleeper": [
        ("home back", "HOM", EARLY_DAY, "rushing_yards", 66.5, "Under", 0.44, _YARDS),
        ("home back", "HOM", EARLY_DAY, "rushing_attempts", 6.5, "Over", 0.55, _CARRIES),
    ],
}


_QUOTED = RUN - pd.Timedelta(minutes=10)


_RUNGS = ["entity", "book", "line", "p_over", "observed_at"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    made_up = World()
    monkeypatch.setattr(store, "SIM_DRAWS_DIR", tmp_path / "sim_draws")
    monkeypatch.setattr(simulation, "LEAGUES", {"NFL": made_up})
    monkeypatch.setattr(simulation.game_lines, "artifact_path", lambda league: tmp_path / league)
    # A stamp no run holds starts a new run, which forgets the one the last test left under RUN.
    simulation.board_draws(pd.Timestamp(0))
    return made_up


@pytest.fixture(autouse=True)
def fit_table(tmp_path, monkeypatch):
    """The nightly table: every pillar earns a weight in each stratum the offers sit in."""
    weights = {
        "A": {"w_book": 0.5, "w_model": 0.4, "w_fb": 0.3, "w_sim": 0.6},
        "C": {"w_model": 0.4, "w_sim": 0.6},
    }
    stratum = {"league": "NFL", "kind": "underdog_even", "level": "player"}
    rows = [
        dict.fromkeys(live_fit.FIT_COLS, np.nan)
        | stratum
        | terms
        | {"book_class": book_class, "cov": (0.01 * np.eye(len(terms))).ravel().tolist()}
        for book_class, terms in weights.items()
    ]
    path = tmp_path / "live_fit.parquet"
    pd.DataFrame(rows).to_parquet(path)
    monkeypatch.setattr(ev_stamp, "LIVE_FIT_PATH", path)


def _records(platform: str) -> list[dict]:
    """One app's offers as ``finalize_records`` hands them to the stamp: even picks."""
    payout = _PAYOUT[platform]
    return [
        dict.fromkeys(SCORED_RECORD_COLS, np.nan)
        | {
            "League": "NFL",
            "Market Level": "player",
            "Player": player,
            "Team": team,
            "Date": day,
            "Market": label,
            "Line": line,
            "Bet": bet,
            "Boost": payout,
            "Boost_Over": payout,
            "Boost_Under": payout,
            "Win Prob": win_prob,
            "Model EV": win_prob * payout,
            "Model Version": "nfl.v1",
        }
        | shapes
        for player, team, day, label, line, bet, win_prob, shapes in _OFFERS[platform]
    ]


def _stamped(world: World) -> dict[str, list[dict]]:
    """Each app's records with one run's offer stamp: a sportsbook quotes Underdog's yards."""
    early = [("home back", "dk", 72.5, 0.45, _QUOTED), ("home kicker", "dk", 10.5, 0.40, _QUOTED)]
    late = [("near back", "dk", 69.5, 0.50, _QUOTED), ("far back", "dk", 64.5, 0.55, _QUOTED)]
    ladder = _Ladder(
        {
            ("NFL", "rushing yards", EARLY_DAY): pd.DataFrame(early, columns=_RUNGS),
            ("NFL", "rushing yards", LATE_DAY): pd.DataFrame(late, columns=_RUNGS),
        }
    )
    archive = SimpleNamespace(
        get_ladder_rungs=ladder.get_ladder_rungs, get_team_quotes=world.get_team_quotes
    )
    records = {platform: _records(platform) for platform in _OFFERS}
    for platform, stamped in records.items():
        stamp_records(stamped, platform, RUN, archive, SEASON)
    return records


def _frame(records: dict[str, list[dict]]) -> pd.DataFrame:
    return pd.concat([pd.DataFrame(stamped) for stamped in records.values()], ignore_index=True)


def _named(stamped: list[dict], platform: str) -> pd.DataFrame:
    """One app's records as the board names their markets: ``Stat`` the league's own key and
    ``Market`` the board's name, both read off the app's label."""
    offers = pd.DataFrame(stamped)
    stats = [cell_market("NFL", platform, label) for label in offers["Market"]]
    return offers.assign(
        Stat=stats, Market=offers["Market"].map(stat_map[platform]), Platform=platform
    )


def _board(
    tmp_path, monkeypatch, records: dict[str, list[dict]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Persist the records as prophecize does; read both files back through the dashboard."""
    for module in (persist, dashboard_data):
        for name in [n for n in vars(module) if n.startswith("CURRENT_") and n.endswith("_PATH")]:
            monkeypatch.setattr(module, name, tmp_path / getattr(module, name).name)
    offers = pd.concat(
        [_named(stamped, platform) for platform, stamped in records.items()], ignore_index=True
    )
    persist.write_current_sim_legs(simulation.legs(RUN), offers)
    persist.write_current_offers(offers, pd.DataFrame(), ["NFL"], list(records))
    st.cache_data.clear()
    return dashboard_data.load_current_offers(), dashboard_data.load_current_sim_legs()


def test_captured_board_reproduces_shared_curves_after_the_next_run(world, tmp_path, monkeypatch):
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path)
    records = _stamped(world)
    price_curves(records, RUN)
    board, _ = _board(tmp_path, monkeypatch, records)
    games = simulation.games(RUN)
    assert not games.empty
    entry_boards.capture_board(board, [], RUN, RUN)
    assert simulation.legs(RUN + pd.Timedelta(hours=1)).empty

    day = RUN.tz_localize("UTC").tz_convert(OWNER_ZONE).date().isoformat()
    (path,) = entry_boards.boards(day)
    pd.testing.assert_frame_equal(pd.read_parquet(path.with_name("sim_games.parquet")), games)
    legs = pd.read_parquet(path.with_name("sim_legs.parquet")).set_index(SIM_LEG_KEYS)
    for key, rows in pd.read_parquet(path).groupby(SIM_LEG_KEYS):
        curve = fit_curve.curve(rows, legs.loc[key] if key in legs.index else None)
        prices = [curve.win(line, bet) for line, bet in zip(rows.Line, rows.Bet, strict=True)]
        np.testing.assert_allclose(prices, rows["Fit Prob"], atol=1e-9)


def test_the_dashboard_draws_each_player_markets_curve_again_from_the_snapshot_and_its_legs(
    world, tmp_path, monkeypatch
):
    records = _stamped(world)
    price_curves(records, RUN)
    board, legs = _board(tmp_path, monkeypatch, records)

    legs = legs.set_index(SIM_LEG_KEYS)
    assert len(board) == sum(map(len, _OFFERS.values()))
    assert board[["Fit Prob", "Fit Mean", "Fit Median"]].notna().all(axis=None)
    for key, rows in board.groupby(SIM_LEG_KEYS):
        curve = fit_curve.curve(rows, legs.loc[key] if key in legs.index else None)
        reads = [curve.win(line, bet) for line, bet in zip(rows["Line"], rows["Bet"], strict=True)]
        np.testing.assert_allclose(reads, rows["Fit Prob"], atol=1e-9)
        np.testing.assert_allclose([curve.push(line) for line in rows["Line"]], rows["Push Prob"])
        np.testing.assert_allclose(rows["Fit Mean"], curve.mean, atol=1e-9)
        np.testing.assert_allclose(rows["Fit Median"], curve.median, atol=1e-9)
    # Both apps' lines of the home back's yards and carries are read off one curve each, which
    # moved their prices off each offer's own.
    both_apps = board[board["Player"].eq("home back")].groupby("Stat")
    assert both_apps["Platform"].nunique().tolist() == [2, 2]
    assert both_apps["Fit Median"].nunique().tolist() == [1, 1]
    moved = board.loc[board["Player"].eq("home back"), ["Fit Prob", "Offer Fit Prob"]]
    assert not np.allclose(moved["Fit Prob"], moved["Offer Fit Prob"])
    # Every pillar shares in some curve, the simulation through a leg the sidecar kept.
    found = [key in legs.index for key in board[SIM_LEG_KEYS].itertuples(index=False, name=None)]
    assert (board[["Model Share", "Book Share"]] > 0).any().all()
    assert (board.loc[found, "Sim Share"] > 0).any()
    # The game lists no kicker: he has no leg, and the simulation no share of his curve.
    unlisted = board.loc[~np.array(found), ["Player", "Sim Share"]]
    assert unlisted.to_numpy().tolist() == [["home kicker", 0.0]]
    # The offer listed on both its sides is read off one curve: each row names the side that
    # curve values higher, at one chance.
    twice = board[board["Player"].eq("home back") & board["Line"].eq(72.5)]
    assert len(twice) == 2
    assert twice["Bet"].nunique() == 1
    assert twice["Fit Prob"].iat[0] == pytest.approx(twice["Fit Prob"].iat[1], abs=1e-12)


@pytest.mark.parametrize(
    ("module", "step"), [(fit_curve, "stamp"), (live_fit, "picks")], ids=["curve", "repricing"]
)
def test_a_failed_curve_raises_before_any_offer_loses_its_own_price_and_pick(
    world, monkeypatch, module, step
):
    records = _stamped(world)
    stamped = _frame(records)

    def broken(*args):
        raise RuntimeError("no curve")

    monkeypatch.setattr(module, step, broken)
    with pytest.raises(RuntimeError, match="no curve"):
        price_curves(records, RUN)

    pd.testing.assert_frame_equal(_frame(records), stamped)
    assert stamped[["Fit Mean", "Fit Median"]].isna().all(axis=None)
    assert stamped["Fit Prob"].tolist() == stamped["Offer Fit Prob"].tolist()


def test_the_legs_sidecar_keeps_the_legs_the_boards_offers_name_on_all_four_keys(
    tmp_path, monkeypatch
):
    path = tmp_path / "current_sim_legs.parquet"
    monkeypatch.setattr(persist, "CURRENT_SIM_LEGS_PATH", path)
    named = ("NFL", EARLY_DAY, "home back", "rushing yards")
    # The leg the offer names, then one off it on each key: a platform that failed after its
    # stamp leaves such legs behind.
    keys = [
        named,
        ("NHL", *named[1:]),
        ("NFL", LATE_DAY, *named[2:]),
        ("NFL", EARLY_DAY, "near back", "rushing yards"),
        (*named[:3], "carries"),
    ]
    values, mass = np.array([60.0, 75.5, 81.25]), np.array([0.25, 0.5, 0.25])
    legs = pd.DataFrame(keys, columns=SIM_LEG_KEYS).assign(
        Values=[values] * len(keys), Mass=[mass] * len(keys)
    )
    offers = pd.DataFrame([named, named], columns=SIM_LEG_KEYS).assign(Bet=["Over", "Under"])

    persist.write_current_sim_legs(legs, offers)

    written = pd.read_parquet(path)
    assert written.columns.tolist() == [*SIM_LEG_KEYS, "Values", "Mass"]
    assert written[SIM_LEG_KEYS].to_numpy().tolist() == [list(named)]
    np.testing.assert_array_equal(written.at[0, "Values"], values)
    np.testing.assert_array_equal(written.at[0, "Mass"], mass)

    # A run whose every platform failed hands over no offer frame at all.
    persist.write_current_sim_legs(legs, pd.DataFrame())

    empty = pd.read_parquet(path)
    assert empty.empty and empty.columns.tolist() == [*SIM_LEG_KEYS, "Values", "Mass"]


def test_off_grid_fantasy_lines_share_one_monotone_distribution_and_push_mass():
    rows = [
        _row(
            **FANTASY,
            Platform=platform,
            Line=line,
            **{"Offer Fit Prob": prob, "Book Base Mean": NAN},
        )
        for platform, line, prob in [
            ("Sleeper", 32.0, 0.53),
            ("Underdog", 32.15, 0.52),
            ("Sleeper", 32.5, 0.49),
        ]
    ]
    curve = _curve(*rows)
    assert curve.fit.sum() == pytest.approx(1)
    assert curve.push(32.0) > 0
    assert curve.push(32.15) == curve.push(32.5) == 0
    assert curve.win(32.0, "Over") >= curve.win(32.15, "Over") >= curve.win(32.5, "Over")
    np.testing.assert_array_equal(curve.fit, _curve(*reversed(rows)).fit)
