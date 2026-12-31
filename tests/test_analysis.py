"""Unit tests for ``sportstradamus.analysis`` metric helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gamma as gamma_dist
from scipy.stats import nbinom, skewnorm
from sklearn.metrics import brier_score_loss

from sportstradamus.analysis import (
    annotate_offer_outcomes,
    compute_book_brier_skill_score,
    compute_brier_skill_score,
    filter_bet_universe,
    interval_hits,
    murphy_decomposition,
)
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.realized import RECOMMENDED_PAYOUT_MAX


def _seeded_subset(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Build a deterministic ``(Bet, Result, Model P, Books P)`` frame."""
    rng = np.random.default_rng(seed)
    sides = np.array(["Over", "Under"])
    bet = rng.choice(sides, size=n)
    result = rng.choice(sides, size=n)
    model_p = rng.uniform(0.05, 0.95, size=n)
    books_p = rng.uniform(0.05, 0.95, size=n)
    return pd.DataFrame(
        {
            "Bet": bet,
            "Result": result,
            "Win Prob": model_p,
            "Market Prob": books_p,
        }
    )


def _reference_book_bss(subset: pd.DataFrame) -> float:
    """Hand-computed reference: 1 - brier(model_p) / brier(books_p)."""
    hits = (subset["Bet"] == subset["Result"]).astype(int)
    brier_model = brier_score_loss(hits, subset["Win Prob"].clip(0, 1))
    brier_book = brier_score_loss(hits, subset["Market Prob"].clip(0, 1))
    return 1 - brier_model / brier_book


def test_compute_book_brier_skill_score_matches_reference():
    subset = _seeded_subset(n=100, seed=42)
    expected = _reference_book_bss(subset)
    assert compute_book_brier_skill_score(subset) == pytest.approx(expected, abs=1e-6)


def test_a_blank_win_prob_scores_as_missing_never_as_the_model_ev():
    # Model EV is a payout multiple, not a probability: scoring it would read as skill.
    subset = _seeded_subset(n=100, seed=7)
    subset["Model EV"] = subset["Win Prob"]
    subset["Win Prob"] = np.nan
    assert math.isnan(compute_book_brier_skill_score(subset))
    assert math.isnan(compute_brier_skill_score(subset))
    assert all(math.isnan(value) for value in murphy_decomposition(subset).values())


def test_compute_book_brier_skill_score_returns_nan_for_empty_subset():
    empty = pd.DataFrame(columns=["Bet", "Result", "Win Prob", "Market Prob"])
    assert math.isnan(compute_book_brier_skill_score(empty))


def test_compute_book_brier_skill_score_returns_nan_when_books_p_missing():
    subset = _seeded_subset(n=10, seed=1).drop(columns=["Market Prob"])
    assert math.isnan(compute_book_brier_skill_score(subset))


def test_compute_book_brier_skill_score_returns_nan_when_books_p_all_nan():
    subset = _seeded_subset(n=10, seed=2)
    subset["Market Prob"] = np.nan
    assert math.isnan(compute_book_brier_skill_score(subset))


def test_compute_book_brier_skill_score_returns_nan_when_books_p_perfectly_predicts():
    subset = pd.DataFrame(
        {
            "Bet": ["Over"] * 10,
            "Result": ["Over"] * 10,
            "Win Prob": [0.5] * 10,
            "Market Prob": [1.0] * 10,
        }
    )
    assert math.isnan(compute_book_brier_skill_score(subset))


def test_compute_book_brier_skill_score_is_positive_when_model_beats_book():
    n = 200
    rng = np.random.default_rng(123)
    bet = np.array(["Over"] * n)
    result = rng.choice(["Over", "Under"], size=n, p=[0.7, 0.3])
    model_p = np.where(result == "Over", 0.8, 0.3)
    books_p = np.full(n, 0.5)
    subset = pd.DataFrame(
        {"Bet": bet, "Result": result, "Win Prob": model_p, "Market Prob": books_p}
    )
    assert compute_book_brier_skill_score(subset) > 0


def test_compute_book_brier_skill_score_is_negative_when_book_beats_model():
    n = 200
    rng = np.random.default_rng(321)
    bet = np.array(["Over"] * n)
    result = rng.choice(["Over", "Under"], size=n, p=[0.7, 0.3])
    model_p = np.full(n, 0.5)
    books_p = np.where(result == "Over", 0.8, 0.3)
    subset = pd.DataFrame(
        {"Bet": bet, "Result": result, "Win Prob": model_p, "Market Prob": books_p}
    )
    assert compute_book_brier_skill_score(subset) < 0


def _reference_bss(subset: pd.DataFrame, base_rate: float = 0.5) -> float:
    """Hand-computed reference: 1 - brier(model_p) / brier_ref."""
    hits = (subset["Bet"] == subset["Result"]).astype(int)
    brier = brier_score_loss(hits, subset["Win Prob"].clip(0, 1))
    brier_ref = base_rate * (1 - base_rate)
    return 1 - brier / brier_ref


def test_compute_brier_skill_score_matches_reference():
    subset = _seeded_subset(n=100, seed=42)
    expected = _reference_bss(subset)
    assert compute_brier_skill_score(subset) == pytest.approx(expected, abs=1e-6)


def _seeded_subset_with_passes(n_bet: int, n_pass: int, seed: int) -> pd.DataFrame:
    """Bet rows with full data, plus passed-offer rows: Bet/Win Prob both NaN.

    Reproduces a live (league, market) cell mixing bets and passed offers --
    the shape that crashed ``compute_book_brier_skill_score`` in production
    (Win Prob picked as prob_col because *some* row has it, then the NaN
    passed-offer rows ride along into ``brier_score_loss``).
    """
    rng = np.random.default_rng(seed)
    sides = np.array(["Over", "Under"])
    bet_df = pd.DataFrame(
        {
            "Bet": rng.choice(sides, size=n_bet),
            "Result": rng.choice(sides, size=n_bet),
            "Win Prob": rng.uniform(0.05, 0.95, size=n_bet),
            "Market Prob": rng.uniform(0.05, 0.95, size=n_bet),
        }
    )
    pass_df = pd.DataFrame(
        {
            "Bet": [np.nan] * n_pass,
            "Result": rng.choice(sides, size=n_pass),
            "Win Prob": [np.nan] * n_pass,
            "Market Prob": rng.uniform(0.05, 0.95, size=n_pass),
        }
    )
    return pd.concat([bet_df, pass_df], ignore_index=True)


def test_compute_book_brier_skill_score_ignores_passed_offers_with_nan_win_prob():
    subset = _seeded_subset_with_passes(n_bet=100, n_pass=50, seed=42)
    bet_only = subset[subset["Bet"].notna()]
    expected = _reference_book_bss(bet_only)
    assert compute_book_brier_skill_score(subset) == pytest.approx(expected, abs=1e-6)


def test_compute_brier_skill_score_ignores_passed_offers_with_nan_win_prob():
    subset = _seeded_subset_with_passes(n_bet=100, n_pass=50, seed=99)
    bet_only = subset[subset["Bet"].notna()]
    expected = _reference_bss(bet_only)
    assert compute_brier_skill_score(subset) == pytest.approx(expected, abs=1e-6)


def test_compute_book_brier_skill_score_does_not_crash_when_passes_outnumber_bets():
    subset = _seeded_subset_with_passes(n_bet=20, n_pass=80, seed=7)
    assert math.isfinite(compute_book_brier_skill_score(subset))


def test_compute_brier_skill_score_does_not_crash_when_passes_outnumber_bets():
    subset = _seeded_subset_with_passes(n_bet=20, n_pass=80, seed=8)
    assert math.isfinite(compute_brier_skill_score(subset))


def _annotated(platform: str, boost: float, win_prob: float) -> pd.Series:
    offer = {
        "Platform": platform,
        "Boost": boost,
        "Win Prob": win_prob,
        "Market Prob": 0.5,
        "Line": 4.5,
    }
    return annotate_offer_outcomes(pd.DataFrame([offer])).iloc[0]


def test_offers_grade_over_under_push_and_stay_blank_unresolved():
    offers = pd.DataFrame(
        {
            "Actual": [5.0, 3.0, 4.0, np.nan, 4.0],
            "Line": [4.0, 4.0, 4.0, 4.0, np.nan],
            "Bet": ["Over", "Over", "Under", "Over", "Over"],
        }
    )
    graded = annotate_offer_outcomes(offers)
    assert graded["Result"].tolist()[:3] == ["Over", "Under", "Push"]
    assert graded["Result"].iloc[3:].isna().all()
    assert graded["Hit"].tolist()[:3] == [1, 0, 0]


@pytest.mark.parametrize(
    ("platform", "boost", "payout"),
    [
        # Underdog persists its raw multiplier: 1.0 pays the per-pick baseline.
        ("Underdog", 1.0, UNDERDOG_BOOST_BASELINE),
        # Sleeper's Boost is already its posted payout.
        ("Sleeper", 1.5, 1.5),
        # The window is closed at the cap.
        ("Sleeper", RECOMMENDED_PAYOUT_MAX, RECOMMENDED_PAYOUT_MAX),
    ],
)
def test_kelly_sizes_at_the_platform_payout(platform, boost, payout):
    out = _annotated(platform, boost, win_prob=0.75)
    assert out["Model EV"] == pytest.approx(0.75 * payout)
    assert out["Kelly"] == pytest.approx((0.75 * payout - 1) / (payout - 1))
    assert out["Kelly"] > 0


@pytest.mark.parametrize(
    ("platform", "boost"),
    [
        # Even money: the old rule divided by zero here.
        ("Sleeper", 1.0),
        # A 0.99x payout, just under even; the old rule's two negatives made Kelly +11.
        ("Underdog", 0.99 / UNDERDOG_BOOST_BASELINE),
        # Past the favored-payout cap, where the edge claim is not trusted.
        ("Sleeper", RECOMMENDED_PAYOUT_MAX + 0.5),
    ],
)
def test_kelly_is_zero_outside_the_payout_window(platform, boost):
    assert _annotated(platform, boost, win_prob=0.9)["Kelly"] == 0.0


def test_interval_hits_read_each_family_and_its_zero_gate():
    predictions = pd.DataFrame(
        {
            "Dist": ["Gamma", "Gamma", "ZINB", "DPO", "DPO", "NegBin"],
            # Gamma's CV of 0.5 is a shape of 4: its 90% interval tops out near 19.4.
            "CV": [0.5, 0.5, 0.5, np.nan, np.nan, 0.5],
            "Projection": [10.0, 10.0, 2.0, 5.0, 5.0, 4.0],
            "Model Param": [np.nan, np.nan, 2.0, 1.0, 1.0, np.nan],
            "Served Skew": np.nan,
            # Every tail of every interval sits inside a 0.95 gate, so each bound is 0.
            "Gate": [np.nan, np.nan, 0.95, np.nan, np.nan, np.nan],
            "Actual": [10.0, 40.0, 0.0, 5.0, 25.0, np.nan],
        }
    )
    hits = interval_hits(predictions)
    assert hits.index.tolist() == [0, 1, 2, 3, 4]
    assert hits.all(axis=1).tolist() == [True, False, True, True, False]
    assert not hits.loc[[1, 4]].any(axis=None)


def test_interval_hits_read_a_gated_count_or_gamma_row_from_the_mean_before_its_gate():
    """History keeps the mean after the gate. Read as the mean before it, the gate counted
    twice: a ZINB row of base mean 10 behind a 0.3 gate topped its 90% interval at 14, not 19."""
    gate, base_mean = 0.3, 10.0
    predictions = pd.DataFrame(
        {
            "Dist": ["ZINB", "ZINB", "ZAGamma", "ZAGamma"],
            "CV": np.nan,
            "Projection": (1 - gate) * base_mean,
            "Model Param": [5.0, 5.0, 4.0, 4.0],
            "Served Skew": np.nan,
            "Gate": gate,
            "Actual": [17.0, 21.0, 16.0, 21.0],
        }
    )
    levels = (0.5, 0.8, 0.9)

    bases = {"ZINB": nbinom(5.0, 5.0 / (5.0 + base_mean)), "ZAGamma": gamma_dist(4.0, scale=2.5)}
    expected = []
    for dist, actual in zip(predictions["Dist"], predictions["Actual"], strict=True):
        tops = [bases[dist].ppf(((1 + lv) / 2 - gate) / (1 - gate)) for lv in levels]
        expected.append([actual <= top for top in tops])

    assert interval_hits(predictions, levels).to_numpy().tolist() == expected
    assert expected == [[False, False, True], [False] * 3, [False, False, True], [False] * 3]


def test_interval_hits_draw_a_skewnormal_row_from_its_own_skewnormal():
    # The curve each row describes (sigma, skew, gate), the marginal Projection history keeps
    # and the settled value.
    rows = [
        # A Gamma read of sigma 9 as its shape spans 16 to 50 at 90%; the SkewNormal stops near 43.
        (9.0, 3.0, 0.0, 31.0, 45.0),
        (9.0, 3.0, 0.0, 31.0, 30.0),
        (9.0, -2.0, 0.0, 31.0, 36.0),
        # A book-fallback row keeps neither shape: the Normal of its mean and CV.
        (10.0, 0.0, 0.0, 20.0, 31.0),
        # A gated row: the gate is an atom at 0 and Projection the mean after it.
        (9.0, 3.0, 0.2, 24.8, 0.0),
        (9.0, 3.0, 0.2, 24.8, 26.0),
        (9.0, 3.0, 0.2, 24.8, 44.0),
    ]
    predictions = pd.DataFrame(
        rows, columns=["Model Param", "Served Skew", "Gate", "Projection", "Actual"]
    ).assign(Dist="SkewNormal", CV=0.5)
    predictions.loc[3, ["Model Param", "Served Skew"]] = np.nan
    predictions["Gate"] = predictions["Gate"].replace(0.0, np.nan)
    levels = (0.5, 0.8, 0.9)

    expected = []
    for sigma, skew, gate, projection, actual in rows:
        delta = skew / np.sqrt(1 + skew**2)
        loc = projection / (1 - gate) - sigma * delta * np.sqrt(2 / np.pi)
        base = (1 - gate) * skewnorm.cdf(actual, skew, loc=loc, scale=sigma)
        below, at_most = base + gate * (actual > 0), base + gate * (actual >= 0)
        expected.append([at_most >= (1 - lv) / 2 and below <= (1 + lv) / 2 for lv in levels])

    hits = interval_hits(predictions, levels)
    assert hits.to_numpy().tolist() == expected
    # Both sides of a bound are in the rows: no constant answer passes.
    assert expected[0] == [False, False, False]
    assert expected[1] == [True, True, True]
    assert expected[4] == [False, True, True]


def test_a_leg_no_book_prices_has_no_market_ev_and_leaves_the_backtest_pool():
    offers = pd.DataFrame(
        {
            "Platform": "Sleeper",
            "Boost": 2.5,
            "Line": 4.5,
            "Win Prob": 0.6,
            "Market Prob": [0.45, np.nan],
            "Fit Prob": 0.55,
            "EV": 1.375,
        }
    )
    graded = annotate_offer_outcomes(offers)
    assert graded["Market EV"].iloc[0] == pytest.approx(0.45 * 2.5)
    # Read as a coin flip it priced at 1.25 and passed for a line the books call soft.
    assert np.isnan(graded["Market EV"].iloc[1])
    assert filter_bet_universe(graded).index.tolist() == [0]
    # The model's and the fit's prices do not read the book's.
    for column in ("Model EV", "Kelly", "Fit Prob", "EV"):
        assert graded[column].iloc[1] == graded[column].iloc[0], column
    pd.testing.assert_series_equal(graded["EV"], offers["EV"])
