"""Unit tests for ``sportstradamus.analysis`` metric helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss

from sportstradamus.analysis import (
    annotate_offer_outcomes,
    compute_book_brier_skill_score,
    compute_brier_skill_score,
    interval_hits,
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


def test_compute_book_brier_skill_score_uses_model_fallback_when_model_p_missing():
    subset = _seeded_subset(n=100, seed=7)
    subset = subset.rename(columns={"Win Prob": "Model EV"})
    hits = (subset["Bet"] == subset["Result"]).astype(int)
    brier_model = brier_score_loss(hits, subset["Model EV"].clip(0, 1))
    brier_book = brier_score_loss(hits, subset["Market Prob"].clip(0, 1))
    expected = 1 - brier_model / brier_book
    assert compute_book_brier_skill_score(subset) == pytest.approx(expected, abs=1e-6)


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
            # Every tail of every interval sits inside a 0.95 gate, so each bound is 0.
            "Gate": [np.nan, np.nan, 0.95, np.nan, np.nan, np.nan],
            "Actual": [10.0, 40.0, 0.0, 5.0, 25.0, np.nan],
        }
    )
    hits = interval_hits(predictions)
    assert hits.index.tolist() == [0, 1, 2, 3, 4]
    assert hits.all(axis=1).tolist() == [True, False, True, True, False]
    assert not hits.loc[[1, 4]].any(axis=None)
