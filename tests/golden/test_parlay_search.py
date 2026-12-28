"""The parlay engine: payout tables, the push-aware pricer and the beam search.

Hand-checked EV for a small entry, Underdog's confirmed table and its Flex loss tiers,
Sleeper's per-variant curves and its composition-dependent Flex, the PSD repair of a
correlation submatrix, and the beam search's kept entries and row contract on identity
correlation, which the parlay history and ``current_parlays`` follow.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import sleeper_payouts, underdog_payouts
from sportstradamus.leg_schema import leg_label
from sportstradamus.prediction import persist
from sportstradamus.prediction.joint import psd_or_none
from sportstradamus.prediction.parlay import (
    GameArrays,
    beam_search_parlays,
)
from sportstradamus.prediction.payouts import (
    SLEEPER_FLEX_CAP,
    SLEEPER_FLEX_MIN_SIZE,
    SLEEPER_MAX_SIZE,
    expected_payout_with_pushes,
    payout_curve_for,
    poisson_binomial_pmf,
    sleeper_flex_payout_curve,
)


def test_nearest_psd_repairs_negative_eigenvalue() -> None:
    """A correlation-shaped matrix with one negative eigenvalue is projected
    onto the PSD cone with unit diagonal preserved."""
    bad = np.array(
        [
            [1.0, 0.95, 0.95, 0.95],
            [0.95, 1.0, 0.95, 0.95],
            [0.95, 0.95, 1.0, -0.95],
            [0.95, 0.95, -0.95, 1.0],
        ]
    )
    assert np.min(np.linalg.eigvalsh(bad)) < 0, "test setup invalid"

    repaired = psd_or_none(bad)

    eigvals = np.linalg.eigvalsh(repaired)
    # After eigenvalue clipping + diagonal rescale, the min eigenvalue is
    # positive but may be smaller than the raw clip threshold (rescaling
    # changes the spectrum). PSD-ness — not the exact threshold — is the
    # invariant the rest of the pipeline relies on.
    assert np.min(eigvals) > 0
    assert np.allclose(np.diag(repaired), 1.0, atol=1e-9)
    assert np.allclose(repaired, repaired.T, atol=1e-12)


def test_push_aware_payout_independent_two_leg_power() -> None:
    """Hand-computed EV for a 2-leg power parlay with independent legs.

    Outcomes: both-win pays 3x; one-push-one-win drops to a 1-leg parlay
    which falls below the size minimum with no losses (refund ×1); any-loss
    pays 0. Independent-leg arithmetic gives the closed-form expectation.
    """
    p_win = np.array([0.6, 0.55])
    p_push = np.array([0.05, 0.10])
    p_lose = 1.0 - p_win - p_push
    sigma = np.eye(2)
    payout_curve = {2: [3.0, 0.0]}

    rng = np.random.default_rng(42)
    ev = expected_payout_with_pushes(
        p_win,
        p_push,
        sigma,
        boost=1.0,
        payout_curve=payout_curve,
        rng=rng,
    )

    # Expected: 3 * P(both win) + 1 * P(one or both push, no losses).
    # No-loss outcomes other than both-win: WIN-PUSH, PUSH-WIN, PUSH-PUSH.
    refund_prob = p_win[0] * p_push[1] + p_push[0] * p_win[1] + p_push[0] * p_push[1]
    expected = 3.0 * p_win[0] * p_win[1] + 1.0 * refund_prob
    assert ev == pytest.approx(expected, rel=0.02), (
        f"expected ~{expected:.4f}, got {ev:.4f}; p_lose={p_lose}"
    )


def test_underdog_payout_file_carries_the_confirmed_table() -> None:
    """The live table the owner confirmed in the app (docs/underdog_api.md §6.8): Power for
    2 to 8 picks, the Flex tiers Underdog offers, and no other variant."""
    assert underdog_payouts == {
        "power": {2: 3.5, 3: 6.5, 4: 12.0, 5: 20.0, 6: 35.0, 7: 65.0, 8: 120.0},
        "flex": {
            3: [3.25, 1.09],
            4: [7.2, 1.4],
            5: [10.0, 2.5],
            6: [25.0, 2.6, 0.25],
            7: [40.0, 2.75, 0.5],
            8: [80.0, 3.0, 1.0],
        },
    }


def _beam_inputs(p_fit=(0.82,) * 4, p_model=None, payouts=(3.0, 6.0, 10.0)) -> dict:
    """A two-team game, the first half of its legs on team A, each its own player.

    ``p_model`` is the fitted chance unless given. The pair grid is built on the fitted
    chances, as ``_build_correlation_matrices`` builds it. Identity correlation (PSD,
    analytical mvn.cdf path) + zero pushes + a single-tier power curve keep the output
    fully deterministic, so it pins ``beam_search_parlays`` end-to-end without touching
    the stochastic push-aware Monte-Carlo branch (covered separately above).
    """
    p_fit = np.asarray(p_fit, dtype=float)
    p_model = p_fit if p_model is None else np.asarray(p_model, dtype=float)
    n = len(p_fit)
    boosts = np.ones(n)
    C = np.eye(n)
    M = np.ones((n, n))
    P = p_fit.reshape(n, 1) * p_fit
    EV = P * (boosts.reshape(n, 1) * M * boosts)
    bet_df = {
        i: {
            "Player": f"P{i}",
            "Team": "A" if i < n // 2 else "B",
            "League": "NBA",
            "Game": "A/B",
            "Date": "2026-01-01",
            "Line": 1.5,
            "Market": f"Market{i}",
            "Bet": "Over",
            "Win Prob": p_model[i],
        }
        for i in range(n)
    }
    idx = pd.DataFrame(
        [{"Player": f"P{i}", "Team": bet_df[i]["Team"]} for i in range(n)], index=range(n)
    )
    g = GameArrays(
        C=C,
        M=M,
        EV=EV,
        lift=np.ones((n, n)),
        p_model=p_model,
        p_fit=p_fit,
        p_books=p_model - 0.2,
        p_push=np.zeros(n),
        boosts=boosts,
        opp_boost=np.full(n, np.nan),
    )
    return {
        "idx": idx,
        "g": g,
        "payouts": list(payouts),
        "full_payouts": {size: [mult, 0.0] for size, mult in enumerate(payouts, start=2)},
        "max_boost": 10.0,
        "bet_df": bet_df,
        "info": {"Game": "A/B", "Date": "2026-01-01", "League": "NBA", "Platform": "Underdog"},
        "team": "A",
        "opp": "B",
    }


def test_the_parlay_snapshot_lists_entries_highest_ev_first(tmp_path, monkeypatch) -> None:
    """``current_parlays`` is the search's rows by their fitted value, less the internal
    columns the board does not show. The model values these entries in another order: its
    highest, the four-leg one, is worth least at the fitted chances."""
    rows = beam_search_parlays(
        **_beam_inputs(p_fit=(0.51, 0.52, 0.54, 0.56), p_model=(0.76, 0.74, 0.72, 0.70))
    )
    lowest_first = pd.DataFrame(rows[::-1])
    for name in ("CURRENT_OFFERS_PATH", "CURRENT_PARLAYS_PATH", "CURRENT_META_PATH"):
        monkeypatch.setattr(persist, name, tmp_path / getattr(persist, name).name)

    persist.write_current_offers(pd.DataFrame(), lowest_first, ["NBA"], ["Underdog"])

    snapshot = pd.read_parquet(persist.CURRENT_PARLAYS_PATH)
    assert snapshot["EV"].tolist() == [row["EV"] for row in rows]
    assert snapshot["Model EV"].idxmax() == len(rows) - 1
    assert list(snapshot.columns) == [
        column
        for column in rows[0]
        if column not in ("Corr Pairs", "Boost Pairs", "Indep PB", "Bet ID")
    ]


def test_a_row_carries_these_columns() -> None:
    """The row contract ``find_correlation``'s empty frame and the parlay history follow:
    the fitted ``EV`` beside the model's ``Model EV``, and no sort-view score."""
    row = beam_search_parlays(**_beam_inputs())[0]

    assert list(row) == [
        "Game",
        "Date",
        "League",
        "Platform",
        "EV",
        "Model EV",
        "Market EV",
        "Boost",
        "Rec Bet",
        "legs",
        "Bet ID",
        "P",
        "PB",
        "Bet Size",
        "Corr Pairs",
        "Boost Pairs",
        "Fit Indep P",
        "Indep PB",
    ]


def test_beam_search_keeps_each_sizes_best_entries_by_fitted_value() -> None:
    """Pin ``beam_search_parlays`` on a deterministic slate: which entries each size keeps,
    the order they come back in, and what a row's value columns hold.

    Independent legs on a single-tier curve, so an entry is worth its size's payout times
    the product of its legs' chances. Sizes 2 and 3 each have four entries holding a leg of
    both teams and keep the three worth most at the fitted chances; size 4 has one. The
    best leg is last, so the entry a size drops is its first by leg order.
    """
    fit = np.array([0.80, 0.82, 0.84, 0.86])
    claim = fit + 0.04
    book = claim - 0.2
    inputs = _beam_inputs(p_fit=fit, p_model=claim)

    res = beam_search_parlays(**inputs)

    kept = [(0, 1, 2, 3), (1, 2, 3), (0, 2, 3), (0, 1, 3), (1, 3), (1, 2), (0, 3)]
    assert [r["Bet ID"] for r in res] == kept
    for row, bet_id in zip(res, kept, strict=True):
        legs = list(bet_id)
        payout = inputs["payouts"][len(legs) - 2]
        assert row["Bet Size"] == len(legs)
        assert row["Boost"] == payout
        assert row["EV"] == pytest.approx(payout * fit[legs].prod(), rel=1e-4)
        assert row["Model EV"] == pytest.approx(payout * claim[legs].prod(), rel=1e-4)
        assert row["Market EV"] == pytest.approx(payout * book[legs].prod(), rel=1e-4)
        assert row["P"] == pytest.approx(payout * claim[legs].prod())
        assert row["Fit Indep P"] == pytest.approx(payout * fit[legs].prod())
        assert row["PB"] == pytest.approx(payout * book[legs].prod())
        assert [leg_label(leg) for leg in row["legs"]] == [f"P{i} Over 1.5 Market{i}" for i in legs]
    assert res[0]["EV"] == pytest.approx(10.0 * 0.80 * 0.82 * 0.84 * 0.86, rel=1e-4)
    assert res[-1]["EV"] == pytest.approx(3.0 * 0.80 * 0.86, rel=1e-4)


def test_a_size_the_table_pays_nothing_at_builds_no_entry() -> None:
    """A variant's payout list is zero-padded below its smallest entry: Underdog Flex starts
    at 3 picks. The search builds nothing at a padded size and still reaches the sizes
    that pay."""
    res = beam_search_parlays(**_beam_inputs(payouts=(0.0, 6.0, 10.0)))

    assert {r["Bet Size"] for r in res} == {3, 4}


def test_sleeper_payout_curve_variant_zeroes_out_of_scope_sizes() -> None:
    """A single-variant Sleeper call restricts the curve to its own size
    range (Fix 0: previously ``_sleeper_curve`` ignored ``contest_variant``
    and always returned the full 2-6 curve, which not only mispriced the
    pre-check gate but left ``search`` at length 5 regardless of variant --
    doubling ``beam_search_parlays``'s ``max_bet_size`` for every "power"
    call). "power" must drop the flex sizes entirely (not just zero their
    value) so ``max_bet_size`` actually shrinks; "flex" keeps the full range
    but zero-pads the power sizes below it, since ``search`` always indexes
    from size 2."""
    search_power, full_power = payout_curve_for("Sleeper", "power")
    assert set(full_power.keys()) == set(range(2, SLEEPER_MAX_SIZE + 1))
    assert len(search_power) == SLEEPER_MAX_SIZE - 1
    assert full_power[SLEEPER_MAX_SIZE][0] == pytest.approx(1.0797)

    search_flex, full_flex = payout_curve_for("Sleeper", "flex")
    assert set(full_flex.keys()) == set(range(2, SLEEPER_FLEX_CAP + 1))
    assert len(search_flex) == SLEEPER_FLEX_CAP - 1
    for sz in range(2, SLEEPER_FLEX_MIN_SIZE):
        assert full_flex[sz][0] == 0.0
    assert full_flex[SLEEPER_FLEX_MIN_SIZE][0] != 0.0
    assert search_flex[0] == 0.0  # size 2 slot zeroed, not power's bonus

    search_pooled, full_pooled = payout_curve_for("Sleeper", "pooled")
    assert set(full_pooled.keys()) == set(range(2, SLEEPER_FLEX_CAP + 1))
    assert len(search_pooled) == SLEEPER_FLEX_CAP - 1
    assert full_pooled[SLEEPER_MAX_SIZE][0] == pytest.approx(1.0797)  # real, not zeroed
    assert full_pooled[4] == [0.0]  # four-pick Max needs an app quote
    assert full_pooled[5][0] > 0.0


def test_flex_loss_tier_multiplies_the_largest_remaining_multipliers() -> None:
    """Underdog quotes a k-loss Flex tier on the n - k largest pick multipliers, whichever
    picks lose (docs/underdog_api.md §6.8: picks at 0.87 / 1.16 / 0.74 quote the 1-loss
    tier at 1.09 x 0.87 x 1.16).

    Here the 1.16 pick is the one that loses, so the tier differs from both the product of
    all three multipliers and the product of the two picks that hit.
    """
    boost = np.array([0.87, 1.16, 0.74])
    curve = {3: [3.25, 1.09]}

    ev_one_loss = expected_payout_with_pushes(
        np.array([1.0, 0.0, 1.0]),
        np.zeros(3),
        np.eye(3),
        boost=boost,
        payout_curve=curve,
        rng=np.random.default_rng(21),
    )
    assert ev_one_loss == pytest.approx(1.09 * 0.87 * 1.16)

    ev_all_hit = expected_payout_with_pushes(
        np.ones(3),
        np.zeros(3),
        np.eye(3),
        boost=boost,
        payout_curve=curve,
        rng=np.random.default_rng(21),
    )
    assert ev_all_hit == pytest.approx(3.25 * 0.87 * 1.16 * 0.74)


def test_sleeper_flex_payout_curve_composition_dependence() -> None:
    """Two 4-leg probability vectors with the same mean but different
    Poisson-binomial all-hit probability must price differently -- regression
    guard against a future 'simplify to mean-p' shortcut (the research
    brief's own leave-one-out comparison showed that fits worse than the real
    per-composition calculation). Both still recover the same flex_k[4][0]
    via payout*pmf[hits] -- an exact identity by construction, not itself
    proof of composition-awareness (see the raw-payout divergence below)."""
    flex_k = sleeper_payouts["flex_k"]
    uniform_p = np.array([0.7, 0.7, 0.7, 0.7])
    skewed_p = np.array([0.9, 0.9, 0.5, 0.5])  # same mean (0.7), different product

    curve_uniform = sleeper_flex_payout_curve(uniform_p, flex_k)
    curve_skewed = sleeper_flex_payout_curve(skewed_p, flex_k)

    pmf_uniform = poisson_binomial_pmf(uniform_p)[4]
    pmf_skewed = poisson_binomial_pmf(skewed_p)[4]
    assert pmf_uniform != pytest.approx(pmf_skewed)  # composition genuinely changes the pmf

    assert curve_uniform[4][0] * pmf_uniform == pytest.approx(flex_k[4][0])
    assert curve_skewed[4][0] * pmf_skewed == pytest.approx(flex_k[4][0])
    assert curve_uniform[4][0] != pytest.approx(curve_skewed[4][0])
