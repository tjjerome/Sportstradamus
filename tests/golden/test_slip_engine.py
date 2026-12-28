"""Behavior pins for the live slip scorer (``dashboard/slip_engine.py``).

These prove ``score_slip`` reuses the prediction layer's copula scorer over a
**block-diagonal** correlation matrix, prices Underdog vs Sleeper per the lane
contract, folds the platform's same-game pair modifiers into the boost, prices the legs'
fitted chances as ``ev`` beside the model's claim as ``model_ev``, and sizes a ``Decimal``
fractional-Kelly stake on ``ev`` — the one sanctioned live calc. Exact equality is
asserted only at two legs, where ``multivariate_normal.cdf`` is the closed-form
bivariate normal (≥3 legs is randomized QMC, ~1e-4 jitter, so those assertions stay
structural).

``astrolabe_payload`` is a thin read on top of the same ``score_slip`` path
(spec §4.4c); ``banned_partners`` reads the same
pair-modifier slice for the star map; ``slip_correlation`` reads the slip's same-game ρ for the
Board's glow; ``payout_check`` is the "pays at least" rule the
rail prints. All pinned below.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sportstradamus.dashboard.slip_engine import (
    _block_diagonal_sig,
    astrolabe_payload,
    banned_partners,
    modifier_map,
    payout_check,
    rho_map,
    score_slip,
    slip_correlation,
)
from sportstradamus.helpers.io import PAIR_MODIFIER_COLS
from sportstradamus.leg_schema import build_leg, leg_label
from sportstradamus.prediction.entry_pricing import contextual_ev, settled_multiplier
from sportstradamus.prediction.joint import parlay_payout_prob, psd_or_none
from sportstradamus.prediction.mixed_entries import (
    MixedQuote,
    posted_quote,
    settled_quote_payout,
)
from sportstradamus.prediction.payouts import (
    LEG_LOSS,
    LEG_PUSH,
    LEG_WIN,
    SLEEPER_FULL_REFUND_MAX_SIZE,
    expected_payout_with_pushes,
    payout_curve_for,
)

_DATE = "2026-12-24"


def _leg(player, market, bet, line, p, boost, game, push=0.0):
    """A leg whose fitted chance is the model's claim; a test that needs the two apart
    overrides ``fit_prob``."""
    return {
        "player": player,
        "market": market,
        "bet": bet,
        "line": line,
        "win_prob": p,
        "fit_prob": p,
        "push_prob": push,
        "boost": boost,
        "league": "NBA",
        "date": _DATE,
        "game": game,
    }


_OFFER_A = {
    "Player": "A",
    "Team": "X",
    "Market": "PTS",
    "Bet": "Over",
    "League": "NBA",
    "Game": "X/Y",
    "Platform": "Underdog",
    "Date": _DATE,
    "Line": 20.5,
}


def _corr(rows, league="NBA", date=_DATE):
    frame = pd.DataFrame(rows, columns=["Game", "leg_a", "leg_b", "rho"])
    return rho_map(frame.assign(League=league, Date=date))


def _mods(rows, date=_DATE):
    columns = [col for col in PAIR_MODIFIER_COLS if col != "Date"]
    return modifier_map(pd.DataFrame(rows, columns=columns).assign(Date=date))


def test_block_diagonal_zeroes_cross_game():
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.6, 1.0, "X/Y"),
        _leg("C", "AST", "Over", 5.5, 0.6, 1.0, "Z/W"),
    ]
    corr = _corr([("X/Y", "A|PTS|Over", "B|REB|Over", 0.4)])
    sig = _block_diagonal_sig(legs, corr)
    assert sig[0, 1] == sig[1, 0] == 0.4  # within-game rho from the slice
    assert sig[0, 2] == sig[1, 2] == 0.0  # cross-game pairs independent
    assert np.allclose(np.diag(sig), 1.0)


def test_two_leg_slip_prices_ev_on_the_fit_and_model_ev_on_the_claim():
    """The reuse pin: both numbers equal a hand-built copula call, ``ev`` (and the joint)
    on the legs' ``fit_prob`` and ``model_ev`` on their ``win_prob``. The fit and the claim
    rank the two legs in opposite orders, so reading one field for the other fails."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y") | {"fit_prob": 0.45},
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y") | {"fit_prob": 0.62},
    ]
    corr = _corr([("X/Y", "A|PTS|Over", "B|REB|Over", 0.4)])
    score = score_slip(legs, corr, _mods([]), platform="Underdog", bankroll=Decimal("1000"))

    sig = psd_or_none(np.array([[1.0, 0.4], [0.4, 1.0]]))
    search, full = payout_curve_for("Underdog", "pooled")
    base = float(search[0])
    payout = float(np.clip(1.0 * base, 1.0, 100.0))

    def value(p):
        return float(parlay_payout_prob(np.array(p), np.zeros(2), sig, 2, 1.0, payout, full, base))

    assert score.ev == pytest.approx(value([0.45, 0.62]), rel=1e-9)
    assert score.model_ev == pytest.approx(value([0.6, 0.55]), rel=1e-9)
    assert score.indep_p == pytest.approx(0.45 * 0.62)
    # A two-leg Power slip without pushes pays only when both hit, so its value is the
    # fitted joint times the payout.
    assert score.joint_p == pytest.approx(score.ev / payout, rel=1e-9)
    assert score.joint_p > score.indep_p  # positive within-game rho lifts the joint
    assert score.play_type == "Power"
    assert isinstance(score.stake, Decimal)
    assert not score.payout_approximate


def test_a_leg_the_fit_did_not_price_leaves_the_slip_unpriced():
    """No ``ev``, no fitted joint and no stake; the claim is priced as on its priced twin."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y") | {"fit_prob": None},
    ]
    corr = _corr([("X/Y", "A|PTS|Over", "B|REB|Over", 0.4)])
    score = score_slip(legs, corr, _mods([]), platform="Underdog", bankroll=Decimal("1000"))
    twin = score_slip(
        [legs[0], legs[1] | {"fit_prob": 0.55}],
        corr,
        _mods([]),
        platform="Underdog",
        bankroll=Decimal("1000"),
    )

    assert (score.ev, score.joint_p, score.indep_p) == (None, None, None)
    assert score.model_ev == pytest.approx(twin.model_ev, rel=1e-9)
    assert score.payout == twin.payout
    assert twin.stake > Decimal("0")
    assert score.stake == Decimal("0")


def test_a_slip_with_a_line_prices_it_on_its_fit_and_claims_no_model_ev():
    """A line has no model chance, so the slip's ev reads the line's fitted chance (the
    board's price of it) beside the players' and its model EV stays blank, not invented."""
    records = json.loads(Path("tests/golden/fixtures/team_leg_records.json").read_text())
    line = build_leg(records[2] | {"Platform": "Underdog", "Game": "BOS/NYK"})
    players = [
        _leg("Jalen Brunson", "PTS", "Over", 25.5, 0.6, 1.0, "BOS/NYK") | {"fit_prob": 0.55},
        _leg("Jayson Tatum", "PTS", "Over", 27.5, 0.6, 1.0, "BOS/NYK") | {"fit_prob": 0.55},
    ]

    def price(leg):
        return score_slip(
            [*players, leg], _corr([]), _mods([]), platform="Underdog", bankroll=Decimal("1000")
        )

    score = price(line)
    assert line["win_prob"] is None
    assert score.model_ev is None
    assert score.indep_p == pytest.approx(0.55 * 0.55 * 0.515)
    claimed = price(line | {"win_prob": 0.515})
    assert score.ev == pytest.approx(claimed.ev, rel=1e-9)
    # The players' model probabilities (0.6) beat their fitted ones (0.55).
    assert claimed.model_ev > claimed.ev
    assert price(line | {"fit_prob": 0.6}).ev > score.ev


def test_sleeper_payout_is_product_of_boosts():
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.8, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.55, 2.0, "X/Y"),
    ]
    corr = _corr([("X/Y", "A|PTS|Over", "B|REB|Over", 0.4)])
    score = score_slip(legs, corr, _mods([]), platform="Sleeper", bankroll=Decimal("1000"))
    assert score.payout == pytest.approx(1.8 * 2.0)  # size-2 Max carries no bonus
    assert not score.payout_approximate
    assert score.play_type == "Max"


def test_sleeper_max_size3_applies_real_bonus():
    """Stage-1's verified 3-leg bonus (sleeper_payouts.json) now flows through
    the live rail instead of the pre-Stage-1 flat-1.0 stub."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y"),
        _leg("C", "AST", "Over", 5.5, 0.5, 1.0, "X/Y"),
    ]
    score = score_slip(legs, _corr([]), _mods([]), platform="Sleeper", bankroll=Decimal("1000"))
    search, _ = payout_curve_for("Sleeper", "pooled")
    assert score.payout == pytest.approx(float(search[1]))  # size-3 index, boost=1.0
    assert score.play_type == "Max"
    assert not score.payout_approximate


def test_sleeper_flex_uses_both_sides_and_pays_all_miss_tiers():
    legs = [_leg(str(i), "PTS", "Over", 20.5, 0.5, 1.8, str(i)) for i in range(5)]
    params = {"platform": "Sleeper", "bankroll": Decimal("1000")}
    missing = score_slip(legs, {}, {}, **params)
    assert missing.ev is None and not missing.lockable

    both = [leg | {"opp_boost": 1.8} for leg in legs]
    score = score_slip(both, {}, {}, **params)
    assert score.play_type == "Flex" and score.payout_approximate
    assert score.ev == pytest.approx(0.751)  # sum of the hold constants for fair independent picks
    assert score.tiers == pytest.approx((9.6, 2.0032, 0.4416))
    assert settled_multiplier(
        both, [LEG_WIN] * 4 + [LEG_LOSS], "Sleeper", tiers=score.tiers
    ) == pytest.approx(2.0032)

    quote = (10.0, 2.5, 1.25)
    priced = score_slip(legs, {}, {}, payout_tiers=quote, **params)
    assert not priced.payout_approximate
    assert priced.ev == pytest.approx((10 + 5 * 2.5 + 10 * 1.25) / 32)
    assert settled_multiplier(legs, [LEG_WIN] * 3 + [LEG_LOSS] * 2, "Sleeper", tiers=quote) == 1.25


def test_power_contribution_and_unconfirmed_four_pick_max():
    rows = pd.DataFrame(
        {
            "Platform": ["Underdog", "Sleeper"],
            "Boost": [1.0, 1.8],
            "Fit Prob": [0.54, 0.54],
            "Opp Boost": [1.0, 1.8],
        }
    )
    assert contextual_ev(rows, 2).tolist() == pytest.approx([0.54 * np.sqrt(3.5), 0.54 * 1.8])
    assert contextual_ev(rows, 4).iloc[0] == pytest.approx(0.54 * 12**0.25)
    assert np.isnan(contextual_ev(rows, 4).iloc[1])
    assert contextual_ev(rows, 5).lt(1).all()
    legs = [_leg(str(i), "PTS", "Over", 20.5, 0.54, 1.8, str(i)) for i in range(4)]
    params = {"platform": "Sleeper", "bankroll": Decimal("1000")}
    unpriced = score_slip(legs, {}, {}, **params)
    assert unpriced.play_type == "Max" and not unpriced.lockable and unpriced.ev is None
    priced = score_slip(legs, {}, {}, payout_tiers=(12.0,), **params)
    assert priced.lockable and priced.ev == pytest.approx(12 * 0.54**4)


def test_void_reduces_flex_without_switching_to_four_pick_power():
    legs = [_leg(str(i), "PTS", "Over", 20.5, 0.5, 1.0, str(i)) for i in range(5)]
    legs[-1]["push_prob"] = 1.0
    score = score_slip(legs, {}, {}, platform="Underdog", bankroll=Decimal(0))
    assert score.ev == pytest.approx((6 + 4 * 1.4) / 16)
    assert score.joint_p == 0
    assert settled_multiplier(legs, [LEG_WIN] * 4 + [LEG_PUSH], "Underdog", tiers=score.tiers) == 6
    same_team = [leg | {"team": "A"} for leg in legs]
    assert (
        settled_multiplier(
            same_team, [LEG_WIN] * 2 + [LEG_LOSS] * 2 + [LEG_PUSH], "Underdog", tiers=score.tiers
        )
        == 1
    )


def test_underdog_play_type_by_size():
    two = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.6, 1.0, "X/Y"),
    ]
    four = [
        *two,
        _leg("C", "AST", "Over", 5.5, 0.6, 1.0, "X/Y"),
        _leg("D", "STL", "Over", 1.5, 0.6, 1.0, "X/Y"),
    ]
    two_score = score_slip(two, _corr([]), _mods([]), platform="Underdog", bankroll=Decimal("1000"))
    four_score = score_slip(
        four, _corr([]), _mods([]), platform="Underdog", bankroll=Decimal("1000")
    )
    assert two_score.play_type == "Power"
    assert four_score.play_type == "Power"
    assert four_score.payout == 12
    for size in (5, 6):
        legs = four + [_leg(str(i), "PTS", "Over", 1.5, 0.6, 1.0, "Z") for i in range(size - 4)]
        assert (
            score_slip(legs, {}, {}, platform="Underdog", bankroll=Decimal(0)).play_type == "Flex"
        )


def test_pays_at_least_is_one_over_the_fitted_joint_on_an_all_or_nothing_slip():
    cross_game = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("C", "AST", "Over", 5.5, 0.5, 1.0, "Z/W"),
    ]
    assert payout_check(cross_game, "Power", 0.25, 3.5) == [
        "Worth a bet if the app pays at least 4.00x (we assume 3.50x)."
    ]
    assert payout_check(cross_game, "Max", 0.4, 3.0) == [
        "Worth a bet if the app pays at least 2.50x (we assume 3.00x)."
    ]


def test_a_flex_or_unpriced_slip_has_no_pays_at_least():
    """A Flex entry has no single payout to check; an unpriced one has no fitted joint."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y"),
    ]
    assert payout_check(legs, "Flex", 0.25, 3.5) == []
    assert payout_check(legs, "Power", None, 3.5) == []


def test_legs_sharing_a_game_add_that_the_value_is_unproven():
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("C", "AST", "Over", 5.5, 0.5, 1.0, "Z/W"),
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y"),
    ]
    assert payout_check(legs, "Power", 0.2, 6.0) == [
        "Worth a bet if the app pays at least 5.00x (we assume 6.00x).",
        "Legs here share a game, so this value is unproven until you check the app's payout "
        "against that number.",
    ]


def test_stake_follows_the_fitted_value_not_the_claim():
    """Kelly sizes on ``ev``: nothing under 1 however high the claim, a stake above 1
    however low the claim."""
    claimed = [
        _leg("A", "PTS", "Over", 20.5, 0.9, 1.0, "X/Y") | {"fit_prob": 0.3},
        _leg("B", "REB", "Over", 8.5, 0.9, 1.0, "X/Y") | {"fit_prob": 0.3},
    ]
    fitted = [
        _leg("A", "PTS", "Over", 20.5, 0.2, 1.0, "X/Y") | {"fit_prob": 0.8},
        _leg("B", "REB", "Over", 8.5, 0.2, 1.0, "X/Y") | {"fit_prob": 0.8},
    ]
    bankroll = Decimal("1000")
    claimed_score = score_slip(
        claimed, _corr([]), _mods([]), platform="Underdog", bankroll=bankroll
    )
    fitted_score = score_slip(fitted, _corr([]), _mods([]), platform="Underdog", bankroll=bankroll)

    assert claimed_score.model_ev > 1 > claimed_score.ev
    assert claimed_score.stake == Decimal("0")
    assert fitted_score.ev > 1 > fitted_score.model_ev
    assert fitted_score.stake > Decimal("0")


def test_push_leg_routes_finite_ev():
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y", push=0.05),
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y"),
        _leg("C", "AST", "Over", 5.5, 0.5, 1.0, "X/Y"),
    ]
    corr = _corr([("X/Y", "A|PTS|Over", "B|REB|Over", 0.3)])
    score = score_slip(legs, corr, _mods([]), platform="Underdog", bankroll=Decimal("1000"))
    assert np.isfinite(score.ev)
    assert score.bet_size == 3


def test_sleeper_two_leg_slip_push_refunds_in_full_via_score_slip():
    """A two-pick Sleeper refund holds even when the surviving leg loses."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.0, 1.0, "X/Y", push=1.0),  # guaranteed push
        _leg("B", "REB", "Over", 8.5, 0.0, 1.0, "X/Y"),  # guaranteed loss
    ]
    score = score_slip(legs, _corr([]), _mods([]), platform="Sleeper", bankroll=Decimal("1000"))

    # Reference values for the two branches (mirrors test_parlay_search.py's
    # test_sleeper_two_leg_push_refunds_in_full_even_with_a_loss): Sleeper's
    # rule refunds in full; the generic Underdog-style rule busts instead.
    p_win, p_push, sigma, curve = np.zeros(2), np.array([1.0, 0.0]), np.eye(2), {2: [1.0, 0.0]}
    refunded = expected_payout_with_pushes(
        p_win,
        p_push,
        sigma,
        boost=1.0,
        payout_curve=curve,
        rng=np.random.default_rng(13),
        full_refund_below_size=SLEEPER_FULL_REFUND_MAX_SIZE,
    )
    busted = expected_payout_with_pushes(
        p_win,
        p_push,
        sigma,
        boost=1.0,
        payout_curve=curve,
        rng=np.random.default_rng(13),
        full_refund_below_size=None,
    )
    assert refunded == pytest.approx(1.0, abs=1e-6)
    assert busted == pytest.approx(0.0, abs=1e-6)
    assert score.ev == pytest.approx(refunded, abs=1e-4)


def test_refused_pair_prices_at_zero_before_the_payout_clip():
    """A 0.0 modifier is the app refusing the pair: the slip is worth $0, not a clipped 1x."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y"),
    ]
    corr = _corr([("X/Y", "A|PTS|Over", "B|REB|Over", 0.4)])
    mods = _mods([("Underdog", "NBA", "X/Y", "A|PTS|Over", "B|REB|Over", 0.0)])
    score = score_slip(legs, corr, mods, platform="Underdog", bankroll=Decimal("1000"))
    assert score.banned
    assert score.pair_mods == ((0, 1, 0.0),)
    assert score.payout == 0.0
    assert score.ev == score.model_ev == 0.0
    assert score.stake == Decimal("0")


def test_a_pair_is_read_in_its_own_league_and_date():
    """A ``Game`` label repeats across leagues and dates: the pairs of an NHL game, or of
    the same matchup a day later, say nothing of an NBA slip's legs in a game of that label."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y"),
    ]
    pair = ("X/Y", "A|PTS|Over", "B|REB|Over")
    for where in ({"league": "NHL"}, {"date": "2026-12-25"}):
        corr = _corr([(*pair, 0.4)], **where)
        league = where.get("league", "NBA")
        mods = _mods([("Underdog", league, *pair, 0.0)], where.get("date", _DATE))
        score = score_slip(legs, corr, mods, platform="Underdog", bankroll=Decimal("1000"))
        assert not score.banned and score.pair_mods == (), where
        assert score.joint_p == pytest.approx(score.indep_p), where
        assert banned_partners(legs, mods, platform="Underdog") == {}, where


def test_repriced_pair_matches_direct_parlay_call_with_modifier_in_boost():
    """Parity with the story menu's pricing: boost = leg boosts x pair modifiers.

    The slip lists B before A, the reverse of the row's ``leg_a < leg_b`` order, so the
    match can't lean on leg order.
    """
    legs = [
        _leg("B", "REB", "Over", 8.5, 0.55, 0.9, "X/Y"),
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.1, "X/Y"),
    ]
    corr = _corr([("X/Y", "A|PTS|Over", "B|REB|Over", 0.4)])
    mods = _mods([("Underdog", "NBA", "X/Y", "A|PTS|Over", "B|REB|Over", 0.85)])
    score = score_slip(legs, corr, mods, platform="Underdog", bankroll=Decimal("1000"))

    search, full = payout_curve_for("Underdog", "pooled")
    base = float(search[0])
    boost = 0.9 * 1.1 * 0.85
    payout = boost * base
    sig = psd_or_none(np.array([[1.0, 0.4], [0.4, 1.0]]))
    p = np.array([0.55, 0.6])
    expected = float(parlay_payout_prob(p, np.zeros(2), sig, 2, boost, payout, full, base))

    assert not score.banned
    assert score.pair_mods == ((0, 1, 0.85),)
    assert score.payout == pytest.approx(payout)
    assert score.ev == pytest.approx(expected, rel=1e-9)


def test_flex_loss_tier_prices_the_largest_multipliers_times_the_pair_modifier():
    """One sure loss on a 5-pick Flex pays the 1-loss tier on the four largest pick
    multipliers, whichever pick lost, times the same-game pair modifier."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 1.0, 0.9, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 1.0, 1.1, "X/Y"),
        _leg("C", "AST", "Over", 5.5, 0.0, 1.2, "X/Y"),  # the loser holds the largest multiplier
        _leg("D", "STL", "Over", 1.5, 1.0, 0.8, "X/Y"),
        _leg("E", "PTS", "Over", 0.5, 1.0, 1.0, "Z/W"),
    ]
    mods = _mods([("Underdog", "NBA", "X/Y", "A|PTS|Over", "B|REB|Over", 0.85)])
    score = score_slip(legs, _corr([]), mods, platform="Underdog", bankroll=Decimal("1000"))

    one_loss_tier = payout_curve_for("Underdog", "pooled")[1][5][1]
    assert score.ev == pytest.approx(one_loss_tier * 1.2 * 1.1 * 0.9 * 0.85, rel=1e-3)


def test_mods_off_the_slips_game_or_platform_are_ignored():
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y"),
    ]
    corr = _corr([("X/Y", "A|PTS|Over", "B|REB|Over", 0.4)])
    mods = _mods(
        [
            ("Underdog", "NBA", "Z/W", "A|PTS|Over", "B|REB|Over", 0.0),
            ("Sleeper", "NBA", "X/Y", "A|PTS|Over", "B|REB|Over", 0.0),
        ]
    )
    score = score_slip(legs, corr, mods, platform="Underdog", bankroll=Decimal("1000"))
    clean = score_slip(legs, corr, _mods([]), platform="Underdog", bankroll=Decimal("1000"))
    assert score.pair_mods == ()
    assert score.payout == clean.payout
    assert score.ev == pytest.approx(clean.ev, rel=1e-9)


def test_banned_partners_marks_a_satellites_partner_in_its_own_game():
    """Only the platform's refusals in the leg's own game count — not a reprice, not the
    same key in another game, not the other platform."""
    focus = _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y")
    satellite = _leg("C", "AST", "Over", 5.5, 0.5, 1.0, "Z/W")
    mods = _mods(
        [
            ("Underdog", "NBA", "Z/W", "C|AST|Over", "D|STL|Over", 0.0),
            ("Underdog", "NBA", "Z/W", "C|AST|Over", "E|BLK|Over", 0.85),
            ("Underdog", "NBA", "X/Y", "C|AST|Over", "F|REB|Over", 0.0),
            ("Sleeper", "NBA", "Z/W", "C|AST|Over", "G|PTS|Over", 0.0),
        ]
    )
    assert banned_partners([focus, satellite], mods, platform="Underdog") == {
        "D|STL|Over": f"Underdog won't pair this with {leg_label(satellite)}"
    }


def test_slip_correlation_reads_each_offers_strongest_same_game_rho():
    """B pairs with the slip's A, D with both its legs, the larger counting; C's pair sits in
    another game's slice and its own game holds none; A is the slip's leg and A's rebounds its
    subject, which never share an entry, whatever their ρ."""
    legs = [build_leg(row) for row in (_OFFER_A, _OFFER_A | {"Player": "E", "Market": "BLK"})]
    offers = pd.DataFrame(
        [
            _OFFER_A,
            _OFFER_A | {"Market": "REB"},
            _OFFER_A | {"Player": "B", "Market": "REB"},
            _OFFER_A | {"Player": "C", "Market": "AST", "Game": "Z/W"},
            _OFFER_A | {"Player": "D", "Market": "STL"},
        ]
    )
    corr = _corr(
        [
            ("X/Y", "A|PTS|Over", "A|REB|Over", 0.9),
            ("X/Y", "A|PTS|Over", "B|REB|Over", 0.3),
            ("X/Y", "A|PTS|Over", "C|AST|Over", 0.5),
            ("X/Y", "A|PTS|Over", "D|STL|Over", -0.2),
            ("X/Y", "E|BLK|Over", "D|STL|Over", 0.1),
        ]
    )
    got = slip_correlation(offers, legs, corr)
    assert got.isna().tolist() == [True, True, False, True, False]
    assert got[[2, 4]].tolist() == [0.3, 0.1]


def test_astrolabe_payload_draws_the_fitted_numbers():
    """The win dials, the EV dial and the Kelly dial read the fit, not the claim."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.7, 1.0, "X/Y") | {"fit_prob": 0.6},
        _leg("B", "REB", "Over", 8.5, 0.65, 1.0, "X/Y") | {"fit_prob": 0.55},
    ]
    corr = _corr([("X/Y", "A|PTS|Over", "B|REB|Over", 0.4)])
    score = score_slip(legs, corr, _mods([]), platform="Underdog", bankroll=Decimal("1000"))

    payload = astrolabe_payload(score)

    assert payload == {
        "legs": 2,
        "play_type": "Power",
        "payout": pytest.approx(3.5),
        "payout_approximate": False,
        "win_corr": pytest.approx(score.joint_p),
        "win_indep": pytest.approx(0.6 * 0.55),
        "ev": pytest.approx(score.ev - 1),
        "kelly": pytest.approx((score.ev - 1) / (score.payout - 1)),
        "crowns": {"win": 0.50, "ev": 0.10, "ev_min": -0.15, "kelly": 0.03},
    }
    assert score.ev != pytest.approx(score.model_ev)


def test_astrolabe_payload_rests_on_an_unpriced_slip():
    """No fitted dials: the bare rest payload the builder sends below two legs."""
    legs = [
        _leg("A", "PTS", "Over", 20.5, 0.6, 1.0, "X/Y"),
        _leg("B", "REB", "Over", 8.5, 0.55, 1.0, "X/Y") | {"fit_prob": None},
    ]
    score = score_slip(legs, _corr([]), _mods([]), platform="Underdog", bankroll=Decimal("1000"))
    assert astrolabe_payload(score) == {"legs": 2}


def test_mixed_entry_prices_on_posted_prices_until_a_quote_is_entered():
    picks = [
        _leg("X", "match points", "Over", 44.5, 0.5, 1.85, "X/Y")
        | {
            "level": "game",
            "game_market": "total",
            "game_window": "full",
            "game_outcome": "over",
            "game_tie": "loss",
            "game_id": "123",
            "game_option_id": "game-over",
            "league": "NFL",
            "team": "X",
        },
        _leg("A", "receptions", "Over", 2.5, 0.6, 1.0, "X/Y")
        | {"team": "X", "league": "NFL", "game_id": "123"},
        _leg("B", "rushing yards", "Under", 24.5, 0.7, 1.0, "X/Y")
        | {"team": "Y", "league": "NFL", "game_id": "123"},
    ]
    corr = _corr([("X/Y", "X|match points|Over|game-over", "A|receptions|Over|2.5", 0.25)], "NFL")
    args = {"platform": "Underdog", "bankroll": Decimal("1000")}
    unquoted = score_slip(picks, corr, _mods([]), **args)
    assert unquoted.joint_p > 0.5 * 0.6 * 0.7
    # 3.5x for two picks on a tenth of the stake held and nine tenths through the line, cut by
    # what the line gains from rising with a pick beside it.
    uncut = 3.5 * (0.1 + 0.9 * 1.85)
    assert unquoted.payout == pytest.approx(uncut * 0.21 / unquoted.joint_p)
    assert unquoted.payout_approximate and unquoted.lockable
    assert astrolabe_payload(unquoted)["win_corr"] == unquoted.joint_p
    held = 0.1 / (0.1 + 0.9 * 1.85) * unquoted.payout
    lost = 0.6 * 0.7 - unquoted.joint_p
    assert unquoted.ev == pytest.approx(unquoted.joint_p * unquoted.payout + lost * held)

    quote = MixedQuote({("win", 0, 0): Decimal("6.1")})
    quoted = score_slip(picks, corr, _mods([]), mixed_quote=quote, **args)
    assert quoted.ev == pytest.approx(unquoted.joint_p * 6.1)
    assert quoted.quote.records()[0]["payout"] == "6.1"
    assert settled_quote_payout(quote.records(), "loss", 0, 0) == Decimal(0)

    other_game = [*picks[:2], picks[-1] | {"game_id": "124"}]
    assert score_slip(other_game, corr, _mods([]), **args).joint_p is None
    # Sleeper takes the same split over its own table, where two picks add nothing to their prices.
    priced_apart = [leg | {"boost": 1.85} for leg in other_game]
    sleeper = score_slip(priced_apart, corr, _mods([]), **(args | {"platform": "Sleeper"}))
    assert sleeper.payout == pytest.approx(1.85**2 * (0.1 + 0.9 * 1.85) * 0.21 / sleeper.joint_p)
    assert sleeper.ev is not None and sleeper.lockable


def test_the_implied_combo_payout_meets_the_apps_own_quotes():
    """Two slips read in the app: a 45.78c contract and its 2c fee beside two even props, and a
    1.79x moneyline beside picks shown at 1.62x and 2.33x, where an even pick shows 1.87x."""
    even = np.full(3, 0.5)
    contract = np.array([1 / (0.4578 + 0.02), 1.0, 1.0])
    props = posted_quote("Underdog", contract, 0, even, np.eye(3), 1.0)
    assert float(props.all_hit) == pytest.approx(6.91, rel=0.01)
    moneyline = np.array([1.79, 1.62 / 1.87, 2.33 / 1.87])
    priced = posted_quote("Underdog", moneyline, 0, even, np.eye(3), 1.0)
    assert float(priced.all_hit) == pytest.approx(6.50, rel=0.01)
