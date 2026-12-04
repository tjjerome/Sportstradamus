"""The EV fit: the weights it recovers, what its prior holds, and the price it gives."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from sportstradamus.blend import live_fit
from sportstradamus.helpers.io import read_parquet_safe


def _settled(
    rng,
    n,
    *,
    league="NHL",
    platform="Underdog",
    even=True,
    book_class="A",
    level="player",
    fallback_share=0.0,
    c=0.0,
    a1=0.0,
    w_book=0.0,
    w_model=0.0,
    w_fb=0.0,
    w_sim=None,
    dates=40,
    overround=0.08,
):
    """Settled offers whose Over hits with the chance the given coefficients imply.

    An offer that is not ``even`` books ``overround`` over its two sides. With ``w_sim`` None
    the simulation priced none of them.
    """
    if even:
        payout_over = payout_under = np.full(n, 1.83)
    else:
        payout_over = rng.uniform(1.35, 2.6, n)
        payout_under = 1 / (1 + overround - 1 / payout_over)
    fair = (1 / payout_over) / (1 / payout_over + 1 / payout_under)
    x0 = logit(fair)
    model_over = expit(x0 + rng.normal(0, 0.35, n))
    book_over = expit(x0 + rng.normal(0, 0.15, n)) if book_class == "A" else np.full(n, np.nan)
    sim_over = np.full(n, np.nan) if w_sim is None else expit(x0 + rng.normal(0, 0.35, n))
    fallback = rng.random(n) < fallback_share
    d_model = logit(model_over) - x0
    eta = x0 + c + a1 * x0 + np.where(fallback, w_fb, w_model) * d_model
    if book_class == "A":
        eta = eta + w_book * (logit(book_over) - x0)
    if w_sim is not None:
        eta = eta + w_sim * (logit(sim_over) - x0)
    over_hit = rng.random(n) < expit(eta)
    over = model_over >= 0.5
    return pd.DataFrame(
        {
            "League": league,
            "Platform": platform,
            "Market Level": level,
            "Date": (
                pd.Timestamp("2026-10-09") + pd.to_timedelta(rng.integers(0, dates, n), unit="D")
            ).strftime("%Y-%m-%d"),
            "Payout Over": payout_over,
            "Payout Under": payout_under,
            "Bet": np.where(over, "Over", "Under"),
            "Win Prob": np.where(over, model_over, 1 - model_over),
            "Model Version": np.where(fallback, "book_fallback", "v1"),
            "Book Prob": np.where(over, book_over, 1 - book_over),
            "Sim Prob": np.where(over, sim_over, 1 - sim_over),
            "Book Class": book_class,
            "Result": np.where(over_hit, "Over", "Under"),
        }
    )


def _stratum(table, league="NHL", kind="underdog_even", book_class="A", level="player"):
    row = table[
        (table["league"] == league)
        & (table["kind"] == kind)
        & (table["book_class"] == book_class)
        & (table["level"] == level)
    ]
    assert len(row) == 1
    return row.iloc[0]


def test_fit_recovers_the_weights_that_made_the_outcomes():
    rng = np.random.default_rng(0)
    offers = _settled(rng, 60_000, even=False, a1=0.25, w_book=0.8, w_model=0.3)

    row = _stratum(live_fit.fit(offers, prior_legs=1), kind="underdog_modified")

    for term, truth in (("a1", 0.25), ("w_book", 0.8), ("w_model", 0.3)):
        assert abs(row[term] - truth) < 4 * row[f"se_{term}"], term
        assert row[f"se_{term}"] < 0.08, term
    assert row["n_legs"] == 60_000
    assert row["n_dates"] == 40
    assert row["first_date"] == "2026-10-09"
    assert row["last_date"] == "2026-11-17"


def test_a_simulation_that_knows_something_earns_its_own_weight():
    rng = np.random.default_rng(50)
    truths = {"a1": 0.25, "w_book": 0.8, "w_model": 0.3, "w_sim": 0.5}
    offers = _settled(rng, 60_000, even=False, **truths)

    loose = _stratum(live_fit.fit(offers, prior_legs=1), kind="underdog_modified")
    held = _stratum(live_fit.fit(offers.iloc[:3_000]), kind="underdog_modified")

    for term, truth in truths.items():
        assert abs(loose[term] - truth) < 4 * loose[f"se_{term}"], term
    assert loose["w_sim"] > 0
    # The prior pulls each pillar's weight toward the app's price, the simulation's like the rest:
    # on fewer legs every one keeps less of what it earned.
    for term in ("w_book", "w_model", "w_sim"):
        assert 0 < held[term] < loose[term], term


def test_a_lean_in_the_outcomes_moves_no_price_its_sources_do_not():
    rng = np.random.default_rng(30)
    # Every Over hits less often than the app, the books and the model say, by one margin.
    offers = _settled(rng, 60_000, c=-0.3, w_book=0.8, w_model=0.3)
    table = live_fit.fit(offers, prior_legs=1)
    agreed = offers.iloc[[0, 1]].assign(
        Bet=["Over", "Under"], **{"Win Prob": 0.5, "Book Prob": 0.5}
    )

    scored = live_fit.score(agreed, table)

    # The fit has no level of its own: where the books and the model agree with the app, the
    # price is the app's, on either side.
    assert "c" not in table.columns
    np.testing.assert_allclose(scored["Fit Prob"], 0.5)


def test_fit_gives_withheld_cells_their_own_model_weight():
    rng = np.random.default_rng(1)
    offers = _settled(rng, 60_000, book_class="C", fallback_share=0.4, w_model=0.6, w_fb=-0.5)

    row = _stratum(live_fit.fit(offers, prior_legs=1), book_class="C")

    assert row["w_model"] == pytest.approx(0.6, abs=0.1)
    assert row["w_fb"] == pytest.approx(-0.5, abs=0.1)


def test_fit_leaves_out_a_term_its_rows_cannot_show():
    rng = np.random.default_rng(2)
    offers = _settled(rng, 2_000, book_class="C", w_model=0.5)

    row = _stratum(live_fit.fit(offers), book_class="C")

    # An even pick's fair price is one half on every row, no book priced the line, no cell was
    # withheld and no game simulated: the slope and those three weights have nothing to read.
    absent = ["a1", "w_book", "w_fb", "w_sim", "se_a1", "se_w_book", "se_w_fb", "se_w_sim"]
    assert row[absent].astype(float).isna().all()
    assert np.isfinite(row[["w_model", "se_w_model"]].astype(float)).all()
    assert np.array(row["cov"]).shape == (1,)


def test_fit_skips_a_stratum_under_the_floor():
    rng = np.random.default_rng(3)
    offers = pd.concat(
        [
            _settled(rng, live_fit.MIN_FIT_LEGS, league="NHL"),
            _settled(rng, live_fit.MIN_FIT_LEGS - 1, league="NBA"),
        ]
    )

    table = live_fit.fit(offers)

    assert table["league"].tolist() == ["NHL"]
    assert table.columns.tolist() == live_fit.FIT_COLS


def test_a_leg_no_model_priced_is_fitted_with_its_model_terms_at_zero():
    rng = np.random.default_rng(51)
    offers = _settled(rng, 6_000, w_book=0.8, w_model=0.3)
    unmodelled = offers.index < 2_000

    table = live_fit.fit(offers.assign(**{"Win Prob": offers["Win Prob"].mask(unmodelled)}))

    assert _stratum(table)["n_legs"] == 6_000
    # An even pick's fair price is one half: a model that said one half disagreed with the app
    # by nothing, as a leg no model priced does.
    at_the_apps_price = offers.assign(**{"Win Prob": offers["Win Prob"].mask(unmodelled, 0.5)})
    pd.testing.assert_frame_equal(table, live_fit.fit(at_the_apps_price))


def test_fit_holds_each_market_level_apart():
    rng = np.random.default_rng(52)
    player = _settled(rng, 20_000, book_class="C", w_model=0.5)
    game = _settled(rng, 2_000, book_class="C", level="game", w_model=-0.5)

    table = live_fit.fit(pd.concat([player, game], ignore_index=True), prior_legs=1)

    row = _stratum(table, book_class="C", level="game")
    assert row["n_legs"] == 2_000
    assert row["w_model"] < 0
    # A game's legs move no weight of the players' fit.
    pd.testing.assert_frame_equal(
        table[table["level"] == "player"].reset_index(drop=True), live_fit.fit(player, prior_legs=1)
    )


def _lone(rng, n, *, w_model=0.0, overround=live_fit.LONE_SIDE_OVERROUND["Sleeper"]):
    """Settled lone Sleeper Overs that hit at the chance their price less ``overround`` implies."""
    payout = rng.uniform(1.1, 1.9, n)
    x0 = logit(1 / payout / (1 + overround))
    model_over = expit(x0 + rng.normal(0, 0.35, n))
    over_hit = rng.random(n) < expit(x0 + w_model * (logit(model_over) - x0))
    return pd.DataFrame(
        {
            "League": "NHL",
            "Platform": "Sleeper",
            "Market Level": "player",
            "Date": (
                pd.Timestamp("2026-10-09") + pd.to_timedelta(rng.integers(0, 40, n), unit="D")
            ).strftime("%Y-%m-%d"),
            "Payout Over": payout,
            "Payout Under": 0.0,
            "Bet": "Over",
            "Win Prob": model_over,
            "Model Version": "v1",
            "Book Prob": np.nan,
            "Sim Prob": np.nan,
            "Book Class": "C",
            "Result": np.where(over_hit, "Over", "Under"),
        }
    )


def test_fit_reads_a_lone_side_at_its_price_less_the_stored_overround():
    rng = np.random.default_rng(40)
    offers = _lone(rng, 60_000, w_model=0.5)

    row = _stratum(live_fit.fit(offers, prior_legs=1), kind="sleeper_lone", book_class="C")

    assert row["n_legs"] == 60_000
    assert abs(row["w_model"] - 0.5) < 4 * row["se_w_model"]
    # No two-sided offer sits beside them, so the stored overround comes off. The legs hit at
    # the price less it, so no slope is left to find.
    assert abs(row["a1"]) < 4 * row["se_a1"]
    assert row["se_a1"] < 0.05


def test_fit_takes_the_overround_of_the_apps_two_sided_offers_off_a_lone_side():
    rng = np.random.default_rng(42)
    # Sleeper books 4 % on its two-sided offers here, and its lone sides hit at their price
    # less 4 %.
    two_sided = _settled(rng, 2_000, platform="Sleeper", even=False, book_class="C", overround=0.04)
    offers = pd.concat([two_sided, _lone(rng, 60_000, overround=0.04)], ignore_index=True)

    row = _stratum(live_fit.fit(offers, prior_legs=1), kind="sleeper_lone", book_class="C")

    assert abs(row["a1"]) < 4 * row["se_a1"]
    assert row["se_a1"] < 0.05


def test_fit_holds_lone_sides_apart_from_the_apps_two_sided_offers():
    rng = np.random.default_rng(4)
    two_sided = _settled(rng, 1_200, platform="Sleeper", even=False, book_class="C", w_model=0.5)
    offers = pd.concat([two_sided, _lone(rng, 800, w_model=-0.5)], ignore_index=True)

    table = live_fit.fit(offers)

    assert _stratum(table, kind="sleeper_lone", book_class="C")["n_legs"] == 800
    # The lone sides move no weight of the two-sided fit.
    pd.testing.assert_frame_equal(
        table[table["kind"] == "sleeper"].reset_index(drop=True), live_fit.fit(two_sided)
    )


def test_the_prior_holds_a_small_sample_at_the_apps_price():
    rng = np.random.default_rng(5)
    offers = _settled(rng, 500, book_class="C", w_model=1.0)

    loose = _stratum(live_fit.fit(offers, prior_legs=1), book_class="C")
    held = _stratum(live_fit.fit(offers), book_class="C")

    assert loose["w_model"] > 0.5
    assert abs(held["w_model"]) < 0.25 * loose["w_model"]


def test_the_prior_holds_a_term_by_the_legs_that_carry_it():
    rng = np.random.default_rng(10)
    offers = _settled(rng, 12_000, book_class="C", fallback_share=0.04, w_fb=1.0)

    row = _stratum(live_fit.fit(offers), book_class="C")

    # About 480 withheld legs carry the term, against a prior worth 4,000 of them, so the
    # weight stays near a tenth of the truth. Scaled over all 12,000 legs the prior would let
    # those 480 move it to about three quarters.
    assert (offers["Model Version"] == "book_fallback").sum() < 600
    assert 0 < row["w_fb"] < 0.35


def _later(offers: pd.DataFrame, days: int) -> pd.DataFrame:
    moved = pd.to_datetime(offers["Date"]) + pd.Timedelta(days=days)
    return offers.assign(Date=moved.dt.strftime("%Y-%m-%d"))


def test_an_apps_pick_kinds_share_their_weights():
    rng = np.random.default_rng(11)
    offers = pd.concat(
        [
            _settled(rng, 30_000, w_book=0.8, w_model=0.3),
            _settled(rng, 30_000, even=False, a1=0.25, w_book=0.8, w_model=0.3),
        ],
        ignore_index=True,
    )

    table = live_fit.fit(offers, prior_legs=1)
    even, modified = _stratum(table), _stratum(table, kind="underdog_modified")

    assert np.isnan(even["a1"])
    assert modified["a1"] == pytest.approx(0.25, abs=0.1)
    for term, truth in (("w_book", 0.8), ("w_model", 0.3)):
        assert even[term] == modified[term]
        assert even[term] == pytest.approx(truth, abs=4 * even[f"se_{term}"])
    assert even["n_legs"] == modified["n_legs"] == 30_000


def test_each_app_fits_its_own_weights():
    rng = np.random.default_rng(12)
    offers = pd.concat(
        [
            _settled(rng, 20_000, book_class="C", w_model=0.6),
            _settled(rng, 20_000, platform="Sleeper", even=False, book_class="C", w_model=-0.2),
        ],
        ignore_index=True,
    )

    table = live_fit.fit(offers, prior_legs=1)

    assert _stratum(table, book_class="C")["w_model"] == pytest.approx(0.6, abs=0.1)
    assert _stratum(table, kind="sleeper", book_class="C")["w_model"] == pytest.approx(
        -0.2, abs=0.1
    )


def test_a_thin_pick_kind_is_priced_with_its_apps_weights():
    rng = np.random.default_rng(17)
    thin = live_fit.MIN_FIT_LEGS // 4
    offers = pd.concat(
        [
            _settled(rng, 20_000, book_class="C", w_model=0.6),
            _settled(rng, thin, even=False, book_class="C", w_model=0.6),
            _settled(rng, thin, platform="Sleeper", even=False, book_class="C", w_model=0.6),
        ],
        ignore_index=True,
    )

    table = live_fit.fit(offers, prior_legs=1)
    modified = _stratum(table, kind="underdog_modified", book_class="C")

    assert modified["n_legs"] == thin
    assert modified["w_model"] == _stratum(table, book_class="C")["w_model"]
    assert modified["w_model"] == pytest.approx(0.6, abs=0.1)
    # Sleeper's few legs are another app's: they borrow nothing and stay under the floor.
    assert "sleeper" not in table["kind"].tolist()


def _improved_two_weeks_in(rng, *, per_day: int) -> tuple[pd.DataFrame, dict]:
    """Class C legs whose model weight steps from 0 to 1 two weeks before the last date."""
    before = _settled(rng, 40 * per_day, book_class="C", w_model=0.0, dates=40)
    after = _later(_settled(rng, 14 * per_day, book_class="C", w_model=1.0, dates=14), 40)
    change = {"league": "NHL", "date": after["Date"].min(), "note": "a better model"}
    return pd.concat([before, after], ignore_index=True), change


def test_a_registered_change_earns_the_model_weight_from_its_date():
    offers, change = _improved_two_weeks_in(np.random.default_rng(13), per_day=4_000)

    plain = _stratum(live_fit.fit(offers), book_class="C")
    earned = _stratum(live_fit.fit(offers, changes=[change]), book_class="C")

    # Unregistered, the two better weeks are averaged into the window.
    assert plain["w_model"] < 0.35
    assert np.isnan(plain["w_model_change"])
    assert np.isnan(plain["se_w_model_change"])
    # Registered, the legs before the date keep the old weight near where it was and the legs
    # from it earn the new one: two weeks in, the weight a leg is priced with shows four fifths
    # of the step.
    assert earned["w_model"] == pytest.approx(0.8, abs=0.08)
    assert earned["w_model_change"] > 0.6
    assert earned["w_model"] - earned["w_model_change"] < 0.15
    assert earned["se_w_model_change"] > 0


def test_a_change_is_held_by_an_eighth_of_four_weeks_of_served_legs():
    rng = np.random.default_rng(14)
    offers, change = _improved_two_weeks_in(rng, per_day=4_000)
    # Four times the legs on every date before the change's last four weeks leave the prior,
    # and so the share earned, where it was.
    older = _settled(rng, 120_000, book_class="C", w_model=0.0, dates=20)

    earned = _stratum(live_fit.fit(offers, changes=[change]), book_class="C")
    with_older = _stratum(
        live_fit.fit(pd.concat([offers, older], ignore_index=True), changes=[change]),
        book_class="C",
    )

    assert with_older["w_model_change"] == pytest.approx(earned["w_model_change"], abs=0.03)


def test_a_change_is_held_by_the_served_legs_own_last_four_weeks():
    rng = np.random.default_rng(19)
    offers, change = _improved_two_weeks_in(rng, per_day=4_000)
    # Every cell withheld from the day after the last served leg, for five weeks.
    withheld = _later(_settled(rng, 35_000, book_class="C", fallback_share=1.0, dates=35), 54)

    earned = _stratum(live_fit.fit(offers, changes=[change]), book_class="C")
    then_withheld = _stratum(
        live_fit.fit(pd.concat([offers, withheld], ignore_index=True), changes=[change]),
        book_class="C",
    )

    assert then_withheld["w_model_change"] == pytest.approx(earned["w_model_change"], abs=0.03)


def test_a_change_is_earned_in_its_own_league_only():
    rng = np.random.default_rng(15)
    offers, change = _improved_two_weeks_in(rng, per_day=1_000)
    other, _ = _improved_two_weeks_in(rng, per_day=1_000)
    both = pd.concat([offers, other.assign(League="NBA")], ignore_index=True)

    table = live_fit.fit(both, changes=[change])
    plain = live_fit.fit(both)

    assert _stratum(table, book_class="C")["w_model_change"] > 0.5
    nba = _stratum(table, league="NBA", book_class="C")
    assert np.isnan(nba["w_model_change"])
    assert nba["w_model"] == _stratum(plain, league="NBA", book_class="C")["w_model"]


@pytest.mark.parametrize("date", ["2026-10-09", "2027-01-01"])
def test_a_change_with_no_served_leg_on_one_side_of_its_date_is_not_fitted(date):
    offers, _ = _improved_two_weeks_in(np.random.default_rng(16), per_day=500)

    table = live_fit.fit(offers, changes=[{"league": "NHL", "date": date, "note": ""}])

    pd.testing.assert_frame_equal(table, live_fit.fit(offers))


def test_a_change_leaves_a_group_with_no_served_leg_as_it_was():
    # Every leg withheld: the change has no served leg to price, or to count its prior from.
    withheld = _settled(
        np.random.default_rng(20), 20_000, book_class="C", fallback_share=1.0, w_fb=0.4
    )
    change = {"league": "NHL", "date": "2026-10-29", "note": ""}

    table = live_fit.fit(withheld, changes=[change])

    pd.testing.assert_frame_equal(table, live_fit.fit(withheld))


def test_a_registered_change_widens_the_bound_on_the_model_weight():
    offers, change = _improved_two_weeks_in(np.random.default_rng(18), per_day=1_000)

    plain = _stratum(live_fit.fit(offers), book_class="C")
    earned = _stratum(live_fit.fit(offers, changes=[change]), book_class="C")

    # Class C even picks fit the model weight alone: a covariance of one term.
    assert earned["cov"][0] > plain["cov"][0]
    assert len(earned["cov"]) == len(plain["cov"]) == 1


def test_score_with_no_fit_is_the_apps_fair_price():
    offers = pd.DataFrame(
        {
            "League": "NHL",
            "Platform": ["Underdog", "Underdog", "Sleeper"],
            "Market Level": "player",
            "Payout Over": [1.83, 1.50, 2.00],
            "Payout Under": [1.83, 2.40, 1.60],
            "Bet": ["Over", "Under", "Over"],
            "Win Prob": [0.62, 0.55, 0.58],
            "Model Version": "v1",
            "Book Prob": np.nan,
            "Sim Prob": np.nan,
            "Book Class": "C",
        }
    )

    scored = live_fit.score(offers, pd.DataFrame(columns=live_fit.FIT_COLS))

    fair_over = np.array([0.5, (1 / 1.5) / (1 / 1.5 + 1 / 2.4), (1 / 2.0) / (1 / 2.0 + 1 / 1.6)])
    fair = np.array([fair_over[0], 1 - fair_over[1], fair_over[2]])
    np.testing.assert_allclose(scored["Fit Prob"], fair)
    np.testing.assert_allclose(scored["Fit Prob Low"], fair)
    np.testing.assert_allclose(scored["EV"], fair * np.array([1.83, 2.40, 2.00]))
    assert (scored["EV"] < 1).all()
    assert scored.index.equals(offers.index)


def test_score_prices_the_side_the_model_took():
    rng = np.random.default_rng(6)
    offers = _settled(rng, 30_000, w_book=0.9, w_model=0.2)
    table = live_fit.fit(offers, prior_legs=1)
    row = _stratum(table)
    leg = offers.iloc[[0, 1]].assign(
        Bet=["Over", "Under"], **{"Win Prob": [0.60, 0.60], "Book Prob": [0.56, 0.56]}
    )

    scored = live_fit.score(leg, table)

    eta_over = row["w_book"] * logit(0.56) + row["w_model"] * logit(0.60)
    eta_under = row["w_book"] * logit(0.44) + row["w_model"] * logit(0.40)
    np.testing.assert_allclose(scored["Fit Prob"], [expit(eta_over), expit(-eta_under)])
    np.testing.assert_allclose(scored["EV"], scored["Fit Prob"] * 1.83)
    assert (scored["Fit Prob Low"] < scored["Fit Prob"]).all()
    # The bound is the same distance below the point on the logit scale for either side.
    drop = logit(scored["Fit Prob"]) - logit(scored["Fit Prob Low"])
    assert drop.iat[0] > 0
    cov = np.array(row["cov"]).reshape(2, 2)
    x = np.array([logit(0.56), logit(0.60)])
    assert drop.iat[0] == pytest.approx(live_fit.LOWER_BOUND_Z * np.sqrt(x @ cov @ x))


def test_strata_pairs_each_fitted_row_with_the_offers_in_it():
    offers = _settled(np.random.default_rng(3), 4).assign(
        League=["NHL", "NHL", "NBA", "NHL"],
        **{"Market Level": ["player", "game", "player", "player"]},
    )
    # Written before market levels existed, so every row is a player's; WNBA prices no offer.
    table = pd.DataFrame(
        {
            "league": ["NHL", "NBA", "WNBA"],
            "kind": "underdog_even",
            "book_class": "A",
            "w_sim": [0.3, 0.1, 0.2],
        }
    )

    strata = [
        (mask.tolist(), fitted.league, fitted.level, fitted.w_sim, np.isnan(fitted.w_book))
        for mask, fitted in live_fit.strata(offers, table)
    ]

    assert strata == [
        ([True, False, False, True], "NHL", "player", 0.3, True),
        ([False, False, True, False], "NBA", "player", 0.1, True),
    ]


def test_a_market_level_with_no_fit_prices_at_the_apps_price():
    rng = np.random.default_rng(54)
    table = live_fit.fit(_settled(rng, 30_000, w_book=0.9, w_model=0.2), prior_legs=1)
    row = _stratum(table)
    # One league, kind and class: a player's leg, then a game's, which no row of the table fits.
    legs = _settled(rng, 2).assign(
        **{"Bet": "Over", "Win Prob": 0.60, "Book Prob": 0.56, "Market Level": ["player", "game"]}
    )

    scored = live_fit.score(legs, table)

    fitted = expit(row["w_book"] * logit(0.56) + row["w_model"] * logit(0.60))
    np.testing.assert_allclose(scored["Fit Prob"], [fitted, 0.5])
    assert scored["Fit Prob Low"].iat[0] < fitted
    assert scored["Fit Prob Low"].iat[1] == pytest.approx(0.5)


def _lone_offers(**fields) -> pd.DataFrame:
    """Three offers with one side posted: an Underdog Over, a Sleeper Over and a Sleeper Under."""
    return pd.DataFrame(
        {
            "League": "NHL",
            "Platform": ["Underdog", "Sleeper", "Sleeper"],
            "Market Level": "player",
            "Payout Over": [1.25, 1.40, 0.0],
            "Payout Under": [0.0, 0.0, 1.60],
            "Bet": ["Over", "Over", "Under"],
            "Win Prob": [0.70, 0.66, 0.60],
            "Model Version": "v1",
            "Book Prob": np.nan,
            "Sim Prob": np.nan,
            "Book Class": "C",
        }
        | fields
    )


def _two_sided_offers(**fields) -> pd.DataFrame:
    """Two-sided NHL offers: two of Sleeper's, a modified payout of Underdog's and its even pick."""
    return pd.DataFrame(
        {
            "League": "NHL",
            "Platform": ["Sleeper", "Sleeper", "Underdog", "Underdog"],
            "Market Level": "player",
            "Payout Over": [2.0, 1.6, 1.5, 1.83],
            "Payout Under": [1.6, 2.5, 2.4, 1.83],
            "Bet": "Over",
            "Win Prob": 0.55,
            "Model Version": "v1",
            "Book Prob": np.nan,
            "Sim Prob": np.nan,
            "Book Class": "C",
        }
        | fields
    )


def test_score_takes_the_overround_of_the_apps_two_sided_offers_off_a_lone_side():
    offers = pd.concat([_lone_offers(), _two_sided_offers()], ignore_index=True)

    scored = live_fit.score(offers, pd.DataFrame(columns=live_fit.FIT_COLS)).iloc[:3]

    # Sleeper's two offers book 12.5 % and 2.5 %. Underdog's even pick sets nothing: its lone
    # sides are modified payouts.
    booked = 1 + np.array([1 / 1.5 + 1 / 2.4 - 1, 0.075, 0.075])
    np.testing.assert_allclose(scored["Fit Prob"], 1 / np.array([1.25, 1.40, 1.60]) / booked)
    np.testing.assert_allclose(scored["EV"], 1 / booked)


def test_a_lone_side_reads_the_overround_of_its_own_league():
    lone = _lone_offers().iloc[[1, 1]].assign(League=["NBA", "NHL"])
    # The NBA's one two-sided Sleeper offer books nothing; the NHL has none at hand.
    posted = _two_sided_offers(League="NBA").iloc[[0]].assign(**{"Payout Under": 2.0})
    offers = pd.concat([lone, posted], ignore_index=True)

    scored = live_fit.score(offers, pd.DataFrame(columns=live_fit.FIT_COLS)).iloc[:2]

    np.testing.assert_allclose(
        scored["EV"], [1.0, 1 / (1 + live_fit.LONE_SIDE_OVERROUND["Sleeper"])]
    )


def test_score_with_no_fit_prices_a_lone_side_less_the_stored_overround():
    # No two-sided offer is at hand, so each app's stored overround comes off.
    offers = _lone_offers()

    scored = live_fit.score(offers, pd.DataFrame(columns=live_fit.FIT_COLS))

    booked = 1 + np.array([live_fit.LONE_SIDE_OVERROUND[app] for app in offers["Platform"]])
    np.testing.assert_allclose(scored["Fit Prob"], 1 / np.array([1.25, 1.40, 1.60]) / booked)
    np.testing.assert_allclose(scored["Fit Prob Low"], scored["Fit Prob"])
    # Every lone side of an app returns the same before a fit: one over what the app books.
    np.testing.assert_allclose(scored["EV"], 1 / booked)


def test_score_prices_a_lone_side_with_its_own_fit():
    rng = np.random.default_rng(41)
    settled = pd.concat(
        [
            _settled(rng, 2_000, platform="Sleeper", even=False, book_class="C"),
            _lone(rng, 30_000, w_model=0.5),
        ]
    )
    table = live_fit.fit(settled, prior_legs=1)
    row = _stratum(table, kind="sleeper_lone", book_class="C")
    offers = _lone_offers().iloc[[1]]

    scored = live_fit.score(offers, table)

    # Scored alone, the offer has the stored overround taken off.
    x0 = logit(1 / 1.40 / (1 + live_fit.LONE_SIDE_OVERROUND["Sleeper"]))
    eta = x0 + row["a1"] * x0 + row["w_model"] * (logit(0.66) - x0)
    np.testing.assert_allclose(scored["Fit Prob"], expit(eta))
    np.testing.assert_allclose(scored["EV"], expit(eta) * 1.40)
    assert (scored["Fit Prob Low"] < scored["Fit Prob"]).all()


def test_score_gives_no_price_to_a_side_that_is_not_posted():
    # The model took the side the app does not post, then an offer with neither side posted.
    offers = _lone_offers(Bet=["Under", "Under", "Over"]).assign(
        **{"Payout Under": [0.0, 0.0, 0.0], "Payout Over": [1.25, 1.40, 0.0]}
    )

    scored = live_fit.score(offers, pd.DataFrame(columns=live_fit.FIT_COLS))

    assert scored[["Fit Prob", "Fit Prob Low", "EV"]].isna().all(axis=None)


def test_score_reads_the_table_as_parquet_stores_it(tmp_path):
    rng = np.random.default_rng(9)
    offers = _settled(rng, 3_000, w_book=0.8, w_model=0.3)
    table = live_fit.fit(offers)
    table.to_parquet(tmp_path / "live_fit.parquet")

    stored = pd.read_parquet(tmp_path / "live_fit.parquet")

    assert _stratum(table)["w_book"] != 0
    pd.testing.assert_frame_equal(live_fit.score(offers, stored), live_fit.score(offers, table))


def test_score_reads_a_table_fitted_before_market_levels_and_the_simulation(tmp_path):
    rng = np.random.default_rng(31)
    offers = _settled(rng, 3_000, w_book=0.8, w_model=0.3)
    table = live_fit.fit(offers)
    # The table as the nightly job wrote it before either existed: every row a player's.
    table.drop(columns=["level", "w_sim", "se_w_sim"]).to_parquet(tmp_path / "live_fit.parquet")

    stored = pd.read_parquet(tmp_path / "live_fit.parquet")

    assert table["level"].eq("player").all()
    assert table["w_sim"].isna().all()
    assert _stratum(table)["w_book"] != 0
    pd.testing.assert_frame_equal(live_fit.score(offers, stored), live_fit.score(offers, table))


def test_score_before_the_first_table_is_the_apps_fair_price(tmp_path):
    rng = np.random.default_rng(10)
    offers = _settled(rng, 50)

    scored = live_fit.score(offers, read_parquet_safe(tmp_path / "live_fit.parquet"))

    np.testing.assert_allclose(scored["Fit Prob"], 0.5)
    np.testing.assert_allclose(scored["Fit Prob Low"], 0.5)


def test_walk_forward_scores_a_date_from_earlier_dates_only():
    rng = np.random.default_rng(8)
    offers = _settled(rng, 8_000, book_class="C", w_model=0.8, dates=20).sort_values("Date")
    dates = np.sort(offers["Date"].unique())
    flipped = offers.copy()
    last = flipped["Date"] == dates[-1]
    flipped.loc[last, "Result"] = np.where(flipped.loc[last, "Result"] == "Over", "Under", "Over")

    walked = live_fit.walk_forward(offers)
    walked_flipped = live_fit.walk_forward(flipped)

    assert sorted(walked["Date"].unique()) == list(dates[live_fit.MIN_TRAIN_DATES :])
    pd.testing.assert_frame_equal(
        walked[["Fit Prob", "Fit Prob Low", "EV"]],
        walked_flipped[["Fit Prob", "Fit Prob Low", "EV"]],
    )
    # A fit that had read the date it scores would lean every leg toward its own outcome.
    first = walked[walked["Date"] == dates[live_fit.MIN_TRAIN_DATES]]
    alone = live_fit.score(
        first, live_fit.fit(offers[offers["Date"] < dates[live_fit.MIN_TRAIN_DATES]])
    )
    np.testing.assert_allclose(first["Fit Prob"], alone["Fit Prob"])


def test_walk_forward_trains_on_the_trailing_window_only():
    rng = np.random.default_rng(9)
    recent = _settled(rng, 6_000, book_class="C", w_model=0.0, dates=20)
    recent["Date"] = (
        pd.to_datetime(recent["Date"]) + pd.Timedelta(days=live_fit.FIT_WINDOW_DAYS + 30)
    ).dt.strftime("%Y-%m-%d")
    old = _settled(rng, 60_000, book_class="C", w_model=1.5, dates=14)

    walked = live_fit.walk_forward(pd.concat([old, recent], ignore_index=True))

    last_date = walked["Date"].max()
    last = walked[walked["Date"] == last_date]
    in_window = recent[recent["Date"] < last_date]
    expected = live_fit.score(last, live_fit.fit(in_window))
    np.testing.assert_allclose(last["Fit Prob"], expected["Fit Prob"])


def _priced(**fields) -> dict:
    """One settled offer the fit priced: an Underdog even pick the model took Over, and won."""
    return {
        "League": "NHL",
        "Platform": "Underdog",
        "Market Level": "player",
        "Date": "2026-11-01",
        "Payout Over": 1.83,
        "Payout Under": 1.83,
        "Bet": "Over",
        "Win Prob": 0.6,
        "Model Version": "v1",
        "Book Prob": np.nan,
        "Sim Prob": np.nan,
        "Book Class": "C",
        "Result": "Over",
        "Fit Prob": 0.56,
        "Fit Prob Low": 0.53,
        "EV": 0.56 * 1.83,
    } | fields


def test_fit_gain_is_the_apps_log_loss_less_the_fits_on_the_overs_outcome():
    modified = {"Payout Over": 1.5, "Payout Under": 2.4}
    fair_over = (1 / 1.5) / (1 / 1.5 + 1 / 2.4)
    offers = pd.DataFrame(
        [
            _priced(),  # the Over hit: the fit said .56, the app one half
            _priced(Bet="Under", Date="2026-11-02"),  # the fit said .56 Under, so .44 Over
            _priced(Result="Under", Date="2026-11-02"),
            _priced(**modified, **{"Fit Prob": 0.65}),
            # An Under that hit at a modified price: the fit said .56, the app its fair Under.
            _priced(League="NBA", Platform="Sleeper", Bet="Under", Result="Under", **modified),
        ]
    )

    table = live_fit.fit_gain(offers, np.random.default_rng(0))

    assert table.columns.tolist() == live_fit.GAIN_COLS
    gain = table.set_index(["league", "kind"])
    even = [np.log(0.56 / 0.5), np.log(0.44 / 0.5), np.log(0.44 / 0.5)]
    modified_gain = np.log(0.65 / fair_over)
    sleeper_gain = np.log(0.56 / (1 - fair_over))
    assert gain.at[("NHL", "underdog_even"), "gain"] == pytest.approx(np.mean(even))
    assert gain.at[("NHL", "underdog_modified"), "gain"] == pytest.approx(modified_gain)
    assert gain.at[("NBA", "sleeper"), "gain"] == pytest.approx(sleeper_gain)
    assert gain.at[("all", "all"), "gain"] == pytest.approx(
        np.mean([*even, modified_gain, sleeper_gain])
    )
    assert gain["n_legs"].to_dict() == {
        ("NBA", "sleeper"): 1,
        ("NHL", "underdog_even"): 3,
        ("NHL", "underdog_modified"): 1,
        ("all", "all"): 5,
    }
    assert gain.at[("NHL", "underdog_even"), "n_dates"] == 2
    assert gain.at[("all", "all"), "n_dates"] == 2


def test_fit_gain_leaves_out_an_offer_the_fit_did_not_price():
    unpriced = {"Fit Prob": np.nan, "Fit Prob Low": np.nan, "EV": np.nan}
    offers = pd.DataFrame(
        [
            _priced(),
            _priced(Date="2026-11-02", **unpriced),  # scored before the fit
            # A lone side scored before lone sides had a price.
            _priced(Date="2026-11-03", **unpriced, **{"Payout Under": 0.0}),
        ]
    )

    (row,) = live_fit.fit_gain(offers, np.random.default_rng(0)).to_dict("records")[-1:]

    assert (row["league"], row["n_legs"], row["n_dates"]) == ("all", 1, 1)
    assert row["gain"] == pytest.approx(np.log(0.56 / 0.5))


def test_fit_gain_bounds_resample_whole_game_dates():
    rng = np.random.default_rng(11)
    chances = rng.uniform(0.4, 0.6, 60)
    one_date = pd.DataFrame([_priced(**{"Fit Prob": chance}) for chance in chances])
    spread = one_date.assign(Date=[f"2026-11-{1 + leg % 20:02d}" for leg in range(60)])

    alone = live_fit.fit_gain(one_date, np.random.default_rng(0)).iloc[-1]
    across = live_fit.fit_gain(spread, np.random.default_rng(0)).iloc[-1]

    # One date is one cluster, so every resample is the sample; legs drawn one by one would vary.
    assert alone["gain_lo"] == alone["gain_hi"] == pytest.approx(alone["gain"])
    assert across["gain"] == pytest.approx(alone["gain"])
    assert across["gain_lo"] < across["gain"] < across["gain_hi"]


def test_fit_gain_credits_a_walk_forward_whose_model_knows_more_than_the_app():
    rng = np.random.default_rng(12)
    offers = _settled(rng, 20_000, book_class="C", w_model=0.8, dates=30)
    walked = live_fit.walk_forward(offers)

    (row,) = live_fit.fit_gain(walked, np.random.default_rng(0)).to_dict("records")[-1:]

    assert (row["n_legs"], row["n_dates"]) == (len(walked), 30 - live_fit.MIN_TRAIN_DATES)
    assert row["gain_lo"] > 0


def test_ev_bands_set_what_the_fit_said_beside_what_the_models_side_paid():
    under_at_2_4 = {"Bet": "Under", "Payout Over": 1.5, "Payout Under": 2.4}
    offers = pd.DataFrame(
        [
            _priced(EV=0.85),
            _priced(EV=0.90, Result="Under"),  # a band holds its lower edge
            _priced(EV=0.92, Result="Under", **under_at_2_4),  # the Under hit, at its own payout
            _priced(EV=0.97),
            _priced(EV=1.00),
            _priced(EV=1.30, Result="Under"),
            _priced(EV=np.nan),  # the fit gave it no price
        ]
    )

    table = live_fit.ev_bands(offers, np.random.default_rng(0))

    assert table.columns.tolist() == live_fit.BAND_COLS
    assert table["band"].tolist() == [
        "[0.0, 0.9)",
        "[0.9, 0.94)",
        "[0.94, 0.97)",
        "[0.97, 1.0)",
        "[1.0, inf)",
    ]
    assert table["n_legs"].tolist() == [1, 2, 0, 1, 2]
    np.testing.assert_allclose(table["says"], [0.85, 0.91, np.nan, 0.97, 1.15])
    np.testing.assert_allclose(table["paid"], [1.83, 1.2, np.nan, 1.83, 0.915])
    assert table.loc[2, ["paid_lo", "paid_hi"]].isna().all()


def test_ev_bands_bounds_resample_whole_game_dates():
    rng = np.random.default_rng(13)
    results = rng.choice(["Over", "Under"], 60)
    one_date = pd.DataFrame([_priced(EV=0.95, Result=result) for result in results])
    spread = one_date.assign(Date=[f"2026-11-{1 + leg % 20:02d}" for leg in range(60)])

    alone = live_fit.ev_bands(one_date, np.random.default_rng(0)).set_index("band")
    across = live_fit.ev_bands(spread, np.random.default_rng(0)).set_index("band")

    band = "[0.94, 0.97)"
    assert alone.at[band, "paid_lo"] == alone.at[band, "paid_hi"] == alone.at[band, "paid"]
    assert across.at[band, "paid_lo"] < across.at[band, "paid"] < across.at[band, "paid_hi"]


def test_pick_kind_names_the_payout_structure_an_offer_competes_in():
    offers = pd.DataFrame(
        {
            "Platform": ["Underdog", "Underdog", "Sleeper", "Underdog", "Sleeper"],
            "Payout Over": [1.83, 1.5, 1.8, 1.25, 1.4],
            "Payout Under": [1.83, 2.4, 1.8, 0.0, 0.0],
        }
    )

    # A lone side is a modified payout on Underdog and Sleeper's one kind on Sleeper.
    assert live_fit.pick_kind(offers).tolist() == [
        "underdog_even",
        "underdog_modified",
        "sleeper",
        "underdog_modified",
        "sleeper",
    ]


def test_picks_give_each_platforms_slate_its_own_places():
    # One league's game date. Underdog posts three teams, so its lowest EV still holds a place;
    # Sleeper posts one, so its second-highest does not.
    offers = pd.DataFrame(
        {
            "League": "NHL",
            "Date": "2026-11-20",
            "Platform": ["Underdog"] * 3 + ["Sleeper"] * 2,
            "Team": ["BOS", "NYR", "TOR", "BOS", "BOS"],
            "Player": list("ABCDE"),
            "Payout Over": 1.83,
            "Payout Under": 1.83,
            "EV": [0.90, 0.91, 0.92, 0.95, 0.94],
        }
    )

    assert live_fit.picks(offers).tolist() == [True, True, True, True, False]


def test_a_player_may_hold_a_pick_in_each_pick_kind():
    # A two-team Underdog slate. Player A is posted as an even pick and at a modified payout:
    # the two compete in their own kinds, so the lower of them is a pick as well.
    offers = pd.DataFrame(
        {
            "League": "NHL",
            "Date": "2026-11-20",
            "Platform": "Underdog",
            "Team": ["BOS", "BOS", "NYR"],
            "Player": ["A", "A", "B"],
            "Payout Over": [1.83, 1.5, 1.83],
            "Payout Under": [1.83, 2.4, 1.83],
            "EV": [0.92, 0.90, 0.91],
        }
    )

    assert live_fit.picks(offers).tolist() == [True, True, True]


def test_a_lone_side_competes_for_its_apps_places():
    # A one-team Sleeper slate has one place. The lone side holds the higher EV and takes it:
    # lone sides compete for their app's places, and places of their own cost the picks return
    # walk-forward (docs/handoffs/profit-engine.md 5.1).
    offers = pd.DataFrame(
        {
            "League": "NHL",
            "Date": "2026-11-20",
            "Platform": "Sleeper",
            "Team": "BOS",
            "Player": ["A", "B"],
            "Payout Over": [1.25, 1.8],
            "Payout Under": [0.0, 1.8],
            "EV": [0.95, 0.94],
        }
    )

    assert live_fit.picks(offers).tolist() == [True, False]
