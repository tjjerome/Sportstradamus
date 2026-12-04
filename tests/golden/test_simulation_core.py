"""The simulation's shared draws and count-to-rate helpers."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import anchor, rates, sampling

GRID = (np.arange(200_000) + 0.5) / 200_000


def test_draw_category_follows_its_weights():
    weights = np.array([0.2, 0.5, 0.3])
    cumulative = np.tile(sampling.cumulative_rows(weights), (GRID.size, 1))

    drawn = sampling.draw_category(cumulative, GRID.astype(np.float32))

    assert np.bincount(drawn, minlength=3) / GRID.size == pytest.approx(weights, abs=1e-4)


def test_cumulative_rows_never_leave_a_uniform_without_a_category():
    cumulative = sampling.cumulative_rows(np.full((1, 3), 1 / 3))

    assert sampling.draw_category(cumulative, np.array([0.9999999], dtype=np.float32)) == 2


def test_quantile_rows_draw_each_value_as_often_as_its_probability():
    pmf = np.array([[0.1, 0.0, 0.6, 0.3], [0.25, 0.25, 0.25, 0.25]])
    rows = sampling.quantile_rows(pmf)

    for cell, expected in enumerate(pmf):
        drawn = sampling.draw_values(rows, np.full(GRID.size, cell), GRID)
        frequency = np.bincount(drawn, minlength=4) / GRID.size
        assert frequency == pytest.approx(expected, abs=1 / sampling.QUANTILE_COLUMNS)


def test_scale_odds_multiplies_the_odds():
    prob = np.array([0.1, 0.5, 0.9])

    scaled = sampling.scale_odds(prob, 3.0)

    assert scaled / (1 - scaled) == pytest.approx(3.0 * prob / (1 - prob))


def test_round_randomly_keeps_the_mean():
    values = np.full(GRID.size, 2.3)

    assert sampling.round_randomly(values, GRID).mean() == pytest.approx(2.3, abs=1e-4)


def test_pulled_reads_the_prior_unseen_and_its_own_rate_once_seen_often():
    toward = np.array([0.2, 0.8])

    assert rates.pulled(np.zeros(2), toward, 10.0) == pytest.approx(toward)
    assert rates.pulled(np.array([9_000.0, 1_000.0]), toward, 10.0) == pytest.approx(
        [0.9, 0.1], abs=1e-3
    )


def test_uncensored_counts_a_cut_short_event_as_lasting_longer():
    # Four events worth 1, 2, at least 2, and 3: Kaplan-Meier leaves a quarter on 1, a quarter
    # on 2 and the rest on 3, where a plain count would put half on 2.
    values = np.array([1, 2, 2, 3])
    cut_short = np.array([False, False, True, False])

    counts = rates.uncensored(np.zeros(4, dtype=int), values, cut_short, (1, 5))

    assert counts[0] == pytest.approx([0, 1, 1, 2, 0])


def test_uncensored_equals_a_plain_count_where_nothing_was_cut_short():
    rng = np.random.default_rng(0)
    cells, values = rng.integers(0, 3, 500), rng.integers(0, 6, 500)

    counts = rates.uncensored(cells, values, np.zeros(500, dtype=bool), (3, 6))

    assert counts == pytest.approx(rates.tally(cells, values, (3, 6)))


def test_shrunk_reads_the_prior_unseen_and_its_own_rate_once_seen_often():
    assert rates.shrunk(0.0, 0.0, 0.3, 40.0) == pytest.approx(0.3)
    assert rates.shrunk(6_000.0, 10_000.0, 0.3, 40.0) == pytest.approx(0.6, abs=2e-3)


def test_decayed_sums_halve_a_games_weight_every_half_life():
    history = pd.DataFrame(
        {"player": ["a", "b", "a", "a"], "targets": [8.0, 5.0, 4.0, 2.0], "team": ["x"] * 4}
    )

    sums = rates.decayed_sums(history, "player", half_life=2.0)

    assert sums.loc["a", "targets"] == pytest.approx(2.0 + 4.0 / np.sqrt(2) + 8.0 / 2)
    assert sums.loc["b", "targets"] == pytest.approx(5.0)
    assert list(sums.columns) == ["targets"]


def test_decayed_before_is_the_decayed_sum_each_game_found():
    rng = np.random.default_rng(1)
    history = pd.DataFrame(
        {"player": rng.choice(["a", "b", "c"], 30), "targets": rng.integers(0, 12, 30)}
    )

    before = rates.decayed_before(history, "player", half_life=3.0)

    for row in (0, 7, 19, 29):
        earlier = history.iloc[:row]
        mine = earlier[earlier["player"] == history.at[row, "player"]]
        expected = rates.decayed_sums(mine, "player", 3.0)["targets"].sum()
        assert before.at[row, "targets"] == pytest.approx(expected)


def test_decayed_before_weighs_a_row_by_how_far_back_its_clock_lies():
    history = pd.DataFrame({"player": ["a"] * 3, "targets": [8.0, 4.0, 0.0]})
    # Five games' worth of clock pass between the second row and the third.
    age = pd.Series([0.0, 1.0, 7.0])

    before = rates.decayed_before(history, "player", half_life=2.0, age=age)

    assert before["targets"].tolist() == pytest.approx([0.0, 8.0, 4.0 * 0.5**2.5 + 8.0 * 0.5**3])


def test_a_game_clock_moves_with_each_game_played_and_further_at_a_new_season_or_team():
    rows = pd.DataFrame(
        {
            "player": ["a", "a", "a", "a", "a", "b"],
            "season": [2025, 2025, 2025, 2026, 2026, 2026],
            "team": ["x", "x", "x", "x", "y", "y"],
        }
    )
    # He sat the third game out.
    played = pd.Series([True, True, False, True, True, True])

    clock = rates.game_clock(rows, "player", played, new_season=5.0, new_team=3.0)

    # A game played, then the new season alone, then a game and the new team.
    assert clock[:5].diff()[1:].tolist() == [1, 1, 5, 4]


def test_a_row_only_listed_reads_the_sums_a_game_played_there_would_find():
    rng = np.random.default_rng(3)
    history = pd.DataFrame(
        {
            "player": ["a"] * 6,
            "season": [2024, 2024, 2025, 2025, 2026, 2026],
            "team": ["x", "x", "x", "y", "y", "y"],
            "targets": rng.integers(0, 12, 6).astype(float),
        }
    )
    everything = pd.Series(True, index=history.index)
    listed = everything.copy()
    listed[4:] = False

    def sums(played: pd.Series) -> pd.Series:
        zeroed = history.assign(targets=history["targets"].where(played, 0.0))
        clock = rates.game_clock(zeroed, "player", played, new_season=4.0, new_team=2.0)
        return rates.decayed_before(zeroed, "player", 3.0, clock)["targets"]

    # Listed for the fifth game and the sixth, he finds at both what he brought to the fifth.
    assert sums(listed)[4] == pytest.approx(sums(everything)[4])
    assert sums(listed)[5] == pytest.approx(sums(everything)[4])


def test_a_multiplier_reads_one_unseen_and_the_ratio_once_seen_often():
    sums = pd.DataFrame(
        {"made": [0.0, 660.0], "expected": [0.0, 600.0], "tries": [0.0, 1_000.0]},
    )

    scale = rates.multiplier(sums, ("made", "expected", None), prior=5.0)
    odds = rates.multiplier(sums, ("made", "expected", "tries"), prior=5.0)

    assert scale.tolist() == pytest.approx([1.0, 665 / 605])
    assert odds[0] == pytest.approx(1.0)
    assert odds[1] == pytest.approx((0.66 / 0.34) / (0.6 / 0.4), rel=0.01)


def test_a_passers_lift_is_taken_out_of_his_receivers_odds():
    sums = pd.DataFrame({"made": [7_000.0], "expected": [6_000.0], "tries": [10_000.0]})
    lift = (0.7 / 0.3) / (0.6 / 0.4)

    odds = rates.multiplier(sums, ("made", "expected", "tries"), prior=5.0, lift=lift)

    assert odds[0] == pytest.approx(1.0, abs=1e-3)


def test_the_best_prior_is_the_spread_of_the_players_own_rates():
    # 600 players whose true rates are Beta(8, 12): a prior worth 20 tries foretells them best.
    rng = np.random.default_rng(2)
    players, games, tries = 600, 12, 30
    truth = np.repeat(rng.beta(8, 12, players), games)
    history = pd.DataFrame(
        {
            "player": np.repeat(np.arange(players), games),
            "made": rng.binomial(tries, truth).astype(float),
            "tries": float(tries),
        }
    ).assign(expected=lambda frame: frame["tries"] * 0.4)
    before = rates.decayed_before(history, "player", half_life=1e6)
    pull = ("made", "expected", "tries")

    prior, error = rates.best_prior(lambda prior: rates.pull_error(before, history, pull, prior))

    assert 14 < prior < 28
    assert error < rates.pull_error(before, history, pull, 200.0)
    assert error < rates.pull_error(before, history, pull, 2.0)


def test_count_error_weighs_a_miss_by_what_was_expected():
    events, expected = pd.Series([4.0, 0.0, 9.0]), pd.Series([2.0, 0.0, 9.0])

    assert rates.count_error(events, expected) == pytest.approx(2.0)


def test_an_absent_players_share_goes_mostly_to_those_like_him_and_stays_on_his_team():
    share = np.array([0.4, 0.3, 0.3, 0.5, 0.5])
    team = np.array([0, 0, 0, 1, 1])
    group = np.array([0, 0, 1, 0, 1])
    active = np.array([[False, True, True, True, True], [True, True, True, True, True]])

    spread = rates.spread_absent(share, active, team, group, same_group=3.0)

    assert spread[1] == pytest.approx(share)
    assert spread[0, 0] == 0
    assert spread[0, :3].sum() == pytest.approx(1.0)
    assert spread[0, 3:] == pytest.approx(share[3:])
    # Equal shares before: the teammate of his own group takes three parts to the other's one.
    assert spread[0, 1] - share[1] == pytest.approx(3 * (spread[0, 2] - share[2]))


def test_a_share_nobody_is_there_to_take_is_dropped():
    team = np.zeros(2, dtype=int)

    spread = rates.spread_absent(
        np.array([0.6, 0.4]), np.zeros((1, 2), dtype=bool), team, team, 3.0
    )

    assert not spread.any()


def test_the_target_score_is_the_engines_own_without_a_book_and_the_books_at_full_weight():
    own, book = np.array([20.0, 24.0]), np.array([17.0, 30.0])

    assert anchor.target_scores(own, None, 0.8) is own
    assert anchor.target_scores(own, book, 1.0) == pytest.approx(book)
    assert anchor.target_scores(own, book, 0.5) == pytest.approx(np.sqrt(own * book))


def test_the_strength_solve_meets_the_books_totals_within_its_tolerance():
    calls = []

    def mean_scores(strength):
        calls.append(strength)
        # Not the response the solve first expects, and bent, so one step cannot land.
        return np.array([21.0, 23.0]) * np.exp(0.7 * strength + 0.3 * strength**2)

    book = np.array([27.0, 16.5])

    strength, own = anchor.solve_strength(mean_scores, book, 1.0)

    assert own.tolist() == [21.0, 23.0]
    assert np.abs(np.log(mean_scores(strength) / book)).max() < anchor.TOLERANCE
    assert 2 < len(calls) <= 1 + anchor.MAX_STEPS + 1


def test_the_strength_solve_tells_a_teams_own_response_from_the_other_teams_shift():
    asked = []

    def mean_scores(strength):
        asked.append(strength)
        # A team scores with its own shift and against the other's: a weaker offense leaves
        # its opponent the ball more often.
        return np.array([18.35, 24.35]) * np.exp(1.2 * strength - 0.3 * strength[::-1])

    # The away team is asked for far less and the home team for a little less, so the home
    # team's first pilot moves with the away team's shift more than with its own.
    book = np.array([16.0, 23.5])

    strength, _ = anchor.solve_strength(mean_scores, book, 1.0)

    assert np.abs(np.log(mean_scores(strength) / book)).max() < anchor.TOLERANCE
    # No pilot is run far from the answer: the home team's flat first step is not read as
    # a team that barely answers its own shift.
    assert np.abs(asked).max() < 0.25


def test_the_strength_solve_runs_one_pilot_where_the_engine_already_agrees_or_no_book_quotes():
    calls = []

    def mean_scores(strength):
        calls.append(strength)
        return np.array([21.0, 23.0])

    agreed, _ = anchor.solve_strength(mean_scores, np.array([21.1, 22.9]), 1.0)
    unquoted, _ = anchor.solve_strength(mean_scores, None, 1.0)

    assert len(calls) == 2 and not agreed.any() and not unquoted.any()


def test_reanchoring_weights_meet_the_targets_and_are_even_where_nothing_moved():
    rng = np.random.default_rng(0)
    scores = rng.poisson([21.0, 24.0], (10_000, 2)).astype(float)

    still = anchor.reanchor(scores, scores.mean(axis=0))
    moved = anchor.reanchor(scores, np.array([22.0, 23.5]))

    assert still == pytest.approx(np.full(10_000, 1e-4))
    assert moved @ scores == pytest.approx([22.0, 23.5])
    assert moved.sum() == pytest.approx(1.0)
    assert anchor.effective_number(still) == pytest.approx(10_000)
    assert 8_000 < anchor.effective_number(moved) < 10_000


def test_the_even_line_splits_a_counts_weight_with_each_whole_number_spread_over_its_step():
    # A quarter at 1, half at 2 and a quarter at 3: as likely over 2 as under, the push split.
    assert anchor.even_line(np.array([2.0, 1.0, 3.0, 2.0]), np.full(4, 0.25)) == pytest.approx(2.0)
    # Three quarters at 0: half the weight is reached two thirds of the way through its step.
    lopsided = anchor.even_line(np.array([10.0, 0.0]), np.array([0.5, 1.5]))
    assert lopsided == pytest.approx(-0.5 + 0.5 / 0.75)
    # A half-point line has no push: the weight over 6.5 is the weight above 6.
    values, weights = np.array([5.0, 6.0, 7.0, 8.0]), np.array([0.2, 0.3, 0.3, 0.2])
    assert anchor.even_line(values, weights) == pytest.approx(6.5)
    # With no game between 1 and 4 every line from 1.5 to 3.5 is even: the lowest is read.
    assert anchor.even_line(np.array([1.0, 4.0]), np.full(2, 0.5)) == pytest.approx(1.5)


def test_weighing_to_a_book_sets_its_total_at_the_even_line_and_its_margin_at_the_mean():
    rng = np.random.default_rng(0)
    # Scores with a long right tail, as a game's have: the mean total lies over the even one.
    means = np.array([21.0, 24.0])
    scores = rng.negative_binomial(4, 4 / (4 + means), (10_000, 2)).astype(float)
    own, book, total = scores.mean(axis=0), np.array([20.0, 26.0]), scores.sum(axis=1)

    targets, weights = anchor.meet_book(scores, own, book, 1.0)
    half, half_weights = anchor.meet_book(scores, own, book, 0.5)

    assert weights.sum() == pytest.approx(1.0) and weights @ scores == pytest.approx(targets)
    assert anchor.even_line(total, weights) == pytest.approx(book.sum(), abs=0.002)
    assert targets[1] - targets[0] == pytest.approx(book[1] - book[0])
    assert targets.sum() - book.sum() > 0.5
    # At half weight the engine's own means are weighed in with the book's totals so lifted.
    gap = half_weights @ total - anchor.even_line(total, half_weights)
    assert half == pytest.approx(anchor.target_scores(own, book + gap / 2, 0.5), abs=0.01)
    assert half_weights @ scores == pytest.approx(half)


def test_a_books_totals_are_lifted_to_means_by_half_the_gap_over_the_even_line_each():
    # A mean of 45.75 over an even line of 41.5: the long game lifts the mean alone.
    total, weights = np.array([40.0, 41.0, 42.0, 60.0]), np.full(4, 0.25)

    assert anchor.as_means(np.array([20.0, 24.0]), total, weights) == pytest.approx(
        [22.125, 26.125]
    )


def test_the_book_weight_is_the_one_whose_blend_with_the_lifted_totals_foretells_the_scores():
    rng = np.random.default_rng(0)
    means = np.array([[18.0, 26.0], [24.0, 20.0], [21.0, 21.0]])
    pilots = [rng.negative_binomial(4, 4 / (4 + mean), (2_000, 2)).astype(float) for mean in means]
    own = np.array([scores.mean(axis=0) for scores in pilots])
    book = np.array([[24.0, 23.0], [17.0, 27.0], [28.0, 16.0]])
    alike = np.full(2_000, 1 / 2_000)
    lifted = np.array(
        [
            anchor.as_means(quote, scores.sum(axis=1), alike)
            for quote, scores in zip(book, pilots, strict=True)
        ]
    )

    def weight(played: np.ndarray) -> float:
        return anchor.fit_book_weight(pilots, book, played)

    assert weight(anchor.target_scores(own, lifted, 0.6)) == pytest.approx(0.6, abs=1e-3)
    assert weight(lifted) == pytest.approx(1.0, abs=1e-3)
    assert weight(own) == pytest.approx(0.0, abs=1e-3)
    # Scores no weight foretells: the one that misses them by the least squares.
    noise = np.array([[2.0, -3.0], [3.0, -2.0], [-4.0, 3.0]])
    played = anchor.target_scores(own, lifted, 0.6) + noise
    tried = np.linspace(0, 1, 1001)
    missed = [((played - anchor.target_scores(own, lifted, each)) ** 2).sum() for each in tried]
    assert weight(played) == pytest.approx(tried[np.argmin(missed)], abs=1e-3)
    assert 0.05 < weight(played) < 0.95


def test_a_book_that_agrees_with_games_even_about_their_mean_moves_no_weight():
    rng = np.random.default_rng(0)
    apart = rng.poisson(9.0, (5_000, 2)) - rng.poisson(9.0, (5_000, 2))
    # Every simulated game beside its mirror image: the total is even about its mean.
    scores = np.array([21.0, 24.0]) + np.concatenate([apart, -apart])
    own = scores.mean(axis=0)

    targets, weights = anchor.meet_book(scores, own, own, 1.0)

    assert targets == pytest.approx(own) and weights == pytest.approx(np.full(10_000, 1e-4))


def test_the_effective_number_of_one_heavy_game_is_one():
    assert anchor.effective_number(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert anchor.effective_number(np.array([2.0, 2.0, 2.0, 2.0])) == pytest.approx(4.0)
