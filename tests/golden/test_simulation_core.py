"""The simulation's shared draws and count-to-rate helpers."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import anchor, rates, run, sampling
from sportstradamus.simulation.inputs import Game

GRID = (np.arange(200_000) + 0.5) / 200_000


def made_up_games(strength, sims=10_000, seed=0, base=(21.0, 24.0), spread=0.12, cross=0.0):
    """Simulated games whose scoring follows each team's form: its strength and a day's luck.

    ``tilt`` is the luck in the units a strength shift weighs it by (``GameDraws.tilt``), and
    ``cross`` how far a team's scoring falls with the other team's form.
    """
    rng = np.random.default_rng(seed)
    luck = rng.standard_normal((sims, 2))
    form = np.asarray(strength) + spread * luck
    rate = np.asarray(base) * np.exp(form - cross * form[:, ::-1])
    return SimpleNamespace(score=rng.poisson(rate).astype(float), tilt=luck / spread)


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


def test_the_best_setting_weighs_each_fits_error_beside_its_own_best():
    # The second setting costs the large fit a hundredth and halves the small one's error;
    # summed raw, the large fit's hundredth would outweigh it.
    fits = {
        3.0: {"large": (0.2, 100.0), "small": (5.0, 1.0)},
        6.0: {"large": (0.3, 101.0), "small": (7.0, 0.5)},
    }

    best, chosen = rates.best_setting((3.0, 6.0), fits.__getitem__)

    assert best == 6.0 and chosen is fits[6.0]


def test_count_error_weighs_a_miss_by_what_the_league_expected_of_the_row():
    events, foretold = pd.Series([4.0, 0.0, 9.0, 1.0]), pd.Series([2.0, 0.0, 9.0, 3.0])
    league = pd.Series([4.0, 0.0, 9.0, 8.0])

    assert rates.count_error(events, foretold, league) == pytest.approx(4 / 4 + 4 / 8)


def test_the_excess_spread_is_what_a_chance_moves_by_from_game_to_game_beyond_its_tries_noise():
    rng = np.random.default_rng(0)
    # Few tries a game, where a count's own noise is most of what it moves by.
    tries = pd.Series(rng.integers(1, 12, 400_000))
    usual = pd.Series(rng.uniform(0.1, 0.6, len(tries)))
    night = sampling.scale_odds(usual, np.exp(0.3 * rng.standard_normal(len(tries))))

    assert rates.excess_spread(rng.binomial(tries, night), tries, usual) == pytest.approx(
        0.3, rel=0.04
    )
    # Counts no wider than their tries make them spread by nothing more.
    assert rates.excess_spread(rng.binomial(tries, usual), tries, usual) < 0.06
    assert rates.excess_spread(tries * 0, tries, usual * 0 + 1e-9) == 0.0
    # A single try says nothing of a spread, however far it lands from its chance.
    lone = pd.Series([4] + [1] * 10)
    made, chance = pd.Series([2] + [1] * 10), pd.Series([0.5] + [0.1] * 10)
    assert rates.excess_spread(made, lone, chance) == 0.0


def test_the_shared_variance_is_the_part_of_a_trys_that_a_whole_games_tries_share():
    rng = np.random.default_rng(0)
    # A team's count dealt among six players whose shares of a game are a Dirichlet draw
    # around their usual ones, at a focus of 15: 1 / 16 of a try's variance is the game's.
    usual, games, focus = np.array([0.4, 0.25, 0.15, 0.1, 0.06, 0.04]), 60_000, 15.0
    tries = rng.integers(2, 40, games)
    dealt = rng.multinomial(tries, rng.dirichlet(focus * usual, games))
    counts, of = pd.Series(dealt.ravel()), pd.Series(np.repeat(tries, usual.size))
    chance = pd.Series(np.tile(usual, games))

    assert rates.shared_variance(counts, of, chance) == pytest.approx(1 / (1 + focus), rel=0.04)
    # Shares that never move from the usual share nothing beyond their counts' noise.
    level = pd.Series(rng.multinomial(tries, usual).ravel())
    assert rates.shared_variance(level, of, chance) < 0.002
    # A single try says nothing of it, and with no rows that tell there is none.
    lone, made = pd.Series([4] + [1] * 10), pd.Series([2] + [1] * 10)
    assert rates.shared_variance(made, lone, pd.Series([0.5] + [0.1] * 10)) == 0.0
    assert (
        rates.shared_variance(made[1:], lone[1:], pd.Series([0.1] * 10, index=lone.index[1:]))
        == 0.0
    )


def test_the_forecast_that_scores_best_on_noisy_counts_is_their_mean():
    """Weighed by the forecast itself, a miss is forgiven a forecast that runs high."""
    events, league = pd.Series([0.0, 4.0]), pd.Series([2.0, 2.0])

    def scored(forecast: float) -> float:
        return rates.count_error(events, pd.Series([forecast, forecast]), league)

    assert scored(2.0) < min(scored(1.8), scored(2.2), scored(8**0.5))


def test_a_pull_is_scored_by_the_count_it_foretold_beside_the_leagues_own():
    before = pd.DataFrame({"AST": [6.0, 1.0], "expected AST": [3.0, 2.0]})
    game = pd.DataFrame({"AST": [5.0, 0.0], "expected AST": [2.0, 1.0]})

    error = rates.pull_error(before, game, ("AST", "expected AST", None), 1.0)

    # Multipliers 7/4 and 2/3: 3.5 and 2/3 foretold of the 5 and the 0 played.
    assert error == pytest.approx((5 - 3.5) ** 2 / 2 + (2 / 3) ** 2 / 1)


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


def test_weighing_reads_games_as_they_count_at_a_shifted_strength():
    shift = np.array([0.06, -0.04])
    drawn, fresh = made_up_games([0.0, 0.0], sims=200_000), made_up_games(shift, 200_000, seed=1)

    weights = anchor.weigh(drawn.tilt, shift)

    assert weights.sum() == pytest.approx(1.0)
    assert anchor.weigh(drawn.tilt, np.zeros(2)) == pytest.approx(np.full(200_000, 5e-6))
    # The mean scores, and how often the first team wins: every reading follows the strength.
    assert weights @ drawn.score == pytest.approx(fresh.score.mean(axis=0), rel=0.005)
    first_wins = drawn.score[:, 0] > drawn.score[:, 1]
    fresh_wins = fresh.score[:, 0] > fresh.score[:, 1]
    assert weights @ first_wins == pytest.approx(fresh_wins.mean(), abs=0.004)
    assert abs(first_wins.mean() - weights @ first_wins) > 0.05


def test_the_shift_to_a_target_meets_it_and_is_none_where_nothing_moved():
    games = made_up_games([0.0, 0.0])
    own = games.score.mean(axis=0)

    still = anchor.shift_to(games.score, own, games.tilt)
    moved = anchor.shift_to(games.score, np.array([22.0, 23.5]), games.tilt)

    assert not still.any()
    assert anchor.weigh(games.tilt, moved) @ games.score == pytest.approx([22.0, 23.5])
    # A team's score follows its own strength one for one in these games.
    assert moved == pytest.approx(np.log([22.0, 23.5] / own), abs=0.01)


def test_a_target_out_of_the_games_reach_is_left_unmet_at_the_tilts_limit():
    games = made_up_games([0.0, 0.0])

    shift = anchor.shift_to(games.score, np.array([45.0, 24.0]), games.tilt)

    assert np.abs(shift * games.tilt.std(axis=0)).max() == pytest.approx(anchor.TILT_LIMIT)
    weights = anchor.weigh(games.tilt, shift)
    assert np.isfinite(weights).all() and 22 < (weights @ games.score)[0] < 30


def test_the_strength_solve_lands_the_engines_mean_scores_on_the_books_totals():
    asked = []

    def pilot(strength):
        asked.append(strength)
        # A team scores against the other team's strength as well as with its own.
        return made_up_games(strength, sims=anchor.PILOT_SIMS, cross=0.2)

    book = np.array([27.0, 16.5])

    strength, own = anchor.solve_strength(pilot, book, 1.0)

    assert not asked[0].any() and own == pytest.approx(pilot(np.zeros(2)).score.mean(axis=0))
    full = made_up_games(strength, sims=200_000, seed=5, cross=0.2)
    alike = np.full(200_000, 5e-6)
    lifted = anchor.as_means(book, full.score.sum(axis=1), alike)
    assert full.score.mean(axis=0) == pytest.approx(lifted, rel=0.03)
    # Too far for one pilot to read: each later one is run where the last pointed.
    assert 2 < len(asked) - 1 <= 1 + anchor.MAX_STEPS
    # The limit is in spreads of a pilot's own tilt, which its games place within a few percent.
    assert all(
        np.abs(step).max() <= anchor.TILT_LIMIT * 0.12 * 1.05
        for step in np.diff(asked[:-1], axis=0)
    )


def test_the_strength_solve_stops_at_its_last_pilot_where_the_book_lies_out_of_reach():
    asked = []

    def pilot(strength):
        asked.append(strength)
        return made_up_games(strength, sims=anchor.PILOT_SIMS)

    strength, _ = anchor.solve_strength(pilot, np.array([400.0, 1.0]), 1.0)

    assert len(asked) == 1 + anchor.MAX_STEPS
    assert np.isfinite(strength).all() and strength[0] > 0 > strength[1]


def test_the_strength_solve_goes_part_of_the_way_to_the_book_at_a_weight_under_one():
    def pilot(strength):
        return made_up_games(strength, sims=anchor.PILOT_SIMS)

    book = pilot(np.zeros(2)).score.mean(axis=0) * np.array([1.08, 0.94])

    full, _ = anchor.solve_strength(pilot, book, 1.0)
    half, _ = anchor.solve_strength(pilot, book, 0.5)

    # The engine's own expectation is weighed in on the log scale its strength is on.
    assert half == pytest.approx(full / 2, abs=0.005)
    assert np.abs(full).min() > 0.04


def test_the_strength_solve_runs_one_pilot_where_the_engine_nearly_agrees_or_no_book_quotes():
    asked = []

    def pilot(strength):
        asked.append(strength)
        return made_up_games(strength, sims=anchor.PILOT_SIMS)

    own = pilot(np.zeros(2)).score.mean(axis=0)

    agreed, _ = anchor.solve_strength(pilot, own * np.array([1.04, 0.97]), 1.0)
    unquoted, unquoted_own = anchor.solve_strength(pilot, None, 1.0)

    assert len(asked) == 3 and not unquoted.any() and unquoted_own == pytest.approx(own)
    # The one pilot's own reading of how far the line lies from it stands.
    assert agreed[0] > 0.02 and agreed[1] < 0


@dataclass(frozen=True)
class Rated:
    strength: np.ndarray


def test_a_game_its_pilots_left_short_of_the_line_is_simulated_once_more_where_it_points():
    game = Game("NFL", "g", pd.Timestamp("2026-12-06"), 2026, "AWY", "HOM")
    book = np.array([24.0, 20.0])
    asked = []

    def engine(misread: float):
        def simulate(inputs, sims, rng):
            asked.append(sims)
            # A pilot that reads both teams this far above the games it leads to.
            high = misread if sims == anchor.PILOT_SIMS else 0.0
            return made_up_games(inputs.strength + high, sims)

        return simulate

    true = run.simulate_game(engine(0.0), Rated(np.zeros(2)), game, book, 1.0)
    assert asked.count(run.N_SIMS) == 1
    # The floor is a share of the games simulated, however few are asked for.
    run.simulate_game(engine(0.0), Rated(np.zeros(2)), game, book, 1.0, n_sims=4_000)
    assert asked.count(4_000) == 1

    asked.clear()
    misled = run.simulate_game(engine(0.08), Rated(np.zeros(2)), game, book, 1.0)

    # The games the pilots led to are worth under the floor at the line. Read as one more
    # pilot, they lead to games simulated where a true pilot's are.
    assert asked.count(run.N_SIMS) == 2
    assert misled.strength == pytest.approx(true.strength, abs=0.01)
    assert anchor.effective_number(misled.weights) > 0.95 * run.N_SIMS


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
    # A wide spread of form gives scores the long right tail a game's have: the mean total
    # lies over the even one.
    games = made_up_games([0.0, 0.0], spread=0.3)
    scores, tilt = games.score, games.tilt
    own, book, total = scores.mean(axis=0), np.array([20.0, 26.0]), scores.sum(axis=1)

    targets, shift = anchor.meet_book(scores, own, book, 1.0, tilt)
    half, half_shift = anchor.meet_book(scores, own, book, 0.5, tilt)

    weights, half_weights = anchor.weigh(tilt, shift), anchor.weigh(tilt, half_shift)
    assert weights @ scores == pytest.approx(targets)
    assert anchor.even_line(total, weights) == pytest.approx(book.sum(), abs=0.01)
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
    # Each pilot read at a strength its games were not drawn at, as one read at a home edge is.
    weights = [anchor.weigh(scores, np.array([-0.03, 0.03])) for scores in pilots]
    own = np.array([weight @ scores for weight, scores in zip(weights, pilots, strict=True)])
    book = np.array([[24.0, 23.0], [17.0, 27.0], [28.0, 16.0]])
    lifted = np.array(
        [
            anchor.as_means(quote, scores.sum(axis=1), weight)
            for quote, scores, weight in zip(book, pilots, weights, strict=True)
        ]
    )

    def weight(played: np.ndarray) -> float:
        return anchor.fit_book_weight(pilots, weights, book, played)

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

    targets, shift = anchor.meet_book(scores, own, own, 1.0, scores - own)

    assert targets == pytest.approx(own) and not shift.any()


def test_the_form_spread_is_the_one_at_which_pilots_points_spread_as_wide_as_played_ones():
    bases = [(18.0, 26.0), (24.0, 20.0), (21.0, 21.0), (27.0, 17.0)]

    def games(spread: float, sims: int) -> list:
        return [
            made_up_games([0.0, 0.0], sims=sims, seed=seed, base=base, spread=spread)
            for seed, base in enumerate(bases)
        ]

    def seen(spread: float) -> float:
        """How wide a team's points spread over many games played at a form spread."""
        return float(np.mean([played.score.var(axis=0) for played in games(spread, 200_000)]))

    pilots = games(0.12, 10 * anchor.PILOT_SIMS)

    assert anchor.fit_form(pilots, 0.12, seen(0.12)) == pytest.approx(0.12, rel=0.05)
    assert anchor.fit_form(pilots, 0.12, seen(0.18)) == pytest.approx(0.18, rel=0.05)
    assert anchor.fit_form(pilots, 0.12, seen(0.08)) == pytest.approx(0.08, rel=0.05)
    # Past where pilots drawn at one spread can be read, the nearest end of the range.
    low, high = anchor.FORM_RANGE
    assert anchor.fit_form(pilots, 0.12, seen(0.5)) == pytest.approx(0.12 * high)
    assert anchor.fit_form(pilots, 0.12, 0.0) == pytest.approx(0.12 * low)


def test_a_lean_is_the_spread_played_values_show_past_the_pilots_own_read_of_every_lean():
    """A value moves with its own lean and a teammate's against it, and a dozen more leans
    move it not at all: what played values miss the pilots' mean by, past the noise the
    pilots show beside their leans, read back through every lean's slope."""
    rng = np.random.default_rng(0)
    units, sims, drawn_at, true, slopes = 5000, 200, 0.1, 0.18, np.array([3.0, -1.0])

    def made_up(spread: float) -> list:
        made = []
        for base in rng.uniform(5.0, 20.0, units):
            leans = drawn_at * rng.standard_normal((sims, 14))
            value = base + leans[:, :2] @ slopes + rng.standard_normal(sims)
            seen = base + spread * rng.standard_normal(2) @ slopes + rng.standard_normal()
            made.append((value, leans, seen))
        return made

    assert anchor.fit_lean(made_up(true), drawn_at) == pytest.approx(true, rel=0.08)
    # Played values that only their noise spreads ask for less than the range allows.
    assert anchor.fit_lean(made_up(0.0), drawn_at) == pytest.approx(drawn_at * anchor.FORM_RANGE[0])


def test_the_home_edge_is_the_strength_that_parts_the_pilots_scores_as_the_played_ones():
    bases = [(18.0, 26.0), (24.0, 20.0), (21.0, 21.0), (27.0, 17.0)]
    # A team's score answers its own strength in full and the other team's a fifth against,
    # so an edge parts the two scores by a fifth more than its own size.
    pilots = [
        made_up_games([0.0, 0.0], sims=anchor.PILOT_SIMS, seed=seed, base=base, cross=0.2)
        for seed, base in enumerate(bases)
    ]

    assert anchor.fit_edge(pilots, 0.06) == pytest.approx(0.05, abs=0.003)
    assert anchor.fit_edge(pilots, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert anchor.fit_edge(pilots, -0.03) == pytest.approx(-0.025, abs=0.003)


def test_the_effective_number_of_one_heavy_game_is_one():
    assert anchor.effective_number(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert anchor.effective_number(np.array([2.0, 2.0, 2.0, 2.0])) == pytest.approx(4.0)
