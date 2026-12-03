"""The simulation's shared draws and count-to-rate helpers."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import anchor, draws, rates, sampling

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
    alike = (team[:, None] == team[None, :]) * np.where(group[:, None] == group[None, :], 3.0, 1.0)
    active = np.array([[False, True, True, True, True], [True, True, True, True, True]])

    spread = rates.spread_absent(share, active, alike)

    assert spread[1] == pytest.approx(share)
    assert spread[0, 0] == 0
    assert spread[0, :3].sum() == pytest.approx(1.0)
    assert spread[0, 3:] == pytest.approx(share[3:])
    # Equal shares before: the teammate of his own group takes three parts to the other's one.
    assert spread[0, 1] - share[1] == pytest.approx(3 * (spread[0, 2] - share[2]))


def test_a_share_nobody_is_there_to_take_is_dropped():
    alike = np.ones((2, 2))

    spread = rates.spread_absent(np.array([0.6, 0.4]), np.zeros((1, 2), dtype=bool), alike)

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
        # Not the response the solve is told to expect, and bent, so one step cannot land.
        return np.array([21.0, 23.0]) * np.exp(0.7 * strength + 0.3 * strength**2)

    book = np.array([27.0, 16.5])

    strength, targets = anchor.solve_strength(mean_scores, book, 1.0, response=1.0)

    assert targets == pytest.approx(book)
    assert np.abs(np.log(mean_scores(strength) / book)).max() < anchor.TOLERANCE
    assert 2 < len(calls) <= 1 + anchor.MAX_STEPS + 1


def test_the_strength_solve_runs_one_pilot_where_the_engine_already_agrees():
    calls = []

    def mean_scores(strength):
        calls.append(strength)
        return np.array([21.0, 23.0])

    strength, _ = anchor.solve_strength(mean_scores, np.array([21.1, 22.9]), 1.0, response=1.0)

    assert len(calls) == 1 and not strength.any()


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


def test_the_effective_number_of_one_heavy_game_is_one():
    assert anchor.effective_number(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert anchor.effective_number(np.array([2.0, 2.0, 2.0, 2.0])) == pytest.approx(4.0)


def _game_draws() -> draws.GameDraws:
    """Six simulated games of two players; the second sits out the last two."""
    rushing = np.array([[40, 10], [55, 0], [62, 7], [62, 30], [80, 0], [91, 0]])
    receiving = np.array([[0, 25], [8, 40], [0, 12], [5, 3], [0, 0], [3, 0]])
    scores = np.array([[0, 1], [1, 0], [0, 0], [2, 0], [1, 0], [0, 0]])
    box = np.stack([rushing, receiving, scores, scores[:, ::-1]], axis=-1).astype(np.int16)
    played = np.array([[True, True]] * 4 + [[True, False]] * 2)
    return draws.GameDraws(
        league="NFL",
        teams=("AWY", "HOM"),
        players=("Back", "Receiver"),
        stats=("rushing yards", "receiving yards", "rushing tds", "receiving tds"),
        box=box,
        first_box=box // 2,
        score=np.zeros((6, 2), dtype=np.int16),
        first_score=np.zeros((6, 2), dtype=np.int16),
        played=played,
        scoring={"fantasy": {"yards": 0.1, "tds": 6.0, "receiving yards": 0.5}},
    )


def test_a_market_is_a_stat_a_plain_sum_or_a_weighted_sum_of_the_box():
    game = _game_draws()

    assert draws.stat_weights(game, "rushing yards").tolist() == [1, 0, 0, 0]
    assert draws.stat_weights(game, "yards").tolist() == [1, 1, 0, 0]
    assert draws.stat_weights(game, "fantasy") == pytest.approx([0.1, 0.6, 6.0, 6.0])
    assert draws.stat_weights(game, "passing yards") is None
    assert draws.stat_weights(game, "qb yards") is None


def test_the_chance_over_a_line_is_a_count_of_the_games_he_played_with_a_push_as_half():
    game = _game_draws()
    rushing = draws.stat_weights(game, "rushing yards")
    back, receiver = np.array([0, 0, 0]), np.array([1, 1])

    assert draws.chance_over(game, back, rushing, np.array([61.5, 62.0, 100.0])) == pytest.approx(
        [4 / 6, 3 / 6, 0.0]
    )
    # The receiver's two games on the bench price nothing: 10, 0, 7 and 30 are what he ran for.
    assert draws.chance_over(game, receiver, rushing, np.array([8.5, 7.0])) == pytest.approx(
        [2 / 4, 2.5 / 4]
    )


def test_game_weights_and_the_first_segment_change_what_is_counted():
    game = _game_draws()
    yards = draws.stat_weights(game, "yards")
    heavy_last = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5])

    assert draws.chance_over(game, np.array([0]), yards, np.array([85.0]), heavy_last)[
        0
    ] == pytest.approx(0.5)
    # Half of each full-game count: 20, 31, 31, 33, 40 and 47 yards by the first segment.
    assert draws.chance_over(game, np.array([0]), yards, np.array([32.5]), first=True)[
        0
    ] == pytest.approx(3 / 6)


def test_a_player_who_never_takes_the_field_has_no_chance_to_read():
    game = _game_draws()
    benched = draws.GameDraws(**{**vars(game), "played": np.zeros((6, 2), dtype=bool)})

    chance = draws.chance_over(benched, np.array([0]), np.ones(4), np.array([0.5]))

    assert np.isnan(chance).all()


def test_market_draws_and_their_quantiles_read_only_the_games_he_played():
    game = _game_draws()

    values, share = draws.market_draws(game, 1, draws.stat_weights(game, "yards"))

    assert values.tolist() == [35, 40, 19, 33]
    assert share == pytest.approx(np.full(4, 0.25))
    assert draws.quantiles(values, share, np.array([0.25, 0.5, 0.99])).tolist() == [19, 33, 40]
