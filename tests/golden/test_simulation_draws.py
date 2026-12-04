"""How a market is read off a game's simulated box scores."""

import numpy as np
import pytest

from sportstradamus.simulation import draws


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
        side=np.array([0, 1]),
        stats=("rushing yards", "receiving yards", "rushing tds", "receiving tds"),
        box=box,
        first_box=box // 2,
        score=np.zeros((6, 2), dtype=np.int16),
        first_score=np.zeros((6, 2), dtype=np.int16),
        played=played,
        tilt=np.zeros((6, 2)),
        scoring={"fantasy": {"yards": 0.1, "tds": 6.0, "receiving yards": 0.5}},
    )


def test_a_market_is_a_stat_a_plain_sum_or_a_weighted_sum_of_the_box():
    game = _game_draws()

    assert draws.stat_weights("rushing yards", game.stats, game.scoring).tolist() == [1, 0, 0, 0]
    assert draws.stat_weights("yards", game.stats, game.scoring).tolist() == [1, 1, 0, 0]
    assert draws.stat_weights("fantasy", game.stats, game.scoring) == pytest.approx(
        [0.1, 0.6, 6.0, 6.0]
    )
    assert draws.stat_weights("passing yards", game.stats, game.scoring) is None
    assert draws.stat_weights("qb yards", game.stats, game.scoring) is None


def test_the_chance_over_a_line_is_a_count_of_the_games_he_played_with_a_push_as_half():
    game = _game_draws()
    rushing = draws.stat_weights("rushing yards", game.stats, game.scoring)

    back = draws.market_values(game, np.array([0, 0, 0]), rushing)
    receiver = draws.market_values(game, np.array([1, 1]), rushing)

    assert draws.chance_over(*back, np.array([61.5, 62.0, 100.0])) == pytest.approx(
        [4 / 6, 3 / 6, 0.0]
    )
    # The receiver's two games on the bench price nothing: 10, 0, 7 and 30 are what he ran for.
    assert draws.chance_over(*receiver, np.array([8.5, 7.0])) == pytest.approx([2 / 4, 2.5 / 4])


def test_game_weights_and_the_first_segment_change_what_is_counted():
    game = _game_draws()
    yards = draws.stat_weights("yards", game.stats, game.scoring)
    heavy_last = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5])

    weighted = draws.market_values(game, np.array([0]), yards, heavy_last)
    halved = draws.market_values(game, np.array([0]), yards, first=True)

    assert draws.chance_over(*weighted, np.array([85.0])) == pytest.approx([0.5])
    # Half of each full-game count: 20, 31, 31, 33, 40 and 47 yards by the first segment.
    assert draws.chance_over(*halved, np.array([32.5])) == pytest.approx([3 / 6])


def test_a_player_who_never_takes_the_field_has_no_chance_to_read():
    game = _game_draws()
    benched = draws.GameDraws(**{**vars(game), "played": np.zeros((6, 2), dtype=bool)})

    values, share = draws.market_values(benched, np.array([0]), np.ones(4))

    assert np.isnan(draws.chance_over(values, share, np.array([0.5]))).all()
    assert np.isnan(draws.quantiles(*draws.ranked(values, share), np.array([0.5]))).all()


def test_market_values_and_their_quantiles_read_only_the_games_he_played():
    game = _game_draws()

    values, share = draws.market_values(
        game, np.array([1, 0]), draws.stat_weights("yards", game.stats, game.scoring)
    )

    assert values[:, 0].tolist() == [35, 40, 19, 33, 0, 0]
    assert share[:, 0] == pytest.approx([0.25, 0.25, 0.25, 0.25, 0, 0])
    # The receiver's 19, 33, 35 and 40 yards; the back's 40, 62, 63, 67, 80 and 94.
    rising, weight = draws.ranked(values, share)
    assert rising[:, 0].tolist() == [0, 0, 19, 33, 35, 40]
    assert weight[:, 0] == pytest.approx([0, 0, 0.25, 0.25, 0.25, 0.25])
    assert draws.quantiles(rising, weight, np.array([0.25, 0.5, 0.99])).tolist() == [
        [19, 62],
        [33, 63],
        [40, 94],
    ]
