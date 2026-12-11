"""The basketball engine on a made-up matchup: what every simulated game keeps."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import anchor
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.pregame import court_shares
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import simulate_game
from tests.golden.basketball_world import (
    DEEP,
    HOME_STAR,
    OTHER,
    SIXTH,
    STAR,
    TEAM_SIZE,
    TIERS,
    game_inputs,
)

N_SIMS = 400
# Simulated games enough to tell a strength shift's reading from the games as they were drawn.
READ_SIMS = 8_000
RULES = pl.RULES["NBA"]
GAME = Game("NBA", "g", pd.Timestamp("2026-12-06"), 2026, "AWY", "HOM")
AWAY, HOME = slice(0, TEAM_SIZE), slice(TEAM_SIZE, None)


@pytest.fixture(scope="module")
def inputs():
    return game_inputs()


@pytest.fixture(scope="module")
def draws(inputs):
    return simulate(inputs, N_SIMS, np.random.default_rng(7))


@pytest.fixture(scope="module")
def many(inputs):
    return simulate(inputs, READ_SIMS, np.random.default_rng(7))


def _teams(box: np.ndarray, stat: int) -> np.ndarray:
    """(games, 2) each team's total of one stat."""
    column = box[:, :, stat].astype(int)
    return np.column_stack([column[:, AWAY].sum(axis=1), column[:, HOME].sum(axis=1)])


def _with_table(inputs, **tables):
    return replace(inputs, tables=replace(inputs.tables, **tables))


def test_the_books_balance_in_every_simulated_game(draws):
    box = draws.box.astype(int)
    made, tried = box[..., pl.FGM], box[..., pl.FGA]
    assert np.array_equal(box[..., pl.PTS], 2 * made + box[..., pl.FG3M] + box[..., pl.FTM])
    assert np.array_equal(_teams(box, pl.PTS), draws.score)
    assert (made <= tried).all() and (box[..., pl.FG3M] <= box[..., pl.FG3A]).all()
    assert (box[..., pl.FG3A] <= tried).all() and (box[..., pl.FG3M] <= made).all()
    assert (box[..., pl.FTM] <= box[..., pl.FTA]).all()
    missed = _teams(box, pl.FGA) - _teams(box, pl.FGM)
    missed_throws = _teams(box, pl.FTA) - _teams(box, pl.FTM)
    assert (_teams(box, pl.AST) <= _teams(box, pl.FGM)).all()
    assert (_teams(box, pl.OREB) <= missed + missed_throws).all()
    assert (_teams(box, pl.DREB) <= (missed + missed_throws)[:, ::-1]).all()
    assert (_teams(box, pl.STL) <= _teams(box, pl.TOV)[:, ::-1]).all()
    assert (_teams(box, pl.BLK) <= missed[:, ::-1]).all()
    assert draws.box.dtype == np.int16 and box.min() >= 0


def test_five_of_each_team_are_on_the_court_for_every_second_of_a_game(draws):
    court = _teams(draws.box, pl.SEC)
    extra = court[:, 0] // pl.ON_COURT - RULES.regulation_seconds

    assert np.array_equal(court[:, 0], court[:, 1])
    assert (court[:, 0] % pl.ON_COURT == 0).all()
    # A game runs to the end of regulation, then by whole overtimes.
    assert (extra >= 0).all() and (extra % RULES.overtime_seconds == 0).all()
    assert (draws.box[..., pl.SEC] <= court[:, :1] // pl.ON_COURT).all()
    assert np.array_equal(draws.played, draws.box[..., pl.SEC] > 0)


def test_the_box_lists_each_player_on_his_side_of_the_game(inputs, draws):
    assert draws.side.tolist() == inputs.team.tolist()
    assert len(draws.side) == len(draws.players) == draws.box.shape[1]
    assert draws.league == "NBA" and draws.stats == pl.STATS


def test_the_first_half_never_exceeds_the_full_game(draws):
    assert (draws.first_box <= draws.box).all()
    assert (draws.first_score <= draws.score).all()
    assert np.array_equal(_teams(draws.first_box, pl.PTS), draws.first_score)
    half = RULES.first_periods * RULES.period_seconds * pl.ON_COURT
    assert (_teams(draws.first_box, pl.SEC) == half).all()


def test_no_game_ends_level_and_only_a_level_one_plays_on(inputs, draws):
    assert (draws.score[:, 0] != draws.score[:, 1]).all()
    # A team that cannot score leaves the other ahead at the end of regulation, every time.
    make = inputs.make.copy()
    make[HOME] = 0.0
    scoreless = replace(inputs, make=make, free_throw=np.where(inputs.team == 1, 0.0, 0.78))

    one_sided = simulate(scoreless, N_SIMS, np.random.default_rng(7))

    assert not one_sided.score[:, 1].any()
    assert (_teams(one_sided.box, pl.SEC) == RULES.regulation_seconds * pl.ON_COURT).all()


def test_one_seed_gives_one_set_of_simulated_games(inputs, draws):
    again = simulate(inputs, N_SIMS, np.random.default_rng(7))
    other = simulate(inputs, N_SIMS, np.random.default_rng(8))

    assert np.array_equal(again.box, draws.box) and np.array_equal(again.score, draws.score)
    assert np.array_equal(again.first_box, draws.first_box)
    assert not np.array_equal(other.score, draws.score)


def test_a_stronger_offense_scores_more_on_the_same_seed(inputs, draws):
    stronger = simulate(
        replace(inputs, strength=np.array([0.0, 0.2])), N_SIMS, np.random.default_rng(7)
    )

    assert stronger.score[:, 1].mean() > draws.score[:, 1].mean() + 3
    assert stronger.score[:, 0].mean() == pytest.approx(draws.score[:, 0].mean(), abs=1.5)


def test_a_player_who_sits_has_no_stats_and_his_minutes_go_mostly_to_the_bench(inputs, draws):
    chance = inputs.play_chance.copy()
    chance[STAR] = 0.0

    sat = simulate(replace(inputs, play_chance=chance), N_SIMS, np.random.default_rng(7))

    assert not sat.box[:, STAR].any() and not sat.played[:, STAR].any()
    assert (_teams(sat.box, pl.SEC)[:, 0] % pl.ON_COURT == 0).all()
    gained = (sat.box[..., pl.SEC].mean(axis=0) - draws.box[..., pl.SEC].mean(axis=0)) / 60
    assert gained[1:TEAM_SIZE].sum() == pytest.approx(34.0, abs=1.5)
    # A starter has little room above his minutes; the bench, stretched further, takes more.
    assert 0 < gained[1] < gained[SIXTH] and gained[1] < gained[DEEP]
    assert np.abs(gained[HOME]).max() < 1.0


def test_a_player_plays_at_his_promoted_chance_in_the_games_one_he_waits_on_sits(inputs):
    chance, promoted, ahead = (
        inputs.play_chance.copy(),
        inputs.play_chance.copy(),
        inputs.ahead.copy(),
    )
    chance[STAR] = 0.5
    chance[DEEP], promoted[DEEP] = 0.2, 0.9
    ahead[DEEP, STAR] = True
    waiting = replace(inputs, play_chance=chance, promoted_chance=promoted, ahead=ahead)

    split = simulate(waiting, N_SIMS, np.random.default_rng(7))

    star_sits = ~split.played[:, STAR]
    assert 0.4 < star_sits.mean() < 0.6
    assert split.played[star_sits, DEEP].mean() == pytest.approx(0.9, abs=0.07)
    assert split.played[~star_sits, DEEP].mean() == pytest.approx(0.2, abs=0.07)


def test_a_teams_court_shares_sum_to_five_whoever_sits(inputs):
    rng = np.random.default_rng(3)
    active = rng.random((N_SIMS, 2 * TEAM_SIZE)) < 0.7
    active[:, [OTHER, TEAM_SIZE + OTHER]] = True
    # Enough of each team plays to fill a five.
    active[:, :6] = active[:, TEAM_SIZE : TEAM_SIZE + 6] = True

    share = court_shares(inputs, active, rng.standard_normal(active.shape))

    assert share[:, AWAY].sum(axis=1) == pytest.approx(pl.ON_COURT, abs=0.01)
    assert share[:, HOME].sum(axis=1) == pytest.approx(pl.ON_COURT, abs=0.01)
    assert not share[~active].any() and (share < 1).all()


def test_a_players_nights_average_his_usual_share_however_wide_they_spread(inputs):
    wide = _with_table(inputs, minutes_spread=np.array([1.5, 1.5, 0.9, 0.5, 0.4, 0.4]))
    rng = np.random.default_rng(5)
    active = np.ones((20_000, 2 * TEAM_SIZE), dtype=bool)

    share = court_shares(wide, active, rng.standard_normal(active.shape))

    # A spread about the usual share's own log odds would have the ten-minute man average
    # fourteen, and take the difference from the starters.
    usual = inputs.seconds / 60
    assert share.mean(axis=0) * RULES.regulation_seconds / 60 == pytest.approx(usual, abs=0.8)
    assert np.median(share[:, DEEP]) * RULES.regulation_seconds / 60 < usual[DEEP] - 2


def test_court_time_follows_each_players_share_of_the_game(inputs, many):
    usual = inputs.seconds[AWAY] / 60
    played = many.box[:, AWAY, pl.SEC].mean(axis=0) / 60

    # The team's usual minutes come to a little over a game's, so each gives up a little.
    assert played == pytest.approx(usual, abs=1.5)
    assert (np.diff(played[STAR:OTHER]) <= 0.5).all()


def test_a_player_at_the_foul_limit_leaves_the_game(inputs):
    # The away star draws nearly every away foul while he is on the court.
    foul = np.where(np.arange(2 * TEAM_SIZE) == STAR, 1000.0, 1.0)
    lone = replace(_with_table(inputs, charge=0.0, loose_foul=0.1), foul=foul)
    lenient = replace(lone, rules=replace(RULES, foul_limit=99))

    strict = simulate(lone, N_SIMS, np.random.default_rng(7))
    free = simulate(lenient, N_SIMS, np.random.default_rng(7))

    assert strict.box[:, STAR, pl.PF].max() == RULES.foul_limit
    assert free.box[:, STAR, pl.PF].max() > 2 * RULES.foul_limit
    out = strict.box[:, STAR, pl.PF] == RULES.foul_limit
    assert out.mean() > 0.9
    assert strict.box[out, STAR, pl.SEC].mean() < 0.6 * free.box[out, STAR, pl.SEC].mean()
    # The team's unlisted players are many: no foul count sends their slot off.
    swapped = np.arange(2 * TEAM_SIZE)
    swapped[[STAR, OTHER]] = OTHER, STAR
    crowd = simulate(
        replace(lone, foul=foul[swapped], seconds=lone.seconds[swapped], tier=lone.tier[swapped]),
        N_SIMS,
        np.random.default_rng(7),
    )
    assert crowd.box[:, OTHER, pl.PF].max() > RULES.foul_limit


def test_a_game_out_of_reach_in_the_last_period_goes_to_the_bench(inputs):
    make = inputs.make.copy()
    make[HOME] *= 0.6
    bench = np.ones((3, TIERS))
    bench[1:, :2], bench[1:, -1] = 4.0, 0.25
    mismatch = replace(inputs, make=make)

    held = simulate(mismatch, N_SIMS, np.random.default_rng(7))
    eased = simulate(_with_table(mismatch, bench=bench), N_SIMS, np.random.default_rng(7))

    star, deep = (
        [games.box[:, slot, pl.SEC].mean() / 60 for games in (held, eased)] for slot in (STAR, DEEP)
    )
    assert star[1] < star[0] - 2 and deep[1] > deep[0] + 2
    # Three periods are played before the margin can ease anybody's share.
    assert star[1] > 0.75 * star[0] - 1


def test_a_shooter_never_assists_himself_and_nobody_is_credited_a_team_rebound(inputs):
    alone = np.where(np.arange(2 * TEAM_SIZE) == STAR, 1.0, 0.0)
    # The away star ends every away play and is the only away player who passes or rebounds.
    solo = replace(
        inputs,
        usage=np.where(inputs.team == 0, alone, inputs.usage),
        assist=np.where(inputs.team == 0, alone, inputs.assist),
        offensive_board=np.zeros(2 * TEAM_SIZE),
        defensive_board=np.zeros(2 * TEAM_SIZE),
    )

    games = simulate(solo, N_SIMS, np.random.default_rng(7))

    assert not games.box[:, AWAY, pl.AST].any()
    assert games.box[:, HOME, pl.AST].sum() > 0
    assert not games.box[..., [pl.OREB, pl.DREB]].any()
    # He ends every away play he is on the court for.
    assert games.box[:, STAR, pl.FGA].sum() > 0.6 * games.box[:, AWAY, pl.FGA].sum()


def test_a_miss_is_blocked_a_turnover_stolen_and_a_make_assisted_by_those_who_can(inputs):
    nobody = np.zeros(2 * TEAM_SIZE)
    away_only = np.where(inputs.team == 0, 1.0, 0.0)
    games = simulate(
        replace(inputs, block=away_only, steal=nobody, assist=nobody),
        N_SIMS,
        np.random.default_rng(7),
    )

    box = games.box.astype(int)
    missed = _teams(box, pl.FGA) - _teams(box, pl.FGM)
    # Five away blockers at a weight of 1 each reach the cap on every home miss.
    assert _teams(box, pl.BLK)[:, 0].sum() == pytest.approx(0.98 * missed[:, 1].sum(), rel=0.02)
    assert not _teams(box, pl.BLK)[:, 1].any()
    assert not box[..., pl.STL].any() and not box[..., pl.AST].any()


def test_a_defense_that_forces_turnovers_and_sends_shooters_to_the_line_shows_in_the_box(
    inputs, draws
):
    pressed = replace(
        inputs, turnovers_forced=np.array([1.0, 2.0]), trips_allowed=np.array([1.0, 2.0])
    )

    games = simulate(pressed, N_SIMS, np.random.default_rng(7))

    before, after = (_teams(each.box, pl.TOV).mean(axis=0) for each in (draws, games))
    assert after[0] > 1.7 * before[0] and after[1] == pytest.approx(before[1], rel=0.1)
    throws = _teams(games.box, pl.FTA).mean(axis=0)
    assert throws[0] > 1.5 * throws[1]


def test_a_faster_team_gets_more_plays_into_a_game(inputs, draws):
    quick = simulate(replace(inputs, pace=np.array([0.8, 1.0])), N_SIMS, np.random.default_rng(7))

    def plays(games):
        box = games.box.astype(int)
        return _teams(box, pl.FGA) + _teams(box, pl.TOV)

    assert plays(quick).mean() > 1.08 * plays(draws).mean()


def test_weighing_by_tilt_reads_games_as_a_simulation_at_the_shifted_strength(inputs, many):
    shift = np.array([0.08, -0.08])
    fresh = simulate(replace(inputs, strength=shift), READ_SIMS, np.random.default_rng(8))

    weights = anchor.weigh(many.tilt, shift)

    assert many.tilt.shape == (READ_SIMS, 2) and many.tilt.dtype == np.float32
    assert weights @ many.score == pytest.approx(fresh.score.mean(axis=0), rel=0.01)
    # As they were drawn the games lie further from the shifted strength than a reading's noise.
    assert np.abs(many.score.mean(axis=0) / fresh.score.mean(axis=0) - 1).min() > 0.02
    # A scorer's points follow his team's strength as its score does.
    points = many.box[:, HOME_STAR, pl.PTS]
    fresh_points = fresh.box[:, HOME_STAR, pl.PTS]
    assert weights @ points == pytest.approx(fresh_points.mean(), rel=0.02)
    assert fresh_points.mean() < 0.98 * points.mean()


def test_a_game_simulated_to_a_book_line_meets_it_and_comes_out_the_same_twice(inputs):
    own = simulate_game(simulate, inputs, GAME, None, 1.0, n_sims=N_SIMS).own
    book = own * np.array([0.93, 1.06])

    anchored = simulate_game(simulate, inputs, GAME, book, 1.0, n_sims=N_SIMS)
    again = simulate_game(simulate, inputs, GAME, book, 1.0, n_sims=N_SIMS)

    assert anchored.strength[0] < 0 < anchored.strength[1]
    score = anchored.draws.score
    assert anchored.weights @ score == pytest.approx(anchored.targets)
    even = anchor.even_line(score.sum(axis=1), anchored.weights)
    assert even == pytest.approx(book.sum(), abs=0.05)
    assert anchor.effective_number(anchored.weights) > 0.5 * N_SIMS
    assert np.array_equal(again.draws.box, anchored.draws.box)
    assert again.weights == pytest.approx(anchored.weights)
