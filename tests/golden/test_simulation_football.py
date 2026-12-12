"""The football engine on tables fitted from made-up play-by-play: what every simulated game keeps."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from sportstradamus.simulation import anchor
from sportstradamus.simulation.football import fit, fit_plays, plays, pregame
from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.inputs import SHARES, FootballInputs
from sportstradamus.simulation.football.tables import compile_tables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import SEED, simulate_game
from tests.golden.simulation_plays import gamelog, synthetic_pbp

N_SIMS = 400
# Simulated games enough to tell a strength shift's reading from the games as they were drawn.
READ_SIMS = 8_000
# Each team: two quarterbacks, a back, a receiver, a tight end and its ``other`` slot.
POSITIONS = ("QB", "QB", "RB", "WR", "TE", "RB")
STARTER, BACKUP, BACK, CATCHER = 0, 1, 2, 3
HOME_STARTER = len(POSITIONS)
COUNTS = [plays.STATS.index(stat) for stat in plays.STATS if "yards" not in stat]
GAME = Game("NFL", "g", pd.Timestamp("2026-12-06"), 2026, "AWY", "HOM")


@pytest.fixture(scope="module")
def fitted():
    return fit.fit(synthetic_pbp(), gamelog().set_index("player id")["position"])


@pytest.fixture(scope="module")
def inputs(fitted):
    n = 2 * len(POSITIONS)
    ones = np.ones(n + 1)
    sink = np.zeros(1)
    return FootballInputs(
        tables=compile_tables(fitted),
        teams=("AWY", "HOM"),
        players=tuple(f"{side}{slot}" for side in "AH" for slot in range(len(POSITIONS))),
        team=np.append(np.repeat([0, 1], len(POSITIONS)), 0),
        receiver_group=np.append(np.tile([sit.RECEIVER_GROUP.get(p, 0) for p in POSITIONS], 2), 0),
        rusher_group=np.append(np.tile([sit.RUSHER_GROUP.get(p, 0) for p in POSITIONS], 2), 0),
        play_chance=ones,
        promoted_chance=ones,
        ahead=np.zeros((n + 1, n + 1), dtype=bool),
        quarterbacks=((0, 1), (6, 7)),
        target_share=np.concatenate([np.tile([0, 0, 0.15, 0.5, 0.25, 0.1], 2), sink]),
        red_zone_target_share=np.concatenate([np.tile([0, 0, 0.15, 0.4, 0.35, 0.1], 2), sink]),
        carry_share=np.concatenate([np.tile([0.1, 0.1, 0.6, 0.05, 0, 0.15], 2), sink]),
        red_zone_carry_share=np.concatenate([np.tile([0.15, 0.15, 0.6, 0, 0, 0.1], 2), sink]),
        depth_scale=ones,
        catch_odds=ones,
        after_catch_scale=ones,
        rush_scale=ones,
        completion_odds=ones,
        sack_rate=ones,
        scramble_rate=ones,
        interception_rate=ones,
        pass_odds=np.ones(2),
        pace=np.ones(2),
        completion_odds_allowed=np.ones(2),
        pass_scale_allowed=np.ones(2),
        rush_scale_allowed=np.ones(2),
        sack_rate_forced=np.ones(2),
        interception_rate_forced=np.ones(2),
        usage_focus=dict.fromkeys(SHARES, 20.0),
        form_sd=0.12,
        pass_lean_sd=pregame.PASS_LEAN_START,
        same_position=dict.fromkeys(SHARES, 3.0),
        strength=np.zeros(2),
        playoff=False,
    )


@pytest.fixture(scope="module")
def draws(inputs):
    return simulate(inputs, N_SIMS, np.random.default_rng(7))


@pytest.fixture(scope="module")
def many(inputs):
    return simulate(inputs, READ_SIMS, np.random.default_rng(7))


def test_a_starter_is_relieved_at_his_last_dropback_and_a_trick_play_relieves_nobody():
    # The away starter gives way after his third dropback, a scramble, a teammate's one
    # throw before it; the home starter is back after his teammate's. One such game at each
    # margin the table cuts by, all in the first half.
    game = pd.DataFrame(
        {
            "posteam": ["AWY"] * 6 + ["HOM"] * 3,
            "passer_player_id": ["a", "a", "b", None, "c", "c", "x", "y", "x"],
            "rusher_player_id": [None, None, None, "a", None, None, None, None, None],
            "clock": 0,
        }
    )
    dropbacks = pd.concat(
        [
            game.assign(game_id=f"g{margin}", score_differential=margin)
            for margin in (-20, -10, 0, 10, 20)
        ],
        ignore_index=True,
    )

    table = fit_plays.relief_table(dropbacks)

    # One of the five dropbacks a game's two starters took; the later stages, with no
    # dropback of their own, read the first half's rate.
    assert table.shape == (3, 5)
    assert table == pytest.approx(1 / 5)


def test_a_relieved_starter_hands_the_rest_of_the_game_to_the_next_quarterback(inputs):
    def played_under(relief: float):
        tables = replace(inputs.tables, relief=np.full_like(inputs.tables.relief, relief))
        return simulate(replace(inputs, tables=tables), N_SIMS, np.random.default_rng(7))

    never, always = played_under(0.0), played_under(1.0)
    dropbacks = [plays.STATS.index(stat) for stat in ("attempts", "sacks taken")]

    assert not never.played[:, BACKUP].any() and not never.box[:, BACKUP].any()
    # His first dropback is his last, unless he scrambles on it.
    assert (always.box[:, STARTER][:, dropbacks].sum(axis=1) <= 1).all()
    assert always.played[:, BACKUP].mean() > 0.99
    assert always.box[:, BACKUP, plays.STATS.index("attempts")].mean() > 20


def test_a_throw_that_would_carry_past_the_goal_line_comes_down_in_the_end_zone(inputs):
    # Every throw is drawn 60 yards deep, and only one into the end zone from the 1 or the 2
    # is ever caught: read at the depth it was drawn at, none would be.
    tables = inputs.tables
    caught = np.zeros(sit.CATCH_SHAPE, dtype=np.float32)
    caught[:, sit.N_ROOMS - 1, sit.air_bucket(np.array([1, 2]))] = 1.0
    bombs = replace(
        tables, air_yards=np.full_like(tables.air_yards, 60), completion=caught.reshape(-1)
    )

    draws = simulate(replace(inputs, tables=bombs), N_SIMS, np.random.default_rng(7))

    catches = draws.box[:, :, plays.RECEPTIONS]
    assert catches.sum() > 0
    assert np.array_equal(catches, draws.box[:, :, plays.RECEIVING_TDS])
    assert (draws.box[:, :, plays.RECEIVING_YARDS] <= 2 * catches).all()


def _team_totals(draws, stat):
    """(simulations, 2) sum of one stat over each team's players."""
    column = draws.box[:, :, plays.STATS.index(stat)].astype(int)
    half = len(POSITIONS)
    return np.column_stack([column[:, :half].sum(axis=1), column[:, half:].sum(axis=1)])


def test_fit_fills_every_table(fitted):
    assert all(np.isfinite(table).all() for table in fitted.values())


def test_the_books_balance_in_every_simulated_game(draws):
    for thrown, received in (
        ("passing yards", "receiving yards"),
        ("completions", "receptions"),
        ("passing tds", "receiving tds"),
    ):
        assert np.array_equal(_team_totals(draws, thrown), _team_totals(draws, received))
    assert (_team_totals(draws, "targets") <= _team_totals(draws, "attempts")).all()
    touchdowns = _team_totals(draws, "rushing tds") + _team_totals(draws, "receiving tds")
    assert (draws.score >= 6 * touchdowns).all()


def test_the_box_lists_each_player_on_his_side_of_the_game(inputs, draws):
    # The inputs' last entry is the sink a thrown-away pass is charged to, no player.
    assert draws.side.tolist() == inputs.team[:-1].tolist()
    assert len(draws.side) == len(draws.players) == draws.box.shape[1]


def test_the_first_half_never_exceeds_the_full_game(draws):
    assert (draws.first_box[:, :, COUNTS] <= draws.box[:, :, COUNTS]).all()
    assert (draws.first_score <= draws.score).all()
    assert draws.first_score.sum() > 0


def test_one_seed_gives_one_set_of_simulated_games(inputs, draws):
    again = simulate(inputs, N_SIMS, np.random.default_rng(7))
    other = simulate(inputs, N_SIMS, np.random.default_rng(8))

    assert np.array_equal(again.box, draws.box) and np.array_equal(again.score, draws.score)
    assert not np.array_equal(other.score, draws.score)


def test_a_stronger_offense_scores_more_on_the_same_seed(inputs, draws):
    stronger = simulate(
        replace(inputs, strength=np.array([0.0, 0.4])), N_SIMS, np.random.default_rng(7)
    )

    assert stronger.score[:, 1].mean() > draws.score[:, 1].mean() + 1


def test_a_player_who_sits_has_no_stats_and_the_backup_takes_his_snaps(inputs):
    chance = inputs.play_chance.copy()
    chance[[STARTER, BACK]] = 0.0

    sat = simulate(replace(inputs, play_chance=chance), N_SIMS, np.random.default_rng(7))

    assert not sat.box[:, [STARTER, BACK]].any()
    assert not sat.played[:, [STARTER, BACK]].any()
    assert sat.played[:, BACKUP].all()
    assert (sat.box[:, BACKUP, plays.ATTEMPTS] > 0).all()


def test_a_backup_quarterback_only_plays_where_the_starter_sits(inputs):
    chance = inputs.play_chance.copy()
    chance[STARTER] = 0.5

    split = simulate(replace(inputs, play_chance=chance), N_SIMS, np.random.default_rng(7))

    assert np.array_equal(split.played[:, BACKUP], ~split.played[:, STARTER])
    assert not split.box[~split.played[:, BACKUP], BACKUP].any()
    assert 0.4 < split.played[:, STARTER].mean() < 0.6


def test_a_player_plays_at_his_promoted_chance_in_the_games_one_he_waits_on_sits(inputs):
    chance, promoted, ahead = (
        inputs.play_chance.copy(),
        inputs.play_chance.copy(),
        inputs.ahead.copy(),
    )
    chance[[STARTER, BACKUP, BACK]] = 0.5, 0.2, 0.5
    # The backup waits on the starter, and the catcher on the running back.
    chance[CATCHER], promoted[CATCHER] = 0.2, 0.9
    ahead[BACKUP, STARTER] = ahead[CATCHER, BACK] = True
    waiting = replace(inputs, play_chance=chance, promoted_chance=promoted, ahead=ahead)

    split = simulate(waiting, N_SIMS, np.random.default_rng(7))

    # Sure to be active once promoted, the backup is under center wherever the starter sits.
    assert np.array_equal(split.played[:, BACKUP], ~split.played[:, STARTER])
    back_sits = ~split.played[:, BACK]
    assert 0.4 < back_sits.mean() < 0.6
    assert split.played[back_sits, CATCHER].mean() == pytest.approx(0.9, abs=0.05)
    assert split.played[~back_sits, CATCHER].mean() == pytest.approx(0.2, abs=0.05)


def test_only_the_regular_season_ends_level(inputs, draws):
    playoff = simulate(replace(inputs, playoff=True), N_SIMS, np.random.default_rng(7))

    assert (playoff.score[:, 0] != playoff.score[:, 1]).all()
    assert draws.box.dtype == np.int16


def test_a_game_no_book_quotes_is_simulated_at_the_engines_own_rating(inputs):
    unquoted = simulate_game(simulate, inputs, GAME, None, 1.0, n_sims=N_SIMS)

    assert not unquoted.strength.any()
    assert unquoted.weights == pytest.approx(np.full(N_SIMS, 1 / N_SIMS))
    assert unquoted.targets == pytest.approx(unquoted.draws.score.mean(axis=0))


def test_another_seed_draws_other_games_of_the_same_matchup(inputs):
    served = simulate_game(simulate, inputs, GAME, None, 1.0, n_sims=N_SIMS)
    again = simulate_game(simulate, inputs, GAME, None, 1.0, n_sims=N_SIMS, seed=SEED)
    other = simulate_game(simulate, inputs, GAME, None, 1.0, n_sims=N_SIMS, seed=SEED + 1)

    assert np.array_equal(again.draws.score, served.draws.score)
    assert not np.array_equal(other.draws.score, served.draws.score)
    assert other.draws.score.mean() == pytest.approx(served.draws.score.mean(), rel=0.1)


def test_weighing_by_tilt_reads_games_as_a_simulation_at_the_shifted_strength(inputs, many):
    shift = np.array([0.1, -0.1])
    fresh = simulate(replace(inputs, strength=shift), READ_SIMS, np.random.default_rng(8))

    weights = anchor.weigh(many.tilt, shift)

    assert many.tilt.shape == (READ_SIMS, 2) and many.tilt.dtype == np.float32
    assert weights @ many.score == pytest.approx(fresh.score.mean(axis=0), rel=0.015)
    # As they were drawn the games lie further from the shifted strength than a reading's noise.
    assert np.abs(many.score.mean(axis=0) / fresh.score.mean(axis=0) - 1).min() > 0.04
    # A passer's yards follow his team's strength as its score does.
    yards = many.box[:, HOME_STARTER, plays.STATS.index("passing yards")]
    fresh_yards = fresh.box[:, HOME_STARTER, plays.STATS.index("passing yards")]
    assert weights @ yards == pytest.approx(fresh_yards.mean(), rel=0.015)
    assert fresh_yards.mean() < 0.96 * yards.mean()


def test_the_home_edge_read_off_games_parts_a_simulations_scores_by_the_gap_asked(inputs, many):
    def parted(games):
        return np.log(games.score[:, 1].mean() / games.score[:, 0].mean()) / 2

    edge = anchor.fit_edge([many], 0.03)
    at_edge = simulate(
        replace(inputs, strength=edge * anchor.EDGE_BY_TEAM), READ_SIMS, np.random.default_rng(7)
    )

    assert parted(at_edge) - parted(many) == pytest.approx(0.03, abs=0.004)
    # These teams' scores follow their strength by about half, so the edge is wider than the gap.
    assert edge > 0.04


def test_a_game_simulated_to_a_book_line_meets_it_and_comes_out_the_same_twice(inputs):
    own = simulate_game(simulate, inputs, GAME, None, 1.0, n_sims=N_SIMS).own
    book = own * np.array([0.85, 1.2])

    anchored = simulate_game(simulate, inputs, GAME, book, 1.0, n_sims=N_SIMS)
    again = simulate_game(simulate, inputs, GAME, book, 1.0, n_sims=N_SIMS)

    assert anchored.strength[0] < 0 < anchored.strength[1]
    score = anchored.draws.score
    assert anchored.weights @ score == pytest.approx(anchored.targets)
    # The book's total is the one the game is as likely to go over as under.
    even = anchor.even_line(score.sum(axis=1), anchored.weights)
    assert even == pytest.approx(book.sum(), abs=0.02)
    assert anchored.targets[1] - anchored.targets[0] == pytest.approx(book[1] - book[0])
    # At half weight the engine's own means are weighed in with the book's totals.
    half = simulate_game(simulate, inputs, GAME, book, 0.5, n_sims=N_SIMS)
    lifted = anchor.as_means(book, half.draws.score.sum(axis=1), half.weights)
    assert half.targets == pytest.approx(anchor.target_scores(own, lifted, 0.5), abs=0.05)
    assert half.weights @ half.draws.score == pytest.approx(half.targets)
    # The solve leaves the weights little to do.
    assert anchor.effective_number(anchored.weights) > 0.8 * N_SIMS
    assert np.array_equal(again.draws.box, anchored.draws.box)
    assert again.weights == pytest.approx(anchored.weights)


def _open_target_shares(drawn: pregame.Pregame, team: int) -> np.ndarray:
    """(games, slots) each slot's share of the team's open-field targets, throw-away last."""
    rows = drawn.target_cumulative[team * 2 :: 4]
    return np.diff(rows, axis=1, prepend=0.0)


def test_a_games_targets_lean_as_a_dirichlet_of_the_focus_around_the_usual_shares(inputs):
    focus, sims = 30.0, 20_000
    drawn = pregame.draw_pregame(
        replace(inputs, usage_focus=dict.fromkeys(SHARES, focus)), sims, np.random.default_rng(5)
    )
    shares = _open_target_shares(drawn, 0)
    usual = np.array([0.15, 0.5, 0.25, 0.1])
    taken = shares[:, [BACK, CATCHER, CATCHER + 1, CATCHER + 2]] / (1 - inputs.tables.throwaway)

    assert taken.mean(axis=0) == pytest.approx(usual, abs=0.003)
    assert taken.var(axis=0) == pytest.approx(usual * (1 - usual) / (focus + 1), rel=0.05)
    # An infinite focus deals every game the usual shares.
    level = pregame.draw_pregame(
        replace(inputs, usage_focus=dict.fromkeys(SHARES, np.inf)), 50, np.random.default_rng(5)
    )
    assert np.ptp(_open_target_shares(level, 0), axis=0) == pytest.approx(0.0, abs=1e-6)


def test_a_teams_form_spreads_by_the_inputs_own_and_tilt_counts_it(inputs):
    drawn = pregame.draw_pregame(replace(inputs, form_sd=0.2), 20_000, np.random.default_rng(5))
    luck = np.log(drawn.completion_odds).reshape(-1, 2)

    assert luck.std(axis=0) == pytest.approx([0.2, 0.2], rel=0.03)
    # A game's tilt is its form's luck in spreads, over the spread once more.
    assert drawn.tilt * 0.2**2 == pytest.approx(luck, abs=1e-5)


def test_a_teams_pass_lean_spreads_by_the_inputs_own_and_the_games_carry_it(inputs):
    leaning = replace(inputs, pass_lean_sd=0.3)
    drawn = pregame.draw_pregame(leaning, 20_000, np.random.default_rng(5))

    assert drawn.pass_lean.std(axis=0) == pytest.approx([0.3, 0.3], rel=0.03)
    assert drawn.pass_odds.reshape(-1, 2) == pytest.approx(
        inputs.pass_odds * np.exp(drawn.pass_lean), rel=1e-5
    )
    # The simulated games hand the lean they drew to the refit that reads it.
    games = simulate(leaning, 50, np.random.default_rng(5))
    assert games.pass_lean == pytest.approx(
        pregame.draw_pregame(leaning, 50, np.random.default_rng(5)).pass_lean
    )


def test_the_pass_lean_is_the_spread_played_games_show_past_the_engines_own_read_of_it():
    """Played pass shares around the pilots' mean, less the noise the pilots show beyond their
    drawn lean, read at the share of the lean a game's pass share carries."""
    rng, games, sims, drawn_at, true, carried = np.random.default_rng(0), 500, 400, 0.2, 0.3, 0.7

    def logits(lean):
        chance = expit(logit(0.55) + carried * lean)
        passed = rng.binomial(64, chance)
        return pregame.pass_logit(passed, 64 - passed)

    leans = [drawn_at * rng.standard_normal((sims, 2)) for _ in range(games)]
    drawn = [logits(lean) for lean in leans]
    played = np.vstack([logits(true * rng.standard_normal((1, 2))) for _ in range(games)])

    assert pregame.fit_pass_lean(drawn, leans, played, drawn_at) == pytest.approx(true, rel=0.1)
    level = np.vstack([logits(np.zeros((1, 2))) for _ in range(games)])
    assert pregame.fit_pass_lean(drawn, leans, level, drawn_at) == pytest.approx(
        drawn_at * anchor.FORM_RANGE[0]
    )
