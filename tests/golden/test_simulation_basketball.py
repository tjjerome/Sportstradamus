"""The basketball engine on a made-up matchup: what every simulated game keeps."""

from dataclasses import replace

import numba
import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import anchor
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball import pregame
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.pregame import court_shares
from sportstradamus.simulation.basketball.tables import compile_tables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import simulate_game
from tests.golden.basketball_world import (
    APART,
    COVER,
    DEEP,
    HOME_STAR,
    OTHER,
    SIXTH,
    STAR,
    TEAM_SIZE,
    TIERS,
    fitted_tables,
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


def _timed(inputs, seconds: dict[int, float], own: dict[int, int] | None = None):
    """``inputs`` whose every play takes one of ``seconds``, each with its chance.

    A play that began as one of ``own``'s keys (``pl.BEGAN``) takes that many instead.
    """
    own = own or {}
    pmf = np.zeros((len(pl.BEGAN), max([*seconds, *own.values()]) + 1))
    pmf[:, list(seconds)] = list(seconds.values())
    for began, taken in own.items():
        pmf[began] = np.arange(pmf.shape[1]) == taken
    tables = compile_tables(fitted_tables() | {"seconds": pmf})
    return replace(inputs, tables=replace(inputs.tables, seconds=tables.seconds))


def _short(inputs, period_seconds: int, **rules):
    """``inputs`` under shorter periods, each player's usual share of a game kept."""
    shorter = replace(RULES, period_seconds=period_seconds, **rules)
    scale = shorter.regulation_seconds / RULES.regulation_seconds
    return replace(inputs, rules=shorter, seconds=inputs.seconds * scale)


@pytest.fixture
def steady(inputs):
    """The game with none running faster or slower than its plays' own seconds."""
    return _with_table(inputs, pace_sd=0.0)


@pytest.fixture
def traded_twos(steady):
    """A game of made twos, twelve seconds each: the teams trade them, level every other play.

    Sixty to a period leave regulation level; an overtime's twenty-five do not.
    """
    nobody = np.zeros(2 * TEAM_SIZE)
    quiet = {"and_one": np.zeros(2, np.float32), "loose_foul": 0.0, "technical": 0.0}
    sure = _with_table(_timed(steady, {12: 1.0}), **quiet)
    # A three nobody takes, at odds a row of the late table can still scale to a sure one.
    return replace(
        sure, make=np.ones_like(steady.make), three=nobody + RARE, turnover=nobody, trip=nobody
    )


# Odds no simulated play meets, and the scale that makes them a sure thing.
RARE, SURE = 1e-12, 1e24
# The late table's rows the made-up game of traded twos reaches, and its neighbours.
DOWN_THREE, DOWN_TWO, DOWN_ONE, LEVEL = 3, 4, 5, 6
# Plays of that game: sixty a period, and an overtime's twenty-five.
TRADED_PLAYS = 4 * 60 + 25


def _late(inputs, column: int, rows: dict[int, float]):
    """``inputs`` whose late table is all ones but ``column`` of ``rows``."""
    late = np.ones((pl.LATE_STAGES, 5), dtype=np.float32)
    late[list(rows), column] = list(rows.values())
    return _with_table(inputs, late=late)


def _shots(inputs) -> set[tuple[int, int]]:
    """Each simulated game's shots and threes among them, as the games' set."""
    box = simulate(inputs, N_SIMS, np.random.default_rng(7)).box.astype(int)
    return set(zip(box[..., pl.FGA].sum(axis=1), box[..., pl.FG3A].sum(axis=1), strict=True))


def test_a_table_of_ones_leaves_the_last_seconds_as_any_others(traded_twos):
    assert _shots(traded_twos) == {(TRADED_PLAYS, 0)}


def test_inside_the_last_seconds_a_shot_is_a_three_by_the_row_of_its_teams_lead(traded_twos):
    # Regulation's last two plays begin inside the window: one of a level game, with 24
    # seconds left, then the answer of the team down two, with 12.
    threes = {
        row: _shots(_late(traded_twos, pl.LATE_THREE, {row: SURE}))
        for row in (DOWN_THREE, DOWN_TWO, DOWN_ONE, LEVEL)
    }

    # A three for the team down two wins the game there, and one in a level game leaves
    # the answering two a point short: either way no overtime, and no other three.
    assert threes[DOWN_TWO] == threes[LEVEL] == {(4 * 60, 1)}
    assert threes[DOWN_THREE] == threes[DOWN_ONE] == {(TRADED_PLAYS, 0)}


def test_every_play_outside_the_last_seconds_reads_the_tables_first_row(traded_twos):
    # All threes but the last two shots of regulation and of the overtime it still ends in.
    assert _shots(_late(traded_twos, pl.LATE_THREE, {0: SURE})) == {
        (TRADED_PLAYS, TRADED_PLAYS - 4)
    }


def test_inside_the_last_seconds_a_team_is_sent_to_the_line_by_the_row_of_its_lead(traded_twos):
    everyone = np.ones(2 * TEAM_SIZE)
    # A trip nobody takes outside the row: two made throws stand for the level game's two.
    line = replace(traded_twos, trip=RARE * everyone, free_throw=everyone)
    line = _late(_with_table(line, three_shots=0.0), pl.LATE_TRIP, {LEVEL: SURE})

    games = simulate(line, N_SIMS, np.random.default_rng(7))

    box = games.box.astype(int)
    # The level game's play with 24 seconds left, and the overtime's with 12.
    assert set(box[..., pl.FTA].sum(axis=1)) == {4}
    assert set(box[..., pl.FGA].sum(axis=1)) == {TRADED_PLAYS - 2}
    assert not games.first_box[..., pl.FTA].any()


def test_inside_the_last_seconds_a_play_takes_its_rows_share_of_its_seconds(traded_twos):
    hurried = _late(traded_twos, pl.LATE_PACE, {LEVEL: 0.5})

    # Six seconds for the level game's play leave room for the answer and one play more,
    # which wins it.
    assert _shots(hurried) == {(4 * 60 + 1, 0)}


def test_inside_the_last_seconds_a_shot_falls_by_its_row_and_its_value(traded_twos):
    # A shot that all but always falls, so its odds can be scaled away. The team down two
    # with 12 seconds left shoots a two, or a three where its row makes one sure.
    near = replace(traded_twos, make=np.full_like(traded_twos.make, 1 - 1e-9))
    shots = {2: near, 3: _late(near, pl.LATE_THREE, {DOWN_TWO: SURE})}
    made = {}
    for value, shot in shots.items():
        for scaled in (0, 1):
            late = shot.tables.late.copy()
            late[DOWN_TWO, pl.LATE_MAKE + scaled] = 1e-18
            box = simulate(_with_table(shot, late=late), N_SIMS, np.random.default_rng(7)).box
            made[value, 2 + scaled] = set(box[..., pl.FGM].astype(int).sum(axis=1))

    # A shot misses by the scale of its own value alone, and regulation ends on it. Made,
    # the two plays on into overtime and the three wins the game there.
    assert made[2, 2] == made[3, 3] == {4 * 60 - 1}
    assert made[2, 3] == {TRADED_PLAYS}
    assert made[3, 2] == {4 * 60}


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


def test_a_seeds_games_are_the_same_on_one_core_as_on_all_of_them(inputs, draws):
    cores = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        alone = simulate(inputs, N_SIMS, np.random.default_rng(7))
    finally:
        numba.set_num_threads(cores)

    assert np.array_equal(alone.box, draws.box) and np.array_equal(alone.score, draws.score)
    assert np.array_equal(alone.first_box, draws.first_box)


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


def test_the_widest_nights_still_leave_each_team_five_on_the_court(inputs):
    wide = _with_table(inputs, minutes_spread=np.full(TIERS, 1.5, dtype=np.float32))
    rng = np.random.default_rng(0)
    active = rng.random((50_000, 2 * TEAM_SIZE)) < 0.6
    active[:, [OTHER, TEAM_SIZE + OTHER]] = True
    active[:, :5] = active[:, TEAM_SIZE : TEAM_SIZE + 5] = True

    share = court_shares(wide, active, rng.standard_normal(active.shape))

    # A lift that took its whole step at once would throw some of these past the game and
    # back, and leave them there.
    assert share[:, AWAY].sum(axis=1) == pytest.approx(pl.ON_COURT, abs=0.01)
    assert share[:, HOME].sum(axis=1) == pytest.approx(pl.ON_COURT, abs=0.01)


def test_a_short_team_lifts_each_player_by_his_tiers_stretch(inputs):
    none = np.zeros(TIERS, dtype=np.float32)
    flat = _with_table(inputs, minutes_spread=none, minutes_cover=none)
    active = np.ones((1, 2 * TEAM_SIZE), dtype=bool)
    active[0, STAR] = False

    share = court_shares(flat, active, np.zeros(active.shape))[0]

    usual = inputs.seconds / RULES.regulation_seconds
    moved = np.log(share / (1 - share)) - np.log(usual / (1 - usual))
    stretch = inputs.tables.minutes_stretch[inputs.tier]
    assert inputs.tier[SIXTH] != inputs.tier[DEEP]
    assert moved[SIXTH] / moved[DEEP] == pytest.approx(stretch[SIXTH] / stretch[DEEP], rel=1e-4)
    assert moved[SIXTH] > 0.1


def test_a_reserve_at_a_sitting_starters_position_is_lifted_by_his_tiers_cover_as_well(inputs):
    flat = _with_table(inputs, minutes_spread=np.zeros(TIERS, dtype=np.float32))
    active = np.ones((2, 2 * TEAM_SIZE), dtype=bool)
    # The star sits the first game; the second, a reserve who plays a starter's position.
    active[0, STAR] = active[1, DEEP] = False

    share = court_shares(flat, active, np.zeros(active.shape))

    usual = inputs.seconds / RULES.regulation_seconds
    moved = np.log(share / (1 - share)) - np.log(usual / (1 - usual))
    cover = inputs.tables.minutes_cover[inputs.tier]
    assert inputs.tier[COVER] == inputs.tier[APART] and cover[COVER] > 0
    assert inputs.spot[COVER] == inputs.spot[STAR] != inputs.spot[APART]
    assert moved[0, COVER] - moved[0, APART] == pytest.approx(cover[COVER], abs=1e-4)
    # Nobody covers for a reserve, nor on the team at full strength.
    assert inputs.spot[DEEP] == inputs.spot[4]
    assert moved[1, 4] == pytest.approx(moved[1, 3], abs=1e-5)
    assert moved[0, TEAM_SIZE + COVER] == pytest.approx(moved[0, TEAM_SIZE + APART], abs=1e-5)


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


def test_a_bench_table_that_scales_every_tier_alike_moves_nobody(inputs):
    make = inputs.make.copy()
    make[HOME] *= 0.6
    mismatch = replace(inputs, make=make)
    halved = np.ones((3, TIERS), dtype=np.float32)
    halved[1:] = 0.5

    held = simulate(mismatch, N_SIMS, np.random.default_rng(7))
    scaled = simulate(_with_table(mismatch, bench=halved), N_SIMS, np.random.default_rng(7))

    # A team's eased shares are brought back to five on the court.
    assert np.array_equal(scaled.box, held.box)


def test_a_margin_band_begins_at_its_margin(traded_twos):
    # The last period's fives are picked at a margin of nothing, then of two, by turns.
    bench = np.ones((3, TIERS), dtype=np.float32)
    bench[1, :2], bench[1, -1] = 4.0, 0.25
    at_two = _with_table(traded_twos, bench_margins=np.array([2.0, 1e9], dtype=np.float32))

    held = simulate(at_two, N_SIMS, np.random.default_rng(7))
    eased = simulate(_with_table(at_two, bench=bench), N_SIMS, np.random.default_rng(7))

    assert (held.score.sum(axis=1) == 2 * (4 * 60 + 25)).all()
    assert eased.box[:, DEEP, pl.SEC].mean() > held.box[:, DEEP, pl.SEC].mean() + 60


def test_overtime_is_played_as_a_close_last_period(traded_twos):
    # A close game keeps its starters on: here the table sits them, so it shows.
    bench = np.ones((3, TIERS), dtype=np.float32)
    bench[0, -1] = 0.01
    whole = replace(RULES, first_periods=RULES.periods)

    games = simulate(
        replace(_with_table(traded_twos, bench=bench), rules=whole),
        N_SIMS,
        np.random.default_rng(7),
    )

    extra = (games.box - games.first_box)[:, AWAY, pl.SEC].mean(axis=0)
    assert extra.sum() == pytest.approx(pl.ON_COURT * RULES.overtime_seconds)
    assert extra[STAR] < 0.2 * RULES.overtime_seconds < extra[SIXTH]


def test_a_game_opens_with_the_five_owed_the_most_court_time(steady):
    # Each team listed from its deepest reserve up, in periods too short for a second five.
    listed = np.r_[np.arange(TEAM_SIZE)[::-1], np.arange(TEAM_SIZE)[::-1] + TEAM_SIZE]
    upturned = replace(
        _short(steady, 100, overtime_seconds=50),
        seconds=_short(steady, 100).seconds[listed],
        tier=steady.tier[listed],
    )

    games = simulate(upturned, N_SIMS, np.random.default_rng(7))

    starters = games.first_box[:, TEAM_SIZE - 5 : TEAM_SIZE, pl.SEC]
    assert ((starters >= 100).all(axis=1)).mean() > 0.9


def test_a_play_takes_a_second_at_the_least(steady):
    nobody = np.zeros(2 * TEAM_SIZE)
    quick = replace(_short(_timed(steady, {0: 0.5, 2: 0.5}), 60), trip=nobody)

    games = simulate(quick, N_SIMS, np.random.default_rng(7))

    # A second or two a play, by turns: 80 plays fit a first half of 120 seconds.
    plays = _teams(games.first_box, pl.FGA) + _teams(games.first_box, pl.TOV)
    assert plays.sum(axis=1).mean() == pytest.approx(80, rel=0.05)


def test_a_play_the_buzzer_would_cut_short_is_made_as_often_as_it_fits(steady):
    nobody = np.zeros(2 * TEAM_SIZE)
    slow = replace(_short(_timed(steady, {40: 1.0}), 60), trip=nobody, turnover=nobody)

    games = simulate(slow, N_SIMS, np.random.default_rng(7))

    # One play of 40 seconds fits a period of 60, and half of the next.
    shots = _teams(games.first_box, pl.FGA).sum(axis=1)
    assert set(shots) == {2, 3, 4}
    assert shots.mean() == pytest.approx(3.0, abs=0.12)


def test_only_a_made_shot_is_fouled_for_one_more_and_a_defender_takes_the_foul(inputs):
    nobody = np.zeros(2 * TEAM_SIZE)
    table = {"and_one": np.ones(2, dtype=np.float32), "loose_foul": 0.0, "charge": 0.0}
    fouled = replace(_with_table(inputs, technical=0.0, **table), trip=nobody)

    games = simulate(fouled, N_SIMS, np.random.default_rng(7))

    assert np.array_equal(games.box[..., pl.FTA], games.box[..., pl.FGM])
    assert np.array_equal(_teams(games.box, pl.PF)[:, ::-1], _teams(games.box, pl.FGM))


def test_a_shooter_fouled_more_than_the_league_goes_to_the_line_more_after_his_makes(inputs):
    nobody = np.zeros(2 * TEAM_SIZE)
    star = np.arange(2 * TEAM_SIZE) == STAR
    table = {"and_one": np.full(2, 0.2), "technical": 0.0}
    drawn = replace(_with_table(inputs, **table), trip=nobody, and_one=np.where(star, 4.0, 1.0))

    box = simulate(drawn, N_SIMS, np.random.default_rng(7)).box.astype(float).sum(axis=0)

    # Odds of one in four, four times over, are even.
    assert box[STAR, pl.FTA] / box[STAR, pl.FGM] == pytest.approx(0.5, abs=0.03)
    assert box[~star, pl.FTA].sum() / box[~star, pl.FGM].sum() == pytest.approx(0.2, abs=0.01)


def test_a_technical_free_throw_is_one_of_the_offenses_five_and_the_play_goes_on(inputs):
    nobody = np.zeros(2 * TEAM_SIZE)
    takers = np.ones(2 * TEAM_SIZE)
    takers[DEEP] = 0.0
    quiet = replace(
        _with_table(inputs, and_one=np.zeros(2), technical=0.0),
        trip=nobody,
        technical=takers,
        free_throw=np.ones(2 * TEAM_SIZE),
    )

    games = simulate(_with_table(quiet, technical=1.0), N_SIMS, np.random.default_rng(7))
    without = simulate(quiet, N_SIMS, np.random.default_rng(7))

    box = games.box.astype(int)
    # Every play that was made opens with one throw, which nobody here misses.
    assert np.array_equal(_teams(box, pl.FTA), _teams(box, pl.FGA) + _teams(box, pl.TOV))
    assert np.array_equal(box[..., pl.FTM], box[..., pl.FTA])
    assert np.array_equal(
        box[..., pl.PTS], 2 * box[..., pl.FGM] + box[..., pl.FG3M] + box[..., pl.FTM]
    )
    assert np.array_equal(_teams(box, pl.PTS), games.score)
    assert box[:, DEEP, pl.FTA].sum() == 0 and box[:, STAR, pl.FTA].sum() > 0
    assert without.box[..., pl.FTA].sum() == 0
    # The throw moves the score alone: the half's plays are the ones played without it.
    ended = [pl.FGA, pl.FGM, pl.TOV]
    assert np.array_equal(games.first_box[..., ended], without.first_box[..., ended])


def test_a_turnover_nobody_stole_may_be_a_charge_and_a_stolen_one_never(inputs):
    nobody = np.zeros(2 * TEAM_SIZE)
    table = {"and_one": np.zeros(2, dtype=np.float32), "loose_foul": 0.0, "charge": 1.0}
    careless = replace(_with_table(inputs, **table), trip=nobody)

    box = simulate(careless, N_SIMS, np.random.default_rng(7)).box.astype(int)

    stolen = _teams(box, pl.STL)[:, ::-1]
    assert stolen.sum() > 0.3 * _teams(box, pl.TOV).sum()
    assert np.array_equal(_teams(box, pl.PF), _teams(box, pl.TOV) - stolen)


def test_a_charge_at_the_foul_limit_takes_its_player_off_at_once(inputs):
    # The away star turns over every play he ends, each a charge, under a limit of one.
    star = np.arange(2 * TEAM_SIZE) == STAR
    table = {"and_one": np.zeros(2, dtype=np.float32), "loose_foul": 0.0, "charge": 1.0}
    reckless = replace(
        _with_table(inputs, **table),
        turnover=star.astype(float),
        trip=np.zeros(2 * TEAM_SIZE),
        steal=np.zeros(2 * TEAM_SIZE),
        rules=replace(RULES, foul_limit=1),
    )

    box = simulate(reckless, N_SIMS, np.random.default_rng(7)).box

    assert box[:, STAR, pl.PF].max() == 1 and box[:, STAR, pl.PF].mean() > 0.9
    assert np.array_equal(box[:, STAR, pl.TOV], box[:, STAR, pl.PF])


def test_a_foul_goes_with_a_play_that_was_made(steady):
    nobody = np.zeros(2 * TEAM_SIZE)
    table = {"and_one": np.zeros(2, dtype=np.float32), "loose_foul": 1.0, "charge": 0.0}
    # A play of 40 seconds is cut short by the buzzer in half the periods of 60.
    slow = replace(_short(_with_table(_timed(steady, {40: 1.0}), **table), 60), trip=nobody)

    box = simulate(slow, N_SIMS, np.random.default_rng(7)).box.astype(int)

    plays = _teams(box, pl.FGA) + _teams(box, pl.TOV)
    assert np.array_equal(_teams(box, pl.PF)[:, ::-1], plays)


def test_a_missed_last_free_throw_is_rebounded_as_the_table_says(inputs):
    everyone, nobody = np.ones(2 * TEAM_SIZE), np.zeros(2 * TEAM_SIZE)
    line = replace(inputs, trip=everyone, turnover=nobody, free_throw=0.5 * everyone)
    table = {"three_shots": 0.0, "team_board": np.zeros(2, dtype=np.float32)}

    box = simulate(_with_table(line, **table), N_SIMS, np.random.default_rng(7)).box.astype(int)
    lost = simulate(
        _with_table(line, free_throw_board=0.0, **table), N_SIMS, np.random.default_rng(7)
    ).box

    # Half of the trips end on a miss, and somebody rebounds every one.
    boards = box[..., pl.OREB].sum() + box[..., pl.DREB].sum()
    assert boards == pytest.approx(0.5 * box[..., pl.FTA].sum() / 2, rel=0.05)
    assert box[..., pl.OREB].sum() > 0.1 * boards
    assert not lost[..., pl.OREB].any() and lost[..., pl.DREB].any()


def test_a_rebound_nobody_is_credited_falls_at_the_end_its_weight_sits(inputs):
    theirs = _with_table(inputs, team_board=np.array([0.0, 1e6], dtype=np.float32))
    ours = _with_table(inputs, team_board=np.array([1e6, 0.0], dtype=np.float32))

    lost = simulate(theirs, N_SIMS, np.random.default_rng(7))
    kept = simulate(ours, N_SIMS, np.random.default_rng(7))

    assert not lost.box[..., [pl.OREB, pl.DREB]].any()
    assert not kept.box[..., [pl.OREB, pl.DREB]].any()
    # A team that keeps every miss shoots until it scores or loses the ball.
    made = [
        _teams(games.box, pl.FGM).sum() / _teams(games.box, pl.FGA).sum() for games in (lost, kept)
    ]
    assert made[0] == pytest.approx(made[1], abs=0.02)
    assert kept.score.sum(axis=1).mean() > lost.score.sum(axis=1).mean() + 30


def test_a_periods_first_play_and_one_after_a_make_take_their_own_seconds(traded_twos):
    opening = _timed(traded_twos, {12: 1.0}, {pl.PERIOD_START: 36})
    answering = _timed(traded_twos, {36: 1.0}, {pl.AFTER_MAKE: 12})

    for timed in (opening, answering):
        games = simulate(timed, N_SIMS, np.random.default_rng(7))

        # One play of 36 seconds, then 57 of 12 to a period and 22 to the overtime.
        assert (games.score.sum(axis=1) == 2 * (4 * 58 + 23)).all()


def test_a_play_after_free_throws_takes_its_own_seconds(steady):
    everyone, nobody = np.ones(2 * TEAM_SIZE), np.zeros(2 * TEAM_SIZE)
    line = replace(
        _timed(steady, {12: 1.0}, {pl.AFTER_THROWS: 6}),
        trip=everyone,
        turnover=nobody,
        free_throw=everyone,
    )

    table = {"three_shots": 0.0, "technical": 0.0}
    games = simulate(_with_table(line, **table), N_SIMS, np.random.default_rng(7))

    # A period's first trip takes 12 seconds and its other 118 take 6, for two throws each.
    assert (_teams(games.first_box, pl.FTA).sum(axis=1) == 2 * 119 * 2).all()


def test_a_turnover_leaves_a_dead_ball_unless_it_was_stolen(steady):
    everyone, nobody = np.ones(2 * TEAM_SIZE), np.zeros(2 * TEAM_SIZE)
    loose = replace(
        _timed(steady, {12: 1.0}, {pl.DEAD_BALL: 6}), turnover=0.5 * everyone, trip=nobody
    )

    def plays(games):
        ended = _teams(games.first_box, pl.FGA) + _teams(games.first_box, pl.TOV)
        return ended.sum(axis=1).mean()

    dead = simulate(replace(loose, steal=nobody), N_SIMS, np.random.default_rng(7))
    stolen = simulate(replace(loose, steal=everyone), N_SIMS, np.random.default_rng(7))

    # Half the plays follow a turnover: 6 seconds each where nobody stole it, a mean of 9.
    assert plays(dead) == pytest.approx(2 * RULES.period_seconds / 9, rel=0.03)
    # Five stealers at a weight of 1 each reach the cap, and a play after a steal takes 12.
    assert plays(stolen) == pytest.approx(
        2 * RULES.period_seconds / (12 - 0.5 * 0.02 * 6), rel=0.03
    )


def test_a_miss_begins_the_rebounders_play_whichever_team_he_is_on(steady):
    nobody = np.zeros(2 * TEAM_SIZE)
    shooting = replace(_timed(steady, {12: 1.0}, {pl.KEPT: 6}), turnover=nobody, trip=nobody)
    theirs = _with_table(shooting, team_board=np.array([0.0, 1e6], dtype=np.float32))
    ours = _with_table(shooting, team_board=np.array([1e6, 0.0], dtype=np.float32))

    lost = simulate(theirs, N_SIMS, np.random.default_rng(7)).first_box
    kept = simulate(ours, N_SIMS, np.random.default_rng(7)).first_box

    half = 2 * RULES.period_seconds
    shots, made = (_teams(kept, stat).sum(axis=1).mean() for stat in (pl.FGA, pl.FGM))
    assert 12 * _teams(lost, pl.FGA).sum(axis=1).mean() == pytest.approx(half, rel=0.02)
    # A shot after a kept miss takes 6 seconds; a period's last miss is followed by none.
    assert 12 * shots - 6 * (shots - made) == pytest.approx(half, rel=0.02)


def test_a_shot_falls_by_how_its_play_began(traded_twos):
    # An overtime of 26 plays: one that opens on a miss and makes the rest cannot end level.
    longer = replace(RULES, overtime_seconds=26 * 12)
    even = replace(traded_twos, make=np.full_like(traded_twos.make, 0.5), rules=longer)
    sure = np.full((len(pl.BEGAN), 2), 1e9, dtype=np.float32)
    points = {}
    for began in (pl.AFTER_MAKE, pl.PERIOD_START):
        never = sure.copy()
        never[began] = 0.0
        games = simulate(_with_table(even, began_make=never), N_SIMS, np.random.default_rng(7))
        points[began] = set(games.first_score.sum(axis=1))

    # Sixty plays a period. A miss after every make leaves every other play a made two;
    # a miss to open a period leaves the other fifty-nine.
    assert points == {pl.AFTER_MAKE: {2 * 2 * 30}, pl.PERIOD_START: {2 * 2 * 59}}


def test_a_threes_scale_by_its_plays_start_is_its_own(inputs):
    scale = np.ones((len(pl.BEGAN), 2), dtype=np.float32)
    scale[:, 1] = 1e9

    box = simulate(_with_table(inputs, began_make=scale), N_SIMS, np.random.default_rng(7)).box

    threes, makes = box[..., pl.FG3A].sum(), box[..., pl.FG3M].sum()
    assert threes > 0 and makes == threes
    assert box[..., pl.FGM].sum() - makes < 0.8 * (box[..., pl.FGA].sum() - threes)


def test_a_lead_costs_the_leaders_shots_and_helps_the_trailers(inputs):
    free = simulate(inputs, N_SIMS, np.random.default_rng(7))
    pulled = simulate(_with_table(inputs, lead_pull=0.05), N_SIMS, np.random.default_rng(7))

    def margin(games):
        return np.abs(games.score[:, 0].astype(int) - games.score[:, 1]).mean()

    assert margin(pulled) < 0.6 * margin(free)
    assert pulled.score.sum(axis=1).mean() == pytest.approx(free.score.sum(axis=1).mean(), rel=0.02)


def test_either_team_may_open_a_game(traded_twos):
    # One play a period: the first half's two points are the opener's.
    single = _short(traded_twos, 12, first_periods=1, overtime_seconds=12)

    games = simulate(single, N_SIMS, np.random.default_rng(7))

    assert (games.first_score.sum(axis=1) == 2).all()
    assert (games.first_score[:, 0] == 2).mean() == pytest.approx(0.5, abs=0.08)


def test_a_trip_is_for_two_throws_or_for_three(inputs):
    everyone, nobody = np.ones(2 * TEAM_SIZE), np.zeros(2 * TEAM_SIZE)
    line = replace(_with_table(inputs, technical=0.0), trip=everyone, turnover=nobody)

    twos = simulate(_with_table(line, three_shots=0.0), N_SIMS, np.random.default_rng(7))
    threes = simulate(_with_table(line, three_shots=1.0), N_SIMS, np.random.default_rng(7))

    assert not twos.box[..., pl.FGA].any()
    assert (twos.box[..., pl.FTA] % 2 == 0).all() and (twos.box[..., pl.FTA] % 3 != 0).any()
    assert (threes.box[..., pl.FTA] % 3 == 0).all() and (threes.box[..., pl.FTA] % 2 != 0).any()


def test_how_often_a_shot_is_helped_goes_with_what_it_is_worth(inputs):
    everyone = np.ones(2 * TEAM_SIZE)
    # Twos are never assisted and threes never blocked; the rest reach the cap.
    picky = replace(
        _with_table(
            inputs,
            assisted=np.array([0.0, 1.0], dtype=np.float32),
            blocked=np.array([1.0, 0.0], dtype=np.float32),
        ),
        assist=everyone,
        block=everyone,
    )

    box = simulate(picky, N_SIMS, np.random.default_rng(7)).box.astype(int)

    threes = _teams(box, pl.FG3M)
    missed_twos = _teams(box, pl.FGA) - _teams(box, pl.FGM) - _teams(box, pl.FG3A) + threes
    assert (_teams(box, pl.AST) <= threes).all()
    assert _teams(box, pl.AST).sum() == pytest.approx(0.98 * threes.sum(), rel=0.02)
    assert (_teams(box, pl.BLK) <= missed_twos[:, ::-1]).all()
    assert _teams(box, pl.BLK).sum() == pytest.approx(0.98 * missed_twos.sum(), rel=0.02)


def test_a_defense_that_gives_up_threes_and_makes_shows_in_the_shots_against_it(inputs):
    soft = replace(
        inputs,
        threes_allowed=np.array([1.0, 3.0]),
        makes_allowed=np.array([[1.0, 1.0], [1.0, 2.0]]),
    )

    box = simulate(soft, N_SIMS, np.random.default_rng(7)).box.astype(int)

    # The away team shoots at the home defense: three times the odds of a three, and twice
    # those of making one. Its twos fall as the home team's do.
    tried, threes, made_threes, made = (
        _teams(box, stat).sum(axis=0) for stat in (pl.FGA, pl.FG3A, pl.FG3M, pl.FGM)
    )
    assert threes / tried == pytest.approx([0.685, 0.42], abs=0.02)
    assert made_threes / threes == pytest.approx([0.53, 0.36], abs=0.02)
    twos = (made - made_threes) / (tried - threes)
    assert twos[0] == pytest.approx(twos[1], abs=0.02)


def test_a_shooter_never_assists_himself_and_nobody_is_credited_a_team_rebound(inputs):
    alone = np.arange(2 * TEAM_SIZE) == STAR
    # The away star ends every away play he is on for, near enough, and is the only away
    # player who passes or rebounds.
    solo = replace(
        inputs,
        usage=np.where(inputs.team == 0, np.where(alone, 0.9, 1e-12), inputs.usage),
        assist=np.where(inputs.team == 0, alone.astype(float), inputs.assist),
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


def test_a_player_ends_his_usage_share_of_the_plays_run_while_he_is_on_whoever_he_is(inputs):
    usage = np.where(np.isin(np.arange(2 * TEAM_SIZE), [STAR, HOME_STAR]), 0.34, 0.17)
    # No night's lean: the weights alone deal the plays.
    starred = replace(_with_table(inputs, usage_sd=0.0), usage=usage, trip=np.zeros(2 * TEAM_SIZE))

    box = simulate(starred, 4000, np.random.default_rng(7)).box.astype(float).sum(axis=0)

    ended = box[:, pl.FGA] + box[:, pl.TOV]
    # The plays his team ran while he was on: its plays by his share of its court time.
    on_for = ended[AWAY].sum() * box[AWAY, pl.SEC] / (box[AWAY, pl.SEC].sum() / pl.ON_COURT)
    beside = (ended[AWAY] / on_for) / usage[AWAY]
    # Whatever level the team's usages sum to, its star, its sixth man and its last man
    # each end the same multiple of his own.
    assert beside[STAR] == pytest.approx(beside[SIXTH], rel=0.03)
    assert beside[STAR] == pytest.approx(beside[DEEP], rel=0.04)


def test_a_play_weight_is_a_usages_odds_times_the_mean_weight_of_the_four_he_meets(inputs):
    usage = np.linspace(0.1, 0.3, 2 * TEAM_SIZE)
    chance = inputs.play_chance.copy()
    chance[[SIXTH, HOME_STAR]] = 0.5
    given = replace(inputs, usage=usage, play_chance=chance)

    weight = pregame.play_weights(given)

    # A teammate is met as often as he is on the court: his court time, where he plays.
    time = given.seconds * chance
    for side in range(2):
        mine = given.team == side
        own, met, share = weight[mine], time[mine], usage[mine]
        others = (met @ own - met * own) / (met.sum() - met)
        solved = share / (1 - share) * (pl.ON_COURT - 1) * others
        assert own == pytest.approx(solved * (met @ share) / (met @ solved), rel=1e-4)
        # The team's weights stand at the level of its usages, and are not them.
        assert met @ own == pytest.approx(met @ share)
        assert not np.allclose(own, share, rtol=0.02)


def test_the_five_sent_out_are_those_owed_most_by_the_end_of_the_stretch_ahead(inputs):
    # A first half shorter than a stretch between picks: its five are the tip's. The roster
    # runs from its last man to its star, so the largest shares are not the first listed.
    short = replace(RULES, periods=2, first_periods=1, period_seconds=120, overtime_seconds=120)
    seconds = np.concatenate([inputs.seconds[AWAY][::-1], inputs.seconds[HOME][::-1]])
    given = replace(
        inputs, rules=short, seconds=seconds * short.regulation_seconds / RULES.regulation_seconds
    )

    games = simulate(given, N_SIMS, np.random.default_rng(7))

    # Nobody is owed anything at the tip, so the five are those of the largest shares: the
    # time each will be owed once the stretch is played.
    share = pregame.draw_pregame(given, N_SIMS, np.random.default_rng(7)).share
    on = games.first_box[:, :, pl.SEC] > 0
    for side in (AWAY, HOME):
        fifth = np.sort(share[:, side], axis=1)[:, -pl.ON_COURT, None]
        assert np.array_equal(on[:, side], share[:, side] >= fifth)
    assert set(np.unique(games.first_box[:, :, pl.SEC])) == {0, short.period_seconds}


def test_a_nights_plays_lean_among_the_players_around_their_play_weights(inputs):
    drawn = pregame.draw_pregame(inputs, 20_000, np.random.default_rng(11))

    # A player's weight moves from game to game around his own, by the table's spread on
    # the log scale, and one player's night says nothing of another's.
    lean = np.log(drawn.usage / pregame.play_weights(inputs))
    assert lean == pytest.approx(drawn.lean, abs=1e-5)
    assert lean.mean(axis=0) == pytest.approx(0.0, abs=0.005)
    assert lean.std(axis=0) == pytest.approx(inputs.tables.usage_sd, rel=0.03)
    assert abs(np.corrcoef(drawn.usage[:, STAR], drawn.usage[:, SIXTH])[0, 1]) < 0.03
    # No spread at all leaves every night at the weights themselves.
    flat = pregame.draw_pregame(_with_table(inputs, usage_sd=0.0), 3, np.random.default_rng(11))
    assert flat.usage == pytest.approx(np.tile(pregame.play_weights(inputs), (3, 1)))
    # The simulated games hand the lean they drew to the refit that reads it.
    games = simulate(inputs, 50, np.random.default_rng(11))
    assert games.lean == pytest.approx(
        pregame.draw_pregame(inputs, 50, np.random.default_rng(11)).lean
    )


def test_a_games_pace_and_each_teams_form_spread_by_the_tables_own(inputs):
    wide = _with_table(inputs, pace_sd=0.05, form_sd=0.2)
    usual, drawn = (
        pregame.draw_pregame(given, 20_000, np.random.default_rng(11)) for given in (inputs, wide)
    )

    for given, games in ((inputs, usual), (wide, drawn)):
        tables = given.tables
        assert np.log(games.pace).std() == pytest.approx(tables.pace_sd, rel=0.03)
        luck = np.log(games.form) - given.strength
        assert luck.std(axis=0) == pytest.approx(tables.form_sd, rel=0.03)
        # A game's tilt is its form's luck in spreads, over the spread once more.
        assert games.tilt * tables.form_sd**2 == pytest.approx(luck, abs=1e-5)
    # One game's pace is both teams'; their forms are each their own.
    assert abs(np.corrcoef(np.log(drawn.form).T)[0, 1]) < 0.03
    assert abs(np.corrcoef(np.log(drawn.pace), np.log(drawn.form[:, 0]))[0, 1]) < 0.03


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
