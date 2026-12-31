"""The hockey engine, on a made-up league's games."""

from dataclasses import replace

import numba
import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import anchor
from sportstradamus.simulation.hockey import fit, levels, pregame
from sportstradamus.simulation.hockey import plays as pl
from sportstradamus.simulation.hockey.engine import simulate
from sportstradamus.simulation.hockey.history import (
    GOALIE,
    GOALIE_RATES,
    PLAYER_RATES,
    TEAM_RATES,
    TIERS,
    baselines,
    games_of,
    listed_goalies,
    load_history,
    past_roster,
)
from sportstradamus.simulation.hockey.inputs import League, build_inputs
from sportstradamus.simulation.hockey.pilots import LEAN_START
from sportstradamus.simulation.hockey.tables import compile_tables
from sportstradamus.simulation.inputs import as_of
from tests.golden.hockey_world import (
    BACKUP,
    DEFENSE,
    FORWARDS,
    SEASON_GAMES,
    STARTER,
    game_date,
    player_id,
    player_name,
    season,
)

EVENTS, BOX, GAMES, LOG = season()
SIMS = 3_000
SAVE_LOAD = 0.5
# A season's half-lives and priors, hand-set: the fits' own tests are the league's.
_CLOCK = {"new_season": 10.0, "new_team": 10.0}
_NAMES = [*PLAYER_RATES, *TEAM_RATES, *GOALIE_RATES, "ice"]
RATES = {
    "half_life": dict.fromkeys(_NAMES, 25.0),
    "prior": dict.fromkeys(_NAMES, 5.0),
    "stale": {"ice": _CLOCK, "rate": _CLOCK},
    "home_edge": 0.03,
}


def league_of(events: pd.DataFrame, box: pd.DataFrame, games: pd.DataFrame, log: pd.DataFrame):
    """The made-up league, its tables counted off the same games."""
    history = load_history(box, games, log)
    minutes = history.players.groupby("player id")["minutes"].mean()
    plays, playoff = fit.fit(events, history.games, minutes, history.positions)
    level = levels.fit_levels(history.teams, game_date(0), playoff)
    history = levels.leveled(history, level)
    plays |= {name: np.array(spread) for name, spread in LEAN_START.items()}
    plays |= {"ice_spread": np.full(TIERS, 0.1), "save_load": np.array(SAVE_LOAD)}
    rates = baselines(history) | RATES | {"level": level}
    return League(history=history, tables=compile_tables(plays), rates=rates)


LEAGUE = league_of(EVENTS, BOX, GAMES, LOG)
SCHEDULE = games_of(LEAGUE.history.teams)
LAST = SCHEDULE[-1]
PLAYOFF = SCHEDULE[SEASON_GAMES[0] - 1]


def inputs_of(game=LAST, league=LEAGUE):
    return build_inputs(league, game, past_roster(league.history, game))


@pytest.fixture(scope="module")
def inputs():
    return inputs_of()


@pytest.fixture(scope="module")
def draws(inputs):
    return simulate(inputs, SIMS, np.random.default_rng(5))


def by_side(draws, stat: int) -> np.ndarray:
    """(simulations, 2) a box stat summed over each side."""
    return np.column_stack(
        [draws.box[:, draws.side == side, stat].sum(axis=1) for side in range(2)]
    )


def test_the_books_balance_in_every_simulated_game(draws):
    goals, shots, saves, allowed = (
        by_side(draws, stat) for stat in (pl.GOALS, pl.SHOTS, pl.SAVES, pl.GOALS_AGAINST)
    )
    extra = draws.score - goals
    # A shootout adds one goal to one side, off a level game, and is in nobody's box.
    shootout = extra.sum(axis=1)
    assert set(np.unique(shootout)) == {0, 1}
    assert (goals[shootout == 1, 0] == goals[shootout == 1, 1]).all()
    assert (draws.score[:, 0] != draws.score[:, 1]).all()
    # What one side's goalies saved and let in is what the other shot, its goals into an empty
    # net aside.
    empty = shots[:, ::-1] - saves - allowed
    assert (empty >= 0).all() and empty.sum() > 0
    assert (empty <= goals[:, ::-1]).all()
    assert (by_side(draws, pl.ASSISTS) <= 2 * goals).all()
    assert (draws.box >= 0).all() and (draws.first_box <= draws.box).all()
    assert (draws.first_score <= goals).all()
    won = draws.box[:, :, pl.WIN].astype(bool)
    assert (won.any(axis=1)).all()
    winner = (draws.score[:, 1] > draws.score[:, 0]).astype(int)
    assert all((draws.side[row] == side).all() for row, side in zip(won, winner, strict=True))


def test_five_skaters_and_a_goalie_a_side_fill_a_games_clock(inputs, draws):
    skater = inputs.group >= 0
    seconds = draws.box[:, :, pl.SEC]
    first = draws.first_box[:, :, pl.SEC]
    for side in range(2):
        mine = inputs.team == side
        net = seconds[:, mine & ~skater].sum(axis=1)
        out = seconds[:, mine & skater].sum(axis=1)
        # A pulled goalie's place is a sixth skater's, and a penalty leaves one fewer.
        level = np.abs(draws.score[:, 0] - draws.score[:, 1]) > 1
        assert (net[level] <= pl.PERIODS * pl.PERIOD_SECONDS + 1).all()
        assert net.mean() > 3_450 and 4.5 * 3_600 < out.mean() < 5 * 3_700
        assert np.allclose(first[:, mine & ~skater].sum(axis=1), pl.PERIOD_SECONDS, atol=1)


def test_a_seeds_games_are_the_same_on_one_core_as_on_all_of_them(inputs, draws):
    cores = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        alone = simulate(inputs, SIMS, np.random.default_rng(5))
    finally:
        numba.set_num_threads(cores)
    assert np.array_equal(alone.box, draws.box) and np.array_equal(alone.tilt, draws.tilt)


def test_games_weighed_to_another_strength_are_those_simulated_there(inputs):
    """The weights are exact: every mean, the shots and the saves among them, moves as it would."""
    shift = np.array([-0.1, 0.12])
    many = 40_000
    here = simulate(inputs, many, np.random.default_rng(1))
    there = simulate(
        replace(inputs, strength=inputs.strength + shift), many, np.random.default_rng(2)
    )
    weights = anchor.weigh(here, shift)
    assert 0.5 * many < anchor.effective_number(weights) < 0.95 * many
    for stat in (pl.GOALS, pl.SHOTS, pl.SAVES, pl.BLOCKED):
        before, read, fresh = (
            by_side(here, stat).mean(axis=0),
            weights @ by_side(here, stat),
            by_side(there, stat).mean(axis=0),
        )
        noise = by_side(there, stat).std(axis=0) * np.sqrt(2.5 / many)
        assert np.abs(read - fresh).max() < 4 * noise.max(), pl.STATS[stat]
        if stat == pl.SHOTS:
            assert (np.abs(fresh - before) > 10 * noise).all()
    assert weights @ here.score == pytest.approx(there.score.mean(axis=0), abs=0.05)


def test_a_playoff_game_is_played_until_somebody_scores():
    draws = simulate(inputs_of(PLAYOFF), SIMS, np.random.default_rng(3))
    goals = by_side(draws, pl.GOALS)
    assert np.array_equal(goals, draws.score)
    tied = draws.box[:, :, pl.SEC].max(axis=1) > pl.PERIODS * pl.PERIOD_SECONDS
    assert tied.any() and (np.abs(goals[tied, 0] - goals[tied, 1]) == 1).all()


def test_a_skater_who_sits_has_no_stats_and_his_ice_goes_to_his_group(inputs, draws):
    star = inputs.players.index(player_name("HOM", 0))
    chance = inputs.play_chance.copy()
    chance[star] = 0.0
    without = simulate(replace(inputs, play_chance=chance), SIMS, np.random.default_rng(5))
    assert not without.box[:, star].any() and not without.played[:, star].any()
    seconds, usual = (each.box[:, :, pl.SEC].mean(axis=0) for each in (without, draws))
    home = inputs.team == 1
    forwards = home & (inputs.group == 0) & ~inputs.spare
    forwards[star] = False
    defense = home & (inputs.group == 1) & ~inputs.spare
    other = home & (inputs.group == 0) & inputs.spare
    assert (seconds[forwards] > usual[forwards]).all()
    assert seconds[defense] == pytest.approx(usual[defense], rel=0.01)
    # Eleven forwards are left, so a newcomer dresses.
    assert seconds[other] > 0 == usual[other]
    gained = seconds[forwards].sum() + seconds[other] - usual[forwards].sum()
    assert gained == pytest.approx(usual[star], rel=0.02)


def test_a_shooter_shoots_as_his_games_before_had_him(inputs, draws):
    """The star's shots are his own and the other forwards' the rest of the side's."""
    shots = draws.box[:, :, pl.SHOTS].mean(axis=0)
    star, peer = (inputs.players.index(player_name("HOM", slot)) for slot in (0, 1))
    assert 1.4 < shots[star] / shots[peer] < 2.4
    box = LEAGUE.history.teams.groupby("team")["shots"].mean()
    for side, team in enumerate(inputs.teams):
        assert shots[inputs.team == side].sum() == pytest.approx(box[team], rel=0.12)


def test_a_game_reads_nothing_of_its_own_day_or_later(inputs):
    """Cut at the game's date, the history gives the same inputs; so does one later days fill."""
    roster = past_roster(LEAGUE.history, LAST)
    cut = as_of(LEAGUE, LAST.date)
    assert cut.history.players["game_date"].max() < LAST.date
    again = build_inputs(cut, LAST, roster)
    for name in ("shot", "finish", "block", "hit", "ice", "speed", "power_play", "goals_allowed"):
        assert np.array_equal(getattr(again, name), getattr(inputs, name)), name


def test_a_rates_level_is_the_leagues_of_the_days_before():
    """Shots up by half from a day on lift the level after it, and no rate of a skater's."""
    later = pd.to_datetime(LOG["gameDate"]) >= game_date(SEASON_GAMES[0])
    busy = LEAGUE.history.teams.copy()
    grown = busy["game_date"] >= game_date(SEASON_GAMES[0])
    busy.loc[grown, "shots"] *= 1.5
    assert later.any()
    level = LEAGUE.rates["level"] | {"half_life": dict.fromkeys(levels.LEVELS, 2.0)}
    history = levels.leveled(replace(LEAGUE.history, teams=busy), level)
    first = levels.level_on(history, level, game_date(SEASON_GAMES[0]), False)
    plain = levels.leveled(LEAGUE.history, level)
    assert first == levels.level_on(plain, level, game_date(SEASON_GAMES[0]), False)
    after = pd.Timestamp("2027-01-01")
    lifted, usual = (levels.level_on(each, level, after, False) for each in (history, plain))
    assert lifted["shot"] == pytest.approx(1.5 * usual["shot"], rel=0.1)
    assert lifted["block"] == usual["block"]
    playoff = levels.level_on(plain, level, after, True)
    assert playoff["hit"] == pytest.approx(usual["hit"] * level["playoff"]["hit"])


def test_a_named_goalie_starts_at_his_share_and_the_rest_split_by_their_starts():
    history = LEAGUE.history
    starter, backup = (player_id("HOM", slot) for slot in (STARTER, BACKUP))
    nobody = pd.DataFrame(columns=["team", "player id", "status"])

    def home(report, starters) -> dict:
        rows = listed_goalies(history, LAST, report, starters, 0.9)
        return rows[rows["side"] == 1].set_index("player id")["start_chance"].to_dict()

    assert home(nobody, {"HOM": backup}) == pytest.approx({backup: 0.9, starter: 0.1})
    unnamed = home(nobody, {})
    started = history.goalies.query("team == 'HOM' and started and game_date < @LAST.date")
    assert unnamed == started["player id"].value_counts().to_dict()
    hurt = pd.DataFrame({"team": ["HOM"], "player id": [starter], "status": ["Out"]})
    assert home(hurt, {})[starter] == 0
    # One called up since has never been in net for the side, and starts where he is named.
    assert home(nobody, {"HOM": 999})[999] == 0.9


def test_a_side_short_of_skaters_dresses_a_newcomer(inputs):
    """Every listed forward but two sits: the spare slot holds the other ten's ice."""
    chance = inputs.play_chance.copy()
    home = np.flatnonzero((inputs.team == 1) & (inputs.group == 0) & ~inputs.spare)
    chance[home[2:]] = 0.0
    draws = simulate(replace(inputs, play_chance=chance), 500, np.random.default_rng(0))
    assert (draws.played[:, inputs.team == 1] & (inputs.group[inputs.team == 1] >= 0)).sum(
        axis=1
    ).tolist() == [2 + DEFENSE] * 500
    assert len(home) == FORWARDS
    assert draws.box[:, inputs.players.index("HOM other"), pl.SEC].min() > 0


def test_each_rate_moves_its_own_count_and_no_other(inputs, draws):
    star, away = inputs.players.index(player_name("HOM", 0)), inputs.team == 0

    def means(stat: int, **changed) -> np.ndarray:
        games = simulate(replace(inputs, **changed), SIMS, np.random.default_rng(5))
        return games.box[:, :, stat].mean(axis=0)

    usual = draws.box.mean(axis=0)
    finish = np.where(np.arange(len(away)) == star, 2.0, 1.0)
    goals = means(pl.GOALS, finish=inputs.finish * finish)
    assert goals[star] / usual[star, pl.GOALS] == pytest.approx(2, rel=0.15)
    shots = means(pl.SHOTS, finish=inputs.finish * finish)
    assert shots[star] == pytest.approx(usual[star, pl.SHOTS], rel=0.05)
    # The visitors' goalies let in twice the goals: the home side's double.
    leaky = means(pl.GOALS, goals_allowed=np.where(away, 2.0, 1.0))
    # Not those into an empty net.
    assert 1.6 < leaky[~away].sum() / usual[~away, pl.GOALS].sum() < 2.1
    assert leaky[away].sum() == pytest.approx(usual[away, pl.GOALS].sum(), rel=0.12)
    blocks = means(pl.BLOCKED, block=inputs.block * np.where(away, 2.0, 1.0))
    assert blocks[away].sum() / usual[away, pl.BLOCKED].sum() == pytest.approx(2, rel=0.05)
    assert blocks[~away].sum() == pytest.approx(usual[~away, pl.BLOCKED].sum(), rel=0.05)
    # Each starter's chance is his own.
    chance = np.where(inputs.start_chance > 0, 0.8, np.where(inputs.group < 0, 0.2, 0.0))
    chance[[inputs.players.index(f"{team} other goalie") for team in inputs.teams]] = 0.0
    net = means(pl.SEC, start_chance=chance)
    starters = np.flatnonzero(inputs.start_chance)
    assert net[starters] / usual[starters, pl.SEC] == pytest.approx(0.8, abs=0.04)


def _in_net_before(inputs, uniform):
    """``pregame._in_net`` as it was while it took every side to dress two goalies."""
    starter, relief = (np.empty(uniform.shape, dtype=np.int64) for _ in range(2))
    for side in range(2):
        goalies = np.flatnonzero((inputs.team == side) & (inputs.group < 0))
        chance = inputs.start_chance[goalies]
        order = goalies[np.argsort(-chance, kind="stable")]
        reached = np.cumsum(chance) / chance.sum()
        starter[:, side] = goalies[(uniform[:, [side]] >= reached[:-1]).sum(axis=1)]
        relief[:, side] = np.where(starter[:, side] == order[0], order[1], order[0])
    return starter, relief


def test_a_side_with_one_goalie_has_him_start_and_relieve_himself(inputs):
    # A side nobody has been in net for of late, as a new team's first game, lists only its
    # ``other goalie``.
    listed = past_roster(LEAGUE.history, LAST)
    its_goalies = (listed["position"] == GOALIE) & (listed["side"] == 0)
    alone = build_inputs(LEAGUE, LAST, listed[~its_goalies])
    only = alone.players.index(f"{LAST.away} other goalie")

    drawn = pregame.draw_pregame(alone, SIMS, np.random.default_rng(5))

    assert (drawn.goalie[:, 0] == only).all() and (drawn.relief[:, 0] == only).all()
    games = simulate(alone, 200, np.random.default_rng(5))
    assert (games.box[:, only, pl.SEC] > 0).all()


def test_sides_of_two_goalies_or_more_draw_the_starter_and_relief_they_always_did(inputs):
    in_net = np.flatnonzero(inputs.group < 0)
    assert min((inputs.team[in_net] == side).sum() for side in range(2)) >= 2
    rng = np.random.default_rng(3)
    # The roster's own chances to start, then others: some level, some nil.
    for weights in (inputs.start_chance[in_net], *rng.integers(0, 3, (6, len(in_net)))):
        chance = inputs.start_chance.copy()
        chance[in_net] = weights + (inputs.start_chance[in_net] > 0)
        dealt = replace(inputs, start_chance=chance)
        # ``draw_pregame`` deals who is active and the night's ice before the goalies.
        before = np.random.default_rng(9)
        before.random((SIMS, len(dealt.players)))
        before.standard_normal((SIMS, len(dealt.players)))
        starter, relief = _in_net_before(dealt, before.random((SIMS, 2)))

        now = pregame.draw_pregame(dealt, SIMS, np.random.default_rng(9))

        assert np.array_equal(now.goalie, starter) and np.array_equal(now.relief, relief)
        assert now.goalie.dtype == starter.dtype and now.relief.dtype == relief.dtype


def test_a_power_plays_goal_ends_it(inputs):
    """At a shot a second a power play scores once: three minors a period's worth is nine."""
    power_play = np.array([1.0, 60.0])
    games = simulate(replace(inputs, power_play=power_play), SIMS, np.random.default_rng(5))
    usual = simulate(replace(inputs, power_play=power_play * 0), SIMS, np.random.default_rng(5))
    added = (by_side(games, pl.GOALS) - by_side(usual, pl.GOALS)).mean(axis=0)[1]
    minors = LEAGUE.history.teams["power plays"].mean()
    assert 0.6 * minors < added < 1.4 * minors


def test_only_a_side_behind_empties_its_net(draws):
    shots, saves, allowed = (
        by_side(draws, stat) for stat in (pl.SHOTS, pl.SAVES, pl.GOALS_AGAINST)
    )
    into_empty = shots - saves[:, ::-1] - allowed[:, ::-1]
    ahead = draws.score > draws.score[:, ::-1]
    assert into_empty[ahead].sum() > 0.9 * into_empty.sum()
