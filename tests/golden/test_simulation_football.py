"""The football engine on tables fitted from made-up play-by-play: what every simulated game keeps."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation.football import fit, plays
from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.inputs import FootballInputs
from sportstradamus.simulation.football.tables import compile_tables

N_SIMS = 400
# Each team: two quarterbacks, a back, a receiver, a tight end and its ``other`` slot.
POSITIONS = ("QB", "QB", "RB", "WR", "TE", "RB")
STARTER, BACKUP, BACK = 0, 1, 2
COUNTS = [plays.STATS.index(stat) for stat in plays.STATS if "yards" not in stat]


def _synthetic_pbp(games: int = 40, snaps: int = 80) -> pd.DataFrame:
    """Random plays in nflverse's columns: enough of every kind to fill every table."""
    rng = np.random.default_rng(0)
    n = games * 2 * snaps
    slot = np.tile(np.arange(snaps), games * 2)
    down = rng.integers(1, 5, n).astype(float)
    to_goal = rng.integers(1, 100, n)
    kind = rng.choice(["pass", "run", "no_play", "qb_kneel"], n, p=[0.55, 0.38, 0.05, 0.02])
    kind = np.where(down == 4, np.where(to_goal < 38, "field_goal", "punt"), kind)
    kind = np.where(slot % 10 == 0, "kickoff", np.where(slot % 10 == 1, "extra_point", kind))
    down[np.isin(kind, ["kickoff", "extra_point"])] = np.nan
    thrown = kind == "pass"
    sack = thrown & (rng.random(n) < 0.07)
    caught = thrown & ~sack & (rng.random(n) < 0.62)
    air = rng.integers(-4, 40, n)
    after = rng.integers(0, 12, n)
    gained = np.select(
        [caught, sack, kind == "run"],
        [air + after, -rng.integers(1, 10, n), rng.integers(-3, 12, n)],
        0,
    )
    gained = np.minimum(gained, to_goal)
    handed_over = np.isin(kind, ["punt", "field_goal", "extra_point"])
    offense = np.cumsum(np.append(0, handed_over[:-1])) % 2
    fumbled = np.isin(kind, ["pass", "run"]) & (rng.random(n) < 0.02)
    scored = (np.isin(kind, ["pass", "run"]) & (gained == to_goal)) | (rng.random(n) < 0.01)
    team = np.array(["AWY", "HOM"])
    seconds = np.sort(rng.integers(1, 1801, (games * 2, snaps)), axis=1)[:, ::-1].reshape(-1)
    return pd.DataFrame(
        {
            "game_id": np.repeat([f"g{game}" for game in range(games)], 2 * snaps),
            "season": 2026,
            "game_half": np.tile(np.repeat(["Half1", "Half2"], snaps), games),
            "half_seconds_remaining": seconds.astype(float),
            "play_type": kind,
            "down": down,
            "ydstogo": rng.integers(1, 15, n),
            "yardline_100": to_goal.astype(float),
            "score_differential": rng.integers(-20, 21, n).astype(float),
            "posteam": team[offense],
            "defteam": team[1 - offense],
            "yards_gained": gained.astype(float),
            "air_yards": np.where(thrown & ~sack, air, np.nan),
            "yards_after_catch": np.where(caught, after, np.nan),
            "complete_pass": caught.astype(float),
            "interception": (thrown & ~sack & ~caught & (rng.random(n) < 0.1)).astype(float),
            "sack": sack.astype(float),
            "fumble_lost": fumbled.astype(float),
            "touchdown": scored.astype(float),
            "td_team": np.where(scored, team[np.where(fumbled, 1 - offense, offense)], None),
            "return_yards": rng.integers(0, 30, n).astype(float),
            "field_goal_result": np.where(rng.random(n) < 0.8, "made", "missed"),
            "penalty_yards": np.where(kind == "no_play", rng.integers(5, 16, n), np.nan),
            "penalty_team": team[rng.integers(0, 2, n)],
            "first_down_penalty": (rng.random(n) < 0.3).astype(float),
            "qb_scramble": ((kind == "run") & (rng.random(n) < 0.1)).astype(float),
            "two_point_attempt": ((kind == "extra_point") & (rng.random(n) < 0.2)).astype(float),
            "two_point_conv_result": np.where(rng.random(n) < 0.5, "success", "failure"),
            "extra_point_result": np.where(rng.random(n) < 0.94, "good", "failed"),
            "receiver_player_id": np.where(
                thrown & ~sack & (rng.random(n) > 0.03), rng.choice(["RB", "WR", "TE"], n), None
            ),
            "rusher_player_id": np.where(kind == "run", rng.choice(["RB", "WR", "QB"], n), None),
        }
    )


@pytest.fixture(scope="module")
def fitted():
    positions = pd.Series({"RB": "RB", "WR": "WR", "TE": "TE", "QB": "QB"})
    return fit.fit(_synthetic_pbp(), positions)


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
        strength=np.zeros(2),
        kick_odds=1.0,
        playoff=False,
    )


@pytest.fixture(scope="module")
def draws(inputs):
    return simulate(inputs, N_SIMS, np.random.default_rng(7))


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


def test_only_the_regular_season_ends_level(inputs, draws):
    playoff = simulate(replace(inputs, playoff=True), N_SIMS, np.random.default_rng(7))

    assert (playoff.score[:, 0] != playoff.score[:, 1]).all()
    assert draws.box.dtype == np.int16
