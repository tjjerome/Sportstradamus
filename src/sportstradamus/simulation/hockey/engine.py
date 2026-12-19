"""The hockey engine: a game's pregame draws, then its simulated games played out."""

import numpy as np

from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.hockey import plays as pl
from sportstradamus.simulation.hockey.inputs import HockeyInputs
from sportstradamus.simulation.hockey.pregame import draw_pregame
from sportstradamus.simulation.hockey.tables import PLAYED

# The leans drawn before a game, by the field of ``HockeyTables`` that spreads each: a column
# a player, and for the last a column a side.
LEANS = ("shot_sd", "block_sd", "hit_sd", "flow_sd")


def simulate(inputs: HockeyInputs, n_sims: int, rng: np.random.Generator) -> GameDraws:
    """Play ``n_sims`` simulated games of one matchup.

    Args:
        inputs: The game.
        n_sims: Simulated games.
        rng: The game's generator; one seed gives one set of games.
    """
    pregame = draw_pregame(inputs, n_sims, rng)
    n_players = len(inputs.players)
    box, first_box = (np.zeros((n_sims, n_players, len(pl.STATS)), np.int16) for _ in range(2))
    score, first_score = (np.zeros((n_sims, 2), np.int16) for _ in range(2))
    count, exposure = (np.zeros((n_sims, 2, pl.STREAMS)) for _ in range(2))
    loads = np.array([1.0, inputs.tables.save_load])
    rates = (
        inputs.shot, inputs.power_play_shot, inputs.finish, inputs.assist,
        inputs.power_play_assist, inputs.block, inputs.hit, inputs.faceoff, inputs.faceoff_win,
    )  # fmt: skip
    sides = (
        inputs.speed, inputs.power_play, inputs.goals_allowed,
        np.exp(np.multiply.outer(inputs.strength, loads)),
    )  # fmt: skip
    pl.play_games(
        rng.integers(0, 2**63, n_sims, dtype=np.uint64),
        (
            pregame.ice, pregame.shot_lean, pregame.block_lean, pregame.hit_lean,
            pregame.goalie, pregame.relief, pregame.flow,
        ),
        tuple(
            np.ascontiguousarray(each, dtype=np.int64)
            for each in (inputs.team, inputs.role, [0, (inputs.team == 0).sum(), n_players])
        ),
        # The loop is compiled once per set of array types, so each array goes in as one type
        # whatever a caller built it as.
        tuple(np.ascontiguousarray(rate, dtype=np.float64) for rate in rates),
        tuple(np.ascontiguousarray(each, dtype=np.float64) for each in sides),
        tuple(getattr(inputs.tables, name) for name in PLAYED),
        not inputs.playoff,
        box,
        first_box,
        score,
        first_score,
        count,
        exposure,
    )  # fmt: skip
    # Each engine hands the core its own arrays under the names ``GameDraws`` asks.
    # pylint: disable=duplicate-code
    return GameDraws(
        league=inputs.league,
        teams=inputs.teams,
        players=inputs.players,
        side=inputs.team,
        stats=pl.STATS,
        box=box,
        first_box=first_box,
        score=score,
        first_score=first_score,
        played=np.where(inputs.group < 0, box[:, :, pl.SEC] > 0, pregame.active),
        tilt=count @ loads,
        scoring=pl.SCORING,
        exposure=exposure,
        loads=loads,
        lean=np.log(
            np.hstack([pregame.shot_lean, pregame.block_lean, pregame.hit_lean, pregame.flow])
        ),
    )


def lean_of(draws: GameDraws, name: str) -> np.ndarray:
    """One of ``LEANS``' columns of ``draws.lean``, on the log scale."""
    first = LEANS.index(name) * len(draws.players)
    return draws.lean[:, first : first + len(draws.players)]
