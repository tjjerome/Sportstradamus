"""The baseball engine: a game's batting orders drawn, then its simulated games played out."""

import numpy as np

from sportstradamus.simulation.baseball import plays as pl
from sportstradamus.simulation.baseball.inputs import BaseballInputs
from sportstradamus.simulation.baseball.tables import PLAYED
from sportstradamus.simulation.draws import GameDraws

# ``game_lines.EARLY_WINDOWS``' name of the first five innings.
FIVE_INNINGS = "f5"
# The least share of a game's drawn orders a batter is priced on. Of 10,000 games, a price read
# off fewer than 500 moves by 0.03 and more from one seed to the next, where a regular's moves
# by 0.006.
MIN_START_SHARE = 0.05


def simulate(inputs: BaseballInputs, n_sims: int, rng: np.random.Generator) -> GameDraws:
    """Play ``n_sims`` simulated games of one matchup.

    Args:
        inputs: The game.
        n_sims: Simulated games.
        rng: The game's generator; one seed gives one set of games.
    """
    order = np.stack(
        [
            orders[rng.choice(len(weight), n_sims, p=weight)]
            for orders, weight in zip(inputs.orders, inputs.order_weight, strict=True)
        ],
        axis=1,
    )
    n_players = len(inputs.players)
    box, first_box = (np.zeros((n_sims, n_players, len(pl.STATS)), np.int16) for _ in range(2))
    score, first_score, five_score = (np.zeros((n_sims, 2), np.int16) for _ in range(3))
    count, exposure = (np.zeros((n_sims, 2, pl.STREAMS)) for _ in range(2))
    loads = inputs.tables.loads
    speed = np.ones((2, len(pl.KINDS)))
    speed[:, : pl.STREAMS] = np.exp(np.multiply.outer(inputs.strength, loads))
    pl.play_games(
        rng.integers(0, 2**63, n_sims, dtype=np.uint64),
        # The loop is compiled once per set of array types, so each array goes in as one type
        # whatever a caller built it as.
        np.ascontiguousarray(order, dtype=np.int64),
        np.array([inputs.bench, inputs.mound], dtype=np.int64),
        np.ascontiguousarray(inputs.usual, dtype=np.float64),
        np.ascontiguousarray(inputs.matchup, dtype=np.float64),
        speed,
        np.ascontiguousarray(inputs.running, dtype=np.float64),
        tuple(getattr(inputs.tables, name) for name in PLAYED),
        not inputs.playoff,
        box,
        first_box,
        score,
        first_score,
        five_score,
        count,
        exposure,
    )
    played = np.zeros((n_sims, n_players), bool)
    np.put_along_axis(played, order.reshape(n_sims, -1), True, axis=1)
    played[:, inputs.mound] = True
    played[:, inputs.bench] = False
    played[:, played.mean(axis=0) < MIN_START_SHARE] = False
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
        played=played,
        tilt=count @ loads,
        scoring=pl.SCORING,
        extra_scores={FIVE_INNINGS: five_score},
        exposure=exposure,
        loads=loads,
    )
