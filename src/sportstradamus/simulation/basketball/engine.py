"""The basketball engine: a game's pregame draws, then its simulated games played out."""

from dataclasses import astuple

import numpy as np

from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.inputs import BasketballInputs
from sportstradamus.simulation.basketball.pregame import draw_pregame
from sportstradamus.simulation.draws import GameDraws


def simulate(inputs: BasketballInputs, n_sims: int, rng: np.random.Generator) -> GameDraws:
    """Play ``n_sims`` simulated games of one matchup.

    Args:
        inputs: The game.
        n_sims: Simulated games.
        rng: The game's generator; one seed gives one set of games.
    """
    pregame = draw_pregame(inputs, n_sims, rng)
    tables, n_players = inputs.tables, len(inputs.players)
    # One more player than the game lists: the rebound no player is credited.
    box = np.zeros((n_sims, n_players + 1, len(pl.STATS)), dtype=np.int16)
    first_box = np.zeros_like(box)
    score = np.zeros((n_sims, 2), dtype=np.int16)
    first_score = np.zeros_like(score)
    # The loop is compiled once per set of array types, so each array goes in as one type
    # whatever a caller built it as.
    rates = (
        inputs.turnover, inputs.trip, inputs.three, inputs.make, inputs.free_throw,
        inputs.assist, inputs.block, inputs.steal, inputs.foul, inputs.offensive_board,
        inputs.defensive_board, inputs.and_one, inputs.technical,
    )  # fmt: skip
    defenses = (
        inputs.turnovers_forced, inputs.trips_allowed, inputs.threes_allowed,
        inputs.makes_allowed,
    )  # fmt: skip
    table = (
        tables.seconds, tables.began_make, tables.lead_pull, tables.and_one, tables.three_shots,
        tables.assisted, tables.blocked, tables.charge, tables.loose_foul, tables.technical,
        tables.free_throw_board, tables.team_board, tables.bench_margins, tables.bench,
        tables.late,
    )  # fmt: skip
    pl.play_games(
        rng.integers(0, 2**63, n_sims, dtype=np.uint64),
        (pregame.active, pregame.share, pregame.usage, pregame.form, pregame.pace),
        (
            np.ascontiguousarray(inputs.team, dtype=np.int64),
            np.ascontiguousarray(inputs.tier, dtype=np.int64),
            np.isin(np.arange(n_players), inputs.other),
        ),
        tuple(np.ascontiguousarray(rate, dtype=np.float64) for rate in rates),
        tuple(np.ascontiguousarray(defense, dtype=np.float64) for defense in defenses),
        tuple(
            np.ascontiguousarray(field, dtype=np.float64) if np.ndim(field) else float(field)
            for field in table
        ),
        astuple(inputs.rules),
        box,
        first_box,
        score,
        first_score,
    )
    return GameDraws(
        league=inputs.league,
        teams=inputs.teams,
        players=inputs.players,
        side=inputs.team,
        stats=pl.STATS,
        box=box[:, :n_players],
        first_box=first_box[:, :n_players],
        score=score,
        first_score=first_score,
        played=box[:, :n_players, pl.SEC] > 0,
        tilt=pregame.tilt,
        scoring=pl.SCORING,
        lean=pregame.lean,
    )
