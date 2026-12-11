"""A made-up basketball matchup at about the league's rates, for the engine's tests."""

import numpy as np

from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.inputs import BasketballInputs
from sportstradamus.simulation.basketball.tables import compile_tables

# Each team: five starters, four off the bench by falling minutes, and its ``other`` slot.
MINUTES = np.array([34.0, 34, 34, 34, 34, 22, 18, 14, 10, 4])
TEAM_SIZE = len(MINUTES)
STAR, SIXTH, DEEP, OTHER = 0, 5, 8, TEAM_SIZE - 1
HOME_STAR = TEAM_SIZE
TIERS = 6
TIER = np.searchsorted([5, 12, 20, 28, 34], MINUTES, side="right")


def seconds_pmf(mean: float, longest: int = 40) -> np.ndarray:
    """A play's seconds, spread like a Poisson count around ``mean``."""
    seconds = np.arange(longest)
    weights = np.exp(-((seconds - mean) ** 2) / (2 * mean))
    return weights / weights.sum()


def fitted_tables() -> dict[str, np.ndarray]:
    return {
        "seconds": np.stack([seconds_pmf(14.0), seconds_pmf(6.0)]),
        "and_one": np.array([0.035, 0.008]),
        "three_shots": np.array(0.04),
        "assisted": np.array([0.85, 1.35]),
        "blocked": np.array([1.4, 0.3]),
        "charge": np.array(0.12),
        "loose_foul": np.array(0.06),
        "free_throw_board": np.array(0.45),
        "team_board": np.array([0.03, 0.03]),
        "bench_margins": np.array([15.0, 25.0]),
        "bench": np.ones((3, TIERS)),
        "minutes_spread": np.full(TIERS, 0.25),
        "minutes_stretch": np.array([2.0, 1.6, 1.2, 1.0, 0.8, 0.6]),
    }


def game_inputs() -> BasketballInputs:
    n_players = 2 * TEAM_SIZE
    each = np.ones(n_players)
    return BasketballInputs(
        league="NBA",
        tables=compile_tables(fitted_tables()),
        rules=pl.RULES["NBA"],
        teams=("AWY", "HOM"),
        players=tuple(f"{side}{slot}" for side in "AH" for slot in range(TEAM_SIZE)),
        team=np.repeat([0, 1], TEAM_SIZE),
        other=np.array([OTHER, TEAM_SIZE + OTHER]),
        play_chance=each,
        promoted_chance=each,
        ahead=np.zeros((n_players, n_players), dtype=bool),
        seconds=np.tile(MINUTES * 60, 2),
        tier=np.tile(TIER, 2),
        usage=0.2 * each,
        turnover=0.124 * each,
        trip=0.09 * each,
        three=0.42 * each,
        make=np.tile([0.545, 0.36], (n_players, 1)),
        free_throw=0.78 * each,
        assist=0.155 * each,
        offensive_board=0.045 * each,
        defensive_board=0.142 * each,
        steal=0.11 * each,
        block=0.02 * each,
        foul=each,
        pace=np.ones(2),
        pace_allowed=np.ones(2),
        turnovers_forced=np.ones(2),
        trips_allowed=np.ones(2),
        threes_allowed=np.ones(2),
        makes_allowed=np.ones((2, 2)),
        strength=np.zeros(2),
    )
