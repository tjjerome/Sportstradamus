"""What a simulated hockey game draws before the first faceoff.

Who plays and who starts in net, how the night's ice time is dealt, and how the night leans
each skater's shots, blocks and hits and each side's shots. They are drawn once per simulated
game and held for all of it.
"""

from dataclasses import dataclass

import numpy as np

from sportstradamus.simulation import roster
from sportstradamus.simulation.hockey.inputs import HockeyInputs

# The skaters a side dresses, forwards then defense.
DRESSED = np.array([12, 6])


@dataclass(frozen=True)
class Pregame:
    """One row per simulated game.

    Attributes:
        ice: (games, players) how many of his side's five skaters each is, on average; 0 for
            one who sits and for a goalie.
        shot_lean: (games, players) scale on each skater's shots.
        block_lean: The same on his blocks.
        hit_lean: The same on his hits.
        goalie: (games, 2) the player in net for each side at the start.
        relief: (games, 2) the one who replaces him.
        flow: (games, 2) scale on each side's saved shots.
        active: (games, players) whether each skater plays.
    """

    ice: np.ndarray
    shot_lean: np.ndarray
    block_lean: np.ndarray
    hit_lean: np.ndarray
    goalie: np.ndarray
    relief: np.ndarray
    flow: np.ndarray
    active: np.ndarray


def draw_pregame(inputs: HockeyInputs, n_sims: int, rng: np.random.Generator) -> Pregame:
    """Draw every simulated game's lineups, goalies, ice time and leans."""
    n_players, tables = len(inputs.players), inputs.tables
    active = roster.active(
        rng.random((n_sims, n_players)), inputs.play_chance, inputs.promoted_chance, inputs.ahead
    )
    night = rng.standard_normal((n_sims, n_players))
    goalie, relief = _in_net(inputs, rng.random((n_sims, 2)))

    def lean(spread: float, width: int) -> np.ndarray:
        """Scales of mean 1, spread so far on the log scale."""
        return np.exp(spread * rng.standard_normal((n_sims, width)) - spread**2 / 2)

    return Pregame(
        ice=ice_time(inputs, active, night),
        shot_lean=lean(tables.shot_sd, n_players),
        block_lean=lean(tables.block_sd, n_players),
        hit_lean=lean(tables.hit_sd, n_players),
        goalie=goalie,
        relief=relief,
        flow=lean(tables.flow_sd, 2),
        active=active,
    )


def ice_time(inputs: HockeyInputs, active: np.ndarray, night: np.ndarray) -> np.ndarray:
    """Each skater's part of his side's five on the ice, forwards and defense summing to theirs.

    A skater's ice moves with the night by his tier's spread. A side's forwards and its
    defense are each scaled to the part of the five the league has out, so what a sitting
    skater leaves goes to the others of his group by their own ice, less what goes to a
    newcomer: a side that comes up short of ``DRESSED`` dresses one for each place, whose ice
    its ``other`` slots hold.
    """
    spare = inputs.spare
    regular = (inputs.group >= 0) & ~spare
    ice = inputs.ice * np.exp(inputs.tables.ice_spread[inputs.tier] * night) * active
    for side in range(2):
        mine = inputs.team == side
        dressed = np.column_stack(
            [(active & (mine & regular & (inputs.group == part))).sum(axis=1) for part in range(2)]
        )
        # Eleven forwards and seven defensemen are a full bench too.
        short = np.maximum(DRESSED.sum() - dressed.sum(axis=1), 0)
        defense = np.minimum(np.maximum(DRESSED[1] - dressed[:, 1], 0), short)
        for part, places in enumerate((short - defense, defense)):
            of_part = mine & (inputs.group == part)
            slot = np.flatnonzero(of_part & spare)[0]
            ice[:, slot] = places * inputs.ice[slot]
            dealt = ice[:, of_part].sum(axis=1, keepdims=True)
            ice[:, of_part] *= inputs.group_ice[part] / dealt
    return ice


def _in_net(inputs: HockeyInputs, uniform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each side's starter by the goalies' chances to start, and the likeliest of the rest.

    A side that lists one goalie, as a new team does before anybody has been in net for it,
    has him for both.
    """
    starter, relief = (np.empty(uniform.shape, dtype=np.int64) for _ in range(2))
    for side in range(2):
        goalies = np.flatnonzero((inputs.team == side) & (inputs.group < 0))
        chance = inputs.start_chance[goalies]
        order = goalies[np.argsort(-chance, kind="stable")]
        reached = np.cumsum(chance) / chance.sum()
        starter[:, side] = goalies[(uniform[:, [side]] >= reached[:-1]).sum(axis=1)]
        # The second likeliest, or the only one.
        behind = order[:2][-1]
        relief[:, side] = np.where(starter[:, side] == order[0], behind, order[0])
    return starter, relief
