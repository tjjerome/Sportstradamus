"""How each kind of football snap resolves, for the simulated games that drew it.

Each resolver takes the rows of a ``Snap`` that drew its call, writes what the play did back
into the snap (yards, clock, a change of hands) and credits the players in the box score.
"""

from dataclasses import dataclass

import numpy as np

from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.inputs import FootballInputs
from sportstradamus.simulation.football.pregame import Pregame
from sportstradamus.simulation.sampling import (
    draw_category,
    draw_values,
    round_randomly,
    scale_odds,
)
from sportstradamus.stats.nfl import (
    NFL_FANTASY_FUMBLE_POINTS,
    NFL_FANTASY_RECEPTION_POINTS,
    NFL_FANTASY_WEIGHTS,
)

# Base stats of the box score, under the gamelog's names.
STATS = (
    "attempts", "completions", "passing yards", "passing tds", "interceptions", "sacks taken",
    "passing first downs", "carries", "rushing yards", "rushing tds", "targets", "receptions",
    "receiving yards", "receiving tds", "fumbles lost",
)  # fmt: skip
(
    ATTEMPTS, COMPLETIONS, PASSING_YARDS, PASSING_TDS, INTERCEPTIONS, SACKS_TAKEN,
    PASSING_FIRST_DOWNS, CARRIES, RUSHING_YARDS, RUSHING_TDS, TARGETS, RECEPTIONS,
    RECEIVING_YARDS, RECEIVING_TDS, FUMBLES_LOST,
) = range(len(STATS))  # fmt: skip
# Fantasy points per unit of each market they count, by fantasy market. The gamelog's
# formula also pays two points for a two-point conversion, which the box score does not hold.
SCORING = {
    market: NFL_FANTASY_WEIGHTS
    | {"receptions": catch, "fumbles lost": NFL_FANTASY_FUMBLE_POINTS[market]}
    for market, catch in NFL_FANTASY_RECEPTION_POINTS.items()
}

# Columns of the uniform block every snap draws from. Two draws share a column only where
# one snap cannot need both.
(
    U_FLAG, U_CALL, U_PASS, U_SPLIT, U_WHO, U_YARDS, U_ROUND, U_CATCH, U_AFTER, U_AFTER_ROUND,
    U_TURNOVER, U_RETURN, U_CLOCK, U_CLOCK_ROUND, U_TRY, U_TRY_GOOD, U_KICKOFF, U_REKICK,
    U_RELIEF,
) = range(19)  # fmt: skip
N_UNIFORMS = 19

RED_ZONE = 20
# A kneel-down is scored as a one-yard loss by the quarterback.
KNEEL_YARDS = -1
# A field goal is kicked from this far behind the line, where a miss hands the ball over.
KICK_SPOT = 7
# Yards to the goal after a touchback, and the nearest a missed kick can leave the defense.
TOUCHBACK = 80


@dataclass
class Box:
    """Running box score of every simulated game.

    ``totals`` is (games, players + 1, stats); the extra player is the sink a thrown-away
    pass is charged to.
    """

    totals: np.ndarray

    def credit(self, game: np.ndarray, player: np.ndarray, stat: int, amount) -> None:
        """Add ``amount`` to one stat of one player in each of ``game``'s simulations."""
        _, width, n_stats = self.totals.shape
        self.totals.reshape(-1)[(game * width + player) * n_stats + stat] += amount


@dataclass
class Snap:
    """One snap of every live simulated game: the situation going in and what the play did.

    Attributes:
        inputs, pregame, box: The game, its pregame draws and the running box score.
        game: Simulation index of each live game.
        key: ``game * 2 + offense``, the row of a per-team pregame draw.
        offense: Team with the ball.
        passer: Player index of its quarterback: the starter, or his relief once he has left.
        down, togo, to_goal: The situation.
        uniform: (live games, ``N_UNIFORMS``) uniform draws.
        gain: Yards the offense moved.
        clock: ``situation`` clock class the play left.
        takeover: Yards to the goal the defense starts with after an interception, punt or
            missed kick; 0 where it scored on the return, -1 where none of those happened.
        fumbled: A fumble lost where the play ended.
        kick_good: A made field goal.
        awarded: A first down by penalty.
        replayed: The down is played again.
    """

    inputs: FootballInputs
    pregame: Pregame
    box: Box
    game: np.ndarray
    key: np.ndarray
    offense: np.ndarray
    passer: np.ndarray
    down: np.ndarray
    togo: np.ndarray
    to_goal: np.ndarray
    uniform: np.ndarray
    gain: np.ndarray
    clock: np.ndarray
    takeover: np.ndarray
    fumbled: np.ndarray
    kick_good: np.ndarray
    awarded: np.ndarray
    replayed: np.ndarray


def resolve_dropbacks(snap: Snap, rows: np.ndarray) -> None:
    """Split dropbacks into sacks, scrambles and throws, and resolve each."""
    tables, pregame = snap.inputs.tables, snap.pregame
    key = snap.key[rows]
    cell = sit.dropback_cell(snap.down[rows], snap.togo[rows], snap.to_goal[rows])
    sack = tables.sack_rate[cell] * pregame.sack_rate[key]
    scramble = tables.scramble_rate[cell] * pregame.scramble_rate[key]
    split = snap.uniform[rows, U_SPLIT]
    sacked = split < sack
    scrambled = ~sacked & (split < sack + scramble)
    _sacks(snap, rows[sacked])
    _scrambles(snap, rows[scrambled])
    _throws(snap, rows[~sacked & ~scrambled])


def _sacks(snap: Snap, rows: np.ndarray) -> None:
    tables = snap.inputs.tables
    passer = snap.passer[rows]
    fumbled = snap.uniform[rows, U_TURNOVER] < tables.sack_fumble
    snap.gain[rows] = draw_values(
        tables.sack_yards, sit.field_cell(snap.to_goal[rows]), snap.uniform[rows, U_YARDS]
    )
    snap.clock[rows] = sit.SACK
    snap.fumbled[rows] = fumbled
    snap.box.credit(snap.game[rows], passer, SACKS_TAKEN, 1)
    snap.box.credit(snap.game[rows], passer, FUMBLES_LOST, fumbled)


def _scrambles(snap: Snap, rows: np.ndarray) -> None:
    tables = snap.inputs.tables
    yards = draw_values(
        tables.scramble_yards, sit.field_cell(snap.to_goal[rows]), snap.uniform[rows, U_YARDS]
    )
    yards = _scaled(yards, snap.pregame.rush_scale[snap.key[rows]], snap.uniform[rows, U_ROUND])
    _carry(snap, rows, snap.passer[rows], yards, tables.run_fumble[sit.RUSHER_GROUP["QB"]])


def resolve_runs(snap: Snap, rows: np.ndarray) -> None:
    """Designed runs: who carries, and how far."""
    inputs, pregame = snap.inputs, snap.pregame
    key, to_goal = snap.key[rows], snap.to_goal[rows]
    slot = draw_category(
        pregame.carry_cumulative[key * 2 + (to_goal <= RED_ZONE)], snap.uniform[rows, U_WHO]
    )
    carrier = pregame.carry_slot[snap.offense[rows], slot]
    # The starter's designed runs are his relief's once he has left.
    carrier = np.where(carrier == pregame.quarterback[key], snap.passer[rows], carrier)
    group = inputs.rusher_group[carrier]
    yards = draw_values(
        inputs.tables.run_yards,
        sit.yardage_cell(group, snap.togo[rows], to_goal),
        snap.uniform[rows, U_YARDS],
    )
    scale = inputs.rush_scale[carrier] * pregame.rush_scale[key]
    yards = _scaled(yards, scale, snap.uniform[rows, U_ROUND])
    _carry(snap, rows, carrier, yards, inputs.tables.run_fumble[group])


def resolve_kneels(snap: Snap, rows: np.ndarray) -> None:
    """Kneel-downs: a one-yard loss by the quarterback that keeps the clock running."""
    _carry(snap, rows, snap.passer[rows], np.full(rows.size, KNEEL_YARDS), 0.0)
    snap.clock[rows] = sit.KNELT


def _scaled(yards: np.ndarray, scale: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """``yards`` with its gains multiplied by ``scale``; a loss stands as drawn."""
    return np.where(yards > 0, round_randomly(yards * scale, uniform), yards)


def _carry(snap: Snap, rows: np.ndarray, carrier: np.ndarray, yards: np.ndarray, fumble) -> None:
    """Write a carry of ``yards`` (capped at the goal line) by ``carrier`` into the snap."""
    to_goal = snap.to_goal[rows]
    gain = np.minimum(yards, to_goal)
    scored = gain == to_goal
    fumbled = ~scored & (snap.uniform[rows, U_TURNOVER] < fumble)
    snap.gain[rows] = gain
    snap.clock[rows] = sit.RUSH
    snap.fumbled[rows] = fumbled
    game = snap.game[rows]
    snap.box.credit(game, carrier, CARRIES, 1)
    snap.box.credit(game, carrier, RUSHING_YARDS, gain)
    snap.box.credit(game, carrier, RUSHING_TDS, scored)
    snap.box.credit(game, carrier, FUMBLES_LOST, fumbled)


def _throws(snap: Snap, rows: np.ndarray) -> None:
    """Throws: the target, the depth, the catch, the run after it, or the interception."""
    inputs, tables, pregame = snap.inputs, snap.inputs.tables, snap.pregame
    key, to_goal, togo = snap.key[rows], snap.to_goal[rows], snap.togo[rows]
    uniform = snap.uniform[rows]
    slot = draw_category(
        pregame.target_cumulative[key * 2 + (to_goal <= RED_ZONE)], uniform[:, U_WHO]
    )
    target = pregame.target_slot[snap.offense[rows], slot]
    aimed = target < len(inputs.players)
    group = inputs.receiver_group[target]

    air = draw_values(tables.air_yards, sit.yardage_cell(group, togo, to_goal), uniform[:, U_YARDS])
    # A throw that would carry past the goal line comes down in the end zone, and is as
    # deep as the field lets it be.
    air = np.minimum(_scaled(air, inputs.depth_scale[target], uniform[:, U_ROUND]), to_goal)
    depth = sit.air_bucket(air)
    cell = sit.catch_cell(group, sit.room_cell(to_goal, air), depth)
    catch_chance = scale_odds(
        tables.completion[cell], pregame.completion_odds[key] * inputs.catch_odds[target]
    )
    caught = aimed & (uniform[:, U_CATCH] < catch_chance)
    after = draw_values(tables.after_catch, cell, uniform[:, U_AFTER])
    after = _scaled(
        after, inputs.after_catch_scale[target] * pregame.pass_scale[key], uniform[:, U_AFTER_ROUND]
    )
    gain = np.minimum(air + after, to_goal) * caught
    scored = caught & (gain == to_goal)
    picked = (
        aimed
        & ~caught
        & (uniform[:, U_TURNOVER] < tables.interception[depth] * pregame.interception_rate[key])
    )
    fumbled = caught & ~scored & (uniform[:, U_TURNOVER] < tables.catch_fumble)
    caught_at = to_goal - air
    runback = draw_values(tables.interception_return, 0, uniform[:, U_RETURN])
    intercepted_at = np.where(caught_at <= 0, TOUCHBACK, np.clip(100 - caught_at - runback, 0, 99))

    snap.gain[rows] = gain
    snap.clock[rows] = np.where(caught, sit.COMPLETE, sit.INCOMPLETE)
    snap.fumbled[rows] = fumbled
    snap.takeover[rows] = np.where(picked, intercepted_at, -1)
    game, passer = snap.game[rows], snap.passer[rows]
    box = snap.box
    box.credit(game, passer, ATTEMPTS, 1)
    box.credit(game, passer, COMPLETIONS, caught)
    box.credit(game, passer, PASSING_YARDS, gain)
    box.credit(game, passer, PASSING_TDS, scored)
    box.credit(game, passer, INTERCEPTIONS, picked)
    box.credit(game, passer, PASSING_FIRST_DOWNS, caught & (gain >= togo))
    box.credit(game, target, TARGETS, 1)
    box.credit(game, target, RECEPTIONS, caught)
    box.credit(game, target, RECEIVING_YARDS, gain)
    box.credit(game, target, RECEIVING_TDS, scored)
    box.credit(game, target, FUMBLES_LOST, fumbled)


def resolve_punts(snap: Snap, rows: np.ndarray) -> None:
    """Punts: where the receiving team takes over, a return for a score included."""
    to_goal = snap.to_goal[rows]
    net = draw_values(
        snap.inputs.tables.punt_net, sit.punt_cell(to_goal), snap.uniform[rows, U_YARDS]
    )
    landed = to_goal - net
    snap.takeover[rows] = np.where(landed < 1, TOUCHBACK, np.clip(100 - landed, 0, 99))
    snap.clock[rows] = sit.PUNTED


def resolve_field_goals(snap: Snap, rows: np.ndarray) -> None:
    """Field goals: good, or the defense's ball where it was kicked."""
    to_goal = snap.to_goal[rows]
    chance = scale_odds(
        snap.inputs.tables.field_goal[to_goal + sit.KICK_DEPTH], snap.inputs.kick_odds
    )
    good = snap.uniform[rows, U_CATCH] < chance
    snap.kick_good[rows] = good
    snap.takeover[rows] = np.where(good, -1, np.minimum(100 - to_goal - KICK_SPOT, TOUCHBACK))
    snap.clock[rows] = sit.KICKED


def resolve_penalties(snap: Snap, rows: np.ndarray) -> None:
    """Flags that wipe the play out: the yards walked off and whether the chains move."""
    tables, uniform, to_goal = snap.inputs.tables, snap.uniform[rows], snap.to_goal[rows]
    on_defense = uniform[:, U_SPLIT] < tables.penalty_on_defense
    yards = draw_values(tables.penalty_yards, on_defense.astype(np.intp), uniform[:, U_YARDS])
    room = np.where(on_defense, to_goal, 100 - to_goal)
    yards = np.where(yards >= room, room // 2, yards)
    snap.gain[rows] = np.where(on_defense, yards, -yards)
    snap.awarded[rows] = on_defense & (uniform[:, U_CATCH] < tables.penalty_first_down)
    snap.replayed[rows] = True
    snap.clock[rows] = sit.FLAGGED
