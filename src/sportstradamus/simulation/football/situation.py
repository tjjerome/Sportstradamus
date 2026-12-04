"""The situation grid football's play tables are cut on, shared by the fit and the engine.

A snap's situation is its down, yards to go, yards to the goal, the offense's score margin and
the clock. Each is cut into a few buckets; the fit counts plays per cell and the engine looks
its state up in the same cells, so the two can never disagree about an edge.
"""

import numpy as np

# What a snap resolves to. PENALTY is the pre-snap flag the engine draws ahead of the call.
PASS, RUN, PUNT, FIELD_GOAL, KNEEL, PENALTY = range(6)
N_CALLS = 5

# What a play leaves the game clock doing until the next snap.
INCOMPLETE, COMPLETE, RUSH, SACK, CHANGE, PUNTED, KICKED, FLAGGED, KNELT = range(9)
N_CLOCK_CLASSES = 9

# Position groups that share a table: receivers for air yards, completion and yards after
# the catch; rushers for run yards. A position not listed reads the first group.
RECEIVER_GROUP = {"RB": 0, "WR": 1, "TE": 2}
RUSHER_GROUP = {"RB": 0, "WR": 1, "TE": 1, "QB": 2}
N_GROUPS = 3

# Yards to go: 1 | 2-3 | 4-6 | 7-10 | 11+.
TOGO_EDGES = (2, 4, 7, 11)
# Yards to the goal: 1-3 | 4-10 | 11-20 | 21-37 | 38-50 | 51-80 | 81-94 | 95-99. 37 is the
# edge of field-goal range (a 55-yard kick); inside its own 5 an offense calls to get out.
ZONE_EDGES = (4, 11, 21, 38, 51, 81, 95)
# Offense's margin: <=-17 | -16..-9 | -8..-4 | -3..-1 | 0 | 1..3 | 4..8 | 9..16 | >=17, the
# scores a field goal or a touchdown changes hands at.
MARGIN_EDGES = (-16, -8, -3, 0, 1, 4, 9, 17)
# Seconds left in the half where the clock starts to drive the call: one last play (10
# seconds), the final 35 seconds, two minutes, five minutes, and (second half) the fourth
# quarter. Overtime reads the second half's buckets, so its last minutes are played as a tied
# fourth quarter's are.
HALF_ENDGAME_EDGES = (11, 36, 121)
GAME_ENDGAME_EDGES = (11, 36, 121, 301, 901)
N_CLOCKS = 10
# Inside this many seconds a team manages the time left at its next snap rather than the
# time a play takes, so the clock table there is cut on the time left, in bins this wide.
CLOSING_SECONDS = HALF_ENDGAME_EDGES[1] - 1
CLOSING_BIN = 5
N_CLOSING_BINS = CLOSING_SECONDS // CLOSING_BIN
# Clock buckets with no hurry in them: the first half, the third quarter and the fourth
# before its last five minutes.
UNHURRIED_CLOCKS = (0, 4, 5)
N_TEMPOS = N_CLOCKS * 6

# Whether each margin bucket trails (0), is level (1) or leads (2).
MARGIN_SIGN = np.array([0, 0, 0, 0, 1, 2, 2, 2, 2])
# A starting quarterback's relief is cut by the stage of the game (first half | third quarter
# | fourth quarter and overtime) and by his offense's margin (routed | down more than a score
# | within one | up more than one | routing): he is hurt at any time and rested or benched
# once a game is decided.
RELIEF_SHAPE = (3, 5)
_RELIEF_STAGE = np.array([0, 0, 0, 0, 1, 2, 2, 2, 2, 2])
_RELIEF_MARGIN = np.array([0, 1, 2, 2, 2, 2, 2, 3, 4])

# The coarser cut sparse cells fall back on: yards to go 1-3 | 4-6 | 7+, and yards to the
# goal inside field-goal range | 38-50 | 51-94 | 95+.
COARSE_TOGO = np.array([0, 0, 1, 2, 2])
COARSE_ZONE = np.array([0, 0, 0, 0, 1, 2, 2, 3])

# Yards to the goal for the yardage tables: 1-3 | 4-10 | 11-25 | 26-89 | 90+. The end zone
# ahead squeezes what a play can gain, and the one behind what it can lose.
FIELD_EDGES = (4, 11, 26, 90)
# Air yards: behind the line | 0-2 | 3-5 | 6-9 | 10-14 | 15-19 | 20-29 | 30+.
AIR_EDGES = (0, 3, 6, 10, 15, 20, 30)
N_AIR = 8

CALL_SHAPE = (4, len(TOGO_EDGES) + 1, len(ZONE_EDGES) + 1, len(MARGIN_EDGES) + 1, N_CLOCKS)
COARSE_SHAPE = (4, 3, 4, len(MARGIN_EDGES) + 1, N_CLOCKS)
YARDAGE_SHAPE = (N_GROUPS, len(FIELD_EDGES) + 1, 3)

# Yardage tables run from a 30-yard loss to a 99-yard gain.
YARD_FLOOR = -30
YARD_SIZE = 130
# A field goal travels the yards to the goal plus the end zone and the hold.
KICK_DEPTH = 18
# Seconds left in a half at which the clock stops whatever the play did: the end of the
# first or third quarter, and the two-minute warning.
CLOCK_STOPPAGES = (900, 120)
# Lead of the scoring team after a touchdown, clipped, that the two-point choice is cut on.
TRY_MARGIN = 20
# Punting spots (yards to the goal): inside 45 | 45-54 | 55-64 | 65-74 | 75+.
PUNT_EDGES = (45, 55, 65, 75)

# No game reaches a margin past this; it only sizes the lookup.
_MAX_MARGIN = 80
_HALF_SECONDS = 1800

_TOGO = np.digitize(np.arange(100), TOGO_EDGES)
_ZONE = np.digitize(np.arange(101), ZONE_EDGES)
_FIELD = np.digitize(np.arange(101), FIELD_EDGES)
_AIR = np.digitize(np.arange(YARD_FLOOR, YARD_FLOOR + YARD_SIZE), AIR_EDGES)
_PUNT = np.digitize(np.arange(101), PUNT_EDGES)
_MARGIN = np.digitize(np.arange(-_MAX_MARGIN, _MAX_MARGIN + 1), MARGIN_EDGES)
_SECONDS = np.arange(_HALF_SECONDS + 1)
_SECOND_HALF_CLOCK = 9 - np.digitize(_SECONDS, GAME_ENDGAME_EDGES)
_CLOCK = np.stack(
    [3 - np.digitize(_SECONDS, HALF_ENDGAME_EDGES), _SECOND_HALF_CLOCK, _SECOND_HALF_CLOCK]
)


def clock_bucket(half: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    """Clock bucket 0..9: four for the first half, six for the second half and overtime.

    Args:
        half: 1, 2, or 3 for overtime.
        seconds: Seconds left in the half.
    """
    return _CLOCK[half - 1, np.clip(seconds, 0, _HALF_SECONDS)]


def margin_bucket(margin: np.ndarray) -> np.ndarray:
    """Bucket 0..8 of the offense's score margin."""
    return _MARGIN[np.clip(margin, -_MAX_MARGIN, _MAX_MARGIN) + _MAX_MARGIN]


def relief_cell(clock: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """Flat cell of the relief table, from the clock bucket and the offense's margin."""
    return _RELIEF_STAGE[clock] * RELIEF_SHAPE[1] + _RELIEF_MARGIN[margin_bucket(margin)]


def call_cell(
    down: np.ndarray, togo: np.ndarray, to_goal: np.ndarray, margin: np.ndarray, clock: np.ndarray
) -> np.ndarray:
    """Flat index into the play-call table (``CALL_SHAPE``) of each snap's situation.

    Args:
        down: 1..4.
        togo: Yards to a first down, 1..99.
        to_goal: Yards to the goal line, 1..99.
        margin: Offense's score less the defense's.
        clock: ``clock_bucket`` of the snap.
    """
    index = (down - 1, _TOGO[togo], _ZONE[to_goal], margin_bucket(margin), clock)
    return np.ravel_multi_index(index, CALL_SHAPE)


def tempo_cell(margin: np.ndarray, clock: np.ndarray, spot: np.ndarray) -> np.ndarray:
    """Index below ``N_TEMPOS`` of the pace the offense plays at.

    The clock bucket, whether it trails, is level or leads, and whether the play left the ball
    in field-goal range: a team that can kick stops the clock where another lets it run.

    Args:
        margin: Offense's score less the defense's before the snap.
        clock: ``clock_bucket`` of the snap.
        spot: Yards to the goal once the play's yards are counted.
    """
    return (clock * 3 + np.sign(margin) + 1) * 2 + (spot < ZONE_EDGES[3])


def closing_cell(
    clock_class: np.ndarray, margin: np.ndarray, spot: np.ndarray, seconds: np.ndarray
) -> np.ndarray:
    """Flat index into the closing-seconds table for a snap inside ``CLOSING_SECONDS``.

    Args:
        clock_class: What the play left the clock doing.
        margin: Offense's score less the defense's before the snap.
        spot: Yards to the goal once the play's yards are counted.
        seconds: Seconds left in the half at the snap, 1..``CLOSING_SECONDS``.
    """
    lead_and_range = (np.sign(margin) + 1) * 2 + (spot < ZONE_EDGES[3])
    return (clock_class * 6 + lead_and_range) * N_CLOSING_BINS + (seconds - 1) // CLOSING_BIN


def yardage_cell(group: np.ndarray, togo: np.ndarray, to_goal: np.ndarray) -> np.ndarray:
    """Flat index into a yardage table (``YARDAGE_SHAPE``): position group, field, distance."""
    return (group * YARDAGE_SHAPE[1] + _FIELD[to_goal]) * 3 + COARSE_TOGO[_TOGO[togo]]


def dropback_cell(down: np.ndarray, togo: np.ndarray, to_goal: np.ndarray) -> np.ndarray:
    """Index 0..11 of a dropback's sack and scramble rates.

    The distance, an early or late down, and whether the offense is backed up to its goal.
    """
    backed_up = to_goal >= FIELD_EDGES[-1]
    return (COARSE_TOGO[_TOGO[togo]] * 2 + (down >= 3)) * 2 + backed_up


def yard_index(yards: np.ndarray) -> np.ndarray:
    """Index of each yardage in a yardage table's support, clipped into the table."""
    return np.clip(yards.astype(int) - YARD_FLOOR, 0, YARD_SIZE - 1)


def air_bucket(air: np.ndarray) -> np.ndarray:
    """Bucket 0..7 of a throw's air yards (``AIR_EDGES``)."""
    return _AIR[air - YARD_FLOOR]


def completion_cell(group: np.ndarray, to_goal: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Flat index into the completion table: receiver group, field, ``air_bucket``."""
    return (group * YARDAGE_SHAPE[1] + _FIELD[to_goal]) * N_AIR + depth


def punt_cell(to_goal: np.ndarray) -> np.ndarray:
    """Index 0..4 of the spot a punt is kicked from (``PUNT_EDGES``)."""
    return _PUNT[to_goal]


def field_cell(to_goal: np.ndarray) -> np.ndarray:
    """Index 0..3 of the field a play has to work with (``FIELD_EDGES``)."""
    return _FIELD[to_goal]
