"""The football engine: every simulated game played snap by snap, all of them at once.

The state of each live simulated game sits in one entry of a set of arrays. Each pass of the
loop plays one snap in all of them: the call is drawn from the situation, the play is
resolved by ``plays``, and the down, the score, the ball and the clock move on. A game that
ends leaves the arrays, so the loop runs until none is left.
"""

from dataclasses import dataclass, fields

import numpy as np

from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.football import plays
from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.inputs import FootballInputs
from sportstradamus.simulation.football.pregame import Pregame, draw_pregame
from sportstradamus.simulation.sampling import (
    draw_category,
    draw_values,
    round_randomly,
    scale_odds,
)

# Overtime lasts ten minutes in the regular season and a full quarter in the playoffs.
OVERTIME_SECONDS = 600
PLAYOFF_OVERTIME_SECONDS = 900
# A free kick after a safety comes from the 20, this far behind a kickoff's spot.
FREE_KICK_YARDS = 15
# In overtime each team is owed one possession before the next score ends the game.
OVERTIME_POSSESSIONS = 2
# The postseason gives the other team the kickoff after two extra periods and tosses again after four.
OVERTIME_HALF_PERIODS = 2
OVERTIME_GAME_PERIODS = 4

RESOLVERS = (
    (sit.PASS, plays.resolve_dropbacks),
    (sit.RUN, plays.resolve_runs),
    (sit.PUNT, plays.resolve_punts),
    (sit.FIELD_GOAL, plays.resolve_field_goals),
    (sit.KNEEL, plays.resolve_kneels),
    (sit.PENALTY, plays.resolve_penalties),
)

# Where a team's own pace shows: a running clock outside the end of a half.
_PACED = np.zeros((sit.N_CLOCK_CLASSES, sit.N_CLOCKS), dtype=bool)
_PACED[np.ix_(sit.PACED, sit.UNHURRIED_CLOCKS)] = True


@dataclass
class _Live:
    """State of the simulated games still being played, one entry per game."""

    game: np.ndarray
    offense: np.ndarray
    to_goal: np.ndarray
    down: np.ndarray
    togo: np.ndarray
    half: np.ndarray
    seconds: np.ndarray
    score: np.ndarray
    possessions: np.ndarray
    second_half_offense: np.ndarray
    overtime_period: np.ndarray

    def keep(self, staying: np.ndarray) -> None:
        for field in fields(self):
            setattr(self, field.name, getattr(self, field.name)[staying])


@dataclass
class _Record:
    """What the simulated games leave behind: box scores and scores, full and first half.

    ``relieved`` is (games, 2): whether each team's starting quarterback has left the game.
    """

    box: plays.Box
    first_box: np.ndarray
    score: np.ndarray
    first_score: np.ndarray
    relieved: np.ndarray


def simulate(inputs: FootballInputs, n_sims: int, rng: np.random.Generator) -> GameDraws:
    """Play one game ``n_sims`` times.

    Args:
        inputs: The game.
        n_sims: Simulated games.
        rng: Source of every draw; one seed gives one set of simulated games.

    Returns:
        The simulated box scores and scores, for the full game and the first half.
    """
    pregame = draw_pregame(inputs, n_sims, rng)
    n_players = len(inputs.players)
    record = _Record(
        box=plays.Box(np.zeros((n_sims, n_players + 1, len(plays.STATS)), dtype=np.int16)),
        first_box=np.zeros((n_sims, n_players + 1, len(plays.STATS)), dtype=np.int16),
        score=np.zeros((n_sims, 2), dtype=np.int16),
        first_score=np.zeros((n_sims, 2), dtype=np.int16),
        relieved=np.zeros((n_sims, 2), dtype=bool),
    )
    opening = rng.random((n_sims, 2), dtype=np.float32)
    receiver = (opening[:, 0] < 0.5).astype(np.intp)
    live = _Live(
        game=np.arange(n_sims),
        offense=receiver,
        to_goal=_kickoff(inputs, opening[:, 1]),
        down=np.ones(n_sims, dtype=np.intp),
        togo=np.full(n_sims, 10),
        half=np.ones(n_sims, dtype=np.intp),
        seconds=np.full(n_sims, sit.HALF_SECONDS),
        score=np.zeros((n_sims, 2), dtype=np.int16),
        possessions=np.zeros(n_sims, dtype=np.intp),
        second_half_offense=1 - receiver,
        overtime_period=np.zeros(n_sims, dtype=np.intp),
    )
    while live.game.size:
        uniform = rng.random((n_sims, plays.N_UNIFORMS), dtype=np.float32)[live.game]
        _play_snap(inputs, pregame, live, record, uniform)
    # A relief quarterback took the field in the games his starter left.
    played = pregame.played.copy()
    came_in = pregame.relief.reshape(n_sims, 2)[record.relieved]
    played[np.nonzero(record.relieved)[0], came_in] = True
    return GameDraws(
        league="NFL",
        teams=inputs.teams,
        players=inputs.players,
        side=inputs.team[:n_players],
        stats=plays.STATS,
        box=record.box.totals[:, :n_players],
        first_box=record.first_box[:, :n_players],
        score=record.score,
        first_score=record.first_score,
        played=played,
        tilt=pregame.tilt,
        scoring=plays.SCORING,
        lean=pregame.pass_lean,
    )


def _kickoff(inputs: FootballInputs, uniform: np.ndarray) -> np.ndarray:
    """Yards to the goal the receiving team starts with; 0 is a return for a touchdown."""
    return draw_values(inputs.tables.kickoff, 0, uniform).astype(np.intp)


def _play_snap(
    inputs: FootballInputs, pregame: Pregame, live: _Live, record: _Record, uniform: np.ndarray
) -> None:
    """Play one snap in every live game and move its state on."""
    n_live = live.game.size
    rows = np.arange(n_live)
    key = live.game * 2 + live.offense
    margin = (live.score[rows, live.offense] - live.score[rows, 1 - live.offense]).astype(np.intp)
    clock = sit.clock_bucket(live.half, live.seconds)
    relieved = record.relieved[live.game, live.offense]
    snap = plays.Snap(
        inputs=inputs,
        pregame=pregame,
        box=record.box,
        game=live.game,
        key=key,
        offense=live.offense,
        passer=np.where(relieved, pregame.relief[key], pregame.quarterback[key]),
        down=live.down,
        togo=live.togo,
        to_goal=live.to_goal,
        uniform=uniform,
        gain=np.zeros(n_live, dtype=np.intp),
        clock_class=np.zeros(n_live, dtype=np.intp),
        takeover=np.full(n_live, -1),
        fumbled=np.zeros(n_live, dtype=bool),
        kick_good=np.zeros(n_live, dtype=bool),
        awarded=np.zeros(n_live, dtype=bool),
        replayed=np.zeros(n_live, dtype=bool),
    )
    call = _calls(snap, margin, clock)
    for kind, resolve in RESOLVERS:
        drew = np.flatnonzero(call == kind)
        if drew.size:
            resolve(snap, drew)
    leaves = uniform[:, plays.U_RELIEF] < inputs.tables.relief[sit.relief_cell(clock, margin)]
    leaves &= (call == sit.PASS) & ~relieved
    record.relieved[live.game[leaves], live.offense[leaves]] = True
    ended = _advance(inputs, live, snap)
    _run_clock(inputs, live, snap, ended, margin, clock)
    _score_tries_and_returns(inputs, live, snap, ended)
    finished = _turn_periods(inputs, live, record, snap, ended)
    if finished.any():
        record.score[live.game[finished]] = live.score[finished]
        live.keep(~finished)


def _calls(snap: plays.Snap, margin: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """Each live game's call: a flag first, else the situation's play call."""
    tables, uniform = snap.inputs.tables, snap.uniform
    cell = sit.call_cell(snap.down, snap.togo, snap.to_goal, margin, clock)
    category = draw_category(tables.call_cumulative[cell], uniform[:, plays.U_CALL])
    passes = uniform[:, plays.U_PASS] < scale_odds(
        tables.pass_share[cell], snap.pregame.pass_odds[snap.key]
    )
    call = np.where(category == 0, np.where(passes, sit.PASS, sit.RUN), category + 1)
    return np.where(uniform[:, plays.U_FLAG] < tables.penalty_rate, sit.PENALTY, call)


@dataclass
class _Ended:
    """How each live game's snap ended: scores and a change of hands."""

    stopped_clock: np.ndarray
    defense_scored: np.ndarray
    touchdown: np.ndarray
    kickoff_return: np.ndarray


def _advance(inputs: FootballInputs, live: _Live, snap: plays.Snap) -> _Ended:
    """Move the ball, the downs, the score and the possession on from a resolved snap."""
    tables, uniform = inputs.tables, snap.uniform
    rows = np.arange(live.game.size)
    offense, defense = live.offense, 1 - live.offense
    spot = live.to_goal - snap.gain
    handed_over = snap.takeover >= 0
    in_play = ~handed_over & ~snap.kick_good
    touchdown = in_play & (spot <= 0)
    safety = in_play & (spot >= 100)
    converted = (snap.gain >= live.togo) | snap.awarded
    down = np.where(snap.replayed, live.down, live.down + 1)
    stopped = in_play & ~touchdown & ~safety & (snap.fumbled | (~converted & (down > 4)))
    scooped = stopped & snap.fumbled & (uniform[:, plays.U_RETURN] < tables.fumble_return)
    takeover = np.where(scooped, 0, np.where(stopped, 100 - spot, snap.takeover))
    runback = takeover == 0

    live.score[rows, offense] += touchdown * 6 + snap.kick_good * 3
    live.score[rows, defense] += runback * 6 + safety * 2

    kicked_off = touchdown | snap.kick_good | safety | runback
    changes = (takeover > 0) | touchdown | snap.kick_good | safety
    receiver = np.where(changes, defense, offense)
    start = _kickoff(inputs, uniform[:, plays.U_KICKOFF])
    start = np.where(safety, np.maximum(start - FREE_KICK_YARDS, 1), start)
    returned = kicked_off & (start == 0)
    receiver = np.where(returned, 1 - receiver, receiver)
    start = np.where(returned, _kickoff(inputs, uniform[:, plays.U_REKICK]), start)

    live.offense = receiver
    live.to_goal = np.where(
        kicked_off, np.maximum(start, 1), np.where(takeover > 0, takeover, spot)
    )
    first_down = changes | kicked_off | converted
    live.down = np.where(first_down, 1, down)
    live.togo = np.clip(
        np.minimum(np.where(first_down, 10, live.togo - snap.gain), live.to_goal), 1, 99
    )
    live.possessions += (live.half == 3) & (changes | runback)
    throw_or_run = snap.clock_class < sit.CHANGE
    return _Ended(
        stopped_clock=touchdown | stopped | safety | (handed_over & throw_or_run),
        defense_scored=runback | safety,
        touchdown=touchdown | runback,
        kickoff_return=returned,
    )


def _try_points(tables, lead: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """Points of the try after a touchdown, by the scoring team's lead once it has scored."""
    lead = np.clip(lead, -sit.TRY_MARGIN, sit.TRY_MARGIN) + sit.TRY_MARGIN
    for_two = uniform[:, plays.U_TRY] < tables.two_point_rate[lead]
    good = uniform[:, plays.U_TRY_GOOD] < np.where(
        for_two, tables.two_point_good, tables.extra_point
    )
    return good * (1 + for_two)


def _run_clock(
    inputs: FootballInputs,
    live: _Live,
    snap: plays.Snap,
    ended: _Ended,
    margin: np.ndarray,
    clock: np.ndarray,
) -> None:
    """Take the seconds the snap used off the clock, at the offense's pace where it shows."""
    uniform = snap.uniform
    spot = snap.to_goal - snap.gain
    clock_class = np.where(ended.stopped_clock, sit.CHANGE, snap.clock_class)
    used = draw_values(
        inputs.tables.seconds,
        clock_class * sit.N_TEMPOS + sit.tempo_cell(margin, clock, spot),
        uniform[:, plays.U_CLOCK],
    )
    paced = round_randomly(used * inputs.pace[snap.offense], uniform[:, plays.U_CLOCK_ROUND])
    left = live.seconds - np.where(_PACED[clock_class, clock], paced, used)
    for stoppage in sit.CLOCK_STOPPAGES:
        left = np.where((live.seconds > stoppage) & (left < stoppage), stoppage, left)
    closing = live.seconds <= sit.CLOSING_SECONDS
    managed = draw_values(
        inputs.tables.closing_seconds,
        sit.closing_cell(
            clock_class, live.half, margin, spot, np.clip(live.seconds, 1, sit.CLOSING_SECONDS)
        ),
        uniform[:, plays.U_CLOCK],
    )
    live.seconds = np.where(closing, np.minimum(managed, live.seconds - 1), left)


def _score_tries_and_returns(
    inputs: FootballInputs, live: _Live, snap: plays.Snap, ended: _Ended
) -> None:
    rows = np.arange(live.game.size)
    overtime = live.half == 3
    expired = live.seconds <= 0
    owed = (live.possessions < OVERTIME_POSSESSIONS) & ~ended.defense_scored
    scorer = np.where(ended.defense_scored, 1 - snap.offense, snap.offense)
    lead = live.score[rows, scorer] - live.score[rows, 1 - scorer]
    sudden_death = overtime & ~owed & (lead > 0)
    terminal_clock = expired & ((live.half == 2) | (overtime & (not inputs.playoff)))
    unneeded_try = terminal_clock & ((lead > 0) | (lead < -2))
    tries = ended.touchdown & ~sudden_death & ~unneeded_try
    live.score[rows, scorer] += tries * _try_points(inputs.tables, lead, snap.uniform)

    level = live.score[:, 0] == live.score[:, 1]
    deciding_score = overtime & ~level & ~owed
    continues = overtime & inputs.playoff & (level | owed)
    returned = ended.kickoff_return & ~deciding_score & (~expired | continues)
    receiver = 1 - live.offense
    live.possessions += overtime & returned
    return_lead = live.score[rows, receiver] + 6 - live.score[rows, live.offense]
    won_on_return = overtime & (live.possessions >= OVERTIME_POSSESSIONS) & (return_lead > 0)
    live.score[rows, receiver] += returned * (
        6 + (~won_on_return & (snap.uniform[:, plays.U_TRY_GOOD] < inputs.tables.extra_point))
    )


def _turn_periods(
    inputs: FootballInputs, live: _Live, record: _Record, snap: plays.Snap, ended: _Ended
) -> np.ndarray:
    """Start the second half or overtime where the clock ran out; return the games that ended."""
    expired = live.seconds <= 0
    level = live.score[:, 0] == live.score[:, 1]
    overtime = live.half == 3
    halftime = expired & (live.half == 1)
    to_overtime = expired & (live.half == 2) & level
    owed = (live.possessions < OVERTIME_POSSESSIONS) & ~ended.defense_scored
    replayed_overtime = expired & overtime & (level | owed) & inputs.playoff
    decided = overtime & ~level & ~owed
    finished = decided | (expired & ~halftime & ~to_overtime & ~replayed_overtime)

    at_half = live.game[halftime]
    record.first_box[at_half] = record.box.totals[at_half]
    record.first_score[at_half] = live.score[halftime]

    overtime_halftime = replayed_overtime & (
        live.overtime_period % OVERTIME_GAME_PERIODS == OVERTIME_HALF_PERIODS
    )
    new_toss = to_overtime | (
        replayed_overtime & (live.overtime_period % OVERTIME_GAME_PERIODS == 0)
    )
    restart = halftime | overtime_halftime | new_toss
    toss = (snap.uniform[:, plays.U_TRY] < 0.5).astype(np.intp)
    live.offense = np.where(
        halftime | overtime_halftime,
        live.second_half_offense,
        np.where(new_toss, toss, live.offense),
    )
    live.second_half_offense = np.where(new_toss, 1 - toss, live.second_half_offense)
    kickoff = np.maximum(_kickoff(inputs, snap.uniform[:, plays.U_REKICK]), 1)
    live.to_goal = np.where(restart, kickoff, live.to_goal)
    live.down = np.where(restart, 1, live.down)
    live.togo = np.where(restart, 10, live.togo)
    extra_time = PLAYOFF_OVERTIME_SECONDS if inputs.playoff else OVERTIME_SECONDS
    live.seconds = np.where(
        halftime,
        sit.HALF_SECONDS,
        np.where(to_overtime | replayed_overtime, extra_time, live.seconds),
    )
    live.possessions = np.where(to_overtime, 0, live.possessions)
    live.overtime_period += to_overtime | replayed_overtime
    live.half = live.half + (halftime | to_overtime)
    return finished
