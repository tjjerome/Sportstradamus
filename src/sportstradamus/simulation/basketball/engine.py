"""The basketball engine: every simulated game played play by play, all of them at once.

The state of each live simulated game sits in one entry of a set of arrays. Each pass of the
loop plays one play in all of them: the five on the court are picked where a pick is due, one
of them ends the play with a turnover, a trip to the line or a shot, and the helpers, the
rebound, the ball and the clock follow. A game that ends leaves the arrays, so the loop runs
until none is left.
"""

from dataclasses import dataclass, fields

import numpy as np

from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.inputs import BasketballInputs
from sportstradamus.simulation.basketball.pregame import Pregame, draw_pregame
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.sampling import draw_values, round_randomly, scale_odds

# Seconds of play between two picks of a team's five. Court time follows each player's share
# to within about one of these, and a shorter one buys nothing a box score shows.
SEGMENT = 150
# The most a made shot may be assisted, a miss blocked or a turnover stolen, whoever is on.
HELP_CAP = 0.98


@dataclass
class _Live:
    """State of the simulated games still being played, one entry per game.

    ``began`` says how the play begins (``plays.BEGAN``), ``court`` is (games, 2, 5) player
    indices, ``owed`` (games, players) the seconds each player's share has run ahead of his
    time on the court as of the last pick, ``since`` the seconds played since it and ``pick``
    whether a new one is forced.
    """

    game: np.ndarray
    period: np.ndarray
    left: np.ndarray
    offense: np.ndarray
    began: np.ndarray
    court: np.ndarray
    owed: np.ndarray
    since: np.ndarray
    pick: np.ndarray

    def keep(self, staying: np.ndarray) -> None:
        for field in fields(self):
            setattr(self, field.name, getattr(self, field.name)[staying])


@dataclass
class _Record:
    """What the simulated games leave behind: box scores and scores, full and first half."""

    box: np.ndarray
    first_box: np.ndarray
    score: np.ndarray
    first_score: np.ndarray


def simulate(inputs: BasketballInputs, n_sims: int, rng: np.random.Generator) -> GameDraws:
    """Play ``n_sims`` simulated games of one matchup.

    Args:
        inputs: The game.
        n_sims: Simulated games.
        rng: The game's generator; one seed gives one set of games.
    """
    pregame = draw_pregame(inputs, n_sims, rng)
    rules, n_players = inputs.rules, len(inputs.players)
    # One more player than the game lists: the rebound no player is credited.
    box = np.zeros((n_sims, n_players + 1, len(pl.STATS)), dtype=np.int16)
    score = np.zeros((n_sims, 2), dtype=np.int16)
    record = _Record(box, np.zeros_like(box), score, np.zeros_like(score))
    live = _Live(
        game=np.arange(n_sims),
        period=np.ones(n_sims, dtype=np.int8),
        left=np.full(n_sims, rules.period_seconds, dtype=np.int32),
        offense=rng.integers(0, 2, n_sims),
        began=np.full(n_sims, pl.PERIOD_START, dtype=np.intp),
        court=np.zeros((n_sims, 2, pl.ON_COURT), dtype=np.intp),
        owed=np.zeros((n_sims, n_players), dtype=np.float32),
        since=np.zeros(n_sims, dtype=np.int32),
        pick=np.ones(n_sims, dtype=bool),
    )
    while live.game.size:
        uniform = rng.random((n_sims, pl.N_UNIFORMS), dtype=np.float32)[live.game]
        _pick_fives(inputs, pregame, live, record, live.pick | (live.since >= SEGMENT))
        _play(inputs, pregame, live, record, uniform)
        over = live.left <= 0
        if not over.any():
            continue
        # A period's end banks the court time played since the last pick, so the half's box
        # holds it, and sends out a fresh five.
        _pick_fives(inputs, pregame, live, record, over)
        ended = np.flatnonzero(over)
        game = live.game[ended]
        half = game[live.period[ended] == rules.first_periods]
        record.first_box[half] = box[half]
        record.first_score[half] = score[half]
        live.period[ended] += 1
        extra = live.period[ended] > rules.periods
        live.left[ended] = np.where(extra, rules.overtime_seconds, rules.period_seconds)
        live.offense[ended] = uniform[ended, pl.U_TIP] < 0.5
        live.began[ended] = pl.PERIOD_START
        over[ended] = extra & (score[game, 0] != score[game, 1])
        if over.any():
            live.keep(~over)
    return GameDraws(
        league=inputs.league,
        teams=inputs.teams,
        players=inputs.players,
        side=inputs.team,
        stats=pl.STATS,
        box=box[:, :n_players],
        first_box=record.first_box[:, :n_players],
        score=score,
        first_score=record.first_score,
        played=box[:, :n_players, pl.SEC] > 0,
        tilt=pregame.tilt,
        scoring=pl.SCORING,
    )


def _pick_fives(
    inputs: BasketballInputs, pregame: Pregame, live: _Live, record: _Record, due: np.ndarray
) -> None:
    """Bank the court time since the last pick and send out each team's five, where ``due``.

    A player's share accrues as the game runs and his time on the court pays it down, so the
    five sent out are those their shares are owed most and each tracks his share of the
    game. From the last period on the margin's band eases the shares: toward the bench in a
    game out of reach, toward the starters in a close one, which an overtime is. A player
    who has fouled out, or does not play, is never picked while five others can be.
    """
    rows = np.flatnonzero(due)
    if not rows.size:
        return
    tables, rules, n_players = inputs.tables, inputs.rules, len(inputs.players)
    game = live.game[rows]
    since = live.since[rows, None]
    record.box[game[:, None], live.court[rows].reshape(rows.size, -1), pl.SEC] += since.astype(
        np.int16
    )
    share = pregame.share[game]
    late = live.period[rows] >= rules.periods
    margin = np.abs(record.score[game[late], 0] - record.score[game[late], 1])
    eased = (
        share[late]
        * tables.bench[np.searchsorted(tables.bench_margins, margin, "right")][:, inputs.tier]
    )
    sides = (inputs.team[:, None] == np.arange(2)).astype(np.float32)
    share[late] = eased * (pl.ON_COURT / np.maximum(eased @ sides, 1e-9))[:, inputs.team]
    owed = live.owed[rows] + share * since
    owed[np.arange(rows.size)[:, None], live.court[rows].reshape(rows.size, -1)] -= since
    live.owed[rows] = owed
    fouled_out = record.box[game, :n_players, pl.PF] >= rules.foul_limit
    fouled_out[:, inputs.other] = False
    ahead = np.where(pregame.active[game] & ~fouled_out, owed + share * SEGMENT, -np.inf)
    first_home = int(np.argmax(inputs.team))
    for side, (first, last) in enumerate(((0, first_home), (first_home, n_players))):
        five = np.argpartition(-ahead[:, first:last], pl.ON_COURT - 1, axis=1)[:, : pl.ON_COURT]
        live.court[rows, side] = five + first
    live.since[rows] = 0
    live.pick[rows] = False


def _play(
    inputs: BasketballInputs, pregame: Pregame, live: _Live, record: _Record, uniform: np.ndarray
) -> None:
    """Play one play in every live game: who ends it and how, the helpers, the rebound, the clock.

    The five of each team are held player by game, (5, games), so a draw among them runs
    along whole rows.
    """
    tables, box = inputs.tables, record.box
    n_games = live.game.size
    row = np.arange(n_games)
    game, offense = live.game, live.offense
    defense = 1 - offense
    five = np.ascontiguousarray(live.court[row, offense].T)
    guard = np.ascontiguousarray(live.court[row, defense].T)

    began = live.began
    seconds = draw_values(tables.seconds, began, uniform[:, pl.U_CLOCK])
    seconds = np.maximum(round_randomly(seconds * pregame.pace[game], uniform[:, pl.U_ROUND]), 1)
    # A play the period's end would cut short is made as often as its seconds fit what is
    # left: teams hurry a last shot, and without it each period would come up half a play short.
    played = uniform[:, pl.U_BUZZER] * seconds < live.left
    spent = np.minimum(seconds, live.left)
    live.left -= spent
    live.since += spent

    who, _ = _drawn(five, pregame.usage[game, five], uniform[:, pl.U_WHO])
    lost = inputs.turnover[who] * inputs.turnovers_forced[defense]
    sent = inputs.trip[who] * inputs.trips_allowed[defense]
    turnover = played & (uniform[:, pl.U_CALL] < lost)
    trip = played & ~turnover & (uniform[:, pl.U_CALL] < lost + sent)
    shot = played & ~turnover & ~trip
    three = uniform[:, pl.U_KIND] < scale_odds(inputs.three[who], inputs.threes_allowed[defense])
    kind = three.astype(np.intp)
    # A team ahead makes less of its shots and one behind more, by the lead (``fit.lead_pull``).
    lead = (record.score[game, offense] - record.score[game, defense]).astype(np.float32)
    make = scale_odds(
        inputs.make[who, kind],
        pregame.form[game, offense]
        * inputs.makes_allowed[defense, kind]
        * tables.began_make[began, kind]
        * np.exp(-tables.lead_pull * lead),
    )
    made = shot & (uniform[:, pl.U_MAKE] < make)
    missed = shot & ~made
    and_one = made & (uniform[:, pl.U_FOUL] < tables.and_one[kind])
    throws = np.where(trip, 2 + (uniform[:, pl.U_KIND] < tables.three_shots), and_one)
    good = uniform[:, pl.U_THROWS] < inputs.free_throw[who, None]
    sunk = (good & (np.arange(pl.MOST_THROWS) < throws[:, None])).sum(axis=1)
    # A trip's throws fall alike, so its first stands for the one a rebound follows.
    last_missed = (throws > 0) & ~good[:, 0]
    points = made * (2 + kind) + sunk
    line = np.empty((n_games, pl.ENDING.stop), dtype=np.int16)
    line[:, pl.PTS] = points
    line[:, pl.FGA], line[:, pl.FGM] = shot, made
    line[:, pl.FG3A], line[:, pl.FG3M] = shot & three, made & three
    line[:, pl.FTA], line[:, pl.FTM] = throws, sunk
    line[:, pl.TOV] = turnover
    box[game, who, pl.ENDING] += line
    record.score[game, offense] += points.astype(np.int16)

    # One helper a play: a teammate's assist on a make, a defender's block of a miss or his
    # steal of a turnover.
    weight = np.where(
        made,
        inputs.assist[five] * (five != who),
        np.where(missed, inputs.block[guard], inputs.steal[guard]),
    )
    helper, reach = _drawn(np.where(made, five, guard), weight, uniform[:, pl.U_HELPER])
    scale = np.where(made, tables.assisted[kind], np.where(missed, tables.blocked[kind], 1.0))
    helped = (shot | turnover) & (uniform[:, pl.U_HELP] < np.minimum(reach * scale, HELP_CAP))
    credit = np.where(made, pl.AST, np.where(missed, pl.BLK, pl.STL))
    box[game[helped], helper[helped], credit[helped]] += 1

    charged = turnover & ~helped & (uniform[:, pl.U_FOUL] < tables.charge)
    box[game[charged], who[charged], pl.PF] += 1
    fouled = trip | and_one | (played & (uniform[:, pl.U_LOOSE] < tables.loose_foul))
    fouler, _ = _drawn(guard, inputs.foul[guard], uniform[:, pl.U_FOULER])
    box[game[fouled], fouler[fouled], pl.PF] += 1
    limit = inputs.rules.foul_limit
    live.pick |= (charged & (box[game, who, pl.PF] == limit)) | (
        fouled & (box[game, fouler, pl.PF] == limit)
    )

    loose = missed | last_missed
    own, theirs = inputs.offensive_board[five], inputs.defensive_board[guard]
    keeping = (own.sum(axis=0) + tables.team_board[0]) * np.where(
        last_missed, tables.free_throw_board, 1.0
    )
    losing = theirs.sum(axis=0) + tables.team_board[1]
    kept = loose & (uniform[:, pl.U_BOARD] * (keeping + losing) < keeping)
    nobody = np.full((1, n_games), len(inputs.players))
    rebounder, _ = _drawn(
        np.vstack([np.where(kept, five, guard), nobody]),
        np.vstack([np.where(kept, own, theirs), tables.team_board[1 - kept][None]]),
        uniform[:, pl.U_REBOUNDER],
    )
    box[game[loose], rebounder[loose], np.where(kept, pl.OREB, pl.DREB)[loose]] += 1

    live.began = np.where(
        kept,
        pl.KEPT,
        np.where(
            made,
            pl.AFTER_MAKE,
            np.where(
                missed,
                pl.AFTER_MISS,
                np.where(turnover, np.where(helped, pl.AFTER_STEAL, pl.DEAD_BALL), pl.AFTER_THROWS),
            ),
        ),
    )
    live.offense = np.where(kept, offense, defense)


def _drawn(
    players: np.ndarray, weights: np.ndarray, uniform: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per game, one of its ``players`` drawn by ``weights``, and the weights' sum.

    Both are (players, games). The running sum is taken row by row: numpy's own along so
    short an axis costs four times as much, and this is the loop's most repeated step.
    """
    reach = weights[0]
    edges = []
    for weight in weights[1:]:
        edges.append(reach)
        reach = reach + weight
    mark = uniform * reach
    slot = np.zeros(len(uniform), dtype=np.intp)
    for edge in edges:
        slot += mark >= edge
    return players[slot, np.arange(len(uniform))], reach
