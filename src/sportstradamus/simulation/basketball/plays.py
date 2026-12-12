"""The basketball box score, a league's rules, and the compiled loop that plays its games.

The loop is compiled by numba, which keeps the compiled code on disk and reads it again for
as long as this file is unchanged. A constant it read from another file would be frozen in
that copy, so the loop sits here, beside every constant it reads.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from sportstradamus.simulation.sampling import scale_odds
from sportstradamus.stats.nba import NBA_FANTASY_WEIGHTS

# Base stats of the box score, under the gamelog's names; ``SEC`` is seconds on the court.
STATS = (
    "PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "TOV", "OREB", "DREB", "AST", "STL",
    "BLK", "PF", "SEC",
)  # fmt: skip
(PTS, FGM, FGA, FG3M, FG3A, FTM, FTA, TOV, OREB, DREB, AST, STL, BLK, PF, SEC) = range(len(STATS))
# The gamelog's markets that are weighted sums of the box: minutes, rebounds at both ends, and
# fantasy points per unit of each market they count.
SCORING = {
    "MIN": {"SEC": 1 / 60},
    "REB": {"OREB": 1.0, "DREB": 1.0},
    "fantasy points prizepicks": dict(NBA_FANTASY_WEIGHTS),
}

# How a play begins: what the play before it left. The fit counts plays by these and the
# engine moves from one to the next, so both name them here.
BEGAN = (
    "a make", "a miss", "a steal", "a dead ball", "free throws", "an offensive rebound",
    "a period's start",
)  # fmt: skip
(AFTER_MAKE, AFTER_MISS, AFTER_STEAL, DEAD_BALL, AFTER_THROWS, KEPT, PERIOD_START) = range(
    len(BEGAN)
)

# Places in the block of uniform draws every play takes, so a play's draws keep their place
# whatever happened in it and two runs of one seed stay in step. Two draws share a place only
# where one play cannot need both: a shot's kind and a trip's length, the foul on a made shot
# and the one a turnover was.
(
    U_CLOCK, U_ROUND, U_BUZZER, U_WHO, U_CALL, U_KIND, U_MAKE, U_FOUL, U_HELP, U_HELPER,
    U_LOOSE, U_FOULER, U_BOARD, U_REBOUNDER, U_TIP, U_TECHNICAL, U_TAKER, U_TAKEN, U_THROWS,
) = range(19)  # fmt: skip
# A trip's free throws are read off ``U_THROWS`` and the places after it.
MOST_THROWS = 3
N_UNIFORMS = U_THROWS + MOST_THROWS
ON_COURT = 5
# Seconds of play between two picks of a team's five. Court time follows each player's share
# to within about one of these, and a shorter one buys nothing a box score shows.
SEGMENT = 150
# The most a made shot may be assisted, a miss blocked or a turnover stolen, whoever is on.
HELP_CAP = 0.98
# The seconds of a last period, and of an overtime, played by the late table: a play that
# begins inside them is fouled, hurried or shot from three by what its team leads by.
LATE_SECONDS = 24
# The offense's leads the late table's bands part at: down seven or more, four to six, three,
# two, one, level, up one to three, four to six, seven or more.
LATE_LEADS = np.array([-6, -3, -2, -1, 0, 1, 4, 7])
# The table's rows: every play that begins outside those seconds, then a band a row.
LATE_STAGES = len(LATE_LEADS) + 2
# Its columns: the scale on a play's seconds, on the odds it is a trip to the line, on the
# odds a shot is a three, and on the odds a shot falls (a two's, then a three's).
LATE_PACE, LATE_TRIP, LATE_THREE, LATE_MAKE = range(4)


@dataclass(frozen=True)
class Rules:
    """What a league's games are played to.

    Attributes:
        periods: Periods of regulation.
        first_periods: Those of them the first half holds.
        period_seconds: Seconds a period lasts.
        overtime_seconds: Seconds an overtime lasts.
        foul_limit: The personal foul a player leaves the game on.
    """

    periods: int
    first_periods: int
    period_seconds: int
    overtime_seconds: int
    foul_limit: int

    @property
    def regulation_seconds(self) -> int:
        """Seconds of a game's regulation periods, overtimes aside."""
        return self.periods * self.period_seconds


RULES = {"NBA": Rules(4, 2, 720, 300, 6)}


_odds = njit(scale_odds)


@njit
def _uniform(state: np.uint64) -> tuple[np.uint64, float]:
    """A generator's next state and a uniform draw off it (SplitMix64, Steele et al. 2014)."""
    state += np.uint64(0x9E3779B97F4A7C15)
    mixed = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    mixed ^= mixed >> np.uint64(31)
    return state, (mixed >> np.uint64(11)) / 2**53


@njit
def _dealt(weight: np.ndarray, count: int, uniform: float) -> tuple[int, float]:
    """Where ``uniform`` lands among the first ``count`` weights, and their sum."""
    reach = 0.0
    for place in range(count):
        reach += weight[place]
    mark, edge, dealt = uniform * reach, weight[0], 0
    for place in range(1, count):
        dealt += mark >= edge
        edge += weight[place]
    return dealt, reach


@njit
def _send_fives(box, court, owed, share, active, since, band, team, tier, never_out, bench, limit):
    """Bank the court time since the last pick and send out each team's five.

    A player's share accrues as the game runs and his time on the court pays it down, so the
    five sent out are those their shares are owed most and each tracks his share of the
    game. From the last period on the margin's ``band`` eases the shares (-1 before it):
    toward the bench in a game out of reach, toward the starters in a close one, which an
    overtime is. A player who has fouled out, or does not play, is never picked while five
    others can be.
    """
    n_players = len(share)
    for player in court.flat:
        box[player, SEC] += since
        owed[player] -= since
    due = share.astype(np.float64)
    if band >= 0:
        whole = np.zeros(2)
        for player in range(n_players):
            due[player] *= bench[band, tier[player]]
            whole[team[player]] += due[player]
        for player in range(n_players):
            due[player] *= ON_COURT / max(whole[team[player]], 1e-9)
    ahead = np.empty(n_players)
    for player in range(n_players):
        owed[player] += due[player] * since
        out = not active[player] or (box[player, PF] >= limit and not never_out[player])
        ahead[player] = -np.inf if out else owed[player] + due[player] * SEGMENT
    sent = np.zeros(n_players, dtype=np.bool_)
    for side in range(2):
        for place in range(ON_COURT):
            best = -1
            for player in range(n_players):
                mine = team[player] == side and not sent[player]
                if mine and (best < 0 or ahead[player] > ahead[best]):
                    best = player
            sent[best] = True
            court[side, place] = best


@njit(cache=True, parallel=True)
def play_games(
    seeds, pregame, lineup, rates, defenses, tables, rules, box, first_box, score, first_score
):
    """Play every simulated game of one matchup from its tip to its end, filling the boxes.

    Each game is played play by play on a generator of its own: the five on the court are
    picked where a pick is due, one of them ends the play with a turnover, a trip to the
    line or a shot, and the helpers, the rebound, the ball and the clock follow. The games
    run side by side on the machine's cores, and a game's seed alone decides it.

    Args:
        seeds: (games,) each game's generator seed.
        pregame: ``Pregame``'s ``active``, ``share``, ``usage``, ``form`` and ``pace``.
        lineup: Per player: his team, his tier, and whether no foul count sends him off.
        rates: Per player, in ``BasketballInputs``' words: ``turnover``, ``trip``, ``three``,
            ``make``, ``free_throw``, ``assist``, ``block``, ``steal``, ``foul``,
            ``offensive_board``, ``defensive_board``, ``and_one``, ``technical``.
        defenses: Per team: ``turnovers_forced``, ``trips_allowed``, ``threes_allowed``,
            ``makes_allowed``.
        tables: ``BasketballTables``' fields, in its order, down to ``late``.
        rules: ``Rules``' fields, in its order.
        box: (games, players + 1, ``STATS``) zeros, filled in place; the last row is the
            rebound no player is credited.
        first_box: The same as the first half ended.
        score: (games, 2) zeros, filled in place.
        first_score: The same as the first half ended.
    """
    active, shares, usage, form, pace = pregame
    team, tier, never_out = lineup
    (turnover, trip, three, make, free_throw, assist, block, steal, foul, own_board,
     their_board, fouled, taker) = rates  # fmt: skip
    turnovers_forced, trips_allowed, threes_allowed, makes_allowed = defenses
    (seconds_by, began_make, lead_pull, and_one, three_shots, assisted, blocked, charge,
     loose_foul, technical, throw_board, team_board, bench_margins, bench, late) = tables  # fmt: skip
    periods, first_periods, period_seconds, overtime_seconds, foul_limit = rules
    n_players = active.shape[1]
    for game in prange(len(seeds)):
        state = seeds[game]
        uniform = np.empty(N_UNIFORMS)
        weight = np.empty(ON_COURT + 1)
        court = np.zeros((2, ON_COURT), dtype=np.int64)
        owed = np.zeros(n_players)
        tally, points = box[game], score[game]
        period, left, since, pick = 1, period_seconds, 0, True
        state, tip = _uniform(state)
        offense, began = int(tip < 0.5), PERIOD_START
        while True:
            for place in range(N_UNIFORMS):
                state, uniform[place] = _uniform(state)
            over = left <= 0
            if pick or since >= SEGMENT or over:
                band = -1
                if period >= periods:
                    band = np.searchsorted(bench_margins, abs(points[0] - points[1]), "right")
                _send_fives(tally, court, owed, shares[game], active[game], since, band, team,
                            tier, never_out, bench, foul_limit)  # fmt: skip
                since, pick = 0, False
            if over:
                if period == first_periods:
                    first_box[game] = tally
                    first_score[game] = points
                period += 1
                if period > periods and points[0] != points[1]:
                    break
                left = overtime_seconds if period > periods else period_seconds
                offense, began = int(uniform[U_TIP] < 0.5), PERIOD_START
                continue

            defense = 1 - offense
            five, guard = court[offense], court[defense]
            stage = 0
            if period >= periods and left <= LATE_SECONDS:
                stage = 1 + np.searchsorted(LATE_LEADS, points[offense] - points[defense], "right")
            seconds = seconds_by[began, int(uniform[U_CLOCK] * seconds_by.shape[1])]
            hurry = pace[game] * late[stage, LATE_PACE]
            seconds = max(int(np.floor(seconds * hurry + uniform[U_ROUND])), 1)
            # A play the period's end would cut short is made as often as its seconds fit
            # what is left: teams hurry a last shot, and without it each period would come
            # up half a play short.
            played = uniform[U_BUZZER] * seconds < left
            spent = min(seconds, left)
            left -= spent
            since += spent
            # A technical free throw is one of the offense's five's, and the play goes on.
            if played and uniform[U_TECHNICAL] < technical:
                for place in range(ON_COURT):
                    weight[place] = taker[five[place]]
                shooter = five[_dealt(weight, ON_COURT, uniform[U_TAKER])[0]]
                good = uniform[U_TAKEN] < free_throw[shooter]
                tally[shooter, FTA] += 1
                tally[shooter, FTM] += good
                tally[shooter, PTS] += good
                points[offense] += good

            for place in range(ON_COURT):
                weight[place] = usage[game, five[place]]
            who = five[_dealt(weight, ON_COURT, uniform[U_WHO])[0]]
            lost = turnover[who] * turnovers_forced[defense]
            sent = _odds(trip[who] * trips_allowed[defense], late[stage, LATE_TRIP])
            turned_over = played and uniform[U_CALL] < lost
            at_line = played and not turned_over and uniform[U_CALL] < lost + sent
            shot = played and not turned_over and not at_line
            from_three = _odds(three[who], threes_allowed[defense] * late[stage, LATE_THREE])
            kind = int(uniform[U_KIND] < from_three)
            # A team ahead makes less of its shots and one behind more, by the lead
            # (``fit.lead_pull``).
            lead = float(points[offense] - points[defense])
            chance = _odds(
                make[who, kind],
                form[game, offense] * makes_allowed[defense, kind] * began_make[began, kind]
                * np.exp(-lead_pull * lead) * late[stage, LATE_MAKE + kind],
            )  # fmt: skip
            made = shot and uniform[U_MAKE] < chance
            missed = shot and not made
            fouled_on_make = made and uniform[U_FOUL] < _odds(and_one[kind], fouled[who])
            throws = int(fouled_on_make)
            if at_line:
                throws = 2 + int(uniform[U_KIND] < three_shots)
            sunk = 0
            for throw in range(throws):
                sunk += uniform[U_THROWS + throw] < free_throw[who]
            # A trip's throws fall alike, so its first stands for the one a rebound follows.
            last_missed = throws > 0 and uniform[U_THROWS] >= free_throw[who]
            scored = made * (2 + kind) + sunk
            tally[who, PTS] += scored
            tally[who, FGA] += shot
            tally[who, FGM] += made
            tally[who, FG3A] += shot * kind
            tally[who, FG3M] += made * kind
            tally[who, FTA] += throws
            tally[who, FTM] += sunk
            tally[who, TOV] += turned_over
            points[offense] += scored

            # One helper a play: a teammate's assist on a make, a defender's block of a miss
            # or his steal of a turnover.
            helped = False
            if shot or turned_over:
                for place in range(ON_COURT):
                    if made:
                        weight[place] = assist[five[place]] * (five[place] != who)
                    else:
                        weight[place] = block[guard[place]] if missed else steal[guard[place]]
                place, reach = _dealt(weight, ON_COURT, uniform[U_HELPER])
                scale = assisted[kind] if made else (blocked[kind] if missed else 1.0)
                helped = uniform[U_HELP] < min(reach * scale, HELP_CAP)
                if helped and made:
                    tally[five[place], AST] += 1
                elif helped:
                    tally[guard[place], BLK if missed else STL] += 1

            if turned_over and not helped and uniform[U_FOUL] < charge:
                tally[who, PF] += 1
                pick = pick or tally[who, PF] == foul_limit
            if at_line or fouled_on_make or (played and uniform[U_LOOSE] < loose_foul):
                for place in range(ON_COURT):
                    weight[place] = foul[guard[place]]
                fouler = guard[_dealt(weight, ON_COURT, uniform[U_FOULER])[0]]
                tally[fouler, PF] += 1
                pick = pick or tally[fouler, PF] == foul_limit

            kept = False
            if missed or last_missed:
                keeping, losing = team_board[0], team_board[1]
                for place in range(ON_COURT):
                    keeping += own_board[five[place]]
                    losing += their_board[guard[place]]
                if last_missed:
                    keeping *= throw_board
                kept = uniform[U_BOARD] * (keeping + losing) < keeping
                for place in range(ON_COURT):
                    weight[place] = own_board[five[place]] if kept else their_board[guard[place]]
                weight[ON_COURT] = team_board[1 - kept]
                place = _dealt(weight, ON_COURT + 1, uniform[U_REBOUNDER])[0]
                rebounder = n_players
                if place < ON_COURT:
                    rebounder = five[place] if kept else guard[place]
                tally[rebounder, OREB if kept else DREB] += 1

            if kept:
                began = KEPT
            elif made:
                began = AFTER_MAKE
            elif missed:
                began = AFTER_MISS
            elif turned_over:
                began = AFTER_STEAL if helped else DEAD_BALL
            else:
                began = AFTER_THROWS
            if not kept:
                offense = defense
