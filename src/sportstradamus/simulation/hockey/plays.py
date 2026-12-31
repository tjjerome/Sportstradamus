"""The hockey box score, a game's situations, and the compiled loop that plays its games.

The loop is compiled by numba, which keeps the compiled code on disk and reads it again for
as long as this file is unchanged. A constant it read from another file would be frozen in
that copy, so the loop sits here, beside every constant it reads.
"""

import numpy as np
from numba import njit, prange

from sportstradamus.stats.nhl import (
    NHL_GOALIE_UNDERDOG_BERNOULLI,
    NHL_GOALIE_UNDERDOG_WEIGHTS,
    NHL_SKATER_UNDERDOG_WEIGHTS,
)

# Base stats of the box score, under the gamelog's names; ``SEC`` is seconds on the ice, and
# ``win`` a goalie's whose team won.
STATS = (
    "goals", "assists", "shots", "blocked", "hits", "faceOffWins", "powerPlayPoints", "saves",
    "goalsAgainst", "win", "SEC",
)  # fmt: skip
(GOALS, ASSISTS, SHOTS, BLOCKED, HITS, FACEOFF_WINS, POWER_PLAY_POINTS, SAVES, GOALS_AGAINST,
 WIN, SEC) = range(len(STATS))  # fmt: skip
# The gamelog's markets that are weighted sums of the box.
SCORING = {
    "points": {"goals": 1.0, "assists": 1.0},
    "shotsAgainst": {"saves": 1.0, "goalsAgainst": 1.0},
    "timeOnIce": {"SEC": 1 / 60},
    "skater fantasy points underdog": dict(NHL_SKATER_UNDERDOG_WEIGHTS),
    "goalie fantasy points underdog": dict(
        [*NHL_GOALIE_UNDERDOG_WEIGHTS, *NHL_GOALIE_UNDERDOG_BERNOULLI]
    ),
}

ON_ICE = 5
PERIODS = 3
PERIOD_SECONDS = 1200
# A regular-season overtime, three on three, after which a shootout settles it. A playoff one
# is a period like the others, played until somebody scores.
OVERTIME_SECONDS = 300
OVERTIME_MEN = 3
FEWEST_MEN = 3

# What a side plays: its skaters against the other's, both goalies in unless it says
# otherwise. ``SITUATION`` gives it by the two sides' men (from ``FEWEST_MEN``); a side a man
# up whose goalie is off is ``PULLED_UP``.
SITUATIONS = (
    "5v5", "5v4", "4v5", "4v4", "5v3", "3v5", "4v3", "3v4", "3v3", "pulled", "facing empty",
    "pulled a man up", "facing empty a man down",
)  # fmt: skip
(EVEN, UP, DOWN, FOURS, UP_TWO, DOWN_TWO, UP_OF_FOUR, DOWN_OF_FOUR, THREES, PULLED,
 FACING_EMPTY, PULLED_UP, FACING_EMPTY_DOWN) = range(len(SITUATIONS))  # fmt: skip
SITUATION = np.array(
    [[THREES, DOWN_OF_FOUR, DOWN_TWO], [UP_OF_FOUR, FOURS, DOWN], [UP_TWO, UP, EVEN]]
)
# Who shoots and who assists, by situation: ice time deals the even ones, a power play its own
# units. Overtime, the six attackers of an empty net and those who shoot at one each lean off
# one of the two by role (``HockeyTables.lean``).
UNITS = ("even", "power play", "overtime", "pulled", "facing empty")
(BY_ICE, BY_POWER_PLAY, OVERTIME_UNIT, PULLED_UNIT, EMPTY_UNIT) = range(len(UNITS))
UNIT = np.array(
    [BY_ICE, BY_POWER_PLAY, BY_ICE, BY_ICE, BY_POWER_PLAY, BY_ICE, BY_POWER_PLAY, BY_ICE,
     OVERTIME_UNIT, PULLED_UNIT, EMPTY_UNIT, PULLED_UNIT, EMPTY_UNIT]
)  # fmt: skip

# The streams of events, each side's own but the faceoffs, which belong to the game. A goal
# and a save are the two a team's strength speeds.
KINDS = ("goal", "save", "block", "hit", "penalty", "faceoff")
(GOAL, SAVE, BLOCK, HIT, PENALTY, FACEOFF) = range(len(KINDS))
STREAMS = 2
# An assist's place among a unit's weights, after a goal's and a save's.
HELP = STREAMS
# Rates are fitted by stretches of a regulation period this long, and by the lead a side
# holds at each ``STAGES`` of the game: two periods, the third's first half and its last.
SLICE_SECONDS = 300
SLICES = PERIODS * PERIOD_SECONDS // SLICE_SECONDS
STAGES = 3
LATE_SECONDS = 600
MOST_LEAD = 3
LEADS = 2 * MOST_LEAD + 1
# A trailing side may pull its goalie this near the end of regulation; its chance to is read
# by stretches this long and by the goals it trails by.
PULL_SECONDS = LATE_SECONDS
PULL_STEP = 30
PULL_BINS = PULL_SECONDS // PULL_STEP

# A penalty's kinds: a minor, over when the side a man up scores; a double minor, which loses
# one half to a goal; a major, served whole; and two sides' at once, four on four.
PENALTIES = ("minor", "double minor", "major", "matched")
(MINOR, DOUBLE_MINOR, MAJOR, MATCHED) = range(len(PENALTIES))
PENALTY_SECONDS = np.array([120, 240, 300, 120])
HALF_DOUBLE = 120
# Penalties a side may have running at once; another is let go.
SLOTS = 4
# A goalie's goals let in, and the period, his chance of being changed after one is read by.
MOST_ALLOWED = 7


@njit
def _uniform(state: np.uint64) -> tuple[np.uint64, float]:
    """A generator's next state and a uniform draw off it (SplitMix64, Steele et al. 2014)."""
    state += np.uint64(0x9E3779B97F4A7C15)
    mixed = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    mixed ^= mixed >> np.uint64(31)
    return state, (mixed >> np.uint64(11)) / 2**53


@njit
def _pick(weight, first, last, uniform, scorer, helper):
    """Where ``uniform`` lands among a side's weights, ``scorer`` and ``helper`` left out."""
    reach = 0.0
    for player in range(first, last):
        if player not in (scorer, helper):
            reach += weight[player]
    mark, picked = uniform * reach, -1
    for player in range(first, last):
        if player in (scorer, helper) or weight[player] <= 0:
            continue
        picked = player
        mark -= weight[player]
        if mark < 0:
            break
    return picked


@njit
def _deal(deal, ice, shot_lean, team, role, rates, lean, conversion):
    """Fill each unit's weights of a goal, a save and an assist, by player.

    A save's weight is a shot's that did not score: the better a shooter finishes, the fewer
    of his shots are saved.

    Returns:
        (2, 2, ``STREAMS``) by side, the goals and the saved shots its even unit makes beside
        the league's, and those a shot of its power play's does.
    """
    shot, up_shot, finish, assist, up_assist = rates[:5]
    level, up_shots = np.zeros((2, 2, STREAMS)), np.zeros(2)
    for player in range(len(ice)):
        side, plays = team[player], ice[player] > 0
        taken = ice[player] * shot[player] * shot_lean[player]
        up_taken = plays * up_shot[player] * shot_lean[player]
        up_shots[side] += up_taken
        for unit in range(len(UNITS)):
            up = int(unit in (BY_POWER_PLAY, PULLED_UNIT))
            shots = (up_taken if up else taken) * lean[unit, role[player]]
            saved = max(1 - conversion[up] * finish[player], 0.0) / (1 - conversion[up])
            helps = plays * up_assist[player] if up else ice[player] * assist[player]
            deal[unit, GOAL, player] = shots * finish[player]
            deal[unit, SAVE, player] = shots * saved
            deal[unit, HELP, player] = helps * lean[unit, role[player]]
            if unit in (BY_ICE, BY_POWER_PLAY):
                level[side, up, GOAL] += deal[unit, GOAL, player]
                level[side, up, SAVE] += deal[unit, SAVE, player]
    for side in range(2):
        level[side, 1] /= max(up_shots[side], 1e-9)
    return level


@njit
def _men(ends, clock, base):
    """Each side's skaters, its goalie's stand-in aside, and the next penalty to run out."""
    running = np.zeros(2, dtype=np.int64)
    soonest = np.inf
    for side in range(2):
        for slot in range(SLOTS):
            if ends[side, slot] > clock:
                running[side] += 1
                soonest = min(soonest, ends[side, slot])
    men = np.empty(2, dtype=np.int64)
    for side in range(2):
        if base == ON_ICE:
            men[side] = max(ON_ICE - running[side], FEWEST_MEN)
        else:
            men[side] = min(base + max(running[1 - side] - running[side], 0), ON_ICE)
    return men, soonest


@njit
def _situation(men, pulled, side):
    other = 1 - side
    if pulled[side]:
        return PULLED_UP if men[side] > men[other] else PULLED
    if pulled[other]:
        return FACING_EMPTY_DOWN if men[side] < men[other] else FACING_EMPTY
    return SITUATION[men[side] - FEWEST_MEN, men[other] - FEWEST_MEN]


@njit
def _send_off(ends, frees, side, kind, clock):
    """Start a penalty on ``side``, or on both, in a slot whose last has run out."""
    for each in range(2):
        if each != side and kind != MATCHED:
            continue
        for slot in range(SLOTS):
            if ends[each, slot] <= clock:
                ends[each, slot] = clock + PENALTY_SECONDS[kind]
                frees[each, slot] = kind in (MINOR, DOUBLE_MINOR)
                break


@njit
def _let_back(ends, frees, side, clock):
    """End the penalty a goal against ``side`` short-handed ends: the soonest over that can."""
    soonest = -1
    for slot in range(SLOTS):
        running = ends[side, slot] > clock and frees[side, slot]
        if running and (soonest < 0 or ends[side, slot] < ends[side, soonest]):
            soonest = slot
    if soonest < 0:
        return
    left = ends[side, soonest] - clock
    ends[side, soonest] = clock + HALF_DOUBLE if left > HALF_DOUBLE else clock


@njit(cache=True, parallel=True)
def play_games(
    seeds, pregame, lineup, rates, sides, tables, shootout, box, first_box, score, first_score,
    count, exposure,
):  # fmt: skip
    """Play every simulated game of one matchup from its first faceoff, filling the boxes.

    Each side's shots, blocks, hits and penalties come as streams of events, each at a rate
    its situation, the clock, the lead and the two rosters set, so the time to the next event
    of any is one exponential draw. What bounds that draw is whatever changes a rate on its
    own: the end of a period or of a slice of it, a penalty running out, a late stretch a
    trailing side may pull its goalie in. The games run side by side on the machine's cores,
    and a game's seed alone decides it.

    Args:
        seeds: (games,) each game's generator seed.
        pregame: ``Pregame``'s ``ice``, ``shot_lean``, ``block_lean``, ``hit_lean``, ``goalie``,
            ``relief`` and ``flow``.
        lineup: Per player: his team and his role; and (3,) where each side's players begin,
            the last the number of them.
        rates: Per player, in ``HockeyInputs``' words: ``shot``, ``power_play_shot``,
            ``finish``, ``assist``, ``power_play_assist``, ``block``, ``hit``, ``faceoff``,
            ``faceoff_win``.
        sides: Per side: the speed-up of its own events of each kind (sides, ``KINDS``), that
            of its power play's shots, ``goals_allowed`` per player, and ``strength`` by stream
            as a speed-up.
        tables: ``HockeyTables``' fields, in its order, down to ``relief``.
        shootout: Whether a shootout settles a level game, after ``OVERTIME_SECONDS`` of three
            on three; else it is played on, five on five.
        box: (games, players, ``STATS``) zeros, filled in place.
        first_box: The same as the first period ended.
        score: (games, 2) zeros, filled in place.
        first_score: The same as the first period ended.
        count: (games, 2, ``STREAMS``) zeros: each side's goals and saved shots.
        exposure: The same: how many of them its rates led to expect.
    """
    # style: allow-complexity - the compiled game loop advances one event at a time.
    ice, shot_lean, block_lean, hit_lean, goalies, reliefs, flow = pregame
    team, role, begins = lineup
    block, hit, faceoff, faceoff_win = rates[5], rates[6], rates[7], rates[8]
    speed, up_speed, goals_allowed, strength = sides
    (rate, by_slice, by_lead, conversion, lean, assisted, draw_odds, penalty_kind, pull,
     relief) = tables  # fmt: skip
    n_players = ice.shape[1]
    for game in prange(len(seeds)):
        state = seeds[game]
        tally, points = box[game], score[game]
        deal = np.empty((len(UNITS), HELP + 1, n_players))
        level = _deal(deal, ice[game], shot_lean[game], team, role, rates, lean, conversion)
        net = goalies[game].copy()
        allowed = np.zeros(2, dtype=np.int64)
        pulled = np.zeros(2, dtype=np.bool_)
        ends = np.zeros((2, SLOTS))
        frees = np.zeros((2, SLOTS), dtype=np.bool_)
        now = np.zeros((2, len(KINDS)))
        skated, netted = np.zeros(2), np.zeros(n_players)
        blockers, hitters, takers = (
            ice[game] * block_lean[game] * block,
            ice[game] * hit_lean[game] * hit,
            ice[game] * faceoff,
        )
        blocks, hits = np.zeros(2), np.zeros(2)
        for player in range(n_players):
            blocks[team[player]] += blockers[player]
            hits[team[player]] += hitters[player]
        clock, period, over, base = 0.0, 1, float(PERIOD_SECONDS), ON_ICE
        while True:
            regulation = period <= PERIODS
            men, until = _men(ends, clock, base)
            until = min(until, over)
            left = over - clock
            part, stage = -1, 0
            if regulation:
                part = min(int(clock // SLICE_SECONDS), SLICES - 1)
                until = min(until, (part + 1.0) * SLICE_SECONDS)
                stage = 0 if period < PERIODS else 1 + int(left <= LATE_SECONDS)
            total = 0.0
            pulling = np.zeros(2)
            for side in range(2):
                other = 1 - side
                at = _situation(men, pulled, side)
                ahead = min(max(points[side] - points[other], -MOST_LEAD), MOST_LEAD)
                unit = UNIT[at]
                for kind in range(FACEOFF + 1):
                    each = rate[kind, at] * speed[side, kind]
                    if regulation:
                        each *= by_slice[kind, part]
                        each *= by_lead[kind, stage, ahead + MOST_LEAD]
                    now[side, kind] = each
                keeper = goals_allowed[net[other]]
                up = int(unit in (BY_POWER_PLAY, PULLED_UNIT))
                for stream in range(STREAMS):
                    volume = level[side, up, stream] * (up_speed[side] if up else 1.0)
                    now[side, stream] *= volume * strength[side, stream]
                now[side, BLOCK] *= blocks[other]
                now[side, HIT] *= hits[side]
                if not pulled[other]:
                    now[side, GOAL] *= keeper
                    held = max(1 - conversion[up] * keeper, 0.0) / (1 - conversion[up])
                    now[side, SAVE] *= held * flow[game, side]
                # A faceoff is the game's: each side's table holds half of it.
                for kind in range(FACEOFF + 1):
                    total += now[side, kind]
                trailing = period == PERIODS and points[side] < points[other]
                if trailing and not pulled[side] and left <= PULL_SECONDS:
                    step = min(int((PULL_SECONDS - left) // PULL_STEP), PULL_BINS - 1)
                    until = min(until, over - PULL_SECONDS + (step + 1.0) * PULL_STEP)
                    pulling[side] = pull[-ahead - 1, step]
                    total += pulling[side]
                elif trailing and not pulled[side]:
                    until = min(until, over - PULL_SECONDS)
            state, uniform = _uniform(state)
            wait = -np.log(1 - uniform) / total
            happens = clock + wait < until
            spent = wait if happens else until - clock
            for side in range(2):
                for stream in range(STREAMS):
                    exposure[game, side, stream] += now[side, stream] * spent
                skated[side] += spent * (men[side] + pulled[side]) / ON_ICE
                if not pulled[side]:
                    netted[net[side]] += spent
            clock = clock + spent if happens else until
            if not happens:
                if clock < over:
                    continue
                if period == 1:
                    _bank(tally, ice[game], team, skated, netted)
                    first_box[game] = tally
                    first_score[game] = points
                pulled[:] = False
                if period >= PERIODS and (
                    points[0] != points[1] or (period > PERIODS and shootout)
                ):
                    break
                period += 1
                if period > PERIODS and shootout:
                    base, over = OVERTIME_MEN, clock + OVERTIME_SECONDS
                else:
                    over = clock + PERIOD_SECONDS
                continue

            state, uniform = _uniform(state)
            mark = uniform * total
            side, kind = 1, -1
            for each in range(2):
                for event in range(FACEOFF + 1):
                    mark -= now[each, event]
                    if mark < 0:
                        side, kind = each, event
                        break
                if kind >= 0:
                    break
                mark -= pulling[each]
                if mark < 0:
                    side = each
                    break
            if kind < 0:
                pulled[side] = True
                continue
            other = 1 - side
            at = _situation(men, pulled, side)
            unit = UNIT[at]
            first, last = begins[side], begins[side + 1]
            state, uniform = _uniform(state)
            if kind == BLOCK:
                tally[
                    _pick(blockers, begins[other], begins[other + 1], uniform, -1, -1), BLOCKED
                ] += 1
            elif kind == HIT:
                tally[_pick(hitters, first, last, uniform, -1, -1), HITS] += 1
            elif kind == FACEOFF:
                ours = _pick(takers, first, last, uniform, -1, -1)
                state, uniform = _uniform(state)
                theirs = _pick(takers, begins[other], begins[other + 1], uniform, -1, -1)
                odds = draw_odds[at] * faceoff_win[ours] / faceoff_win[theirs]
                state, uniform = _uniform(state)
                tally[ours if uniform * (1 + odds) < odds else theirs, FACEOFF_WINS] += 1
            elif kind == PENALTY:
                sort = 0
                while sort < len(penalty_kind) - 1 and uniform >= penalty_kind[sort]:
                    sort += 1
                _send_off(ends, frees, side, sort, clock)
            elif kind == SAVE:
                count[game, side, SAVE] += 1
                tally[_pick(deal[unit, SAVE], first, last, uniform, -1, -1), SHOTS] += 1
                tally[net[other], SAVES] += 1
            else:
                count[game, side, GOAL] += 1
                points[side] += 1
                scorer = _pick(deal[unit, GOAL], first, last, uniform, -1, -1)
                tally[scorer, SHOTS] += 1
                tally[scorer, GOALS] += 1
                tally[scorer, POWER_PLAY_POINTS] += at == UP
                state, uniform = _uniform(state)
                helpers = int(uniform >= assisted[at, 0]) + int(uniform >= assisted[at, 1])
                helper = -1
                for _ in range(helpers):
                    state, uniform = _uniform(state)
                    helper = _pick(deal[unit, HELP], first, last, uniform, scorer, helper)
                    tally[helper, ASSISTS] += 1
                    tally[helper, POWER_PLAY_POINTS] += at == UP
                if men[other] < men[side]:
                    _let_back(ends, frees, other, clock)
                if not pulled[other]:
                    tally[net[other], GOALS_AGAINST] += 1
                    allowed[other] += 1
                    state, uniform = _uniform(state)
                    spell = min(allowed[other], MOST_ALLOWED), min(period, PERIODS)
                    if (
                        net[other] != reliefs[game, other]
                        and uniform < relief[spell[0] - 1, spell[1] - 1]
                    ):
                        net[other] = reliefs[game, other]
                pulled[:] = False
                if period > PERIODS:
                    break
        if points[0] == points[1]:
            state, uniform = _uniform(state)
            points[int(uniform < 0.5)] += 1
        winner = int(points[1] > points[0])
        _bank(tally, ice[game], team, skated, netted)
        for player in range(n_players):
            tally[player, WIN] = netted[player] > 0 and team[player] == winner


@njit
def _bank(tally, ice, team, skated, netted):
    """Write each player's seconds on the ice so far: his share of his team's, or his in net."""
    for player in range(len(ice)):
        tally[player, SEC] = round(ice[player] * skated[team[player]] + netted[player])
