"""The baseball box score, a game's tables' layout, and the compiled loop that plays its games.

The loop is compiled by numba, which keeps the compiled code on disk and reads it again for
as long as this file is unchanged. A constant it read from another file would be frozen in
that copy, so the loop sits here, beside every constant it reads.
"""

import numpy as np
from numba import njit, prange

# Base stats of the box score, under the gamelog's names. ``innings`` are a starter's whole
# ones, and ``quality start`` and ``pitcher win`` his alone.
STATS = (
    "plateAppearances", "batter strikeouts", "walks", "singles", "doubles", "triples",
    "home runs", "runs", "rbi", "stolen bases", "batters faced", "pitcher strikeouts",
    "walks allowed", "hits allowed", "home runs allowed", "pitching outs", "pitches thrown",
    "runs allowed", "earned runs", "innings", "quality start", "pitcher win",
)  # fmt: skip
(PA, STRUCK_OUT, WALKS, SINGLES, DOUBLES, TRIPLES, HOME_RUNS, RUNS, RBI, STOLEN, FACED,
 STRIKEOUTS, WALKED, HITS_ALLOWED, HOMERS_ALLOWED, OUTS, PITCHES, RUNS_ALLOWED, EARNED,
 INNINGS, QUALITY, WIN) = range(len(STATS))  # fmt: skip
# The gamelog's markets that are weighted sums of the box (``stats.mlb``'s Underdog scores).
SCORING = {
    "hits": {"singles": 1.0, "doubles": 1.0, "triples": 1.0, "home runs": 1.0},
    "total bases": {"singles": 1.0, "doubles": 2.0, "triples": 3.0, "home runs": 4.0},
    "hits+runs+rbi": {"hits": 1.0, "runs": 1.0, "rbi": 1.0},
    "hitter fantasy points underdog": {
        "singles": 3.0, "doubles": 6.0, "triples": 8.0, "home runs": 10.0, "runs": 2.0,
        "rbi": 2.0, "walks": 3.0, "stolen bases": 4.0,
    },
    "pitcher fantasy points underdog": {
        "pitcher win": 5.0, "pitcher strikeouts": 3.0, "earned runs": -3.0, "innings": 3.0,
        "quality start": 5.0,
    },
}  # fmt: skip

# How a plate appearance ends. The first ``STREAMS`` are the kinds a team's strength speeds;
# an out in play (an error, a fielder's choice and a sacrifice with it) is what they are
# measured against.
KINDS = ("strikeout", "walk", "single", "double", "triple", "home run", "out in play")
(STRIKEOUT, WALK, SINGLE, DOUBLE, TRIPLE, HOME_RUN, IN_PLAY) = range(len(KINDS))
STREAMS = IN_PLAY
# The box's batter and pitcher columns of each kind but the last; a pitcher's hit is one of
# any kind.
BATTED = np.array([STRUCK_OUT, WALKS, SINGLES, DOUBLES, TRIPLES, HOME_RUNS])
_PITCHED = np.array([STRIKEOUTS, WALKED, HITS_ALLOWED, HITS_ALLOWED, HITS_ALLOWED, HITS_ALLOWED])
# Pitches of a plate appearance are drawn by how it ends: a strikeout, a walk, or the rest.
COUNTS = 3
COUNT_OF_KIND = np.array([0, 1, 2, 2, 2, 2, 2])
MOST_PITCHES = 16

LINEUP = 9
BASES = 8
OUTS_AN_INNING = 3
INNINGS_PLAYED = 9
# The innings of the game's second early window, which the books price beside the first.
FIRST_FIVE = 5
# An inning no game reaches: the loop's stop where a tie would not break.
LAST_INNING = 40
# Where a runner goes on a play, as a table's code holds it: nobody on that base, out, a base,
# or home. A code holds the batter's and the three runners', the runs batted in and which of
# the runners are credited a steal.
NOBODY, OUT, SCORED = 0, 1, 5
_PLACES = 6
_RBI = _PLACES**4
_STOLE = _RBI * 5
# Transitions a cell of a table keeps, the commonest: the rest are a few in a thousand.
MOST_WAYS = 24

# A starter's exit is fitted by how far his pitches stand from his usual count, in steps of
# ``PITCH_STEP`` from ``FEWEST_PITCHES`` under it, by the runs charged to him so far, and by
# whether an inning is about to begin.
PITCH_STEP = 5
FEWEST_PITCHES = -60
PITCH_BINS = 22
MOST_RUNS = 7
# A lineup's starter is replaced by the inning and by how far apart the sides are.
SUB_INNINGS = 10
LEADS = np.array([3, 6])
# A starter's win wants five innings of him, a quality start six with three earned runs at
# most.
WIN_OUTS = 15
QUALITY_OUTS = 18
QUALITY_RUNS = 3
TIMES_THROUGH = 3
# A side's running numbers through a game (``line``): its runs, the slot due up, and its
# starter's pitches and batters faced. And its two flags: its starter still pitches, and the
# lead it holds was taken while he was its pitcher of record.
SCORE, SLOT, THROWN, MET = range(4)
ON_MOUND, LED = range(2)


def pack(batter: int, first: int, second: int, third: int, rbi: int = 0, stole: int = 0) -> int:
    """A transition's code: where each went (``NOBODY``, ``OUT``, a base + 1, ``SCORED``)."""
    places = batter + _PLACES * (first + _PLACES * (second + _PLACES * third))
    return places + _RBI * rbi + _STOLE * stole


@njit
def _uniform(state):
    """The next state of a game's generator (splitmix64) and a uniform number in [0, 1)."""
    state += np.uint64(0x9E3779B97F4A7C15)
    mixed = state
    mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    mixed = mixed ^ (mixed >> np.uint64(31))
    return state, (mixed >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit
def _way(cumulative, uniform):
    """The first of a cell's transitions whose cumulative share passes ``uniform``."""
    way = 0
    while way < len(cumulative) - 1 and uniform >= cumulative[way]:
        way += 1
    return way


@njit
def _held(on):
    """The bases held, as a table's cell: first counts 1, second 2, third 4."""
    return int(on[1] >= 0) + 2 * int(on[2] >= 0) + 4 * int(on[3] >= 0)


@njit
def _stealer(on):
    """The base whose runner may steal: first with second open, else second with third open."""
    if on[1] >= 0 and on[2] < 0:
        return 1
    if on[2] >= 0 and on[3] < 0:
        return 2
    return 0


@njit
def _move(code, on, mine, batter, charged, tally, pitcher, earned, state):
    """Carry out one transition: the bases, and the box of whoever scored, stole or allowed it.

    Args:
        code: The transition (``pack``).
        on: (4,) who holds each base, by box row, -1 for nobody; ``on[0]`` is unused.
        mine: (4,) whether the runner on each base is charged to the fielding side's starter.
        batter: The batter's box row, -1 on a running play.
        charged: Whether a batter who reaches is the starter's.
        tally: (players, stats) the game's box.
        pitcher: The fielding side's starter's box row.
        earned: The chance a run charged to a pitcher is earned.
        state: The game's generator state.

    Returns:
        The generator state, the outs made, and the runs scored.
    """
    code = int(code)
    stole, rbi, places = code // _STOLE, (code // _RBI) % 5, code % _RBI
    held, owed = on.copy(), mine.copy()
    held[0], owed[0] = batter, charged
    on[:] = -1
    mine[:] = False
    outs = runs = 0
    for base in range(3, -1, -1):
        to = (places // _PLACES**base) % _PLACES
        runner = held[base]
        if to == NOBODY:
            continue
        if to == OUT:
            outs += 1
        elif to == SCORED:
            runs += 1
            state = _score(runner, owed[base], tally, pitcher, earned, state)
        else:
            on[to - 1], mine[to - 1] = runner, owed[base]
        if ((stole << 1) >> base) & 1:
            tally[runner, STOLEN] += 1
    if batter >= 0:
        tally[batter, RBI] += rbi
    return state, outs, runs


@njit
def _score(runner, owed, tally, pitcher, earned, state):
    """Credit a run to who scored it, and to the starter where the runner was his."""
    tally[runner, RUNS] += 1
    if owed:
        tally[pitcher, RUNS_ALLOWED] += 1
        state, uniform = _uniform(state)
        tally[pitcher, EARNED] += uniform < earned
    return state


@njit
def _relieve(state, line, flags, usual, charged, opening, hook):
    """Take a starter out where the table has one so placed leave before the next batter."""
    if flags[ON_MOUND] and line[MET] > 0:
        step = (line[THROWN] - usual - FEWEST_PITCHES) // PITCH_STEP
        step = min(max(int(step), 0), PITCH_BINS - 1)
        state, uniform = _uniform(state)
        if uniform < hook[step, min(charged, MOST_RUNS), opening]:
            flags[ON_MOUND] = False
    return state


@njit
def _due_up(state, inning, line, starting, batting, order, bench, replaced):
    """Who bats next for a side: its slot's starter, or its bench once he has been replaced."""
    slot = line[batting, SLOT]
    if starting[batting, slot]:
        apart = abs(line[0, SCORE] - line[1, SCORE])
        lead = int(apart >= LEADS[0]) + int(apart >= LEADS[1])
        state, uniform = _uniform(state)
        if uniform < replaced[min(inning, SUB_INNINGS) - 1, lead]:
            starting[batting, slot] = False
    return state, (order[slot] if starting[batting, slot] else bench)


@njit
def _steal(state, outs, on, mine, running, tally, pitcher, earned, tables):
    """A try to steal by the runner who may, where he makes one: the state, outs and runs."""
    steal, steal_way, stolen = tables
    base = _stealer(on)
    if base == 0:
        return state, 0, 0
    bases, runner = _held(on), on[base]
    state, uniform = _uniform(state)
    if uniform >= steal[bases, outs] * running[runner, 0]:
        return state, 0, 0
    state, uniform = _uniform(state)
    safe = int(uniform < running[runner, base])
    state, uniform = _uniform(state)
    way = _way(steal_way[bases, outs, safe], uniform)
    code = stolen[bases, outs, safe, way]
    return _move(code, on, mine, -1, False, tally, pitcher, earned, state)


@njit
def _slip(state, outs, on, mine, tally, pitcher, earned, tables):
    """A wild pitch, passed ball, balk or pickoff, where one comes: the state, outs and runs."""
    wild, wild_way, slipped = tables
    bases = _held(on)
    if bases == 0:
        return state, 0, 0
    state, uniform = _uniform(state)
    if uniform >= wild[bases, outs]:
        return state, 0, 0
    state, uniform = _uniform(state)
    way = _way(wild_way[bases, outs], uniform)
    return _move(slipped[bases, outs, way], on, mine, -1, False, tally, pitcher, earned, state)


@njit
def _run(state, outs, on, mine, running, tally, pitcher, earned, steals, slips):
    """The running plays before a plate appearance, twice over where the first round had one."""
    made = scored = 0
    for _ in range(2):
        state, out, runs = _steal(
            state, outs + made, on, mine, running, tally, pitcher, earned, steals
        )
        made += out
        scored += runs
        ran = out + runs
        if outs + made < OUTS_AN_INNING:
            before = _held(on)
            state, out, runs = _slip(state, outs + made, on, mine, tally, pitcher, earned, slips)
            made += out
            scored += runs
            ran += out + runs + int(before != _held(on))
        if ran == 0 or outs + made >= OUTS_AN_INNING:
            break
    return state, made, scored


@njit
def _plate(
    state, batter, outs, on, mine, matchup, speed, by_time, pitches, ways, tally, pitcher, earned,
    staff, flags, count, exposure,
):  # fmt: skip
    """One plate appearance: how it ends, its pitches, where everybody goes, and the box.

    The kinds race, each at its rate: the first to come is how the plate appearance ends, and
    the time it took is drawn with it. ``exposure`` adds what each kind's rate led to expect
    over that time, which is what lets a game be weighed at another strength exactly.

    Returns:
        The generator state, the outs made, and the runs scored.
    """
    advance, advance_way = ways
    by_starter = flags[ON_MOUND]
    rate = matchup[batter, int(not by_starter)] * speed
    if by_starter:
        rate = rate * by_time[min(staff[MET] // LINEUP, TIMES_THROUGH - 1)]
    total = rate.sum()
    state, uniform = _uniform(state)
    kind = _way(np.cumsum(rate) / total, uniform)
    state, uniform = _uniform(state)
    exposure += -np.log(1.0 - uniform) / total * rate[:STREAMS]
    state, uniform = _uniform(state)
    threw = _way(pitches[COUNT_OF_KIND[kind]], uniform)
    state, uniform = _uniform(state)
    cell = (kind, _held(on), outs)
    way = _way(advance_way[cell], uniform)
    state, out, runs = _move(
        advance[cell][way], on, mine, batter, by_starter, tally, pitcher, earned, state
    )
    tally[batter, PA] += 1
    if kind < STREAMS:
        count[kind] += 1
        tally[batter, BATTED[kind]] += 1
    if by_starter:
        tally[pitcher, FACED] += 1
        tally[pitcher, PITCHES] += threw
        tally[pitcher, OUTS] += out
        tally[pitcher, HOMERS_ALLOWED] += kind == HOME_RUN
        if kind < STREAMS:
            tally[pitcher, _PITCHED[kind]] += 1
        staff[THROWN] += threw
        staff[MET] += 1
    return state, out, runs


@njit
def _half(
    state, inning, batting, line, starting, flags, on, mine, order, rows, usual, matchup, speed,
    running, tables, extra_runner, tally, count, exposure,
):  # fmt: skip
    """One side's turn at bat in an inning; the generator state after it."""
    (advance, advance_way, pitches, by_time, steal, steal_way, stolen, wild, wild_way, slipped,
     hook, replaced, earned) = tables  # fmt: skip
    bench, mound = rows
    fielding = 1 - batting
    pitcher = mound[fielding]
    # The home side's turn from the ninth on ends with the run that puts it ahead.
    sudden = batting == 1 and inning >= INNINGS_PLAYED
    outs = 0
    on[:] = -1
    mine[:] = False
    if inning > INNINGS_PLAYED and extra_runner:
        before = (line[batting, SLOT] - 1) % LINEUP
        on[2] = order[before] if starting[batting, before] else bench[batting]
    opening = 1
    while _goes_on(outs, sudden, line):
        ahead = line[batting, SCORE] > line[fielding, SCORE]
        state = _relieve(
            state, line[fielding], flags[fielding], usual[fielding],
            tally[pitcher, RUNS_ALLOWED], opening, hook,
        )  # fmt: skip
        state, batter = _due_up(
            state, inning, line, starting, batting, order, bench[batting], replaced
        )
        state, out, runs = _run(
            state, outs, on, mine, running, tally, pitcher, earned,
            (steal, steal_way, stolen), (wild, wild_way, slipped),
        )  # fmt: skip
        tally[pitcher, OUTS] += out * flags[fielding, ON_MOUND]
        outs += out
        line[batting, SCORE] += runs
        if _goes_on(outs, sudden, line):
            state, out, runs = _plate(
                state, batter, outs, on, mine, matchup, speed, by_time, pitches,
                (advance, advance_way), tally, pitcher, earned, line[fielding],
                flags[fielding], count, exposure,
            )  # fmt: skip
            outs += out
            line[batting, SCORE] += runs
            line[batting, SLOT] = (line[batting, SLOT] + 1) % LINEUP
            opening = 0
        _lead(line, flags, batting, ahead)
    return state


@njit
def _goes_on(outs, sudden, line):
    """Whether a turn at bat has an out left and, where a lead ends it, no lead yet."""
    return outs < OUTS_AN_INNING and not (sudden and line[1, SCORE] > line[0, SCORE])


@njit
def _lead(line, flags, batting, ahead):
    """Mark whose starter a lead just taken belongs to, and drop one just lost."""
    fielding = 1 - batting
    if line[batting, SCORE] > line[fielding, SCORE] and not ahead:
        flags[batting, LED] = flags[batting, ON_MOUND]
    elif line[batting, SCORE] == line[fielding, SCORE]:
        flags[fielding, LED] = False


@njit
def _decide(tally, line, flags, mound):
    """A starter's whole innings, his quality start and his win, once the game is over."""
    for team in range(2):
        starter = mound[team]
        got = tally[starter, OUTS]
        tally[starter, INNINGS] = got // OUTS_AN_INNING
        tally[starter, QUALITY] = got >= QUALITY_OUTS and tally[starter, EARNED] <= QUALITY_RUNS
        won = line[team, SCORE] > line[1 - team, SCORE]
        tally[starter, WIN] = won and flags[team, LED] and got >= WIN_OUTS


@njit
def _keep(inning, tally, line, first_box, first_score, five_score):
    """Keep the box and the score as the first inning ends, and the score as the fifth does."""
    if inning == 1:
        first_box[:] = tally
        first_score[:] = line[:, SCORE]
    if inning == FIRST_FIVE:
        five_score[:] = line[:, SCORE]


@njit(cache=True, parallel=True)
def play_games(
    seeds, order, rows, usual, matchup, speed, running, tables, extra_runner, box, first_box,
    score, first_score, five_score, count, exposure,
):  # fmt: skip
    """Play every simulated game of one matchup, filling the boxes, scores and weights.

    Each game runs on its own generator, so the games are played in parallel and a game's
    seed alone decides it.

    Args:
        seeds: (games,) each game's generator seed.
        order: (games, 2, ``LINEUP``) each side's batting order, as box rows.
        rows: The (2,) box row of each side's bench, which bats for whoever is replaced, and
            that of each side's starting pitcher.
        usual: (2,) the pitches each side's starter usually throws.
        matchup: (players, 2, kinds) by batter, the chance of each kind against the other
            side's starter, then against its bullpen.
        speed: (2, kinds) what each side's strength multiplies its kinds' rates by.
        running: (players, 3) by runner, the multiple of the league's tries to steal he
            makes against this battery, and his chance of being safe at second and at third.
        tables: ``BaseballTables``' played fields (``tables.PLAYED``).
        extra_runner: Whether an extra inning starts with a runner on second.
        box: (games, players, stats) filled in place.
        first_box: The same at the end of the first inning.
        score: (games, 2) away and home runs, filled in place.
        first_score: The same at the end of the first inning.
        five_score: The same at the end of the fifth.
        count: (games, 2, ``STREAMS``) each side's plate appearances of each kind strength
            speeds, filled in place.
        exposure: (games, 2, ``STREAMS``) what the rates they were drawn at led to expect of
            each over the time the draws took, filled in place.
    """
    for game in prange(len(seeds)):
        state = seeds[game]
        tally = box[game]
        line = np.zeros((2, 4), np.int64)
        starting = np.ones((2, LINEUP), np.bool_)
        flags = np.zeros((2, 2), np.bool_)
        flags[:, ON_MOUND] = True
        on = np.full(4, -1, np.int64)
        mine = np.zeros(4, np.bool_)
        for inning in range(1, LAST_INNING):
            for batting in range(2):
                # The home side does not bat in a last inning it leads going into.
                if batting == 0 or inning < INNINGS_PLAYED or line[1, SCORE] <= line[0, SCORE]:
                    state = _half(
                        state, inning, batting, line, starting, flags, on, mine,
                        order[game, batting], rows, usual, matchup, speed[batting], running,
                        tables, extra_runner, tally, count[game, batting],
                        exposure[game, batting],
                    )  # fmt: skip
            _keep(inning, tally, line, first_box[game], first_score[game], five_score[game])
            if inning >= INNINGS_PLAYED and line[0, SCORE] != line[1, SCORE]:
                break
        score[game] = line[:, SCORE]
        _decide(tally, line, flags, rows[1])
