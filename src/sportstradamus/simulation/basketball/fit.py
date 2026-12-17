"""Basketball's league tables, counted off the play-by-play store.

A play is what the engine plays: a shot, a player's turnover, or a trip to the line no shot
is counted with. Everything between two of them (a rebound, a foul that sends nobody to the
line, a team's own turnover) belongs to the later one's seconds. How a play began is what
the play before it in its period left (``plays.BEGAN``).
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from sportstradamus.simulation.basketball import pbp
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.history import TIER_SECONDS, TIERS
from sportstradamus.simulation.basketball.plays import RULES
from sportstradamus.simulation.rates import pooled, pulled, tally
from sportstradamus.simulation.roles import tiers

# The longest a play's seconds are counted apart; a longer one (a shot clock reset twice)
# counts as this.
SECONDS_CAP = 48
# The margins the last period's bands part at. Under ten points a game is still played out.
BENCH_MARGINS = (10, 15, 20, 25)
# Seconds of the last period a margin is read for.
BENCH_CHUNK = 60
_LAST_THROW = r"1 of 1|2 of 2|3 of 3"
# Free throws the ball is not live after: the fouled team keeps it. A technical's is no
# numbered throw at all.
_KEPT_AFTER = "Flagrant|Clear Path"
# Plays a beginning's own counts are pulled toward all plays' by: one seen thousands of times
# keeps its own, and one a thin store never saw reads as any play.
SPARSE_PLAYS = 1.0
# Plays a band of the late table's own counts are pulled toward all plays' by: a band holds
# a few hundred, and one a thin store never saw reads as any play.
LATE_PRIOR = 20.0
# Splitting the last shot clock and resolving three competing plays leaves smaller cells.
OUTCOME_PRIOR = 60.0
# Exclude the last minute when measuring ordinary play frequencies.
BASELINE_SECONDS = 60
# The rates a half may wear a lead away at, between which ``lead_pull`` solves: from next to
# none to all of it many times over.
_SLOWEST_WEAR, _FASTEST_WEAR = 1e-9, 50.0


def fit(
    events: pd.DataFrame,
    stints: pd.DataFrame,
    usual: pd.Series,
    league: str = "NBA",
) -> dict[str, np.ndarray]:
    """The league tables ``tables.compile_tables`` reads off the store's plays alone.

    The court-share tables and the spreads of the pregame draws come of the games' boxes
    (``priors.fit_pulls``), and the lead's pull of the lined games' halves once form's
    spread is known (``lead_pull``).

    Args:
        events: The store's events (``pbp.EVENT_DTYPES``) of the games fitted on.
        stints: Their stints.
        usual: By player id, his mean seconds of a regulation game.
        league: Its ``plays.RULES`` give the periods' lengths.

    Returns:
        By ``BasketballTables`` field: ``seconds`` as (``plays.BEGAN``, ``SECONDS_CAP`` + 1)
        probabilities of a play's seconds by how it began; the rest as the field describes
        it. ``late`` is ``late_table``'s. Beside them, what ``lead_pull`` turns a half's
        answer into a pull on a shot by: ``half_pairs``, the plays a team ends in a half,
        and ``shot_weight``, the points a play gains per unit of log odds on its shot.
    """
    events = events.sort_values(["game_id", "order"], ignore_index=True)
    kind, text, game = events["kind"], events["sub_type"], events["game_id"]
    shot, throw = kind == pbp.SHOT, kind == pbp.FREE_THROW
    made = events["made"]
    trip = throw & text.str.contains(pbp.TRIP_START)
    turnover = (kind == pbp.TURNOVER) & (events["player"] > 0)
    play = shot | turnover | trip

    plays = events[play]
    rules = RULES[league]
    in_period = [plays["game_id"], plays["period"]]
    before = plays.groupby(in_period)[["team", "seconds_left"]].shift()
    left = pd.Series(
        np.select(
            [shot & made, shot, turnover],
            [pl.AFTER_MAKE, pl.AFTER_MISS, pl.DEAD_BALL],
            pl.AFTER_THROWS,
        ),
        events.index,
    )[play]
    stolen = (kind == pbp.STEAL).groupby(game).cumsum()[play].groupby(in_period).diff() > 0
    began = np.select(
        [before["team"].isna(), before["team"] == plays["team"], stolen],
        [pl.PERIOD_START, pl.KEPT, pl.AFTER_STEAL],
        left.groupby(in_period).shift(),
    ).astype(int)
    length = np.where(plays["period"] > rules.periods, rules.overtime_seconds, rules.period_seconds)
    elapsed = before["seconds_left"].fillna(pd.Series(length, plays.index))
    spent = (elapsed - plays["seconds_left"]).round().clip(0, SECONDS_CAP).astype(int)
    seconds = tally(began, spent.to_numpy(), (len(pl.BEGAN), SECONDS_CAP + 1))
    shooting = shot[play].to_numpy()
    three = (plays["points"] == 3).to_numpy()[shooting].astype(int)
    fell = tally(
        began[shooting] * 2 + three,
        plays["made"].to_numpy()[shooting].astype(int),
        (len(pl.BEGAN), 2, 2),
    )
    every = fell.sum(axis=0)
    # A play finds the score the event before it left; the home team is the one a rise of
    # the home score is first written for.
    found = events.groupby(game)[["home_score", "away_score"]].shift().fillna(0)
    home = events[events["home_score"] > found["home_score"]].groupby("game_id")["team"].first()
    ours = np.where(plays["team"] == plays["game_id"].map(home), 1, -1)
    lead = ours * (found["home_score"] - found["away_score"])[play]
    closing = (plays["period"] >= rules.periods) & elapsed.between(
        0, pl.LATE_SECONDS, inclusive="right"
    )
    band = 1 + np.searchsorted(pl.LATE_LEADS, lead, "right")
    ended = pd.DataFrame(
        {
            "stage": np.where(closing, band + (elapsed > pl.LATE_SECONDS / 2) * pl.LATE_BANDS, 0),
            "ordinary": (plays["period"] < rules.periods) | (elapsed > BASELINE_SECONDS),
            "spent": spent,
            "trip": trip[play],
            "shot": shooting,
            "three": plays["points"] == 3,
            "made": plays["made"],
        }
    )

    and_one = events[pbp.fouled_makes(events)]
    swatted = events[shot | (kind == pbp.BLOCK)]
    blocked = swatted.groupby("game_id")["points"].shift()[swatted["kind"] == pbp.BLOCK]

    makes, misses = (
        _by_value(events.loc[shot & made, "points"]),
        _by_value(events.loc[shot & ~made, "points"]),
    )
    assists = _by_value(events.loc[shot & made & (events["second"] > 0), "points"])
    blocks = _by_value(blocked)
    charges = (turnover & (text == "Offensive Foul Turnover")).sum()
    whistles = (events["personal"] & ~text.str.startswith("Offensive")).sum()
    at_line = trip.sum() + len(and_one)
    # Plays a team ends in a half, and the points a play gains per unit of log odds on its
    # shot: what turns the answer of a second half to the first into a pull on a shot.
    pairs = (plays["period"] <= rules.periods).sum() / (
        2 * plays["game_id"].nunique() * rules.periods / rules.first_periods
    )
    shot_weight = (np.array([2, 3]) * every.prod(axis=1) / every.sum(axis=1)).sum() / len(plays)
    free_throw_board, team_board = _board_tables(events)
    return {
        "seconds": pooled(seconds, 0, SPARSE_PLAYS),
        "began_make": _odds(pooled(fell, 0, SPARSE_PLAYS)[..., 1])
        / _odds(every[:, 1] / every.sum(axis=1)),
        "half_pairs": np.array(pairs),
        "shot_weight": np.array(shot_weight),
        "and_one": _by_value(and_one["points"]) / makes,
        "three_shots": np.array((trip & text.str.contains("1 of 3")).mean() / trip.mean()),
        "assisted": (assists / makes) / (assists.sum() / makes.sum()),
        "blocked": (blocks / misses) / (blocks.sum() / misses.sum()),
        "charge": np.array(charges / (turnover.sum() - (kind == pbp.STEAL).sum())),
        "loose_foul": np.array((whistles - at_line) / (play.sum() - at_line)),
        "technical": np.array((throw & text.str.contains("Technical")).sum() / play.sum()),
        "free_throw_board": free_throw_board,
        "team_board": team_board,
        "bench_margins": np.array(BENCH_MARGINS, dtype=float),
        "bench": bench_table(events, stints, usual, league),
        "late": late_table(ended),
    }


def late_table(plays: pd.DataFrame) -> np.ndarray:
    """Relative play rates and shot odds by the offense's lead and time on the clock."""
    # Non-closing plays in the final minute enter the pace baseline only.
    regular = plays["ordinary"]
    choices = plays[regular | plays["stage"].gt(0)]
    shots = choices[choices["shot"]]
    stage = choices["stage"].to_numpy()
    outcome = choices["trip"].to_numpy(int) + 2 * choices["shot"].to_numpy(int)
    calls = tally(stage, outcome, (pl.LATE_STAGES, 3))
    normal = calls[0] / calls[0].sum()
    scales = pulled(calls, normal, OUTCOME_PRIOR) / normal

    def beside(cells: np.ndarray, values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        counts = tally(cells, values, shape)
        rate = counts[0] / counts[0].sum(axis=-1, keepdims=True)
        return _odds(pulled(counts, rate, OUTCOME_PRIOR)[..., 1]) / _odds(rate[..., 1])

    cells = shots["stage"].to_numpy()
    three = shots["three"].to_numpy(int)
    selection = beside(cells, three, (pl.LATE_STAGES, 2))
    makes = beside(cells * 2 + three, shots["made"].to_numpy(int), (pl.LATE_STAGES, 2, 2))

    # Only the earlier 12 seconds give a pace estimate uncensored by the horn.
    timed = plays[plays["stage"] > pl.LATE_BANDS]
    bands = timed["stage"].to_numpy() - pl.LATE_BANDS - 1
    seconds = np.bincount(bands, timed["spent"], minlength=pl.LATE_BANDS)
    count = np.bincount(bands, minlength=pl.LATE_BANDS)
    pace = (seconds / plays["spent"].mean() + LATE_PRIOR) / (count + LATE_PRIOR)
    return np.column_stack(
        [np.r_[1.0, pace, pace], scales[:, 1], selection, makes, scales[:, 0], scales[:, 2]]
    )


def _by_value(counted: pd.Series) -> np.ndarray:
    """How many of the shot values ``counted`` are twos, then threes."""
    return np.array([(counted == 2).sum(), (counted == 3).sum()], dtype=float)


def _board_tables(events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """``free_throw_board`` and ``team_board``, off the rebounds of a live ball.

    What a rebound follows says whether the ball was live: the feed also writes a team
    rebound after a free throw with another to come, and after a heave. It writes none
    after a make.
    """
    kind = events["kind"]
    shot, throw = kind == pbp.SHOT, kind == pbp.FREE_THROW
    ball = events[shot | throw | (kind == pbp.REBOUND) | (kind == pbp.HEAVE)]
    before = ball.groupby("game_id")[["kind", "sub_type", "made", "player"]].shift()
    after_throw = (
        (before["kind"] == pbp.FREE_THROW)
        & before["sub_type"].str.contains(_LAST_THROW, na=False)
        & ~before["sub_type"].str.contains(_KEPT_AFTER, na=False)
    )
    board = ball[
        (ball["kind"] == pbp.REBOUND) & ((before["kind"] == pbp.SHOT) | after_throw)
    ].assign(after_throw=after_throw)
    ours = board.groupby("after_throw")["offensive"].mean()
    nobodys = board[board["player"] == 0]
    team_board = (
        np.array([nobodys["offensive"].sum(), (~nobodys["offensive"]).sum()], dtype=float)
        / (board["player"] > 0).sum()
    )
    return np.array(_odds(ours[True]) / _odds(ours[False])), team_board


def _odds(chance: float | np.ndarray) -> float | np.ndarray:
    return chance / (1 - chance)


def lead_pull(halves: pd.DataFrame, pairs: float, shot_weight: float, form_sd: float) -> float:
    """The log odds a shot loses per point its team leads by.

    Real second halves answer the first: a team ahead of the book's spread at the half
    gives a part of it back, where the form a simulated team holds all game says it would
    add to it. A margin that wears away at one rate through a half keeps ``held`` of what
    it began the half at, and a team's form adds ``carried`` of a half's worth while it
    wears, so the slope of the second half's margin on the first's is
    ``held - 1 + carried ** 2 * form``, ``form`` the share of the first half's variance
    that form would make unworn. The rate is solved from that. Each of a half's pairs of
    plays, one a team, then takes its share of the rate, a point of lead costing each
    team's play ``shot_weight`` times the pull. Games that answer no more than form
    explains, as a thin store's may, read no pull.

    Args:
        halves: By lined game, the home team's margin over the first half and over the
            second of regulation, each less half the book's spread (``first``, ``second``).
        pairs: Plays a team ends in a half.
        shot_weight: Points a play gains per unit of log odds on its shot.
        form_sd: The spread of a team's form, in those log odds.
    """
    spread = halves["first"].var()
    answer = halves["first"].cov(halves["second"]) / spread
    form = 2 * (form_sd * shot_weight * pairs) ** 2 / spread

    def unexplained(rate: float) -> float:
        held = np.exp(-rate)
        return held - 1 + ((1 - held) / rate) ** 2 * form - answer

    if not answer < form:
        return 0.0
    rate = brentq(unexplained, _SLOWEST_WEAR, _FASTEST_WEAR)
    return -np.expm1(-rate / pairs) / (2 * shot_weight)


def bench_table(
    events: pd.DataFrame, stints: pd.DataFrame, usual: pd.Series, league: str
) -> np.ndarray:
    """How the last period's court time leans to the bench as the margin grows.

    The last period of regulation is cut into ``BENCH_CHUNK``s, each read at the margin it
    began at. A cell is the mean share of a chunk that players of a tier (by their usual
    minutes) spent on the court, beside the same tier's over every chunk: a player's usual
    minutes are his close games' and his routs' together, so a close game plays the
    starters past them.

    Returns:
        (``BENCH_MARGINS`` + 1, ``TIERS``); 1 where nobody of a tier was seen at a margin.
    """
    rules = RULES[league]
    last = rules.periods
    starts = np.arange(0, rules.period_seconds, BENCH_CHUNK)
    # An overtime's events fall past every chunk's clock, so none reads its margin off one.
    scored = events[["game_id", "period", "seconds_left"]].assign(
        margin=(events["home_score"] - events["away_score"]).abs(),
    )
    scored["clock"] = (scored["period"] * rules.period_seconds - scored["seconds_left"]).astype(
        float
    )
    games = np.sort(scored["game_id"].unique())
    chunks = pd.DataFrame(
        {
            "game_id": np.repeat(games, len(starts)),
            "chunk": np.tile(np.arange(len(starts)), len(games)),
            "clock": np.tile((last - 1) * rules.period_seconds + starts, len(games)).astype(float),
        }
    )
    chunks = pd.merge_asof(
        chunks.sort_values("clock"),
        scored[["game_id", "clock", "margin"]].sort_values("clock"),
        on="clock",
        by="game_id",
    )
    late = stints[stints["period"] == last]
    # Seconds of each chunk a stint covers, on the period's clock running down.
    high = rules.period_seconds - starts
    on = np.clip(
        np.minimum(late["start_left"].to_numpy()[:, None], high)
        - np.maximum(late["end_left"].to_numpy()[:, None], high - BENCH_CHUNK),
        0,
        None,
    )
    court = (
        pd.DataFrame(on, late.index)
        .groupby([late["game_id"], late["player"]])
        .sum()
        .rename_axis(columns="chunk")
    )
    # Everyone who played in the game is a row of every chunk: off the court is a share of 0.
    played = stints.drop_duplicates(["game_id", "player"]).set_index(["game_id", "player"]).index
    share = (court.reindex(played, fill_value=0.0) / BENCH_CHUNK).stack().rename("share")
    rows = share.reset_index().merge(chunks, on=["game_id", "chunk"])
    rows = rows.assign(
        band=np.searchsorted(BENCH_MARGINS, rows["margin"], side="right"),
        tier=tiers(rows["player"].map(usual).fillna(0.0), TIER_SECONDS),
    )
    mean = rows.groupby(["band", "tier"])["share"].mean().unstack()
    mean = mean.reindex(index=range(len(BENCH_MARGINS) + 1), columns=range(TIERS))
    return (mean / rows.groupby("tier")["share"].mean()).fillna(1.0).to_numpy()
