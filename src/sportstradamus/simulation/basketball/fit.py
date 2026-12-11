"""Basketball's league tables, counted off the play-by-play store.

A play is what the engine plays: a shot, a player's turnover, or a trip to the line no shot
is counted with. Everything between two of them (a rebound, a foul that sends nobody to the
line, a team's own turnover) belongs to the later one's seconds.
"""

import numpy as np
import pandas as pd

from sportstradamus.simulation.basketball import pbp
from sportstradamus.simulation.basketball.history import TIERS, tiers
from sportstradamus.simulation.basketball.plays import RULES
from sportstradamus.simulation.rates import tally

# The longest a play's seconds are counted apart; a longer one (a shot clock reset twice)
# counts as this.
SECONDS_CAP = 48
# The margins the last period's bands part at. Under ten points a game is still played out.
BENCH_MARGINS = (10, 15, 20, 25)
# Seconds of the last period a margin is read for.
BENCH_CHUNK = 60
_TRIP = r"1 of [23]"
_LAST_THROW = r"1 of 1|2 of 2|3 of 3"
# Free throws the ball is not live after: the fouled team keeps it. A technical's is no
# numbered throw at all.
_KEPT_AFTER = "Flagrant|Clear Path"


def fit(
    events: pd.DataFrame, stints: pd.DataFrame, usual: pd.Series, league: str = "NBA"
) -> dict[str, np.ndarray]:
    """The league tables ``tables.compile_tables`` reads, but the two court-share ones.

    Args:
        events: The store's events (``pbp.EVENT_DTYPES``) of the games fitted on.
        stints: Their stints.
        usual: By player id, his mean seconds of a regulation game.
        league: Its ``plays.RULES`` give the periods' lengths.

    Returns:
        By ``BasketballTables`` field: ``seconds`` as (2, ``SECONDS_CAP`` + 1) probabilities
        of a play's seconds, off a change of hands and off an offensive rebound; the rest as
        the field describes it.
    """
    events = events.sort_values(["game_id", "order"], ignore_index=True)
    kind, text, game = events["kind"], events["sub_type"], events["game_id"]
    shot, throw = kind == pbp.SHOT, kind == pbp.FREE_THROW
    made = events["made"]
    trip = throw & text.str.contains(_TRIP) & (events["player"] > 0)
    lone = throw & text.str.endswith("1 of 1")
    turnover = (kind == pbp.TURNOVER) & (events["player"] > 0)
    play = shot | turnover | trip

    # What a rebound follows says whether the ball was live: the feed also writes a team
    # rebound after a free throw with another to come, and after a heave.
    ball = events[shot | throw | (kind == pbp.REBOUND) | (kind == pbp.HEAVE)]
    before = ball.groupby("game_id")[["kind", "sub_type", "made", "player"]].shift()
    after_throw = (
        (before["kind"] == pbp.FREE_THROW)
        & before["sub_type"].str.contains(_LAST_THROW, na=False)
        & ~before["sub_type"].str.contains(_KEPT_AFTER, na=False)
    )
    board = ball[
        (ball["kind"] == pbp.REBOUND)
        & (before["made"] == False)  # noqa: E712
        & ((before["kind"] == pbp.SHOT) | after_throw)
    ].assign(after_throw=after_throw)
    kept = board.loc[board["offensive"]]
    ours = board.groupby("after_throw")["offensive"].mean()
    by_player = (board["player"] > 0).sum()
    nobodys = board[board["player"] == 0]

    kept_before = (
        pd.Series(0, events.index)
        .add(pd.Series(1, kept.index), fill_value=0)
        .groupby(game)
        .cumsum()[play]
    )
    plays = events[play]
    rules = RULES[league]
    length = np.where(plays["period"] > rules.periods, rules.overtime_seconds, rules.period_seconds)
    in_period = [plays["game_id"], plays["period"]]
    elapsed = (
        plays["seconds_left"].groupby(in_period).shift().fillna(pd.Series(length, plays.index))
    )
    spent = (elapsed - plays["seconds_left"]).round().clip(0, SECONDS_CAP).astype(int)
    second = kept_before.groupby(plays["game_id"]).diff().fillna(0) > 0
    seconds = tally(second.to_numpy().astype(int), spent.to_numpy(), (2, SECONDS_CAP + 1))

    # A made shot's free throw is the next thing its shooter does at the line.
    scoring = events[shot | throw]
    following = scoring.groupby("game_id")[["player"]].shift(-1)
    fouled = lone.reindex(scoring.index).groupby(scoring["game_id"]).shift(-1, fill_value=False)
    and_one = scoring[
        (scoring["kind"] == pbp.SHOT) & fouled & (following["player"] == scoring["player"])
    ]
    swatted = events[shot | (kind == pbp.BLOCK)]
    blocked = swatted.groupby("game_id")[["kind", "points"]].shift()[swatted["kind"] == pbp.BLOCK]
    blocked = blocked.loc[blocked["kind"] == pbp.SHOT, "points"]

    def by_value(counted: pd.Series) -> np.ndarray:
        return np.array([(counted == 2).sum(), (counted == 3).sum()], dtype=float)

    makes, misses = (
        by_value(events.loc[shot & made, "points"]),
        by_value(events.loc[shot & ~made, "points"]),
    )
    assists = by_value(events.loc[shot & made & (events["second"] > 0), "points"])
    blocks = by_value(blocked)
    charges = (turnover & (text == "Offensive Foul Turnover")).sum()
    whistles = (events["personal"] & ~text.str.startswith("Offensive")).sum()
    at_line = trip.sum() + len(and_one)
    return {
        "seconds": seconds / seconds.sum(axis=1, keepdims=True),
        "and_one": by_value(and_one["points"]) / makes,
        "three_shots": np.array((trip & text.str.contains("1 of 3")).mean() / trip.mean()),
        "assisted": (assists / makes) / (assists.sum() / makes.sum()),
        "blocked": (blocks / misses) / (blocks.sum() / misses.sum()),
        "charge": np.array(charges / (turnover.sum() - (kind == pbp.STEAL).sum())),
        "loose_foul": np.array((whistles - at_line) / (play.sum() - at_line)),
        "free_throw_board": np.array(_odds(ours[True]) / _odds(ours[False])),
        "team_board": np.array(
            [nobodys["offensive"].sum(), (~nobodys["offensive"]).sum()], dtype=float
        )
        / by_player,
        "bench_margins": np.array(BENCH_MARGINS, dtype=float),
        "bench": bench_table(events, stints, usual, league),
    }


def _odds(chance: float) -> float:
    return chance / (1 - chance)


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
    scored = events.loc[events["period"] <= last, ["game_id", "period", "seconds_left"]].assign(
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
        tier=tiers(rows["player"].map(usual).fillna(0.0)),
    )
    mean = rows.groupby(["band", "tier"])["share"].mean().unstack()
    mean = mean.reindex(index=range(len(BENCH_MARGINS) + 1), columns=range(TIERS))
    return (mean / rows.groupby("tier")["share"].mean()).fillna(1.0).to_numpy()
