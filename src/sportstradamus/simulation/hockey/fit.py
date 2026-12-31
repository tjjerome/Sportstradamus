"""Hockey's league tables, counted off the play-by-play store.

Each side of a game plays a situation at every moment (``plays.SITUATIONS``), at a lead and a
stretch of the clock, and its shots, blocks, hits and penalties come at a rate all three move.
``rates`` takes them apart: a rate by situation, and a scale by each of the others, every one
read beside what the rest and the two teams' season led to expect.
"""

import numpy as np
import pandas as pd

from sportstradamus.simulation.hockey import pbp
from sportstradamus.simulation.hockey import plays as pl
from sportstradamus.simulation.hockey.history import TIER_MINUTES, TIERS, group
from sportstradamus.simulation.rates import pooled, pulled, tally
from sportstradamus.simulation.roles import tiers

# Events a table's cell is pulled toward 1, or toward the cells it belongs with, by: one seen
# hundreds of times keeps its own, and one a thin store never saw reads as any.
SPARSE_EVENTS = 25.0
# Rounds ``rates`` goes over its scales: they settle to a thousandth of themselves in six.
ROUNDS = 8
# A season belongs to the year it begins in, however late in the next it ends.
SEASON_TURNS = 7
# The kinds whose events are a play of the feed's; a penalty is ``_penalties``' to read.
_PLAYS = {pl.GOAL: pbp.GOAL, pl.SAVE: pbp.SHOT, pl.BLOCK: pbp.BLOCK, pl.HIT: pbp.HIT}
# What a penalty of so many minutes leaves its side short for; any other (a misconduct, a
# penalty shot) leaves it whole.
_MINUTES = {2: pl.MINOR, 4: pl.DOUBLE_MINOR, 5: pl.MAJOR}


def fit(
    events: pd.DataFrame, games: pd.DataFrame, minutes: pd.Series, position: pd.Series
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """The league tables ``tables.compile_tables`` reads off the store's plays alone.

    The spreads of the pregame draws come of the games' boxes (``priors.fit_pulls``), and
    ``save_load`` of the lined games' pilots (``league.fit_tables``).

    Args:
        events: The store's events (``pbp.EVENT_DTYPES``) of the games fitted on.
        games: Its ``games``, by ``game_id``.
        minutes: By player id, his mean minutes of a game.
        position: By player id, his position.

    Returns:
        By ``HockeyTables`` field, its array; and by ``levels.LEVELS`` name, a playoff game's
        scale on the league's level of it.
    """
    events = events.sort_values(["game_id", "period", "seconds", "order"], ignore_index=True)
    sides = states(events, games)
    situation = sides["situation"].to_numpy().reshape(2, -1)
    at_home = (events["team"] == events["game_id"].map(games["home"])).to_numpy()
    acting, facing = (np.where(at_home, *each) for each in (situation, situation[::-1]))
    # A shot a teammate's body stopped is nobody's block.
    kind = events["kind"].mask(events["sub_type"] == pbp.TEAMMATE_BLOCKED, "").to_numpy()
    goal, faceoff = kind == pbp.GOAL, kind == pbp.FACEOFF
    sent = penalties(events, at_home)

    rows = np.where(at_home, 0, len(events)) + np.arange(len(events))
    counts = np.zeros((len(sides), len(pl.KINDS)))
    for stream, play in _PLAYS.items():
        counts[rows[kind == play], stream] = 1
    np.add.at(counts[:, pl.PENALTY], sent["row"], 1)
    # A faceoff is both sides', and each side's rate holds half of it.
    counts[:, pl.FACEOFF] = np.tile(faceoff, 2) / 2

    tables = rates(sides, counts)
    playoff = dict(zip(pl.KINDS, tables.pop("playoff"), strict=True))
    scored, saved = tables["rate"][[pl.GOAL, pl.SAVE]]
    helps = (events["second"] > 0).to_numpy(int) + (events["third"] > 0).to_numpy(int)
    helped = tally(acting[goal], helps[goal], (len(pl.SITUATIONS), 3))
    won, lost = (
        np.bincount(each[faceoff], minlength=len(pl.SITUATIONS)) + SPARSE_EVENTS
        for each in (acting, facing)
    )
    sorts = np.bincount(sent["kind"], minlength=len(pl.PENALTIES))
    plays = tables | {
        "conversion": (scored / (scored + saved))[[pl.EVEN, pl.UP]],
        "lean": lean(events, acting, roles_of(minutes, position)),
        "assisted": np.cumsum(pooled(helped, 0, SPARSE_EVENTS), axis=1)[:, :2],
        "draw_odds": won / lost,
        "penalty_kind": np.cumsum(sorts / sorts.sum()),
        "pull": pulls(sides),
        "relief": reliefs(events, at_home),
    }
    return plays, {
        "shot": playoff["save"],
        "finish": playoff["goal"] / playoff["save"],
        **{name: playoff[name] for name in ("block", "hit", "penalty")},
    }


def states(events: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """What each side of a game was playing as each event found it.

    A net emptied early, or by a side not behind, is a goalie off for a penalty about to be
    called: seconds of a sixth skater, read as the situation they interrupt.

    Args:
        events: The events, in order.
        games: The store's ``games``, by ``game_id``.

    Returns:
        The home side's rows, then the away side's, each in ``events``' order: ``game_id``;
        ``team`` and ``opponent``, each with its season; ``playoff``; the ``span`` of seconds since the
        play before; ``situation``; ``part``, the slice of regulation, ``stage`` and ``lead``
        (0 the furthest behind), all -1 past it; seconds ``left`` of the period; whether the
        side was ``chasing`` (behind, late enough to pull its goalie) and its net ``empty``;
        and whether the event was a ``goal``.
    """
    at = games.loc[events["game_id"]]
    season = (at["start"] - pd.DateOffset(months=SEASON_TURNS)).dt.year.astype(str).to_numpy()
    goal = (events["kind"] == pbp.GOAL).to_numpy()
    by_home = events["team"].to_numpy() == at["home"].to_numpy()
    score = {
        "home": events["home_score"].to_numpy(int) - (goal & by_home),
        "away": events["away_score"].to_numpy(int) - (goal & ~by_home),
    }
    period, seconds = events["period"].to_numpy(int), events["seconds"].to_numpy(int)
    left, regulation = pl.PERIOD_SECONDS - seconds, period <= pl.PERIODS
    part = (period - 1) * pl.PERIOD_SECONDS + np.minimum(seconds, pl.PERIOD_SECONDS - 1)
    stage = np.where(period < pl.PERIODS, 0, 1 + (left <= pl.LATE_SECONDS))
    late = (period == pl.PERIODS) & (left <= pl.PULL_SECONDS)
    pairs = (("home", "away"), ("away", "home"))
    chasing = {side: late & (score[side] < score[other]) for side, other in pairs}
    empty = {side: events[f"{side}_empty"].to_numpy() & chasing[side] for side in chasing}
    men = {
        side: np.clip(
            events[f"{side}_skaters"].to_numpy(int) - events[f"{side}_empty"],
            pl.FEWEST_MEN,
            pl.ON_ICE,
        ).to_numpy()
        for side in chasing
    }
    sides = []
    for side, other in pairs:
        lead = np.clip(score[side] - score[other], -pl.MOST_LEAD, pl.MOST_LEAD) + pl.MOST_LEAD
        sides.append(
            pd.DataFrame(
                {
                    "game_id": events["game_id"],
                    "team": at[side].to_numpy() + season,
                    "opponent": at[other].to_numpy() + season,
                    "playoff": at["playoff"].to_numpy(dtype=int),
                    "span": pbp.spans(events),
                    "situation": np.select(
                        [empty[side], empty[other]],
                        [
                            np.where(men[side] > men[other], pl.PULLED_UP, pl.PULLED),
                            np.where(men[side] < men[other], pl.FACING_EMPTY_DOWN, pl.FACING_EMPTY),
                        ],
                        pl.SITUATION[men[side] - pl.FEWEST_MEN, men[other] - pl.FEWEST_MEN],
                    ),
                    "part": np.where(regulation, part // pl.SLICE_SECONDS, -1),
                    "stage": np.where(regulation, stage, -1),
                    "lead": np.where(regulation, lead, -1),
                    "left": left,
                    "chasing": chasing[side],
                    "empty": empty[side],
                    "goal": goal,
                }
            )
        )
    return pd.concat(sides, ignore_index=True)


def penalties(events: pd.DataFrame, at_home: np.ndarray) -> pd.DataFrame:
    """The penalties that changed how many skaters a side had.

    Penalties called at one stoppage are set against each other: a minor a side leaves both
    short, two fighting majors neither, and of any others only the difference counts.

    Returns:
        ``row`` in ``states``, the side sent off (a matched pair's the home side), and
        ``kind`` (``plays.PENALTIES``).
    """
    called = (events["kind"] == pbp.PENALTY).to_numpy() & events["minutes"].isin(_MINUTES)
    at = np.flatnonzero(called)
    stoppage = events.loc[called, ["game_id", "period", "seconds"]]
    first = pd.Series(at).groupby([stoppage[name].to_numpy() for name in stoppage]).transform("min")
    counts = np.zeros((len(events), 2, len(_MINUTES)), dtype=int)
    sort = events.loc[called, "minutes"].map(_MINUTES).to_numpy()
    np.add.at(counts, (first.to_numpy(), np.where(at_home[called], 0, 1), sort), 1)
    matched = (counts[..., pl.MINOR] == 1).all(axis=1) & (counts.sum(axis=(1, 2)) == 2)
    rows, kinds = [np.flatnonzero(matched)], [np.full(matched.sum(), pl.MATCHED)]
    beyond = counts[:, 0] - counts[:, 1]
    for side, surplus in enumerate((beyond, -beyond)):
        event, sort = np.nonzero(surplus > 0)
        times = surplus[event, sort]
        rows.append(np.repeat(event + side * len(events), times))
        kinds.append(np.repeat(sort, times))
    return pd.DataFrame({"row": np.concatenate(rows), "kind": np.concatenate(kinds)})


def rates(sides: pd.DataFrame, counts: np.ndarray) -> dict[str, np.ndarray]:
    """Each kind's rate by situation, and its scales by the clock and by the lead.

    These, a playoff game's scale and the two teams' seasons multiply, and each is read in turn as the events
    seen beside those the rest led to expect, round after round: a side ahead is mostly the
    better one, so the lead's own part shows only once the teams' is taken out.

    Args:
        sides: ``states``.
        counts: (rows, ``plays.KINDS``) the events each of its rows acted in.

    Returns:
        ``rate``, ``by_slice`` and ``by_lead``, as ``HockeyTables`` reads them, and
        ``playoff``, by kind.
    """
    keys = ["team", "opponent", "situation", "part", "stage", "lead", "playoff"]
    numbered = sides.groupby(keys, sort=False)
    cell = numbered.ngroup().to_numpy()
    cells = sides[~sides.duplicated(keys)][keys]
    seconds = np.bincount(cell, sides["span"])
    lead = cells["stage"].to_numpy() * pl.LEADS + cells["lead"].to_numpy()
    # A row past regulation reads no scale of either: the last place, held at 1.
    of_lead = np.where(cells["stage"] < 0, pl.STAGES * pl.LEADS, lead)
    of_part = np.where(cells["part"] < 0, pl.SLICES, cells["part"])
    ours, theirs = (pd.factorize(cells[name])[0] for name in ("team", "opponent"))
    situation = cells["situation"].to_numpy()
    found = {"rate": [], "by_slice": [], "by_lead": [], "playoff": []}
    for kind in range(len(pl.KINDS)):
        seen = np.bincount(cell, counts[:, kind])
        whole = seen.sum() / seconds.sum()
        rate = np.full(len(pl.SITUATIONS), whole)
        scales = [
            (at, np.ones(at.max() + 1 if size is None else size + 1))
            for at, size in (
                (ours, None), (theirs, None), (of_part, pl.SLICES),
                (of_lead, pl.STAGES * pl.LEADS), (1 - cells["playoff"].to_numpy(), 1),
            )
        ]  # fmt: skip
        for _ in range(ROUNDS):
            for place, (at, scale) in enumerate(scales):
                expected = seconds * rate[situation]
                for other, (theirs_at, their_scale) in enumerate(scales):
                    if other != place:
                        expected = expected * their_scale[theirs_at]
                beside = np.bincount(at, seen, len(scale)) + SPARSE_EVENTS
                scale[:] = beside / (np.bincount(at, expected, len(scale)) + SPARSE_EVENTS)
                if place > 1:
                    scale[-1] = 1.0
            expected = seconds * np.prod([scale[at] for at, scale in scales], axis=0)
            rate = np.bincount(situation, seen, len(rate)) + whole
            rate /= np.bincount(situation, expected, len(rate)) + 1
        found["rate"].append(rate)
        found["by_slice"].append(scales[2][1][:-1])
        found["playoff"].append(scales[4][1][0])
        found["by_lead"].append(scales[3][1][:-1].reshape(pl.STAGES, pl.LEADS))
    # Nobody saves a shot at an empty net.
    found["rate"][pl.SAVE][[pl.FACING_EMPTY, pl.FACING_EMPTY_DOWN]] = 0.0
    return {name: np.array(values) for name, values in found.items()}


def roles_of(minutes: pd.Series, position: pd.Series) -> pd.Series:
    """Each skater's role as ``HockeyInputs.role`` numbers it, by player id."""
    defense = group(position.reindex(minutes.index)) == "D"
    return pd.Series(defense * TIERS + tiers(minutes, TIER_MINUTES), minutes.index)


def lean(events: pd.DataFrame, acting: np.ndarray, role: pd.Series) -> np.ndarray:
    """How each unit's shots and assists lean from the one it is read beside, by role.

    Overtime and the shots at an empty net are read beside even strength's, and the six
    attackers of an emptied net beside the power play's.
    """
    on_goal = events["kind"].isin((pbp.GOAL, pbp.SHOT)).to_numpy()
    took = pd.concat(
        [
            pd.DataFrame({"unit": pl.UNIT[acting[on_goal]], "player": events.loc[on_goal, who]})
            for who in ("player", "second", "third")
        ]
    )
    took = took[took["player"].isin(role.index)]
    count = tally(
        took["unit"].to_numpy(), took["player"].map(role).to_numpy(), (len(pl.UNITS), 2 * TIERS)
    )
    found = np.ones(count.shape)
    for unit, beside in (
        (pl.OVERTIME_UNIT, pl.BY_ICE),
        (pl.PULLED_UNIT, pl.BY_POWER_PLAY),
        (pl.EMPTY_UNIT, pl.BY_ICE),
    ):
        usual = (count[beside] + 1) / (count[beside] + 1).sum()
        found[unit] = pulled(count[unit], usual, SPARSE_EVENTS) / usual
    return found


def pulls(sides: pd.DataFrame) -> np.ndarray:
    """The chance a second that a side behind pulls its goalie, by its deficit and the clock."""
    late = sides[sides["chasing"]]
    after = sides.groupby([sides.index >= len(sides) // 2, "game_id"])[["empty", "goal"]].shift()
    # A goal puts the goalie back, so a net empty through one was emptied again.
    was_empty = (after["empty"].eq(True) & ~after["goal"].eq(True))[late.index]
    at_risk = late[~was_empty]
    middle = pl.PULL_SECONDS - (at_risk["left"] + at_risk["span"] / 2)
    step = (middle // pl.PULL_STEP).clip(0, pl.PULL_BINS - 1).astype(int)
    cell = (pl.MOST_LEAD - 1 - at_risk["lead"]) * pl.PULL_BINS + step
    size = pl.MOST_LEAD * pl.PULL_BINS
    pulled_at, seconds = (
        np.bincount(cell, at_risk[name], size).reshape(pl.MOST_LEAD, pl.PULL_BINS)
        for name in ("empty", "span")
    )
    whole = pulled_at.sum(axis=0) / np.maximum(seconds.sum(axis=0), 1)
    return (pulled_at + whole * pl.PULL_STEP) / (seconds + pl.PULL_STEP)


def reliefs(events: pd.DataFrame, at_home: np.ndarray) -> np.ndarray:
    """The chance a starter is changed after a goal, by how many he has let in and the period."""
    shot_at = events["kind"].isin((pbp.GOAL, pbp.SHOT)).to_numpy() & (events["goalie"] > 0)
    faced = events.loc[shot_at, ["game_id", "period", "goalie"]].assign(
        side=at_home[shot_at], goal=(events["kind"] == pbp.GOAL)[shot_at]
    )
    net = [faced["game_id"], faced["side"]]
    started = faced["goalie"] == faced["goalie"].groupby(net).transform("first")
    faced = faced.assign(allowed=faced["goal"].groupby(net).cumsum())
    following = faced["goalie"].groupby(net).shift(-1)
    last_goal = faced["goal"] & started
    changed = started & following.notna() & (following != faced["goalie"])
    # Shots between his last goal and the change are few; the change is read at that goal.
    when = faced[["allowed", "period"]].clip(upper=[pl.MOST_ALLOWED, pl.PERIODS], axis=1)
    cell = (when["allowed"] - 1) * pl.PERIODS + when["period"] - 1
    size = pl.MOST_ALLOWED * pl.PERIODS
    goals = np.bincount(cell[last_goal], minlength=size)
    changes = np.bincount(cell[changed & (faced["allowed"] > 0)], minlength=size)
    whole = changes.sum() / goals.sum()
    return ((changes + whole) / (goals + 1)).reshape(pl.MOST_ALLOWED, pl.PERIODS)
