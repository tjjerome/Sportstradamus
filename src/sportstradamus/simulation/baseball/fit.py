"""Baseball's league tables, counted off the play-by-play store.

A plate appearance ends one of ``plays.KINDS`` ways, and where the batter and the runners go
on it is read as it happened: a table by kind, bases and outs of the transitions seen, each
with its share. The running plays between pitches, a starter's exit and a lineup starter's
replacement are counted the same way.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from sportstradamus.simulation.baseball import pbp
from sportstradamus.simulation.baseball import plays as pl
from sportstradamus.simulation.rates import pulled, tally

# Events a table's cell is pulled toward the cells it belongs with by: one seen hundreds of
# times keeps its own, and one a thin store never saw reads as they do.
SPARSE_EVENTS = 25.0
# The engine's kind of each of the feed's that ends a plate appearance; any other of them is
# an out in play.
_KIND = {
    **dict.fromkeys(pbp.STRIKEOUTS, pl.STRIKEOUT),
    **dict.fromkeys(pbp.WALKS, pl.WALK),
    "single": pl.SINGLE,
    "double": pl.DOUBLE,
    "triple": pl.TRIPLE,
    "home_run": pl.HOME_RUN,
}
_RUNNERS = ("first", "second", "third")
_MOST_RBI = 4


def fit(events: pd.DataFrame) -> dict[str, np.ndarray]:
    """The league tables read off the plays alone, by ``BaseballTables`` field.

    A starter's exit wants each pitcher's usual count too (``exits``), and what a run is
    earned at the games' boxes.

    Args:
        events: ``prepared`` events of the games fitted on.
    """
    plate = events[events["plate"]]
    cell = [plate[name].to_numpy() for name in ("kind index", "bases", "outs")]
    advance, advance_way = _ways(cell, plate["code"], (len(pl.KINDS), pl.BASES, 3), _advanced)
    running = events[~events["plate"]]
    tried = running["tried"].to_numpy()
    tries = running[tried]
    cell = [tries[name].to_numpy() for name in ("bases", "outs", "safe")]
    stolen, steal_way = _ways(cell, tries["code"], (pl.BASES, 3, 2), _stole)
    slips = running[~tried]
    cell = [slips[name].to_numpy() for name in ("bases", "outs")]
    slipped, wild_way = _ways(cell, slips["code"], (pl.BASES, 3), _slipped)
    may_steal = events[events["stealer"] > 0]
    on_base = events[events["bases"] > 0]
    shape = (pl.BASES, 3)
    return {
        "advance": advance,
        "advance_way": advance_way,
        "pitches": _pitches(plate),
        "by_time": _by_time(plate[plate["by starter"]]),
        "steal": _a_look(tries, may_steal, shape),
        "steal_way": steal_way,
        "stolen": stolen,
        "safe": tries.groupby("stealer")["safe"].mean().reindex([1, 2]).to_numpy(),
        "wild": _a_look(slips, on_base, shape),
        "wild_way": wild_way,
        "slipped": slipped,
        "replaced": _replaced(plate),
    }


def prepared(events: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """The events in a game's order, with what the tables are counted by.

    Adds to each row its ``kind index`` (``plays.KINDS``), the ``bases`` held before it, the
    ``code`` of where everybody went (``plays.pack``, a runner who stayed counted as going to
    his own base), the base of its ``stealer`` (0 for none), whether he ``tried`` and was
    ``safe``, the ``runs`` it scored, the ``margin`` between the sides before it, whether the
    fielding side's ``starter`` pitched it (``by starter``) and, for a plate appearance, the
    batting ``slot`` it was of and whether it was its turn's first (``opening``).
    """
    events = events.sort_values(["game_id", "order"], ignore_index=True)
    held = [(events[name] > 0).to_numpy() for name in _RUNNERS]
    # The store's columns are a byte wide, and a code is not.
    wide = events[["batter_to", "first_to", "second_to", "third_to", "rbi", "stole", "caught"]]
    wide = {name: column.to_numpy(dtype=np.int64) for name, column in wide.items()}
    went = [wide["batter_to"] + 1]
    for base, (name, there) in enumerate(zip(_RUNNERS, held, strict=True), start=1):
        to = wide[f"{name}_to"] + 1
        went.append(np.where(there & (to == pl.NOBODY), base + 1, to))
    runs = sum((to == pl.SCORED).astype(int) for to in went)
    stealer = np.where(held[0] & ~held[1], 1, np.where(held[1] & ~held[2], 2, 0))
    bit = np.left_shift(1, np.maximum(stealer - 1, 0))
    stole, caught = wide["stole"], wide["caught"]
    tried = (stealer > 0) & ~events["plate"].to_numpy() & (((stole | caught) & bit) > 0)
    game = games.loc[events["game_id"]]
    starter = np.where(events["bottom"], game["away_starter"], game["home_starter"])
    half = [events["game_id"], events["bottom"]]
    scored = pd.Series(runs, events.index)
    ours = scored.groupby(half).cumsum() - scored
    theirs = scored.groupby(events["game_id"]).cumsum() - scored - ours
    plate = events["plate"]
    turn = [events["game_id"], events["inning"], events["bottom"]]
    return events.assign(
        **{
            "kind index": events["kind"].map(_KIND).fillna(pl.IN_PLAY).astype(int),
            "bases": held[0] + 2 * held[1] + 4 * held[2],
            "code": pl.pack(*went, np.minimum(wide["rbi"], _MOST_RBI), np.where(plate, 0, stole)),
            "stealer": stealer,
            "tried": tried,
            "safe": ((stole & bit) > 0).astype(int),
            "runs": runs,
            "margin": (ours - theirs).abs(),
            "starter": starter,
            "by starter": events["pitcher"].to_numpy() == starter,
            "slot": plate.groupby(half).cumsum().sub(1).mod(pl.LINEUP).where(plate, -1),
            "opening": plate & (plate.groupby(turn).cumsum() == 1),
        }
    )


def _ways(
    cell: list[np.ndarray], code: pd.Series, shape: tuple[int, ...], unseen: Callable[..., int]
) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's commonest transitions and their cumulative shares.

    Args:
        cell: Each row's cell, an array an axis of ``shape``.
        code: Each row's transition (``plays.pack``).
        shape: The cell grid.
        unseen: The one transition of a cell no row fell in, by its place in the grid.

    Returns:
        Both of ``shape`` plus ``plays.MOST_WAYS``: the codes, a cell's last repeated to fill
        it, and their cumulative shares.
    """
    codes = np.zeros((*shape, pl.MOST_WAYS))
    shares = np.ones((*shape, pl.MOST_WAYS))
    for at in np.ndindex(*shape):
        codes[at] = unseen(*at)
    flat = np.ravel_multi_index(cell, shape)
    seen = code.groupby([flat, code.to_numpy()]).size()
    for at, counts in seen.groupby(level=0):
        kept = counts.droplevel(0).nlargest(pl.MOST_WAYS)
        where = np.unravel_index(at, shape)
        codes[where] = kept.index[-1]
        codes[where][: len(kept)] = kept.index
        shares[where][: len(kept)] = np.cumsum(kept.to_numpy()) / kept.sum()
    return codes, shares


def _on(bases: int) -> list[bool]:
    return [bool(bases >> base & 1) for base in range(3)]


def _advanced(kind: int, bases: int, outs: int) -> int:
    """Where everybody goes on a plate appearance of a cell the store never saw."""
    held = _on(bases)
    if kind in (pl.STRIKEOUT, pl.IN_PLAY):
        return pl.pack(
            pl.OUT, *(base + 2 if there else pl.NOBODY for base, there in enumerate(held))
        )
    if kind == pl.WALK:
        forced = [held[0], held[0] and held[1], all(held)]
        to = [base + 2 + forced[base] if there else pl.NOBODY for base, there in enumerate(held)]
        return pl.pack(2, *to, rbi=int(forced[2]))
    reach = kind - pl.SINGLE + 1
    to = [
        min(base + 2 + reach, pl.SCORED) if there else pl.NOBODY for base, there in enumerate(held)
    ]
    batter = min(1 + reach, pl.SCORED)
    return pl.pack(batter, *to, rbi=sum(each == pl.SCORED for each in (batter, *to)))


def _stole(bases: int, outs: int, safe: int) -> int:
    """The plain steal, or the plain out, of a cell the store never saw."""
    held = _on(bases)
    stealer = 0 if held[0] and not held[1] else 1
    to = [base + 2 if there else pl.NOBODY for base, there in enumerate(held)]
    to[stealer] = stealer + 3 if safe else pl.OUT
    return pl.pack(pl.NOBODY, *to, stole=safe << stealer)


def _slipped(bases: int, outs: int) -> int:
    """Every runner up a base: a wild pitch of a cell the store never saw."""
    return pl.pack(
        pl.NOBODY, *(base + 3 if there else pl.NOBODY for base, there in enumerate(_on(bases)))
    )


def _a_look(plays: pd.DataFrame, looks: pd.DataFrame, shape: tuple[int, int]) -> np.ndarray:
    """How often a play of ``plays`` came of a look, by bases and outs.

    A row is a look at the bases before it: before a plate appearance, and before each
    running play of one. A cell is pulled toward its bases' rate at any count of outs.
    """
    came, looked = (
        np.bincount(
            np.ravel_multi_index([rows["bases"].to_numpy(), rows["outs"].to_numpy()], shape),
            minlength=int(np.prod(shape)),
        ).reshape(shape)
        for rows in (plays, looks)
    )
    counts = np.stack([came, looked - came], axis=-1).astype(float)
    whole = counts.sum(axis=1, keepdims=True)
    toward = whole / np.maximum(whole.sum(axis=-1, keepdims=True), 1)
    return pulled(counts, toward, SPARSE_EVENTS)[..., 0]


def _pitches(plate: pd.DataFrame) -> np.ndarray:
    """Cumulative shares of the pitches of a plate appearance, by how it ends (``plays.COUNTS``)."""
    ends = pl.COUNT_OF_KIND[plate["kind index"].to_numpy()]
    thrown = plate["pitches"].clip(upper=pl.MOST_PITCHES).to_numpy()
    counts = tally(ends, thrown, (pl.COUNTS, pl.MOST_PITCHES + 1))
    return np.cumsum(counts, axis=1) / counts.sum(axis=1, keepdims=True)


def _by_time(started: pd.DataFrame) -> np.ndarray:
    """A starter's rate of each kind by his time through the order, beside his rate at any.

    Each is read slot by slot: the third time through meets the top of an order more than
    its foot, and the batters there are better whoever pitches.
    """
    faced = started.groupby(["game_id", "pitcher"]).cumcount()
    time = np.minimum(faced // pl.LINEUP, pl.TIMES_THROUGH - 1).to_numpy()
    slot, kind = started["slot"].to_numpy(), started["kind index"].to_numpy()
    counts = tally(
        np.ravel_multi_index([time, slot], (pl.TIMES_THROUGH, pl.LINEUP)),
        kind,
        (pl.TIMES_THROUGH, pl.LINEUP, len(pl.KINDS)),
    )
    by_slot = counts.sum(axis=0)
    due = counts.sum(axis=2, keepdims=True) * by_slot / by_slot.sum(axis=1, keepdims=True)
    return counts.sum(axis=1) / due.sum(axis=1)


def _replaced(plate: pd.DataFrame) -> np.ndarray:
    """How often a lineup's starter still in is replaced before his turn, by inning and margin."""
    slot = [plate["game_id"], plate["bottom"], plate["slot"]]
    starter = plate.groupby(slot)["batter"].transform("first")
    out = plate["batter"] != starter
    # Once replaced he stays out: only the turn he first misses is one he could have taken.
    at_risk = ~out | (out.groupby(slot).cumsum() == 1)
    inning = plate["inning"].clip(upper=pl.SUB_INNINGS).to_numpy() - 1
    lead = np.searchsorted(pl.LEADS, plate["margin"].to_numpy(), side="right")
    shape = (pl.SUB_INNINGS, len(pl.LEADS) + 1)
    counts = tally(
        np.ravel_multi_index([inning[at_risk], lead[at_risk]], shape),
        out[at_risk].astype(int).to_numpy(),
        (*shape, 2),
    )
    by_inning = counts.sum(axis=1, keepdims=True)
    return pulled(counts, by_inning / by_inning.sum(axis=-1, keepdims=True), SPARSE_EVENTS)[..., 1]


def exits(events: pd.DataFrame, usual: pd.Series) -> np.ndarray:
    """How often a starter is taken out before a batter (``BaseballTables.hook``).

    Args:
        events: ``prepared`` events.
        usual: By game and starter's id, his usual pitches of a start going into it.

    Returns:
        (``plays.PITCH_BINS``, ``plays.MOST_RUNS`` + 1, 2): by how far his pitches stand
        from his usual, the runs scored off him, and whether a turn at bat is about to open.
        A cell is pulled toward the rate at its pitches and its opening, whatever the runs.
    """
    side = [events["game_id"], events["bottom"]]
    by_starter = events["by starter"]
    thrown = (events["pitches"] * by_starter).groupby(side).cumsum() - events[
        "pitches"
    ] * by_starter
    charged = (events["runs"] * by_starter).groupby(side).cumsum() - events["runs"] * by_starter
    plate = events["plate"]
    met = (plate & by_starter).groupby(side).cumsum() - (plate & by_starter)
    relieved = plate & ~by_starter
    first_relief = relieved & (relieved.groupby(side).cumsum() == 1)
    at_risk = (plate & by_starter & (met > 0)) | (first_relief & (met > 0))
    faced = pd.MultiIndex.from_frame(events.loc[at_risk, ["game_id", "starter"]])
    known = usual.reindex(faced).to_numpy()
    step = (thrown[at_risk].to_numpy() - known - pl.FEWEST_PITCHES) // pl.PITCH_STEP
    kept = ~np.isnan(step)
    step = np.clip(step[kept], 0, pl.PITCH_BINS - 1).astype(int)
    runs = np.minimum(charged[at_risk].to_numpy()[kept], pl.MOST_RUNS)
    opening = events.loc[at_risk, "opening"].to_numpy()[kept].astype(int)
    shape = (pl.PITCH_BINS, pl.MOST_RUNS + 1, 2)
    left = first_relief[at_risk].to_numpy()[kept].astype(int)
    counts = tally(np.ravel_multi_index([step, runs, opening], shape), left, (*shape, 2))
    whole = counts.sum(axis=1, keepdims=True)
    seen = whole.sum(axis=-1, keepdims=True)
    hook = pulled(counts, whole / np.maximum(seen, 1), SPARSE_EVENTS)[..., 1]
    # A count no starter was seen at exits as the nearest seen below it does, or above it.
    hook = pd.DataFrame(hook.reshape(pl.PITCH_BINS, -1)).where(
        seen.repeat(shape[1], 1).reshape(pl.PITCH_BINS, -1) > 0
    )
    return hook.ffill().bfill().to_numpy().reshape(shape)
