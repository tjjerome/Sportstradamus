"""Football's clock tables: the seconds from one snap to the next."""

import numpy as np
import pandas as pd

from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.rates import pooled, pulled, tally, uncensored

# The half number ``situation.clock_bucket`` reads, by nflverse's ``game_half``.
HALF_NUMBER = {"Half1": 1, "Half2": 2, "Overtime": 3}
OVERTIME = HALF_NUMBER["Overtime"]
# Seconds between snaps the clock table holds; the last also stands for anything longer.
SECONDS_SIZE = 91
# Snaps a sparse tempo cell is worth before its own seconds outweigh the pooled cells'.
TEMPO_PRIOR = 30.0
# The same for a closing cell. It is worth less: what an offense does with its last minute
# turns on every piece of its cell, so the cells it would borrow from tell less about it.
CLOSING_PRIOR = 10.0
# Closing time bins a sparse cell reads as one before it gives up what the offense needs.
WIDE_BINS = 2
# Whether each clock class leaves the clock running. A sparse closing cell reads the other
# plays that leave the clock as its own does before it reads any play.
_RUNS = np.isin(np.arange(sit.N_CLOCK_CLASSES), (*sit.PACED, sit.KNELT))


def seconds_table(snaps: pd.DataFrame) -> np.ndarray:
    """Seconds a snap would take to the next by clock class and tempo, were nothing to stop it.

    The count is cut short where the half ended before another snap, and where the next snap
    came exactly at a quarter's end or the two-minute warning: the engine applies those stops
    itself, so the table must not hold them a second time (``rates.uncensored``). Overtime's
    last play usually ends on a score, not the clock, and is left out.

    A sparse cell is pulled toward its clock bucket and range with the margin pooled, that
    toward the clock bucket, and that toward the class as a whole.
    """
    left = snaps["half_seconds_remaining"].to_numpy()
    following = snaps["next_half_seconds_remaining"].to_numpy()
    stopped_at = np.select(
        [np.isnan(following)]
        + [(following == mark) & (left > mark) for mark in sit.CLOCK_STOPPAGES],
        [0, *sit.CLOCK_STOPPAGES],
        default=np.nan,
    )
    cut_short = ~np.isnan(stopped_at)
    used = left - np.where(cut_short, stopped_at, following)
    kept = (snaps["half"] < OVERTIME).to_numpy() | ~np.isnan(following)
    tempo = sit.tempo_cell(
        snaps["score_differential"].to_numpy(), snaps["clock"].to_numpy(), spot_after(snaps)
    )
    counts = uncensored(
        (clock_class(snaps) * sit.N_TEMPOS + tempo)[kept],
        np.clip(used, 0, SECONDS_SIZE - 1).astype(int)[kept],
        cut_short[kept],
        (sit.N_CLOCK_CLASSES, sit.N_CLOCKS, 3, 2, SECONDS_SIZE),
    )
    by_range = counts.sum(axis=2, keepdims=True)
    by_clock = pooled(by_range.sum(axis=3, keepdims=True), 1, TEMPO_PRIOR)
    by_range = pulled(by_range, by_clock, TEMPO_PRIOR)
    return pulled(counts, by_range, TEMPO_PRIOR).reshape(
        sit.N_CLOCK_CLASSES, sit.N_TEMPOS, SECONDS_SIZE
    )


def closing_table(snaps: pd.DataFrame) -> np.ndarray:
    """Seconds left at the next snap, for a regulation snap inside the closing seconds.

    0 where the half ended. The table is cut on ``situation.CLOSING_SHAPE``. A sparse cell is
    pulled toward one that knows a bit less, the least telling piece dropped first: which
    play it was among those that leave the clock as it does, then the time to wider bins,
    then what the offense needs, the range, and the play. An offense a kick would win the
    game for is so timed by other offenses that needed the kick, where the plays it has
    rarely called there are mostly a leader's, who lets the game run out.

    An untimed down, snapped with no time left, is none of the engine's snaps and is left out.
    """
    timed = snaps["half_seconds_remaining"].between(1, sit.CLOSING_SECONDS)
    closing = snaps[(snaps["half"] < OVERTIME) & timed]
    cell = sit.closing_cell(
        clock_class(closing),
        closing["half"].to_numpy(),
        closing["score_differential"].to_numpy(),
        spot_after(closing),
        closing["half_seconds_remaining"].to_numpy().astype(int),
    )
    counts = tally(
        cell,
        closing["next_half_seconds_remaining"].fillna(0).to_numpy().astype(int),
        (*sit.CLOSING_SHAPE, sit.CLOSING_SECONDS + 1),
    )
    by_kind = np.stack([counts[~_RUNS].sum(axis=0), counts[_RUNS].sum(axis=0)])[_RUNS.astype(int)]
    grid = counts.shape[:4]
    by_wide_time = by_kind.reshape(*grid, -1, WIDE_BINS, counts.shape[-1]).sum(axis=5)
    by_range = counts.sum(axis=2, keepdims=True)
    seconds = pooled(by_range.sum(axis=3, keepdims=True), 0, CLOSING_PRIOR)
    seconds = pulled(by_range, seconds, CLOSING_PRIOR)
    seconds = pulled(np.repeat(by_wide_time, WIDE_BINS, axis=4), seconds, CLOSING_PRIOR)
    seconds = pulled(by_kind, seconds, CLOSING_PRIOR)
    return pulled(counts, seconds, CLOSING_PRIOR).reshape(-1, sit.CLOSING_SECONDS + 1)


def spot_after(snaps: pd.DataFrame) -> np.ndarray:
    """Yards to the goal once each play's yards are counted."""
    return (snaps["yardline_100"] - snaps["yards_gained"].fillna(0)).to_numpy()


def clock_class(snaps: pd.DataFrame) -> np.ndarray:
    """Clock class of each snap: what the play left the clock doing."""
    changed = snaps["next_posteam"].notna() & (snaps["next_posteam"] != snaps["posteam"])
    return np.select(
        [
            snaps["call"] == sit.PENALTY,
            snaps["call"] == sit.PUNT,
            snaps["call"] == sit.FIELD_GOAL,
            snaps["call"] == sit.KNEEL,
            changed | (snaps["touchdown"] == 1),
            snaps["sack"] == 1,
            snaps["play_type"] == "run",
            snaps["complete_pass"] == 1,
        ],
        [
            sit.FLAGGED,
            sit.PUNTED,
            sit.KICKED,
            sit.KNELT,
            sit.CHANGE,
            sit.SACK,
            sit.RUSH,
            sit.COMPLETE,
        ],
        default=sit.INCOMPLETE,
    )
