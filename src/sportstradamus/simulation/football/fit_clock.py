"""Football's clock tables: the seconds from one snap to the next."""

import numpy as np
import pandas as pd

from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.rates import pooled, pulled, tally, uncensored

# Seconds between snaps the clock table holds; the last also stands for anything longer.
SECONDS_SIZE = 91
# Snaps a sparse tempo cell is worth before its own seconds outweigh the pooled cells'.
TEMPO_PRIOR = 30.0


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
    kept = (snaps["half"] < 3).to_numpy() | ~np.isnan(following)
    tempo = sit.tempo_cell(
        snaps["score_differential"].to_numpy(), snaps["clock"].to_numpy(), _spot_after(snaps)
    )
    counts = uncensored(
        (_clock_class(snaps) * sit.N_TEMPOS + tempo)[kept],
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

    0 where the half ended. The table is cut on the play's clock class, on who leads and
    whether the ball is in field-goal range, and on the time left; a sparse cell is pulled
    toward the cells of its class and time with the lead pooled, then the range.
    """
    closing = snaps[(snaps["half"] < 3) & (snaps["half_seconds_remaining"] <= sit.CLOSING_SECONDS)]
    cell = sit.closing_cell(
        _clock_class(closing),
        closing["score_differential"].to_numpy(),
        _spot_after(closing),
        closing["half_seconds_remaining"].to_numpy().astype(int),
    )
    counts = tally(
        cell,
        closing["next_half_seconds_remaining"].fillna(0).to_numpy().astype(int),
        (sit.N_CLOCK_CLASSES, 3, 2, sit.N_CLOSING_BINS, sit.CLOSING_SECONDS + 1),
    )
    by_range = counts.sum(axis=1, keepdims=True)
    by_time = pooled(by_range.sum(axis=2, keepdims=True), 0, TEMPO_PRIOR)
    by_range = pulled(by_range, by_time, TEMPO_PRIOR)
    return pulled(counts, by_range, TEMPO_PRIOR).reshape(-1, sit.CLOSING_SECONDS + 1)


def _spot_after(snaps: pd.DataFrame) -> np.ndarray:
    """Yards to the goal once each play's yards are counted."""
    return (snaps["yardline_100"] - snaps["yards_gained"].fillna(0)).to_numpy()


def _clock_class(snaps: pd.DataFrame) -> np.ndarray:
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
