"""Baseball's fitted tables in the form the engine draws from."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BaseballTables:
    """League tables compiled for drawing; ``fit.fit`` names what each one counts."""

    advance: np.ndarray  # (plays.KINDS, BASES, outs, MOST_WAYS): where everybody goes
    advance_way: np.ndarray  # the same: cumulative share of each way
    pitches: np.ndarray  # (COUNTS, MOST_PITCHES + 1): cumulative share of a count of pitches
    by_time: np.ndarray  # (TIMES_THROUGH, KINDS): a starter's rates by his time through
    steal: np.ndarray  # (BASES, outs): a try to steal, a look
    steal_way: np.ndarray  # (BASES, outs, 2, MOST_WAYS): cumulative share, caught and safe
    stolen: np.ndarray  # the same: where everybody goes on one
    wild: np.ndarray  # (BASES, outs): a wild pitch, passed ball, balk or pickoff, a look
    wild_way: np.ndarray  # (BASES, outs, MOST_WAYS): cumulative share of each way
    slipped: np.ndarray  # the same: where everybody goes on one
    hook: np.ndarray  # (PITCH_BINS, MOST_RUNS + 1, 2): a starter leaves before a batter
    replaced: np.ndarray  # (SUB_INNINGS, leads): a lineup's starter is replaced before his turn
    earned: float  # the share of a starter's runs that are earned
    safe: np.ndarray  # (2,): a try for second is safe, and one for third
    loads: np.ndarray  # (STREAMS,): log rate of each kind a unit of strength adds


_READ = ("safe", "loads")
# The fields the compiled loop reads, in their order there.
PLAYED = tuple(name for name in BaseballTables.__dataclass_fields__ if name not in _READ)


def compile_tables(fitted: dict[str, np.ndarray]) -> BaseballTables:
    """A weekly table's ``plays`` as a ``BaseballTables``."""
    return BaseballTables(
        **{
            name: np.ascontiguousarray(values, dtype=np.float64)
            if np.ndim(values)
            else float(values)
            for name, values in fitted.items()
        }
    )
