"""The pillar's bulkhead, and its record of what failed behind it.

Each league's step, whether of a scoring run, of ``reflect`` or of the history fill, runs
behind ``guarded``: a failure goes to the log and to ``helpers.io.SIM_FAILURES_PATH``, one row
a failure, and costs the board and the other leagues nothing.
"""

from collections.abc import Callable
from typing import TypeVar

import pandas as pd

from sportstradamus.helpers.io import SIM_FAILURES_PATH, atomic_write_parquet, read_parquet_safe
from sportstradamus.helpers.plain_log import logger

# Days a failure stays on record: a season's recurring faults, in a file that stays small.
RECORD_DAYS = 90
# Characters of an exception's message the record holds: some carry a whole frame in theirs.
MESSAGE_CHARS = 500
# What the record holds of each failure.
COLUMNS = ["time", "league", "step", "kind", "message"]

_R = TypeVar("_R")


# Not an ...Error: the refit ran, and this is its verdict on the table it made.
class RefitRefused(RuntimeError):  # noqa: N818
    """A new weekly table is not fit to take the place of the one held, which stays."""


def guarded(step: Callable[..., _R], code: str, *args) -> _R | None:
    """One league's ``step``; a failure is logged and recorded, and returns None.

    The log holds the failure's traceback, except for a missing file, which is a warning.

    Args:
        step: Run as ``step(code, *args)``; the record names it.
        code: The league.
    """
    try:
        return step(code, *args)
    except FileNotFoundError as missing:
        # A box the weekly table or the period store has yet to reach.
        logger.warning(f"[{code}] simulation not set up on this box: no {missing.filename}")
        _record(step, code, missing)
    except Exception as failure:
        logger.exception(f"[{code}] simulation failed in {step.__name__}")
        _record(step, code, failure)
    return None


def recorded() -> pd.DataFrame:
    """The record of failed steps, ``COLUMNS``; no rows where nothing is on record."""
    record = read_parquet_safe(SIM_FAILURES_PATH).reindex(columns=COLUMNS)
    return record.assign(time=pd.to_datetime(record["time"]))


def _record(step: Callable, code: str, failure: Exception) -> None:
    """Add a failure to the record and drop those over ``RECORD_DAYS`` old."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    row = pd.DataFrame(
        {
            "time": [now],
            "league": code,
            "step": step.__name__.lstrip("_"),
            "kind": type(failure).__name__,
            "message": str(failure)[:MESSAGE_CHARS],
        }
    )
    try:
        record = pd.concat([read_parquet_safe(SIM_FAILURES_PATH), row], ignore_index=True)
        recent = record[record["time"] >= now - pd.Timedelta(days=RECORD_DAYS)]
        atomic_write_parquet(recent, SIM_FAILURES_PATH)
    except (OSError, ValueError):
        # The record must cost the board nothing either, and pyarrow raises a ValueError on
        # a file it cannot parse.
        logger.exception(f"[{code}] simulation failure not recorded")
