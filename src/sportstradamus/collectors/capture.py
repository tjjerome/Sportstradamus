"""The store step the per-run captures share, and the run's count of those not written."""

from __future__ import annotations

from collections.abc import Callable
from importlib.resources.abc import Traversable

import pandas as pd

from sportstradamus.helpers import stages
from sportstradamus.helpers.io import write_capture_parquet
from sportstradamus.helpers.plain_log import logger

# The captures this run could not write, by name. A capture never raises, so beside the log
# this count is the only trace of a failure; the job's summary gets it from ``note_failures``.
_not_written: list[str] = []


def record_failure(name: str) -> None:
    """Count the capture ``name`` as not written in this run."""
    _not_written.append(name)


def note_failures() -> None:
    """Hand the run's failed captures to the job's summary as one NOTE line, then forget them."""
    if not _not_written:
        return
    captures = "capture" if len(_not_written) == 1 else "captures"
    stages.note(f"{len(_not_written)} {captures} not written: {', '.join(_not_written)}")
    _not_written.clear()


def capture_league(
    league: str,
    kind: str,
    build: Callable[[], pd.DataFrame],
    table_dir: Traversable,
    polled_at: pd.Timestamp,
) -> None:
    """Store the table ``build`` returns for one league; a failure is logged, never raised.

    Diagnostics: nothing that goes wrong in a capture may cost the board, or another league's
    capture, its run. So ``build`` (requests included) runs inside the isolation, a table with no
    rows writes no file, and any ``Exception`` is an ERROR with its traceback, "<league> <kind>
    capture not written", and one more in the run's count (:func:`record_failure`). The file is
    :func:`write_capture_parquet`'s, under ``table_dir/<league>``.
    """
    try:
        rows = build()
        if not rows.empty:
            write_capture_parquet(rows, table_dir / league, polled_at)
    except Exception:
        logger.exception(f"{league} {kind} capture not written")
        record_failure(f"{league} {kind}")
