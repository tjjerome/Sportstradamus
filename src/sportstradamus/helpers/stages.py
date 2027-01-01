"""A cron job's named stages: each runs on its own and leaves one line in the job log.

A stage that raises is logged with its traceback and recorded, and the stages after it still
run; a stage whose ``needs`` failed or was skipped is skipped. ``scripts/run_job.sh`` sets the
job's deadline from its time limit: past it an ``optional`` stage is skipped, while a core one
still runs, so a late board still publishes. ``scripts/stage_summary.sh`` reads the lines back
to open the job's Healthchecks ping with what failed, what was skipped and what ran slowest.

A line is tab-separated, ``STAGE<TAB>status<TAB>name<TAB>secs<TAB>detail``, with status one of
``start``, ``ok``, ``fail`` or ``skip``. It goes to stdout, the job log, because the shared
loggers send INFO only to their own files.

Three more lines feed ``meditate``'s live view (``training/monitor.py``), which reads the log:

- ``PLAN<TAB>name``: a stage the job expects to run, for the view's totals and ETA.
- ``PROGRESS<TAB>label<TAB>done<TAB>total<TAB>limit_s``: where the running stage is, the three
  numbers optional (blank when absent).
- ``NOTE<TAB>text``: a line the run's closing summary shows, such as a ship-gate warning.
  ``scripts/stage_summary.sh`` also carries the first few into the ping as its ``notes:`` line.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable, Iterable
from datetime import date
from typing import TypeVar

from sportstradamus.helpers.io import STAGE_STAMPS_PATH, atomic_write_json, read_json

logger = logging.getLogger(__name__)

T = TypeVar("T")

DEADLINE_ENV = "SPORTSTRADAMUS_JOB_DEADLINE"
# Enough of the message to name the exception's subject; the traceback is in the log.
ERROR_CHARS = 200


def _line(status: str, name: str, secs: float | None = None, detail: str = "") -> None:
    shown = "" if secs is None else str(round(secs))
    detail = re.sub(r"\s+", " ", detail)
    print(f"STAGE\t{status}\t{name}\t{shown}\t{detail}", flush=True)


def plan(name: str) -> None:
    """Announce stage ``name`` as one the job expects to run."""
    print(f"PLAN\t{name}", flush=True)


def progress(
    label: str, done: int | None = None, total: int | None = None, limit_s: float | None = None
) -> None:
    """Say where the running stage is: a step ``label``, optionally ``done`` of ``total``.

    ``limit_s`` is the step's time cap, when time rather than a count bounds it.
    """
    numbers = ["" if value is None else str(round(value)) for value in (done, total, limit_s)]
    print("\t".join(["PROGRESS", label, *numbers]), flush=True)


def note(text: str) -> None:
    """Hand ``text`` to the run's closing summary, one NOTE line per line of text."""
    for line in text.splitlines():
        print(f"NOTE\t{line}", flush=True)


class Stages:
    """One run of a job: its stages, what failed and what was skipped.

    A direct CLI run carries no deadline, so nothing in it is skipped for time.
    """

    def __init__(self, job: str) -> None:
        self.job = job
        deadline = os.environ.get(DEADLINE_ENV)
        self.deadline = float(deadline) if deadline else None
        self.failed: dict[str, str] = {}
        self.skipped: dict[str, str] = {}

    def run(
        self,
        name: str,
        fn: Callable[..., T],
        *args,
        needs: Iterable[str] = (),
        optional: bool = False,
        **kwargs,
    ) -> T | None:
        """Run stage ``name`` as ``fn(*args, **kwargs)``; its result, or None on failure or skip."""
        unmet = [need for need in needs if need in self.failed or need in self.skipped]
        if unmet:
            return self._skip(name, "needs " + ", ".join(unmet))
        if optional and self.deadline is not None and time.time() > self.deadline:
            return self._skip(name, "past the job's time limit")
        _line("start", name)
        start = time.monotonic()
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            # The isolation boundary: a stage's failure is logged and recorded here so the
            # stages after it still run; ``finish`` turns it into the job's exit status.
            logger.exception("%s: stage %s failed", self.job, name)
            self.failed[name] = f"{type(exc).__name__}: {exc}"[:ERROR_CHARS]
            _line("fail", name, time.monotonic() - start, self.failed[name])
            return None
        _line("ok", name, time.monotonic() - start)
        return result

    def run_due(
        self, name: str, scheduled: date, fn: Callable[..., T], *args, **kwargs
    ) -> T | None:
        """Run optional stage ``name`` unless it has succeeded on or since ``scheduled``.

        A success stamps today's date, so a weekly or monthly stage whose night was missed runs
        on the next one. A stage with no stamp yet is stamped ``scheduled`` and waits for its
        next date: a new box, or a job taking over a cron line's work, would otherwise run every
        due stage on its first night, the monthly gate-status PR among them.
        """
        stamps = read_json(STAGE_STAMPS_PATH, {})
        if name not in stamps:
            stamps[name] = scheduled.isoformat()
            atomic_write_json(stamps, STAGE_STAMPS_PATH)
            return None
        if date.fromisoformat(stamps[name]) >= scheduled:
            return None
        result = self.run(name, fn, *args, optional=True, **kwargs)
        if name not in self.failed and name not in self.skipped:
            stamps[name] = date.today().isoformat()
            atomic_write_json(stamps, STAGE_STAMPS_PATH)
        return result

    def _skip(self, name: str, reason: str) -> None:
        self.skipped[name] = reason
        _line("skip", name, detail=reason)

    def finish(self) -> None:
        """Exit 1 when any stage failed or was skipped, so ``run_job.sh`` pings a failure."""
        if not (self.failed or self.skipped):
            return
        for name, error in self.failed.items():
            logger.error("%s: stage %s failed: %s", self.job, name, error)
        for name, reason in self.skipped.items():
            logger.error("%s: stage %s skipped: %s", self.job, name, reason)
        raise SystemExit(1)
