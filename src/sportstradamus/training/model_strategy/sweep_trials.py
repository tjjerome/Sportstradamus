"""Run one ``meditate`` trial for the strategy sweep: its paths, timeout and failure reason.

A deterministic trial trains one corner in a research-only namespace, so its dump, pickle and
log each sit under a subdirectory named for the corner. The runner retries when a cron job
holds the archive's write lock and says why a run failed in the terms triage needs. The
confirm walk runs its full-HPO trials through the same runner.
"""

import importlib.resources as pkg_resources
import os
import pathlib
import re
import signal
import subprocess
import time

import duckdb

from sportstradamus import data as _data_pkg
from sportstradamus.helpers.archive import _DEFAULT_DB_PATH
from sportstradamus.helpers.io import market_file_slug
from sportstradamus.helpers.locks import ORCHESTRATED_ENV_VAR
from sportstradamus.training.artifacts import (
    _DETERMINISTIC_MODEL_ROOT,
    _deterministic_dump_suffix,
)
from sportstradamus.training.model_strategy.progress import echo_above_bar
from sportstradamus.training.model_strategy.registry import (
    StrategySpec,
    artifact_namespace,
    meditate_command,
    strategy_cli_args,
)
from sportstradamus.training.model_strategy.sweep_cells import _REPO_ROOT, _cell_context
from sportstradamus.training.ship_config import TARGET_NORM_NONE

_TEST_SETS_ROOT = pathlib.Path(str(pkg_resources.files(_data_pkg) / "test_sets"))
_DETERMINISTIC_LOG_ROOT = _REPO_ROOT / "research" / "logs" / "deterministic"

# Hard ceiling on one deterministic trial, and the cap for a cell nothing has been measured for yet.
# A corner's median is 33 s and its p95 is 385 s, so 300 s cuts 6.5% of the 2208 measured corners —
# but slow corners are also *bad* ones (median slack -1.162 against -0.194, ships 20.8% against
# 35.8%), so only 4 of 81 cells have their best corner above it and only MLB hits ships uncapped and
# not at 300 s, its winner sitting at 342 s. A cut corner is retried rather than cached, so the cost
# of the ones this does catch is one retry, not a lost recipe.
_MEDITATE_TRIAL_TIMEOUT_S = 300
# Once a cell has timings, its own worst *finished* corner sets the cap instead: a timeout is a hang
# detector, not a work limit, and five minutes of silence on a cell whose corners run 15 s is a long
# time to find out. The floor is what keeps that from becoming a work limit in turn — the 7 cells
# whose slowest corner is under a minute run ~44 s at worst, so 120 s tolerates an outlier without
# cutting one. At this ceiling 60 of 81 cells sit at it and 21 are genuinely adaptive.
_TIMEOUT_HEADROOM = 2.0
_TIMEOUT_FLOOR_S = 120

# The `failure` value _run_and_score records for a timed-out corner; _cached_corners refuses to reuse
# one, so `--resume` retrains it.
_TIMEOUT_FAILURE = subprocess.TimeoutExpired.__name__

# A DuckDB read-write connection takes a process-exclusive lock on archive.duckdb; a meditate that
# opens the archive while a cron job holds it fails immediately with this line (DuckDB throws rather
# than blocking). A --deterministic trial trains from the cached matrix and never opens the archive,
# so this only bites a real-HPO confirm run racing a cron archive job — retry with back-off until the
# holder releases. Lives here because the confirm loop imports its meditate runner from this module.
_LOCK_ERROR_SIGNATURE = "Could not set lock on file"
# Back-off waits (seconds) between archive-lock retries; exhausting them re-raises so a genuinely
# stuck lock fails loud instead of looping forever.
_LOCK_RETRY_WAITS_S: tuple[int, ...] = (15, 30, 60, 120, 240)
# DuckDB's default takes 80 % of RAM, and a priced read runs beside the sweep's parallel trainings.
_ARCHIVE_MEMORY_LIMIT = "4GB"

# glibc's heap-corruption aborts, as emitted by malloc_printerr. A native fit can kill the
# interpreter with one of these and no traceback, and the message lands glued to the end of a
# multi-kilobyte tqdm line — so pull it out by pattern rather than leaving it in the log tail.
_NATIVE_ABORT_PATTERN = re.compile(
    r"(?:malloc|free|realloc|malloc_consolidate|munmap_chunk)\(\): [^\r\n]+"
    r"|double free or corruption[^\r\n]*"
    r"|corrupted [^\r\n]+"
)


def _decode_strategy(corner: dict[str, str]) -> str:
    """The registered continuous transform, or canonical no-transform for a count corner.

    One source of truth for both the scorecard ``decode_strategy`` and the leading token of the
    deterministic dump subdir.
    """
    return corner.get("normalization", TARGET_NORM_NONE)


def _dump_subdir(corner: dict[str, str], spec: StrategySpec) -> str:
    """Resolve the canonical deterministic namespace for one strategy corner."""
    trained_dist = corner.get("dist", spec.family)
    suffix = _deterministic_dump_suffix(trained_dist, corner.get("zinb_mode"))
    return artifact_namespace(f"{_decode_strategy(corner)}{suffix}", spec)


def _dump_paths(
    league: str, market: str, corner: dict[str, str], spec: StrategySpec
) -> tuple[pathlib.Path, pathlib.Path]:
    """CSV under ``test_sets/deterministic/<subdir>/`` and pickle under ``research/models/deterministic/<subdir>/``."""
    subdir = _dump_subdir(corner, spec)
    filename = market_file_slug(league, market)
    csv = _TEST_SETS_ROOT / "deterministic" / subdir / f"{filename}.csv"
    mdl = _DETERMINISTIC_MODEL_ROOT / subdir / f"{filename}.mdl"
    return csv, mdl


def _log_path(league: str, market: str, corner: dict[str, str], spec: StrategySpec) -> pathlib.Path:
    """Per-corner meditate log under ``research/logs/deterministic/<subdir>/``.

    Keyed by the full corner so two corners sharing a dump subdir (e.g. the loss axes of one
    normalization) don't overwrite each other's log — unlike the model/CSV dump, which meditate keys
    by subdir alone and each corner therefore retrains and scores before the next overwrites it.
    """
    filename = market_file_slug(league, market)
    tag = (
        f"structural_strategy={spec.slug}"
        if spec.is_structural
        else "_".join(f"{axis}={corner[axis]}" for axis in sorted(corner))
    )
    return _DETERMINISTIC_LOG_ROOT / _dump_subdir(corner, spec) / f"{filename}__{tag}.log"


def _log_tail(path: pathlib.Path, n: int = 25) -> str:
    return "\n".join(path.read_text().splitlines()[-n:])


def _is_archive_lock_error(log_path: pathlib.Path) -> bool:
    """True iff the run's log tail shows the DuckDB archive write-lock collision (a retryable failure)."""
    return _LOCK_ERROR_SIGNATURE in _log_tail(log_path)


def _failure_reason(exc: subprocess.CalledProcessError | subprocess.TimeoutExpired) -> str:
    """Why a meditate subprocess failed, in the terms triage needs.

    A negative return code is a signal death, not an exit status: the interpreter never raised, so
    there is no traceback to read and the exception-hunting moves are all wasted. Naming the signal
    is what separates a native abort from an ordinary non-zero exit, which a caller reporting a bare
    "error" renders identically.
    """
    if isinstance(exc, subprocess.TimeoutExpired):
        return "timeout"
    if exc.returncode >= 0:
        return f"exit {exc.returncode}"
    return f"native abort ({signal.Signals(-exc.returncode).name})"


def _run_meditate_with_lock_retry(cmd: list[str], log_path: pathlib.Path, *, timeout: int) -> None:
    """Run a ``meditate`` subprocess, capturing output to ``log_path``, retrying an archive-lock clash.

    A non-zero exit whose log shows the DuckDB write-lock collision (:data:`_LOCK_ERROR_SIGNATURE`)
    is transient — a cron archive job holds the lock — so wait per :data:`_LOCK_RETRY_WAITS_S` and
    retry (each attempt truncates the log, so a final tail reflects the last try). Every other failure
    — a real non-zero exit, a native abort, a timeout, or exhausted lock retries — surfaces its
    :func:`_failure_reason` and the log tail and re-raises, so the deterministic sweep stays fail-loud
    (the crash kills the Optuna study) and the confirm loop can turn the raise into a HELD/REVERTED
    verdict that names the cause.

    Every orchestrated ``meditate`` reaches the subprocess through here, so this is also where the
    child is marked orchestrated: a walk already holds the training-artifact lock on its own behalf,
    and a sweep's parallel corners write only the research sandbox. Without the mark they would
    contend with the lock their own orchestrator holds.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, ORCHESTRATED_ENV_VAR: "1"}
    n_attempts = len(_LOCK_RETRY_WAITS_S) + 1  # each wait buys one retry, plus the first attempt
    for attempt in range(n_attempts):
        with log_path.open("w") as log:
            try:
                subprocess.run(
                    cmd,
                    cwd=_REPO_ROOT,
                    check=True,
                    timeout=timeout,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
                return
            except subprocess.CalledProcessError as exc:
                retries_left = attempt < len(_LOCK_RETRY_WAITS_S)
                if retries_left and _is_archive_lock_error(log_path):
                    wait = _LOCK_RETRY_WAITS_S[attempt]
                    echo_above_bar(f"  archive write-locked; retrying in {wait}s …", err=True)
                    time.sleep(wait)
                    continue
                abort = _NATIVE_ABORT_PATTERN.search(_log_tail(log_path))
                signature = f": {abort.group()}" if abort else ""
                echo_above_bar(
                    f"  meditate failed — {_failure_reason(exc)}{signature} — see {log_path}",
                    fg="red",
                    err=True,
                )
                raise
            except subprocess.TimeoutExpired:
                echo_above_bar(
                    f"  meditate timed out after {timeout}s — see {log_path}", fg="red", err=True
                )
                raise


def _archive_read_only() -> duckdb.DuckDBPyConnection:
    """A read-only connection to the odds archive, waiting out a cron job's write lock.

    The path resolves as meditate resolves it from :data:`_REPO_ROOT`. Unlike
    ``tail_pricing.open_archive`` this leaves the environment alone, because this process's meditate
    children inherit it, and it caps DuckDB's memory (:data:`_ARCHIVE_MEMORY_LIMIT`).
    """
    path = _REPO_ROOT / os.environ.get("SPORTSTRADAMUS_ARCHIVE_DB", _DEFAULT_DB_PATH)
    waits = iter(_LOCK_RETRY_WAITS_S)
    while True:
        try:
            return duckdb.connect(
                str(path), read_only=True, config={"memory_limit": _ARCHIVE_MEMORY_LIMIT}
            )
        except duckdb.IOException as exc:
            wait = next(waits, None)
            if wait is None or _LOCK_ERROR_SIGNATURE not in str(exc):
                raise
            echo_above_bar(f"  archive write-locked; retrying in {wait}s …", err=True)
            time.sleep(wait)


def _run_deterministic_meditate(
    league: str, market: str, corner: dict[str, str], spec: StrategySpec, timeout_s: int
) -> None:
    """Train one deterministic ``(cell, corner)`` trial via meditate.

    ``--deterministic`` pins RNGs and the fixed fast hyperparameters and dumps to the research
    sandbox (never production); ``--bypass-withholding`` lets a withheld cell train;
    ``--holdout-blind`` drops the ship gate's rows from the run entirely and cross-fits the
    calibration head over the validation frame, so the search never adapts against the rows the ship
    decision uses. Each corner axis is forwarded as its ``--flag value`` so the sweep varies it; an
    axis the family doesn't sweep is left off and meditate resolves its default. The trained model is
    a *ranking* stand-in.

    meditate's full training log is captured to a per-corner file rather than streamed, so the sweep's
    own progress and verdict stay readable; :func:`_run_meditate_with_lock_retry` surfaces a failed
    trial's tail and retries a transient archive-lock clash.
    """
    cmd = meditate_command(
        league,
        market,
        "--deterministic",
        "--bypass-withholding",
        "--holdout-blind",
    )
    cmd += strategy_cli_args(_cell_context(league, market), spec, corner)
    _run_meditate_with_lock_retry(cmd, _log_path(league, market, corner, spec), timeout=timeout_s)
