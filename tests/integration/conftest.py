"""Shared fixtures for the integration suite.

The integration suite exercises the full ``confer -> meditate -> prophecize``
pipeline on cached fixtures. It is opt-in via ``pytest -m integration``;
``pytest tests/golden/`` does not collect these tests.
"""

from __future__ import annotations

import contextlib
import importlib.resources as pkg_resources
from pathlib import Path

import pytest

from sportstradamus import data

INTEGRATION_DIR = Path(__file__).parent
FIXTURES_DIR = INTEGRATION_DIR / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    """Absolute path to the committed integration-suite fixtures."""
    return FIXTURES_DIR


@pytest.fixture
def reset_archive_singleton():
    """Force the next ``Archive()`` to re-initialize against the current cwd.

    ``Archive`` is a process-singleton that opens its DuckDB file once on
    first instantiation. Because several production modules call
    ``Archive()`` at import time, the singleton is bound before our test
    has a chance to ``chdir`` into a tmp working directory. Closing the
    existing connection and resetting ``_initialized`` lets the next call
    rerun ``__init__`` against the new cwd.
    """
    from sportstradamus.helpers.archive import Archive

    def _reset(inst):
        if inst is None:
            return
        con = getattr(inst, "_connection", None)
        if con is not None:
            with contextlib.suppress(Exception):
                con.close()
        inst._initialized = False

    _reset(Archive._instance)
    yield
    _reset(Archive._instance)


# Files under ``src/sportstradamus/data/`` that the pipeline rewrites mid-run.
# We snapshot their bytes at test setup and restore on teardown so the
# integration suite leaves no on-disk side effects. ``config/stat_meta.json``
# is COMMITTED -- meditate's gate/ship logic rewrites its ``shipped`` fields
# from fixture gate results, which must never be left staged against production.
# The runtime snapshots are the dev box's real dashboard data: the fake-mode
# ``prophecize`` stubs the offer/parlay writers but its line-movement and offer-
# details writers run for real and would leave empty frames behind.
_DATA_FILES_TO_PROTECT = (
    "config/book_weights.json",
    "config/stat_meta.json",
    "runtime/upcoming_events.json",
    "runtime/current_line_movement.parquet",
    "runtime/current_offer_details.parquet",
    "runtime/realized_by_side.parquet",
)


def _data_dir_real_path() -> Path:
    """Resolve ``sportstradamus.data`` to a concrete filesystem ``Path``.

    ``importlib.resources.files`` may return a ``MultiplexedPath`` here,
    which is path-like but does not survive a ``Path(str(...))``
    round-trip. Walking one entry via ``iterdir`` gives us the real
    parent path on disk.
    """
    files = pkg_resources.files(data)
    for entry in files.iterdir():
        return Path(str(entry)).parent
    msg = "sportstradamus.data package contains no resources"
    raise RuntimeError(msg)


@pytest.fixture(autouse=True)
def preserve_data_files():
    """Snapshot/restore mutable JSON config files in the ``data`` package.

    ``meditate`` rewrites ``book_weights.json`` and, via the gate/ship logic,
    the ``shipped`` fields of the committed ``config/stat_meta.json``;
    ``confer --fixture-dir`` rewrites ``upcoming_events.json``. The smoke
    test's stubs prevent those writes from carrying real production data, but
    the underlying file truncation still mutates the on-disk bytes — this
    fixture captures them up front and writes them back on teardown so the
    integration suite leaves no on-disk side effects. Autouse so every
    integration test is covered, not just the ones that opt in.
    """
    data_root = _data_dir_real_path()
    snapshots = {
        name: (data_root / name).read_bytes()
        for name in _DATA_FILES_TO_PROTECT
        if (data_root / name).is_file()
    }
    yield
    for name, payload in snapshots.items():
        (data_root / name).write_bytes(payload)


@pytest.fixture(autouse=True)
def feature_log_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the serve-time feature log at a scratch directory; return it.

    ``model_prob`` upserts into the log and ``prophecize`` prunes it. Redirected rather
    than snapshotted like the files above: the log is a directory tree that grows a
    partition per game date, and an unredirected prune would delete the developer's real
    partitions past the retention window. Autouse so the live-path tests, which score
    synthetic offers through the real ``model_prob``, are covered without opting in.
    """
    from sportstradamus.model import feature_log

    log_dir = tmp_path / "feature_log"
    monkeypatch.setattr(feature_log, "FEATURE_LOG_DIR", log_dir)
    return log_dir


@pytest.fixture(autouse=True)
def sim_draws_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the simulation's stored games at a scratch directory; return it.

    A scoring run stores each game it simulates and the nightly pre-warm deletes the stored
    games of days gone: unredirected, either would reach the developer's real store.
    """
    from sportstradamus.simulation import store

    draws_dir = tmp_path / "sim_draws"
    monkeypatch.setattr(store, "SIM_DRAWS_DIR", draws_dir)
    return draws_dir


@pytest.fixture(autouse=True)
def sim_failures_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the simulation's record of failed steps at a scratch file; return it.

    A step that fails behind the pillar's bulkhead is recorded: unredirected, among the
    developer's real runtime files.
    """
    from sportstradamus.simulation import failures

    path = tmp_path / "sim_failures.parquet"
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", path)
    return path
