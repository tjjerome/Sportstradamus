"""Which cells the strategy sweep covers, and what each one's training matrix is.

A cell is a ``(league, market)`` pair. Its registry context pairs the cell's stat_meta
distribution family with the cached training matrix's columns, hash and target facts, which
is what decides the strategy families that apply and what makes a board row reusable. The
board sweeps the enrolled cells that have a cached matrix and at least one applicable family.
"""

import functools
import hashlib
import importlib.resources as pkg_resources
import pathlib

import click
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sportstradamus import data as _data_pkg
from sportstradamus.helpers.io import market_file_slug
from sportstradamus.training.markets import ALL_MARKETS
from sportstradamus.training.model_strategy.registry import (
    SWEEP_CAPABILITIES,
    CellContext,
    distribution_class,
    strategies_for_cell,
)
from sportstradamus.training.model_strategy.tpe_search import reachable_corners
from sportstradamus.training.ship_config import STAT_META_PATH, WITHHELD, load_stat_meta

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]

_TRAINING_DATA_ROOT = pathlib.Path(str(pkg_resources.files(_data_pkg) / "training_data"))

# `--dist-class all` sweeps every registered family class.
_DIST_CLASSES: tuple[str, ...] = ("continuous", "count")
_DIST_CLASS_ALL = "all"


def _cell_context(league: str, market: str) -> CellContext:
    """Build the registry context for one stat-meta cell."""
    meta = load_stat_meta(pathlib.Path(str(STAT_META_PATH)))
    dist = meta.get(league, {}).get(market, {}).get("dist")
    if not isinstance(dist, str):
        raise click.UsageError(f"{league} {market}: missing distribution family")
    try:
        dist_class = distribution_class(dist)
    except ValueError as exc:
        raise click.UsageError(f"{league} {market}: dist {dist!r} is not a swept family") from exc
    data_columns, matrix_sha256, target_is_integer, global_mean = _training_matrix_contract(
        league, market
    )
    return CellContext(
        league=league,
        market=market,
        distribution=dist,
        distribution_class=dist_class,
        data_columns=data_columns,
        matrix_sha256=matrix_sha256,
        target_is_integer=target_is_integer,
        global_mean=global_mean,
    )


def _training_matrix_path(league: str, market: str) -> pathlib.Path:
    return _TRAINING_DATA_ROOT / f"{market_file_slug(league, market)}.parquet"


@functools.lru_cache(maxsize=256)
def _read_training_matrix_contract(
    path_text: str, mtime_ns: int, size: int
) -> tuple[frozenset[str], str, bool, float]:
    """Read a cached matrix's schema and target moments, and stream its exact bytes into SHA256.

    The target's integer lattice and mean drive family admission (registry.Applicability), so only
    the ``Result`` column is materialized — never the full matrix.
    """
    del mtime_ns, size  # cache-key inputs; the path contents are read below
    path = pathlib.Path(path_text)
    columns = frozenset(pq.read_schema(path).names)
    result = pd.read_parquet(path, columns=["Result"])["Result"].to_numpy(dtype=float)
    result = result[np.isfinite(result)]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return (
        columns,
        digest.hexdigest(),
        bool(np.equal(np.mod(np.unique(result), 1), 0).all()),
        float(result.mean()),
    )


def _training_matrix_contract(league: str, market: str) -> tuple[frozenset[str], str, bool, float]:
    """Return cached-matrix schema + SHA + target moments, failing loud on an unusable input."""
    path = _training_matrix_path(league, market)
    try:
        stat = path.stat()
        return _read_training_matrix_contract(str(path), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError) as exc:
        raise click.UsageError(
            f"{league} {market}: unreadable cached training matrix {path}"
        ) from exc


def _cell_families(league: str, market: str, dist_class: str = _DIST_CLASS_ALL) -> tuple[str, ...]:
    """Registered sweep strategies applicable and explicitly enrolled for a cell.

    ``dist_class`` narrows to families of one distribution class. It filters *families*, not cells:
    with the class unlocked, a count family can win on a cell whose stat_meta names a continuous one,
    so which cells are eligible no longer follows from the recipe the cell happens to carry today.

    Structural methods rank here like any other family. They hold their routing and expert set fixed
    across the calibration folds (``pipeline.train_market``), so a fold can no longer disagree about
    whether the method fell back; an unsupported cell fails the corner rather than scoring a pooled
    fallback under a structural identity. Applicability still gates them — the role registry for
    two-part, a ``Player position`` column for affine.
    """
    return tuple(
        spec.slug
        for spec in strategies_for_cell(
            _cell_context(league, market), required_capabilities=SWEEP_CAPABILITIES
        )
        if dist_class in (_DIST_CLASS_ALL, distribution_class(spec.family))
    )


def _has_training_data(league: str, market: str) -> bool:
    """True iff the cell's cached training matrix exists.

    The deterministic sweep freezes input to this parquet and never rebuilds it, so a cell without
    one is skipped rather than triggering an expensive matrix rebuild mid-board.
    """
    return _training_matrix_path(league, market).is_file()


def _iter_eligible_cells(meta: dict, league: str | None, include_shipped: bool):
    """Yield ``(league, market, cell)`` for every registered-market cell in scope.

    Honors the ``--league`` filter, the trainable ``ALL_MARKETS`` registry (stat_meta carries
    non-market entries meditate rejects), and the withheld-only default (``include_shipped`` also
    yields already-shipped cells).
    """
    for lg, markets in meta.items():
        if league is not None and lg != league:
            continue
        for mkt, cell in markets.items():
            if mkt not in ALL_MARKETS.get(lg, []):
                continue
            if include_shipped or cell.get("shipped") == WITHHELD:
                yield lg, mkt, cell


def _candidate_cells(
    league: str | None = None,
    include_shipped: bool = False,
) -> list[tuple[str, str]]:
    """Registered-family cells eligible for the board, before the trainable/data filters.

    Withheld only by default (the ship path); ``include_shipped`` adds already-shipped cells so the
    board can hunt a better strategy for a live cell (evaluated by the separate supersession test,
    not the fresh-ship confirm). Self-maintaining — it follows stat_meta's ``shipped`` field.
    """
    meta = load_stat_meta(pathlib.Path(str(STAT_META_PATH)))
    cells: list[tuple[str, str]] = []
    unsupported: list[tuple[str, str, object]] = []
    for lg, mkt, cell in _iter_eligible_cells(meta, league, include_shipped):
        try:
            distribution_class(cell.get("dist"))
        except (TypeError, ValueError):
            unsupported.append((lg, mkt, cell.get("dist")))
            continue
        cells.append((lg, mkt))
    if unsupported:
        rendered = ", ".join(f"{lg} {mkt} ({dist!r})" for lg, mkt, dist in unsupported)
        raise click.UsageError(f"board contains unsupported distribution cells: {rendered}")
    return cells


def _select_board_cells(
    league: str | None = None,
    include_shipped: bool = False,
    dist_class: str = _DIST_CLASS_ALL,
) -> tuple[dict[tuple[str, str], tuple[str, ...]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Split eligible cells into ``(sweepable → families, missing_data, no_families)``.

    Sweepable = eligible (see :func:`_candidate_cells`), present in the trainable ``ALL_MARKETS``
    registry (stat_meta carries non-market entries like inning props that meditate rejects), and with
    a cached training matrix. ``missing_data`` are eligible registry cells whose matrix is absent —
    the deterministic sweep can't build one, so they are surfaced as a warning rather than swept.
    ``no_families`` are cells the ``dist_class`` filter or the count-admission gates leave with
    nothing to search; they are warned the same way rather than silently dropped.
    """
    missing: list[tuple[str, str]] = []
    no_families: list[tuple[str, str]] = []
    sweepable: dict[tuple[str, str], tuple[str, ...]] = {}
    for cell in _candidate_cells(league, include_shipped):
        if not _has_training_data(*cell):
            missing.append(cell)
            continue
        families = _cell_families(*cell, dist_class)
        if families:
            sweepable[cell] = families
        else:
            no_families.append(cell)
    return sweepable, missing, no_families


def _cell_trial_count(league: str, market: str, families: tuple[str, ...], max_trials: int) -> int:
    """The deterministic trainings one cell contributes: its reachable grid, capped by the budget."""
    return min(reachable_corners(_cell_context(league, market), families), max_trials)
