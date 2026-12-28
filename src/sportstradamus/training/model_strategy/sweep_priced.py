"""Priced selection inside the sweep (rule PR-1): a corner's error on the rows we price.

A cell with priced validation rows searches on each corner's shrunk contrast with the
incumbent at the posted lines, not on gate slack. This module reads the cell's ladder rungs,
stamps the ``priced_*`` columns on a scored row and gives the sampler its objective. The rule
itself lives in :mod:`sportstradamus.training.model_strategy.priced_select`.
"""

import pathlib

import numpy as np
import pandas as pd

from sportstradamus.helpers.io import _atomic_write_parquet, market_file_slug
from sportstradamus.helpers.training_quotes import AUTHENTIC, PRICED_AUTHENTICITY
from sportstradamus.scripts.tail_pricing import ladder_rungs
from sportstradamus.training.gate_rows import SHIP_PRED_COL
from sportstradamus.training.model_strategy import priced_select
from sportstradamus.training.model_strategy.progress import echo_above_bar
from sportstradamus.training.model_strategy.registry import CellContext, StrategySpec
from sportstradamus.training.model_strategy.sweep_board import _board_float
from sportstradamus.training.model_strategy.sweep_cells import _REPO_ROOT, _training_matrix_path
from sportstradamus.training.model_strategy.sweep_scoring import _failed_gates
from sportstradamus.training.model_strategy.sweep_trials import _archive_read_only, _dump_paths
from sportstradamus.training.ship_config import STAT_META_PATH, WITHHELD, load_stat_meta
from sportstradamus.training.testset import load_test_set

# A priced cell's ladder rungs, read once per matrix and kept for every later sweep of it (PR-1.3).
_PRICED_RUNGS_ROOT = _REPO_ROOT / "research" / "priced_rungs"
# A priced cell's TPE value for a corner PR-1.4 excludes: past every eligible corner's shrunk
# contrast (a few units at most), less its slack, so slack still orders the excluded.
_INFEASIBLE_OBJECTIVE = 1e9


def _priced_baseline(context: CellContext, csv_path: pathlib.Path) -> priced_select.Baseline | None:
    """What a cell's recipes are priced against under PR-1, or ``None`` on a tier-U cell.

    ``csv_path`` is a blind dump of the cell's validation half: the incumbent's on a live cell,
    which its recipes meet, its tier counted from its pick'em and authentic rows and its posted
    rungs. The rungs are read once per matrix, read-only, and cached under
    :data:`_PRICED_RUNGS_ROOT`. A withheld cell serves the book, so its recipes meet the book on its
    authentic rows and it counts no rung (PR-1.6); one with too few is not judged against the book.
    """
    league, market = context.league, context.market
    rows = priced_select.served(load_test_set(csv_path, SHIP_PRED_COL))
    if load_stat_meta(pathlib.Path(str(STAT_META_PATH)))[league][market].get("shipped") == WITHHELD:
        tier, incumbent = priced_select.tier(rows, (AUTHENTIC,), 0), None
        if tier == "U":
            echo_above_bar(f"  {league} {market}: tier U, not judged against the book")
    else:
        slug = market_file_slug(league, market)
        cache = _PRICED_RUNGS_ROOT / f"{slug}.{str(context.matrix_sha256)[:16]}.parquet"
        if not cache.exists():
            keys = pd.DataFrame(
                {
                    "rid": np.arange(len(rows)),
                    "game_date": pd.to_datetime(rows["Date"]).dt.date.to_numpy(),
                    "player": rows["Player"].to_numpy(),
                }
            )
            with _archive_read_only() as con:
                found = ladder_rungs(con, league, market, keys)
            posted = rows.iloc[found["rid"].to_numpy()][["Player", "Date", "Result"]]
            # Atomic: a sweep killed mid-write would leave a truncated cache every later sweep
            # of the cell reads as a hit.
            _atomic_write_parquet(
                posted.reset_index(drop=True).assign(
                    Platform=found["platform"], Line=found["line"], last_poll=found["last_poll"]
                ),
                cache,
            )
        rungs = pd.read_parquet(cache).assign(League=league, Market=market)
        tier = priced_select.tier(rows, PRICED_AUTHENTICITY, priced_select.p2_dates(rungs))
        incumbent = rows
    if tier == "U":
        return None
    matrix = pd.read_parquet(_training_matrix_path(league, market), columns=["Result"])
    return priced_select.Baseline(tier, incumbent, float(matrix["Result"].max()))


def _priced(
    row: dict[str, object],
    baseline: priced_select.Baseline | None,
    context: CellContext,
    spec: StrategySpec,
    corner: dict[str, str],
) -> dict[str, object]:
    """``row`` with PR-1 columns read off the corner's dump before the next corner overwrites it."""
    if baseline is None or "failure" in row:
        return row
    csv_path, _ = _dump_paths(context.league, context.market, corner, spec)
    dump = load_test_set(csv_path, SHIP_PRED_COL)
    cell = market_file_slug(context.league, context.market)
    return {**row, **priced_select.selection_columns(dump, baseline, cell)}


def _priced_eligible(row: dict[str, object]) -> bool:
    """PR-1.4: all six gates pass and no served mean past twice the matrix's largest outcome."""
    ratio = _board_float(row, "priced_mean_ratio")
    return bool(row["ships"]) and ratio is not None and ratio <= priced_select.MEAN_SANITY


def _objective_value(row: dict[str, object], baseline: priced_select.Baseline | None) -> float:
    """What TPE minimizes for a corner: a priced cell's shrunk contrast, else negated slack.

    Slack stays RAW: pricing the ledger discounts into it would let the sampler optimize against
    its own correction (the Goodhart failure the brief bounded). A corner PR-1.4 excludes is
    infeasible on a priced cell, behind every eligible one.
    """
    if baseline is None:
        return -float(row["slack"])
    shrunk = _board_float(row, "priced_shrunk")
    if shrunk is not None and _priced_eligible(row):
        return shrunk
    return _INFEASIBLE_OBJECTIVE - float(row["slack"])


def _echo_best_excluded(league: str, market: str, scored: dict[str, dict[str, object]]) -> None:
    """PR-1.4's record: the best priced corner eligibility excluded, and what excluded it."""
    excluded = [
        row
        for row in scored.values()
        if _board_float(row, "priced_shrunk") is not None and not _priced_eligible(row)
    ]
    if excluded:
        best = min(excluded, key=lambda row: float(row["priced_shrunk"]))
        why = " ".join(_failed_gates(best)) or "mean scan"
        echo_above_bar(
            f"  {league} {market}: best excluded priced corner {best['family']} "
            f"{best['controls_json']} shrunk {float(best['priced_shrunk']):+.3f} ({why})"
        )
