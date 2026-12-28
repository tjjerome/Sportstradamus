"""The strategy research board CSV: its columns, reads, writes and what a resume may reuse.

One row per scored corner. A resumed sweep reuses a row only when its identity columns still
match the cell's current corner contract, and a cell's recorded corner timings set its next
trial timeout and the board's time estimate.
"""

import importlib.resources as pkg_resources
import pathlib
import threading

import numpy as np
import pandas as pd

from sportstradamus import data as _data_pkg
from sportstradamus.helpers.io import _atomic_write_csv
from sportstradamus.training.model_strategy import priced_select
from sportstradamus.training.model_strategy.registry import (
    BASE_STRUCTURAL_STRATEGY,
    CellContext,
    StrategySpec,
    controls_json,
    corner_fingerprint,
    get_strategy,
    parse_controls,
    strategy_controls,
)
from sportstradamus.training.model_strategy.sweep_scoring import EVAL_SPLIT_CROSSFIT
from sportstradamus.training.model_strategy.sweep_trials import (
    _MEDITATE_TRIAL_TIMEOUT_S,
    _TIMEOUT_FAILURE,
    _TIMEOUT_FLOOR_S,
    _TIMEOUT_HEADROOM,
)

# Serializes _upsert_cell's read-modify-write of the board CSV across concurrently swept cells.
_BOARD_WRITE_LOCK = threading.Lock()

# Common human-readable controls ride beside the canonical ``controls_json``. A future strategy can
# add a control without changing this schema: the JSON remains authoritative even when the control
# has no convenience column here.
_AXIS_COLUMNS: list[str] = [
    "dist",
    "normalization",
    "dist_training_loss",
    "sn_param",
    "zinb_mode",
    "count_dispersion_objective",
    "blending_loss_fn",
    "hpo_selection",
    "stabilization",
    "posthoc",
]
_BOARD_COLUMNS: list[str] = [
    "league",
    "market",
    "family",
    "strategy_slug",
    "structural_strategy",
    "strategy_signature",
    "strategy_implementation_version",
    "artifact_schema_version",
    "strategy_status",
    "controls_json",
    "corner_fingerprint",
    *_AXIS_COLUMNS,
    "slack",
    "ships",
    "discounted_slack",
    "veto_slack",
    "is_incumbent",
    "margin_vs_incumbent",
    "confirm_risk",
    *priced_select.COLUMNS,
    "g1_pass",
    "g1_brier_diff_ci_hi",
    "g1_brier_diff_ci_hi_standalone",
    "g1_brier_skill",
    "model_weight",
    "n_authentic_validation",
    "g2_pass",
    "g2_star_z",
    "g3_pass",
    "g3_bench_z",
    "g4_pass",
    "g4_pit_ks",
    "g4_pit_ks_max",
    "g5_pass",
    "g5_ece_debiased",
    "g6_pass",
    "central50_coverage",
    "dispersion_cal",
    "skew_cal",
    "n",
    "elapsed_s",
    "failure",
    "matrix_hash",
    "split_fingerprint",
    "eval_split",
    "swept_at",
    "code_rev",
]

# Board identity columns a row must carry nonmissing before resume will reuse its verdict. Always a
# per-row contract; a budgeted search never enumerates a whole cell, so there is no cell-level one.
_IDENTITY_COLUMNS: tuple[str, ...] = (
    "corner_fingerprint",
    "family",
    "strategy_slug",
    "structural_strategy",
    "strategy_signature",
    "strategy_implementation_version",
    "artifact_schema_version",
    "strategy_status",
    "controls_json",
    "matrix_hash",
)

# Default output path for the living board — both CLI modes write here unless --out overrides.
STRATEGY_RESEARCH_BOARD: pathlib.Path = pathlib.Path(
    str(pkg_resources.files(_data_pkg) / "research" / "strategy_research_board.csv")
)


def _board_float(row: dict[str, object], column: str) -> float | None:
    """A board row's numeric field as float, ``None`` when blank — cached CSV rows carry strings."""
    value = row.get(column)
    if value is None or pd.isna(value):
        return None
    return float(value)


def _board_text(row: dict[str, object], column: str) -> str | None:
    """A board row's text field, ``None`` when blank — a cached CSV row carries ``pd.NA``."""
    value = row.get(column)
    return None if value is None or pd.isna(value) else str(value)


def _cell_mean_seconds(out: str | None) -> tuple[dict[tuple[str, str], float], float | None]:
    """Mean corner seconds per cell from the board's ``elapsed_s`` history, plus the all-cells mean.

    Mean rather than median: a search ETA is a *sum* over the corners still to run, and E[sum] is
    k·mean. A median would systematically under-call a distribution whose p95 (221 s) is twelve times
    its median (19 s). Empty when no board has timings yet, and then no ETA is shown at all.
    """
    if out is None or not pathlib.Path(out).exists():
        return {}, None
    board = _read_board(pathlib.Path(out))
    elapsed = pd.to_numeric(board["elapsed_s"], errors="coerce")
    timed = board.assign(elapsed_s=elapsed).dropna(subset=["elapsed_s"])
    if timed.empty:
        return {}, None
    per_cell = timed.groupby(["league", "market"])["elapsed_s"].mean()
    return {cell: float(mean) for cell, mean in per_cell.items()}, float(timed["elapsed_s"].mean())


def _cell_timeout_seconds(out: str | None, league: str, market: str) -> int:
    """This cell's trial ceiling: headroom over its own slowest measured corner, else the flat one.

    Maximum rather than a quantile because the spread *inside* one cell is wide — NBA BLK's corners
    run 12 s to 906 s on the same target — so anything but the worst legitimate corner cuts real work.
    Clamped both ways by :data:`_TIMEOUT_FLOOR_S` and :data:`_MEDITATE_TRIAL_TIMEOUT_S`.

    Only corners that *finished* are evidence. A timed-out one measures the cap that killed it, so
    counting it would make each run's cap twice the last one's until it pinned at the ceiling — on
    exactly the cell the cap exists for.
    """
    path = pathlib.Path(out) if out else None
    if path is None or not path.exists():
        return _MEDITATE_TRIAL_TIMEOUT_S
    board = _read_board(path)
    # A blank `failure` reads back as pd.NA; `!= _TIMEOUT_FAILURE` against pd.NA is pd.NA, not
    # True, so every finished corner would silently drop out of the mask without the cast + fillna.
    cell = board[
        (board["league"] == league)
        & (board["market"] == market)
        & (board["failure"].astype("string").fillna("") != _TIMEOUT_FAILURE)
    ]
    slowest = pd.to_numeric(cell["elapsed_s"], errors="coerce").max()
    if not np.isfinite(slowest):
        return _MEDITATE_TRIAL_TIMEOUT_S
    return int(min(_MEDITATE_TRIAL_TIMEOUT_S, max(_TIMEOUT_FLOOR_S, _TIMEOUT_HEADROOM * slowest)))


def _read_board(path: pathlib.Path) -> pd.DataFrame:
    """Load any legacy board into the current ordered schema."""
    board = pd.read_csv(path, keep_default_na=False).replace("", pd.NA)
    for column in _BOARD_COLUMNS:
        if column not in board:
            board[column] = pd.NA
    return board.reindex(columns=_BOARD_COLUMNS)


def _split_contract_ok(spec: StrategySpec, split: object) -> bool:
    """Whether a board row's split-fingerprint presence matches the spec's contract."""
    if spec.split_fingerprint_path:
        return isinstance(split, str)
    return split is None


def _row_matches_contract(source: pd.Series, context: CellContext) -> bool:
    """Whether one board row is a reusable verdict for the cell's *current* corner contract.

    A budgeted search never enumerates a whole cell, so admission is per row: the row must name a
    registered corner of a registered spec, carry that spec's current signature and versions, be
    fingerprinted against the matrix in hand, and — the marker that separates this board from the
    1161 legacy rows scored on the ship holdout — have been evaluated on the cross-fit frame.
    """
    missing = any(pd.isna(source.get(column)) for column in _IDENTITY_COLUMNS)
    if missing or str(source.get("eval_split")) != EVAL_SPLIT_CROSSFIT:
        return False
    try:
        spec = get_strategy(str(source["strategy_slug"]))
        controls = parse_controls(source["controls_json"])
    except (TypeError, ValueError):
        return False
    if controls not in strategy_controls(spec):
        return False
    split = source.get("split_fingerprint")
    if not _split_contract_ok(spec, None if pd.isna(split) else split):
        return False
    return all(
        str(source.get(field)) == str(value)
        for field, value in _current_row_identity(spec, controls, context).items()
    )


def _current_row_identity(
    spec: StrategySpec, controls: dict[str, str], context: CellContext
) -> dict[str, object]:
    """The board-identity fields a row for this corner would carry if swept right now."""
    return {
        "family": spec.family,
        "structural_strategy": spec.slug if spec.is_structural else BASE_STRUCTURAL_STRATEGY,
        "strategy_signature": spec.canonical_signature,
        "strategy_implementation_version": spec.implementation_version,
        "artifact_schema_version": spec.artifact_schema_version,
        "controls_json": controls_json(controls),
        "matrix_hash": context.matrix_sha256,
        "corner_fingerprint": corner_fingerprint(spec, controls, str(context.matrix_sha256)),
    }


def _cached_corners(
    out: str | None, league: str, market: str, context: CellContext
) -> dict[str, dict[str, object]]:
    """Admissible prior rows for one cell, keyed by corner fingerprint, for reuse without retraining.

    A row that timed out is not admissible. Every other failure is a property of the corner and
    reusing it is the point — a resumed run should not retrain a reliable crash — but a timeout is a
    property of the *machine*: the ceiling is derived from the cell's own timings, and cells now run
    concurrently, so the corner that ran long once may well not next time.
    """
    if out is None or not pathlib.Path(out).exists():
        return {}
    prior = _read_board(pathlib.Path(out))
    cell_rows = prior[(prior["league"] == league) & (prior["market"] == market)]
    return {
        str(source["corner_fingerprint"]): source.drop(labels=["league", "market"]).to_dict()
        for _, source in cell_rows.iterrows()
        if _row_matches_contract(source, context)
        and _board_text(source, "failure") != _TIMEOUT_FAILURE
    }


def _upsert_cell(cell_board: pd.DataFrame, out: str) -> None:
    """Merge one cell's rows into the board CSV at ``out`` — replacing any prior rows for that
    cell — so a single-cell run refreshes the living board instead of clobbering it.

    Read-modify-write over the whole file, so it takes :data:`_BOARD_WRITE_LOCK`: cells run
    concurrently and each of them rewrites the board after every scored corner. The lock lives here
    rather than at the call sites because there are two of them, per-corner and per-cell. The new
    board replaces the old rather than overwriting it: cells also read the board without the lock,
    and a read between an in-place write's truncate and its rows parsed an empty file.

    ``keep``'s all-NA columns are dropped before the concat and restored by the reindex after it.
    :func:`_read_board` backfills any column a board predates as a ``pd.NA`` scalar, which lands as
    an all-NA *object* column; concatenating one of those against this cell's real dtypes is what
    pandas 2.x warns about, once per scored corner. Round-trips the same values either way — the
    reindex puts every dropped column back, still empty.
    """
    path = pathlib.Path(out)
    with _BOARD_WRITE_LOCK:
        if path.exists():
            prior = _read_board(path)
            league, market = cell_board["league"].iloc[0], cell_board["market"].iloc[0]
            keep = prior[~((prior["league"] == league) & (prior["market"] == market))]
            merged = pd.concat(
                [keep.dropna(axis="columns", how="all"), cell_board], ignore_index=True
            )
            _atomic_write_csv(merged.reindex(columns=_BOARD_COLUMNS), path)
        else:
            _atomic_write_csv(cell_board, path)
