"""Load, quote and persist a market's training matrix."""

import hashlib
import importlib.resources as pkg_resources
import os
from pathlib import Path

import numpy as np
import pandas as pd

from sportstradamus import data
from sportstradamus.helpers import get_ev, get_logger, get_odds, stat_zi
from sportstradamus.helpers.training_quotes import DERIVED, SYNTHETIC
from sportstradamus.stats.model_dependencies import DEPENDENCY_NAMESPACE
from sportstradamus.training.data import trim_matrix
from sportstradamus.training.lineage import (
    MATRIX_TRIM_SEED,
    validate_matrix_manifest,
    write_matrix_manifest,
)
from sportstradamus.training.matrix_audit import incomplete_provenance_rows

logger = get_logger(__name__)


def _step_load_matrix(
    filename: str,
    league_start_date,
    stat_data,
    league: str,
    market: str,
    *,
    deterministic: bool,
    force: bool,
    need_model: bool,
    full_rebuild: bool = False,
    matrix_output: Path | None = None,
    dependency_root: Path | None = None,
    dependency_namespace: str = DEPENDENCY_NAMESPACE,
    matrix_input: Path | None = None,
) -> tuple[pd.DataFrame, object, pd.Series] | None:
    """Load cached training parquet, fetch new rows, concat. Returns None on early-exit.

    Args:
        filename: Slugified market identifier (used to derive parquet path).
        league_start_date: Earliest cutoff date for training rows.
        stat_data: ``Stats`` instance (provides ``get_training_matrix``).
        league: League slug (used only for the no-data message).
        market: Market name.
        deterministic: If True, freeze input to cached parquet only.
        force: If True, train even when no new rows arrived.
        need_model: True if no existing model pickle was found.

    Returns:
        ``(M, training_data_path, new_rows)`` where ``M`` is the combined matrix and
        ``new_rows`` masks the rows fetched this run (every row on a rebuild or cold start),
        or ``None`` when there is nothing to train on.
    """
    # style: allow-complexity — four mutually exclusive matrix sources (frozen input, full
    # rebuild, incremental cache, cold start) then one shared assemble-and-validate tail.
    canonical_path = Path(str(pkg_resources.files(data) / f"training_data/{filename}.parquet"))
    if matrix_input is not None:
        filepath = matrix_input
        if not filepath.is_file():
            raise FileNotFoundError(f"frozen matrix input does not exist: {filepath}")
        M = pd.read_parquet(filepath)
        validate_matrix_manifest(filepath, M)
        cutoff_date = league_start_date
        stat_data.snapshot_only_rebuild = True
    elif full_rebuild:
        if league == "NFL":
            from sportstradamus.stats import nfl_fp_team_weekly, nfl_fp_weekly

            nfl_fp_weekly.enable_snapshot_cache()
            nfl_fp_team_weekly.enable_snapshot_cache()
        if matrix_output is None:
            raise ValueError("full rebuild requires a quarantine matrix output directory")
        canonical_root = canonical_path.parent.resolve()
        output_root = matrix_output.resolve()
        if output_root == canonical_root or canonical_root in output_root.parents:
            raise ValueError("full rebuild output must be outside canonical training_data")
        filepath = matrix_output / f"{filename}.parquet"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        M = pd.DataFrame()
        cutoff_date = league_start_date
        stat_data.model_dependency_root = dependency_root or Path(
            str(pkg_resources.files(data) / "model_dependencies")
        )
        stat_data.model_dependency_namespace = dependency_namespace
        stat_data.snapshot_only_rebuild = True
    elif os.path.isfile(canonical_path):
        filepath = canonical_path
        M = pd.read_parquet(filepath)
        cutoff_date = pd.to_datetime(M["Date"]).max().date()
        M = M.loc[
            (pd.to_datetime(M.Date).dt.date <= cutoff_date)
            & (pd.to_datetime(M.Date).dt.date > league_start_date)
        ]
    else:
        filepath = canonical_path
        cutoff_date = league_start_date
        M = pd.DataFrame()

    new_M = (
        pd.DataFrame()
        if deterministic or matrix_input is not None
        else stat_data.get_training_matrix(market, cutoff_date)
    )

    if new_M.empty and not force and not need_model:
        return None

    # Positional: built before the concat below, M (cached) first and new_M (fetched)
    # second, matching the concat's row order. drop_duplicates(keep="last") then keeps
    # the fetched copy of a (Player, Date) collision, so re-indexing this mask by
    # M.index afterward still tags the survivor correctly.
    new_rows = pd.Series([False] * len(M) + [True] * len(new_M))
    M = pd.concat([M, new_M], ignore_index=True)
    if M.empty:
        logger.warning("  No usable training data for %s %s, skipping", league, market)
        return None
    M.Date = pd.to_datetime(M.Date, format="mixed")
    if "Player" in M.columns:
        M = M.drop_duplicates(subset=["Player", "Date"], keep="last")
        new_rows = new_rows.loc[M.index]
    unpriced = incomplete_provenance_rows(M)
    if unpriced:
        # Raise before the caller persists: cached rows predating the provenance block concat
        # against fresh rows carrying it, and pd.concat back-fills all of history with NaN. Any
        # reader would have to guess, and _split_quote_authenticity_mask's legacy fallback guesses
        # "authentic", letting synthetic quotes buy book evidence.
        raise ValueError(
            f"{league} {market}: {unpriced} of {len(M)} rows carry a half-populated odds-provenance "
            "block, so the matrix mixes two incompatible eras. Repair it with "
            "`python -m sportstradamus.scripts.inject_backfilled_odds "
            f'--league {league} --markets "{market}"`, which re-resolves the block from the '
            "archive through the training join's own resolver, then retrain."
        )
    return M, filepath, new_rows


def _step_synthesize_odds(
    M: pd.DataFrame, league: str, market: str, dist: str | None, cv: float
) -> tuple[pd.DataFrame, float]:
    """Fill missing/zero Odds rows with synthesized values from EV (or 0.5 fallback).

    The historical-zero gate is consulted only when ``dist`` is already a
    zero-inflated kind (``ZINB``/``ZAGamma``); first-time training uses 0.

    Args:
        M: The combined training matrix (mutated in place via ``.loc``).
        league: League slug (for ``stat_zi`` lookup).
        market: Market name (for ``stat_zi`` lookup).
        dist: Existing distribution name from the pickle, if any.
        cv: Coefficient of variation used to invert the EV→odds mapping.

    Returns:
        ``(M, step)`` where ``step`` is the smallest positive gap between
        unique ``Result`` values (the rounding granularity of the stat).
    """
    step = M["Result"].drop_duplicates().sort_values().diff().min()
    _prep_gate = stat_zi.get(league, {}).get(market, 0) if dist in ("ZINB", "ZAGamma") else 0
    # Synthetic odds are a cv-based book stand-in for rows lacking a real line, generated
    # BEFORE any model is fit — so there are no fitted mixture params to pass. Route Mixture
    # through the SkewNormal cv-fallback (get_odds derives sigma=ev*cv, skew=0): a plain
    # continuous prior, which is all a fabricated line needs.
    synth_dist = "SkewNormal" if dist == "Mixture" else dist
    synthetic_mask = M.Odds.isna() | (M.Odds == 0)
    for i, row in M.loc[synthetic_mask].iterrows():
        if np.isnan(row["EV"]) or row["EV"] <= 0:
            M.loc[i, "Odds"] = 0.5
            M.loc[i, "EV"] = get_ev(
                M.loc[i, "Line"], 0.5, cv=cv, dist=synth_dist, gate=_prep_gate or None
            )
            M.loc[i, "Odds_synthetic"] = True
            if "QuoteSource" in M.columns:
                M.loc[i, "QuoteSource"] = "neutral_fallback"
                M.loc[i, "QuoteAuthenticity"] = SYNTHETIC
                M.loc[i, "QuoteSyntheticReason"] = "no_usable_book_probability"
                M.loc[i, "Archived"] = False
        else:
            M.loc[i, "Odds"] = 1 - get_odds(
                row["Line"], row["EV"], synth_dist, cv=cv, step=step, gate=_prep_gate or None
            )
            M.loc[i, "Odds_synthetic"] = True
            if "QuoteSource" in M.columns:
                M.loc[i, "QuoteSource"] = "pipeline_ev_inversion"
                M.loc[i, "QuoteAuthenticity"] = DERIVED
                M.loc[i, "QuoteSyntheticReason"] = "ev_inversion"
                M.loc[i, "Archived"] = False
    return M, step


_PRETRIM_LINE_COLUMN = "__PreTrimLine"
# trim_matrix never balances a matrix below this many rows. Raised from 15,000 on 2026-09-27:
# the NFL WR/RB/TE cells (20k+ rows before trimming since the gamelog-keyed depth fix) were
# losing a fifth of their unquoted rows to the balancing; at 20,000 they keep 2.4-5.8k more.
_MATRIX_TRIM_FLOOR = 20000


def _reconcile_clipped_neutral_quotes(
    M: pd.DataFrame,
    *,
    league: str,
    market: str,
    dist: str | None,
    cv: float,
) -> pd.DataFrame:
    """Keep neutral synthetic quote tuples coherent after line clipping.

    ``trim_matrix`` may clip a fallback line to the observed market range. A
    neutral quote has no bookmaker probability or EV to preserve, so its EV
    must be regenerated from the clipped line instead of retaining the
    pre-clip value under misleading neutral provenance.
    """
    if _PRETRIM_LINE_COLUMN not in M:
        return M
    changed_line = ~np.isclose(
        pd.to_numeric(M["Line"], errors="coerce"),
        pd.to_numeric(M[_PRETRIM_LINE_COLUMN], errors="coerce"),
        equal_nan=True,
    )
    if {"QuoteSource", "QuoteAuthenticity"} <= set(M.columns):
        neutral = (
            changed_line
            & M["QuoteAuthenticity"].eq(SYNTHETIC)
            & M["QuoteSource"].isin(("neutral_fallback", "model_fallback"))
        )
        if neutral.any():
            prep_gate = stat_zi.get(league, {}).get(market, 0) if dist in ("ZINB", "ZAGamma") else 0
            synth_dist = "SkewNormal" if dist == "Mixture" else dist
            M.loc[neutral, "Odds"] = 0.5
            M.loc[neutral, "EV"] = [
                get_ev(line, 0.5, cv=cv, dist=synth_dist, gate=prep_gate or None)
                for line in M.loc[neutral, "Line"]
            ]
    return M.drop(columns=_PRETRIM_LINE_COLUMN)


def _step_persist_matrix(
    M: pd.DataFrame,
    filepath,
    *,
    deterministic: bool,
    full_rebuild: bool = False,
    immutable_input: bool = False,
    league: str | None = None,
    market: str | None = None,
    dist: str | None = None,
    cv: float = 1.0,
    new_rows: pd.Series | None = None,
) -> pd.DataFrame:
    """Trim the matrix and write it to parquet; deterministic mode skips the write."""
    if immutable_input:
        return M
    if _PRETRIM_LINE_COLUMN in M:
        raise ValueError(f"reserved matrix column is present: {_PRETRIM_LINE_COLUMN}")
    M[_PRETRIM_LINE_COLUMN] = M["Line"]
    M = trim_matrix(M, _MATRIX_TRIM_FLOOR, seed=MATRIX_TRIM_SEED, new_rows=new_rows)
    if league is not None and market is not None:
        M = _reconcile_clipped_neutral_quotes(
            M,
            league=league,
            market=market,
            dist=dist,
            cv=cv,
        )
    else:
        M = M.drop(columns=_PRETRIM_LINE_COLUMN)
    if full_rebuild:
        M = M.reindex(sorted(M.columns), axis=1)
    if not deterministic:
        M.to_parquet(filepath, compression="zstd", index=True)
    return M


def _step_prepare_matrix(
    filename: str,
    league_start_date,
    stat_data,
    league: str,
    market: str,
    dist: str | None,
    cv: float,
    *,
    deterministic: bool,
    force: bool,
    need_model: bool,
    full_rebuild: bool,
    matrix_only: bool,
    matrix_output: Path | None,
    dependency_root: Path | None,
    dependency_namespace: str,
    matrix_input: Path | None,
) -> tuple[pd.DataFrame, float, str] | None:
    """Load, quote and persist the matrix: ``(matrix, step, sha256)``, or ``None`` to stop here.

    The run stops when no new rows arrived and nothing forces a fit, or on ``matrix_only``.
    """
    loaded = _step_load_matrix(
        filename,
        league_start_date,
        stat_data,
        league,
        market,
        deterministic=deterministic,
        force=force,
        need_model=need_model,
        full_rebuild=full_rebuild,
        matrix_output=matrix_output,
        dependency_root=dependency_root,
        dependency_namespace=dependency_namespace,
        matrix_input=matrix_input,
    )
    if loaded is None:
        return None
    M, training_data_path, new_rows = loaded

    M, step = _step_synthesize_odds(M, league, market, dist, cv)
    M = _step_persist_matrix(
        M,
        training_data_path,
        deterministic=deterministic,
        full_rebuild=full_rebuild,
        immutable_input=matrix_input is not None,
        league=league,
        market=market,
        dist=dist,
        cv=cv,
        new_rows=new_rows,
    )
    if full_rebuild:
        repo_root = Path(__file__).resolve().parents[3]
        write_matrix_manifest(
            Path(training_data_path),
            M,
            stat_data,
            league=league,
            market=market,
            cutoff_date=league_start_date,
            repo_root=repo_root,
        )
    if matrix_only:
        return None
    with open(training_data_path, "rb") as matrix_stream:
        matrix_hash = hashlib.file_digest(matrix_stream, "sha256").hexdigest()
    return M, step, matrix_hash
