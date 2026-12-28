"""Per-market training pipeline: data loading, model fitting, calibration, diagnostics."""

import hashlib
import importlib.resources as pkg_resources
import json
import os
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbmlss.model import LightGBMLSS

from sportstradamus import data
from sportstradamus.helpers import (
    get_ev,
    get_logger,
    get_odds,
    set_model_start_values,
    stat_cv,
    stat_zi,
)
from sportstradamus.helpers.config import PLAIN_MEAN_ANCHOR
from sportstradamus.helpers.config import book_pull as cell_book_pull
from sportstradamus.helpers.config import mean_anchor as cell_mean_anchor
from sportstradamus.helpers.io import market_file_slug, model_pickle_path
from sportstradamus.helpers.stages import progress
from sportstradamus.stats.model_dependencies import DEPENDENCY_NAMESPACE
from sportstradamus.training import baselines, calibration, posthoc
from sportstradamus.training.artifacts import (
    _step_persist_artifacts,
)
from sportstradamus.training.book_evidence import (
    _split_quote_authenticity_mask,
)
from sportstradamus.training.calibrated_search import (
    _OOF_KS_MAX_ROWS,
    _calibration_penalty,
    _pick_calibrated_candidate,
)
from sportstradamus.training.calibration import fit_book_weights
from sportstradamus.training.calibration_chain import (
    _step_calibrate_and_serve,
)
from sportstradamus.training.config import (
    load_distribution_config,
    save_book_shape_config,
)
from sportstradamus.training.crossfit import (
    _calibration_fit_partitions,
    _step_crossfit_calibrate_and_serve,
)
from sportstradamus.training.data import trim_matrix
from sportstradamus.training.distribution_selection import (
    LOSS_AUTO,
    _resolve_loss_fn,
    _step_select_distribution,
)
from sportstradamus.training.fit_diagnostics import (
    _step_compute_diagnostics,
    _step_compute_mode_stats,
    _step_compute_skill_metrics,
    _zero_inflated_outcome_mean,
)
from sportstradamus.training.group_conditional_cdf._pipeline_steps_two_part import (
    pin_two_part_grouping,
)
from sportstradamus.training.hyperparams import (
    _BoundedResponseFn,
    _step_select_hyperparams,
)
from sportstradamus.training.labels import over_label
from sportstradamus.training.lineage import (
    MATRIX_TRIM_SEED,
    validate_matrix_manifest,
    write_matrix_manifest,
)
from sportstradamus.training.lss_fit import (
    LGB_DETERMINISM,
    fit_hurdle_model,
    fit_lss_model,
    predict_hurdle_params,
    predict_lss_params,
)
from sportstradamus.training.matrix_audit import incomplete_provenance_rows
from sportstradamus.training.model_pickle import _build_filedict
from sportstradamus.training.model_strategy import (
    BASE_STRUCTURAL_STRATEGY,
    CAP_DETERMINISTIC_TRAIN,
    CAP_FULL_HPO,
    CellContext,
    distribution_class,
    get_strategy,
    validate_strategy_selection,
)
from sportstradamus.training.plain_baseline import fit_plain_baseline, plain_diagnostics
from sportstradamus.training.refit import finish_refit, lss_refit_rows, resolve_refit
from sportstradamus.training.role_specs import role_spec_for
from sportstradamus.training.scorecard import (
    _gate4_pit_ks_threshold,
)
from sportstradamus.training.shap import compute_market_importance
from sportstradamus.training.structural_context import (
    build_affine_expert_context,
    build_two_part_context,
)
from sportstradamus.training.structural_strategies import (
    AFFINE_EXPERT_EXPERIMENTS,
    TWO_PART_STRATEGY,
)

logger = get_logger(__name__)

# Temporal train/test split fraction: earliest 70% of the matrix goes to
# training, latest 30% is held out for evaluation.  Temporal ordering (not
# random split) prevents look-ahead leakage of player form.
_TRAIN_FRACTION: float = 0.7


# Fixed RNG seed for --deterministic runs (debug/eval only).
DETERMINISTIC_SEED = 1234

# Half of the uint64 identity-hash space goes to structural calibration. Unlike
# a positional RNG split, shared Player/Date rows keep their role as matrices grow.
_VALIDATION_HASH_THRESHOLD: int = 1 << 63


def _step_init_market(
    league: str,
    market: str,
    stat_data,
    archive,
    *,
    deterministic: bool,
    full_rebuild: bool = False,
    isolated: bool = False,
) -> dict:
    """Validate, load distribution config + book weights + existing pickle.

    Args:
        league: League slug.
        market: Market name.
        stat_data: League-specific ``Stats`` instance.
        archive: ``Archive`` singleton (passed through to book-weight fitting).
        deterministic: When True, skip the archive-hitting book-weight fit and
            the config write — ``train_market`` never consumes
            ``init["book_weights"]``, and a deterministic run must not mutate
            production config.

    Returns:
        Dict with: ``filedict`` (loaded model state or {}), ``dist`` (existing
        distribution name or None), ``cv`` (existing coefficient of variation),
        ``step`` (existing rounding step), ``need_model`` (True if no pickle
        exists), ``book_weights`` (full book-weights dict written to disk).
    """
    stat_dist = load_distribution_config()
    stat_dist.setdefault(league, {})
    stat_zi.setdefault(league, {})

    if os.path.isfile(pkg_resources.files(data) / "config" / "book_weights.json"):
        with open(pkg_resources.files(data) / "config" / "book_weights.json") as infile:
            book_weights = json.load(infile)
    else:
        book_weights = {}

    if not deterministic and not full_rebuild and not isolated:
        book_weights.setdefault(league, {}).setdefault(market, {})
        book_weights[league][market] = fit_book_weights(
            league, market, stat_data, archive, book_weights
        )

        with open(pkg_resources.files(data) / "config" / "book_weights.json", "w") as outfile:
            json.dump(book_weights, outfile, indent=4)

    filename = market_file_slug(league, market)
    filepath = model_pickle_path(league, market)
    need_model = True
    if full_rebuild or isolated:
        filedict = {}
        dist = stat_dist[league].get(market)
        cv = stat_cv[league].get(market, 1)
        step = None
    elif os.path.isfile(filepath):
        with open(filepath, "rb") as infile:
            filedict = pickle.load(infile)
            dist = filedict["distribution"]
            cv = filedict["cv"]
            step = filedict["step"]
        need_model = False
    else:
        filedict = {}
        dist = None
        cv = stat_cv[league].get(market, 1)
        step = None

    logger.info("Training %s - %s", league, market)
    cv = stat_cv[league].get(market, 1)
    return {
        "filedict": filedict,
        "dist": dist,
        "cv": cv,
        "step": step,
        "need_model": need_model,
        "book_weights": book_weights,
        "filename": filename,
    }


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
                M.loc[i, "QuoteAuthenticity"] = "synthetic"
                M.loc[i, "QuoteSyntheticReason"] = "no_usable_book_probability"
                M.loc[i, "Archived"] = False
        else:
            M.loc[i, "Odds"] = 1 - get_odds(
                row["Line"], row["EV"], synth_dist, cv=cv, step=step, gate=_prep_gate or None
            )
            M.loc[i, "Odds_synthetic"] = True
            if "QuoteSource" in M.columns:
                M.loc[i, "QuoteSource"] = "pipeline_ev_inversion"
                M.loc[i, "QuoteAuthenticity"] = "derived"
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
            & M["QuoteAuthenticity"].eq("synthetic")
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


# Must survive pruning even when constant: `set_model_start_values`
# (helpers/distributions.py) reads these unconditionally. Canonical
# failure: NBA MIN has ZeroYr ≡ 0 (gamelog excludes DNPs → minutes
# never zero). LightGBM cost of carrying a constant feature is negligible.
_SEEDING_REQUIRED_COLUMNS: tuple[str, ...] = ("MeanYr", "STDYr", "ZeroYr")


def _prune_uninformative_features(X_train: pd.DataFrame, categorical_cols: list[str]) -> list[str]:
    """Return the subset of ``X_train.columns`` LightGBM can split on.

    A column is dropped when ``X_train`` shows it is entirely NaN or has
    fewer than two distinct non-NaN values (zero variance). Exact ``overall``
    snapshot aliases are also dropped when the unsuffixed canonical column
    exists with identical train values. Such columns cannot add a split that
    the retained data do not already provide. Removing only the explicit alias
    preserves every other feature and its feature-subsampling weight.

    Categorical columns and ``_SEEDING_REQUIRED_COLUMNS`` are always kept.
    LightGBM treats categoricals as a special split type, and the seeding
    columns are consumed unconditionally by ``set_model_start_values``
    regardless of whether they have splittable variance.
    """
    keep: list[str] = []
    for col in X_train.columns:
        if col in categorical_cols or col in _SEEDING_REQUIRED_COLUMNS:
            keep.append(col)
            continue
        s = X_train[col]
        if s.isna().all():
            continue
        if s.nunique(dropna=True) < 2:
            continue
        canonical = col.replace("_overall_", "_")
        if canonical != col and canonical in X_train and s.equals(X_train[canonical]):
            continue
        keep.append(col)
    return keep


def _step_build_splits(
    M: pd.DataFrame,
    stat_data,
    market: str,
    target_normalization: str = "ratio_meanyr",
    structural_strategy: str = BASE_STRUCTURAL_STRATEGY,
    *,
    holdout_blind: bool = False,
) -> dict:
    """Build feature matrix, temporal 70/30 split, then 50/50 test/validation.

    Args:
        M: Trimmed training matrix.
        stat_data: Stats instance (provides ``get_stat_columns``).
        market: Market name.
        target_normalization: Normalization slug. ``ratio_projvol`` needs its
            projected-volume denominator carried into ``X`` (see below).
        holdout_blind: Drop the held-out rows and evaluate on the validation
            frame instead — the search mode; see ``training/cli.py``.

    Returns:
        Dict with: ``X``, ``y``, ``X_train``, ``X_test``, ``X_validation``,
        ``y_train``, ``y_test``, ``y_validation``, ``B_train``, ``B_test``,
        ``B_validation``, ``y_train_labels``.
    """
    # style: allow-complexity -- orchestrates matrix build, temporal split, feature prune, and role-column protection
    y = M[["Result"]]
    # ``reindex`` over ``M[cols]`` so a stale cached parquet that hasn't been
    # regenerated since the last ``feature_filter.json`` schema addition fills
    # the new columns with NaN instead of raising KeyError. LightGBM treats
    # NaN as a missing-value category deterministically, so the deterministic
    # gate (``test_deterministic_mode_hurdle_is_bit_reproducible_*``) remains
    # bit-reproducible when running against an older cache. Production
    # non-``--deterministic`` runs rebuild new_M with the current schema and
    # concat-fill old cached rows the same way, so behavior is identical on
    # the happy path.
    X = M.reindex(columns=stat_data.get_stat_columns(market))

    # ratio_projvol divides by a projected-volume column that base_profile does
    # not emit, so get_stat_columns omits it and the reindex above drops it.
    # Carry it in from M (the matrix build persisted it) so the denominator
    # reaches every split, the model's expected_columns, and the served dump —
    # the same denominator-as-feature shape ratio_meanyr has with MeanYr.
    projvol_denom = None
    if target_normalization == "ratio_projvol":
        projvol_denom = baselines.resolve_denom_col(
            target_normalization, stat_data.league, market, M.columns, zero_inflated=False
        )
        X[projvol_denom] = M[projvol_denom]

    categories = ["Home", "Player position"]
    if "Player position" not in X.columns:
        categories.remove("Player position")
    for c in categories:
        X[c] = X[c].astype("category")

    M_sorted = M.sort_values("Date")
    n = len(M_sorted)
    n_train = int(n * _TRAIN_FRACTION)
    train_idx = M_sorted.index[:n_train]
    test_idx = M_sorted.index[n_train:]

    X_train = X.loc[train_idx]
    y_train = y.loc[train_idx]
    X_test = X.loc[test_idx]
    y_test = y.loc[test_idx]

    # Drop columns LightGBM cannot meaningfully split on. The mask is
    # computed on ``X_train`` only so test rows never influence which
    # features survive. The post-prune column list is persisted as
    # ``expected_columns`` in the model pickle (see ``_build_filedict``);
    # the inference path slices each offer's feature frame to that list
    # before ``model.predict`` (see ``match_offers`` in
    # ``model/serve.py``), so pruning at train time propagates
    # cleanly to serving without any inference-side change.
    kept_cols = _prune_uninformative_features(X_train, categories)
    if structural_strategy == TWO_PART_STRATEGY:
        # Routing is part of the candidate's auditable feature contract even
        # when a cached train partition makes one role input constant.
        for column in role_spec_for(stat_data.league, market).role_columns:
            if column in X.columns and column not in kept_cols:
                kept_cols.append(column)
    # The projvol denominator is load-bearing for decode even if its train-split
    # variance is low — never let pruning drop it.
    if projvol_denom is not None and projvol_denom not in kept_cols:
        kept_cols.append(projvol_denom)
    if len(kept_cols) < len(X.columns):
        X = X[kept_cols]
        X_train = X_train[kept_cols]
        X_test = X_test[kept_cols]

    held_out_identity = M.loc[test_idx, ["Player", "Date"]]
    identity_hash = pd.util.hash_pandas_object(held_out_identity, index=False).to_numpy(
        dtype=np.uint64
    )
    validation_mask = identity_hash < _VALIDATION_HASH_THRESHOLD
    # A recipe search must never see the frame its own gate is scored on. Under
    # holdout_blind the evaluation frame IS the validation frame, so the true
    # held-out rows enter neither and are absent from the run rather than merely
    # unread; _step_crossfit_calibrate_and_serve then scores them out-of-fold.
    eval_mask = validation_mask if holdout_blind else ~validation_mask
    X_validation = X_test.loc[validation_mask]
    y_validation = y_test.loc[validation_mask]
    X_test = X_test.loc[eval_mask]
    y_test = y_test.loc[eval_mask]

    B_train = M.loc[X_train.index, ["Line", "Odds", "EV"]]
    B_test = M.loc[X_test.index, ["Line", "Odds", "EV"]]
    B_validation = M.loc[X_validation.index, ["Line", "Odds", "EV"]]

    y_train_labels = np.ravel(y_train.to_numpy())
    # Keep metadata index-bearing: ``_step_predict_splits`` sorts ``X_test`` by
    # index before persistence, and a positional array would silently attach
    # each player/date to whichever row moved into that position.
    players_train = M.loc[X_train.index, "Player"] if "Player" in M.columns else None
    players_validation = M.loc[X_validation.index, "Player"] if "Player" in M.columns else None
    players_test = M.loc[X_test.index, "Player"] if "Player" in M.columns else None
    dates_validation = M.loc[X_validation.index, "Date"]
    dates_test = M.loc[X_test.index, "Date"]
    archived_validation = M.loc[X_validation.index, "Archived"] if "Archived" in M.columns else None
    archived_test = M.loc[X_test.index, "Archived"] if "Archived" in M.columns else None
    odds_synthetic_validation = (
        M.loc[X_validation.index, "Odds_synthetic"] if "Odds_synthetic" in M.columns else None
    )
    odds_synthetic_test = (
        M.loc[X_test.index, "Odds_synthetic"] if "Odds_synthetic" in M.columns else None
    )
    quote_authenticity_validation = (
        M.loc[X_validation.index, "QuoteAuthenticity"] if "QuoteAuthenticity" in M.columns else None
    )
    quote_authenticity_test = (
        M.loc[X_test.index, "QuoteAuthenticity"] if "QuoteAuthenticity" in M.columns else None
    )
    quote_source_test = M.loc[X_test.index, "QuoteSource"] if "QuoteSource" in M.columns else None
    return {
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "X_validation": X_validation,
        "y_train": y_train,
        "y_test": y_test,
        "y_validation": y_validation,
        "B_train": B_train,
        "B_test": B_test,
        "B_validation": B_validation,
        "y_train_labels": y_train_labels,
        "players_train": players_train,
        "players_validation": players_validation,
        "players_test": players_test,
        "dates_validation": dates_validation,
        "dates_test": dates_test,
        "archived_validation": archived_validation,
        "archived_test": archived_test,
        "odds_synthetic_validation": odds_synthetic_validation,
        "odds_synthetic_test": odds_synthetic_test,
        "quote_authenticity_validation": quote_authenticity_validation,
        "quote_authenticity_test": quote_authenticity_test,
        "quote_source_test": quote_source_test,
    }


def _step_build_lss_model(
    dist: str,
    dist_obj,
    X_train,
    shape_ceiling,
    *,
    normalize: bool,
    offset_mode: bool,
    use_hurdle: bool,
    sn_param: str,
):
    """Apply the bounded shape response and build an unfit LightGBMLSS model.

    Returns ``None`` for the hurdle path (the model is built+fit later by
    ``fit_hurdle_model``).
    """
    if use_hurdle:
        return None
    # Bound shape response function (safety net) — hurdle applies it internally.
    if dist in ("NegBin", "ZINB"):
        dist_obj.param_dict["total_count"] = _BoundedResponseFn(
            dist_obj.param_dict["total_count"], shape_ceiling
        )
    elif dist in ("Gamma", "ZAGamma"):
        dist_obj.param_dict["concentration"] = _BoundedResponseFn(
            dist_obj.param_dict["concentration"], shape_ceiling
        )

    model = LightGBMLSS(dist_obj)
    set_model_start_values(
        model,
        dist,
        X_train,
        shape_ceiling=shape_ceiling,
        normalized=normalize,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )
    return model


def _step_fit_model(
    dist: str,
    dist_obj,
    X_train,
    y_train_labels,
    opt_params: dict,
    *,
    use_hurdle: bool,
    normalize: bool,
    offset_mode: bool,
    shape_ceiling,
    deterministic: bool,
    sn_param: str,
):
    """Dispatch ``fit_hurdle_model`` vs ``fit_lss_model`` based on ``use_hurdle``."""
    seed = DETERMINISTIC_SEED if deterministic else None
    if use_hurdle:
        return fit_hurdle_model(
            X_train, y_train_labels, opt_params, shape_ceiling=shape_ceiling, seed=seed
        )
    return fit_lss_model(
        dist_obj,
        dist,
        X_train,
        y_train_labels,
        opt_params,
        normalized=normalize,
        shape_ceiling=shape_ceiling,
        seed=seed,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )


def _kill_experiment_context(context: dict, splits: dict, reason: str) -> dict:
    """Mark a research candidate killed and route every split to its pooled fallback."""
    return {
        **context,
        "status": "killed_fallback",
        "kill_reason": reason,
        "routes": {
            split: pd.Series(
                "pooled_fallback",
                index=splits[f"X_{split}"].index,
                dtype="object",
            )
            for split in ("train", "validation", "test")
        },
    }


def _step_fit_affine_experts(
    context: dict,
    *,
    dist: str,
    dist_obj,
    splits: dict,
    opt_params: dict,
    use_hurdle: bool,
    normalize: bool,
    offset_mode: bool,
    shape_ceiling,
    deterministic: bool,
    sn_param: str,
) -> tuple[dict[int, object], dict]:
    """Fit one expert per discovered position with the pooled columns, labels, and params."""
    if context["status"] != "active":
        return {}, context

    X_train = splits["X_train"]
    positions = pd.to_numeric(X_train["Player position"], errors="coerce")
    y_train_labels = np.asarray(splits["y_train_labels"])
    expert_models: dict[int, object] = {}
    for code in context["experts"]:
        mask = positions.eq(code).to_numpy()
        if not mask.any():
            return {}, _kill_experiment_context(
                context,
                splits,
                f"missing eligible train rows for position code {code}",
            )
        expert_models[code] = _step_fit_model(
            dist,
            dist_obj,
            X_train.loc[positions.eq(code)],
            y_train_labels[mask],
            opt_params,
            use_hurdle=use_hurdle,
            normalize=normalize,
            offset_mode=offset_mode,
            shape_ceiling=shape_ceiling,
            deterministic=deterministic,
            sn_param=sn_param,
        )
        if expert_models[code] is None:
            return {}, _kill_experiment_context(
                context,
                splits,
                f"missing fitted expert for position code {code}",
            )
    return expert_models, context


def _predict_split_params(
    predict_model,
    dist: str,
    X_part: pd.DataFrame,
    *,
    normalize: bool,
    offset_mode: bool,
    sn_param: str,
) -> pd.DataFrame:
    """Raw distribution params for one split, routing hurdle vs LSS heads."""
    if getattr(predict_model, "is_hurdle", False):
        return predict_hurdle_params(predict_model, X_part)
    return predict_lss_params(
        predict_model,
        dist,
        X_part,
        normalized=normalize,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )


def _stitch_one_split(
    split: str,
    pooled: pd.DataFrame,
    X_part: pd.DataFrame,
    routes: pd.Series,
    experts: dict[int, object],
    labels: dict[int, str],
    dist: str,
    *,
    normalize: bool,
    offset_mode: bool,
    sn_param: str,
) -> pd.DataFrame:
    """Overlay each discovered position's expert params onto one pooled split."""
    stitched = pooled.copy()
    position = pd.to_numeric(X_part["Player position"], errors="coerce")
    eligible_fallback = position.isin(labels) & routes.eq("pooled_fallback")
    if eligible_fallback.any():
        raise ValueError(f"eligible expert fallback rows on {split}")

    for code in experts:
        eligible_index = X_part.index[position.eq(code)]
        expert_params = _predict_split_params(
            experts[code],
            dist,
            X_part.loc[eligible_index],
            normalize=normalize,
            offset_mode=offset_mode,
            sn_param=sn_param,
        )
        valid = (
            not expert_params.index.has_duplicates
            and expert_params.index.equals(eligible_index)
            and list(expert_params.columns) == list(pooled.columns)
            and np.isfinite(expert_params.to_numpy(dtype=float)).all()
        )
        if not valid:
            raise ValueError(f"invalid {labels[code]} expert parameters on {split}")
        stitched.loc[eligible_index, :] = expert_params.to_numpy()
    return stitched


def _stitch_affine_expert_params(
    pooled_params: dict[str, pd.DataFrame],
    dist: str,
    splits: dict,
    context: dict | None,
    experts: dict[int, object],
    *,
    normalize: bool,
    offset_mode: bool,
    sn_param: str,
) -> tuple[dict[str, pd.DataFrame], dict | None]:
    """Overlay each discovered position's expert params onto the pooled predictions.

    Returns ``(stitched_params, context)``. When the candidate is not an active
    affine experiment, the pooled params pass through unchanged. A missing
    expert or an invalid stitch kills the experiment and routes every split to
    its pooled fallback.
    """
    if (
        context is None
        or context.get("slug") not in AFFINE_EXPERT_EXPERIMENTS
        or context["status"] != "active"
    ):
        return pooled_params, context
    labels: dict[int, str] = context["experts"]
    if any(code not in experts for code in labels):
        return pooled_params, _kill_experiment_context(
            context,
            splits,
            "missing fitted expert for a discovered position",
        )

    try:
        stitched = {
            split: _stitch_one_split(
                split,
                pooled_params[split],
                splits[f"X_{split}"],
                context["routes"][split].reindex(splits[f"X_{split}"].index),
                experts,
                labels,
                dist,
                normalize=normalize,
                offset_mode=offset_mode,
                sn_param=sn_param,
            )
            for split in ("train", "validation", "test")
        }
    except ValueError as exc:
        return pooled_params, _kill_experiment_context(context, splits, str(exc))
    return stitched, context


def _step_predict_splits(
    model,
    dist: str,
    splits: dict,
    *,
    normalize: bool,
    offset_mode: bool,
    sn_param: str,
    expert_models: dict[int, object] | None = None,
    structural_context: dict | None = None,
) -> dict:
    """Predict raw distribution params on train/validation/test splits.

    Also sorts indices on every split + the B_* frames + replaces ``Odds == 0``
    with 0.5 in B_*. Mutates ``splits`` to keep the sorted views consistent.

    Returns:
        Dict with: ``prob_params_train``, ``prob_params_validation``, ``prob_params``.
    """
    experts = expert_models or {}
    pooled_params = {
        split: _predict_split_params(
            model,
            dist,
            splits[f"X_{split}"],
            normalize=normalize,
            offset_mode=offset_mode,
            sn_param=sn_param,
        )
        for split in ("train", "validation", "test")
    }
    stitched_params, context = _stitch_affine_expert_params(
        pooled_params,
        dist,
        splits,
        structural_context,
        experts,
        normalize=normalize,
        offset_mode=offset_mode,
        sn_param=sn_param,
    )

    prob_params_train = stitched_params["train"]
    prob_params_validation = stitched_params["validation"]
    prob_params = stitched_params["test"]

    prob_params_train.sort_index(inplace=True)
    prob_params_train["result"] = splits["y_train"]["Result"]
    prob_params_validation.sort_index(inplace=True)
    prob_params_validation["result"] = splits["y_validation"]["Result"]
    prob_params.sort_index(inplace=True)
    prob_params["result"] = splits["y_test"]["Result"]
    for key in (
        "X_train",
        "B_train",
        "y_train",
        "X_test",
        "B_test",
        "y_test",
        "X_validation",
        "B_validation",
        "y_validation",
    ):
        splits[key].sort_index(inplace=True)
    for key in ("B_train", "B_test", "B_validation"):
        splits[key].loc[splits[key]["Odds"] == 0, "Odds"] = 0.5

    return {
        "prob_params_train": prob_params_train,
        "prob_params_validation": prob_params_validation,
        "prob_params": prob_params,
        "structural_context": context,
    }


def _step_persist_book_shape(
    M: pd.DataFrame,
    league: str,
    market: str,
    dist: str,
    *,
    deterministic: bool,
    isolated: bool,
) -> None:
    """Fit canonical book-shape config only for a live, mutable training run."""
    if deterministic or isolated or dist not in ("SkewNormal", "DPO"):
        return
    if dist == "SkewNormal":
        fit = calibration.fit_book_shape(league, market, M["Result"], M["Line"])
    else:
        # Quantile bins always fill, so unlike the line-binned SkewNormal path they cannot
        # self-filter the synthetic fallback rows by the per-bin row floor — restrict to
        # rows carrying a real archived quote before conditioning on the book's implied mean.
        quoted = M[M["Archived"]] if "Archived" in M.columns else M
        fit = calibration.fit_book_shape(
            league,
            market,
            quoted["Result"],
            quoted["EV"],
            quantile_bins=calibration.COUNT_SHAPE_BINS,
        )
    save_book_shape_config({league: {market: fit}})


def train_market(
    league: str,
    market: str,
    stat_data,
    archive,
    league_start_date,
    *,
    force: bool,
    deterministic: bool = False,
    target_normalization: str = "ratio_meanyr",
    posthoc_slug: str = "none",
    blending: str = calibration.DEFAULT_BLENDING,
    zinb_mode: str = "joint",
    dist_training_loss: str = LOSS_AUTO,
    dist: str = LOSS_AUTO,
    stabilization: str = "None",
    hpo_selection: str = "loss",
    count_dispersion_objective: str = "crps",
    sn_param: str = "direct",
    mean_anchor: str | None = None,
    refit: str | None = None,
    matrix_only: bool = False,
    full_rebuild: bool = False,
    matrix_output: Path | None = None,
    dependency_root: Path | None = None,
    matrix_input: Path | None = None,
    artifact_output: Path | None = None,
    dependency_namespace: str | None = None,
    holdout_blind: bool = False,
    params_from: Path | None = None,
) -> None:
    """Train or retrain one LightGBMLSS model for a single league/market pair.

    Loads the training matrix, selects the distribution, runs Optuna hyperparameter
    search, fits the model, applies dispersion calibration and temperature scaling,
    evaluates on the held-out test set, and saves the model pickle + training report.

    DEBUG / OFFLINE-EVAL ONLY when ``deterministic=True``: seeds all RNGs,
    replaces the Optuna search with fixed fast hyperparameters, and freezes
    input to the cached training parquet (no incremental fetch). Produces
    bit-identical re-runs for the P0 compression harness. A model trained
    with this flag MUST NEVER be published as a production model.

    Args:
        league: League slug (``"NBA"``, ``"NFL"``, etc.).
        market: Market name (e.g. ``"FGA"``, ``"PTS"``).
        stat_data: League-specific ``Stats`` instance.
        force: Retrain even when no new training rows arrived.
        archive: ``Archive`` instance (passed through for book weights).
        league_start_date: Earliest cutoff for training rows.
        deterministic: Pin RNGs and replace Optuna with fixed hyperparams for
            bit-identical re-runs. Writes go to
            ``research/models/deterministic/{strategy}/`` at the repo root.
            Debug/offline-eval only — never publish such a model.
        target_normalization: Slug from
            :data:`sportstradamus.training.baselines.TARGET_NORMALIZATION_SLUGS`. Selects
            the SkewNormal forward target transform and the matching decode.
            Default ``"ratio_meanyr"`` reproduces legacy production behavior
            byte-for-byte.
        posthoc_slug: Calibration-method slug from
            :data:`sportstradamus.training.posthoc.POSTHOC_SLUGS`. A
            probability-stage slug recalibrates the over-probability after
            temperature scaling; a structural slug (from
            :data:`sportstradamus.training.posthoc.STRUCTURAL_STAGE`) names the
            group-conditional-CDF method this cell trains and the structural
            stage replaces the corrector; ``"none"`` (default) is a no-op.
        zinb_mode: Either ``"joint"`` (legacy LightGBMLSS ZINB; the default) or
            ``"hurdle"`` (use ``HurdleZINB`` from ``sportstradamus.hurdle`` — a
            two-stage model with a derived-π gate; see
            docs/archive/nba_overconfidence_investigation.md §2 and its centered-target
            negative result for context). Only consulted
            when the count-branch chooses ``dist == "ZINB"``. ``"joint"`` is
            byte-identical to pre-P2.B production behavior.
        dist: Distribution-family override (the WS-3 ``meditate --dist`` sweep axis).
            ``"auto"`` (default) honors each cell's stat_meta ``dist`` (else the
            data-driven rule); an explicit forceable family overrides every cell via
            :func:`_resolve_dist`, byte-unchanged from production under ``"auto"``.
        sn_param: SkewNormal parametrization — ``"direct"`` (loc/scale/alpha heads;
            the production default) or ``"centered"`` (mean/sd/gamma1 heads via
            :class:`CenteredSkewNormal`, re-emitting direct params at predict —
            zero serving delta). Arrives resolved: the CLI maps ``"auto"`` to the
            cell's stat_meta before calling. Consulted only on the SkewNormal
            branch and in start-value seeding; persisted in the pickle.
        mean_anchor: ``"plain"`` stores the plain squared-error model
            (``training/plain_baseline.py``) in the pickle, and every decode re-centres the
            served mean on it; ``"none"`` keeps the distributional model's own mean. ``None``
            (default) reads the cell's stat_meta knob (:func:`helpers.config.mean_anchor`); the
            hidden ``meditate --mean-anchor`` flag overrides it for sandbox runs. Outside the
            strategy identity: an anchored pickle signs the same corner as an unanchored one.
        refit: ``"all"`` refits the served booster(s) on every matrix row once the run is done,
            carrying every layer and gate of the 70 % sibling (:mod:`training.refit`);
            ``"none"`` serves the sibling. ``None`` (default) reads the cell's stat_meta knob
            (:func:`helpers.config.refit`); the hidden ``meditate --refit`` flag overrides it
            for sandbox runs. Outside the strategy identity, as ``mean_anchor`` is.
        params_from: A model pickle whose LightGBM params, ``cv`` and ``shape_ceiling`` this
            run reuses instead of searching and re-deriving them, so a canonical run refits the
            booster a holdout-blind sandbox run ranked.
    """
    # style: allow-length  pre-existing research orchestrator (§2.8/§18.9): flag,
    # don't split. Already over the limit before the FBT keyword-only conversion.
    # style: allow-complexity  the per-cell training orchestrator: the Lever-1 candidate-list
    # collapse is one more sequential stage, not nested logic.
    if zinb_mode not in {"joint", "hurdle"}:
        raise ValueError(f"zinb_mode must be 'joint' or 'hurdle', got {zinb_mode!r}")
    # A structural calibration method rides the single-valued ``posthoc`` pool: when that
    # slug names a structural method it selects the group-conditional-CDF stage, and the
    # corrector stages read the same slug as a no-op (mutual exclusivity by construction).
    structural_strategy = (
        posthoc_slug if posthoc_slug in posthoc.STRUCTURAL_STAGE else BASE_STRUCTURAL_STRATEGY
    )

    dist_override = dist
    isolated_run = matrix_input is not None or artifact_output is not None
    pinned = pickle.loads(params_from.read_bytes()) if params_from is not None else None
    progress("book weights")
    init = _step_init_market(
        league,
        market,
        stat_data,
        archive,
        deterministic=deterministic,
        full_rebuild=full_rebuild,
        isolated=isolated_run,
    )
    filedict = init["filedict"]
    # init["dist"] is the existing pickle's family, used only for the pre-selection odds synth
    # below; the authoritative training dist (and the --dist override) is applied at
    # _step_select_distribution, which overwrites this local.
    dist = init["dist"]
    cv = init["cv"]
    filename = init["filename"]

    progress("matrix")
    loaded = _step_load_matrix(
        filename,
        league_start_date,
        stat_data,
        league,
        market,
        deterministic=deterministic,
        force=force,
        need_model=init["need_model"],
        full_rebuild=full_rebuild,
        matrix_output=matrix_output,
        dependency_root=dependency_root,
        dependency_namespace=dependency_namespace or DEPENDENCY_NAMESPACE,
        matrix_input=matrix_input,
    )
    if loaded is None:
        return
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
        return
    with open(training_data_path, "rb") as matrix_stream:
        matrix_hash = hashlib.file_digest(matrix_stream, "sha256").hexdigest()

    progress("distribution")
    splits = _step_build_splits(
        M,
        stat_data,
        market,
        target_normalization,
        structural_strategy,
        holdout_blind=holdout_blind,
    )
    if structural_strategy == TWO_PART_STRATEGY:
        # Routes, thresholds and gate rates come off the original train/full-validation
        # split, so every calibration fold shares them. The positive-map granularity is the
        # one piece the support audit would otherwise re-decide per fold, so a cross-fit run
        # pins it across all of them up front.
        experiment_context = build_two_part_context(
            splits,
            league=league,
            market=market,
            slug=structural_strategy,
        )
        if holdout_blind and experiment_context["status"] == "active":
            experiment_context["pinned_grouping"] = pin_two_part_grouping(
                splits, experiment_context, _calibration_fit_partitions(splits)
            )
    elif structural_strategy in AFFINE_EXPERT_EXPERIMENTS:
        experiment_context = build_affine_expert_context(
            splits,
            league=league,
            slug=structural_strategy,
        )
    else:
        experiment_context = None
    dist_info = _step_select_distribution(
        splits,
        stat_data,
        market,
        league,
        target_normalization,
        zinb_mode,
        deterministic=deterministic,
        isolated=isolated_run,
        dist_training_loss=dist_training_loss,
        stabilization=stabilization,
        dist_override=dist_override,
        sn_param=sn_param,
        pinned=pinned,
    )
    dist = dist_info["dist"]
    cv = dist_info["cv"]
    hist_gate = dist_info["hist_gate"]
    shape_ceiling = dist_info["shape_ceiling"]
    use_hurdle = dist == "ZINB" and zinb_mode == "hurdle"
    refit_all = resolve_refit(
        league,
        market,
        refit,
        use_hurdle=use_hurdle,
        structural_strategy=structural_strategy,
        holdout_blind=holdout_blind,
    )
    strategy_slug = structural_strategy if structural_strategy != BASE_STRUCTURAL_STRATEGY else dist
    selected_spec = get_strategy(strategy_slug)
    runtime_controls = {
        "dist": dist,
        "normalization": target_normalization,
        # Report the loss the dist object was actually built with. The count constructors
        # resolve `auto` against their own "nll" default, which a bare "crps" here
        # contradicted -- every count cell then failed the corner check on a control the
        # spec fixes. Families that leave it unpinned (SkewNormal) keep the "crps" default.
        "dist_training_loss": _resolve_loss_fn(
            selected_spec.fixed_controls.get("dist_training_loss", "crps"), dist_training_loss
        ),
        "sn_param": sn_param,
        "blending_loss_fn": blending,
        "zinb_mode": zinb_mode,
        "count_dispersion_objective": count_dispersion_objective,
        "hpo_selection": hpo_selection,
        "stabilization": stabilization,
        "posthoc": posthoc_slug,
    }
    selected_controls = {
        name: runtime_controls[name]
        for name in (*selected_spec.fixed_controls, *selected_spec.axes)
    }
    cell = CellContext(
        league=league,
        market=market,
        distribution=dist,
        distribution_class=distribution_class(dist),
        data_columns=frozenset(M.columns),
        matrix_sha256=matrix_hash,
    )
    required_capability = CAP_DETERMINISTIC_TRAIN if deterministic else CAP_FULL_HPO
    validate_strategy_selection(
        cell,
        selected_spec,
        selected_controls,
        required_capabilities={required_capability},
    )
    persisted_settings = {
        "dist": dist,
        "target_normalization": target_normalization,
        "dist_training_loss": runtime_controls["dist_training_loss"],
        "sn_param": sn_param,
        "blending": blending,
        "zinb_mode": zinb_mode,
        "count_dispersion_objective": count_dispersion_objective,
        "hpo_selection": hpo_selection,
        "stabilization": stabilization,
        "posthoc": posthoc_slug,
    }
    fixed_mismatches = [
        f"{field}={persisted_settings[field]!r} (requires {expected!r})"
        for field, expected in selected_spec.fixed_persist.items()
        if persisted_settings[field] != expected
    ]
    if fixed_mismatches:
        raise ValueError(
            f"{selected_spec.slug} fixed-control recipe mismatch: {', '.join(fixed_mismatches)}"
        )

    # WS2: fit the book's conditional (var, skew) curves and persist them for the book-only
    # fallback leg; book_skewnormal_shape reads them there only — the served blend stays
    # symmetric per the settling verdict. fit_book_shape's per-line-bin row floor self-filters
    # the synthetic fallback lines, so binning all rows still conditions on real book lines.
    # Double Poisson cells fit the same variance curve for book_count_dispersion, which
    # replaces the marginal-cv variance convention when inverting a quote to a mean.
    _step_persist_book_shape(
        M,
        league,
        market,
        dist,
        deterministic=deterministic,
        isolated=isolated_run,
    )

    model = _step_build_lss_model(
        dist,
        dist_info["dist_obj"],
        splits["X_train"],
        shape_ceiling,
        normalize=dist_info["normalize"],
        offset_mode=dist_info["offset_mode"],
        use_hurdle=use_hurdle,
        sn_param=sn_param,
    )
    dtrain = lgb.Dataset(splits["X_train"], label=splits["y_train_labels"])
    opt_params_in = filedict.get("params")
    penalty = penalty_threshold = None
    # Pinned params already carry the pick of the run that wrote them; there is nothing to rank.
    calibrated_search = hpo_selection == "calibrated" and pinned is None
    if calibrated_search and not use_hurdle and dist != "Mixture":
        # Hurdle skips Optuna entirely (_step_select_hyperparams), so there is nothing to
        # select. Mixture has no per-trial served-KS closure (its params frame doesn't fit
        # either _calibration_penalty branch); calibrated falls back to loss selection.
        penalty = _calibration_penalty(splits, dist_info, blending=blending)
        penalty_threshold = _gate4_pit_ks_threshold(len(splits["y_validation"]))
    elif calibrated_search:
        logger.warning(
            "%s %s: hpo_selection 'calibrated' is inert on the %s path — no HP search "
            "consults it; drop the stat_meta pin or route the cell off this path",
            league,
            market,
            "hurdle" if use_hurdle else "Mixture",
        )
    progress("hyperparameter search")
    opt_params, _ = _step_select_hyperparams(
        splits["X_train"],
        dist,
        model,
        opt_params_in,
        dtrain,
        use_hurdle=use_hurdle,
        deterministic=deterministic,
        calibration_penalty=penalty,
        penalty_threshold=penalty_threshold,
        pinned=pinned,
    )
    if isinstance(opt_params, list):
        picked = _pick_calibrated_candidate(
            opt_params, penalty_threshold, min(len(splits["X_train"]), _OOF_KS_MAX_ROWS)
        )
        opt_params = {k: v for k, v in picked.items() if k not in ("cv_loss", "pit_ks")}
    # One recipe for every booster the cell fits: the sibling, its affine experts, its refit.
    fit_settings = {
        "use_hurdle": use_hurdle,
        "normalize": dist_info["normalize"],
        "offset_mode": dist_info["offset_mode"],
        "shape_ceiling": shape_ceiling,
        "deterministic": deterministic,
        "sn_param": sn_param,
    }
    progress("fit")
    model = _step_fit_model(
        dist,
        dist_info["dist_obj"],
        splits["X_train"],
        splits["y_train_labels"],
        opt_params,
        **fit_settings,
    )
    expert_models: dict[int, object] = {}
    if structural_strategy in AFFINE_EXPERT_EXPERIMENTS:
        expert_models, experiment_context = _step_fit_affine_experts(
            experiment_context,
            dist=dist,
            dist_obj=dist_info["dist_obj"],
            splits=splits,
            opt_params=opt_params,
            **fit_settings,
        )

    progress("calibrate")
    preds = _step_predict_splits(
        model,
        dist,
        splits,
        normalize=dist_info["normalize"],
        offset_mode=dist_info["offset_mode"],
        sn_param=sn_param,
        expert_models=(expert_models if structural_strategy in AFFINE_EXPERT_EXPERIMENTS else None),
        structural_context=(
            experiment_context if structural_strategy in AFFINE_EXPERT_EXPERIMENTS else None
        ),
    )
    if structural_strategy in AFFINE_EXPERT_EXPERIMENTS:
        experiment_context = preds["structural_context"]
    # After _step_predict_splits: its in-place index sort orders the plain fit's same-date rows.
    plain = fit_plain_baseline(splits, M["Date"], LGB_DETERMINISM if deterministic else {})
    anchored = (mean_anchor or cell_mean_anchor(league, market)) == PLAIN_MEAN_ANCHOR
    anchor = plain.booster if anchored else None
    pull = cell_book_pull(league, market)
    calibrate = _step_crossfit_calibrate_and_serve if holdout_blind else _step_calibrate_and_serve
    served = calibrate(
        splits,
        preds,
        dist_info,
        dist=dist,
        cv=cv,
        hist_gate=hist_gate,
        shape_ceiling=shape_ceiling,
        step=step,
        blending=blending,
        count_dispersion_objective=count_dispersion_objective,
        posthoc_slug=posthoc_slug,
        structural_strategy=structural_strategy,
        experiment_context=experiment_context,
        mean_anchor=anchor,
        book_pull=pull,
    )
    prob_params = served["prob_params"]
    decoded = served["decoded"]
    fused = served["fused"]
    calibrated = served["calibrated"]
    y_proba_no_filt = served["y_proba_no_filt"]
    T_opt = served["T_opt"]
    val_calibrated = served["val_calibrated"]
    model_calib = served["model_calib"]
    y_class_val = served["y_class_val"]
    posthoc_blob = served["posthoc_blob"]
    y_proba_filt = served["y_proba_filt"]
    y_proba_raw = served["y_proba_raw"]

    val_book_proba = splits["B_validation"]["Odds"].to_numpy(dtype=float)
    authentic_val = _split_quote_authenticity_mask(splits, "validation")
    if fused["model_weight"] == 1.0:
        # The evidence floor refused the blend fit (a fit never returns 1.0; the cap is
        # calibration._MODEL_WEIGHT_MAX), so the same rows have no book evidence to score
        # skill or Kelly shrinkage against either.
        authentic_val = np.zeros_like(authentic_val)
    skill = _step_compute_skill_metrics(
        val_calibrated[authentic_val],
        y_class_val[authentic_val],
        val_book_proba[authentic_val],
        league,
        market,
    )
    y_class = over_label(splits["y_test"]["Result"], splits["B_test"]["Line"])

    mode_stats = _step_compute_mode_stats(y_proba_raw, y_proba_no_filt, y_proba_filt, y_class)
    served_weighted_mean = fused["weighted_mean"]
    diag = _step_compute_diagnostics(
        splits,
        prob_params,
        served_weighted_mean,
        y_proba_no_filt,
        y_class,
        fused["gate_blend_test"],
        dist,
        cv,
        dist_info["denom_col"],
        dist_info["target_normalization"],
        dist_info["player_stats"],
        step,
    )

    # A refit's predictions on held-out rows are in-sample, so every layer, gate and diagnostic
    # above, and the dump and SHAP pass below, stay on the sibling: only the pickle serves it.
    served_model, served_anchor, refit_record = model, anchor, {}
    if refit_all:
        progress("refit")
        served_model = _step_fit_model(
            dist,
            dist_info["dist_obj"],
            *lss_refit_rows(splits, dist_info),
            opt_params,
            **fit_settings,
        )
        served_anchor, refit_record = finish_refit(
            splits,
            M["Date"],
            sibling=model,
            refit_model=served_model,
            anchor=anchor,
            determinism=LGB_DETERMINISM if deterministic else {},
        )
    filedict = _build_filedict(
        model=served_model,
        step=step,
        mode_stats=mode_stats,
        skill=skill,
        diag=diag,
        c_opt=calibrated["c_opt"],
        skew_cal=calibrated["skew_cal"],
        shape_ceiling=shape_ceiling,
        marginal_shape=dist_info["marginal_shape"],
        opt_params=opt_params,
        dist=dist,
        cv=cv,
        y=splits["y"],
        T_opt=T_opt,
        model_weight=fused["model_weight"],
        model_calib=model_calib,
        hist_gate=hist_gate,
        normalize=dist_info["normalize"],
        strategy=dist_info["target_normalization"],
        global_mean=dist_info["global_mean"],
        denom_col=dist_info["denom_col"],
        target_normalization=target_normalization,
        posthoc_slug=posthoc_slug,
        posthoc_blob=posthoc_blob,
        pit_recal_blob=calibrated.get("pit_recal_blob"),
        zinb_mode=zinb_mode,
        sn_param=sn_param,
        X=splits["X"],
        league=league,
        market=market,
        matrix_hash=matrix_hash,
        selected_controls=selected_controls,
        structural_strategy=structural_strategy,
        algorithm_payload=calibrated.get("structural_calibration_blob"),
        expert_models=(expert_models if structural_strategy in AFFINE_EXPERT_EXPERIMENTS else None),
        mean_anchor=served_anchor,
        book_pull=pull,
    )
    filedict.update(refit_record)
    if dependency_namespace is not None:
        filedict["dependency_identity"] = {
            "namespace": dependency_namespace,
            "schema_version": 1,
            "league": league,
            "market": market,
            "training_cutoff": pd.to_datetime(M["Date"]).max().date().isoformat(),
            "matrix_sha256": matrix_hash,
        }
    # Zero-adjusted families keep the gate out of EV; reapplied, EV is the model's own mean of
    # the zero-inclusive outcome, the scale the plain regression predicts on.
    filedict["diagnostics"].update(
        plain_diagnostics(
            splits, plain, _zero_inflated_outcome_mean(decoded["ev"], dist, decoded["gate_test"])
        )
    )

    progress("persist")
    _step_persist_artifacts(
        filedict=filedict,
        splits=splits,
        prob_params=prob_params,
        decoded=decoded,
        weighted_mean=served_weighted_mean,
        plain_mean=plain.predictions,
        y_proba_filt=y_proba_filt,
        y_proba_raw=y_proba_raw,
        dist=dist,
        hist_gate=hist_gate,
        filename=filename,
        deterministic=deterministic,
        target_normalization=target_normalization,
        zinb_mode=zinb_mode,
        sn_scale_test=calibrated["sn_sigma_blend_test"],
        sn_skew_test=calibrated["sn_alpha_blend_test"],
        mix_test=calibrated["mix_blend_test"],
        r_test=calibrated["r_test"],
        gate_blend_test=fused["gate_blend_test"],
        phi_test=calibrated["phi_test"],
        global_mean=dist_info["global_mean"],
        denom_col=dist_info["denom_col"],
        structural_rows=served["structural_rows"],
        structural_strategy=structural_strategy,
        artifact_output=artifact_output,
    )

    # Drift-monitoring SHAP: write per-cell |SHAP| + corr columns to the
    # training/feature_importances.csv + feature_correlations.csv. After the
    # 2026-05-27 no-filter rewire these CSVs are no longer used for selection;
    # they survive purely so the dashboard can show importance drift over time.
    # Skip in deterministic mode (artifacts must not leak from eval runs) and
    # skip hurdle (HurdleZINB has two separate boosters; SHAP would need a
    # custom path — defer to a follow-up if hurdle drift becomes interesting).
    if not deterministic and artifact_output is None and not use_hurdle:
        progress("shap")
        test_df = splits["X_test"].copy()
        test_df["Result"] = splits["y_test"]["Result"].to_numpy()
        compute_market_importance(league, market, model, test_df)

    del filedict
    del model
