"""Split a market's matrix into train, validation and test frames."""

import numpy as np
import pandas as pd

from sportstradamus.training import baselines
from sportstradamus.training.model_strategy import BASE_STRUCTURAL_STRATEGY
from sportstradamus.training.role_specs import role_spec_for
from sportstradamus.training.structural_strategies import TWO_PART_STRATEGY

# Temporal train/test split fraction: earliest 70% of the matrix goes to
# training, latest 30% is held out for evaluation.  Temporal ordering (not
# random split) prevents look-ahead leakage of player form.
_TRAIN_FRACTION: float = 0.7

# Half of the uint64 identity-hash space goes to structural calibration. Unlike
# a positional RNG split, shared Player/Date rows keep their role as matrices grow.
_VALIDATION_HASH_THRESHOLD: int = 1 << 63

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
