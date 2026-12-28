"""Cross-fitted calibration for a holdout-blind fit: player folds, fold views and the stitch."""

import numpy as np
import pandas as pd

from sportstradamus.training.calibration_chain import _step_calibrate_and_serve
from sportstradamus.training.group_conditional_cdf._pipeline_steps_shared import (
    STRUCTURAL_ROW_FIELDS,
)

# Cross-fit folds for the holdout-blind search objective. Folds are player-disjoint:
# the ship gates bootstrap player-clustered, so a row-random fold would leak exactly
# the within-player correlation the gate corrects for. 5 matches posthoc's
# _PIT_RECAL_CV_FOLDS, so the PIT map's own inner cross-fit sees a familiar fold size.
_CALIBRATION_FOLDS: int = 5


# Split frames that rotate between the fit and apply roles when cross-fitting; each
# names a `{stem}_validation` / `{stem}_test` pair in the splits dict.
_ROTATED_SPLIT_STEMS: tuple[str, ...] = (
    "X",
    "y",
    "B",
    "players",
    "dates",
    "archived",
    "odds_synthetic",
    "quote_authenticity",
)


def _crossfit_structural_rows(
    per_fold: list[dict], order: pd.Index, target: pd.Index
) -> dict[str, pd.Series | None]:
    """Stitch each fold's structural rows back into the caller's row order.

    A field either has a fold-specific value everywhere or nowhere: a calibrator that
    collapsed on one fold and not another would leave the frame half-warped, which reads as
    a scored artifact rather than the failure it is.
    """
    rows: dict[str, pd.Series | None] = {}
    for field in STRUCTURAL_ROW_FIELDS:
        parts = [fold["structural_rows"][field] for fold in per_fold]
        if any(part is None for part in parts) and any(part is not None for part in parts):
            raise ValueError(f"cross-fit structural {field} collapsed on at least one fold")
        rows[field] = _concat_folds(parts, order, target)
    return rows


def _calibration_folds(splits: dict) -> pd.Series:
    """Player-disjoint cross-fit fold id for every validation row.

    Hashing the player (not the row) keeps a player's games together, and reuses
    ``_step_build_splits``' own ``hash_pandas_object`` idiom so a player keeps its
    fold as the matrix grows. Team-level markets carry no ``Player`` and fall back
    to the date, which is the finest identity those cells have.
    """
    key = splits["players_validation"]
    if key is None:
        key = splits["dates_validation"]
    digest = pd.util.hash_pandas_object(key, index=False).to_numpy(dtype=np.uint64)
    return pd.Series(digest % _CALIBRATION_FOLDS, index=key.index)


def _calibration_fit_partitions(splits: dict) -> list[pd.Index]:
    """Every row set a cross-fit run fits a calibrator on: the whole frame, then each fold's rest."""
    folds = _calibration_folds(splits)
    return [folds.index, *(folds.index[folds.ne(fold)] for fold in sorted(folds.unique()))]


def _fold_splits_view(splits: dict, fit_index, apply_index) -> dict:
    """Re-point a holdout-blind splits dict at one fold: validation fits, test applies.

    Only the validation-sourced frames move. ``X_train``/``y_train_labels`` pass
    through untouched, which is the whole point — the GBDT is never refit per fold.
    """
    view = dict(splits)
    for stem in _ROTATED_SPLIT_STEMS:
        source = splits[f"{stem}_validation"]
        view[f"{stem}_validation"] = None if source is None else source.loc[fit_index]
        view[f"{stem}_test"] = None if source is None else source.loc[apply_index]
    return view


def _concat_folds(parts: list, order: pd.Index, target: pd.Index):
    """Stitch per-fold apply-row payloads back into the caller's original row order.

    A decoded mixture rides as a ``{w1, loc1, scale1, loc2, scale2}`` dict of per-row arrays
    rather than one array, so dicts merge per key.
    """
    if parts[0] is None:
        return None
    if isinstance(parts[0], (pd.DataFrame, pd.Series)):
        return pd.concat(parts).reindex(target)
    if isinstance(parts[0], dict):
        return {
            key: _concat_folds([part[key] for part in parts], order, target) for key in parts[0]
        }
    stacked = np.concatenate([np.asarray(part) for part in parts])
    return stacked[order.get_indexer(target)]


def _step_crossfit_calibrate_and_serve(
    splits: dict, preds: dict, dist_info: dict, **kwargs
) -> dict:
    """Out-of-fold calibration over the whole validation frame.

    Each fold fits the calibration chain on the other folds and applies it to its own
    rows, so no served value was calibrated on the row it scores. The GBDT is untouched:
    every fold reuses the same validation predictions. A final unrotated pass supplies
    the pickle's own constants, which are reported context rather than scored values.

    Returns the same keys as :func:`_step_calibrate_and_serve`, in the caller's row order.
    """
    folds = _calibration_folds(splits)
    target = splits["X_test"].index
    validation_params = preds["prob_params_validation"]
    per_fold: list[dict] = []
    applied: list[pd.Index] = []
    for fold in sorted(folds.unique()):
        apply_index = folds.index[folds.eq(fold)]
        fit_index = folds.index[folds.ne(fold)]
        fold_preds = {
            "prob_params": validation_params.loc[apply_index],
            "prob_params_validation": validation_params.loc[fit_index],
        }
        per_fold.append(
            _step_calibrate_and_serve(
                _fold_splits_view(splits, fit_index, apply_index), fold_preds, dist_info, **kwargs
            )
        )
        applied.append(apply_index)

    order = applied[0].append(applied[1:]) if len(applied) > 1 else applied[0]
    whole = _step_calibrate_and_serve(
        _fold_splits_view(splits, folds.index, folds.index),
        {"prob_params": validation_params, "prob_params_validation": validation_params},
        dist_info,
        **kwargs,
    )
    served = dict(whole)
    for key in ("prob_params", "y_proba_filt", "y_proba_raw", "y_proba_no_filt"):
        served[key] = _concat_folds([fold[key] for fold in per_fold], order, target)
    served["decoded"] = {
        **whole["decoded"],
        **{
            key: _concat_folds([fold["decoded"][key] for fold in per_fold], order, target)
            for key in ("ev", "sn_sigma_test", "sn_alpha_test", "gate_test", "r", "phi")
        },
    }
    served["fused"] = {
        **whole["fused"],
        "weighted_mean": _concat_folds(
            [fold["fused"]["weighted_mean"] for fold in per_fold], order, target
        ),
        "gate_blend_test": _concat_folds(
            [fold["fused"]["gate_blend_test"] for fold in per_fold], order, target
        ),
    }
    served["calibrated"] = {
        **whole["calibrated"],
        **{
            key: _concat_folds([fold["calibrated"][key] for fold in per_fold], order, target)
            for key in (
                "sn_sigma_blend_test",
                "sn_alpha_blend_test",
                "mix_blend_test",
                "r_test",
                "phi_test",
            )
        },
    }
    # The served rows ARE the validation rows here, so the out-of-fold probabilities
    # are also the honest validation-side numbers the skill metrics should report.
    served["val_calibrated"] = served["y_proba_filt"][:, 1]
    # Every fit-dependent structural value the CSV shows becomes each row's own fold value —
    # the PIT warp Gate 4 re-derives, the two-part calibration map, the pre-pool probability.
    # The whole-fit blobs still ride the pickle as its constants, but scoring a row against
    # state fitted on it is the leak this mode removes.
    served["structural_rows"] = _crossfit_structural_rows(per_fold, order, target)
    return served
