"""The calibration chain a fit runs after predicting: decode, fuse, correct, calibrate, serve."""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from sportstradamus.helpers import apply_book_pull, apply_temperature
from sportstradamus.training import posthoc
from sportstradamus.training.book_evidence import _authentic_book_over, _blend_fit_clusters
from sportstradamus.training.decode import _shift_mixture, _step_decode_predictions
from sportstradamus.training.dispersion import _step_calibrate_dispersion
from sportstradamus.training.fusion import _step_fuse_predictions
from sportstradamus.training.group_conditional_cdf import (
    AffineCalibrationFit,
    AffinePredictive,
    TwoPartCalibrationFit,
    affine_cdf_endpoints,
)
from sportstradamus.training.group_conditional_cdf._pipeline_steps_affine import (
    _step_apply_affine_groupcdf_candidate,
)
from sportstradamus.training.group_conditional_cdf._pipeline_steps_shared import (
    STRUCTURAL_ROW_FIELDS,
)
from sportstradamus.training.group_conditional_cdf._pipeline_steps_two_part import (
    _step_apply_two_part_groupcdf_candidate,
)
from sportstradamus.training.labels import over_label
from sportstradamus.training.line_probabilities import (
    _build_y_proba_raw,
    _step_calibrate_temperature,
    _step_compute_test_probabilities,
)
from sportstradamus.training.structural_strategies import AFFINE_STRATEGY, TWO_PART_STRATEGY


def _step_correct_fused_mean(
    fused: dict, splits: dict, dist: str, posthoc_slug: str
) -> dict | None:
    """Fit the mean-stage corrector on the FUSED validation mean and apply it to both splits.

    A logarithmic opinion pool is not mean-preserving: it multiplies whatever mean
    calibration its legs carry by ``rho^(1-w)``, so a corrector fitted before fusion is
    discarded by the pool. Ranjan & Gneiting (2010, doi:10.1111/j.1467-9868.2009.00726.x)
    Thm 1 is the general statement — recalibrate the combination, not the components. The
    corrected object is the mean the gates score, so the fit target and the gate target
    agree on a zero-inflated family. Runs before the dispersion fit, which reads the
    corrected mean, and therefore before the temperature fit below it.

    Every mean-dependent served parameter is re-derived downstream from
    ``weighted_mean`` — ``NB_P``, ``DP_MU`` and ``SN_Loc`` in
    :func:`_stage_family_shape_columns`, ``beta`` in :func:`_calibrate_count_dispersion`
    — so only Mixture, whose components carry the location, needs re-encoding here.

    Returns the fitted corrector for the pickle, or ``None`` when the cell has no
    mean-stage slug.
    """
    if posthoc_slug not in posthoc.MEAN_STAGE:
        return None
    gate_val, gate_test = fused["gate_blend_val"], fused["gate_blend_test"]
    blob = posthoc.fit_posthoc(
        posthoc_slug,
        posthoc.served_mean(fused["weighted_mean_val"], gate_val),
        splits["y_validation"]["Result"].to_numpy(dtype=float),
    )
    corrected_test = posthoc.correct_fused_mean(
        posthoc_slug, blob, fused["weighted_mean"], gate_test
    )
    corrected_val = posthoc.correct_fused_mean(
        posthoc_slug, blob, fused["weighted_mean_val"], gate_val
    )
    if dist == "Mixture":
        fused["mix_blend_test"] = _shift_mixture(
            fused["mix_blend_test"], corrected_test - fused["weighted_mean"]
        )
        fused["mix_blend_val"] = _shift_mixture(
            fused["mix_blend_val"], corrected_val - fused["weighted_mean_val"]
        )
    fused["weighted_mean"] = corrected_test
    fused["weighted_mean_val"] = corrected_val
    return blob


def _structural_gate_inputs(
    structural_strategy: str,
    *,
    calibrated: dict,
    fused: dict,
    splits: dict,
    decoded: dict,
    dist: str,
    step,
    experiment_context,
    posthoc_slug: str,
    mean_posthoc_blob,
    book_pull: float | None,
) -> dict:
    """Return the unified gate-input tuple for the standard and structural paths.

    The structural candidates carry their own already-pooled probabilities, so
    they bypass ``_step_calibrate_temperature`` and the prob-stage post-hoc; the
    standard path fits temperature and layers the post-hoc corrector, then pulls the
    test over-probability toward the book by the cell's ``book_pull`` share on rows
    with an authentic sportsbook quote, as serving does. Both yield the same keys the
    downstream scorecard consumes.
    """
    if structural_strategy == TWO_PART_STRATEGY:
        calibrated, _ = _step_apply_two_part_groupcdf_candidate(
            calibrated, fused, splits, experiment_context
        )
        receiving_fit: TwoPartCalibrationFit = calibrated["receiving_candidate_fit"]
        receiving_test = calibrated["receiving_candidate_test"]
        y_proba_no_filt = np.column_stack(
            (receiving_test.mapped_under, 1.0 - receiving_test.mapped_under)
        )
        T_opt = float(receiving_fit.blob["temperature"])
        val_calibrated = receiving_fit.oof_pooled_over
        posthoc_blob = None
        test_calibrated_over = receiving_test.pooled_over
    elif structural_strategy == AFFINE_STRATEGY:
        calibrated, experiment_context = _step_apply_affine_groupcdf_candidate(
            calibrated, fused, splits, experiment_context
        )
        rushing_fit: AffineCalibrationFit = calibrated["rushing_candidate_fit"]
        rushing_test = calibrated["rushing_candidate_test"]
        test_positions = (
            experiment_context["positions"]["test"]
            .reindex(splits["X_test"].index)
            .to_numpy(dtype=float)
        )
        base_predictive: AffinePredictive = calibrated["rushing_candidate_test_base"]
        _, test_mapped_under = affine_cdf_endpoints(
            rushing_fit.blob,
            base_predictive,
            splits["B_test"]["Line"].to_numpy(dtype=float),
            test_positions,
        )
        y_proba_no_filt = np.column_stack((test_mapped_under, 1.0 - test_mapped_under))
        T_opt = float(rushing_fit.blob["temperature"])
        val_calibrated = rushing_fit.oof_pooled_over
        posthoc_blob = None
        test_calibrated_over = rushing_test.pooled_over
    else:
        y_proba_no_filt = _step_compute_test_probabilities(
            fused, calibrated, splits, decoded, dist, step
        )
        T_opt, val_calibrated, model_calib, y_class_val = _step_calibrate_temperature(
            fused, calibrated, splits, decoded, dist, step
        )
        posthoc_blob = mean_posthoc_blob  # None unless the slug is a MEAN_STAGE corrector
        if posthoc_slug in posthoc.PROB_STAGE:
            posthoc_blob = posthoc.fit_posthoc(
                posthoc_slug,
                val_calibrated,
                y_class_val,
                clusters=_blend_fit_clusters(splits, np.ones(len(y_class_val), dtype=bool)),
                book=_authentic_book_over(splits, "validation"),
            )
            val_calibrated = posthoc.apply_posthoc(posthoc_slug, posthoc_blob, val_calibrated)
        test_calibrated_over = apply_temperature(y_proba_no_filt[:, 1], T_opt)
        if posthoc_slug in posthoc.PROB_STAGE:
            test_calibrated_over = posthoc.apply_posthoc(
                posthoc_slug, posthoc_blob, test_calibrated_over
            )
        if book_pull is not None:
            book = _authentic_book_over(splits, "test")
            test_calibrated_over = apply_book_pull(test_calibrated_over, book, book_pull)
        return {
            "calibrated": calibrated,
            "y_proba_no_filt": y_proba_no_filt,
            "T_opt": T_opt,
            "val_calibrated": val_calibrated,
            "model_calib": model_calib,
            "y_class_val": y_class_val,
            "posthoc_blob": posthoc_blob,
            "test_calibrated_over": test_calibrated_over,
        }
    y_class_val = over_label(splits["y_validation"]["Result"], splits["B_validation"]["Line"])
    model_calib = 1.0 - float(np.mean((val_calibrated - y_class_val) ** 2))
    return {
        "calibrated": calibrated,
        "y_proba_no_filt": y_proba_no_filt,
        "T_opt": T_opt,
        "val_calibrated": val_calibrated,
        "model_calib": model_calib,
        "y_class_val": y_class_val,
        "posthoc_blob": posthoc_blob,
        "test_calibrated_over": test_calibrated_over,
    }


def _structural_rows(
    structural_strategy: str, calibrated: dict, index: pd.Index
) -> dict[str, pd.Series | None]:
    """Every fit-dependent served value the CSV carries per row, as row-indexed Series.

    One shape for all three paths — base, two-part, affine — so the cross-fit stitcher does
    not have to know which method produced them; a field the active method never fits is
    ``None``. The values are what the persisted CSV must show *per row*, which under
    cross-fitting differs from the whole-fit constants the pickle keeps.
    """
    routes = calibrated.get("structural_routes")
    rows: dict[str, pd.Series | None] = dict.fromkeys(STRUCTURAL_ROW_FIELDS)
    rows["test_route"] = None if routes is None else routes["test"].reindex(index)
    if structural_strategy == TWO_PART_STRATEGY:
        test_output = calibrated["receiving_candidate_test"]
        rows["prepool_over"] = pd.Series(test_output.candidate_over, index=index)
        rows["two_part_calibration_by_row"] = pd.Series(
            calibrated["receiving_candidate_calibration_payload"], index=index
        )
        rows["two_part_f0"] = pd.Series(calibrated["receiving_candidate_test_f0"], index=index)
        rows["two_part_role"] = calibrated["receiving_candidate_test_role"]
        rows["two_part_position"] = calibrated["receiving_candidate_test_position"]
        return rows
    if structural_strategy == AFFINE_STRATEGY:
        rows["prepool_over"] = pd.Series(
            calibrated["rushing_candidate_test"].candidate_over, index=index
        )
        rows["pit_recal_by_row"] = calibrated["structural_pit_maps"]
        return rows
    blob = calibrated.get("pit_recal_blob")
    if blob is not None:
        rows["pit_recal_by_row"] = pd.Series(json.dumps(blob), index=index)
    return rows


def _step_calibrate_and_serve(
    splits: dict,
    preds: dict,
    dist_info: dict,
    *,
    dist: str,
    cv: float,
    hist_gate: float,
    shape_ceiling,
    step,
    blending: str,
    count_dispersion_objective: str,
    posthoc_slug: str,
    structural_strategy: str,
    experiment_context,
    mean_anchor: lgb.Booster | None,
    book_pull: float | None,
) -> dict:
    """Decode, correct, fuse and calibrate one model's predictions into served values.

    Every calibrator in this chain — the blend weight, the mean-stage corrector, the
    dispersion/skew scalars, the PIT recalibration map, the temperature, and the
    prob-stage corrector — is fit on ``splits["*_validation"]`` and applied to
    ``splits["*_test"]``, in that order: the mean corrector sits on the fused side of
    the pool, so the dispersion and temperature fits both see the corrected mean.
    The ``book_pull`` share is the cell's committed knob, never fit: it moves only the
    served test over-probability, after the prob-stage corrector.
    Nothing here refits the GBDT: the model's predictions arrive ready in ``preds``.
    That is what lets :func:`_step_crossfit_calibrate_and_serve` rotate the two frames
    over folds of a single split and pay only this chain.
    """
    prob_params = preds["prob_params"]
    decoded = _step_decode_predictions(
        prob_params,
        preds["prob_params_validation"],
        splits["X_test"],
        splits["X_validation"],
        dist,
        dist_info["target_normalization"],
        dist_info["global_mean"],
        dist_info["denom_col"],
        hist_gate,
        mean_anchor,
    )
    fused = _step_fuse_predictions(decoded, splits, dist, cv, hist_gate, blending=blending)
    mean_posthoc_blob = _step_correct_fused_mean(fused, splits, dist, posthoc_slug)
    calibrated = _step_calibrate_dispersion(
        decoded,
        fused,
        splits,
        dist,
        cv,
        hist_gate,
        shape_ceiling,
        fused["model_weight"],
        count_dispersion_objective=count_dispersion_objective,
        posthoc_slug=posthoc_slug,
    )
    gate_inputs = _structural_gate_inputs(
        structural_strategy,
        calibrated=calibrated,
        fused=fused,
        splits=splits,
        decoded=decoded,
        dist=dist,
        step=step,
        experiment_context=experiment_context,
        posthoc_slug=posthoc_slug,
        mean_posthoc_blob=mean_posthoc_blob,
        book_pull=book_pull,
    )
    test_calibrated_over = gate_inputs["test_calibrated_over"]
    return {
        "prob_params": prob_params,
        "decoded": decoded,
        "fused": fused,
        "structural_rows": _structural_rows(
            structural_strategy, gate_inputs["calibrated"], splits["X_test"].index
        ),
        "calibrated": gate_inputs["calibrated"],
        "y_proba_no_filt": gate_inputs["y_proba_no_filt"],
        "T_opt": gate_inputs["T_opt"],
        "val_calibrated": gate_inputs["val_calibrated"],
        "model_calib": gate_inputs["model_calib"],
        "y_class_val": gate_inputs["y_class_val"],
        "posthoc_blob": gate_inputs["posthoc_blob"],
        "y_proba_filt": np.array([1 - test_calibrated_over, test_calibrated_over]).transpose(),
        "y_proba_raw": _build_y_proba_raw(splits["B_test"], decoded, dist, step),
    }
