"""Unified group-conditional CDF calibration family.

One staged engine backs both structural calibrators. Each runs its own stages:
affine mean correction (affine), the per-role logit boundary with RB residual
(two-part), then for both a per-group endpoint-preserving isotonic map and a
line-only temperature plus book/model pool. Group codes are discovered from data
and persisted as the map keys.
"""

# Public typed adapters intentionally mirror the internal fit contracts.
# pylint: disable=duplicate-code

from __future__ import annotations

import numpy as np

from sportstradamus.training.group_conditional_cdf._apply import (
    affine_cdf_endpoints,
    affine_randomized_pit,
    apply_affine_groupcdf,
    apply_two_part_cdf,
    apply_two_part_line,
    deserialize_affine_calibration,
    deserialize_two_part_calibration,
    serialize_affine_calibration,
    serialize_two_part_calibration,
    two_part_cdf_endpoints,
    two_part_randomized_pit,
)
from sportstradamus.training.group_conditional_cdf._contracts import (
    AFFINE_POSITION_CODES,
    AFFINE_SCHEMA_VERSION,
    LEGACY_AFFINE_SCHEMA_VERSION,
    MARGINAL_MEAN_FLOOR,
    PLAYER_CV_FOLDS,
    ROLE_VALUES,
    TWO_PART_POSITION_CODES,
    TWO_PART_SCHEMA_VERSION,
    AffineCalibrationBlob,
    AffineCalibrationFit,
    AffineCalibrationOutput,
    AffineMeanBlob,
    AffinePredictive,
    EndpointMapBlob,
    GroupCdfBlob,
    TwoPartCalibrationBlob,
    TwoPartCalibrationFit,
    TwoPartLineOutput,
)
from sportstradamus.training.group_conditional_cdf._fit_affine import fit_affine
from sportstradamus.training.group_conditional_cdf._fit_two_part import fit_two_part
from sportstradamus.training.group_conditional_cdf._line_head import fit_temperature_two_part
from sportstradamus.training.group_conditional_cdf._maps import ks_supremum


def fit_two_part_groupcdf(
    result_cdf_upper: np.ndarray,
    result_cdf_lower: np.ndarray,
    zero_cdf: np.ndarray,
    line_cdf_low: np.ndarray,
    line_cdf_high: np.ndarray,
    result: np.ndarray,
    over_result: np.ndarray,
    book_over: np.ndarray,
    authentic: np.ndarray,
    player: np.ndarray,
    role: np.ndarray,
    position: np.ndarray,
    *,
    residual_positions: tuple[int, ...] = (),
    grouping: str = "role_by_position",
) -> TwoPartCalibrationFit:
    """Fit v3 by nested five-fold Player CV on the validation split.

    Line settlement is endpoint-first: callers provide the raw CDF at
    ``ceil(line - 1)`` and ``floor(line + 1)``. Temperature is fit in each outer
    training fold on their raw arithmetic settlement, then applied only after
    both endpoints have been mapped. Only explicitly authentic book quotes use
    the fixed 80/20 pool; every other row remains model-only.

    ``residual_positions`` names the roster codes sharing the boundary residual
    (empty ⇒ none); the fit persists it in the blob so serving iterates the same set.
    """
    return fit_two_part(
        result_cdf_upper,
        result_cdf_lower,
        zero_cdf,
        line_cdf_low,
        line_cdf_high,
        result,
        over_result,
        book_over,
        authentic,
        player,
        role,
        position,
        residual_positions=residual_positions,
        grouping=grouping,
    )


def fit_affine_groupcdf(
    predictive: AffinePredictive,
    result: np.ndarray,
    line: np.ndarray,
    book_over: np.ndarray,
    authentic: np.ndarray,
    position: np.ndarray,
    player: np.ndarray,
    *,
    expected_codes: tuple[int, ...],
) -> AffineCalibrationFit:
    """Fit the affine candidate by nested five-fold Player CV, then all validation rows.

    Outer folds generate honest mean, line-probability, and randomized-PIT arrays
    for the six-gate scorecard. Within each outer training partition, a second
    Player-grouped CV selects QB and RB map shrinkage. The affine fit, map,
    temperature, and pool weight never inspect the outer held-out players.
    """
    return fit_affine(
        predictive, result, line, book_over, authentic, position, player, expected_codes
    )


__all__ = (
    "AFFINE_POSITION_CODES",
    "AFFINE_SCHEMA_VERSION",
    "LEGACY_AFFINE_SCHEMA_VERSION",
    "MARGINAL_MEAN_FLOOR",
    "PLAYER_CV_FOLDS",
    "ROLE_VALUES",
    "TWO_PART_POSITION_CODES",
    "TWO_PART_SCHEMA_VERSION",
    "AffineCalibrationBlob",
    "AffineCalibrationFit",
    "AffineCalibrationOutput",
    "AffineMeanBlob",
    "AffinePredictive",
    "EndpointMapBlob",
    "GroupCdfBlob",
    "TwoPartCalibrationBlob",
    "TwoPartCalibrationFit",
    "TwoPartLineOutput",
    "affine_cdf_endpoints",
    "affine_randomized_pit",
    "apply_affine_groupcdf",
    "apply_two_part_cdf",
    "apply_two_part_line",
    "deserialize_affine_calibration",
    "deserialize_two_part_calibration",
    "fit_affine_groupcdf",
    "fit_temperature_two_part",
    "fit_two_part_groupcdf",
    "ks_supremum",
    "serialize_affine_calibration",
    "serialize_two_part_calibration",
    "two_part_cdf_endpoints",
    "two_part_randomized_pit",
)
