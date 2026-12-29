"""The receiving-yards v3 two-part calibrator's fits and its pipeline step on tie rows.

Moved out of the golden gate: each runs a nested player-CV fit (seconds apiece) for a
candidate no shipped cell serves. ``tests/golden/test_two_part_groupcdf.py`` keeps its
transform, line application, blob round trip and support audit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import skewnorm

from sportstradamus.helpers import skewnormal_loc_from_mean
from sportstradamus.helpers.integer_distribution import RANDOMIZED_PIT_DRAWS
from sportstradamus.training import group_conditional_cdf as receiving
from sportstradamus.training.group_conditional_cdf import pipeline_steps_two_part
from sportstradamus.training.group_conditional_cdf.pipeline_steps_two_part import (
    pin_two_part_grouping,
    step_apply_two_part_groupcdf_candidate,
)
from sportstradamus.training.group_conditional_cdf.pipeline_steps_two_part_support import (
    two_part_nested_support_audit,
)


def _synthetic_validation():
    n_players, rows_per_player = 60, 30
    player = np.repeat(np.arange(n_players), rows_per_player)
    within = np.tile(np.arange(rows_per_player), n_players)
    n_rows = len(player)
    role = np.where(within < rows_per_player // 2, "low", "high")
    position = np.take(np.array([2, 3, 4]), (player + within) % 3)
    zero_cdf = np.full(n_rows, 0.2)

    role_rank = within % 15
    nonpositive = role_rank < 3
    result = np.where(nonpositive, 0.0, role_rank - 2.0)
    positive_quantile = np.clip((role_rank - 2.5) / 12.0, 0.01, 0.99)
    result_upper = np.where(
        nonpositive,
        zero_cdf,
        zero_cdf + (1.0 - zero_cdf) * positive_quantile,
    )
    result_lower = np.where(nonpositive, 0.0, result_upper)

    high_candidate = within % 2 == 0
    line_low = np.where(high_candidate, 0.15, 0.7)
    line_high = line_low + 0.1
    book_over = np.where(high_candidate, 0.65, 0.35)
    authentic = within % 5 != 0
    high_rank = within // 2
    over_result = np.where(high_candidate, high_rank < 10, high_rank < 5).astype(float)
    return (
        result_upper,
        result_lower,
        zero_cdf,
        line_low,
        line_high,
        result,
        over_result,
        book_over,
        authentic,
        player,
        role,
        position,
    )


def test_nested_player_cv_fit_returns_finite_reusable_outputs():
    inputs = _synthetic_validation()
    fit = receiving.fit_two_part_groupcdf(*inputs, residual_positions=(3,))
    line = receiving.apply_two_part_line(
        fit.blob,
        inputs[3],
        inputs[4],
        inputs[2],
        inputs[10],
        inputs[11],
        inputs[7],
        inputs[8],
    )

    n_rows = len(inputs[5])
    assert fit.oof_pit_draws.shape == (RANDOMIZED_PIT_DRAWS, n_rows)
    assert fit.oof_positive_pit.shape == (n_rows,)
    assert len(fit.fold_lambdas) == receiving.PLAYER_CV_FOLDS
    assert len(fit.fold_intercepts) == receiving.PLAYER_CV_FOLDS
    assert len(fit.fold_temperatures) == receiving.PLAYER_CV_FOLDS
    assert len(fit.fold_selection_keys) == receiving.PLAYER_CV_FOLDS
    assert all(1.0 <= value <= 10.0 for value in fit.fold_temperatures)
    assert all(
        np.isfinite(values).all()
        for values in (
            fit.oof_pit_draws,
            fit.oof_candidate_over,
            fit.oof_pooled_over,
            line.pooled_over,
        )
    )
    assert np.isfinite(fit.oof_positive_pit[inputs[5] > 0.0]).all()
    assert set(fit.blob["cdf"]["role_boundary"]) == {"low", "high"}
    assert set(fit.blob["cdf"]["positive"]) == {
        f"{role}_pos{position}"
        for role in receiving.ROLE_VALUES
        for position in receiving.TWO_PART_POSITION_CODES
    }


def test_fit_takes_a_tie_label_and_rejects_one_outside_the_unit_interval():
    inputs = list(_synthetic_validation())
    inputs[6][::6] = 0.5
    fit = receiving.fit_two_part_groupcdf(*inputs, residual_positions=(3,))
    assert all(1.0 <= value <= 10.0 for value in fit.fold_temperatures)
    assert np.isfinite(fit.oof_pooled_over).all()

    inputs[6][0] = 1.5
    with pytest.raises(ValueError, match=r"over_result must lie in \[0, 1\]"):
        receiving.fit_two_part_groupcdf(*inputs, residual_positions=(3,))


def test_role_only_fit_produces_role_keyed_blob_without_position_dimension():
    inputs = _synthetic_validation()
    fit = receiving.fit_two_part_groupcdf(*inputs, grouping="role_only")
    assert fit.blob["cdf"]["grouping"] == "role_only"
    assert set(fit.blob["cdf"]["positive"]) == set(receiving.ROLE_VALUES)


def test_default_fit_stays_position_grouped_without_grouping_tag():
    inputs = _synthetic_validation()
    fit = receiving.fit_two_part_groupcdf(*inputs, residual_positions=(3,))
    assert "grouping" not in fit.blob["cdf"]
    assert set(fit.blob["cdf"]["positive"]) == {
        f"{role}_pos{position}"
        for role in receiving.ROLE_VALUES
        for position in receiving.TWO_PART_POSITION_CODES
    }


def _supported_splits(rows: int, thin_position_positives: int | None = None):
    """A validation frame dense enough to clear every two-part support floor.

    ``thin_position_positives`` starves roster code 4 of positive rows, which is what makes
    ``role_by_position`` unsupportable while ``role_only`` still holds.
    """
    rng = np.random.default_rng(11)
    index = pd.Index(range(rows))
    positions = np.resize(np.array([2, 3, 4]), rows)
    roles = np.where(np.arange(rows) % 2 == 0, "low", "high")
    result = rng.gamma(2.0, 6.0, rows)
    result[rng.random(rows) < 0.25] = 0.0
    if thin_position_positives is not None:
        starved = np.flatnonzero(positions == 4)
        result[starved[thin_position_positives:]] = 0.0
    # The line sits at the median of the positive outcomes, which keeps both over/under classes
    # populated for the temperature floors however many rows the starving above zeroed.
    line = float(np.median(result[result > 0.0]))
    splits = {
        "X_validation": pd.DataFrame({"Player position": positions}, index=index),
        "y_validation": pd.DataFrame({"Result": result}, index=index),
        "B_validation": pd.DataFrame({"Line": np.full(rows, line)}, index=index),
        "players_validation": pd.Series([f"player-{i % 400}" for i in range(rows)], index=index),
        "quote_authenticity_validation": pd.Series("authentic", index=index),
    }
    context = {
        "routes": {"validation": pd.Series(roles, index=index, dtype="object")},
        "boundary_residual_positions": [],
    }
    return splits, context, index


def test_two_part_step_runs_on_tie_rows_and_counts_each_as_half_an_over(monkeypatch):
    rows = 3000
    splits, context, index = _supported_splits(rows)
    # Outcomes drawn from the same gated SkewNormal the step is handed, so every guard passes and
    # the step returns; one row in sixty lands exactly on its line.
    rng = np.random.default_rng(11)
    gate_rates = {"low": 0.30, "high": 0.10}
    gate = context["routes"]["validation"].map(gate_rates).to_numpy(dtype=float)
    mean, sigma, alpha = rng.uniform(25.0, 70.0, rows), np.full(rows, 22.0), np.full(rows, 1.5)
    loc = skewnormal_loc_from_mean(mean, sigma, alpha)
    result = skewnorm.rvs(alpha, loc, sigma, random_state=rng)
    result[rng.random(rows) < gate] = 0.0
    line = np.round(mean * (1.0 - gate)) + 0.5
    tie = np.arange(rows) % 60 == 0
    result[tie] = line[tie]
    book = (1.0 - gate) * skewnorm.sf(line, alpha, loc, sigma) + rng.normal(0.0, 0.08, rows)
    priced = pd.DataFrame({"Line": line, "Odds": np.clip(book, 0.02, 0.98)}, index=index)
    frame = splits["X_validation"].assign(MeanYr=mean * (1.0 - gate), Mean10=mean * (1.0 - gate))
    splits["X_validation"] = splits["X_test"] = frame
    splits["B_validation"] = splits["B_test"] = priced
    splits["y_validation"] = pd.DataFrame({"Result": result}, index=index)
    splits["dates_validation"] = pd.Series(pd.date_range("2020-01-01", periods=rows), index=index)
    splits["quote_authenticity_test"] = splits["quote_authenticity_validation"]
    context["routes"]["test"] = context["routes"]["validation"]
    context |= {"status": "active", "gate_rates": gate_rates, "positions": [2, 3, 4]}
    context |= dict.fromkeys(["thresholds", "role_columns", "support", "fallback_gate"])
    fused = {"model_weight": 1.0, "weighted_mean_val": mean, "weighted_mean": mean}
    for split in ("val", "test"):
        fused |= {f"sn_sigma_blend_{split}": sigma, f"sn_alpha_blend_{split}": alpha}

    audited = []

    def audit(result, outcome, *args, **kwargs):
        audited.append(outcome)
        return two_part_nested_support_audit(result, outcome, *args, **kwargs)

    monkeypatch.setattr(pipeline_steps_two_part, "two_part_nested_support_audit", audit)
    context["pinned_grouping"] = pin_two_part_grouping(splits, context, [index])
    # The grouping is pinned on class counts that hold no tie on either side.
    np.testing.assert_array_equal(audited[0], np.where(tie, 0.5, result > line))
    calibrated, _ = step_apply_two_part_groupcdf_candidate({}, fused, splits, context)

    # Both numbers move if a tie is scored as an Over: it would join class 1, and cost the book
    # (1 - p)^2 where half an Over costs it (0.5 - p)^2.
    blob = calibrated["structural_calibration_blob"]
    support = blob["support"]["nested_calibration"]["temperature_support"][0]
    assert support["class_0_rows"] + support["class_1_rows"] == rows - tie.sum()
    book_brier = np.mean((priced["Odds"] - np.where(tie, 0.5, result > line)) ** 2)
    assert blob["validation_audit"]["gate1"]["book_brier"] == pytest.approx(book_brier)
