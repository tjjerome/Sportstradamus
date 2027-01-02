"""Golden guards for the receiving-yards v3 two-part grouped-CDF calibrator and its pipeline step.

The fits themselves are slow and pinned in ``tests/diagnostics/test_two_part_fit.py``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from scipy.stats import skewnorm

from sportstradamus.helpers import skewnormal_loc_from_mean
from sportstradamus.training import group_conditional_cdf as receiving
from sportstradamus.training.group_conditional_cdf import fit_temperature_two_part
from sportstradamus.training.group_conditional_cdf.pipeline_steps_two_part import (
    pin_two_part_grouping,
    skewnormal_cdf_endpoints,
)
from sportstradamus.training.group_conditional_cdf.pipeline_steps_two_part_support import (
    two_part_nested_support_audit,
)
from sportstradamus.training.structural_context import build_two_part_context
from sportstradamus.training.structural_strategies import ROLE_COLUMNS, TWO_PART_STRATEGY


def _identity_map(lam: float = 0.0):
    return {
        "kind": "isotonic_pit",
        "lam": lam,
        "x": [0.0, 1.0],
        "y": [0.0, 1.0],
    }


def _manual_blob():
    curved = {
        "kind": "isotonic_pit",
        "lam": 1.0,
        "x": [0.0, 0.5, 1.0],
        "y": [0.0, 0.25, 1.0],
    }
    positive = {
        f"{role}_pos{position}": (curved if role == "low" and position == 2 else _identity_map(1.0))
        for role in receiving.ROLE_VALUES
        for position in receiving.TWO_PART_POSITION_CODES
    }
    return {
        "kind": TWO_PART_STRATEGY,
        "schema_version": receiving.TWO_PART_SCHEMA_VERSION,
        "line_probability_only": True,
        "temperature_fit_scope": "pre_map_raw_endpoint_settlement",
        "temperature": 2.0,
        "cdf": {
            "kind": "role_position_two_part_cdf",
            "role_boundary": {
                "low": {
                    "kind": "two_part_role_boundary",
                    "intercept": -0.4,
                    "nonpositive": _identity_map(),
                },
                "high": {
                    "kind": "two_part_role_boundary",
                    "intercept": 0.2,
                    "nonpositive": _identity_map(),
                },
            },
            "positive": positive,
            "rb_boundary_residual": 0.3,
            "boundary_residual_positions": [3],
        },
        # The fixed 80/20 policy pool, spelled out: a blob is valid only with exactly this one.
        "probability_pool": {
            "kind": "fixed_linear_probability_pool",
            "model_weight": 0.2,
            "book_weight": 0.8,
            "source": "policy_prior",
            "estimated": False,
            "authenticity": "Archived==True and Odds_synthetic is explicitly False",
            "missing_book": "unpooled_model_fallback",
        },
    }


def test_piecewise_transform_uses_role_position_boundary_and_positive_map():
    blob = _manual_blob()
    f0 = np.array([0.2, 0.2, 0.6])
    cdf = np.array([0.1, 0.6, 0.3])
    roles = np.array(["low", "low", "high"])
    positions = np.array([3, 2, 4])

    transformed = receiving.apply_two_part_cdf(blob, cdf, f0, roles, positions)

    q_low_rb = expit(logit(0.2) - 0.4 + 0.3)
    q_low_wr = expit(logit(0.2) - 0.4)
    q_high_te = expit(logit(0.6) + 0.2)
    raw_positive = (0.6 - 0.2) / 0.8
    mapped_positive = np.interp(raw_positive, [0.0, 0.5, 1.0], [0.0, 0.25, 1.0])
    np.testing.assert_allclose(
        transformed,
        [
            q_low_rb * 0.5,
            q_low_wr + (1.0 - q_low_wr) * mapped_positive,
            q_high_te * 0.5,
        ],
    )


def test_a_positive_value_in_a_group_the_blob_never_fitted_raises():
    """A row above its zero boundary needs its group's positive map; without one nothing
    was written to its slot and the caller read whatever the allocation held."""
    blob = _manual_blob()
    unfitted = max(receiving.TWO_PART_POSITION_CODES) + 1
    f0 = np.array([0.2, 0.2])
    roles = np.array(["low", "low"])
    positions = np.array([2, unfitted])

    with pytest.raises(ValueError, match=rf"no positive CDF map for \['low_pos{unfitted}'\]"):
        receiving.apply_two_part_cdf(blob, np.array([0.6, 0.6]), f0, roles, positions)

    # At or under the boundary only the role's own map is read, so the row still prices.
    under = receiving.apply_two_part_cdf(blob, np.array([0.6, 0.1]), f0, roles, positions)
    assert under[1] == pytest.approx(expit(logit(0.2) - 0.4) * 0.5)


def test_line_apply_maps_endpoints_first_and_pools_only_authentic_quotes():
    blob = _manual_blob()
    low = np.array([0.35, 0.65, 0.3])
    high = np.array([0.45, 0.75, 0.4])
    f0 = np.array([0.2, 0.4, 0.2])
    role = np.array(["low", "high", "low"])
    position = np.array([2, 4, 3])
    book = np.array([0.48, np.nan, 0.54])
    authentic = np.array([True, False, True])

    output = receiving.apply_two_part_line(blob, low, high, f0, role, position, book, authentic)
    mapped_low = receiving.apply_two_part_cdf(blob, low, f0, role, position)
    mapped_high = receiving.apply_two_part_cdf(blob, high, f0, role, position)

    np.testing.assert_array_equal(output.mapped_low, mapped_low)
    np.testing.assert_array_equal(output.mapped_high, mapped_high)
    np.testing.assert_allclose(output.mapped_under, 0.5 * (mapped_low + mapped_high))
    np.testing.assert_allclose(
        output.pooled_over[authentic],
        0.8 * book[authentic] + 0.2 * output.candidate_over[authentic],
    )
    assert output.pooled_over[1] == output.candidate_over[1]


def test_portable_blob_round_trip_reproduces_cdf_and_line_application():
    blob = _manual_blob()
    payload = receiving.serialize_two_part_calibration(blob)
    restored = receiving.deserialize_two_part_calibration(payload)
    cdf = np.array([0.1, 0.7])
    f0 = np.array([0.2, 0.4])
    role = np.array(["low", "high"])
    position = np.array([2, 3])
    book = np.array([0.45, 0.55])
    authentic = np.array([True, False])

    np.testing.assert_array_equal(
        receiving.apply_two_part_cdf(blob, cdf, f0, role, position),
        receiving.apply_two_part_cdf(restored, cdf, f0, role, position),
    )
    original = receiving.apply_two_part_line(blob, cdf, cdf, f0, role, position, book, authentic)
    reloaded = receiving.apply_two_part_line(
        restored, cdf, cdf, f0, role, position, book, authentic
    )
    for field in original.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(original, field), getattr(reloaded, field))
    assert json.loads(payload)["kind"] == TWO_PART_STRATEGY


def test_temperature_counts_a_tie_as_half_of_each_side():
    rng = np.random.default_rng(0)
    probability = rng.uniform(0.05, 0.95, 500)
    outcome = (rng.uniform(size=500) < probability).astype(float)
    tie = np.arange(500) % 5 == 0
    half = np.where(tie, 0.5, outcome)
    # The same fit spelled out: each tie as one Over row and one Under row, settled rows
    # doubled to keep their weight.
    spelled_probability = np.concatenate([probability[~tie]] * 2 + [probability[tie]] * 2)
    spelled_outcome = np.concatenate([outcome[~tie]] * 2 + [np.ones(100), np.zeros(100)])

    spelled = fit_temperature_two_part(spelled_probability, spelled_outcome)

    assert fit_temperature_two_part(probability, half) == pytest.approx(spelled)
    with pytest.raises(ValueError, match=r"temperature outcome must lie in \[0, 1\]"):
        fit_temperature_two_part(probability, half + 1.0)


def _support_audit_frame(
    n_players: int = 320, n_positions: int = 10, positive_player_frac: float = 1.0
):
    """Synthetic validation frame for the nested Player-grouped support audit.

    Every player is fixed to one of ``n_positions`` positions, so a large
    ``n_positions`` thins each ``role_posN`` positive group below the per-fold
    positive floor while the two role-only groups (``low``/``high``) stay dense.
    ``positive_player_frac`` silences the tail of players (all-nonpositive) to
    starve even the role-only groups.
    """
    rows_per_player = 12
    players = np.repeat(np.arange(n_players), rows_per_player)
    within = np.tile(np.arange(rows_per_player), n_players)
    roles = np.where(within < 6, "low", "high")
    positions = (players % n_positions) + 1
    nonpositive = np.isin(within, [0, 1, 6, 7])
    silent = players >= round(n_players * positive_player_frac)
    result = np.where(nonpositive | silent, 0.0, 1.0)
    outcome = (within % 2).astype(float)
    authentic = np.ones(len(players), dtype=bool)
    return result, outcome, authentic, players, roles, positions


def test_support_audit_falls_back_to_role_only_when_position_granular_fails():
    result, outcome, authentic, players, roles, positions = _support_audit_frame()
    audit = two_part_nested_support_audit(result, outcome, authentic, players, roles, positions, ())
    assert audit["grouping"] == "role_only"
    assert set(audit["positive_map_minimum_support"]) == set(receiving.ROLE_VALUES)


def _role_frame(index: pd.Index, scores: list[float]) -> pd.DataFrame:
    positions = np.resize(np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]), len(index))
    return pd.DataFrame(
        {
            ROLE_COLUMNS[0]: scores,
            ROLE_COLUMNS[1]: 1.0,
            ROLE_COLUMNS[2]: 1.0,
            ROLE_COLUMNS[3]: 1.0,
            "Player position": positions,
        },
        index=index,
    )


def test_receiving_context_fits_role_gate_rates_from_train_outcomes_only():
    train_index = pd.Index(range(12))
    validation_index = pd.Index(range(20, 32))
    test_index = pd.Index(range(40, 52))
    scores = [1.0, 3.0, 2.0, 4.0] * 3
    splits = {
        "X_train": _role_frame(train_index, scores),
        "X_validation": _role_frame(validation_index, scores),
        "X_test": _role_frame(test_index, scores),
        "y_train": pd.DataFrame(
            {"Result": [0.0, 0.0, 0.0, 5.0, 0.0, 8.0, 0.0, 9.0, 0.0, 7.0, 5.0, 6.0]},
            index=train_index,
        ),
        "players_train": pd.Series([f"train-{i}" for i in train_index], index=train_index),
        "players_validation": pd.Series(
            [f"validation-{i}" for i in validation_index], index=validation_index
        ),
    }
    tiny_floor = {
        "train_rows": 1,
        "validation_rows": 1,
        "test_rows": 1,
        "train_players": 1,
        "validation_players": 1,
    }

    context = build_two_part_context(
        splits, league="NFL", market="receiving yards", support_floor=tiny_floor
    )

    assert context["status"] == "active"
    assert context["thresholds"] == {"2": 2.5, "3": 2.5, "4": 2.5}
    assert context["gate_rates"] == {"low": 5 / 6, "high": 1 / 6}
    assert context["fallback_gate"] == 0.5
    assert context["routes"]["validation"].tolist() == ["low", "high", "low", "high"] * 3


def test_receiving_endpoint_helper_preserves_role_specific_zero_atom():
    mean = np.array([18.0, 30.0])
    sigma = np.array([8.0, 12.0])
    alpha = np.array([0.4, 1.1])
    gate = np.array([0.18, 0.06])
    points = np.array([0.0, 12.0])

    lower, upper = skewnormal_cdf_endpoints(mean, sigma, alpha, gate, points)
    loc = skewnormal_loc_from_mean(mean, sigma, alpha)
    base = skewnorm.cdf(points, alpha, loc=loc, scale=sigma)

    assert upper[0] - lower[0] == gate[0]
    assert upper[1] == (gate[1] + (1.0 - gate[1]) * base[1])
    assert lower[1] == upper[1]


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


def test_pin_two_part_grouping_demotes_once_any_single_partition_cannot_hold_positions():
    """One thin partition decides for all of them — folds may not each pick their own grouping."""
    splits, context, index = _supported_splits(3000, thin_position_positives=40)
    partitions = [index, index[: int(len(index) * 0.8)]]

    assert pin_two_part_grouping(splits, context, partitions) == "role_only"
