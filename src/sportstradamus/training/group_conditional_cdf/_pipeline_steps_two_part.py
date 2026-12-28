"""Train-market fit/gate/apply step for the two-part role×position candidate."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import skewnorm

from sportstradamus.helpers import skewnormal_loc_from_mean
from sportstradamus.helpers.bootstrap import GATE_SEED, bootstrap_ratio_ci_clustered
from sportstradamus.helpers.training_quotes import AUTHENTIC, AUTHENTICITY_VALUES
from sportstradamus.training.gate_mean import (
    BOTTOM_QUARTILE_FRAC,
    GATE6_FIRE_ON,
    GATE6_STABLE_BAND,
    gate23_segment_match,
    segment_masks,
)
from sportstradamus.training.gate_probability import gate5_ece_debiased
from sportstradamus.training.gate_thresholds import (
    GATE1_NONINF_MARGIN,
    GATE2_STAR_Z_MAX,
    GATE3_BENCH_Z_MAX,
    GATE5_ECE_MAX,
)
from sportstradamus.training.group_conditional_cdf import fit_two_part_groupcdf
from sportstradamus.training.group_conditional_cdf._apply import (
    apply_two_part_line,
    serialize_two_part_calibration,
)
from sportstradamus.training.group_conditional_cdf._config import discover_codes
from sportstradamus.training.group_conditional_cdf._contracts import (
    GLOBAL_PIT_GUARD,
    POSITION_FULL_PIT_GUARD,
    POSITION_POSITIVE_PIT_GUARD,
    ROLE_FULL_PIT_GUARDS,
    ROLE_POSITIVE_PIT_GUARDS,
    TwoPartCalibrationFit,
)
from sportstradamus.training.group_conditional_cdf._contracts import (
    ROLE_VALUES as TWO_PART_ROLE_VALUES,
)
from sportstradamus.training.group_conditional_cdf._pipeline_steps_shared import (
    _AUDIT_CITL_RATIO_MIN,
    _AUDIT_OVER_RATE_ERROR_MAX,
    _AUDIT_RECENT_RATIO_MIN,
    _adapter_schema_version,
    _ks_uniform,
    _oof_brier_arrays,
    _validation_split_fingerprint,
)
from sportstradamus.training.group_conditional_cdf._pipeline_steps_two_part_support import (
    _two_part_nested_support_audit,
)
from sportstradamus.training.labels import over_label
from sportstradamus.training.structural_strategies import (
    TWO_PART_STRATEGY,
)


def _explicit_boolean_mask(values, expected: bool) -> np.ndarray:
    """Recognize only real bool scalars; strings and integer lookalikes are not provenance."""
    return np.asarray(
        [
            isinstance(value, (bool, np.bool_)) and bool(value) is expected
            for value in np.asarray(values, dtype=object)
        ],
        dtype=bool,
    )


def _explicit_quote_authenticity_mask(values, index: pd.Index) -> np.ndarray:
    """Pool only rows whose aligned provenance explicitly says ``authentic``."""
    series = pd.Series(values).reindex(index)
    if series.isna().any():
        raise ValueError("quote authenticity does not align to its split")
    if not series.isin(AUTHENTICITY_VALUES).all():
        raise ValueError("quote authenticity contains an unsupported value")
    return series.eq(AUTHENTIC).to_numpy(dtype=bool)


def _required_series(
    splits: dict, key: str, index: pd.Index, *, allow_missing: bool = False
) -> pd.Series:
    series = splits.get(key)
    if series is None:
        if allow_missing:
            # A cell whose book coverage never triggered synthetic augmentation carries no
            # ``Odds_synthetic``/``Archived`` column, so its split is absent; absent provenance
            # reads as all-False (no synthetic row, nothing archived).
            return pd.Series(False, index=index, dtype=bool)
        raise ValueError(f"two-part candidate requires {key} provenance")
    aligned = series.reindex(index)
    if not allow_missing and aligned.isna().any():
        raise ValueError(f"two-part candidate {key} does not align to its split")
    return aligned


def _two_part_authentic_mask(splits: dict, split: str, index: pd.Index) -> np.ndarray:
    """Rows whose quote provenance explicitly says ``authentic``, however the matrix records it."""
    if splits.get(f"quote_authenticity_{split}") is not None:
        return _explicit_quote_authenticity_mask(
            _required_series(splits, f"quote_authenticity_{split}", index), index
        )
    # Legacy matrices retain their old compatibility projection. New provenance-bearing
    # matrices never infer authenticity from it.
    return _explicit_boolean_mask(
        _required_series(splits, f"archived_{split}", index, allow_missing=True), True
    ) & _explicit_boolean_mask(
        _required_series(splits, f"odds_synthetic_{split}", index, allow_missing=True), False
    )


def _two_part_support_rows(splits: dict, context: dict, index: pd.Index) -> tuple:
    """The nested support audit's row inputs for one validation partition."""
    result = splits["y_validation"]["Result"].reindex(index).to_numpy(dtype=float)
    line = splits["B_validation"]["Line"].reindex(index).to_numpy(dtype=float)
    positions = pd.to_numeric(
        splits["X_validation"]["Player position"].reindex(index), errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(positions).all():
        raise ValueError("two-part candidate positions must be finite")
    return (
        result,
        over_label(result, line),
        _two_part_authentic_mask(splits, "validation", index),
        _required_series(splits, "players_validation", index).astype(str).to_numpy(),
        context["routes"]["validation"].reindex(index).astype(str).to_numpy(),
        positions.astype(int),
        tuple(context["boundary_residual_positions"]),
    )


def pin_two_part_grouping(splits: dict, context: dict, partitions: list[pd.Index]) -> str:
    """The one positive-map granularity every calibration-fit partition supports.

    A cross-fit run refits the two-part calibrator on each fold's complement, and the support
    audit's own ``role_by_position``/``role_only`` demotion is partition-dependent — letting it
    run per fold would score folds that disagree about what the map is. Probing every partition
    up front pins one grouping for all of them, or fails the corner when neither is universally
    supported.
    """
    rows = [_two_part_support_rows(splits, context, index) for index in partitions]
    for grouping in ("role_by_position", "role_only"):
        try:
            for partition in rows:
                _two_part_nested_support_audit(*partition, pinned_grouping=grouping)
        except ValueError:
            continue
        return grouping
    raise ValueError("no two-part grouping is supported on every calibration-fit partition")


def _two_part_gate_vector(value, length: int) -> np.ndarray:
    if value is None:
        return np.zeros(length, dtype=float)
    gate = np.asarray(value, dtype=float)
    if gate.ndim == 0:
        gate = np.full(length, float(gate), dtype=float)
    if gate.shape != (length,) or not np.isfinite(gate).all():
        raise ValueError("two-part candidate gate is not finite and row-aligned")
    if np.any((gate < 0.0) | (gate >= 1.0)):
        raise ValueError("two-part candidate gate must lie in [0, 1)")
    return gate


def _skewnormal_cdf_endpoints(mean, sigma, alpha, gate, point) -> tuple[np.ndarray, np.ndarray]:
    """Return the served zero-adjusted SkewNormal CDF immediately below/at each point."""
    means = np.asarray(mean, dtype=float)
    scales = np.asarray(sigma, dtype=float)
    shapes = np.asarray(alpha, dtype=float)
    points = np.asarray(point, dtype=float)
    n_rows = len(means)
    gates = _two_part_gate_vector(gate, n_rows)
    if any(array.shape != (n_rows,) for array in (scales, shapes, points)):
        raise ValueError("two-part predictive inputs must be row-aligned vectors")
    if not all(np.isfinite(array).all() for array in (means, scales, shapes, points)):
        raise ValueError("two-part predictive inputs must be finite")
    if np.any(scales <= 0.0):
        raise ValueError("two-part predictive scales must be positive")

    loc = skewnormal_loc_from_mean(means, scales, shapes)
    base = skewnorm.cdf(points, shapes, loc=loc, scale=scales)
    upper = np.where(
        points < 0.0,
        (1.0 - gates) * base,
        gates + (1.0 - gates) * base,
    )
    atom = np.where(np.isclose(points, 0.0), gates, 0.0)
    return np.clip(upper - atom, 0.0, 1.0), np.clip(upper, 0.0, 1.0)


def _two_part_pit_diagnostics(
    fit: TwoPartCalibrationFit,
    result: np.ndarray,
    roles: np.ndarray,
    positions: np.ndarray,
) -> dict:
    positive = result > 0.0
    codes = discover_codes(positions)

    def mean_ks(draws: np.ndarray) -> float:
        return float(np.mean([_ks_uniform(draw) for draw in draws]))

    return {
        "global": mean_ks(fit.oof_pit_draws),
        "role_full": {
            role: mean_ks(fit.oof_pit_draws[:, roles == role]) for role in TWO_PART_ROLE_VALUES
        },
        "role_positive": {
            role: _ks_uniform(fit.oof_positive_pit[(roles == role) & positive])
            for role in TWO_PART_ROLE_VALUES
        },
        "position_full": {
            str(position): mean_ks(fit.oof_pit_draws[:, positions == position])
            for position in codes
        },
        "position_positive": {
            str(position): _ks_uniform(fit.oof_positive_pit[(positions == position) & positive])
            for position in codes
        },
    }


def _two_part_candidate_oof_audit(
    fit: TwoPartCalibrationFit,
    fused: dict,
    splits: dict,
    roles: np.ndarray,
    positions: np.ndarray,
    gate: np.ndarray,
) -> dict:
    """Run all six guards on nested OOF validation predictions before test access."""
    # style: allow-complexity -- aggregates independent out-of-fold guards on the two-part candidate
    result, players, outcome, book, brier_delta, row_ci, player_ci = _oof_brier_arrays(fit, splits)

    marginal_mean = np.asarray(fused["weighted_mean_val"], dtype=float) * (1.0 - gate)
    gate_frame = splits["X_validation"].copy()
    gate_frame["Result"] = result
    gate_frame["Player"] = players
    star_mask, bench_mask = segment_masks(gate_frame)
    gate2_z = gate23_segment_match(marginal_mean, result, star_mask)[-1]
    gate3_z = gate23_segment_match(marginal_mean, result, bench_mask)[-1]
    pits = _two_part_pit_diagnostics(fit, result, roles, positions)
    ece = gate5_ece_debiased(fit.oof_pooled_over, outcome)
    rate_error = abs(float(fit.oof_pooled_over.mean() - outcome.mean()))

    meanyr = gate_frame["MeanYr"].to_numpy(dtype=float)
    mean10 = gate_frame["Mean10"].to_numpy(dtype=float)
    stable = (
        (meanyr > 0.0)
        & (mean10 > 0.0)
        & (np.abs(mean10 / np.clip(meanyr, 1e-12, None) - 1.0) <= GATE6_STABLE_BAND)
    )
    stable_star = stable & (meanyr >= np.quantile(meanyr[meanyr > 0.0], 1.0 - BOTTOM_QUARTILE_FRAC))
    recent_ratio = bootstrap_ratio_ci_clustered(
        marginal_mean[stable_star],
        mean10[stable_star],
        players[stable_star],
        np.random.default_rng(GATE_SEED),
    )
    citl_ratio = bootstrap_ratio_ci_clustered(
        marginal_mean[stable_star],
        result[stable_star],
        players[stable_star],
        np.random.default_rng(GATE_SEED),
    )
    recent_corr = float(np.corrcoef(mean10, result)[0, 1])
    guards = {
        "gate1_row_ci": np.isfinite(row_ci[2]) and row_ci[2] < GATE1_NONINF_MARGIN,
        "gate1_player_ci": np.isfinite(player_ci[2]) and player_ci[2] < GATE1_NONINF_MARGIN,
        "gate2": np.isfinite(gate2_z) and gate2_z < GATE2_STAR_Z_MAX,
        "gate3": np.isfinite(gate3_z) and gate3_z < GATE3_BENCH_Z_MAX,
        "gate4_global": pits["global"] <= GLOBAL_PIT_GUARD,
        "gate4_roles": all(
            value <= ROLE_FULL_PIT_GUARDS[role] for role, value in pits["role_full"].items()
        ),
        "gate4_role_positive": all(
            value <= ROLE_POSITIVE_PIT_GUARDS[role] for role, value in pits["role_positive"].items()
        ),
        "gate4_positions": all(
            value <= POSITION_FULL_PIT_GUARD for value in pits["position_full"].values()
        ),
        "gate4_position_positive": all(
            value <= POSITION_POSITIVE_PIT_GUARD for value in pits["position_positive"].values()
        ),
        "gate5": np.isfinite(ece)
        and ece < GATE5_ECE_MAX
        and rate_error < _AUDIT_OVER_RATE_ERROR_MAX,
        "gate6_recent": recent_corr < GATE6_FIRE_ON or recent_ratio[2] >= _AUDIT_RECENT_RATIO_MIN,
        "gate6_citl": np.isfinite(citl_ratio[2]) and citl_ratio[2] >= _AUDIT_CITL_RATIO_MIN,
    }
    audit = {
        "guards": guards,
        "validation_rows": len(result),
        "validation_players": int(pd.Series(players).nunique()),
        "split_fingerprint_sha256": _validation_split_fingerprint(splits),
        "gate1": {
            "model_brier": float(np.mean((fit.oof_pooled_over - outcome) ** 2)),
            "book_brier": float(np.mean((book - outcome) ** 2)),
            "delta": float(brier_delta.mean()),
            "row_ci": tuple(float(value) for value in row_ci),
            "player_clustered_ci": tuple(float(value) for value in player_ci),
        },
        "gate2_z": float(gate2_z),
        "gate3_z": float(gate3_z),
        "gate4": pits,
        "gate5": {"ece_debiased": float(ece), "over_rate_error": rate_error},
        "gate6": {
            "recent_corr": recent_corr,
            "recent_ratio_ci": tuple(float(value) for value in recent_ratio),
            "citl_ratio_ci": tuple(float(value) for value in citl_ratio),
            "stable_star_rows": int(stable_star.sum()),
            "stable_star_players": len(np.unique(players[stable_star])),
        },
        "fold_lambdas": [list(values) for values in fit.fold_lambdas],
        "fold_intercepts": list(fit.fold_intercepts),
        "fold_temperatures": list(fit.fold_temperatures),
        "fold_selection_keys": [list(values) for values in fit.fold_selection_keys],
    }
    failed = [name for name, passed in guards.items() if not passed]
    if failed:
        diagnostics = {
            "position_positive_pit_ks": pits["position_positive"],
            "citl_ratio_ci": audit["gate6"]["citl_ratio_ci"],
        }
        raise ValueError(
            "two-part candidate failed validation guard(s): "
            + ", ".join(failed)
            + f"; diagnostics={diagnostics!r}"
        )
    return audit


def _step_apply_two_part_groupcdf_candidate(
    calibrated: dict,
    fused: dict,
    splits: dict,
    context: dict,
) -> tuple[dict, dict]:
    """Fit two-part v3 on validation OOF data, gate it, then price held-out lines."""
    # style: allow-complexity -- linear fit -> gate -> price pipeline for the two-part candidate
    if context.get("status") != "active":
        raise ValueError(
            "two-part role/position candidate requires active routing: "
            f"{context.get('kill_reason')}"
        )
    index_val = splits["X_validation"].index
    index_test = splits["X_test"].index

    raw_players = _required_series(splits, "players_validation", index_val)
    dates = pd.to_datetime(_required_series(splits, "dates_validation", index_val), errors="coerce")
    player_missing = raw_players.astype(str).str.strip().isin(("", "nan", "None", "<NA>"))
    identity = pd.DataFrame({"Player": raw_players, "Date": dates}, index=index_val)
    if player_missing.any() or dates.isna().any() or identity.duplicated().any():
        raise ValueError("two-part validation Player/Date identity must be complete and unique")
    players = raw_players.astype(str).to_numpy()

    roles_val = context["routes"]["validation"].reindex(index_val).astype(str).to_numpy()
    roles_test = context["routes"]["test"].reindex(index_test).astype(str).to_numpy()
    positions_val = pd.to_numeric(
        splits["X_validation"]["Player position"], errors="coerce"
    ).to_numpy(dtype=float)
    positions_test = pd.to_numeric(splits["X_test"]["Player position"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(positions_val).all() or not np.isfinite(positions_test).all():
        raise ValueError("two-part candidate positions must be finite")
    positions_val = positions_val.astype(int)
    positions_test = positions_test.astype(int)

    raw_gate_rates = context.get("gate_rates")
    if not isinstance(raw_gate_rates, dict) or set(raw_gate_rates) != set(TWO_PART_ROLE_VALUES):
        raise ValueError("two-part candidate requires train-only low/high gate rates")
    model_weight = float(fused["model_weight"])
    if not np.isfinite(model_weight) or not 0.0 <= model_weight <= 1.0:
        raise ValueError("two-part candidate model weight must lie in [0, 1]")
    served_gate_rates = {
        role: model_weight * float(raw_gate_rates[role]) for role in TWO_PART_ROLE_VALUES
    }
    gate_val = _two_part_gate_vector(
        np.asarray([served_gate_rates[role] for role in roles_val]), len(index_val)
    )
    gate_test = _two_part_gate_vector(
        np.asarray([served_gate_rates[role] for role in roles_test]), len(index_test)
    )
    mean_val = np.asarray(fused["weighted_mean_val"], dtype=float)
    mean_test = np.asarray(fused["weighted_mean"], dtype=float)
    sigma_val = np.asarray(fused["sn_sigma_blend_val"], dtype=float)
    sigma_test = np.asarray(fused["sn_sigma_blend_test"], dtype=float)
    alpha_val = np.asarray(fused["sn_alpha_blend_val"], dtype=float)
    alpha_test = np.asarray(fused["sn_alpha_blend_test"], dtype=float)

    result = splits["y_validation"]["Result"].reindex(index_val).to_numpy(dtype=float)
    line_val = splits["B_validation"]["Line"].reindex(index_val).to_numpy(dtype=float)
    book_val = splits["B_validation"]["Odds"].reindex(index_val).to_numpy(dtype=float)
    line_test = splits["B_test"]["Line"].reindex(index_test).to_numpy(dtype=float)
    book_test = splits["B_test"]["Odds"].reindex(index_test).to_numpy(dtype=float)
    result_lower, result_upper = _skewnormal_cdf_endpoints(
        mean_val, sigma_val, alpha_val, gate_val, result
    )
    _, zero_val = _skewnormal_cdf_endpoints(
        mean_val, sigma_val, alpha_val, gate_val, np.zeros(len(index_val))
    )
    _, zero_test = _skewnormal_cdf_endpoints(
        mean_test, sigma_test, alpha_test, gate_test, np.zeros(len(index_test))
    )
    _, line_low_val = _skewnormal_cdf_endpoints(
        mean_val, sigma_val, alpha_val, gate_val, np.ceil(line_val - 1.0)
    )
    _, line_high_val = _skewnormal_cdf_endpoints(
        mean_val, sigma_val, alpha_val, gate_val, np.floor(line_val + 1.0)
    )
    _, line_low_test = _skewnormal_cdf_endpoints(
        mean_test, sigma_test, alpha_test, gate_test, np.ceil(line_test - 1.0)
    )
    _, line_high_test = _skewnormal_cdf_endpoints(
        mean_test, sigma_test, alpha_test, gate_test, np.floor(line_test + 1.0)
    )

    authentic_val = _two_part_authentic_mask(splits, "validation", index_val)
    authentic_test = _two_part_authentic_mask(splits, "test", index_test)
    outcome = over_label(result, line_val)
    residual_positions = tuple(context["boundary_residual_positions"])
    support_audit = _two_part_nested_support_audit(
        result,
        outcome,
        authentic_val,
        players,
        roles_val,
        positions_val,
        residual_positions,
        pinned_grouping=context.get("pinned_grouping"),
    )
    fit = fit_two_part_groupcdf(
        result_upper,
        result_lower,
        zero_val,
        line_low_val,
        line_high_val,
        result,
        outcome,
        book_val,
        authentic_val,
        players,
        roles_val,
        positions_val,
        residual_positions=residual_positions,
        grouping=support_audit.get("grouping", "role_by_position"),
    )
    validation_audit = _two_part_candidate_oof_audit(
        fit, fused, splits, roles_val, positions_val, gate_val
    )
    test_output = apply_two_part_line(
        fit.blob,
        line_low_test,
        line_high_test,
        zero_test,
        roles_test,
        positions_test,
        book_test,
        authentic_test,
    )

    calibration_payload = serialize_two_part_calibration(fit.blob)
    fused["gate_blend_val"] = gate_val
    fused["gate_blend_test"] = gate_test
    calibrated.update(
        {
            "c_opt": 1.0,
            "skew_cal": 0.0,
            "sn_sigma_blend_val": sigma_val,
            "sn_sigma_blend_test": sigma_test,
            "sn_alpha_blend_val": alpha_val,
            "sn_alpha_blend_test": alpha_test,
            "val_weighted_mean_val": mean_val,
            "pit_recal_blob": None,
            "receiving_candidate_fit": fit,
            "receiving_candidate_test": test_output,
            "receiving_candidate_test_f0": zero_test,
            "receiving_candidate_test_role": pd.Series(roles_test, index=index_test),
            "receiving_candidate_test_position": pd.Series(positions_test, index=index_test),
            "receiving_candidate_calibration_payload": calibration_payload,
            "structural_routes": context["routes"],
            "structural_calibration_blob": {
                "schema_version": _adapter_schema_version(TWO_PART_STRATEGY),
                "slug": TWO_PART_STRATEGY,
                "status": "active",
                "kill_reason": None,
                "line_probability_only": True,
                "routing": {
                    "kind": "pregame_role_by_position",
                    "thresholds": context["thresholds"],
                    "role_columns": context["role_columns"],
                    "gate_rates": raw_gate_rates,
                    "served_gate_rates": served_gate_rates,
                    "gate_model_weight": model_weight,
                    "positions": context["positions"],
                },
                "support": {
                    "routing": context["support"],
                    "nested_calibration": support_audit,
                },
                "endpoint_contract": {
                    "gate_source": "train_result_eq_zero_by_role",
                    "gate_rates_are_model_endpoint": True,
                    "book_endpoint_gate": 0.0,
                    "fallback_gate": context["fallback_gate"],
                    "dispersion": "raw_fused_shape",
                },
                "calibration": fit.blob,
                "validation_audit": validation_audit,
                "fallback_test_rows": int((~authentic_test).sum()),
            },
        }
    )
    return calibrated, context
