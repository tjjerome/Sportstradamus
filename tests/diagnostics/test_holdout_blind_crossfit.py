"""Holdout-blind search mode: the evaluation frame and the cross-fit fold contract."""

import types

import numpy as np
import pandas as pd
import pytest

from sportstradamus.training import calibration_chain, crossfit
from sportstradamus.training.group_conditional_cdf.pipeline_steps_shared import (
    STRUCTURAL_ROW_FIELDS,
)
from sportstradamus.training.splits import step_build_splits
from sportstradamus.training.structural_strategies import AFFINE_STRATEGY, TWO_PART_STRATEGY


class _StatData:
    @staticmethod
    def get_stat_columns(_market):
        return ["Home", "Feature"]


def _matrix(rows: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=rows),
            # Repeat players so a player-disjoint fold assignment is observable.
            "Player": [f"player-{i % 25}" for i in range(rows)],
            "Result": np.arange(rows, dtype=float),
            "Home": [i % 2 for i in range(rows)],
            "Feature": np.arange(rows, dtype=float),
            "Line": np.arange(rows, dtype=float) + 0.5,
            "Odds": np.full(rows, 0.55),
            "EV": np.arange(rows, dtype=float) + 1.0,
        }
    )


def test_holdout_blind_evaluates_the_validation_half_and_drops_the_holdout():
    matrix = _matrix(400)
    production = step_build_splits(matrix, _StatData(), "receiving yards")
    blind = step_build_splits(matrix, _StatData(), "receiving yards", holdout_blind=True)

    # The search frame IS the validation frame ...
    assert list(blind["X_test"].index) == list(blind["X_validation"].index)
    assert list(blind["X_test"].index) == list(production["X_validation"].index)
    # ... and the rows the ship gate scores are absent from the run entirely.
    assert not set(blind["X_test"].index) & set(production["X_test"].index)
    assert set(production["X_validation"].index) | set(production["X_test"].index) == set(
        blind["X_test"].index
    ) | set(production["X_test"].index)
    # Training data is untouched by the mode.
    assert list(blind["X_train"].index) == list(production["X_train"].index)


def _blind_splits() -> dict:
    return step_build_splits(_matrix(400), _StatData(), "receiving yards", holdout_blind=True)


def test_calibration_folds_are_player_disjoint_and_deterministic():
    """The fit partitions are the whole frame, then the complement of each player-hash fold."""
    splits = _blind_splits()
    players = splits["players_validation"]

    whole, *rests = crossfit.calibration_fit_partitions(splits)

    assert list(whole) == list(splits["X_validation"].index)
    # Five folds, keyed on the player's hash so a player keeps its fold as the matrix grows.
    fold_of = pd.Series(
        pd.util.hash_pandas_object(players, index=False).to_numpy(dtype=np.uint64) % 5,
        index=players.index,
    )
    assert 1 < len(rests) <= 5
    for fold, rest in zip(sorted(fold_of.unique()), rests, strict=True):
        assert list(rest) == list(fold_of.index[fold_of.ne(fold)])
        apply_players = set(players[whole.difference(rest)])
        assert not apply_players & set(players[rest]), "a player's rows never straddle two folds"
    again = crossfit.calibration_fit_partitions(splits)
    assert [list(partition) for partition in again] == [list(whole), *map(list, rests)]


def _label_chain(views: list[dict], *, collapse_on: int | None = None):
    """A stand-in calibration chain whose every served value is its own row label.

    Each fold's values then say where the stitch put them. ``collapse_on`` leaves that call's
    pre-pool probability unfitted.
    """

    def chain(view, preds, _dist_info):
        rows = view["X_test"].index
        labels = rows.to_numpy(dtype=float)
        structural = dict.fromkeys(STRUCTURAL_ROW_FIELDS)
        structural["two_part_calibration_by_row"] = pd.Series(f"fold-{len(views)}", index=rows)
        if len(views) != collapse_on:
            structural["prepool_over"] = pd.Series(labels, index=rows)
        views.append(view)
        proba = np.column_stack([labels, -labels])
        return {
            "prob_params": preds["prob_params"],
            "y_proba_filt": proba,
            "y_proba_raw": proba,
            "y_proba_no_filt": proba,
            "decoded": dict.fromkeys(
                ("ev", "sn_sigma_test", "sn_alpha_test", "gate_test", "r", "phi"), labels
            ),
            "fused": {"weighted_mean": labels, "gate_blend_test": None},
            "calibrated": {
                "sn_sigma_blend_test": labels,
                "sn_alpha_blend_test": labels,
                # A decoded mixture rides as a dict of per-row arrays, not one array.
                "mix_blend_test": {"w1": labels, "loc1": 2 * labels},
                "r_test": None,
                "phi_test": pd.Series(labels, index=rows),
            },
            "structural_rows": structural,
        }

    return chain


def _crossfit(monkeypatch, splits: dict, **chain) -> tuple[dict, list[dict]]:
    views: list[dict] = []
    monkeypatch.setattr(crossfit, "step_calibrate_and_serve", _label_chain(views, **chain))
    params = pd.DataFrame({"loc": splits["X_validation"].index}, index=splits["X_validation"].index)
    served = crossfit.step_crossfit_calibrate_and_serve(
        splits, {"prob_params_validation": params}, {}
    )
    return served, views


def test_each_fold_fits_on_the_other_folds_and_leaves_training_alone(monkeypatch):
    splits = _blind_splits()
    whole, *rests = crossfit.calibration_fit_partitions(splits)

    _, views = _crossfit(monkeypatch, splits)

    # One view a fold, then the unrotated pass that supplies the pickle's constants.
    assert len(views) == len(rests) + 1
    rotated = [key.removesuffix("_validation") for key in splits if key.endswith("_validation")]
    for view, fit_index in zip(views, rests, strict=False):
        apply_index = whole.difference(fit_index, sort=False)
        for stem in rotated:
            if splits[f"{stem}_validation"] is None:
                assert view[f"{stem}_validation"] is None and view[f"{stem}_test"] is None
                continue
            assert list(view[f"{stem}_validation"].index) == list(fit_index)
            assert list(view[f"{stem}_test"].index) == list(apply_index)
        assert view["X_train"] is splits["X_train"]
        assert view["y_train_labels"] is splits["y_train_labels"]
    assert list(views[-1]["X_validation"].index) == list(views[-1]["X_test"].index) == list(whole)


def test_the_stitch_restores_the_callers_row_order_for_every_payload_shape(monkeypatch):
    """Each served key's real type: a 1-D array, an (n, 2) matrix, a frame, a series, a dict of
    per-row arrays (the Mixture decode that crashed under --holdout-blind), and an unfitted None.
    """
    splits = _blind_splits()
    target = list(splits["X_test"].index)

    served, views = _crossfit(monkeypatch, splits)

    # The folds interleave by player hash, so fold order is not the caller's order.
    assert [row for view in views[:-1] for row in view["X_test"].index] != target
    assert list(served["decoded"]["ev"]) == target
    assert served["y_proba_filt"].shape == (len(target), 2)
    assert list(served["y_proba_filt"][:, 0]) == target
    assert list(served["val_calibrated"]) == [-row for row in target]
    assert list(served["prob_params"].index) == list(served["prob_params"]["loc"]) == target
    assert list(served["fused"]["weighted_mean"]) == target
    assert served["fused"]["gate_blend_test"] is None and served["calibrated"]["r_test"] is None
    mixture = served["calibrated"]["mix_blend_test"]
    assert set(mixture) == {"w1", "loc1"}
    assert list(mixture["loc1"]) == [2 * row for row in target]
    phi = served["calibrated"]["phi_test"]
    assert list(phi.index) == list(phi) == target


# --- structural rows -----------------------------------------------------------------------


def _two_part_calibrated(index: pd.Index, payload: str) -> dict:
    routes = pd.Series("high", index=index, dtype="object")
    return {
        "structural_routes": {"test": routes},
        "receiving_candidate_test": types.SimpleNamespace(
            candidate_over=np.linspace(0.4, 0.6, len(index))
        ),
        "receiving_candidate_calibration_payload": payload,
        "receiving_candidate_test_f0": np.full(len(index), 0.2),
        "receiving_candidate_test_role": routes,
        "receiving_candidate_test_position": pd.Series(3, index=index),
    }


def test_structural_rows_normalize_each_method_onto_one_row_shape():
    """All three paths return the same field set; a field the method never fits stays ``None``."""
    index = pd.Index([4, 9])
    two_part = calibration_chain._structural_rows(
        TWO_PART_STRATEGY, _two_part_calibrated(index, "{payload}"), index
    )
    affine = calibration_chain._structural_rows(
        AFFINE_STRATEGY,
        {
            "structural_routes": {"test": pd.Series("QB", index=index, dtype="object")},
            "rushing_candidate_test": types.SimpleNamespace(candidate_over=np.array([0.3, 0.7])),
            "structural_pit_maps": pd.Series(["{map}", "{map}"], index=index),
        },
        index,
    )
    base = calibration_chain._structural_rows(
        "none", {"pit_recal_blob": {"kind": "isotonic_pit"}}, index
    )
    plain = calibration_chain._structural_rows("none", {}, index)

    for rows in (two_part, affine, base, plain):
        assert set(rows) == set(STRUCTURAL_ROW_FIELDS)
    assert list(two_part["two_part_calibration_by_row"]) == ["{payload}"] * 2
    assert two_part["pit_recal_by_row"] is None
    assert affine["two_part_f0"] is None and list(affine["prepool_over"]) == [0.3, 0.7]
    # A base cell's whole-CDF map rides the same field as the affine per-position maps.
    assert base["pit_recal_by_row"].iloc[0] == '{"kind": "isotonic_pit"}'
    assert all(value is None for value in plain.values())


def test_crossfit_structural_rows_restore_row_order_and_fail_on_a_half_fitted_field(monkeypatch):
    """Each fold's payload lands on its own rows; a field only some folds fit is a hard error."""
    splits = _blind_splits()
    target = list(splits["X_test"].index)

    served, views = _crossfit(monkeypatch, splits)

    stitched = served["structural_rows"]
    fold_of = {
        row: f"fold-{k}" for k, view in enumerate(views[:-1]) for row in view["X_test"].index
    }
    assert list(stitched["two_part_calibration_by_row"].index) == target
    assert list(stitched["two_part_calibration_by_row"]) == [fold_of[row] for row in target]
    assert list(stitched["prepool_over"]) == target
    assert stitched["pit_recal_by_row"] is None

    with pytest.raises(ValueError, match="prepool_over collapsed on at least one fold"):
        _crossfit(monkeypatch, splits, collapse_on=1)
