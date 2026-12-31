"""meditate's report: the wide ``model_stats`` row, its gate layer and the warn-only ship gate.

The wide row tolerates None-valued diagnostics: ``step_select_distribution`` once stored
``marginal_shape = None`` on SkewNormal cells, and ``float(None)`` crashed
``meditate --bypass-withholding`` on NBA FG3A after Optuna completed. The gate layer binds a
cell's gates to the exact model-strategy artifact its test set came from. A served cell whose
fresh offline gates fail is *reported*, never pruned (the cull is the human's decision), and a
served cell at the temperature cap is reported though every gate passes.
"""

import math
import sys
from unittest import mock
from unittest.mock import MagicMock

import pandas as pd
import pytest

from sportstradamus.helpers.io import market_file_slug
from sportstradamus.training import cli as training_cli
from sportstradamus.training.model_strategy import (
    artifact_identity_columns,
    build_artifact_identity,
    get_strategy,
    resolve_report_identity,
    strategy_controls,
)
from sportstradamus.training.report import GATE_TWIN_COLUMNS, write_model_stats

report_module = sys.modules["sportstradamus.training.report"]


def _model_with_diag(diag: dict) -> dict:
    """Minimum filedict shape the report needs to produce a row."""
    return {
        "distribution": "SkewNormal",
        "metrics": {"model": {}, "book_baseline": {}},
        "diagnostics": diag,
        "params": {},
        "hist_gate": 0.0,
    }


def _reported_row(tmp_path, model: dict, league: str, market: str) -> pd.Series:
    """The cell's ``model_stats`` row as the report persists it, test sets read from ``tmp_path``."""
    stats = tmp_path / "model_stats.parquet"
    with (
        mock.patch.object(report_module, "_TEST_SETS_DIR", tmp_path),
        mock.patch.object(report_module, "MODEL_STATS_PATH", stats),
        mock.patch.object(report_module, "MODEL_STATS_CSV_PATH", stats.with_suffix(".csv")),
    ):
        write_model_stats({league: {market: model}}, {}, {}, {league: {market: "devel"}})
    return pd.read_parquet(stats).iloc[0]


def test_wide_row_handles_none_marginal_shape(tmp_path):
    """The canonical NBA FG3A failure mode — `marginal_shape=None` must coerce to NaN."""
    model = _model_with_diag(
        {
            "marginal_shape": None,
            "model_shape": 1.0,
            "empirical_shape": 1.0,
        }
    )

    row = _reported_row(tmp_path, model, "NBA", "FG3A")

    assert math.isnan(row["marginal_shape"])
    assert row["model_shape"] == 1.0
    assert row["empirical_shape"] == 1.0


def test_wide_row_surfaces_generic_strategy_identity(tmp_path):
    model = _model_with_diag({"model_shape": 1.0, "empirical_shape": 1.0})
    identity = mock.Mock(
        strategy_slug="affine-groupcdf-bookpool-v1",
        structural_strategy="affine-groupcdf-bookpool-v1",
        signature="canonical-signature",
        implementation_version=2,
        artifact_schema_version=3,
        status="active",
        controls_json='{"dist":"SkewNormal"}',
        corner_fingerprint="corner-fingerprint",
        matrix_hash="matrix-sha256",
        split_fingerprint="split-sha256",
    )
    with mock.patch(
        "sportstradamus.training.report.resolve_report_identity", return_value=identity
    ) as resolve_identity:
        row = _reported_row(tmp_path, model, "NFL", "rushing yards")

    resolve_identity.assert_called_once_with(model, league="NFL", market="rushing yards")
    assert {
        "strategy_slug": row["strategy_slug"],
        "structural_strategy": row["structural_strategy"],
        "strategy_signature": row["strategy_signature"],
        "strategy_implementation_version": row["strategy_implementation_version"],
        "artifact_schema_version": row["artifact_schema_version"],
        "strategy_status": row["strategy_status"],
        "strategy_controls_json": row["strategy_controls_json"],
        "strategy_corner_fingerprint": row["strategy_corner_fingerprint"],
        "strategy_matrix_hash": row["strategy_matrix_hash"],
        "strategy_split_fingerprint": row["strategy_split_fingerprint"],
    } == {
        "strategy_slug": identity.strategy_slug,
        "structural_strategy": identity.structural_strategy,
        "strategy_signature": identity.signature,
        "strategy_implementation_version": identity.implementation_version,
        "artifact_schema_version": identity.artifact_schema_version,
        "strategy_status": identity.status,
        "strategy_controls_json": identity.controls_json,
        "strategy_corner_fingerprint": identity.corner_fingerprint,
        "strategy_matrix_hash": identity.matrix_hash,
        "strategy_split_fingerprint": identity.split_fingerprint,
    }


def test_wide_row_skips_an_invalid_structural_identity_without_aborting(tmp_path, caplog):
    """A pickle whose identity no longer validates costs its own row's gates, not the run.

    ``report`` rescans every cell on disk after each one trains, so a pickle written
    before its strategy's canonical signature changed used to abort the very
    ``meditate --force`` that was retraining it — 23 cells were in that state after a
    signature bump. Nulling the identity columns is also the safer of the two outcomes:
    the gates stay ``<NA>`` so the cell cannot ship on stale artifacts, whereas the raise
    left the previous ``model_stats.parquet`` standing with whatever ``ship`` it last had.
    """
    model = _model_with_diag({"model_shape": 1.0, "empirical_shape": 1.0})
    with (
        mock.patch(
            "sportstradamus.training.report.resolve_report_identity",
            side_effect=ValueError("stale structural strategy identity"),
        ),
        caplog.at_level("WARNING"),
    ):
        row = _reported_row(tmp_path, model, "NFL", "rushing yards")

    assert row["strategy_slug"] is None and row["strategy_signature"] is None
    assert row["ship"] is pd.NA
    assert all(row[f"g{n}_pass"] is pd.NA for n in range(1, 7))
    assert "NFL/rushing yards" in caplog.text
    assert "stale structural strategy identity" in caplog.text


def _test_set_frame(identity=None) -> pd.DataFrame:
    frame = pd.DataFrame({"MeanYr": [1.0, 2.0], "Result": [1.0, 2.0], "Blended_EV": [1.0, 2.0]})
    if identity is None:
        return frame
    for column, value in artifact_identity_columns(identity.as_model_blob()).items():
        frame[column] = value
    spec = get_strategy(identity.strategy_slug)
    for column in spec.required_columns:
        frame[column] = identity.strategy_slug if column == spec.legacy_csv_identity_column else "x"
    return frame


def _test_set_path(tmp_path, league: str, market: str):
    return tmp_path / f"{market_file_slug(league, market)}.csv"


def _base_identity(controls_index: int = 0, matrix_hash: str = "matrix-a"):
    spec = get_strategy("SkewNormal")
    return build_artifact_identity(
        spec.slug,
        "NBA",
        "FGA",
        strategy_controls(spec)[controls_index],
        matrix_hash=matrix_hash,
    )


@pytest.fixture
def report_caplog(caplog):
    # report's logger sets propagate=False (helpers.get_logger), so caplog's root
    # handler never sees its records — attach the handler to that logger directly.
    report_module.logger.addHandler(caplog.handler)
    yield caplog
    report_module.logger.removeHandler(caplog.handler)


def _only_warning(caplog) -> str:
    (record,) = [r for r in caplog.records if r.levelname == "WARNING"]
    return record.getMessage()


@pytest.mark.parametrize(
    "test_identity",
    [_base_identity(1), _base_identity(matrix_hash="matrix-b")],
    ids=["different-corner", "different-matrix"],
)
def test_gate_layer_skips_same_cell_different_generic_identity(
    tmp_path, report_caplog, test_identity
):
    _test_set_frame(test_identity).to_csv(_test_set_path(tmp_path, "NBA", "FGA"), index=False)
    with (
        mock.patch.object(report_module, "resolve_report_identity", return_value=_base_identity()),
        mock.patch.object(report_module, "compute_gates") as compute,
    ):
        row = _reported_row(tmp_path, _model_with_diag({}), "NBA", "FGA")
    compute.assert_not_called()
    assert row["ship"] is pd.NA
    warning = _only_warning(report_caplog)
    assert "NBA/FGA" in warning
    assert "model/test-set strategy identity mismatch" in warning


@pytest.mark.parametrize(
    "csv_text", ["MeanYr,Result,Blended_EV\n1,2,3\n4,5,6,7,8\n", ""], ids=["ragged", "truncated"]
)
def test_gate_layer_skips_unreadable_test_set(tmp_path, report_caplog, csv_text):
    """A copy interrupted mid-write leaves a CSV pandas cannot parse (ParserError) or an empty
    file (EmptyDataError). Both must warn and skip, not abort the run training every other cell.
    """
    _test_set_path(tmp_path, "NBA", "FGA").write_text(csv_text)
    with (
        mock.patch.object(report_module, "resolve_report_identity", return_value=_base_identity()),
        mock.patch.object(report_module, "compute_gates") as compute,
    ):
        row = _reported_row(tmp_path, _model_with_diag({}), "NBA", "FGA")
    compute.assert_not_called()
    assert row["ship"] is pd.NA
    warning = _only_warning(report_caplog)
    assert "NBA/FGA" in warning
    assert "retrain this cell" in warning
    assert "\n" not in warning  # pandas' ParserError text is multi-line; the log line is not


# What a stubbed gate layer hands back: a ship verdict and the values the table repeats.
_PASSING_GATES = {"ship": True, **dict.fromkeys(GATE_TWIN_COLUMNS.values(), 0.01)}


@pytest.mark.parametrize("generic", [False, True], ids=["legacy", "generic"])
def test_gate_layer_allows_matching_model_and_test_set(tmp_path, generic):
    identity = (
        _base_identity()
        if generic
        else resolve_report_identity({"distribution": "SkewNormal"}, "NBA", "FGA")
    )
    _test_set_frame(identity if generic else None).to_csv(
        _test_set_path(tmp_path, "NBA", "FGA"), index=False
    )
    with (
        mock.patch.object(report_module, "resolve_report_identity", return_value=identity),
        mock.patch.object(report_module, "compute_gates", return_value=_PASSING_GATES) as compute,
    ):
        row = _reported_row(tmp_path, _model_with_diag({}), "NBA", "FGA")
    compute.assert_called_once()
    assert bool(row["ship"]) is True


def test_the_tables_own_ece_and_g1_interval_columns_carry_the_gate_layers_values(tmp_path):
    """Seven columns the Lab and the ship-gate guide show stood blank beside the gate layer's
    own names for the same numbers. A value the gates could not compute stays a float blank."""
    identity = _base_identity()
    _test_set_frame(identity).to_csv(_test_set_path(tmp_path, "NBA", "FGA"), index=False)
    gates = {
        "ship": True,
        "g5_ece": 0.031,
        "g5_ece_null_bias": 0.012,
        "g5_ece_debiased": 0.019,
        "g1_brier_diff_ci_lo": -0.004,
        "g1_brier_diff_ci_hi": 0.002,
        "g1_brier_diff_ci_lo_oracle": None,
        "g1_brier_diff_ci_hi_oracle": -0.21,
    }
    with (
        mock.patch.object(report_module, "resolve_report_identity", return_value=identity),
        mock.patch.object(report_module, "compute_gates", return_value=gates),
    ):
        row = _reported_row(tmp_path, _model_with_diag({}), "NBA", "FGA")

    expected = {
        "ece_equal_mass": 0.031,
        "ece_null_bias": 0.012,
        "ece_debiased": 0.019,
        "g1_ci_lo": -0.004,
        "g1_ci_hi": 0.002,
        "g1_ci_lo_oracle": math.nan,
        "g1_ci_hi_oracle": -0.21,
    }
    assert row[list(expected)].to_dict() == pytest.approx(expected, nan_ok=True)
    assert isinstance(row["g1_ci_lo_oracle"], float)


def _stats(rows: list[dict]) -> pd.DataFrame:
    base = {
        "ship": True,
        "g4_pit_ks": 0.04,
        "g4_pit_ks_max": 0.05,
        "brier_skill_score": 0.01,
        "temperature": 2.0,
        **{f"g{i}_pass": True for i in range(1, 7)},
    }
    frame = pd.DataFrame([{**base, **row} for row in rows])
    return frame.astype({col: "boolean" for col in frame.columns if col.endswith("_pass")})


@pytest.fixture
def _warn_env(monkeypatch, tmp_path):
    def run(rows, active_markets, ship_config, loaded_leagues):
        stats_path = tmp_path / "model_stats.parquet"
        _stats(rows).to_parquet(stats_path, engine="pyarrow", index=False)
        monkeypatch.setattr(training_cli, "MODEL_STATS_PATH", stats_path)
        pruned = []
        monkeypatch.setattr(
            training_cli, "prune_model_pickle", lambda lg, mkt: pruned.append((lg, mkt))
        )
        training_cli.warn_ship_gate(active_markets, ship_config, loaded_leagues, MagicMock())
        return pruned

    return run


def test_failing_served_cell_warns_with_its_gates_and_never_prunes(_warn_env, capsys):
    rows = [
        {
            "league": "NBA",
            "market": "PTS",
            "ship": False,
            "g4_pass": False,
            "g6_pass": pd.NA,  # scorecard never wrote it: NA reads as not passing
            "g4_pit_ks": 0.081,
            "brier_skill_score": -0.002,
        },
        {"league": "NBA", "market": "AST"},  # shipping cell stays out of the table
    ]
    pruned = _warn_env(
        rows,
        {"NBA": ["PTS", "AST"]},
        {"NBA": {"PTS": "ratio_meanyr", "AST": "ratio_meanyr"}},
        {"NBA"},
    )
    out = capsys.readouterr().out
    assert "SHIP-GATE WARNINGS" in out
    assert "still serving" in out
    assert "NBA PTS" in out
    assert "g4 g6" in out
    assert "0.081" in out
    assert "NBA AST" not in out
    assert 'set "shipped": "withheld"' in out
    assert pruned == []


def test_withheld_and_unloaded_cells_are_excluded(_warn_env, capsys):
    rows = [
        {"league": "NBA", "market": "PTS", "ship": False, "g4_pass": False},
        {"league": "NFL", "market": "passing yards", "ship": False, "g4_pass": False},
    ]
    pruned = _warn_env(
        rows,
        {"NBA": ["PTS"], "NFL": ["passing yards"]},
        # NBA PTS withheld on this branch; NFL served but its league was not loaded this run.
        {"NBA": {"PTS": training_cli.WITHHELD}, "NFL": {"passing yards": "ratio_meanyr"}},
        {"NBA"},
    )
    assert "SHIP-GATE WARNINGS" not in capsys.readouterr().out
    assert pruned == []


def test_capped_temperature_warns_though_every_gate_passes(_warn_env, capsys):
    rows = [
        {"league": "NFL", "market": "attempts", "temperature": 9.99999},
        {"league": "NFL", "market": "completions", "temperature": 5.84},
    ]
    pruned = _warn_env(
        rows,
        {"NFL": ["attempts", "completions"]},
        {"NFL": {"attempts": "ratio_meanyr", "completions": "ratio_meanyr"}},
        {"NFL"},
    )
    out = capsys.readouterr().out
    assert "NFL attempts" in out
    assert "T=10.0 (cap)" in out
    assert "NFL completions" not in out
    assert pruned == []
