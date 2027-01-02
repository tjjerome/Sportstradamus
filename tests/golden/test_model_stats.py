"""Pins for ``model_stats.parquet``: its writer and the one-league merge that sends it.

``training/report.py:write_model_stats`` writes the wide one-row-per-cell schema: each
``(league, market)`` pair emits a single row carrying the model's validation-set metrics, the
book baseline counterparts, the per-cell diagnostics and hyperparameters, and pd.NA placeholders
for the ship-gate columns ``training.gate_rows.compute_gates`` populates in a second pass.

``scripts/build_league_only_serving.py`` is the merge behind ``scripts/sync_to_prod.sh
--league``. ``book_weights.json``, ``stat_calibration.json`` and ``model_stats.parquet`` each
hold every league; the merge must hand production back its own entries for every league but the
one being sent, or a one-league send carries the other leagues' values along with it.
"""

from __future__ import annotations

import importlib.util
import json
import math
import pickle
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.training import config
from sportstradamus.training import report as report_module
from sportstradamus.training.report import write_model_stats


def _model_metrics(brier: float = 0.20) -> dict:
    return {
        "brier_score": brier,
        "log_loss": 0.65,
        "roc_auc": 0.62,
        "expected_calibration_error": 0.02,
        "accuracy": 0.58,
        "precision_over": 0.60,
        "precision_under": 0.55,
        "predicted_over_rate": 0.51,
        "empirical_over_rate": 0.49,
        "prediction_std": 0.08,
        "nll": 0.65,
    }


def _make_model(*, with_book: bool = True, brier: float = 0.197) -> dict:
    book = _model_metrics(brier=0.218) if with_book else None
    bss = 1 - (brier / max(book["brier_score"], 1e-9)) if book is not None else float("nan")
    ks = max(0.0, min(1.0, bss)) if math.isfinite(bss) else float("nan")
    return {
        "distribution": "Gamma",
        "cv": 0.5,
        "std": 1.0,
        "hist_gate": 0.01,
        "stats": {
            "Accuracy": [0.50, 0.55, 0.58],
            "Over Prec": [0.50, 0.55, 0.60],
            "Under Prec": [0.50, 0.55, 0.55],
            "Over%": [0.49, 0.50, 0.51],
            "Sharpness": [0.04, 0.06, 0.08],
            "NLL": [0.70, 0.67, 0.65],
        },
        "metrics": {
            "model": _model_metrics(brier=brier),
            "book_baseline": book,
            "brier_skill_score": float(bss),
            "kelly_shrinkage": float(ks),
        },
        "diagnostics": {
            "model_weight": 0.30,
            "shape_label": "alpha",
            "start_shape": 1.0,
            "model_shape": 1.1,
            "empirical_shape": 1.0,
            "ev_minus_line": 0.05,
            "median_ev_diff": 0.04,
            "frac_ev_gt_line": 0.55,
            "over_pct_ev_gt": 0.60,
            "over_pct_ev_lt": 0.40,
            "cf_over_pct": 0.50,
            "dispersion_cal": 1.0,
            "marginal_shape": 1.0,
            "shape_ceiling": 2.0,
            "model_ev": 220.0,
            "mean_line": 215.0,
            "result_mean": 218.0,
            "plain_mse_ratio": 0.97,
            "plain_mse_ratio_priced": 0.98,
            "plain_rounds": 612,
        },
        "params": {
            "opt_rounds": 100,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "min_child_samples": 20,
            "lambda_l1": 0.1,
            "lambda_l2": 0.1,
        },
    }


@pytest.fixture
def patched_paths(tmp_path):
    parquet = tmp_path / "model_stats.parquet"
    csv = tmp_path / "model_stats.csv"
    with (
        mock.patch.object(report_module, "MODEL_STATS_PATH", parquet),
        mock.patch.object(report_module, "MODEL_STATS_CSV_PATH", csv),
    ):
        yield parquet, csv


def test_writes_one_row_per_cell(patched_paths):
    parquet, csv = patched_paths
    league_models = {"NFL": {"player_pass_yds": _make_model()}}
    write_model_stats(
        league_models,
        {"NFL": {"player_pass_yds": 0.5}},
        {"NFL": {"player_pass_yds": 1.0}},
        {"NFL": {"player_pass_yds": "devel"}},
    )

    df = pd.read_parquet(parquet)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["league"] == "NFL"
    assert row["market"] == "player_pass_yds"
    assert row["distribution"] == "Gamma"
    assert row["shipped"] == "devel"
    assert row["brier_book"] == pytest.approx(0.218)
    assert row["brier_model"] == pytest.approx(0.197)
    assert row["brier_skill_score"] == pytest.approx(1 - 0.197 / 0.218)
    assert row["kelly_shrinkage"] == pytest.approx(1 - 0.197 / 0.218)
    assert row["log_loss_model"] == pytest.approx(0.65)
    assert row["log_loss_book"] == pytest.approx(0.65)
    assert row["nll"] == pytest.approx(0.65)
    assert row["roc_auc"] == pytest.approx(0.62)
    assert row["accuracy"] == pytest.approx(0.58)
    assert row["model_weight"] == pytest.approx(0.30)
    assert row["model_shape"] == pytest.approx(1.1)
    assert row["shape_ratio"] == pytest.approx(1.1)
    assert row["mean_ev_diff"] == pytest.approx(0.05)
    assert row["cv"] == pytest.approx(0.5)
    assert row["std"] == pytest.approx(1.0)
    assert row["historical_zero_rate"] == pytest.approx(0.01)
    assert row["hp_rounds"] == pytest.approx(100)
    assert row["hp_leaves"] == pytest.approx(31)
    assert row["plain_mse_ratio"] == pytest.approx(0.97)
    assert row["plain_mse_ratio_priced"] == pytest.approx(0.98)
    assert row["plain_rounds"] == pytest.approx(612)
    # Ship-gate columns are populated by training.gate_rows.compute_gates;
    # at write time they're NaN / pd.NA.
    assert math.isnan(row["ece_equal_mass"])
    assert math.isnan(row["g1_brier_diff_mean"])
    assert math.isnan(row["g5_ece_debiased"])
    assert pd.isna(row["g1_pass"])
    assert pd.isna(row["g1_book_thin"])
    assert df["g1_book_thin"].dtype == "boolean"
    assert pd.isna(row["ship"])

    # CSV mirror is rewritten alongside the parquet.
    assert csv.is_file()
    csv_df = pd.read_csv(csv)
    assert len(csv_df) == 1
    assert csv_df.iloc[0]["brier_skill_score"] == pytest.approx(1 - 0.197 / 0.218)


def test_report_keeps_the_stored_calibration_a_legacy_pickle_lacks(
    patched_paths, tmp_path, monkeypatch
):
    models = tmp_path / "models"
    models.mkdir()
    legacy = _make_model()
    del legacy["std"], legacy["hist_gate"]
    for market in ("AST", "BLK"):
        (models / f"NBA_{market}.mdl").write_bytes(pickle.dumps(legacy))
    calibration = tmp_path / "config" / "stat_calibration.json"
    calibration.parent.mkdir()
    stored = {"cv": 0.5, "std": 2.5, "zi": 0.15}
    calibration.write_text(json.dumps({"NBA": {"AST": stored}}))
    monkeypatch.setattr(report_module.pkg_resources, "files", lambda _package: tmp_path)
    monkeypatch.setattr(config, "_STAT_CAL_PATH", calibration)

    report_module.report()

    assert json.loads(calibration.read_text())["NBA"] == {
        "AST": stored,
        "BLK": {"cv": 0.5, "std": None, "zi": None},
    }
    rows = pd.read_parquet(patched_paths[0]).set_index("market")
    assert rows.loc["AST", "std"] == 2.5
    assert math.isnan(rows.loc["BLK", "std"])
    assert rows["historical_zero_rate"].isna().all()


def test_missing_book_baseline_nans(patched_paths):
    league_models = {"NFL": {"m": _make_model(with_book=False)}}
    write_model_stats(league_models, {}, {})
    df = pd.read_parquet(patched_paths[0])
    row = df.iloc[0]
    assert math.isnan(row["brier_book"])
    assert math.isnan(row["log_loss_book"])
    assert math.isnan(row["brier_skill_score"])
    assert math.isnan(row["kelly_shrinkage"])
    # Model-side metrics still populate.
    assert row["brier_model"] == pytest.approx(0.197)


def test_pickle_trained_before_the_plain_baseline_reads_nan(patched_paths):
    """Every pickle on disk before the plain baseline lacks its keys; report must not choke."""
    model = _make_model()
    for key in ("plain_mse_ratio", "plain_mse_ratio_priced", "plain_rounds"):
        del model["diagnostics"][key]
    write_model_stats({"NFL": {"m": model}}, {}, {})
    row = pd.read_parquet(patched_paths[0]).iloc[0]
    assert math.isnan(row["plain_mse_ratio"])
    assert math.isnan(row["plain_mse_ratio_priced"])
    assert math.isnan(row["plain_rounds"])


def test_refit_columns_fill_only_for_a_refit_pickle(patched_paths):
    """A refit pickle reports its refit; a pickle serving its 70 % fit leaves the columns blank."""
    refit = _make_model() | {
        "refit_through": "2026-11-22",
        "refit_rows": 1200,
        "refit_rounds": {"model": 30, "mean_anchor": 194},
        "sibling_booster_sha256": {"model": "a" * 64, "mean_anchor": "b" * 64},
    }
    write_model_stats({"NFL": {"refit": refit, "sibling": _make_model()}}, {}, {})
    rows = pd.read_parquet(patched_paths[0]).set_index("market")
    assert rows.loc["refit", "refit_through"] == "2026-11-22"
    assert rows.loc["refit", "refit_rows"] == 1200
    assert rows.loc["refit", "refit_rounds"] == 30
    assert rows.loc["sibling", ["refit_through", "refit_rows", "refit_rounds"]].isna().all()


def test_default_shipped_is_withheld(patched_paths):
    """Cells absent from the stat_shipped map default to ``"withheld"``."""
    league_models = {"NFL": {"m": _make_model()}}
    write_model_stats(league_models, {}, {})  # no stat_shipped argument
    df = pd.read_parquet(patched_paths[0])
    assert df.iloc[0]["shipped"] == "withheld"


_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_league_only_serving.py"
_SPEC = importlib.util.spec_from_file_location(_SCRIPT.stem, _SCRIPT)
merge = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(merge)

_PROD_JSON = {
    "MLB": {"hits": {"draftkings": 0.5, "fanduel": 0.5}},
    "NFL": {"yards": {"draftkings": 0.4}, "passing yards": {"fanduel": 1.0}},
    "NHL": {"shots": {"fanduel": 1.0}},
}
_HERE_JSON = {
    "NFL": {"yards": {"draftkings": 0.7, "fanduel": 0.3}},
    "MLB": {"hits": {"draftkings": 0.9}},
}
_PROD_STATS = pd.DataFrame(
    {
        "league": ["MLB", "NFL", "NFL", "NHL"],
        "market": ["hits", "yards", "passing yards", "shots"],
        "model_weight": [0.5, 0.53, 0.9, None],
        "ship": [True, False, False, True],
    }
)
_HERE_STATS = pd.DataFrame(
    {
        "league": ["NFL", "MLB", "NFL"],
        "market": ["yards", "hits", "targets"],
        "model_weight": [1.0, 0.1, None],
        "ship": [True, False, True],
    }
)


@pytest.fixture
def boxes(tmp_path: Path) -> tuple[Path, Path]:
    """The training box's data folder and a folder of production's copies."""
    here, prod = tmp_path / "here", tmp_path / "prod"
    (here / "config").mkdir(parents=True)
    (here / "training").mkdir()
    prod.mkdir()
    for name in ("book_weights.json", "stat_calibration.json"):
        (here / "config" / name).write_text(json.dumps(_HERE_JSON))
        (prod / name).write_text(json.dumps(_PROD_JSON))
    _HERE_STATS.to_parquet(here / "training" / "model_stats.parquet", index=False)
    _PROD_STATS.to_parquet(prod / "model_stats.parquet", index=False)
    return here, prod


def test_merge_json_replaces_one_league_and_keeps_production_for_the_rest(boxes, tmp_path):
    here, prod = boxes
    merged_path = tmp_path / "merged.json"

    proof_passed = merge._merge_json(
        "NFL",
        here / "config" / "book_weights.json",
        prod / "book_weights.json",
        merged_path,
        trailing_newline=True,
    )

    expected = {"MLB": _PROD_JSON["MLB"], "NFL": _HERE_JSON["NFL"], "NHL": _PROD_JSON["NHL"]}
    assert merged_path.read_text() == json.dumps(expected, indent=4) + "\n"
    assert proof_passed


def test_merge_stats_replaces_one_league_rows_and_keeps_production_for_the_rest(boxes, tmp_path):
    here, prod = boxes

    proof_passed = merge._merge_stats(
        "NFL", here / "training" / "model_stats.parquet", prod / "model_stats.parquet", tmp_path
    )

    expected = pd.DataFrame(
        {
            "league": ["MLB", "NFL", "NFL", "NHL"],
            "market": ["hits", "yards", "targets", "shots"],
            "model_weight": [0.5, 1.0, None, None],
            "ship": [True, True, True, True],
        }
    )
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "model_stats.parquet"), expected)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "model_stats.csv"), expected)
    assert proof_passed


def test_merge_stats_takes_columns_the_training_box_added(boxes, tmp_path):
    """A retrain adds report columns before production's table has them."""
    here, prod = boxes
    retrained = _HERE_STATS.copy()
    retrained.insert(2, "book_citl_offline", [0.02, -0.01, None])
    retrained["g1_book_thin"] = pd.array([False, True, True], dtype="boolean")
    retrained.to_parquet(here / "training" / "model_stats.parquet", index=False)

    proof_passed = merge._merge_stats(
        "NFL", here / "training" / "model_stats.parquet", prod / "model_stats.parquet", tmp_path
    )

    expected = pd.DataFrame(
        {
            "league": ["MLB", "NFL", "NFL", "NHL"],
            "market": ["hits", "yards", "targets", "shots"],
            "book_citl_offline": [None, 0.02, None, None],
            "model_weight": [0.5, 1.0, None, None],
            "ship": [True, True, True, True],
            "g1_book_thin": pd.array([None, False, True, None], dtype="boolean"),
        }
    ).astype({"book_citl_offline": float})
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "model_stats.parquet"), expected)
    assert proof_passed


def test_merge_stats_refuses_an_added_column_that_cannot_hold_a_missing_value(boxes, tmp_path):
    """A plain bool cast over the other leagues' blank rows would read True on every one."""
    here, prod = boxes
    for added in ([True, False, True], [3, 1, 2]):
        _HERE_STATS.assign(new_gate=added).to_parquet(
            here / "training" / "model_stats.parquet", index=False
        )

        assert not merge._merge_stats(
            "NFL", here / "training" / "model_stats.parquet", prod / "model_stats.parquet", tmp_path
        )
        assert not (tmp_path / "model_stats.parquet").exists()


def test_merge_stats_refuses_a_shared_column_typed_differently(boxes, tmp_path):
    here, prod = boxes
    _HERE_STATS.assign(ship=[1, 0, 1]).to_parquet(
        here / "training" / "model_stats.parquet", index=False
    )

    assert not merge._merge_stats(
        "NFL", here / "training" / "model_stats.parquet", prod / "model_stats.parquet", tmp_path
    )
    assert not (tmp_path / "model_stats.parquet").exists()


def test_cli_exits_nonzero_when_production_has_a_column_the_training_box_lacks(boxes, tmp_path):
    """``sync_to_prod.sh`` sends only on exit 0, so an unmerged table must not exit 0."""
    here, prod = boxes
    _PROD_STATS.assign(retired_column=0.0).to_parquet(prod / "model_stats.parquet", index=False)
    out_dir = tmp_path / "merged"

    result = CliRunner().invoke(
        merge.main,
        [
            "--league",
            "NFL",
            "--here-dir",
            str(here),
            "--prod-dir",
            str(prod),
            "--out-dir",
            str(out_dir),
        ],
    )

    assert result.exit_code == 1
    assert "FAIL" in result.output
    assert not (out_dir / "model_stats.parquet").exists()
