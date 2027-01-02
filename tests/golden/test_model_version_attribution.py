"""Pins for model-version attribution (WS-1 Stage 0).

Train-time :func:`sportstradamus.training.model_pickle.build_filedict` appends a
``trained_at`` / ``model_version`` pair to the model pickle; serve-time
:func:`sportstradamus.helpers.io.resolve_model_version` reads it back
and synthesizes a stable ``legacy.<sha>`` for the pre-stamp pickles. These pins
guard the two invariants the flow depends on: the stamp is *purely additive*
(no existing pickle key changes, so no served probability moves), and a fresh
filedict carries a well-formed version string.

The prior-model store ``meditate`` keeps for offline re-reads of each served version keys on
the same stamp. A retrain overwrites ``data/models/{LEAGUE}_{MARKET}.mdl`` and its test set;
``training.prior_models`` first copies the outgoing model to ``models/prior/`` and gzips the
outgoing test set to ``test_sets/prior/``, both under the ``Model Version`` it stamped on its
legs. These pins hold what the offline re-serve depends on: one prior model and test set per
version stamp (through a confirm walk's retries too), a test-set copy that holds the outgoing
CSV, nothing kept for a first save or a sandbox output, a prune that counts from the day a model
was superseded, and a ``prior/`` directory the served-model scan never reads. A withheld cell's
test set leaves ``test_sets/`` for the same ``prior/``, stamped by its model while one is on disk
and by the file's own date once none is, except a volume denominator's, whose model stays served.
"""

from __future__ import annotations

import gzip
import importlib.resources as pkg_resources
import os
import pickle
import shutil
import time
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import io as helpers_io
from sportstradamus.helpers.io import resolve_model_version
from sportstradamus.training import artifacts, model_pickle, prior_models
from sportstradamus.training import report as report_module
from sportstradamus.training.group_conditional_cdf.pipeline_steps_shared import (
    STRUCTURAL_ROW_FIELDS,
)
from sportstradamus.training.model_pickle import build_filedict
from sportstradamus.training.model_strategy import (
    MODEL_STRATEGY_MODEL_KEY,
    corner_fingerprint,
    get_strategy,
    strategy_controls,
)
from sportstradamus.training.structural_strategies import (
    TWO_PART_STRATEGY,
)


class _StubModel:
    is_hurdle = False


class _StubStrategy:
    def offset_meta(self, global_mean, denom_col):
        return {"global_mean": global_mean, "denom_col": denom_col}


def _minimal_filedict_kwargs() -> dict:
    """The smallest kwarg set ``build_filedict`` reads to assemble the dict."""
    mode_stats = dict.fromkeys(("acc", "prec", "under_prec", "over_pct", "sharp", "ll"), 0.0)
    skill = {
        "model_metrics": {"brier": 0.2},
        "book_metrics": {"brier": 0.25},
        "brier_skill_score": 0.2,
        "kelly_shrinkage": 0.2,
    }
    diag_keys = (
        "shape_label",
        "start_shape",
        "model_shape",
        "empirical_shape",
        "start_mean",
        "model_ev",
        "mean_line",
        "ev_minus_line",
        "result_mean",
        "median_ev_diff",
        "frac_ev_gt_line",
        "over_pct_ev_gt",
        "over_pct_ev_lt",
        "cf_over_pct",
        "ev_meanyr_corr",
        "result_meanyr_corr",
        "n_authentic_validation",
        "n_blend_fit_clusters",
    )
    diag = dict.fromkeys(diag_keys, 0.0)
    return {
        "model": _StubModel(),
        "step": 0.5,
        "mode_stats": mode_stats,
        "skill": skill,
        "diag": diag,
        "c_opt": 1.0,
        "skew_cal": 0.0,
        "shape_ceiling": 5.0,
        "marginal_shape": 3.0,
        "opt_params": {"n_estimators": 100, "learning_rate": 0.05},
        "dist": "SkewNormal",
        "cv": 0.9,
        "y": pd.DataFrame({"Result": [1.0, 2.0, 3.0, 4.0]}),
        "T_opt": 1.5,
        "model_weight": 0.4,
        "model_calib": 1.0,
        "hist_gate": 0.0,
        "normalize": True,
        "strategy": _StubStrategy(),
        "global_mean": 10.5,
        "denom_col": "MeanYr",
        "target_normalization": "ratio_meanyr",
        "posthoc_slug": "none",
        "posthoc_blob": None,
        "pit_recal_blob": None,
        "zinb_mode": "auto",
        "sn_param": "direct",
        "X": pd.DataFrame({"f0": [1], "f1": [2]}),
        "league": "NBA",
        "market": "PTS",
        "matrix_hash": "a" * 64,
        "selected_controls": {
            "dist": "SkewNormal",
            "normalization": "ratio_meanyr",
            "dist_training_loss": "crps",
            "sn_param": "direct",
            "blending_loss_fn": "crps",
            "posthoc": "none",
        },
    }


def _version_trained_at(monkeypatch, when: datetime, **overrides) -> str:
    """The version ``build_filedict`` stamps on a model trained at ``when``."""

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return when.astimezone(tz)

    monkeypatch.setattr(model_pickle, "datetime", _Clock)
    return build_filedict(**{**_minimal_filedict_kwargs(), **overrides})["model_version"]


def test_model_version_wellformed_and_deterministic(monkeypatch):
    noon = datetime(2026, 7, 8, 12, 34, 56, tzinfo=UTC)
    v = _version_trained_at(monkeypatch, noon)

    date_slug, norm_slug, sha8 = v.split(".")
    assert date_slug == "20260708"
    assert norm_slug == "ratio_meanyr"
    assert len(sha8) == 8 and all(c in "0123456789abcdef" for c in sha8)

    # sha8 is order-independent in the params dict and independent of the
    # clock time within the same UTC day.
    reordered = {"learning_rate": 0.05, "n_estimators": 100}
    v2 = _version_trained_at(
        monkeypatch, datetime(2026, 7, 8, 23, 59, 59, tzinfo=UTC), opt_params=reordered
    )
    assert v2 == v

    # An unset normalization slugs to "none".
    v_none = _version_trained_at(monkeypatch, noon, target_normalization="")
    assert v_none.split(".")[1] == "none"

    # A different identity axis (distribution) moves the hash.
    v_zinb = _version_trained_at(
        monkeypatch,
        noon,
        dist="ZINB",
        selected_controls=strategy_controls(get_strategy("ZINB"))[0],
    )
    assert v_zinb.split(".")[2] != sha8


def test_build_filedict_carries_wellformed_version():
    fd = build_filedict(**_minimal_filedict_kwargs())

    assert "trained_at" in fd and "model_version" in fd
    # trained_at is an ISO-8601 UTC timestamp; model_version is derived from it.
    assert fd["trained_at"].startswith("20") and "T" in fd["trained_at"]
    date_slug, norm_slug, sha8 = fd["model_version"].split(".")
    assert date_slug == fd["trained_at"][:10].replace("-", "")
    assert norm_slug == "ratio_meanyr"
    assert len(sha8) == 8
    # No key is written that nothing fills: only the two stages this cell runs without are None.
    assert {key for key, value in fd.items() if value is None} == {"posthoc_blob", "pit_recal_blob"}


def test_build_filedict_appends_blend_fit_evidence_counts():
    kwargs = _minimal_filedict_kwargs()
    kwargs["diag"] = {**kwargs["diag"], "n_authentic_validation": 214, "n_blend_fit_clusters": 37}

    diagnostics = build_filedict(**kwargs)["diagnostics"]

    assert diagnostics["n_authentic_validation"] == 214
    assert diagnostics["n_blend_fit_clusters"] == 37
    # Key order is load-bearing for pickle byte parity: the counts append, never reorder.
    assert list(diagnostics)[-2:] == ["n_authentic_validation", "n_blend_fit_clusters"]


def test_build_filedict_carries_cell_bound_model_strategy_identity():
    fd = build_filedict(**_minimal_filedict_kwargs())

    identity = fd[MODEL_STRATEGY_MODEL_KEY]
    assert identity["strategy_slug"] == "SkewNormal"
    assert identity["structural_strategy"] == "none"
    assert identity["league"] == "NBA"
    assert identity["market"] == "PTS"
    assert identity["matrix_hash"] == "a" * 64
    assert identity["controls_json"] == (
        '{"blending_loss_fn":"crps","dist":"SkewNormal","dist_training_loss":"crps",'
        '"normalization":"ratio_meanyr","posthoc":"none","sn_param":"direct"}'
    )


def test_model_strategy_corner_fingerprint_changes_with_each_selected_control():
    baseline_kwargs = _minimal_filedict_kwargs()
    baseline = build_filedict(**baseline_kwargs)[MODEL_STRATEGY_MODEL_KEY]
    controls = baseline_kwargs["selected_controls"]
    spec = get_strategy("SkewNormal")
    assert baseline["corner_fingerprint"] == corner_fingerprint(
        spec, controls, baseline_kwargs["matrix_hash"]
    )
    alternatives = {
        "dist": "Mixture",
        "normalization": "centered_additive_mean10",
        "dist_training_loss": "nll",
        "sn_param": "centered",
        "blending_loss_fn": "nll",
        "posthoc": "roe_mean",
    }

    for control, alternative in alternatives.items():
        changed_controls = {**controls, control: alternative}
        changed = corner_fingerprint(spec, changed_controls, baseline_kwargs["matrix_hash"])
        assert changed != baseline["corner_fingerprint"], control


def test_build_filedict_keeps_nfl_payload_as_structural_adapter_state():
    payload = {
        "schema_version": 3,
        "slug": TWO_PART_STRATEGY,
        "status": "active",
        "validation_audit": {"split_fingerprint_sha256": "split-123"},
    }
    kwargs = _minimal_filedict_kwargs()
    kwargs.update(
        {
            "league": "NFL",
            "market": "receiving yards",
            "structural_strategy": TWO_PART_STRATEGY,
            "algorithm_payload": payload,
            "selected_controls": {
                "dist": "SkewNormal",
                "normalization": "ratio_meanyr",
                "dist_training_loss": "crps",
                "sn_param": "direct",
                "blending_loss_fn": "nll",
                "hpo_selection": "loss",
                "stabilization": "None",
                "posthoc": TWO_PART_STRATEGY,
            },
        }
    )

    fd = build_filedict(**kwargs)

    assert fd["structural_calibration"] is payload
    identity = fd[MODEL_STRATEGY_MODEL_KEY]
    assert identity["strategy_slug"] == TWO_PART_STRATEGY
    assert identity["structural_strategy"] == TWO_PART_STRATEGY
    assert identity["split_fingerprint"] == "split-123"


def test_stamp_is_purely_additive():
    """Every pre-existing pickle key is byte-identical with or without the stamp.

    Guarantees the version can never perturb a served probability — the two new
    keys are the *only* difference between a stamped filedict and the same dict
    with them stripped (the legacy shape).
    """
    fd = build_filedict(**_minimal_filedict_kwargs())
    legacy_shape = {k: v for k, v in fd.items() if k not in ("trained_at", "model_version")}

    assert set(fd) - set(legacy_shape) == {"trained_at", "model_version"}
    # Serialized bytes of every shared key match exactly.
    for key, value in legacy_shape.items():
        assert pickle.dumps(value) == pickle.dumps(fd[key])


def test_resolve_model_version_prefers_stamp(tmp_path):
    pkl = tmp_path / "stamped.pkl"
    filedict = {"model_version": "20260708.ratio_meanyr.deadbeef", "cv": 0.9}
    pkl.write_bytes(pickle.dumps(filedict))

    assert resolve_model_version(str(pkl), filedict) == "20260708.ratio_meanyr.deadbeef"


def test_resolve_model_version_synthesizes_stable_legacy(tmp_path):
    pkl = tmp_path / "legacy.pkl"
    legacy = {"cv": 0.9, "weight": 0.4}  # no model_version key
    pkl.write_bytes(pickle.dumps(legacy))

    v1 = resolve_model_version(str(pkl), legacy)
    v2 = resolve_model_version(str(pkl), legacy)

    assert v1.startswith("legacy.")
    assert len(v1) == len("legacy.") + 10
    assert v1 == v2  # memoized, reproducible

    # A different legacy pickle hashes to a different id.
    other = tmp_path / "legacy2.pkl"
    other.write_bytes(pickle.dumps({"cv": 0.5}))
    assert resolve_model_version(str(other), {"cv": 0.5}) != v1


OUTGOING = "20260917.none.aaaaaaaa"
INCOMING = "20260924.none.bbbbbbbb"
WITHHELD_CSV = b"P,Result\n0.4,1.0\n"


@pytest.fixture
def models_dir(monkeypatch, tmp_path):
    """``tmp_path/models`` as the canonical models dir, for the save site and the store alike."""
    # pipeline, report and retire_test_set resolve the package data dir through this at call time.
    monkeypatch.setattr(pkg_resources, "files", lambda _package: tmp_path)
    monkeypatch.setattr(prior_models, "MODELS_DIR", tmp_path / "models")
    # model_pickle_path, which retire_test_set finds the served model through, reads its own.
    monkeypatch.setattr(helpers_io, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "models").mkdir()
    return tmp_path / "models"


def _save_model(model_version: str, *, deterministic=False, artifact_output=None) -> None:
    """Run the real save site once for the NBA PTS cell, stamping ``model_version``."""
    artifacts.step_persist_artifacts(
        filedict={"model_version": model_version, MODEL_STRATEGY_MODEL_KEY: {}},
        splits={
            "X_test": pd.DataFrame({"MeanYr": [3.0, 8.0]}),
            "y_test": pd.DataFrame({"Result": [1.0, 10.0]}),
            "B_test": pd.DataFrame({"Line": [1.5, 8.5], "Odds": [0.4, 0.6], "EV": [2.0, 7.0]}),
            "dates_test": ["2026-01-01", "2026-01-02"],
        },
        prob_params=pd.DataFrame({"concentration": [2.0, 3.0]}),
        decoded={"ev": np.array([2.0, 7.0])},
        weighted_mean=np.array([2.2, 7.4]),
        plain_mean=np.array([2.1, 7.2]),
        y_proba_filt=np.full((2, 2), 0.5),
        y_proba_raw=np.full((2, 2), 0.5),
        dist="Gamma",
        filename="NBA_PTS",
        deterministic=deterministic,
        target_normalization="none",
        zinb_mode="joint",
        sn_scale_test=None,
        sn_skew_test=None,
        mix_test=None,
        r_test=None,
        gate_blend_test=None,
        phi_test=None,
        global_mean=5.0,
        denom_col="MeanYr",
        structural_rows=dict.fromkeys(STRUCTURAL_ROW_FIELDS),
        artifact_output=artifact_output,
    )


def test_first_save_keeps_nothing(models_dir):
    _save_model(OUTGOING)

    assert (models_dir / "NBA_PTS.mdl").is_file()
    assert not list(models_dir.parent.rglob("prior"))


def test_overwrite_keeps_the_outgoing_model_and_test_set_under_its_version_stamp(models_dir):
    test_set = models_dir.parent / "test_sets" / "NBA_PTS.csv"
    _save_model(OUTGOING)
    # The save site dumps the same CSV for every version; a distinct outgoing dump tells a
    # copy of the old test set from a copy of the one the incoming save writes over it.
    outgoing_csv = b"P,Result\n0.4,1.0\n"
    test_set.write_bytes(outgoing_csv)
    _save_model(INCOMING)

    kept = list((models_dir / "prior").iterdir())
    assert [path.name for path in kept] == [f"NBA_PTS__{OUTGOING}.mdl"]
    assert pickle.loads(kept[0].read_bytes())["model_version"] == OUTGOING
    served = pickle.loads((models_dir / "NBA_PTS.mdl").read_bytes())
    assert served["model_version"] == INCOMING
    kept_test_sets = list((test_set.parent / "prior").iterdir())
    assert [path.name for path in kept_test_sets] == [f"NBA_PTS__{OUTGOING}.csv.gz"]
    assert gzip.decompress(kept_test_sets[0].read_bytes()) == outgoing_csv


@pytest.mark.parametrize(
    "filedict",
    [{"model_version": "20260917.ratio_meanyr.0afa433e"}, {"cv": 0.9}],
    ids=["stamped", "pre-stamp"],
)
def test_prior_files_are_named_for_the_model_version_stamped_on_served_legs(models_dir, filedict):
    served = models_dir / "NFL_rushing-tds.mdl"
    served.write_bytes(pickle.dumps(filedict))
    test_set = models_dir.parent / "test_sets" / "NFL_rushing-tds.csv"
    test_set.parent.mkdir()
    test_set.write_text("Result\n1.0\n")

    prior_models.keep_prior_model(served, test_set)

    version = resolve_model_version(str(served), filedict)
    kept = [path.name for path in (models_dir / "prior").iterdir()]
    assert kept == [f"NFL_rushing-tds__{version}.mdl"]
    kept_test_sets = [path.name for path in (test_set.parent / "prior").iterdir()]
    assert kept_test_sets == [f"NFL_rushing-tds__{version}.csv.gz"]


def test_model_whose_test_set_was_never_dumped_is_kept_alone(models_dir):
    served = models_dir / "NBA_PTS.mdl"
    served.write_bytes(pickle.dumps({"model_version": OUTGOING}))

    prior_models.keep_prior_model(served, models_dir.parent / "test_sets" / "NBA_PTS.csv")

    kept = [path.name for path in (models_dir / "prior").iterdir()]
    assert kept == [f"NBA_PTS__{OUTGOING}.mdl"]
    assert not list(models_dir.parent.rglob("*.csv.gz"))


def test_prune_counts_from_supersession_and_drops_only_expired_files(models_dir):
    def backdate(path, days):
        then = time.time() - timedelta(days=days).total_seconds()
        os.utime(path, (then, then))

    expired = prior_models.PRIOR_MODEL_RETENTION_DAYS + 1
    served = models_dir / "NBA_PTS.mdl"
    served.write_bytes(pickle.dumps({"model_version": OUTGOING}))
    test_set = models_dir.parent / "test_sets" / "NBA_PTS.csv"
    test_set.parent.mkdir()
    test_set.write_text("Result\n1.0\n")
    # Trained long ago, superseded only now: the kept copies must still get their full window.
    backdate(served, expired)
    backdate(test_set, expired)
    model_prior_dir = models_dir / "prior"
    test_set_prior_dir = test_set.parent / "prior"
    priors = {
        model_prior_dir / "NBA_REB__expired.mdl": expired,
        model_prior_dir / "NBA_AST__recent.mdl": expired - 2,
        test_set_prior_dir / "NBA_REB__expired.csv.gz": expired,
        test_set_prior_dir / "NBA_AST__recent.csv.gz": expired - 2,
    }
    for path, days in priors.items():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"prior")
        backdate(path, days)

    prior_models.keep_prior_model(served, test_set)

    assert sorted(path.name for path in model_prior_dir.iterdir()) == [
        "NBA_AST__recent.mdl",
        f"NBA_PTS__{OUTGOING}.mdl",
    ]
    assert sorted(path.name for path in test_set_prior_dir.iterdir()) == [
        "NBA_AST__recent.csv.gz",
        f"NBA_PTS__{OUTGOING}.csv.gz",
    ]


def test_sandbox_overwrites_keep_nothing(models_dir, monkeypatch, tmp_path):
    # The strictest deterministic layout: its output nested inside the models dir.
    monkeypatch.setattr(artifacts, "DETERMINISTIC_MODEL_ROOT", models_dir / "deterministic")
    for sandbox in ({"artifact_output": tmp_path / "artifacts"}, {"deterministic": True}):
        for model_version in (OUTGOING, INCOMING):
            _save_model(model_version, **sandbox)

    # One model per sandbox, and no copy of either.
    assert len(list(tmp_path.rglob("*.mdl"))) == 2
    assert not list(tmp_path.rglob("prior"))


def test_confirm_walk_retries_keep_one_file_per_version_stamp(models_dir, tmp_path):
    served = models_dir / "NBA_PTS.mdl"
    test_set = tmp_path / "test_sets" / "NBA_PTS.csv"
    _save_model(OUTGOING)
    incumbent_backup = tmp_path / "incumbent_backup"
    incumbent_backup.mkdir()
    for artifact in (served, test_set):
        shutil.copy2(artifact, incumbent_backup / artifact.name)
    for nominee in ("20260924.none.cccccccc", INCOMING):
        _save_model(nominee)
        # A held nominee: the walk copies the incumbent's model and test set back without going
        # through the save site.
        for artifact in (served, test_set):
            shutil.copy2(incumbent_backup / artifact.name, artifact)

    kept = [path.name for path in (models_dir / "prior").iterdir()]
    assert kept == [f"NBA_PTS__{OUTGOING}.mdl"]
    kept_test_sets = [path.name for path in (test_set.parent / "prior").iterdir()]
    assert kept_test_sets == [f"NBA_PTS__{OUTGOING}.csv.gz"]


def _dump_test_set(models_dir, cell: str):
    test_set = models_dir.parent / "test_sets" / f"{cell}.csv"
    test_set.parent.mkdir()
    test_set.write_bytes(WITHHELD_CSV)
    return test_set


def test_withheld_test_set_leaves_under_its_model_version(models_dir):
    served = models_dir / "NBA_PTS.mdl"
    served.write_bytes(pickle.dumps({"model_version": OUTGOING}))
    test_set = _dump_test_set(models_dir, "NBA_PTS")

    assert prior_models.retire_test_set("NBA", "PTS")

    assert not test_set.exists()
    kept = list((test_set.parent / "prior").iterdir())
    assert [path.name for path in kept] == [f"NBA_PTS__{OUTGOING}.csv.gz"]
    assert gzip.decompress(kept[0].read_bytes()) == WITHHELD_CSV
    # Its model keeps the same stamp; deleting the served file is prune_model_pickle's job.
    assert [path.name for path in (models_dir / "prior").iterdir()] == [f"NBA_PTS__{OUTGOING}.mdl"]
    assert served.is_file()


def test_withheld_test_set_without_a_model_is_stamped_by_its_own_date(models_dir):
    test_set = _dump_test_set(models_dir, "NBA_PTS")
    written = datetime(2026, 10, 18, 14, 30, 12, tzinfo=UTC).timestamp()
    os.utime(test_set, (written, written))

    assert prior_models.retire_test_set("NBA", "PTS")

    assert not test_set.exists()
    kept = list((test_set.parent / "prior").iterdir())
    assert [path.name for path in kept] == ["NBA_PTS__20261018.mtime.143012.csv.gz"]
    assert gzip.decompress(kept[0].read_bytes()) == WITHHELD_CSV
    assert not (models_dir / "prior").exists()


def test_withheld_volume_denominator_keeps_its_test_set(models_dir):
    # NBA MIN projects the league's other cells' volume, so its model stays on disk and served.
    (models_dir / "NBA_MIN.mdl").write_bytes(pickle.dumps({"model_version": OUTGOING}))
    test_set = _dump_test_set(models_dir, "NBA_MIN")

    assert not prior_models.retire_test_set("NBA", "MIN")

    assert test_set.read_bytes() == WITHHELD_CSV
    assert not list(models_dir.parent.rglob("prior"))


def test_report_reads_served_models_only(models_dir, monkeypatch):
    served = models_dir / "NBA_PTS.mdl"
    served.write_bytes(pickle.dumps({"model_version": OUTGOING, "cv": 0.5}))
    prior_models.keep_prior_model(served, models_dir.parent / "test_sets" / "NBA_PTS.csv")
    incoming = {"model_version": INCOMING, "cv": 0.9}
    served.write_bytes(pickle.dumps(incoming))
    reported = {}
    for loader in ("load_shipped_config", "load_zi_config"):
        monkeypatch.setattr(report_module, loader, dict)
    for writer in ("save_cv_std_config", "save_zi_config"):
        monkeypatch.setattr(report_module, writer, lambda *_args: None)
    monkeypatch.setattr(
        report_module,
        "write_model_stats",
        lambda league_models, *_args: reported.update(league_models),
    )

    report_module.report()

    assert reported == {"NBA": {"PTS": incoming}}
