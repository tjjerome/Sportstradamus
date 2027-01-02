"""Deterministic full-rebuild, frozen-matrix, dependency, and manifest contracts."""

from __future__ import annotations

import hashlib
import pickle
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.helpers import odds_budget
from sportstradamus.stats.base import Stats
from sportstradamus.stats.mlb import StatsMLB
from sportstradamus.stats.model_dependencies import (
    DEPENDENCY_NAMESPACE,
    load_model_dependency,
)
from sportstradamus.training import matrix as matrix_steps
from sportstradamus.training.cli import meditate
from sportstradamus.training.data import trim_matrix
from sportstradamus.training.lineage import validate_matrix_manifest, write_matrix_manifest

_LEAGUE_START = date(2024, 1, 1)


class StubStats:
    def __init__(self, matrix: pd.DataFrame):
        self.matrix = matrix
        self.gamelog = matrix[["Player", "Date", "Result"]].copy()
        self.model_dependency_root = None
        self.model_dependency_inventory = {}
        self.cutoffs = []

    def get_training_matrix(self, _market, cutoff):
        self.cutoffs.append(cutoff)
        return self.matrix.copy()

    def restate_stored_rows(self, matrix):
        return matrix


def prepare_matrix(stats, filename, league, market, *, dist=None, cv=1.0, **modes):
    """One cell through the matrix stage; ``modes`` are the run-mode flags meditate passes."""
    flags = {
        "deterministic": False,
        "force": False,
        "need_model": True,
        "full_rebuild": False,
        "matrix_only": False,
        "matrix_output": None,
        "dependency_root": None,
        "dependency_namespace": DEPENDENCY_NAMESPACE,
        "matrix_input": None,
    } | modes
    return matrix_steps.step_prepare_matrix(
        filename, _LEAGUE_START, stats, league, market, dist, cv, **flags
    )


@pytest.mark.parametrize(
    "flags",
    [
        ["--deterministic"],
        ["--matrix-only"],
        ["--full-rebuild", "--matrix-only", "--matrix-output", "quarantine"],
    ],
)
def test_frozen_matrix_dir_refuses_rebuild_and_debug_modes(flags, tmp_path):
    result = CliRunner().invoke(meditate, ["--frozen-matrix-dir", str(tmp_path), *flags])

    assert result.exit_code == 2
    assert "--frozen-matrix-dir pins each cell's training matrix" in result.output


def _matrix() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Player": ["B", "A", "C", "D"],
            "Date": ["2025-01-02", "2025-01-01", "2025-01-03", "2025-01-04"],
            "Result": [2.0, 1.0, 3.0, 4.0],
            "Line": [1.5, 1.5, 2.5, 3.5],
            "Odds": [0.5] * 4,
            "EV": [2.0, 1.0, 3.0, 4.0],
            "Archived": [True] * 4,
            "DaysIntoSeason": [2, 1, 3, 4],
            "MeanYr": [2.0, 1.0, 3.0, 4.0],
        }
    )


def test_full_rebuild_ignores_cached_matrix_and_targets_quarantine(tmp_path):
    # One line for every row keeps the trim's range clip out of the comparison.
    fetched = _matrix().assign(Line=1.5)
    stats = StubStats(fetched)
    output = tmp_path / "quarantine"
    dependency_root = tmp_path / "dependencies"

    prepare_matrix(
        stats,
        "NFL_passing-yards",
        "NFL",
        "passing yards",
        need_model=False,
        full_rebuild=True,
        matrix_only=True,
        matrix_output=output,
        dependency_root=dependency_root,
        dependency_namespace="stage5-recovery-20260725-v1",
    )

    expected = fetched.sort_values("Date", ignore_index=True)
    expected["Date"] = pd.to_datetime(expected["Date"])
    pd.testing.assert_frame_equal(
        pd.read_parquet(output / "NFL_passing-yards.parquet"), expected[sorted(expected.columns)]
    )
    assert stats.cutoffs == [_LEAGUE_START]
    assert stats.model_dependency_root == dependency_root
    assert stats.model_dependency_namespace == "stage5-recovery-20260725-v1"


def test_incremental_load_marks_only_the_fetched_rows_new(tmp_path, monkeypatch):
    cache_dir = tmp_path / "training_data"
    cache_dir.mkdir()
    cached = _matrix().assign(Line=[1.5, 1.5, 2.5, 0.5])
    cached.to_parquet(cache_dir / "NFL_passing-yards.parquet")
    monkeypatch.setattr(matrix_steps, "pkg_resources", SimpleNamespace(files=lambda _pkg: tmp_path))
    fetched = _matrix().assign(
        Player=["E", "F", "G", "H"],
        Date=["2025-02-01", "2025-02-02", "2025-02-03", "2025-02-04"],
        Line=[1.5, 1.5, 2.5, 40.0],
    )
    stats = StubStats(fetched)

    loaded, _step, _sha = prepare_matrix(
        stats, "NFL_passing-yards", "NFL", "passing yards", need_model=False
    )

    assert stats.cutoffs == [date(2025, 1, 4)]
    assert list(loaded["Player"]) == ["A", "B", "C", "D", "E", "F", "G", "H"]
    # The trim pulls a line into the matrix's 5%-95% range on new rows only: both extremes sit
    # outside it, and only the fetched one moves.
    low, high = np.quantile([*cached["Line"], *fetched["Line"]], [0.05, 0.95])
    lines = loaded.set_index("Player")["Line"]
    assert lines["D"] == 0.5 < low
    assert lines["H"] == pytest.approx(high)
    assert high < 40.0


class _ConstantStartNHL(Stats):
    def __init__(self):
        super().__init__()
        self.league = "NHL"
        self.season_start = date(2025, 10, 7)

    def load(self):
        pass

    def trim_gamelog(self):
        pass


def test_full_rebuild_counts_from_the_feed_opener_serving_adopted(tmp_path, monkeypatch):
    # 2026-11-15: an NHL rebuild counted DaysIntoSeason from the 2025-10-07 constant, not the
    # 2026-09-29 opener, putting this season's rows at 56..101 where serving counts 0..47.
    opener = date(2026, 9, 29)
    monkeypatch.setattr(odds_budget, "season_opener", lambda league: opener)
    monkeypatch.setattr("sportstradamus.training.cli.StatsNHL", _ConstantStartNHL)
    # Off the live ship config and stat_meta: a withheld cell would prune its real model
    # pickle, and a structural posthoc refuses --matrix-only.
    monkeypatch.setattr("sportstradamus.training.cli.load_ship_config", lambda *, branch: {})
    monkeypatch.setattr("sportstradamus.training.cli.load_stat_meta", lambda _path: {})
    # meditate sets this for a rebuild; setting it here restores the environment afterwards.
    monkeypatch.setenv("SPORTSTRADAMUS_ARCHIVE_READ_ONLY", "1")
    season_starts = []

    def record_season_start(_league, _market, stat_data, *_args, **_kwargs):
        season_starts.append(stat_data.season_start)

    monkeypatch.setattr("sportstradamus.training.cli.train_market", record_season_start)

    result = CliRunner().invoke(
        meditate,
        [
            "--league",
            "NHL",
            "--full-rebuild",
            "--matrix-only",
            "--matrix-output",
            str(tmp_path),
            "--market",
            "goals",
        ],
    )

    assert result.exit_code == 0, result.output
    assert season_starts == [opener]


def test_frozen_matrix_input_is_read_only_and_skips_rebuild(tmp_path):
    path = tmp_path / "NFL_attempts.parquet"
    expected = _matrix()
    expected.to_parquet(path)
    stats = StubStats(_matrix())
    write_matrix_manifest(
        path,
        expected,
        stats,
        league="NFL",
        market="attempts",
        cutoff_date="2024-01-01",
        repo_root=Path.cwd(),
    )
    before = path.read_bytes()

    loaded, _step, matrix_sha = prepare_matrix(
        stats, "NFL_attempts", "NFL", "attempts", matrix_input=path
    )

    expected["Date"] = pd.to_datetime(expected["Date"])
    pd.testing.assert_frame_equal(loaded, expected)
    assert matrix_sha == hashlib.sha256(before).hexdigest()
    assert stats.cutoffs == []
    assert stats.snapshot_only_rebuild is True
    assert path.read_bytes() == before


def test_frozen_matrix_manifest_rejects_schema_drift(tmp_path):
    path = tmp_path / "NFL_attempts.parquet"
    matrix = _matrix()
    matrix.to_parquet(path)
    stats = StubStats(matrix)
    manifest_path = write_matrix_manifest(
        path,
        matrix,
        stats,
        league="NFL",
        market="attempts",
        cutoff_date="2024-01-01",
        repo_root=Path.cwd(),
    )
    manifest = manifest_path.read_text().replace('"row_count": 4', '"row_count": 5')
    manifest_path.write_text(manifest)

    with pytest.raises(ValueError, match="row_count"):
        validate_matrix_manifest(path, matrix)


def test_dependency_resolution_never_falls_back_to_serving_or_old_models(tmp_path):
    serving = tmp_path / "models"
    old = tmp_path / "old_models"
    serving.mkdir()
    old.mkdir()
    (serving / "NFL_attempts.mdl").write_bytes(b"serving")
    (old / "NFL_attempts.mdl").write_bytes(b"old")

    with pytest.raises(FileNotFoundError, match="not valid dependency registries"):
        load_model_dependency(tmp_path, "NFL", "attempts")

    namespace = tmp_path / DEPENDENCY_NAMESPACE
    namespace.mkdir()
    payload = {
        "dependency_identity": {
            "namespace": DEPENDENCY_NAMESPACE,
            "schema_version": 1,
            "league": "NFL",
            "market": "attempts",
            "training_cutoff": "2025-01-01",
            "matrix_sha256": "matrix-sha",
        },
        "distribution": "SkewNormal",
        "expected_columns": ["MeanYr"],
        "model_version": "test-v1",
        "trained_at": "2025-01-02T00:00:00+00:00",
    }
    (namespace / "NFL_attempts.mdl").write_bytes(pickle.dumps(payload))

    dependency = load_model_dependency(tmp_path, "NFL", "attempts")

    assert dependency.payload == payload
    assert dependency.path.parent == namespace


def test_dependency_resolution_accepts_a_count_family_volume_model(tmp_path):
    """NFL carries is DPO; the decode path is family-agnostic, so the registry must be too."""
    namespace = tmp_path / DEPENDENCY_NAMESPACE
    namespace.mkdir()
    payload = {
        "dependency_identity": {
            "namespace": DEPENDENCY_NAMESPACE,
            "schema_version": 1,
            "league": "NFL",
            "market": "carries",
            "training_cutoff": "2026-09-14",
            "matrix_sha256": "matrix-sha",
        },
        "distribution": "DPO",
        "expected_columns": ["MeanYr"],
        "model_version": "test-v3",
        "trained_at": "2026-09-19T00:00:00+00:00",
    }
    (namespace / "NFL_carries.mdl").write_bytes(pickle.dumps(payload))

    dependency = load_model_dependency(tmp_path, "NFL", "carries")

    assert dependency.payload["distribution"] == "DPO"


def test_mlb_hitter_rebuild_does_not_require_pitch_count_model(tmp_path):
    stats = StatsMLB.__new__(StatsMLB)
    stats.league = "MLB"
    stats.volume_stats = ["pitches thrown"]
    stats.model_dependency_root = tmp_path
    stats.model_dependency_namespace = DEPENDENCY_NAMESPACE
    stats.model_dependency_inventory = {}

    stats.preflight_training_dependencies("total bases")

    with pytest.raises(RuntimeError, match=r"MLB_pitches-thrown\.mdl"):
        stats.preflight_training_dependencies("pitcher strikeouts")


def test_mlb_constructor_does_not_reach_the_schedule_feed(monkeypatch):
    def fail_live_fetch(**_):
        raise AssertionError("constructing StatsMLB must stay off the network")

    monkeypatch.setattr("statsapi.schedule", fail_live_fetch)

    StatsMLB()


def test_trim_and_parquet_sha_are_reproducible(tmp_path):
    first = trim_matrix(_matrix().sample(frac=1, random_state=1), min_rows=0, seed=17)
    second = trim_matrix(_matrix().sample(frac=1, random_state=2), min_rows=0, seed=17)
    pd.testing.assert_frame_equal(first, second)

    stats = StubStats(_matrix())
    paths = [tmp_path / "one.parquet", tmp_path / "two.parquet"]
    manifests = []
    for path in paths:
        first.to_parquet(path, compression="zstd", index=True)
        manifests.append(
            write_matrix_manifest(
                path,
                first,
                stats,
                league="NFL",
                market="passing yards",
                cutoff_date="2024-01-01",
                repo_root=Path.cwd(),
            )
        )

    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert '"matrix_sha256"' in manifests[0].read_text()
