"""Contracts for the training matrix's integrity: the read-only auditor and the load guard.

``_step_load_matrix`` must refuse a matrix whose odds-provenance block is half populated.
Cached rows predating the block concat against fresh rows carrying it, and ``pd.concat``
back-fills history with NaN. The guard has to fire before the caller persists, or the bad
matrix lands on disk and every later run on that cell raises too.
"""

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.helpers.training_quotes import PROVENANCE_COLUMNS
from sportstradamus.training.matrix import _step_load_matrix
from sportstradamus.training.matrix_audit import audit_matrix, main


def _write_matrix(path: Path, **overrides) -> None:
    columns = {
        "Player": ["A", "B"],
        "Date": ["2025-01-01", "2025-01-01"],
        "Result": [1.0, 2.0],
        "Line": [1.5, 1.5],
        "Odds": [0.45, 0.55],
        "EV": [1.4, 1.6],
        "Archived": [True, False],
        "Odds_synthetic": [False, True],
        "QuoteSource": ["book_direct", "book_ev_inversion"],
        "QuoteAuthenticity": ["authentic", "derived"],
        "QuoteSyntheticReason": [None, "ev_inversion"],
        "QuoteObservedAt": ["2024-12-31T12:00:00", None],
        "QuoteBookCount": [2, 0],
        "Player position": [1, 2],
    }
    columns.update(overrides)
    pd.DataFrame(columns).to_parquet(path, index=False)


def test_auditor_reports_identity_lattice_positions_and_quote_classes(tmp_path):
    path = tmp_path / "NBA_PTS.parquet"
    _write_matrix(path)

    report = audit_matrix(path)

    assert report["violations"] == []
    assert report["target_lattice"] == {
        "unique_values": 2,
        "minimum_step": 1.0,
        "integer": True,
    }
    assert report["positions"] == {1: 1, 2: 1}
    assert report["quote_counts"] == {
        "authentic": 1,
        "pickem": 0,
        "synthetic": 0,
        "derived": 1,
        "bookless": 1,
        "archive_coverage": 0.5,
    }
    assert report["quote_classification"] == "partial"


def test_auditor_flags_duplicate_invalid_and_missing_provenance(tmp_path):
    path = tmp_path / "bad.parquet"
    _write_matrix(
        path,
        Player=["A", "A"],
        Date=["2025-01-01", "2025-01-01"],
        Odds=[1.2, 0.5],
        EV=[float("nan"), 1.0],
    )
    frame = pd.read_parquet(path).drop(columns=["QuoteSource"])
    frame.to_parquet(path, index=False)

    report = audit_matrix(path)

    assert report["duplicate_identity_rows"] == 1
    assert report["invalid_archived_rows"] == 1
    assert set(report["violations"]) == {
        "duplicate Player/Date identity",
        "nonfinite core value",
        "Odds outside [0, 1]",
        "invalid archived quote",
        "missing quote provenance",
    }


def _write_pickem_matrix(path: Path, *, archived: bool) -> None:
    _write_matrix(
        path,
        Archived=[True, archived],
        Odds_synthetic=[False, False],
        QuoteSource=["book_direct", "book_direct"],
        QuoteAuthenticity=["authentic", "pickem"],
        QuoteSyntheticReason=[None, None],
        QuoteObservedAt=["2024-12-31T12:00:00", "2024-12-31T12:00:00"],
        QuoteBookCount=[2, 1],
    )


def test_auditor_accepts_a_pickem_row_only_as_an_archived_line(tmp_path):
    path = tmp_path / "NFL_fantasy-points-underdog.parquet"
    _write_pickem_matrix(path, archived=True)

    report = audit_matrix(path)

    assert report["violations"] == []
    assert report["quote_counts"]["pickem"] == 1
    assert report["quote_counts"]["archive_coverage"] == 1.0
    assert report["quote_classification"] == "partial"

    _write_pickem_matrix(path, archived=False)
    assert audit_matrix(path)["violations"] == ["Archived disagrees with explicit authenticity"]


def test_auditor_flags_a_half_populated_provenance_block(tmp_path):
    path = tmp_path / "MLB_runs-allowed.parquet"
    _write_matrix(path, QuoteBookCount=[None, 0])

    report = audit_matrix(path)

    assert "null required quote provenance" in report["violations"]


def test_auditor_cli_exits_nonzero_on_violation(tmp_path):
    path = tmp_path / "bad.parquet"
    _write_matrix(path, Odds=[1.2, 0.5])

    result = CliRunner().invoke(main, [str(path)])

    assert result.exit_code != 0
    assert "failed integrity audit" in result.output


def test_auditor_rejects_non_goalies_in_goalie_matrix(tmp_path):
    path = tmp_path / "NHL_saves.parquet"
    _write_matrix(path, **{"Player position": [4, 1]})

    report = audit_matrix(path)

    assert report["invalid_nhl_position_rows"] == 1
    assert "ineligible NHL market position" in report["violations"]


_LEAGUE_START = date(2020, 1, 1)


def _matrix(**overrides) -> pd.DataFrame:
    columns = {
        "Player": ["A", "B"],
        "Date": ["2025-01-01", "2025-01-02"],
        "Result": [1.0, 2.0],
        "Line": [1.5, 1.5],
        "Odds": [0.45, 0.55],
        "EV": [1.4, 1.6],
        "Archived": [True, False],
        "Odds_synthetic": [False, True],
        "QuoteSource": ["book_direct", "neutral_fallback"],
        "QuoteAuthenticity": ["authentic", "synthetic"],
        "QuoteSyntheticReason": [None, "no_usable_book_probability"],
        "QuoteObservedAt": ["2024-12-31T12:00:00", None],
        "QuoteBookCount": [2, 0],
    }
    columns.update(overrides)
    return pd.DataFrame(columns)


def _load(frame: pd.DataFrame, tmp_path):
    stat_data = SimpleNamespace(get_training_matrix=lambda market, cutoff: frame)
    return _step_load_matrix(
        "MLB_runs-allowed",
        _LEAGUE_START,
        stat_data,
        "MLB",
        "runs allowed",
        deterministic=False,
        force=True,
        need_model=True,
        full_rebuild=True,
        matrix_output=tmp_path,
    )


def test_half_populated_provenance_block_is_refused(tmp_path):
    half = _matrix()
    half.loc[0, ["QuoteSource", "QuoteAuthenticity", "QuoteBookCount"]] = None

    with pytest.raises(ValueError) as excinfo:
        _load(half, tmp_path)

    message = str(excinfo.value)
    assert "MLB runs allowed" in message
    assert "1 of 2 rows" in message
    # The remedy must be runnable as printed: the repair is a module, not a console script.
    assert "python -m sportstradamus.scripts.inject_backfilled_odds" in message


def test_fully_populated_and_legacy_matrices_both_load(tmp_path):
    populated, _, _ = _load(_matrix(), tmp_path)
    assert len(populated) == 2

    legacy = _matrix().drop(columns=list(PROVENANCE_COLUMNS))
    loaded, _, _ = _load(legacy, tmp_path)
    assert len(loaded) == 2
