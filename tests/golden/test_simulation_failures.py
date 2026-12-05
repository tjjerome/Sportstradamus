"""The simulation's bulkhead: a league's failed step is logged, recorded, and costs nothing."""

import logging

import pandas as pd
import pytest

from sportstradamus.simulation import failures

# A message longer than the record holds.
LONG = "no injury report " * 40


@pytest.fixture
def record(tmp_path, monkeypatch):
    path = tmp_path / "sim_failures.parquet"
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", path)
    return path


def _stamp_league(code, offers):
    raise RuntimeError(LONG)


def _fill_league(code):
    raise FileNotFoundError(2, "No such file", "sim_tables.json")


def now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def test_a_step_that_succeeds_hands_back_its_result_and_records_nothing(record):
    assert failures.guarded(lambda code, rows: (code, rows), "NFL", "rows") == ("NFL", "rows")
    assert not record.exists()


def test_a_failed_step_goes_to_the_log_and_the_record(record, caplog):
    before = now()

    with caplog.at_level(logging.WARNING, logger="log"):
        assert failures.guarded(_stamp_league, "NFL", "offers") is None
        assert failures.guarded(_fill_league, "MLB") is None

    held = pd.read_parquet(record)
    assert held.columns.tolist() == ["time", "league", "step", "kind", "message"]
    assert held[["league", "step", "kind"]].to_numpy().tolist() == [
        ["NFL", "stamp_league", "RuntimeError"],
        ["MLB", "fill_league", "FileNotFoundError"],
    ]
    assert held["message"].iloc[0] == LONG[:500] and "sim_tables.json" in held["message"].iloc[1]
    assert held["time"].between(before.floor("s"), now()).all()
    error, warning = caplog.records
    assert error.levelname == "ERROR" and error.exc_info
    assert error.getMessage() == "[NFL] simulation failed in _stamp_league"
    # A box the weekly table has yet to reach is no error, and no traceback.
    assert warning.levelname == "WARNING" and not warning.exc_info
    assert warning.getMessage() == "[MLB] simulation not set up on this box: no sim_tables.json"


def test_the_record_reads_back_under_its_columns_even_before_anything_failed(record):
    nothing = failures.recorded()
    # A reader compares its times without first asking whether anything failed.
    assert nothing.columns.tolist() == ["time", "league", "step", "kind", "message"]
    assert nothing[nothing["time"] >= now()].empty

    failures.guarded(_stamp_league, "NFL", "offers")

    assert failures.recorded()["step"].tolist() == ["stamp_league"]


def test_a_write_drops_the_failures_older_than_ninety_days(record):
    held = pd.DataFrame(
        {
            "time": [now() - pd.Timedelta(days=91), now() - pd.Timedelta(days=89)],
            "league": "NFL",
            "step": ["stale", "recent"],
            "kind": "KeyError",
            "message": "gameday",
        }
    )
    held.to_parquet(record, index=False)

    failures.guarded(_stamp_league, "NFL", "offers")

    assert pd.read_parquet(record)["step"].tolist() == ["recent", "stamp_league"]


def test_a_record_that_cannot_be_written_costs_the_run_nothing(tmp_path, monkeypatch, caplog):
    blocked = tmp_path / "runtime"
    blocked.write_text("a file where the folder should be")
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", blocked / "sim_failures.parquet")

    with caplog.at_level(logging.WARNING, logger="log"):
        assert failures.guarded(_stamp_league, "NFL", "offers") is None

    assert "[NFL] simulation failed in _stamp_league" in caplog.text
    assert "[NFL] simulation failure not recorded" in caplog.text


def test_a_record_that_cannot_be_read_costs_the_run_nothing(record, caplog):
    record.write_bytes(b"not a parquet file")

    with caplog.at_level(logging.WARNING, logger="log"):
        assert failures.guarded(_stamp_league, "NFL", "offers") is None

    assert "[NFL] simulation failure not recorded" in caplog.text
