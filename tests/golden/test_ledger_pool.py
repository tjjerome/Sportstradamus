"""The ledger pool's parquet round trip gives the entry search back what the board run handed it.

``prophecize`` writes each platform's scored records (``helpers.io.write_ledger_pool``) and
confer's ledger stage searches them again (``strategies.underdog_pickem.pool_load``), so the
records read back must build the frame ``find_correlation`` builds from the records written.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sportstradamus.blend.ev_stamp import EV_STAMP_COLS
from sportstradamus.helpers import io as helpers_io
from sportstradamus.model.offer_records import SCORED_RECORD_COLS


def _record(**values) -> dict:
    """One scored record with every column the scoring hands the search, typed as it leaves them."""
    record = dict.fromkeys([*SCORED_RECORD_COLS, *EV_STAMP_COLS], 0.5)
    record |= {
        "League": "NBA",
        "Date": "2026-12-10",
        "Commence": "2026-12-11T00:30:00Z",
        "Team": "BOS",
        "Opponent": "LAL",
        "Home": True,
        "Player": "Jayson Tatum",
        "Market": "Points",
        "Market Level": "player",
        "Line": 27.5,
        "Bet": "Over",
        "Player position": 3,
        "Dist": "SkewNormal",
        "Model Version": "20261124.none.f8bb8d74",
        "Model PIT Recal": None,
        "Skew Cal": 1.2,
        "Quote Source": "odds_api",
        "Quote Authenticity": "authentic",
        "Quote Observed At": pd.Timestamp("2026-12-10 14:05:50.541181"),
        "Book Count": 3,
        "Book Class": "A",
        "Book Observed At": pd.Timestamp("2026-12-10 14:05:50.541181"),
        "Sim Prob": np.nan,
        "Sim Mean": np.nan,
        "Pick": True,
    }
    return record | values


_UNQUOTED = {
    "Quote Source": None,
    "Quote Authenticity": None,
    "Quote Books": np.nan,
    "Quote Line": np.nan,
    "Quote Observed At": pd.NaT,
    "Book Prob": np.nan,
    "Book Mean": np.nan,
    "Book Count": 0,
    "Book Observed At": pd.NaT,
}


def _pool() -> dict[str, list[dict]]:
    """Both platforms' records: a quoted and an unquoted leg, a combo, a model with a PIT map
    and one without its skew calibration, Sleeper's blank tip-off and its unsimulated legs."""
    return {
        "Underdog": [
            _record(),
            _record(
                Player="Jaylen Brown",
                Home=False,
                Pick=False,
                **{"Player position": -1, "Model PIT Recal": '{"kind": "isotonic_pit"}'},
                **_UNQUOTED,
            ),
            _record(Player="Jayson Tatum + Jaylen Brown", **{"Skew Cal": None}),
        ],
        "Sleeper": [
            _record(League="NFL", Player="Josh Allen", Commence="", **_UNQUOTED),
            _record(League="NFL", Player="James Cook", Commence="", Line=np.nan, **_UNQUOTED),
        ],
    }


def _same(written, read) -> bool:
    """Equal, or both missing: a missing value reads back as pandas' missing value of its column."""
    if pd.isna(written):
        return bool(pd.isna(read))
    return type(read) is type(written) and read == written


def test_the_pool_reads_back_each_platforms_records_as_written(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(helpers_io, "LEDGER_POOL_PATH", tmp_path / "ledger_pool.parquet")
    pool = _pool()

    helpers_io.write_ledger_pool(pool)
    read = helpers_io.read_ledger_pool()

    assert list(read) == list(pool)
    for platform, records in pool.items():
        assert len(read[platform]) == len(records)
        for written, back in zip(records, read[platform], strict=True):
            assert list(back) == list(written)
            assert {key: back[key] for key in written if not _same(written[key], back[key])} == {}


def test_the_pool_builds_the_frame_the_search_builds_from_the_records_written(
    monkeypatch, tmp_path
) -> None:
    """``find_correlation`` starts with ``pd.DataFrame(offers)``: the same frame, dtypes and all,
    an int ``Player position`` (it labels a slot only when it holds an int) and the dates and
    names it compares as strings among them."""
    monkeypatch.setattr(helpers_io, "LEDGER_POOL_PATH", tmp_path / "ledger_pool.parquet")
    pool = _pool()

    helpers_io.write_ledger_pool(pool)
    read = helpers_io.read_ledger_pool()

    for platform, records in pool.items():
        pd.testing.assert_frame_equal(pd.DataFrame(read[platform]), pd.DataFrame(records))
    assert type(read["Underdog"][0]["Player position"]) is int


def test_a_board_with_nothing_posted_reads_back_no_platform(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(helpers_io, "LEDGER_POOL_PATH", tmp_path / "ledger_pool.parquet")

    helpers_io.write_ledger_pool({"Underdog": [], "Sleeper": []})

    assert helpers_io.read_ledger_pool() == {}
