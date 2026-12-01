"""Round-trip pin for the flat history parquet store (P8 Task 0.7).

``write_history``/``read_history`` are now plain ``_atomic_write_parquet`` /
``read_parquet_safe`` calls — no tuple<->dict offer codec. This pins that a
flat one-row-per-(prediction x book offer) frame with mixed dtypes (str,
float, NaN) survives a parquet round-trip unchanged, and that a missing file
reads back empty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sportstradamus.blend.ev_stamp import EV_STAMP_COLS
from sportstradamus.helpers import io
from sportstradamus.history_schema import HISTORY_COLS


def _patch_path(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "HISTORY_PATH", tmp_path / "history.parquet")


def _flat_history():
    return pd.DataFrame(
        [
            {
                "Player": "Player A",
                "League": "NBA",
                "Team": "BOS",
                "Date": "2026-05-04",
                "Market": "points",
                "Projection": 24.5,
                "Dist": "SkewNormal",
                "Line": 24.5,
                "Boost": 1.0,
                "Platform": "Underdog",
                "Bet": "Over",
                "Win Prob": 0.58,
                "Market Prob": 0.52,
                "Close Market Prob": np.nan,
                "Market CLV": np.nan,
                "Model CLV": np.nan,
                "Alt Line": False,
                "Payout Over": 1.78,
                "Payout Under": 1.78,
                "Actual": np.nan,
            },
            {
                "Player": "Player A",
                "League": "NBA",
                "Team": "BOS",
                "Date": "2026-05-04",
                "Market": "points",
                "Projection": 24.5,
                "Dist": "SkewNormal",
                "Line": 26.5,
                "Boost": 1.0,
                "Platform": "Sleeper",
                "Bet": "Under",
                "Win Prob": 0.55,
                "Market Prob": 0.50,
                "Close Market Prob": 0.60,
                "Market CLV": 0.10,
                "Model CLV": 0.05,
                "Alt Line": True,
                "Payout Over": 1.85,
                "Payout Under": 1.9,
                "Actual": 22.0,
            },
        ]
    )


def test_read_history_returns_empty_when_absent(tmp_path, monkeypatch):
    _patch_path(tmp_path, monkeypatch)
    assert io.read_history().empty


def test_write_then_read_preserves_flat_shape_and_values(tmp_path, monkeypatch):
    _patch_path(tmp_path, monkeypatch)
    original = _flat_history()
    io.write_history(original)
    back = io.read_history()

    assert len(back) == len(original) == 2
    assert "Offers" not in back.columns
    assert list(back.columns) == list(original.columns)
    assert back.loc[0, "Line"] == 24.5
    assert back.loc[0, "Platform"] == "Underdog"
    assert np.isnan(back.loc[0, "Close Market Prob"])
    assert back.loc[1, "Line"] == 26.5
    assert back.loc[1, "Close Market Prob"] == 0.60
    assert bool(back.loc[1, "Alt Line"]) is True
    assert back.loc[0, "Payout Over"] == 1.78
    assert back.loc[1, "Payout Under"] == 1.9


def test_the_ev_stamp_columns_keep_their_types(tmp_path, monkeypatch):
    """As one run writes them: a leg a sportsbook prices beside one none quotes."""
    _patch_path(tmp_path, monkeypatch)
    stamp = pd.DataFrame(
        {
            "Book Prob": [0.56, np.nan],
            "Book Mean": [0.57, np.nan],
            "Book Count": [2, 0],
            "Book Class": ["A", "C"],
            "Book Observed At": [pd.Timestamp("2026-05-04T17:45:00"), pd.NaT],
            "Sim Prob": [np.nan, np.nan],
            "Fit Prob": [0.53, 0.5],
            "Fit Prob Low": [0.5, 0.5],
            "EV": [0.97, 0.89],
            "Pick": [True, False],
        }
    )
    io.write_history(_flat_history().join(stamp))

    back = io.read_history()

    # Dtypes too: whole-number counts stay integers and a missing quote time stays NaT.
    pd.testing.assert_frame_equal(back[EV_STAMP_COLS], stamp)


def test_two_offer_rows_for_same_prediction_key_both_persist(tmp_path, monkeypatch):
    """The whole point of the flat schema: same (Player, League, Date, Market),
    two book offers -> two rows, not one row with a nested Offers list."""
    _patch_path(tmp_path, monkeypatch)
    io.write_history(_flat_history())
    back = io.read_history()
    key_cols = ["Player", "League", "Date", "Market"]
    assert back.drop_duplicates(subset=key_cols).shape[0] == 1
    assert back.shape[0] == 2


def test_payout_columns_are_in_history_schema():
    assert {"Payout Over", "Payout Under"}.issubset(HISTORY_COLS)
