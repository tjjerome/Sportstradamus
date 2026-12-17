"""Shadow comparisons use what was visible on the original board."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.scripts.dashboard_pillars import coherent, summary


def test_curve_includes_both_apps_but_separates_scoring_runs():
    now = pd.Timestamp("2026-12-08 11:00")
    rows = pd.DataFrame(
        {
            "League": "NBA",
            "Date": "2026-12-08",
            "Player": "Ann",
            "Market": "points",
            "Platform": ["Underdog", "Sleeper", "Underdog", "Underdog"],
            "Line": [5.5, 5.5, 6.5, 6.5],
            "Bet": ["Over", "Under", "Over", "Over"],
            "Book Count": [2, 3, 1, 1],
            "Book Observed At": now,
            "Scored At": [now, now, now, now + pd.Timedelta(hours=1)],
            "chance": [0.49, 0.47, 0.60, 0.90],
        }
    )
    result = coherent(rows, rows.chance)
    assert result.iloc[0] + result.iloc[1] == pytest.approx(1)
    assert result.iloc[0] == result.iloc[2]
    assert result.iloc[3] == pytest.approx(0.9)
    repeated = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    np.testing.assert_allclose(coherent(repeated, repeated.chance)[: len(rows)], result)


def test_pending_picks_and_one_player_per_day_consume_top_five_slots():
    rows = pd.DataFrame(
        {
            "League": "NBA",
            "Date": "2026-12-08",
            "Player": list("AABCDEF"),
            "Market": "points",
            "Platform": "Sleeper",
            "Line": np.arange(7) + 0.5,
            "Hit": [np.nan, 1, 0, 0, 0, 0, 1],
            "Fit Prob": np.linspace(0.7, 0.55, 7),
            "Payout": 2.0,
        }
    )
    result = summary(rows, rows[["Fit Prob"]]).iloc[0]
    assert result.picked == 5
    assert result.graded == 4
    assert result.roi == -1
