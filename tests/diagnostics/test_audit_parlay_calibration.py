"""Contracts for the parlay calibration audit's joint-probability recovery."""

from datetime import datetime

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.scripts import audit_parlay_calibration


def _resolved_parlay(bet_size: int, boost: float) -> dict:
    return {
        "Date": datetime.now().date().isoformat(),
        "Platform": "Underdog",
        "Bet Size": bet_size,
        "Boost": boost,
        "EV": 2.4,
        "Fit Indep P": 2.0,
        "Legs Resolved": bet_size,
        "Misses": 0,
    }


def test_the_audit_recovers_each_joint_probability_from_the_stored_payout(tmp_path, monkeypatch):
    """One parlay per entry size, so each by-size row is one row's recovered probability.

    The stored boost already carries the payout base (3 legs), a payout over the ceiling is
    clipped to it (4 legs), and a row with no boost recovers nothing and drops out (5 legs).
    """
    history = pd.DataFrame(
        [_resolved_parlay(3, 6.5), _resolved_parlay(4, 150.0), _resolved_parlay(5, float("nan"))]
    )
    monkeypatch.setattr(audit_parlay_calibration, "read_parlay_hist", lambda: history)

    result = CliRunner().invoke(audit_parlay_calibration.main, ["--out-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    by_size = pd.read_csv(next(tmp_path.glob("PARLAY_CALIBRATION_BY_SIZE_*.csv"))).set_index(
        "bet_size"
    )
    assert list(by_size.index) == [3, 4]
    assert by_size.loc[3, "predicted_copula"] == pytest.approx(0.36923, abs=1e-5)
    assert by_size.loc[3, "predicted_indep"] == pytest.approx(0.30769, abs=1e-5)
    assert by_size.loc[4, "predicted_copula"] == pytest.approx(0.024)
    assert by_size.loc[4, "predicted_indep"] == pytest.approx(0.02)
