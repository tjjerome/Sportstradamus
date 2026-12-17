"""Publish two fake boards, run the real paper CLI and read its immutable records."""

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.strategies import _ledger_store, entry_boards, entry_replay, ledger
from tests.golden.test_ledger import _offer_row


@pytest.mark.integration
def test_ledger_fresh_boards_and_retries(monkeypatch, tmp_path):
    monkeypatch.setattr(_ledger_store, "ENTRIES_DIR", tmp_path / "entries")
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path / "boards")
    now = pd.Timestamp.now("UTC").tz_localize(None)
    today = now.tz_localize("UTC").tz_convert(entry_boards.BOARD_ZONE).date()
    rows = []
    for platform, boost in [("Underdog", 1), ("Sleeper", 1.95)]:
        rows.extend(
            [
                _offer_row(platform + name, game, platform=platform, boost=boost)
                for name, game in [(" A", "BOS/MIA"), (" B", "NYK/CHI")]
            ]
        )
    offers = pd.DataFrame(rows).assign(
        Date=str(today), Commence=(now + pd.Timedelta(hours=2)).isoformat()
    )
    runner = CliRunner()
    assert ledger.due_slot(now.tz_localize("UTC")) is None
    offers.loc[len(offers)] = offers.iloc[-1].to_dict() | {
        "Player": "Sleeper C",
        "Team": "DEN",
        "Opponent": "OKC",
        "Game": "DEN/OKC",
        "Fit Prob": 0.64,
    }
    for batch in (offers.iloc[:2], offers):
        stamp = pd.Timestamp.now("UTC").tz_localize(None)
        entry_boards.capture_board(batch, [], stamp - pd.Timedelta(minutes=2), stamp)
        slot = ledger.due_slot(stamp.tz_localize("UTC"))
        assert slot
        args = ["--run-slot", slot]
        assert runner.invoke(ledger.ledger_commit, args, catch_exceptions=False).exit_code == 0
        assert ledger.due_slot(stamp.tz_localize("UTC")) is None
        assert "committed 0 new" in runner.invoke(ledger.ledger_commit, args).output
    records = _ledger_store.read_records(today)
    assert {r["platform"] for r in records} == {"Underdog", "Sleeper"}
    assert {r["policy_version"] for r in records} == {"policy_v6"}
    assert all(r["ev"] > 0 and r["payout_tiers"] and r["stake"] == "1.00" for r in records)

    replay = entry_replay.replay_day(str(today), offers.assign(Actual=10))
    for row in replay.itertuples():
        choices = [
            r for r in records if r["persona"] == row.strategy and r["replicate_id"] == row.copy
        ]
        assert len(choices) == row.entries
        assert sum(r["ev"] for r in choices) == pytest.approx(row.expected)
