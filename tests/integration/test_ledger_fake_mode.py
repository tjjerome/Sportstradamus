"""Publish fake boards, run the real paper CLI and read its immutable records."""

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.helpers.config import OWNER_ZONE
from sportstradamus.strategies import _ledger_store, entry_boards, entry_replay, ledger
from tests.golden.test_ledger import _offer_row


@pytest.mark.integration
def test_ledger_fresh_boards_and_retries(monkeypatch, tmp_path):
    monkeypatch.setattr(_ledger_store, "ENTRIES_DIR", tmp_path / "entries")
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path / "boards")
    now = pd.Timestamp.now("UTC").tz_localize(None)
    today = now.tz_localize("UTC").tz_convert(OWNER_ZONE).date()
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
    offers["Stat"] = offers.Market
    offers["Boost_Over"] = offers["Boost_Under"] = offers.Boost.where(
        offers.Platform.eq("Sleeper"), UNDERDOG_BOOST_BASELINE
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


@pytest.mark.integration
def test_rechecked_ledger_locks_the_earlier_quote_independently(monkeypatch, tmp_path):
    monkeypatch.setattr(_ledger_store, "ENTRIES_DIR", tmp_path / "entries")
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path / "boards")
    now = pd.Timestamp.now("UTC")
    today = now.tz_convert(OWNER_ZONE).date()
    a, b, c, d = [
        _offer_row(p, game)
        | {"Boost_Over": UNDERDOG_BOOST_BASELINE, "Boost_Under": UNDERDOG_BOOST_BASELINE}
        for p, game in [("A", "BOS/MIA"), ("B", "NYK/CHI"), ("C", "DEN/OKC"), ("D", "BKN/PHI")]
    ]
    other = [
        row
        | {
            "Platform": "Sleeper",
            "Line": 3.5,
            "Boost": 1.95,
            "Boost_Over": 1.95,
            "Boost_Under": 1.95,
        }
        for row in [a, b | {"Player": "E"}]
    ]
    boards = [
        [a, b],
        [a | {"Fit Prob": 0.2}, b, c, d],
        [c, d | {"Boost_Under": 1.80}],
        other,
        other,
    ]
    markers = []
    for rows in boards:
        frame = pd.DataFrame(rows).assign(
            Date=str(today), Commence=(now + pd.Timedelta(hours=2)).isoformat(), Stat="Rebounds"
        )
        stamp = pd.Timestamp.now("UTC").tz_localize(None)
        entry_boards.capture_board(frame, [], stamp, stamp)
        ledger.run_commit(today, "morning")
        assert ledger.run_commit(today, "morning") == 0
        marker = entry_boards.boards(str(today))[-1].with_name("committed")
        meta = json.loads(marker.read_text())
        assert meta["policy"] == ledger.RECHECK_POLICY
        assert pd.Timestamp(meta["checked_at"]) >= stamp
        markers.append(meta)
    records = _ledger_store.read_records(today)
    delayed = [r for r in records if r["policy_version"] == ledger.RECHECK_POLICY]
    normal = [r for r in records if r["policy_version"] == ledger.POLICY_VERSION]
    assert [m["count"] for m in markers] == [0, len(delayed), 0, 0, 0]
    assert len(delayed) > 0
    assert {r["id"] for r in delayed}.isdisjoint(r["id"] for r in normal)
    stamps = [p.parent.name for p in entry_boards.boards(str(today))]
    assert len([r for r in normal if r["board"] == stamps[0]]) == len(delayed)
    for rec in delayed:
        assert rec["legs_players"] == ["A", "B"]
        assert rec["model_probs"] == [0.6, 0.6]
        assert rec["board"] == stamps[1] and rec["forecast_board"] == stamps[0]
        assert rec["git_sha"] == markers[1]["git_sha"]
