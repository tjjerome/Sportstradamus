"""Read successive publications at the times the paper bettor could act."""

import json
from datetime import timedelta

import pandas as pd
import pytest

from sportstradamus.helpers import underdog_payouts
from sportstradamus.scripts.entry_recheck import replay
from sportstradamus.scripts.forward_recheck import audit
from sportstradamus.strategies import ledger, recheck
from sportstradamus.strategies.entry_boards import BOARD_STAMP
from tests.golden.test_ledger import DATE, _offer_row


def _offer(player, game, **options):
    return _offer_row(player, game, **options) | {
        "Stat": "Rebounds",
        "Boost_Over": 1.82,
        "Boost_Under": 1.82,
        "Kickoff": pd.Timestamp(DATE) + pd.Timedelta(hours=23),
    }


def _publish(root, hour, offers):
    stamp = pd.Timestamp(DATE) + pd.Timedelta(hours=hour)
    path = root / str(DATE) / stamp.strftime(BOARD_STAMP)
    path.mkdir(parents=True)
    frame = pd.DataFrame(offers)
    frame["Published At"] = stamp
    frame["Board Version"] = "frozen"
    frame["Scored At"] = stamp - pd.Timedelta(minutes=1)
    frame.to_parquet(path / "offers.parquet")
    pd.DataFrame().to_parquet(path / "pairs.parquet")
    return path


def test_recheck_uses_earlier_forecast_and_both_prices_and_counts_missing_days(tmp_path):
    a, b = _offer("A", "AAA/BBB"), _offer("B", "CCC/DDD")
    high = _offer("C", "EEE/FFF", fit_prob=0.8)
    _publish(tmp_path, 15, [a, b, high])
    _publish(tmp_path, 16, [a | {"Fit Prob": 0.1}, b, high | {"Boost_Under": 1.81}])
    tomorrow = DATE + timedelta(days=1)
    history = pd.DataFrame([a, b, high, a | {"Date": str(tomorrow)}]).assign(Actual=6)
    results, counts = replay(history, tmp_path, DATE, tomorrow)
    assert counts.repeated.tolist() == [2, 0]
    assert results[results.day.eq(str(tomorrow))].entries.eq(0).all()
    first = results[results.day.eq(str(DATE))]
    assert (
        first[first.source.eq("choose first") & first.strategy.eq("strongest")].entries.item() == 0
    )
    checked = first[first.source.eq("check first")]
    assert checked.graded.eq(1).all()
    payout = underdog_payouts["power"][2]
    assert checked.profit.unique() == pytest.approx([payout - 1])
    assert checked.expected.unique() == pytest.approx([payout * 0.6**2 - 1])


def test_rejected_entry_can_retry_and_accepted_stat_stays_locked_on_another_app(tmp_path):
    a, b = _offer("A", "AAA/BBB"), _offer("B", "CCC/DDD")
    _publish(tmp_path, 15, [a, b | {"Line": 3.5}])
    _publish(tmp_path, 16, [a, b])
    _publish(tmp_path, 17, [a, b])
    other = [
        _offer(p, g, platform="Sleeper", boost=1.9, line=6.5)
        for p, g in [("A", "AAA/BBB"), ("D", "GGG/HHH")]
    ]
    _publish(tmp_path, 19, other)
    _publish(tmp_path, 20, other)
    history = pd.DataFrame([a, b, *other]).assign(Actual=None)
    results, counts = replay(history, tmp_path, DATE, DATE, every=True)
    assert counts.repeated.tolist() == [5]
    assert results.entries.eq(1).all()
    assert results.graded.eq(0).all()
    assert results.sleeper.eq(0).all()


def _paper_day(root):
    offers = [_offer("A", "AAA/BBB"), _offer("B", "CCC/DDD")]
    earlier = _publish(root, 15, offers)
    later = _publish(root, 16, [r | {"Fit Prob": 0.1} for r in offers])
    history = pd.DataFrame(offers).assign(Actual=0)
    records = ledger.batch(
        DATE, "morning", [], later.name, "frozen", recheck.pool(history), earlier.name
    )
    run = {"git_sha": "frozen", "policy": ledger.RECHECK_POLICY}
    for path, count in [(earlier, 0), (later, len(records))]:
        marker = run | {"checked_at": pd.Timestamp(path.name).isoformat(), "count": count}
        (path / "committed").write_text(json.dumps(marker))
    for rec in records:
        rec["committed_at"] = pd.Timestamp(later.name).tz_localize("UTC").isoformat()
    (root / "entries").mkdir()
    return history, records, earlier, later


def _record(root, entries):
    (root / "entries" / f"{DATE}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in entries))


def test_audit_reconciles_current_policy_copies_with_settled_paper_only(tmp_path):
    history, records, _, _ = _paper_day(tmp_path)
    _record(tmp_path, [*records, records[0] | {"policy_version": ledger.POLICY_VERSION}])
    paid = pd.DataFrame(records)[
        ["date", "policy_version", "id", "persona", "replicate_id"]
    ].assign(realized_multiplier=underdog_payouts["power"][2])
    settled = tmp_path / "settled_entries.parquet"
    paid.to_parquet(settled)
    paths, stats = audit(history, tmp_path, tmp_path, DATE, DATE)
    assert stats.complete.item()
    assert stats.versions.item() == "frozen"
    assert stats.verified.item() == len(records)
    assert paths.graded.eq(1).all() and paths.profit.eq(underdog_payouts["power"][2] - 1).all()
    assert paths.expected.unique() == pytest.approx([underdog_payouts["power"][2] * 0.60**2 - 1])
    paid.loc[0, "policy_version"] = ledger.POLICY_VERSION
    paid.to_parquet(settled)
    paths, stats = audit(history, tmp_path, tmp_path, DATE, DATE)
    assert stats.pending.item() == 1 and not stats.complete.item()
    assert paths.entries.sum() - paths.graded.sum() == 1


def test_audit_preserves_idle_dates_and_excludes_unverified_commitments(tmp_path):
    history, records, earlier, later = _paper_day(tmp_path)
    records[0]["ev"] += 0.1
    records[1]["committed_at"] = f"{DATE}T22:58:00Z"
    records[2]["payout_approximate"] = True
    _record(tmp_path, records)
    (earlier / "committed").write_text("")
    tomorrow = DATE + timedelta(days=1)
    paths, stats = audit(history.assign(Date=str(tomorrow)), tmp_path, tmp_path, DATE, tomorrow)
    assert stats.boards.tolist() == [2, 0]
    assert stats.evaluated.tolist() == [1, 0]
    assert stats.invalid.tolist() == [3, 0]
    assert not stats.complete.any()
    assert paths.groupby("day").entries.sum().tolist() == [len(records) - 3, 0]
    (later / "committed").unlink()
    paths, stats = audit(history, tmp_path, tmp_path, DATE, DATE)
    assert stats.invalid.item() == len(records)
    assert paths.entries.eq(0).all()


def test_audit_never_supplies_a_replayed_entry_on_a_recorded_zero_day(tmp_path):
    history, records, _, later = _paper_day(tmp_path)
    marker = later / "committed"
    marker.write_text(json.dumps(json.loads(marker.read_text()) | {"count": 0}))
    paths, stats = audit(history, tmp_path, tmp_path, DATE, DATE)
    assert stats.evaluated.item() == 2
    assert stats.missing.item() == len(records)
    assert paths.entries.eq(0).all() and not stats.complete.item()
