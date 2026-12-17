"""Read successive publications at the times the paper bettor could act."""

from datetime import timedelta

import pandas as pd
import pytest

from sportstradamus.helpers import underdog_payouts
from sportstradamus.scripts.entry_recheck import replay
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
    frame["Scored At"] = stamp - pd.Timedelta(minutes=1)
    frame.to_parquet(path / "offers.parquet")
    pd.DataFrame().to_parquet(path / "pairs.parquet")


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
