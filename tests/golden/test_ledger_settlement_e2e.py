"""The simulated-bettor ledger's settlement side, from payout rule to bankroll.

``nightly.resolve_ledger`` reads a real entries JSONL off disk through the unmocked
``ledger_settlement.settle_day`` and lands rows in ``settled_entries.parquet`` and
``bankroll.parquet``. Beside that chain: hand-checked P&L against the real payout tables,
the rule the pricer shares with settlement, how each policy version's records settle, the
CLV join, and the bankroll's compounding. Every path is redirected into ``tmp_path``
(pytest-xdist would race on the real ``data/ledger/``); ``nightly.Archive`` is a stand-in.
"""

from __future__ import annotations

import datetime
import itertools
import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from sportstradamus import nightly
from sportstradamus.helpers import io as helpers_io
from sportstradamus.helpers import underdog_payouts
from sportstradamus.prediction.payouts import (
    LEG_LOSS,
    LEG_PUSH,
    LEG_WIN,
    SLEEPER_FULL_REFUND_MAX_SIZE,
    expected_payout_with_pushes,
    outcome_payouts,
    payout_curve_for,
)
from sportstradamus.strategies import ledger_bankroll, ledger_settlement, ledger_store

DATE = datetime.date(2026, 7, 12)


_GAMELOG = pd.DataFrame(
    [
        {"DATE": "2026-07-12", "TEAM": "BOS", "PLAYER": "Player A", "PTS": 25, "AST": 6},
        {"DATE": "2026-07-12", "TEAM": "BOS", "PLAYER": "Player B", "PTS": 10, "AST": 4},
        {"DATE": "2026-07-12", "TEAM": "LAL", "PLAYER": "Player C", "PTS": 18, "AST": 8},
        {"DATE": "2026-07-12", "TEAM": "LAL", "PLAYER": "Player D", "PTS": 30, "AST": 2},
    ]
)


class _StubStats:
    def __init__(self, gamelog):
        self.gamelog = gamelog
        self.log_strings = {"date": "DATE", "team": "TEAM", "player": "PLAYER"}


def _leg(
    player: str,
    stat: str,
    line: float,
    bet: str,
    game: str,
    *,
    league: str = "NBA",
    date: str = "2026-07-12",
    win_prob: float = 0.6,
    platform: str = "Underdog",
    boost: float = 1.0,
) -> dict:
    return {
        "player": player,
        "team": game.split("/")[0],
        "market": stat,
        "stat": stat,
        "bet": bet,
        "line": line,
        "league": league,
        "game": game,
        "date": date,
        "platform": platform,
        "win_prob": win_prob,
        "boost": boost,
        "push_prob": 0.0,
        "kelly": 0.05,
    }


def _record(
    rec_id: str,
    legs: list[dict],
    *,
    contest_variant: str = "power",
    entry_size: int | None = None,
    stake: str = "10",
    persona: str = "safe",
    run_slot: str = "morning",
    replicate_id: int = 0,
    platform: str = "Underdog",
    pair_modifier: float | None = None,
) -> dict:
    """A committed record. With no ``pair_modifier`` it is a ``policy_v1`` record, the
    shape on disk before the field existed; with one it is a ``policy_v2`` record."""
    versioned = (
        {"policy_version": "policy_v1"}
        if pair_modifier is None
        else {"policy_version": "policy_v2", "pair_modifier": pair_modifier}
    )
    return versioned | {
        "id": rec_id,
        "legs": [f"{leg['player']} {leg['bet']} {leg['line']}" for leg in legs],
        "canonical_legs": legs,
        "legs_players": sorted({leg["player"] for leg in legs}),
        "lines": [leg["line"] for leg in legs],
        "model_probs": [leg["win_prob"] for leg in legs],
        "book_devig": [0.55 for _ in legs],
        "stake": stake,
        "git_sha": "deadbeef",
        "committed_at": "2026-07-12T12:00:00+00:00",
        "persona": persona,
        "run_slot": run_slot,
        "replicate_id": replicate_id,
        "game_span": len({leg["game"] for leg in legs}),
        "contest_variant": contest_variant,
        "entry_size": entry_size if entry_size is not None else len(legs),
        "joint_prob": 0.3,
        "payout_multiplier": 3.0,
        "ev": 0.1,
        "date": DATE.isoformat(),
        "platform": platform,
    }


class _NoopArchive:
    """CLV-join stand-in: every lookup misses (returns NaN), exercising
    fill_from_archive's composite-fallback branch, not an error path."""

    def get_composite_under_prob(self, league, market, date, player, *, at=None):
        return float("nan")

    def get_ev(self, league, market, date, player, *, at=None):
        return float("nan")


def _redirect(monkeypatch, tmp_path) -> None:
    """Point every path the full ``resolve_ledger`` chain touches at ``tmp_path``.

    Distinct from ``test_ledger.py``'s ``_redirect``: this one does
    NOT stub ``ledger_bankroll.read_settled_entries`` -- the whole point of
    these tests is exercising the real dedup call, not a mock of it. Also
    redirects ``nightly._LEDGER_ENTRIES_DIR`` (a separate module-level constant
    from ``ledger_store.entries_path``, but must resolve to the same
    directory) and ``nightly.Archive`` (avoids opening the real DuckDB file).
    """
    entries_dir = tmp_path / "entries"
    monkeypatch.setattr(
        ledger_store, "entries_path", lambda date: entries_dir / f"{date.isoformat()}.jsonl"
    )
    monkeypatch.setattr(nightly, "_LEDGER_ENTRIES_DIR", entries_dir)
    monkeypatch.setattr(
        ledger_bankroll, "SETTLED_ENTRIES_PATH", tmp_path / "settled_entries.parquet"
    )
    monkeypatch.setattr(ledger_bankroll, "BANKROLL_PATH", tmp_path / "bankroll.parquet")
    monkeypatch.setattr(nightly, "Archive", _NoopArchive)
    monkeypatch.setattr(helpers_io, "read_history", pd.DataFrame)
    monkeypatch.setattr(ledger_settlement, "read_history", pd.DataFrame)


def test_resolve_ledger_settles_writes_both_parquets_end_to_end(monkeypatch, tmp_path) -> None:
    _redirect(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG)}

    power_legs = [
        _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL"),  # 25 -> hit
        _leg("Player B", "AST", 2.5, "Over", "BOS/LAL"),  # 4 -> hit
    ]
    flex_legs = [
        _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL"),  # 25 -> hit
        _leg("Player B", "AST", 2.5, "Over", "BOS/LAL"),  # 4 -> hit
        _leg("Player C", "PTS", 25.5, "Over", "BOS/LAL"),  # 18 -> miss
        _leg("Player D", "AST", 1.5, "Over", "BOS/LAL"),  # 2 -> hit
    ]
    power_record = _record(
        "power-hit", power_legs, contest_variant="power", stake="10", persona="safe", replicate_id=0
    )
    flex_record = _record(
        "flex-miss1",
        flex_legs,
        contest_variant="flex",
        stake="20",
        persona="high_ev",
        replicate_id=1,
    )
    ledger_store.append_entries(DATE, [power_record, flex_record])

    n_settled = nightly.resolve_ledger(stats, history_only=False)

    assert n_settled == 2

    settled_path = tmp_path / "settled_entries.parquet"
    bankroll_path = tmp_path / "bankroll.parquet"
    assert settled_path.exists()
    assert bankroll_path.exists()

    settled = pd.read_parquet(settled_path).set_index("id")
    expected_power_mult = float(underdog_payouts["power"][2])
    expected_flex_mult = float(underdog_payouts["flex"][4][1])
    assert settled.loc["power-hit", "misses"] == 0
    assert settled.loc["power-hit", "realized_multiplier"] == pytest.approx(expected_power_mult)
    assert settled.loc["power-hit", "payout"] == pytest.approx(expected_power_mult * 10)
    assert settled.loc["flex-miss1", "misses"] == 1
    assert settled.loc["flex-miss1", "realized_multiplier"] == pytest.approx(expected_flex_mult)
    assert settled.loc["flex-miss1", "payout"] == pytest.approx(expected_flex_mult * 20)

    bankroll = pd.read_parquet(bankroll_path)
    assert len(bankroll) == 2  # (safe, 0) and (high_ev, 1)
    safe_row = bankroll.loc[(bankroll["persona"] == "safe") & (bankroll["replicate_id"] == 0)].iloc[
        0
    ]
    high_ev_row = bankroll.loc[
        (bankroll["persona"] == "high_ev") & (bankroll["replicate_id"] == 1)
    ].iloc[0]

    expected_power_payout = Decimal(str(expected_power_mult)) * Decimal("10")
    expected_power_pnl = expected_power_payout - Decimal("10")
    expected_flex_payout = Decimal(str(expected_flex_mult)) * Decimal("20")
    expected_flex_pnl = expected_flex_payout - Decimal("20")
    assert Decimal(str(safe_row["ending_bankroll"])) == Decimal("5000") + expected_power_pnl
    assert Decimal(str(high_ev_row["ending_bankroll"])) == Decimal("5000") + expected_flex_pnl


def test_resolve_ledger_repeat_call_settles_nothing_new_and_parquets_unchanged(
    monkeypatch, tmp_path
) -> None:
    _redirect(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG)}
    legs = [
        _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL"),
        _leg("Player B", "AST", 2.5, "Over", "BOS/LAL"),
    ]
    ledger_store.append_entries(DATE, [_record("power-hit", legs, stake="10")])

    first = nightly.resolve_ledger(stats, history_only=False)
    settled_before = pd.read_parquet(tmp_path / "settled_entries.parquet")
    bankroll_before = pd.read_parquet(tmp_path / "bankroll.parquet")

    second = nightly.resolve_ledger(stats, history_only=False)
    settled_after = pd.read_parquet(tmp_path / "settled_entries.parquet")
    bankroll_after = pd.read_parquet(tmp_path / "bankroll.parquet")

    assert first == 1
    assert second == 0
    pd.testing.assert_frame_equal(settled_before, settled_after)
    pd.testing.assert_frame_equal(bankroll_before, bankroll_after)


def test_resolve_ledger_never_mutates_entries_jsonl_bytes(monkeypatch, tmp_path) -> None:
    _redirect(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG)}
    legs = [
        _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL"),
        _leg("Player B", "AST", 2.5, "Over", "BOS/LAL"),
    ]
    ledger_store.append_entries(DATE, [_record("power-hit", legs, stake="10")])
    path = tmp_path / "entries" / f"{DATE.isoformat()}.jsonl"
    before = path.read_bytes()

    nightly.resolve_ledger(stats, history_only=False)

    after = path.read_bytes()
    assert before == after


def test_write_resolve_meta_includes_ledger_resolved_field(monkeypatch, tmp_path) -> None:
    real_files = nightly.pkg_resources.files

    def _fake_files(pkg):
        return tmp_path if pkg is nightly.data else real_files(pkg)

    monkeypatch.setattr(nightly.pkg_resources, "files", _fake_files)
    (tmp_path / "runtime").mkdir()
    history = pd.DataFrame({"Actual": [1.0, float("nan")]})

    nightly.write_resolve_meta(
        history,
        n_resolved_hist=3,
        n_resolved_parl=2,
        n_resolved_slips=1,
        n_cleared_slips=1,
        n_resolved_ledger=5,
        failed=[],
    )

    meta = json.loads((tmp_path / "runtime" / "resolve_meta.json").read_text())
    assert meta["ledger_resolved"] == 5


def test_resolve_ledger_settles_each_policy_version_by_its_own_rule(monkeypatch, tmp_path) -> None:
    """The day the policy version changes, one entries file holds both: the morning
    run's policy_v1 records and the afternoon run's policy_v2 records. Each settles by
    its own rule and rolls into its own bankroll, both from the seed."""
    _redirect(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG)}
    legs = [
        _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL", boost=0.87),  # 25 -> hit
        _leg("Player B", "AST", 2.5, "Over", "BOS/LAL", boost=1.16),  # 4 -> hit
    ]
    v1_record = _record("morning", legs, stake="10")
    v2_record = _record("afternoon", legs, stake="10", run_slot="afternoon") | {
        "policy_version": "policy_v2",
        "platform": "Underdog",
        "pair_modifier": 0.9,
    }
    ledger_store.append_entries(DATE, [v1_record, v2_record])

    assert nightly.resolve_ledger(stats, history_only=False) == 2

    table_tier = float(underdog_payouts["power"][2])
    paid = table_tier * 0.87 * 1.16 * 0.9
    settled = pd.read_parquet(tmp_path / "settled_entries.parquet").set_index("id")
    assert settled.loc["morning", "realized_multiplier"] == pytest.approx(table_tier)
    assert settled.loc["afternoon", "realized_multiplier"] == pytest.approx(paid)
    bankroll = pd.read_parquet(tmp_path / "bankroll.parquet").set_index("policy_version")
    assert bankroll["starting_bankroll"].tolist() == [5000.0, 5000.0]
    assert bankroll.loc["policy_v1", "ending_bankroll"] == pytest.approx(
        5000 + 10 * table_tier - 10
    )
    assert bankroll.loc["policy_v2", "ending_bankroll"] == pytest.approx(5000 + 10 * paid - 10)


# What a record has carried since policy_v2, on top of ``_record``'s policy_v1 shape.
_SINCE_V2 = {"platform": "Underdog", "pair_modifier": 1.0}


_BOTH_HIT = [
    _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL"),  # 25 -> hit
    _leg("Player B", "AST", 2.5, "Over", "BOS/LAL"),  # 4 -> hit
]


_ONE_MISS = [
    _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL"),  # 25 -> hit
    _leg("Player C", "PTS", 25.5, "Over", "BOS/LAL"),  # 18 -> miss
]


def test_copies_holding_one_candidate_settle_as_their_own_rows_and_bankrolls(
    monkeypatch, tmp_path
) -> None:
    """Three copies drew the same candidate. Each entry settles as its own row and moves
    its own copy's bankroll from the seed, and a second pass settles nothing."""
    _redirect(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG)}
    stakes = {("safe", 0): "10", ("safe", 1): "25", ("high_ev", 0): "40"}
    v4 = _SINCE_V2 | {"policy_version": "policy_v4"}
    for (persona, replicate_id), stake in stakes.items():
        record = _record(
            "shared", _BOTH_HIT, persona=persona, replicate_id=replicate_id, stake=stake
        )
        ledger_store.append_entries(DATE, [record | v4])

    assert nightly.resolve_ledger(stats, history_only=False) == 3

    settled = pd.read_parquet(tmp_path / "settled_entries.parquet")
    bankroll = pd.read_parquet(tmp_path / "bankroll.parquet")
    assert settled["id"].tolist() == ["shared"] * 3
    assert len(bankroll) == 3
    pnl_by_copy = settled.set_index(["persona", "replicate_id"])["pnl"]
    bankroll_by_copy = bankroll.set_index(["persona", "replicate_id"])
    win_per_dollar = Decimal(str(underdog_payouts["power"][2])) - 1
    for copy, stake in stakes.items():
        pnl = Decimal(stake) * win_per_dollar
        assert Decimal(str(pnl_by_copy.loc[copy])) == pnl
        assert Decimal(str(bankroll_by_copy.loc[copy, "starting_bankroll"])) == Decimal("5000")
        assert Decimal(str(bankroll_by_copy.loc[copy, "ending_bankroll"])) == Decimal("5000") + pnl

    assert nightly.resolve_ledger(stats, history_only=False) == 0
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "settled_entries.parquet"), settled)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "bankroll.parquet"), bankroll)


def test_late_copy_of_a_settled_candidate_settles_only_since_policy_v4(
    monkeypatch, tmp_path_factory, subtests
) -> None:
    """A copy commits a candidate after another copy's entry of it has settled. Since
    policy_v4 the entry is the copy's own and settles on the next pass. Up to policy_v3 a
    settled id held back every record sharing it, and still does: production's policy_v1
    files give every entry of one size the same id, and matching those by copy would
    settle now what the id has held back since August 2026."""
    for policy_version, late_copy_settles in [
        ("policy_v1", 0),
        ("policy_v3", 0),
        ("policy_v4", 1),
        ("policy_v5", 1),
    ]:
        with subtests.test(policy_version=policy_version, late_copy_settles=late_copy_settles):
            tmp_path = tmp_path_factory.mktemp(policy_version)
            _redirect(monkeypatch, tmp_path)
            stats = {"NBA": _StubStats(_GAMELOG)}
            versioned = _SINCE_V2 | {"policy_version": policy_version}
            ledger_store.append_entries(
                DATE, [_record("shared", _BOTH_HIT, replicate_id=0) | versioned]
            )
            assert nightly.resolve_ledger(stats, history_only=False) == 1

            late = _record("shared", _BOTH_HIT, replicate_id=1, run_slot="afternoon") | versioned
            assert ledger_store.append_entries(DATE, [late]) == 1

            assert nightly.resolve_ledger(stats, history_only=False) == late_copy_settles
            settled = pd.read_parquet(tmp_path / "settled_entries.parquet")
            assert settled["replicate_id"].tolist() == [0, 1][: 1 + late_copy_settles]
            assert nightly.resolve_ledger(stats, history_only=False) == 0


def test_a_bankroll_row_counts_its_slates_entries_still_unsettled(monkeypatch, tmp_path) -> None:
    """Once a 0 on every row. A cross-game entry waits for its second game. A record up
    to policy_v3 that a settled id holds back never settles, so it is not waiting."""
    _redirect(monkeypatch, tmp_path)
    two_games = [_BOTH_HIT[0], _leg("Player E", "PTS", 10.5, "Over", "NYK/CHI")]
    v4, v3 = (_SINCE_V2 | {"policy_version": version} for version in ("policy_v4", "policy_v3"))
    ledger_store.append_entries(
        DATE,
        [
            _record("landed", _BOTH_HIT) | v4,
            _record("waiting", two_games) | v4,
            _record("other-copy", two_games, replicate_id=1) | v4,
            _record("shared", _BOTH_HIT) | v3,
            _record("waiting-v3", two_games, replicate_id=1) | v3,
        ],
    )
    counts = ["policy_version", "replicate_id", "n_entries_settled", "n_entries_pending"]

    assert nightly.resolve_ledger({"NBA": _StubStats(_GAMELOG)}, history_only=False) == 2
    bankroll = pd.read_parquet(tmp_path / "bankroll.parquet")
    assert bankroll[counts].to_numpy().tolist() == [["policy_v4", 0, 1, 1], ["policy_v3", 0, 1, 0]]

    held_back = _record("shared", _BOTH_HIT, replicate_id=1, run_slot="afternoon") | v3
    ledger_store.append_entries(DATE, [held_back])
    second_game = pd.DataFrame(
        [{"DATE": "2026-07-12", "TEAM": "NYK", "PLAYER": "Player E", "PTS": 12, "AST": 1}]
    )
    both_games = {"NBA": _StubStats(pd.concat([_GAMELOG, second_game], ignore_index=True))}
    assert nightly.resolve_ledger(both_games, history_only=False) == 3
    bankroll = pd.read_parquet(tmp_path / "bankroll.parquet")
    assert bankroll[counts].to_numpy().tolist()[2:] == [
        ["policy_v4", 0, 1, 0],
        ["policy_v4", 1, 1, 0],
        ["policy_v3", 1, 1, 0],
    ]


def test_day_file_of_an_older_policy_version_settles_as_before(
    monkeypatch, tmp_path_factory, subtests
) -> None:
    """A day's file from an older policy version, each id on it once. Every record still
    settles once, into the row and the bankroll it always did, and a second pass settles
    nothing."""
    for policy_version in ["policy_v1", "policy_v2", "policy_v3"]:
        with subtests.test(policy_version=policy_version):
            tmp_path = tmp_path_factory.mktemp(policy_version)
            _redirect(monkeypatch, tmp_path)
            stats = {"NBA": _StubStats(_GAMELOG)}
            versioned = _SINCE_V2 | {"policy_version": policy_version}
            ledger_store.append_entries(
                DATE,
                [
                    _record("hit", _BOTH_HIT, replicate_id=0) | versioned,
                    _record("miss", _ONE_MISS, replicate_id=1) | versioned,
                ],
            )

            assert nightly.resolve_ledger(stats, history_only=False) == 2

            win = Decimal("10") * Decimal(str(underdog_payouts["power"][2])) - Decimal("10")
            settled = pd.read_parquet(tmp_path / "settled_entries.parquet")
            assert settled[
                ["id", "replicate_id", "misses", "policy_version"]
            ].to_numpy().tolist() == [
                ["hit", 0, 0, policy_version],
                ["miss", 1, 1, policy_version],
            ]
            assert [Decimal(str(pnl)) for pnl in settled["pnl"]] == [win, Decimal("-10")]
            bankroll = pd.read_parquet(tmp_path / "bankroll.parquet")
            assert bankroll["policy_version"].tolist() == [policy_version] * 2
            assert [Decimal(str(end)) for end in bankroll["ending_bankroll"]] == [
                Decimal("5000") + win,
                Decimal("4990"),
            ]
            assert nightly.resolve_ledger(stats, history_only=False) == 0


def _redirect_settle(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        ledger_store, "entries_path", lambda date: tmp_path / f"{date.isoformat()}.jsonl"
    )
    monkeypatch.setattr(ledger_bankroll, "read_settled_entries", lambda date: [])
    monkeypatch.setattr(helpers_io, "read_history", pd.DataFrame)
    monkeypatch.setattr(ledger_settlement, "read_history", pd.DataFrame)


def test_two_leg_power_both_hit_matches_real_power_2_value(monkeypatch, tmp_path) -> None:
    _redirect_settle(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG)}
    legs = [
        _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL"),
        _leg("Player B", "AST", 2.5, "Over", "BOS/LAL"),
    ]
    record = _record("power-hit", legs, contest_variant="power", stake="10")
    ledger_store.append_entries(DATE, [record])

    settled = ledger_settlement.settle_day(DATE, stats, _NoopArchive())

    assert len(settled) == 1
    row = settled[0]
    assert row["misses"] == 0
    assert row["effective_size"] == 2
    expected_mult = float(underdog_payouts["power"][2])
    assert row["realized_multiplier"] == pytest.approx(expected_mult)
    assert row["payout"] == Decimal(str(expected_mult)) * Decimal("10")
    assert row["pnl"] == row["payout"] - Decimal("10")


def test_settle_entry_reads_platform_from_record_and_applies_its_push_rule(
    monkeypatch, tmp_path
) -> None:
    _redirect_settle(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG)}
    legs = [
        _leg("Player A", "PTS", 25.0, "Over", "BOS/LAL", platform="Sleeper"),  # 25==line -> push
        _leg("Player B", "AST", 5.5, "Over", "BOS/LAL", platform="Sleeper"),  # 4 -> miss
    ]
    record = _record(
        "sleeper-push-refund",
        legs,
        contest_variant="power",
        entry_size=2,
        stake="10",
        platform="Sleeper",
    )
    ledger_store.append_entries(DATE, [record])

    settled = ledger_settlement.settle_day(DATE, stats, _NoopArchive())

    assert len(settled) == 1
    row = settled[0]
    assert row["pushes"] == 1
    assert row["misses"] == 1
    assert row["realized_multiplier"] == pytest.approx(1.0)
    assert row["payout"] == row["stake"]
    assert row["pnl"] == Decimal("0")


class _AskedAtArchive(_NoopArchive):
    """Records the instant each leg's close is read as of."""

    def __init__(self) -> None:
        self.asked_at: dict[str, datetime.datetime] = {}

    def get_composite_under_prob(self, league, market, date, player, *, at=None):
        self.asked_at[player] = at
        return float("nan")


def _fantasy_points_leg(stat: str) -> dict[tuple, dict]:
    """Player A's WNBA fantasy-points leg, as a record that stored it under ``stat``."""
    return {
        ("Player A", stat, 30.5, "Over", "WNBA", "2026-07-12"): _leg(
            "Player A", stat, 30.5, "Over", "BOS/LAL", league="WNBA"
        )
    }


def _fantasy_points_history(*rows: tuple[str, str, str, str]) -> pd.DataFrame:
    """WNBA history rows with no model columns, one per ``(player, market, team, kickoff)``."""
    model_cols = {"Dist": np.nan, "CV": np.nan, "Gate": np.nan, "Step": np.nan}
    return pd.DataFrame(rows, columns=["Player", "Market", "Team", "Commence"]).assign(
        League="WNBA", Date="2026-07-12", **model_cols
    )


def test_join_clv_history_rows_folding_onto_one_key_give_one_result_per_leg(monkeypatch) -> None:
    """Underdog's row and Sleeper's are two predictions in history and one key under the
    league's name: left duplicated, that key would fan the join out past the legs. Their
    kickoffs are still resolved as history's two predictions, so Sleeper's row, filed
    under a team that plays later, does not move the instant of the row the leg joins."""
    history = _fantasy_points_history(
        ("Player A", "fantasy points underdog", "BOS", "2026-07-12T17:00:00Z"),
        ("Player A", "fantasy points prizepicks", "NYK", ""),
        ("Player B", "fantasy points underdog", "NYK", "2026-07-12T23:30:00Z"),
    )
    monkeypatch.setattr(ledger_settlement, "read_history", lambda: history)
    legs = _fantasy_points_leg("fantasy points prizepicks")
    archive = _AskedAtArchive()

    result = ledger_settlement.join_clv(legs, archive)

    assert list(result) == list(legs)
    assert archive.asked_at == {"Player A": datetime.datetime(2026, 7, 12, 17)}


_UNDERDOG_FLEX = payout_curve_for("Underdog", "flex")[1]


def _pays(legs: list[int], boost, curve: dict, **kwargs) -> float:
    return float(outcome_payouts(np.array([legs]), boost, curve, **kwargs)[0])


def test_pricer_averages_the_rule_settlement_applies() -> None:
    """The pricer's expectation is the probability-weighted sum of what the rule pays
    every outcome, so a priced entry and a settled one cannot follow different rules."""
    p_win = np.array([0.55, 0.60, 0.50, 0.58])
    p_push = np.array([0.0, 0.05, 0.0, 0.0])
    boosts = np.array([0.74, 0.87, 1.16, 1.30])
    leg_probs = [
        {LEG_WIN: win, LEG_PUSH: push, LEG_LOSS: 1.0 - win - push}
        for win, push in zip(p_win, p_push, strict=True)
    ]
    exact = sum(
        np.prod([probs[leg] for probs, leg in zip(leg_probs, legs, strict=True)])
        * _pays(list(legs), boosts, _UNDERDOG_FLEX, pair_modifier=0.9)
        for legs in itertools.product((LEG_LOSS, LEG_PUSH, LEG_WIN), repeat=4)
    )

    priced = expected_payout_with_pushes(
        p_win,
        p_push,
        np.eye(4),
        boosts,
        _UNDERDOG_FLEX,
        np.random.default_rng(7),
        pair_modifier=0.9,
    )

    assert priced == pytest.approx(exact, abs=0.03)


def test_sleepers_two_pick_refund_applies_only_when_a_pick_voids() -> None:
    curve = {2: [3.0], 3: [5.0]}
    rule = {"full_refund_below_size": SLEEPER_FULL_REFUND_MAX_SIZE}

    assert _pays([LEG_WIN, LEG_WIN], 1.0, curve, **rule) == 3.0
    assert _pays([LEG_WIN, LEG_LOSS], 1.0, curve, **rule) == 0.0
    assert _pays([LEG_PUSH, LEG_LOSS], 1.0, curve, **rule) == 1.0
    # Three picks are past the rule: a void drops the entry a size and a loss still busts it.
    assert _pays([LEG_PUSH, LEG_WIN, LEG_WIN], 1.0, curve, **rule) == 3.0
    assert _pays([LEG_PUSH, LEG_WIN, LEG_LOSS], 1.0, curve, **rule) == 0.0


_HIT, _MISS, _PUSH = 0, 1, None  # analysis.resolve_leg's verdicts


def _settled_multiplier(
    outcomes: list[int | None],
    *,
    contest_variant: str,
    platform: str = "Underdog",
    boosts: list[float] | None = None,
    pair_modifier: float | None = None,
) -> float:
    """Settle one entry whose legs resolved to ``outcomes`` and return what it paid per $1.
    ``pair_modifier=None`` makes it a ``policy_v1`` record (see :func:`_record`)."""
    legs = [
        _leg(f"Player {i}", "PTS", 10.5, "Over", "BOS/LAL", platform=platform, boost=boost)
        for i, boost in enumerate(boosts or [1.0] * len(outcomes))
    ]
    record = _record(
        "entry",
        legs,
        contest_variant=contest_variant,
        platform=platform,
        pair_modifier=pair_modifier,
    )
    leg_outcomes = {
        ledger_settlement.distinct_leg_key(leg): outcome
        for leg, outcome in zip(legs, outcomes, strict=True)
    }
    return ledger_settlement.settle_entry(record, leg_outcomes, {})["realized_multiplier"]


def test_policy_v2_record_settles_on_its_leg_multipliers_and_pair_modifier(
    monkeypatch, tmp_path
) -> None:
    _redirect_settle(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG)}
    legs = [
        _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL", boost=0.87),  # 25 -> hit
        _leg("Player B", "AST", 2.5, "Over", "BOS/LAL", boost=1.16),  # 4 -> hit
        _leg("Player C", "PTS", 10.5, "Over", "BOS/LAL", boost=0.74),  # 18 -> hit
    ]
    ledger_store.append_entries(
        DATE,
        [
            _record("v2-priced", legs, stake="10", pair_modifier=0.9),
            _record("v1-priced", [dict(leg) for leg in legs], stake="10"),
        ],
    )

    by_id = {row["id"]: row for row in ledger_settlement.settle_day(DATE, stats, _NoopArchive())}

    v2 = by_id["v2-priced"]
    assert v2["policy_version"] == "policy_v2"
    assert v2["realized_multiplier"] == pytest.approx(6.5 * 0.87 * 1.16 * 0.74 * 0.9)
    assert v2["payout"] == Decimal(str(v2["realized_multiplier"])) * Decimal("10")
    assert v2["pnl"] == v2["payout"] - Decimal("10")
    v1 = by_id["v1-priced"]
    assert v1["policy_version"] == "policy_v1"
    assert v1["realized_multiplier"] == pytest.approx(float(underdog_payouts["power"][3]))


def test_four_pick_flex_entry_pays_7_2x_with_no_miss_and_1_4x_with_one() -> None:
    """Underdog's 4-pick Flex as the owner read it in the app on 2026-10-08. The one-miss
    tier paid 1.8 when the table was captured on 2026-09-10."""

    def paid(outcomes: list[int | None]) -> float:
        return _settled_multiplier(outcomes, contest_variant="flex", pair_modifier=1.0)

    assert paid([_HIT] * 4) == pytest.approx(7.2)
    assert paid([_MISS] + [_HIT] * 3) == pytest.approx(1.4)


def test_record_stored_before_the_new_fields_loads_and_settles_on_the_bare_table(
    monkeypatch, tmp_path
) -> None:
    """A line as ``policy_v1`` wrote it (no ``pair_modifier``, no ``platform``), read
    straight off disk rather than through ``append_entries``."""
    _redirect_settle(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG)}
    record = _record(
        "stored-v1",
        [
            _leg("Player A", "PTS", 20.5, "Over", "BOS/LAL", boost=1.2),
            _leg("Player B", "AST", 2.5, "Over", "BOS/LAL", boost=1.2),
        ],
    )
    del record["platform"]
    assert "pair_modifier" not in record
    (tmp_path / f"{DATE.isoformat()}.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    assert ledger_store.read_records(DATE) == [record]
    settled = ledger_settlement.settle_day(DATE, stats, _NoopArchive())

    assert settled[0]["policy_version"] == "policy_v1"
    assert settled[0]["realized_multiplier"] == pytest.approx(float(underdog_payouts["power"][2]))


NEXT_DATE = datetime.date(2026, 7, 13)


THIRD_DATE = datetime.date(2026, 7, 14)


def _redirect_bankroll(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        ledger_store, "entries_path", lambda date: tmp_path / f"{date.isoformat()}.jsonl"
    )
    monkeypatch.setattr(
        ledger_bankroll, "SETTLED_ENTRIES_PATH", tmp_path / "settled_entries.parquet"
    )
    monkeypatch.setattr(ledger_bankroll, "BANKROLL_PATH", tmp_path / "bankroll.parquet")


def _settled_row(
    rec_id: str,
    *,
    date: datetime.date = DATE,
    persona: str = "safe",
    replicate_id: int = 0,
    stake: str = "10.00",
    payout: str = "0.00",
    pnl: str = "-10.00",
    policy_version: str = "policy_v1",
) -> dict:
    return {
        "id": rec_id,
        "date": date.isoformat(),
        "persona": persona,
        "run_slot": "morning",
        "replicate_id": replicate_id,
        "contest_variant": "power",
        "entry_size": 2,
        "effective_size": 2,
        "misses": 1,
        "pushes": 0,
        "realized_multiplier": 0.0,
        "stake": Decimal(stake),
        "payout": Decimal(payout),
        "pnl": Decimal(pnl),
        "game_span": 1,
        "committed_at": "2026-07-12T12:00:00Z",
        "policy_version": policy_version,
        "git_sha": "deadbeef",
        "clv_leg_count": 2,
        "model_clv_mean": 0.03,
        "market_clv_mean": 0.01,
        "settled_at": "2026-07-13T04:00:00Z",
    }


def test_update_bankroll_last_row_ends_at_the_seed_plus_all_settled_pnl(
    monkeypatch, tmp_path
) -> None:
    """The invariant the chain exists to keep, over passes written in the orders the
    nightly settle produces: a date in two passes, an older date's late pass, two copies
    and two policy versions side by side."""
    _redirect_bankroll(monkeypatch, tmp_path)
    passes = [
        (DATE, [_settled_row("a", pnl="50.00"), _settled_row("b", replicate_id=1, pnl="-25.00")]),
        (DATE, [_settled_row("c", pnl="-20.00")]),
        (
            NEXT_DATE,
            [
                _settled_row("d", date=NEXT_DATE, pnl="75.00"),
                _settled_row("e", date=NEXT_DATE, replicate_id=1, pnl="30.00"),
            ],
        ),
        (DATE, [_settled_row("f", replicate_id=1, pnl="12.50")]),
        (
            THIRD_DATE,
            [
                _settled_row("g", date=THIRD_DATE, pnl="-10.00"),
                _settled_row("h", date=THIRD_DATE, replicate_id=1, pnl="40.00"),
                _settled_row("i", date=THIRD_DATE, pnl="5.00", policy_version="policy_v2"),
            ],
        ),
    ]
    seed_plus_pnl: dict[tuple[str, str, int], Decimal] = {}
    for date, rows in passes:
        ledger_bankroll.update_bankroll(date, rows)
        for row in rows:
            trajectory = (row["policy_version"], row["persona"], row["replicate_id"])
            seed_plus_pnl[trajectory] = seed_plus_pnl.get(trajectory, Decimal("5000")) + row["pnl"]

    df = ledger_bankroll.read_parquet_safe(ledger_bankroll.BANKROLL_PATH)
    last_ending = df.groupby(["policy_version", "persona", "replicate_id"])[
        "ending_bankroll"
    ].last()
    assert {key: Decimal(str(end)) for key, end in last_ending.items()} == seed_plus_pnl


def test_update_bankroll_keeps_policy_versions_apart(
    monkeypatch, tmp_path_factory, subtests
) -> None:
    """A new policy version is a new bettor: it starts from the seed bankroll while the
    old version's trajectory carries on. Holds too when day one sits in a table written
    before the ``policy_version`` column existed, every row of which is policy_v1."""
    for day_one_table in ["current", "written_before_policy_version"]:
        with subtests.test(day_one_table=day_one_table):
            tmp_path = tmp_path_factory.mktemp(day_one_table)
            _redirect_bankroll(monkeypatch, tmp_path)
            ledger_bankroll.update_bankroll(DATE, [_settled_row("id-1", pnl="100.00")])
            if day_one_table == "written_before_policy_version":
                path = tmp_path / "bankroll.parquet"
                pd.read_parquet(path).drop(columns="policy_version").to_parquet(path)

            ledger_bankroll.update_bankroll(
                NEXT_DATE,
                [
                    _settled_row("id-2", date=NEXT_DATE, pnl="-40.00"),
                    _settled_row("id-3", date=NEXT_DATE, pnl="25.00", policy_version="policy_v2"),
                ],
            )

            df = ledger_bankroll.read_parquet_safe(ledger_bankroll.BANKROLL_PATH)
            assert list(df.columns) == [
                "date",
                "policy_version",
                "persona",
                "replicate_id",
                "starting_bankroll",
                "daily_pnl",
                "ending_bankroll",
                "n_entries_settled",
                "n_entries_pending",
            ]
            assert df.loc[df["date"] == DATE.isoformat(), "policy_version"].tolist() == [
                "policy_v1"
            ]
            day_two = df.loc[df["date"] == NEXT_DATE.isoformat()].set_index("policy_version")
            assert Decimal(str(day_two.loc["policy_v1", "starting_bankroll"])) == Decimal("5100.00")
            assert Decimal(str(day_two.loc["policy_v1", "ending_bankroll"])) == Decimal("5060.00")
            assert Decimal(str(day_two.loc["policy_v2", "starting_bankroll"])) == Decimal("5000")
            assert Decimal(str(day_two.loc["policy_v2", "ending_bankroll"])) == Decimal("5025.00")


def test_committed_sleeper_flex_settles_the_locked_tier_on_one_miss():
    legs = [
        _leg(f"Player {i}", "PTS", 10.5, "Over", "BOS/LAL", platform="Sleeper", boost=1.8)
        for i in range(5)
    ]
    record = _record("quoted", legs, contest_variant="flex", platform="Sleeper", pair_modifier=0.95)
    record.update(policy_version="policy_v6", payout_tiers=[8.5, 2.1, 1.25])
    outcomes = {ledger_settlement.distinct_leg_key(leg): int(i == 0) for i, leg in enumerate(legs)}
    result = ledger_settlement.settle_entry(record, outcomes, {})
    assert result["misses"] == 1
    assert result["payout"] == Decimal("21")
    assert result["pnl"] == Decimal("11")


def test_nightly_settles_board_team_codes_against_league_logs(monkeypatch, tmp_path):
    _redirect(monkeypatch, tmp_path)
    stats = {"NBA": _StubStats(_GAMELOG.replace({"BOS": "LAC", "LAL": "SAS"}))}
    legs = [
        _leg("Player A", "PTS", 20.5, "Over", "LA/SA"),
        _leg("Player C", "AST", 7.5, "Over", "LA/SA"),
    ]
    ledger_store.append_entries(DATE, [_record("aliases", legs)])
    assert nightly.resolve_ledger(stats, history_only=False) == 1
    row = ledger_bankroll.read_settled_entries(DATE)[0]
    assert row["pushes"] == row["misses"] == 0


def test_nightly_waits_for_missing_stats_without_blocking_other_entries(monkeypatch, tmp_path):
    _redirect(monkeypatch, tmp_path)
    log = _GAMELOG.copy()
    log.loc[0, "PTS"] = float("nan")
    stats = {"NBA": _StubStats(log)}
    other = _leg("Player C", "AST", 7.5, "Over", "BOS/LAL")
    records = []
    for name, player, stat, line, side in [
        ("over", "Player A", "PTS", 20.5, "Over"),
        ("under", "Player A", "PTS", 20.5, "Under"),
        ("absent-stat", "Player A", "REB", 5.5, "Over"),
        ("push", "Player B", "PTS", 10, "Over"),
        ("void", "Inactive", "PTS", 10, "Over"),
    ]:
        legs = [_leg(player, stat, line, side, "BOS/LAL"), other]
        rec = _record(name, legs, pair_modifier=1.0)
        rec.update(policy_version="recheck_v1", payout_tiers=[3.0])
        records.append(rec)
    ledger_store.append_entries(DATE, records)

    assert nightly.resolve_ledger(stats, history_only=False) == 2
    first = ledger_bankroll.read_settled_entries(DATE)
    assert {r["id"]: r["pushes"] for r in first} == {"push": 1, "void": 1}

    stats["NBA"].gamelog = _GAMELOG.assign(REB=[5, 6, 7, 8])
    assert nightly.resolve_ledger(stats, history_only=False) == 3
    final = ledger_bankroll.read_settled_entries(DATE)
    assert {r["id"]: r["misses"] for r in final if not r["pushes"]} == {
        "over": 0,
        "under": 1,
        "absent-stat": 1,
    }
    assert nightly.resolve_ledger(stats, history_only=False) == 0
