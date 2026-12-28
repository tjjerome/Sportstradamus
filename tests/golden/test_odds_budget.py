"""Golden pins for ``helpers.odds_budget`` — the Odds API credit-budget governor.

Covers the monthly cycle arithmetic (``cycle_bounds``), the activity tiers
(``classify_tier`` and the ``league_is_live`` update gate), the broad-run
props/game-line admission decision (``broad_run_allowance``, including the
once-a-day starvation escape), the JSONL usage-ledger writer
(``record_response``), and the ledger-derived cost estimator
(``estimate_costs``). Allowance/estimator configs are built inline so the
pins track the code, not the committed tunables; the committed file's schema
and its August starvation behavior are pinned against ``BUDGET_CFG``.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner

from sportstradamus import moneylines
from sportstradamus.helpers import io, odds_budget
from sportstradamus.helpers.odds_budget import BudgetDecision
from sportstradamus.helpers.stages import DEADLINE_ENV

# Cycle end 2026-08-01 makes days_left exactly 10.0, so every reserve /
# per_slot float asserted below is exact.
_TEN_DAYS_LEFT = datetime(2026, 7, 22, tzinfo=UTC)
_NOW = datetime(2026, 7, 10, 12, 0, tzinfo=UTC)

_QUOTA_HEADERS = {
    "X-Requests-Remaining": "17500",
    "X-Requests-Used": "2500",
    "X-Requests-Last": "5",
}

_ESTIMATE_CFG = {"estimate_window_days": 7, "floor_min_per_day": 10}


def _allowance_cfg(**overrides) -> dict:
    cfg = {
        "cycle_reset_day": 1,
        "broad_slots_per_day": 3,
        "floor_safety_factor": 1.0,
        "default_league_run_cost": 500,
        "league_priority": ["NBA", "MLB", "NFL", "NHL", "WNBA"],
    }
    cfg.update(overrides)
    return cfg


class _FakeResponse:
    def __init__(self, headers, status_code=200, payload=None):
        self.headers = headers
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def _governed(monkeypatch, tmp_path, kind="broad"):
    """Sandbox the ledger path + key names and stamp a fresh run context."""
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(odds_budget, "ODDS_USAGE_LEDGER_PATH", ledger)
    monkeypatch.setattr(
        odds_budget, "_KEY_NAMES", {"fake-plus": "odds_api_plus", "fake-margin": "odds_api"}
    )
    odds_budget.set_run_context(kind)
    return ledger


def _ledger_line(
    days_ago, kind, cost, key="odds_api_plus", run="r1", league=None, endpoint="event_odds"
) -> str:
    record = {
        "ts": (_NOW - timedelta(days=days_ago)).isoformat(),
        "run": run,
        "kind": kind,
        "key": key,
        "endpoint": endpoint,
        "sport_key": None,
        "league": league,
        "cost": cost,
        "used": 0,
        "remaining": 0,
        "status": 200,
    }
    return json.dumps(record) + "\n"


def test_budget_cfg_schema() -> None:
    assert set(odds_budget.BUDGET_CFG) == {
        "cycle_credits",
        "cycle_reset_day",
        "enforce",
        "broad_slots_per_day",
        "floor_safety_factor",
        "floor_min_per_day",
        "default_league_run_cost",
        "estimate_window_days",
        "poll_horizon_days",
        "promote_within_days",
        "league_priority",
        "league_seed_costs",
        "backfill",
    }
    assert set(odds_budget.BUDGET_CFG["league_seed_costs"]) == set(
        odds_budget.BUDGET_CFG["league_priority"]
    )


def test_cycle_bounds() -> None:
    """Mid-cycle, either side of the reset, a reset day past the month's end, and January."""
    cases = [
        (datetime(2026, 7, 10), 1, datetime(2026, 7, 1), datetime(2026, 8, 1)),
        (datetime(2026, 7, 14), 15, datetime(2026, 6, 15), datetime(2026, 7, 15)),
        (datetime(2026, 7, 15), 15, datetime(2026, 7, 15), datetime(2026, 8, 15)),
        (datetime(2026, 2, 15), 31, datetime(2026, 1, 31), datetime(2026, 2, 28)),
        (datetime(2026, 2, 28), 31, datetime(2026, 2, 28), datetime(2026, 3, 31)),
        (datetime(2026, 1, 5), 15, datetime(2025, 12, 15), datetime(2026, 1, 15)),
    ]
    for now, reset_day, start, end in cases:
        utc = [moment.replace(tzinfo=UTC) for moment in (now, start, end)]
        assert odds_budget.cycle_bounds(utc[0], reset_day) == (utc[1], utc[2]), (now, reset_day)


_TIER_CFG = {"poll_horizon_days": 14, "promote_within_days": 1}


def test_classify_tier_by_days_to_next_game() -> None:
    assert odds_budget.classify_tier(0.5, None, _TIER_CFG) == "live"
    assert odds_budget.classify_tier(-0.1, None, _TIER_CFG) == "live"  # in-progress game
    assert odds_budget.classify_tier(5.0, None, _TIER_CFG) == "preseason"
    assert odds_budget.classify_tier(14.0, None, _TIER_CFG) == "preseason"
    assert odds_budget.classify_tier(14.1, None, _TIER_CFG) is None
    assert odds_budget.classify_tier(None, None, _TIER_CFG) is None
    # NFL weekdays / all-star breaks: a live league with its next game days
    # out stays live; a preseason league only promotes at the 1-day mark.
    assert odds_budget.classify_tier(5.0, "live", _TIER_CFG) == "live"
    assert odds_budget.classify_tier(5.0, "preseason", _TIER_CFG) == "preseason"
    assert odds_budget.classify_tier(20.0, "live", _TIER_CFG) is None


def _write_activity(monkeypatch, tmp_path, snapshot) -> None:
    path = tmp_path / "league_activity.json"
    monkeypatch.setattr(io, "LEAGUE_ACTIVITY_PATH", path)
    path.unlink(missing_ok=True)
    if snapshot is not None:
        path.write_text(json.dumps(snapshot))


def _stale(leagues) -> dict:
    return {"updated": (datetime.now(UTC) - timedelta(days=4)).isoformat(), "leagues": leagues}


def test_league_is_live_reads_a_fresh_snapshot_else_the_season_start(monkeypatch, tmp_path) -> None:
    snapshot = {
        "updated": datetime.now(UTC).isoformat(),
        "leagues": {
            "MLB": {"tier": "live"},
            "NFL": {"tier": "preseason"},
            "NHL": {"tier": "idle", "last_game": "2026-06-20T00:00:00Z"},
        },
    }
    _write_activity(monkeypatch, tmp_path, snapshot)
    # Both active tiers poll; idle or absent leagues don't, even if
    # season_start says live.
    assert odds_budget.league_is_live("MLB", date(2099, 1, 1))
    assert odds_budget.league_is_live("NFL", date(2099, 1, 1))
    assert not odds_budget.league_is_live("NHL", date(2000, 1, 1))
    assert not odds_budget.league_is_live("NBA", date(2000, 1, 1))

    today = datetime.now(UTC).date()
    _write_activity(monkeypatch, tmp_path, _stale({"NBA": {"tier": "live"}}))
    assert not odds_budget.league_is_live("NBA", today + timedelta(days=30))
    assert odds_budget.league_is_live("MLB", today + timedelta(days=6))

    _write_activity(monkeypatch, tmp_path, None)
    assert odds_budget.league_is_live("NBA", today - timedelta(days=100))
    assert not odds_budget.league_is_live("NFL", today + timedelta(days=30))


def _game_ts(days: float) -> str:
    return (datetime.now(UTC) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_update_window_open_around_scheduled_games(monkeypatch, tmp_path) -> None:
    snapshot = {
        "updated": datetime.now(UTC).isoformat(),
        "leagues": {
            "MLB": {"tier": "live", "next_game": _game_ts(0.3)},
            "NFL": {"tier": "preseason", "next_game": _game_ts(12)},
            "WNBA": {"tier": "preseason", "next_game": _game_ts(9)},
            "NHL": {"tier": "idle", "last_game": _game_ts(-5)},
            "NBA": {"tier": "idle", "last_game": _game_ts(-11)},
        },
    }
    _write_activity(monkeypatch, tmp_path, snapshot)
    far_start = datetime.now(UTC).date() + timedelta(days=60)
    assert odds_budget.update_window_open("MLB", far_start)
    assert not odds_budget.update_window_open("NFL", far_start)  # opener 12d out, window is 10
    assert odds_budget.update_window_open("WNBA", far_start)
    assert odds_budget.update_window_open("NHL", far_start)  # post-season ingest tail
    assert not odds_budget.update_window_open("NBA", far_start)  # tail expired
    # Never-seen league is closed even when season_start would allow it.
    assert not odds_budget.update_window_open("XFL", datetime.now(UTC).date())

    _write_activity(monkeypatch, tmp_path, None)
    today = datetime.now(UTC).date()
    assert odds_budget.update_window_open("NBA", today + timedelta(days=9))
    assert not odds_budget.update_window_open("NBA", today + timedelta(days=11))

    monkeypatch.setenv("SPORTSTRADAMUS_FORCE_UPDATE", "1")
    assert odds_budget.update_window_open("NBA", date(2099, 1, 1))


def test_season_opener_converts_to_chicago_date(monkeypatch, tmp_path) -> None:
    leagues = {
        # 00:15Z is the prior evening in America/Chicago.
        "NFL": {"tier": "preseason", "opener": "2026-09-10T00:15:00Z"},
        "MLB": {"tier": "live", "next_game": "2026-07-10T22:41:00Z"},
    }
    _write_activity(
        monkeypatch, tmp_path, {"updated": datetime.now(UTC).isoformat(), "leagues": leagues}
    )
    assert odds_budget.season_opener("NFL") == date(2026, 9, 9)
    assert odds_budget.season_opener("MLB") is None  # mid-season, opener never observed
    assert odds_budget.season_opener("NBA") is None

    _write_activity(monkeypatch, tmp_path, _stale(leagues))
    assert odds_budget.season_opener("NFL") is None


def test_broad_run_allowance_admits_all() -> None:
    decision = odds_budget.broad_run_allowance(
        _TEN_DAYS_LEFT,
        10000,
        {"NBA": "live", "WNBA": "live"},
        100.0,
        {"NBA": 100.0, "WNBA": 50.0},
        {},
        _allowance_cfg(),
    )
    # reserve 2680 = close 1000 + mornings 150 * 10 days + game lines 3 * 2 leagues * 3
    # slots * 10 days; 7320 over the two later slots a day is 366 a slot, half to props.
    assert decision == BudgetDecision(
        ("NBA", "WNBA"), ("NBA", "WNBA"), "ok", 2680.0, 366.0, 7320.0, 183.0
    )


def test_broad_run_allowance_admits_nothing_under_the_floor_or_when_idle() -> None:
    decision = odds_budget.broad_run_allowance(
        _TEN_DAYS_LEFT, 1000, {"NBA": "live"}, 100.0, {"NBA": 1.0}, {}, _allowance_cfg()
    )
    # Close floor breached: no props AND no game lines.
    assert decision == BudgetDecision((), (), "floor_reserve", 1100.0, 0.0, -100.0, 0.0)
    morning = odds_budget.broad_run_allowance(
        _TEN_DAYS_LEFT,
        1000,
        {"NBA": "live"},
        100.0,
        {"NBA": 1.0},
        {},
        _allowance_cfg(),
        morning=True,
    )
    assert morning == BudgetDecision((), (), "floor_reserve", 1000.0, 0.0, 0.0, 0.0)

    decision = odds_budget.broad_run_allowance(
        _TEN_DAYS_LEFT, 5000, {}, 100.0, {"NBA": 1.0}, {}, _allowance_cfg()
    )
    assert decision == BudgetDecision((), (), "idle", 0.0, 0.0, 0.0, 0.0)


def test_the_morning_spends_a_days_share_above_the_close_floor_on_the_stalest_leagues() -> None:
    def morning(remaining, last_paid):
        return odds_budget.broad_run_allowance(
            _TEN_DAYS_LEFT,
            remaining,
            {"NBA": "live", "MLB": "live", "WNBA": "preseason"},
            100.0,
            {"NBA": 150.0, "MLB": 100.0, "WNBA": 40.0},
            last_paid,
            _allowance_cfg(),
            morning=True,
        )

    # 4000 above the 1000 close reserve over 10 days: a 400 share buys every league's
    # props, unpaced by the later runs' reserve; the early windows are floor, uncapped.
    assert morning(5000, {}) == BudgetDecision(
        ("NBA", "MLB", "WNBA"), ("NBA", "MLB", "WNBA"), "ok", 1000.0, 400.0, 4000.0, 0.0
    )
    # A 200 share: the live league bought longest ago goes first, preseason last.
    bought = {"NBA": _TEN_DAYS_LEFT - timedelta(hours=20), "MLB": _TEN_DAYS_LEFT}
    assert morning(3000, bought).allowed_leagues == ("NBA", "WNBA")
    assert morning(3000, {"NBA": _TEN_DAYS_LEFT}).allowed_leagues == ("MLB", "WNBA")


def test_broad_run_allowance_partial_respects_priority_and_tier() -> None:
    decision = odds_budget.broad_run_allowance(
        _TEN_DAYS_LEFT,
        11810,
        {"NFL": "live", "MLB": "live", "NBA": "live"},
        100.0,
        {"NBA": 150.0, "MLB": 100.0, "NFL": 40.0},
        {"MLB": _TEN_DAYS_LEFT - timedelta(hours=1)},  # fresh: keeps the escape out of the way
        _allowance_cfg(),
    )
    # props share 191: NBA (150) admits leaving 41, MLB (100) no longer fits, NFL
    # (40) still does — admission order comes from cfg, not the tiers dict.
    assert decision == BudgetDecision(
        ("NBA", "NFL"), ("NBA", "MLB", "NFL"), "partial", 4170.0, 382.0, 7640.0, 191.0
    )

    decision = odds_budget.broad_run_allowance(
        _TEN_DAYS_LEFT,
        11210,
        {"NBA": "preseason", "MLB": "live", "WNBA": "live"},
        100.0,
        {"NBA": 40.0, "MLB": 100.0, "WNBA": 90.0},
        {},
        _allowance_cfg(),
    )
    # props share 191: live MLB (100) and WNBA (90) admit first despite NBA
    # leading the priority list; preseason NBA (40) no longer fits.
    assert decision == BudgetDecision(
        ("MLB", "WNBA"), ("MLB", "WNBA", "NBA"), "partial", 3570.0, 382.0, 7640.0, 191.0
    )


def test_broad_run_allowance_no_fit_keeps_the_game_lines() -> None:
    decision = odds_budget.broad_run_allowance(
        _TEN_DAYS_LEFT,
        8000,
        {"NBA": "live"},
        100.0,
        {"NBA": 300.0},
        {"NBA": _TEN_DAYS_LEFT},  # fresh: keeps the escape out of the way
        _allowance_cfg(),
    )
    # Game lines and the game-market half survive a props no_fit.
    assert decision == BudgetDecision((), ("NBA",), "no_fit", 4090.0, 195.5, 3910.0, 97.75)


def test_broad_run_allowance_rolls_skipped_league_forward() -> None:
    cfg = _allowance_cfg()
    early = odds_budget.broad_run_allowance(
        _TEN_DAYS_LEFT, 14000, {"NBA": "live"}, 0.0, {"NBA": 500.0}, {}, cfg
    )
    # 500 also outprices the 445.5 day share, so the starvation escape stays shut.
    assert early == BudgetDecision((), ("NBA",), "no_fit", 5090.0, 445.5, 8910.0, 222.75)
    # Nothing spent, but fewer slots left in the cycle -> a bigger per-slot
    # share admits the league skipped eight days earlier.
    late = odds_budget.broad_run_allowance(
        datetime(2026, 7, 30, tzinfo=UTC), 14000, {"NBA": "live"}, 0.0, {"NBA": 500.0}, {}, cfg
    )
    assert late == BudgetDecision(("NBA",), ("NBA",), "ok", 1018.0, 3245.5, 12982.0, 1622.75)
    now = datetime(2026, 7, 31, 18, 0, tzinfo=UTC)  # 0.25 days -> 0.5 slots, floored to 1.0
    last = odds_budget.broad_run_allowance(
        now, 14000, {"NBA": "live"}, 0.0, {"NBA": 3000.0}, {}, cfg
    )
    assert last.per_slot == last.spendable
    assert last.allowed_leagues == ("NBA",)


def test_broad_run_allowance_starvation_escape() -> None:
    """One starved live league per run, in priority order, within the day's props share."""

    def decide(tiers, costs, last_paid):
        return odds_budget.broad_run_allowance(
            _TEN_DAYS_LEFT, 15680, tiers, 100.0, costs, last_paid, _allowance_cfg()
        )

    # Props share 200 fits neither; both are starved (no last_paid) and both fit
    # the 400 day share, but only the first in priority escapes this run.
    decision = decide({"NBA": "live", "MLB": "live"}, {"NBA": 300.0, "MLB": 350.0}, {})
    assert (decision.allowed_leagues, decision.reason) == (("NBA",), "partial")
    # Starved and under the 579.5 day share, but preseason: game lines only.
    assert decide({"NBA": "preseason"}, {"NBA": 300.0}, {}) == BudgetDecision(
        (), ("NBA",), "no_fit", 4090.0, 579.5, 11590.0, 289.75
    )
    # Bought 12h ago (< STARVED_PROPS_AFTER_DAYS): the escape stays shut. The
    # same cell 36h unbought escapes against the 579.5 day share.
    fresh = {"NBA": _TEN_DAYS_LEFT - timedelta(hours=12)}
    assert decide({"NBA": "live"}, {"NBA": 300.0}, fresh).allowed_leagues == ()
    unbought = {"NBA": _TEN_DAYS_LEFT - timedelta(hours=36)}
    assert decide({"NBA": "live"}, {"NBA": 300.0}, unbought).allowed_leagues == ("NBA",)
    # Both starved; NBA (500) outprices the 325 day share, so the escape falls
    # through to the cheaper WNBA instead of burning the run on nothing.
    decision = decide({"NBA": "live", "WNBA": "live"}, {"NBA": 500.0, "WNBA": 300.0}, {})
    assert decision.allowed_leagues == ("WNBA",)


def test_the_shipped_configs_mornings_rotate_through_every_live_league() -> None:
    """The committed config must not starve MLB props (the 2026-07/08 incident).

    Under the shipped tunables (20k credits, floor 300, MLB seeded at 220, the priciest
    live league) a morning's share cannot buy every live league, so it buys the stalest
    first and the league it skips leads the next morning. Game lines stay on for the
    whole live slate throughout.
    """
    cfg = odds_budget.BUDGET_CFG
    # Guard: a CI config stub swapping the committed file would silently
    # retune every number below.
    assert cfg["cycle_credits"] == 20000
    assert cfg["league_seed_costs"]["MLB"] == 220
    tiers = {"WNBA": "live", "MLB": "live", "NFL": "live"}
    seeds = cfg["league_seed_costs"]
    floor = cfg["floor_min_per_day"]
    for now, remaining in (
        (datetime(2026, 8, 1, 13, tzinfo=UTC), 20000),
        (datetime(2026, 8, 15, 13, tzinfo=UTC), 11000),
    ):
        first = odds_budget.broad_run_allowance(
            now, remaining, tiers, floor, seeds, {}, cfg, morning=True
        )
        assert first.gameline_leagues == ("WNBA", "NFL", "MLB")
        assert "MLB" not in first.allowed_leagues, now
        bought = dict.fromkeys(first.allowed_leagues, now)
        later = now + timedelta(days=1)
        second = odds_budget.broad_run_allowance(
            later, remaining - 500, tiers, floor, seeds, bought, cfg, morning=True
        )
        assert second.allowed_leagues[0] == "MLB", now


def test_record_response_writes_one_keyed_line_per_call_and_never_the_secret(
    monkeypatch, tmp_path
) -> None:
    ledger = _governed(monkeypatch, tmp_path)
    urls = [
        moneylines.ODDS_API_SPORTS_URL,
        moneylines.ODDS_API_EVENT_ODDS_URL.format(sport="basketball_nba", eventId="ev1"),
        moneylines.ODDS_API_ODDS_URL.format(sport="basketball_nba"),
        moneylines.ODDS_API_HISTORICAL_ODDS_URL.format(sport="basketball_nba"),
    ]
    for url in urls:
        odds_budget.record_response(url, {"apiKey": "fake-plus"}, _FakeResponse(_QUOTA_HEADERS))

    text = ledger.read_text()
    assert "fake-plus" not in text
    records = [json.loads(line) for line in text.splitlines()]
    assert len(records) == len(urls)
    assert [r["endpoint"] for r in records] == ["sports_index", "event_odds", "odds", "hist_odds"]
    assert [r["sport_key"] for r in records] == [None] + ["basketball_nba"] * 3
    assert [r["league"] for r in records] == [None] + ["NBA"] * 3
    first = records[0]
    assert set(first) == {
        "ts",
        "run",
        "kind",
        "key",
        "endpoint",
        "sport_key",
        "league",
        "cost",
        "used",
        "remaining",
        "status",
    }
    assert first["kind"] == "broad"
    assert first["key"] == "odds_api_plus"
    assert (first["cost"], first["used"], first["remaining"]) == (5, 2500, 17500)
    assert first["status"] == 200
    summary = odds_budget.run_summary()
    assert {r["run"] for r in records} == {summary["run_id"]}
    assert (summary["calls"], summary["cost"]) == (4, 20)


def test_record_response_counts_a_failed_call_and_skips_one_without_quota_headers(
    monkeypatch, tmp_path
) -> None:
    ledger = _governed(monkeypatch, tmp_path)
    odds_budget.record_response(
        moneylines.ODDS_API_SPORTS_URL, {"apiKey": "fake-plus"}, _FakeResponse({})
    )
    assert not ledger.exists()
    summary = odds_budget.run_summary()
    assert (summary["calls"], summary["cost"]) == (0, 0)

    url = moneylines.ODDS_API_EVENT_ODDS_URL.format(sport="basketball_nba", eventId="ev1")
    for response in (
        _FakeResponse(_QUOTA_HEADERS, status_code=404),
        _FakeResponse({}, status_code=503),
        _FakeResponse(_QUOTA_HEADERS),
    ):
        odds_budget.record_response(url, {"apiKey": "fake-plus"}, response)
    summary = odds_budget.run_summary()
    assert (summary["calls"], summary["failed"]) == (2, 2)
    odds_budget.set_run_context("broad")
    assert odds_budget.run_summary()["failed"] == 0


def test_estimate_costs_floor_and_league_means(monkeypatch, tmp_path) -> None:
    ledger = _governed(monkeypatch, tmp_path)
    ledger.write_text(
        _ledger_line(1, "close_lines", 100)
        + _ledger_line(2, "close_lines", 40)
        + _ledger_line(1, "broad", 30, run="r1", league="NBA")
        + _ledger_line(1, "broad", 20, run="r1", league="NBA")
        + _ledger_line(2, "broad", 100, run="r2", league="NBA")
        + _ledger_line(2, "broad", 60, run="r2", league="WNBA")
        + _ledger_line(3, "morning", 150, run="r3", league="NBA")
        + _ledger_line(1, "morning_games", 70, run="r4", league="NBA")
        + _ledger_line(1, "broad_games", 500, run="r1", league="NBA")
    )
    cfg = {**_ESTIMATE_CFG, "league_seed_costs": {"NBA": 100, "MLB": 300}}
    floor_per_day, league_costs, last_paid = odds_budget.estimate_costs(_NOW, cfg)
    assert floor_per_day == 30.0  # close lines and the morning's game markets: (100 + 40 + 70) / 7
    # NBA: mean of the broad and morning props run totals 50, 100 and 150, beating its seed;
    # game-market spend never prices props; unseen MLB keeps its seed.
    assert league_costs == {"NBA": 100.0, "WNBA": 60.0, "MLB": 300}
    # Newest paid-props row per league.
    assert last_paid == {"NBA": _NOW - timedelta(days=1), "WNBA": _NOW - timedelta(days=2)}

    ledger.write_text(_ledger_line(1, "close_lines", 14))  # 2/day observed, under the floor
    assert odds_budget.estimate_costs(_NOW, _ESTIMATE_CFG)[0] == 10.0


def test_estimate_costs_reads_only_the_windows_own_rows(monkeypatch, tmp_path) -> None:
    """Stale, off-key and untagged rows never count; a torn final line is skipped; old rows prune."""
    ledger = _governed(monkeypatch, tmp_path)
    recent = _ledger_line(1, "close_lines", 140)
    ledger.write_text(
        _ledger_line(50, "close_lines", 999)  # past the prune horizon
        + recent
        + _ledger_line(8, "close_lines", 7000)  # outside the 7-day window
        + _ledger_line(1, "close_lines", 7000, key="odds_api_max")  # backfill key
        + _ledger_line(1, "unknown", 7000, league="NBA")  # untagged run kind
        + _ledger_line(8, "broad", 7000, run="r0", league="NBA")  # outside the window
        + _ledger_line(1, "broad", 7000, run="r1", league="NBA", key="odds_api")  # margin key
        + '{"ts": "2026-07-10T'
    )
    floor_per_day, league_costs, last_paid = odds_budget.estimate_costs(_NOW, _ESTIMATE_CFG)
    assert floor_per_day == 20.0  # only the recent close-lines row counts
    assert league_costs == {}
    assert last_paid == {}
    assert recent in ledger.read_text()
    assert '"cost": 999' not in ledger.read_text()


def test_estimate_costs_ignores_free_probe_runs_when_pricing_a_league(
    monkeypatch, tmp_path
) -> None:
    """Cost-0 runs must not price a league — a skipped league is not a cheap one.

    Every broad run logs a free ``events`` tiering probe per league, so a league the
    governor keeps excluding accumulates zero-cost runs. Averaging those in measures
    how often it was skipped, not what it costs: MLB decayed to 37.5 against a true
    218.5, and out-of-season leagues priced at 0.0 — which would have waved NFL
    through as free the moment its season opened. A league with only free probes
    reports no mean at all and falls back to its seed.
    """
    ledger = _governed(monkeypatch, tmp_path)
    ledger.write_text(
        _ledger_line(1, "broad", 200, run="r1", league="MLB")
        + _ledger_line(1, "broad", 0, run="r2", league="MLB")  # probe-only run
        + _ledger_line(1, "broad", 0, run="r3", league="MLB")
        + _ledger_line(1, "broad", 0, run="r1", league="NFL")  # never bought at all
    )
    cfg = {**_ESTIMATE_CFG, "league_seed_costs": {"NFL": 165}}
    _, league_costs, last_paid = odds_budget.estimate_costs(_NOW, cfg)
    assert league_costs == {"MLB": 200.0, "NFL": 165}
    assert last_paid == {"MLB": _NOW - timedelta(days=1)}  # free probes never stamp last_paid


def test_estimate_costs_gameline_rows_never_price_props(monkeypatch, tmp_path) -> None:
    """Game-line spend (endpoint ``odds``) is not props spend.

    Game lines ride every broad run at ~3 credits even for leagues without
    props admission, so folding them in would price a starved league's props
    near 3 and stamp ``last_paid`` — un-starving MLB with a purchase that
    never happened. Only ``event_odds`` rows count for both outputs.
    """
    ledger = _governed(monkeypatch, tmp_path)
    ledger.write_text(
        _ledger_line(1, "broad", 3, run="r1", league="MLB", endpoint="odds")
        + _ledger_line(2, "broad", 60, run="r2", league="WNBA")
    )
    cfg = {**_ESTIMATE_CFG, "league_seed_costs": {"MLB": 220}}
    _, league_costs, last_paid = odds_budget.estimate_costs(_NOW, cfg)
    assert league_costs == {"MLB": 220, "WNBA": 60.0}  # seed retained, not 3.0
    assert last_paid == {"WNBA": _NOW - timedelta(days=2)}


def _backfill_cfg(reset_day: int) -> dict:
    return _allowance_cfg(
        cycle_reset_day=reset_day,
        floor_safety_factor=2.0,
        estimate_window_days=7,
        floor_min_per_day=10,
    )


def _two_live_leagues_and_a_week_of_spend(monkeypatch, tmp_path) -> None:
    """Close-lines at 20/day and broad runs at 100/day, on a fresh two-league slate."""
    _write_activity(
        monkeypatch,
        tmp_path,
        {
            "updated": datetime.now(UTC).isoformat(),
            "leagues": {"NBA": {"tier": "live"}, "MLB": {"tier": "live"}, "NHL": {"tier": "idle"}},
        },
    )
    _governed(monkeypatch, tmp_path).write_text(
        _ledger_line(1, "close_lines", 140)
        + _ledger_line(1, "broad", 400, run="r1", league="NBA")
        + _ledger_line(2, "broad", 280, run="r2", league="MLB")
        + _ledger_line(2, "broad", 20, run="r2", league="MLB", endpoint="odds")
        + _ledger_line(1, "unknown", 5000, league="NFL")  # a backfill's own spend
        + _ledger_line(8, "broad", 7000, run="r0", league="NBA")  # outside the window
        + _ledger_line(1, "broad", 7000, run="r1", league="NBA", key="odds_api")  # margin key
    )


def test_backfill_allowance_keeps_the_reserve_and_a_whole_day_of_broad_runs(
    monkeypatch, tmp_path
) -> None:
    """A backfill may take only what live polling would leave unspent at the reset.

    Half a day from the reset: the governor's reserve is 20 (close floor 20/day,
    doubled), 680 of mornings (NBA 400 and MLB 280 a day, doubled) and 9 of game lines
    (3 x 2 leagues x 3 slots a day). Broad runs have been spending 100/day, and the slots
    still ahead are held back as one whole day of them, doubled: 200, not the 100 the
    half day on the clock would give. Never below zero.
    """
    _two_live_leagues_and_a_week_of_spend(monkeypatch, tmp_path)
    assert odds_budget.backfill_allowance(_NOW, 2000, _backfill_cfg(reset_day=11)) == 1091.0
    assert odds_budget.backfill_allowance(_NOW, 100, _backfill_cfg(reset_day=11)) == 0.0


def test_backfill_allowance_opens_only_on_the_last_day_of_a_known_pace(
    monkeypatch, tmp_path
) -> None:
    """A day and a half out, what looks spare is the ramp the governor hands to props.

    Confer down means the pace is unknown, so nothing is called leftover.
    """
    _two_live_leagues_and_a_week_of_spend(monkeypatch, tmp_path)
    assert odds_budget.backfill_allowance(_NOW, 20000, _backfill_cfg(reset_day=1)) == 0.0
    assert odds_budget.backfill_allowance(_NOW, 20000, _backfill_cfg(reset_day=12)) == 0.0
    assert odds_budget.backfill_allowance(_NOW, 20000, _backfill_cfg(reset_day=11)) > 0.0

    _write_activity(monkeypatch, tmp_path, _stale({"NBA": {"tier": "live"}}))
    assert odds_budget.backfill_allowance(_NOW, 20000, _backfill_cfg(reset_day=11)) == 0.0


def _fake_governed_probe(monkeypatch, remaining, floor_per_day, league_costs) -> dict:
    """Wire ``confer``'s governor to canned probe/tier/estimate inputs.

    The synthetic enforcing config plus a patched ``estimate_costs`` keep the
    decision deterministic for any wall-clock ``now`` inside a cycle.
    """
    monkeypatch.setattr(odds_budget, "BUDGET_CFG", _allowance_cfg(enforce=True))
    probe = _FakeResponse(
        {"X-Requests-Remaining": str(remaining)},
        payload=[{"title": "NBA", "key": "basketball_nba", "active": True}],
    )
    monkeypatch.setattr(moneylines, "get_with_retry", lambda url, params=None: probe)
    monkeypatch.setattr(
        moneylines, "_classify_league_activity", lambda key, active: {"NBA": "live"}
    )
    monkeypatch.setattr(
        odds_budget, "estimate_costs", lambda now, cfg: (floor_per_day, league_costs, {})
    )
    return {"odds_api_plus": "fake-plus"}


def _confer(monkeypatch, tmp_path, keys) -> dict:
    """Run ``confer`` with its fetches stubbed; what the governor let each of them fetch.

    ``lines`` and ``props`` hold the leagues the game-line and prop fetches were handed,
    ``games`` the per-game markets' ``(credits, morning)``; a fetch that did not run is absent.
    """
    # get_logger writes its logs/ under the working directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    fetched = {}
    monkeypatch.setattr(moneylines, "read_keys", lambda: keys)
    monkeypatch.setattr(moneylines, "Archive", lambda: SimpleNamespace(write=lambda: None))
    monkeypatch.setattr(
        moneylines, "get_moneylines", lambda archive, keys, leagues: fetched.update(lines=leagues)
    )
    monkeypatch.setattr(
        moneylines,
        "get_props",
        lambda archive, *args, leagues, **kwargs: fetched.update(props=leagues),
    )
    monkeypatch.setattr(
        moneylines,
        "get_game_markets",
        lambda archive, key, credits, leagues, morning: fetched.update(games=(credits, morning)),
    )
    # confer imports the ledger when it reaches the slot, so a stand-in module serves it.
    ledger = SimpleNamespace(due_slot=lambda now: None, commit_slot=None)
    monkeypatch.setitem(sys.modules, "sportstradamus.strategies.ledger", ledger)

    result = CliRunner().invoke(moneylines.confer, [])

    assert result.exit_code == 0, result.output
    return fetched


def test_confer_skips_its_fetches_only_when_both_admissions_are_empty(
    monkeypatch, tmp_path
) -> None:
    # Props priced out of any share while the close floor holds: the run
    # downgrades to a cheap game-line-only pass instead of skipping outright.
    keys = _fake_governed_probe(monkeypatch, 1000, 1.0, {"NBA": 10_000_000.0})
    monkeypatch.setattr(odds_budget, "morning_due", lambda now: False)
    assert _confer(monkeypatch, tmp_path, keys) == {"lines": ("NBA",)}
    # The morning buys what its day's share holds, and its games' early windows on no credits.
    keys = _fake_governed_probe(monkeypatch, 1_000_000, 1.0, {"NBA": 100.0})
    monkeypatch.setattr(odds_budget, "morning_due", lambda now: True)
    assert _confer(monkeypatch, tmp_path, keys) == {
        "lines": ("NBA",),
        "props": ("NBA",),
        "games": (0, True),
    }
    assert odds_budget.run_summary()["kind"] == "morning"
    # Remaining under the close reserve: no props AND no game lines -> full skip.
    keys = _fake_governed_probe(monkeypatch, 10, 1e9, {"NBA": 1.0})
    monkeypatch.setattr(odds_budget, "morning_due", lambda now: False)
    assert _confer(monkeypatch, tmp_path, keys) == {}


def test_the_morning_is_due_until_a_morning_run_since_midnight_central(
    monkeypatch, tmp_path
) -> None:
    ledger = _governed(monkeypatch, tmp_path)
    # _NOW is 07:00 Central; midnight Central was 05:00 UTC, seven hours back.
    ledger.write_text(
        _ledger_line(0.1, "broad", 50) + _ledger_line(8 / 24, "morning", 0, endpoint="events")
    )
    assert odds_budget.morning_due(_NOW)
    with ledger.open("a") as f:
        f.write(_ledger_line(6 / 24, "morning", 0, endpoint="events"))
    assert not odds_budget.morning_due(_NOW)


def test_the_early_window_backfill_takes_what_the_days_polling_left(monkeypatch, tmp_path) -> None:
    """4.5 days from the reset, 2880 left: the close reserve is 180 (20/day doubled), so
    the morning's day share is 2700 / 4.5 = 600 against NBA 400 + MLB 280. The later
    runs reserve 6120 of mornings, so their game half is nothing. The morning spent 300
    over the last day; its other 300 buys history."""
    _two_live_leagues_and_a_week_of_spend(monkeypatch, tmp_path)
    with Path(odds_budget.ODDS_USAGE_LEDGER_PATH).open("a") as f:
        f.write(_ledger_line(0.5, "morning", 300, league="NBA"))
        f.write(_ledger_line(1.5, "morning", 400, league="NBA"))  # yesterday's
    assert odds_budget.game_backfill_allowance(_NOW, 2880, _backfill_cfg(reset_day=15)) == 300.0


def test_the_early_window_backfill_takes_the_game_half_and_the_last_days_leftover(
    monkeypatch, tmp_path
) -> None:
    """Half a day from the reset, a later run's slot is the whole 1291 spendable (reserve
    709 of 2000, two later slots a day, floored to one slot): 645.5 a run to game markets,
    1291 over the day's two runs, less the 91 they spent. The morning's share (1980 above
    the 20 close reserve, the half day floored to one) less its 0 spent adds 1980. The
    last-day leftover (1091) is smaller, so it adds nothing."""
    _two_live_leagues_and_a_week_of_spend(monkeypatch, tmp_path)
    with Path(odds_budget.ODDS_USAGE_LEDGER_PATH).open("a") as f:
        f.write(_ledger_line(0.5, "broad_games", 91, league="NBA"))
        f.write(_ledger_line(1.5, "broad_games", 400, league="NBA"))  # yesterday's
    cfg = _backfill_cfg(reset_day=11)
    assert odds_budget.game_backfill_allowance(_NOW, 2000, cfg) == 1200.0 + 1980.0
    assert odds_budget.game_backfill_allowance(_NOW, 10, cfg) == 0.0
