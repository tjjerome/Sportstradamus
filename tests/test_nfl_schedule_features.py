"""Derivation + parity pin for the QW-4 NFL ``Weekday`` schedule feature (model track §6.3).

``StatsNFL._schedule_context`` emits ``Weekday`` (the game date's day-of-week) from the
realized gamelog row (historical) or each player's own schedule entry (upcoming). Both branches derive it
from the game date, so they must agree. This pins that derivation and the historical-vs-
upcoming parity the main harness can't reach (its synthetic logs are NBA, no schedule fields).

PrimeTime / RestDiff were reverted 2026-06-20 (dead features -- zero importance, and the
gametime/own rest/opp rest inputs were NaN on all historical rows; see the §6.3 ledger).
"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd

from sportstradamus.stats import StatsNFL
from sportstradamus.stats import nfl as nfl_module

GAMEDAY = date(2025, 1, 5)  # a Sunday
TEAMS = {"P1": "AAA", "P2": "BBB"}


class _FrozenDatetime(datetime):
    @classmethod
    def today(cls):
        return datetime(GAMEDAY.year, GAMEDAY.month, GAMEDAY.day)


def _nfl_with_schedule() -> StatsNFL:
    s = StatsNFL()
    s.gamelog = pd.DataFrame(
        [{"player display name": p, "gameday": GAMEDAY.isoformat()} for p in TEAMS]
    )
    s.upcoming_games = {
        t: {
            "Opponent": "BBB" if t == "AAA" else "AAA",
            "Home": True,
            "gameday": GAMEDAY.isoformat(),
        }
        for t in set(TEAMS.values())
    }
    return s


def _context(s: StatsNFL) -> pd.DataFrame:
    stats = pd.DataFrame(index=list(TEAMS))
    s._schedule_context(stats, GAMEDAY, {p: s.upcoming_games[t] for p, t in TEAMS.items()})
    return stats


def test_schedule_context_weekday_derivation():
    out = _context(_nfl_with_schedule())
    assert (out["Weekday"] == GAMEDAY.weekday()).all()  # 2025-01-05 is a Sunday -> 6


def test_schedule_context_historical_and_upcoming_agree(monkeypatch):
    s = _nfl_with_schedule()
    historical = _context(s)  # real today >> GAMEDAY -> historical branch

    monkeypatch.setattr(nfl_module, "datetime", _FrozenDatetime)  # today == GAMEDAY
    upcoming = _context(s)  # -> upcoming branch (reads the schedule entries)

    assert historical["Weekday"].tolist() == upcoming["Weekday"].tolist()


def test_a_dated_offer_reads_its_own_game_not_the_teams_next(monkeypatch):
    """A short-week game's props post before the team's next game is played: the offer for
    the later game reads that game's side, opponent, weekday and playoff flag, an undated one
    the next game's."""
    monkeypatch.setattr(nfl_module, "datetime", _FrozenDatetime)
    sched = pd.DataFrame(
        {
            "gameday": ["2025-01-05", "2025-01-09"],
            "away_team": ["BBB", "AAA"],
            "home_team": ["AAA", "CCC"],
            "week": [18, 19],
            "game_id": ["2024_18_BBB_AAA", "2024_19_AAA_CCC"],
        }
    )
    stats = StatsNFL()
    stats._compute_upcoming_games(sched)

    later = stats.upcoming_game("AAA", "2025-01-09")
    assert (later["Home"], later["Opponent"], later["Game ID"]) == (
        False,
        "CCC",
        "2024_19_AAA_CCC",
    )
    assert stats.upcoming_game("AAA", "2025-01-05")["Home"] is True
    assert stats.upcoming_game("AAA", None)["Opponent"] == "BBB"

    features = pd.DataFrame(index=["P1"])
    stats._schedule_context(features, GAMEDAY, {"P1": later})
    stats._playoff_flag(features, GAMEDAY, {"P1": later})
    # 2025-01-09 is a Thursday in week 19; the team's next game is a week-18 Sunday.
    assert features.loc["P1", ["Weekday", "Playoff"]].tolist() == [3, 1]


def test_fp_team_features_cache_by_season_week(monkeypatch):
    stats = StatsNFL()
    calls = 0
    expected = (pd.DataFrame({"x": [1.0]}), pd.DataFrame({"y": [2.0]}))
    monkeypatch.setattr(stats, "_lookup_season_week", lambda _date: (2024, 8))
    monkeypatch.setattr(nfl_module, "lookback_windows", lambda *_args: [(2024, 1, 7)])
    monkeypatch.setattr(nfl_module.nfl_fp_team_weekly, "available_snapshots", lambda _season: [1])

    def load_features(pattern_a_windows):
        nonlocal calls
        calls += 1
        assert pattern_a_windows == [(2024, 1, 7)]
        return expected

    monkeypatch.setattr(
        nfl_module.nfl_fp_team_weekly_aggregate,
        "load_team_and_defense_features",
        load_features,
    )

    first = stats._join_fp_team_features(date(2024, 10, 10))
    second = stats._join_fp_team_features(date(2024, 10, 13))

    assert calls == 1
    assert first is second
