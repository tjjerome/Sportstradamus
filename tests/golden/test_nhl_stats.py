"""NHL ingest: the as-of comp pool, the dobbersports schedule, and what ``_update`` keeps.

``players.json`` holds one row per player per season: static bios plus the moneypuck season
summary as of the last fetch. The running season's row is season-to-date as of the fetch, so
the pool at a date reads only its bios and rebuilds its rates from the regular-season games
before the date (I6f).

``_update`` keeps four years of gamelog as the NBA and MLB do (its own constant read 1,431 days
where theirs read 1,461). A roster pull the site blocks comes back empty and must not wipe what
the season holds; once the season has games it fails the update, so a lasting block is seen.
Every update rewrites the goalie list (only a training run wrote it, so production's list aged
and a new goalie read as a skater).
"""

import copy
import importlib.resources as pkg_resources
import json
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import data
from sportstradamus.stats import StatsNHL, nhl
from sportstradamus.stats.base import GAMELOG_RETENTION_DAYS
from sportstradamus.stats.nhl import PLAYER_BIO_FIELDS, SEASON_SUM_COLUMNS

D = date(2026, 10, 20)
A, B, N, G1, OLD = 8470001, 8470002, 8470003, 8470004, 8470005
_SKATER_RATES = [
    "Fenwick",
    "timePerGame",
    "timePerShift",
    "shotAttempts",
    "xGoals",
    "shotsOnGoal",
    "goals",
    "rebounds",
    "freeze",
    "oZoneStarts",
    "flyStarts",
    "hits",
    "takeaways",
    "giveaways",
    "assists",
    "penaltyMinutes",
    "penaltyMinutesDrawn",
    "blockedShots",
]
_GOALIE_RATES = ["timePerGame", "savePct", "freezeAgainst", "reboundsAgainst", "goalsAgainst"]


def _bio(name, position, team, age, birth_date=None):
    bio = {
        "playerName": name,
        "position": position,
        "team": team,
        "weight": 200.0,
        "height": 74,
        "shootsCatches": "L",
        "bmi": 0.0365,
        "age": age,
    }
    return bio if birth_date is None else bio | {"birthDate": birth_date}


_PLAYERS = {
    2025: {
        A: _bio("Auston", "C", "TOR", 28.1) | dict.fromkeys(_SKATER_RATES, 1.5),
        N: _bio("Nick", "W", "BOS", 31.2) | dict.fromkeys(_SKATER_RATES, 2.5),
        G1: _bio("Jeremy", "G", "BOS", 26.9) | dict.fromkeys(_GOALIE_RATES, 3.5),
        OLD: _bio("Old", "D", "NYR", 38.0) | dict.fromkeys(_SKATER_RATES, 4.5),
    },
    2026: {
        A: _bio("Auston", "C", "TOR", 29.1, "1997-09-17") | dict.fromkeys(_SKATER_RATES, 999),
        B: _bio("Brandon", "D", "TOR", 24.5) | dict.fromkeys(_SKATER_RATES, 999),
        N: _bio("Nick", "W", "BOS", 32.2) | dict.fromkeys(_SKATER_RATES, 999),
        G1: _bio("Jeremy", "G", "BOS", 27.9, "1998-11-24") | dict.fromkeys(_GOALIE_RATES, 999),
    },
}
_BOX = ["timeOnIce", "shots", "goals", "assists", "hits", "blocked", "shotsAgainst", "goalsAgainst"]
_A_GAMES = [
    {
        "timeOnIce": 20,
        "hits": 2,
        "xGoals": 0.5,
        "shotAttempts": 5,
        "shifts": 20,
        "oZoneStarts": 6,
        "dZoneStarts": 4,
        "flyStarts": 10,
        "onIceFenwickFor": 15,
        "onIceFenwickAgainst": 10,
        "offIceFenwickFor": 20,
        "offIceFenwickAgainst": 20,
    },
    {
        "timeOnIce": 16,
        "hits": 4,
        "xGoals": 0.3,
        "shotAttempts": 3,
        "shifts": 16,
        "oZoneStarts": 4,
        "dZoneStarts": 2,
        "flyStarts": 6,
        "onIceFenwickFor": 5,
        "onIceFenwickAgainst": 10,
        "offIceFenwickFor": 20,
        "offIceFenwickAgainst": 10,
    },
]
_G1_GAMES = [
    {
        "timeOnIce": 60,
        "shotsAgainst": 30,
        "goalsAgainst": 2,
        "freezesAgainst": 6,
        "xFreezesAgainst": 4,
    },
    {
        "timeOnIce": 40,
        "shotsAgainst": 20,
        "goalsAgainst": 3,
        "freezesAgainst": 4,
        "xFreezesAgainst": 3,
    },
]


def _row(game, day, pid, position, **values):
    """One gamelog row; every stat the profile reads is 1.0 unless given."""
    return (
        {
            "gameId": game,
            "gameDate": day,
            "playerId": str(pid),
            "playerName": _PLAYERS[2026][pid]["playerName"],
            "position": position,
        }
        | dict.fromkeys([*_BOX, *SEASON_SUM_COLUMNS], 1.0)
        | values
    )


def _gamelog():
    huge = dict.fromkeys([*_BOX, *SEASON_SUM_COLUMNS], 5000.0)
    return pd.DataFrame(
        [
            _row(2026020001, "2026-10-08", A, "C", **_A_GAMES[0]),
            _row(2026020001, "2026-10-08", B, "D"),
            _row(2026020001, "2026-10-08", G1, "G", **_G1_GAMES[0]),
            _row(2026030001, "2026-10-10", A, "C", **huge),
            _row(2026020010, "2026-10-12", A, "C", **_A_GAMES[1]),
            _row(2026020010, "2026-10-12", G1, "G", **_G1_GAMES[1]),
            _row(2026020020, "2026-10-15", B, "D"),
            _row(2026020030, "2026-10-20", A, "C", **huge),
            _row(2026020030, "2026-10-20", N, "W", **huge),
            _row(2026020040, "2026-10-25", A, "C", **huge),
            _row(2026020040, "2026-10-25", B, "D", **huge),
            _row(2026020040, "2026-10-25", N, "W", **huge),
            _row(2026020040, "2026-10-25", G1, "G", **huge),
            _row(2025020500, "2026-03-01", A, "C", **huge),
        ]
    )


def _stats(gamelog=None):
    stats = StatsNHL()
    stats.players = copy.deepcopy(_PLAYERS)
    stats.gamelog = _gamelog() if gamelog is None else gamelog
    return stats


def test_profile_counts_the_seasons_regular_season_games_before_the_date_only():
    gamelog = _gamelog()
    full = _stats(gamelog)._season_to_date_profile(2026, D)
    before_d = gamelog[pd.to_datetime(gamelog["gameDate"]).dt.date < D]
    counted = before_d[before_d["gameId"].isin([2026020001, 2026020010, 2026020020])]

    pd.testing.assert_frame_equal(full, _stats(before_d)._season_to_date_profile(2026, D))
    pd.testing.assert_frame_equal(full, _stats(counted)._season_to_date_profile(2026, D))
    assert set(full.index) == {A, B, G1}
    assert _stats(gamelog)._season_to_date_profile(2025, D).index.tolist() == [A]


def test_pool_reads_the_running_seasons_row_for_its_bios_only():
    stats = _stats()
    with open(pkg_resources.files(data) / "config" / "playerCompStats.json") as f:
        weights = json.load(f)["NHL"]

    pool = stats._player_seasons_through(D)

    assert 999 not in {v for row in pool.values() for v in row.values()}
    for pid, position in ((A, "C"), (B, "D"), (G1, "G")):
        assert set(weights[position]) <= set(pool[pid]), position
    assert set(pool[A]) == set(PLAYER_BIO_FIELDS) | set(_SKATER_RATES)
    assert set(pool[B]) == set(PLAYER_BIO_FIELDS) - {"birthDate"} | set(_SKATER_RATES)
    assert set(pool[G1]) == set(PLAYER_BIO_FIELDS) | set(_GOALIE_RATES)
    assert pool[A]["hits"] == pytest.approx(10.0)
    assert pool[A]["team"] == "TOR" and pool[G1]["position"] == "G"
    assert pool[N] == _PLAYERS[2025][N]
    assert pool[OLD] == _PLAYERS[2025][OLD]
    assert stats.players == _PLAYERS


def test_season_key_rolls_over_in_august():
    days = {date(2026, 9, 30): 2026, date(2026, 7, 31): 2025, D: 2026}
    assert {day: StatsNHL()._current_season_key(day) for day in days} == days


def test_profile_refuses_a_slice_missing_a_season_sum():
    gamelog = _gamelog()
    gamelog.loc[gamelog["gameId"] == 2026030001, "shifts"] = np.nan
    gamelog.loc[gamelog["gameDate"] == "2026-10-25", "xGoals"] = np.nan
    _stats(gamelog)._season_to_date_profile(2026, D)

    gamelog.loc[(gamelog["gameId"] == 2026020001) & (gamelog["playerId"] == str(A)), "shifts"] = (
        np.nan
    )
    with pytest.raises(RuntimeError, match="backfill-gamelog --league NHL"):
        _stats(gamelog)._season_to_date_profile(2026, D)


_API = "https://core-api.dobbersports.com/v1"
_WEEKLY = {
    "data": {
        "content": {
            "weeklyGames": [
                {
                    "teamName": "Buffalo Sabres",
                    "games": [
                        {
                            "gameId": "g1",
                            "teamType": "AWAY",
                            "opponentTeam": {"name": "Edmonton Oilers"},
                        }
                    ],
                },
                {
                    "teamName": "Edmonton Oilers",
                    "games": [
                        {
                            "gameId": "g1",
                            "teamType": "HOME",
                            "opponentTeam": {"name": "Buffalo Sabres"},
                        }
                    ],
                },
            ]
        }
    }
}
_GAME = {
    "data": {
        "gameDate": "2026-12-01T01:00:00Z",
        "predictedGoalies": {
            "HOME": [{"goalie": {"fullName": "Stuart Skinner"}}],
            "AWAY": [{"goalie": {"fullName": "Devon Levi"}}],
        },
    }
}


class _Dobbersports:
    """Answers the API's two paths at its current host; any other URL gets nothing."""

    def get(self, url: str) -> dict:
        answers = {f"{_API}/weekly-schedule/weekly-games?week=0": _WEEKLY, f"{_API}/game/g1": _GAME}
        return answers.get(url, {})


def test_each_team_gets_its_opponent_side_and_predicted_goalie(monkeypatch):
    monkeypatch.setattr(nhl, "scraper", _Dobbersports())
    stats = StatsNHL.__new__(StatsNHL)

    stats._fetch_upcoming_games_nhl(date(2026, 11, 30))

    assert stats.upcoming_games == {
        "BUF": {"Opponent": "EDM", "Home": False, "Goalie": "Devon Levi"},
        "EDM": {"Opponent": "BUF", "Home": True, "Goalie": "Stuart Skinner"},
    }


def test_a_game_page_that_fails_is_named(monkeypatch):
    schedule_alone = SimpleNamespace(
        get=lambda url: _WEEKLY if url.endswith("weekly-games?week=0") else {}
    )
    monkeypatch.setattr(nhl, "scraper", schedule_alone)
    stats = StatsNHL.__new__(StatsNHL)

    with pytest.raises(RuntimeError, match=f"{_API}/game/g1"):
        stats._fetch_upcoming_games_nhl(date(2026, 11, 30))


_NHL_LAST_SEASON = {
    8470001: {"playerName": "A", "team": "BOS", "position": "C"},
    8470002: {"playerName": "B", "team": "NYR", "position": "G"},
}


def test_last_seasons_row_stands_in_per_player_once_the_season_is_stored():
    stats = StatsNHL()
    stats.players = {
        2025: _NHL_LAST_SEASON,
        2026: {8470001: {"playerName": "A", "team": "TOR", "position": "C"}},
    }

    frame = stats._roster_player_df(2026)

    pairs = zip(frame[stats.log_strings["team"]], frame[stats.log_strings["player"]], strict=True)
    assert list(pairs) == [("TOR", "A"), ("NYR", "B")]


class _SilentSites:
    """A scraper every site answers with nothing, which is what a blocked pull returns."""

    def get(self, url):
        return {}

    def get_csv(self, url):
        return pd.DataFrame()


def _silent_update(monkeypatch, writes: list) -> StatsNHL:
    """A StatsNHL whose sites answer nothing; ``writes`` collects each write and goalie dump."""
    monkeypatch.setattr(nhl, "scraper", _SilentSites())
    monkeypatch.setattr(nhl, "write_gamelog", lambda *bundle: writes.append(bundle))
    monkeypatch.setattr(StatsNHL, "dump_goalie_list", lambda self: writes.append("goalies"))
    monkeypatch.setattr(nhl, "fill_report_columns", lambda gamelog, since, max_attempts: gamelog)
    stats = StatsNHL()
    stats.teamlog = pd.DataFrame(columns=["gameId", "gameDate", "team"])
    return stats


def test_nhl_update_keeps_four_years_of_gamelog(monkeypatch):
    stats = _silent_update(monkeypatch, [])
    # Before opening night, so the empty roster pull is not an error.
    stats.season_start = date.today() + timedelta(days=5)
    cut, kept, recent = (
        str(date.today() - timedelta(days=days))
        for days in (GAMELOG_RETENTION_DAYS + 10, GAMELOG_RETENTION_DAYS - 10, 1)
    )
    stats.gamelog = pd.DataFrame(
        {
            "gameId": [1, 2, 3],
            "gameDate": [cut, kept, recent],
            "playerId": ["8470001", "8470002", "8470003"],
            "playerName": ["A", "B", "C"],
            "team": ["TOR", "TOR", "TOR"],
        }
    )

    stats._update()

    assert GAMELOG_RETENTION_DAYS == 1461
    assert list(stats.gamelog["gameDate"]) == [kept, recent]


def test_a_blocked_roster_pull_keeps_the_rows_the_season_holds(monkeypatch):
    stats = _silent_update(monkeypatch, [])
    stats.season_start = date.today() - timedelta(days=30)
    stats.gamelog = pd.DataFrame(columns=["gameId", "gameDate", "playerId", "playerName", "team"])
    season = stats.season_start.year
    held = {8470001: {"playerName": "A", "team": "TOR", "position": "C"}}
    stats.players = {season - 1: _NHL_LAST_SEASON, season: dict(held)}

    stats._update()

    assert stats.players == {season - 1: _NHL_LAST_SEASON, season: held}


def test_a_blocked_roster_pull_fails_the_update_once_the_season_has_games(monkeypatch):
    yesterday = str(date.today() - timedelta(days=1))
    for days_since_opening_night, fails in ((1, True), (-5, False)):
        writes = []
        stats = _silent_update(monkeypatch, writes)
        stats.season_start = date.today() - timedelta(days=days_since_opening_night)
        stats.gamelog = pd.DataFrame(
            {
                "gameId": [1],
                "gameDate": [yesterday],
                "playerId": ["8470001"],
                "playerName": ["A"],
                "team": ["TOR"],
            }
        )

        if fails:
            with pytest.raises(RuntimeError, match="roster pull came back empty"):
                stats._update()
        else:
            stats._update()

        assert len(writes) == 2
        assert writes[1] == "goalies"


def test_every_nhl_update_writes_the_goalie_list(monkeypatch, tmp_path):
    monkeypatch.setattr(nhl, "scraper", _SilentSites())
    monkeypatch.setattr(nhl, "write_gamelog", lambda *bundle: None)
    monkeypatch.setattr(nhl, "fill_report_columns", lambda gamelog, since, max_attempts: gamelog)
    stats = StatsNHL()
    stats.teamlog = pd.DataFrame(columns=["gameId", "gameDate", "team"])
    (tmp_path / "config").mkdir()
    monkeypatch.setattr(nhl, "pkg_resources", SimpleNamespace(files=lambda package: tmp_path))
    stats.season_start = date.today() + timedelta(days=5)
    yesterday = str(date.today() - timedelta(days=1))
    stats.gamelog = pd.DataFrame(
        {
            "gameId": [1, 1],
            "gameDate": [yesterday, yesterday],
            "playerId": ["8470001", "8470002"],
            "playerName": ["Skater", "Netminder"],
            "team": ["TOR", "TOR"],
            "position": ["C", "G"],
        }
    )

    stats._update()

    assert json.loads((tmp_path / "config" / "goalies.json").read_text()) == ["Netminder"]
