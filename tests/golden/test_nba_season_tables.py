"""The NBA and WNBA profiles' pooled per-minute rates, and their comp pools, which read the
running season's bio and shot tables as of the date's eve.

A pooled rate is a window's summed stat over its summed minutes, per regulation game (study
§7.1): each game weighs by its minutes, and one without minutes adds nothing.
The stored season holds the tables of its last update, after every training row's date, so a
rebuilt row's comps read later usage and shot zones than the served row's did (study §14 item 6).
The pool reads the tables through the day before its date instead, stored per day so a rebuild
fetches each day once, and serving reads yesterday's, the ones the update stores. The client is
faked: no test reaches stats.nba.com or stats.wnba.com.
"""

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from sportstradamus.stats import StatsNBA, StatsWNBA, base, nba, nba_client, nba_season_tables
from sportstradamus.stats.nba_client import NBAStatsError

D = date(2025, 12, 10)
# A WNBA date in the season a fresh StatsWNBA holds.
W = date(2026, 7, 1)
_ZONES = 8
_SHOT_COLUMNS = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE", "NICKNAME"]
_SHOT_COLUMNS += ["FGM", "FGA", "FG_PCT"] * _ZONES
# The zones in the order stats.nba.com names them in the shot table's SHOT_CATEGORY header.
_ZONE_NAMES = ["Restricted Area", "In The Paint (Non-RA)", "Mid-Range", "Left Corner 3"]
_ZONE_NAMES += ["Right Corner 3", "Above the Break 3", "Backcourt", "Corner 3"]
# A's attempts per zone; the profile counts the first three, the sixth and the last. B takes
# mid-range and above-the-break shots and next to none from the corners.
_A_ATTEMPTS = (3.0, 1.0, 2.0, 0.5, 0.5, 2.0, 0.0, 1.0)
_B_ATTEMPTS = (0.0, 0.0, 2.0, 0.1, 0.1, 4.0, 0.0, 0.2)
_ATTEMPTS = {"A": _A_ATTEMPTS, "B": _B_ATTEMPTS}
# The comp fields a season's bio and shot tables carry: the ones read as of a date.
_DATED = ("USG_PCT", "TS_PCT", "ITP_PCT", "ITP_PPP", "MR_PCT", "MR_PPP")
_DATED += ("C3_PCT", "C3_PPP", "B3_PCT", "B3_PPP")
_WNBA_DATED = ("USG_PCT", "TS_PCT", "RA_PCT", "ITP_PCT", "MR_PCT", "C3_PCT", "B3_PCT")
_STORED = dict.fromkeys(_DATED, 0.99) | {"POS": "P", "POST_PCT": 0.3}
_PLAYERS = {
    "2024-25": {"TTT": {"A": _STORED | {"USG_PCT": 0.2}, "C": _STORED | {"POS": "C"}}},
    "2025-26": {"TTT": {"A": _STORED, "C": _STORED | {"POS": "C"}}},
}
_WNBA_STORED = dict.fromkeys(_WNBA_DATED, 0.99) | {"POS": "G", "AGE": 27.0}
_WNBA_PLAYERS = {
    2025: {"LVA": {"A": _WNBA_STORED | {"USG_PCT": 0.2}, "C": _WNBA_STORED | {"POS": "C"}}},
    2026: {"LVA": {"A": _WNBA_STORED, "C": _WNBA_STORED | {"POS": "C"}}},
}


class _FakeClient:
    """Answers the two dated tables with A alone (C has not played yet) and records each call."""

    def __init__(self, listed=("A",)):
        self.listed = listed
        self.calls = []

    def __call__(self, endpoint_cls, *, host=nba_client.NBA_HOST, **params):
        self.calls.append((endpoint_cls.__name__, host, params))
        bios = [{"PLAYER_NAME": name, "USG_PCT": 0.25, "TS_PCT": 0.55} for name in self.listed]
        shots = {
            "headers": [{"columnNames": _ZONE_NAMES}, {"columnNames": _SHOT_COLUMNS}],
            "rowSet": [
                [1, name, 2, "TTT", 25.0, name]
                + [v for fga in _ATTEMPTS[name] for v in (fga / 2, fga, 0.5)]
                for name in self.listed
            ],
        }
        synergy = {"resultSets": [{"headers": ["PLAYER_ID", "POSS_PCT", "PPP"], "rowSet": []}]}
        return SimpleNamespace(
            get_normalized_dict=lambda: {"LeagueDashPlayerBioStats": bios},
            get_dict=lambda: (
                synergy if "Synergy" in endpoint_cls.__name__ else {"resultSets": shots}
            ),
        )

    def dated(self):
        return [
            (name, host, params["season"], params["date_to_nullable"])
            for name, host, params in self.calls
            if "date_to_nullable" in params
        ]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(nba_season_tables, "LEAGUES_DIR", tmp_path)
    fake = _FakeClient()
    monkeypatch.setattr(nba_client, "fetch", fake)
    return fake


def _stats(cls=StatsNBA, players=_PLAYERS):
    stats = cls()
    stats.players = {
        season: {t: dict(r) for t, r in teams.items()} for season, teams in players.items()
    }
    return stats


def _freeze_today(monkeypatch, today):
    class _Frozen(datetime):
        @classmethod
        def today(cls):
            return datetime(today.year, today.month, today.day)

    monkeypatch.setattr(nba, "datetime", _Frozen)


def _asked(day, season="2025-26", host=nba_client.NBA_HOST):
    return [
        ("LeagueDashPlayerBioStats", host, season, day.strftime("%m/%d/%Y")),
        ("LeagueDashPlayerShotLocations", host, season, day.strftime("%m/%d/%Y")),
    ]


def test_a_training_rows_pool_reads_the_running_season_through_the_day_before(client):
    stats = _stats()

    pool = stats._player_seasons_through(D)

    assert client.dated() == _asked(D - timedelta(days=1))
    a = pool["TTT"]["A"]
    assert (a["USG_PCT"], a["TS_PCT"]) == (0.25, 0.55)
    assert a["ITP_PCT"] == pytest.approx((3 + 1) / (3 + 1 + 2 + 2 + 1))
    assert (a["POS"], a["POST_PCT"]) == ("P", 0.3)
    assert pool["TTT"]["C"] == _PLAYERS["2024-25"]["TTT"]["C"]
    assert stats.players == _PLAYERS


def test_serving_reads_the_tables_the_update_stored_yesterday(client, monkeypatch):
    _freeze_today(monkeypatch, D)
    stats = _stats()

    stats._fetch_league_endpoints(D - timedelta(days=1))
    stats._player_seasons_through(D)
    stats._player_seasons_through(D + timedelta(days=1))

    assert client.dated() == _asked(D - timedelta(days=1))


def test_a_failed_read_pools_the_stored_season(monkeypatch, tmp_path):
    monkeypatch.setattr(nba_season_tables, "LEAGUES_DIR", tmp_path)

    def blocked(*_, **__):
        raise NBAStatsError("blocked")

    monkeypatch.setattr(nba_client, "fetch", blocked)

    assert _stats()._player_seasons_through(D) == _PLAYERS["2025-26"]
    assert not list(tmp_path.iterdir())


def test_the_wnba_update_stores_the_tables_its_serving_reads(client, monkeypatch):
    _freeze_today(monkeypatch, W)
    stats = _stats(StatsWNBA, _WNBA_PLAYERS)

    stats._fetch_player_bios(W - timedelta(days=1))
    stats._player_seasons_through(W)
    stats._player_seasons_through(W + timedelta(days=1))

    assert client.dated() == _asked(W - timedelta(days=1), 2026, nba_client.WNBA_HOST)


def test_each_league_names_the_corner_and_above_the_break_threes_as_the_source_does(
    monkeypatch, tmp_path, subtests
):
    monkeypatch.setattr(nba_season_tables, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(nba_client, "fetch", _FakeClient(listed=("A", "B")))
    for cls, players, day in [(StatsNBA, _PLAYERS, D), (StatsWNBA, _WNBA_PLAYERS, W)]:
        with subtests.test(league=cls.__name__):
            season = max(players)
            team = next(iter(players[season]))
            both = players | {season: {team: players[season][team] | {"B": _STORED}}}

            pool = _stats(cls, both)._player_seasons_through(day)[team]

            assert pool["A"]["C3_PCT"] == pytest.approx(1 / 9)
            assert pool["A"]["B3_PCT"] == pytest.approx(2 / 9)
            assert pool["B"]["C3_PCT"] == pytest.approx(0.2 / 6.2)


def test_an_nba_zones_points_per_shot_is_zeroed_on_its_own_attempts(client, monkeypatch):
    monkeypatch.setattr(nba_client, "fetch", _FakeClient(listed=("A", "B")))
    players = _PLAYERS | {"2025-26": {"TTT": _PLAYERS["2025-26"]["TTT"] | {"B": _STORED}}}

    b = _stats(players=players)._player_seasons_through(D)["TTT"]["B"]

    # Half of every zone's attempts fall: two points a mid-range make, three beyond the arc.
    assert (b["MR_PPP"], b["B3_PPP"]) == (1.0, 1.5)
    # A fifth of an attempt a game from the corners is too few to rate.
    assert (b["C3_PPP"], b["ITP_PPP"]) == (0.0, 0.0)


def test_a_season_stored_with_the_threes_under_each_others_names_loads_relabelled(monkeypatch):
    stored = {"POS": "P", "C3_PCT": 0.3, "C3_PPP": 1.1, "B3_PCT": 0.1, "B3_PPP": 1.2}
    right = {"POS": "P", "C3_PCT": 0.1, "C3_PPP": 1.2, "B3_PCT": 0.3, "B3_PPP": 1.1}
    seed_only = {"POS": "C", "AGE": 30.0}
    players = {"2024-25": {"TTT": {"A": stored, "C": seed_only}}, "2025-26": {"TTT": {"A": right}}}
    monkeypatch.setattr(
        base,
        "read_gamelog",
        lambda league: {"players": players, "gamelog": pd.DataFrame(), "teamlog": pd.DataFrame()},
    )
    stats = StatsNBA()

    stats.load()

    assert stats.players == {
        "2024-25": {"TTT": {"A": right, "C": seed_only}},
        "2025-26": {"TTT": {"A": right}},
    }


# One player's games, oldest first: (minutes, assists, opponent). The third has no minutes;
# the seventh is on D, so no profile at D may read it.
_GAMES = [
    (24, 4, "XXX"),
    (30, 6, "XXX"),
    (0, 0, "YYY"),
    (10, 4, "XXX"),
    (20, 2, "YYY"),
    (36, 12, "XXX"),
    (48, 30, "YYY"),
]
# Each league's assist rate column and the minutes it scales to.
_LEAGUES = [(StatsNBA, "AST_48", 48), (StatsWNBA, "AST_40", 40)]


def _profile(cls, rate, scale) -> pd.Series:
    stats = cls()
    days_back = len(_GAMES) - 1
    rows = [
        {
            "GAME_ID": f"g{i}",
            "GAME_DATE": (D - timedelta(days=days_back - i)).isoformat(),
            "PLAYER_NAME": "A",
            "TEAM_ABBREVIATION": "TTT",
            "OPP": opponent,
            "MIN": float(minutes),
            "AST": float(assists),
            rate: assists / minutes * scale if minutes else float("nan"),
        }
        for i, (minutes, assists, opponent) in enumerate(_GAMES)
    ]
    stats.gamelog = pd.DataFrame(rows).reindex(columns=stats.gamelog.columns)
    stats.base_profile(D)
    return stats.playerProfile.loc["A"]


def test_a_pooled_rate_weighs_games_by_minutes_and_skips_one_without(subtests):
    for cls, rate, scale in _LEAGUES:
        with subtests.test(league=cls.__name__):
            profile = _profile(cls, rate, scale)

            assert profile[f"{rate} pooled"] == pytest.approx(
                (4 + 6 + 0 + 4 + 2 + 12) / 120 * scale
            )
            # The last five games: the minuteless one adds nothing to either sum, where the per-game
            # mean beside it counts that game as a rate of zero.
            assert profile[f"{rate} pooled short"] == pytest.approx(
                (6 + 4 + 2 + 12) / (30 + 10 + 20 + 36) * scale
            )
            assert profile[f"{rate} short"] == pytest.approx(
                (6 / 30 + 0 + 4 / 10 + 2 / 20 + 12 / 36) * scale / 5
            )
            rates = [stat for stat in cls().stat_types if stat.endswith(f"_{scale}")]
            assert {f"{stat} pooled{w}" for stat in rates for w in ("", " short")} <= set(
                profile.index
            )
