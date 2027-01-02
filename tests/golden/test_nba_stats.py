"""NBA and WNBA ingest: absence lists, the schedule read, and the WNBA gamelog and roster.

The absence fixtures each set a trap a naive build falls into: gamelog rows out of date order,
New Orleans spelled NOP on the official lists, a game-time DNP, a player with too few games, a
traded player whose last gamelog team is not the list's, an older ESPN capture with a later
clock, an absent player with a gamelog row on the game date itself, a game a list names a player
in (it counts 0 in his weights), and a refresh whose changed payload raises.

``fetch_upcoming_games`` reads ``ScheduleLeagueV2``, which lists every game of the season; the
broadcast schedule it replaced listed televised games only, so most home teams were served as
away. stats.wnba.com codes Portland ``PDX`` (ours ``POR``): every Portland player dropped out of
the roster merge. A WNBA ratio on a zero denominator read infinite: 4,948 stored gamelog cells.
"""

from __future__ import annotations

import logging
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from sportstradamus.collectors import game_absences
from sportstradamus.collectors.game_absences import ABSENCE_DTYPES
from sportstradamus.collectors.injury_capture import INJURY_DTYPES
from sportstradamus.stats import StatsNBA, StatsWNBA, nba_client
from sportstradamus.stats.availability import (
    AVAILABILITY_COLUMNS,
    availability_features,
    espn_absences,
    listed_games,
    official_absences,
    player_weights,
)
from sportstradamus.stats.base import fetch_upcoming_games
from sportstradamus.stats.nba_client import NBAStatsError

# The sources' spellings of the gamelog's team codes; production's map lives in stats/nba.py.
TEAM_CODES = {"UTAH": "UTA", "NOP": "NO", "GS": "GSW", "NY": "NYK", "SA": "SAS", "WSH": "WAS"}
GAME_DATE = pd.Timestamp("2026-01-13")

# The absent players' games, (PLAYER_ID, GAME_DATE, MIN, PTS, AST, REB, FGA), out of date order.
ABSENT_PLAYER_GAMES = [
    (1, "2026-01-13", 48, 40, 10, 12, 30),  # on the game date itself: its weight must skip it
    (3, "2026-01-12", 20, 10, 2, 6, 8),
    (1, "2026-01-11", 30, 20, 5, 4, 15),
    (5, "2026-01-12", 10, 4, 1, 3, 3),
    (4, "2026-01-07", 25, 12, 3, 3, 10),
    (1, "2026-01-12", 32, 22, 6, 5, 16),
    (2, "2026-01-12", 36, 25, 7, 6, 18),
    (3, "2026-01-08", 20, 10, 2, 6, 8),
    (5, "2026-01-10", 10, 4, 1, 3, 3),
    (4, "2026-01-11", 25, 12, 3, 3, 10),
    (1, "2026-01-10", 28, 18, 4, 3, 14),
    (2, "2026-01-11", 36, 25, 7, 6, 18),
    (3, "2026-01-10", 20, 10, 2, 6, 8),
    (5, "2026-01-11", 10, 4, 1, 3, 3),
    (4, "2026-01-09", 25, 12, 3, 3, 10),
]
# (game_date, team, player_id, status). NO hosts LAL on 2026-01-13; NO plays daily from 01-01,
# LAL every other day from 12-30, BOS on 01-08, 01-10 and 01-12.
OFFICIAL_LISTS = [
    ("2026-01-13", "NOP", 1, "Inactive - Injury/Illness"),
    ("2026-01-09", "NOP", 1, "Inactive - Injury/Illness"),
    ("2026-01-13", "NOP", 2, "Inactive - G League - Two-Way"),
    ("2026-01-13", "NOP", 5, "DND - Injury/Illness"),
    # Player 3 played his games for BOS: the list's team counts, not his last gamelog team.
    ("2026-01-13", "LAL", 3, "Inactive"),
    ("2026-01-13", "LAL", 4, "DNP - Coach's Decision"),
    ("2026-01-02", "NOP", 10, "Inactive"),
    ("2026-01-03", "NOP", 10, "Inactive"),
    ("2026-01-07", "NOP", 10, "DNP - Coach's Decision"),
    ("2026-01-12", "NOP", 10, "Inactive"),
    ("2026-01-08", "BOS", 50, "Inactive"),
    ("2026-01-11", "NOP", 50, "NWT - Personal"),
    ("2025-12-30", "LAL", 20, "Inactive"),
    ("2026-01-11", "LAL", 20, "Inactive"),
]


def _write_lists(base, season, rows):
    """Store one season's official lists of ``(game_date, team, player_id, status)`` rows."""
    lists = pd.DataFrame(
        [
            {
                "game_id": f"{date}-{team}",
                "game_date": date,
                "team": team,
                "player_id": player_id,
                "player_name": f"Player {player_id}",
                "status": status,
            }
            for date, team, player_id, status in rows
        ]
    ).astype(ABSENCE_DTYPES)
    path = base / "NBA" / "injuries" / f"{season}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    lists.to_parquet(path, index=False)


def _write_capture(capture_dir, day, clock, rows):
    """Store one ESPN capture of ``(team, name, status)`` rows."""
    report = pd.DataFrame(
        [{"team": team, "name": name, "status": status} for team, name, status in rows],
        columns=list(INJURY_DTYPES),
    ).astype(INJURY_DTYPES)
    path = capture_dir / "NBA" / f"date={day}" / f"{clock}.parquet"
    path.parent.mkdir(parents=True)
    report.to_parquet(path, index=False)


def test_a_game_a_list_names_a_player_in_counts_zero_in_his_weights(tmp_path):
    # Player 7 starts and sits two games (one inactive, one coach's decision); player 9, a
    # two-way, is listed four times and plays once. The gamelog's dates are text, out of order,
    # and one list names player 7 on a night he played, as two stored NBA lists do.
    gamelog = pd.DataFrame(
        [
            (9, "2026-01-06", 5, 2, 0, 1, 2),
            (7, "2026-01-06", 30, 20, 4, 6, 15),
            (7, "2026-01-02", 30, 20, 4, 6, 15),
            (7, "2026-01-01", 30, 20, 4, 6, 15),
            (7, "2026-01-03", 30, 20, 4, 6, 15),
        ],
        columns=["PLAYER_ID", "GAME_DATE", "MIN", "PTS", "AST", "REB", "FGA"],
    )
    _write_lists(
        tmp_path,
        2025,
        [
            ("2026-01-06", "NOP", 7, "DNP - Coach's Decision"),
            ("2026-01-05", "NOP", 7, "DNP - Coach's Decision"),
            ("2026-01-04", "NOP", 7, "Inactive - Injury/Illness"),
            *[
                (f"2026-01-0{day}", "NOP", 9, "Inactive - G League - Two-Way")
                for day in (2, 3, 4, 5)
            ],
        ],
    )

    weights = player_weights(gamelog, listed_games("NBA", base=tmp_path))

    # Player 7: 30 a game over 01-01..01-03, then 90 / 4, 90 / 5 and, his 01-06 game played,
    # 120 / 6. Player 9 reaches 3 games on 01-04 with three zeros, then 5 / 5 on 01-06.
    expected = pd.DataFrame(
        {
            "PLAYER_ID": [7, 7, 9, 7, 9, 7, 9],
            "GAME_DATE": pd.to_datetime(
                ["2026-01-03", *["2026-01-04"] * 2, *["2026-01-05"] * 2, *["2026-01-06"] * 2]
            ),
            "MIN": [30.0, 22.5, 0.0, 18.0, 0.0, 20.0, 1.0],
        }
    )
    pd.testing.assert_frame_equal(weights[["PLAYER_ID", "GAME_DATE", "MIN"]], expected)
    assert weights["PTS"].tolist() == [20.0, 15.0, 0.0, 12.0, 0.0, 80 / 6, 0.4]


def test_official_absences_keep_pregame_statuses_in_gamelog_codes(tmp_path):
    _write_lists(tmp_path, 2024, [("2025-01-02", "LAL", 3, "Inactive")])
    _write_lists(
        tmp_path,
        2025,
        [
            ("2026-01-13", "NOP", 1, "Inactive"),
            ("2026-01-13", "NOP", 2, "DNP - Coach's Decision"),
            ("2026-01-13", "NOP", 5, "DNP - Rest"),
            ("2026-01-13", "LAL", 4, "DNP - Injury/Illness"),
            ("2026-01-13", "LAL", 6, "DND - Coach's Decision"),
            ("2026-01-13", "LAL", 7, "DND - Injury/Illness"),
            ("2026-01-13", "UTA", 8, "NWT - Personal"),
            ("2026-01-13", "UTA", 9, "Inactive - G League - Two-Way"),
        ],
    )

    absences = official_absences("NBA", TEAM_CODES, base=tmp_path)

    # Both seasons read; the four statuses decided in game drop out; NOP is the gamelog's NO.
    expected = pd.DataFrame(
        {
            "team": ["LAL", "NO", "LAL", "UTA", "UTA"],
            "date": pd.to_datetime(["2025-01-02"] + ["2026-01-13"] * 4),
            "player_id": [3, 1, 7, 8, 9],
        }
    )
    pd.testing.assert_frame_equal(absences, expected)


def test_espn_absences_read_only_the_newest_capture(tmp_path):
    # The older capture has the later clock; only its date partition marks it older.
    _write_capture(tmp_path, "2026-11-13", "235006", [("BOS", "Jayson Tatum", "Out")])
    _write_capture(
        tmp_path,
        "2026-11-14",
        "005006",
        [
            ("GS", "Draymond Green", "Out"),
            ("UTAH", "Jusuf Nurkić", "Suspension"),
            ("NO", "Trey Murphy III", "Out"),
            ("WSH", "Bilal Coulibaly", "Day-To-Day"),
            ("SA", "Rookie Nobody", "Out"),
        ],
    )
    player_ids = {
        "Jayson Tatum": 1628369,
        "Draymond Green": 203110,
        "Jusuf Nurkic": 203994,
        "Trey Murphy": 1630530,
        "Bilal Coulibaly": 1641731,
    }

    absences = espn_absences("NBA", TEAM_CODES, player_ids, capture_dir=tmp_path)

    # Names lose accents and suffixes; Day-To-Day may play; the rookie has no gamelog id.
    expected = pd.DataFrame({"team": ["GSW", "UTA", "NO"], "player_id": [203110, 203994, 1630530]})
    pd.testing.assert_frame_equal(absences, expected)


def test_availability_features_by_hand(tmp_path):
    _write_lists(tmp_path, 2025, OFFICIAL_LISTS)
    gamelog = pd.DataFrame(
        ABSENT_PLAYER_GAMES, columns=["PLAYER_ID", "GAME_DATE", "MIN", "PTS", "AST", "REB", "FGA"]
    )
    played = [("NO", day) for day in pd.date_range("2026-01-01", "2026-01-12")]
    played += [("LAL", day) for day in pd.date_range("2025-12-30", "2026-01-11", freq="2D")]
    played += [("BOS", day) for day in pd.to_datetime(["2026-01-08", "2026-01-10", "2026-01-12"])]
    rows = pd.DataFrame(
        {
            "team": ["NO", "NO", "LAL", "LAL", "BOS"],
            "opponent": ["LAL", "LAL", "NO", "NO", "MIA"],
            "date": GAME_DATE,
            "player_id": [10.0, 50.0, 20.0, float("nan"), 30.0],
        },
        index=["Ten", "Fifty", "Twenty", "Rookie", "Thirty"],
    )

    # Weights are means over games strictly before 01-13 (player 1's 01-13 row is left out), a
    # listed game counting 0:
    #   player 1: sat 01-09, so MIN (0 + 28 + 30 + 32) / 4 = 22.5, PTS 60 / 4 = 15, AST 3.75,
    #     REB 3, FGA 11.25
    #   player 5: MIN 10, PTS 4, AST 1, REB 3, FGA 3
    #   player 2: two games, so 0 throughout
    #   player 3: MIN 20, PTS 10, AST 2, REB 6, FGA 8, from his BOS games
    # NO out (players 1, 2, 5): MIN 22.5 + 0 + 10 = 32.5, PTS 15 + 4 = 19, AST 3.75 + 1 = 4.75,
    #   REB 3 + 3 = 6, FGA 11.25 + 3 = 14.25, top MIN 22.5.
    # LAL out: player 3 alone, since player 4's DNP was decided in game: 20, 10, 2, 6, 8, top 20.
    no_out = [32.5, 19.0, 4.75, 6.0, 14.25, 22.5]
    lal_out = [20.0, 10.0, 2.0, 6.0, 8.0, 20.0]
    # Own: 01-13 is NO's 13th game, so NO's previous 10 run 01-03 to 01-12.
    #   Ten: 01-03 and 01-12 count; 01-02 is 11 games back, 01-07 a DNP. 2 missed, back.
    #   Fifty: 01-11 counts; his 01-08 absence was BOS's. 1 missed, played 01-12.
    #   Twenty: LAL's previous 7 games include 12-30 (14 days back) and 01-11 (the previous
    #     game, 2 days back). 2 missed, back.
    expected = pd.DataFrame(
        [
            [*no_out, 20.0, 10.0, 20.0, 2.0, 1.0],
            [*no_out, 20.0, 10.0, 20.0, 1.0, 0.0],
            [*lal_out, 32.5, 19.0, 22.5, 2.0, 1.0],
            [*lal_out, 32.5, 19.0, 22.5, 0.0, 0.0],
            [0.0] * len(AVAILABILITY_COLUMNS),
        ],
        index=rows.index,
        columns=list(AVAILABILITY_COLUMNS),
    )
    absences = official_absences("NBA", TEAM_CODES, base=tmp_path)
    weights = player_weights(gamelog, listed_games("NBA", base=tmp_path))
    # In training the game is in the gamelog; at serving it is not yet, and the rows alone
    # place it.
    for schedule in (played + [(team, GAME_DATE) for team in ("NO", "LAL", "BOS", "MIA")], played):
        features = availability_features(
            rows, absences, weights, pd.DataFrame(schedule, columns=["team", "date"])
        )
        pd.testing.assert_frame_equal(features, expected)


def test_a_failed_list_refresh_is_logged_and_never_raised(monkeypatch, caplog):
    """NBA's update ends with the refresh, after its gamelog is written: a changed payload must
    leave the lists a run behind, not take NBA off the board."""
    calls = []

    def broken_update_season(league, season, path, budget_s):
        calls.append((league, season, path.name, budget_s))
        raise KeyError("boxScoreSummary")

    monkeypatch.setattr(game_absences, "update_season", broken_update_season)
    stats = StatsNBA()
    stats.season = "2026-27"

    with caplog.at_level(logging.ERROR, logger="log"):
        stats._refresh_absence_lists()

    # Two minutes: the board prophecize builds waits on this refresh.
    assert calls == [("NBA", 2026, "2026.parquet", 120.0)]
    assert "NBA absence lists not refreshed this run" in caplog.text


_TODAY = date(2026, 11, 20)


def _game(day: str, away: str | None, home: str | None) -> dict:
    return {
        "gameDateEst": f"{day}T00:00:00Z",
        "awayTeam": {"teamTricode": away},
        "homeTeam": {"teamTricode": home},
    }


def _schedule(*games: dict) -> dict:
    """The live payload: each day's games grouped under it, days in date order."""
    days: dict[str, list[dict]] = {}
    for game in games:
        days.setdefault(game["gameDateEst"][:10], []).append(game)
    return {"leagueSchedule": {"gameDates": [{"games": games} for games in days.values()]}}


@pytest.fixture
def schedules(monkeypatch):
    """Answer ``nba_client.fetch`` with the asked league's schedule, as the live payload."""
    # Yesterday and the day after the window bracket its three days. OKC plays twice inside
    # it, New Orleans comes as the schedule's NOP, and an NBA Cup placeholder names no teams.
    nba_schedule = _schedule(
        _game("2026-11-19", "BOS", "NYK"),
        _game("2026-11-20", "NOP", "OKC"),
        _game("2026-11-21", "LAL", "BOS"),
        _game("2026-11-22", "OKC", "MIA"),
        _game("2026-11-22", None, None),
        _game("2026-11-23", "LAL", "OKC"),
    )
    # Portland comes as the schedule's PDX.
    payloads = {"00": nba_schedule, "10": _schedule(_game("2026-11-20", "PDX", "SEA"))}

    def fetch(endpoint_cls, *, host, **params):
        return SimpleNamespace(get_dict=lambda: payloads[params["league_id"]])

    monkeypatch.setattr(nba_client, "fetch", fetch)


def test_every_game_in_the_window_lists_both_teams_and_each_teams_next_game(schedules):
    upcoming, by_date = fetch_upcoming_games("NBA", "2026-27", _TODAY)

    assert by_date == {
        ("OKC", "2026-11-20"): {"Opponent": "NO", "Home": True},
        ("NO", "2026-11-20"): {"Opponent": "OKC", "Home": False},
        ("BOS", "2026-11-21"): {"Opponent": "LAL", "Home": True},
        ("LAL", "2026-11-21"): {"Opponent": "BOS", "Home": False},
        ("MIA", "2026-11-22"): {"Opponent": "OKC", "Home": True},
        ("OKC", "2026-11-22"): {"Opponent": "MIA", "Home": False},
    }
    # OKC's home game today wins over its road game in two days; BOS and LAL keep their
    # game inside the window, not yesterday's or the one past it.
    assert upcoming == {
        "OKC": {"Opponent": "NO", "Home": True},
        "NO": {"Opponent": "OKC", "Home": False},
        "BOS": {"Opponent": "LAL", "Home": True},
        "LAL": {"Opponent": "BOS", "Home": False},
        "MIA": {"Opponent": "OKC", "Home": True},
    }


def test_wnba_teams_carry_the_offers_codes(schedules):
    upcoming, _ = fetch_upcoming_games("WNBA", 2026, _TODAY)

    assert upcoming == {
        "SEA": {"Opponent": "POR", "Home": True},
        "POR": {"Opponent": "SEA", "Home": False},
    }


def test_failed_schedule_fetch_leaves_both_maps_empty(monkeypatch, caplog):
    def fail(*_args, **_kwargs):
        raise NBAStatsError("ScheduleLeagueV2 failed after 5 attempts")

    monkeypatch.setattr(nba_client, "fetch", fail)
    with caplog.at_level(logging.WARNING, logger="log"):
        assert fetch_upcoming_games("NBA", "2026-27", _TODAY) == ({}, {})

    assert "NBA schedule unavailable" in caplog.text


def test_a_game_of_one_minute_is_logged_in_both_leagues_and_a_shorter_one_in_neither():
    stats = ["PTS", "REB", "OREB", "DREB", "AST", "BLK", "STL", "TOV", "FTM", "FGA", "FG3A"]
    shared = dict.fromkeys([*stats, "BLKA"], 0) | {
        "GAME_DATE": "2026-06-01T00:00:00",
        "TEAM_ABBREVIATION": "LVA",
        "MATCHUP": "LVA vs. NYL",
    }
    # stats.nba.com floors 59 seconds to 0 minutes; stats.wnba.com sends the fraction.
    games = {
        league: [
            shared | {"PLAYER_ID": i, "GAME_ID": "1", "PLAYER_NAME": f"P{i}", "MIN": minutes}
            for i, minutes in enumerate(played)
        ]
        for league, played in {"NBA": (0, 1, 2), "WNBA": (59 / 60, 1.0, 61 / 60)}.items()
    }
    nba = StatsNBA()
    nba.players = {nba.season: {"LVA": {f"P{i}": {"POS": "G"} for i in range(3)}}}
    positions = pd.DataFrame({"PLAYER_ID": range(3), "POS": "G"})
    keys = [{"PLAYER_ID": i, "GAME_ID": "1"} for i in range(3)]

    nba_rows = nba._assemble_player_rows(games["NBA"], {}, {}, {})
    wnba_rows = StatsWNBA()._assemble_wnba_player_rows(games["WNBA"], keys, keys, positions)

    assert [row["PLAYER_ID"] for row in nba_rows] == [1, 2]
    assert wnba_rows["PLAYER_ID"].tolist() == [1, 2]


def test_wnba_player_ratios_read_zero_on_a_zero_denominator():
    game_id = "1022600001"
    other_stats = dict.fromkeys(["PTS", "REB", "OREB", "DREB", "AST", "STL", "TOV"], 0)

    def player_row(player_id, **shooting):
        return {
            "PLAYER_ID": player_id,
            "GAME_ID": game_id,
            "GAME_DATE": "2026-06-01T00:00:00",
            "PLAYER_NAME": f"Player {player_id}",
            "TEAM_ABBREVIATION": "LVA",
            "MATCHUP": "LVA vs. NYL",
            "MIN": 20.0,
            **other_stats,
            **shooting,
        }

    shooter = player_row(1, FTM=5, FGA=10, FG3A=4, BLK=2, BLKA=1)
    no_attempt = player_row(2, FTM=2, FGA=0, FG3A=0, BLK=1, BLKA=0)
    # The advanced and usage logs, cut to their join keys: no ratio reads a column of theirs.
    keys = [{"PLAYER_ID": 1, "GAME_ID": game_id}, {"PLAYER_ID": 2, "GAME_ID": game_id}]
    positions = pd.DataFrame({"PLAYER_ID": [1, 2], "POS": ["G", "F"]})

    rows = StatsWNBA()._assemble_wnba_player_rows([shooter, no_attempt], keys, keys, positions)

    assert rows.set_index("PLAYER_ID")[["FTR", "FG3_RATIO", "BLK_PCT"]].to_dict("index") == {
        1: {"FTR": 0.5, "FG3_RATIO": 0.4, "BLK_PCT": 2.0},
        2: {"FTR": 0.0, "FG3_RATIO": 0.0, "BLK_PCT": 0.0},
    }


def test_wnba_team_ratios_read_zero_on_a_zero_denominator():
    game_id = "1022600001"

    def team_row(team_id, matchup, **shooting):
        return {
            "TEAM_ID": team_id,
            "GAME_ID": game_id,
            "GAME_DATE": "2026-06-01T00:00:00",
            "TEAM_ABBREVIATION": matchup[:3],
            "MATCHUP": matchup,
            **shooting,
        }

    stats = StatsWNBA()
    # A team's row carries its opponent's figure for each OPP_ column the stored teamlog names.
    stats.teamlog = pd.DataFrame(columns=["OPP_FTR", "OPP_BLK_RATIO"])
    home = team_row(1, "LVA vs. NYL", FTM=10, FGA=50, BLK=4, BLKA=2)
    away = team_row(2, "NYL @ LVA", FTM=8, FGA=0, BLK=3, BLKA=0)
    # The scoring and advanced logs, cut to their join keys.
    keys = [{"TEAM_ID": 1, "GAME_ID": game_id}, {"TEAM_ID": 2, "GAME_ID": game_id}]

    rows = stats._assemble_wnba_team_rows([home, away], keys, keys)

    ratios = ["FTR", "BLK_RATIO", "OPP_FTR", "OPP_BLK_RATIO"]
    assert rows.set_index("TEAM_ID")[ratios].to_dict("index") == {
        1: {"FTR": 0.2, "BLK_RATIO": 2.0, "OPP_FTR": 0.0, "OPP_BLK_RATIO": 0.0},
        2: {"FTR": 0.0, "BLK_RATIO": 0.0, "OPP_FTR": 0.2, "OPP_BLK_RATIO": 2.0},
    }


def test_a_portland_player_keeps_her_roster_under_our_team_code():
    # A stats.wnba.com shot-locations row is six id columns, then made / attempted /
    # percentage for each of eight zones.
    shot_columns = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE", "NICKNAME"]
    shot_columns += ["FGM", "FGA", "FG_PCT"] * 8

    def site_rows(player_id, name, site_team):
        bios = {
            "PLAYER_ID": player_id,
            "PLAYER_NAME": name,
            "TEAM_ABBREVIATION": site_team,
            "AGE": 27.0,
            "PLAYER_HEIGHT_INCHES": 70,
            "PLAYER_WEIGHT": "150",
            "USG_PCT": 0.2,
            "TS_PCT": 0.55,
        }
        return bios, [player_id, name, 0, site_team, 27.0, name, *[1, 2, 0.5] * 8]

    stats = StatsWNBA()
    player_index = pd.DataFrame(
        {"PLAYER_ID": [1, 2], "TEAM_ABBREVIATION": ["POR", "SEA"], "POS": ["G", "F"]}
    )
    portland_bios, portland_shots = site_rows(1, "Portland Guard", "PDX")
    seattle_bios, seattle_shots = site_rows(2, "Seattle Forward", "SEA")

    frame = stats._build_wnba_player_profiles(
        player_index,
        pd.DataFrame([portland_bios, seattle_bios]),
        pd.DataFrame([portland_shots, seattle_shots], columns=shot_columns),
    )

    assert frame.index.tolist() == ["Portland Guard", "Seattle Forward"]
    assert {team: list(roster) for team, roster in stats.players[stats.season].items()} == {
        "POR": ["Portland Guard"],
        "SEA": ["Seattle Forward"],
    }
