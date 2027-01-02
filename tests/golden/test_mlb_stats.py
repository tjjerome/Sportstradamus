"""An MLB game stays on the schedule map until the feed says it is over.

The feed moves a game to ``Warmup`` minutes before first pitch and to
``Delayed Start: ...`` in bad weather. A filter that knew only ``Scheduled`` and
``Pre-Game`` dropped both, so the last board run before a game scored it with no
starter, no home flag and no posted batting order.

A game called early ends as ``Completed Early`` and is parsed as a ``Final`` one is.

The schedule request reaches past today, and a game dated after today is listed by
day only: a later-dated offer reads its own game there, and the next-game map holds
what it did when the request ended today.

The feed's codes for Washington and Arizona, and its spellings of the names in a batting
order, are mapped to the ones the gamelog and the offers use.

Savant's game feed fills the pitch-count columns (game 716896, CHC @ DET, 2023-08-22, every
pitch to four batters, tallied by hand). A profile rate pools counts (a ratio of sums), and a
game the feed has not filled adds to neither side. The structural plate-appearance projector
reads its team from the offer, not ``playerProfile["team"]`` (a ``fillna(0)`` sentinel), and
each read of a game still to come is of the offer's own game day.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from sportstradamus.helpers import text
from sportstradamus.helpers.scraping import REQUEST_TIMEOUT_S
from sportstradamus.stats import mlb as stats_mlb
from sportstradamus.stats import mlb_pitch, mlb_profile
from sportstradamus.stats.mlb_pitch import PITCH_COLUMNS, fill_pitch_columns, pitch_columns
from sportstradamus.stats.mlb_profile import player_rates

_TODAY = date(2026, 10, 11)
_YESTERDAY = "2026-10-10"
_TOMORROW = "2026-10-12"
_TEAMS = {"teams": [{"id": 1, "abbreviation": "NYY"}, {"id": 2, "abbreviation": "BOS"}]}
_BOXSCORE = {
    "playerInfo": {"ID10": {"id": 10, "fullName": "Lead Off"}},
    "away": {"battingOrder": [10]},
    "home": {"battingOrder": []},
}
_NOT_OVER = [
    "Scheduled",
    "Pre-Game",
    "Warmup",
    "Delayed Start: Rain",
    "In Progress",
    "Delayed: Rain",
    "Manager challenge: Tag play",
    "Suspended: Rain",
]
_BOX_SCORE_FINAL = ["Final", "Final: Tied", "Completed Early", "Completed Early: Rain"]
_OVER_WITH_NO_BOX_SCORE = [
    "Game Over",
    "Postponed",
    "Postponed: Rain",
    "Cancelled: Snow",
    "Forfeit: Refusal",
]
_OVER = [*_BOX_SCORE_FINAL, *_OVER_WITH_NO_BOX_SCORE]


def _game(status: str, away_pitcher: str = "Away Arm", **fields) -> dict:
    return {
        "status": status,
        "game_type": "R",
        "game_id": 7,
        "game_num": 1,
        "game_date": _TODAY.isoformat(),
        "away_id": 1,
        "home_id": 2,
        "away_probable_pitcher": away_pitcher,
        "home_probable_pitcher": "Home Arm",
    } | fields


def _builder_before_later_days(mlb_games, mlb_teams):
    """The builder as it was while the schedule request ended today."""
    mlb_upcoming_games = {}
    for game in mlb_games:
        if not text.mlb_game_is_over(game["status"]) and game["game_type"] not in ["A"]:
            awayTeam = stats_mlb.mlb_team_abbr(mlb_teams, game["away_id"])
            homeTeam = stats_mlb.mlb_team_abbr(mlb_teams, game["home_id"])
            game_bs = stats_mlb.mlb.boxscore_data(game["game_id"])
            players = {p["id"]: p["fullName"] for k, p in game_bs["playerInfo"].items()}
            playoff = game["game_type"] in stats_mlb.MLB_POSTSEASON_GAME_TYPES
            away_entry = {
                "Pitcher": text.remove_accents(game["away_probable_pitcher"]),
                "Home": False,
                "Opponent": homeTeam,
                "Opponent Pitcher": text.remove_accents(game["home_probable_pitcher"]),
                "Batting Order": [players[i] for i in game_bs["away"]["battingOrder"]],
                "Playoff": playoff,
                "game type": game["game_type"],
                "Game ID": str(game["game_id"]),
            }
            home_entry = {
                "Pitcher": text.remove_accents(game["home_probable_pitcher"]),
                "Home": True,
                "Opponent": awayTeam,
                "Opponent Pitcher": text.remove_accents(game["away_probable_pitcher"]),
                "Batting Order": [players[i] for i in game_bs["home"]["battingOrder"]],
                "Playoff": playoff,
                "game type": game["game_type"],
                "Game ID": str(game["game_id"]),
            }
            suffix = "" if game["game_num"] == 1 else str(game["game_num"])
            mlb_upcoming_games[awayTeam + suffix] = away_entry
            mlb_upcoming_games[homeTeam + suffix] = home_entry
    return mlb_upcoming_games


def test_game_not_over_keeps_its_schedule_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stats_mlb.mlb, "boxscore_data", lambda game_id: _BOXSCORE)

    for status in _NOT_OVER:
        upcoming, _ = stats_mlb.build_mlb_upcoming_games([_game(status)], _TEAMS, _TODAY)

        assert upcoming["BOS"]["Home"], status
        assert not upcoming["NYY"]["Home"], status
        assert upcoming["NYY"]["Opponent Pitcher"] == "Home Arm", status
        assert upcoming["NYY"]["Batting Order"] == ["Lead Off"], status


def test_game_over_leaves_the_schedule_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stats_mlb.mlb, "boxscore_data", lambda game_id: _BOXSCORE)

    for status in _OVER:
        assert stats_mlb.build_mlb_upcoming_games([_game(status)], _TEAMS, _TODAY) == ({}, {}), (
            status
        )


def test_a_later_dated_game_is_listed_by_day_only_with_no_box_score_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No lineup is posted a day ahead, so the game costs no box score request."""
    asked = []
    monkeypatch.setattr(stats_mlb.mlb, "boxscore_data", asked.append)

    upcoming, by_date = stats_mlb.build_mlb_upcoming_games(
        [_game("Scheduled", game_date=_TOMORROW, game_type="D")], _TEAMS, _TODAY
    )

    assert upcoming == {}
    assert asked == []
    assert by_date == {
        ("NYY", _TOMORROW): {
            "Pitcher": "Away Arm",
            "Home": False,
            "Opponent": "BOS",
            "Opponent Pitcher": "Home Arm",
            "Batting Order": [],
            "Playoff": True,
            "game type": "D",
            "Game ID": "7",
        },
        ("BOS", _TOMORROW): {
            "Pitcher": "Home Arm",
            "Home": True,
            "Opponent": "NYY",
            "Opponent Pitcher": "Away Arm",
            "Batting Order": [],
            "Playoff": True,
            "game type": "D",
            "Game ID": "7",
        },
    }


def test_washington_and_arizona_are_listed_under_the_codes_the_offers_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The feed calls them ``WSH`` and ``AZ``; the gamelog and the offers say ``WAS`` and ``ARI``."""
    monkeypatch.setattr(stats_mlb.mlb, "boxscore_data", lambda game_id: _BOXSCORE)
    teams = {"teams": [{"id": 1, "abbreviation": "WSH"}, {"id": 2, "abbreviation": "AZ"}]}

    upcoming, by_date = stats_mlb.build_mlb_upcoming_games([_game("Scheduled")], teams, _TODAY)

    assert sorted(upcoming) == ["ARI", "WAS"]
    assert upcoming["WAS"]["Opponent"] == "ARI"
    assert sorted(by_date) == [("ARI", _TODAY.isoformat()), ("WAS", _TODAY.isoformat())]


def test_a_batting_order_is_spelled_as_the_gamelog_and_the_offers_spell_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The box score keeps accents and suffixes; the gamelog and the offers drop them.

    A raw name matched no offer: the depth lookup fell back to the player's usual slot and
    the card read a posted lineup as the usual one.
    """
    box_score = {
        "playerInfo": {
            "ID10": {"id": 10, "fullName": "Julio Rodríguez"},
            "ID11": {"id": 11, "fullName": "Jazz Chisholm Jr."},
        },
        "away": {"battingOrder": [10, 11]},
        "home": {"battingOrder": []},
    }
    monkeypatch.setattr(stats_mlb.mlb, "boxscore_data", lambda game_id: box_score)

    upcoming, _ = stats_mlb.build_mlb_upcoming_games([_game("Scheduled")], _TEAMS, _TODAY)

    assert upcoming["NYY"]["Batting Order"] == ["Julio Rodriguez", "Jazz Chisholm"]


def _feed_through_today() -> list[dict]:
    return [
        _game("Suspended: Rain", away_pitcher="Suspended Arm", game_date=_YESTERDAY),
        _game("Final", game_date=_YESTERDAY),
        _game("In Progress"),
        _game("Scheduled", away_pitcher="Nightcap Arm", game_num=2),
        _game("Scheduled", away_pitcher="All Star Arm", game_type="A"),
    ]


def test_a_game_through_today_is_also_listed_under_its_own_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under the next-game map's own keys, so the nightcap keeps its suffix."""
    monkeypatch.setattr(stats_mlb.mlb, "boxscore_data", lambda game_id: _BOXSCORE)

    upcoming, by_date = stats_mlb.build_mlb_upcoming_games(_feed_through_today(), _TEAMS, _TODAY)

    today = _TODAY.isoformat()
    assert set(by_date) == {
        ("NYY", _YESTERDAY),
        ("BOS", _YESTERDAY),
        ("NYY", today),
        ("BOS", today),
        ("NYY2", today),
        ("BOS2", today),
    }
    assert by_date["NYY", _YESTERDAY]["Pitcher"] == "Suspended Arm"
    assert by_date["NYY", today] == upcoming["NYY"]
    assert by_date["NYY2", today] == upcoming["NYY2"]
    assert by_date["BOS", today]["Batting Order"] == []
    assert by_date["NYY", today]["Batting Order"] == ["Lead Off"]


def test_the_next_game_map_is_what_it_was_when_the_request_ended_today(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stats_mlb.mlb, "boxscore_data", lambda game_id: _BOXSCORE)
    through_today = _feed_through_today()
    later = [
        _game("Scheduled", away_pitcher="Tomorrow Arm", game_date=_TOMORROW),
        _game("Scheduled", away_pitcher="Third Day Arm", game_date="2026-10-13", game_num=2),
    ]
    before = _builder_before_later_days(through_today, _TEAMS)

    upcoming, _ = stats_mlb.build_mlb_upcoming_games(through_today, _TEAMS, _TODAY)
    upcoming_with_later, by_date = stats_mlb.build_mlb_upcoming_games(
        [*through_today, *later], _TEAMS, _TODAY
    )

    assert before["NYY"]["Pitcher"] == "Away Arm"
    assert before["NYY2"]["Pitcher"] == "Nightcap Arm"
    assert upcoming == before
    assert upcoming_with_later == before
    assert by_date["NYY", _TOMORROW]["Pitcher"] == "Tomorrow Arm"
    assert by_date["NYY2", "2026-10-13"]["Pitcher"] == "Third Day Arm"


@pytest.mark.parametrize(
    ("last_game_days_ago", "request_end_days_from_today"),
    [(1, 2), (90, -30)],
    ids=["up to date", "catching up"],
)
def test_the_schedule_request_reaches_two_days_past_today(
    monkeypatch: pytest.MonkeyPatch, last_game_days_ago: int, request_end_days_from_today: int
) -> None:
    """Both maps are filled from it, and the later day changes nothing else the update does."""
    today = date.today()
    last_game = (today - timedelta(days=last_game_days_ago)).isoformat()
    tomorrow = (today + timedelta(days=1)).isoformat()
    feed = [
        _game("Final", game_id=5, game_date=last_game, game_type="D"),
        _game("Scheduled", game_id=7, game_date=today.isoformat()),
        _game("Scheduled", game_id=8, game_date=tomorrow, away_pitcher="Tomorrow Arm"),
    ]
    requests = []
    people = {"people": []}
    monkeypatch.setattr(stats_mlb.mlb, "schedule", lambda **window: requests.append(window) or feed)
    monkeypatch.setattr(
        stats_mlb.mlb, "get", lambda endpoint, params: _TEAMS if endpoint == "teams" else people
    )
    monkeypatch.setattr(stats_mlb.mlb, "boxscore_data", lambda game_id: _BOXSCORE)
    monkeypatch.setattr(stats_mlb, "write_gamelog", lambda *args: None)
    parsed = []
    stats = stats_mlb.StatsMLB.__new__(stats_mlb.StatsMLB)
    stats.parse_game = parsed.append
    stats.season_start = today - timedelta(days=100)
    stats.players = {}
    stored = {"gameId": [5], "gameDate": [last_game], "team": ["NYY"], "opponent": ["BOS"]}
    stats.gamelog = pd.DataFrame(stored | {"playerId": [10]})
    stats.teamlog = pd.DataFrame(stored)

    stats._update()

    assert requests == [
        {
            "start_date": last_game,
            "end_date": (today + timedelta(days=request_end_days_from_today)).isoformat(),
        }
    ]
    assert stats.upcoming_games["NYY"]["Pitcher"] == "Away Arm"
    assert stats.upcoming_games_by_date["NYY", today.isoformat()] == stats.upcoming_games["NYY"]
    assert stats.upcoming_games_by_date["NYY", tomorrow]["Pitcher"] == "Tomorrow Arm"
    assert parsed == []
    assert stats.gamelog["game type"].tolist() == ["D"]
    assert stats.teamlog["game type"].tolist() == ["D"]


def test_every_statsapi_read_gives_up_on_a_hung_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """The schedule and box score readers hand statsapi's ``get`` no timeout of their own."""
    waited = []

    def hung(url: str, **asked):
        if "timeout" not in asked:
            pytest.fail(f"{url} was asked with no timeout: a hung host holds the run for good")
        waited.append(asked["timeout"])
        raise requests.ReadTimeout(url)

    monkeypatch.setattr(requests, "get", hung)
    stats = stats_mlb.StatsMLB.__new__(stats_mlb.StatsMLB)
    stats.season_start = date.today()
    stats.gamelog = pd.DataFrame()

    def teams_after_an_empty_schedule() -> None:
        with monkeypatch.context() as answered:
            answered.setattr(stats_mlb.mlb, "schedule", lambda **window: [])
            stats._update()

    reads = (
        stats._update,
        teams_after_an_empty_schedule,
        lambda: stats_mlb.build_mlb_upcoming_games([_game("Scheduled")], _TEAMS, _TODAY),
        stats._refresh_handedness,
    )
    for read in reads:
        with pytest.raises(requests.ReadTimeout):
            read()

    assert waited == [REQUEST_TIMEOUT_S] * len(reads)


def test_a_game_whose_box_score_is_final_is_parsed() -> None:
    """A game called early ends as ``Completed Early`` for good, so nothing later parses it."""
    for status in _BOX_SCORE_FINAL:
        assert stats_mlb.mlb_final_game_ids([_game(status)], prev_game_ids=[]) == [7], status


def test_a_game_with_no_final_box_score_is_not_parsed() -> None:
    """``Game Over`` waits: the feed lists that game again as ``Final``."""
    for status in [*_NOT_OVER, *_OVER_WITH_NO_BOX_SCORE]:
        assert stats_mlb.mlb_final_game_ids([_game(status)], prev_game_ids=[]) == [], status


def test_probable_pitchers_keep_todays_starter_through_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First seen wins per team, so dropping today's game would list tomorrow's starter."""
    schedule = [_game("Warmup"), _game("Scheduled", away_pitcher="Tomorrow Arm")]
    monkeypatch.setattr(text.mlb, "schedule", lambda **_: schedule)
    monkeypatch.setattr(text.mlb, "get", lambda *_: _TEAMS)

    pitchers = text.get_mlb_pitchers.__wrapped__()

    assert pitchers["NYY"] == "Away Arm"
    assert pitchers["BOS"] == "Home Arm"


def test_probable_pitchers_skip_a_finished_game(monkeypatch: pytest.MonkeyPatch) -> None:
    schedule = [_game("Final"), _game("Scheduled", away_pitcher="Tomorrow Arm")]
    monkeypatch.setattr(text.mlb, "schedule", lambda **_: schedule)
    monkeypatch.setattr(text.mlb, "get", lambda *_: _TEAMS)

    assert text.get_mlb_pitchers.__wrapped__()["NYY"] == "Tomorrow Arm"


GAME = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "mlb_parse_game_716896.json").read_text()
)


SMYLY, HAPP, CARPENTER = 592767, 664023, 681481


# Smyly's 18 pitches to Carpenter (three times through) and McKinstry.
SMYLY_COUNTS = {
    "pitcher times through order": 3,
    "pitcher fastballs": 11,
    "pitcher fastball mph total": 1007.4,
    "pitcher swings": 10,
    "pitcher whiffs": 2,
    "pitcher chases": 5,
    "pitcher zone pitches": 7,
    "pitcher out-of-zone pitches": 11,
    "pitcher zone swings": 5,
    "pitcher zone contacts": 4,
}


# Happ saw 26 pitches from three pitchers and put two in play: 86.7 mph at 29 degrees, 75.9
# at -13. Carpenter saw 21 and was walked intentionally once, which is no pitch.
HAPP_COUNTS = {
    "batter pitches": 26,
    "batter swings": 11,
    "batter whiffs": 3,
    "batter chases": 8,
    "batter out-of-zone pitches": 18,
    "batter batted balls": 2,
    "batter exit velocity total": 162.6,
    "batter hard-hit balls": 0,
    "batter barrels": 0,
    "batter sweet-spot balls": 1,
    "batter ground balls": 1,
}


CARPENTER_COUNTS = {
    "batter pitches": 21,
    "batter swings": 10,
    "batter whiffs": 2,
    "batter chases": 7,
    "batter out-of-zone pitches": 16,
    "batter batted balls": 1,
    "batter exit velocity total": 98.7,
    "batter hard-hit balls": 1,
    "batter ground balls": 1,
}


def _expected(counts: dict) -> pd.Series:
    return pd.Series(counts, dtype=float).reindex(PITCH_COLUMNS, fill_value=0.0)


def test_counts_each_player_from_the_pitches_he_threw_or_saw():
    ids = pd.Series([SMYLY, HAPP, CARPENTER, 1])
    got = pitch_columns(GAME, ids)

    assert list(got.columns) == PITCH_COLUMNS
    assert list(got.index) == ids.tolist()
    for player, counts in (
        (SMYLY, SMYLY_COUNTS),
        (HAPP, HAPP_COUNTS),
        (CARPENTER, CARPENTER_COUNTS),
    ):
        pd.testing.assert_series_equal(got.loc[player], _expected(counts), check_names=False)
    assert (got.loc[1] == 0).all(), "a player the feed shows no pitch for must read 0"


def test_fill_reads_only_the_games_lacking_the_columns(monkeypatch):
    gamelog = pd.DataFrame(
        {
            "gameId": [716896, 716896, 111, 222],
            "gameDate": ["2023-08-22", "2023-08-22", "2023-08-23", "2024-04-01"],
            "playerId": [SMYLY, HAPP, 5, 6],
        }
    )
    reads = []

    def get(url, max_attempts):
        reads.append(url.rsplit("=", 1)[1])
        return GAME if url.endswith("716896") else {}

    monkeypatch.setattr(mlb_pitch.scraper, "get", get)
    monkeypatch.setattr(mlb_pitch, "sleep", lambda _: None)

    filled = fill_pitch_columns(gamelog, seasons={2023})

    assert reads == ["716896", "111"]
    assert filled.loc[0, "pitcher fastballs"] == 11
    assert filled.loc[1, "batter pitches"] == 26
    assert filled.loc[2:, PITCH_COLUMNS].isna().all().all(), (
        "a game the feed failed, or outside the seasons asked for, must stay blank"
    )

    reads.clear()
    again = fill_pitch_columns(filled, seasons={2023})

    assert reads == ["111"], "a filled game was read again"
    np.testing.assert_array_equal(again.loc[:1, PITCH_COLUMNS], filled.loc[:1, PITCH_COLUMNS])


def _log(rows: list[dict]) -> pd.DataFrame:
    defaults = {"starting pitcher": False, "starting batter": False, "battingOrder": 0}
    return pd.DataFrame([defaults | row for row in rows])


def test_player_rates_pool_counts_and_skip_unfilled_games(monkeypatch):
    monkeypatch.setattr(mlb_profile, "PROFILE_SHORT_GAMES", 2)
    start = {"playerName": "Ace", "starting pitcher": True}
    # The second start predates the pitch columns; the relief outing is no start.
    logs = _log(
        [
            start
            | {
                "pitcher strikeouts": 6,
                "batters faced": 24,
                "pitches thrown": 90,
                "walks allowed": 1,
                "pitcher whiffs": 10,
                "pitcher swings": 40,
                "pitcher times through order": 3,
            },
            start
            | {
                "pitcher strikeouts": 3,
                "batters faced": 20,
                "pitches thrown": 80,
                "pitcher whiffs": np.nan,
                "pitcher swings": np.nan,
                "pitcher times through order": np.nan,
            },
            start
            | {
                "pitcher strikeouts": 9,
                "batters faced": 30,
                "pitches thrown": 100,
                "pitcher whiffs": 14,
                "pitcher swings": 46,
                "pitcher times through order": 2,
            },
            {
                "playerName": "Ace",
                "pitcher strikeouts": 2,
                "batters faced": 5,
                "pitches thrown": 20,
                "pitcher whiffs": 3,
                "pitcher swings": 6,
                "pitcher times through order": 1,
            },
            {
                "playerName": "Bat",
                "battingOrder": 2,
                "starting batter": True,
                "batter batted balls": 2,
                "batter hard-hit balls": 1,
            },
            {
                "playerName": "Bat",
                "battingOrder": 4,
                "starting batter": True,
                "batter batted balls": 3,
                "batter hard-hit balls": 3,
            },
            {
                "playerName": "Bat",
                "battingOrder": 7,
                "batter batted balls": 0,
                "batter hard-hit balls": 0,
            },
        ]
    )

    rates = player_rates(logs, "playerName")

    ace, bat = rates.loc["Ace"], rates.loc["Bat"]
    assert ace["pitcher K rate"] == pytest.approx(18 / 74)
    assert ace["pitcher whiff rate"] == pytest.approx(24 / 86)
    assert ace["pitches per start"] == pytest.approx(90)
    assert ace["times through order"] == pytest.approx(2.5)
    assert ace["pitcher K rate short"] == pytest.approx(12 / 50)
    assert ace["pitcher whiff rate short"] == pytest.approx(14 / 46)
    assert np.isnan(ace["hard-hit rate"]), "a pitcher who never batted has no batter rate"
    assert bat["hard-hit rate"] == pytest.approx(4 / 5)
    assert bat["lineup spot"] == pytest.approx(3), "the spot counts only the games he started"
    assert bat["start rate"] == pytest.approx(2 / 3)
    assert bat["start rate short"] == pytest.approx(1 / 2)
    assert np.isnan(bat["pitcher K rate"])


def _bare_mlb():
    stats = stats_mlb.StatsMLB.__new__(stats_mlb.StatsMLB)
    stats.league = "MLB"
    stats.log_strings = {
        "team": "team",
        "opponent": "opponent",
        "player": "playerName",
        "date": "gameDate",
        "home": "home",
    }
    return stats


def test_projector_applies_team_offense_multiplier(monkeypatch):
    stats = _bare_mlb()
    # "team" is the fillna(0) sentinel; the NYY multiplier must be keyed from the
    # offer's Team, so reading profile["team"] (== 0) would drop it and fail here.
    stats.playerProfile = pd.DataFrame({"team": [0], "depth": [1.0]}, index=["A"])
    stats.gamelog = pd.DataFrame({"playerName": ["A"], "gameDate": ["2024-05-01"], "home": [True]})
    monkeypatch.setattr(stats, "get_depth", lambda offers, d: None)
    monkeypatch.setattr(stats, "_mlb_offense_adjustment", lambda *a, **k: {"NYY": 1.05})
    stats._project_plate_appearances(
        [{"Player": "A", "Team": "NYY", "Opponent": "BOS"}], date(2024, 5, 1)
    )
    assert stats.playerProfile.at["A", "proj plateAppearances mean"] == pytest.approx(
        stats_mlb.SLOT_PA_HOME[0] * 1.05
    )


class _FakeArchive:
    """Stand-in for the module-level ``archive`` singleton. The real one is a
    LazyArchive proxy (``__slots__ = ()``) that opens a DuckDB connection on any
    attribute access, so tests swap the module name rather than patch a method."""

    default_totals = {"MLB": 4.20}

    def __init__(self, total):
        self._total = total

    def get_total(self, league, date, team):
        return self._total


def test_offense_adjustment_blends_obp_and_market(monkeypatch):
    stats = _bare_mlb()
    stats.park_factors = {"NYY": {"OBP": 1.00}, "BOS": {"OBP": 1.00}}
    stats.teamProfile = pd.DataFrame({"OBP": [0.320]}, index=["NYY"])
    stats.gamelog = pd.DataFrame(
        {
            "playerName": ["Ace", "Ace", "A"],
            "team": ["BOS", "BOS", "NYY"],
            "gameDate": ["2024-04-01", "2024-04-08", "2024-05-01"],
            "starting pitcher": [True, True, False],
            "hits allowed": [5, 5, 0],
            "walks allowed": [3, 3, 0],
            "batters faced": [25, 25, 0],
            "opponent pitcher": ["", "", "Ace"],
        }
    )
    monkeypatch.setattr(stats_mlb, "archive", _FakeArchive(4.90))

    offers = [{"Player": "A", "Team": "NYY", "Opponent": "BOS"}]
    home_map = {"A": True}
    adj = stats._mlb_offense_adjustment({"NYY"}, offers, date(2024, 5, 1), home_map)

    team_obp = 0.320
    park_obp = 1.00  # NYY home -> NYY park
    starter_obp = (5 + 3 + 5 + 3) / (25 + 25)  # pooled (H+BB)/BF over recent starts
    obp_exp = team_obp * park_obp * (starter_obp / stats_mlb.LG_AVG_OBP)
    obp_factor = (1 - stats_mlb.LG_AVG_OBP) / (1 - obp_exp)
    market_factor = 4.90 / _FakeArchive.default_totals["MLB"]
    expected = float(
        np.clip(
            stats_mlb.OBP_ADJ_WEIGHT * obp_factor + stats_mlb.MARKET_ADJ_WEIGHT * market_factor,
            *stats_mlb.OFFENSE_ADJ_CLIP,
        )
    )
    assert adj["NYY"] == pytest.approx(expected)
    lo, hi = stats_mlb.OFFENSE_ADJ_CLIP
    assert lo < adj["NYY"] < hi


_SLATE_TODAY, _SLATE_TOMORROW = "2099-01-01", "2099-01-02"


def _mlb_on_a_two_day_schedule():
    """NYY hosts BOS today and visits TOR tomorrow; SEA is off today and hosts TEX tomorrow."""
    stats = _bare_mlb()
    nyy_today = {"Home": True, "Opponent Pitcher": "Bos Arm", "Batting Order": ["A", "B"]}
    stats.upcoming_games = {"NYY": nyy_today}
    stats.upcoming_games_by_date = {
        ("NYY", _SLATE_TODAY): nyy_today,
        ("NYY", _SLATE_TOMORROW): {
            "Home": False,
            "Opponent Pitcher": "Tor Arm",
            "Batting Order": [],
        },
        ("SEA", _SLATE_TOMORROW): {
            "Home": True,
            "Opponent Pitcher": "Tex Arm",
            "Batting Order": [],
        },
    }
    return stats


def _offer(player, team, opponent, game_date):
    return {"Player": player, "Team": team, "Opponent": opponent, "Date": game_date}


def test_projector_reads_home_and_away_from_the_offers_own_game_day(monkeypatch):
    """A's team is home today and away tomorrow; C's team is off today."""
    stats = _mlb_on_a_two_day_schedule()
    stats.playerProfile = pd.DataFrame({"team": [0, 0], "depth": [1.0, 1.0]}, index=["A", "C"])
    monkeypatch.setattr(stats, "get_depth", lambda offers, d: None)
    monkeypatch.setattr(stats, "_mlb_offense_adjustment", lambda teams, offers, d, hm: {})

    stats._project_plate_appearances(
        [_offer("A", "NYY", "TOR", _SLATE_TOMORROW), _offer("C", "SEA", "TEX", _SLATE_TOMORROW)],
        date(2099, 1, 1),
    )

    pp = stats.playerProfile
    assert pp.at["A", "proj plateAppearances mean"] == pytest.approx(stats_mlb.SLOT_PA_AWAY[0])
    assert pp.at["C", "proj plateAppearances mean"] == pytest.approx(stats_mlb.SLOT_PA_HOME[0])


def test_offense_adjustment_describes_the_earliest_game_a_team_is_offered_on(monkeypatch):
    """One multiplier a team, so its opponent, park side and opposing starter are one game's."""
    stats = _mlb_on_a_two_day_schedule()
    games = {}
    monkeypatch.setattr(
        stats, "_obp_factor", lambda team, *game: games.__setitem__(team, game) or 1.0
    )
    monkeypatch.setattr(stats, "_market_factor", lambda team, d: 1.0)
    run_date = date(2099, 1, 1)
    offers = [
        _offer("A", "NYY", "BOS", _SLATE_TODAY),
        _offer("B", "NYY", "TOR", _SLATE_TOMORROW),
        _offer("C", "SEA", "TEX", _SLATE_TOMORROW),
    ]

    stats._mlb_offense_adjustment(
        {"NYY", "SEA"}, offers, run_date, {"A": True, "B": False, "C": True}
    )

    assert games == {
        "NYY": ("BOS", True, "Bos Arm", run_date),
        "SEA": ("TEX", True, "Tex Arm", run_date),
    }


def test_depth_reads_the_posted_order_of_the_offers_own_game_day(monkeypatch):
    """Today's posted order places nobody whose offer is for tomorrow's game."""
    stats = _mlb_on_a_two_day_schedule()
    stats.short_gamelog = pd.DataFrame({"playerName": ["A", "B"], "battingOrder": [7, 4]})
    monkeypatch.setattr(stats, "base_profile", lambda d: None)

    stats.playerProfile = pd.DataFrame(index=["A", "B"])
    stats.get_depth(
        [_offer("A", "NYY", "TOR", _SLATE_TOMORROW), _offer("B", "NYY", "BOS", _SLATE_TODAY)],
        date(2099, 1, 1),
    )
    assert stats.playerProfile["depth"].to_dict() == {"A": 7, "B": 2}

    # The parlay search asks again with no date: that reads the next game, as before.
    stats.playerProfile = pd.DataFrame(index=["A", "B"])
    stats.get_depth([{"Player": "A", "Team": "NYY"}, {"Player": "B", "Team": "NYY"}])
    assert stats.playerProfile["depth"].to_dict() == {"A": 1, "B": 2}
