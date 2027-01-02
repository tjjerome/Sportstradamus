"""Cross-league ``Stats`` ingest: the update gate, the season clock, rosters and depth charts.

``base.Stats.update`` wraps every league's ``_update`` behind ``odds_budget.update_window_open``
and calls ``adopt_feed_opener`` before fetching: an observed opening night that starts a new
season becomes ``season_start`` (unless ``SPORTSTRADAMUS_FORCE_UPDATE`` pins manual control for
replay tools); one inside the season already held was captured mid-season and is ignored.
``meditate --full-rebuild`` calls ``adopt_feed_opener`` right after ``load``, so adoption needs
no open window. ``_full_clean_due`` is the one rule the leagues' updates read for the clean pass.

``DaysIntoSeason`` counts from the opener of the season the row's date falls in: a training
matrix builds every past gameday with the held start, so an earlier season's row finds its own
opener in the gamelog.

A new season opens with no roster and, in the NBA, no seed file of its own, so last season's
row stands in for every player the season does not hold yet; empty bios never wipe a roster.

A historical gameday's depth chart is keyed on who played, not today's roster: an inner merge
made an NFL cold rebuild's population depend on its run date. The NHL's text roster attribute
raised on 486 of 570 game days since 2024-02-10, and NBA rows stored before mid-November 2026
hold accented names the offers lack.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from sportstradamus.helpers import odds_budget
from sportstradamus.stats import StatsNBA, StatsNFL, StatsNHL, StatsWNBA, base, nba
from sportstradamus.stats import nfl as nfl_module
from sportstradamus.stats.base import SEASON_MAX_DAYS, Stats, opening_day
from sportstradamus.stats.nfl import NFL_FANTASY_RECEPTION_POINTS

_CONSTANT_START = date(2025, 10, 1)
_FEED_OPENER = date(2026, 10, 20)
_NFL_OPENER = date(2026, 9, 9)


class _FakeLeague(Stats):
    def __init__(self):
        super().__init__()
        self.league = "TST"
        self.season_start = _CONSTANT_START
        self.update_ran = False

    def _update(self):
        self.update_ran = True


@pytest.fixture
def gates(monkeypatch):
    """Window open, no observed opener — tests override per case."""
    monkeypatch.setattr(odds_budget, "update_window_open", lambda league, season_start: True)
    monkeypatch.setattr(odds_budget, "season_opener", lambda league: None)
    return monkeypatch


def test_update_skipped_outside_season_window(gates) -> None:
    gates.setattr(odds_budget, "update_window_open", lambda league, season_start: False)
    s = _FakeLeague()
    s.update()
    assert not s.update_ran
    assert s.season_start == _CONSTANT_START


def test_update_adopts_a_feed_opener_only_when_it_starts_a_new_season(gates) -> None:
    # Production's feed on 2026-10-10. MLB's opener was captured again when the league came
    # back from the All-Star break, 113 days into its season; NHL's is next season's opening
    # night, 357 days after the start the class holds.
    cases = [
        (date(2026, 3, 25), date(2026, 7, 16), False),
        (date(2025, 10, 7), date(2026, 9, 29), True),
    ]
    for held_start, feed_opener, adopted in cases:
        gates.setattr(odds_budget, "season_opener", lambda league, opener=feed_opener: opener)
        s = _FakeLeague()
        s.season_start = held_start
        s.update()
        assert s.update_ran
        assert s.season_start == (feed_opener if adopted else held_start)


def test_full_clean_is_due_once_the_season_held_is_over_or_when_forced(monkeypatch) -> None:
    cases = [
        (SEASON_MAX_DAYS + 5, False, True),
        (SEASON_MAX_DAYS - 5, False, False),
        (30, True, True),
    ]
    for days_since_start, forced, due in cases:
        monkeypatch.setattr(base, "clean_data", forced)
        s = _FakeLeague()
        s.season_start = date.today() - timedelta(days=days_since_start)
        assert s._full_clean_due() is due, (days_since_start, forced)


def test_force_env_pins_manual_season_start(gates) -> None:
    # A forced rebuild replays historical seasons by overriding
    # season_start; the bypass must not let the feed clobber that.
    gates.setattr(odds_budget, "season_opener", lambda league: _FEED_OPENER)
    gates.setenv("SPORTSTRADAMUS_FORCE_UPDATE", "1")
    s = _FakeLeague()
    s.season_start = date(2021, 9, 9)
    s.update()
    assert s.update_ran
    assert s.season_start == date(2021, 9, 9)


def test_adopt_feed_opener_needs_no_open_window_and_keeps_the_force_pin(gates) -> None:
    gates.setattr(odds_budget, "update_window_open", lambda league, season_start: False)
    gates.setattr(odds_budget, "season_opener", lambda league: _FEED_OPENER)
    s = _FakeLeague()
    s.adopt_feed_opener()
    assert s.season_start == _FEED_OPENER

    gates.setenv("SPORTSTRADAMUS_FORCE_UPDATE", "1")
    pinned = _FakeLeague()
    pinned.adopt_feed_opener()
    assert pinned.season_start == _CONSTANT_START


_OPENERS = (date(2023, 10, 10), date(2024, 10, 4), date(2025, 10, 7))
# Three seasons, each through its playoffs in June; the middle one stops for 20 days in February.
_GAME_DAYS = [
    *pd.date_range("2023-10-10", "2024-06-24"),
    *pd.date_range("2024-10-04", "2025-02-08"),
    *pd.date_range("2025-02-28", "2025-06-17"),
    *pd.date_range("2025-10-07", "2026-06-20"),
]
_DATE_TYPES = {
    "str": lambda day: day.date().isoformat(),
    # An evening start: the time of day must not count.
    "Timestamp": lambda day: day + pd.Timedelta(hours=19),
    "date": lambda day: day.date(),
}


def _season_gamelog(as_type=_DATE_TYPES["str"]) -> pd.DataFrame:
    """Each date twice (two players), each run rotated to open mid-season on 2025-03-01.

    A first-row or row-order reading takes that day for an opener.
    """
    start = _GAME_DAYS.index(pd.Timestamp("2025-03-01"))
    days = _GAME_DAYS[start:] + _GAME_DAYS[:start]
    return pd.DataFrame(
        {
            "PLAYER": ["A"] * len(days) + ["B"] * len(days),
            "GAME_DATE": [as_type(day) for day in days * 2],
            "PTS": 10.0,
        }
    )


def test_a_day_outside_the_held_season_counts_from_its_gamelog_opener():
    cases = {
        "past-season-playoffs": (_OPENERS[2], date(2024, 6, 10), _OPENERS[0]),
        "past-season-after-break": (_OPENERS[2], date(2025, 4, 15), _OPENERS[1]),
        "past-season-opening-day": (_OPENERS[2], _OPENERS[1], _OPENERS[1]),
        "stale-held-start": (_OPENERS[1], date(2026, 1, 15), _OPENERS[2]),
    }
    wrong = {
        (case, type_name): found
        for type_name, as_type in _DATE_TYPES.items()
        for case, (held, day, opener) in cases.items()
        if (found := opening_day(day, held, _season_gamelog(as_type)["GAME_DATE"])) != opener
    }
    assert wrong == {}


def test_a_past_season_row_counts_from_its_own_opener():
    stats = Stats()
    stats.log_strings = {"player": "PLAYER", "date": "GAME_DATE"}
    stats.season_start = _OPENERS[2]
    stats.gamelog = _season_gamelog()
    day = date(2025, 4, 15)
    played = stats.gamelog[pd.to_datetime(stats.gamelog["GAME_DATE"]) < pd.Timestamp(day)]

    rows = stats._rolling_features(pd.DataFrame(), played, "PTS", day)

    assert rows["DaysIntoSeason"].tolist() == [(day - _OPENERS[1]).days] * 2


def test_a_loaded_league_counts_its_season_from_its_logs_last_opening_day(monkeypatch, subtests):
    # Each class is built on a typed date; the NFL's read a day late through release 5.1.0.
    openers = {StatsNBA: date(2026, 10, 20), StatsNHL: date(2026, 9, 29), StatsNFL: _NFL_OPENER}
    for cls, opener in openers.items():
        with subtests.test(league=cls.__name__):
            stats = cls()
            typed = stats.season_start
            names = stats.log_strings
            log = pd.DataFrame(
                {
                    names["date"]: ["2026-03-01", str(opener + timedelta(days=9)), str(opener)],
                    names["game"]: 2026020001,
                    names["player"]: "A",
                    "playerId": 1,
                }
            )
            for logged, expected in ((log, opener), (log.iloc[:0], typed)):
                stored = {"gamelog": logged, "teamlog": pd.DataFrame(), "players": {}}
                monkeypatch.setattr(base, "read_gamelog", lambda league, stored=stored: stored)
                monkeypatch.setattr(nfl_module, "read_gamelog", lambda lg, stored=stored: stored)

                stats = cls()
                stats.load()

                assert stats.season_start == expected


_LAST_SEASON = {"BOS": {"A": {"POS": "G"}}, "NYK": {"B": {"POS": "F"}, "C": {"POS": "C"}}}
_THIS_SEASON = {"LAL": {"D": {"POS": "W"}}}


def _pairs(stats, frame):
    """The frame's (team, player) pairs in row order."""
    return list(
        zip(frame[stats.log_strings["team"]], frame[stats.log_strings["player"]], strict=True)
    )


def test_last_seasons_row_stands_in_for_a_player_this_season_has_not_seen():
    # The NBA keys seasons by string, the WNBA by year: an int-vs-str key crashed WNBA once.
    for stats, last, this in ((StatsNBA(), "2025-26", "2026-27"), (StatsWNBA(), 2025, 2026)):
        stats.players = {last: _LAST_SEASON, this: _THIS_SEASON}

        frame = stats._roster_player_df(2026)

        assert _pairs(stats, frame) == [("LAL", "D"), ("BOS", "A"), ("NYK", "B"), ("NYK", "C")]


def test_roster_seed_falls_back_to_the_newest_earlier_season(monkeypatch, tmp_path, caplog):
    for season in ("2023-24", "2024-25", "2025-26"):
        (tmp_path / f"nba_players_{season}.csv").touch()
    monkeypatch.setattr(nba, "_ROSTER_SEED_DIR", tmp_path)

    with caplog.at_level(logging.WARNING, logger="log"):
        seed = nba.roster_seed_path("2026-27")

    assert seed == tmp_path / "nba_players_2025-26.csv"
    assert "nba_players_2026-27.csv is missing" in caplog.text


def test_roster_merge_adds_a_team_the_season_lacks_and_keeps_what_is_stored():
    stats = StatsNBA()
    stats.players = {
        "2026-27": {
            "BOS": {"A": {"POS": "G", "AGE": 30}, "Traded": {"POS": "F", "AGE": 27}},
            "LAL": {"D": {"POS": "W", "AGE": 24}},
        }
    }

    stats._merge_season_roster(
        "2026-27",
        {"NYK": {"B": {"POS": "F", "AGE": 22}}, "BOS": {"A": {"POS": "G", "AGE": 31}}},
    )

    assert stats.players["2026-27"] == {
        "BOS": {"A": {"POS": "G", "AGE": 31}, "Traded": {"POS": "F", "AGE": 27}},
        "LAL": {"D": {"POS": "W", "AGE": 24}},
        "NYK": {"B": {"POS": "F", "AGE": 22}},
    }
    assert list(stats.players["2026-27"]) == ["BOS", "LAL", "NYK"]


def test_empty_bios_never_replace_a_roster_the_season_already_holds():
    stats = StatsNBA()
    stats._set_season_start(date(2026, 10, 20))
    stats.players = {"2025-26": _LAST_SEASON, "2026-27": _THIS_SEASON}

    stats._build_player_profiles(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {})

    assert stats.players["2026-27"] == _THIS_SEASON


def test_historical_nfl_gameday_ranks_every_player_who_played():
    gameday = date(2023, 10, 29)
    rostered, unrostered = "Tony Pollard", "Brandin Cooks"
    stats = StatsNFL()
    stats.gamelog = pd.DataFrame(
        {
            "player display name": [rostered, unrostered],
            "team": ["DAL", "DAL"],
            "position": ["RB", "WR"],
            "gameday": [gameday, gameday],
        }
    )
    stats.players = pd.DataFrame(
        {"age": [27.0], "height": [72.0], "weight": [209.0], "team": ["DAL"], "position": ["RB"]},
        index=pd.Index([rostered], name="name"),
    )
    stats.playerProfile = pd.DataFrame(
        {"snap pct short": [0.8, 0.6], "route participation short": [0.7, 0.9]},
        index=[rostered, unrostered],
    )
    stats.profile_market = lambda market, date=None: None

    stats.get_depth([{"Player": rostered}, {"Player": unrostered}], gameday)

    profile = stats.playerProfile
    assert profile.loc[unrostered, "depth"] == 1
    assert profile.loc[unrostered, "position"] == stats.positions.index("WR") + 1
    assert profile.loc[unrostered, "team"] == "DAL"
    assert profile.loc[rostered, "depth"] == 1
    assert profile.loc[rostered, "position"] == stats.positions.index("RB") + 1


def test_historical_gameday_ranks_a_player_whose_roster_row_lacks_a_text_attribute():
    stats = StatsNHL()
    stats.gamelog = pd.DataFrame(
        {
            "playerName": ["Rostered Center", "Unrostered Center"],
            "team": ["BOS", "BOS"],
            "position": ["C", "C"],
            "gameDate": ["2024-02-10", "2024-02-10"],
        }
    )
    stats.players = {
        2023: {
            "8470001": {
                "playerName": "Rostered Center",
                "team": "BOS",
                "position": "C",
                "shootsCatches": "L",
                "age": 28.0,
            }
        }
    }
    stats.playerProfile = pd.DataFrame(
        {"TimeShare short": [0.30, 0.25], "Fenwick short": [0.55, 0.50]},
        index=["Rostered Center", "Unrostered Center"],
    )
    stats.profile_market = lambda market, date=None: None

    stats.get_depth(
        [{"Player": "Rostered Center"}, {"Player": "Unrostered Center"}], date(2024, 2, 10)
    )

    assert stats.playerProfile["depth"].to_dict() == {"Rostered Center": 1, "Unrostered Center": 2}


def test_historical_nba_gameday_ranks_a_player_whose_gamelog_name_has_an_accent():
    stats = StatsNBA()
    gameday = date(2025, 12, 7)
    stats.gamelog = pd.DataFrame(
        {
            "PLAYER_NAME": ["Nikola Jokić", "Jamal Murray"],
            "TEAM_ABBREVIATION": ["DEN", "DEN"],
            "POS": ["C", "P"],
            "GAME_DATE": [gameday.isoformat()] * 2,
        }
    )
    stats.players = {
        "2025-26": {"DEN": {"Nikola Jokic": {"POS": "C"}, "Jamal Murray": {"POS": "P"}}}
    }
    stats.playerProfile = pd.DataFrame(
        {"MIN short": [36.0, 34.0], "USG_PCT short": [0.30, 0.27]},
        index=["Nikola Jokic", "Jamal Murray"],
    )
    stats.profile_market = lambda market, date=None: None

    stats.get_depth([{"Player": "Nikola Jokic"}, {"Player": "Jamal Murray"}], gameday)

    assert stats.playerProfile["depth"].to_dict() == {"Nikola Jokic": 1, "Jamal Murray": 1}
    assert stats.playerProfile.loc["Nikola Jokic", "position"] == stats.positions.index("C") + 1


def test_nfl_roster_loader_keeps_unmapped_team_codes(monkeypatch):
    raw = pd.DataFrame(
        {
            "name": [
                "Josh Allen",
                "Patrick Mahomes",
                "Tyreek Hill",
                "Some Kicker",
                "Drake Maye",
                "Josh Allen",
            ],
            "team": ["BUF", "KCC", "FA", "BUF", "NEP", "JAX"],
            "position": ["QB", "QB", "WR", "PK", "QB", "LB"],
            "gsis_id": [
                "00-0034857",
                "00-0033873",
                "00-0033040",
                "00-0000001",
                "00-0039918",
                "00-0035236",
            ],
            "age": [30.3, 31.0, 32.6, 25.0, 24.1, 28.5],
            "height": [77.0, 74.0, 70.0, 72.0, 76.0, 77.0],
            "weight": [237.0, 225.0, 185.0, 200.0, 225.0, 262.0],
        }
    )
    monkeypatch.setattr(
        nfl_module.nflr, "load_ff_playerids", lambda: SimpleNamespace(to_pandas=lambda: raw)
    )
    stats = StatsNFL()

    stats._load_player_ids()

    assert stats.players.loc["Josh Allen", "team"] == "BUF"
    assert stats.players.loc["Patrick Mahomes", "team"] == "KC"
    assert stats.players.loc["Drake Maye", "team"] == "NE"
    assert "Tyreek Hill" not in stats.players.index
    assert "Some Kicker" not in stats.players.index
    assert stats.ids["Josh Allen"] == "00-0034857"
    assert stats.ids["Tyreek Hill"] == "00-0033040"
    assert "Some Kicker" not in stats.ids


def test_nfl_non_fantasy_markets_need_no_position_for_the_combo_hook():
    """inject_backfilled_odds resolves 18 NFL cells without get_depth: the hook must
    answer None for a non-fantasy market before it looks at the (empty) profile."""
    stats = StatsNFL()
    assert stats.playerProfile.empty
    assert stats._fantasy_combo_spec("targets", "Some Receiver") is None
    assert stats.depth_quoted_markets == frozenset(NFL_FANTASY_RECEPTION_POINTS)
