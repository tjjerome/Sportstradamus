"""NFL ingest regressions: nflverse/FP source breaks, gamelog assembly, lookback windows.

Each test pins a production incident or a leakage rule:

* Opening-week backfill survives nflverse season files that don't exist yet. Prophecize
  crashed on 2026-09-10 (``ftn_charting_2026.parquet``). Inside the publish grace window a
  404 backfills without the missing source; any other HTTP error, or a 404 past the
  window, still raises. A team-week parsed before its game reached FTN or PFR goes back
  through the backfill once that source holds the game.
* nflverse publishes a season's participation file only after it ends; asking for it earlier
  cost the comp profile the season's plays.
* ``_update`` dates a new row by its own gameday (90 of 96 2026 W1-3 team-games had been
  stored at the no-quote default), and a run whose schedule fetch fails (2026-09-07,
  10-27) leaves new rows for the next run instead of crashing the update.
* PFR snap counts label the Bengals' running backs ``HB``; the ``RB``-only filter dropped
  Chase Brown and Samaje Perine from every game after 2024.
* nflverse advanced stats arrive as numeric strings and crashed ``tail(5).mean()``.
* The FP team aggregate pools the legacy numeric and 2026 abbreviation id spaces; an empty
  current season took NFL out of prophecize for four days on 2026-09-15.
* FP ``line_matchups`` holds the target week's realized totals: same-game leakage that
  shipped in six NFL models as ``lm_*`` and was removed in 2026-09.
* ``lookback_windows`` keeps postseason rows out of a regular-season target's prior
  (2026-05-25 research diagnostic: PROE +8.4 pp on W19-22 vs W11-18).
"""

import warnings
from datetime import date, timedelta
from types import SimpleNamespace
from urllib.error import URLError

import numpy as np
import pandas as pd
import pytest
import requests
from nflreadpy.downloader import NflverseDownloader

from sportstradamus.helpers.config import NFL_REGULAR_SEASON_WEEKS
from sportstradamus.stats import (
    StatsNFL,
    base,
    nfl_fp_loader,
    nfl_fp_team_weekly,
    nfl_fp_team_weekly_aggregate,
    nfl_fp_weekly,
    nfl_pbp_agg,
)
from sportstradamus.stats import nfl as nfl_module
from sportstradamus.stats.nfl_comp_profile import compute_fp_asof_features, lookback_windows

TEAM = "SEA"
RECEIVER = "Test Receiver"
NGS_TEXT_COLUMNS = ["player_display_name", "player_position", "team_abbr"]
NGS_NUMERIC_COLUMNS = [
    "week",
    "expected_rush_yards",
    "rush_attempts",
    "completion_percentage_above_expectation",
    "completion_percentage",
    "passer_rating",
    "avg_intended_air_yards",
    "avg_air_yards_differential",
    "avg_time_to_throw",
    "aggressiveness",
    "rush_yards_over_expected",
    "rush_pct_over_expected",
    "avg_yac_above_expectation",
    "avg_separation",
    "avg_cushion",
]


def _pbp() -> pd.DataFrame:
    """One pass and one run per side, so every per-team denominator is non-zero."""
    return pd.DataFrame(
        {
            "game_id": "2026_01_NE_SEA",
            "play_id": [1, 2, 3, 4],
            "week": 1,
            "home_team": "SEA",
            "away_team": "NE",
            "posteam": ["SEA", "SEA", "NE", "NE"],
            "play_type": ["pass", "run", "pass", "run"],
            "desc": "",
            "game_seconds_remaining": [3600, 3500, 3400, 3300],
            "pass": [1, 0, 1, 0],
            "rush": [0, 1, 0, 1],
            "pass_attempt": [1, 0, 1, 0],
            "qb_dropback": [1, 0, 1, 0],
            "complete_pass": [1, 0, 0, 0],
            "qb_hit": 0,
            "sack": 0,
            "down": 1,
            "ydstogo": 10,
            "yardline_100": [60, 15, 55, 8],
            "yards_gained": [12, 4, 0, 3],
            "air_yards": [9, np.nan, 7, np.nan],
            "passing_yards": [12, np.nan, np.nan, np.nan],
            "rushing_yards": [np.nan, 4, np.nan, 3],
            "receiving_yards": [12, np.nan, np.nan, np.nan],
            "first_down_pass": [1, 0, 0, 0],
            "first_down_rush": 0,
            "epa": [0.8, -0.1, -0.5, 0.2],
            "xpass": 0.6,
            "cpoe": [20.0, np.nan, -30.0, np.nan],
            "pass_location": ["middle", None, "left", None],
            "passer_player_id": ["QB1", None, "QB2", None],
            "rusher_player_id": [None, "RB1", None, "RB2"],
            "receiver_player_id": ["WR1", None, "WR2", None],
            "home_score": [0, 0, 7, 7],
            "away_score": 0,
        }
    )


def _served(frame: pd.DataFrame):
    """An nflreadpy loader that hands back ``frame`` whatever it is asked."""
    return lambda *args, **kwargs: SimpleNamespace(to_pandas=frame.copy)


def _ftn(year) -> SimpleNamespace:
    charting = pd.DataFrame(
        {
            "nflverse_game_id": "2026_01_NE_SEA",
            "nflverse_play_id": [1, 3],
            "week": 1,
            "season": 2026,
            "is_qb_out_of_pocket": False,
            "is_throw_away": False,
            "read_thrown": ["1", "2"],
            "n_blitzers": [2, 0],
        }
    )
    return SimpleNamespace(to_pandas=lambda: charting)


def _failed_download(code: int | None):
    """An nflreadpy loader whose request gets HTTP ``code``, or loses its connection at None."""

    def get(url, **kwargs):
        if code is None:
            raise requests.ConnectionError("connection reset")
        response = requests.Response()
        response.status_code, response.url = code, url
        return response

    def load(*args, **kwargs):
        downloader = NflverseDownloader()
        downloader.session.get = get
        return downloader.download("nflverse-data", "stub")

    return load


def _stats(monkeypatch, ftn_fetch, season_age_days: int = 1) -> StatsNFL:
    """StatsNFL mid-backfill whose season opened ``season_age_days`` ago; PFR unpublished."""
    ngs = pd.DataFrame(
        {c: pd.Series(dtype=object) for c in NGS_TEXT_COLUMNS}
        | {c: pd.Series(dtype=float) for c in NGS_NUMERIC_COLUMNS}
    )
    monkeypatch.setattr(nfl_module.nflr, "load_pbp", lambda year: SimpleNamespace(to_pandas=_pbp))
    monkeypatch.setattr(nfl_module.nflr, "load_ftn_charting", ftn_fetch)
    monkeypatch.setattr(nfl_module.nflr, "load_nextgen_stats", _served(ngs))
    monkeypatch.setattr(nfl_module.nflr, "load_pfr_advstats", _failed_download(404))
    s = StatsNFL()
    s.season_start = date.today() - timedelta(days=season_age_days)
    s.ids = {RECEIVER: "WR1"}
    s.gamelog = pd.DataFrame(
        {
            "season": [s.season_start.year],
            "week": [1],
            "player display name": [RECEIVER],
            "snap pct": [1.0],
        }
    )
    return s


def test_backfill_through_unpublished_season_files(monkeypatch):
    for ftn_published in (False, True):
        s = _stats(monkeypatch, _ftn if ftn_published else _failed_download(404))
        season = s.season_start.year

        team = s.parse_pbp(1, TEAM, season)
        player = s.parse_pbp(1, TEAM, season, RECEIVER)

        assert isinstance(team, dict)
        assert isinstance(player, dict)
        assert s.pbp_season == season
        assert s.pfr.empty
        assert team["pressure_per_pass"] == 0
        assert np.isnan(player["drop_rate"])
        assert np.isnan(player["broken_tackles"])
        # The receiver's one target was the first read in the FTN stub; the unpublished
        # defaults mark no read at all.
        assert player["first_read_targets_per_route_run"] == (1.0 if ftn_published else 0.0)


def test_a_gain_of_exactly_the_distance_is_a_first_down(monkeypatch):
    s = _stats(monkeypatch, _ftn)
    # The pass gained the 12 yards it needed, the run one of the four it did.
    plays = _pbp().assign(ydstogo=[12, 4, 10, 10], yards_gained=[12, 1, 0, 3])
    # A two-point try has no distance to gain and no first down.
    plays = pd.concat([plays, plays.iloc[[0]].assign(ydstogo=0, yards_gained=0, first_down_pass=0)])
    monkeypatch.setattr(
        nfl_module.nflr, "load_pbp", lambda year: SimpleNamespace(to_pandas=plays.copy)
    )
    s.ids |= {"Quarterback": "QB1", "Runner": "RB1"}
    s.gamelog = pd.concat(
        [s.gamelog.assign(**{"player display name": name}) for name in s.ids], ignore_index=True
    )

    lines = {name: s.parse_pbp(1, TEAM, s.season_start.year, name) for name in s.ids}

    assert {name: line["passing_first_downs"] for name, line in lines.items()} == {
        RECEIVER: 0,
        "Quarterback": 1,
        "Runner": 0,
    }
    assert {name: line["first_downs"] for name, line in lines.items()} == {
        RECEIVER: 1,
        "Quarterback": 0,
        "Runner": 0,
    }


def test_other_download_failures_still_raise(monkeypatch):
    for code, past_grace in ((503, False), (None, False), (404, True)):
        age = nfl_module.NFLVERSE_PUBLISH_GRACE_DAYS + 1 if past_grace else 1
        s = _stats(monkeypatch, _failed_download(code), age)

        with pytest.raises(ConnectionError):
            s.parse_pbp(1, TEAM, s.season_start.year)


# The weekly PFR stats the pbp parse reads.
_PFR_WEEKLY_STATS = [
    "times_pressured",
    "rushing_broken_tackles",
    "receiving_broken_tackles",
    "rushing_yards_after_contact_avg",
    "receiving_drop_pct",
    "passing_drop_pct",
]


def test_pfr_spells_the_rams_like_the_logs(monkeypatch):
    s = _stats(monkeypatch, _ftn)
    pfr = pd.DataFrame(
        {c: [0.0, 0.0] for c in _PFR_WEEKLY_STATS}
        | {"pfr_player_name": ["Rams QB", "Seahawks QB"], "week": [1, 1]}
        | {"team": ["LA", TEAM], "opponent": [TEAM, "LA"]}
    )
    monkeypatch.setattr(nfl_module.nflr, "load_pfr_advstats", _served(pfr))

    s.parse_pbp(1, TEAM, s.season_start.year)

    assert set(s.pfr["team"]) == set(s.pfr["opponent"]) == {"LAR", TEAM}


# (week, game id, FTN columns zero, PFR columns zero) per SEA team-week of 2026; the
# stubbed sources hold weeks 1, 3, 5, 6 and FTN also week 4.
_WEEKS = [
    (1, "2026_01_NE_SEA", True, True),
    (2, "2026_02_SEA_ARI", True, True),
    (3, "2026_03_SEA_LAR", False, True),
    (4, "2026_04_KC_SEA", False, True),
    (5, "2026_05_SEA_TB", False, False),
    (6, "2026_06_MIA_SEA", True, False),
]
_FTN_HELD = [
    "2026_01_NE_SEA",
    "2026_03_SEA_LAR",
    "2026_04_KC_SEA",
    "2026_05_SEA_TB",
    "2026_06_MIA_SEA",
]
_PFR_HELD = ["2026_01_NE_SEA", "2026_03_SEA_LAR", "2026_05_SEA_TB", "2026_06_MIA_SEA"]
# The team-week columns only FTN charting feeds, those only weekly PFR feeds, and the
# player columns the two sources feed: a week parsed before its game reached one is all zero.
_FTN_TEAM_COLUMNS = [
    "first_read_success_rate",
    "first_read_success_rate_allowed",
    "first_read_epa",
    "first_read_epa_allowed",
    "blitz_rate",
    "epa_per_blitz",
    "epa_allowed_per_blitz",
]
_PFR_TEAM_COLUMNS = ["pressure_per_pass", "pressure_allowed_per_pass"]
_LATE_SOURCE_PLAYER_COLUMNS = [
    "first read targets per route run",
    "first read target share",
    "receiver drops",
    "breakaway yards",
    "broken tackles",
    "drop rate",
]


def test_reopen_sends_back_team_weeks_a_source_published_late(monkeypatch):
    held_last_season = "2025_01_SEA_DEN"
    monkeypatch.setattr(
        nfl_module.nflr,
        "load_ftn_charting",
        _served(pd.DataFrame({"nflverse_game_id": [*_FTN_HELD, held_last_season]})),
    )
    monkeypatch.setattr(
        nfl_module.nflr,
        "load_pfr_advstats",
        _served(pd.DataFrame({"game_id": [*_PFR_HELD, held_last_season]})),
    )
    weeks = [(2026, *w) for w in _WEEKS] + [(2025, 1, held_last_season, True, True)]
    s = StatsNFL()
    s.season_start = date(2026, 9, 10)
    s.teamlog = pd.DataFrame(
        [
            {"season": season, "week": week, "team": TEAM}
            | dict.fromkeys(_FTN_TEAM_COLUMNS, 0.0 if ftn_zero else 0.4)
            | dict.fromkeys(_PFR_TEAM_COLUMNS, 0.0 if pfr_zero else 0.3)
            # Published columns can hold a genuine zero: a defense that never blitzed or pressured.
            | {"blitz_rate": 0.0, "pressure_per_pass": 0.0}
            for season, week, _, ftn_zero, pfr_zero in weeks
        ]
    )
    s.gamelog = pd.DataFrame(
        [
            {"season": season, "week": week, "team": TEAM, "game id": game}
            | dict.fromkeys(_LATE_SOURCE_PLAYER_COLUMNS, 0.0)
            for season, week, game, _, _ in weeks
        ]
    )

    s._reopen_late_source_weeks()

    # Week 1 (both sources), week 3 (PFR) and week 6 (FTN) now hold their game; week 2 is
    # still unpublished, week 4's zero PFR columns still lack their game though FTN holds
    # it, week 5 parsed fine, and 2025 is not this season.
    reopened = {(2026, 1), (2026, 3), (2026, 6)}
    flagged = s.gamelog[_LATE_SOURCE_PLAYER_COLUMNS].isna().all(axis=1)
    assert set(zip(s.gamelog.season[flagged], s.gamelog.week[flagged], strict=True)) == reopened
    assert not s.gamelog.loc[~flagged].isna().any().any()
    kept = set(zip(s.teamlog.season, s.teamlog.week, strict=True))
    assert kept == {(2026, 2), (2026, 4), (2026, 5), (2025, 1)}


def test_backfill_rebuilds_one_team_row_per_season_of_a_shared_week(monkeypatch):
    # A heal over several seasons reopens the same (week, team) in each; keyed on week and
    # team alone, the first season's rebuilt row stood in for every later one.
    s = StatsNFL()
    s.gamelog = pd.DataFrame(
        {"season": [2024, 2025], "week": 5, "team": TEAM, "gameday": ["2024-10-06", "2025-10-05"]}
        | dict.fromkeys(_LATE_SOURCE_PLAYER_COLUMNS, np.nan)
    )
    s.teamlog = pd.DataFrame(columns=["season", "week", "team"])
    monkeypatch.setattr(s, "_backfill_schedule_fields", lambda i, row, sched: None)
    monkeypatch.setattr(s, "_backfill_player_pbp", lambda i, row: None)
    monkeypatch.setattr(s, "parse_pbp", lambda week, team, year: {"blitz_rate": 0.3})

    rebuilt = s._backfill_missing_rows(sched=None)

    assert [(t["season"], t["week"], t["team"]) for t in rebuilt] == [
        (2024, 5, TEAM),
        (2025, 5, TEAM),
    ]


def test_a_backfill_over_two_seasons_reads_each_from_its_own_files_and_leaves_the_season_start(
    monkeypatch,
):
    s = _stats(monkeypatch, _ftn)
    opened, this_season = s.season_start, s.season_start.year
    pfr = pd.DataFrame(
        dict.fromkeys(_PFR_WEEKLY_STATS, 0.0)
        | {"pfr_player_name": "Seahawks QB", "week": 1, "team": TEAM, "opponent": "NE"},
        index=[0],
    )
    asked = []

    def pbp_of(year):
        asked.append(("pbp", year))
        # A season's plays gain a yard more than the season's before.
        plays = _pbp().assign(season=year)
        gained = year - this_season
        return SimpleNamespace(to_pandas=lambda: plays.assign(receiving_yards=12.0 + gained))

    ngs = nfl_module.nflr.load_nextgen_stats(this_season)
    monkeypatch.setattr(nfl_module.nflr, "load_pbp", pbp_of)
    monkeypatch.setattr(
        nfl_module.nflr,
        "load_ftn_charting",
        lambda year: asked.append(("ftn", year)) or _ftn(year),
    )
    monkeypatch.setattr(
        nfl_module.nflr,
        "load_nextgen_stats",
        lambda year, stat_type: asked.append((stat_type, year)) or ngs,
    )
    monkeypatch.setattr(
        nfl_module.nflr,
        "load_pfr_advstats",
        lambda year, stat_type, summary_level: (
            asked.append((stat_type, year)) or SimpleNamespace(to_pandas=pfr.copy)
        ),
    )
    seasons = [this_season - 1, this_season, this_season]
    s.gamelog = pd.DataFrame(
        {
            "season": seasons,
            "week": 1,
            "team": TEAM,
            "opponent": "NE",
            "gameday": [f"{season}-09-13" for season in seasons],
            "player display name": [RECEIVER, RECEIVER, "Second Receiver"],
            "snap pct": 1.0,
            "receiving yards": np.nan,
        }
    )
    s.ids["Second Receiver"] = "WR2"

    teams = s._backfill_missing_rows(sched=None)

    assert s.season_start == opened
    every_file = ("pbp", "ftn", "passing", "receiving", "rushing", "pass", "rush", "rec")
    assert asked == [(file, season) for season in seasons[:2] for file in every_file]
    assert [(team["season"], team["week"], team["team"]) for team in teams] == [
        (this_season - 1, 1, TEAM),
        (this_season, 1, TEAM),
    ]
    assert s.gamelog["longest reception"].tolist() == [11.0, 12.0, 0.0]


def test_only_a_past_seasons_pbp_asks_for_the_participation_file(monkeypatch):
    roster_season = 2026
    asked = []
    # One target and no qualifying passer or rusher: the receiver's cpoe is the whole table.
    frame = pd.DataFrame(
        {
            "play_id": [1],
            "old_game_id": ["2026091000"],
            "passer_player_id": [None],
            "rusher_player_id": [None],
            "play_type": ["pass"],
            "qb_epa": [np.nan],
            "success": [np.nan],
            "receiver_player_id": ["00-1"],
            "cpoe": [4.0],
        }
    )

    participation = frame[["play_id", "old_game_id"]].assign(was_pressure=True)

    def get_current_season(roster=False):
        assert roster
        return roster_season

    monkeypatch.setattr(nfl_pbp_agg.nflr, "get_current_season", get_current_season)
    monkeypatch.setattr(nfl_pbp_agg.nflr, "load_pbp", _served(frame))
    monkeypatch.setattr(
        nfl_pbp_agg.nflr,
        "load_participation",
        lambda year: asked.append(year) or SimpleNamespace(to_pandas=participation.copy),
    )
    monkeypatch.setattr(nfl_pbp_agg.nflr, "load_nextgen_stats", _served(pd.DataFrame({"week": []})))
    monkeypatch.setattr(nfl_pbp_agg, "_load_fp_te_inputs", lambda year: (None, None))

    for season in (roster_season, roster_season - 1):
        aggregates = nfl_pbp_agg.compute_pbp_season_aggregates(season)
        assert aggregates.to_dict() == {"pbp_catch_rate_over_expected": {"00-1": 4.0}}

    assert asked == [roster_season - 1]


def test_a_season_aggregate_download_that_breaks_on_our_side_raises(monkeypatch):
    """Only a failed download reads as no data: a changed column is not a missing season."""
    monkeypatch.setattr(nfl_pbp_agg.nflr, "get_current_season", lambda roster=False: 2026)
    monkeypatch.setattr(nfl_pbp_agg, "_load_fp_te_inputs", lambda year: (None, None))

    def changed_column(*args, **kwargs):
        raise KeyError("season")

    loaders = ("load_pbp", "load_nextgen_stats")
    for code in (404, 503, None):
        for loader in loaders:
            monkeypatch.setattr(nfl_pbp_agg.nflr, loader, _failed_download(code))
        assert nfl_pbp_agg.compute_pbp_season_aggregates(2025).empty

    for broken in loaders:
        for loader in loaders:
            monkeypatch.setattr(nfl_pbp_agg.nflr, loader, _failed_download(503))
        monkeypatch.setattr(nfl_pbp_agg.nflr, broken, changed_column)
        with pytest.raises(KeyError):
            nfl_pbp_agg.compute_pbp_season_aggregates(2025)


# The last finished Sunday and the Thursday before it, dated off today: _update keeps only
# games already played, and re-reads every stored line once the season is 300 days old.
SUNDAY = date.today() - timedelta(days=date.today().isoweekday())
THURSDAY = SUNDAY - timedelta(days=3)
WEEK = 2
MONEYLINE = {THURSDAY: 0.25, SUNDAY: 0.75}
TOTALS = {THURSDAY: 17.5, SUNDAY: 27.5}
# nflverse spells the Rams "LA" in the schedule and the player stats alike; the gamelog
# and the archive know them as "LAR".
PLAYER_TEAM = {"Thu Home": "BUF", "Thu Away": "DET", "Sun Home": "LA", "Sun Away": "KC"}
GAMEDAY = {"BUF": THURSDAY, "DET": THURSDAY, "LAR": SUNDAY, "KC": SUNDAY}
_RAW_COUNTING = [
    "completions",
    "attempts",
    "passing_yards",
    "passing_tds",
    "{interceptions}",
    "{sacks}",
    "sack_fumbles",
    "sack_fumbles_lost",
    "passing_2pt_conversions",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "rushing_fumbles",
    "rushing_fumbles_lost",
    "rushing_2pt_conversions",
    "receptions",
    "targets",
    "receiving_yards",
    "receiving_tds",
    "receiving_fumbles",
    "receiving_fumbles_lost",
    "receiving_2pt_conversions",
    "target_share",
    "air_yards_share",
    "wopr",
]
# nflreadr's own column names, and the ones _fetch_player_stats renames them to.
LOADED_STAT_COLUMNS = [
    c.format(interceptions="passing_interceptions", sacks="sacks_suffered") for c in _RAW_COUNTING
]
FETCHED_STAT_COLUMNS = [
    c.format(interceptions="interceptions", sacks="sacks") for c in _RAW_COUNTING
]


def _player_stats() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": [f"00-000000{i}" for i in range(len(PLAYER_TEAM))],
            "player_display_name": list(PLAYER_TEAM),
            "position_group": "WR",
            "team": list(PLAYER_TEAM.values()),
            "season": THURSDAY.year,
            "week": WEEK,
            "season_type": "REG",
        }
        | dict.fromkeys(LOADED_STAT_COLUMNS, 0.0)
    )


def _snap_counts() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player": list(PLAYER_TEAM),
            "position": "WR",
            "season": THURSDAY.year,
            "week": WEEK,
            "offense_pct": 1.0,
        }
    )


def _schedule(years) -> SimpleNamespace:
    schedule = pd.DataFrame(
        {
            "season": THURSDAY.year,
            "game_id": ["thursday", "sunday"],
            "week": WEEK,
            "gameday": [str(THURSDAY), str(SUNDAY)],
            "home_team": ["BUF", "LA"],
            "away_team": ["DET", "KC"],
        }
    )
    return SimpleNamespace(to_pandas=lambda: schedule)


def _schedule_unreachable(years):
    raise URLError("[Errno -3] Temporary failure in name resolution")


class _LinePerDate:
    """Archive quoting every team on both days, so a stored line names the day it was read under."""

    default_totals = {}

    def get_team_market_map(self, league, market, *, cutoff, dates):
        line = MONEYLINE if market == "Moneyline" else TOTALS
        return {(str(day), team): line[day] for day in line for team in GAMEDAY}


def _stored_games(gamelog: pd.DataFrame) -> dict:
    return {row.team: (row.gameday, row.moneyline, row.totals) for row in gamelog.itertuples()}


def _never_loaded(monkeypatch, tmp_path) -> tuple[StatsNFL, dict]:
    """A ``StatsNFL`` nobody loaded, on the night the Thursday game's two players are out.

    Returns:
        It, and under ``gamelog`` the gamelog its last update wrote.
    """
    monkeypatch.setattr(nfl_module, "LEAGUES_DIR", tmp_path)
    written = {}
    monkeypatch.setattr(base, "archive", _LinePerDate())
    monkeypatch.setattr(
        nfl_module.nflr,
        "load_player_stats",
        lambda: SimpleNamespace(to_pandas=lambda: _player_stats().iloc[:2]),
    )
    monkeypatch.setattr(
        nfl_module.nflr, "load_snap_counts", lambda: SimpleNamespace(to_pandas=_snap_counts)
    )
    monkeypatch.setattr(nfl_module.nflr, "load_schedules", _schedule)
    monkeypatch.setattr(
        nfl_module,
        "write_gamelog",
        lambda league, gamelog, teamlog, players: written.update(gamelog=gamelog),
    )
    stats = StatsNFL()
    stats.season_start = THURSDAY
    monkeypatch.setattr(stats, "_load_player_ids", lambda: None)
    # The week's play-by-play is not out yet.
    monkeypatch.setattr(stats, "parse_pbp", lambda *args: {})
    return stats, written


def test_a_gamelog_never_loaded_takes_its_first_rows_in_the_types_every_later_run_keeps(
    monkeypatch, tmp_path
):
    """``reset_stat_structs`` updates a ``StatsNFL`` it never loaded, whose gamelog is the
    constructor's: no row, every column object. The first rows' numbers stay numbers through
    the update, by no rule of pandas' for an empty frame."""
    stats, written = _never_loaded(monkeypatch, tmp_path)
    joined = []
    monkeypatch.setattr(stats, "_load_player_ids", lambda: joined.append(stats.gamelog.dtypes))
    monkeypatch.setattr(stats, "_late_source_games", lambda season: (set(), set()))
    with warnings.catch_warnings():
        # Every FutureWarning: the frame the update assembles warns, apart from this, of a
        # write to a slice.
        warnings.simplefilter("error", FutureWarning)
        stats._update()
        first, stored = joined[-1], written["gamelog"].dtypes
        monkeypatch.setattr(
            nfl_module.nflr, "load_player_stats", lambda: SimpleNamespace(to_pandas=_player_stats)
        )
        stats._update()

    numbers = first.index[first == "float64"]
    lines = [column.replace("_", " ") for column in FETCHED_STAT_COLUMNS]
    assert {*lines, "snap pct", "moneyline", "totals"} <= set(numbers)
    assert first.drop(numbers).eq("object").all()
    # The rows of a gamelog that holds some join it in the same types, and are stored in them.
    assert joined[-1][numbers].eq("float64").all()
    assert written["gamelog"].dtypes.equals(stored) and len(written["gamelog"]) == 4


def test_new_rows_wait_out_a_run_without_the_schedule_then_take_their_own_gameday(
    monkeypatch, tmp_path
):
    stats, written = _never_loaded(monkeypatch, tmp_path)
    stats._update()
    # The stored Thursday team rows read zero, so the reopen asks FTN and PFR: neither
    # holds a game yet.
    monkeypatch.setattr(stats, "_late_source_games", lambda season: (set(), set()))
    # The Sunday game's players arrive on a run whose schedule fetch fails.
    monkeypatch.setattr(
        nfl_module.nflr, "load_player_stats", lambda: SimpleNamespace(to_pandas=_player_stats)
    )
    monkeypatch.setattr(nfl_module.nflr, "load_schedules", _schedule_unreachable)

    stats._update()

    assert set(written["gamelog"]["team"]) == {"BUF", "DET"}

    monkeypatch.setattr(nfl_module.nflr, "load_schedules", _schedule)

    stats._update()

    assert _stored_games(written["gamelog"]) == {
        team: (str(day), MONEYLINE[day], TOTALS[day]) for team, day in GAMEDAY.items()
    }


def test_an_update_takes_stored_passing_first_downs_from_the_period_store(monkeypatch, tmp_path):
    stats, written = _never_loaded(monkeypatch, tmp_path)
    (tmp_path / "nfl").mkdir()
    thrower, other = _player_stats()["player_id"].iloc[:2]
    pd.DataFrame(
        {
            "season": THURSDAY.year,
            "week": [WEEK, WEEK, WEEK + 1],
            "player id": thrower,
            "passing first downs": [6.0, 5.0, 9.0],
        }
    ).to_parquet(tmp_path / "nfl" / "periodlog.parquet")
    stats._update()
    stats.gamelog["passing first downs"] = 8.0
    monkeypatch.setattr(stats, "_late_source_games", lambda season: (set(), set()))

    stats._update()

    stored = written["gamelog"].set_index("player id")["passing first downs"]
    # Two quarters of 6 and 5 make the game; a player the store does not hold keeps its own count.
    assert stored.to_dict() == {thrower: 11.0, other: 8.0}


def _nflverse_unreachable(*args):
    raise ConnectionError("Failed to download https://github.com/nflverse/nflverse-data: stub")


def _mistaken_call(*args):
    raise TypeError("load() got an unexpected keyword argument")


def test_a_loader_reads_an_unreachable_source_as_no_data_and_nothing_else(monkeypatch, tmp_path):
    monkeypatch.setattr(nfl_module, "LEAGUES_DIR", tmp_path)
    stats = StatsNFL()
    stats.season_start = THURSDAY
    loaders = {
        "load_player_stats": stats._fetch_player_stats,
        "load_snap_counts": stats._fetch_snap_counts,
        "load_schedules": stats.fetch_schedule,
    }
    for source, load in loaders.items():
        monkeypatch.setattr(nfl_module.nflr, source, _nflverse_unreachable)
        assert load().empty, source
        # A mistake of ours is no week without games.
        monkeypatch.setattr(nfl_module.nflr, source, _mistaken_call)
        with pytest.raises(TypeError):
            load()
    # Nor is a stat file that has lost a column the loader reads.
    renamed = _player_stats().drop(columns="passing_interceptions")
    monkeypatch.setattr(
        nfl_module.nflr, "load_player_stats", lambda: SimpleNamespace(to_pandas=lambda: renamed)
    )
    with pytest.raises(KeyError, match="passing_interceptions"):
        stats._fetch_player_stats()
    # The files as nflverse publishes them load as they did.
    monkeypatch.setattr(
        nfl_module.nflr, "load_player_stats", lambda: SimpleNamespace(to_pandas=_player_stats)
    )
    monkeypatch.setattr(
        nfl_module.nflr, "load_snap_counts", lambda: SimpleNamespace(to_pandas=_snap_counts)
    )
    monkeypatch.setattr(nfl_module.nflr, "load_schedules", _schedule)
    assert list(stats._fetch_player_stats().columns) == [
        "player_id",
        "player_display_name",
        "position_group",
        "team",
        "season",
        "week",
        "season_type",
        *FETCHED_STAT_COLUMNS,
    ]
    pd.testing.assert_frame_equal(stats._fetch_snap_counts(), _snap_counts())
    assert stats.fetch_schedule()["game_id"].tolist() == ["thursday", "sunday"]


def test_the_fp_loader_reads_an_unreachable_or_unreadable_source_as_none_and_nothing_else(
    monkeypatch,
):
    aggregates = pd.DataFrame({"pbp_cpoe": [4.0]}, index=pd.Index(["00-1"], name="gsis_id"))
    ids = pd.DataFrame(
        {"name": [RECEIVER], "gsis_id": "00-1", "position": "WR"}
        | {"age": 25.0, "height": 72.0, "weight": 200.0}
    )
    profile = pd.DataFrame({"routes": [30.0]}, index=[RECEIVER])

    def served(compute=lambda *_: aggregates, load_ids=lambda: SimpleNamespace(to_pandas=ids.copy)):
        monkeypatch.setattr(nfl_fp_loader, "compute_pbp_season_aggregates", compute)
        monkeypatch.setattr(nfl_fp_loader.nflr, "load_ff_playerids", load_ids)

    def unreadable(*args):
        raise PermissionError("offenseSnapsExport.csv")

    def changed(*args):
        raise KeyError("gsis_id")

    served()
    assert nfl_fp_loader.load_pbp_named_by_player(2026).to_dict("index") == {
        RECEIVER: {"pbp_cpoe": 4.0}
    }
    assert nfl_fp_loader.join_nfl_players(profile).loc[RECEIVER].to_dict() == {
        "routes": 30.0,
        "age": 25.0,
        "height": 72.0,
        "bmi": 200.0 / 72.0 / 72.0,
    }
    served(load_ids=_failed_download(None))
    assert nfl_fp_loader.load_pbp_named_by_player(2026) is None
    assert nfl_fp_loader.join_nfl_players(profile) is profile
    served(compute=unreadable)
    assert nfl_fp_loader.load_pbp_named_by_player(2026) is None
    # A column one of them has lost is no missing player.
    for broken in ({"compute": changed}, {"load_ids": changed}):
        served(**broken)
        with pytest.raises(KeyError, match="gsis_id"):
            nfl_fp_loader.load_pbp_named_by_player(2026)
    with pytest.raises(KeyError, match="gsis_id"):
        nfl_fp_loader.join_nfl_players(profile)


def test_a_date_reads_as_the_week_of_its_next_game_and_a_failed_schedule_read_as_none(monkeypatch):
    stats = StatsNFL()
    stats.season_start = THURSDAY
    monkeypatch.setattr(nfl_module.nflr, "load_schedules", _nflverse_unreachable)

    with pytest.raises(ConnectionError):
        stats._lookup_season_week(THURSDAY)

    # The next read is of the schedule itself, not of what the failed one left.
    monkeypatch.setattr(nfl_module.nflr, "load_schedules", _schedule)
    for day in (THURSDAY - timedelta(days=30), THURSDAY, SUNDAY, SUNDAY + timedelta(days=200)):
        assert stats._lookup_season_week(day) == (THURSDAY.year, WEEK)


def test_snap_counts_keep_the_hb_label_and_not_fullbacks():
    season, week = 2026, 1
    # Both are RB to nflverse's position_group; only the snap counts tell them apart.
    snap_position = {"Chase Brown": "HB", "Lead Blocker": "FB"}
    nfl_data = pd.DataFrame(
        {
            "player_id": [f"00-000000{i}" for i in range(len(snap_position))],
            "player_display_name": list(snap_position),
            "position_group": "RB",
            "team": "CIN",
            "season": season,
            "week": week,
            "season_type": "REG",
        }
        | dict.fromkeys(FETCHED_STAT_COLUMNS, 1.0)
    )
    sched = pd.DataFrame(
        {
            "game_id": [f"{season}_0{week}_CLE_CIN"],
            "week": week,
            "gameday": f"{season}-09-13",
            "home_team": "CIN",
            "away_team": "CLE",
        }
    )
    snaps = pd.DataFrame(
        {
            "player": list(snap_position),
            "season": season,
            "week": week,
            "position": list(snap_position.values()),
            "offense_pct": 1.0,
        }
    )

    frame = StatsNFL()._assemble_gamelog_frame(nfl_data, sched, snaps)

    assert frame["player display name"].tolist() == ["Chase Brown"]


def test_coerce_numeric_gamelog_converts_numeric_strings_and_keeps_identifiers():
    nfl = StatsNFL()
    nfl.gamelog = pd.DataFrame(
        {
            "player id": ["00-0000001", "00-0000002"],
            "player display name": ["Alpha Back", "Bravo Catch"],
            "position": ["QB", "RB"],
            "team": ["KC", "BUF"],
            "season type": ["REG", "REG"],
            "opponent": ["BUF", "KC"],
            "gameday": ["2024-09-10", "2024-09-11"],
            "game id": ["2024_01_KC_BUF", "2024_01_BUF_KC"],
            "home": [True, False],
            # The numeric-as-string offenders (object dtype on load):
            "snap pct": ["0.8", "0.5"],
            "completion percentage": ["62.5", "70.0"],
            "yards per carry": ["5.6", "0.0"],
            "completion percentage over expected": ["-2.61", "1.40"],
        }
    )

    nfl._coerce_numeric_gamelog()

    for col in (
        "snap pct",
        "completion percentage",
        "yards per carry",
        "completion percentage over expected",
    ):
        assert pd.api.types.is_numeric_dtype(nfl.gamelog[col]), col
    assert nfl.gamelog["completion percentage"].tolist() == [62.5, 70.0]
    assert nfl.gamelog["completion percentage over expected"].tolist() == [-2.61, 1.40]
    for col in (
        "player id",
        "player display name",
        "position",
        "team",
        "season type",
        "opponent",
        "gameday",
        "game id",
    ):
        assert nfl.gamelog[col].dtype == object, col
    assert pd.api.types.is_bool_dtype(nfl.gamelog["home"])


LEGACY_SEASON, CURRENT_SEASON = 2025, 2026
TEAM_IDS = {27: "PIT", 25: "NYJ"}
LEGACY_MAN, DROPBACKS = 10, 100


def _line_matchups(**columns) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"teamTeamId": team_id, "teamAbbreviation": abbr}
            | {name: values[team_id] for name, values in columns.items()}
            for team_id, abbr in TEAM_IDS.items()
        ]
    )


def _serve_fp_snapshots(monkeypatch, windows: dict, line_matchups: pd.DataFrame) -> None:
    """Serve ``windows`` per season as coverage windows; ``line_matchups`` for the legacy one."""

    def load_window_or_empty(season, _start, _end, file_kind):
        if file_kind != "coverage_matrix":
            return pd.DataFrame()
        return windows.get(season, pd.DataFrame()).copy()

    def load_snapshot(season, _week, file_kind):
        if season == LEGACY_SEASON and file_kind == "line_matchups":
            return line_matchups.copy()
        return None

    monkeypatch.setattr(nfl_fp_team_weekly, "load_window_or_empty", load_window_or_empty)
    monkeypatch.setattr(nfl_fp_team_weekly, "load_snapshot", load_snapshot)
    monkeypatch.setattr(nfl_fp_team_weekly, "available_snapshots", lambda _season: [1])
    monkeypatch.setattr(nfl_fp_weekly, "available_snapshots", lambda _season: [])
    monkeypatch.setattr(nfl_fp_team_weekly_aggregate, "_ABBR_MAP_CACHE", {})


def test_an_empty_current_season_does_not_blank_the_legacy_window(monkeypatch):
    """The 2026-09-15 outage: the current season had only empty snapshots."""
    # The legacy stat parquets carry no abbreviation, so that season's map comes from
    # line_matchups.
    legacy = pd.DataFrame(
        [
            {
                "teamTeamId": team_id,
                "teamStatsCoverageSchemeManPassingDropbacksTotal": LEGACY_MAN,
                "teamStatsPassingDropbacksTotal": DROPBACKS,
            }
            for team_id in TEAM_IDS
        ]
    )
    _serve_fp_snapshots(
        monkeypatch, {LEGACY_SEASON: legacy, CURRENT_SEASON: pd.DataFrame()}, _line_matchups()
    )

    team, _defense = nfl_fp_team_weekly_aggregate.load_team_and_defense_features(
        [(LEGACY_SEASON, 11, 18), (CURRENT_SEASON, 1, 1)]
    )

    assert sorted(team.index) == sorted(TEAM_IDS.values())
    for abbr in TEAM_IDS.values():
        assert team.loc[abbr, "off_faced_man_pct"] == pytest.approx(LEGACY_MAN / DROPBACKS)


def test_feature_frames_carry_no_line_matchup_columns(monkeypatch):
    # 2025 week 1's realized rushing attempts: the leak no aggregation could invent.
    line_matchups = _line_matchups(
        teamStatsRushingAttemptsTotal={27: 20, 25: 39}, teamStatsGamesPlayed={27: 1, 25: 1}
    )
    _serve_fp_snapshots(monkeypatch, {}, line_matchups)

    team, defense = nfl_fp_team_weekly_aggregate.load_team_and_defense_features(
        [(LEGACY_SEASON, 1, 2)]
    )

    for frame in (team, defense):
        assert [c for c in frame.columns if c.startswith("lm_")] == []
        assert "teamStatsRushingAttemptsTotal" not in frame.columns


def test_lookback_windows_is_postseason_clean_for_reg_targets():
    cases = {
        # Post-cutoff regular-season target: current season only, ends at W-1.
        (2025, 7): [(2025, 1, 6)],
        # Pre-cutoff target: the prior window clips at 18, so 2024 postseason rows
        # (weeks 19-22) cannot leak into the 2025-W3 prior pool.
        (2025, 3): [(2024, 11, 18), (2025, 1, 2)],
        (2025, 1): [(2024, 11, 18)],
        (2025, 18): [(2025, 1, 17)],
        # Postseason targets see their own season's earlier weeks, postseason included.
        (2025, 19): [(2025, 1, 18)],
        (2025, 22): [(2025, 1, 21)],
    }
    wrong = {
        target: lookback_windows(*target)
        for target, expected in cases.items()
        if lookback_windows(*target) != expected
    }
    assert wrong == {}


def test_lookback_windows_legacy_fallback_caps_at_regular_season() -> None:
    """``target_week is None`` -> legacy per-season full-season aggregates.

    The path ``optimize_comp_weights`` still uses; weeks 19-22 here would shift the comp
    weights toward the playoff-team subset.
    """
    windows = lookback_windows(2025, None)
    assert len(windows) == 4  # prior 3 + current
    assert {season for season, _, _ in windows} == {2022, 2023, 2024, 2025}
    for _, start_week, end_week in windows:
        assert start_week == 1
        assert end_week == NFL_REGULAR_SEASON_WEEKS


def _fp_player_week(season: int, week: int, **stats) -> dict:
    return {
        "playerPlayerId": 7,
        "playerFirstName": "Test",
        "playerLastName": "Receiver",
        "playerPosition": "WR",
        "teamAbbreviation": TEAM,
        "gameSeason": season,
        "gameWeek": week,
    } | stats


def _serve_fp_player_weeks(monkeypatch, kinds: dict[str, pd.DataFrame]) -> None:
    def load_window_or_empty(season, start, end, file_kind):
        rows = kinds.get(file_kind, pd.DataFrame(columns=["gameSeason", "gameWeek"]))
        return rows[rows["gameSeason"].eq(season) & rows["gameWeek"].between(start, end)].copy()

    monkeypatch.setattr(nfl_fp_weekly, "load_window_or_empty", load_window_or_empty)
    monkeypatch.setattr(nfl_fp_team_weekly, "load_window_or_empty", lambda *_: pd.DataFrame())
    monkeypatch.setattr(nfl_fp_team_weekly, "load_snapshot", lambda *_: None)


def test_an_as_of_profile_reads_no_play_or_throw_of_its_own_week(monkeypatch):
    receiver, passer = "Test Receiver", "Test Passer"
    snaps = pd.DataFrame(
        [
            _fp_player_week(2026, 1),
            _fp_player_week(2026, 1, playerPlayerId=8, playerLastName="Passer")
            | {"playerPosition": "QB"},
        ]
    ).assign(playerStatsReceivingRoutesTotal=25)
    _serve_fp_player_weeks(monkeypatch, {"offense_snaps": snaps, "receiving_advanced": snaps})
    plays = pd.DataFrame(
        {"week": [1, 2], "receiver_player_id": "00-1", "cpoe": [4.0, 40.0]}
        | {"passer_player_id": None, "rusher_player_id": None, "play_type": "pass"}
        | {"qb_epa": np.nan, "success": np.nan}
    )
    throws = pd.DataFrame(
        {"week": [0, 1, 2], "player_gsis_id": "00-2"}
        | {"avg_time_to_throw": [3.1, 2.5, 3.7], "avg_intended_air_yards": [9.0, 7.0, 11.0]}
    )
    ids = pd.DataFrame(
        {"name": [receiver, passer], "gsis_id": ["00-1", "00-2"], "position": ["WR", "QB"]}
        | {"age": 25.0, "height": 72.0, "weight": 200.0}
    )
    monkeypatch.setattr(nfl_pbp_agg.nflr, "get_current_season", lambda roster=False: 2026)
    monkeypatch.setattr(nfl_pbp_agg.nflr, "load_pbp", _served(plays))
    monkeypatch.setattr(nfl_pbp_agg.nflr, "load_nextgen_stats", _served(throws))
    monkeypatch.setattr(nfl_pbp_agg.nflr, "load_ff_playerids", _served(ids))

    features = compute_fp_asof_features(2026, 2, snapshot_only=False, player_col="player")

    assert features.loc[receiver, "pbp_catch_rate_over_expected_asof"] == 4.0
    assert features.loc[passer, "pbp_ttt_p75_asof"] == 2.5
    assert features.loc[passer, "pbp_intended_air_yards_asof"] == 7.0


def test_man_and_zone_yards_per_route_are_read_against_the_receivers_own_rate(monkeypatch):
    # 20 yards on 10 man routes, then none on 10 more: 1.0 a man route, where a mean of the
    # games with a catch would read 2.0. Zone pays 60 on 30, so 80 on 50 overall.
    routes = pd.DataFrame(
        [
            _fp_player_week(2025, 1, man_yprr=2.0, man_routes=10, zone_yprr=2.0, zone_routes=15),
            _fp_player_week(2025, 2, man_yprr=0.0, man_routes=10, zone_yprr=2.0, zone_routes=15),
        ]
    ).assign(playerStatsReceivingYardsTotal=[50, 30], playerStatsReceivingRoutesTotal=25)
    snaps = routes.drop(columns=["man_yprr", "zone_yprr"])
    _serve_fp_player_weeks(
        monkeypatch,
        {
            "receiving_man_vs_zone": routes,
            "receiving_advanced": snaps,
            "offense_snaps": snaps,
        },
    )

    features = compute_fp_asof_features(2025, 3, snapshot_only=True, player_col="player").iloc[0]

    assert features["man_yprr_diff_asof"] == pytest.approx(1.0 - 1.6)
    assert features["zone_yprr_diff_asof"] == pytest.approx(2.0 - 1.6)

    # A training row stored with last year's definition reads today's, as of its own week.
    stats = nfl_module.StatsNFL()
    stats.gamelog = pd.DataFrame(
        {
            "gameday": ["2024-09-15", "2025-09-14", "2025-09-21"],
            "season": [2024, 2025, 2025],
            "week": [2, 2, 3],
        }
    )
    stored = pd.DataFrame(
        {
            "Player": ["Test Receiver", "Test Receiver", "Nobody", "Test Receiver"],
            "Date": ["2025-09-21", "2025-09-14", "2025-09-21", "2024-09-15"],
            "Player man_yprr_diff_asof": [0.0, 0.0, 0.0, 0.25],
            "Player age_asof": 24.0,
        },
        index=[5, 3, 8, 9],
    )
    restated = stats.restate_stored_rows(stored)
    # The box holds no 2024 tables, so that season's row stays as it was stored.
    assert restated["Player man_yprr_diff_asof"].to_dict() == pytest.approx(
        {5: -0.6, 3: 0.0, 8: 0, 9: 0.25}
    )
    assert restated.drop(columns="Player man_yprr_diff_asof").equals(
        stored.drop(columns="Player man_yprr_diff_asof")
    )


def test_an_old_training_row_reads_the_weeks_before_its_own_season(monkeypatch):
    games = pd.DataFrame(
        {
            "gameday": ["2021-10-10", "2023-09-07", "2026-09-10"],
            "season": [2021, 2023, 2026],
            "week": [5, 1, 1],
        }
    )
    monkeypatch.setattr(
        nfl_module.nflr,
        "load_schedules",
        lambda seasons: SimpleNamespace(
            to_pandas=lambda: games if seasons is True else games[games["season"].isin(seasons)]
        ),
    )
    read = []
    monkeypatch.setattr(
        nfl_module,
        "compute_fp_asof_features",
        lambda season, week, **_: read.append((season, week)),
    )
    stats = nfl_module.StatsNFL()
    stats.season_start = date(2026, 9, 10)

    stats._join_fp_player_features(date(2021, 10, 10))

    assert read == [(2021, 5)]
