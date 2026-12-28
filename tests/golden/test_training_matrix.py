"""Pins for building the training matrix: ``Stats.get_training_matrix``, ``trim_matrix`` and
the per-gameday profile the matrix loop reads.

``get_training_matrix`` keeps every settleable row of a gameday (an accented name, an
unresolved ``Home``, an MLB player who never batted) and fails loudly on a name or date miss.
``trim_matrix`` reads the line, never the outcome: the line clip applies only to the rows
appended since the last trim (``new_rows``), whose bounds move with the population, and no step
selects rows on ``Result`` (the former 5th-95th percentile band and over/under balancing
deleted stars' big games from the unquoted rows; nfl-ship15-recovery.md §11).

``Stats._begin_profile_market`` must return the normalized date: ``profile_market`` hands it to
``_comp_target_key`` -> ``date.weekday()``, and a raw ``str`` (the cron/inference path can supply
one) crashed there. ``base_profile`` rebuilds the profile frames for a new date with no market's
columns, so it must also forget the market it held: ``StatsMLB.get_depth`` calls it ahead of
``profile_market``, and while the market survived that call every MLB hitter market (and pitches
thrown) read "same market, same date" after its first gameday and left those rows without a
player, pitcher or team-defense profile.
"""

import datetime
import importlib.resources as pkg_resources
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import data
from sportstradamus.helpers import remove_accents
from sportstradamus.stats import StatsNBA, base, game_starts
from sportstradamus.stats.base import Stats
from sportstradamus.stats.mlb import StatsMLB
from sportstradamus.training.data import trim_matrix

LOG_STRINGS = {
    "game": "game",
    "player": "player",
    "date": "date",
    "team": "team",
    "opponent": "opponent",
    "home": "home",
    "usage": "usage",
}


@pytest.fixture(autouse=True)
def no_game_starts(tmp_path, monkeypatch):
    """An empty start store whose schedules list nothing: every row reads at 12:00 UTC."""
    monkeypatch.setattr(game_starts, "LEAGUES_DIR", tmp_path)
    unlisted = dict.fromkeys(
        ("NBA", "NFL", "MLB"), lambda _league, _missing: pd.Series(dtype=object)
    )
    monkeypatch.setattr(game_starts, "_SOURCES", unlisted)


def _training_stats(league: str, gamelog: pd.DataFrame, **hooks) -> SimpleNamespace:
    """A Stats stand-in whose preflight, position and volume hooks do nothing.

    ``hooks`` add what a test varies: ``get_stats`` and ``resolve_player_market_odds``.
    """
    return SimpleNamespace(
        league=league,
        gamelog=gamelog,
        usage_stat="usage",
        log_strings=LOG_STRINGS,
        preflight_training_dependencies=lambda _market: None,
        _market_position_filter=lambda frame, _market: frame,
        _dispatch_volume_stats=lambda _offers, _game_date, _market: None,
        **hooks,
    )


def _resolved_quotes(*, archived: bool):
    """A ``resolve_player_market_odds`` stand-in: every player's quote reads this ``Archived``."""
    return lambda stats, *_: pd.DataFrame({"Archived": archived}, index=stats.index)


def test_training_matrix_skips_gameday_without_reconstructable_stats():
    game_date = date(2024, 9, 8)
    gamelog = pd.DataFrame(
        {
            "game": ["g1"],
            "player": ["Missing Player"],
            "date": [game_date],
            "team": ["AAA"],
            "opponent": ["BBB"],
            "home": [True],
            "usage": [10],
            "market": [3],
        }
    )
    fake = _training_stats(
        "NFL", gamelog, get_stats=lambda _market, _offers, _game_date: pd.DataFrame()
    )

    rebuilt = Stats.get_training_matrix(fake, "market", cutoff_date=date(2024, 1, 1))

    assert rebuilt.empty


def test_training_matrix_keeps_a_player_whose_gamelog_name_has_an_accent():
    """get_stats keys its rows by the short gamelog's accent-free names, as serving does."""
    game_date = date(2024, 9, 8)
    gamelog = pd.DataFrame(
        {
            "game": ["g1", "g1"],
            "player": ["Nikola Jokić", "Plain Name"],
            "date": [game_date, game_date],
            "team": ["AAA", "BBB"],
            "opponent": ["BBB", "AAA"],
            "home": [True, False],
            "usage": [30, 30],
            "market": [25, 10],
        }
    )
    short_log_names = set(gamelog["player"].map(remove_accents))

    def get_stats(_market, offers, _game_date):
        names = [offer["Player"] for offer in offers if offer["Player"] in short_log_names]
        return pd.DataFrame({"Home": [True] * len(names)}, index=names)

    fake = _training_stats(
        "NBA",
        gamelog,
        get_stats=get_stats,
        resolve_player_market_odds=_resolved_quotes(archived=True),
    )

    rebuilt = Stats.get_training_matrix(fake, "market", cutoff_date=date(2024, 1, 1))

    assert rebuilt.set_index("Player")["Result"].to_dict() == {"Nikola Jokic": 25, "Plain Name": 10}


def test_an_append_reads_the_usage_floor_over_the_whole_loaded_window():
    """An unquoted row clears the floor a cold rebuild of the same days would set."""
    built_day = date(2024, 9, 1)
    new_day = date(2024, 9, 8)
    history = pd.DataFrame(
        {
            "game": [f"old{i}" for i in range(10)],
            "player": [f"Starter {i}" for i in range(10)],
            "date": built_day,
            "team": "AAA",
            "opponent": "BBB",
            "home": True,
            "usage": [50 + i for i in range(10)],
            "market": 5,
        }
    )
    appended = pd.DataFrame(
        {
            "game": "new",
            "player": ["Rotation", "Starter", "Deep Bench"],
            "date": new_day,
            "team": ["AAA", "AAA", "BBB"],
            "opponent": ["BBB", "BBB", "AAA"],
            "home": [True, True, False],
            "usage": [30, 55, 20],
            "market": [3, 6, 1],
        }
    )
    fake = _training_stats(
        "NBA",
        pd.concat([history, appended], ignore_index=True),
        get_stats=lambda _market, offers, _game_date: pd.DataFrame(
            {"Home": [True] * len(offers)}, index=[offer["Player"] for offer in offers]
        ),
        resolve_player_market_odds=_resolved_quotes(archived=False),
    )

    appended_rows = Stats.get_training_matrix(fake, "market", cutoff_date=built_day)

    # The new day's own 15th percentile is 23, which keeps "Rotation" (30); the window's
    # thirteen rows put it at 46.
    assert appended_rows["Player"].tolist() == ["Starter"]


def test_an_mlb_quoted_row_needs_a_plate_appearance_or_a_batter_faced():
    """A prop on a player who never batted, or a pitcher who faced no batter, cannot settle."""
    game_date = date(2024, 9, 8)
    gamelog = pd.DataFrame(
        {
            "game": "g1",
            "player": ["Starter", "Pulled Starter", "Pinch Hitter", "Pinch Runner"],
            "date": game_date,
            "team": ["AAA", "BBB", "AAA", "BBB"],
            "opponent": ["BBB", "AAA", "BBB", "AAA"],
            "home": [True, False, True, False],
            "plateAppearances": [0, 0, 1, 0],
            "batters faced": [24, 0, 0, 0],
            "hits": [0, 0, 1, 0],
            "walks allowed": [2, 0, 0, 0],
        }
    )
    fake = _training_stats(
        "MLB",
        gamelog,
        get_stats=lambda _market, offers, _game_date: pd.DataFrame(
            {"Home": [True] * len(offers)}, index=[offer["Player"] for offer in offers]
        ),
        resolve_player_market_odds=_resolved_quotes(archived=True),
    )
    # StatsMLB's hitter usage: get_training_matrix reads log_strings["usage"] for hitter markets.
    fake.log_strings = {**LOG_STRINGS, "usage": "plateAppearances"}

    for market, kept in [("hits", ["Pinch Hitter"]), ("walks allowed", ["Starter"])]:
        rebuilt = Stats.get_training_matrix(fake, market, cutoff_date=date(2024, 1, 1))
        assert rebuilt["Player"].tolist() == kept, market


def test_a_gameday_keeps_its_rows_whatever_its_home_column_holds():
    """One row's unresolved Home once dropped its whole gameday from the matrix."""
    game_date = date(2024, 9, 8)
    gamelog = pd.DataFrame(
        {
            "game": "g1",
            "player": ["Resolved", "Unresolved"],
            "date": game_date,
            "team": ["AAA", "BBB"],
            "opponent": ["BBB", "AAA"],
            "home": [True, False],
            "usage": 30,
            "market": [4, 2],
        }
    )
    fake = _training_stats(
        "NBA",
        gamelog,
        get_stats=lambda _market, offers, _game_date: pd.DataFrame(
            {"Home": [True, 0]}, index=[offer["Player"] for offer in offers]
        ),
        resolve_player_market_odds=_resolved_quotes(archived=True),
    )

    rebuilt = Stats.get_training_matrix(fake, "market", cutoff_date=date(2024, 1, 1))

    assert rebuilt["Player"].tolist() == ["Resolved", "Unresolved"]


def test_a_player_without_a_gamelog_row_that_day_fails_the_build():
    """Offers and the day's gamelog rows share one source, so a miss is a name or date bug."""
    stats = StatsNBA()
    ls = stats.log_strings
    stats.gamelog = pd.DataFrame(
        [
            {
                ls["date"]: "2024-01-05",
                ls["game"]: "0022300500",
                ls["player"]: "Played",
                ls["team"]: "DEN",
                ls["opponent"]: "LAL",
                ls["home"]: True,
                "moneyline": -150.0,
                "totals": 118.0,
            }
        ]
    )
    teams = {"Played": "DEN", "Misnamed": "LAL"}
    opponents = {"Played": "LAL", "Misnamed": "DEN"}

    with pytest.raises(KeyError, match=r"\['Misnamed'\] not in index"):
        stats._game_context(
            pd.DataFrame(index=list(teams)), [], "PTS", date(2024, 1, 5), teams, opponents
        )


# Larger than any synthetic matrix here, so the balancing has no budget and the line clip is
# the only step that can touch a row.
FLOOR = 10_000
# Small enough that the line balancing has budget on a 400-row matrix.
BALANCE_FLOOR = 200
# Unquoted results far above anything the Poisson(3) fixture produces: the stars' big games.
EXTREME_RESULTS = (40.0, 60.0)
# A synthetic line far outside the market's range, which only the line clip may touch.
EXTREME_LINE = 50.0


def _unquoted_heavy_matrix(prefix: str, seed: int, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    result = rng.poisson(3, n).astype(float)
    archived = rng.random(n) < 0.1
    return pd.DataFrame(
        {
            "Player": [f"{prefix}{i}" for i in range(n)],
            "Date": pd.Timestamp("2025-09-01") + pd.to_timedelta(rng.integers(0, 120, n), "D"),
            "Result": result,
            "Line": np.where(rng.random(n) < 0.5, result, result + 0.5),
            "Odds": 0.5,
            "EV": result,
            "Archived": archived,
            "DaysIntoSeason": rng.integers(0, 120, n),
            "MeanYr": rng.uniform(1, 8, n),
            "Player position": rng.integers(1, 4, n),
            "QuoteAuthenticity": np.where(archived, "authentic", "synthetic"),
        }
    )


def _with_extreme_lines(M: pd.DataFrame) -> pd.DataFrame:
    """Give the first two unquoted rows a line the clip must pull back into range."""
    synthetic = M.index[~M["Archived"]][:2]
    M.loc[synthetic, "Line"] = EXTREME_LINE
    return M


def _with_tail_and_pushes(M: pd.DataFrame) -> pd.DataFrame:
    """Append five unquoted rows: two extreme results and three pushes (``Line == Result``)."""
    extra = M.iloc[:5].copy()
    extra["Player"] = [f"T{i}" for i in range(5)]
    extra["Archived"] = False
    extra["QuoteAuthenticity"] = "synthetic"
    extra.loc[extra.index[:2], "Result"] = EXTREME_RESULTS
    extra.loc[extra.index[2:], ["Result", "Line"]] = 3.0
    return pd.concat([M, extra], ignore_index=True)


def test_every_row_survives_below_the_floor_whatever_its_result():
    raw = _with_tail_and_pushes(_unquoted_heavy_matrix("P", seed=3))

    trimmed = trim_matrix(raw, FLOOR, seed=17)

    assert set(trimmed["Player"]) == set(raw["Player"])
    assert set(EXTREME_RESULTS) <= set(trimmed["Result"])


def test_kept_rows_do_not_depend_on_result():
    raw = _unquoted_heavy_matrix("P", seed=3)
    shuffled = raw.assign(Result=raw["Result"].sample(frac=1, random_state=0).to_numpy())

    kept = trim_matrix(raw, BALANCE_FLOOR, seed=17)
    kept_shuffled = trim_matrix(shuffled, BALANCE_FLOOR, seed=17)

    assert len(kept) < len(raw)
    assert kept["Player"].tolist() == kept_shuffled["Player"].tolist()


def test_appended_rows_are_clipped_beside_protected_cached_rows():
    cached = trim_matrix(_unquoted_heavy_matrix("P", seed=3), FLOOR, seed=17)
    fresh = _with_extreme_lines(_unquoted_heavy_matrix("F", seed=5))
    fresh["Date"] += pd.Timedelta(days=200)
    M = pd.concat([cached, fresh], ignore_index=True)
    new_rows = pd.Series([False] * len(cached) + [True] * len(fresh), index=M.index)

    trimmed = trim_matrix(M, FLOOR, seed=17, new_rows=new_rows).set_index("Player")

    pd.testing.assert_series_equal(
        trimmed.loc[cached["Player"], "Line"], cached.set_index("Player")["Line"]
    )
    assert (trimmed.loc[fresh["Player"], "Line"] < EXTREME_LINE).all()


_HITTER_MARKET = "total bases"
_OFFER_KEYS = {"playerName": "Player", "team": "Team", "opponent": "Opponent", "home": "Home"}
# An unprofiled gameday has a share of exactly 0; a profiled one measures about 0.9,
# short of 1 by the players new to the 300-day window.
_MIN_PROFILED_SHARE = 0.5


def _bare_stats() -> Stats:
    """A Stats instance with only the attrs ``_begin_profile_market`` touches."""
    obj = Stats.__new__(Stats)
    obj.profiled_market = None
    obj.profile_latest_date = None
    obj.base_profile = lambda _date: None
    return obj


def test_begin_profile_market_normalizes_str_date() -> None:
    obj = _bare_stats()
    result = obj._begin_profile_market("PTS", "2024-01-15")
    assert isinstance(result, datetime.date)
    assert result == datetime.date(2024, 1, 15)
    # weekday() is what the comp path calls; a str would have raised.
    assert result.weekday() == 0


def _profiled_stats() -> Stats:
    """A Stats instance whose ``base_profile`` builds nothing, holding "hits" for 2024-06-01."""
    obj = Stats.__new__(Stats)
    obj.profiled_market = "hits"
    obj.profile_latest_date = datetime.date(2024, 6, 1)
    obj.positions = []
    obj.window_short_logs = lambda _date: None
    obj._profile_stat_types = lambda: ([], [])
    obj._build_player_profile_stats = lambda _stat_types, _date: pd.DataFrame()
    obj._build_team_defense_profile = lambda _stat_types, _date: None
    return obj


def test_a_rebuilt_base_profile_forgets_the_market_it_held() -> None:
    obj = _profiled_stats()

    obj.base_profile(datetime.date(2024, 6, 2))

    assert obj._begin_profile_market("hits", datetime.date(2024, 6, 2)) == datetime.date(2024, 6, 2)


def test_a_profile_asked_for_with_no_date_reads_the_day_of_the_call(monkeypatch) -> None:
    """A run alive past midnight profiles the new day, not the day its modules were imported."""
    tomorrow = datetime.date.today() + datetime.timedelta(days=1)

    class _Tomorrow(datetime.datetime):
        @classmethod
        def today(cls):
            return cls.combine(tomorrow, datetime.time())

    monkeypatch.setattr(base, "datetime", _Tomorrow)
    obj = _profiled_stats()

    obj.base_profile()

    assert obj.profile_latest_date == tomorrow


class _NoArchive:
    """Fails the test if the walk reads the odds archive: golden tests stay off DuckDB."""

    def __getattr__(self, name):
        raise AssertionError(f"archive.{name} read")


@pytest.mark.slow
@pytest.mark.skipif(
    not (pkg_resources.files(data) / "leagues" / "mlb" / "gamelog.parquet").is_file(),
    reason="MLB gamelog bundle is gitignored; absent in CI",
)
def test_mlb_hitter_market_is_profiled_on_every_gameday_of_a_matrix_build(monkeypatch) -> None:
    """The matrix builder's per-gameday order, on the last two real gamedays.

    For a hitter market ``_dispatch_volume_stats`` resolves lineup slots through
    ``get_depth``, which rebuilds the base profile for the day, and ``get_stats`` then
    profiles the market.
    """
    stats = StatsMLB()
    stats.load()
    monkeypatch.setattr(base, "archive", _NoArchive())
    gamelog = stats.gamelog.assign(day=pd.to_datetime(stats.gamelog["gameDate"]).dt.date)
    # A game logged today would take get_depth's upcoming-lineup branch.
    past_days = sorted(day for day in gamelog["day"].unique() if day < datetime.date.today())

    shares = {}
    for day in past_days[-2:]:
        rows = gamelog[gamelog["day"] == day].drop_duplicates("playerName")
        game = rows[rows["gameId"] == rows.groupby("gameId").size().idxmax()]
        offers = game.rename(columns=_OFFER_KEYS)[list(_OFFER_KEYS.values())].to_dict("records")
        stats._dispatch_volume_stats(offers, day, _HITTER_MARKET)
        frame = stats.get_stats(_HITTER_MARKET, offers, day)
        shares[day] = (frame["Player z"] != 0).mean()

    assert min(shares.values()) > _MIN_PROFILED_SHARE, shares
