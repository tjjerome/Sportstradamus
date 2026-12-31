"""The simulation's nightly health: its replay of finished games, its checks, its record of failed
steps and the dashboard panel that shows them."""

import base64
import importlib
import json
import logging
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from sportstradamus import simulation
from sportstradamus.dashboard import theme
from sportstradamus.simulation import failures, health, inputs, monitor, report, validate
from sportstradamus.simulation.drift import drift
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.plumbing import Facts, plumbing
from tests.golden.simulation_world import EARLY, HOUR, LATE, World

# The last game date of a night's window: it runs 42 days, to here.
END = pd.Timestamp("2026-12-08")
# The night's check, 2:30 in Chicago on the day after ``END``.
NOW = pd.Timestamp("2026-12-09 08:30")
DAY = pd.Timedelta(days=1)
KNOWN = ("Questionable", "Doubtful", "Out")


def days(count: int, last: pd.Timestamp = END) -> list[str]:
    """``count`` dates, a day apart, the last of them ``last``."""
    return [f"{last - back * DAY:%Y-%m-%d}" for back in reversed(range(count))]


def posted(
    dates: list[str],
    per_day: int = 10,
    over: float = 0.5,
    chance: float = 0.5,
    inside: float = 0.8,
    market: str = "targets",
) -> pd.DataFrame:
    """Posted lines: ``per_day`` a date, ``over`` of them gone over, priced at ``chance`` over,
    ``inside`` of their results in the middle of the simulation."""
    rank = np.tile(np.arange(per_day), len(dates))
    day = np.repeat(dates, per_day)
    return pd.DataFrame(
        {
            "game_id": day,
            "Date": day,
            "market": market,
            "Line": 4.5,
            "Result": np.where(rank < round(over * per_day), 6.0, 3.0),
            "P": chance,
            "Odds": 0.5,
            "EV": 5.0,
            "SUM_CDF": np.where(rank < round(inside * per_day), 0.5, 0.97),
            "SUM_PMF": 0.0,
        }
    )


def frames(**held) -> dict[str, pd.DataFrame]:
    """Replay frames, each empty but those given."""
    return {name: held.get(name, pd.DataFrame()) for name in monitor.FRAMES}


def judged(rows: pd.DataFrame, check: str, scope: str = "") -> pd.Series:
    (row,) = rows[(rows["check"] == check) & (rows["scope"] == scope)].to_dict("records")
    return pd.Series(row)


def test_a_bias_past_its_limit_in_two_windows_a_week_apart_is_a_developers():
    rows = drift(frames(posted=posted(days(49), over=0.4)), END)

    row = judged(rows, "posted bias", "targets")
    assert row["family"] == "drift" and row["status"] == "developer"
    # The simulation called a coin flip what went over 4 times in 10, over 42 days' lines.
    assert row["value"] == pytest.approx(0.1) and row["n"] == 420
    assert row["limit"] == 0.04 and row["z"] > 3
    assert "targets" in row["detail"]


def scheduled(date: str, number: int = 0) -> Game:
    return Game("NFL", f"{date} {number}", pd.Timestamp(date), 2026, "AWY", "HOM")


GAMES = [scheduled("2026-11-29"), scheduled("2026-12-06"), scheduled("2026-12-13")]
PLAYED = [game.game_id for game in GAMES[:2]]


def stored(games: list[str], weather: list[bool]) -> pd.DataFrame:
    dates = pd.to_datetime([game.split()[0] for game in games])
    return pd.DataFrame({"game_id": games, "game_date": dates, "weather": weather})


def replay_log(games: list[str], lines: int = 10, priced: int = 9) -> dict[str, pd.DataFrame]:
    """Replays of ``games``: ``lines`` posted lines each, ``priced`` of them priced."""
    dates = [game.split()[0] for game in games]
    log = pd.DataFrame({"game_id": games, "Date": dates, "posted_lines": lines, "replayed_at": NOW})
    rows = pd.DataFrame(
        {"game_id": np.repeat(games, priced), "Date": np.repeat(dates, priced)}
    ).assign(P=0.5, replayed_at=NOW)
    return frames(games=log, posted=rows)


def refits(*bounds: tuple[str, str, list[bool]]) -> pd.DataFrame:
    """The settings record: per setting and group, whether each refit left it at a range end."""
    rows = [
        (NOW - (len(held) - at) * 7 * DAY, "NFL", setting, group, 0.5, bound)
        for setting, group, held in bounds
        for at, bound in enumerate(held)
    ]
    columns = ["time", "league", "setting", "group", "value", "at_bound"]
    return pd.DataFrame(rows[::-1], columns=columns)


# A night on which nothing is wrong.
SOUND = Facts(
    now=NOW,
    failures=pd.DataFrame(columns=failures.COLUMNS).astype({"time": "datetime64[ns]"}),
    table={"layout": 1, "fitted_at": "2026-12-02T08:00:00", "through": "2026-11-30"},
    games=GAMES,
    stored=stored(PLAYED, [True, True]),
    given_up=set(),
    offers=pd.DataFrame({"Sim Prob": [0.5] * 32 + [np.nan] * 8}),
    statuses=pd.Series(["Questionable", "Out"]),
    known=KNOWN,
    replays=replay_log(PLAYED),
    fits=refits(("home_edge", "", [False, False]), ("prior", "WR", [True, True])),
)


def failed(*failures_ago: tuple[str, str, float]) -> pd.DataFrame:
    """Failures of each step with a kind, so many hours before the check."""
    rows = [(NOW - hours * HOUR, "NFL", step, kind, "boom") for step, kind, hours in failures_ago]
    return pd.DataFrame(rows, columns=failures.COLUMNS)


def found(**changed) -> pd.DataFrame:
    return plumbing(replace(SOUND, **changed))


def test_a_sound_night_finds_nothing_wrong():
    rows = plumbing(SOUND)

    assert set(rows["status"]) == {"ok"}
    assert (rows["family"] == "plumbing").all() and rows["detail"].str.len().gt(0).all()
    assert rows["check"].tolist() == [
        "failures",
        "table age",
        "period store",
        "offers priced",
        "injury statuses",
        "games not replayed",
        "posted lines unpriced",
        "weather history",
        "settings at a range end",
    ]


def test_a_failed_step_is_a_watch_and_a_persisting_one_or_a_refused_refit_a_developers(subtests):
    for case, recorded, statuses in (
        # Older than the 36 hours looked back.
        ("too-old", [("fill_league", "KeyError", 37)], {"": "ok"}),
        ("once", [("fill_league", "KeyError", 30)], {"fill_league": "watch"}),
        # A step that failed one night and the night before it.
        (
            "two-nights",
            [("fill_league", "KeyError", 2), ("fill_league", "OSError", 26)],
            {"fill_league": "developer"},
        ),
        # Twice in one night, or two steps once each.
        (
            "twice-a-night",
            [("fill_league", "KeyError", 2), ("fill_league", "KeyError", 3)],
            {"fill_league": "watch"},
        ),
        (
            "two-steps",
            [("fill_league", "KeyError", 2), ("prewarm_league", "KeyError", 26)],
            {"fill_league": "watch", "prewarm_league": "watch"},
        ),
        # A refit that refused its own table needs someone at once.
        ("refused-refit", [("refit_if_due", "RefitRefused", 20)], {"refit_if_due": "developer"}),
        # A step run after the night's clock is read: last night's is under a day old.
        (
            "two-nights-after-the-clock",
            [("replay_league", "KeyError", -0.2), ("replay_league", "KeyError", 23.8)],
            {"replay_league": "developer"},
        ),
        # Every scoring run of one day alone.
        (
            "one-days-scoring-runs",
            [("stamp_league", "KeyError", hours) for hours in (6, 12, 18)],
            {"stamp_league": "watch"},
        ),
    ):
        with subtests.test(case=case):
            rows = found(failures=failed(*recorded)).query("check == 'failures'")

            assert dict(zip(rows["scope"], rows["status"], strict=True)) == statuses


def test_current_offers_without_a_sim_prob_are_a_watch(subtests):
    for case, priced, offers, status in (
        ("too-few", 19, 19, "waiting"),
        ("half", 10, 20, "ok"),
        ("under-half", 9, 20, "watch"),
        ("a-tenth", 2, 20, "watch"),
        ("under-a-tenth", 1, 20, "developer"),
    ):
        with subtests.test(case=case):
            held = pd.DataFrame({"Sim Prob": [0.5] * priced + [np.nan] * (offers - priced)})

            row = judged(found(offers=held), "offers priced")

            assert row["status"] == status and row["n"] == offers


@pytest.mark.parametrize(
    ("games", "weather", "status"),
    [
        (["2026-11-15 0", "2026-12-06 0"], [True, False], "ok"),
        (["2026-11-14 0", "2026-12-06 0"], [True, False], "watch"),
        (["2026-12-06 0"], [False], "watch"),
        ([], [], "waiting"),
    ],
    ids=["three-weeks", "over", "none-held", "nothing-stored"],
)
def test_a_weather_history_far_behind_the_period_store_is_a_watch(games, weather, status):
    row = judged(found(stored=stored(games, weather)), "weather history")

    assert row["status"] == status


def test_games_the_store_gave_up_on_matter_only_once_they_are_many(subtests):
    # Two games a day over the twelve days before the check.
    season = [
        scheduled(f"{NOW - day * DAY:%Y-%m-%d}", number)
        for day in range(1, 13)
        for number in (0, 1)
    ]
    ids = [game.game_id for game in season]
    for case, held, given_up, status, n in (
        # Four of 24, the oldest twelve days over: each would read as missing for good.
        ("a-few", ids[:20], ids[20:], "ok", 0),
        ("one-still-asked-for", ids[:20], ids[20:23], "developer", 1),
        ("stored-in-the-end", ids, ids[:12], "ok", 0),
        ("the-parse-broke", ids[6:], ids[:6], "developer", 6),
    ):
        with subtests.test(case=case):
            rows = found(
                games=season, stored=stored(held, [True] * len(held)), given_up={*given_up}
            )

            row = judged(rows, "period store")
            assert (row["status"], row["n"]) == (status, n)


def test_a_setting_that_came_to_rest_at_an_end_of_its_range_is_flagged_as_it_stays():
    held = refits(
        ("home_edge", "", [False, True]),
        ("book_weight", "", [False, True, True, True]),
        ("prior", "WR", [True, True, True]),
        ("prior", "RB", [True, False]),
        ("half_life", "team", [False, True, True]),
    )

    rows = found(fits=held).query("check == 'settings at a range end'")

    assert dict(zip(rows["scope"], rows["status"], strict=True)) == {
        "book_weight": "developer",
        "half_life team": "watch",
        "home_edge": "watch",
    }
    assert judged(rows, "settings at a range end", "book_weight")["value"] == 3
    unrecorded = found(fits=held.iloc[:0])
    assert judged(unrecorded, "settings at a range end")["status"] == "waiting"


@pytest.fixture
def season(tmp_path, monkeypatch):
    """The made-up league with a table, a store, current offers and a report, files on
    ``tmp_path``."""
    world = World()
    world.held_fit = lambda: dict(SOUND.table)
    held = pd.DataFrame(
        {"game_id": ["early", "late"], "game_date": [EARLY.date, LATE.date], "weather": True}
    )
    world.stored_games = lambda: held
    world.KNOWN_STATUSES = KNOWN

    def played(league, game, players):
        box = np.tile([50.0, 12.0], (len(players), 1))
        return validate.Past(
            box=box,
            first_box=box // 2,
            score=np.array([17.0, 24.0]),
            first_score=np.array([7.0, 10.0]),
            appeared=np.ones(len(players), dtype=bool),
            book=None,
            home_win=np.nan,
            offers=pd.DataFrame(),
        )

    rates = {"yards per carry": (("rushing yards",), ("carries",))}
    monkeypatch.setattr(simulation, "LEAGUES", {"NFL": world})
    monkeypatch.setattr(report, "WALKS", {"NFL": SimpleNamespace(played=played, TEAM_RATES=rates)})
    monkeypatch.setattr(monitor, "SIM_REPLAY_DIR", tmp_path / "sim_replay")
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    monkeypatch.setattr(health, "SIM_HEALTH_PATH", tmp_path / "sim_health.parquet")
    monkeypatch.setattr(health, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(health, "CURRENT_OFFERS_PATH", tmp_path / "current_offers.parquet")
    monkeypatch.setattr(inputs, "INJURY_CAPTURE_DIR", tmp_path / "injuries")
    offers = pd.DataFrame(
        {
            "League": ["NFL"] * 22 + ["NBA", "NFL", "NFL"],
            "Date": ["2026-12-13"] * 22 + ["2026-12-13", "2026-12-08", "2026-12-13"],
            "Market Level": ["player"] * 24 + ["team"],
            "Sim Prob": [np.nan] * 21 + [0.5] + [0.5] * 3,
        }
    )
    offers.to_parquet(tmp_path / "current_offers.parquet")
    return world


def test_a_nights_check_keeps_its_rows_and_names_what_needs_looking_at(season):
    history = pd.DataFrame(
        columns=["League", "Date", "Team", "Player", "Market", "Market Level", "Line", "Bet",
                 "Book Prob", "Alt Line", "Actual", "Scored At"]
    ).astype({"Player": str, "Scored At": "datetime64[ns]"})  # fmt: skip
    monitor.replay_finished({"NFL": season.stats()}, history, season, NOW)

    line = health.check({"NFL": season.stats()}, NOW)

    rows = pd.read_parquet(health.SIM_HEALTH_PATH)
    assert rows.columns.tolist() == [
        "checked_at", "league", "family", "check", "scope", "value", "limit", "z", "n", "status",
        "detail",
    ]  # fmt: skip
    assert (rows["checked_at"] == NOW).all() and (rows["league"] == "NFL").all()
    assert set(rows["family"]) == {"drift", "plumbing"}
    assert rows.query("check == 'team rate'")["scope"].tolist() == ["yards per carry"]
    # Of 22 offers of games from today on, one carries a Sim Prob; the made-up league has no
    # injury report captured and has recorded no refit.
    assert judged(rows, "offers priced")[["value", "n"]].tolist() == [pytest.approx(1 / 22), 22]
    assert line.startswith("Simulation health: NFL developer: offers priced")
    assert "watch" not in line

    later = health.check({"NFL": season.stats()}, NOW + DAY)
    assert pd.read_parquet(health.SIM_HEALTH_PATH)["checked_at"].nunique() == 2
    assert later.startswith("Simulation health: NFL")


def test_a_league_whose_check_fails_is_recorded_and_costs_the_night_nothing(season, monkeypatch):
    monkeypatch.setattr(season, "stored_games", lambda: pd.DataFrame(columns=["game_id"]))

    line = health.check({"NFL": season.stats()}, NOW)

    assert line == "Simulation health: NFL could not be checked"
    assert failures.recorded()["step"].tolist() == ["check_league"]
    assert health.check({}, NOW) == "Simulation health: no simulated league loaded"


def test_a_clean_night_is_said_to_be_ok(season, monkeypatch):
    monkeypatch.setattr(health, "drift", lambda frames, end: pd.DataFrame(columns=health.ROW))
    monkeypatch.setattr(health, "plumbing", lambda facts: pd.DataFrame(columns=health.ROW))

    assert health.check({"NFL": season.stats()}, NOW) == "Simulation health: NFL ok"


# A night's reflect, 2:20 in Chicago, once both made-up games are over.
REPLAY_NOW = pd.Timestamp("2026-12-09 08:20")
# Fitted a few days before the early game, on games through it.
TABLE = {"layout": 1, "fitted_at": "2026-12-02T08:00:00", "through": "2026-12-06"}
HISTORY_COLUMNS = [
    "League",
    "Date",
    "Team",
    "Player",
    "Market",
    "Market Level",
    "Line",
    "Bet",
    "Book Prob",
    "Alt Line",
    "Actual",
    "Scored At",
]


def line(player: str, team: str, value: float, **fields) -> dict:
    """A settled history row of the early game, scored two hours before it started."""
    row = {
        "League": "NFL",
        "Date": "2026-12-06",
        "Team": team,
        "Player": player,
        "Market": "rushing yards",
        "Market Level": "player",
        "Line": value,
        "Bet": "Over",
        "Book Prob": 0.5,
        "Alt Line": False,
        "Actual": 50.0,
        "Scored At": "2026-12-06 15:00",
    }
    return row | fields


def history(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    return frame.assign(**{"Scored At": pd.to_datetime(frame["Scored At"])})


HISTORY = history(
    [
        # The last run before the start scored this one: the book had the over at .55.
        line("away back", "AWY", 55.5, **{"Book Prob": 0.55}),
        # An earlier run's line, a later one's, and an alternate line.
        line("away back", "AWY", 50.5, **{"Scored At": "2026-12-06 12:00"}),
        line("away back", "AWY", 60.5, **{"Scored At": "2026-12-06 18:00"}),
        line("away back", "AWY", 70.5, **{"Alt Line": True, "Scored At": "2026-12-06 16:00"}),
        # Two players' legs and a team's line.
        line("away back + home back", "AWY", 99.5),
        line("away back vs. home back", "AWY", 0.5),
        line("AWY", "AWY", 20.5, Market="points", **{"Market Level": "team"}),
        # The book had the under at .6, and a row from before the lines carried a flag.
        line("home back", "HOM", 12.5, Market="carries", Bet="Under", **{"Book Prob": 0.6}),
        line(
            "home catcher",
            "HOM",
            4.5,
            Market="carries",
            **{"Book Prob": np.nan, "Alt Line": np.nan},
        ),
        # Never settled; naming a player the replay did not list; in a market no box forms.
        line("home catcher", "HOM", 30.5, Actual=np.nan),
        line("nobody listed", "HOM", 10.5),
        line("home back", "HOM", 25.5, Market="longest rush"),
        # Another team's, another day's and another league's.
        line("far back", "FAR", 40.5),
        line("away back", "AWY", 40.5, Date="2026-12-05"),
        line("away back", "AWY", 45.5, League="NBA"),
        line("far back", "FAR", 40.5, Date="2026-12-07", **{"Scored At": "2026-12-07 10:00"}),
    ]
)


@pytest.fixture
def night(tmp_path, monkeypatch):
    """The made-up league on a night's replay, its store holding both games.

    Returns:
        The league; ``table`` is its held table's fit, ``unstored`` the games its store lacks,
        ``broken`` those whose box cannot be read, and ``clock`` the seconds replays took, at
        ``seconds`` a box read.
    """
    world = World()
    world.table, world.unstored, world.broken = dict(TABLE), set(), set()
    world.clock, world.seconds = 0.0, 0.0
    world.held_fit = lambda: dict(world.table)

    def played(league, game, players):
        world.clock += world.seconds
        if game.game_id in world.broken:
            raise KeyError("no box")
        if game.game_id in world.unstored:
            return None
        box = np.tile([50.0, 12.0], (len(players), 1))
        return validate.Past(
            box=box,
            first_box=box // 2,
            score=np.array([17.0, 24.0]),
            first_score=np.array([7.0, 10.0]),
            appeared=np.ones(len(players), dtype=bool),
            book=None,
            home_win=np.nan,
            offers=pd.DataFrame(),
        )

    monkeypatch.setattr(simulation, "LEAGUES", {"NFL": world})
    monkeypatch.setitem(simulation.BOARD_TEAMS, "NFL", {"HM": "HOM"})
    monkeypatch.setattr(report, "WALKS", {"NFL": SimpleNamespace(played=played)})
    monkeypatch.setattr(monitor, "SIM_REPLAY_DIR", tmp_path / "sim_replay")
    monkeypatch.setattr(monitor, "perf_counter", lambda: world.clock)
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    return world


def replay(world: World, rows: pd.DataFrame = HISTORY, now: pd.Timestamp = REPLAY_NOW) -> None:
    monitor.replay_finished({"NFL": world.stats()}, rows, world, now)


def kept(name: str) -> pd.DataFrame:
    return pd.read_parquet(monitor.SIM_REPLAY_DIR / f"{name}.parquet")


def logged() -> list[str]:
    return sorted(kept("games")["game_id"].unique())


def test_a_finished_game_is_replayed_as_a_run_at_its_start_could_know_it(night):
    night.quote(EARLY, "AWY", 30.0, pd.Timestamp("2026-12-06 19:00"))

    replay(night)

    # Newest first, each as of its date, read at 17:00 UTC where the schedule gives no hour.
    assert night.days == [LATE.date, EARLY.date]
    assert night.built == [("late", LATE.date + 17 * HOUR), ("early", EARLY.date + 17 * HOUR)]
    games = kept("games").set_index(["game_id", "side"])
    # A quote taken while the game is played counts for nothing.
    assert games.loc["early", "book"].tolist() == [20.0, 24.0]
    assert games.loc["late", "book"].tolist() == [21.0, 23.0]
    assert (games["league"] == "NFL").all() and (games["layout"] == 1).all()
    assert (games["fitted_at"] == pd.Timestamp(TABLE["fitted_at"])).all()
    assert (games["replayed_at"] == REPLAY_NOW).all()
    # The table's fit read the early game and not the late one.
    assert games.loc["early", "in_sample"].all() and not games.loc["late", "in_sample"].any()
    teams = kept("teams")
    assert set(teams["stat"]) == {"rushing yards", "carries"}
    assert len(teams) == 2 * 2 * 2 and (teams["replayed_at"] == REPLAY_NOW).all()
    assert set(kept("lines")["run"]) == {"own", "book"}
    assert not (monitor.SIM_REPLAY_DIR / "players.parquet").exists()
    # Pair reads are a fit's history: only a game the table had not read keeps any.
    assert not monitor.pair_file(EARLY).exists() and monitor.pair_file(LATE).exists()


def test_a_game_the_table_had_not_read_keeps_its_pair_reads_once(night):
    """Each two posted lines on two players are read together off the simulated games, at
    the game's first replay and never again: teammates who share a score land together more
    often than their own chances say, opponents as often."""
    night.table["through"] = "2026-12-05"
    rows = history(
        [
            line("away back", "AWY", 66.5),
            line("home back", "HOM", 6.5, Market="carries"),
            line("home catcher", "HOM", 6.5, Market="carries"),
        ]
    )

    replay(night, rows)

    pairs = pd.read_parquet(monitor.pair_file(EARLY))
    assert len(pairs) == 3 and not pairs["in_sample"].any()
    assert (pairs["effective"] > 1000).all()
    excess = pairs["sim_both"] - pairs["sim_a"] * pairs["sim_b"]
    mates = pairs["teammates"]
    assert set(pairs.loc[mates, ["player_a", "player_b"]].iloc[0]) == {"home back", "home catcher"}
    assert excess[mates].item() > 0.05 and excess[~mates].abs().max() < 0.02

    # A new layout replays the game on a table that has since read it.
    night.table.update(layout=2, through="2026-12-08")
    replay(night, rows, now=REPLAY_NOW + DAY)

    assert set(kept("games")["layout"]) == {1, 2}
    assert pd.read_parquet(monitor.pair_file(EARLY))["replayed_at"].eq(REPLAY_NOW).all()


def test_a_game_waits_for_its_posted_lines_to_be_graded(night):
    # The night the early game's box is stored, the gamelog has not yet graded its lines.
    ungraded = HISTORY.assign(Actual=HISTORY["Actual"].where(HISTORY["Date"] != "2026-12-06"))

    replay(night, ungraded)
    assert logged() == ["late"]
    assert [game for game, _ in night.built] == ["late"]

    replay(night, now=REPLAY_NOW + DAY)

    assert logged() == ["early", "late"]
    early = kept("games").query("game_id == 'early'")
    assert early["posted_lines"].tolist() == [4, 4]
    assert early["replayed_at"].eq(REPLAY_NOW + DAY).all()


def test_a_frame_without_a_row_leaves_a_replay_files_column_types_alone(night):
    """A file's stamps are read back in the unit parquet keeps (``fitted_at`` to the
    millisecond), and a replay's new rows carry the unit of the table's own (the second). A
    frame with no row, the file's with its one game taken out or a game's with no line
    posted, has no say in the types of the file written."""
    night.unstored = {"late"}
    # Three nights, each as ``reflect`` reads its clock.
    nights = [(REPLAY_NOW + number * DAY).as_unit("us") for number in range(3)]
    early_only = HISTORY[HISTORY["Date"] != f"{LATE.date:%Y-%m-%d}"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        replay(night, early_only[early_only["Team"] == "FAR"], nights[0])
        before = {name: kept(name) for name in ("lines", "teams", "games")}

        # The one game the files hold is replayed again, now that its lines are graded.
        replay(night, early_only, nights[1])

        assert kept("games")["replayed_at"].eq(nights[1]).all()
        for name, held in before.items():
            assert kept(name).dtypes.equals(held.dtypes), name
        posted = kept("posted")
        assert len(posted) == 3

        # The late game, which no run posted a line of, joins the early game's.
        night.unstored = set()
        replay(night, early_only, nights[2])

    assert failures.recorded().empty and logged() == ["early", "late"]
    pd.testing.assert_frame_equal(kept("posted"), posted)


def test_a_night_stops_at_its_budget_and_the_next_takes_up_what_was_left(night):
    night.seconds = monitor.HEALTH_BUDGET_S + 1

    replay(night)
    assert logged() == ["late"]
    replay(night, now=REPLAY_NOW + DAY)

    assert logged() == ["early", "late"]


def test_a_broken_game_costs_no_other_and_a_broken_league_nothing(night):
    night.broken = {"late"}
    replay(night)
    assert logged() == ["early"]
    # A history without a column the replay reads.
    replay(night, HISTORY.drop(columns="Alt Line"), REPLAY_NOW + DAY)

    record = failures.recorded()
    assert record[["league", "step", "kind"]].to_numpy().tolist() == [
        ["NFL", "replay_game", "KeyError"],
        ["NFL", "replay_league", "KeyError"],
    ]


# A message longer than the record holds.
LONG = "no injury report " * 40


@pytest.fixture
def record(tmp_path, monkeypatch):
    path = tmp_path / "sim_failures.parquet"
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", path)
    return path


def _stamp_league(code, offers):
    raise RuntimeError(LONG)


def _fill_league(code):
    raise FileNotFoundError(2, "No such file", "sim_tables.json")


def now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def test_a_failed_step_goes_to_the_log_and_the_record(record, caplog):
    before = now()

    with caplog.at_level(logging.WARNING, logger="log"):
        assert failures.guarded(_stamp_league, "NFL", "offers") is None
        assert failures.guarded(_fill_league, "MLB") is None

    held = pd.read_parquet(record)
    assert held.columns.tolist() == ["time", "league", "step", "kind", "message"]
    assert held[["league", "step", "kind"]].to_numpy().tolist() == [
        ["NFL", "stamp_league", "RuntimeError"],
        ["MLB", "fill_league", "FileNotFoundError"],
    ]
    assert held["message"].iloc[0] == LONG[:500] and "sim_tables.json" in held["message"].iloc[1]
    assert held["time"].between(before.floor("s"), now()).all()
    error, warning = caplog.records
    assert error.levelname == "ERROR" and error.exc_info
    assert error.getMessage() == "[NFL] simulation failed in _stamp_league"
    # A box the weekly table has yet to reach is no error, and no traceback.
    assert warning.levelname == "WARNING" and not warning.exc_info
    assert warning.getMessage() == "[MLB] simulation not set up on this box: no sim_tables.json"


def test_a_record_that_cannot_be_written_costs_the_run_nothing(tmp_path, monkeypatch, caplog):
    blocked = tmp_path / "runtime"
    blocked.write_text("a file where the folder should be")
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", blocked / "sim_failures.parquet")

    with caplog.at_level(logging.WARNING, logger="log"):
        assert failures.guarded(_stamp_league, "NFL", "offers") is None

    assert "[NFL] simulation failed in _stamp_league" in caplog.text
    assert "[NFL] simulation failure not recorded" in caplog.text


_APP = Path("src/sportstradamus/dashboard/app.py").resolve()
_TABS = ["Tonight's checks", "Posted bias", "Settings by refit"]
_NOW = pd.Timestamp.now(tz="UTC").tz_localize(None)
_TONIGHT = _NOW - pd.Timedelta(hours=2)
_STOPPED = "reflect has stopped or failed"
_REFITS = [pd.Timestamp(f"2026-{day} 12:00") for day in ("11-18", "11-25", "12-02")]


def _check(
    check,
    scope="",
    status="ok",
    *,
    league="NFL",
    at=_TONIGHT,
    family="drift",
    value=0.01,
    limit=0.04,
    z=0.5,
    n=200,
    detail="",
) -> dict:
    return {
        "checked_at": at,
        "league": league,
        "family": family,
        "check": check,
        "scope": scope,
        "value": value,
        "limit": limit,
        "z": z,
        "n": n,
        "status": status,
        "detail": detail or f"{check} {scope} said.",
    }


def _night(at=_TONIGHT, league="NFL") -> list[dict]:
    """A night with a developer check of each family, one on watch and each status below them."""
    stamp = {"at": at, "league": league}
    plumbing = {**stamp, "family": "plumbing", "z": np.nan}
    return [
        _check("posted bias", "receptions", value=0.036, n=573, **stamp),
        _check(
            "posted bias",
            "carries",
            "developer",
            value=0.1066,
            z=3.4,
            n=245,
            detail="Carries went over less often than said, as it was a week ago.",
            **stamp,
        ),
        _check("posted bias", "tds", "waiting", value=-0.09, n=79, **stamp),
        _check("posted mean error", "carries", "info", value=0.37, limit=np.nan, z=np.nan, **stamp),
        _check(
            "team rate",
            "sack rate",
            "watch",
            value=-0.105,
            limit=0.05,
            z=3.1,
            n=64,
            detail="Sacks run low.",
            **stamp,
        ),
        _check(
            "offers priced",
            status="developer",
            value=0.0,
            limit=0.1,
            n=2693,
            detail="0% of the 2693 current player offers carry a Sim Prob.",
            **plumbing,
        ),
        _check("table age", value=2.710818, limit=9.0, n=0, **plumbing),
    ]


def _setting(setting, group, value, at_bound, refit, league="NFL") -> dict:
    return {
        "time": _REFITS[refit],
        "league": league,
        "through": f"{_REFITS[refit]:%Y-%m-%d}",
        "git_sha": "abc1234",
        "layout": 1,
        "setting": setting,
        "group": group,
        "value": value,
        "at_bound": at_bound,
    }


def _fits() -> pd.DataFrame:
    """Three refits: the book weight ran to an end of its range in the last, a prior in the
    first, and ``recency``, a setting a later stage added, is recorded by the last alone.
    """
    return pd.DataFrame(
        [
            _setting("half_life", "usage", 5.0, False, 0),
            _setting("book_weight", "", 0.6, False, 0),
            _setting("prior", "interception_rate", 4999.97, True, 0),
            _setting("half_life", "usage", 5.0, False, 1),
            _setting("book_weight", "", 0.8, False, 1),
            _setting("prior", "interception_rate", 900.0, False, 1),
            _setting("half_life", "usage", 8.0, False, 2),
            _setting("book_weight", "", 0.999994, True, 2),
            _setting("prior", "interception_rate", 300.0, False, 2),
            _setting("recency", "team plays", 12.0, False, 2),
        ]
    )


def _page(
    monkeypatch, tmp_path, health, fits=None, *, sport: str = "All", phone: bool = False
) -> AppTest:
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    io_module = importlib.import_module("sportstradamus.helpers.io")
    for name, frame in (("SIM_HEALTH_PATH", health), ("SIM_FITS_PATH", fits)):
        path = tmp_path / f"{name}.parquet"
        if frame is not None:
            frame.to_parquet(path)
        monkeypatch.setattr(data_module, name, path)
    for name in ("PILLAR_SCORES_PATH", "PILLAR_CALIBRATION_PATH", "HISTORY_PATH"):
        monkeypatch.setattr(data_module, name, tmp_path / f"{name}.parquet")
    monkeypatch.setattr(io_module, "HISTORY_PATH", tmp_path / "HISTORY_PATH.parquet")
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.session_state["_force_mobile"] = phone
    at.run()
    at.switch_page("surfaces/lab_diagnostics.py")
    at._page_hash = calc_hash("lab-diagnostics")
    at.run()
    if sport != "All":
        at.segmented_control(key="_sport_widget").set_value(sport).run()
    assert not at.exception
    return at


def _warnings(at: AppTest) -> list[str]:
    """The panel's warnings: the page below stops on a warning of its own."""
    return [w.value for w in at.warning if "No prediction history" not in w.value]


def _figure(tab) -> dict:
    (chart,) = tab.get("plotly_chart")
    return json.loads(chart.proto.spec)


def _y(trace: dict) -> list[float]:
    """A trace's values: plotly sends a numeric array as base64 bytes."""
    values = trace["y"]
    return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"]).tolist()


def _titles(figure: dict) -> list[str]:
    return [note["text"] for note in figure["layout"]["annotations"]]


@pytest.mark.slow
def test_the_panel_leads_the_page_with_its_three_tabs(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()), _fits())
    kickers = [m.value for m in at.markdown if 'class="section-kicker"' in m.value]
    assert ["◈ Simulation health" in kickers[0], "◈ Pillars" in kickers[1]] == [True, True]
    assert [tab.label for tab in at.tabs] == _TABS


def test_a_developer_check_turns_the_banner_red_and_names_each_one(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()))
    (banner,) = at.error
    assert banner.icon == ":material/error:"
    assert banner.value.startswith("**Needs a developer**")
    # A drift check's sentence holds its value and limit; a plumbing one's does not.
    assert (
        "- **NFL · posted bias (carries)**: Carries went over less often than said, as it was "
        "a week ago."
    ) in banner.value
    assert (
        "- **NFL · offers priced**: 0 against a limit of 0.1. "
        "0% of the 2693 current player offers carry a Sim Prob."
    ) in banner.value
    # Only the checks at the banner's level are named; the one on watch stays in the table.
    assert "sack rate" not in banner.value
    assert not at.success
    assert not _warnings(at)


def _check_columns(at: AppTest) -> list[str]:
    grid = next(c for c in at.get("component_instance") if c.proto.id.endswith("sim_health_checks"))
    return [
        column["headerName"]
        for column in json.loads(grid.proto.json_args)["gridOptions"]["columnDefs"]
    ]


def test_a_phone_reads_each_checks_status_name_and_sentence_alone(monkeypatch, tmp_path, subtests):
    """Seven columns on a phone left the status and the numbers a letter or two a line."""
    health = pd.DataFrame(_night())
    wide = ["Status", "Check", "Value", "Limit", "z", "Rows", "Detail"]
    for phone, columns in ((False, wide), (True, ["Status", "Check", "Detail"])):
        with subtests.test(phone=phone):
            assert _check_columns(_page(monkeypatch, tmp_path, health, phone=phone)) == columns


@pytest.mark.parametrize(("hours", "stale"), [(35, False), (37, True)])
def test_a_check_older_than_36_hours_says_reflect_has_stopped(monkeypatch, tmp_path, hours, stale):
    health = pd.DataFrame(_night(at=_NOW - pd.Timedelta(hours=hours)))
    at = _page(monkeypatch, tmp_path, health)
    warned = [warning for warning in _warnings(at) if _STOPPED in warning]
    assert len(warned) == stale
    if stale:
        assert "more than 36 hours ago" in warned[0]
        assert "(NFL " in warned[0]


def test_each_setting_is_drawn_by_refit_with_its_range_ends_marked(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()), _fits())
    figure = _figure(at.tabs[2])
    # A setting the last refit left at an end of its range leads; one a later stage added shows.
    assert _titles(figure) == [
        "book_weight (at an end)",
        "half_life · usage",
        "prior · interception_rate",
        "recency · team plays",
    ]
    book, half_life, prior, recency = figure["data"]
    assert _y(book) == pytest.approx([0.6, 0.8, 0.999994])
    assert book["marker"]["symbol"] == ["circle", "circle", "diamond"]
    assert book["marker"]["color"] == [theme.GRAY, theme.GRAY, theme.ORANGE]
    assert prior["marker"]["symbol"] == ["diamond", "circle", "circle"]
    assert _y(half_life) == pytest.approx([5.0, 5.0, 8.0])
    assert _y(recency) == pytest.approx([12.0])
