"""The nightly replay of finished games, on the made-up league."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import simulation
from sportstradamus.simulation import failures, monitor, report, validate
from sportstradamus.simulation.inputs import Game
from tests.golden.simulation_world import EARLY, HOUR, LATE, World

DAY = pd.Timedelta(days=1)
# A night's reflect, 2:20 in Chicago, once both made-up games are over.
NOW = pd.Timestamp("2026-12-09 08:20")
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


def replay(world: World, rows: pd.DataFrame = HISTORY, now: pd.Timestamp = NOW) -> None:
    monitor.replay_finished({"NFL": world.stats()}, rows, world, now)


def kept(name: str) -> pd.DataFrame:
    return pd.read_parquet(monitor.SIM_REPLAY_DIR / f"{name}.parquet")


def logged() -> list[str]:
    return sorted(kept("games")["game_id"].unique())


def test_only_games_over_since_the_first_capture_and_within_reach_are_replayed_newest_first():
    days = ["2026-11-12", "2026-11-13", "2026-11-29", "2026-11-30", "2027-01-31", "2027-02-01"]
    games = [Game("NFL", day, pd.Timestamp(day), 2026, "AWY", "HOM") for day in days]

    def named(today: str) -> list[str]:
        return [game.game_id for game in monitor.finished(games, pd.Timestamp(today))]

    assert named("2026-12-01") == ["2026-11-30", "2026-11-29", "2026-11-13"]
    # Sixty-three days back from here is November the 30th.
    assert named("2027-02-01") == ["2027-01-31", "2026-11-30"]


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
    assert (games["replayed_at"] == NOW).all()
    # The table's fit read the early game and not the late one.
    assert games.loc["early", "in_sample"].all() and not games.loc["late", "in_sample"].any()
    teams = kept("teams")
    assert set(teams["stat"]) == {"rushing yards", "carries"}
    assert len(teams) == 2 * 2 * 2 and (teams["replayed_at"] == NOW).all()
    assert set(kept("lines")["run"]) == {"own", "book"}
    assert not (monitor.SIM_REPLAY_DIR / "players.parquet").exists()


def test_a_start_the_schedule_gives_is_where_a_game_is_read(night):
    start = pd.Timestamp("2026-12-07 01:20")
    night.games = lambda stat_data: [replace(EARLY, start=start)]

    replay(night)

    assert night.built == [("early", start)]
    # The run an hour before that start now counts too.
    posted = kept("posted").set_index(["Player", "market"])
    assert posted.at[("away back", "rushing yards"), "Line"] == 60.5


def test_the_posted_lines_replayed_are_the_main_lines_the_last_run_before_the_start_scored(night):
    replay(night)

    early = kept("posted").query("game_id == 'early'").set_index(["Player", "market"])
    assert sorted(early.index) == [
        ("away back", "rushing yards"),
        ("home back", "carries"),
        ("home catcher", "carries"),
    ]
    assert early["Line"].to_dict() == {
        ("away back", "rushing yards"): 55.5,
        ("home back", "carries"): 12.5,
        ("home catcher", "carries"): 4.5,
    }
    assert (early["Result"] == 50.0).all() and early["P"].between(0, 1).all()
    # The book's chance of the under, whichever side the row took; none where no book priced.
    assert early.at[("away back", "rushing yards"), "Odds"] == pytest.approx(0.45)
    assert early.at[("home back", "carries"), "Odds"] == pytest.approx(0.6)
    assert np.isnan(early.at[("home catcher", "carries"), "Odds"])
    games = kept("games").drop_duplicates("game_id").set_index("game_id")
    # Of the four lines in markets the box forms, one names a player the replay did not list.
    assert games.at["early", "posted_lines"] == 4 and games.at["early", "unlisted_lines"] == 1
    late = kept("posted").query("game_id == 'late'")
    assert late["Player"].tolist() == ["far back"] and games.at["late", "posted_lines"] == 1


def test_a_line_posted_under_a_boards_own_code_for_a_team_is_its_games(night):
    replay(night, history([line("home back", "HM", 72.5)]))

    assert kept("posted")[["game_id", "Player", "Line"]].to_numpy().tolist() == [
        ["early", "home back", 72.5]
    ]


def test_a_game_with_no_posted_line_is_replayed_all_the_same(night):
    late_only = HISTORY[HISTORY["Date"] == "2026-12-07"]
    replay(night, late_only)

    assert logged() == ["early", "late"]
    assert set(kept("posted")["game_id"]) == {"late"}
    assert kept("games").query("game_id == 'early'")["posted_lines"].tolist() == [0, 0]
    # Once: with no line to wait for, the next night replays nothing.
    replay(night, late_only, NOW + DAY)
    assert len(night.built) == 2


def test_a_game_waits_for_its_posted_lines_to_be_graded(night):
    # The night the early game's box is stored, the gamelog has not yet graded its lines.
    ungraded = HISTORY.assign(Actual=HISTORY["Actual"].where(HISTORY["Date"] != "2026-12-06"))

    replay(night, ungraded)
    assert logged() == ["late"]
    assert [game for game, _ in night.built] == ["late"]

    replay(night, now=NOW + DAY)

    assert logged() == ["early", "late"]
    early = kept("games").query("game_id == 'early'")
    assert early["posted_lines"].tolist() == [4, 4]
    assert early["replayed_at"].eq(NOW + DAY).all()


def test_a_game_logged_with_no_posted_line_is_replayed_again_once_one_is_graded(night):
    replay(night, HISTORY[HISTORY["Date"] == "2026-12-07"])
    assert kept("games").query("game_id == 'early'")["posted_lines"].tolist() == [0, 0]

    replay(night, now=NOW + DAY)

    early = kept("games").query("game_id == 'early'")
    assert early["posted_lines"].tolist() == [4, 4]
    assert early["replayed_at"].eq(NOW + DAY).all()
    assert len(kept("posted").query("game_id == 'early'")) == 3
    replay(night, now=NOW + 2 * DAY)
    assert [game for game, _ in night.built] == ["late", "early", "early"]


def test_a_game_is_replayed_once_under_each_table_layout(night):
    replay(night)
    replay(night, now=NOW + DAY)
    assert len(night.built) == 2

    night.table["layout"] = 2
    replay(night, now=NOW + 2 * DAY)

    assert len(night.built) == 4
    games = kept("games")
    assert games.groupby(["game_id", "layout"]).size().tolist() == [2] * 4
    assert games.loc[games["layout"] == 2, "replayed_at"].eq(NOW + 2 * DAY).all()


def test_a_game_half_written_is_replayed_again_in_place_of_what_it_wrote(night):
    replay(night)
    held = {name: len(kept(name)) for name in monitor.FRAMES}
    # A night that died before it wrote the early game's log.
    games = kept("games")
    games[games["game_id"] != "early"].to_parquet(monitor.SIM_REPLAY_DIR / "games.parquet")

    replay(night, now=NOW + DAY)

    assert [game for game, _ in night.built] == ["late", "early", "early"]
    assert {name: len(kept(name)) for name in monitor.FRAMES} == held
    assert kept("posted").query("game_id == 'early'")["replayed_at"].eq(NOW + DAY).all()


def test_a_night_stops_at_its_budget_and_the_next_takes_up_what_was_left(night):
    night.seconds = monitor.HEALTH_BUDGET_S + 1

    replay(night)
    assert logged() == ["late"]
    replay(night, now=NOW + DAY)

    assert logged() == ["early", "late"]


def test_a_game_the_store_lacks_is_replayed_once_it_holds_it(night):
    night.unstored = {"late"}
    replay(night)
    assert logged() == ["early"]

    night.unstored = set()
    replay(night, now=NOW + DAY)

    assert logged() == ["early", "late"]
    assert failures.recorded().empty


def test_a_game_not_yet_over_in_the_east_waits(night):
    # 11 pm of December the 6th in New York: the early game's day has not passed.
    replay(night, now=pd.Timestamp("2026-12-07 04:00"))
    assert night.built == []

    replay(night, now=pd.Timestamp("2026-12-07 05:00"))

    assert [game for game, _ in night.built] == ["early"]


def test_a_broken_game_costs_no_other_and_a_broken_league_nothing(night):
    night.broken = {"late"}
    replay(night)
    assert logged() == ["early"]
    # A history without a column the replay reads.
    replay(night, HISTORY.drop(columns="Alt Line"), NOW + DAY)

    record = failures.recorded()
    assert record[["league", "step", "kind"]].to_numpy().tolist() == [
        ["NFL", "replay_game", "KeyError"],
        ["NFL", "replay_league", "KeyError"],
    ]
