"""The ``simulate`` commands on a made-up league: a game's report, a day's slate, the validation.

The report's text is pinned by snapshots in ``tests/golden/fixtures/``; rerun with
``REGENERATE_SNAPSHOTS=1`` after an intended change to it, or to the made-up league.
"""

import os
import re
from types import SimpleNamespace

import click
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner, Result

from sportstradamus import simulation
from sportstradamus.helpers.io import market_file_slug
from sportstradamus.simulation import cli, report, store, validate
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import simulate_game
from tests.golden.conftest import read_snapshot, write_snapshot
from tests.golden.simulation_world import EARLY, HOUR, LATE, RUN, World

MARKS = {"by 3": lambda score: np.abs(score[:, 1] - score[:, 0]) == 3}
# A meeting of the early game's teams long played, which no book's quote is held for.
OLD = Game("NFL", "old", pd.Timestamp("2026-11-01"), 2026, "AWY", "HOM")
STAMP = "%Y-%m-%d %H:%M:%S"
THE_GAME = ("game", "NFL", "AWY@HOM", "--date", "2026-12-06", "--at", RUN.strftime(STAMP))


@pytest.fixture
def world(tmp_path, monkeypatch):
    made_up = World()
    made_up.past, made_up.walked = None, []
    made_up.stats = lambda: SimpleNamespace(more_games=[OLD], gamelog="the gamelog")

    def walk(first, last, gamelog, listed):
        made_up.walked.append((first, last, gamelog, listed))
        return walked_frames(made_up)

    walks = SimpleNamespace(
        MARKS=MARKS,
        SCORED_SINCE=pd.Timestamp("2026-09-01"),
        played=lambda league, game, players: made_up.past,
        walk=walk,
    )
    monkeypatch.setattr(store, "SIM_DRAWS_DIR", tmp_path / "draws")
    monkeypatch.setattr(simulation, "LEAGUES", {"NFL": made_up})
    monkeypatch.setattr(report, "WALKS", {"NFL": walks})
    monkeypatch.setattr(cli, "HEADLINES", {"NFL": {"rushing yards": 2, "carries": 1}})
    monkeypatch.setattr(cli, "ALL_MARKETS", {"NFL": ["passing yards", "rushing yards", "carries"]})
    monkeypatch.setattr(cli, "Archive", lambda: made_up)
    simulation._run.cache_clear()
    return made_up


def run(*args: str) -> Result:
    return CliRunner().invoke(cli.simulate, args, catch_exceptions=False)


def matches(snapshot: str, text: str) -> None:
    if os.environ.get("REGENERATE_SNAPSHOTS") == "1":
        write_snapshot(snapshot, text)
        pytest.skip(f"Regenerated snapshot {snapshot}")
    assert text == read_snapshot(snapshot)


def at(moment: pd.Timestamp) -> tuple[str, str]:
    return "--at", moment.strftime(STAMP)


def worth(text: str) -> int:
    """The effective number of simulated games a report's banner states."""
    return int(re.search(r"worth ([\d,]+) at the line", text)[1].replace(",", ""))


def played(players: int) -> validate.Past:
    """A game in which every player ran for 91 yards on 9 carries, but the last, who sat."""
    box = np.tile([91.0, 9.0], (players, 1))
    box[-1] = 0.0
    return validate.Past(
        box=box,
        first_box=box // 2,
        score=np.array([17.0, 27.0]),
        first_score=np.array([10.0, 13.0]),
        appeared=np.arange(players) < players - 1,
        book=np.array([20.0, 24.0]),
        home_win=0.6,
        offers=pd.DataFrame(
            {
                # The same line posted by an app and by a sportsbook, and a second player's.
                "Player": ["home back", "home back", "home catcher"],
                "market": "rushing yards",
                "Line": 72.5,
                "Result": 91.0,
                "Odds": 0.5,
                "MeanYr": 70.0,
                "QuoteAuthenticity": ["authentic", "pickem", "authentic"],
            }
        ),
    )


def walked_frames(world: World) -> dict[str, pd.DataFrame]:
    """``validate.replay``'s frames of the made-up league's two games."""
    replays = []
    for game in (EARLY, LATE):
        inputs = world.inputs(None, game, RUN)
        past = played(len(inputs.players))
        posted = past.offers[past.offers["Player"].isin(inputs.players)]
        replays.append(
            validate.replay(
                world.simulate,
                inputs,
                game,
                validate.Past(**{**vars(past), "offers": posted}),
                1.0,
                ["rushing yards", "carries"],
                MARKS,
            )
        )
    frames = {name: pd.concat([each[name] for each in replays]) for name in replays[0]}
    # One player has no year of games behind him.
    usual = np.where(frames["players"]["Player"] == "away back", 0.0, 70.0)
    return frames | {"players": frames["players"].assign(MeanYr=usual)}


def test_a_games_report_reads_as_its_snapshot_and_stores_nothing(world):
    result = run(*THE_GAME)

    assert result.exit_code == 0
    assert "spread HOM -4.0 (book HOM -4.0)     over/under 44.0 (book 44.0)" in result.output
    assert "simulated afresh, seed 3" in result.output
    assert "as of 2026-12-05 18:20 UTC" in result.output
    # A report is no scoring run: the board's next run must find what its last one left.
    assert store.read(EARLY) is None
    matches("simulate_game.txt", result.output)


def test_a_game_already_played_shows_what_happened_beside_what_was_simulated(world):
    world.past = played(3)

    lines = run(*THE_GAME).output.split("\n")

    assert any("final  AWY 17  HOM 27     1st half 10-13" in line for line in lines)
    header = next(line for line in lines if line.split()[:1] == ["HOM"])
    back = next(line for line in lines if "home back" in line and "rushing yards" in line)
    catcher = next(line for line in lines if "home catcher" in line)
    assert header.split() == ["HOM", "mean", "actual", "p10", "p50", "p90", "1st", "half"]
    assert back.split()[5] == "91"
    # He did not appear: a mean and its spread, and no result to set beside them.
    assert len(catcher.split()) == len(back.split()) - 3


def test_a_game_is_read_as_of_the_moment_asked_else_now_else_the_morning_of_its_day(world):
    morning = pd.Timestamp("2026-11-01 12:00")

    result = run("game", "NFL", "AWY@HOM", "--date", "2026-11-01")

    assert "as of 2026-11-01 12:00 UTC" in result.output and "no book" in result.output
    assert world.built[-1] == ("old", morning) and world.days[-1] == OLD.date
    # Asked of an earlier morning, the league is cut at the games stored by that night.
    run("game", "NFL", "AWY@HOM", "--date", "2026-11-01", *at(pd.Timestamp("2026-10-30 09:00")))
    assert world.days[-1] == pd.Timestamp("2026-10-29")
    # Asked of a later day, it is still cut at the game: no game is read with its own result.
    run("game", "NFL", "AWY@HOM", "--date", "2026-11-01", *at(pd.Timestamp("2026-11-03 09:00")))
    assert world.days[-1] == OLD.date
    ahead = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() + pd.Timedelta(days=30)
    moment, _ = cli._as_of(world, world.stats(), ahead, None)
    assert abs(moment - pd.Timestamp.now(tz="UTC").tz_localize(None)) < pd.Timedelta(minutes=1)


def test_a_moment_is_read_to_the_minute_as_a_report_prints_it(world):
    to_the_minute = run(*THE_GAME[:-1], f"{RUN:%Y-%m-%d %H:%M}")

    assert to_the_minute.exit_code == 0
    assert to_the_minute.output == run(*THE_GAME).output


def test_the_stored_report_reads_what_the_board_last_read_and_simulates_nothing(world):
    nothing = run(*THE_GAME, "--stored")
    assert nothing.exit_code == 1 and "no simulation of AWY@HOM is stored" in nothing.output
    simulation.prewarm({"NFL": world.stats()}, world, RUN)
    simulated = list(world.full)

    standing = run(*THE_GAME[:-2], *at(RUN + HOUR), "--stored").output

    assert "stored 12-05 18:20 UTC, its inputs stand" in standing
    assert "over/under 44.0 (book 44.0)" in standing and worth(standing) > 9_900
    # A line that has moved since is met by weighing the stored games, a ruled-out player
    # by nothing: the stored games are read behind their news, and said to be.
    world.quote(EARLY, "HOM", 27.0, RUN + HOUR)
    world.out["home catcher"] = RUN + HOUR
    behind = run(*THE_GAME[:-2], *at(RUN + 2 * HOUR), "--stored").output
    assert "stored 12-05 18:20 UTC, behind its news" in behind
    assert "over/under 47.0 (book 47.0)" in behind and worth(behind) < worth(standing)
    assert world.full == simulated


def test_a_player_is_found_by_any_part_of_his_name_that_only_he_has(world):
    found = run(*THE_GAME, "--player", "CATCHER")
    shared = run(*THE_GAME, "--player", "back")
    nobody = run(*THE_GAME, "--player", "kicker")

    table = found.output.split("\n")
    assert any(line.split()[:3] == ["home", "catcher", "(HOM)"] for line in table)
    # Every market the box can form, and none it cannot.
    assert [line.split()[0] for line in table[-3:-1]] == ["rushing", "carries"]
    assert "passing yards" not in found.output
    assert shared.exit_code == 1 and "away back, home back" in shared.output
    assert "home catcher" not in shared.output
    assert nobody.exit_code == 1 and "away back, home back, home catcher" in nobody.output


def test_a_whole_name_names_its_player_though_it_is_part_of_anothers():
    draws = SimpleNamespace(players=("Al Back", "Al Backus"))

    assert cli._player(draws, "al back") == 0 and cli._player(draws, "backus") == 1
    with pytest.raises(click.ClickException, match="Al Back, Al Backus"):
        cli._player(draws, "al")


def test_a_line_is_priced_off_the_simulated_games_and_two_legs_together(world):
    legs = ("--player", "home back", "--market", "rushing yards", "--line", "72.5")
    second = ("--player", "away back", "--market", "carries", "--line", "6")
    games = simulate_game(
        world.simulate, world.inputs(None, EARLY, RUN), EARLY, np.array([20.0, 24.0]), 1.0
    )
    weights, box, first_box = games.weights, games.draws.box, games.draws.first_box
    yards, carries = box[:, 1, 0] > 72.5, box[:, 0, 1] > 6
    push = weights @ (box[:, 0, 1] == 6)

    full = run(*THE_GAME, *legs, *second).output
    first = run(*THE_GAME, *legs[:-1], "30.5", "--segment", "first").output

    assert f"over 72.5: {weights @ yards:.1%}   under: {1 - weights @ yards:.1%}" in full
    assert f"over 6: {weights @ carries:.1%}" in full and f"push: {push:.1%}" in full
    assert "home back  rushing yards, full game" in full and push > 0
    both = weights @ (yards & carries)
    apart = (weights @ yards) * (weights @ carries)
    assert f"both over: {both:.1%}   as if unrelated: {apart:.1%}" in full
    assert "both over" not in first and "home back  rushing yards, 1st half" in first
    assert f"over 30.5: {weights @ (first_box[:, 1, 0] > 30.5):.1%}" in first


def test_a_line_wants_its_market_and_one_the_box_can_form(world):
    unformed = run(*THE_GAME, "--player", "home back", "--market", "passing yards", "--line", "9")
    unpaired = run(*THE_GAME, "--player", "home back", "--line", "9")
    surplus = run(*THE_GAME, "--market", "carries", "--line", "9")

    assert unformed.exit_code == 1
    assert "the simulation holds no market 'passing yards'" in unformed.output
    assert unpaired.exit_code == surplus.exit_code == 2
    assert "give each --player its --market and --line" in unpaired.output


def test_a_report_can_leave_the_book_out_change_the_seed_and_the_count(world):
    booked = run(*THE_GAME).output

    own = run(*THE_GAME, "--no-book").output
    reseeded = run(*THE_GAME, "--seed", "7").output
    fewer = run(*THE_GAME, "--sims", "500").output

    assert "(no book)" in own and "(book" not in own
    assert "seed 7" in reseeded and reseeded.split("\n")[5:] != booked.split("\n")[5:]
    assert "500 simulated games" in fewer and "10,000 simulated games" in booked


def test_a_slate_lists_each_game_of_its_day_and_never_writes_the_store(world):
    world.out["home catcher"] = RUN - HOUR

    afresh = run("slate", "NFL", "--date", "2026-12-06", *at(RUN))

    games = simulate_game(
        world.simulate, world.inputs(None, EARLY, RUN), EARLY, np.array([20.0, 24.0]), 1.0
    )
    home_win = games.weights @ (games.draws.score[:, 1] > games.draws.score[:, 0])
    row = next(line for line in afresh.output.split("\n") if "AWY@HOM" in line)
    # The mean scores lie a little over the book's totals: its total is the even line.
    assert row.split() == ["AWY@HOM", "20.1", "24.1", f"{home_win:.1%}", "44.0", "44.0", "afresh"]
    assert "FAR@NEAR" not in afresh.output and "1 games" in afresh.output
    # The leaders of each headline market, best first; one who sits leads nothing.
    leaders = afresh.output.split("leaders")[1].split("\n")[1:]
    assert [line.split()[:-2] for line in leaders[:2]] == [
        ["rushing", "yards", "home", "back"],
        ["away", "back"],
    ]
    assert "home catcher" not in afresh.output
    assert store.read(EARLY) is None
    simulation.prewarm({"NFL": world.stats()}, world, RUN)
    simulated = list(world.full)
    stored = run("slate", "NFL", "--date", "2026-12-06", *at(RUN + HOUR)).output
    assert "stored 12-05 18:20" in stored and world.full == simulated
    # A day already come is read as of its morning; a game no book quoted has no book total.
    unquoted = run("slate", "NFL", "--date", "2026-11-01").output
    row = next(line for line in unquoted.split("\n") if "AWY@HOM" in line)
    assert "as of 2026-11-01 12:00 UTC" in unquoted and len(row.split()) == 6


def test_a_slate_with_no_date_is_the_next_day_with_a_game():
    today = pd.Timestamp.now(tz=simulation.GAME_DAY_ZONE).normalize().tz_localize(None)
    days = [today + pd.Timedelta(days=ahead) for ahead in (-1, 5, 2)]
    games = [Game("NFL", f"g{at}", day, 2026, "AWY", "HOM") for at, day in enumerate(days)]

    assert cli._next_day(games) == days[2]
    assert cli._next_day([*games, Game("NFL", "now", today, 2026, "FAR", "NEAR")]) == today
    with pytest.raises(click.ClickException, match="no game from today on"):
        cli._next_day(games[:1])


def test_a_slate_on_a_day_with_no_game_says_so(world):
    empty = run("slate", "NFL", "--date", "2026-12-02")

    assert empty.exit_code == 1 and "no NFL game on 2026-12-02" in empty.output


def test_a_matchup_names_its_game_on_the_day_asked_else_its_next_else_its_last():
    today = pd.Timestamp.now().normalize()
    older, last, soon, later = (
        Game("NFL", name, today + pd.Timedelta(days=days), 2026, "AWY", "HOM")
        for name, days in (("older", -14), ("last", -7), ("soon", 0), ("later", 7))
    )
    reverse = Game("NFL", "reverse", today, 2026, "HOM", "AWY")
    games = [later, reverse, last, soon, older]

    assert cli._find(games, "awy@hom", None) is soon
    assert cli._find(games, "AWY@HOM", later.date.to_pydatetime()) is later
    assert cli._find([last, reverse, older], "AWY@HOM", None) is last
    for matchup, day in (("AWY@FAR", None), ("AWY@HOM", today + pd.Timedelta(days=1))):
        with pytest.raises(click.ClickException, match="no such game"):
            cli._find(games, matchup, day)


def test_the_validation_walks_the_days_asked_and_writes_its_frames(world, tmp_path):
    out = tmp_path / "walk"
    world.out["home catcher"] = RUN - HOUR

    result = run(
        "validate",
        "NFL",
        "--from",
        "2026-12-06",
        "--to",
        "2026-12-07",
        "--out",
        str(out),
        "--listed",
    )

    assert result.exit_code == 0
    span = (pd.Timestamp("2026-12-06"), pd.Timestamp("2026-12-07"))
    assert world.walked == [(*span, "the gamelog", True)]
    assert "NFL  2026-12-06 to 2026-12-07" in result.output
    assert "each game on the roster its injury report implied" in result.output
    for section in (
        "2 games; seconds a game:",
        "game lines (run own:",
        "home win chance beside the book's",
        "player stats, every player-game with a year of games behind it",
        # A line two sources posted is one line, and a sitting player's cannot be priced.
        "posted lines: 2 rows, 1 the simulation could not price",
    ):
        assert section in result.output
    stats = result.output.split("player stats")[1].split("\n")
    full = next(line.split() for line in stats if line.split()[:3] == ["full", "rushing", "yards"])
    # The home back and the far back; the away back has no year of games behind him.
    assert full[3] == "2"
    posted = f"{market_file_slug('NFL', 'rushing yards')}.csv"
    frames = ["games", "lines", "players", "posted", "teams"]
    frames = [f"{name}.parquet" for name in frames]
    assert sorted(path.name for path in out.iterdir()) == sorted([posted, *frames])
    assert pd.read_csv(out / posted)["Player"].tolist() == ["home back"] * 2 + ["home catcher"]
    assert len(pd.read_parquet(out / "games.parquet")) == 4


def test_a_validation_of_days_nothing_was_posted_for_reads_the_rest(world, tmp_path, monkeypatch):
    frames = walked_frames(world)
    unposted = frames | {"posted": frames["posted"].iloc[:0]}
    monkeypatch.setitem(report.WALKS, "NFL", SimpleNamespace(walk=lambda *args: unposted))
    out = tmp_path / "walk"

    result = run("validate", "NFL", "--from", "2026-12-06", "--to", "2026-12-07", "--out", str(out))

    assert result.exit_code == 0
    assert "player stats, every player-game" in result.output
    assert result.output.rstrip().endswith("posted lines: none in these games")
    assert sorted(path.suffix for path in out.iterdir()) == [".parquet"] * 5


def test_the_validation_defaults_to_the_leagues_standing_days_on_who_appeared(world):
    result = run("validate", "NFL")

    today = pd.Timestamp.now().normalize()
    assert world.walked == [(pd.Timestamp("2026-09-01"), today, "the gamelog", False)]
    assert "each game on the players who appeared" in result.output


def test_every_command_opens_the_archive_read_only(world, monkeypatch):
    seen = []

    def archive():
        seen.append(os.environ.get("SPORTSTRADAMUS_ARCHIVE_READ_ONLY"))
        return world

    monkeypatch.setattr(cli, "Archive", archive)

    run(*THE_GAME)
    run("slate", "NFL", "--date", "2026-12-06", *at(RUN))

    assert seen == ["1", "1"]
