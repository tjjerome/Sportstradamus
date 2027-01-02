"""Basketball's weekly table, live inputs and walk, on a made-up league's store."""

import json
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import BOARD_TEAMS, remove_accents
from sportstradamus.simulation import (
    anchor,
    failures,
    gates,
    health,
    inputs,
    monitor,
    past,
    validate,
    weekly,
)
from sportstradamus.simulation.basketball import fit, league, live, usage, walk
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.history import (
    History,
    games_of,
    load_history,
    past_roster,
)
from sportstradamus.simulation.basketball.inputs import build_inputs
from sportstradamus.simulation.basketball.pregame import USAGE_START
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.inputs import REPORT_COLUMNS, Game, line_quotes, named_games
from sportstradamus.simulation.run import SEED, key_rng, simulate_game
from sportstradamus.stats.nba import TEAM_ABBR_FIXUPS
from tests.golden.basketball_world import (
    LISTED_MINUTES,
    SEASON_GAMES,
    fitted_tables,
    game_date,
    game_id,
    player_id,
    player_name,
    season,
)

BOX, LOG = season()
HISTORY = load_history(BOX, LOG, "NBA")
GAMES = sum(SEASON_GAMES)
LAST = Game("NBA", game_id(GAMES - 1), game_date(GAMES - 1), 2026, "AWY", "HOM")
STAR_ID = player_id("HOM", 0)
CENTER = player_id("HOM", 4)


# What the games' boxes and the lined games add to the tables the store's plays give.
ADDED_TABLES = (*league.DRAWN_TABLES, "form_sd", "lead_pull", "usage_sd")
PLAY_TABLES = {
    name: table for name, table in fitted_tables().items() if name not in ADDED_TABLES
} | {"half_pairs": np.array(50.0), "shot_weight": np.array(0.5)}
# A report that names nobody of either team: its game still counts as one a capture reached.
ELSEWHERE = [("BOS", "Somebody Else", "Out")]
BOOKS = {"AWY": 110.0, "HOM": 114.0}


def tip(number: int) -> pd.Timestamp:
    """An evening tip in the east, naive UTC."""
    return game_date(number) + pd.Timedelta(hours=24)


def quotes(code: str, market: str, dates: set) -> pd.DataFrame:
    """Two books an hour before each tip, and one that went on quoting into the game."""
    rows = []
    for number in range(GAMES):
        if game_date(number) not in dates:
            continue
        for team, total in BOOKS.items():
            rows += [
                (
                    game_date(number),
                    team,
                    "early",
                    total - 1,
                    tip(number) - pd.Timedelta(hours=1),
                ),
                (
                    game_date(number),
                    team,
                    "late",
                    total + 1,
                    tip(number) - pd.Timedelta(minutes=5),
                ),
                (
                    game_date(number),
                    team,
                    "late",
                    130.0,
                    tip(number) + pd.Timedelta(hours=1),
                ),
            ]
    return pd.DataFrame(rows, columns=["game_date", "entity", "book", "ev", "observed_at"])


def report(rows: list[tuple]) -> pd.DataFrame:
    """An injury report as ``inputs.listed_statuses`` hands one back."""
    listed = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    return listed.assign(name=listed["name"].map(remove_accents))


@pytest.fixture
def store(tmp_path, monkeypatch):
    """The made-up league as the box's store, archive and captures hold it.

    Returns:
        ``stat_data`` (the ``Stats`` a refit reads), ``reports`` (the injury report by the
        moment it is read at; ``ELSEWHERE`` at any other) and ``starts`` (each game's tip).
    """
    events = pd.DataFrame({"game_id": [*(game_id(n) for n in range(GAMES)), "elsewhere"]})
    reports, starts = (
        {},
        pd.Series({game_id(number): tip(number) for number in range(GAMES)}),
    )
    (tmp_path / "nba").mkdir()
    LOG.to_parquet(tmp_path / "nba" / "gamelog.parquet")
    monkeypatch.setattr(usage, "read_box", lambda code: BOX)
    monkeypatch.setattr(usage, "read_store", lambda code: (events, events.iloc[:1]))
    monkeypatch.setattr(fit, "fit", lambda events, stints, usual, code: dict(PLAY_TABLES))
    monkeypatch.setattr(league, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(weekly, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(league, "game_starts", lambda code, asked: starts)
    monkeypatch.setattr(league, "Archive", lambda: SimpleNamespace(get_team_quotes=quotes))
    monkeypatch.setattr(
        past, "listed_statuses", lambda code, at: report(reports.get(at, ELSEWHERE))
    )
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", dict.fromkeys(league.BOOK_FIT_GAMES, 2))
    monkeypatch.setattr(past, "CAPTURED_GAMES", 4)
    monkeypatch.setattr(anchor, "PILOT_SIMS", 100)
    # The made-up book stands some points off what the made-up league scores.
    monkeypatch.setattr(league, "MAX_OWN_MISS", dict.fromkeys(league.MAX_OWN_MISS, 30.0))
    # A dozen random games part home from away by more than two pilots can be read at.
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: 0.02)
    return SimpleNamespace(
        stat_data=SimpleNamespace(gamelog=LOG, season="2025-26", league="NBA"),
        reports=reports,
        starts=starts,
    )


def held_table(code: str = "NBA") -> dict:
    return json.loads(league.table_path(code).read_text())


def hold(**fitted) -> None:
    league.table_path("NBA").write_text(json.dumps({"fitted": fitted}))


@pytest.mark.slow
def test_refit_writes_the_table_a_run_loads(store, monkeypatch):
    edge_fit, weight_fit, plays_fit, form_fit, pull_fit, lean_fit = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    monkeypatch.setattr(fit, "fit", lambda *args: plays_fit.append(args) or dict(PLAY_TABLES))
    monkeypatch.setattr(anchor, "lean_told", lambda *told: told)
    monkeypatch.setattr(anchor, "fit_lean", lambda *args: lean_fit.append(args) or 0.19)
    monkeypatch.setattr(anchor, "fit_edge", lambda *args: edge_fit.append(args) or 0.02)
    monkeypatch.setattr(anchor, "fit_book_weight", lambda *args: weight_fit.append(args) or 0.75)
    monkeypatch.setattr(anchor, "fit_form", lambda *args: form_fit.append(args) or 0.07)
    # A pull that tells which form it was solved at.
    monkeypatch.setattr(fit, "lead_pull", lambda *args: pull_fit.append(args) or args[-1] / 10)
    monkeypatch.setattr(weekly, "git_sha", lambda: "abc1234")

    league.refit(store.stat_data)
    loaded = league.load(store.stat_data)

    rates, table = loaded.rates, held_table()
    assert rates["play_share"]["lead_hours"] == [0.0, 3.0, 8.0]
    assert [shares["last_game"] for shares in rates["play_share"]["by_lead"]] == [
        [1.0] * pl.TIERS
    ] * 3
    assert set(rates["half_life"]) == {"usage", "seconds", "skill", "team"}
    assert rates["rate"]["pace"] == pytest.approx(
        HISTORY.teams["game plays"].sum() / HISTORY.teams["paced seconds"].sum()
    )
    # The league tables are the store's, with the court-time ones the games' own.
    assert set(table["plays"]) == {*PLAY_TABLES, *ADDED_TABLES}
    assert table["plays"]["charge"] == PLAY_TABLES["charge"]
    assert len(table["plays"]["minutes_stretch"]) == pl.TIERS
    assert loaded.tables.minutes_spread.shape == (pl.TIERS,)
    assert loaded.tables.pace_sd == pytest.approx(table["plays"]["pace_sd"])
    assert plays_fit[0][2][STAR_ID] == pytest.approx(LISTED_MINUTES[0] * 60)
    # Form's spread is read off the pilots, drawn at the start, beside how wide the lined
    # games' points spread around the book's; the lead's pull is then solved at it.
    start = league.FORM_START
    (form_pilots, drawn_at, seen), points = (
        form_fit[0],
        HISTORY.teams.set_index("team")["PTS"],
    )
    assert drawn_at == start and loaded.tables.form_sd == pytest.approx(0.07)
    assert "form_sd" not in rates
    assert seen == pytest.approx(
        np.mean([np.var(points[team] - BOOKS[team]) for team in ("AWY", "HOM")])
    )
    assert [args[1:] for args in pull_fit] == [(50.0, 0.5, start), (50.0, 0.5, 0.07)]
    assert loaded.tables.lead_pull == pytest.approx(0.007)
    # The pull is handed each lined game's halves: the home team's margin over the first
    # two periods and over the last two, each less half the book's spread.
    assert pull_fit[0][0] is pull_fit[1][0]
    halves, early = pull_fit[0][0], BOX[BOX["period"] <= 2]
    by_half = [frame.groupby(["game_id", "team"])["PTS"].sum() for frame in (early, BOX)]
    first, both = (
        points[(LAST.game_id, "HOM")] - points[(LAST.game_id, "AWY")] for points in by_half
    )
    spread = BOOKS["HOM"] - BOOKS["AWY"]
    assert halves.index.tolist() == [game_id(number) for number in range(GAMES)]
    assert halves.loc[LAST.game_id].to_dict() == {
        "first": first - spread / 2,
        "second": both - first - spread / 2,
    }
    # The home edge is read off pilots of the last lined games at no edge, beside how far
    # the league's home teams outscored its away teams.
    (pilots, gap), by_side = edge_fit[0], HISTORY.teams.groupby("home")["PTS"].mean()
    assert rates["home_edge"] == 0.02 and len(pilots) == 2 and form_pilots is pilots
    drawn = replace(loaded.tables, form_sd=start, lead_pull=start / 10, usage_sd=USAGE_START)
    at_rest = replace(
        build_inputs(loaded, LAST, past_roster(loaded.history, LAST)),
        strength=np.zeros(2),
        tables=drawn,
    )
    again = simulate(at_rest, anchor.PILOT_SIMS, key_rng(SEED, LAST.game_id))
    assert np.array_equal(pilots[1].score, again.score)
    assert gap == pytest.approx(np.log(by_side[True] / by_side[False]) / 2)
    # Usage's spread is read off the same pilots, drawn at its start: each player's points
    # over the simulated games he played, beside every lean drawn for his team there and
    # his points in the game played. A pilot is read as it is run and kept without its box,
    # so the game simulated again shows what was read.
    ((units, usage_at),) = lean_fit
    assert usage_at == USAGE_START and loaded.tables.usage_sd == pytest.approx(0.19)
    assert table["plays"]["usage_sd"] == pytest.approx(0.19)
    assert all(pilot.box.size == 0 and pilot.first_box.size == 0 for pilot in pilots)
    last, star = again, again.players.index(player_name("HOM", 0))
    on, mates = last.played[:, star], last.side == last.side[star]
    scored = HISTORY.players.set_index(["game_id", "player id"]).at[(LAST.game_id, STAR_ID), "PTS"]
    assert any(
        np.array_equal(value, last.box[on, star, pl.PTS])
        and np.array_equal(leans, last.lean[on][:, mates])
        and seen == scored
        for value, leans, seen in units
    )
    # Every player of both games played and is read; each team's ``other`` slot stands for
    # no one player, so tells nothing.
    assert len(units) == sum(len(pilot.players) - 2 for pilot in pilots)
    # The book weight on those pilots, each beside its closing totals and the points
    # played, away then home.
    (_, _, book, played), points = (
        weight_fit[0],
        HISTORY.teams.set_index(["game_id", "team"]),
    )
    assert rates["book_weight"] == 0.75
    assert book.tolist() == [[BOOKS["AWY"], BOOKS["HOM"]]] * 2
    assert played.tolist() == [
        [
            points.at[(game_id(number), "AWY"), "PTS"],
            points.at[(game_id(number), "HOM"), "PTS"],
        ]
        for number in (GAMES - 2, GAMES - 1)
    ]
    inputs = build_inputs(loaded, LAST, past_roster(loaded.history, LAST))
    assert inputs.strength.tolist() == [-0.02, 0.02]
    assert (simulate(inputs, 50, np.random.default_rng(0)).score.sum(axis=1) > 0).all()
    # Only the events of the games the history holds are read.
    fitted = table["fitted"]
    assert fitted["events"] == GAMES and fitted["through"] == f"{LAST.date:%Y-%m-%d}"
    assert fitted["git_sha"] == "abc1234" and fitted["layout"] == league.TABLE_LAYOUT
    record = pd.read_parquet(weekly.SIM_FITS_PATH)
    assert set(record["league"]) == {"NBA"}
    assert {
        "half_life", "prior", "stale", "home_edge", "book_weight", "spread", "form_spread"
    } <= set(record["setting"])  # fmt: skip


@pytest.mark.slow
def test_the_wnbas_table_is_its_own_and_borrows_the_nbas_play_shares(store, monkeypatch, caplog):
    """The WNBA's injury captures began after its last season. Until they reach enough of its
    games a refit reads the play shares of the NBA's table; the NBA, which borrows from
    nobody, is refused.
    """
    lent = league.play_shares(HISTORY, store.starts)
    lent["by_lead"][0]["listed"]["Day-To-Day"] = 0.123
    league.table_path("NBA").write_text(json.dumps({"league": {"play_share": lent}}))
    (league.table_path("WNBA").parent).mkdir()
    monkeypatch.setattr(past, "CAPTURED_GAMES", GAMES + 1)
    # The made-up league scores as the NBA does.
    monkeypatch.setitem(league.TEAM_TOTAL_BAND, "WNBA", league.TEAM_TOTAL_BAND["NBA"])
    monkeypatch.setitem(league.BOOK_FIT_GAMES, "WNBA", 1)
    piloted = []
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: piloted.append(len(pilots)) or 0.02)
    wnba = SimpleNamespace(gamelog=LOG, season=2026, league="WNBA")

    with caplog.at_level("WARNING", logger="log"):
        league.refit(wnba)

    assert held_table("WNBA")["league"]["play_share"] == lent
    assert league.load(wnba).history.league == "WNBA"
    assert "[WNBA] play shares read off the NBA's table: the injury captures cover" in caplog.text
    assert set(pd.read_parquet(weekly.SIM_FITS_PATH)["league"]) == {"WNBA"}
    assert "fitted" not in held_table("NBA")
    with pytest.raises(RefitRefused, match="the injury captures cover"):
        league.refit(store.stat_data)
    # Its windows are its own too: the lined games it pilots, and the years they are of.
    monkeypatch.setitem(league.BOOK_FIT_GAMES, "WNBA", GAMES)
    monkeypatch.setitem(league.FIT_YEARS, "WNBA", 0)
    monkeypatch.setitem(league.MAX_OWN_MISS, "WNBA", 60.0)
    league.refit(wnba)
    assert piloted == [1, 1]


def test_a_refit_is_refused_while_the_store_lacks_the_games_of_the_leagues_own_years(
    store, monkeypatch
):
    monkeypatch.setattr(usage, "read_box", lambda code: BOX[BOX["game_id"] == LAST.game_id])

    for code, years in league.FIT_YEARS.items():
        since = LAST.date - pd.DateOffset(years=years)
        short = SimpleNamespace(gamelog=LOG, league=code)
        asked = f"games since {since:%Y-%m-%d}, under 90%: .* --league {code}`"
        with pytest.raises(RefitRefused, match=asked):
            league.refit(short)


def test_a_refit_is_due_without_a_table_and_each_week_that_brought_games(store):
    monday = pd.Timestamp("2026-11-16")
    assert monday.weekday() == league.REFIT_WEEKDAY
    assert league.held_fit("NBA") is None
    assert league.due(store.stat_data, monday) == "no table yet"

    hold(
        layout=league.TABLE_LAYOUT,
        fitted_at="2026-11-15T23:00:00",
        through="2026-11-09",
    )
    assert league.held_fit("NBA")["through"] == "2026-11-09"
    # Each league's table is its own.
    assert league.held_fit("WNBA") is None
    assert league.due(store.stat_data, monday) == (
        f"games through {LAST.date:%Y-%m-%d} have come in, its fit read to 2026-11-09"
    )
    hold(
        layout=league.TABLE_LAYOUT,
        fitted_at="2026-11-16T00:00:00",
        through="2026-11-09",
    )
    assert league.due(store.stat_data, monday) is None
    hold(
        layout=league.TABLE_LAYOUT,
        fitted_at="2026-11-15T23:00:00",
        through=f"{LAST.date:%Y-%m-%d}",
    )
    assert league.due(store.stat_data, monday) is None
    hold(
        layout=league.TABLE_LAYOUT - 1,
        fitted_at="2026-11-16T00:00:00",
        through="2026-11-09",
    )
    assert "layout" in league.due(store.stat_data, monday)


def test_a_games_closing_totals_are_each_books_last_quote_before_its_tip(store, monkeypatch):
    games = games_of(HISTORY.teams, "NBA")

    lines = league.closing_lines(HISTORY, store.starts)

    assert lines.index.tolist() == [game.game_id for game in games]
    assert lines.loc[LAST.game_id, ["away", "home"]].tolist() == [
        BOOKS["AWY"],
        BOOKS["HOM"],
    ]
    assert lines["home_win"].isna().all()
    # With no stored start, every quote of its date counts: the one made in the game too.
    unknown = store.starts.drop(LAST.game_id)
    untimed = league.closing_lines(HISTORY, unknown)
    assert untimed.at[LAST.game_id, "home"] == pytest.approx((BOOKS["HOM"] - 1 + 130) / 2)
    assert untimed.at[game_id(0), "home"] == BOOKS["HOM"]
    # No book quotes a WNBA team at the home team's 114 before a game.
    assert league.closing_lines(replace(HISTORY, league="WNBA"), store.starts).empty
    # Nor is a line read from before the day a league's archived ones are sound.
    monkeypatch.setitem(league.LINED_SINCE, "NBA", game_date(2))
    sound = league.closing_lines(HISTORY, store.starts)
    assert sound.index.tolist() == [game.game_id for game in games[2:]]


def test_a_report_takes_the_gamelogs_team_codes_and_player_ids():
    names = pd.Series({7: "Nikola Jokić", 8: "Jalen Brunson"})
    report = pd.DataFrame(
        [
            ("NY", "Jalen Brunson", "Out"),
            ("DEN", "Nikola Jokic", "Day-To-Day"),
            ("GS", "A Rookie", "Out"),
        ],
        columns=REPORT_COLUMNS,
    )

    named = past.resolved(names, report, TEAM_ABBR_FIXUPS)

    assert named["team"].tolist() == ["NYK", "DEN", "GSW"]
    assert named["player id"].tolist()[:2] == [8, 7] and np.isnan(named["player id"].iloc[2])
    assert named["status"].tolist() == report["status"].tolist()


def played_before(day: pd.Timestamp) -> History:
    """``HISTORY`` cut to the games before ``day``, by the team rows a report is read for."""
    games = HISTORY.players.loc[HISTORY.players["game_date"] < day, "game_id"]
    return replace(HISTORY, teams=HISTORY.teams[HISTORY.teams["game_id"].isin(games)])


def test_each_games_report_is_the_one_a_run_that_long_before_its_tip_read(store):
    lead = pd.Timedelta(hours=3)
    store.reports[tip(GAMES - 1) - lead] = [("HOM", player_name("HOM", 0), "Day-To-Day")]
    store.reports[tip(GAMES - 1)] = [("HOM", player_name("HOM", 0), "Out")]
    # The feed was down before one game, and another has no stored start.
    store.reports[tip(2) - lead] = []
    starts = store.starts.drop(game_id(3))
    earlier = played_before(game_date(GAMES - 1) + pd.Timedelta(days=1))

    def captured(history, starts, lead):
        return past.captured_reports("NBA", history, starts, lead, TEAM_ABBR_FIXUPS)

    reports, reported = captured(earlier, starts, lead)

    assert reported == [game_id(n) for n in range(GAMES) if n not in (2, 3)]
    assert reports.columns.tolist() == ["game_id", "team", "player id", "status"]
    named = reports.dropna(subset="player id").to_dict("records")
    assert named == [
        {
            "game_id": LAST.game_id,
            "team": "HOM",
            "player id": STAR_ID,
            "status": "Day-To-Day",
        }
    ]
    # A history cut at a date reads no report of a later game.
    cut = played_before(game_date(4))
    _, before = captured(cut, starts, lead)
    assert before == [game_id(0), game_id(1)]
    none, nothing = captured(cut, starts.iloc[:0], lead)
    assert none.empty and none.columns.tolist() == [
        "game_id",
        "team",
        "player id",
        "status",
    ]
    assert nothing == []


def test_a_history_row_under_underdogs_own_code_for_a_team_names_the_schedules_game():
    night = pd.Timestamp("2026-12-10")
    games = [
        Game("NBA", "clippers", night, 2026, "LAC", "LAL"),
        Game("NBA", "cup", night, 2026, "NYK", "SAS"),
    ]
    teams = ["LA", "LAL", "LAC", "NY", "SA", "NYK"]
    offers = pd.DataFrame({"Date": "2026-12-10", "Team": teams})

    named = named_games(games, offers, BOARD_TEAMS["NBA"])

    assert named.tolist() == ["clippers"] * 3 + ["cup"] * 3


def test_the_archives_older_wnba_lines_are_read_under_the_gamelogs_codes():
    """The archive holds the WNBA's game lines of 2022 to 2024 under the books' own codes."""
    stored = pd.DataFrame({"entity": ["CONN", "LV", "NY", "SEA"], "ev": 80.0})
    archive = SimpleNamespace(get_team_quotes=lambda code, market, dates: stored)

    read = {code: line_quotes(archive, code, set())["entity"].tolist() for code in ("WNBA", "NBA")}

    assert read == {"WNBA": ["CON", "LVA", "NYL", "SEA"], "NBA": ["CONN", "LV", "NY", "SEA"]}


def scheduled(game: str, away: str, home: str, start: str = "2026-12-12T00:30:00Z") -> dict:
    return {
        "gameId": game,
        "gameDateEst": "2026-12-11T00:00:00Z",
        "gameDateTimeUTC": start,
        "awayTeam": {"teamTricode": away},
        "homeTeam": {"teamTricode": home},
    }


def test_the_seasons_games_are_the_schedules_counted_ones_under_the_gamelogs_codes(monkeypatch):
    asked = []
    listed = [
        scheduled("0012600001", "BOS", "DEN"),
        scheduled("0022600300", "NOP", "UTA"),
        scheduled("0042600101", "BOS", "NYK", ""),
        scheduled("0052600001", "MIA", "CHI"),
        scheduled("0062600001", "", ""),
        scheduled("0062600002", "OKC", "SAS"),
        scheduled("0032600001", "EST", "WST"),
        scheduled("0022600301", "DEN", "NOP"),
    ]
    monkeypatch.setattr(
        live.nba_client,
        "schedule_games",
        lambda code, season: asked.append((code, season)) or listed,
    )
    live._scheduled.cache_clear()
    stat_data = SimpleNamespace(season="2025-26", gamelog=LOG, league="NBA")

    games = live.games(stat_data)

    assert asked == [("NBA", "2026-27")]
    assert [game.game_id for game in games] == [
        "0022600300", "0042600101", "0052600001", "0062600002", "0022600301",
    ]  # fmt: skip
    assert (games[-1].away, games[-1].home) == ("DEN", "NO")
    first, playoff = games[0], games[1]
    assert (first.away, first.home, first.season) == ("NO", "UTA", 2026)
    assert first.date == pd.Timestamp("2026-12-11")
    assert first.start == pd.Timestamp("2026-12-12 00:30")
    assert first.league == "NBA" and not first.playoff
    assert playoff.playoff and playoff.start is None
    assert games[2].playoff and not games[3].playoff
    # Every platform of a run asks, and the schedule is read once.
    assert live.games(stat_data) is games and len(asked) == 1
    # A season the code names past the gamelog's is the one asked for.
    live.games(SimpleNamespace(season="2027-28", gamelog=LOG, league="NBA"))
    assert asked[-1] == ("NBA", "2027-28")
    # The WNBA's season is a year, its ids lead otherwise, and its Cup final is no playoff.
    listed[:] = [
        scheduled("1012600001", "PHO", "SEA"),
        scheduled("1022600001", "PHO", "SEA"),
        scheduled("1032600001", "EST", "WST"),
        scheduled("1042600101", "LVA", "PHO"),
        scheduled("1052600001", "IND", "MIN"),
    ]
    yearly = LOG.assign(SEASON_YEAR="2026")
    summer = live.games(SimpleNamespace(season=2026, gamelog=yearly, league="WNBA"))
    assert asked[-1] == ("WNBA", "2026")
    assert [(game.game_id, game.playoff) for game in summer] == [
        ("1022600001", False), ("1042600101", True), ("1052600001", False),
    ]  # fmt: skip
    opener = summer[0]
    assert (opener.league, opener.away, opener.home, opener.season) == ("WNBA", "PHX", "SEA", 2026)
    live._scheduled.cache_clear()


def test_the_nights_health_check_names_a_wnba_game_its_store_still_lacks(
    store, monkeypatch, tmp_path
):
    """The check reads the WNBA as it does any simulated league: a game of its schedule the
    play-by-play store has not taken in nine days on is a developer's.
    """
    monkeypatch.setattr(
        live.nba_client,
        "schedule_games",
        lambda code, season: [scheduled("1022600001", "PHO", "SEA")],
    )
    live._scheduled.cache_clear()
    monkeypatch.setattr(monitor, "SIM_REPLAY_DIR", tmp_path / "sim_replay")
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    monkeypatch.setattr(health, "SIM_HEALTH_PATH", tmp_path / "sim_health.parquet")
    monkeypatch.setattr(health, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(health, "CURRENT_OFFERS_PATH", tmp_path / "current_offers.parquet")
    monkeypatch.setattr(inputs, "INJURY_CAPTURE_DIR", tmp_path / "injuries")
    wnba = SimpleNamespace(season=2026, gamelog=LOG.assign(SEASON_YEAR="2026"), league="WNBA")

    said = health.check({"WNBA": wnba}, pd.Timestamp("2026-12-20 09:00"))

    live._scheduled.cache_clear()
    assert said == ("Simulation health: WNBA developer: period store; watch: games not replayed")
    row = pd.read_parquet(health.SIM_HEALTH_PATH).query("check == 'period store'").iloc[0]
    assert row["league"] == "WNBA" and row["detail"].startswith("PHX@SEA of 2026-12-11")


@pytest.fixture
def loaded(store, monkeypatch, tmp_path):
    """The league a run loads, with a lineup sheet and an injury report to read."""
    league.refit(store.stat_data)
    sheet = pd.DataFrame(
        {
            "game_id": [LAST.game_id, LAST.game_id, "another game"],
            # The sheet writes a team by the league's code, which the gamelog's may differ from.
            "team": ["HME", "HOM", "AWY"],
            "person_id": [CENTER, player_id("HOM", 1), player_id("AWY", 0)],
            "roster_status": ["Inactive", "Active", "Inactive"],
            "more": 0,
        }
    )
    sheet.to_parquet(tmp_path / "lineups.parquet")
    captures = {"at": pd.Timestamp("2026-01-01"), "asked": []}

    def newest_capture(folder, at):
        captures["asked"].append((folder, at))
        return tmp_path / "lineups.parquet" if at >= captures["at"] else None

    monkeypatch.setattr(live, "newest_capture", newest_capture)
    monkeypatch.setitem(live.TEAM_CODES, "NBA", {"HME": "HOM"})
    monkeypatch.setattr(
        live,
        "listed_statuses",
        lambda code, at: report(
            [
                ("HOM", player_name("HOM", 0), "Day-To-Day"),
                ("HOM", player_name("HOM", 4), "Day-To-Day"),
                ("AWY", player_name("AWY", 1), "Suspension"),
            ]
        ),
    )
    held = league.load(store.stat_data)
    by_lead = [
        shares | {"listed": {"Day-To-Day": chance}}
        for shares, chance in zip(held.rates["play_share"]["by_lead"], (0.2, 0.5, 0.7), strict=True)
    ]
    held.rates["play_share"]["by_lead"] = by_lead
    return SimpleNamespace(league=held, captures=captures)


@pytest.mark.slow
def test_a_runs_inputs_sit_whom_the_lineup_sheet_lists_inactive_whatever_the_report(loaded):
    game = Game("NBA", LAST.game_id, LAST.date, 2026, "AWY", "HOM", start=tip(GAMES - 1))
    at = game.start - pd.Timedelta(hours=3)

    inputs = live.inputs(live.as_of(loaded.league, LAST.date), game, at)

    chance = dict(zip(inputs.players, inputs.play_chance, strict=True))
    # The star plays at the share day-to-day players did three hours out.
    assert chance[player_name("HOM", 0)] == 0.5
    assert chance[player_name("HOM", 4)] == 0.0
    assert chance[player_name("AWY", 1)] == 0.0
    assert chance[player_name("HOM", 1)] == 1.0 and chance[player_name("AWY", 0)] == 1.0
    folder, asked_at = loaded.captures["asked"][-1]
    assert folder.name == "NBA" and asked_at == at
    # By the tip the share is the tip's; with no start, the longest lead's.
    by_tip = live.inputs(live.as_of(loaded.league, LAST.date), game, game.start)
    assert by_tip.play_chance[by_tip.players.index(player_name("HOM", 0))] == 0.2
    untimed = Game("NBA", LAST.game_id, LAST.date, 2026, "AWY", "HOM")
    unknown = live.inputs(live.as_of(loaded.league, LAST.date), untimed, at)
    assert unknown.play_chance[unknown.players.index(player_name("HOM", 0))] == 0.7


@pytest.mark.slow
def test_a_sheet_listing_nobody_out_for_the_game_leaves_the_report_alone(
    loaded, monkeypatch, tmp_path
):
    """The morning's sheet lists no one of the game inactive: the report alone sits a player,
    and joining it to the sheet's no rows rides no pandas rule for an empty frame."""
    sheet = pd.read_parquet(tmp_path / "lineups.parquet")
    sheet.assign(roster_status="Active").to_parquet(tmp_path / "lineups.parquet")
    # A stored capture reads back with string columns, where the sheet's are object.
    listed = report([("HOM", player_name("HOM", 0), "Day-To-Day"), *ELSEWHERE]).astype(
        {"team": "string", "status": "string"}
    )
    monkeypatch.setattr(live, "listed_statuses", lambda code, at: listed)
    game = Game("NBA", LAST.game_id, LAST.date, 2026, "AWY", "HOM", start=tip(GAMES - 1))
    at = game.start - pd.Timedelta(hours=3)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        inputs = live.inputs(live.as_of(loaded.league, LAST.date), game, at)

    chance = dict(zip(inputs.players, inputs.play_chance, strict=True))
    assert chance[player_name("HOM", 0)] == 0.5
    assert chance[player_name("HOM", 4)] == 1.0


@pytest.fixture
def short_walk(store, monkeypatch):
    """The walk cut to its wiring: a few simulated games each, and one posted line."""
    monkeypatch.setattr(
        validate, "simulate_game", lambda *args, **_: simulate_game(*args, n_sims=200)
    )
    posted = pd.DataFrame(
        {
            "Date": f"{LAST.date:%Y-%m-%d}",
            "Player": [player_name("HOM", 0), "nobody listed"],
            "market": "PTS",
            "Line": 20.5,
            "Result": 31.0,
            "Odds": 0.5,
        }
    )
    asked = []
    monkeypatch.setattr(gates, "posted_lines", lambda *args: asked.append(args) or posted)
    return SimpleNamespace(store=store, asked=asked)


@pytest.mark.slow
def test_a_listed_walk_replays_each_game_on_the_roster_its_report_implied(short_walk, monkeypatch):
    fitted_on = []

    def play_shares(history, starts):
        fitted_on.append(history)
        return league.play_shares(history, starts)

    monkeypatch.setattr(walk, "play_shares", play_shares)
    leads = []
    monkeypatch.setattr(
        walk, "at_lead", lambda shares, lead: leads.append(lead) or past.at_lead(shares, lead)
    )
    short_walk.store.reports[tip(GAMES - 1)] = [("HOM", player_name("HOM", 0), "Out")]
    since = game_date(GAMES - 2)

    frames = walk.walk("NBA", since, LAST.date, LOG, listed=True)

    # Each game's shares are those of the lead its report was read at.
    assert leads == [walk.LISTED_LEAD] * 2

    # The shares are fitted on the games before the first one scored.
    (earlier,) = fitted_on
    assert earlier.players["game_date"].max() == game_date(GAMES - 3)
    assert earlier.teams["game_date"].max() == game_date(GAMES - 3)
    # Ruled out of the last game, the star is simulated sitting it, so his line goes
    # unpriced. He went on to play, and the frames still hold what he did.
    (line,) = frames["posted"].to_dict("records")
    assert line["Result"] == 31.0 and np.isnan(line["P"])
    points = frames["players"].query("market == 'PTS' and segment == 'full'")
    simulated = points.set_index(["game_id", "Player"])["EV"]
    assert np.isnan(simulated[LAST.game_id, player_name("HOM", 0)])
    assert simulated[game_id(GAMES - 2), player_name("HOM", 0)] > 0
    assert simulated[LAST.game_id, player_name("HOM", 1)] > 0
