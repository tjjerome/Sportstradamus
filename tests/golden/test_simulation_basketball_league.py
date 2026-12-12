"""The NBA's weekly table, live inputs and walk, on a made-up league's store."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import BOARD_TEAMS, remove_accents
from sportstradamus.simulation import anchor, gates, validate, weekly
from sportstradamus.simulation.basketball import fit, league, live, usage, walk
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.history import (
    TIERS,
    games_of,
    load_history,
    past_roster,
)
from sportstradamus.simulation.basketball.inputs import build_inputs
from sportstradamus.simulation.basketball.pregame import USAGE_START
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.inputs import REPORT_COLUMNS, Game, named_games
from sportstradamus.simulation.run import SEED, key_rng, simulate_game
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
HISTORY = load_history(BOX, LOG)
GAMES = sum(SEASON_GAMES)
LAST = Game("NBA", game_id(GAMES - 1), game_date(GAMES - 1), 2026, "AWY", "HOM")
STAR = player_id("HOM", 0)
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
                (game_date(number), team, "early", total - 1, tip(number) - pd.Timedelta(hours=1)),
                (game_date(number), team, "late", total + 1, tip(number) - pd.Timedelta(minutes=5)),
                (game_date(number), team, "late", 130.0, tip(number) + pd.Timedelta(hours=1)),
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
    reports, starts = {}, pd.Series({game_id(number): tip(number) for number in range(GAMES)})
    (tmp_path / "nba").mkdir()
    LOG.to_parquet(tmp_path / "nba" / "gamelog.parquet")
    monkeypatch.setattr(usage, "read_box", lambda code: BOX)
    monkeypatch.setattr(usage, "read_store", lambda code: (events, events.iloc[:1]))
    monkeypatch.setattr(fit, "fit", lambda events, stints, usual, code: dict(PLAY_TABLES))
    monkeypatch.setattr(league, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(league, "TABLE_PATH", tmp_path / "nba" / "sim_tables.json")
    monkeypatch.setattr(weekly, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(league, "game_starts", lambda code, asked: starts)
    monkeypatch.setattr(league, "Archive", lambda: SimpleNamespace(get_team_quotes=quotes))
    monkeypatch.setattr(
        league, "listed_statuses", lambda code, at: report(reports.get(at, ELSEWHERE))
    )
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 2)
    monkeypatch.setattr(league, "CAPTURED_GAMES", 4)
    monkeypatch.setattr(anchor, "PILOT_SIMS", 100)
    # The made-up book stands some points off what the made-up league scores.
    monkeypatch.setattr(league, "MAX_OWN_MISS", 30.0)
    # A dozen random games part home from away by more than two pilots can be read at.
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: 0.02)
    return SimpleNamespace(
        stat_data=SimpleNamespace(gamelog=LOG, season="2025-26"), reports=reports, starts=starts
    )


def held_table() -> dict:
    return json.loads(league.TABLE_PATH.read_text())


def hold(**fitted) -> None:
    league.TABLE_PATH.write_text(json.dumps({"fitted": fitted}))


def test_refit_writes_the_table_a_run_loads(store, monkeypatch):
    edge_fit, weight_fit, plays_fit, form_fit, pull_fit, lean_fit = [], [], [], [], [], []
    monkeypatch.setattr(fit, "fit", lambda *args: plays_fit.append(args) or dict(PLAY_TABLES))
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
    assert [shares["last_game"] for shares in rates["play_share"]["by_lead"]] == [[1.0] * TIERS] * 3
    assert set(rates["half_life"]) == {"usage", "seconds", "skill", "team"}
    assert rates["rate"]["pace"] == pytest.approx(
        HISTORY.teams["game plays"].sum() / HISTORY.teams["paced seconds"].sum()
    )
    # The league tables are the store's, with the court-time ones the games' own.
    assert set(table["plays"]) == {*PLAY_TABLES, *ADDED_TABLES}
    assert table["plays"]["charge"] == PLAY_TABLES["charge"]
    assert len(table["plays"]["minutes_stretch"]) == TIERS
    assert loaded.tables.minutes_spread.shape == (TIERS,)
    assert loaded.tables.pace_sd == pytest.approx(table["plays"]["pace_sd"])
    assert plays_fit[0][2][STAR] == pytest.approx(LISTED_MINUTES[0] * 60)
    # Form's spread is read off the pilots, drawn at the start, beside how wide the lined
    # games' points spread around the book's; the lead's pull is then solved at it.
    start = league.FORM_START
    (form_pilots, drawn_at, seen), points = form_fit[0], HISTORY.teams.set_index("team")["PTS"]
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
    # his points in the game played.
    ((units, usage_at),) = lean_fit
    assert usage_at == USAGE_START and loaded.tables.usage_sd == pytest.approx(0.19)
    assert table["plays"]["usage_sd"] == pytest.approx(0.19)
    last, star = pilots[1], pilots[1].players.index(player_name("HOM", 0))
    on, mates = last.played[:, star], last.side == last.side[star]
    scored = HISTORY.players.set_index(["game_id", "player id"]).at[(LAST.game_id, STAR), "PTS"]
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
    (_, _, book, played), points = weight_fit[0], HISTORY.teams.set_index(["game_id", "team"])
    assert rates["book_weight"] == 0.75
    assert book.tolist() == [[BOOKS["AWY"], BOOKS["HOM"]]] * 2
    assert played.tolist() == [
        [points.at[(game_id(number), "AWY"), "PTS"], points.at[(game_id(number), "HOM"), "PTS"]]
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


def test_refit_refuses_a_store_that_lacks_too_many_of_the_gamelogs_games(store, monkeypatch):
    held = BOX[BOX["game_id"].isin([game_id(number) for number in range(GAMES - 2)])]
    monkeypatch.setattr(usage, "read_box", lambda code: held)

    with pytest.raises(RefitRefused, match=r"holds 88% of the gamelog's 16 games.*backfill"):
        league.refit(store.stat_data)

    assert not league.TABLE_PATH.exists()
    # A game short of the share still fits.
    monkeypatch.setattr(league, "STORED_SHARE", 14 / 16)
    league.refit(store.stat_data)
    assert held_table()["fitted"]["through"] == f"{game_date(GAMES - 3):%Y-%m-%d}"


def test_refit_counts_only_the_gamelogs_games_of_the_years_fitted_on(store, monkeypatch):
    old = LOG[LOG["GAME_ID"] == game_id(0)].assign(GAME_ID="long ago", GAME_DATE="2023-01-01")
    store.stat_data.gamelog = pd.concat([old, LOG], ignore_index=True)
    monkeypatch.setattr(league, "STORED_SHARE", 1.0)

    league.refit(store.stat_data)

    assert league.TABLE_PATH.exists()


def test_refit_refuses_where_the_injury_captures_reach_too_few_games(store, monkeypatch):
    monkeypatch.setattr(league, "CAPTURED_GAMES", GAMES + 1)

    with pytest.raises(RefitRefused, match=rf"cover {GAMES} stored games 0 h before"):
        league.refit(store.stat_data)

    assert not league.TABLE_PATH.exists()
    # As many as the floor asks are enough.
    monkeypatch.setattr(league, "CAPTURED_GAMES", GAMES)
    league.refit(store.stat_data)
    assert league.TABLE_PATH.exists()


def test_the_pulls_and_the_home_gap_are_read_off_the_last_years_alone(store, monkeypatch):
    foretold, gaps, forms, fit_pulls = [], [], [], league.fit_pulls
    monkeypatch.setattr(
        league, "fit_pulls", lambda *args: foretold.append(args[2]) or fit_pulls(*args)
    )
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: gaps.append(gap) or 0.02)
    monkeypatch.setattr(anchor, "fit_form", lambda *args: forms.append(args) or 0.07)
    # No year at all: the last day's games alone.
    monkeypatch.setattr(league, "FIT_YEARS", 0)

    league.refit(store.stat_data)

    points = HISTORY.teams.set_index(["game_id", "team"])["PTS"]
    assert foretold == [LAST.date]
    # The pilots are of those years' lined games, whose points alone say how wide a team's
    # spread around the book's: one game's spread by nothing.
    ((pilots, _, seen),) = forms
    assert len(pilots) == 1 and seen == 0.0
    assert gaps == [
        pytest.approx(np.log(points[LAST.game_id, "HOM"] / points[LAST.game_id, "AWY"]) / 2)
    ]


def test_the_pilots_are_the_last_games_a_book_lined(store, monkeypatch):
    weight_fit, closing = [], league.closing_lines
    monkeypatch.setattr(
        league, "closing_lines", lambda games, starts: closing(games, starts).drop(LAST.game_id)
    )
    monkeypatch.setattr(anchor, "fit_book_weight", lambda *args: weight_fit.append(args) or 0.75)

    league.refit(store.stat_data)

    (_, _, _, played), points = weight_fit[0], HISTORY.teams.set_index(["game_id", "team"])
    assert played.tolist() == [
        [points.at[(game_id(number), "AWY"), "PTS"], points.at[(game_id(number), "HOM"), "PTS"]]
        for number in (GAMES - 3, GAMES - 2)
    ]


def test_refit_refuses_pilots_that_miss_the_books_totals_by_too_much(store, monkeypatch):
    monkeypatch.setattr(league, "MAX_OWN_MISS", 0.0)

    with pytest.raises(RefitRefused, match="miss the book's"):
        league.refit(store.stat_data)


def test_usage_is_read_off_each_player_who_played_over_the_simulated_games_he_played(
    monkeypatch,
):
    """Away: a starter who sat a third of his simulated games, and a reserve who played in
    too few of them to part his team's three leans; home: one who sat the game played."""
    rng, sims = np.random.default_rng(0), 60
    played = np.ones((sims, 6), dtype=bool)
    played[::3, 0] = False
    played[4:, 2] = False
    pilot = SimpleNamespace(
        players=("A0", "A1", "A2", "H0", "H1", "H2"),
        side=np.array([0, 0, 0, 1, 1, 1]),
        played=played,
        box=rng.integers(0, 30, (sims, 6, len(pl.STATS))),
        lean=rng.standard_normal((sims, 6)),
    )
    names = pd.Series({1: "A0", 2: "A1", 3: "A2", 4: "H0", 5: "H1", 6: "H2"})
    seconds = [1500, 900, 60, 0, 1800, 1200]
    history = SimpleNamespace(
        names=names,
        players=pd.DataFrame(
            {"game_id": "g1", "player id": names.index, "seconds": seconds, "PTS": range(6)}
        ),
    )
    fits = []
    monkeypatch.setattr(anchor, "fit_lean", lambda *args: fits.append(args) or 0.2)

    assert league._usage_spread([pilot], [SimpleNamespace(game_id="g1")], history) == 0.2

    ((units, drawn_at),) = fits
    assert drawn_at == USAGE_START and [seen for *_, seen in units] == [0, 1, 4, 5]
    starter, on = units[0], played[:, 0]
    assert np.array_equal(starter[0], pilot.box[on, 0, pl.PTS])
    assert np.array_equal(starter[1], pilot.lean[on][:, :3])
    assert np.array_equal(units[2][1], pilot.lean[:, 3:])


def test_a_games_halves_leave_out_its_overtime_and_a_game_no_book_lined():
    # The last game goes to an overtime the home team wins by ten.
    extra = HISTORY.periods[
        (HISTORY.periods["game_id"] == LAST.game_id) & (HISTORY.periods["period"] == 4)
    ].assign(period=5)
    extra["PTS"] += np.where(extra["team"] == "HOM", 10, 0)
    longer = replace(HISTORY, periods=pd.concat([HISTORY.periods, extra], ignore_index=True))
    lined = pd.DataFrame({"away": 110.0, "home": 114.0}, index=[game_id(0), LAST.game_id])

    halves = league._halves(longer, lined)

    assert halves.index.tolist() == [game_id(0), LAST.game_id]
    pd.testing.assert_frame_equal(halves, league._halves(HISTORY, lined))


def test_a_refit_is_due_without_a_table_and_each_week_that_brought_games(store):
    monday = pd.Timestamp("2026-11-16")
    assert monday.weekday() == league.REFIT_WEEKDAY
    assert league.held_fit() is None
    assert league.due(store.stat_data, monday) == "no table yet"

    hold(layout=league.TABLE_LAYOUT, fitted_at="2026-11-15T23:00:00", through="2026-11-09")
    assert league.held_fit()["through"] == "2026-11-09"
    assert league.due(store.stat_data, monday) == (
        f"games through {LAST.date:%Y-%m-%d} have come in, its fit read to 2026-11-09"
    )
    hold(layout=league.TABLE_LAYOUT, fitted_at="2026-11-16T00:00:00", through="2026-11-09")
    assert league.due(store.stat_data, monday) is None
    hold(
        layout=league.TABLE_LAYOUT,
        fitted_at="2026-11-15T23:00:00",
        through=f"{LAST.date:%Y-%m-%d}",
    )
    assert league.due(store.stat_data, monday) is None
    hold(layout=league.TABLE_LAYOUT - 1, fitted_at="2026-11-16T00:00:00", through="2026-11-09")
    assert "layout" in league.due(store.stat_data, monday)


def test_the_stored_games_are_the_boxs_under_the_gamelogs_dates(store, monkeypatch):
    held = BOX[BOX["game_id"] != game_id(1)]
    monkeypatch.setattr(usage, "read_box", lambda code: held)

    stored = league.stored_games()

    assert stored["game_id"].tolist() == [game_id(n) for n in range(GAMES) if n != 1]
    assert stored["game_date"].tolist() == [game_date(n) for n in range(GAMES) if n != 1]


def test_the_nightly_update_fetches_nothing_and_names_the_gamelogs_newest_season(store):
    assert league.update(store.stat_data) == 2026


def test_a_games_closing_totals_are_each_books_last_quote_before_its_tip(store):
    games = games_of(HISTORY.teams)

    lines = league.closing_lines(games, store.starts)

    assert lines.index.tolist() == [game.game_id for game in games]
    assert lines.loc[LAST.game_id, ["away", "home"]].tolist() == [BOOKS["AWY"], BOOKS["HOM"]]
    assert lines["home_win"].isna().all()
    # With no stored start, every quote of its date counts: the one made in the game too.
    unknown = store.starts.drop(LAST.game_id)
    untimed = league.closing_lines(games, unknown)
    assert untimed.at[LAST.game_id, "home"] == pytest.approx((BOOKS["HOM"] - 1 + 130) / 2)
    assert untimed.at[game_id(0), "home"] == BOOKS["HOM"]


def test_a_game_no_book_quoted_inside_the_band_has_no_closing_line(store, monkeypatch):
    def far_out(code: str, market: str, dates: set) -> pd.DataFrame:
        held = quotes(code, market, dates)
        last = held["game_date"] == LAST.date
        return held.assign(ev=held["ev"].where(~last, league.TEAM_TOTAL_BAND[1] + 1))

    asked = []
    monkeypatch.setattr(
        league,
        "Archive",
        lambda: SimpleNamespace(get_team_quotes=lambda *args: asked.append(args) or far_out(*args)),
    )

    lines = league.closing_lines(games_of(HISTORY.teams), store.starts)

    assert LAST.game_id not in lines.index and len(lines) == GAMES - 1
    assert asked == [("NBA", "Totals", {game_date(number) for number in range(GAMES)})]


def test_a_report_takes_the_gamelogs_team_codes_and_player_ids():
    names = pd.Series({7: "Nikola Jokić", 8: "Jalen Brunson"})
    history = SimpleNamespace(names=names)
    report = pd.DataFrame(
        [
            ("NY", "Jalen Brunson", "Out"),
            ("DEN", "Nikola Jokic", "Day-To-Day"),
            ("GS", "A Rookie", "Out"),
        ],
        columns=REPORT_COLUMNS,
    )

    named = league.resolved(history, report)

    assert named["team"].tolist() == ["NYK", "DEN", "GSW"]
    assert named["player id"].tolist()[:2] == [8, 7] and np.isnan(named["player id"].iloc[2])
    assert named["status"].tolist() == report["status"].tolist()


def test_each_games_report_is_the_one_a_run_that_long_before_its_tip_read(store):
    lead = pd.Timedelta(hours=3)
    store.reports[tip(GAMES - 1) - lead] = [("HOM", player_name("HOM", 0), "Day-To-Day")]
    store.reports[tip(GAMES - 1)] = [("HOM", player_name("HOM", 0), "Out")]
    # The feed was down before one game, and another has no stored start.
    store.reports[tip(2) - lead] = []
    starts = store.starts.drop(game_id(3))
    earlier = walk._before(
        HISTORY, HISTORY.players["game_date"] < game_date(GAMES - 1) + pd.Timedelta(days=1)
    )

    reports, reported = league.captured_reports(earlier, starts, lead)

    assert reported == [game_id(n) for n in range(GAMES) if n not in (2, 3)]
    assert reports.columns.tolist() == ["game_id", "team", "player id", "status"]
    named = reports.dropna(subset="player id").to_dict("records")
    assert named == [
        {"game_id": LAST.game_id, "team": "HOM", "player id": STAR, "status": "Day-To-Day"}
    ]
    # A history cut at a date reads no report of a later game.
    cut = walk._before(HISTORY, HISTORY.players["game_date"] < game_date(4))
    _, before = league.captured_reports(cut, starts, lead)
    assert before == [game_id(0), game_id(1)]
    none, nothing = league.captured_reports(cut, starts.iloc[:0], lead)
    assert none.empty and none.columns.tolist() == ["game_id", "team", "player id", "status"]
    assert nothing == []


def test_the_play_shares_are_fitted_at_each_lead_with_the_whole_team_one_group(store):
    # The star sits the last game, named out by the tip and day-to-day three hours before;
    # the center, unnamed, sits it too.
    sat = (BOX["game_id"] == LAST.game_id) & BOX["player"].isin([STAR, CENTER])
    history = load_history(
        BOX[~sat], LOG[~((LOG["GAME_ID"] == LAST.game_id) & LOG["PLAYER_ID"].isin([STAR, CENTER]))]
    )
    store.reports[tip(GAMES - 1)] = [("HOM", player_name("HOM", 0), "Out")]
    store.reports[tip(GAMES - 1) - pd.Timedelta(hours=3)] = [
        ("HOM", player_name("HOM", 0), "Day-To-Day")
    ]

    shares = league.play_shares(history, store.starts)

    assert shares["lead_hours"] == [0.0, 3.0, 8.0]
    at_tip, earlier, longest = shares["by_lead"]
    assert at_tip["listed"] == {} and earlier["listed"] == {"Day-To-Day": 0.0}
    # A guard out promotes a center: he counts among those a named teammate sat ahead of,
    # and never among his own tier's.
    assert at_tip["last_game"] == [1.0] * TIERS
    assert min(at_tip["promoted"]["last_game"]) < 1.0
    # Nobody named him eight hours out, so there he sat as one of his own tier.
    assert min(longest["last_game"]) < 1.0


def test_a_run_reads_the_shares_fitted_nearest_its_lead_and_the_longest_without_one():
    shares = {"lead_hours": [0.0, 3.0, 8.0], "by_lead": ["tip", "three", "eight"]}

    assert league.shares_at(shares, pd.Timedelta(minutes=80)) == "tip"
    assert league.shares_at(shares, pd.Timedelta(minutes=100)) == "three"
    assert league.shares_at(shares, pd.Timedelta(hours=5)) == "three"
    assert league.shares_at(shares, pd.Timedelta(hours=30)) == "eight"
    assert league.shares_at(shares, pd.Timedelta(hours=-1)) == "tip"
    assert league.shares_at(shares, None) == "eight"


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
    stat_data = SimpleNamespace(season="2025-26", gamelog=LOG)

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
    live.games(SimpleNamespace(season="2027-28", gamelog=LOG))
    assert asked[-1] == ("NBA", "2027-28")
    live._scheduled.cache_clear()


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
    monkeypatch.setattr(live, "TEAM_ABBR_FIXUPS", {"HME": "HOM"})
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


def test_a_run_before_any_lineup_sheet_reads_the_report_alone(loaded):
    loaded.captures["at"] = pd.Timestamp("2027-01-01")
    game = Game("NBA", LAST.game_id, LAST.date, 2026, "AWY", "HOM", start=tip(GAMES - 1))

    inputs = live.inputs(live.as_of(loaded.league, LAST.date), game, game.start)

    assert inputs.play_chance[inputs.players.index(player_name("HOM", 4))] == 0.2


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


def test_the_walk_replays_a_season_on_a_table_fitted_on_the_seasons_before_it(
    short_walk, monkeypatch
):
    fits = []

    def fit_tables(events, stints, history, lines, shares):
        fits.append((history, shares))
        return league.fit_tables(events, stints, history, lines, shares)

    monkeypatch.setattr(walk, "fit_tables", fit_tables)
    since = game_date(GAMES - 2)
    # The last game's line stands three points over the others'.
    closing = league.closing_lines

    def closing_lines(games, starts):
        lines = closing(games, starts)
        lines.loc[LAST.game_id, ["away", "home"]] += 3
        return lines

    monkeypatch.setattr(walk, "closing_lines", closing_lines)
    # The game before the two scored went to overtime, played by each team's first five.
    before_them = BOX[BOX["game_id"] == game_id(GAMES - 3)]
    extra = before_them[
        (before_them["period"] == 1) & before_them["player"].mod(100).lt(walk.plays.ON_COURT)
    ].assign(period=5, seconds=300.0)
    box = pd.concat([BOX, extra], ignore_index=True)
    monkeypatch.setattr(usage, "read_box", lambda code: box)

    frames = walk.walk(since, LAST.date, LOG)

    ((before, shares),) = fits
    assert shares is None and set(before.players["season"]) == {2025}
    assert set(before.teams["season"]) == {2025} and len(before.teams) == 2 * SEASON_GAMES[0]
    assert short_walk.asked == [("NBA", list(walk.ALL_MARKETS["NBA"]), since)]
    assert set(frames) == {"lines", "players", "posted", "games", "teams"}
    assert frames["games"]["game_id"].tolist() == [game_id(GAMES - 2)] * 2 + [LAST.game_id] * 2
    assert frames["games"]["book"].tolist() == [
        BOOKS["AWY"], BOOKS["HOM"], BOOKS["AWY"] + 3, BOOKS["HOM"] + 3,
    ]  # fmt: skip
    # A game's posted lines are those of its own players.
    assert frames["games"]["posted_lines"].tolist() == [0, 0, 1, 1]
    (line,) = frames["posted"].to_dict("records")
    assert line["Player"] == player_name("HOM", 0) and line["game_id"] == LAST.game_id
    assert 0 < line["P"] < 1
    star = frames["players"][frames["players"]["Player"] == player_name("HOM", 0)]
    assert set(star["market"]) == set(walk.ALL_MARKETS["NBA"])
    assert star["MeanYr"].notna().all()
    # What he did is the store's: his points, and his minutes off its seconds, the first
    # half's the first two periods'.
    his = BOX[(BOX["game_id"] == LAST.game_id) & (BOX["player"] == STAR)]
    did = star[star["game_id"] == LAST.game_id].set_index(["market", "segment"])["Result"]
    assert did["PTS", "full"] == his["PTS"].sum()
    assert did["PTS", "first"] == his.loc[his["period"] <= 2, "PTS"].sum()
    assert did["MIN", "full"] == pytest.approx(LISTED_MINUTES[0])
    assert did["MIN", "first"] == pytest.approx(LISTED_MINUTES[0] / 2)
    # His usual is his mean over the year before: the minutes he played, an overtime's
    # among them, and for a first half the first two periods'.
    usual = star[star["game_id"] == LAST.game_id].set_index(["market", "segment"])["MeanYr"]
    assert usual["MIN", "full"] == pytest.approx(LISTED_MINUTES[0] + 5 / (GAMES - 1))
    assert usual["MIN", "first"] == pytest.approx(LISTED_MINUTES[0] / 2)


def test_a_walk_replays_each_seasons_games_once_and_none_past_its_last_day(short_walk, monkeypatch):
    lines = league.closing_lines(games_of(HISTORY.teams), short_walk.store.starts)
    table = league.fit_tables(*usage.read_store("NBA"), HISTORY, lines, None)
    fits = []
    monkeypatch.setattr(walk, "fit_tables", lambda *args: fits.append(args[2]) or table)
    first = SEASON_GAMES[0]

    frames = walk.walk(game_date(first - 1), game_date(first), LOG)

    # The first season's last game on a table of nothing before it, the second's first on
    # the first season's.
    assert [set(before.players["season"]) for before in fits] == [set(), {2025}]
    assert frames["games"]["game_id"].tolist() == [game_id(first - 1)] * 2 + [game_id(first)] * 2


def test_a_player_who_sat_a_game_has_no_row_of_it(short_walk, monkeypatch):
    sat = (BOX["game_id"] == LAST.game_id) & (BOX["player"] == STAR)
    monkeypatch.setattr(usage, "read_box", lambda code: BOX[~sat])
    log = LOG[~((LOG["GAME_ID"] == LAST.game_id) & (LOG["PLAYER_ID"] == STAR))]

    frames = walk.walk(LAST.date, LAST.date, log)

    assert player_name("HOM", 1) in set(frames["players"]["Player"])
    assert player_name("HOM", 0) not in set(frames["players"]["Player"])


def test_a_walk_of_days_nothing_was_posted_for_keeps_the_lines_columns(short_walk, monkeypatch):
    none = pd.DataFrame(columns=["Date", "Player", "market", "Line", "Result", "Odds"])
    monkeypatch.setattr(gates, "posted_lines", lambda *args: none)

    frames = walk.walk(LAST.date, LAST.date, LOG)

    assert frames["posted"].empty and "market" in frames["posted"].columns
    assert frames["games"]["game_id"].tolist() == [LAST.game_id] * 2


def test_a_listed_walk_replays_each_game_on_the_roster_its_report_implied(short_walk, monkeypatch):
    fitted_on = []

    def play_shares(history, starts):
        fitted_on.append(history)
        return league.play_shares(history, starts)

    monkeypatch.setattr(walk, "play_shares", play_shares)
    leads = []
    monkeypatch.setattr(
        walk, "shares_at", lambda shares, lead: leads.append(lead) or league.shares_at(shares, lead)
    )
    short_walk.store.reports[tip(GAMES - 1)] = [("HOM", player_name("HOM", 0), "Out")]
    since = game_date(GAMES - 2)

    frames = walk.walk(since, LAST.date, LOG, listed=True)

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


def test_a_stored_game_reads_back_as_what_happened_and_one_not_stored_as_nothing(store):
    league.refit(store.stat_data)
    loaded = league.load(store.stat_data)
    inputs = build_inputs(loaded, LAST, past_roster(loaded.history, LAST))

    past = walk.played(loaded, LAST, inputs.players)

    team = HISTORY.teams.set_index(["game_id", "team"])
    assert past.score.tolist() == [
        team.at[(LAST.game_id, "AWY"), "PTS"],
        team.at[(LAST.game_id, "HOM"), "PTS"],
    ]
    assert 0 < past.first_score.sum() < past.score.sum()
    assert past.book is None and np.isnan(past.home_win) and past.offers.empty
    # Everyone listed appeared; each team's other slot holds the man the gamelog lacks.
    assert past.appeared.tolist() == [name.endswith("other") is False for name in inputs.players]
    points = walk.plays.STATS.index("PTS")
    assert past.box[:, points].sum() == past.score.sum()
    assert past.box[inputs.other, walk.plays.STATS.index("SEC")].tolist() == [120.0, 120.0]
    unplayed = Game("NBA", "not stored", LAST.date, 2026, "AWY", "HOM")
    assert walk.played(loaded, unplayed, inputs.players) is None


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
