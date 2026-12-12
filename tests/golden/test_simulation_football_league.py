"""Football's period store and weekly table, with nflverse answering in made-up plays."""

import json
import logging
from dataclasses import replace
from types import SimpleNamespace

import click
import nflreadpy as nflr
import numpy as np
import pandas as pd
import polars as pl
import pytest
import requests

from sportstradamus.helpers import key_rng
from sportstradamus.simulation import anchor, gates, validate, walks, weekly
from sportstradamus.simulation.football import (
    fit,
    league,
    plays,
    pregame,
    priors,
    usage,
    walk,
    weather,
)
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import (
    SHARED,
    TIERS,
    History,
    load_history,
    past_roster,
)
from sportstradamus.simulation.football.inputs import build_inputs
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import SEED, simulate_game
from sportstradamus.stats.weather_features import WEATHER_COLUMNS
from tests.golden.simulation_plays import (
    game_date,
    gamelog,
    gsis_ids,
    in_season,
    snap_counts,
    synthetic_pbp,
)

GAMES = 12
LAST = Game("NFL", f"g{GAMES - 1}", game_date(GAMES - 1), 2026, "AWY", "HOM")
REPORT_TYPES = {
    "season": pl.Int32,
    "week": pl.Int32,
    "team": pl.String,
    "gsis_id": pl.String,
    "report_status": pl.String,
}


# Every made-up game's stored forecast: fair in the open air, but for a storm every fourth
# game. The seasons are the same plays a year apart, so the storms fall on other games.
STORMS = [game % 4 == 1 for game in range(GAMES)] + [game % 4 == 2 for game in range(GAMES)]
FORECASTS = pd.DataFrame(
    {
        "weather wind": np.where(STORMS, 22.0, 6.0),
        "weather precip": np.where(STORMS, 3.0, 0.0),
        "weather temp": 50.0,
        "weather snow": 0.0,
        "weather lead": 1.0,
        "weather indoor": 0.0,
        "weather retractable": 0.0,
    },
    index=[f"g{game}{season}" for season in ("", "-2025") for game in range(GAMES)],
).reindex(columns=list(WEATHER_COLUMNS["NFL"]))


def reported(monkeypatch, rows: list[tuple]) -> None:
    """Have nflverse answer with these injury report rows, in ``REPORT_TYPES``' order."""
    reports = pl.DataFrame(rows, schema=REPORT_TYPES, orient="row").with_columns(
        full_name=pl.lit("a column no reader asks for")
    )
    monkeypatch.setattr(
        nflr, "load_injuries", lambda seasons: reports.filter(pl.col("season").is_in(seasons))
    )


@pytest.fixture
def nflverse(tmp_path, monkeypatch):
    """Made-up seasons and closing lines, every file kept on ``tmp_path``.

    Returns:
        The seasons whose play-by-play was asked for, in order.
    """
    asked = []

    def load_pbp(season):
        asked.append(season)
        return pl.from_pandas(in_season(synthetic_pbp(games=GAMES), season))

    schedule = pl.DataFrame(
        {
            "game_id": [f"g{game}{season}" for season in ("", "-2025") for game in range(GAMES)],
            "spread_line": 3.0,
            "total_line": 45.0,
            "away_moneyline": 140.0,
            "home_moneyline": -160.0,
        }
    )

    def load_snap_counts(seasons):
        (season,) = seasons
        return pl.from_pandas(snap_counts(in_season(synthetic_pbp(games=GAMES), season)))

    ids = gsis_ids()
    players = pl.DataFrame({"pfr_id": ids.index.tolist(), "gsis_id": ids.tolist()})
    monkeypatch.setattr(nflr, "load_pbp", load_pbp)
    monkeypatch.setattr(nflr, "load_snap_counts", load_snap_counts)
    monkeypatch.setattr(nflr, "load_players", lambda: players)
    monkeypatch.setattr(nflr, "load_schedules", lambda seasons: schedule)
    monkeypatch.setattr(usage, "PERIODLOG_PATH", tmp_path / "periodlog.parquet")
    monkeypatch.setattr(usage, "PERIOD_SCORES_PATH", tmp_path / "period_scores.parquet")
    monkeypatch.setattr(usage, "FIELDED_PATH", tmp_path / "fielded.parquet")
    monkeypatch.setattr(league, "TABLE_PATH", tmp_path / "sim_tables.json")
    monkeypatch.setattr(weekly, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(league, "history_weather", lambda code: FORECASTS)
    monkeypatch.setattr(walk, "history_weather", lambda code: FORECASTS)
    monkeypatch.setattr(
        league.weather_history, "backfill", lambda leagues, max_cost: "weather-history: nothing new"
    )
    reported(monkeypatch, [])
    return asked


def test_the_period_store_reads_an_earlier_season_once_and_the_newest_anew(nflverse, monkeypatch):
    monkeypatch.setattr(usage, "FIRST_SEASON", 2025)

    usage.update(2026)
    usage.update(2026)

    assert nflverse == [2025, 2026, 2026]
    season_rows = len(usage.summarize(synthetic_pbp(games=GAMES))[0])
    stored = pd.read_parquet(usage.PERIODLOG_PATH)
    assert stored["season"].value_counts().to_dict() == {2025: season_rows, 2026: season_rows}
    assert pd.read_parquet(usage.PERIOD_SCORES_PATH)["season"].nunique() == 2
    took_field = pd.read_parquet(usage.FIELDED_PATH)
    assert took_field["season"].value_counts().to_dict() == {2025: len(took_field) / 2} | {
        2026: len(took_field) / 2
    }
    assert took_field["player id"].isin(gsis_ids()).all()


def test_the_nightly_update_reads_the_gamelogs_newest_season_anew(monkeypatch):
    read = []
    monkeypatch.setattr(usage, "update", read.append)
    players = pd.DataFrame({"season": [2025, 2026, 2026]})

    assert league.update(SimpleNamespace(gamelog=players)) == 2026
    assert read == [2026]


@pytest.fixture
def quick_refit(nflverse, monkeypatch):
    """A refit cut to one season and two pilot games.

    Returns:
        The ``Stats`` to refit from.
    """
    monkeypatch.setattr(usage, "FIRST_SEASON", 2026)
    monkeypatch.setattr(league, "PLAY_SEASONS", 1)
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 2)
    # A dozen made-up games kick off too seldom to count as a season of kickoffs.
    monkeypatch.setattr(fit, "KICKOFF_MIN_ROWS", 100)
    # They part home from away by more than two pilots can be read at.
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: 0.03)
    # And their own totals miss the made-up closing lines by more than any refit may.
    monkeypatch.setattr(league, "MAX_OWN_MISS", np.inf)
    return SimpleNamespace(gamelog=gamelog().assign(season=2026))


def held_table() -> dict:
    return json.loads(league.TABLE_PATH.read_text())


def hold(**fitted) -> str:
    """Write a table fitted as ``fitted`` says; returns the file's text."""
    league.TABLE_PATH.write_text(json.dumps({"fitted": fitted}))
    return league.TABLE_PATH.read_text()


def test_refit_writes_the_table_a_run_loads(quick_refit, nflverse, monkeypatch):
    reported(
        monkeypatch,
        [
            (2026, GAMES, "AWY", "AWY-WR", "Questionable"),
            (2026, GAMES, "HOM", "HOM-QB2", "Doubtful"),
        ],
    )
    edge_fit, weight_fit, form_fit, lean_fit = [], [], [], []
    monkeypatch.setattr(anchor, "fit_lean", lambda *args: lean_fit.append(args) or 0.31)
    monkeypatch.setattr(anchor, "fit_edge", lambda *args: edge_fit.append(args) or 0.03)
    monkeypatch.setattr(anchor, "fit_book_weight", lambda *args: weight_fit.append(args) or 0.75)
    monkeypatch.setattr(anchor, "fit_form", lambda *args: form_fit.append(args) or 0.07)
    monkeypatch.setattr(weekly, "git_sha", lambda: "abc1234")
    before = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")

    league.refit(quick_refit)
    loaded = league.load(quick_refit)

    rates = loaded.rates
    assert nflverse == [2026, 2026]
    # The receiver plays every week; the second quarterback has yet to take a snap.
    assert rates["play_share"]["listed"] == {"Questionable": 1.0}
    assert rates["play_share"]["unlisted"][0] == 1.0
    assert rates["play_share"]["last_game"] == [1.0] * TIERS
    # The home edge is read off pilots of the last games at no edge, each on its game's own
    # seed, beside how far the league's home teams outscored its away teams.
    (pilots, gap), by_side = edge_fit[0], loaded.history.teams.groupby("home")["points"].mean()
    assert rates["home_edge"] == 0.03
    assert gap == pytest.approx(np.log(by_side[True] / by_side[False]) / 2)
    at_rest = replace(
        build_inputs(loaded, LAST, past_roster(loaded.history, LAST)),
        strength=np.zeros(2),
        form_sd=pregame.FORM_START,
        pass_lean_sd=pregame.PASS_LEAN_START,
    )
    again = simulate(at_rest, anchor.PILOT_SIMS, key_rng(SEED, LAST.game_id))
    assert len(pilots) == 2 and np.array_equal(pilots[1].score, again.score)
    # The book weight is fitted on those pilots, read at the fitted edge, each beside its
    # closing totals and the points played, away then home.
    (scores, weights, book, played), points = (
        weight_fit[0],
        loaded.history.teams.set_index(["game_id", "home"]),
    )
    assert rates["book_weight"] == 0.75
    assert all(
        np.array_equal(score, pilot.score) for score, pilot in zip(scores, pilots, strict=True)
    )
    assert weights[1] == pytest.approx(anchor.weigh(pilots[1].tilt, np.array([-0.03, 0.03])))
    assert book.tolist() == [[21.0, 24.0]] * 2
    assert played.tolist() == [
        [points.at[(game, False), "points"], points.at[(game, True), "points"]]
        for game in ("g10", "g11")
    ]
    assert (played[:, 0] != played[:, 1]).any()
    # Form's spread is read off the same pilots, drawn at the start, and a run draws at it.
    ((form_pilots, drawn_at, _),) = form_fit
    assert form_pilots is pilots and drawn_at == pregame.FORM_START
    assert rates["form_sd"] == 0.07
    # The pass lean too: each pilot's pass odds and the lean it drew beside each team's in the
    # game played, away then home.
    ((units, lean_at),) = lean_fit
    assert lean_at == pregame.PASS_LEAN_START and rates["pass_lean_sd"] == 0.31
    assert len(units) == 4
    (away_drawn, away_lean, _), (_, home_lean, home_seen) = units[2:]
    assert away_lean.tolist() == pilots[1].lean[:, [0]].tolist()
    assert home_lean.tolist() == pilots[1].lean[:, [1]].tolist()
    passed = pilots[1].box[..., [plays.ATTEMPTS, plays.SACKS_TAKEN]].sum(axis=2)
    away = pilots[1].side == 0
    assert away_drawn == pytest.approx(
        pregame.pass_logit(
            passed[:, away].sum(axis=1), pilots[1].box[:, away, plays.CARRIES].sum(axis=1)
        )
    )
    team = points.loc[("g11", True)]
    home_passed = team["attempts"] + team["sacks taken"]
    assert home_seen == pytest.approx(
        pregame.pass_logit(home_passed, team["scrimmage plays"] - home_passed)
    )
    assert set(rates["usage_focus"]) == set(SHARED)
    assert rates["weather"] == pytest.approx(weather.fit(loaded.history.teams, FORECASTS))
    assert rates["weather"]["gale"] != 0
    inputs = build_inputs(loaded, LAST, past_roster(loaded.history, LAST))
    assert inputs.strength.tolist() == [-0.03, 0.03]
    assert (simulate(inputs, 50, np.random.default_rng(0)).score.sum(axis=1) > 0).all()
    # When, by what code and in what layout it was fitted, and how far the pilots' own game
    # totals at the fitted edge ran over the books' 21 and 24 points.
    fitted = held_table()["fitted"]
    assert fitted["through"] == f"{LAST.date:%Y-%m-%d}"
    assert fitted["git_sha"] == "abc1234" and fitted["layout"] == league.TABLE_LAYOUT
    fitted_at = pd.to_datetime(fitted["fitted_at"], format="%Y-%m-%dT%H:%M:%S")
    assert before <= fitted_at <= pd.Timestamp.now(tz="UTC").tz_localize(None)
    own = [anchor.weigh(pilot.tilt, np.array([-0.03, 0.03])) @ pilot.score for pilot in pilots]
    assert fitted["own_miss"] == pytest.approx(np.mean([total.sum() - 45.0 for total in own]))


def test_a_table_fitted_before_the_spreads_reads_at_those_its_pilots_were_drawn_at(quick_refit):
    league.refit(quick_refit)
    table = held_table()
    for name in ("form_sd", "usage_focus", "pass_lean_sd"):
        del table["league"][name]

    rates = league.as_league(league.load(quick_refit).history, table).rates

    assert rates["form_sd"] == pregame.FORM_START
    assert rates["usage_focus"] == pregame.UNFITTED_FOCUS
    assert rates["pass_lean_sd"] == pregame.PASS_LEAN_START


def test_a_refit_adds_the_settings_it_chose_to_the_record(quick_refit):
    earlier = pd.DataFrame(
        {
            "time": [pd.Timestamp("2026-11-18 09:00")],
            "league": "NFL",
            "through": "2026-11-15",
            "git_sha": "abc1234",
            "layout": league.TABLE_LAYOUT,
            "setting": "home_edge",
            "group": "",
            "value": 0.02,
            "at_bound": False,
        }
    )
    earlier.to_parquet(weekly.SIM_FITS_PATH, index=False)

    league.refit(quick_refit)

    record = pd.read_parquet(weekly.SIM_FITS_PATH)
    assert list(record.columns) == list(earlier.columns)
    pd.testing.assert_frame_equal(record.iloc[:1], earlier, check_dtype=False)
    added = record.iloc[1:].reset_index(drop=True)
    table = held_table()
    fitted = table["fitted"]
    assert (added["time"] == pd.Timestamp(fitted["fitted_at"])).all()
    assert (added["league"] == "NFL").all()
    for column in ("through", "git_sha", "layout"):
        assert (added[column] == fitted[column]).all()
    pd.testing.assert_frame_equal(
        added[["setting", "group", "value", "at_bound"]], priors.fitted_settings(table["league"])
    )


def test_refit_tops_up_the_weather_history_before_it_fits_on_it(quick_refit, monkeypatch, caplog):
    asked = []

    def backfill(leagues, max_cost):
        # The period store is current by now, and the fit has yet to read the weather.
        asked.append((leagues, max_cost, usage.PERIODLOG_PATH.exists()))
        return "weather-history: 3 requests, cost 17.0, new rows NFL=18"

    monkeypatch.setattr(league.weather_history, "backfill", backfill)
    monkeypatch.setattr(
        league, "history_weather", lambda code: FORECASTS if asked else FORECASTS.iloc[:0]
    )

    with caplog.at_level(logging.INFO, logger="log"):
        league.refit(quick_refit)

    assert asked == [(("NFL",), 200, True)]
    assert held_table()["league"]["weather"]["gale"] != 0
    assert "weather-history: 3 requests" in caplog.text


@pytest.mark.parametrize(
    "failure",
    [requests.ConnectionError("no route to Open-Meteo"), click.ClickException("limit spent")],
    ids=["unreachable", "rate-limited"],
)
def test_refit_fits_on_the_stored_weather_where_the_top_up_fails(
    failure, quick_refit, monkeypatch, caplog
):
    def backfill(leagues, max_cost):
        raise failure

    monkeypatch.setattr(league.weather_history, "backfill", backfill)

    with caplog.at_level(logging.WARNING, logger="log"):
        league.refit(quick_refit)

    assert held_table()["league"]["weather"]["gale"] != 0
    assert str(failure) in caplog.text


def test_refit_refuses_plays_that_lack_a_season_and_leaves_the_held_table(quick_refit, monkeypatch):
    monkeypatch.setattr(league, "PLAY_SEASONS", 2)
    load_pbp = nflr.load_pbp
    monkeypatch.setattr(
        nflr,
        "load_pbp",
        lambda season: load_pbp(season).clear() if season == 2025 else load_pbp(season),
    )
    held = hold(through="2026-01-04")

    with pytest.raises(league.RefitRefused, match="no plays of 2025"):
        league.refit(quick_refit)

    assert league.TABLE_PATH.read_text() == held


def test_refit_refuses_games_that_end_before_the_held_tables(quick_refit):
    held = hold(through=f"{LAST.date + pd.Timedelta(days=1):%Y-%m-%d}")

    with pytest.raises(league.RefitRefused, match="end 2026-11-22"):
        league.refit(quick_refit)

    assert league.TABLE_PATH.read_text() == held
    assert not weekly.SIM_FITS_PATH.exists()
    # Through the same games, as nflverse corrects them, a new table is taken.
    hold(through=f"{LAST.date:%Y-%m-%d}")
    league.refit(quick_refit)
    assert held_table()["fitted"]["layout"] == league.TABLE_LAYOUT


# Far under, and far over, anything the pilots score in a game.
@pytest.mark.parametrize("total_line", [5.0, 500.0], ids=["pilots-over", "pilots-under"])
def test_refit_refuses_pilots_that_miss_the_books_game_totals_by_too_much(
    total_line, quick_refit, monkeypatch
):
    schedule = nflr.load_schedules([2026]).with_columns(total_line=pl.lit(total_line))
    monkeypatch.setattr(nflr, "load_schedules", lambda seasons: schedule)
    league.refit(quick_refit)
    miss = held_table()["fitted"]["own_miss"]
    assert (miss > 0) == (total_line == 5.0)
    held = hold(through="2026-01-04")

    monkeypatch.setattr(league, "MAX_OWN_MISS", abs(miss) - 0.01)
    with pytest.raises(league.RefitRefused, match="game totals"):
        league.refit(quick_refit)

    assert league.TABLE_PATH.read_text() == held
    monkeypatch.setattr(league, "MAX_OWN_MISS", abs(miss) + 0.01)
    league.refit(quick_refit)
    assert held_table()["fitted"]["own_miss"] == pytest.approx(miss)


def test_a_refit_whose_own_miss_sits_at_the_bound_is_kept(nflverse):
    stamp = weekly.fitted(pd.Timestamp("2026-11-22"), league.TABLE_LAYOUT, own_miss=-3.0)
    chosen = pd.DataFrame({"setting": ["home_edge"], "group": "", "value": 0.02, "at_bound": False})

    weekly.keep("NFL", {"fitted": stamp}, league.TABLE_PATH, chosen, max_own_miss=3.0)

    assert held_table() == {"fitted": stamp}
    assert pd.read_parquet(weekly.SIM_FITS_PATH)["setting"].tolist() == ["home_edge"]


def test_a_tables_fit_reads_back_and_one_from_before_its_stamp_as_of_no_layout(nflverse):
    assert league.held_fit() is None
    hold(through="2026-11-22", plays=10)
    assert league.held_fit() == {
        "through": "2026-11-22",
        "plays": 10,
        "layout": 0,
        "fitted_at": None,
    }
    stamp = {"through": "2026-11-22", "layout": 1, "fitted_at": "2026-11-25T08:00:00"}
    hold(**stamp)
    assert league.held_fit() == stamp


def test_the_stored_games_say_which_of_them_the_weather_history_holds(nflverse, monkeypatch):
    nothing = league.stored_games()
    assert nothing.empty and nothing.columns.tolist() == ["game_id", "game_date", "weather"]
    monkeypatch.setattr(usage, "FIRST_SEASON", 2026)
    usage.update(2026)
    monkeypatch.setattr(league, "history_weather", lambda code: FORECASTS.iloc[:3])

    stored = league.stored_games().sort_values("game_date", ignore_index=True)

    assert stored["game_id"].tolist() == [f"g{game}" for game in range(GAMES)]
    assert stored["game_date"].tolist() == [game_date(game) for game in range(GAMES)]
    assert stored["weather"].tolist() == [True] * 3 + [False] * (GAMES - 3)


@pytest.fixture
def period_store(nflverse, monkeypatch):
    """The made-up season, stored.

    Returns:
        The ``Stats`` it reads back under.
    """
    monkeypatch.setattr(usage, "FIRST_SEASON", 2026)
    usage.update(2026)
    return SimpleNamespace(gamelog=gamelog())


def test_a_refit_is_due_without_a_table_or_one_of_this_codes_layout(nflverse):
    now = pd.Timestamp("2026-11-24 12:00")
    # Neither reads a game, so a Stats with no gamelog answers.
    assert league.due(SimpleNamespace(), now) == "no table yet"
    fitted = {"through": "2026-11-22", "fitted_at": "2026-11-24T11:00:00"}
    for layout in ({}, {"layout": league.TABLE_LAYOUT - 1}, {"layout": league.TABLE_LAYOUT + 1}):
        hold(**fitted, **layout)
        assert "layout" in league.due(SimpleNamespace(), now)


# 2026-11-25 is a Wednesday, and the made-up season's last game is of Sunday the 22nd.
@pytest.mark.parametrize(
    "fitted_at, through, now, due",
    [
        ("2026-11-19T09:00:00", "2026-11-15", "2026-11-24 23:59:59", False),
        ("2026-11-19T09:00:00", "2026-11-15", "2026-11-25 00:00:00", True),
        ("2026-11-24T23:59:59", "2026-11-15", "2026-11-25 00:00:00", True),
        ("2026-11-25T00:00:00", "2026-11-15", "2026-12-01 23:59:59", False),
        ("2026-11-19T09:00:00", "2026-11-22", "2026-11-25 00:00:00", False),
    ],
    ids=["same-week", "next-wednesday", "fitted-tuesday", "fitted-wednesday", "no-new-game"],
)
def test_a_refit_is_due_each_week_that_brought_games_after_the_tables(
    fitted_at, through, now, due, period_store
):
    hold(layout=league.TABLE_LAYOUT, fitted_at=fitted_at, through=through)

    reason = league.due(period_store, pd.Timestamp(now))

    assert (reason is not None) == due
    assert reason is None or "2026-11-22" in reason


def test_play_shares_count_who_played_by_status_and_unlisted_by_games_since_his_last():
    # Seven weeks of one team. For the fifth, two regulars and a reserve are questionable and
    # only the first regular plays; a third regular is doubtful and sits. The rest of each
    # week's recent players go unlisted. No report is held for the seventh week.
    fielded = {
        "plays": [1, 2, 3, 4, 5],
        "sits": [1, 2, 3, 4],
        "doubtful": [1, 2, 3, 4],
        "reserve": [3],
        "gone": [1, 6],
        "returns": [1, 4],
        "back": [2, 4],
        "moved": [1, 2],
        "late": [7],
    }
    played = [("LAR", player, week) for player, weeks in fielded.items() for week in weeks]
    # The week after his last for the team he plays for another, and is its player from then.
    played.append(("SEA", "moved", 3))
    players = pd.DataFrame(played, columns=["team", "player id", "week"]).assign(season=2026)
    players["game_date"] = [game_date(week) for week in players["week"]]
    players["game_id"] = players["team"] + players["week"].astype(str)
    players = players.sort_values("game_date", kind="stable", ignore_index=True)
    teams = players.drop(columns="player id").drop_duplicates(ignore_index=True)
    # One regular has the larger part every week, another in the third week alone, and the
    # doubtful one in the fourth.
    large = (
        (players["player id"] == "plays")
        | ((players["player id"] == "sits") & (players["week"] == 3))
        | ((players["player id"] == "doubtful") & (players["week"] == 4))
    )
    players["tier"] = large.astype(int)
    # The doubtful regular's position holds two more: one in the fourth week's game beside
    # him, and one not seen since the first. The questionable regular who plays the fifth
    # week has the larger part at his own position, where nobody else is listed.
    position = {"doubtful": "WR", "returns": "WR", "gone": "WR", "plays": "RB"}
    players["position"] = players["player id"].map(position).fillna("TE")
    listed = ["plays", "sits", "reserve", "unseen", "doubtful"]
    statuses = dict.fromkeys(listed, "Questionable") | {"doubtful": "Doubtful"}
    # Every other week's report names one player, with no status.
    named = [(5, player, status) for player, status in statuses.items()]
    named += [(week, "unseen", None) for week in (2, 3, 4, 6)]
    # A report that names a player twice counts him once.
    named.append((5, "sits", "Questionable"))
    reports = pd.DataFrame(named, columns=["week", "player id", "status"]).assign(
        season=2026, team="LAR"
    )

    shares = league._play_shares(History(players, teams, None, None), reports)

    # The regulars and the reserve were on the field of late; nobody has seen the fourth.
    assert shares["listed"] == pytest.approx({"Questionable": 1 / 3, "Doubtful": 0.0})
    # The fifth week the doubtful regular sits, named, after the larger part in the fourth:
    # the two of his position wait on him, and count apart. Of the rest, one game on: 4 of 6
    # played the second week, 3 of 5 the third (the player who moved still counts there), 3
    # of 4 the fourth, not the 1 of the fifth, nor the 1 of the sixth. Two games on: none of
    # 2, then the 1 who is back (the player who moved is no longer his old team's), then
    # none of 4. Only the player five games gone plays the sixth week. Nobody on the field
    # in the sixth week plays the seventh, and it counts against nobody: with no report
    # held, a player it ruled out would pass for one it never named.
    assert shares["unlisted"] == pytest.approx([10 / 17, 1 / 7, 1 / 3, 0.0, 1.0])
    # Of the 17 one game on, 5 had the larger part in their last: the first regular before
    # the second, third, fourth and sixth weeks and the other before the fourth, and all
    # played but the first regular in the sixth. A tier nobody was in reads the share of
    # all 17.
    assert shares["last_game"] == pytest.approx([6 / 12, 4 / 5] + [10 / 17] * (TIERS - 2))
    # Neither who waited on the doubtful regular played: one from the fourth week's game,
    # with the smaller part in it, and one four games gone. Each counts beside
    # ``CELL_PRIOR`` players at the share of those who waited on nobody, which a cell
    # nobody waited in reads whole.
    prior = league.CELL_PRIOR
    promoted = shares["promoted"]
    assert promoted["unlisted"] == pytest.approx(
        [prior * 10 / 17 / (prior + 1), 1 / 7, 1 / 3, 0.0, 1.0]
    )
    assert promoted["last_game"] == pytest.approx(
        [prior * 6 / 12 / (prior + 1), 4 / 5] + [10 / 17] * (TIERS - 2)
    )


def test_a_home_favorites_implied_total_is_the_higher(nflverse, monkeypatch):
    schedule = pl.DataFrame(
        {
            "game_id": ["lined", "unlined"],
            "spread_line": [3.0, None],
            "total_line": [47.0, 40.0],
            "away_moneyline": [140.0, None],
            "home_moneyline": [-160.0, None],
        }
    )
    monkeypatch.setattr(nflr, "load_schedules", lambda seasons: schedule)

    lines = league.closing_lines([2026])

    assert lines.index.tolist() == ["lined"]
    assert lines.loc["lined", ["away", "home"]].tolist() == [22.0, 25.0]
    # 160 to win 100 at home, 100 to win 140 away: 8/13 and 5/12 before the hold comes out.
    assert lines.at["lined", "home_win"] == pytest.approx((8 / 13) / (8 / 13 + 5 / 12))


@pytest.fixture
def short_walk(nflverse, monkeypatch):
    """The walk cut to its wiring: a season's last two games at a few simulated games each.

    Returns:
        The seasons whose play-by-play was asked for, in order.
    """
    monkeypatch.setattr(usage, "FIRST_SEASON", 2025)
    monkeypatch.setattr(walk, "PLAY_SEASONS", 1)
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 2)
    monkeypatch.setattr(fit, "KICKOFF_MIN_ROWS", 100)
    monkeypatch.setattr(anchor, "PILOT_SIMS", 100)
    # A dozen random games part home from away by more than any pilot can be read at.
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: 0.0)
    monkeypatch.setattr(
        validate, "simulate_game", lambda *args, **_: simulate_game(*args, n_sims=200)
    )
    posted = pd.DataFrame(
        {
            "Date": f"{LAST.date:%Y-%m-%d}",
            "Player": ["HOM WR", "nobody listed"],
            "market": "receiving yards",
            "Line": 40.5,
            "Result": 55.0,
            "Odds": 0.5,
        }
    )
    monkeypatch.setattr(gates, "posted_lines", lambda league, markets, since: posted)
    usage.update(2026)
    return nflverse


def test_the_walk_replays_a_season_on_a_table_fitted_on_the_seasons_before_it(
    short_walk, monkeypatch
):
    played = []

    def in_weather(inputs, forecasts, game_id, pulls):
        played.append((forecasts, game_id, pulls))
        return weather.in_weather(inputs, forecasts, game_id, pulls)

    monkeypatch.setattr(walk, "in_weather", in_weather)

    frames = walk.walk(game_date(GAMES - 2), LAST.date, gamelog())

    # Each game is played in its own forecast, under pulls fitted on the season before alone.
    assert [(held is FORECASTS, game_id) for held, game_id, _ in played] == [
        (True, "g10"),
        (True, "g11"),
    ]
    teams = load_history(*usage.read_store(), gamelog()).teams
    earlier = weather.fit(teams[teams["season"] < 2026], FORECASTS)
    assert earlier != pytest.approx(weather.fit(teams, FORECASTS))
    assert all(pulls == pytest.approx(earlier) for _, _, pulls in played)

    # The store read both seasons; the play tables then read 2025 alone.
    assert short_walk == [2025, 2026, 2025]
    assert set(frames) == {"lines", "players", "posted", "games", "teams"}
    assert frames["games"]["game_id"].tolist() == ["g10", "g10", "g11", "g11"]
    assert frames["games"]["book"].tolist() == [21.0, 24.0] * 2
    (line,) = frames["posted"].to_dict("records")
    assert line["Player"] == "HOM WR" and line["game_id"] == "g11" and 0 < line["P"] < 1
    receiver = frames["players"][frames["players"]["Player"] == "HOM WR"]
    assert set(receiver["market"]) == set(walk.ALL_MARKETS["NFL"])
    assert receiver["MeanYr"].notna().all()


def test_a_listed_walk_replays_each_game_on_the_roster_its_weeks_report_implied(
    short_walk, monkeypatch
):
    reported(
        monkeypatch,
        [
            # A season earlier: where the table learns how often a roster's players play.
            (2025, 3, "AWY", "AWY-TE", "Questionable"),
            (2026, GAMES, "HOM", "HOM-WR", "Out"),
            (2026, GAMES - 1, "HOM", "HOM-TE", "Out"),
        ],
    )

    frames = walk.walk(game_date(GAMES - 2), LAST.date, gamelog(), listed=True)

    # Ruled out of the last game, the receiver is simulated sitting it out, so his line goes
    # unpriced. He went on to play, and the frames still hold what he did.
    (line,) = frames["posted"].to_dict("records")
    assert line["Player"] == "HOM WR" and line["Result"] == 55.0 and np.isnan(line["P"])
    targets = frames["players"].query("market == 'targets' and segment == 'full'")
    simulated = targets.set_index(["game_id", "Player"])["EV"]
    assert np.isnan(simulated["g11", "HOM WR"]) and simulated["g10", "HOM WR"] > 0
    # Each game reads the report of its own week.
    assert np.isnan(simulated["g10", "HOM TE"]) and simulated["g11", "HOM TE"] > 0
    # A player no report names plays as those unlisted a season earlier did: every week.
    assert simulated["g11", "AWY WR"] > 0


def test_the_official_reports_carry_the_historys_team_codes_and_player_ids(monkeypatch):
    # LA is nflverse's code for the Rams.
    rows = [(2026, 5, "LA", "00-1", "Out"), (2026, 5, "SEA", "00-2", None)]
    reported(monkeypatch, [(2025, 5, "LA", "00-1", "Doubtful"), *rows])

    assert league.official_reports([2026]).to_dict("list") == {
        "season": [2026, 2026],
        "week": [5, 5],
        "team": ["LAR", "SEA"],
        "player id": ["00-1", "00-2"],
        "status": ["Out", None],
    }


def test_a_stored_game_reads_back_as_what_happened_and_one_not_yet_stored_as_nothing(
    nflverse, monkeypatch
):
    monkeypatch.setattr(usage, "FIRST_SEASON", 2026)
    usage.update(2026)
    periodlog, period_scores, _ = usage.read_store()
    loaded = SimpleNamespace(history=load_history(*usage.read_store(), gamelog()))

    past = walk.played(
        loaded, LAST, ("HOM WR", "AWY RB", "nobody stored", "AWY other", "HOM other")
    )

    last = period_scores[period_scores["game_id"] == LAST.game_id]
    points = last.groupby("team")["points"].sum()
    assert past.score.tolist() == [points["AWY"], points["HOM"]] and past.score.sum() > 0
    assert (past.first_score <= past.score).all()
    targets = periodlog[periodlog["game_id"] == LAST.game_id].groupby("player id")["targets"].sum()
    assert past.box[0, plays.STATS.index("targets")] == targets["HOM-WR"] > 0
    assert past.appeared.tolist() == [True, True, False, False, False]
    assert past.book is None and past.offers.empty
    assert walk.played(loaded, replace(LAST, game_id="not played yet"), ("HOM WR",)) is None


def test_a_stored_games_box_sums_to_each_teams_rows_unlisted_players_and_all(nflverse, monkeypatch):
    monkeypatch.setattr(usage, "FIRST_SEASON", 2026)
    usage.update(2026)
    periodlog = usage.read_store()[0]
    loaded = SimpleNamespace(history=load_history(*usage.read_store(), gamelog()))
    names = gamelog()["player display name"]
    sides = [(*names[names.str.startswith(team)], f"{team} other") for team in ("AWY", "HOM")]

    past = walk.played(loaded, LAST, (*sides[0], *sides[1]))

    rows = periodlog[periodlog["game_id"] == LAST.game_id]
    half = len(sides[0])
    for team, slots in (("AWY", slice(half)), ("HOM", slice(half, None))):
        mine = rows[rows["team"] == team]
        stats = list(plays.STATS)
        assert past.box[slots].sum(axis=0) == pytest.approx(mine[stats].sum().to_numpy())
        early = mine[mine["qtr"] <= 2]
        assert past.first_box[slots].sum(axis=0) == pytest.approx(early[stats].sum().to_numpy())
        # No gamelog lists the fullback, so what he did is the other slot's.
        fullback = mine.loc[mine["player id"] == f"{team}-FB", stats].sum()
        assert past.box[slots][-1] == pytest.approx(fullback.to_numpy())
    assert past.box[half - 1].sum() > 0


def test_crediting_the_other_slots_moves_no_row_of_a_walk_but_its_team_totals(
    short_walk, monkeypatch
):
    frames = walk.walk(game_date(GAMES - 2), LAST.date, gamelog())
    credited = walks.laid_out

    def uncredited(game, players, *args):
        past = credited(game, players, *args)
        others = [name.endswith(" other") for name in players]
        past.box[others] = past.first_box[others] = 0.0
        return past

    monkeypatch.setattr(walks, "laid_out", uncredited)
    without = walk.walk(game_date(GAMES - 2), LAST.date, gamelog())

    for name in ("lines", "players", "posted"):
        pd.testing.assert_frame_equal(frames[name], without[name])
    games = [frame.filter(regex="^(?!seconds)") for frame in (frames["games"], without["games"])]
    pd.testing.assert_frame_equal(*games)
    # The slots are in the team totals alone, which they make whole.
    apart = frames["teams"]["Result"] - without["teams"]["Result"]
    assert (apart >= 0).all() and apart.sum() > 0


def test_a_played_game_is_laid_out_in_the_simulations_player_order():
    touches = pd.DataFrame(0.0, index=range(4), columns=list(plays.STATS)).assign(
        name=["AWY RB", "AWY RB", "HOM WR", None],
        team=["AWY", "AWY", "HOM", "AWY"],
        first=[True, False, True, True],
    )
    touches["carries"] = [5.0, 7.0, 0.0, 2.0]
    touches["targets"] = [1.0, 0.0, 9.0, 0.0]
    points = pd.DataFrame(
        {
            "team": ["AWY", "HOM", "AWY", "HOM"],
            "first": [True, True, False, False],
            "points": [7, 3, 10, 14],
        }
    )
    line = pd.Series({"away": 20.5, "home": 24.0, "home_win": 0.6})
    players = ("HOM WR", "AWY RB", "AWY QB", "AWY other", "HOM other")
    offers = pd.DataFrame({"Player": ["HOM WR"]})

    stats = plays.STATS
    past = walks.laid_out(LAST, players, ["AWY RB", "HOM WR"], touches, points, stats, line, offers)
    unlined = walks.laid_out(LAST, players, [], touches, points, stats, line * np.nan, offers)
    half = walks.laid_out(
        LAST, players, [], touches, points, stats, line.replace(24.0, np.nan), offers
    )

    carries, targets = plays.STATS.index("carries"), plays.STATS.index("targets")
    # The two carries of a player the simulation did not list are his team's other slot's.
    assert past.box[:, carries].tolist() == [0.0, 12.0, 0.0, 2.0, 0.0]
    assert past.first_box[:, carries].tolist() == [0.0, 5.0, 0.0, 2.0, 0.0]
    assert past.box[:, targets].tolist() == past.first_box[:, targets].tolist() == [9, 1, 0, 0, 0]
    assert past.score.tolist() == [17, 17] and past.first_score.tolist() == [7, 3]
    assert past.appeared.tolist() == [True, True, False, False, False]
    assert past.book.tolist() == [20.5, 24.0] and past.home_win == 0.6 and past.offers is offers
    assert unlined.book is None and not unlined.appeared.any()
    # One team's total alone is no line to weigh a game to.
    assert half.book is None
