"""Football's period store and weekly table, with nflverse answering in made-up plays."""

from types import SimpleNamespace

import nflreadpy as nflr
import numpy as np
import pandas as pd
import polars as pl
import pytest

from sportstradamus.simulation.football import fit, league, usage
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import History, past_roster
from sportstradamus.simulation.football.inputs import build_inputs
from sportstradamus.simulation.inputs import Game
from tests.golden.simulation_plays import game_date, gamelog, synthetic_pbp

GAMES = 12
LAST = Game("NFL", f"g{GAMES - 1}", game_date(GAMES - 1), "AWY", "HOM")


@pytest.fixture
def nflverse(tmp_path, monkeypatch):
    """Made-up seasons and closing lines, every file kept on ``tmp_path``.

    Returns:
        The seasons whose play-by-play was asked for, in order.
    """
    asked = []

    def load_pbp(season):
        asked.append(season)
        return pl.from_pandas(synthetic_pbp(games=GAMES).assign(season=season))

    schedule = pl.DataFrame(
        {
            "game_id": [f"g{game}" for game in range(GAMES)],
            "spread_line": 3.0,
            "total_line": 45.0,
            "away_moneyline": 140.0,
            "home_moneyline": -160.0,
        }
    )
    monkeypatch.setattr(nflr, "load_pbp", load_pbp)
    monkeypatch.setattr(nflr, "load_schedules", lambda seasons: schedule)
    monkeypatch.setattr(usage, "PERIODLOG_PATH", tmp_path / "periodlog.parquet")
    monkeypatch.setattr(usage, "PERIOD_SCORES_PATH", tmp_path / "period_scores.parquet")
    monkeypatch.setattr(league, "TABLE_PATH", tmp_path / "sim_tables.json")
    monkeypatch.setattr(league, "PLAYER_DATA_BASE", tmp_path)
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


def test_refit_writes_the_table_a_run_loads(nflverse, monkeypatch, tmp_path):
    monkeypatch.setattr(usage, "FIRST_SEASON", 2026)
    monkeypatch.setattr(league, "PLAY_SEASONS", 1)
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 2)
    # A dozen made-up games kick off too seldom to count as a season of kickoffs.
    monkeypatch.setattr(fit, "KICKOFF_MIN_ROWS", 100)
    reports = pd.DataFrame(
        {
            "season": 2026,
            "week": GAMES,
            "team": ["AWY", "HOM"],
            "gsis_id": ["AWY-WR", "HOM-QB2"],
            "report_status": ["Questionable", "Doubtful"],
        }
    )
    (tmp_path / "NFL" / "injuries").mkdir(parents=True)
    reports.to_parquet(tmp_path / "NFL" / "injuries" / "2026.parquet")
    players = gamelog().assign(season=2026)

    league.refit(SimpleNamespace(gamelog=players))
    loaded = league.load(players)

    rates = loaded.rates
    assert nflverse == [2026, 2026]
    # The receiver plays every week; the second quarterback has yet to take a snap.
    assert rates["play_share"] == {"Questionable": 1.0}
    assert 0 <= rates["book_weight"] <= 1
    points = loaded.history.teams.groupby("home")["points"].mean()
    assert rates["home_edge"] == pytest.approx(np.log(points[True] / points[False]) / 2)
    inputs = build_inputs(loaded, LAST, past_roster(loaded.history, LAST))
    assert (simulate(inputs, 50, np.random.default_rng(0)).score.sum(axis=1) > 0).all()


def test_a_listing_counts_by_how_often_the_player_has_touched_the_ball_of_late():
    # Five weeks of one team. Two regulars and a reserve are questionable for the fifth and
    # only the first regular plays it; a third regular is doubtful and sits.
    touches = {
        "plays": [1, 2, 3, 4, 5],
        "sits": [1, 2, 3, 4],
        "reserve": [3],
        "doubtful": [1, 2, 3, 4],
    }
    players = pd.DataFrame(
        [
            {"season": 2026, "week": week, "team": "LAR", "player id": player}
            for player, weeks in touches.items()
            for week in weeks
        ]
    )
    teams = pd.DataFrame({"season": 2026, "week": range(1, 6), "team": "LAR"})
    listed = ["plays", "sits", "reserve", "unseen", "doubtful"]
    reports = pd.DataFrame(
        {
            "season": 2026,
            "week": 5,
            # nflverse's code for the team.
            "team": "LA",
            "gsis_id": listed,
            "report_status": ["Questionable"] * 4 + ["Doubtful"],
        }
    )

    shares = league._play_shares(History(players, teams, None, None), reports)

    # Four recent games each for the regulars, one for the reserve, none for the unseen.
    assert shares == pytest.approx({"Questionable": 4 / 9, "Doubtful": 0.0})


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
