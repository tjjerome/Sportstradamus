"""Football's period store and weekly table, with nflverse answering in made-up plays."""

from types import SimpleNamespace

import nflreadpy as nflr
import numpy as np
import pandas as pd
import polars as pl
import pytest

from sportstradamus.simulation import anchor, gates, validate
from sportstradamus.simulation.football import fit, league, plays, usage, walk
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import History, games_of, past_roster
from sportstradamus.simulation.football.inputs import build_inputs
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import simulate_game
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
    took_field = pd.read_parquet(usage.FIELDED_PATH)
    assert took_field["season"].value_counts().to_dict() == {2025: len(took_field) / 2} | {
        2026: len(took_field) / 2
    }
    assert took_field["player id"].isin(gsis_ids()).all()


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


def test_a_listing_counts_for_a_player_who_took_the_field_of_late():
    # Five weeks of one team. Two regulars and a reserve are questionable for the fifth and
    # only the first regular plays it; a third regular is doubtful and sits.
    fielded = {
        "plays": [1, 2, 3, 4, 5],
        "sits": [1, 2, 3, 4],
        "reserve": [3],
        "doubtful": [1, 2, 3, 4],
    }
    players = pd.DataFrame(
        [
            {"season": 2026, "week": week, "team": "LAR", "player id": player}
            for player, weeks in fielded.items()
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

    # The regulars and the reserve were on the field of late; nobody has seen the fourth.
    assert shares == pytest.approx({"Questionable": 1 / 3, "Doubtful": 0.0})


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


def test_the_walk_replays_a_season_on_a_table_fitted_on_the_seasons_before_it(
    nflverse, monkeypatch, tmp_path
):
    monkeypatch.setattr(usage, "FIRST_SEASON", 2025)
    monkeypatch.setattr(walk, "PLAY_SEASONS", 1)
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 2)
    monkeypatch.setattr(fit, "KICKOFF_MIN_ROWS", 100)
    monkeypatch.setattr(walk, "PLAYER_DATA_BASE", tmp_path)
    # Two games at a few simulated games each: the walk's wiring, not its numbers.
    monkeypatch.setattr(anchor, "PILOT_SIMS", 100)
    monkeypatch.setattr(walk, "games_of", lambda teams: games_of(teams)[-2:])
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

    frames = walk.walk([2026], gamelog())

    # The store read both seasons; the play tables then read 2025 alone.
    assert nflverse == [2025, 2026, 2025]
    assert set(frames) == {"lines", "players", "posted", "games"}
    assert frames["games"]["game_id"].tolist() == ["g10", "g10", "g11", "g11"]
    assert frames["games"]["book"].tolist() == [21.0, 24.0] * 2
    (line,) = frames["posted"].to_dict("records")
    assert line["Player"] == "HOM WR" and line["game_id"] == "g11" and 0 < line["P"] < 1
    receiver = frames["players"][frames["players"]["Player"] == "HOM WR"]
    assert set(receiver["market"]) == set(walk.ALL_MARKETS["NFL"])
    assert receiver["MeanYr"].notna().all()


def test_a_played_game_is_laid_out_in_the_simulations_player_order():
    touches = pd.DataFrame(0.0, index=range(4), columns=list(plays.STATS)).assign(
        name=["AWY RB", "AWY RB", "HOM WR", None], qtr=[1, 3, 2, 1]
    )
    touches["carries"] = [5.0, 7.0, 0.0, 2.0]
    touches["targets"] = [1.0, 0.0, 9.0, 0.0]
    points = pd.DataFrame(
        {"team": ["AWY", "HOM", "AWY", "HOM"], "qtr": [1, 2, 3, 4], "points": [7, 3, 10, 14]}
    )
    line = pd.Series({"away": 20.5, "home": 24.0, "home_win": 0.6})
    players = ("HOM WR", "AWY RB", "AWY QB", "AWY other")
    offers = pd.DataFrame({"Player": ["HOM WR"]})

    past = walk._past(LAST, players, pd.Series(["AWY RB", "HOM WR"]), touches, points, line, offers)
    unlined = walk._past(LAST, players, pd.Series([]), touches, points, line * np.nan, offers)

    carries, targets = plays.STATS.index("carries"), plays.STATS.index("targets")
    # The fullback's two carries are nobody's the simulation lists.
    assert past.box[:, carries].tolist() == [0.0, 12.0, 0.0, 0.0]
    assert past.first_box[:, carries].tolist() == [0.0, 5.0, 0.0, 0.0]
    assert past.box[:, targets].tolist() == past.first_box[:, targets].tolist() == [9, 1, 0, 0]
    assert past.score.tolist() == [17, 17] and past.first_score.tolist() == [7, 3]
    assert past.appeared.tolist() == [True, True, False, False]
    assert past.book.tolist() == [20.5, 24.0] and past.home_win == 0.6 and past.offers is offers
    assert unlined.book is None and not unlined.appeared.any()
