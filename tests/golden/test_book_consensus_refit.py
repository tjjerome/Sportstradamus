"""The consensus refit: each book's last pre-game quote at a rung, graded, and the tables they fit.

A ladder in a scratch archive beside a two-skater box score; no start is fetched.
"""

import contextlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.consensus import book_consensus
from sportstradamus.helpers.archive import Archive

START = pd.Timestamp("2026-11-10 00:00")
BEFORE = START - pd.Timedelta(minutes=20)
NHL_KEYS = {"player": "playerName", "date": "gameDate", "game": "gameId"}


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTSTRADAMUS_ARCHIVE_DB", str(tmp_path / "archive.duckdb"))
    if Archive._instance is not None:
        with contextlib.suppress(Exception):
            Archive._instance._connection.close()
        Archive._instance._initialized = False
    a = Archive()
    yield a
    with contextlib.suppress(Exception):
        a._connection.close()
    Archive._instance._initialized = False


@pytest.fixture
def skaters(monkeypatch):
    """One NHL game: Aa Bé shot 4 times and scored once, Cc Dd shot twice."""
    monkeypatch.setattr(
        book_consensus, "game_starts", lambda league, games: pd.Series({"g1": START})
    )
    log = pd.DataFrame(
        {
            "playerName": ["Aa Bé", "Cc Dd"],
            "gameDate": ["2026-11-09", "2026-11-09"],
            "gameId": ["g1", "g1"],
            "shots": [4, 2],
            "goals": [1, 0],
        }
    )
    return SimpleNamespace(gamelog=log, log_strings=NHL_KEYS)


@pytest.fixture
def graded(archive, skaters):
    """The graded quotes of a ladder holding some rows, in a fixed order.

    A row is (market, entity, book, line, p_over, observed_at), all on the one game.
    """

    def grade(rows: list[tuple]) -> pd.DataFrame:
        for market, entity, book, line, p_over, observed_at in rows:
            archive.add_ladder(
                "NHL", market, "2026-11-09", entity, book, [(line, p_over)], observed_at
            )
        archive.write()
        quotes = book_consensus.graded_quotes(archive, "NHL", skaters)
        return quotes.sort_values(["market", "book", "p_over"]).reset_index(drop=True)

    return grade


def test_a_quote_is_graded_with_the_players_box_score(graded):
    quotes = graded(
        [
            # The box score's accented name is the ladder's plain one.
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Aa Be", "draftkings", 3.5, 0.57, BEFORE),
            ("shots", "Aa Be", "fanduel", 4.5, 0.30, BEFORE),
            ("shots", "Cc Dd", "fanduel", 1.5, 0.60, BEFORE),
        ]
    )

    assert quotes["p_over"].tolist() == [0.57, 0.30, 0.55, 0.60]
    assert quotes["line"].tolist() == [3.5, 4.5, 3.5, 1.5]
    assert quotes["hit"].tolist() == [1.0, 0.0, 1.0, 1.0]
    assert quotes["market"].eq("shots").all()
    # The two books at Aa Be's 3.5 price one prop-line; every other rung is its own.
    assert quotes["line_id"].nunique() == 3
    assert quotes["line_id"][0] == quotes["line_id"][2]
    assert str(quotes["game_date"].max()) == "2026-11-09"


def test_a_gamelog_whose_index_is_not_its_row_order_grades_the_same_rows(graded, skaters):
    """A league's nightly update drops and dedupes rows without renumbering them."""
    # Read as positions, these labels swap the two skaters' box scores.
    skaters.gamelog.index = [1, 0]

    quotes = graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Cc Dd", "fanduel", 3.5, 0.45, BEFORE),
        ]
    )

    assert quotes[["p_over", "hit"]].to_numpy().tolist() == [[0.45, 0.0], [0.55, 1.0]]


def test_a_books_last_quote_before_the_start_is_the_one_kept(graded):
    quotes = graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.50, START - pd.Timedelta(minutes=50)),
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Aa Be", "fanduel", 3.5, 0.90, START + pd.Timedelta(minutes=5)),
        ]
    )

    assert quotes["p_over"].tolist() == [0.55]


def test_a_book_missing_from_the_props_newest_poll_is_left_out(graded):
    minute = pd.Timedelta(minutes=1)
    quotes = graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            # DraftKings last quoted the prop a poll earlier; BetMGM's stamp is the same poll's.
            ("shots", "Aa Be", "draftkings", 4.5, 0.28, BEFORE - book_consensus.SAME_POLL - minute),
            ("shots", "Aa Be", "betmgm", 4.5, 0.31, BEFORE - book_consensus.SAME_POLL + minute),
        ]
    )

    assert quotes["book"].tolist() == ["betmgm", "fanduel"]


def test_a_push_and_a_dfs_apps_quote_are_left_out(graded):
    quotes = graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Aa Be", "fanduel", 4.0, 0.40, BEFORE),
            ("shots", "Aa Be", "Underdog", 3.5, 0.50, BEFORE),
        ]
    )

    assert quotes[["book", "p_over"]].to_numpy().tolist() == [["fanduel", 0.55]]


def test_a_rung_priced_above_a_lower_rung_of_its_book_is_left_out(graded):
    """A book's chance falls as its line rises; a rung that breaks that is not a price.

    Until the collector read every price as decimal, a rung quoted at 100.0 or longer was
    stored near a third: 2.5 goals at .27, three home runs at .31.
    """
    quotes = graded(
        [
            ("goals", "Aa Be", "fanduel", 0.5, 0.35, BEFORE),
            ("goals", "Aa Be", "fanduel", 1.5, 0.05, BEFORE),
            ("goals", "Aa Be", "fanduel", 2.5, 0.27, BEFORE),
            # Under the rung just below it, and still above the 1.5.
            ("goals", "Aa Be", "fanduel", 3.5, 0.10, BEFORE),
            # Each book's ladder is its own: .30 here sits above fanduel's .05 at the line.
            ("goals", "Aa Be", "draftkings", 0.5, 0.40, BEFORE),
            ("goals", "Aa Be", "draftkings", 1.5, 0.30, BEFORE),
        ]
    )

    assert quotes[["book", "line", "p_over"]].to_numpy().tolist() == [
        ["draftkings", 1.5, 0.30],
        ["draftkings", 0.5, 0.40],
        ["fanduel", 1.5, 0.05],
        ["fanduel", 0.5, 0.35],
    ]


def test_a_market_the_box_score_does_not_hold_is_left_out(graded):
    quotes = graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("blocked", "Aa Be", "fanduel", 0.5, 0.60, BEFORE),
        ]
    )

    assert quotes["market"].tolist() == ["shots"]


def test_a_game_with_no_start_is_left_out(graded, monkeypatch):
    monkeypatch.setattr(
        book_consensus, "game_starts", lambda league, games: pd.Series({"g1": pd.NaT})
    )

    assert graded([("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE)]).empty


def test_a_league_the_ladder_does_not_hold_grades_nothing(archive, skaters):
    assert book_consensus.graded_quotes(archive, "NHL", skaters).empty


def _weekly_shooter(archive, monkeypatch, quoted: pd.DatetimeIndex, unquoted: pd.DatetimeIndex):
    """One skater with a game on every day given, his shots quoted on the ``quoted`` ones."""
    days = quoted.append(unquoted)
    log = pd.DataFrame(
        {
            "playerName": "Aa Be",
            "gameDate": days.strftime("%Y-%m-%d"),
            "gameId": [f"g{number}" for number in range(len(days))],
            "shots": 4,
        }
    )
    starts = pd.Series((days + pd.Timedelta(hours=24)).to_numpy(), index=log["gameId"].to_numpy())
    monkeypatch.setattr(book_consensus, "game_starts", lambda league, games: starts)
    for day in quoted:
        archive.add_ladder(
            "NHL",
            "shots",
            day.date(),
            "Aa Be",
            "fanduel",
            [(3.5, 0.55)],
            day + pd.Timedelta(hours=20),
        )
    archive.write()
    return SimpleNamespace(gamelog=log, log_strings=NHL_KEYS)


def test_only_the_last_weeks_with_a_quoted_game_are_graded(archive, monkeypatch):
    """A week with no quoted game does not count, so a young season reaches into the last one."""
    last_season = pd.date_range("2026-01-05", periods=20, freq="7D")
    # Three weeks into the new season, the newest with two game days.
    this_season = pd.to_datetime(["2026-10-05", "2026-10-12", "2026-10-20", "2026-10-22"])
    # Exhibition weeks between the two, played and never quoted.
    exhibition = pd.date_range("2026-09-07", periods=4, freq="7D")
    skater = _weekly_shooter(archive, monkeypatch, last_season.append(this_season), exhibition)

    quotes = book_consensus.graded_quotes(archive, "NHL", skater)

    assert book_consensus.FIT_WEEKS == 13
    assert sorted(quotes["game_date"]) == [*last_season[10:].date, *this_season.date]


def _two_book_ladder(archive, monkeypatch) -> SimpleNamespace:
    """Thirty skaters' shots over one night, each quoted by a sharp book and a noisy one."""
    rng = np.random.default_rng(53)
    names = [f"Skater {number}" for number in range(30)]
    truth = rng.uniform(0.3, 0.7, len(names))
    log = pd.DataFrame(
        {
            "playerName": names,
            "gameDate": "2026-11-09",
            "gameId": "g1",
            "shots": np.where(rng.random(len(names)) < truth, 4, 2),
        }
    )
    monkeypatch.setattr(
        book_consensus, "game_starts", lambda league, games: pd.Series({"g1": START})
    )
    for name, chance in zip(names, truth, strict=True):
        archive.add_ladder("NHL", "shots", "2026-11-09", name, "sharp", [(3.5, chance)], BEFORE)
        noisy = float(np.clip(chance + rng.normal(0, 0.1), 0.05, 0.95))
        archive.add_ladder("NHL", "shots", "2026-11-09", name, "noisy", [(3.5, noisy)], BEFORE)
    archive.write()
    return SimpleNamespace(gamelog=log, log_strings=NHL_KEYS)


def test_refit_replaces_the_fitted_leagues_and_keeps_the_rest(archive, monkeypatch, tmp_path):
    current = {
        "fitted": {"NBA": {"from": "2026-08-01", "through": "2026-11-01", "lines": 9}},
        "leagues": {"NBA": {"book": {"other": [0.25, 0.0]}, "market": {}}},
    }
    path = tmp_path / "book_consensus.json"
    path.write_text(json.dumps(current))
    monkeypatch.setattr(book_consensus, "BOOK_CONSENSUS_PATH", path)
    skaters = _two_book_ladder(archive, monkeypatch)

    refitted = book_consensus.refit(archive, {"NHL": skaters})

    assert refitted["leagues"]["NBA"] == current["leagues"]["NBA"]
    assert refitted["fitted"]["NBA"] == current["fitted"]["NBA"]
    assert refitted["fitted"]["NHL"] == {"from": "2026-11-09", "through": "2026-11-09", "lines": 30}
    # Too few quotes to name a book: both are fitted as the thin books' one weight.
    assert sorted(refitted["leagues"]["NHL"]["book"]) == [book_consensus.OTHER_BOOK]
    assert sorted(refitted["leagues"]["NHL"]["market"]) == ["shots"]


def test_refit_leaves_a_league_with_no_graded_quote_its_table(
    archive, skaters, monkeypatch, tmp_path
):
    current = {
        "fitted": {"NHL": {"from": "2026-08-01", "through": "2026-11-01", "lines": 9}},
        "leagues": {"NHL": {"book": {"other": [0.25, 0.0]}, "market": {}}},
    }
    path = tmp_path / "book_consensus.json"
    path.write_text(json.dumps(current))
    monkeypatch.setattr(book_consensus, "BOOK_CONSENSUS_PATH", path)

    assert book_consensus.refit(archive, {"NHL": skaters}) == current
