"""The consensus fit's graded quotes: each book's last pre-game quote at a rung, with its outcome.

An in-memory ladder beside a two-skater box score; no archive file opens and no start is fetched.
"""

import duckdb
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.helpers.archive import _SCHEMA_DDL
from sportstradamus.scripts import fit_book_consensus

START = pd.Timestamp("2026-11-10 00:00")
BEFORE = START - pd.Timedelta(minutes=20)


@pytest.fixture(autouse=True)
def one_game(monkeypatch):
    """One NHL game: Aa Bé shot 4 times and scored once, Cc Dd shot twice."""
    log = pd.DataFrame(
        {
            "playerName": ["Aa Bé", "Cc Dd"],
            "gameDate": ["2026-11-09", "2026-11-09"],
            "gameId": ["g1", "g1"],
            "shots": [4, 2],
            "goals": [1, 0],
        }
    )
    monkeypatch.setattr(fit_book_consensus, "read_gamelog", lambda league: {"gamelog": log})
    monkeypatch.setattr(
        fit_book_consensus, "game_starts", lambda league, games: pd.Series({"g1": START})
    )


def _graded(rows: list[tuple], league: str = "NHL") -> pd.DataFrame:
    """The graded quotes of a ladder holding ``rows``, in a fixed order.

    A row is (market, entity, book, line, p_over, observed_at), all on the one game.
    """
    quotes = pd.DataFrame(  # noqa: F841 - read by name in the insert below
        [
            ("NHL", market, "2026-11-09", entity, book, line, p_over, observed_at)
            for market, entity, book, line, p_over, observed_at in rows
        ],
        columns=[
            "league",
            "market",
            "game_date",
            "entity",
            "book",
            "line",
            "p_over",
            "observed_at",
        ],
    )
    connection = duckdb.connect()
    connection.execute(_SCHEMA_DDL)
    connection.execute("INSERT INTO ladder SELECT * FROM quotes")
    graded = fit_book_consensus.graded_quotes(connection, league)
    return graded.sort_values(["market", "book", "p_over"]).reset_index(drop=True)


def test_a_quote_is_graded_with_the_players_box_score():
    graded = _graded(
        [
            # The box score's accented name is the ladder's plain one.
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Aa Be", "draftkings", 3.5, 0.57, BEFORE),
            ("shots", "Aa Be", "fanduel", 4.5, 0.30, BEFORE),
            ("shots", "Cc Dd", "fanduel", 1.5, 0.60, BEFORE),
        ]
    )

    assert graded["p_over"].tolist() == [0.57, 0.30, 0.55, 0.60]
    assert graded["line"].tolist() == [3.5, 4.5, 3.5, 1.5]
    assert graded["hit"].tolist() == [1.0, 0.0, 1.0, 1.0]
    assert graded["market"].eq("shots").all()
    # The two books at Aa Be's 3.5 price one prop-line; every other rung is its own.
    assert graded["line_id"].nunique() == 3
    assert graded["line_id"][0] == graded["line_id"][2]
    assert str(graded["game_date"].max()) == "2026-11-09"


def test_a_books_last_quote_before_the_start_is_the_one_kept():
    graded = _graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.50, START - pd.Timedelta(minutes=50)),
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Aa Be", "fanduel", 3.5, 0.90, START + pd.Timedelta(minutes=5)),
        ]
    )

    assert graded["p_over"].tolist() == [0.55]


def test_a_quote_long_before_the_props_newest_is_left_out():
    graded = _graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Aa Be", "draftkings", 4.5, 0.28, BEFORE - pd.Timedelta(minutes=91)),
            ("shots", "Aa Be", "betmgm", 4.5, 0.31, BEFORE - pd.Timedelta(minutes=89)),
        ]
    )

    assert graded["book"].tolist() == ["betmgm", "fanduel"]


def test_a_push_and_a_dfs_apps_quote_are_left_out():
    graded = _graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Aa Be", "fanduel", 4.0, 0.40, BEFORE),
            ("shots", "Aa Be", "Underdog", 3.5, 0.50, BEFORE),
        ]
    )

    assert graded[["book", "p_over"]].to_numpy().tolist() == [["fanduel", 0.55]]


def test_a_rung_priced_above_a_lower_rung_of_its_book_is_left_out():
    """A book's chance falls as its line rises; a rung that breaks that is not a price.

    Until the collector read every price as decimal, a rung quoted at 100.0 or longer was
    stored near a third: 2.5 goals at .27, three home runs at .31.
    """
    graded = _graded(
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

    assert graded[["book", "line", "p_over"]].to_numpy().tolist() == [
        ["draftkings", 1.5, 0.30],
        ["draftkings", 0.5, 0.40],
        ["fanduel", 1.5, 0.05],
        ["fanduel", 0.5, 0.35],
    ]


def test_a_market_the_box_score_does_not_hold_and_a_game_with_no_start_are_left_out(monkeypatch):
    rows = [
        ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
        ("blocked", "Aa Be", "fanduel", 0.5, 0.60, BEFORE),
    ]
    assert _graded(rows)["market"].tolist() == ["shots"]

    monkeypatch.setattr(
        fit_book_consensus, "game_starts", lambda league, games: pd.Series({"g1": pd.NaT})
    )
    assert _graded(rows).empty


def test_a_run_over_some_leagues_refuses_to_write_the_committed_table(tmp_path):
    archive = tmp_path / "archive.duckdb"
    duckdb.connect(str(archive)).close()

    result = CliRunner().invoke(
        fit_book_consensus.main, ["--league", "NHL", "--archive", str(archive)]
    )

    assert result.exit_code == 2
    assert "--league needs --out" in result.output


def test_a_league_with_no_graded_quotes_stops_the_run_and_writes_nothing(tmp_path):
    archive, out = tmp_path / "archive.duckdb", tmp_path / "tables.json"
    connection = duckdb.connect(str(archive))
    connection.execute(_SCHEMA_DDL)
    connection.close()

    result = CliRunner().invoke(
        fit_book_consensus.main, ["--league", "NHL", "--archive", str(archive), "--out", str(out)]
    )

    assert result.exit_code == 1
    assert "NHL: no graded quotes" in result.output
    assert not out.exists()
