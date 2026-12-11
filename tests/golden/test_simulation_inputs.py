"""What a run reads of a game as of its moment: the books' team totals and the injury report."""

from dataclasses import replace

import pandas as pd
import pytest

from sportstradamus.helpers.io import write_capture_parquet
from sportstradamus.simulation import inputs
from sportstradamus.simulation.inputs import Game, book_totals, listed_statuses, named_games

GAME = Game("NFL", "g", pd.Timestamp("2026-12-06"), 2026, "AWY", "HOM")
RUN = pd.Timestamp("2026-12-05 18:20")
BAND = (5.0, 50.0)


def quotes(rows: list[tuple]) -> pd.DataFrame:
    """``Archive.get_team_quotes`` rows from (team, book, total, hours before the run)."""
    frame = pd.DataFrame(rows, columns=["entity", "book", "ev", "hours"])
    return frame.assign(
        game_date=GAME.date, observed_at=RUN - pd.to_timedelta(frame["hours"], unit="h")
    ).drop(columns="hours")


def test_a_team_total_is_the_median_of_each_books_newest_quote_before_the_run():
    polled = quotes(
        [
            # The run reads the first book at 21, not the 30 it quoted a day before or the 10
            # it moved to an hour after.
            ("AWY", "one", 30.0, 24),
            ("AWY", "one", 21.0, 2),
            ("AWY", "one", 10.0, -1),
            ("AWY", "two", 23.0, 3),
            ("AWY", "three", 24.0, 5),
            ("HOM", "one", 26.0, 2),
            ("HOM", "two", 27.5, 3),
        ]
    )

    assert book_totals(polled, GAME, RUN, BAND) == pytest.approx([23.0, 26.75])


def test_a_quote_taken_once_the_game_has_started_is_not_its_line():
    kickoff = RUN - pd.Timedelta(hours=3)
    started = replace(GAME, start=kickoff)
    polled = quotes(
        [
            ("AWY", "one", 21.0, 5),
            # Two hours into the game the book quotes the score it now expects.
            ("AWY", "one", 38.0, 1),
            ("HOM", "one", 24.0, 5),
            ("HOM", "one", 9.0, 1),
        ]
    )

    assert book_totals(polled, started, RUN, BAND) == pytest.approx([21.0, 24.0])
    # A run before the start reads up to its own moment, as for a game with no start known.
    assert book_totals(polled, started, kickoff - pd.Timedelta(hours=3), BAND) is None
    assert book_totals(polled, GAME, RUN, BAND) == pytest.approx([38.0, 9.0])


def test_a_quote_no_game_could_reach_moves_no_total():
    sound = [("AWY", book, 20.0 + step, 1) for step, book in enumerate(("one", "two", "three"))]
    junk = [("AWY", "four", 582.0, 1), ("AWY", "five", -74.0, 1)]
    home = [("HOM", "one", 24.0, 1)]

    assert book_totals(quotes(sound + junk + home), GAME, RUN, BAND)[0] == pytest.approx(21.0)


def test_a_book_whose_newest_quote_is_junk_is_left_out_not_read_at_its_older_one():
    polled = quotes(
        [
            ("AWY", "one", 20.0, 1),
            ("AWY", "two", 30.0, 9),
            ("AWY", "two", 0.0, 1),
            ("HOM", "one", 24.0, 1),
        ]
    )

    assert book_totals(polled, GAME, RUN, BAND)[0] == pytest.approx(20.0)


def test_a_game_a_team_has_no_quote_for_has_no_book_line():
    other_day = quotes([("HOM", "one", 24.0, 1)]).assign(game_date=pd.Timestamp("2026-12-13"))
    polled = pd.concat([quotes([("AWY", "one", 20.0, 1), ("HOM", "one", 24.0, -1)]), other_day])

    assert book_totals(polled, GAME, RUN, BAND) is None
    assert book_totals(polled.iloc[:0], GAME, RUN, BAND) is None


@pytest.fixture
def captures(tmp_path, monkeypatch):
    monkeypatch.setattr(inputs, "INJURY_CAPTURE_DIR", tmp_path)
    for polled_at, status in (
        ("2026-12-03 15:20:07", "Questionable"),
        ("2026-12-05 17:20:05", "Doubtful"),
        ("2026-12-05 19:20:06", "Out"),
        # A later day's capture, at an hour before the run's own.
        ("2026-12-06 09:20:04", "Injured Reserve"),
    ):
        report = pd.DataFrame(
            {
                "team": ["HOM", "AWY"],
                "name": ["Tre' Runner Jr.", "José Catcher"],
                "status": [status, "Out"],
                "position": ["RB", "WR"],
            }
        )
        write_capture_parquet(report, tmp_path / "NFL", pd.Timestamp(polled_at))
    return tmp_path


def test_the_report_is_the_newest_capture_at_or_before_the_run(captures):
    report = listed_statuses("NFL", RUN)

    assert report.columns.tolist() == ["team", "name", "status"]
    assert report["status"].tolist() == ["Doubtful", "Out"]
    # The capture of the run's own stamp is the run's.
    assert listed_statuses("NFL", pd.Timestamp("2026-12-05 19:20:06"))["status"][0] == "Out"
    # A run on a day with no capture reads the day before's last.
    assert listed_statuses("NFL", pd.Timestamp("2026-12-04 09:00"))["status"][0] == "Questionable"


def test_a_listed_name_is_spelled_as_the_gamelog_spells_it(captures):
    assert listed_statuses("NFL", RUN)["name"].tolist() == ["Tre' Runner", "Jose Catcher"]


def test_a_run_before_any_capture_or_in_a_league_with_none_reads_nobody_listed(captures):
    for league, at in (("NFL", pd.Timestamp("2026-12-03 15:00")), ("NHL", RUN)):
        report = listed_statuses(league, at)

        assert report.empty
        assert report.columns.tolist() == ["team", "name", "status"]


def test_an_offer_names_the_game_its_team_plays_that_day_under_a_boards_code_for_it_too():
    games = [GAME, replace(GAME, game_id="next", date=pd.Timestamp("2026-12-13"))]
    offers = pd.DataFrame(
        {
            "Date": ["2026-12-06", "2026-12-06", "2026-12-13", "2026-12-06", "2026-12-07"],
            "Team": ["HOM", "HM", "AWY", "AW", "HOM"],
        },
        index=[4, 2, 9, 7, 1],
    )

    named = named_games(games, offers, {"HM": "HOM"})

    assert named.to_dict() == {4: "g", 2: "g", 9: "next", 7: None, 1: None}
