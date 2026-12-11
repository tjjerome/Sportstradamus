"""A simulated game as text, on four hand-made simulated games: bars, tables, a line's price."""

from dataclasses import replace

import click
import numpy as np
import pandas as pd
import pytest

from sportstradamus import simulation
from sportstradamus.simulation import anchor, render, report, snapshot
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.run import Simulated
from sportstradamus.simulation.validate import Past

PLAYERS = ("ace", "sub", "idle", "host")
# Each player's yards in each simulated game. The substitute sits the last two, and the
# idle player all four.
YARDS = np.array([[40, 90, 0, 10], [60, 70, 0, 20], [40, 0, 0, 30], [60, 0, 0, 20]])
PLAYED = np.array([[1, 1, 0, 1], [1, 1, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]], dtype=bool)
SCORE = np.array([[10, 20], [13, 3], [27, 30], [7, 21]])


def unstyled(function):
    """A render function's text as ``click.echo`` prints it off a terminal: no colour."""
    return lambda *args, **kwargs: click.unstyle(function(*args, **kwargs))


histogram, banner, framed, table = map(
    unstyled, (render.histogram, render.banner, render.framed, render.table)
)
team_tables, player_table, line_report, scoreboard = map(
    unstyled, (render.team_tables, render.player_table, render.line_report, render.scoreboard)
)


def simulated(weights: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)) -> Simulated:
    box = YARDS[:, :, None]
    draws = GameDraws(
        league="NFL",
        teams=("AWY", "HOM"),
        players=PLAYERS,
        side=np.array([0, 0, 0, 1]),
        stats=("rushing yards",),
        box=box,
        first_box=box // 2,
        score=SCORE,
        first_score=SCORE // 2,
        played=PLAYED,
        tilt=np.zeros(SCORE.shape),
        scoring={},
    )
    return Simulated(draws, np.zeros(2), np.zeros(2), np.zeros(2), np.array(weights), None)


def test_a_histogram_draws_one_bar_a_whole_number_scaled_to_the_tallest():
    values = np.repeat([0, 1, 2], [1, 2, 4])

    assert histogram(values, np.ones(7)) == "▂▄█  0 to 2"
    # A simulated game counts by its weight.
    assert histogram(np.array([0, 1]), np.array([3.0, 1.0])) == "█▃  0 to 1"


def test_a_wide_histogram_keeps_to_its_bars_and_one_freak_game_sets_no_scale():
    wide = histogram(np.arange(1000), np.ones(1000))
    freak = histogram(np.array([10] * 999 + [10_000]), np.ones(1000))

    bars, span = wide.split("  ")
    assert len(bars) == render.BARS and span == "4 to 994"
    assert freak == "█  10 to 10"


def test_spread_is_each_columns_weighted_mean_then_the_values_at_its_levels():
    values = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    share = np.array([[0.1, 0.25], [0.2, 0.25], [0.3, 0.25], [0.4, 0.25]])

    mean, low, middle, high = render.spread(values, share)

    assert mean == pytest.approx([3.0, 25.0])
    # The smallest value at or below which that share of the weight lies.
    assert low.tolist() == [1.0, 10.0] and middle.tolist() == [3.0, 20.0]
    assert high.tolist() == [4.0, 40.0]


def test_a_spread_names_the_favourite_and_the_points_it_gives():
    assert render._favorite(("AWY", "HOM"), np.array([20.0, 24.5])) == "HOM -4.5"
    assert render._favorite(("AWY", "HOM"), np.array([24.5, 20.0])) == "AWY -4.5"
    assert render._favorite(("AWY", "HOM"), np.array([22.0, 22.04])) == "pick"


def test_the_banner_sets_the_title_and_up_to_four_lines_beside_the_leagues_art():
    rows = banner("NFL", ["game simulation", "Sun 2026-12-06"]).split("\n")

    assert len(rows) == len(render.FIELD_GOAL)
    assert rows[0].endswith(render.TITLE) and rows[1].endswith("game simulation")
    assert rows[2].endswith("Sun 2026-12-06")
    assert rows[4] == f"{render.INDENT}{render.FIELD_GOAL[4].rstrip()}"
    assert all(row == row.rstrip() for row in rows)
    assert len(banner("NFL", ["a", "b", "c", "d", "e"]).split("\n")) == len(render.FIELD_GOAL)


def test_every_simulated_league_brings_art_of_one_width():
    assert set(render.ART) == set(simulation.LEAGUES)
    for art in render.ART.values():
        assert len({len(row) for row in art}) == 1


def test_a_frame_is_as_wide_as_its_longest_line():
    assert framed(["ab", "abcd"]).split("\n") == [
        "  +--------+",
        "  |  ab    |",
        "  |  abcd  |",
        "  +--------+",
    ]


def test_a_table_sets_names_left_numbers_right_and_its_note_last():
    rows = [["first", "ace", "9.5", "note"], ["", "substitute", "100.0", ""]]

    lines = table(["market", "", "mean", ""], rows, texts=2).split("\n")

    assert lines[0].split() == ["market", "mean"] and len(lines) == 3
    assert lines[1].index("ace") == lines[2].index("substitute")
    assert lines[1].index("9.5") + len("9.5") == lines[2].index("100.0") + len("100.0")
    assert lines[1].endswith("  note") and all(line == line.rstrip() for line in lines)


def test_a_market_is_read_over_the_games_each_player_takes_the_field_in():
    past = Past(
        box=np.array([[55.0], [0.0], [0.0], [31.5]]),
        first_box=np.zeros((4, 1)),
        score=np.array([17.0, 27.0]),
        first_score=np.array([10.0, 13.0]),
        appeared=np.array([True, False, False, True]),
        book=None,
        home_win=np.nan,
        offers=pd.DataFrame(),
    )

    read = render.read_market(simulated(), np.arange(4), "rushing yards", past)

    assert read["plays"].tolist() == [1.0, 0.5, 0.0, 1.0]
    # The substitute's 80 are his mean over the two games he plays, not over all four.
    assert read["mean"].tolist() == [50.0, 80.0, 0.0, 20.0]
    assert read["first"].tolist() == [25.0, 40.0, 0.0, 10.0]
    assert read["expected"].tolist() == [50.0, 40.0, 0.0, 20.0]
    assert render._cells(read, 0) == ["50.0", "55", "40", "40", "60", "25.0", ""]
    # One who did not appear has no result, and one who may sit is said to.
    assert render._cells(read, 1) == ["80.0", "", "70", "70", "90", "40.0", "plays 50%"]
    assert render._cells(read, 3)[1] == "31.5"
    assert render.read_market(simulated(), np.arange(4), "rushing yards", None)["actual"] is None


def test_a_teams_table_ranks_its_players_by_what_each_is_expected_to_add():
    away, home = team_tables(simulated(), {"rushing yards": 2}, None).split("\n\n")

    rows = [line.split() for line in away.split("\n")]
    assert rows[0] == ["AWY", "mean", "p10", "p50", "p90", "1st", "half"]
    # The ace's sure 50 outrank the substitute's 80 in half the games; the idle add nothing.
    assert [row[-6] if row[-1] != "50%" else row[-8] for row in rows[1:]] == ["ace", "sub"]
    assert rows[1][:2] == ["rushing", "yards"] and rows[2][0] == "sub"
    assert home.split("\n")[1].split()[2] == "host"
    assert len(team_tables(simulated(), {"rushing yards": 1}, None).split("\n")) == 5
    roomy = team_tables(simulated(), {"rushing yards": 3}, None).split("\n\n")[0]
    assert "idle" not in roomy and len(roomy.split("\n")) == 3


def test_a_players_table_lists_every_market_the_box_can_form():
    table = player_table(simulated(), 3, ["passing yards", "rushing yards"], None)

    assert [line.split()[:2] for line in table.split("\n")] == [
        ["host", "(HOM)"],
        ["rushing", "yards"],
    ]


def test_a_line_is_priced_over_the_games_its_player_plays_and_two_legs_over_both():
    games = simulated(weights=(0.4, 0.2, 0.2, 0.2))

    one = line_report(games, [(1, "rushing yards", 70.0)], first=False).split("\n")
    two = line_report(
        games, [(1, "rushing yards", 80.0), (0, "rushing yards", 50.0)], first=False
    ).split("\n")

    # He plays the first two games, which hold two thirds and a third of his weight.
    assert one[0].split() == ["sub", "rushing", "yards,", "full", "game"]
    assert "mean 83.3" in one[1] and len(one) == 3
    assert one[2].split("   ") == ["  over 70: 66.7%", "under: 0.0%", "push: 33.3%"]
    # Over both players' games the legs never land together.
    assert two[-1].split("   ") == [
        "  both over: 0.0%",
        "as if unrelated: 22.2%",
        "correlation -1.00",
    ]
    first = line_report(games, [(0, "rushing yards", 25.0)], first=True)
    assert "ace  rushing yards, 1st half" in first and "over 25: 40.0%" in first


def test_two_readings_one_of_which_never_varies_are_unrelated():
    weights = np.full(4, 0.25)
    flags = np.array([True, False, True, False])

    assert render._correlation(flags, flags, weights) == pytest.approx(1.0)
    assert render._correlation(flags, np.ones(4, bool), weights) == 0.0


def test_a_scoreboard_leaves_out_a_tie_no_game_ended_in_and_a_book_that_quoted_none():
    marks = {"by 3": lambda score: np.abs(score[:, 1] - score[:, 0]) == 3}

    unbooked = scoreboard(simulated(), None, marks, None)
    booked = scoreboard(simulated(), np.array([13.0, 20.5]), marks, None)

    assert "tie" not in unbooked and "(no book)" in unbooked and "(book" not in unbooked
    assert "AWY  14.2   25.0%     @     HOM  18.5   75.0%" in unbooked
    # Totals of 16, 28, 30 and 57: as likely over 28.5 as under, though their mean is 32.8.
    assert "spread HOM -4.2 (book HOM -7.5)     over/under 28.5 (book 33.5)" in booked
    assert "1st half  AWY 6.8  HOM 9.0  total 15.8" in booked
    assert "by 3 25.0%" in booked and "final" not in booked


def test_the_spread_histogram_is_in_the_favorites_sign_and_names_who_the_box_does():
    # The home team's score less the away team's in the four games: 10, -10, 3 and 14.
    home, away, level = (
        scoreboard(simulated(weights), None, {}, None).split("\n")[-2:]
        for weights in ((0.25,) * 4, (0.1, 0.7, 0.1, 0.1), (0.0, 3 / 13, 10 / 13, 0.0))
    )

    # Below zero the named team wins by that much, so a home favourite's row mirrors those.
    assert home[0].startswith("  spread HOM  █   █      █            █  -14 to 10")
    assert away[0].startswith("  spread AWY  █            ▂      ▂   ▂  -10 to 14")
    # A pick names the home team.
    assert level[0].startswith("  spread HOM  █            ▃  -3 to 10")
    assert home[1].startswith("  total       █")


def test_the_win_chance_is_scored_beside_the_books_on_the_games_it_quoted():
    lines = pd.DataFrame(
        {
            "market": "moneyline",
            "segment": "full",
            "run": "book",
            # The home team wins by 3, loses by 7 and ties; the book quoted no fourth game.
            "Result": [3.0, -7.0, 0.0, 10.0],
            # A simulation sure of a win that was lost is scored at the floor, not at none.
            "P": [0.7, 1.0, 0.5, 0.9],
            # The book's chance the home team does not win.
            "Odds": [0.4, 0.5, 0.5, np.nan],
        }
    )
    others = [lines.assign(market="total", P=0.0), lines.assign(segment="first", P=0.0)]

    text = report._moneyline(pd.concat([lines, *others]))

    row = text.split("\n")[-1].split()
    brier = [(0.3**2 + 1.0**2) / 3, (0.4**2 + 0.5**2) / 3]
    loss = -(np.log(0.7) + np.log(report.LOG_FLOOR) + np.log(0.5)) / 3
    assert row[:2] == ["book", "3"]
    assert [float(cell) for cell in row[2:]] == pytest.approx(
        [brier[0], loss, brier[1], -(np.log(0.6) + 2 * np.log(0.5)) / 3], abs=5e-5
    )


def test_the_run_is_summed_up_by_game_and_by_how_the_weighing_met_the_book():
    games = pd.DataFrame(
        {
            "game_id": ["a", "a", "b", "b", "c", "c"],
            "side": ["away", "home"] * 3,
            "book": [20.0, 24.0, np.nan, np.nan, 17.0, 27.0],
            "own": [22.0, 23.0, 21.0, 21.0, 18.0, 26.0],
            "mean": [20.3, 24.304, 21.0, 21.0, 17.3, 27.29],
            "even": [44.01, 44.01, 41.5, 41.5, 43.98, 43.98],
            "effective": [9_000.0, 9_000.0, 10_000.0, 10_000.0, 9_500.0, 9_500.0],
            "book_weight": [0.9, 0.9, 0.5, 0.5, 1.0, 1.0],
            "seconds own": [1.0, 1.0, 3.0, 3.0, 2.0, 2.0],
            "seconds book": [2.0, 2.0, 4.0, 4.0, 3.0, 3.0],
            "seconds read": [0.5, 0.5, 1.5, 1.5, 1.0, 1.0],
        }
    )

    text = report._run(games)

    assert text.startswith("3 games; seconds a game: 2.00 at the engine's own rating, 3.00 weighed")
    assert "1.00 read" in text
    # A weight under 1 leaves the engine's own rating a say, so it is named beside the gaps
    # it explains. The widest miss either way counts, on the games a book quoted.
    assert "weight on the book's team totals: least 0.90, most 1.00" in text
    assert "even total against the book's total: largest gap 0.020" in text
    assert "mean spread against the book's: largest gap 0.010" in text
    assert "mean total over the book's: +0.60" in text
    assert "least 9,000, middle 9,250" in text
    assert "mean +0.25, mean size 1.25" in text


def test_a_snapshot_row_reads_a_games_lines_off_its_weighed_simulated_games():
    read = simulated((0.1, 0.2, 0.3, 0.4))
    tied_once = np.array([[10, 20], [13, 13], [27, 30], [7, 21]])
    draws = replace(read.draws, teams=("ZED", "ACE"), score=tied_once)
    read = replace(read, draws=draws, book=np.array([14.0, 21.5]))

    (row,) = snapshot.game_rows({("NFL", "one"): ("2026-11-29", read)}).to_dict("records")

    assert [row[key] for key in ("League", "Date", "Game", "Away", "Home")] == [
        "NFL",
        "2026-11-29",
        "ACE/ZED",
        "ZED",
        "ACE",
    ]
    assert (row["Book Away"], row["Book Home"]) == (14.0, 21.5)
    assert (row["Away Score"], row["Home Score"]) == pytest.approx((14.5, 22.0))
    assert (row["Home Win"], row["Tie"]) == pytest.approx((0.8, 0.2))
    assert row["Total"] == anchor.even_line(tied_once.sum(axis=1), read.weights)
    expected = {
        "Total": ([26, 28, 30, 57], [0.2, 0.4, 0.1, 0.3]),
        "Spread": ([0, 3, 10, 14], [0.2, 0.3, 0.1, 0.4]),
        "Away": ([7, 10, 13, 27], [0.4, 0.1, 0.2, 0.3]),
        "Home": ([13, 20, 21, 30], [0.2, 0.1, 0.4, 0.3]),
        # The first segment's scores are the fixture's halved: 5-10, 6-1, 13-15, 3-10.
        "First Total": ([7, 13, 15, 28], [0.2, 0.4, 0.1, 0.3]),
        "First Spread": ([-5, 2, 5, 7], [0.2, 0.3, 0.1, 0.4]),
    }
    for line, (values, mass) in expected.items():
        assert row[f"{line} Values"].tolist() == values
        assert row[f"{line} Mass"] == pytest.approx(mass)
    assert (row["First Away Score"], row["First Home Win"], row["First Tie"]) == pytest.approx(
        (0.5 + 1.2 + 3.9 + 1.2, 0.8, 0.0)
    )
