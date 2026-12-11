"""A played game's scored rows, and the scorecard's reading of them, on a made-up engine."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import gates, validate, walks
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import simulate_game

GAME = Game("NFL", "g", pd.Timestamp("2026-12-06"), 2026, "AWY", "HOM")
PLAYERS = ("away back", "home back", "home reserve")
RESERVE = 2
# Stats no league defines, so each is read as its own market.
STATS = ("gains", "touches")
SCORING = {"fantasy": {"gains": 0.1, "touches": 0.5}}
MEANS = np.array([20.0, 24.0])
BOOK = np.array([17.5, 27.5])
MARKS = {"by 3": lambda score: np.abs(score[:, 1] - score[:, 0]) == 3}


@dataclass(frozen=True)
class Inputs:
    strength: np.ndarray


def simulate(inputs: Inputs, n_sims: int, rng: np.random.Generator) -> GameDraws:
    """Poisson points at each team's strength; the reserve sits every other simulated game."""
    score = rng.poisson(MEANS * np.exp(inputs.strength), (n_sims, 2))
    box = np.stack(
        [rng.poisson([60.0, 80.0, 20.0], (n_sims, 3)), rng.poisson([15.0, 18.0, 4.0], (n_sims, 3))],
        axis=2,
    )
    played = np.ones((n_sims, len(PLAYERS)), bool)
    played[::2, RESERVE] = False
    box[~played] = 0
    return GameDraws(
        league="NFL",
        teams=("AWY", "HOM"),
        players=PLAYERS,
        side=np.array([0, 1, 1]),
        stats=STATS,
        box=box,
        first_box=box // 2,
        score=score,
        first_score=rng.binomial(score, 0.5),
        played=played,
        # A Poisson score counts at a strength shift higher by exp(shift * score).
        tilt=score.astype(float),
        scoring=SCORING,
    )


@pytest.fixture(scope="module")
def past():
    offers = pd.DataFrame(
        {
            "Player": ["home back", "home reserve"],
            "market": ["gains", "fantasy"],
            "Line": [79.5, 4.0],
            "Result": [91.0, 4.0],
            "Odds": [0.5, 0.4],
        }
    )
    return validate.Past(
        box=np.array([[70.0, 14.0], [91.0, 20.0], [0.0, 0.0]]),
        first_box=np.array([[30.0, 8.0], [50.0, 9.0], [0.0, 0.0]]),
        score=np.array([17.0, 27.0]),
        first_score=np.array([10.0, 13.0]),
        appeared=np.array([True, True, False]),
        book=BOOK,
        home_win=0.7,
        offers=offers,
    )


@pytest.fixture(scope="module")
def frames(past):
    return validate.replay(
        simulate, Inputs(np.zeros(2)), GAME, past, 1.0, ["gains", "fantasy"], MARKS
    )


def test_a_scored_row_reads_the_simulated_games_as_a_count_of_them_does():
    rng = np.random.default_rng(1)
    values = rng.poisson([3.0, 20.0], (300, 2)).astype(float)
    share = rng.random((300, 2))
    share /= share.sum(axis=0)
    result, line = np.array([2.0, 24.0]), np.array([2.0, 19.5])

    rows = validate.read_rows(values, share, result, line)

    for at, row in rows.iterrows():
        drawn, weight = values[:, at], share[:, at]
        apart = np.abs(drawn[:, None] - drawn[None])
        assert row["Result"] == result[at] and row["Line"] == line[at]
        assert row["EV"] == row["Blended_EV"] == pytest.approx(weight @ drawn)
        assert row["SUM_CDF"] == pytest.approx(weight[drawn <= result[at]].sum())
        assert row["SUM_PMF"] == pytest.approx(weight[drawn == result[at]].sum())
        assert row["CRPS"] == pytest.approx(
            weight @ np.abs(drawn - result[at]) - weight @ apart @ weight / 2
        )
        assert row["P"] == pytest.approx(
            weight[drawn > line[at]].sum() + weight[drawn == line[at]].sum() / 2
        )
        below = weight[drawn < row["SUM_Q25"]].sum()
        assert below < 0.25 <= below + weight[drawn == row["SUM_Q25"]].sum()


def test_a_row_without_a_line_is_priced_at_none():
    values, share = np.arange(4.0)[:, None], np.full((4, 1), 0.25)

    unpriced = validate.read_rows(values, share, np.array([1.0]), np.array([np.nan]))

    assert np.isnan(unpriced.at[0, "P"])
    assert "P" not in validate.read_rows(values, share, np.array([1.0]))


def test_a_games_lines_are_its_total_the_home_spread_twice_and_each_teams_points():
    assert validate.game_lines(np.array([[17, 24], [30, 10]])).tolist() == [
        [41.0, 7.0, 7.0, 17.0, 24.0],
        [40.0, -20.0, -20.0, 30.0, 10.0],
    ]


def test_the_run_at_the_books_line_meets_it_and_the_run_at_the_engines_rating_does_not(frames):
    games = frames["games"]
    lines = frames["lines"].set_index(["run", "segment", "market"])

    assert games["team"].tolist() == ["AWY", "HOM"] and games["book"].tolist() == BOOK.tolist()
    assert games["own"].to_numpy() == pytest.approx(MEANS, rel=0.03)
    # The weighted games are as likely over the book's total as under, and their mean
    # spread is the book's; a total's mean lies over its even line.
    assert games["even"].to_numpy() == pytest.approx(BOOK.sum(), abs=0.02)
    assert games["mean"].diff()[1] == pytest.approx(BOOK[1] - BOOK[0])
    assert lines.at[("book", "full", "total"), "P"] == pytest.approx(0.5, abs=0.002)
    assert (games["effective"] > 9_000).all()
    assert games["book_weight"].tolist() == [1.0, 1.0]
    assert BOOK.sum() < lines.at[("book", "full", "total"), "EV"] < BOOK.sum() + 0.5
    assert lines.at[("own", "full", "total"), "EV"] == pytest.approx(MEANS.sum(), rel=0.03)
    assert all((frame["game_id"] == "g").all() for frame in frames.values())
    assert all((frame["Date"] == "2026-12-06").all() for frame in frames.values())
    assert all((frame["league"] == "NFL").all() for frame in frames.values())


def test_a_full_games_lines_are_priced_at_the_books_and_a_first_segments_at_none(frames):
    lines = frames["lines"].set_index(["run", "segment", "market"])
    priced = ["Line", "Odds", "Result", "MeanYr"]

    assert lines.loc[("book", "full", "total"), priced].tolist() == [45.0, 0.5, 44.0, 45.0]
    assert lines.loc[("book", "full", "spread"), priced].tolist() == [10.0, 0.5, 10.0, 10.0]
    # The moneyline is the spread at 0, against the book's chance the home team loses.
    assert lines.loc[("book", "full", "moneyline"), priced].tolist() == pytest.approx(
        [0.0, 0.3, 10.0, 10.0]
    )
    assert 0.5 < lines.at[("book", "full", "moneyline"), "P"] < 1
    first = lines.loc[("book", "first", "total")]
    assert first["Result"] == 23.0 and np.isnan([first["Line"], first["Odds"], first["P"]]).all()
    # A mark's mean is its chance, and its result whether it happened.
    mark = lines.loc[("book", "full", "by 3")]
    assert 0 < mark["EV"] < 0.2 and mark["Result"] == 0.0


def test_only_a_player_who_appeared_is_scored_on_each_market_and_segment(frames):
    players = frames["players"].set_index(["Player", "market", "segment"])

    assert len(players) == 2 * 2 * 2
    assert "home reserve" not in players.index.get_level_values("Player")
    # A weighted market is read off the box through the league's scoring.
    assert players.at[("home back", "fantasy", "full"), "Result"] == pytest.approx(19.1)
    assert players.at[("home back", "fantasy", "first"), "Result"] == pytest.approx(9.5)
    assert players.at[("away back", "gains", "full"), "EV"] == pytest.approx(60.0, rel=0.02)


def test_a_posted_line_is_priced_over_the_games_its_player_took_the_field_in(past):
    sim = simulate_game(simulate, Inputs(np.zeros(2)), GAME, BOOK, 1.0, n_sims=2_000)

    posted = validate.posted_rows(sim, past.offers).set_index("Player")

    took_field = sim.draws.played[:, RESERVE]
    fantasy = sim.draws.box[:, RESERVE] @ [0.1, 0.5]
    weight = sim.weights * took_field
    over = np.where(np.isclose(fantasy, 4.0), 0.5, fantasy > 4.0)
    assert posted.at["home reserve", "P"] == pytest.approx(weight @ over / weight.sum())
    assert posted.loc["home reserve", ["Line", "Result", "Odds"]].tolist() == [4.0, 4.0, 0.4]
    assert posted.at["home back", "EV"] == pytest.approx(80.0, rel=0.02)
    assert validate.posted_rows(sim, past.offers.iloc[:0]).empty


def test_each_teams_box_is_its_players_summed_beside_what_happened(frames):
    teams = frames["teams"]
    assert teams[["side", "team", "stat"]].to_numpy().tolist() == [
        ["away", "AWY", "gains"],
        ["away", "AWY", "touches"],
        ["home", "HOM", "gains"],
        ["home", "HOM", "touches"],
    ]
    by_stat = teams.set_index(["side", "stat"])
    assert by_stat["Result"].tolist() == [70.0, 14.0, 91.0, 20.0]
    # The home reserve sits every other simulated game: he adds half his 20 gains to a game.
    assert by_stat.at[("away", "gains"), "EV"] == pytest.approx(60.0, rel=0.01)
    assert by_stat.at[("home", "gains"), "EV"] == pytest.approx(80.0 + 20.0 / 2, rel=0.01)


def test_a_posted_line_the_simulation_cannot_price_is_left_out(past):
    sim = simulate_game(simulate, Inputs(np.zeros(2)), GAME, BOOK, 1.0, n_sims=2_000)
    unlisted = past.offers.assign(Player="nobody listed")
    unformed = past.offers.assign(market="longest gain")
    offers = pd.concat([unlisted, past.offers, unformed], ignore_index=True)

    posted = validate.posted_rows(sim, offers)

    assert posted[["Player", "market"]].to_numpy().tolist() == [
        ["home back", "gains"],
        ["home reserve", "fantasy"],
    ]
    assert posted["P"].between(0, 1).all()
    assert validate.posted_rows(sim, unlisted).empty
    assert validate.posted_rows(sim, unformed).empty


def test_a_replay_may_score_no_player_market_and_counts_the_posted_lines_it_left_out(past):
    unlisted = past.offers.assign(Player="nobody listed")
    unformed = past.offers.assign(market="longest gain")
    offers = pd.concat([past.offers, unlisted, unformed], ignore_index=True)

    frames = validate.replay(
        simulate, Inputs(np.zeros(2)), GAME, replace(past, offers=offers), 1.0, (), {}
    )

    assert frames["players"].empty
    assert frames["posted"]["Player"].tolist() == ["home back", "home reserve"]
    # The lines in markets the box can form, and those of them naming a player it did not list;
    # a line in a market it cannot form is no line the simulation was asked to price.
    assert frames["games"]["posted_lines"].tolist() == [4, 4]
    assert frames["games"]["unlisted_lines"].tolist() == [2, 2]
    assert len(frames["teams"]) == 4 and len(frames["lines"]) == 2 * 2 * 5


def test_a_players_usual_is_his_mean_over_the_year_before_each_game():
    games = pd.DataFrame(
        {
            "player id": ["a", "b", "a", "a", "a"],
            "game_date": pd.to_datetime(
                ["2025-09-07", "2026-09-06", "2026-09-06", "2026-09-13", "2026-09-20"]
            ),
        }
    )
    values = pd.DataFrame({"yards": [100.0, 7.0, 40.0, 60.0, 80.0]})

    usual = gates.usual(games, values)

    # A first game has none, and the game of 2025 is over a year behind his last two.
    assert usual["yards"].tolist() == pytest.approx(
        [np.nan, np.nan, 100.0, 40.0, 50.0], nan_ok=True
    )


def test_a_walks_usual_is_one_mean_a_scored_row_market_and_segment():
    games = pd.DataFrame(
        {
            "game_id": ["g1", "g2", "g2", "g2"],
            "game_date": pd.to_datetime(["2026-09-06"] + ["2026-09-13"] * 3),
            "player id": ["a", "a", "b", "c"],
            "gains": [40.0, 60.0, 5.0, 9.0],
            "scores": [1.0, 0.0, 0.0, 0.0],
        }
    )
    segments = {"game": games, "first": games.assign(gains=games["gains"] / 2)}
    # Two ids under one display name are one row of a replay, so one usual.
    names = pd.Series({"a": "Ann", "b": "Bo", "c": "Bo"})

    means = walks.usual(
        segments,
        ("gains", "scores"),
        {"fantasy": {"gains": 0.1, "scores": 6.0}},
        ["gains", "fantasy"],
        names,
        games["game_id"] == "g2",
    )

    assert not means.duplicated(walks.ROW).any() and len(means) == 2 * 2 * 2
    assert (means["game_id"] == "g2").all()
    ann = means[means["Player"] == "Ann"].set_index(["market", "segment"])["MeanYr"]
    assert ann.to_dict() == {
        ("gains", "game"): 40.0,
        ("fantasy", "game"): 10.0,
        ("gains", "first"): 20.0,
        ("fantasy", "first"): 8.0,
    }
    assert means.loc[means["Player"] == "Bo", "MeanYr"].isna().all()


def test_a_walks_replays_come_as_one_frame_a_name_each_player_row_beside_his_usual():
    row = {"game_id": "g1", "Player": "Ann", "market": "yards", "segment": "game"}
    later = [row | {"game_id": "g2"}, row | {"game_id": "g2", "Player": "Bo"}]
    replays = [
        {"players": pd.DataFrame([row]), "games": pd.DataFrame({"game_id": ["g1"]})},
        {"players": pd.DataFrame(later), "games": pd.DataFrame({"game_id": ["g2"]})},
    ]
    means = pd.DataFrame([row | {"MeanYr": 40.0}, later[0] | {"MeanYr": 55.0}])

    frames = walks.gathered(replays, means)

    assert frames["games"]["game_id"].tolist() == ["g1", "g2"]
    # A player with no game in the year behind him keeps his row, his usual unknown.
    assert frames["players"]["Player"].tolist() == ["Ann", "Ann", "Bo"]
    assert frames["players"]["MeanYr"].tolist() == pytest.approx([40.0, 55.0, np.nan], nan_ok=True)


def test_posted_lines_are_the_priced_rows_since_a_date_with_the_books_chance_of_the_under(
    tmp_path, monkeypatch
):
    matrix = pd.DataFrame(
        {
            "Date": ["2026-09-06T00:00:00"] + ["2026-09-13T00:00:00"] * 3,
            "Player": ["early", "posted", "app", "stand-in"],
            "Line": [50.5, 60.5, 70.5, 80.5],
            "Odds": [0.5, 0.6, 0.45, 0.5],
            "Result": [40.0, 70.0, 80.0, 90.0],
            "QuoteAuthenticity": ["authentic", "authentic", "pickem", "synthetic"],
            "QuoteSource": "book",
            "MeanYr": 55.0,
            "a feature": 1.0,
        }
    )
    matrix.to_parquet(tmp_path / "NFL_rushing-yards.parquet")
    monkeypatch.setattr(gates, "MATRIX_DIR", tmp_path)

    lines = gates.posted_lines("NFL", ["rushing yards"], pd.Timestamp("2026-09-10"))

    assert lines["Player"].tolist() == ["posted", "app"]
    assert lines["Odds"].tolist() == pytest.approx([0.4, 0.55])
    assert lines["Date"].tolist() == ["2026-09-13"] * 2
    assert (lines["market"] == "rushing yards").all() and "a feature" not in lines


def test_a_summary_row_holds_a_groups_plain_errors_and_the_scorecards_gates():
    rng = np.random.default_rng(5)
    days, players = 60, 12
    mean = rng.uniform(4.0, 30.0, days * players)
    simulated = rng.poisson(mean, (500, len(mean))).astype(float)
    result = rng.poisson(mean).astype(float)
    # Lines well under the mean, which the book still calls a coin flip.
    rows = validate.read_rows(
        simulated, np.full_like(simulated, 1 / 500), result, np.floor(mean) - 2.5
    ).assign(
        market="yards",
        Date=np.repeat(pd.date_range("2026-09-06", periods=days).strftime("%Y-%m-%d"), players),
        Player=np.tile([f"player {number}" for number in range(players)], days),
        MeanYr=mean,
        Odds=0.5,
        QuoteAuthenticity="authentic",
    )

    (row,) = gates.summarize(rows, ["market"], "NFL").to_dict("records")

    assert row["market"] == "yards" and row["n"] == len(rows)
    assert row["mean_error"] == pytest.approx((rows["EV"] - result).mean())
    assert row["mae"] == pytest.approx((rows["EV"] - result).abs().mean())
    assert row["mae_usual"] == pytest.approx(np.abs(mean - result).mean())
    assert row["crps"] == pytest.approx(rows["CRPS"].mean())
    assert row["g1_brier_diff_mean"] < 0
