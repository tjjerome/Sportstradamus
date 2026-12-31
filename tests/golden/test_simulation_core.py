"""The simulation's shared pieces: sampling and rates, the strength solve, the simulated games'
markets, the stored simulations, the book's totals and injury reports, rosters, the replay's
scoring and the report's tables."""

import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from sportstradamus.helpers.io import write_capture_parquet
from sportstradamus.simulation import (
    anchor,
    draws,
    gates,
    inputs,
    rates,
    roster,
    run,
    sampling,
    scripts,
    store,
    validate,
)
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.inputs import (
    Game,
    Margin,
    book_totals,
    listed_statuses,
    named_games,
)

GRID = (np.arange(200_000) + 0.5) / 200_000


def made_up_games(strength, sims=10_000, seed=0, base=(21.0, 24.0), spread=0.12, cross=0.0):
    """Simulated games whose scoring follows each team's form: its strength and a day's luck.

    ``tilt`` is the luck in the units a strength shift weighs it by (``GameDraws.tilt``), and
    ``cross`` how far a team's scoring falls with the other team's form.
    """
    rng = np.random.default_rng(seed)
    luck = rng.standard_normal((sims, 2))
    form = np.asarray(strength) + spread * luck
    rate = np.asarray(base) * np.exp(form - cross * form[:, ::-1])
    score = rng.poisson(rate).astype(float)
    return SimpleNamespace(score=score, tilt=luck / spread, exposure=None)


def streamed_games(strength, sims=40_000, seed=0):
    """Simulated games of three periods whose goals and saved shots come at rates strength speeds.

    A team behind shoots more in its next period, so what a game's rates led to expect goes by
    how it went (``GameDraws.exposure``), and a saved shot answers strength by half as much.
    """
    rng = np.random.default_rng(seed)
    loads = np.array([1.0, 0.5])
    count, exposure = (np.zeros((sims, 2, 2)) for _ in range(2))
    for _ in range(3):
        goals = count[..., 0]
        chase = np.where(goals < goals[:, ::-1], 2.0, 1.0)
        rate = chase[..., None] * np.array([1.0, 9.0]) * np.exp(np.outer(strength, loads))
        exposure += rate
        count += rng.poisson(rate)
    return SimpleNamespace(
        score=count[..., 0], saves=count[..., 1], tilt=count @ loads, exposure=exposure, loads=loads
    )


def test_draw_category_follows_its_weights():
    weights = np.array([0.2, 0.5, 0.3])
    cumulative = np.tile(sampling.cumulative_rows(weights), (GRID.size, 1))

    drawn = sampling.draw_category(cumulative, GRID.astype(np.float32))

    assert np.bincount(drawn, minlength=3) / GRID.size == pytest.approx(weights, abs=1e-4)


def test_decayed_sums_halve_a_games_weight_every_half_life():
    history = pd.DataFrame(
        {"player": ["a", "b", "a", "a"], "targets": [8.0, 5.0, 4.0, 2.0], "team": ["x"] * 4}
    )

    sums = rates.decayed_sums(history, "player", half_life=2.0)

    assert sums.loc["a", "targets"] == pytest.approx(2.0 + 4.0 / np.sqrt(2) + 8.0 / 2)
    assert sums.loc["b", "targets"] == pytest.approx(5.0)
    assert list(sums.columns) == ["targets"]


def test_an_absent_players_share_goes_mostly_to_those_like_him_and_stays_on_his_team():
    share = np.array([0.4, 0.3, 0.3, 0.5, 0.5])
    team = np.array([0, 0, 0, 1, 1])
    group = np.array([0, 0, 1, 0, 1])
    active = np.array([[False, True, True, True, True], [True, True, True, True, True]])

    spread = rates.spread_absent(share, active, team, group, same_group=3.0)

    assert spread[1] == pytest.approx(share)
    assert spread[0, 0] == 0
    assert spread[0, :3].sum() == pytest.approx(1.0)
    assert spread[0, 3:] == pytest.approx(share[3:])
    # Equal shares before: the teammate of his own group takes three parts to the other's one.
    assert spread[0, 1] - share[1] == pytest.approx(3 * (spread[0, 2] - share[2]))


def test_the_strength_solve_lands_the_engines_mean_scores_on_the_books_totals():
    asked = []

    def pilot(strength):
        asked.append(strength)
        # A team scores against the other team's strength as well as with its own.
        return made_up_games(strength, sims=anchor.PILOT_SIMS, cross=0.2)

    book = np.array([27.0, 16.5])

    strength, own = anchor.solve_strength(pilot, book, 1.0)

    assert not asked[0].any() and own == pytest.approx(pilot(np.zeros(2)).score.mean(axis=0))
    full = made_up_games(strength, sims=200_000, seed=5, cross=0.2)
    alike = np.full(200_000, 5e-6)
    lifted = anchor.as_means(book, full.score.sum(axis=1), alike)
    assert full.score.mean(axis=0) == pytest.approx(lifted, rel=0.03)
    # Too far for one pilot to read: each later one is run where the last pointed.
    assert 2 < len(asked) - 1 <= 1 + anchor.MAX_STEPS
    # The limit is in spreads of a pilot's own tilt, which its games place within a few percent.
    assert all(
        np.abs(step).max() <= anchor.TILT_LIMIT * 0.12 * 1.05
        for step in np.diff(asked[:-1], axis=0)
    )


def test_games_whose_events_strength_speeds_read_at_another_strength_as_games_drawn_there():
    """Weights off the events and what their rates led to expect: the mean of every count and
    how often the home team wins land where fresh games do."""
    shift = np.array([-0.3, 0.3])
    games, fresh = streamed_games(np.zeros(2), 200_000), streamed_games(shift, 200_000, 1)

    weights = anchor.weigh(games, shift)

    def read(each, weigh):
        home_wins = each.score[:, 1] > each.score[:, 0]
        return [*weigh @ each.score, *weigh @ each.saves, weigh @ home_wins]

    alike = np.full(len(fresh.score), 1 / len(fresh.score))
    assert read(games, weights) == pytest.approx(read(fresh, alike), rel=0.006)
    assert anchor.effective_number(weights) < 0.5 * len(games.score)
    small = shift / 3
    met = anchor.shift_to(games.score, anchor.weigh(games, small) @ games.score, games)
    assert met == pytest.approx(small, abs=1e-6)


@dataclass(frozen=True)
class Rated:
    strength: np.ndarray


def test_a_game_its_pilots_left_short_of_the_line_is_simulated_once_more_where_it_points():
    game = Game("NFL", "g", pd.Timestamp("2026-12-06"), 2026, "AWY", "HOM")
    book = np.array([24.0, 20.0])
    asked = []

    def engine(misread: float):
        def simulate(inputs, sims, rng):
            asked.append(sims)
            # A pilot that reads both teams this far above the games it leads to.
            high = misread if sims == anchor.PILOT_SIMS else 0.0
            return made_up_games(inputs.strength + high, sims)

        return simulate

    true = run.simulate_game(engine(0.0), Rated(np.zeros(2)), game, book, 1.0)
    assert asked.count(run.N_SIMS) == 1
    # The floor is a share of the games simulated, however few are asked for.
    run.simulate_game(engine(0.0), Rated(np.zeros(2)), game, book, 1.0, n_sims=4_000)
    assert asked.count(4_000) == 1

    asked.clear()
    misled = run.simulate_game(engine(0.08), Rated(np.zeros(2)), game, book, 1.0)

    # The games the pilots led to are worth under the floor at the line. Read as one more
    # pilot, they lead to games simulated where a true pilot's are.
    assert asked.count(run.N_SIMS) == 2
    assert misled.strength == pytest.approx(true.strength, abs=0.01)
    assert anchor.effective_number(misled.weights) > 0.95 * run.N_SIMS


def test_the_book_weight_is_the_one_whose_blend_with_the_lifted_totals_foretells_the_scores():
    rng = np.random.default_rng(0)
    means = np.array([[18.0, 26.0], [24.0, 20.0], [21.0, 21.0]])
    pilots = [rng.negative_binomial(4, 4 / (4 + mean), (2_000, 2)).astype(float) for mean in means]
    # Each pilot read at a strength its games were not drawn at, as one read at a home edge is.
    weights = [
        anchor.weigh(SimpleNamespace(tilt=scores, exposure=None), np.array([-0.03, 0.03]))
        for scores in pilots
    ]
    own = np.array([weight @ scores for weight, scores in zip(weights, pilots, strict=True)])
    book = np.array([[24.0, 23.0], [17.0, 27.0], [28.0, 16.0]])
    lifted = np.array(
        [
            anchor.as_means(quote, scores.sum(axis=1), weight)
            for quote, scores, weight in zip(book, pilots, weights, strict=True)
        ]
    )

    def weight(played: np.ndarray) -> float:
        return anchor.fit_book_weight(pilots, weights, book, played)

    assert weight(anchor.target_scores(own, lifted, 0.6)) == pytest.approx(0.6, abs=1e-3)
    assert weight(lifted) == pytest.approx(1.0, abs=1e-3)
    assert weight(own) == pytest.approx(0.0, abs=1e-3)
    # Scores no weight foretells: the one that misses them by the least squares.
    noise = np.array([[2.0, -3.0], [3.0, -2.0], [-4.0, 3.0]])
    played = anchor.target_scores(own, lifted, 0.6) + noise
    tried = np.linspace(0, 1, 1001)
    missed = [((played - anchor.target_scores(own, lifted, each)) ** 2).sum() for each in tried]
    assert weight(played) == pytest.approx(tried[np.argmin(missed)], abs=1e-3)
    assert 0.05 < weight(played) < 0.95


def test_a_lean_spread_is_refused_where_the_pilots_leans_carried_nothing():
    rng = np.random.default_rng(0)
    leans = 0.2 * rng.standard_normal((2_000, 1))
    value = 30 + 40 * leans[:, 0] + rng.standard_normal(2_000)
    told = [anchor.lean_told(value, leans, seen) for seen in (21.0, 33.0, 38.0)]
    carried, rest, missed = sum(told)
    # A fit whose leans carried is read as it was.
    assert anchor.fit_lean(told, 0.2) == float(
        0.2 * np.clip(np.sqrt((missed - rest) / carried) / 0.2, *anchor.FORM_RANGE)
    )
    # One whose leans moved nothing, or less than their own noise, has no spread to read.
    for nothing in (0.0, -3.0):
        with pytest.raises(RefitRefused, match="carried"):
            anchor.fit_lean([np.array([nothing, rest, missed])], 0.2)


def _game_draws() -> draws.GameDraws:
    """Six simulated games of two players; the second sits out the last two."""
    rushing = np.array([[40, 10], [55, 0], [62, 7], [62, 30], [80, 0], [91, 0]])
    receiving = np.array([[0, 25], [8, 40], [0, 12], [5, 3], [0, 0], [3, 0]])
    scores = np.array([[0, 1], [1, 0], [0, 0], [2, 0], [1, 0], [0, 0]])
    box = np.stack([rushing, receiving, scores, scores[:, ::-1]], axis=-1).astype(np.int16)
    played = np.array([[True, True]] * 4 + [[True, False]] * 2)
    return draws.GameDraws(
        league="NFL",
        teams=("AWY", "HOM"),
        players=("Back", "Receiver"),
        side=np.array([0, 1]),
        stats=("rushing yards", "receiving yards", "rushing tds", "receiving tds"),
        box=box,
        first_box=box // 2,
        score=np.zeros((6, 2), dtype=np.int16),
        first_score=np.zeros((6, 2), dtype=np.int16),
        played=played,
        tilt=np.zeros((6, 2)),
        scoring={"fantasy": {"yards": 0.1, "tds": 6.0, "receiving yards": 0.5}},
    )


def test_a_market_is_a_stat_a_plain_sum_or_a_weighted_sum_of_the_box():
    game = _game_draws()

    assert draws.stat_weights("rushing yards", game.stats, game.scoring).tolist() == [1, 0, 0, 0]
    assert draws.stat_weights("yards", game.stats, game.scoring).tolist() == [1, 1, 0, 0]
    assert draws.stat_weights("fantasy", game.stats, game.scoring) == pytest.approx(
        [0.1, 0.6, 6.0, 6.0]
    )
    assert draws.stat_weights("passing yards", game.stats, game.scoring) is None
    assert draws.stat_weights("qb yards", game.stats, game.scoring) is None


def test_the_chance_over_a_line_is_a_count_of_the_games_he_played_with_a_push_as_half():
    game = _game_draws()
    rushing = draws.stat_weights("rushing yards", game.stats, game.scoring)

    back = draws.market_values(game, np.array([0, 0, 0]), rushing)
    receiver = draws.market_values(game, np.array([1, 1]), rushing)

    assert draws.chance_over(*back, np.array([61.5, 62.0, 100.0])) == pytest.approx(
        [4 / 6, 3 / 6, 0.0]
    )
    # The receiver's two games on the bench price nothing: 10, 0, 7 and 30 are what he ran for.
    assert draws.chance_over(*receiver, np.array([8.5, 7.0])) == pytest.approx([2 / 4, 2.5 / 4])


GAME = Game("NFL", "g", pd.Timestamp("2026-12-06"), 2026, "AWY", "HOM")


@dataclass(frozen=True)
class Tables:
    rates: np.ndarray


@dataclass(frozen=True)
class Inputs:
    players: tuple[str, ...]
    play_chance: np.ndarray
    weights: dict[str, float]
    tables: Tables
    playoff: bool = False


INPUTS = Inputs(("back", "reserve"), np.array([1.0, 0.5]), {"a": 1.0, "b": 2.0}, Tables(np.eye(2)))


@pytest.fixture(autouse=True)
def draws_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SIM_DRAWS_DIR", tmp_path)
    return tmp_path


def stored(fingerprint: str = "inputs") -> store.Stored:
    rng = np.random.default_rng(0)
    box = rng.poisson(5.0, (50, 2, 3)).astype(np.int16)
    score = rng.poisson(21.0, (50, 2)).astype(np.int16)
    draws = GameDraws(
        league="NFL",
        teams=("AWY", "HOM"),
        players=("back", "reserve"),
        side=np.array([0, 1], dtype=np.int8),
        stats=("carries", "rushing yards", "rushing tds"),
        box=box,
        first_box=box // 2,
        score=score,
        first_score=score // 2,
        played=rng.random((50, 2)) < 0.8,
        tilt=rng.standard_normal((50, 2)).astype(np.float32),
        scoring={"fantasy": {"rushing yards": 0.1, "rushing tds": 6.0}},
    )
    return store.Stored(
        draws, np.array([0.1, -0.2]), np.array([20.5, 23.0]), fingerprint, pd.Timestamp.now("UTC")
    )


def test_a_stored_simulation_reads_back_as_it_was_written():
    written = stored()

    store.write(GAME, written)
    back = store.read(GAME)

    for name in ("side", "box", "first_box", "score", "first_score", "played", "tilt"):
        kept, was = getattr(back.draws, name), getattr(written.draws, name)
        assert kept.dtype == was.dtype and (kept == was).all()
    for name in ("league", "teams", "players", "stats", "scoring"):
        assert getattr(back.draws, name) == getattr(written.draws, name)
    assert back.strength.tolist() == [0.1, -0.2] and back.own.tolist() == [20.5, 23.0]
    assert back.fingerprint == "inputs" and back.simulated_at == written.simulated_at
    assert back.draws.exposure is None


def test_a_file_an_older_engine_stored_is_no_stored_simulation():
    store.write(GAME, stored())
    # One from before a game's score windows were stored names none.
    with np.load(store.path_of(GAME)) as file:
        arrays = dict(file)
    about = json.loads(str(arrays["about"]))
    del about["score_windows"]
    np.savez(store.path_of(GAME), **arrays | {"about": json.dumps(about)})

    assert store.read(GAME) is None


def test_a_stored_simulation_keeps_what_its_events_rates_led_to_expect():
    written = stored()
    sims = len(written.draws.score)
    streams = {"exposure": np.full((sims, 2, 2), 1.5), "loads": np.array([1.0, 0.4])}

    store.write(GAME, replace(written, draws=replace(written.draws, **streams)))
    back = store.read(GAME).draws

    shift = np.array([0.1, -0.1])
    assert (back.exposure == 1.5).all() and back.loads.tolist() == [1.0, 0.4]
    assert anchor.weigh(back, shift).sum() == pytest.approx(1.0)


def test_a_fingerprint_moves_with_any_input_and_with_the_engines_code(monkeypatch):
    same = replace(INPUTS, weights={"b": 2.0, "a": 1.0}, play_chance=np.array([1.0, 0.5]))
    changed = [
        replace(INPUTS, play_chance=np.array([1.0, 0.0])),
        replace(INPUTS, players=("back", "another reserve")),
        replace(INPUTS, weights={"a": 1.0, "b": 2.5}),
        replace(INPUTS, tables=Tables(np.eye(2) * 2)),
        replace(INPUTS, playoff=True),
    ]

    prints = {store.fingerprint(inputs) for inputs in (INPUTS, same, *changed)}

    assert store.fingerprint(same) == store.fingerprint(INPUTS)
    assert len(prints) == 1 + len(changed)
    monkeypatch.setattr(store, "_code", lambda: b"another engine")
    assert store.fingerprint(INPUTS) not in prints


def test_pruning_deletes_the_games_of_days_past_and_keeps_todays(draws_dir):
    played = replace(GAME, date=pd.Timestamp("2026-12-03"))
    other_league = replace(played, league="NBA")
    for game in (GAME, played, other_league):
        store.write(game, stored())

    store.prune(pd.Timestamp("2026-12-06 13:20"))

    assert store.read(GAME) is not None
    assert store.read(played) is None and store.read(other_league) is None
    assert sorted(path.name for path in draws_dir.glob("*/*")) == ["2026-12-06"]


RUN = pd.Timestamp("2026-12-05 18:20")
BAND = (5.0, 50.0)


def quotes(rows: list[tuple], market: str = "Totals") -> pd.DataFrame:
    """``inputs.line_quotes`` rows from (team, book, quote, hours before the run)."""
    frame = pd.DataFrame(rows, columns=["entity", "book", "ev", "hours"])
    return frame.assign(
        market=market,
        game_date=GAME.date,
        observed_at=RUN - pd.to_timedelta(frame["hours"], unit="h"),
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


def test_a_hockey_margin_is_the_one_the_moneyline_wins_at():
    """The puck line's split of the game's total is passed over; a game quoted no moneyline
    has no line."""
    game = replace(GAME, league="NHL")
    totals = quotes([("AWY", "one", 3.6, 2), ("HOM", "one", 2.4, 2)])
    chances = quotes([("AWY", "one", 0.42, 2), ("HOM", "one", 0.63, 2)], market="Moneyline")

    line = book_totals(pd.concat([totals, chances]), game, RUN, (0.5, 8.0))

    assert line.sum() == pytest.approx(6.0)
    spread = np.sqrt(6.0)
    assert norm.cdf((line[1] - line[0]) / spread) == pytest.approx(0.6)
    assert book_totals(totals, game, RUN, (0.5, 8.0)) is None
    # A league whose margins spread half as wide again, its home side a quarter run under.
    wide = book_totals(pd.concat([totals, chances]), game, RUN, (0.5, 8.0), Margin(1.5, -0.25))
    assert wide.sum() == pytest.approx(6.0)
    assert wide[1] - wide[0] == pytest.approx(1.5 * (line[1] - line[0]) - 0.25)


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


WEEK = pd.Timedelta(weeks=1)
FIRST = pd.Timestamp("2026-09-06")
# The fifth week's game: the home team has played four before it, the away team three.
ROSTER_GAME = Game("NFL", "g4", FIRST + 4 * WEEK, 2026, "AWY", "HOM")
# How often a listed player plays by status, and an unlisted one by how many of his team's
# games it is since his last; one in its last game, by the tier of his part in it.
PLAY_SHARE = {
    "listed": {"Questionable": 0.7, "Doubtful": 0.02},
    "unlisted": [0.9, 0.3, 0.1],
    "last_game": [0.8, 0.97],
    # One who missed its last game, by the games since his last, two first, and by the tier
    # of his part in that one.
    "away": [[0.25, 0.5], [0.05, 0.15]],
    # The same for an unlisted player a named teammate ahead of whom sits.
    "promoted": {
        "unlisted": [0.95, 0.6, 0.4],
        "last_game": [0.85, 0.99],
        "away": [[0.5, 0.7], [0.3, 0.45]],
    },
}
# The games a player had the larger part in: every other is of the lower tier.
LARGE_PART = {("traded", "HOM2"), ("visitor", "AWY3"), ("missed two", "HOM1")}


def appearances(played: dict[str, tuple[str, list[int]]]) -> pd.DataFrame:
    """One row per player and game from ``{player: (team, weeks played)}``, oldest first.

    A player written ``name>TEAM`` plays his last listed week for that team instead.
    """
    rows = []
    for player, (team, weeks) in played.items():
        name, _, moved_to = player.partition(">")
        for week in weeks:
            wears = moved_to if moved_to and week == weeks[-1] else team
            rows.append(
                {
                    "game_id": f"{wears}{week}",
                    "game_date": FIRST + week * WEEK,
                    "team": wears,
                    "player id": name,
                }
            )
    frame = pd.DataFrame(rows).sort_values("game_date", kind="stable", ignore_index=True)
    large = [key in LARGE_PART for key in zip(frame["player id"], frame["game_id"], strict=True)]
    return frame.assign(tier=np.array(large, dtype=int), position="WR")


ROSTER_PLAYED = appearances(
    {
        "regular": ("HOM", [0, 1, 2, 3]),
        "missed one": ("HOM", [0, 1, 2]),
        "missed two": ("HOM", [0, 1]),
        "long gone": ("HOM", [0]),
        "traded>AWY": ("HOM", [0, 1, 2, 3]),
        "visitor": ("AWY", [1, 2, 3]),
    }
)


def test_a_listed_roster_holds_each_player_at_the_chance_his_status_or_his_absence_gives():
    report = pd.DataFrame(
        [
            ("HOM", "regular", "Questionable"),
            ("HOM", "missed one", "Injured Reserve"),
            # Another team's player of the same id, and a second row for one already named.
            ("AWY", "missed two", "Out"),
            ("HOM", "regular", "Questionable"),
        ],
        columns=["team", "player id", "status"],
    )

    # The game itself is no part of what a run before it knows: a history that holds it,
    # as a replay's does, must read the same.
    the_game = appearances({"visitor": ("AWY", [4])})
    replayed = pd.concat([ROSTER_PLAYED, the_game], ignore_index=True)

    listed = roster.listed(replayed, ROSTER_GAME, report, PLAY_SHARE).set_index("player id")

    assert listed["side"].to_dict() == {
        "traded": 0,
        "visitor": 0,
        "regular": 1,
        "missed one": 1,
        "missed two": 1,
    }
    assert listed["play_chance"].to_dict() == pytest.approx(
        {
            # The report names neither visitor, and both played their team's last game: one
            # a small part in it, though a larger the week before, and one a large part.
            "traded": 0.8,
            "visitor": 0.97,
            "regular": 0.7,
            # A status that leaves a game open is the only one a listed player plays under.
            "missed one": 0.0,
            # Unlisted, three of his team's games since his last, and a large part in it.
            "missed two": 0.15,
        }
    )


def test_a_listed_roster_reads_no_table_older_than_the_promoted_and_absent_shares():
    report = pd.DataFrame(columns=["team", "player id", "status"])
    without_promoted = {name: share for name, share in PLAY_SHARE.items() if name != "promoted"}
    without_away = {name: share for name, share in PLAY_SHARE.items() if name != "away"}

    for older, lacks in ((without_promoted, "promoted"), (without_away, "away")):
        with pytest.raises(KeyError, match=lacks):
            roster.listed(ROSTER_PLAYED, ROSTER_GAME, report, older)


def test_a_past_roster_plays_who_appeared_and_sits_who_of_late_did_not():
    played = pd.concat(
        [ROSTER_PLAYED, appearances({"regular": ("HOM", [4]), "debut": ("HOM", [4])})]
    )
    played = played.assign(game_id=played["game_id"].replace({"HOM4": ROSTER_GAME.game_id}))

    listed = roster.past(played, ROSTER_GAME, games=2).set_index("player id")

    assert listed["play_chance"].to_dict() == {
        "regular": 1.0,
        "debut": 1.0,
        "missed one": 0.0,
        "traded": 0.0,
        "visitor": 0.0,
    }


PLAYERS = ("away back", "home back", "home reserve")
RESERVE = 2
# Stats no league defines, so each is read as its own market.
STATS = ("gains", "touches")
SCORING = {"fantasy": {"gains": 0.1, "touches": 0.5}}
MEANS = np.array([20.0, 24.0])
BOOK = np.array([17.5, 27.5])


@dataclass(frozen=True)
class StrengthInputs:
    strength: np.ndarray


def simulate(inputs: StrengthInputs, n_sims: int, rng: np.random.Generator) -> GameDraws:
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


def _scripted_game(sims=8_000):
    """A game whose home back runs more the further his team is ahead, beside a kicker whose
    night answers to nothing."""
    rng = np.random.default_rng(3)
    score = rng.poisson(21.0, (sims, 2))
    margin = score[:, 1] - score[:, 0]
    yards = np.round(70 + 3 * margin + rng.normal(0, 8, sims)).clip(0)
    box = np.stack([yards, rng.poisson(7.0, sims)], axis=1)[:, :, None].astype(np.int16)
    game = GameDraws(
        league="NFL",
        teams=("AWY", "HOM"),
        players=("Back", "Kicker"),
        side=np.array([1, 0]),
        stats=("rushing yards",),
        box=box,
        first_box=box // 2,
        score=score,
        first_score=score // 2,
        played=np.ones((sims, 2), bool),
        tilt=np.zeros((sims, 2)),
        scoring={},
    )
    even = np.full(sims, 1 / sims)
    return run.Simulated(game, np.zeros(2), score.mean(axis=0), score.mean(axis=0), even, None)


def test_a_legs_script_is_the_way_the_game_goes_that_lifts_it_most():
    read = scripts.game_scripts(_scripted_game())
    total = read.simulated.draws.score.sum(axis=1)

    assert set(read.masks) == {
        "away_wins", "home_wins", "high_total", "low_total", "lopsided", "tight"
    }  # fmt: skip
    assert not (read.masks["high_total"] & read.masks["low_total"]).any()
    assert total[read.masks["high_total"]].min() > read.marks["high_total"]
    assert read.marks["lopsided"] > read.marks["tight"]

    back = {"Player": "Back", "Stat": "rushing yards", "Line": 70.5, "Bet": "Over"}
    kicker = {"Player": "Kicker", "Stat": "rushing yards", "Line": 6.5, "Bet": "Over"}
    led = read.read([back])
    assert (led.script, led.team) == ("wins", "HOM")
    assert led.script_chance > led.chance + 0.05
    # The same yards read from the other side are lifted when the other team wins.
    assert read.read([{**back, "Bet": "Under"}]).team == "AWY"
    assert read.read([kicker]).script == ""
    assert read.read([back, kicker]).chance < led.chance
    assert read.read([{**back, "Player": "Nobody"}]) is None
    # A game line is read off the same simulated scores.
    home = {"Team": "HOM", "Market Level": "matchup", "Game Market": "moneyline"}
    home |= {"Game Window": "full", "Game Outcome": "win", "Game Tie": "push", "Line": 0.0}
    together = read.read([back, home | {"Bet": "Over", "Player": "HOM"}])
    assert together.chance > led.chance * read.read([home]).chance + 0.05

    board = pd.DataFrame(
        [
            {**back, "Market Level": "player"},
            {**kicker, "Market Level": "player"},
            {**back, "Market Level": "game"},
        ]
    ).assign(League="NFL", Date="2026-12-06", Game="AWY/HOM")
    # A board of two platforms repeats its row labels: each row keeps its own read.
    board.index = [0, 0, 1]
    reads = scripts.offer_reads({("NFL", "2026-12-06", "AWY/HOM"): read}, board)
    assert reads.index.tolist() == [0, 0, 1]
    assert reads["Script"].tolist() == ["wins", "", ""]
    assert reads["Script Team"].tolist() == ["HOM", "", ""]
    assert reads["Script Prob"].iloc[0] == pytest.approx(led.script_chance)
    assert scripts.offer_reads({}, board)["Script"].eq("").all()
