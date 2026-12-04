"""The simulation's price on a run's offers, its nightly pre-warm and its fill of history.

A made-up league stands in for an engine: two games, a back or two a team, and yards that
follow the team's score, so a higher book total lifts a back's chance over his line.
"""

import logging
from dataclasses import dataclass
from itertools import count
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import simulation
from sportstradamus.simulation import store
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import N_SIMS, anchored

DAY = pd.Timestamp("2026-12-06")
RUN = pd.Timestamp("2026-12-05 18:20")
HOUR = pd.Timedelta(hours=1)
EARLY = Game("NFL", "early", DAY, 2026, "AWY", "HOM")
LATE = Game("NFL", "late", DAY + pd.Timedelta(days=1), 2026, "FAR", "NEAR")
# Each game as the made-up engine names it: its teams.
EARLY_GAME, LATE_GAME = ("AWY", "HOM"), ("FAR", "NEAR")
ROSTERS = {
    "AWY": ("away back",),
    "HOM": ("home back", "home catcher"),
    "FAR": ("far back",),
    "NEAR": ("near back",),
}
STATS = ("rushing yards", "carries")
# Each book's team totals as first quoted, a day before the run.
OPENING = {"AWY": 20.0, "HOM": 24.0, "FAR": 21.0, "NEAR": 23.0}


@dataclass(frozen=True)
class Inputs:
    strength: np.ndarray
    teams: tuple[str, str]
    players: tuple[str, ...]
    sitting: tuple[str, ...]


class World:
    """The made-up league, and what was asked of it.

    Attributes:
        out: When each ruled-out player's report came, by player.
        quotes: The archive's team-total quotes.
        loads: How often the league was loaded.
        built: Each game's inputs as they were built: the game and the moment.
        full: The teams of each game simulated at the serving count, in order.
        days: Each day a league was cut at (``as_of``).
        updated: The ``Stats`` its store was updated from, in order.
    """

    TEAM_TOTAL_BAND = (5.0, 60.0)

    def __init__(self):
        self.out: dict[str, pd.Timestamp] = {}
        self.quotes = pd.DataFrame(
            [
                (game.date, team, "book", OPENING[team], RUN - 24 * HOUR)
                for game in (EARLY, LATE)
                for team in (game.away, game.home)
            ],
            columns=["game_date", "entity", "book", "ev", "observed_at"],
        )
        self.loads = 0
        self.built: list[tuple[str, pd.Timestamp]] = []
        self.full: list[tuple[str, str]] = []
        self.days: list[pd.Timestamp] = []
        self.updated: list = []

    def load(self, stat_data):
        self.loads += 1
        return SimpleNamespace(rates={"book_weight": 1.0})

    def update(self, stat_data):
        self.updated.append(stat_data)

    def games(self, stat_data):
        return [EARLY, LATE, *stat_data.more_games]

    def as_of(self, league, day):
        self.days.append(day)
        return league

    def inputs(self, league, game, at):
        self.built.append((game.game_id, at))
        teams = (game.away, game.home)
        players = tuple(player for team in teams for player in ROSTERS[team])
        sitting = tuple(sorted(player for player, since in self.out.items() if since <= at))
        return Inputs(np.zeros(2), teams, players, sitting)

    def simulate(self, inputs, n_sims, rng):
        if n_sims == N_SIMS:
            self.full.append(inputs.teams)
        score = rng.poisson(22.0 * np.exp(inputs.strength), (n_sims, 2))
        side = np.repeat([0, 1], [len(ROSTERS[team]) for team in inputs.teams])
        yards = rng.poisson(3.0 * score[:, side] + 1.0)
        box = np.stack([yards, yards // 10], axis=2)
        return GameDraws(
            league="NFL",
            teams=inputs.teams,
            players=inputs.players,
            side=side,
            stats=STATS,
            box=box,
            first_box=box // 2,
            score=score,
            first_score=score // 2,
            played=np.tile(~np.isin(inputs.players, inputs.sitting), (n_sims, 1)),
            scoring={},
        )

    def get_team_quotes(self, league, market, dates):
        assert (league, market) == ("NFL", "Totals")
        return self.quotes[self.quotes["game_date"].isin(list(dates))]

    def quote(self, game: Game, team: str, total: float, at: pd.Timestamp) -> None:
        self.quotes.loc[len(self.quotes)] = (game.date, team, "book", total, at)


@pytest.fixture
def world(tmp_path, monkeypatch):
    made_up = World()
    monkeypatch.setattr(store, "SIM_DRAWS_DIR", tmp_path)
    monkeypatch.setattr(simulation, "LEAGUES", {"NFL": made_up})
    simulation._run.cache_clear()
    return made_up


SEASON = {"NFL": SimpleNamespace(more_games=[])}
HOME_BACK = ("NFL", "2026-12-06", "HOM", "home back", "rushing yards", 72.5, "Over")
NEAR_BACK = ("NFL", "2026-12-07", "NEAR", "near back", "rushing yards", 69.5, "Over")


def offers(*rows: tuple) -> pd.DataFrame:
    columns = ["League", "Date", "Team", "Player", "Market", "Line", "Bet"]
    return pd.DataFrame(rows, columns=columns)


def price(world: World, rows: pd.DataFrame, at: pd.Timestamp = RUN) -> list[float]:
    return simulation.stamp(rows, at, SEASON, world)["Sim Prob"].tolist()


def test_an_offer_reads_the_chance_of_its_side_at_its_line_off_its_games_simulated_games(world):
    posted = offers(
        HOME_BACK,
        (*HOME_BACK[:-1], "Under"),
        # A whole line: a push counts as half.
        ("NFL", "2026-12-06", "HOM", "home back", "carries", 7.0, "Over"),
    ).set_axis([7, 3, 5])

    stamped = simulation.stamp(posted, RUN, SEASON, world)

    kept = store.read(EARLY)
    games = anchored(kept.draws, kept.strength, kept.own, np.array([20.0, 24.0]), 1.0)
    yards, carries = kept.draws.box[:, 1, 0], kept.draws.box[:, 1, 1]
    over = games.weights @ (yards > 72.5)
    by_carry = games.weights @ ((carries > 7) + 0.5 * (carries == 7))
    assert stamped.index.tolist() == [7, 3, 5] and stamped.columns.tolist() == simulation.COLS
    assert stamped["Sim Prob"].tolist() == pytest.approx([over, 1 - over, by_carry])
    assert 0.2 < over < 0.8 and (carries == 7).any()
    assert kept.simulated_at == RUN and games.weights @ kept.draws.score == pytest.approx(
        [20.0, 24.0]
    )


def test_an_offer_the_simulation_cannot_price_reads_nan(world):
    world.out["home catcher"] = RUN - HOUR
    posted = offers(
        HOME_BACK,
        ("NBA", *HOME_BACK[1:]),
        ("NFL", "2026-12-06", "XXX", "home back", "rushing yards", 72.5, "Over"),
        ("NFL", "2026-12-08", "HOM", "home back", "rushing yards", 72.5, "Over"),
        ("NFL", "2026-12-06", "HOM", "home kicker", "rushing yards", 72.5, "Over"),
        ("NFL", "2026-12-06", "HOM", "home back", "passing yards", 72.5, "Over"),
        ("NFL", "2026-12-06", "HOM", "home catcher", "rushing yards", 72.5, "Over"),
        ("NFL", "2026-12-06", None, "home back", "rushing yards", 72.5, "Over"),
    )

    priced = np.isnan(price(world, posted))

    # Another league, a team with no game that day, a day its team does not play, a player
    # the game does not list, a stat its box does not hold, a player ruled out, no team.
    assert priced.tolist() == [False, True, True, True, True, True, True, True]
    # A league no Stats is loaded for is not simulated at all.
    assert np.isnan(simulation.stamp(posted, RUN, {}, world)["Sim Prob"]).all()
    assert world.loads == 1


def test_both_platforms_of_a_run_read_one_simulation_and_load_the_league_once(world):
    posted = offers(HOME_BACK, NEAR_BACK)

    first = price(world, posted)
    second = price(world, posted.iloc[::-1])

    assert world.full == [EARLY_GAME, LATE_GAME] and world.loads == 1
    # The second platform reads the inputs the first one built.
    assert world.built == [("early", RUN), ("late", RUN)]
    assert second == first[::-1]
    # The next run finds both games stored as their inputs still stand.
    assert price(world, posted, RUN + HOUR) == first
    assert len(world.full) == 2 and world.loads == 2
    assert world.built[2:] == [("early", RUN + HOUR), ("late", RUN + HOUR)]


def test_a_line_move_weighs_the_stored_games_anew_and_news_simulates_afresh(world):
    posted = offers(
        HOME_BACK, ("NFL", "2026-12-06", "AWY", "away back", "rushing yards", 60.5, "Over")
    )
    home, away = price(world, posted)

    world.quote(EARLY, "HOM", 24.5, RUN + HOUR / 2)
    moved_home, moved_away = price(world, posted, RUN + HOUR)

    assert world.full == [EARLY_GAME] and store.read(EARLY).simulated_at == RUN
    # His team's total went up half a point and the other's stayed.
    assert home + 0.01 < moved_home < home + 0.1
    assert moved_away == pytest.approx(away, abs=0.01)
    # A quote the run could not have seen moves nothing.
    world.quote(EARLY, "HOM", 14.0, RUN + 3 * HOUR)
    assert price(world, posted, RUN + HOUR) == [moved_home, moved_away]

    world.out["home catcher"] = RUN + 2 * HOUR
    price(world, posted, RUN + 2 * HOUR)

    assert world.full == [EARLY_GAME] * 2 and store.read(EARLY).simulated_at == RUN + 2 * HOUR


def test_a_stored_simulation_worth_too_few_games_at_the_new_line_is_simulated_afresh(world):
    posted = offers(HOME_BACK)
    opening = price(world, posted)

    world.quote(EARLY, "HOM", 31.0, RUN + HOUR / 2)
    moved = price(world, posted, RUN + HOUR)

    kept = store.read(EARLY)
    assert world.full == [EARLY_GAME] * 2 and kept.simulated_at == RUN + HOUR
    # Simulated at the new line, its games weigh almost alike again.
    assert kept.strength[1] > 0.2 and moved[0] > opening[0] + 0.3


def test_over_budget_a_run_simulates_the_never_simulated_first_and_keeps_the_rest_stored(
    world, monkeypatch, caplog
):
    catcher = ("NFL", "2026-12-06", "HOM", "home catcher", "rushing yards", 72.5, "Over")
    (first,) = price(world, offers(catcher))
    world.out["home catcher"] = RUN + HOUR / 2
    # Room for one game: the budget is spent once any game has been simulated.
    monkeypatch.setattr(simulation, "RUN_BUDGET_S", 1e-9)

    with caplog.at_level(logging.WARNING, logger="log"):
        kept, late = price(world, offers(catcher, NEAR_BACK), RUN + HOUR)

    # The later game had never been simulated, so it went first. The earlier keeps the games
    # stored before the report, in which the catcher still plays.
    assert world.full == [EARLY_GAME, LATE_GAME]
    assert kept == pytest.approx(first) and 0 < late < 1
    assert "AWY@HOM" in caplog.text and "budget" in caplog.text
    assert store.read(EARLY).simulated_at == RUN

    monkeypatch.setattr(simulation, "RUN_BUDGET_S", 0.0)
    store.path_of(LATE).unlink()
    # With no budget at all, a game never simulated has no price.
    assert np.isnan(price(world, offers(NEAR_BACK), RUN + 2 * HOUR)).all()


def test_a_league_whose_simulation_fails_costs_no_other_league(world, monkeypatch, caplog):
    def missing(stat_data):
        raise FileNotFoundError(2, "No such file", "sim_tables.json")

    def broken(stat_data):
        raise RuntimeError("no such table")

    leagues = {
        "NFL": world,
        "NHL": SimpleNamespace(load=broken),
        "MLB": SimpleNamespace(load=missing),
    }
    monkeypatch.setattr(simulation, "LEAGUES", leagues)
    posted = offers(HOME_BACK, ("NHL", *HOME_BACK[1:]), ("MLB", *HOME_BACK[1:]))
    stats = SEASON | {"NHL": None, "MLB": None}

    with caplog.at_level(logging.WARNING, logger="log"):
        stamped = simulation.stamp(posted, RUN, stats, world)["Sim Prob"]

    assert np.isnan(stamped).tolist() == [False, True, True]
    failed = {record.levelname: record for record in caplog.records}
    assert "[NHL]" in failed["ERROR"].getMessage() and failed["ERROR"].exc_info
    # A box the weekly table has yet to reach is no error.
    assert "sim_tables.json" in failed["WARNING"].getMessage()
    assert not failed["WARNING"].exc_info


def test_the_nightly_update_stores_each_leagues_games_and_a_failure_costs_no_other(
    world, monkeypatch, caplog
):
    def broken(stat_data):
        raise RuntimeError("nflverse is down")

    leagues = {"NHL": SimpleNamespace(update=broken), "NFL": world, "MLB": world}
    monkeypatch.setattr(simulation, "LEAGUES", leagues)
    # The NBA has no simulation, and MLB no ``Stats`` this night.
    stats = SEASON | {"NHL": None, "NBA": None}

    with caplog.at_level(logging.INFO, logger="log"):
        simulation.update(stats)

    assert world.updated == [SEASON["NFL"]]
    assert "[NHL] simulation failed" in caplog.text
    assert "[NFL] simulation store updated" in caplog.text
    assert "[NBA]" not in caplog.text


def test_the_pre_warm_simulates_the_days_ahead_and_drops_the_days_gone(world):
    gone = Game("NFL", "gone", DAY - pd.Timedelta(days=3), 2026, "FAR", "NEAR")
    far = Game("NFL", "far", DAY + pd.Timedelta(days=30), 2026, "AWY", "HOM")
    season = {"NFL": SimpleNamespace(more_games=[gone, far])}
    price(world, offers(HOME_BACK), RUN)
    store.write(gone, store.read(EARLY))
    world.out["home catcher"] = RUN + HOUR
    # Half past ten on the night of the early game, in the zone its day is counted in.
    now = pd.Timestamp("2026-12-07 03:30")

    simulation.prewarm(season, world, now)

    assert world.full == [EARLY_GAME, EARLY_GAME, LATE_GAME]
    assert store.read(EARLY).simulated_at == now and store.read(LATE).simulated_at == now
    assert store.read(gone) is None and store.read(far) is None
    # Nothing changed since: a second pre-warm finds every game stored.
    simulation.prewarm(season, world, now + HOUR)
    assert len(world.full) == 3


# The oldest game date the EV fit reads, here before the first captured injury report.
SINCE = pd.Timestamp("2026-11-01")


def settled(*rows: tuple) -> pd.DataFrame:
    """History rows: an offer, when its run scored it, and the price that run stamped."""
    frame = pd.DataFrame([row[0] for row in rows], columns=offers().columns)
    return frame.assign(
        **{"Scored At": [row[1] for row in rows], "Sim Prob": [row[2] for row in rows]}
    )


def test_history_is_filled_on_the_games_no_run_simulated_as_each_run_saw_them(world):
    catcher = ("NFL", "2026-12-06", "HOM", "home catcher", "rushing yards", 72.5, "Over")
    old = ("NFL", "2026-11-08", "HOM", "home back", "rushing yards", 72.5, "Over")
    world.out["home catcher"] = RUN + HOUR
    world.quote(EARLY, "HOM", 14.0, RUN + HOUR / 2)
    # Past midnight, hours before the nightly update stores the day's games.
    night = pd.Timestamp("2026-12-06 03:20")
    history = settled(
        (HOME_BACK, RUN, np.nan),
        (catcher, RUN, np.nan),
        # A later run simulated the game: the row it left blank is a player it could not price.
        (HOME_BACK, RUN + HOUR, 0.61),
        (catcher, RUN + HOUR, np.nan),
        (HOME_BACK, night, np.nan),
        # Before the first captured report, in a league not simulated, and with no run's stamp.
        (old, RUN, np.nan),
        (("NBA", *HOME_BACK[1:]), RUN, np.nan),
        (HOME_BACK, pd.NaT, np.nan),
    ).set_axis(list("abcdefgh"))

    # The schedule holds the old row's game too: only its date keeps it blank.
    played = Game("NFL", "old", pd.Timestamp("2026-11-08"), 2026, "AWY", "HOM")
    season = {"NFL": SimpleNamespace(more_games=[played])}

    filled = simulation.fill_history(history, season, world, SINCE)

    assert world.days == [pd.Timestamp("2026-12-05")] * 2
    expected = price(world, offers(HOME_BACK, catcher), RUN)
    assert filled.drop(columns="Sim Prob").equals(history.drop(columns="Sim Prob"))
    assert filled["Sim Prob"].tolist()[:3] == pytest.approx([*expected, 0.61])
    # By night the book had cut the home team's total by ten points.
    assert filled.at["e", "Sim Prob"] < expected[0] - 0.3
    assert filled["Sim Prob"].isna().tolist() == [False] * 3 + [True, False] + [True] * 3
    # Nothing dated before the first day the fit reads is filled.
    late = simulation.fill_history(history, season, world, DAY + pd.Timedelta(days=1))
    assert late["Sim Prob"].equals(history["Sim Prob"])


def test_a_history_written_before_the_simulation_served_is_filled_all_the_same(world):
    history = settled((HOME_BACK, RUN, np.nan), (NEAR_BACK, RUN, np.nan)).drop(columns="Sim Prob")

    filled = simulation.fill_history(history, SEASON, world, SINCE)

    assert filled["Sim Prob"].tolist() == price(world, offers(HOME_BACK, NEAR_BACK))


def test_the_fill_keeps_no_game_stored_and_simulates_one_once_while_its_inputs_stand(world):
    runs = [RUN - 2 * HOUR, RUN - HOUR, RUN]
    history = settled(*[(HOME_BACK, at, np.nan) for at in runs])

    filled = simulation.fill_history(history, SEASON, world, SINCE)

    assert filled["Sim Prob"].notna().all() and filled["Sim Prob"].nunique() == 1
    assert world.full == [EARLY_GAME]
    assert store.read(EARLY) is None


def test_the_fill_takes_the_newest_runs_first_and_stops_at_its_budget(world, monkeypatch):
    runs = [RUN - 2 * HOUR, RUN - HOUR, RUN]
    history = settled(*[(HOME_BACK, at, np.nan) for at in runs])
    # A clock that ticks once each time it is read: the fill reads it as it starts, the
    # league as it starts, and then each run. The budget ends before the third run's read.
    ticks = count()
    monkeypatch.setattr(simulation, "perf_counter", lambda: float(next(ticks)))
    monkeypatch.setattr(simulation, "FILL_BUDGET_S", 3.5)

    filled = simulation.fill_history(history, SEASON, world, SINCE)

    assert filled["Sim Prob"].notna().tolist() == [False, True, True]
