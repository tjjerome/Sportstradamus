"""The simulation's price, mean and legs on a run's offers, its pre-warm and its fill of history.

A made-up league stands in for an engine: two games, a back or two a team, and yards that
follow the team's score, so a higher book total lifts a back's chance over his line.
"""

import logging
from dataclasses import replace
from itertools import count
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import simulation
from sportstradamus.helpers import io
from sportstradamus.simulation import failures, game_lines, store
from sportstradamus.simulation.draws import chance_over
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import anchored
from sportstradamus.training import simulation_lines
from tests.golden.simulation_world import DAY, EARLY, EARLY_GAME, HOUR, LATE, LATE_GAME, RUN, World


@pytest.fixture
def world(tmp_path, monkeypatch):
    made_up = World()
    monkeypatch.setattr(io, "MODELS_DIR", tmp_path)
    for module in (simulation, simulation_lines):
        monkeypatch.setattr(module, "SIM_SCORES_PATH", tmp_path / "sim_scores.parquet")
    monkeypatch.setattr(store, "SIM_DRAWS_DIR", tmp_path)
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    monkeypatch.setattr(simulation, "LEAGUES", {"NFL": made_up})
    monkeypatch.setitem(simulation.BOARD_TEAMS, "NFL", {"HM": "HOM"})
    simulation._run.cache_clear()
    return made_up


def recorded() -> list[list[str]]:
    """The failures on record: each one's league, step and kind, by league."""
    record = pd.read_parquet(failures.SIM_FAILURES_PATH).sort_values("league")
    return record[["league", "step", "kind"]].to_numpy().tolist()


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
    # The mean is the market's, whichever side the offer takes.
    assert stamped["Sim Mean"].tolist() == pytest.approx(
        [games.weights @ yards, games.weights @ yards, games.weights @ carries]
    )
    mean = games.weights @ kept.draws.score
    assert kept.simulated_at == RUN and mean[1] - mean[0] == pytest.approx(4.0)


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

    unpriced = simulation.stamp(posted, RUN, SEASON, world).isna()

    # Another league, a team with no game that day, a day its team does not play, a player
    # the game does not list, a stat its box does not hold, a player ruled out, no team.
    assert unpriced["Sim Prob"].tolist() == [False, True, True, True, True, True, True, True]
    assert unpriced["Sim Mean"].tolist() == unpriced["Sim Prob"].tolist()
    # A league no Stats is loaded for is not simulated at all.
    assert simulation.stamp(posted, RUN, {}, world).isna().all(axis=None)
    assert world.loads == 1


def test_both_platforms_of_a_run_read_one_simulation_and_load_the_league_once(world, monkeypatch):
    posted = offers(HOME_BACK, NEAR_BACK)
    read_from_disk = []
    read = store.read
    monkeypatch.setattr(store, "read", lambda game: read_from_disk.append(game) or read(game))

    first = price(world, posted)
    second = price(world, posted.iloc[::-1])

    assert world.full == [EARLY_GAME, LATE_GAME] and world.loads == 1
    # The second platform reads the games the first one read: no inputs built again, and
    # nothing read from disk.
    assert world.built == [("early", RUN), ("late", RUN)]
    assert sorted(game.game_id for game in read_from_disk) == ["early", "late"]
    assert second == first[::-1]
    # The next run finds both games stored as their inputs still stand.
    assert price(world, posted, RUN + HOUR) == first
    assert len(world.full) == 2 and world.loads == 2
    assert world.built[2:] == [("early", RUN + HOUR), ("late", RUN + HOUR)]


def test_weekly_fit_prices_both_windows_and_players_from_one_weighted_game(world, monkeypatch):
    rng = np.random.default_rng(42)
    days = pd.date_range(end=DAY - pd.Timedelta(days=2), periods=300)
    past = pd.DataFrame(
        {
            "date": days,
            "game_id": days.astype(str),
            "home": "HOM",
            "away": "AWY",
            "home_score": rng.poisson(24, len(days)),
            "away_score": rng.poisson(20, len(days)),
        }
    )
    for team in ("home", "away"):
        past[f"{team}_first"] = rng.binomial(past[f"{team}_score"], 0.53)

    def references(league, games, scored_at=None):
        return pd.DataFrame({"total": 44.0, "margin": 4.0}, index=games.index)

    for module in (simulation_lines, game_lines):
        monkeypatch.setattr(module, "game_references", references)
    monkeypatch.setattr(simulation_lines, "settlement_cutoff", lambda now: days[-1])
    monkeypatch.setattr(simulation_lines, "half_history", lambda stats: past)
    monkeypatch.setattr(simulation_lines, "nfl_schedule", pd.DataFrame)
    monkeypatch.setattr(game_lines, "completed_games", lambda stats: past)
    monkeypatch.setattr(world, "games", lambda stats: [replace(EARLY, start=DAY + HOUR)])
    simulate = world.simulate

    def split_games(inputs, n_sims, generator):
        draws = simulate(inputs, n_sims, generator)
        return replace(draws, first_score=generator.binomial(draws.score, 0.5))

    monkeypatch.setattr(world, "simulate", split_games)
    simulation_lines.refit(SimpleNamespace(league="NFL"))
    posted = offers(HOME_BACK, HOME_BACK, HOME_BACK)
    posted["Game ID"] = "early"
    posted["Game Window"] = ["full", "1h", None]
    posted["Game Outcome"] = "over"
    posted["Game Market"] = "total"
    posted["Game Tie"] = "push"
    posted["Line"] = [43.5, 21.5, 72.5]
    first = price(world, posted)
    assert first == price(world, posted)
    assert world.full == [EARLY_GAME]
    game = simulation.game_draws(RUN, "NFL", "early")
    draws = game.draws
    values = [draws.score.sum(1), draws.first_score.sum(1), draws.box[:, 1, 0]]
    assert first == pytest.approx(
        [game.weights @ (v > line) for v, line in zip(values, posted.Line, strict=True)]
    )
    simulation.record_scores(RUN)
    raw = pd.read_parquet(simulation.SIM_SCORES_PATH).iloc[0]
    assert (raw.book_total, raw.book_margin) == (44.0, 4.0)
    assert raw.sim_home_first + raw.sim_away_first < game.weights @ values[1]


def test_a_leg_hands_back_the_mean_and_the_chance_its_offers_were_stamped(world):
    posted = offers(
        HOME_BACK,
        (*HOME_BACK[:-1], "Under"),
        NEAR_BACK,
        # A whole line: a push counts as half.
        ("NFL", "2026-12-06", "HOM", "home back", "carries", 7.0, "Over"),
    ).set_axis([7, 3, 5, 1])

    stamped = simulation.stamp(posted, RUN, SEASON, world)

    legs = simulation.legs(RUN).set_index(["Player", "Stat"])
    for at, offer in posted.iterrows():
        values, mass = legs.loc[(offer["Player"], offer["Market"]), ["Values", "Mass"]]
        over = chance_over(values[:, None], mass[:, None], np.array([offer["Line"]]))[0]
        assert mass.sum() == pytest.approx(1.0)
        assert values @ mass == pytest.approx(stamped.at[at, "Sim Mean"], abs=0.005)
        side = over if offer["Bet"] == "Over" else 1 - over
        assert side == pytest.approx(stamped.at[at, "Sim Prob"])


def test_a_runs_games_hold_each_game_it_read_once_with_its_scores_and_the_book_it_met(world):
    simulation.stamp(offers(HOME_BACK), RUN, SEASON, world)
    simulation.stamp(offers(HOME_BACK, NEAR_BACK), RUN, SEASON, world)

    read_out = simulation.games(RUN)
    games = read_out.set_index("Game")

    assert games.index.tolist() == ["AWY/HOM", "FAR/NEAR"]
    early = games.loc["AWY/HOM"]
    assert early[["League", "Date", "Away", "Home"]].tolist() == ["NFL", "2026-12-06", "AWY", "HOM"]
    assert early[["Book Away", "Book Home"]].tolist() == [20.0, 24.0]
    kept = store.read(EARLY)
    read = anchored(kept.draws, kept.strength, kept.own, np.array([20.0, 24.0]), 1.0)
    away, home = kept.draws.score.T
    assert early[["Away Score", "Home Score"]].tolist() == pytest.approx(
        read.weights @ kept.draws.score
    )
    assert early["Home Win"] == pytest.approx(read.weights @ (home > away))
    assert early["Tie"] == pytest.approx(read.weights @ (home == away))
    # The total is the line the game is as likely to go over as under, near the book's 44.
    assert early["Total"] == pytest.approx(44.0, abs=1.0)
    # Each line's distribution: its whole-number values, rising, and the weight on each.
    for line, values in (("Total", home + away), ("Spread", home - away), ("Home", home)):
        assert np.all(np.diff(early[f"{line} Values"]) > 0)
        assert early[f"{line} Mass"].sum() == pytest.approx(1.0)
        assert early[f"{line} Values"] @ early[f"{line} Mass"] == pytest.approx(
            read.weights @ values
        )
    # The first segment comes off the same simulated games.
    assert early["First Home Score"] == pytest.approx(read.weights @ kept.draws.first_score[:, 1])
    assert early["First Total Values"] @ early["First Total Mass"] == pytest.approx(
        read.weights @ kept.draws.first_score.sum(axis=1)
    )
    later = simulation.games(RUN + HOUR)
    assert later.empty and later.columns.tolist() == read_out.columns.tolist()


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
    # With no budget at all, a game never simulated has no price, and the run holds no game.
    assert np.isnan(price(world, offers(NEAR_BACK), RUN + 2 * HOUR)).all()
    assert simulation.games(RUN + 2 * HOUR).empty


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
        stamped = simulation.stamp(posted, RUN, stats, world)

    assert stamped.isna().sum(axis=1).tolist() == [0, 2, 2]
    assert simulation.legs(RUN)["League"].unique().tolist() == ["NFL"]
    failed = {record.levelname: record for record in caplog.records}
    assert "[NHL]" in failed["ERROR"].getMessage() and failed["ERROR"].exc_info
    # A box the weekly table has yet to reach is no error.
    assert "sim_tables.json" in failed["WARNING"].getMessage()
    assert not failed["WARNING"].exc_info
    assert recorded() == [
        ["MLB", "stamp_league", "FileNotFoundError"],
        ["NHL", "stamp_league", "RuntimeError"],
    ]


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
    assert recorded() == [["NHL", "update_league", "RuntimeError"]]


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
    total = ("NFL", "2026-12-06", "HOM", "HOM", "full total over push", 45.5, "Over")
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
        (total, RUN, np.nan),
    ).set_axis(list("abcdefghi"))
    # The run that priced the game stamped its mean beside the chance.
    history = history.assign(**{"Sim Mean": pd.Series({"c": 66.6})})
    for field, value in {
        "Game Market": "total",
        "Game Window": "full",
        "Game Outcome": "over",
        "Game Tie": "push",
        "Game ID": EARLY.game_id,
    }.items():
        history[field] = pd.Series({"i": value})

    # The schedule holds the old row's game too: only its date keeps it blank.
    played = Game("NFL", "old", pd.Timestamp("2026-11-08"), 2026, "AWY", "HOM")
    season = {"NFL": SimpleNamespace(more_games=[played])}

    filled = simulation.fill_history(history, season, world, SINCE)

    assert world.days == [pd.Timestamp("2026-12-05")] * 2
    expected = simulation.stamp(offers(HOME_BACK, catcher), RUN, SEASON, world)
    assert filled.drop(columns=simulation.COLS).equals(history.drop(columns=simulation.COLS))
    # The row a run stamped keeps what it wrote.
    assert filled["Sim Prob"].tolist()[:3] == pytest.approx([*expected["Sim Prob"], 0.61])
    assert filled["Sim Mean"].tolist()[:3] == pytest.approx([*expected["Sim Mean"], 66.6])
    # By night the book had cut the home team's total by ten points.
    assert filled.at["e", "Sim Prob"] < expected["Sim Prob"].iloc[0] - 0.3
    assert filled.at["e", "Sim Mean"] < expected["Sim Mean"].iloc[0] - 20
    assert filled["Sim Prob"].isna().tolist() == [False] * 3 + [True, False] + [True] * 4
    assert filled["Sim Mean"].isna().tolist() == filled["Sim Prob"].isna().tolist()
    # Nothing dated before the first day the fit reads is filled.
    late = simulation.fill_history(history, season, world, DAY + pd.Timedelta(days=1))
    assert late[simulation.COLS].equals(history[simulation.COLS])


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
    assert filled["Sim Mean"].notna().tolist() == [False, True, True]
