"""The simulation's price, mean and legs on a run's offers, its pre-warm and its fill of history.

A made-up league stands in for an engine: two games, a back or two a team, and yards that
follow the team's score, so a higher book total lifts a back's chance over his line.
"""

import logging
from itertools import count
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import simulation
from sportstradamus.simulation import failures, store
from sportstradamus.simulation.draws import GameDraws, chance_over
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import Simulated, anchored, chances_and_legs, offer_chances
from tests.golden.simulation_world import DAY, EARLY, EARLY_GAME, HOUR, LATE, LATE_GAME, RUN, World
from tests.golden.test_simulation_draws import _game_draws


@pytest.fixture
def world(tmp_path, monkeypatch):
    made_up = World()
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


def test_an_offer_under_a_boards_own_code_for_its_team_is_priced_as_its_games(world):
    coded = (*HOME_BACK[:2], "HM", *HOME_BACK[3:])

    schedule, board = price(world, offers(HOME_BACK, coded))

    assert board == schedule and 0.2 < board < 0.8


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


# The six games of ``_game_draws`` weighed unevenly: the back plays all of them, the receiver
# the first four.
UNEVEN = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.25])


def weighed(game: GameDraws) -> Simulated:
    return Simulated(game, np.zeros(2), np.zeros(2), np.zeros(2), UNEVEN, None)


def test_sim_mean_is_the_markets_mean_over_the_games_he_played_weighed_as_sim_prob_is():
    game = _game_draws()
    posted = offers(
        ("NFL", "2026-12-06", "AWY", "Back", "rushing yards", 61.5, "Over"),
        ("NFL", "2026-12-06", "AWY", "Back", "rushing yards", 61.5, "Under"),
        ("NFL", "2026-12-06", "HOM", "Receiver", "receiving yards", 20.5, "Over"),
        ("NFL", "2026-12-06", "HOM", "Receiver", "passing yards", 20.5, "Over"),
    )

    chances = offer_chances(weighed(game), posted)

    assert chances.columns.tolist() == simulation.COLS and chances.index.equals(posted.index)
    # The back's 40, 55, 62, 62, 80 and 91 yards at .05, .1, .15, .2, .25 and .25. The
    # receiver's weight over his four games, a half, is rescaled to 1: 25, 40, 12 and 3 yards
    # at .1, .2, .3 and .4.
    assert chances["Sim Mean"].iloc[:3].tolist() == pytest.approx([71.95, 71.95, 15.3])
    assert chances["Sim Prob"].iloc[:3].tolist() == pytest.approx([0.85, 0.15, 0.3])
    # A market the box does not hold has neither.
    assert chances.iloc[3].isna().all()

    benched = GameDraws(**{**vars(game), "played": game.played & np.array([True, False])})
    sat = offer_chances(weighed(benched), posted)

    # He sits in every simulated game: no games to read.
    assert sat.iloc[2].isna().all()
    assert sat["Sim Mean"].iloc[:2].tolist() == pytest.approx([71.95, 71.95])


def test_a_leg_holds_each_value_to_the_cent_once_with_the_weight_it_carries():
    game = _game_draws()
    # Yards at three thousandths of a point: two of the back's games land on one cent.
    scored = GameDraws(**{**vars(game), "scoring": {"points": {"yards": 0.003}}})
    posted = offers(
        ("NFL", "2026-12-06", "AWY", "Back", "points", 0.2, "Over"),
        ("NFL", "2026-12-06", "AWY", "Back", "points", 0.2, "Under"),
        ("NFL", "2026-12-06", "AWY", "Back", "points", 0.1, "Over"),
        ("NFL", "2026-12-06", "HOM", "Receiver", "receiving yards", 20.5, "Over"),
        ("NFL", "2026-12-06", "HOM", "Nobody", "receiving yards", 20.5, "Over"),
        ("NFL", "2026-12-06", "AWY", "Back", "passing yards", 200.5, "Over"),
    )

    chances, legs = chances_and_legs(weighed(scored), posted)

    # The one pass prices the offers as the chances alone do.
    pd.testing.assert_frame_equal(chances, offer_chances(weighed(scored), posted))
    assert legs.columns.tolist() == ["Player", "Market", "Values", "Mass"]
    legs = legs.set_index(["Player", "Market"])
    # One leg to a player and market, however many sides and lines: not a player the game
    # does not list, nor a market its box does not hold.
    assert sorted(legs.index) == [("Back", "points"), ("Receiver", "receiving yards")]
    assert legs["Mass"].map(np.sum).tolist() == pytest.approx([1.0, 1.0])
    # The back's 63 and 62 yards, .189 and .186 points, are one value of .19 holding both weights.
    back = legs.loc[("Back", "points")]
    assert back["Values"] == pytest.approx([0.12, 0.19, 0.2, 0.24, 0.28])
    assert back["Mass"] == pytest.approx([0.05, 0.25, 0.2, 0.25, 0.25])
    # Nor does a game he sat out make a value of its own: those two games' 0 yards hold no weight.
    receiver = legs.loc[("Receiver", "receiving yards")]
    assert receiver["Values"] == pytest.approx([3, 12, 25, 40])
    assert receiver["Mass"] == pytest.approx([0.4, 0.3, 0.1, 0.2])

    benched = GameDraws(**{**vars(scored), "played": scored.played & np.array([True, False])})

    # A player who sits in every simulated game has no distribution to hand out.
    assert chances_and_legs(weighed(benched), posted)[1]["Player"].tolist() == ["Back"]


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


def test_a_runs_legs_hold_each_player_market_once_over_both_platforms_and_a_new_run_starts_empty(
    world,
):
    underdog = offers(
        HOME_BACK,
        (*HOME_BACK[:-1], "Under"),
        ("NFL", "2026-12-06", "HOM", "home back", "carries", 7.0, "Over"),
        ("NFL", "2026-12-06", "HOM", "home kicker", "rushing yards", 72.5, "Over"),
    )
    sleeper = offers(
        ("NFL", "2026-12-06", "HOM", "home back", "rushing yards", 70.5, "Over"), NEAR_BACK
    )

    simulation.stamp(underdog, RUN, SEASON, world)

    # The legs so far: the kicker the game does not list has none.
    assert len(simulation.legs(RUN)) == 2

    simulation.stamp(sleeper, RUN, SEASON, world)
    legs = simulation.legs(RUN)

    assert legs.columns.tolist() == ["League", "Date", "Player", "Stat", "Values", "Mass"]
    # The date as the records carry it, the stat as the offers name its market.
    keys = ["League", "Date", "Player", "Stat"]
    assert sorted(legs[keys].to_numpy().tolist()) == [
        ["NFL", "2026-12-06", "home back", "carries"],
        ["NFL", "2026-12-06", "home back", "rushing yards"],
        ["NFL", "2026-12-07", "near back", "rushing yards"],
    ]
    later = simulation.legs(RUN + HOUR)
    assert later.empty and later.columns.tolist() == legs.columns.tolist()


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


def test_a_game_no_book_quotes_holds_no_book_total(world):
    world.quotes = world.quotes.iloc[:0]

    simulation.stamp(offers(HOME_BACK), RUN, SEASON, world)

    (game,) = simulation.games(RUN).to_dict("records")
    assert np.isnan([game["Book Away"], game["Book Home"]]).all() and game["Home Score"] > 0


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


def test_a_league_that_fails_after_some_games_keeps_no_leg_of_a_price_the_board_never_saw(
    world, monkeypatch
):
    built = world.inputs

    def unreadable(league, game, at):
        if game == LATE:
            raise RuntimeError("no injury report")
        return built(league, game, at)

    monkeypatch.setattr(world, "inputs", unreadable)

    stamped = simulation.stamp(offers(HOME_BACK, NEAR_BACK), RUN, SEASON, world)

    # The early game was read before the late one failed.
    assert world.built == [("early", RUN)]
    assert stamped.isna().all(axis=None) and simulation.legs(RUN).empty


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


def test_a_league_is_warmed_as_far_ahead_as_its_own_boards_post(world, monkeypatch):
    monkeypatch.setattr(world, "PREWARM_AHEAD", pd.Timedelta(0), raising=False)
    # The night before the early game: the late one is a day past the league's horizon.
    now = pd.Timestamp("2026-12-06 03:30")
    tonight = Game("NFL", "tonight", DAY - pd.Timedelta(days=1), 2026, "AWY", "HOM")

    simulation.prewarm({"NFL": SimpleNamespace(more_games=[tonight])}, world, now)

    assert store.read(tonight) is not None
    assert store.read(EARLY) is None and store.read(LATE) is None
    monkeypatch.setattr(world, "PREWARM_AHEAD", pd.Timedelta(days=1), raising=False)
    simulation.prewarm({"NFL": SimpleNamespace(more_games=[tonight])}, world, now)
    assert store.read(EARLY) is not None and store.read(LATE) is None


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
    # The run that priced the game stamped its mean beside the chance.
    history = history.assign(**{"Sim Mean": pd.Series({"c": 66.6})})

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
    assert filled["Sim Prob"].isna().tolist() == [False] * 3 + [True, False] + [True] * 3
    assert filled["Sim Mean"].isna().tolist() == filled["Sim Prob"].isna().tolist()
    # Nothing dated before the first day the fit reads is filled.
    late = simulation.fill_history(history, season, world, DAY + pd.Timedelta(days=1))
    assert late[simulation.COLS].equals(history[simulation.COLS])


def test_the_fill_reads_a_boards_own_code_for_a_team_as_a_run_does(world):
    coded = (*HOME_BACK[:2], "HM", *HOME_BACK[3:])

    filled = simulation.fill_history(
        settled((HOME_BACK, RUN, np.nan), (coded, RUN, np.nan)), SEASON, world, SINCE
    )

    assert filled["Sim Prob"].iloc[1] == filled["Sim Prob"].iloc[0] > 0.2


def test_a_history_written_before_the_simulation_served_is_filled_all_the_same(world):
    history = settled((HOME_BACK, RUN, np.nan), (NEAR_BACK, RUN, np.nan)).drop(columns="Sim Prob")

    filled = simulation.fill_history(history, SEASON, world, SINCE)

    expected = simulation.stamp(offers(HOME_BACK, NEAR_BACK), RUN, SEASON, world)
    pd.testing.assert_frame_equal(filled[simulation.COLS], expected)


def test_a_history_stamped_before_the_mean_existed_fills_only_the_games_no_run_simulated(world):
    history = settled((HOME_BACK, RUN, 0.61), (NEAR_BACK, RUN, np.nan))

    filled = simulation.fill_history(history, SEASON, world, SINCE)

    # The run priced the first game, so it was simulated then: its mean stays blank.
    assert filled.loc[0, simulation.COLS].isna().tolist() == [False, True]
    assert filled.at[0, "Sim Prob"] == 0.61
    expected = simulation.stamp(offers(NEAR_BACK), RUN, SEASON, world)
    assert filled.loc[1, simulation.COLS].tolist() == pytest.approx(expected.loc[0].tolist())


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
    assert filled["Sim Mean"].notna().tolist() == [False, True, True]
