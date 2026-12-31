"""The baseball engine, on a made-up league's games."""

from dataclasses import replace

import numba
import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import anchor
from sportstradamus.simulation.baseball import fit, live
from sportstradamus.simulation.baseball import plays as pl
from sportstradamus.simulation.baseball.engine import FIVE_INNINGS, simulate
from sportstradamus.simulation.baseball.history import (
    BATTER_RATES,
    BENCH,
    KINDS,
    PEN_RATES,
    PITCHER_RATES,
    TEAM_RATES,
    Card,
    baselines,
    games_of,
    load_history,
)
from sportstradamus.simulation.baseball.inputs import League, build_inputs
from sportstradamus.simulation.baseball.lineups import UNKNOWN_STARTER, past_cards
from sportstradamus.simulation.baseball.priors import usual_before
from sportstradamus.simulation.baseball.tables import compile_tables
from tests.golden.baseball_season import (
    ACE,
    STAR,
    STARTERS,
    SUB,
    TWO_WAY,
    player_id,
    player_name,
    season,
    starter,
)

EVENTS, BOX, GAMES, LOG = season()
SIMS = 3_000
# A season's half-lives and priors, hand-set: the fits' own tests are the league's.
_NAMES = [*BATTER_RATES, *PITCHER_RATES, *PEN_RATES, *TEAM_RATES, "pitches"]
RATES = {
    "half_life": dict.fromkeys(_NAMES, 50.0),
    "prior": dict.fromkeys(_NAMES, 2.0),
    "park": {kind: {} for kind in KINDS},
    "home_edge": 0.02,
    "postseason_leash": 0.8,
}
# A strong side strikes out less and hits more, the long hits most.
LOADS = np.array([-0.1, 0.2, 0.25, 0.6, 0.45, 0.7])


def league_of(events: pd.DataFrame, box: pd.DataFrame, games: pd.DataFrame, log: pd.DataFrame):
    """The made-up league, its tables counted off the same games."""
    history = load_history(box, games, log)
    pens = history.pens
    left = pens["left"].sum() / pens["batters faced"].sum()
    rates = baselines(history) | RATES | {"left": left}
    plays = fit.prepared(events, history.games)
    tables = fit.fit(plays) | {
        "hook": fit.exits(plays, usual_before(history, rates)),
        "earned": np.array(rates["earned"]),
        "loads": LOADS,
    }
    return League(history=history, tables=compile_tables(tables), rates=rates)


LEAGUE = league_of(EVENTS, BOX, GAMES, LOG)
LAST = games_of(LEAGUE.history.teams)[-1]
CARDS = past_cards(LEAGUE.history, LAST)


@pytest.fixture(scope="module")
def inputs():
    return build_inputs(LEAGUE, LAST, CARDS)


@pytest.fixture(scope="module")
def draws(inputs):
    return simulate(inputs, SIMS, np.random.default_rng(5))


def by_side(draws, stat: int) -> np.ndarray:
    """(simulations, 2) a box stat summed over each side."""
    return np.column_stack(
        [draws.box[:, draws.side == side, stat].sum(axis=1) for side in range(2)]
    )


def test_the_books_balance_in_every_simulated_game(inputs, draws):
    box, score = draws.box, draws.score
    assert np.array_equal(by_side(draws, pl.RUNS), score)
    assert (score[:, 0] != score[:, 1]).all()
    assert (by_side(draws, pl.RBI) <= score).all()
    assert (box >= 0).all() and (draws.first_box <= box).all()
    early = np.column_stack(
        [draws.first_box[:, draws.side == side, pl.RUNS].sum(axis=1) for side in range(2)]
    )
    five = draws.extra_scores[FIVE_INNINGS]
    assert np.array_equal(early, draws.first_score)
    assert (early <= five).all() and (five <= score).all() and (five < score).any()
    # A home run is its batter's run and his run batted in, and every end of a turn at the
    # plate is one of them.
    assert (box[..., pl.HOME_RUNS] <= np.minimum(box[..., pl.RUNS], box[..., pl.RBI])).all()
    assert (box[..., pl.PA] >= box[..., pl.BATTED].sum(axis=-1)).all()
    # The visitors bat nine times at the least, and a home side ahead eight.
    turns = by_side(draws, pl.PA)
    assert turns[:, 0].min() >= 27 and turns[:, 1].min() >= 24
    assert not draws.played[:, inputs.bench].any()
    assert draws.played[:, inputs.orders[0][0]].all() and draws.played[:, inputs.mound].all()


def test_only_a_starter_pitches_in_the_box_and_his_game_is_decided_by_it(inputs, draws):
    box = draws.box
    relief = np.ones(len(inputs.players), bool)
    relief[inputs.mound] = False
    assert not box[:, relief, pl.FACED :].any()
    started = box[:, inputs.mound]
    allowed = started[..., [pl.STRIKEOUTS, pl.WALKED, pl.HITS_ALLOWED]].sum(axis=-1)
    assert (allowed <= started[..., pl.FACED]).all()
    assert (started[..., pl.FACED] <= started[..., pl.PITCHES]).all()
    assert (started[..., pl.HOMERS_ALLOWED] <= started[..., pl.HITS_ALLOWED]).all()
    assert (started[..., pl.EARNED] <= started[..., pl.RUNS_ALLOWED]).all()
    # What he struck out is among the other side's strikeouts, and what he let in among its runs.
    assert (started[..., pl.STRIKEOUTS] <= by_side(draws, pl.STRUCK_OUT)[:, ::-1]).all()
    assert (started[..., pl.RUNS_ALLOWED] <= draws.score[:, ::-1]).all()
    outs, earned = started[..., pl.OUTS], started[..., pl.EARNED]
    assert np.array_equal(started[..., pl.INNINGS], outs // pl.OUTS_AN_INNING)
    quality = (outs >= pl.QUALITY_OUTS) & (earned <= pl.QUALITY_RUNS)
    assert np.array_equal(started[..., pl.QUALITY].astype(bool), quality) and quality.any()
    won = started[..., pl.WIN].astype(bool)
    ahead = draws.score > draws.score[:, ::-1]
    assert (won <= (ahead & (outs >= pl.WIN_OUTS))).all()
    assert 0.3 < won.any(axis=1).mean() < 0.9


def test_a_seeds_games_are_the_same_on_one_core_as_on_all_of_them(inputs, draws):
    cores = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        alone = simulate(inputs, SIMS, np.random.default_rng(5))
    finally:
        numba.set_num_threads(cores)
    assert np.array_equal(alone.box, draws.box) and np.array_equal(alone.tilt, draws.tilt)


@pytest.mark.slow
def test_games_weighed_to_another_strength_are_those_simulated_there(inputs):
    """The weights are exact: every mean, a starter's pitches among them, moves as it would."""
    shift = np.array([-0.2, 0.24])
    many = 40_000
    here = simulate(inputs, many, np.random.default_rng(1))
    there = simulate(
        replace(inputs, strength=inputs.strength + shift), many, np.random.default_rng(2)
    )
    weights = anchor.weigh(here, shift)
    assert 0.5 * many < anchor.effective_number(weights) < 0.95 * many
    for stat in (pl.RUNS, pl.STRUCK_OUT, pl.WALKS, pl.HOME_RUNS, pl.PA, pl.PITCHES, pl.OUTS):
        before, read, fresh = (
            by_side(here, stat).mean(axis=0),
            weights @ by_side(here, stat),
            by_side(there, stat).mean(axis=0),
        )
        noise = by_side(there, stat).std(axis=0) * np.sqrt(2.5 / many)
        assert np.abs(read - fresh).max() < 4 * noise.max(), pl.STATS[stat]
        if stat == pl.RUNS:
            assert (np.abs(fresh - before) > 10 * noise).all()
    five = FIVE_INNINGS
    assert weights @ here.extra_scores[five] == pytest.approx(
        there.extra_scores[five].mean(axis=0), abs=0.05
    )
    assert weights @ (here.score[:, 1] > here.score[:, 0]) == pytest.approx(
        (there.score[:, 1] > there.score[:, 0]).mean(), abs=0.01
    )


def test_an_extra_inning_opens_with_a_runner_on_second_but_in_a_playoff_game(inputs, draws):
    """One seed's games part only once level after nine, and the runner's score the more."""
    playoff = simulate(replace(inputs, playoff=True), SIMS, np.random.default_rng(5))
    extra = (playoff.score != draws.score).any(axis=1)
    assert 0.04 < extra.mean() < 0.15
    runs, without = draws.score[extra].sum(axis=1), playoff.score[extra].sum(axis=1)
    assert runs.mean() > without.mean() + 0.4
    assert np.array_equal(draws.extra_scores[FIVE_INNINGS], playoff.extra_scores[FIVE_INNINGS])


def test_a_batter_hits_and_a_pitcher_pitches_as_his_games_before_had_him(inputs, draws):
    homers = draws.box[..., pl.HOME_RUNS].mean(axis=0)
    star, peer = (inputs.players.index(player_name("WES", slot)) for slot in (STAR, STAR + 1))
    assert 1.5 < homers[star] / homers[peer] < 4
    ace = LAST if starter("WES", 23) == ACE else games_of(LEAGUE.history.teams)[-3]
    cards = past_cards(LEAGUE.history, ace)
    assert cards[1].starter == player_id("WES", ACE)
    other = Card(player_id("WES", STARTERS[1]), cards[1].orders, cards[1].weight)
    struck_out = [
        simulate(build_inputs(LEAGUE, ace, (cards[0], home)), SIMS, np.random.default_rng(5))
        for home in (cards[1], other)
    ]
    rate = [
        each.box[:, -1, pl.STRIKEOUTS].sum() / each.box[:, -1, pl.FACED].sum()
        for each in struck_out
    ]
    assert 1.1 < rate[0] / rate[1] < 1.6
    # His rates are his starts' alone: an outing in relief before the game moves nothing.
    pitchers = LEAGUE.history.pitchers
    relief = pitchers[pitchers["player id"] == player_id("WES", ACE)].iloc[[0]]
    relief = relief.assign(started=False, **{"walks allowed": 400.0})
    told = replace(LEAGUE, history=replace(LEAGUE.history, pitchers=pd.concat([relief, pitchers])))
    assert np.array_equal(
        build_inputs(told, ace, cards).matchup, build_inputs(LEAGUE, ace, cards).matchup
    )


def test_a_starter_with_a_longer_leash_goes_deeper(inputs, draws):
    longer = simulate(replace(inputs, usual=inputs.usual + 15), SIMS, np.random.default_rng(5))
    gained = (longer.box[:, inputs.mound] - draws.box[:, inputs.mound]).mean(axis=0)
    assert (gained[:, pl.PITCHES] > 8).all() and (gained[:, pl.PITCHES] < 17).all()
    assert (gained[:, pl.OUTS] > 1.5).all()
    # A postseason start is on the shorter leash the postseason's starts were.
    october = build_inputs(LEAGUE, replace(LAST, playoff=True), CARDS)
    assert october.usual == pytest.approx(0.8 * inputs.usual)


def test_a_side_sends_out_each_order_it_may_by_its_weight():
    """A substitute leads off one order of four: he plays in those games and the starter the rest."""
    away, home = CARDS
    other = away.orders.copy()
    regular, other[0, 0] = other[0, 0], player_id(LAST.away, SUB)
    card = Card(away.starter, np.vstack([away.orders, other]), np.array([3.0, 1.0]))
    inputs = build_inputs(LEAGUE, LAST, (card, home))
    draws = simulate(inputs, SIMS, np.random.default_rng(5))
    sub = inputs.players.index(player_name(LAST.away, SUB))
    starter = inputs.players.index(LEAGUE.history.names[regular])
    assert draws.played[:, sub].mean() == pytest.approx(0.25, abs=0.03)
    assert np.array_equal(draws.played[:, sub], ~draws.played[:, starter])
    assert not draws.box[~draws.played[:, sub], sub].any()
    assert draws.box[draws.played[:, sub], sub, pl.PA].min() >= 1
    # Leading off one order of thirty he bats in too few games to be priced by them.
    seldom = Card(away.starter, card.orders, np.array([29.0, 1.0]))
    draws = simulate(build_inputs(LEAGUE, LAST, (seldom, home)), SIMS, np.random.default_rng(5))
    assert draws.box[:, sub, pl.PA].any() and not draws.played[:, sub].any()
    assert draws.played[:, starter].mean() > 0.9


def test_a_side_nobody_has_posted_plays_its_bench_and_a_pitcher_nobody_has_seen(inputs, draws):
    away, home = CARDS
    order = away.orders.copy()
    order[0, 3] = BENCH
    card = Card(UNKNOWN_STARTER, order, away.weight, "EAS starter")
    unknown = build_inputs(LEAGUE, LAST, (card, home))
    assert unknown.players[unknown.mound[0]] == "EAS starter"
    assert unknown.usual[0] == LEAGUE.rates["new_pitches"]
    games = simulate(unknown, SIMS, np.random.default_rng(5))
    bench = games.box[:, unknown.bench[0], pl.PA]
    # The bench bats in the open slot from the first inning, and for whoever is replaced.
    assert bench.min() >= 3 and bench.mean() > draws.box[:, inputs.bench[0], pl.PA].mean() + 3
    assert games.first_box[:, unknown.bench[0], pl.PA].sum() > 0
    assert draws.box[:, inputs.bench[0], pl.PA].mean() > 0.2
    # He walks them as the league's starters do, beside what its every pitcher does.
    rate = LEAGUE.rates["rate"]
    wild = LEAGUE.rates | {"rate": rate | {"walk_allowed": 2 * rate["walk_allowed"]}}
    walked = build_inputs(replace(LEAGUE, rates=wild), LAST, (card, home)).matchup
    home_side, walk = unknown.team == 1, pl.KINDS.index("walk")
    more = walked[home_side, 0, walk] / unknown.matchup[home_side, 0, walk]
    assert (more > 1.7).all() and (more < 2.4).all()
    assert np.array_equal(walked[home_side, 1], unknown.matchup[home_side, 1])


def test_a_starter_who_bats_is_one_player_with_his_batting_and_his_pitching():
    game = games_of(LEAGUE.history.teams)[-2]
    cards = past_cards(LEAGUE.history, game)
    side = (game.away, game.home).index(TWO_WAY[0])
    assert cards[side].starter == player_id(*TWO_WAY) == cards[side].orders[0, -1]
    inputs = build_inputs(LEAGUE, game, cards)
    assert inputs.players.count(player_name(*TWO_WAY)) == 1
    row = inputs.mound[side]
    assert inputs.orders[side][0, -1] == row
    draws = simulate(inputs, SIMS, np.random.default_rng(5))
    assert draws.box[:, row, pl.FACED].min() > 0 and draws.box[:, row, pl.PA].mean() > 2
    assert draws.played[:, row].all()


def test_a_game_reads_nothing_of_its_own_day_or_later(inputs):
    """Cut at the game's date, the history gives the same inputs."""
    cut = live.as_of(LEAGUE, LAST.date)
    for name in ("players", "pitchers", "pens", "teams", "orders"):
        assert getattr(cut.history, name)["game_date"].max() < LAST.date, name
    again = build_inputs(cut, LAST, CARDS)
    for name in ("matchup", "running", "usual"):
        assert np.array_equal(getattr(again, name), getattr(inputs, name)), name
