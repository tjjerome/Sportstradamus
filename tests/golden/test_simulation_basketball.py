"""The basketball simulation: its engine on a made-up matchup, its history and inputs, its
weekly table and its play-by-play store."""

import gzip
import json
import logging
from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import numba
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from nba_api.stats.endpoints import playbyplayv3

from sportstradamus.helpers import BOARD_TEAMS, remove_accents
from sportstradamus.scripts import backfill_play_by_play
from sportstradamus.simulation import anchor, failures, weekly
from sportstradamus.simulation.basketball import fit, league, pbp, usage, walk
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.history import (
    PLAYER_RATES,
    TEAM_RATES,
    TIERS,
    baselines,
    games_of,
    load_history,
    past_roster,
)
from sportstradamus.simulation.basketball.inputs import (
    League,
    build_inputs,
)
from sportstradamus.simulation.basketball.pregame import USAGE_START
from sportstradamus.simulation.basketball.tables import compile_tables
from sportstradamus.simulation.inputs import REPORT_COLUMNS, Game, named_games
from sportstradamus.simulation.run import SEED, key_rng, simulate_game
from sportstradamus.stats import StatsNBA, nba_client, pair_links
from tests.golden.basketball_world import (
    BRAUN,
    DEEP,
    FEED_DAY,
    FEED_GAME,
    GORDON,
    HAWKINS,
    JABARI,
    JAYLEN,
    JOKIC,
    KORNET,
    LISTED_MINUTES,
    MURRAY,
    OTHER,
    PORTER,
    PORZINGIS,
    POSITIONS,
    PRITCHARD,
    SEASON_GAMES,
    SIXTH,
    STAR,
    TATUM,
    TEAM_SIZE,
    UNLISTED_SLOT,
    WATSON,
    WHITE,
    feed_gamelog,
    feed_log_rows,
    feed_payload,
    fitted_tables,
    game_date,
    game_id,
    game_inputs,
    hand_fitted,
    player_id,
    player_name,
    quiet_payload,
    season,
)

N_SIMS = 400
RULES = pl.RULES["NBA"]
GAME = Game("NBA", "g", pd.Timestamp("2026-12-06"), 2026, "AWY", "HOM")
AWAY, HOME = slice(0, TEAM_SIZE), slice(TEAM_SIZE, None)


@pytest.fixture(scope="module")
def inputs():
    return game_inputs()


@pytest.fixture(scope="module")
def draws(inputs):
    return simulate(inputs, N_SIMS, np.random.default_rng(7))


def _teams(box: np.ndarray, stat: int) -> np.ndarray:
    """(games, 2) each team's total of one stat."""
    column = box[:, :, stat].astype(int)
    return np.column_stack([column[:, AWAY].sum(axis=1), column[:, HOME].sum(axis=1)])


def _with_table(inputs, **tables):
    return replace(inputs, tables=replace(inputs.tables, **tables))


def test_the_books_balance_in_every_simulated_game(draws):
    box = draws.box.astype(int)
    made, tried = box[..., pl.FGM], box[..., pl.FGA]
    assert np.array_equal(box[..., pl.PTS], 2 * made + box[..., pl.FG3M] + box[..., pl.FTM])
    assert np.array_equal(_teams(box, pl.PTS), draws.score)
    assert (made <= tried).all() and (box[..., pl.FG3M] <= box[..., pl.FG3A]).all()
    assert (box[..., pl.FG3A] <= tried).all() and (box[..., pl.FG3M] <= made).all()
    assert (box[..., pl.FTM] <= box[..., pl.FTA]).all()
    missed = _teams(box, pl.FGA) - _teams(box, pl.FGM)
    missed_throws = _teams(box, pl.FTA) - _teams(box, pl.FTM)
    assert (_teams(box, pl.AST) <= _teams(box, pl.FGM)).all()
    assert (_teams(box, pl.OREB) <= missed + missed_throws).all()
    assert (_teams(box, pl.DREB) <= (missed + missed_throws)[:, ::-1]).all()
    assert (_teams(box, pl.STL) <= _teams(box, pl.TOV)[:, ::-1]).all()
    assert (_teams(box, pl.BLK) <= missed[:, ::-1]).all()
    assert draws.box.dtype == np.int16 and box.min() >= 0


def test_five_of_each_team_are_on_the_court_for_every_second_of_a_game(draws):
    court = _teams(draws.box, pl.SEC)
    extra = court[:, 0] // pl.ON_COURT - RULES.regulation_seconds

    assert np.array_equal(court[:, 0], court[:, 1])
    assert (court[:, 0] % pl.ON_COURT == 0).all()
    # A game runs to the end of regulation, then by whole overtimes.
    assert (extra >= 0).all() and (extra % RULES.overtime_seconds == 0).all()
    assert (draws.box[..., pl.SEC] <= court[:, :1] // pl.ON_COURT).all()
    assert np.array_equal(draws.played, draws.box[..., pl.SEC] > 0)


def test_no_game_ends_level_and_only_a_level_one_plays_on(inputs, draws):
    assert (draws.score[:, 0] != draws.score[:, 1]).all()
    # A team that cannot score leaves the other ahead at the end of regulation, every time.
    make = inputs.make.copy()
    make[HOME] = 0.0
    scoreless = replace(inputs, make=make, free_throw=np.where(inputs.team == 1, 0.0, 0.78))

    one_sided = simulate(scoreless, N_SIMS, np.random.default_rng(7))

    assert not one_sided.score[:, 1].any()
    assert (_teams(one_sided.box, pl.SEC) == RULES.regulation_seconds * pl.ON_COURT).all()


def test_a_seeds_games_are_the_same_on_one_core_as_on_all_of_them(inputs, draws):
    cores = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        alone = simulate(inputs, N_SIMS, np.random.default_rng(7))
    finally:
        numba.set_num_threads(cores)

    assert np.array_equal(alone.box, draws.box) and np.array_equal(alone.score, draws.score)
    assert np.array_equal(alone.first_box, draws.first_box)


def test_a_stronger_offense_scores_more_on_the_same_seed(inputs, draws):
    stronger = simulate(
        replace(inputs, strength=np.array([0.0, 0.2])), N_SIMS, np.random.default_rng(7)
    )

    assert stronger.score[:, 1].mean() > draws.score[:, 1].mean() + 3
    assert stronger.score[:, 0].mean() == pytest.approx(draws.score[:, 0].mean(), abs=1.5)


def test_a_player_who_sits_has_no_stats_and_his_minutes_go_mostly_to_the_bench(inputs, draws):
    chance = inputs.play_chance.copy()
    chance[STAR] = 0.0

    sat = simulate(replace(inputs, play_chance=chance), N_SIMS, np.random.default_rng(7))

    assert not sat.box[:, STAR].any() and not sat.played[:, STAR].any()
    assert (_teams(sat.box, pl.SEC)[:, 0] % pl.ON_COURT == 0).all()
    gained = (sat.box[..., pl.SEC].mean(axis=0) - draws.box[..., pl.SEC].mean(axis=0)) / 60
    assert gained[1:TEAM_SIZE].sum() == pytest.approx(34.0, abs=1.5)
    # A starter has little room above his minutes; the bench, stretched further, takes more.
    assert 0 < gained[1] < gained[SIXTH] and gained[1] < gained[DEEP]
    assert np.abs(gained[HOME]).max() < 1.0


def test_a_player_at_the_foul_limit_leaves_the_game(inputs):
    # The away star draws nearly every away foul while he is on the court.
    foul = np.where(np.arange(2 * TEAM_SIZE) == STAR, 1000.0, 1.0)
    lone = replace(_with_table(inputs, charge=0.0, loose_foul=0.1), foul=foul)
    lenient = replace(lone, rules=replace(RULES, foul_limit=99))

    strict = simulate(lone, N_SIMS, np.random.default_rng(7))
    free = simulate(lenient, N_SIMS, np.random.default_rng(7))

    assert strict.box[:, STAR, pl.PF].max() == RULES.foul_limit
    assert free.box[:, STAR, pl.PF].max() > 2 * RULES.foul_limit
    out = strict.box[:, STAR, pl.PF] == RULES.foul_limit
    assert out.mean() > 0.9
    assert strict.box[out, STAR, pl.SEC].mean() < 0.6 * free.box[out, STAR, pl.SEC].mean()
    # The team's unlisted players are many: no foul count sends their slot off.
    swapped = np.arange(2 * TEAM_SIZE)
    swapped[[STAR, OTHER]] = OTHER, STAR
    crowd = simulate(
        replace(
            lone,
            foul=foul[swapped],
            seconds=lone.seconds[swapped],
            tier=lone.tier[swapped],
        ),
        N_SIMS,
        np.random.default_rng(7),
    )
    assert crowd.box[:, OTHER, pl.PF].max() > RULES.foul_limit


def test_a_game_simulated_to_a_book_line_meets_it_and_comes_out_the_same_twice(inputs):
    own = simulate_game(simulate, inputs, GAME, None, 1.0, n_sims=N_SIMS).own
    book = own * np.array([0.93, 1.06])

    anchored = simulate_game(simulate, inputs, GAME, book, 1.0, n_sims=N_SIMS)
    again = simulate_game(simulate, inputs, GAME, book, 1.0, n_sims=N_SIMS)

    assert anchored.strength[0] < 0 < anchored.strength[1]
    score = anchored.draws.score
    assert anchored.weights @ score == pytest.approx(anchored.targets)
    even = anchor.even_line(score.sum(axis=1), anchored.weights)
    assert even == pytest.approx(book.sum(), abs=0.05)
    assert anchor.effective_number(anchored.weights) > 0.5 * N_SIMS
    assert np.array_equal(again.draws.box, anchored.draws.box)
    assert again.weights == pytest.approx(anchored.weights)


def test_the_tables_compile_for_the_engine():
    court = {
        name: np.full(TIERS, level)
        for name, level in (
            ("minutes_spread", 0.3),
            ("minutes_stretch", 1.0),
            ("minutes_cover", 0.1),
        )
    }

    # What the games' boxes and the lined games add to the store's own tables.
    drawn = {"usage_sd": 0.1, "pace_sd": 0.02, "form_sd": 0.07, "lead_pull": 0.004}

    tables = compile_tables(
        hand_fitted() | court | {name: np.array(of) for name, of in drawn.items()}
    )

    assert {name: getattr(tables, name) for name in drawn} == pytest.approx(drawn)
    assert tables.bench_margins.tolist() == list(fit.BENCH_MARGINS)
    assert tables.bench.shape == (len(fit.BENCH_MARGINS) + 1, TIERS)
    assert tables.charge == pytest.approx(0.5)


BOX, LOG = season()
HISTORY = load_history(BOX, LOG)
GAMES = sum(SEASON_GAMES)
REGULATION = pl.RULES["NBA"].regulation_seconds
LAST = Game("NBA", game_id(GAMES - 1), game_date(GAMES - 1), 2026, "AWY", "HOM")
STAR_ID = player_id("HOM", 0)
# Sums that forget nothing and lean on no prior: a rate read off them is the player's own.
OWN = {
    "half_life": dict.fromkeys(("usage", "seconds", "skill", "team"), 1e9),
    "prior": dict.fromkeys((*PLAYER_RATES, *TEAM_RATES, "seconds"), 1e-9),
    "stale": {"new_season": 0.0, "new_team": 0.0},
    "home_edge": 0.02,
}


def own_league(history=HISTORY, **rates) -> League:
    return League(
        history=history,
        tables=compile_tables(fitted_tables()),
        rates=baselines(history) | OWN | rates,
    )


def test_a_teams_row_sums_everyone_in_the_box_and_a_player_has_one_only_in_the_gamelog():
    first = BOX[BOX["game_id"] == game_id(0)]
    home, away = first[first["team"] == "HOM"], first[first["team"] == "AWY"]
    team = HISTORY.teams.set_index(["game_id", "team"]).loc[(game_id(0), "HOM")]

    assert team["PTS"] == home["PTS"].sum()
    assert team["plays"] == (home["FGA"] + home["TOV"] + home["trips"]).sum()
    assert team["twos made"] == (home["FGM"] - home["FG3M"]).sum()
    assert team["PTS allowed"] == away["PTS"].sum()
    assert team["plays allowed"] == (away["FGA"] + away["TOV"] + away["trips"]).sum()
    assert team["game plays"] == team["plays"] + team["plays allowed"]
    assert team["paced seconds"] == pytest.approx(REGULATION)
    assert team["opponent"] == "AWY" and team["home"]
    # The man the gamelog never lists counts in his team's row and has none of his own.
    assert home.loc[home["player"] == player_id("HOM", UNLISTED_SLOT), "seconds"].sum() > 0
    assert len(HISTORY.players) == GAMES * 2 * len(LISTED_MINUTES)
    assert player_id("HOM", UNLISTED_SLOT) not in set(HISTORY.players["player id"])
    assert HISTORY.names[STAR_ID] == player_name("HOM", 0)
    assert HISTORY.positions[STAR_ID] == POSITIONS[0]
    assert HISTORY.players["game_date"].is_monotonic_increasing
    assert (
        HISTORY.teams["season"].tolist()
        == [2025] * 2 * SEASON_GAMES[0] + [2026] * 2 * SEASON_GAMES[1]
    )


def test_a_game_reads_nothing_of_its_own_day_or_later():
    game = Game("NBA", game_id(12), game_date(12), 2026, "AWY", "HOM")
    roster = past_roster(HISTORY, game)
    earlier = replace(
        HISTORY,
        players=HISTORY.players[HISTORY.players["game_date"] < game.date],
        teams=HISTORY.teams[HISTORY.teams["game_date"] < game.date],
    )

    whole, cut = (
        build_inputs(own_league(history, **baselines(HISTORY)), game, roster)
        for history in (HISTORY, earlier)
    )

    for name in (
        "usage",
        "make",
        "seconds",
        "foul",
        "pace",
        "turnovers_forced",
        "makes_allowed",
    ):
        assert np.array_equal(getattr(whole, name), getattr(cut, name)), name
    later = build_inputs(own_league(), LAST, past_roster(HISTORY, LAST))
    assert not np.array_equal(whole.usage, later.usage)


# What the games' boxes and the lined games add to the tables the store's plays give.
ADDED_TABLES = (*league.DRAWN_TABLES, "form_sd", "lead_pull", "usage_sd")
PLAY_TABLES = {
    name: table for name, table in fitted_tables().items() if name not in ADDED_TABLES
} | {"half_pairs": np.array(50.0), "shot_weight": np.array(0.5)}
# A report that names nobody of either team: its game still counts as one a capture reached.
ELSEWHERE = [("BOS", "Somebody Else", "Out")]
BOOKS = {"AWY": 110.0, "HOM": 114.0}


def tip(number: int) -> pd.Timestamp:
    """An evening tip in the east, naive UTC."""
    return game_date(number) + pd.Timedelta(hours=24)


def quotes(code: str, market: str, dates: set) -> pd.DataFrame:
    """Two books an hour before each tip, and one that went on quoting into the game."""
    rows = []
    for number in range(GAMES):
        if game_date(number) not in dates:
            continue
        for team, total in BOOKS.items():
            rows += [
                (
                    game_date(number),
                    team,
                    "early",
                    total - 1,
                    tip(number) - pd.Timedelta(hours=1),
                ),
                (
                    game_date(number),
                    team,
                    "late",
                    total + 1,
                    tip(number) - pd.Timedelta(minutes=5),
                ),
                (
                    game_date(number),
                    team,
                    "late",
                    130.0,
                    tip(number) + pd.Timedelta(hours=1),
                ),
            ]
    return pd.DataFrame(rows, columns=["game_date", "entity", "book", "ev", "observed_at"])


def report(rows: list[tuple]) -> pd.DataFrame:
    """An injury report as ``inputs.listed_statuses`` hands one back."""
    listed = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    return listed.assign(name=listed["name"].map(remove_accents))


@pytest.fixture
def store(tmp_path, monkeypatch):
    """The made-up league as the box's store, archive and captures hold it.

    Returns:
        ``stat_data`` (the ``Stats`` a refit reads), ``reports`` (the injury report by the
        moment it is read at; ``ELSEWHERE`` at any other) and ``starts`` (each game's tip).
    """
    events = pd.DataFrame({"game_id": [*(game_id(n) for n in range(GAMES)), "elsewhere"]})
    reports, starts = (
        {},
        pd.Series({game_id(number): tip(number) for number in range(GAMES)}),
    )
    (tmp_path / "nba").mkdir()
    LOG.to_parquet(tmp_path / "nba" / "gamelog.parquet")
    monkeypatch.setattr(usage, "read_box", lambda code: BOX)
    monkeypatch.setattr(usage, "read_store", lambda code: (events, events.iloc[:1]))
    monkeypatch.setattr(fit, "fit", lambda events, stints, usual, code: dict(PLAY_TABLES))
    monkeypatch.setattr(league, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(league, "TABLE_PATH", tmp_path / "nba" / "sim_tables.json")
    monkeypatch.setattr(weekly, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(league, "game_starts", lambda code, asked: starts)
    monkeypatch.setattr(league, "Archive", lambda: SimpleNamespace(get_team_quotes=quotes))
    monkeypatch.setattr(
        league, "listed_statuses", lambda code, at: report(reports.get(at, ELSEWHERE))
    )
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 2)
    monkeypatch.setattr(league, "CAPTURED_GAMES", 4)
    monkeypatch.setattr(anchor, "PILOT_SIMS", 100)
    # The made-up book stands some points off what the made-up league scores.
    monkeypatch.setattr(league, "MAX_OWN_MISS", 30.0)
    # A dozen random games part home from away by more than two pilots can be read at.
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: 0.02)
    return SimpleNamespace(
        stat_data=SimpleNamespace(gamelog=LOG, season="2025-26"),
        reports=reports,
        starts=starts,
    )


def held_table() -> dict:
    return json.loads(league.TABLE_PATH.read_text())


def hold(**fitted) -> None:
    league.TABLE_PATH.write_text(json.dumps({"fitted": fitted}))


@pytest.mark.slow
def test_refit_writes_the_table_a_run_loads(store, monkeypatch):
    edge_fit, weight_fit, plays_fit, form_fit, pull_fit, lean_fit = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    monkeypatch.setattr(fit, "fit", lambda *args: plays_fit.append(args) or dict(PLAY_TABLES))
    monkeypatch.setattr(anchor, "fit_lean", lambda *args: lean_fit.append(args) or 0.19)
    monkeypatch.setattr(anchor, "fit_edge", lambda *args: edge_fit.append(args) or 0.02)
    monkeypatch.setattr(anchor, "fit_book_weight", lambda *args: weight_fit.append(args) or 0.75)
    monkeypatch.setattr(anchor, "fit_form", lambda *args: form_fit.append(args) or 0.07)
    # A pull that tells which form it was solved at.
    monkeypatch.setattr(fit, "lead_pull", lambda *args: pull_fit.append(args) or args[-1] / 10)
    monkeypatch.setattr(weekly, "git_sha", lambda: "abc1234")

    league.refit(store.stat_data)
    loaded = league.load(store.stat_data)

    rates, table = loaded.rates, held_table()
    assert rates["play_share"]["lead_hours"] == [0.0, 3.0, 8.0]
    assert [shares["last_game"] for shares in rates["play_share"]["by_lead"]] == [[1.0] * TIERS] * 3
    assert set(rates["half_life"]) == {"usage", "seconds", "skill", "team"}
    assert rates["rate"]["pace"] == pytest.approx(
        HISTORY.teams["game plays"].sum() / HISTORY.teams["paced seconds"].sum()
    )
    # The league tables are the store's, with the court-time ones the games' own.
    assert set(table["plays"]) == {*PLAY_TABLES, *ADDED_TABLES}
    assert table["plays"]["charge"] == PLAY_TABLES["charge"]
    assert len(table["plays"]["minutes_stretch"]) == TIERS
    assert loaded.tables.minutes_spread.shape == (TIERS,)
    assert loaded.tables.pace_sd == pytest.approx(table["plays"]["pace_sd"])
    assert plays_fit[0][2][STAR_ID] == pytest.approx(LISTED_MINUTES[0] * 60)
    # Form's spread is read off the pilots, drawn at the start, beside how wide the lined
    # games' points spread around the book's; the lead's pull is then solved at it.
    start = league.FORM_START
    (form_pilots, drawn_at, seen), points = (
        form_fit[0],
        HISTORY.teams.set_index("team")["PTS"],
    )
    assert drawn_at == start and loaded.tables.form_sd == pytest.approx(0.07)
    assert "form_sd" not in rates
    assert seen == pytest.approx(
        np.mean([np.var(points[team] - BOOKS[team]) for team in ("AWY", "HOM")])
    )
    assert [args[1:] for args in pull_fit] == [(50.0, 0.5, start), (50.0, 0.5, 0.07)]
    assert loaded.tables.lead_pull == pytest.approx(0.007)
    # The pull is handed each lined game's halves: the home team's margin over the first
    # two periods and over the last two, each less half the book's spread.
    assert pull_fit[0][0] is pull_fit[1][0]
    halves, early = pull_fit[0][0], BOX[BOX["period"] <= 2]
    by_half = [frame.groupby(["game_id", "team"])["PTS"].sum() for frame in (early, BOX)]
    first, both = (
        points[(LAST.game_id, "HOM")] - points[(LAST.game_id, "AWY")] for points in by_half
    )
    spread = BOOKS["HOM"] - BOOKS["AWY"]
    assert halves.index.tolist() == [game_id(number) for number in range(GAMES)]
    assert halves.loc[LAST.game_id].to_dict() == {
        "first": first - spread / 2,
        "second": both - first - spread / 2,
    }
    # The home edge is read off pilots of the last lined games at no edge, beside how far
    # the league's home teams outscored its away teams.
    (pilots, gap), by_side = edge_fit[0], HISTORY.teams.groupby("home")["PTS"].mean()
    assert rates["home_edge"] == 0.02 and len(pilots) == 2 and form_pilots is pilots
    drawn = replace(loaded.tables, form_sd=start, lead_pull=start / 10, usage_sd=USAGE_START)
    at_rest = replace(
        build_inputs(loaded, LAST, past_roster(loaded.history, LAST)),
        strength=np.zeros(2),
        tables=drawn,
    )
    again = simulate(at_rest, anchor.PILOT_SIMS, key_rng(SEED, LAST.game_id))
    assert np.array_equal(pilots[1].score, again.score)
    assert gap == pytest.approx(np.log(by_side[True] / by_side[False]) / 2)
    # Usage's spread is read off the same pilots, drawn at its start: each player's points
    # over the simulated games he played, beside every lean drawn for his team there and
    # his points in the game played.
    ((units, usage_at),) = lean_fit
    assert usage_at == USAGE_START and loaded.tables.usage_sd == pytest.approx(0.19)
    assert table["plays"]["usage_sd"] == pytest.approx(0.19)
    last, star = pilots[1], pilots[1].players.index(player_name("HOM", 0))
    on, mates = last.played[:, star], last.side == last.side[star]
    scored = HISTORY.players.set_index(["game_id", "player id"]).at[(LAST.game_id, STAR_ID), "PTS"]
    assert any(
        np.array_equal(value, last.box[on, star, pl.PTS])
        and np.array_equal(leans, last.lean[on][:, mates])
        and seen == scored
        for value, leans, seen in units
    )
    # Every player of both games played and is read; each team's ``other`` slot stands for
    # no one player, so tells nothing.
    assert len(units) == sum(len(pilot.players) - 2 for pilot in pilots)
    # The book weight on those pilots, each beside its closing totals and the points
    # played, away then home.
    (_, _, book, played), points = (
        weight_fit[0],
        HISTORY.teams.set_index(["game_id", "team"]),
    )
    assert rates["book_weight"] == 0.75
    assert book.tolist() == [[BOOKS["AWY"], BOOKS["HOM"]]] * 2
    assert played.tolist() == [
        [
            points.at[(game_id(number), "AWY"), "PTS"],
            points.at[(game_id(number), "HOM"), "PTS"],
        ]
        for number in (GAMES - 2, GAMES - 1)
    ]
    inputs = build_inputs(loaded, LAST, past_roster(loaded.history, LAST))
    assert inputs.strength.tolist() == [-0.02, 0.02]
    assert (simulate(inputs, 50, np.random.default_rng(0)).score.sum(axis=1) > 0).all()
    # Only the events of the games the history holds are read.
    fitted = table["fitted"]
    assert fitted["events"] == GAMES and fitted["through"] == f"{LAST.date:%Y-%m-%d}"
    assert fitted["git_sha"] == "abc1234" and fitted["layout"] == league.TABLE_LAYOUT
    record = pd.read_parquet(weekly.SIM_FITS_PATH)
    assert set(record["league"]) == {"NBA"}
    assert {
        "half_life", "prior", "stale", "home_edge", "book_weight", "spread", "form_spread"
    } <= set(record["setting"])  # fmt: skip


def test_a_refit_is_due_without_a_table_and_each_week_that_brought_games(store):
    monday = pd.Timestamp("2026-11-16")
    assert monday.weekday() == league.REFIT_WEEKDAY
    assert league.held_fit() is None
    assert league.due(store.stat_data, monday) == "no table yet"

    hold(
        layout=league.TABLE_LAYOUT,
        fitted_at="2026-11-15T23:00:00",
        through="2026-11-09",
    )
    assert league.held_fit()["through"] == "2026-11-09"
    assert league.due(store.stat_data, monday) == (
        f"games through {LAST.date:%Y-%m-%d} have come in, its fit read to 2026-11-09"
    )
    hold(
        layout=league.TABLE_LAYOUT,
        fitted_at="2026-11-16T00:00:00",
        through="2026-11-09",
    )
    assert league.due(store.stat_data, monday) is None
    hold(
        layout=league.TABLE_LAYOUT,
        fitted_at="2026-11-15T23:00:00",
        through=f"{LAST.date:%Y-%m-%d}",
    )
    assert league.due(store.stat_data, monday) is None
    hold(
        layout=league.TABLE_LAYOUT - 1,
        fitted_at="2026-11-16T00:00:00",
        through="2026-11-09",
    )
    assert "layout" in league.due(store.stat_data, monday)


def test_a_games_closing_totals_are_each_books_last_quote_before_its_tip(store):
    games = games_of(HISTORY.teams)

    lines = league.closing_lines(games, store.starts)

    assert lines.index.tolist() == [game.game_id for game in games]
    assert lines.loc[LAST.game_id, ["away", "home"]].tolist() == [
        BOOKS["AWY"],
        BOOKS["HOM"],
    ]
    assert lines["home_win"].isna().all()
    # With no stored start, every quote of its date counts: the one made in the game too.
    unknown = store.starts.drop(LAST.game_id)
    untimed = league.closing_lines(games, unknown)
    assert untimed.at[LAST.game_id, "home"] == pytest.approx((BOOKS["HOM"] - 1 + 130) / 2)
    assert untimed.at[game_id(0), "home"] == BOOKS["HOM"]


def test_a_report_takes_the_gamelogs_team_codes_and_player_ids():
    names = pd.Series({7: "Nikola Jokić", 8: "Jalen Brunson"})
    history = SimpleNamespace(names=names)
    report = pd.DataFrame(
        [
            ("NY", "Jalen Brunson", "Out"),
            ("DEN", "Nikola Jokic", "Day-To-Day"),
            ("GS", "A Rookie", "Out"),
        ],
        columns=REPORT_COLUMNS,
    )

    named = league.resolved(history, report)

    assert named["team"].tolist() == ["NYK", "DEN", "GSW"]
    assert named["player id"].tolist()[:2] == [8, 7] and np.isnan(named["player id"].iloc[2])
    assert named["status"].tolist() == report["status"].tolist()


def test_each_games_report_is_the_one_a_run_that_long_before_its_tip_read(store):
    lead = pd.Timedelta(hours=3)
    store.reports[tip(GAMES - 1) - lead] = [("HOM", player_name("HOM", 0), "Day-To-Day")]
    store.reports[tip(GAMES - 1)] = [("HOM", player_name("HOM", 0), "Out")]
    # The feed was down before one game, and another has no stored start.
    store.reports[tip(2) - lead] = []
    starts = store.starts.drop(game_id(3))
    earlier = walk._before(
        HISTORY,
        HISTORY.players["game_date"] < game_date(GAMES - 1) + pd.Timedelta(days=1),
    )

    reports, reported = league.captured_reports(earlier, starts, lead)

    assert reported == [game_id(n) for n in range(GAMES) if n not in (2, 3)]
    assert reports.columns.tolist() == ["game_id", "team", "player id", "status"]
    named = reports.dropna(subset="player id").to_dict("records")
    assert named == [
        {
            "game_id": LAST.game_id,
            "team": "HOM",
            "player id": STAR_ID,
            "status": "Day-To-Day",
        }
    ]
    # A history cut at a date reads no report of a later game.
    cut = walk._before(HISTORY, HISTORY.players["game_date"] < game_date(4))
    _, before = league.captured_reports(cut, starts, lead)
    assert before == [game_id(0), game_id(1)]
    none, nothing = league.captured_reports(cut, starts.iloc[:0], lead)
    assert none.empty and none.columns.tolist() == [
        "game_id",
        "team",
        "player id",
        "status",
    ]
    assert nothing == []


def test_a_history_row_under_underdogs_own_code_for_a_team_names_the_schedules_game():
    night = pd.Timestamp("2026-12-10")
    games = [
        Game("NBA", "clippers", night, 2026, "LAC", "LAL"),
        Game("NBA", "cup", night, 2026, "NYK", "SAS"),
    ]
    teams = ["LA", "LAL", "LAC", "NY", "SA", "NYK"]
    offers = pd.DataFrame({"Date": "2026-12-10", "Team": teams})

    named = named_games(games, offers, BOARD_TEAMS["NBA"])

    assert named.tolist() == ["clippers"] * 3 + ["cup"] * 3


def _parsed(payload: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    log = feed_gamelog()
    return pbp.parse(
        payload or feed_payload(), log[log["GAME_ID"] == FEED_GAME], pbp.team_names(log)
    )


def _refusal(payload: dict | None = None, log: pd.DataFrame | None = None) -> str | None:
    """Why the hand-built game, parsed against ``log``, is refused; None where it is kept."""
    log = feed_gamelog() if log is None else log
    played = log[log["GAME_ID"] == FEED_GAME]
    events, stints = pbp.parse(payload or feed_payload(), played, pbp.team_names(log))
    return pbp.reconcile(events, stints, played)


@pytest.fixture
def leagues(tmp_path, monkeypatch):
    """Both stores land under ``tmp_path``, and a failed step is recorded there too."""
    monkeypatch.setattr(usage, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_links, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    return tmp_path


@pytest.fixture
def site(monkeypatch) -> SimpleNamespace:
    """stats.nba.com stood in: ``answers`` by game, ``asked`` in order. Each request takes a
    second of the clock ``pair_links`` reads its budget off.
    """
    site = SimpleNamespace(answers={}, asked=[], now=0.0)

    def fetch(endpoint_cls, **params):
        assert endpoint_cls is playbyplayv3.PlayByPlayV3
        site.asked.append(params["game_id"])
        site.now += 1.0
        return SimpleNamespace(get_dict=lambda: site.answers[params["game_id"]])

    monkeypatch.setattr(nba_client, "fetch", fetch)
    monkeypatch.setattr(pair_links, "monotonic", lambda: site.now)
    return site


def _loaded(gamelog: pd.DataFrame) -> dict[str, StatsNBA]:
    """Reflect's stats for the NBA: its ``Stats`` with ``gamelog`` loaded."""
    stats = StatsNBA()
    stats.gamelog = gamelog
    return {"NBA": stats}


def test_five_of_each_team_are_on_court_at_every_moment():
    """A regulation period is twelve minutes and an overtime five. Gordon starts the second
    period and is known only by leaving it; Jabari Brown's technical from the bench in it puts
    him on no court; and Porter, who starts the overtime and is known only by leaving it, is
    not put back on by the foul the feed lists after he has gone.
    """
    _, stints = _parsed()

    assert stints.dtypes.astype(str).to_dict() == pbp.STINT_DTYPES
    for (period, team), spells in stints.groupby(["period", "team"]):
        clocks = sorted({*spells["start_left"], *spells["end_left"]}, reverse=True)
        assert (clocks[0], clocks[-1]) == (300.0 if period == 5 else 720.0, 0.0)
        for start, end in pairwise(clocks):
            on = spells[(spells["start_left"] >= start) & (spells["end_left"] <= end)]
            assert len(on) == 5, (period, team, start, end)
    spell = stints.set_index(["player", "period"])[["start_left", "end_left"]]
    assert spell.loc[(GORDON, 2)].tolist() == [720.0, 360.0]
    assert spell.loc[(WATSON, 2)].tolist() == [360.0, 0.0]
    assert spell.loc[(PRITCHARD, 1)].tolist() == [240.0, 0.0]
    assert spell.loc[(KORNET, 1)].tolist() == [30.0, 0.0]
    assert spell.loc[(PORTER, 5)].tolist() == [300.0, 60.0]
    assert (JABARI, 2) not in spell.index


def test_a_game_is_kept_when_it_sums_to_the_gamelog_or_misses_a_stat_by_one():
    """The league corrects a box score after the feed is final: Gordon's rebound may have
    become nobody's, and an assist of Tatum's been added.
    """
    corrected = feed_gamelog()
    corrected.loc[corrected["PLAYER_ID"] == GORDON, "DREB"] = 0
    corrected.loc[corrected["PLAYER_ID"] == TATUM, "AST"] = 2

    assert _refusal() is None
    assert _refusal(log=corrected) is None


def test_a_game_that_misses_a_stat_by_two_is_refused():
    """Two of a player's assists gone is no correction: the parse lost them. A gamelog row of
    someone the feed never shows is held to its stats all the same.
    """
    two_off = feed_gamelog()
    two_off.loc[two_off["PLAYER_ID"] == TATUM, "AST"] = 3
    unseen = pd.concat([feed_gamelog(), feed_log_rows(FEED_GAME, FEED_DAY, {HAWKINS: {"PTS": 2}})])

    assert _refusal(log=two_off) == (
        f"AST of player {TATUM} is 1 in the play-by-play and 3 in the gamelog"
    )
    assert _refusal(log=unseen) == (
        f"PTS of player {HAWKINS} is 0 in the play-by-play and 2 in the gamelog"
    )


def test_update_appends_a_game_and_passes_over_one_the_store_holds(leagues):
    log = feed_gamelog(("0022500590", "2026-01-13"))
    quiet = ("0022500590", quiet_payload("0022500590"))

    assert usage.update("NBA", [quiet], log) == 1
    assert usage.update("NBA", [(FEED_GAME, feed_payload()), quiet], log) == 1
    files = [leagues / "nba" / f"pbp_{name}.parquet" for name in ("events", "stints", "box")]
    written = [path.stat().st_mtime_ns for path in files]
    assert usage.update("NBA", [(FEED_GAME, feed_payload()), quiet], log) == 0

    events, stints = usage.read_store("NBA")
    box = usage.read_box("NBA")
    parsed_events, parsed_stints = _parsed()
    assert events["game_id"].value_counts().to_dict() == {
        FEED_GAME: 61,
        "0022500590": 3,
    }
    pd.testing.assert_frame_equal(
        events[events["game_id"] == FEED_GAME].reset_index(drop=True), parsed_events
    )
    pd.testing.assert_frame_equal(
        stints[stints["game_id"] == FEED_GAME].reset_index(drop=True), parsed_stints
    )
    assert stints.loc[stints["game_id"] == "0022500590", "player"].tolist() == [KORNET]
    pd.testing.assert_frame_equal(
        box[box["game_id"] == FEED_GAME].reset_index(drop=True),
        pbp.box(parsed_events, parsed_stints),
    )
    assert box.loc[box["game_id"] == "0022500590", ["player", "seconds"]].to_numpy().tolist() == [
        [KORNET, 720.0]
    ]
    assert [path.stat().st_mtime_ns for path in files] == written
    assert usage.lacking("NBA", [FEED_GAME, "0022500590", "0022500777"]) == {"0022500777"}
    assert not (leagues / "nba" / "pbp_refused.parquet").exists()


def test_a_refused_game_is_logged_and_tried_again_until_it_has_failed_three_times(leagues, caplog):
    """The gamelog credits Tatum two assists the feed never shows. The store keeps the game it
    could reconcile, asks for the other on two more nights, and then no longer.
    """
    log = feed_gamelog(("0022500590", "2026-01-13"))
    log.loc[log["PLAYER_ID"] == TATUM, "AST"] = 3
    payloads = [
        (FEED_GAME, feed_payload()),
        ("0022500590", quiet_payload("0022500590")),
    ]

    with caplog.at_level(logging.WARNING, logger="log"):
        assert usage.update("NBA", payloads, log) == 1
    assert f"NBA play-by-play of game {FEED_GAME} not stored: AST of player {TATUM}" in caplog.text
    assert set(usage.read_store("NBA")[0]["game_id"]) == {"0022500590"}
    assert usage.lacking("NBA", [FEED_GAME, "0022500590"]) == {FEED_GAME}

    assert usage.update("NBA", payloads, log) == 0
    assert usage.lacking("NBA", [FEED_GAME]) == {FEED_GAME}
    assert usage.update("NBA", payloads, log) == 0
    assert usage.lacking("NBA", [FEED_GAME]) == set()
    refused = pd.read_parquet(leagues / "nba" / "pbp_refused.parquet")
    assert refused["game_id"].tolist() == [FEED_GAME] * usage.MAX_TRIES
    assert refused["reason"].str.startswith("AST of player").all()


def test_one_fetch_feeds_the_links_and_the_simulations_store(leagues, site):
    """The link store already holds the older game and the simulation's holds neither: each
    game is asked for once, the older one's payload goes to the simulation's store alone, and
    a second run asks for nothing.
    """
    older = "0022500590"
    site.answers = {FEED_GAME: feed_payload(), older: quiet_payload(older)}
    stats = _loaded(feed_gamelog((older, "2026-01-13")))
    path = leagues / "nba" / "pair_links.parquet"
    path.parent.mkdir()
    pair_links._store_rows(older, "2026-01-13", []).to_parquet(path)

    assert pair_links.update(stats) == 1
    assert pair_links.update(stats) == 0

    assert site.asked == [FEED_GAME, older]
    links = pd.read_parquet(path)
    assert links["game_id"].value_counts().to_dict() == {FEED_GAME: 6, older: 1}
    passes = links[links["game_id"] == FEED_GAME]
    assert set(zip(passes["one"], passes["two"], passes["links"], strict=True)) == {
        (str(JAYLEN), str(TATUM), 1.0),
        (str(JOKIC), str(BRAUN), 1.0),
        (str(PORZINGIS), str(JABARI), 1.0),
        (str(MURRAY), str(JOKIC), 1.0),
        (str(TATUM), str(PORZINGIS), 1.0),
        (str(WHITE), str(JABARI), 1.0),
    }
    events, _ = usage.read_store("NBA")
    assert events["game_id"].value_counts().to_dict() == {FEED_GAME: 61, older: 3}
    assert set(usage.read_box("NBA")["game_id"]) == {FEED_GAME, older}


def test_a_failure_in_the_simulations_store_costs_the_links_nothing(leagues, site, monkeypatch):
    """The links are written first, and the store's step runs behind the simulation's
    bulkhead: its failure is recorded for the health check and the night goes on.
    """

    def update(league, payloads, gamelog):
        raise KeyError("clock")

    monkeypatch.setattr(usage, "update", update)
    site.answers = {FEED_GAME: feed_payload()}
    log = feed_gamelog()

    assert pair_links.update(_loaded(log[log["GAME_ID"] == FEED_GAME])) == 1

    assert len(pd.read_parquet(leagues / "nba" / "pair_links.parquet")) == 6
    failed = failures.recorded()
    assert failed[["league", "step", "kind"]].to_numpy().tolist() == [["NBA", "update", "KeyError"]]


@pytest.fixture
def saved(tmp_path, leagues, monkeypatch):
    """A directory holding the hand-built game's payload as the raw fixture stores one, and a
    gamelog that lists an older game with no file there.
    """
    directory = tmp_path / "pbp_v3"
    directory.mkdir()
    (directory / f"{FEED_GAME}.json.gz").write_bytes(
        gzip.compress(json.dumps(feed_payload()).encode())
    )
    log = feed_gamelog(("0022500590", "2026-01-13"))
    monkeypatch.setattr(backfill_play_by_play, "read_gamelog", lambda league: {"gamelog": log})
    return directory


def test_the_backfill_reads_saved_payloads_and_asks_the_network_for_nothing(saved, site):
    result = CliRunner().invoke(backfill_play_by_play.main, ["--from-files", str(saved)])

    assert result.exit_code == 0, result.output
    assert "games stored: 1 of 1 read" in result.output
    assert site.asked == []
    assert set(usage.read_store("NBA")[0]["game_id"]) == {FEED_GAME}
    assert not (saved.parent / "nba" / "pair_links.parquet").exists()
