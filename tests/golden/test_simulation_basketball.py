"""The basketball simulation: its engine on a made-up matchup, its history and inputs, and
its play-by-play store."""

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

from sportstradamus.scripts import backfill_play_by_play
from sportstradamus.simulation import anchor, failures, play_store
from sportstradamus.simulation.basketball import fit, pbp, usage
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.history import (
    PLAYER_RATES,
    TEAM_RATES,
    baselines,
    load_history,
    past_roster,
)
from sportstradamus.simulation.basketball.inputs import (
    League,
    build_inputs,
)
from sportstradamus.simulation.basketball.tables import compile_tables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import simulate_game
from sportstradamus.stats import StatsNBA, StatsWNBA, nba_client, pair_links
from tests.golden.basketball_world import (
    BRAUN,
    COPPER,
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
WNBA_GAME = "1022600300"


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


def test_five_of_each_team_are_on_the_court_for_every_second_of_a_game(inputs, draws):
    """The NBA plays four quarters of twelve minutes and the WNBA four of ten, and both an
    overtime of five.
    """
    wnba = replace(inputs, league="WNBA", rules=pl.RULES["WNBA"])
    played = {"NBA": draws, "WNBA": simulate(wnba, N_SIMS, np.random.default_rng(7))}

    for (code, games), regulation in zip(played.items(), (48 * 60, 40 * 60), strict=True):
        court = _teams(games.box, pl.SEC)
        extra = court[:, 0] // pl.ON_COURT - regulation

        assert np.array_equal(court[:, 0], court[:, 1]), code
        assert (court[:, 0] % pl.ON_COURT == 0).all()
        # A game runs to the end of regulation, then by whole overtimes.
        assert extra.min() == 0 and (extra % (5 * 60) == 0).all(), code
        assert (games.box[..., pl.SEC] <= court[:, :1] // pl.ON_COURT).all()
        assert np.array_equal(games.played, games.box[..., pl.SEC] > 0)


def test_no_game_ends_level_and_only_a_level_one_plays_on(inputs, draws):
    assert (draws.score[:, 0] != draws.score[:, 1]).all()
    # A team that cannot score leaves the other ahead at the end of regulation, every time.
    make = inputs.make.copy()
    make[HOME] = 0.0
    scoreless = replace(inputs, make=make, free_throw=np.where(inputs.team == 1, 0.0, 0.78))

    one_sided = simulate(scoreless, N_SIMS, np.random.default_rng(7))

    assert not one_sided.score[:, 1].any()
    assert (_teams(one_sided.box, pl.SEC) == RULES.regulation_seconds * pl.ON_COURT).all()


def test_each_team_opens_one_quarter_per_half(inputs):
    one_play = replace(
        _with_table(
            inputs, seconds=np.ones_like(inputs.tables.seconds), and_one=np.zeros(2), technical=0.0
        ),
        rules=replace(RULES, period_seconds=1, overtime_seconds=1),
        turnover=np.zeros_like(inputs.turnover),
        trip=np.zeros_like(inputs.trip),
        three=np.zeros_like(inputs.three),
        make=np.ones_like(inputs.make),
    )

    games = simulate(one_play, 20, np.random.default_rng(7))

    assert (games.first_score == 2).all()
    assert (games.score.sum(axis=1) == 10).all()


def test_a_free_throw_trip_can_only_be_rebounded_after_the_last_attempt(inputs):
    one_trip = replace(
        _with_table(
            inputs,
            seconds=np.ones_like(inputs.tables.seconds),
            three_shots=0.0,
            technical=0.0,
            team_board=np.zeros(2),
        ),
        rules=replace(RULES, period_seconds=1, first_periods=1, overtime_seconds=1),
        turnover=np.zeros_like(inputs.turnover),
        trip=np.ones_like(inputs.trip),
        free_throw=np.full_like(inputs.free_throw, 0.5),
    )

    games = simulate(one_trip, 2, np.random.default_rng(6))

    # These first trips go miss–make and make–miss, respectively.
    first = games.first_box
    assert (first[..., pl.FTA].sum(axis=1) == 2).all()
    assert (first[..., pl.FTM].sum(axis=1) == 1).all()
    assert (first[..., [pl.OREB, pl.DREB]].sum(axis=(1, 2)) == [0, 1]).all()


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


def test_unlisted_players_fill_a_short_rotation_without_fielding_inactive_players(inputs):
    chance = inputs.play_chance.copy()
    chance[: TEAM_SIZE - pl.ON_COURT + 1] = 0.0
    short = replace(inputs, play_chance=chance, promoted_chance=chance)

    games = simulate(short, N_SIMS, np.random.default_rng(7))

    assert not games.box[:, chance == 0].any()
    assert not games.played[:, chance == 0].any()
    assert np.array_equal(_teams(games.box, pl.SEC)[:, 0], _teams(games.box, pl.SEC)[:, 1])
    assert np.array_equal(_teams(games.box, pl.PTS), games.score)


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
        name: np.full(pl.TIERS, level)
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
    assert tables.bench.shape == (len(fit.BENCH_MARGINS) + 1, pl.TIERS)
    assert tables.charge == pytest.approx(0.5)


BOX, LOG = season()
HISTORY = load_history(BOX, LOG, "NBA")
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


def test_a_players_tier_is_his_part_of_a_game_whatever_its_length():
    """The tiers' cuts are minutes of an NBA game; a WNBA game's are as large a part of its
    forty.
    """
    nba, wnba = HISTORY.players, load_history(BOX, LOG, "WNBA").players

    assert pl.RULES["NBA"].tier_seconds == (300, 720, 1200, 1680, 2040)
    assert wnba["regulation seconds"].to_numpy() == pytest.approx(
        nba["regulation seconds"].to_numpy() * 40 / 48
    )
    assert wnba["tier"].tolist() == nba["tier"].tolist()
    assert nba["tier"].nunique() > 3


def test_a_game_the_gamelog_lists_one_team_of_is_held_with_both():
    """The WNBA's gamelog lacks Phoenix's rows of a hundred games the store holds whole: the
    missing team's side of the game is the other's, turned round.
    """
    missing = (LOG["GAME_ID"] == game_id(0)) & (LOG["TEAM_ABBREVIATION"] == "AWY")

    holed = load_history(BOX, LOG[~missing], "NBA")

    pd.testing.assert_frame_equal(holed.teams, HISTORY.teams)
    pd.testing.assert_frame_equal(holed.players, HISTORY.players)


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


def _parsed(payload: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    log = feed_gamelog()
    return pbp.parse(
        payload or feed_payload(), log[log["GAME_ID"] == FEED_GAME], pbp.team_names(log), "NBA"
    )


def _refusal(payload: dict | None = None, log: pd.DataFrame | None = None) -> str | None:
    """Why the hand-built game, parsed against ``log``, is refused; None where it is kept."""
    log = feed_gamelog() if log is None else log
    played = log[log["GAME_ID"] == FEED_GAME]
    events, stints = pbp.parse(payload or feed_payload(), played, pbp.team_names(log), "NBA")
    return pbp.reconcile(events, stints, played)


@pytest.fixture
def leagues(tmp_path, monkeypatch):
    """Both stores land under ``tmp_path``, and a failed step is recorded there too."""
    monkeypatch.setattr(usage, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(play_store, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_links, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    return tmp_path


@pytest.fixture
def site(monkeypatch) -> SimpleNamespace:
    """stats.nba.com and stats.wnba.com stood in: ``answers`` by game, ``asked`` and the
    ``hosts`` asked in order. Each request takes a second of the clock ``pair_links`` reads its
    budget off.
    """
    site = SimpleNamespace(answers={}, asked=[], hosts=[], now=0.0)

    def fetch(endpoint_cls, host, **params):
        assert endpoint_cls is playbyplayv3.PlayByPlayV3
        site.asked.append(params["game_id"])
        site.hosts.append(host)
        site.now += 1.0
        return SimpleNamespace(get_dict=lambda: site.answers[params["game_id"]])

    monkeypatch.setattr(nba_client, "fetch", fetch)
    monkeypatch.setattr(pair_links, "monotonic", lambda: site.now)
    return site


def _loaded(gamelog: pd.DataFrame, stats_cls: type[StatsNBA] = StatsNBA) -> dict[str, StatsNBA]:
    """Reflect's stats for one league: its ``Stats`` with ``gamelog`` loaded."""
    stats = stats_cls()
    stats.gamelog = gamelog
    return {stats.league: stats}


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


def test_a_player_the_feed_has_since_renamed_is_found_by_the_name_her_old_games_keep():
    """The feed and the gamelog now spell Jokic "Jokic-Novak" everywhere but in this game's
    text, which still credits "Jokic" with his assist.
    """
    payload, renamed = feed_payload(), feed_gamelog()
    for action in payload["game"]["actions"]:
        if action["personId"] == JOKIC:
            action["playerName"] = "Jokić-Novak"
    renamed.loc[renamed["PLAYER_ID"] == JOKIC, "PLAYER_NAME"] = "Nikola Jokic-Novak"

    assert _refusal(payload, renamed) is None


def test_a_teammate_the_gamelog_lacks_is_found_by_the_feeds_spelling_with_an_initial():
    """The WNBA's gamelog lacks some players altogether. The text tells such a one from a
    teammate of her last name by an initial, as the feed's own ``playerNameI`` spells her.
    """
    payload, unlisted = feed_payload(), feed_gamelog()
    for action in payload["game"]["actions"]:
        action["description"] = action["description"].replace("(Murray 1 AST)", "(J. Murray 1 AST)")
    unlisted = unlisted[unlisted["PLAYER_ID"] != MURRAY]

    assert _refusal(payload, unlisted) is None
    events, _ = pbp.parse(
        payload, unlisted[unlisted["GAME_ID"] == FEED_GAME], pbp.team_names(unlisted), "NBA"
    )
    assert (events["second"] == MURRAY).sum() == 1


def test_a_wnba_game_is_stored_by_its_own_quarters_under_the_gamelogs_code(leagues):
    """A WNBA quarter is ten minutes, and its feed's PHO is the gamelog's PHX."""
    log = feed_log_rows(WNBA_GAME, "2026-09-01", {COPPER: {}})

    assert usage.update("WNBA", [(WNBA_GAME, quiet_payload(WNBA_GAME, COPPER))], log) == 1

    box = usage.read_box("WNBA")
    assert box[["team", "player", "seconds"]].to_numpy().tolist() == [["PHX", COPPER, 600.0]]
    assert usage.read_box("NBA").empty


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
    assert play_store.lacking("NBA", [FEED_GAME, "0022500590", "0022500777"]) == {"0022500777"}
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
    assert play_store.lacking("NBA", [FEED_GAME, "0022500590"]) == {FEED_GAME}

    assert usage.update("NBA", payloads, log) == 0
    assert play_store.lacking("NBA", [FEED_GAME]) == {FEED_GAME}
    assert usage.update("NBA", payloads, log) == 0
    assert play_store.lacking("NBA", [FEED_GAME]) == set()
    refused = pd.read_parquet(leagues / "nba" / "pbp_refused.parquet")
    assert refused["game_id"].tolist() == [FEED_GAME] * play_store.MAX_TRIES
    assert refused["reason"].str.startswith("AST of player").all()
    scores = pd.read_parquet(leagues / "nba" / "pbp_refused_scores.parquet")
    assert scores["game_id"].unique().tolist() == [FEED_GAME]
    assert scores["period"].tolist() == [1, 2, 5]
    assert scores.loc[scores["period"].eq(2), ["away_score", "home_score"]].values.tolist() == [
        [6, 9]
    ]


def _linkless(game_id: str, day: str) -> pd.DataFrame:
    """The link store's one blank row for a game it read and found no pair in."""
    row = {"game_id": [game_id], "date": [day], "one": [pd.NA], "two": [pd.NA]}
    return pd.DataFrame(row, dtype="string").assign(links=0.0)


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
    _linkless(older, "2026-01-13").to_parquet(path)

    assert pair_links.update(stats) == 1
    assert pair_links.update(stats) == 0

    assert site.asked == [FEED_GAME, older]
    assert site.hosts == [nba_client.NBA_HOST] * 2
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


def test_a_wnba_game_of_last_night_is_fetched_off_its_own_host_for_the_store_alone(leagues, site):
    """No table reads a WNBA link, so the night's fetch is the simulation's store's alone: the
    game lands there, no link file is written, and a second run asks for nothing.
    """
    site.answers = {WNBA_GAME: quiet_payload(WNBA_GAME, COPPER)}
    stats = _loaded(feed_log_rows(WNBA_GAME, "2026-09-01", {COPPER: {}}), StatsWNBA)

    assert pair_links.update(stats) == 0
    assert pair_links.update(stats) == 0

    assert site.asked == [WNBA_GAME] and site.hosts == [nba_client.WNBA_HOST]
    assert set(usage.read_box("WNBA")["game_id"]) == {WNBA_GAME}
    assert not (leagues / "wnba" / "pair_links.parquet").exists()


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
    """A directory holding the hand-built game's payload and a WNBA game's as the raw fixture
    stores one, and an NBA gamelog that lists an older game with no file there.
    """
    directory = tmp_path / "pbp_v3"
    directory.mkdir()
    payloads = {FEED_GAME: feed_payload(), WNBA_GAME: quiet_payload(WNBA_GAME, COPPER)}
    for game, payload in payloads.items():
        (directory / f"{game}.json.gz").write_bytes(gzip.compress(json.dumps(payload).encode()))
    logs = {
        "nba": feed_gamelog(("0022500590", "2026-01-13")),
        "wnba": feed_log_rows(WNBA_GAME, "2026-09-01", {COPPER: {}}),
    }
    monkeypatch.setattr(
        backfill_play_by_play, "read_gamelog", lambda league: {"gamelog": logs[league]}
    )
    return directory


def test_the_backfill_reads_saved_payloads_and_asks_the_network_for_nothing(saved, site):
    """Each league's store is filled from its own gamelog's games, the NBA's unless told."""
    for chosen, code, game in (([], "NBA", FEED_GAME), (["--league", "WNBA"], "WNBA", WNBA_GAME)):
        result = CliRunner().invoke(
            backfill_play_by_play.main, [*chosen, "--from-files", str(saved)]
        )

        assert result.exit_code == 0, result.output
        assert "games stored: 1 of 1 read" in result.output
        assert set(usage.read_store(code)[0]["game_id"]) == {game}
    assert site.asked == []
    assert not (saved.parent / "nba" / "pair_links.parquet").exists()
