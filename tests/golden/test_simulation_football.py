"""The football simulation: its engine on a fitted matchup, its history and inputs off made-up
play-by-play, its period store and weekly table, and the weather's pull."""

import json
from dataclasses import replace
from types import SimpleNamespace

import nflreadpy as nflr
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.special import expit, logit

from sportstradamus.collectors.weather_capture import CAPTURE_DTYPES
from sportstradamus.helpers import key_rng
from sportstradamus.helpers.io import write_capture_parquet
from sportstradamus.helpers.text import BOARD_TEAMS
from sportstradamus.simulation import anchor, gates, validate, weekly
from sportstradamus.simulation import inputs as run_inputs
from sportstradamus.simulation.football import (
    engine,
    fit,
    fit_plays,
    league,
    live,
    plays,
    pregame,
    usage,
    walk,
    weather,
)
from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import (
    SHARED,
    TIERS,
    baselines,
    load_history,
    past_roster,
)
from sportstradamus.simulation.football.inputs import (
    SHARES,
    FootballInputs,
    League,
    build_inputs,
)
from sportstradamus.simulation.football.priors import fit_pulls
from sportstradamus.simulation.football.tables import compile_tables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import SEED, simulate_game
from sportstradamus.stats import nfl, weather_features
from sportstradamus.stats.weather_features import WEATHER_COLUMNS
from tests.golden.simulation_plays import (
    UNLISTED,
    game_date,
    gamelog,
    gsis_ids,
    in_season,
    snap_counts,
    synthetic_pbp,
)

N_SIMS = 400
# Each team: two quarterbacks, a back, a receiver, a tight end and its ``other`` slot.
POSITIONS = ("QB", "QB", "RB", "WR", "TE", "RB")
STARTER, BACKUP, BACK, CATCHER = 0, 1, 2, 3


@pytest.fixture(scope="module")
def fitted():
    return fit.fit(synthetic_pbp(), gamelog().set_index("player id")["position"])


@pytest.fixture(scope="module")
def inputs(fitted):
    n = 2 * len(POSITIONS)
    ones = np.ones(n + 1)
    sink = np.zeros(1)
    return FootballInputs(
        tables=compile_tables(fitted),
        teams=("AWY", "HOM"),
        players=tuple(f"{side}{slot}" for side in "AH" for slot in range(len(POSITIONS))),
        team=np.append(np.repeat([0, 1], len(POSITIONS)), 0),
        receiver_group=np.append(np.tile([sit.RECEIVER_GROUP.get(p, 0) for p in POSITIONS], 2), 0),
        rusher_group=np.append(np.tile([sit.RUSHER_GROUP.get(p, 0) for p in POSITIONS], 2), 0),
        play_chance=ones,
        promoted_chance=ones,
        ahead=np.zeros((n + 1, n + 1), dtype=bool),
        quarterbacks=((0, 1), (6, 7)),
        target_share=np.concatenate([np.tile([0, 0, 0.15, 0.5, 0.25, 0.1], 2), sink]),
        red_zone_target_share=np.concatenate([np.tile([0, 0, 0.15, 0.4, 0.35, 0.1], 2), sink]),
        carry_share=np.concatenate([np.tile([0.1, 0.1, 0.6, 0.05, 0, 0.15], 2), sink]),
        red_zone_carry_share=np.concatenate([np.tile([0.15, 0.15, 0.6, 0, 0, 0.1], 2), sink]),
        depth_scale=ones,
        catch_odds=ones,
        after_catch_scale=ones,
        rush_scale=ones,
        completion_odds=ones,
        sack_rate=ones,
        scramble_rate=ones,
        interception_rate=ones,
        pass_odds=np.ones(2),
        pace=np.ones(2),
        completion_odds_allowed=np.ones(2),
        pass_scale_allowed=np.ones(2),
        rush_scale_allowed=np.ones(2),
        sack_rate_forced=np.ones(2),
        interception_rate_forced=np.ones(2),
        usage_focus=dict.fromkeys(SHARES, 20.0),
        form_sd=0.12,
        pass_lean_sd=pregame.PASS_LEAN_START,
        same_position=dict.fromkeys(SHARES, 3.0),
        strength=np.zeros(2),
        playoff=False,
    )


@pytest.fixture(scope="module")
def draws(inputs):
    return simulate(inputs, N_SIMS, np.random.default_rng(7))


def _simulate_scripted_scoring(monkeypatch, inputs, script):
    step = 0

    def resolve(snap, rows):
        nonlocal step
        scoring_play, _, _ = script[step]
        if scoring_play == "touchdown":
            snap.gain[rows] = snap.to_goal[rows]
        if scoring_play == "field goal":
            snap.kick_good[rows] = True
        step += 1

    def place_kickoff(_inputs, uniform):
        yards = script[step - 1][2] if step else 65
        return np.full(len(uniform), yards)

    def expire(_inputs, live, _snap, _ended, _margin, _clock):
        live.seconds[:] = script[step - 1][1]

    monkeypatch.setattr(engine, "_calls", lambda snap, *_: np.full(len(snap.game), sit.RUN))
    monkeypatch.setattr(engine, "RESOLVERS", ((sit.RUN, resolve),))
    monkeypatch.setattr(engine, "_kickoff", place_kickoff)
    monkeypatch.setattr(engine, "_run_clock", expire)
    tables = replace(
        inputs.tables,
        penalty_rate=0.0,
        extra_point=1.0,
        two_point_rate=np.zeros_like(inputs.tables.two_point_rate),
    )
    return simulate(replace(inputs, tables=tables), 1, np.random.default_rng(7))


def test_a_touchdown_at_the_horn_allows_a_halftime_try_and_skips_the_unneeded_final_try(
    monkeypatch, inputs
):
    halftime = _simulate_scripted_scoring(monkeypatch, inputs, [("touchdown", 0, 0), (None, 0, 65)])
    final = _simulate_scripted_scoring(monkeypatch, inputs, [(None, 0, 65), ("touchdown", 0, 0)])
    assert sorted(halftime.first_score[0]) == sorted(halftime.score[0]) == [0, 7]
    assert final.first_score[0].tolist() == [0, 0]
    assert sorted(final.score[0]) == [0, 6]


def test_playoff_overtime_continues_the_reply_and_a_winning_score_prevents_a_kickoff(
    monkeypatch, inputs
):
    script = [
        (None, 0, 65),
        (None, 0, 65),
        ("field goal", 1, 65),
        (None, 0, 65),
        ("touchdown", 1, 0),
    ]
    regular = _simulate_scripted_scoring(monkeypatch, inputs, script)
    playoff = _simulate_scripted_scoring(monkeypatch, replace(inputs, playoff=True), script)
    assert sorted(regular.score[0]) == [0, 3]
    assert sorted(playoff.score[0]) == [3, 6]


def test_a_starter_is_relieved_at_his_last_dropback_and_a_trick_play_relieves_nobody():
    # The away starter gives way after his third dropback, a scramble, a teammate's one
    # throw before it; the home starter is back after his teammate's. One such game at each
    # margin the table cuts by, all in the first half.
    game = pd.DataFrame(
        {
            "posteam": ["AWY"] * 6 + ["HOM"] * 3,
            "passer_player_id": ["a", "a", "b", None, "c", "c", "x", "y", "x"],
            "rusher_player_id": [None, None, None, "a", None, None, None, None, None],
            "clock": 0,
        }
    )
    dropbacks = pd.concat(
        [
            game.assign(game_id=f"g{margin}", score_differential=margin)
            for margin in (-20, -10, 0, 10, 20)
        ],
        ignore_index=True,
    )

    table = fit_plays.relief_table(dropbacks)

    # One of the five dropbacks a game's two starters took; the later stages, with no
    # dropback of their own, read the first half's rate.
    assert table.shape == (3, 5)
    assert table == pytest.approx(1 / 5)


def _team_totals(draws, stat):
    """(simulations, 2) sum of one stat over each team's players."""
    column = draws.box[:, :, plays.STATS.index(stat)].astype(int)
    half = len(POSITIONS)
    return np.column_stack([column[:, :half].sum(axis=1), column[:, half:].sum(axis=1)])


def test_the_books_balance_in_every_simulated_game(draws):
    for thrown, received in (
        ("passing yards", "receiving yards"),
        ("completions", "receptions"),
        ("passing tds", "receiving tds"),
    ):
        assert np.array_equal(_team_totals(draws, thrown), _team_totals(draws, received))
    assert (_team_totals(draws, "targets") <= _team_totals(draws, "attempts")).all()
    touchdowns = _team_totals(draws, "rushing tds") + _team_totals(draws, "receiving tds")
    assert (draws.score >= 6 * touchdowns).all()


def test_one_seed_gives_one_set_of_simulated_games(inputs, draws):
    again = simulate(inputs, N_SIMS, np.random.default_rng(7))
    other = simulate(inputs, N_SIMS, np.random.default_rng(8))

    assert np.array_equal(again.box, draws.box) and np.array_equal(again.score, draws.score)
    assert not np.array_equal(other.score, draws.score)


def test_a_stronger_offense_scores_more_on_the_same_seed(inputs, draws):
    stronger = simulate(
        replace(inputs, strength=np.array([0.0, 0.4])), N_SIMS, np.random.default_rng(7)
    )

    assert stronger.score[:, 1].mean() > draws.score[:, 1].mean() + 1


def test_a_player_who_sits_has_no_stats_and_the_backup_takes_his_snaps(inputs):
    chance = inputs.play_chance.copy()
    chance[[STARTER, BACK]] = 0.0

    sat = simulate(replace(inputs, play_chance=chance), N_SIMS, np.random.default_rng(7))

    assert not sat.box[:, [STARTER, BACK]].any()
    assert not sat.played[:, [STARTER, BACK]].any()
    assert sat.played[:, BACKUP].all()
    assert (sat.box[:, BACKUP, plays.ATTEMPTS] > 0).all()


def test_only_the_regular_season_ends_level(inputs, draws):
    playoff = simulate(replace(inputs, playoff=True), N_SIMS, np.random.default_rng(7))

    assert (playoff.score[:, 0] != playoff.score[:, 1]).all()
    assert draws.box.dtype == np.int16


# The last made-up game: each team's first quarterback has sat for the two before it.
FORTIETH = Game("NFL", "g39", game_date(39), 2026, "AWY", "HOM")


@pytest.fixture(scope="module")
def pbp():
    return synthetic_pbp()


@pytest.fixture(scope="module")
def stored(pbp):
    return usage.summarize(pbp)


@pytest.fixture(scope="module")
def took_field(pbp):
    return usage.fielded(snap_counts(pbp), gsis_ids())


@pytest.fixture(scope="module")
def history(stored, took_field):
    return load_history(*stored, took_field, gamelog())


def test_every_catch_is_credited_to_its_passer_and_its_receiver(pbp, stored):
    players, _ = stored
    by_team = players.groupby(["game_id", "team"])[
        ["completions", "receptions", "passing yards", "receiving yards"]
    ].sum()

    assert (by_team["completions"] == by_team["receptions"]).all()
    assert (by_team["passing yards"] == by_team["receiving yards"]).all()
    assert by_team["completions"].sum() == (pbp["complete_pass"] == 1).sum()


def test_history_keeps_an_unlisted_players_touches_in_his_teams_totals(stored, history):
    players, _ = stored
    by_team = history.players.groupby(["game_id", "team"])

    assert not history.players["player id"].str.endswith(UNLISTED).any()
    assert by_team["team targets"].first().sum() == players["targets"].sum()
    assert (by_team["team targets"].first() >= by_team["targets"].sum()).all()


def test_the_seasons_games_are_the_schedules_rows_played_or_not():
    schedule = pd.DataFrame(
        {
            "game_id": ["2026_13_KC_BUF", "2026_19_LA_SEA"],
            "season": [2026, 2026],
            "game_type": ["REG", "WC"],
            "gameday": ["2026-12-06", "2027-01-16"],
            # A playoff game is listed before its hour is set.
            "gametime": ["13:00", None],
            "away_team": ["KC", "LAR"],
            "home_team": ["BUF", "SEA"],
        }
    )
    kickoff = pd.Timestamp("2026-12-06 18:00")

    assert live.games(SimpleNamespace(schedule=schedule)) == [
        Game(
            "NFL", "2026_13_KC_BUF", pd.Timestamp("2026-12-06"), 2026, "KC", "BUF", False, kickoff
        ),
        Game("NFL", "2026_19_LA_SEA", pd.Timestamp("2027-01-16"), 2026, "LAR", "SEA", True),
    ]


def test_a_schedule_the_fetch_failed_on_lists_no_game(monkeypatch):
    def unreachable(seasons):
        raise ConnectionError("Failed to download https://github.com/nflverse/nflverse-data")

    monkeypatch.setattr(nfl.nflr, "load_schedules", unreachable)

    assert live.games(nfl.StatsNFL()) == []


def test_a_league_as_of_a_day_holds_the_games_before_it_alone(history):
    league = League(history, object(), {})

    then = live.as_of(league, game_date(38))

    assert then.history.players["game_date"].max() == game_date(37)
    assert then.history.teams["game_date"].max() == game_date(37)
    assert then.tables is league.tables and then.rates is league.rates
    assert then.history.names is league.history.names
    # The league it was cut from keeps every game.
    assert league.history.teams["game_date"].max() == FORTIETH.date


# A run the day before the fortieth game, and how often a listed player then plays.
RUN = FORTIETH.date - pd.Timedelta(hours=6)
PLAY_SHARE = {
    "listed": {"Questionable": 0.7, "Doubtful": 0.02},
    "unlisted": [0.9, 0.3, 0.1, 0.05, 0.02],
    "last_game": [0.9] * TIERS,
    "away": [[share] * TIERS for share in (0.3, 0.1, 0.05, 0.02)],
    "promoted": {
        "unlisted": [0.95, 0.6, 0.5, 0.3, 0.2],
        "last_game": [0.95] * TIERS,
        "away": [[share] * TIERS for share in (0.6, 0.5, 0.3, 0.2)],
    },
}
WEATHER_PULLS = {"level": 0.01, "gale": -0.02, "wet": -0.1, "frost": -0.3}


@pytest.fixture(scope="module")
def fitted_league(fitted, history):
    found = baselines(history)
    pulls = fit_pulls(history, found, since=game_date(10))
    rates = (
        found
        | pulls
        | {
            "home_edge": 0.05,
            "form_sd": pregame.FORM_START,
            "pass_lean_sd": pregame.PASS_LEAN_START,
        }
    )
    return League(history, compile_tables(fitted), rates)


@pytest.fixture
def captures(tmp_path, monkeypatch, fitted_league):
    """Three captured reports, the middle one the newest a run at ``RUN`` reads."""
    monkeypatch.setattr(run_inputs, "INJURY_CAPTURE_DIR", tmp_path)
    # The report's own code for the away team.
    monkeypatch.setitem(BOARD_TEAMS["NFL"], "AWAY", "AWY")
    for hours, rows in (
        (-30, [("AWAY", "AWY TE", "Out")]),
        (
            -2,
            [
                ("AWAY", "Awy Wr Jr.", "Out"),
                ("HOM", "AWY RB", "Out"),
                ("HOM", "HOM TE", "Doubtful"),
            ],
        ),
        (3, [("AWAY", "AWY RB", "Out")]),
    ):
        report = pd.DataFrame(rows, columns=["team", "name", "status"])
        write_capture_parquet(report, tmp_path / "NFL", RUN + pd.Timedelta(hours=hours))
    monkeypatch.setattr(weather_features, "WEATHER_CAPTURE_DIR", tmp_path / "weather")
    # A storm the run could read, then a fair day forecast only after it.
    for hours, wind, rain in ((-30, 4.0, 0.0), (-2, 21.0, 2.5), (3, 4.0, 0.0)):
        polled_at = RUN + pd.Timedelta(hours=hours)
        hour = pd.DataFrame(
            {
                "polled_at": polled_at,
                "game_id": FORTIETH.game_id,
                "roof": "open",
                "kickoff": FORTIETH.date + pd.Timedelta(hours=18),
                "wind_speed_10m": wind,
                "temperature_2m": 50.0,
                "precipitation": rain,
                "snowfall": 0.0,
            },
            index=[0],
        )
        typed = hour.reindex(columns=list(CAPTURE_DTYPES)).astype(CAPTURE_DTYPES)
        write_capture_parquet(typed, tmp_path / "weather" / "NFL", polled_at)
    table = fitted_league.rates | {"play_share": PLAY_SHARE, "weather": WEATHER_PULLS}
    return League(fitted_league.history, fitted_league.tables, table)


@pytest.mark.slow
def test_live_inputs_seat_each_player_by_the_report_of_his_own_team_as_of_the_run(captures):
    built = live.inputs(captures, FORTIETH, RUN)
    chance = dict(zip(built.players, built.play_chance, strict=False))

    # The receiver is out under the report's code for his team and its spelling of his name.
    assert chance["AWY WR"] == 0
    # The back is named by the other team's report alone, and by his own only after the run.
    assert chance["AWY RB"] == 0.9
    assert chance["AWY TE"] == 0.9
    assert chance["HOM TE"] == PLAY_SHARE["listed"]["Doubtful"]
    assert built.players[built.quarterbacks[0][0]] == "AWY QB2"


GAMES = 12
LAST = Game("NFL", f"g{GAMES - 1}", game_date(GAMES - 1), 2026, "AWY", "HOM")
REPORT_TYPES = {
    "season": pl.Int32,
    "week": pl.Int32,
    "team": pl.String,
    "gsis_id": pl.String,
    "report_status": pl.String,
}


# Every made-up game's stored forecast: fair in the open air, but for a storm every fourth
# game. The seasons are the same plays a year apart, so the storms fall on other games.
STORMS = [game % 4 == 1 for game in range(GAMES)] + [game % 4 == 2 for game in range(GAMES)]
FORECASTS = pd.DataFrame(
    {
        "weather wind": np.where(STORMS, 22.0, 6.0),
        "weather precip": np.where(STORMS, 3.0, 0.0),
        "weather temp": 50.0,
        "weather snow": 0.0,
        "weather lead": 1.0,
        "weather indoor": 0.0,
        "weather retractable": 0.0,
    },
    index=[f"g{game}{season}" for season in ("", "-2025") for game in range(GAMES)],
).reindex(columns=list(WEATHER_COLUMNS["NFL"]))


def reported(monkeypatch, rows: list[tuple]) -> None:
    """Have nflverse answer with these injury report rows, in ``REPORT_TYPES``' order."""
    reports = pl.DataFrame(rows, schema=REPORT_TYPES, orient="row").with_columns(
        full_name=pl.lit("a column no reader asks for")
    )
    monkeypatch.setattr(
        nflr, "load_injuries", lambda seasons: reports.filter(pl.col("season").is_in(seasons))
    )


@pytest.fixture
def nflverse(tmp_path, monkeypatch):
    """Made-up seasons and closing lines, every file kept on ``tmp_path``.

    Returns:
        The seasons whose play-by-play was asked for, in order.
    """
    asked = []

    def load_pbp(season):
        asked.append(season)
        return pl.from_pandas(in_season(synthetic_pbp(games=GAMES), season))

    schedule = pl.DataFrame(
        {
            "game_id": [f"g{game}{season}" for season in ("", "-2025") for game in range(GAMES)],
            "spread_line": 3.0,
            "total_line": 45.0,
            "away_moneyline": 140.0,
            "home_moneyline": -160.0,
        }
    )

    def load_snap_counts(seasons):
        (season,) = seasons
        return pl.from_pandas(snap_counts(in_season(synthetic_pbp(games=GAMES), season)))

    ids = gsis_ids()
    players = pl.DataFrame({"pfr_id": ids.index.tolist(), "gsis_id": ids.tolist()})
    monkeypatch.setattr(nflr, "load_pbp", load_pbp)
    monkeypatch.setattr(nflr, "load_snap_counts", load_snap_counts)
    monkeypatch.setattr(nflr, "load_players", lambda: players)
    monkeypatch.setattr(nflr, "load_schedules", lambda seasons: schedule)
    monkeypatch.setattr(usage, "PERIODLOG_PATH", tmp_path / "periodlog.parquet")
    monkeypatch.setattr(usage, "PERIOD_SCORES_PATH", tmp_path / "period_scores.parquet")
    monkeypatch.setattr(usage, "FIELDED_PATH", tmp_path / "fielded.parquet")
    monkeypatch.setattr(league, "TABLE_PATH", tmp_path / "sim_tables.json")
    monkeypatch.setattr(weekly, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(league, "history_weather", lambda code: FORECASTS)
    monkeypatch.setattr(walk, "history_weather", lambda code: FORECASTS)
    monkeypatch.setattr(
        league.weather_history, "backfill", lambda leagues, max_cost: "weather-history: nothing new"
    )
    reported(monkeypatch, [])
    return asked


def test_the_period_store_reads_an_earlier_season_once_and_the_newest_anew(nflverse, monkeypatch):
    monkeypatch.setattr(usage, "FIRST_SEASON", 2025)

    usage.update(2026)
    usage.update(2026)

    assert nflverse == [2025, 2026, 2026]
    season_rows = len(usage.summarize(synthetic_pbp(games=GAMES))[0])
    stored = pd.read_parquet(usage.PERIODLOG_PATH)
    assert stored["season"].value_counts().to_dict() == {2025: season_rows, 2026: season_rows}
    assert pd.read_parquet(usage.PERIOD_SCORES_PATH)["season"].nunique() == 2
    took_field = pd.read_parquet(usage.FIELDED_PATH)
    assert took_field["season"].value_counts().to_dict() == {2025: len(took_field) / 2} | {
        2026: len(took_field) / 2
    }
    assert took_field["player id"].isin(gsis_ids()).all()


def test_the_nightly_update_reads_the_gamelogs_newest_season_anew(monkeypatch):
    read = []
    monkeypatch.setattr(usage, "update", read.append)
    players = pd.DataFrame({"season": [2025, 2026, 2026]})

    assert league.update(SimpleNamespace(gamelog=players)) == 2026
    assert read == [2026]


@pytest.fixture
def quick_refit(nflverse, monkeypatch):
    """A refit cut to one season and two pilot games.

    Returns:
        The ``Stats`` to refit from.
    """
    monkeypatch.setattr(usage, "FIRST_SEASON", 2026)
    monkeypatch.setattr(league, "PLAY_SEASONS", 1)
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 2)
    # A dozen made-up games kick off too seldom to count as a season of kickoffs.
    monkeypatch.setattr(fit, "KICKOFF_MIN_ROWS", 100)
    # They part home from away by more than two pilots can be read at.
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: 0.03)
    # And their own totals miss the made-up closing lines by more than any refit may.
    monkeypatch.setattr(league, "MAX_OWN_MISS", np.inf)
    return SimpleNamespace(gamelog=gamelog().assign(season=2026))


def held_table() -> dict:
    return json.loads(league.TABLE_PATH.read_text())


def hold(**fitted) -> str:
    """Write a table fitted as ``fitted`` says; returns the file's text."""
    league.TABLE_PATH.write_text(json.dumps({"fitted": fitted}))
    return league.TABLE_PATH.read_text()


@pytest.mark.slow
def test_refit_writes_the_table_a_run_loads(quick_refit, nflverse, monkeypatch):
    reported(
        monkeypatch,
        [
            (2026, GAMES, "AWY", "AWY-WR", "Questionable"),
            (2026, GAMES, "HOM", "HOM-QB2", "Doubtful"),
        ],
    )
    edge_fit, weight_fit, form_fit, lean_fit = [], [], [], []
    monkeypatch.setattr(anchor, "lean_told", lambda *told: told)
    monkeypatch.setattr(anchor, "fit_lean", lambda *args: lean_fit.append(args) or 0.31)
    monkeypatch.setattr(anchor, "fit_edge", lambda *args: edge_fit.append(args) or 0.03)
    monkeypatch.setattr(anchor, "fit_book_weight", lambda *args: weight_fit.append(args) or 0.75)
    monkeypatch.setattr(anchor, "fit_form", lambda *args: form_fit.append(args) or 0.07)
    monkeypatch.setattr(weekly, "git_sha", lambda: "abc1234")
    before = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")

    league.refit(quick_refit)
    loaded = league.load(quick_refit)

    rates = loaded.rates
    assert nflverse == [2026, 2026]
    # The receiver plays every week; the second quarterback has yet to take a snap.
    assert rates["play_share"]["listed"] == {"Questionable": 1.0}
    assert rates["play_share"]["unlisted"][0] == 1.0
    assert rates["play_share"]["last_game"] == [1.0] * TIERS
    # The home edge is read off pilots of the last games at no edge, each on its game's own
    # seed, beside how far the league's home teams outscored its away teams.
    (pilots, gap), by_side = edge_fit[0], loaded.history.teams.groupby("home")["points"].mean()
    assert rates["home_edge"] == 0.03
    assert gap == pytest.approx(np.log(by_side[True] / by_side[False]) / 2)
    at_rest = replace(
        build_inputs(loaded, LAST, past_roster(loaded.history, LAST)),
        strength=np.zeros(2),
        form_sd=pregame.FORM_START,
        pass_lean_sd=pregame.PASS_LEAN_START,
    )
    again = simulate(at_rest, anchor.PILOT_SIMS, key_rng(SEED, LAST.game_id))
    assert len(pilots) == 2 and np.array_equal(pilots[1].score, again.score)
    # The book weight is fitted on those pilots, read at the fitted edge, each beside its
    # closing totals and the points played, away then home.
    (scores, weights, book, played), points = (
        weight_fit[0],
        loaded.history.teams.set_index(["game_id", "home"]),
    )
    assert rates["book_weight"] == 0.75
    assert all(
        np.array_equal(score, pilot.score) for score, pilot in zip(scores, pilots, strict=True)
    )
    assert weights[1] == pytest.approx(anchor.weigh(pilots[1], np.array([-0.03, 0.03])))
    assert book.tolist() == [[21.0, 24.0]] * 2
    assert played.tolist() == [
        [points.at[(game, False), "points"], points.at[(game, True), "points"]]
        for game in ("g10", "g11")
    ]
    assert (played[:, 0] != played[:, 1]).any()
    # Form's spread is read off the same pilots, drawn at the start, and a run draws at it.
    ((form_pilots, drawn_at, _),) = form_fit
    assert form_pilots is pilots and drawn_at == pregame.FORM_START
    assert rates["form_sd"] == 0.07
    # The pass lean too: each pilot's pass odds and the lean it drew beside each team's in the
    # game played, away then home.
    ((units, lean_at),) = lean_fit
    assert lean_at == pregame.PASS_LEAN_START and rates["pass_lean_sd"] == 0.31
    assert len(units) == 4
    (away_drawn, away_lean, _), (_, home_lean, home_seen) = units[2:]
    # A pilot is read as it is run and kept without its box, so the game simulated again
    # shows what was read.
    assert all(pilot.box.size == 0 and pilot.first_box.size == 0 for pilot in pilots)
    assert away_lean.tolist() == again.lean[:, [0]].tolist()
    assert home_lean.tolist() == again.lean[:, [1]].tolist()
    passed = again.box[..., [plays.ATTEMPTS, plays.SACKS_TAKEN]].sum(axis=2)
    away = again.side == 0
    assert away_drawn == pytest.approx(
        pregame.pass_logit(
            passed[:, away].sum(axis=1), again.box[:, away, plays.CARRIES].sum(axis=1)
        )
    )
    team = points.loc[("g11", True)]
    home_passed = team["attempts"] + team["sacks taken"]
    assert home_seen == pytest.approx(
        pregame.pass_logit(home_passed, team["scrimmage plays"] - home_passed)
    )
    assert set(rates["usage_focus"]) == set(SHARED)
    assert rates["weather"] == pytest.approx(weather.fit(loaded.history.teams, FORECASTS))
    assert rates["weather"]["gale"] != 0
    inputs = build_inputs(loaded, LAST, past_roster(loaded.history, LAST))
    assert inputs.strength.tolist() == [-0.03, 0.03]
    assert (simulate(inputs, 50, np.random.default_rng(0)).score.sum(axis=1) > 0).all()
    # When, by what code and in what layout it was fitted, and how far the pilots' own game
    # totals at the fitted edge ran over the books' 21 and 24 points.
    fitted = held_table()["fitted"]
    assert fitted["through"] == f"{LAST.date:%Y-%m-%d}"
    assert fitted["git_sha"] == "abc1234" and fitted["layout"] == league.TABLE_LAYOUT
    fitted_at = pd.to_datetime(fitted["fitted_at"], format="%Y-%m-%dT%H:%M:%S")
    assert before <= fitted_at <= pd.Timestamp.now(tz="UTC").tz_localize(None)
    own = [anchor.weigh(pilot, np.array([-0.03, 0.03])) @ pilot.score for pilot in pilots]
    assert fitted["own_miss"] == pytest.approx(np.mean([total.sum() - 45.0 for total in own]))


def test_refit_refuses_plays_that_lack_a_season_and_leaves_the_held_table(quick_refit, monkeypatch):
    monkeypatch.setattr(league, "PLAY_SEASONS", 2)
    load_pbp = nflr.load_pbp
    monkeypatch.setattr(
        nflr,
        "load_pbp",
        lambda season: load_pbp(season).clear() if season == 2025 else load_pbp(season),
    )
    held = hold(through="2026-01-04")

    with pytest.raises(league.RefitRefused, match="no plays of 2025"):
        league.refit(quick_refit)

    assert league.TABLE_PATH.read_text() == held


@pytest.mark.slow
def test_refit_refuses_a_pass_lean_that_carried_nothing_and_leaves_the_held_table(
    quick_refit, nflverse, monkeypatch
):
    reported(monkeypatch, [])
    monkeypatch.setattr(anchor, "lean_told", lambda *told: np.array([0.0, 1.0, 4.0]))
    held = hold(through="2026-01-04")

    with pytest.raises(league.RefitRefused, match="carried"):
        league.refit(quick_refit)

    assert league.TABLE_PATH.read_text() == held


def test_a_league_is_read_at_its_tables_own_spreads_and_at_no_older_tables(fitted, fitted_league):
    plays = {name: values.tolist() for name, values in fitted.items()}
    spreads = ("form_sd", "usage_focus", "pass_lean_sd")

    held = league.as_league(fitted_league.history, {"plays": plays, "league": fitted_league.rates})

    assert held.rates == fitted_league.rates and set(spreads) <= set(held.rates)
    # A table fitted before a spread was holds none, and no game is built at a stand-in.
    for spread in spreads:
        older = {name: rate for name, rate in fitted_league.rates.items() if name != spread}
        without = league.as_league(fitted_league.history, {"plays": plays, "league": older})
        with pytest.raises(KeyError, match=spread):
            build_inputs(without, FORTIETH, past_roster(without.history, FORTIETH))


@pytest.fixture
def period_store(nflverse, monkeypatch):
    """The made-up season, stored.

    Returns:
        The ``Stats`` it reads back under.
    """
    monkeypatch.setattr(usage, "FIRST_SEASON", 2026)
    usage.update(2026)
    return SimpleNamespace(gamelog=gamelog())


def test_a_refit_is_due_without_a_table_or_one_of_this_codes_layout(nflverse):
    now = pd.Timestamp("2026-11-24 12:00")
    # Neither reads a game, so a Stats with no gamelog answers.
    assert league.due(SimpleNamespace(), now) == "no table yet"
    fitted = {"through": "2026-11-22", "fitted_at": "2026-11-24T11:00:00"}
    for layout in (league.TABLE_LAYOUT - 1, league.TABLE_LAYOUT + 1):
        hold(**fitted, layout=layout)
        assert "layout" in league.due(SimpleNamespace(), now)
    # Every table held is stamped with its layout: one without is not read as an old one.
    hold(**fitted)
    with pytest.raises(KeyError, match="layout"):
        league.due(SimpleNamespace(), now)


def test_a_refit_is_due_each_week_that_brought_games_after_the_tables(period_store, subtests):
    # 2026-11-25 is a Wednesday, and the made-up season's last game is of Sunday the 22nd.
    for name, fitted_at, through, now, due in (
        ("same-week", "2026-11-19T09:00:00", "2026-11-15", "2026-11-24 23:59:59", False),
        ("next-wednesday", "2026-11-19T09:00:00", "2026-11-15", "2026-11-25 00:00:00", True),
        ("fitted-tuesday", "2026-11-24T23:59:59", "2026-11-15", "2026-11-25 00:00:00", True),
        ("fitted-wednesday", "2026-11-25T00:00:00", "2026-11-15", "2026-12-01 23:59:59", False),
        ("no-new-game", "2026-11-19T09:00:00", "2026-11-22", "2026-11-25 00:00:00", False),
    ):
        with subtests.test(case=name):
            hold(layout=league.TABLE_LAYOUT, fitted_at=fitted_at, through=through)

            reason = league.due(period_store, pd.Timestamp(now))

            assert (reason is not None) == due
            assert reason is None or "2026-11-22" in reason


def test_a_home_favorites_implied_total_is_the_higher(nflverse, monkeypatch):
    schedule = pl.DataFrame(
        {
            "game_id": ["lined", "unlined"],
            "spread_line": [3.0, None],
            "total_line": [47.0, 40.0],
            "away_moneyline": [140.0, None],
            "home_moneyline": [-160.0, None],
        }
    )
    monkeypatch.setattr(nflr, "load_schedules", lambda seasons: schedule)

    lines = league.closing_lines([2026])

    assert lines.index.tolist() == ["lined"]
    assert lines.loc["lined", ["away", "home"]].tolist() == [22.0, 25.0]
    # 160 to win 100 at home, 100 to win 140 away: 8/13 and 5/12 before the hold comes out.
    assert lines.at["lined", "home_win"] == pytest.approx((8 / 13) / (8 / 13 + 5 / 12))


def test_the_official_reports_carry_the_historys_team_codes_and_player_ids(monkeypatch):
    # LA is nflverse's code for the Rams.
    rows = [(2026, 5, "LA", "00-1", "Out"), (2026, 5, "SEA", "00-2", None)]
    reported(monkeypatch, [(2025, 5, "LA", "00-1", "Doubtful"), *rows])

    assert league.official_reports([2026]).to_dict("list") == {
        "season": [2026, 2026],
        "week": [5, 5],
        "team": ["LAR", "SEA"],
        "player id": ["00-1", "00-2"],
        "status": ["Out", None],
    }


@pytest.fixture
def short_walk(nflverse, monkeypatch):
    """The walk cut to its wiring: a season's last two games at a few simulated games each.

    Returns:
        The seasons whose play-by-play was asked for, in order.
    """
    monkeypatch.setattr(usage, "FIRST_SEASON", 2025)
    monkeypatch.setattr(walk, "PLAY_SEASONS", 1)
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 2)
    monkeypatch.setattr(fit, "KICKOFF_MIN_ROWS", 100)
    monkeypatch.setattr(anchor, "PILOT_SIMS", 100)
    # A dozen random games part home from away by more than any pilot can be read at.
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: 0.0)
    monkeypatch.setattr(
        validate, "simulate_game", lambda *args, **_: simulate_game(*args, n_sims=200)
    )
    posted = pd.DataFrame(
        {
            "Date": f"{LAST.date:%Y-%m-%d}",
            "Player": ["HOM WR", "nobody listed"],
            "market": "receiving yards",
            "Line": 40.5,
            "Result": 55.0,
            "Odds": 0.5,
        }
    )
    monkeypatch.setattr(gates, "posted_lines", lambda league, markets, since: posted)
    usage.update(2026)
    return nflverse


@pytest.mark.slow
def test_the_walk_replays_a_season_on_a_table_fitted_on_the_seasons_before_it(
    short_walk, monkeypatch
):
    played = []

    def in_weather(inputs, forecasts, game_id, pulls):
        played.append((forecasts, game_id, pulls))
        return weather.in_weather(inputs, forecasts, game_id, pulls)

    monkeypatch.setattr(walk, "in_weather", in_weather)

    frames = walk.walk(game_date(GAMES - 2), LAST.date, gamelog())

    # Each game is played in its own forecast, under pulls fitted on the season before alone.
    assert [(held is FORECASTS, game_id) for held, game_id, _ in played] == [
        (True, "g10"),
        (True, "g11"),
    ]
    teams = load_history(*usage.read_store(), gamelog()).teams
    earlier = weather.fit(teams[teams["season"] < 2026], FORECASTS)
    assert earlier != pytest.approx(weather.fit(teams, FORECASTS))
    assert all(pulls == pytest.approx(earlier) for _, _, pulls in played)

    # The store read both seasons; the play tables then read 2025 alone.
    assert short_walk == [2025, 2026, 2025]
    assert set(frames) == {"lines", "players", "posted", "games", "teams"}
    assert frames["games"]["game_id"].tolist() == ["g10", "g10", "g11", "g11"]
    assert frames["games"]["book"].tolist() == [21.0, 24.0] * 2
    (line,) = frames["posted"].to_dict("records")
    assert line["Player"] == "HOM WR" and line["game_id"] == "g11" and 0 < line["P"] < 1
    receiver = frames["players"][frames["players"]["Player"] == "HOM WR"]
    assert set(receiver["market"]) == set(walk.ALL_MARKETS["NFL"])
    assert receiver["MeanYr"].notna().all()


def test_a_stored_game_reads_back_as_what_happened_and_one_not_yet_stored_as_nothing(
    nflverse, monkeypatch
):
    monkeypatch.setattr(usage, "FIRST_SEASON", 2026)
    usage.update(2026)
    periodlog, period_scores, _ = usage.read_store()
    loaded = SimpleNamespace(history=load_history(*usage.read_store(), gamelog()))

    past = walk.played(
        loaded, LAST, ("HOM WR", "AWY RB", "nobody stored", "AWY other", "HOM other")
    )

    last = period_scores[period_scores["game_id"] == LAST.game_id]
    points = last.groupby("team")["points"].sum()
    assert past.score.tolist() == [points["AWY"], points["HOM"]] and past.score.sum() > 0
    assert (past.first_score <= past.score).all()
    targets = periodlog[periodlog["game_id"] == LAST.game_id].groupby("player id")["targets"].sum()
    assert past.box[0, plays.STATS.index("targets")] == targets["HOM-WR"] > 0
    assert past.appeared.tolist() == [True, True, False, False, False]
    assert past.book is None and past.offers.empty
    assert walk.played(loaded, replace(LAST, game_id="not played yet"), ("HOM WR",)) is None


# A game in the open air on a fair day, forecast the day before.
FAIR = {
    "weather wind": 6.0,
    "weather temp": 55.0,
    "weather precip": 0.0,
    "weather snow": 0.0,
    "weather lead": 1.0,
    "weather indoor": 0.0,
    "weather retractable": 0.0,
}
ROUGH = {"weather wind": 22.0, "weather precip": 5.0, "weather temp": 20.0}
NONE = dict.fromkeys(weather.TERMS, 0.0)


def forecasts(**games: dict) -> pd.DataFrame:
    """One forecast row per game: ``FAIR`` but for what the game names."""
    rows = {game: FAIR | changed for game, changed in games.items()}
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=list(WEATHER_COLUMNS["NFL"]))
    return frame.astype(float)


def test_no_weather_counts_under_a_roof_or_on_a_forecast_made_too_long_before():
    unknown = dict.fromkeys(
        ("weather wind", "weather temp", "weather precip", "weather snow"), np.nan
    )
    terms = weather.conditions(
        forecasts(
            open_air=ROUGH,
            at_the_limit=ROUGH | {"weather lead": weather.MAX_LEAD_DAYS},
            dome=ROUGH | {"weather indoor": 1.0},
            retractable=ROUGH | {"weather retractable": 1.0},
            too_early=ROUGH | {"weather lead": weather.MAX_LEAD_DAYS + 0.1},
            # A game past the forecast's horizon: a row, and no weather on it.
            past_the_horizon=unknown,
            not_forecast=dict.fromkeys(FAIR, np.nan),
        )
    )

    rough = {"gale": 10.0, "wet": 1.0, "frost": 1.0}
    assert terms.loc["open_air"].to_dict() == rough
    assert terms.loc["at_the_limit"].to_dict() == rough
    for sheltered in ("dome", "retractable", "too_early", "past_the_horizon", "not_forecast"):
        assert terms.loc[sheltered].to_dict() == NONE


def team_games(held: pd.DataFrame, level: float, pulls: dict[str, float]) -> pd.DataFrame:
    """Two team rows a game whose dropbacks are just what ``level`` and ``pulls`` foretell."""
    terms = weather.conditions(held)
    shift = level + sum(pulls[term] * terms[term] for term in weather.TERMS)
    rows = []
    for at, game_id in enumerate(held.index):
        for side, (base_snaps, base_rate) in enumerate(((58.0, 0.55), (71.0, 0.64))):
            # No two games alike, so the fit cannot lean on a tie.
            snaps, rate = base_snaps + at % 7, base_rate + 0.01 * (at % 5)
            rows.append(
                {
                    "game_id": game_id,
                    "team": f"T{side}",
                    "scrimmage plays": snaps,
                    "expected dropbacks": snaps * rate,
                    "dropbacks": snaps * expit(logit(rate) + shift[game_id]),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def seasons() -> pd.DataFrame:
    """Sixty forecast games, most of them fair, with every rough term alone and together."""
    kinds = [
        {},
        {},
        {},
        {"weather wind": 16.0},
        {"weather wind": 21.0, "weather temp": 25.0},
        {"weather precip": 4.0},
        {"weather temp": 28.0, "weather snow": 2.0},
        {"weather wind": 26.0, "weather precip": 3.0},
        # Rough, and none of it counts.
        ROUGH | {"weather indoor": 1.0},
        ROUGH | {"weather retractable": 1.0},
    ]
    return forecasts(**{f"g{at}": kinds[at % len(kinds)] for at in range(60)})


def test_with_no_forecast_stored_the_weather_moves_nothing(seasons):
    teams = team_games(seasons, 0.0, {"gale": -0.013, "wet": -0.088, "frost": -0.095})

    assert weather.fit(teams, seasons.iloc[:0]) == {"level": 0.0} | NONE
