"""What a run reads to simulate NFL games, and the weekly fit that writes it.

``load`` joins the period store (``usage.update``, nightly) with the table ``refit`` writes
each week: the play tables, the league's rates, the fitted half-lives and priors, the home
edge, the share of games a questionable or doubtful player plays, rough weather's pull on
pass calls, and the weight on the book's team totals.
"""

import json
from dataclasses import replace
from functools import partial
from time import perf_counter

import click
import nflreadpy as nflr
import numpy as np
import pandas as pd
import requests

from sportstradamus.collectors import weather_history
from sportstradamus.helpers.io import LEAGUES_DIR, read_parquet_safe
from sportstradamus.helpers.text import BOARD_TEAMS
from sportstradamus.simulation import anchor, roster, weekly
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.football import fit, usage, weather
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import (
    RECENT_GAMES,
    TIERS,
    History,
    baselines,
    games_of,
    load_history,
    past_roster,
)
from sportstradamus.simulation.football.inputs import League, build_inputs
from sportstradamus.simulation.football.plays import ATTEMPTS, CARRIES, SACKS_TAKEN
from sportstradamus.simulation.football.pregame import (
    FORM_START,
    PASS_LEAN_START,
    UNFITTED_FOCUS,
    pass_logit,
)
from sportstradamus.simulation.football.priors import fit_pulls, fitted_settings
from sportstradamus.simulation.football.tables import compile_tables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import strength_fits
from sportstradamus.spiderLogger import logger
from sportstradamus.stats.base import Stats
from sportstradamus.stats.weather_features import history_weather

TABLE_PATH = LEAGUES_DIR / "nfl" / "sim_tables.json"
# The table's shape; bumped when new code needs a refit before it reads one as meant.
TABLE_LAYOUT = 4
# Seasons of play-by-play behind the play tables: enough plays for their sparse cells, few
# enough that the game they describe is today's.
PLAY_SEASONS = 6
# Years of games the half-lives, priors and home edge are read off.
FIT_YEARS = 3
# Latest games with a closing line the home edge and the book weight are fitted on; each
# costs a pilot run.
BOOK_FIT_GAMES = 256
# The weekday, Monday 0, a week's refit falls due: Wednesday, once Monday night's game is in.
REFIT_WEEKDAY = 2
# Open-Meteo calls a refit may spend on the weather history: a week's games cost about 70,
# and the free tier's 10,000 a day are shared with the box's per-run capture.
REFIT_WEATHER_COST = 200
# ``weekly.keep``'s bound on the pilots' miss of the book's closing totals, in points a game:
# they ran within 0.8 of them in each 2024-2026 replayed season.
MAX_OWN_MISS = 3.0
# ``roster.play_shares``' pull on a thin cell, in players.
CELL_PRIOR = 5.0
# Report statuses that leave a player's game open; any other listed status sits him.
GAME_TIME_STATUSES = ("Questionable", "Doubtful")
# The statuses the injury report captures have held. One new to them sits its player too,
# which the health check asks someone to confirm.
KNOWN_STATUSES = (*GAME_TIME_STATUSES, "Out", "Injured Reserve", "Suspension")
# What a reader takes of nflverse's weekly injury reports.
REPORT_COLUMNS = ["season", "week", "team", "gsis_id", "report_status"]


def load(stat_data: Stats) -> League:
    """The league as the period store and the newest weekly table hold it."""
    with TABLE_PATH.open() as file:
        table = json.load(file)
    return as_league(load_history(*usage.read_store(), stat_data.gamelog), table)


def as_league(history: History, table: dict) -> League:
    """A league from its usage history and a table ``fit_tables`` built."""
    plays = {name: np.asarray(values) for name, values in table["plays"].items()}
    # An older table is read at the spreads its pilots were drawn at until its refit.
    unfitted = {
        "form_sd": FORM_START,
        "usage_focus": UNFITTED_FOCUS,
        "pass_lean_sd": PASS_LEAN_START,
    }
    rates = unfitted | table["league"]
    return League(history=history, tables=compile_tables(plays), rates=rates)


def update(stat_data: Stats) -> int:
    """Store the games played since the period store was last brought up to date.

    Returns:
        The gamelog's newest season, the one read anew.
    """
    season = int(stat_data.gamelog["season"].max())
    usage.update(season)
    return season


def due(stat_data: Stats, now: pd.Timestamp) -> str | None:
    """Why the weekly table wants a refit (``weekly.due``); None while it stands.

    Args:
        stat_data: The league's ``Stats``, its gamelog loaded.
        now: Naive UTC.
    """

    def newest() -> pd.Timestamp:
        return load_history(*usage.read_store(), stat_data.gamelog).players["game_date"].max()

    return weekly.due(held_fit(), TABLE_LAYOUT, REFIT_WEEKDAY, now, newest)


def held_fit() -> dict | None:
    """What the weekly table held says of its fit (``fit_tables``' ``fitted``); None without one."""
    return weekly.held_fit(TABLE_PATH)


def stored_games() -> pd.DataFrame:
    """The games the period store holds, and whether the weather history holds each.

    Returns:
        ``game_id``, ``game_date`` and ``weather``; no rows before the first store.
    """
    columns = ["game_id", "game_date"]
    scores = read_parquet_safe(usage.PERIOD_SCORES_PATH, columns=columns).reindex(columns=columns)
    games = scores.drop_duplicates("game_id", ignore_index=True)
    return games.assign(
        game_date=pd.to_datetime(games["game_date"]),
        weather=games["game_id"].isin(history_weather("NFL").index),
    )


def refit(stat_data: Stats) -> None:
    """Bring the period store and the weather history up to date, and write a new weekly table.

    Raises:
        RefitRefused: nflverse gave no plays of a season read, or ``weekly.keep`` refused
            the table.
    """
    start = perf_counter()
    season = update(stat_data)
    try:
        logger.info(weather_history.backfill(("NFL",), max_cost=REFIT_WEATHER_COST))
    except (requests.RequestException, click.ClickException) as failure:
        logger.warning(f"[NFL] weather history not topped up, fitting on the stored: {failure}")
    history = load_history(*usage.read_store(), stat_data.gamelog)
    seasons = list(range(season - PLAY_SEASONS + 1, season + 1))
    pbp = load_plays(seasons)
    unplayed = sorted(set(seasons) - set(pbp["season"]))
    if unplayed:
        raise RefitRefused(f"nflverse gave no plays of {', '.join(map(str, unplayed))}")
    table = fit_tables(
        pbp, history, closing_lines(seasons), official_reports(seasons), history_weather("NFL")
    )
    weekly.keep("NFL", table, TABLE_PATH, fitted_settings(table["league"]), MAX_OWN_MISS)
    rates, fitted = table["league"], table["fitted"]
    click.echo(
        f"[NFL] simulation tables: {len(pbp):,} plays of {seasons[0]} to {seasons[-1]}, "
        f"through {fitted['through']}; half-lives {rates['half_life']}; "
        f"home edge {rates['home_edge']:.3f}; book weight {rates['book_weight']:.2f}; "
        f"play shares {rates['play_share']}; weather {rates['weather']}; "
        f"fitted in {perf_counter() - start:.0f} s"
    )


def load_plays(seasons: list[int]) -> pd.DataFrame:
    """The nflverse play-by-play of ``seasons``: the columns the play tables are fitted on."""
    plays = pd.concat(
        [nflr.load_pbp(year).select(fit.COLUMNS).to_pandas() for year in seasons],
        ignore_index=True,
    )
    # nflreadpy holds each season it loads, every column of it, in memory for a day: six
    # seasons are 0.9 GB that the night's other fits would run on top of.
    nflr.clear_cache()
    return plays


def fit_tables(
    pbp: pd.DataFrame,
    history: History,
    lines: pd.DataFrame,
    reports: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> dict:
    """The table ``refit`` writes, from games that ``history`` and ``pbp`` hold alone.

    Args:
        pbp: nflverse play-by-play, ``fit.COLUMNS``.
        history: The usage history; a validation cuts it, and ``pbp``, at a date.
        lines: ``closing_lines`` of the history's games.
        reports: ``official_reports`` of its seasons.
        forecasts: ``stats.weather_features.history_weather``'s frame.

    Returns:
        ``plays`` (the play tables), ``league`` (its rates) and ``fitted``
        (``weekly.fitted``, with the ``plays`` read).
    """
    last = history.players["game_date"].max()
    since = last - pd.DateOffset(years=FIT_YEARS)
    rates = baselines(history)
    rates |= fit_pulls(history, rates, since)
    recent = history.teams[history.teams["game_date"] >= since]
    by_side = recent.groupby("home")["points"].mean()
    rates["play_share"] = _play_shares(history, reports)
    rates["weather"] = weather.fit(history.teams, forecasts)
    plays = fit.fit(pbp, history.positions)
    # The pilots the edge is read off are run at none, and at form's and the pass lean's
    # starting spreads.
    rates["home_edge"] = 0.0
    rates["form_sd"] = FORM_START
    rates["pass_lean_sd"] = PASS_LEAN_START
    league = League(history=history, tables=compile_tables(plays), rates=rates)
    gap = float(np.log(by_side[True] / by_side[False]) / 2)
    lined = history.teams[history.teams["game_id"].isin(lines.index)]
    games = games_of(lined)[-BOOK_FIT_GAMES:]
    pilots = (build_inputs(league, game, past_roster(history, game)) for game in games)
    scores = lined.pivot(index="game_id", columns="home", values="points")
    passed = lined["attempts"] + lined["sacks taken"]
    odds = lined.assign(odds=pass_logit(passed, lined["scrimmage plays"] - passed))
    told: list[np.ndarray] = []
    read = partial(
        _read_pass_lean, odds.pivot(index="game_id", columns="home", values="odds"), told
    )
    pilot_fits, own_miss, _ = strength_fits(
        simulate, pilots, games, lines.loc[scores.index], scores, gap, FORM_START, read
    )
    rates |= pilot_fits
    rates["pass_lean_sd"] = anchor.fit_lean(told, PASS_LEAN_START)
    return {
        "fitted": weekly.fitted(last, TABLE_LAYOUT, own_miss, plays=len(pbp)),
        "league": rates,
        "plays": {name: table.tolist() for name, table in plays.items()},
    }


def _read_pass_lean(
    played: pd.DataFrame, told: list[np.ndarray], game: Game, pilot: GameDraws
) -> GameDraws:
    """Add to ``told`` what a pilot tells of the pass lean beside its game as ``played``, each
    team's log odds of a pass by ``game_id`` (``anchor.lean_told``), and hand it back without
    its box.
    """
    for team in range(2):
        count = pilot.box[:, pilot.side == team].sum(axis=1)
        drawn = pass_logit(count[:, ATTEMPTS] + count[:, SACKS_TAKEN], count[:, CARRIES])
        seen = played.at[game.game_id, team == 1]
        told.append(anchor.lean_told(drawn, pilot.lean[:, [team]], seen))
    # A fit's pilots number hundreds, and a box of every one would run to gigabytes.
    none = pilot.box[:, :0].copy()
    return replace(pilot, box=none, first_box=none, lean=None)


def closing_lines(seasons: list[int]) -> pd.DataFrame:
    """Each game's closing line from the nflverse schedule.

    Returns:
        By ``game_id``: the book's implied ``away`` and ``home`` team totals, and
        ``home_win``, its chance the home team wins with the hold removed.
    """
    schedule = nflr.load_schedules(seasons).to_pandas()
    lined = schedule.dropna(subset=["spread_line", "total_line"]).set_index("game_id")
    price = lined[["away_moneyline", "home_moneyline"]]
    # An American price as the chance it implies, the book's hold still in it.
    implied = price.abs().where(price < 0, 100.0) / (price.abs() + 100.0)
    return pd.DataFrame(
        {
            "away": (lined["total_line"] - lined["spread_line"]) / 2,
            "home": (lined["total_line"] + lined["spread_line"]) / 2,
            "home_win": implied["home_moneyline"] / implied.sum(axis=1),
        }
    )


def official_reports(seasons: list[int]) -> pd.DataFrame:
    """The NFL's weekly injury reports of ``seasons`` under the history's team codes and player ids.

    Returns:
        ``season``, ``week``, ``team``, ``player id`` and ``status``: None for a player a
        report names without one, as it does one limited in practice and cleared to play.
    """
    reports = nflr.load_injuries(seasons).select(REPORT_COLUMNS).to_pandas()
    return reports.assign(team=reports["team"].replace(BOARD_TEAMS["NFL"])).rename(
        columns={"gsis_id": "player id", "report_status": "status"}
    )


def _play_shares(history: History, reports: pd.DataFrame) -> dict:
    """``roster.play_shares`` of the games in the weeks ``reports`` hold, by their weekly report."""
    week = history.teams[["season", "week", "team", "game_id"]]
    return roster.play_shares(
        history.players,
        history.teams,
        reports.merge(week, on=["season", "week", "team"]),
        week.merge(reports[["season", "week"]].drop_duplicates())["game_id"],
        GAME_TIME_STATUSES,
        CELL_PRIOR,
        RECENT_GAMES,
        TIERS,
    )
