"""Archived pre-game forecasts of NFL and MLB games already played, to train weather features on.

``sportstradamus fetch weather-history`` (``backfill``, which the NFL simulation's weekly refit
also runs on a small budget) stores for each game that kicked off two days ago or more the
forecast that existed before it: the per-run capture's rows (:mod:`weather`) plus ``lead_days``
and ``source``, one file per league at ``data/leagues/<league>/weather_history.parquet``. A
dome game gets the capture's one row, no weather and ``lead_days`` NA, without a request, so
the file tells a dome from a game not fetched.

Seasons from 2024 read Open-Meteo's Previous Runs archive, each hour as forecast 0 to 7 days
before it (``lead_days``; every lead from 2024-01-25); earlier seasons the Historical Forecast,
lead 0 only, from NFL 2021 and MLB 2022. Neither keeps ``precipitation_probability`` (stored
NaN); ``snowfall`` is NaN before 2024-12-05. ``schedule_label`` is a game-time fact here
(nflverse's roof after the game, statsapi's game-time condition) and must not feed a
decision-time feature.

A run paces itself under Open-Meteo's hourly limit, stops once it has spent ``--max-cost`` calls
(a free IP gets 10,000 a day) and on a 429 writes what it holds and exits. The file is the
record: a rerun requests only the games it lacks, so rerun daily until ``--dry-run`` plans nothing.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import date, timedelta
from http import HTTPStatus
from pathlib import Path
from typing import NamedTuple

import click
import nflreadpy as nflr
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from sportstradamus.collectors import weather
from sportstradamus.helpers.io import LEAGUES_DIR, atomic_write_parquet
from sportstradamus.helpers.scraping import REQUEST_TIMEOUT_S

_LEAGUES = ("NFL", "MLB")
# Each league's first season the Historical Forecast archive (from 2021-06) holds whole.
_FIRST_SEASON = {
    "NFL": 2021,  # kicks off in September
    "MLB": 2022,  # 2021 opened in April, before the archive
}
# Seasons from this one read the Previous Runs archive; earlier ones the Historical Forecast.
_PREVIOUS_RUNS_FROM = 2024
# The Previous Runs archive keeps each hour as forecast up to seven days before it.
_MAX_LEAD_DAYS = 7
# No archive keeps precipitation_probability: only the live forecast has it.
_ARCHIVED_VARS = [var for var in weather.HOURLY_VARS if var != "precipitation_probability"]
# lead_days -> {Previous Runs column: variable}; lead 0 is the unsuffixed column.
_LEAD_COLUMNS = {
    lead: {f"{var}_previous_day{lead}" if lead else var: var for var in _ARCHIVED_VARS}
    for lead in range(_MAX_LEAD_DAYS + 1)
}
_URLS = {
    "previous_runs": "https://previous-runs-api.open-meteo.com/v1/forecast",
    "historical_forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
}
_VARIABLES = {
    "previous_runs": [column for columns in _LEAD_COLUMNS.values() for column in columns],
    "historical_forecast": _ARCHIVED_VARS,
}
_DTYPES = {**weather.WEATHER_DTYPES, "lead_days": "Int64", "source": "string"}
# Open-Meteo's archives fill an hour in within about two days.
_SETTLE = pd.Timedelta(days=2)
# Open-Meteo bills a location max(1, variables / 10 * max(1, days / 14)) calls: any span up to
# 14 days bills as 14 (calculateQueryWeight in its ForecastApiResult.swift; 56 variables over
# 3 days billed 5.6).
_BILLED_VARIABLES = 10
_BILLED_DAYS = 14
# The free tier allows 10,000 calls a day per IP; the production box on the same network spends
# ~650 a day on the per-run capture.
_DEFAULT_MAX_COST = 8_000.0
# Seconds to wait per call billed: 4,500 an hour, under Open-Meteo's 5,000-per-hour limit.
_SECONDS_PER_CALL = 3600 / 4_500
# Requests between file writes: a crash loses at most this many.
_WRITE_EVERY = 25


class _Request(NamedTuple):
    """One Open-Meteo request: a venue's games whose windows fall in [start, end], UTC dates."""

    league: str
    season: int
    source: str
    start: date
    end: date
    games: pd.DataFrame
    cost: float


def _history_path(league: str) -> Path:
    return LEAGUES_DIR / league.lower() / "weather_history.parquet"


def request_cost(variables: int, start: date, end: date) -> float:
    days = (end - start).days + 1
    return max(1, variables / _BILLED_VARIABLES * max(1, days / _BILLED_DAYS))


def request_spans(days: list[date], variables: int) -> list[list[date]]:
    """Inclusive date spans covering ``days``, one request each.

    Consecutive days form runs; a run joins the span before it, gap and all, while one request
    for both bills no more than two.
    """
    runs: list[list[date]] = []
    for day in sorted(set(days)):
        if runs and day - runs[-1][1] == timedelta(days=1):
            runs[-1][1] = day
        else:
            runs.append([day, day])
    spans = runs[:1]
    for start, end in runs[1:]:
        joined = request_cost(variables, spans[-1][0], end)
        if joined <= request_cost(variables, *spans[-1]) + request_cost(variables, start, end):
            spans[-1][1] = end
        else:
            spans.append([start, end])
    return spans


def _games(league: str, seasons: list[int]) -> pd.DataFrame:
    """The league's games of ``seasons`` played ``_SETTLE`` ago or more.

    Each carries its season, its archive and the first and last UTC dates its window touches.
    """
    if league == "NFL":
        schedule = nflr.load_schedules(seasons).to_pandas()
        by_season = {
            season: weather.nfl_games(schedule[schedule["season"] == season]) for season in seasons
        }
    else:
        by_season = {}
        for season in seasons:
            response = requests.get(
                weather.MLB_SCHEDULE_URL,
                params={**weather.MLB_SCHEDULE_PARAMS, "season": season},
                timeout=REQUEST_TIMEOUT_S,
            )
            response.raise_for_status()
            by_season[season] = weather.mlb_games(response.json())
    games = pd.concat(
        [games.assign(season=season) for season, games in by_season.items()], ignore_index=True
    )
    settled = pd.Timestamp.now("UTC").tz_localize(None) - _SETTLE
    games = games[games["kickoff"] <= settled]
    previous_runs = games["season"] >= _PREVIOUS_RUNS_FROM
    return games.assign(
        source=np.where(previous_runs, "previous_runs", "historical_forecast"),
        first_day=(games["kickoff"] - pd.Timedelta(hours=weather.HOURS_BEFORE_KICKOFF)).dt.date,
        last_day=(games["kickoff"] + pd.Timedelta(hours=weather.HOURS_AFTER_KICKOFF)).dt.date,
    )


def _plan(
    league: str, seasons: list[int], stored: pd.DataFrame
) -> tuple[list[_Request], pd.DataFrame]:
    """What a run adds for the league's games without stored rows from their source.

    The games outside a dome make the requests, per season and venue; the dome games come back
    as they are, their one row needing no request.
    """
    games = _games(league, seasons)
    done = set(zip(stored["game_id"], stored["source"], strict=True))
    missing = games.loc[
        [key not in done for key in zip(games["game_id"], games["source"], strict=True)]
    ]
    dome = missing["roof"] == "dome"
    plan = []
    for (season, source, _), venue_games in missing[~dome].groupby(["season", "source", "venue"]):
        variables = len(_VARIABLES[source])
        for start, end in request_spans(
            [*venue_games["first_day"], *venue_games["last_day"]], variables
        ):
            inside = venue_games[venue_games["first_day"].between(start, end)]
            cost = request_cost(variables, start, end)
            plan.append(_Request(league, season, source, start, end, inside, cost))
    return plan, missing[dome]


def by_lead(hourly: pd.DataFrame) -> pd.DataFrame:
    """A Previous Runs reply long: one row per (venue, forecast_hour, lead_days)."""
    leads = [
        hourly[["venue", "forecast_hour", *cols]].rename(columns=cols).assign(lead_days=lead)
        for lead, cols in _LEAD_COLUMNS.items()
    ]
    return pd.concat(leads, ignore_index=True)


def _fetch(request: _Request) -> tuple[pd.DataFrame, float]:
    """The request's rows, typed like the file's, and the calls Open-Meteo billed for it."""
    venue = request.games.iloc[:1]
    response = requests.get(
        _URLS[request.source],
        params={
            **weather.request_params(venue, _VARIABLES[request.source]),
            "start_date": str(request.start),
            "end_date": str(request.end),
        },
        timeout=REQUEST_TIMEOUT_S,
    )
    if response.status_code == HTTPStatus.TOO_MANY_REQUESTS:
        raise click.ClickException(
            f"Open-Meteo's rate limit is spent ({response.text}); rows so far are written, "
            "rerun later"
        )
    response.raise_for_status()
    hourly = weather.hourly_frame(response.json(), venue["venue"].tolist())
    hourly = by_lead(hourly) if request.source == "previous_runs" else hourly.assign(lead_days=0)
    rows = weather.window_rows(request.games, hourly).assign(
        precipitation_probability=np.nan, source=request.source
    )
    billed = float(response.headers.get("X-RateLimit-Cost", request.cost))
    return rows[list(_DTYPES)].astype(_DTYPES), billed


def _dome_rows(games: pd.DataFrame) -> pd.DataFrame:
    """Each dome game's one row as :func:`weather.window_rows` builds it, typed like the file's."""
    # window_rows joins on forecast_hour, which must be typed even with no forecast to join.
    no_forecast = pd.DataFrame(columns=["venue", "forecast_hour"]).astype(
        {"venue": "string", "forecast_hour": "datetime64[ns]"}
    )
    rows = weather.window_rows(games, no_forecast).merge(games[["game_id", "source"]], on="game_id")
    return rows.reindex(columns=list(_DTYPES)).astype(_DTYPES)


def _stored(league: str) -> pd.DataFrame:
    try:
        return pd.read_parquet(_history_path(league))
    except FileNotFoundError:
        return pd.DataFrame(columns=list(_DTYPES)).astype(_DTYPES)


def _flush(stored: dict[str, pd.DataFrame], held: dict[str, list[pd.DataFrame]]) -> None:
    """Append each league's held rows to its file and let go of them."""
    for league, frames in held.items():
        if frames:
            stored[league] = pd.concat([stored[league], *frames], ignore_index=True)
            atomic_write_parquet(stored[league], _history_path(league))
            frames.clear()


def _echo_plan(plan: list[_Request], domes: dict[str, pd.DataFrame]) -> None:
    for league, games in domes.items():
        for (season, source), count in games.groupby(["season", "source"]).size().items():
            click.echo(f"{league} {season} {source}: {count} dome rows, no request")
    summary = pd.DataFrame(
        [(r.league, r.season, r.source, len(r.games), r.cost) for r in plan],
        columns=["league", "season", "source", "games", "cost"],
    )
    buckets = summary.groupby(["league", "season", "source"], sort=False)
    for key, bucket in [*buckets, (("total",), summary)]:
        click.echo(
            f"{' '.join(map(str, key))}: {bucket['games'].sum()} games, {len(bucket)} requests, "
            f"cost {bucket['cost'].sum():.1f}"
        )


def _planned(
    leagues: Sequence[str], seasons: Sequence[int] | None
) -> tuple[dict[str, pd.DataFrame], list[_Request], dict[str, pd.DataFrame]]:
    """Each league's stored rows, the requests its missing games need and its missing dome games.

    ``seasons`` None means each league's ``_FIRST_SEASON`` through the current year.
    """
    stored = {league: _stored(league) for league in leagues}
    plan, domes = [], {}
    for league in stored:
        default = range(_FIRST_SEASON[league], date.today().year + 1)
        league_plan, domes[league] = _plan(league, list(seasons or default), stored[league])
        plan.extend(league_plan)
    return stored, plan, domes


def backfill(
    leagues: Sequence[str],
    seasons: Sequence[int] | None = None,
    max_cost: float = _DEFAULT_MAX_COST,
) -> str:
    """Store the archived forecasts the leagues' files lack, up to ``max_cost`` calls.

    Args:
        leagues: Of ``NFL`` and ``MLB``.
        seasons: Seasons to read; None reads each league's first season through this year.
        max_cost: Open-Meteo calls this run may spend.

    Returns:
        The run's one-line summary: requests, cost and new rows by league.

    Raises:
        click.ClickException: Open-Meteo's rate limit is spent. Rows so far are written.
        requests.RequestException: A schedule or forecast request failed otherwise.
    """
    stored, plan, domes = _planned(leagues, seasons)
    held = {league: [_dome_rows(games)] if len(games) else [] for league, games in domes.items()}
    added = {league: len(games) for league, games in domes.items()}
    made, spent, stopped = 0, 0.0, ""
    try:
        for request in tqdm(plan, desc="weather history", unit="request"):
            if spent >= max_cost:
                stopped = f"; stopped at --max-cost {max_cost:g}, rerun tomorrow"
                break
            rows, cost = _fetch(request)
            held[request.league].append(rows)
            added[request.league] += len(rows)
            made, spent = made + 1, spent + cost
            if made % _WRITE_EVERY == 0:
                _flush(stored, held)
            time.sleep(cost * _SECONDS_PER_CALL)
    finally:
        _flush(stored, held)
    counts = " ".join(f"{league}={count}" for league, count in added.items())
    return f"weather-history: {made} requests, cost {spent:.1f}, new rows {counts}{stopped}"


@click.command()
@click.option(
    "--league",
    "leagues",
    multiple=True,
    type=click.Choice(_LEAGUES, case_sensitive=False),
    help="League to backfill; repeatable. Defaults to both.",
)
@click.option(
    "--season",
    "seasons",
    multiple=True,
    type=int,
    help="Season to backfill; repeatable. Defaults to each league's first season ("
    + ", ".join(f"{league} {season}" for league, season in _FIRST_SEASON.items())
    + ") through the current year.",
)
@click.option(
    "--max-cost",
    default=_DEFAULT_MAX_COST,
    show_default=True,
    help="Stop once the run has spent this many Open-Meteo calls.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the plan, its cost and the dome rows; request nothing from Open-Meteo.",
)
def weather_history(
    leagues: tuple[str, ...], seasons: tuple[int, ...], max_cost: float, dry_run: bool
) -> None:
    """Store the archived pre-game forecast of NFL and MLB games already played."""
    leagues = leagues or _LEAGUES
    if dry_run:
        _, plan, domes = _planned(leagues, seasons)
        _echo_plan(plan, domes)
        return
    click.echo(backfill(leagues, seasons, max_cost))
