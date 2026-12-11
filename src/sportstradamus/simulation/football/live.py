"""The NFL as a scoring run simulates it: the league, its games, and a game's inputs as of a moment.

The names in ``__all__`` are what ``sportstradamus.simulation`` asks of a league.
"""

import pandas as pd

from sportstradamus.collectors.weather import nfl_kickoffs
from sportstradamus.helpers import remove_accents
from sportstradamus.simulation.football import usage
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import listed_roster
from sportstradamus.simulation.football.inputs import FootballInputs, League, build_inputs
from sportstradamus.simulation.football.league import (
    KNOWN_STATUSES,
    due,
    held_fit,
    load,
    refit,
    stored_games,
    update,
)
from sportstradamus.simulation.football.weather import in_weather
from sportstradamus.simulation.inputs import Game, as_of, listed_statuses
from sportstradamus.stats import StatsNFL
from sportstradamus.stats.weather_features import forecast_weather

# The names ``simulation.LEAGUES`` asks of every league's module, so each lists the same.
# pylint: disable=duplicate-code
__all__ = [
    "BOARD_TEAMS",
    "KNOWN_STATUSES",
    "PREWARM_AHEAD",
    "TEAM_TOTAL_BAND",
    "as_of",
    "due",
    "games",
    "held_fit",
    "inputs",
    "load",
    "refit",
    "simulate",
    "stats",
    "stored_games",
    "update",
]
# pylint: enable=duplicate-code

# How far ahead of a game the boards post its players, at the longest: a week's whole slate.
PREWARM_AHEAD = pd.Timedelta(days=7)
# Every board names an NFL team by the schedule's code.
BOARD_TEAMS: dict[str, str] = {}
# The lowest and the highest team total a book quotes before a game. Two seasons of archived
# quotes ran from 9 to 40 before kickoff; those taken while a game is played run far outside.
TEAM_TOTAL_BAND = (6.0, 45.0)


def stats() -> StatsNFL:
    """The NFL's ``Stats`` with the gamelog and schedule a scoring run holds, nothing written.

    For a reader that must not write the gamelog, as a run's ``update`` does.
    """
    stat_data = StatsNFL()
    stat_data.load()
    stat_data.schedule = stat_data.fetch_schedule()
    return stat_data


def games(stat_data: StatsNFL) -> list[Game]:
    """The season's games as ``stat_data``'s schedule lists them, played or not."""
    # Only an update that reached its schedule fetched one: none under ``reflect
    # --skip-update``, off season, or after an update that failed early.
    if stat_data.schedule.empty:
        stat_data.schedule = stat_data.fetch_schedule()
    schedule = stat_data.schedule
    return [
        Game(
            "NFL",
            row.game_id,
            pd.Timestamp(row.gameday),
            row.season,
            row.away_team,
            row.home_team,
            row.game_type != "REG",
            None if pd.isna(kickoff) else kickoff,
        )
        for row, kickoff in zip(schedule.itertuples(), nfl_kickoffs(schedule), strict=True)
    ]


def inputs(league: League, game: Game, at: pd.Timestamp) -> FootballInputs:
    """A game's inputs as a run at ``at`` can know them.

    Its roster is ``history.listed_roster`` under the newest injury report the run could
    read, and its weather the newest forecast it could. The report names a player by team
    and name, so a row counts for the gamelog's player of that name only on that team: a
    linebacker's listing never sits the quarterback who shares his name.
    """
    history = league.history
    report = listed_statuses("NFL", at)
    ids = dict(zip(history.names.map(remove_accents), history.names.index, strict=True))
    report = report.assign(
        team=report["team"].replace(usage.TEAM_CODES), **{"player id": report["name"].map(ids)}
    )
    listed = listed_roster(history, game, report, league.rates["play_share"])
    return in_weather(
        build_inputs(league, game, listed),
        forecast_weather("NFL", at),
        game.game_id,
        league.rates["weather"],
    )
