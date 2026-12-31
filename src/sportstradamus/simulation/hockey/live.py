"""The NHL as a scoring run simulates it: the league, its games, and a game's inputs as of a moment.

The names in ``__all__`` are what ``sportstradamus.simulation`` asks of a league.
"""

from dataclasses import replace
from functools import cache

import pandas as pd

from sportstradamus.helpers import team_code
from sportstradamus.simulation import inputs as shared
from sportstradamus.simulation.hockey import usage
from sportstradamus.simulation.hockey.engine import simulate
from sportstradamus.simulation.hockey.inputs import HockeyInputs, League, build_inputs
from sportstradamus.simulation.hockey.league import (
    KNOWN_STATUSES,
    LEAGUE,
    TEAM_CODES,
    TEAM_TOTAL_BAND,
    due,
    held_fit,
    load,
    refit,
    roster_at,
    stored_games,
    update,
)
from sportstradamus.simulation.inputs import Game, listed_statuses
from sportstradamus.simulation.past import resolved
from sportstradamus.stats import StatsNHL
from sportstradamus.stats.game_starts import NHL_SCHEDULE_URL, scraper
from sportstradamus.stats.nhl import LOGGED_GAME_TYPES, game_type
from sportstradamus.stats.nhl_reports import game_season

# The names ``simulation.LEAGUES`` asks of every league's module, so each lists the same.
# pylint: disable=duplicate-code
__all__ = [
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

# How far ahead of a game the boards post its players, at the longest: tomorrow's games.
PREWARM_AHEAD = pd.Timedelta(days=1)
# ``stats.nhl.game_type`` of a playoff game.
_PLAYOFF = 3


def stats() -> StatsNHL:
    """The NHL's ``Stats`` with the gamelog a scoring run holds, nothing written.

    For a reader that must not write the gamelog, as a run's ``update`` does.
    """
    stat_data = StatsNHL()
    stat_data.load()
    return stat_data


def games(stat_data: StatsNHL) -> list[Game]:
    """The season's games the gamelog holds, and those the league lists for the week from today."""
    log = stat_data.gamelog.drop_duplicates("gameId")
    log = log[game_season(log["gameId"]) == game_season(log["gameId"].max())]
    starts = usage.read(LEAGUE, "games").set_index("game_id")["start"]
    starts = log["gameId"].astype(str).map(starts)
    played = [
        _game(
            row.gameId,
            row.gameDate,
            *((row.opponent, row.team) if row.home else (row.team, row.opponent)),
            None if pd.isna(start) else start,
        )
        for row, start in zip(log.itertuples(), starts, strict=True)
    ]
    held = {game.game_id for game in played}
    today = f"{pd.Timestamp.now(shared.GAME_DAY_ZONE):%Y-%m-%d}"
    return played + [game for game in _scheduled(today) if game.game_id not in held]


@cache
def _scheduled(day: str) -> list[Game]:
    """The games api-web lists for the week from ``day``, read once a process."""
    return [
        _game(
            game["id"],
            listed["date"],
            *(team_code(LEAGUE, game[side]["abbrev"]) for side in ("awayTeam", "homeTeam")),
            pd.Timestamp(game["startTimeUTC"]).tz_localize(None),
        )
        for listed in scraper.get(NHL_SCHEDULE_URL.format(day=day))["gameWeek"]
        for game in listed["games"]
        if game_type(game["id"]) in LOGGED_GAME_TYPES
    ]


def _game(number: int, day: str, away: str, home: str, start: pd.Timestamp | None) -> Game:
    """The ``Game`` of a game id, which says its season and whether it is a playoff one."""
    return Game(
        LEAGUE,
        str(number),
        pd.Timestamp(day),
        game_season(number),
        away,
        home,
        game_type(number) == _PLAYOFF,
        start,
    )


def as_of(league: League, day: pd.Timestamp) -> League:
    """``inputs.as_of``, the goalies' games cut as the skaters' are."""
    known = shared.as_of(league, day)
    goalies = league.history.goalies
    goalies = goalies[goalies["game_date"] < day]
    return replace(known, history=replace(known.history, goalies=goalies))


def inputs(league: League, game: Game, at: pd.Timestamp) -> HockeyInputs:
    """A game's inputs as a run at ``at`` can know them: its roster is ``league.roster_at``'s."""
    report = resolved(league.history.names, listed_statuses(LEAGUE, at), TEAM_CODES)
    return build_inputs(league, game, roster_at(league, game, report, at))
