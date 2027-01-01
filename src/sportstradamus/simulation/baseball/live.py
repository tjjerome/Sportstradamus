"""MLB as a scoring run simulates it: the league, its games, and a game's inputs as of a moment.

The names in ``__all__`` are what ``sportstradamus.simulation`` asks of a league.
"""

from dataclasses import replace
from functools import cache

import pandas as pd
import statsapi

from sportstradamus.helpers import ABBR_MAP
from sportstradamus.helpers.text import mlb_game_is_over
from sportstradamus.simulation import inputs as shared
from sportstradamus.simulation.baseball import usage
from sportstradamus.simulation.baseball.engine import simulate
from sportstradamus.simulation.baseball.history import LEAGUE
from sportstradamus.simulation.baseball.inputs import BaseballInputs, League, build_inputs
from sportstradamus.simulation.baseball.league import (
    TEAM_TOTAL_BAND,
    due,
    held_fit,
    load,
    refit,
    stored_games,
    update,
)
from sportstradamus.simulation.baseball.lineups import cards_at
from sportstradamus.simulation.inputs import Game, listed_statuses
from sportstradamus.simulation.past import resolved
from sportstradamus.stats import StatsMLB
from sportstradamus.stats.mlb import MLB_POSTSEASON_GAME_TYPES, MLB_SPORT_ID, mlb_team_abbr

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
# The days of schedule read past today: the games a run or its pre-warm may be asked for.
_AHEAD = pd.Timedelta(days=7)
# The injury report's team codes to the gamelog's, where they differ.
TEAM_CODES = ABBR_MAP | {"CHW": "CWS"}
# Report statuses that leave a player's game open; any other listed status sits him.
GAME_TIME_STATUSES = ("Day-To-Day",)
# The statuses the injury report captures have held. One new to them sits its player too,
# which the health check asks someone to confirm.
KNOWN_STATUSES = (*GAME_TIME_STATUSES, "Out", "Suspension")
# The game types the gamelog holds: the regular season and each postseason round.
_REGULAR = "R"
_LOGGED = (_REGULAR, *MLB_POSTSEASON_GAME_TYPES)


def stats() -> StatsMLB:
    """MLB's ``Stats`` with the gamelog a scoring run holds, nothing written.

    For a reader that must not write the gamelog, as a run's ``update`` does.
    """
    stat_data = StatsMLB()
    stat_data.load()
    return stat_data


def games(stat_data: StatsMLB) -> list[Game]:
    """The season's games the gamelog holds, and those the league lists for the week from today."""
    log = stat_data.gamelog.drop_duplicates("gameId")
    year = pd.to_datetime(log["gameDate"]).dt.year
    log = log[year == year.max()]
    starts = usage.read(LEAGUE, "games").set_index("game_id")["start"]
    starts = log["gameId"].astype(str).map(starts)
    played = [
        Game(
            LEAGUE,
            str(game_id),
            pd.Timestamp(day),
            pd.Timestamp(day).year,
            *((opponent, team) if home else (team, opponent)),
            kind != _REGULAR,
            None if pd.isna(start) else start,
        )
        for game_id, day, team, opponent, home, kind, start in zip(
            log["gameId"],
            log["gameDate"],
            log["team"],
            log["opponent"],
            log["home"],
            log["game type"],
            starts,
            strict=True,
        )
    ]
    held = {game.game_id for game in played}
    today = f"{pd.Timestamp.now(shared.GAME_DAY_ZONE):%Y-%m-%d}"
    return played + [game for game in _scheduled(today) if game.game_id not in held]


@cache
def _scheduled(day: str) -> list[Game]:
    """The games statsapi lists for the week from ``day``, read once a process.

    Both reads give up at the timeout ``stats.mlb`` binds to statsapi's ``get``.
    """
    teams = statsapi.get("teams", {"sportId": MLB_SPORT_ID})
    listed = statsapi.schedule(start_date=day, end_date=f"{pd.Timestamp(day) + _AHEAD:%Y-%m-%d}")
    return [
        Game(
            LEAGUE,
            str(game["game_id"]),
            pd.Timestamp(game["game_date"]),
            pd.Timestamp(game["game_date"]).year,
            mlb_team_abbr(teams, game["away_id"]),
            mlb_team_abbr(teams, game["home_id"]),
            game["game_type"] != _REGULAR,
            pd.Timestamp(game["game_datetime"]).tz_localize(None),
        )
        for game in listed
        if game["game_type"] in _LOGGED and not mlb_game_is_over(game["status"])
    ]


def as_of(league: League, day: pd.Timestamp) -> League:
    """``inputs.as_of``, the pitchers', bullpens' and orders' games cut as the batters' are."""
    known = shared.as_of(league, day)
    cut = {
        name: frame[frame["game_date"] < day]
        for name in ("pitchers", "pens", "orders")
        for frame in (getattr(league.history, name),)
    }
    return replace(known, history=replace(known.history, **cut))


def inputs(league: League, game: Game, at: pd.Timestamp) -> BaseballInputs:
    """A game's inputs as a run at ``at`` can know them: its cards are ``lineups.cards_at``'s."""
    report = resolved(league.history.names, listed_statuses(LEAGUE, at), TEAM_CODES)
    sitting = report.loc[~report["status"].isin(GAME_TIME_STATUSES), "player id"].dropna()
    half_life = league.rates["half_life"]["order"]
    return build_inputs(league, game, cards_at(league.history, game, sitting, half_life, at))
