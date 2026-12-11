"""The NBA as a scoring run simulates it: the league, its games, and a game's inputs as of a moment.

The names in ``__all__`` are what ``sportstradamus.simulation`` asks of a league.
"""

from functools import cache

import pandas as pd

from sportstradamus.helpers.io import LINEUP_CAPTURE_DIR, newest_capture
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.history import listed_roster
from sportstradamus.simulation.basketball.inputs import BasketballInputs, League, build_inputs
from sportstradamus.simulation.basketball.league import (
    KNOWN_STATUSES,
    LEAGUE,
    TEAM_TOTAL_BAND,
    due,
    held_fit,
    load,
    refit,
    resolved,
    shares_at,
    stored_games,
    update,
)
from sportstradamus.simulation.inputs import Game, as_of, listed_statuses
from sportstradamus.stats import StatsNBA, nba_client
from sportstradamus.stats.nba import TEAM_ABBR_FIXUPS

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

# How far ahead of a game the boards post its players, at the longest: tomorrow's games. A
# night further out is fifteen more stored games that the next injury report simulates again.
PREWARM_AHEAD = pd.Timedelta(days=1)
# The schedule's code for a team by the code a board gives it. Underdog names the Clippers
# LA (its Lakers are LAL), the Knicks NY and the Spurs SA.
BOARD_TEAMS = {**TEAM_ABBR_FIXUPS, "LA": "LAC"}
# The lead of a schedule game id by the part of the season it belongs to: the regular season,
# the playoffs, the play-in and the Cup final. The preseason and the All-Star game, which the
# gamelog and the store never hold, lead otherwise.
_COUNTED = {"002": False, "004": True, "005": True, "006": False}
_LINEUP_COLUMNS = ["game_id", "team", "person_id", "roster_status"]


def stats() -> StatsNBA:
    """The NBA's ``Stats`` with the gamelog a scoring run holds, nothing written.

    For a reader that must not write the gamelog, as a run's ``update`` does.
    """
    stat_data = StatsNBA()
    stat_data.load()
    return stat_data


def games(stat_data: StatsNBA) -> list[Game]:
    """The season's games as the league's schedule lists them, played or not.

    The season is the newer of the one ``stat_data`` holds and its gamelog's newest: a
    ``Stats`` no update has run on still holds the season its code names.
    """
    return _scheduled(max(stat_data.season, stat_data.gamelog["SEASON_YEAR"].max()))


@cache
def _scheduled(season: str) -> list[Game]:
    """``ScheduleLeagueV2``'s games of ``season``, read once a process: every platform asks."""
    listed = []
    for game in nba_client.schedule_games(LEAGUE, season):
        kind, away, home = (
            game["gameId"][:3],
            game["awayTeam"]["teamTricode"],
            game["homeTeam"]["teamTricode"],
        )
        # A knockout game names no teams until its bracket settles.
        if kind not in _COUNTED or not (away and home):
            continue
        start = pd.to_datetime(game["gameDateTimeUTC"], utc=True).tz_localize(None)
        listed.append(
            Game(
                LEAGUE,
                game["gameId"],
                pd.Timestamp(game["gameDateEst"][:10]),
                int(season[:4]),
                TEAM_ABBR_FIXUPS.get(away, away),
                TEAM_ABBR_FIXUPS.get(home, home),
                _COUNTED[kind],
                None if pd.isna(start) else start,
            )
        )
    return listed


def inputs(league: League, game: Game, at: pd.Timestamp) -> BasketballInputs:
    """A game's inputs as a run at ``at`` can know them.

    Its roster is ``history.listed_roster`` under the newest injury report the run could
    read, at the play shares of the run's lead on the tip (``league.shares_at``). Whoever
    the league's own lineup sheet lists inactive sits, whatever the report says: the sheet
    is posted within the hour before a tip, after the report's last word.
    """
    history = league.history
    report = pd.concat(
        [_inactive(game, at), resolved(history, listed_statuses(LEAGUE, at))], ignore_index=True
    )
    lead = None if game.start is None else game.start - at
    shares = shares_at(league.rates["play_share"], lead)
    return build_inputs(league, game, listed_roster(history, game, report, shares))


def _inactive(game: Game, at: pd.Timestamp) -> pd.DataFrame:
    """Whom the newest lineup capture a run at ``at`` could read lists inactive for ``game``.

    Returns:
        ``team``, ``player id`` and ``status``, "Out"; no rows where no capture holds the game.
    """
    capture = newest_capture(LINEUP_CAPTURE_DIR / LEAGUE, at)
    if capture is None:
        return pd.DataFrame(columns=["team", "player id", "status"])
    sheet = pd.read_parquet(capture, columns=_LINEUP_COLUMNS)
    out = sheet[(sheet["game_id"] == game.game_id) & (sheet["roster_status"] == "Inactive")]
    return pd.DataFrame(
        {
            "team": out["team"].replace(TEAM_ABBR_FIXUPS).astype(object),
            "player id": out["person_id"].astype("int64"),
            "status": "Out",
        }
    )
