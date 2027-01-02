"""A basketball league as a scoring run simulates it: its games, and a game's inputs as of a moment.

One engine serves the NBA and the WNBA. ``LEAGUES`` holds, for each, what
``sportstradamus.simulation`` asks of a league's module.
"""

from functools import cache, partial
from types import SimpleNamespace

import pandas as pd

from sportstradamus.helpers.frames import concat_rows
from sportstradamus.helpers.io import LINEUP_CAPTURE_DIR, newest_capture
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.history import listed_roster
from sportstradamus.simulation.basketball.inputs import BasketballInputs, League, build_inputs
from sportstradamus.simulation.basketball.league import (
    KNOWN_STATUSES,
    TEAM_TOTAL_BAND,
    due,
    held_fit,
    load,
    refit,
    stored_games,
    update,
)
from sportstradamus.simulation.basketball.pbp import TEAM_CODES
from sportstradamus.simulation.inputs import Game, as_of, listed_statuses
from sportstradamus.simulation.past import at_lead, resolved
from sportstradamus.stats import StatsNBA, StatsWNBA, nba_client

# How far ahead of a game the boards post its players, at the longest: tomorrow's games. A
# night further out is fifteen more stored games that the next injury report simulates again.
PREWARM_AHEAD = pd.Timedelta(days=1)
# Whether a schedule game is a postseason one, by the lead of its id: the NBA's regular season,
# playoffs, play-in and Cup final; the WNBA's regular season, playoffs and Commissioner's Cup
# final. The preseason and the All-Star game, which the gamelog and the store never hold, lead
# otherwise.
_COUNTED = {
    "NBA": {"002": False, "004": True, "005": True, "006": False},
    "WNBA": {"102": False, "104": True, "105": False},
}
_STATS = {"NBA": StatsNBA, "WNBA": StatsWNBA}
_LINEUP_COLUMNS = ["game_id", "team", "person_id", "roster_status"]


def stats(code: str) -> StatsNBA:
    """A league's ``Stats`` with the gamelog a scoring run holds, nothing written.

    For a reader that must not write the gamelog, as a run's ``update`` does.
    """
    stat_data = _STATS[code]()
    stat_data.load()
    return stat_data


def games(stat_data: StatsNBA) -> list[Game]:
    """The season's games as the league's schedule lists them, played or not.

    The season is the newer of the one ``stat_data`` holds and its gamelog's newest: a
    ``Stats`` no update has run on still holds the season its code names. The NBA names a
    season "2026-27" and the WNBA by its year, which its ``Stats`` holds as a number.
    """
    season = max(str(stat_data.season), stat_data.gamelog["SEASON_YEAR"].max())
    return _scheduled(stat_data.league, season)


@cache
def _scheduled(code: str, season: str) -> list[Game]:
    """``ScheduleLeagueV2``'s games of ``season``, read once a process: every platform asks."""
    listed, counted, codes = [], _COUNTED[code], TEAM_CODES[code]
    for game in nba_client.schedule_games(code, season):
        kind, away, home = (
            game["gameId"][:3],
            game["awayTeam"]["teamTricode"],
            game["homeTeam"]["teamTricode"],
        )
        # A knockout game names no teams until its bracket settles.
        if kind not in counted or not (away and home):
            continue
        start = pd.to_datetime(game["gameDateTimeUTC"], utc=True).tz_localize(None)
        listed.append(
            Game(
                code,
                game["gameId"],
                pd.Timestamp(game["gameDateEst"][:10]),
                int(season[:4]),
                codes.get(away, away),
                codes.get(home, home),
                counted[kind],
                None if pd.isna(start) else start,
            )
        )
    return listed


def inputs(league: League, game: Game, at: pd.Timestamp) -> BasketballInputs:
    """A game's inputs as a run at ``at`` can know them.

    Its roster is ``history.listed_roster`` under the newest injury report the run could
    read, at the play shares of the run's lead on the tip (``past.at_lead``). Whoever
    the league's own lineup sheet lists inactive sits, whatever the report says: the sheet
    is posted within the hour before a tip, after the report's last word. The WNBA's sheet is
    not captured, so nobody sits by one there.
    """
    history, code = league.history, game.league
    listed = resolved(history.names, listed_statuses(code, at), TEAM_CODES[code])
    # A sheet that lists nobody out for the game has no row, and its column types no say.
    report = concat_rows([_inactive(game, at), listed], ignore_index=True)
    lead = None if game.start is None else game.start - at
    shares = at_lead(league.rates["play_share"], lead)
    return build_inputs(league, game, listed_roster(history, game, report, shares))


def _inactive(game: Game, at: pd.Timestamp) -> pd.DataFrame:
    """Whom the newest lineup capture a run at ``at`` could read lists inactive for ``game``.

    Returns:
        ``team``, ``player id`` and ``status``, "Out"; no rows where no capture holds the game.
    """
    capture = newest_capture(LINEUP_CAPTURE_DIR / game.league, at)
    if capture is None:
        return pd.DataFrame(columns=["team", "player id", "status"])
    sheet = pd.read_parquet(capture, columns=_LINEUP_COLUMNS)
    out = sheet[(sheet["game_id"] == game.game_id) & (sheet["roster_status"] == "Inactive")]
    return pd.DataFrame(
        {
            "team": out["team"].replace(TEAM_CODES[game.league]).astype(object),
            "player id": out["person_id"].astype("int64"),
            "status": "Out",
        }
    )


# What ``simulation.LEAGUES`` asks of a league's module, for each league the engine serves.
# Whatever is handed a ``Stats`` or a game reads its league off it; only what is handed
# neither is bound to a league here.
LEAGUES = {
    code: SimpleNamespace(
        KNOWN_STATUSES=KNOWN_STATUSES,
        PREWARM_AHEAD=PREWARM_AHEAD,
        TEAM_TOTAL_BAND=TEAM_TOTAL_BAND[code],
        as_of=as_of,
        due=due,
        games=games,
        held_fit=partial(held_fit, code),
        inputs=inputs,
        load=load,
        refit=refit,
        simulate=simulate,
        stats=partial(stats, code),
        stored_games=partial(stored_games, code),
        update=update,
    )
    for code in _STATS
}
