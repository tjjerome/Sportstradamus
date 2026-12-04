"""NFL games before they are played: the season's schedule, and a game's inputs as a run knows them."""

import pandas as pd

from sportstradamus.helpers import remove_accents
from sportstradamus.simulation.football import usage
from sportstradamus.simulation.football.history import listed_roster
from sportstradamus.simulation.football.inputs import FootballInputs, League, build_inputs
from sportstradamus.simulation.inputs import Game, listed_statuses
from sportstradamus.stats.base import Stats

# The lowest and the highest team total a book quotes before a game. Two seasons of archived
# quotes ran from 9 to 40 before kickoff; those taken while a game is played run far outside.
TEAM_TOTAL_BAND = (6.0, 45.0)


def games(stat_data: Stats) -> list[Game]:
    """The season's games as the schedule ``stat_data`` last fetched lists them, played or not."""
    return [
        Game(
            "NFL",
            row.game_id,
            pd.Timestamp(row.gameday),
            row.season,
            row.away_team,
            row.home_team,
            row.game_type != "REG",
        )
        for row in stat_data.schedule.itertuples()
    ]


def inputs(league: League, game: Game, at: pd.Timestamp) -> FootballInputs:
    """A game's inputs as a run at ``at`` can know them.

    Its roster is ``history.listed_roster`` under the newest injury report the run could
    read. The report names a player by team and name, so a row counts for the gamelog's
    player of that name only on that team: a linebacker's listing never sits the
    quarterback who shares his name.
    """
    history = league.history
    report = listed_statuses("NFL", at)
    ids = dict(zip(history.names.map(remove_accents), history.names.index, strict=True))
    report = report.assign(
        team=report["team"].replace(usage.TEAM_CODES), **{"player id": report["name"].map(ids)}
    )
    listed = listed_roster(history, game, report, league.rates["play_share"])
    return build_inputs(league, game, listed)
