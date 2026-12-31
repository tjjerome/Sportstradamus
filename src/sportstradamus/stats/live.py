"""The live leagues' ``Stats``, each loaded for a scoring run.

The caller updates each league's gamelog from its API, and a league whose constructor, load or
update raises sits the run out. It is not scored on the gamelog as cached, because the day's
schedule arrives only with an update: without it every player reads as away and an MLB hitter
faces no pitcher, on a board that would look like any other.
"""

from sportstradamus.helpers import odds_budget
from sportstradamus.stats.base import Stats
from sportstradamus.stats.mlb import StatsMLB
from sportstradamus.stats.nba import StatsNBA
from sportstradamus.stats.nfl import StatsNFL
from sportstradamus.stats.nhl import StatsNHL
from sportstradamus.stats.wnba import StatsWNBA

# Named beside its class: a league whose constructor raises has no instance to name it.
LIVE_LEAGUES: tuple[tuple[str, type[Stats]], ...] = (
    ("NBA", StatsNBA),
    ("NFL", StatsNFL),
    ("WNBA", StatsWNBA),
    ("MLB", StatsMLB),
    ("NHL", StatsNHL),
)


def load_live(league: str, cls: type[Stats]) -> Stats | None:
    """Construct and load ``league``'s ``Stats``; None when the league is not live.

    Its gamelog is as cached until the caller updates it.
    """
    struct = cls()
    struct.load()
    if not odds_budget.league_is_live(league, struct.season_start):
        return None
    return struct
