"""Live DFS scrapers: Underdog Fantasy (:mod:`.underdog`) and Sleeper (:mod:`.sleeper`).

These are the two DFS platforms still scraped directly. Sportsbook odds
(DraftKings, FanDuel, Pinnacle, Caesars, etc.) are ingested via the Odds
API in :mod:`sportstradamus.moneylines`.
"""

from sportstradamus.books.sleeper import get_sleeper
from sportstradamus.books.underdog import get_ud

# The apps a board scores, Underdog first: the order the curves pool their lines in and
# every stage after scoring reads them.
PLATFORMS: tuple[str, ...] = ("Underdog", "Sleeper")

__all__ = ["PLATFORMS", "get_sleeper", "get_ud"]
