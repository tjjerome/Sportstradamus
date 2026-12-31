"""Prophecy prose: per-offer "the case" strings and per-entry headlines.

Both ``attach_*`` functions are pure (no I/O, no archive, no network), deterministic,
and produce the prose the dashboard reads verbatim from the parquet snapshots
(``Why`` on ``current_offers``, ``Thesis`` on ``current_parlays``). A wording is picked
by an md5 of the legs and their ``Date`` — never ``random`` — so a given snapshot
always renders the same copy.

Game shape (shootout / grind / blowout / coinflip ...) is read from the offer
columns ``O/U`` (raw game total) and ``Moneyline``. In this snapshot
``Moneyline`` is the team's *implied win probability* in ``(0, 1)`` (not American
odds): the favorite is the side nearer 1.0 and ``max|p - 0.5|`` over a game's
offers measures how lopsided the matchup is.
"""

from sportstradamus.prediction.stories.context import build_game_context
from sportstradamus.prediction.stories.menu import build_game_stories
from sportstradamus.prediction.stories.thesis import attach_parlay_theses
from sportstradamus.prediction.stories.why import attach_offer_why

# Bumping this reshuffles every persisted headline once, because the md5 variant
# index moves with the bank; ``user_slips.parquet`` headlines stay frozen.
STORIES_VERSION: str = "p8"

__all__ = [
    "STORIES_VERSION",
    "attach_offer_why",
    "attach_parlay_theses",
    "build_game_context",
    "build_game_stories",
]
