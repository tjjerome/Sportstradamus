"""The NHL's play-by-play store: every played game's events, its final score and its start.

``play_store`` keeps the files: the two frames :mod:`pbp` reads off a game's play-by-play,
``events`` and ``games``, and ``box``, the events' sum by player and period (``pbp.box``).
"""

from collections.abc import Iterable

import pandas as pd

from sportstradamus.simulation import play_store
from sportstradamus.simulation.hockey import pbp

_FRAMES = {
    "games": pbp.GAME_DTYPES,
    "box": pbp.BOX_DTYPES,
    play_store.EVENTS: pbp.EVENT_DTYPES,
}
_GAMELOG_COLUMNS = ["playerId", "position", *pbp.SKATER_STATS, *pbp.GOALIE_STATS]


def read(league: str, name: str) -> pd.DataFrame:
    """One of the store's frames: ``events``, ``games`` or ``box``, empty before the first game."""
    return play_store.read(league, name, _FRAMES[name])


def update(league: str, payloads: Iterable[tuple[str, dict]], gamelog: pd.DataFrame) -> int:
    """Add each game of ``payloads`` whose events sum to its gamelog rows (``play_store.add``).

    Args:
        league: The store's league.
        payloads: Each game's id and api-web payload, read one at a time; every game is in
            ``gamelog``.
        gamelog: The league's gamelog.

    Returns:
        How many games were stored.
    """
    played = dict(iter(gamelog.groupby(gamelog["gameId"].astype(str))[_GAMELOG_COLUMNS]))

    def parse(game_id: str, payload: dict) -> dict[str, pd.DataFrame] | str:
        events, games = pbp.parse(payload)
        counted = pbp.box(events, games)
        return pbp.reconcile(counted, events, games, played[game_id]) or {
            "games": games,
            "box": counted,
            play_store.EVENTS: events,
        }

    return play_store.add(league, payloads, parse, _FRAMES)
