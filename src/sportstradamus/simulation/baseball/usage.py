"""MLB's play-by-play store: every played game's plays, its final score and its start.

``play_store`` keeps the files, the three frames :mod:`pbp` reads off a game's play-by-play:
``events``, ``games`` and ``box``.
"""

from collections.abc import Iterable

import pandas as pd

from sportstradamus.simulation import play_store
from sportstradamus.simulation.baseball import pbp

_FRAMES = {
    "games": pbp.GAME_DTYPES,
    "box": pbp.BOX_DTYPES,
    play_store.EVENTS: pbp.EVENT_DTYPES,
}
_GAMELOG_COLUMNS = ["playerId", "team", "home", *pbp.FIRM_STATS]


def read(league: str, name: str) -> pd.DataFrame:
    """One of the store's frames: ``events``, ``games`` or ``box``, empty before the first game."""
    return play_store.read(league, name, _FRAMES[name])


def update(league: str, payloads: Iterable[tuple[str, dict]], gamelog: pd.DataFrame) -> int:
    """Add each game of ``payloads`` whose plays sum to its gamelog rows (``play_store.add``).

    Args:
        league: The store's league.
        payloads: Each game's id and stats API ``playByPlay`` payload, read one at a time;
            every game is in ``gamelog``.
        gamelog: The league's gamelog.

    Returns:
        How many games were stored.
    """
    played = dict(iter(gamelog.groupby(gamelog["gameId"].astype(str))[_GAMELOG_COLUMNS]))

    def parse(game_id: str, payload: dict) -> dict[str, pd.DataFrame] | str:
        rows = played[game_id]
        sides = rows.drop_duplicates("team").set_index("home")["team"]
        parsed = pbp.parse(game_id, payload, sides[False], sides[True])
        if isinstance(parsed, str):
            return parsed
        events, games, counted = parsed
        return pbp.reconcile(counted, rows) or {
            "games": games,
            "box": counted,
            play_store.EVENTS: events,
        }

    return play_store.add(league, payloads, parse, _FRAMES)
