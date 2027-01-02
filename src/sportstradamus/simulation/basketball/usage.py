"""The NBA's play-by-play store: every played game's events and who was on court.

``play_store`` keeps the files: the two frames :mod:`pbp` reads off a game's play-by-play,
``events`` and ``stints``, and ``box``, their sum by player and period (``pbp.box``): what a
scoring run reads, the events being some 200 MB a season in memory.
"""

from collections.abc import Iterable

import pandas as pd

from sportstradamus.helpers.io import LEAGUES_DIR, atomic_write_parquet, read_parquet_safe
from sportstradamus.simulation import play_store
from sportstradamus.simulation.basketball import pbp

_FRAMES = {
    "stints": pbp.STINT_DTYPES,
    "box": pbp.BOX_DTYPES,
    play_store.EVENTS: pbp.EVENT_DTYPES,
}
_GAMELOG_COLUMNS = ["GAME_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", *pbp.STATS]


def read_store(league: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The league's stored events and stints (``pbp.EVENT_DTYPES``, ``pbp.STINT_DTYPES``).

    Both are empty, with their columns, on a box whose store holds no game yet.
    """
    return tuple(play_store.read(league, name, _FRAMES[name]) for name in ("events", "stints"))


def read_box(league: str) -> pd.DataFrame:
    """The stored games' box by player and period (``pbp.BOX_DTYPES``); empty as ``read_store``."""
    return play_store.read(league, "box", pbp.BOX_DTYPES)


def update(league: str, payloads: Iterable[tuple[str, dict]], gamelog: pd.DataFrame) -> int:
    """Add each game of ``payloads`` whose events sum to its gamelog rows (``play_store.add``).

    Args:
        league: The store's league; its ``plays.RULES`` set the periods' lengths.
        payloads: Each game's id and ``PlayByPlayV3`` payload, read one at a time; every
            game is in ``gamelog``.
        gamelog: The league's gamelog, every game's rows: a name the feed writes in text is
            looked for among a team's players of any game.

    Returns:
        How many games were stored.
    """
    log = gamelog[_GAMELOG_COLUMNS]
    names, played = pbp.team_names(log), dict(iter(log.groupby("GAME_ID")))

    refused_scores = []

    def parse(game_id: str, payload: dict) -> dict[str, pd.DataFrame] | str:
        events, stints = pbp.parse(payload, played[game_id], names, league)
        reason = pbp.reconcile(events, stints, played[game_id])
        if reason:
            # A disputed player credit does not erase the scoreboard at the horn.
            if league == "NBA":
                refused_scores.append(
                    events.loc[
                        events["kind"].eq("period end"),
                        ["game_id", "period", "away_score", "home_score"],
                    ]
                )
            return reason
        return {
            "stints": stints,
            "box": pbp.box(events, stints),
            play_store.EVENTS: events,
        }

    stored = play_store.add(league, payloads, parse, _FRAMES)
    if refused_scores:
        path = LEAGUES_DIR / league.lower() / "pbp_refused_scores.parquet"
        scores = pd.concat([read_parquet_safe(path), *refused_scores], ignore_index=True)
        atomic_write_parquet(scores.drop_duplicates(["game_id", "period"], keep="last"), path)
    return stored
