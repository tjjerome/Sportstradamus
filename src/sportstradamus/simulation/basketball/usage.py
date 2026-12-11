"""The play-by-play store: every played game's events and who was on court, by league.

``data/leagues/<league>/pbp_events.parquet`` and ``pbp_stints.parquet`` hold the two frames
:mod:`pbp` reads off a game's play-by-play, for the games whose events sum to the gamelog's
box score, and ``pbp_box.parquet`` their sum by player and period (``pbp.box``): what a
scoring run reads, the events being some 200 MB a season in memory. ``pbp_refused.parquet``
holds one row each time a game's events did not sum, with the reason.
:func:`update` adds games from their payloads: ``stats.pair_links.update`` hands it each
night's, off the one fetch both stores share, and ``admin backfill-play-by-play`` the past's.
Each box keeps its own store; no sync carries it.
"""

from collections.abc import Iterable

import pandas as pd

from sportstradamus.helpers.io import LEAGUES_DIR, _atomic_write_parquet
from sportstradamus.simulation.basketball import pbp
from sportstradamus.spiderLogger import logger

# Times a game is refused before the store stops asking for it. The league corrects a box
# score within days, so a game that still fails after a few nights is a parse failure, and
# fetching it nightly would spend the fetch's budget on nothing. Deleting
# ``pbp_refused.parquet`` makes the store ask again.
MAX_TRIES = 3
_REFUSED_DTYPES = {"game_id": "object", "reason": "object"}
_GAMELOG_COLUMNS = ["GAME_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", *pbp.STATS]


def read_store(league: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The league's stored events and stints (``pbp.EVENT_DTYPES``, ``pbp.STINT_DTYPES``).

    Both are empty, with their columns, on a box whose store holds no game yet.
    """
    return _read(league, "events", pbp.EVENT_DTYPES), _read(league, "stints", pbp.STINT_DTYPES)


def read_box(league: str) -> pd.DataFrame:
    """The stored games' box by player and period (``pbp.BOX_DTYPES``); empty as ``read_store``."""
    return _read(league, "box", pbp.BOX_DTYPES)


def lacking(league: str, games: Iterable[str]) -> set[str]:
    """Those of ``games`` the store still asks for: not held, nor refused ``MAX_TRIES`` times."""
    held = _read(league, "events", {"game_id": "object"})["game_id"]
    tries = _read(league, "refused", _REFUSED_DTYPES)["game_id"].value_counts()
    return set(games) - set(held) - set(tries.index[tries >= MAX_TRIES])


def update(league: str, payloads: Iterable[tuple[str, dict]], gamelog: pd.DataFrame) -> int:
    """Add each game of ``payloads`` to the store whose events sum to its gamelog rows.

    A game the store holds is passed over. One that does not reconcile
    (``pbp.reconcile``) is logged with the reason and recorded as refused, not stored: a
    later call tries it again, since a box score is corrected for days after its game.

    Args:
        league: The store's league; its ``pbp.PERIOD_SECONDS`` set the periods' lengths.
        payloads: Each game's id and ``PlayByPlayV3`` payload, read one at a time; every
            game is in ``gamelog``.
        gamelog: The league's gamelog, every game's rows: a name the feed writes in text is
            looked for among a team's players of any game.

    Returns:
        How many games were stored.
    """
    events, stints = read_store(league)
    held = set(events["game_id"])
    log = gamelog[_GAMELOG_COLUMNS]
    names, played = pbp.team_names(log), dict(iter(log.groupby("GAME_ID")))
    kept, refused = [], []
    for game_id, payload in payloads:
        if game_id in held:
            continue
        parsed = pbp.parse(payload, played[game_id], names, league)
        reason = pbp.reconcile(*parsed, played[game_id])
        if reason:
            logger.warning(f"{league} play-by-play of game {game_id} not stored: {reason}")
            refused.append((game_id, reason))
            continue
        kept.append(parsed)
    if kept:
        new_events, new_stints = (
            pd.concat(frames, ignore_index=True) for frames in zip(*kept, strict=True)
        )
        new = {
            "stints": pd.concat([stints, new_stints], ignore_index=True),
            "box": pd.concat(
                [read_box(league), pbp.box(new_events, new_stints)], ignore_index=True
            ),
            # The events last: a game is held once they are written, so the rest must be too.
            "events": pd.concat([events, new_events], ignore_index=True),
        }
        for name, frame in new.items():
            _atomic_write_parquet(frame, _path(league, name))
    if refused:
        tried = pd.DataFrame(refused, columns=list(_REFUSED_DTYPES))
        earlier = _read(league, "refused", _REFUSED_DTYPES)
        _atomic_write_parquet(
            pd.concat([earlier, tried], ignore_index=True), _path(league, "refused")
        )
    return len(kept)


def _path(league: str, name: str):
    return LEAGUES_DIR / league.lower() / f"pbp_{name}.parquet"


def _read(league: str, name: str, dtypes: dict[str, str]) -> pd.DataFrame:
    """The ``dtypes`` columns of a file of the store, empty on a box yet to write it."""
    try:
        return pd.read_parquet(_path(league, name), columns=list(dtypes))
    except FileNotFoundError:
        return pd.DataFrame(columns=list(dtypes)).astype(dtypes)
