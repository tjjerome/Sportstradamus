"""The play-by-play stores' files: each league's parsed games, and those that would not parse.

``data/leagues/<league>/pbp_<name>.parquet`` holds each frame a league's parse reads off a
game's play-by-play, for the games that reconcile with the gamelog's box score, and
``pbp_refused.parquet`` one row each time a game did not, with the reason. A league's ``usage``
module names its frames and adds games to them: ``stats.pair_links.update`` hands it each
night's payloads, off the one fetch both stores share, and ``admin backfill-play-by-play`` the
past's. Each box keeps its own store; no sync carries it.
"""

from collections.abc import Callable, Iterable, Mapping

import pandas as pd

from sportstradamus.helpers.io import LEAGUES_DIR, atomic_write_parquet, read_parquet_safe
from sportstradamus.helpers.plain_log import logger

# The frame every league's store keeps its events in: a game is held once its events are.
EVENTS = "events"
# Times a game is refused before the store stops asking for it. The league corrects a box
# score within days, so a game that still fails after a few nights is a parse failure, and
# fetching it nightly would spend the fetch's budget on nothing. Deleting
# ``pbp_refused.parquet`` makes the store ask again.
MAX_TRIES = 3
_REFUSED_DTYPES = {"game_id": "object", "reason": "object"}


def read(league: str, name: str, dtypes: Mapping[str, str]) -> pd.DataFrame:
    """The ``dtypes`` columns of one of a store's frames, empty on a box yet to write it."""
    try:
        return pd.read_parquet(_path(league, name), columns=list(dtypes))
    except FileNotFoundError:
        return pd.DataFrame(columns=list(dtypes)).astype(dtypes)


def lacking(league: str, games: Iterable[str]) -> set[str]:
    """Those of ``games`` the store still asks for: neither held nor given up on."""
    return set(games) - _held(league) - given_up(league)


def given_up(league: str) -> set[str]:
    """The games refused ``MAX_TRIES`` times; none for a league that keeps no such store."""
    tries = read(league, "refused", _REFUSED_DTYPES)["game_id"].value_counts()
    return set(tries.index[tries >= MAX_TRIES])


def add(
    league: str,
    payloads: Iterable[tuple[str, dict]],
    parse: Callable[[str, dict], dict[str, pd.DataFrame] | str],
    frames: Mapping[str, Mapping[str, str]],
) -> int:
    """Add each game of ``payloads`` to a store whose play-by-play reconciles.

    A game the store holds is passed over. One that does not reconcile is logged with the
    reason and recorded as refused, not stored: a later call tries it again, since a box
    score is corrected for days after its game.

    Args:
        league: The store's league.
        payloads: Each game's id and payload, read one at a time.
        parse: A game's frames by name, or why it is not fit to store.
        frames: The store's frames and their columns' types, ``EVENTS`` last: a game is held
            once its events are written, so the rest must be too.

    Returns:
        How many games were stored.
    """
    held = _held(league)
    kept, refused = [], []
    for game_id, payload in payloads:
        if game_id in held:
            continue
        parsed = parse(game_id, payload)
        if isinstance(parsed, str):
            logger.warning(f"{league} play-by-play of game {game_id} not stored: {parsed}")
            refused.append((game_id, parsed))
        else:
            kept.append(parsed)
    if kept:
        for name, dtypes in frames.items():
            _append(league, name, dtypes, [parsed[name] for parsed in kept])
    if refused:
        tried = pd.DataFrame(refused, columns=list(_REFUSED_DTYPES))
        _append(league, "refused", _REFUSED_DTYPES, [tried])
    return len(kept)


def stored_games(league: str, held: pd.Series) -> pd.DataFrame:
    """The games of a store whose gamelog names a game ``gameId`` and dates it ``gameDate``.

    Args:
        league: The league's code.
        held: The ids of the games the store holds.

    Returns:
        ``game_id`` and ``game_date``, the gamelog file's; no rows before the first store.
    """
    path = LEAGUES_DIR / league.lower() / "gamelog.parquet"
    log = read_parquet_safe(path, columns=["gameId", "gameDate"])
    games = log.reindex(columns=["gameId", "gameDate"]).drop_duplicates("gameId")
    ids = games["gameId"].astype(str)
    games = pd.DataFrame({"game_id": ids, "game_date": pd.to_datetime(games["gameDate"])})
    return games[ids.isin(held)]


def box_miss(
    counted: pd.DataFrame, played: pd.DataFrame, stats: list[str], most: float
) -> str | None:
    """The stat of a parsed game's box furthest from the gamelog's, where that is over ``most``.

    Args:
        counted: The game's box, by ``player``.
        played: The gamelog's rows held to ``stats``, by ``playerId``.
        stats: The stats both count.
        most: The largest miss a game is stored with.
    """
    logged = played.set_index(played["playerId"].astype(int))[stats]
    summed = counted.groupby("player")[stats].sum().reindex(logged.index, fill_value=0)
    miss = (summed - logged).abs().stack()
    if miss.max() > most:
        player, stat = miss.idxmax()
        return (
            f"{stat} of player {player} is {summed.at[player, stat]} in the play-by-play "
            f"and {logged.at[player, stat]:.0f} in the gamelog"
        )
    return None


def _append(league: str, name: str, dtypes: Mapping[str, str], new: list[pd.DataFrame]) -> None:
    frame = pd.concat([read(league, name, dtypes), *new], ignore_index=True)
    atomic_write_parquet(frame, _path(league, name))


def _held(league: str) -> set[str]:
    return set(read(league, EVENTS, {"game_id": "object"})["game_id"])


def _path(league: str, name: str):
    return LEAGUES_DIR / league.lower() / f"pbp_{name}.parquet"
