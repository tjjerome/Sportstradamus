"""A game's simulated games on disk, so a run simulates only the games its news changed.

One file a game: its simulated box scores, the strength they were simulated at, the engine's
own mean scores and the ``fingerprint`` of the inputs behind them. The book's line is no part
of the fingerprint: a line move weighs the stored games anew (``anchor.meet_book``) and
leaves them be.
"""

import hashlib
import json
import shutil
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from sportstradamus.helpers.io import SIM_DRAWS_DIR, _atomic_tmp
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.inputs import Game

_ARRAYS = ("side", "box", "first_box", "score", "first_score", "played", "tilt")
# What an engine whose strength speeds events through the game adds to its tilt.
_STREAMS = ("exposure", "loads")
# Deflate's quickest level: a box score is mostly zeros, so it leaves a game a quarter of its
# 20 MB for a fifth of a second. The default level takes a second for a twentieth less.
_DEFLATE_LEVEL = 1
_NAMES = ("teams", "players", "stats")


@dataclass(frozen=True)
class Stored:
    """A game's stored simulation.

    Attributes:
        draws: The simulated games.
        strength: (2,) the strength shift they were simulated at.
        own: (2,) the engine's mean scores at no shift.
        fingerprint: ``fingerprint`` of the inputs they were simulated from.
        simulated_at: When they were simulated.
    """

    draws: GameDraws
    strength: np.ndarray
    own: np.ndarray
    fingerprint: str
    simulated_at: pd.Timestamp


def fingerprint(inputs) -> str:
    """A digest of a game's inputs and of the simulation's own code.

    Two runs print alike only where they would simulate the same games: the same players at
    the same chances to play, shares, rates and tables, on the same engine.

    Args:
        inputs: An engine's inputs: a dataclass of arrays, names, numbers and other such
            dataclasses.
    """
    digest = hashlib.sha256(_code())
    _feed(digest, inputs)
    return digest.hexdigest()


def _feed(digest, value) -> None:
    if is_dataclass(value):
        value = {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, Mapping):
        for key in sorted(value):
            digest.update(str(key).encode())
            _feed(digest, value[key])
    elif isinstance(value, np.ndarray):
        digest.update(f"{value.dtype}{value.shape}".encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, tuple | list):
        for item in value:
            _feed(digest, item)
    else:
        digest.update(repr(value).encode())


@cache
def _code() -> bytes:
    """A digest of the simulation's source: games an older engine drew are not this one's."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        digest.update(path.read_bytes())
    return digest.digest()


def path_of(game: Game) -> Path:
    """Where ``game``'s simulation is stored."""
    return SIM_DRAWS_DIR / game.league / f"{game.date:%Y-%m-%d}" / f"{game.away}@{game.home}.npz"


def write(game: Game, stored: Stored) -> None:
    """Store a game's simulation, in place of any stored before."""
    draws = stored.draws
    about = {
        "league": draws.league,
        "scoring": draws.scoring,
        "fingerprint": stored.fingerprint,
        "simulated_at": stored.simulated_at.isoformat(),
        "score_windows": list(draws.extra_scores),
    }
    arrays = {
        "strength": stored.strength,
        "own": stored.own,
        "about": json.dumps(about),
        **{name: getattr(draws, name) for name in (*_ARRAYS, *_NAMES)},
        **{f"score_{window}": scores for window, scores in draws.extra_scores.items()},
        **{name: getattr(draws, name) for name in _STREAMS if draws.exposure is not None},
    }
    # ``np.savez_compressed``'s file at a level of its own choosing: ``np.load`` reads it.
    with (
        _atomic_tmp(path_of(game)) as tmp,
        zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=_DEFLATE_LEVEL) as archive,
    ):
        for name, array in arrays.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(array), allow_pickle=False)


def read(game: Game) -> Stored | None:
    """A game's stored simulation; None where none is stored."""
    try:
        file = np.load(path_of(game))
    except FileNotFoundError:
        return None
    with file:
        about = json.loads(str(file["about"]))
        try:
            arrays = {name: file[name] for name in _ARRAYS}
        except KeyError:
            # A file an engine before this one wrote: its games are not this engine's.
            return None
        draws = GameDraws(
            league=about["league"],
            scoring=about["scoring"],
            extra_scores={
                window: file[f"score_{window}"] for window in about.get("score_windows", [])
            },
            **arrays,
            **{name: file[name] for name in _STREAMS if name in file},
            **{name: tuple(file[name].tolist()) for name in _NAMES},
        )
        return Stored(
            draws=draws,
            strength=file["strength"],
            own=file["own"],
            fingerprint=about["fingerprint"],
            simulated_at=pd.Timestamp(about["simulated_at"]),
        )


def prune(today: pd.Timestamp) -> None:
    """Delete every stored simulation of a game dated before ``today``."""
    for day in SIM_DRAWS_DIR.glob("*/*"):
        if pd.Timestamp(day.name) < today.normalize():
            shutil.rmtree(day)
