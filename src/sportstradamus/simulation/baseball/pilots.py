"""What baseball's pilots say of how a side's strength moves each way a plate appearance ends.

A pilot is one past game simulated at no strength shift (``run.piloted``). Beside the game
as it was played and the book's line for it, the pilots show how much more often a side the
book has scoring more than its own players promise strikes out, walks and hits: each kind's
load.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from sportstradamus.simulation import anchor
from sportstradamus.simulation.baseball import plays as pl
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.inputs import Game

# What a unit of strength may add to the log rate of a kind: a strong side strikes out less
# and homers a good deal more.
LOADS = (-3.0, 5.0)


@dataclass
class PilotReads:
    """What each pilot told as it was run; ``keep`` then lets its box go.

    Attributes:
        counts: Per pilot, the (simulations, 2, ``plays.STREAMS``) plate appearances of each
            side that ended each way.
    """

    counts: list[np.ndarray] = field(default_factory=list)

    def keep(self, game: Game, pilot: GameDraws) -> GameDraws:
        """Read a pilot, and hand it back without its box."""
        counts = [
            pilot.box[:, pilot.side == side][:, :, pl.BATTED].sum(axis=1) for side in range(2)
        ]
        self.counts.append(np.stack(counts, axis=1).astype(np.int8))
        none = pilot.box[:, :0].copy()
        # The pilots number thousands, and a weight wants no more of an exposure than this.
        slim = pilot.exposure.astype(np.float32)
        return replace(pilot, box=none, first_box=none, exposure=slim)


def fit_loads(
    reads: PilotReads, pilots: Sequence[GameDraws], books: np.ndarray, played: np.ndarray
) -> np.ndarray:
    """Each kind's load: the log rate of it that a unit of the book's shift of a side's runs adds.

    Args:
        reads: What the pilots told.
        pilots: The pilots, at no strength shift.
        books: (games, 2) the book's closing team totals.
        played: (games, 2, ``plays.STREAMS``) each side's plate appearances that ended each
            way in the games played.

    Returns:
        (``plays.STREAMS``,) the loads. Only how they stand to one another tells: a side's
        strength is whatever shift of them meets the book's line.
    """
    shifts, expected = np.empty(books.shape), np.empty(played.shape)
    for at, (pilot, counts, book) in enumerate(zip(pilots, reads.counts, books, strict=True)):
        scores = pilot.score.astype(float)
        even = np.full(len(scores), 1 / len(scores))
        shifts[at] = np.log(anchor.as_means(book, scores.sum(axis=1), even) / scores.mean(axis=0))
        expected[at] = counts.mean(axis=0)
    return np.array(
        [
            anchor.fit_load(shifts, expected[..., kind], played[..., kind], LOADS)
            for kind in range(pl.STREAMS)
        ]
    )


def loaded(reads: PilotReads, pilots: Sequence[GameDraws], loads: np.ndarray) -> list[GameDraws]:
    """The pilots as games drawn under ``loads``: at no shift a load moves no draw."""
    return [
        replace(pilot, loads=loads, tilt=counts @ loads)
        for pilot, counts in zip(pilots, reads.counts, strict=True)
    ]
