"""A game's simulated box scores, and how a market is read off them."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GameDraws:
    """Every simulated game of one matchup.

    ``box`` and ``score`` are the full game; the ``first_`` pair is the same simulated games
    cut at the end of the league's first segment (first half, period or inning).

    Attributes:
        league: League code.
        teams: Away team, then home team.
        players: Player names, in ``box``'s player order.
        stats: Base stat names under the gamelog's spelling, in ``box``'s stat order.
        box: (simulations, players, stats) counts.
        first_box: The same at the first segment's end.
        score: (simulations, 2) points, away then home.
        first_score: The same at the first segment's end.
        played: (simulations, players) whether the player was active in that simulated game.
    """

    league: str
    teams: tuple[str, str]
    players: tuple[str, ...]
    stats: tuple[str, ...]
    box: np.ndarray
    first_box: np.ndarray
    score: np.ndarray
    first_score: np.ndarray
    played: np.ndarray
