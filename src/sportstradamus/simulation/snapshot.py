"""A run's simulated games as the board's snapshot holds them: one row a game."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from sportstradamus.helpers.io import SIM_GAME_KEYS
from sportstradamus.simulation.anchor import even_line, weighed_counts
from sportstradamus.simulation.run import Simulated

# A game line a row holds the distribution of, and what it counts of the (away, home) score.
LINES = {
    "Total": np.array([1, 1]),
    "Spread": np.array([-1, 1]),
    "Away": np.array([1, 0]),
    "Home": np.array([0, 1]),
}
# What a row holds of the full game, then again of the first segment under ``First ``.
SEGMENT_COLUMNS = [
    "Away Score",
    "Home Score",
    "Home Win",
    "Tie",
    "Total",
    *(f"{line} {part}" for line in LINES for part in ("Values", "Mass")),
]
COLUMNS = [
    *SIM_GAME_KEYS,
    "Away",
    "Home",
    "Book Away",
    "Book Home",
    *SEGMENT_COLUMNS,
    *(f"First {column}" for column in SEGMENT_COLUMNS),
]


def game_rows(games: Mapping[tuple[str, str], tuple[str, Simulated]]) -> pd.DataFrame:
    """One row a simulated game, as its simulated games read weighed to the book's line.

    Args:
        games: Each game's offer date and simulated games, by league code and game id.

    Returns:
        ``COLUMNS``. ``Game`` is the board's key of a game: its teams' codes, sorted, with a
        slash between. ``Book Away`` and ``Book Home`` are the book's team totals the games
        were weighed to, NaN where no book quotes the game. Then, for the full game and again
        for the first segment (``First ...``): the mean scores, the chance the home team leads
        and the chance of a tie, ``Total`` (the line the total is as likely to go over as
        under), and for each of ``LINES`` its whole-number ``Values``, rising, with the
        ``Mass`` of weight on each. ``Spread`` is the home score less the away score.
    """
    rows = []
    for (league, _), (date, simulated) in games.items():
        draws, weights = simulated.draws, simulated.weights
        away, home = draws.teams
        book = (np.nan, np.nan) if simulated.book is None else simulated.book
        row = [league, date, "/".join(sorted(draws.teams)), away, home, *book]
        for score in (draws.score, draws.first_score):
            spread = score[:, 1] - score[:, 0]
            row += [*(weights @ score), weights @ (spread > 0), weights @ (spread == 0)]
            row.append(even_line(score.sum(axis=1), weights))
            for counted in LINES.values():
                row += weighed_counts(score @ counted, weights)
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)
