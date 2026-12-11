"""A simulated game as the ``current_sim_games`` snapshot holds it, for the tests that read one.

Four simulated games stand behind the row, away score first: 24-21, 20-23, 17-21 and 20-27 at
weights 0.1, 0.4, 0.3 and 0.2, with first halves of 10-10, 7-13, 10-7 and 14-14.
"""

import numpy as np
import pandas as pd

from sportstradamus.simulation.snapshot import COLUMNS

_FULL = {
    "Away Score": 19.5,
    "Home Score": 23.0,
    "Home Win": 0.9,
    "Tie": 0.0,
    "Total": 43.0,
    "Total Values": np.array([38, 43, 45, 47]),
    "Total Mass": np.array([0.3, 0.4, 0.1, 0.2]),
    "Spread Values": np.array([-3, 3, 4, 7]),
    "Spread Mass": np.array([0.1, 0.4, 0.3, 0.2]),
    "Away Values": np.array([17, 20, 24]),
    "Away Mass": np.array([0.3, 0.6, 0.1]),
    "Home Values": np.array([21, 23, 27]),
    "Home Mass": np.array([0.4, 0.4, 0.2]),
}
_FIRST = {
    "Away Score": 9.6,
    "Home Score": 11.1,
    "Home Win": 0.4,
    "Tie": 0.3,
    "Total": 19.9,
    "Total Values": np.array([17, 20, 28]),
    "Total Mass": np.array([0.3, 0.5, 0.2]),
    "Spread Values": np.array([-3, 0, 6]),
    "Spread Mass": np.array([0.3, 0.3, 0.4]),
    "Away Values": np.array([7, 10, 14]),
    "Away Mass": np.array([0.4, 0.4, 0.2]),
    "Home Values": np.array([7, 10, 13, 14]),
    "Home Mass": np.array([0.3, 0.1, 0.4, 0.2]),
}


def sim_games(league: str = "NBA", book: tuple[float, float] = (19.0, 23.5)) -> pd.DataFrame:
    """The one-row snapshot of New York at Boston on 2026-12-04, in ``league``.

    Args:
        league: The row's league code.
        book: The books' away and home team totals; NaN where no book quotes the game.
    """
    row = {
        "League": league,
        "Date": "2026-12-04",
        "Game": "BOS/NYK",
        "Away": "NYK",
        "Home": "BOS",
        "Book Away": book[0],
        "Book Home": book[1],
        **_FULL,
        **{f"First {column}": value for column, value in _FIRST.items()},
    }
    return pd.DataFrame([row], columns=COLUMNS)
