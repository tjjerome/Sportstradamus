"""Vectorized draws the engines share: one draw per simulated game, in a few array operations.

A fitted distribution over a small integer support is held as a quantile row
(``quantile_rows``), so a draw is one column of the row the game's situation selects.

Every draw takes its uniform numbers from the caller. An engine hands each simulated game the
same block of uniforms at each event whatever happened before, so two runs of one seed that
differ only in a team's strength stay in step, and the difference between them is the
strength and not the noise.
"""

import numpy as np

# Columns of a quantile row. A draw's probabilities are exact to 1 / this, which keeps a
# one-in-a-thousand outcome (a 70-yard run) in the table.
QUANTILE_COLUMNS = 2048


def quantile_rows(pmf: np.ndarray, columns: int = QUANTILE_COLUMNS) -> np.ndarray:
    """Quantile rows of distributions over ``0..size-1``, for ``draw_values``.

    Args:
        pmf: Probabilities on the last axis; each row sums to 1.
        columns: Equally likely values kept per row.

    Returns:
        int16 array, the last axis replaced by ``columns`` support indices in ascending order:
        column k holds the row's quantile at (k + 0.5) / columns.
    """
    flat = pmf.reshape(-1, pmf.shape[-1])
    cumulative = np.cumsum(flat, axis=1)
    levels = (np.arange(columns) + 0.5) / columns
    rows = [np.searchsorted(row / row[-1], levels) for row in cumulative]
    return np.asarray(rows, dtype=np.int16).reshape(*pmf.shape[:-1], columns)


def draw_values(rows: np.ndarray, cell: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """One value per entry of ``cell``, from that cell's quantile row at ``uniform``."""
    return rows[cell, (uniform * rows.shape[-1]).astype(np.intp)]


def cumulative_rows(weights: np.ndarray) -> np.ndarray:
    """Cumulative probabilities along the last axis, ready for ``draw_category``.

    The last column is pinned to 1 so a uniform draw below 1 always lands on a category, even
    where rounding left the running sum a hair short.
    """
    cumulative = np.cumsum(weights, axis=-1, dtype=np.float64)
    cumulative /= cumulative[..., -1:]
    cumulative[..., -1] = 1.0
    return cumulative.astype(np.float32)


def draw_category(cumulative: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """Category index per row: the first whose cumulative probability exceeds ``uniform``."""
    return (uniform[:, None] >= cumulative).sum(axis=1)


def scale_odds(prob: np.ndarray, odds_ratio: float | np.ndarray) -> np.ndarray:
    """``prob`` with its odds multiplied by ``odds_ratio`` (a shift on the logit scale)."""
    scaled = prob * odds_ratio
    return scaled / (1.0 - prob + scaled)


def round_randomly(values: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """Integers whose mean is ``values``: each rounds up with chance equal to its fraction."""
    return np.floor(values + uniform).astype(np.int32)
