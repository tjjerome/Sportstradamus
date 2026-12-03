"""Rates from counts: what the simulation expects, given how much it has seen.

A table cell or a player's rate is a count pulled toward a wider one, in proportion to how
little was seen (``pulled``). A count that the field or the clock cut short is put back to
what it would have been (``uncensored``).
"""

import numpy as np


def tally(cells: np.ndarray, values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Events per cell and value: ``shape`` is the cell grid plus the value axis."""
    n_values = shape[-1]
    flat = np.bincount(cells * n_values + values, minlength=int(np.prod(shape)))
    return flat.reshape(shape).astype(float)


def pulled(counts: np.ndarray, toward: np.ndarray, prior: float | np.ndarray) -> np.ndarray:
    """Each cell's distribution on the last axis, pulled toward ``toward`` by ``prior`` events."""
    return (counts + prior * toward) / (counts.sum(axis=-1, keepdims=True) + prior)


def pooled(counts: np.ndarray, axis: int | tuple[int, ...], prior: float) -> np.ndarray:
    """``pulled`` toward the cells pooled over ``axis``."""
    pool = counts.sum(axis=axis, keepdims=True)
    return pulled(counts, pool / pool.sum(axis=-1, keepdims=True), prior)


def uncensored(
    cells: np.ndarray, values: np.ndarray, cut_short: np.ndarray, shape: tuple[int, ...]
) -> np.ndarray:
    """Events per cell and value, with one that was cut short counted as lasting longer.

    Kaplan-Meier. A touchdown from d yards out shows only that the play was worth d or more;
    a snap the half ended on shows only that the next would have come later than that. Such an
    event counts as at risk up to its value and never as an outcome of exactly that value.
    Counted plainly, a table mixes plays the goal line (or the clock) stopped with plays it
    did not, and a draw from it scores too rarely from far out or ends a half too soon.

    Args:
        cells: Cell index per event.
        values: Support index of what was recorded.
        cut_short: Whether the record is a lower bound.
        shape: The cell grid plus the value axis.

    Returns:
        Each cell's distribution times its events, so ``pooled`` can pull a sparse cell. Mass
        past the largest value seen whole sits on the last value of the support.
    """
    whole = tally(cells[~cut_short], values[~cut_short], shape)
    at_risk = whole + tally(cells[cut_short], values[cut_short], shape)
    at_risk = np.cumsum(at_risk[..., ::-1], axis=-1)[..., ::-1]
    hazard = np.divide(whole, at_risk, out=np.zeros_like(whole), where=at_risk > 0)
    survival = np.cumprod(1 - hazard, axis=-1)
    reached = np.concatenate([np.ones_like(survival[..., :1]), survival[..., :-1]], axis=-1)
    distribution = reached * hazard
    distribution[..., -1] += survival[..., -1]
    return distribution * at_risk[..., :1]
