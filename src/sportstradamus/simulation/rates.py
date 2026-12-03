"""Rates from counts: what the simulation expects, given how much it has seen.

A table cell or a player's rate is a count pulled toward a wider one, in proportion to how
little was seen (``pulled``, ``shrunk``), with recent games weighing more (``decayed_sums``).
A count that the field or the clock cut short is put back to what it would have been
(``uncensored``), and the share of a player who sits is handed to those who play
(``spread_absent``).
"""

import numpy as np
import pandas as pd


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


def shrunk(
    events: np.ndarray, trials: np.ndarray, toward: float | np.ndarray, prior: float
) -> np.ndarray:
    """A rate of ``events`` per trial, pulled toward ``toward`` by ``prior`` trials."""
    return (events + prior * toward) / (trials + prior)


def decayed_sums(history: pd.DataFrame, entity: str, half_life: float) -> pd.DataFrame:
    """Per entity, every numeric column summed over its rows, the newest weighing most.

    Args:
        history: One row per entity and game, oldest first.
        entity: Column naming the player or team.
        half_life: Games back at which a row weighs half what the newest does.

    Returns:
        The weighted sums, indexed by entity. A rate read off them is a ratio of two columns,
        so the weights need no normalizing.
    """
    back = history.groupby(entity).cumcount(ascending=False)
    weight = np.power(0.5, back / half_life)
    numbers = history.select_dtypes("number")
    return numbers.mul(weight, axis=0).groupby(history[entity]).sum()


def spread_absent(share: np.ndarray, active: np.ndarray, alike: np.ndarray) -> np.ndarray:
    """Each active player's share once the absent players' shares are handed round.

    An absent player's share goes to the active players in proportion to their own shares
    times how alike they are to him, so a receiver's targets go mostly to receivers.

    Args:
        share: (players,) or (games, players) each player's usual share.
        active: (games, players) whether he plays.
        alike: (players, players) how readily the row player's share passes to the column
            player; 0 between teams.

    Returns:
        (games, players) shares, 0 where a player sits. A team's shares sum to what they
        summed to before, wherever one of its players is there to take them.
    """
    takers = active * share
    vacated = ~active * share
    reach = takers @ alike.T
    handed = np.divide(vacated, reach, out=np.zeros_like(reach), where=reach > 0) @ alike
    return takers * (1 + handed)
