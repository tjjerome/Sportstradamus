"""Read a game/player pair's dependence from matched simulation outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri

from sportstradamus.game_lines import game_results
from sportstradamus.prediction import pair_correlation
from sportstradamus.prediction.joint import pair_excess
from sportstradamus.simulation.draws import market_values, stat_weights
from sportstradamus.simulation.run import Simulated

# Quantile evaluation and rho inversion need outcomes observed on both sides.
_CHANCE_LIMIT = 1e-5
# Twelve halvings resolve a rho to under 0.0005 on the copula's admissible range.
_HALVINGS = 12


def _player_outcomes(simulated: Simulated, prop: dict, players: dict) -> np.ndarray | None:
    draws = simulated.draws
    at = players.get(prop["Player"])
    if at is None:
        return None
    weights = stat_weights(prop["Stat"], draws.stats, draws.scoring)
    if weights is None:
        return None
    values, share = market_values(draws, np.asarray([at]), weights, simulated.weights)
    value = values[:, 0]
    outcomes = np.where(np.isclose(value, prop["Line"]), 0, np.sign(value - prop["Line"]))
    if prop["Bet"] == "Under":
        outcomes = -outcomes
    return np.where(share[:, 0] > 0, outcomes, 0)


def _game_outcomes(simulated: Simulated, line: dict) -> np.ndarray | None:
    scores = simulated.draws.scores(line["Game Window"])
    if scores is None:
        return None
    if simulated.draws.teams[1] != line["Team"]:
        scores = scores[:, ::-1]
    return game_results(line, *scores.T)


def _outcome_arrays(
    simulated: Simulated, offers: pd.DataFrame, eligible: np.ndarray, *, game: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    indices = []
    players = {name: i for i, name in enumerate(simulated.draws.players)}
    for index, offer in zip(
        offers.index[eligible], offers.loc[eligible].to_dict("records"), strict=True
    ):
        outcome = (
            _game_outcomes(simulated, offer)
            if game
            else _player_outcomes(simulated, offer, players)
        )
        if outcome is not None:
            indices.append(index)
            rows.append(outcome)
    outcomes = np.asarray(rows)
    return (
        np.asarray(indices, dtype=int),
        (outcomes > 0).astype("float32"),
        (outcomes != 0).astype("float32"),
    )


def simulated_pair_rhos(
    simulated: Simulated,
    offers: pd.DataFrame,
    missing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Invert the Gaussian copula on weighted same-draw wins with pushes removed."""
    is_line = offers["Game Market"].notna().to_numpy()
    games, gw, gv = _outcome_arrays(simulated, offers, is_line & missing.any(axis=1), game=True)
    props, pw, pv = _outcome_arrays(simulated, offers, ~is_line & missing.any(axis=1), game=False)
    if not len(games) or not len(props):
        return None

    mass = simulated.weights.astype("float32")
    joint_valid = (gv * mass) @ pv.T
    with np.errstate(divide="ignore", invalid="ignore"):
        left = ((gw * mass) @ pv.T) / joint_valid
        right = ((gv * mass) @ pw.T) / joint_valid
        both = ((gw * mass) @ pw.T) / joint_valid
    good = np.logical_and.reduce(
        (
            missing[np.ix_(games, props)],
            left > _CHANCE_LIMIT,
            right > _CHANCE_LIMIT,
            left < 1 - _CHANCE_LIMIT,
            right < 1 - _CHANCE_LIMIT,
        )
    )
    a, b = ndtri(left[good]), ndtri(right[good])
    target = both[good] - left[good] * right[good]
    low = np.full(len(target), -pair_correlation.RHO_MAX)
    high = -low
    for _ in range(_HALVINGS):
        middle = (low + high) / 2
        below = pair_excess(a, b, middle) < target
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    row, col = np.nonzero(good)
    return games[row], props[col], (low + high) / 2
