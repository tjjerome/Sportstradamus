"""Read a game's own simulated games into its legs' correlations.

The pair table (``pair_correlation``) reads two legs off games already played. The game's
simulated games read the same two legs off this game: who starts, how the team plays, what the
books make of it. ``with_simulation`` serves the mix of the two that settled games support.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from sportstradamus.prediction import pair_correlation, team_legs
from sportstradamus.prediction.joint import implied_rho
from sportstradamus.simulation.run import Simulated
from sportstradamus.simulation.scripts import leg_outcomes, pair_chances

# Inverting the copula needs each outcome seen on both sides.
_CHANCE_LIMIT = 1e-5


def with_simulation(
    C: np.ndarray,
    offers: pd.DataFrame,
    simulated: Simulated,
    mix: Mapping[str, pair_correlation.Mix],
) -> np.ndarray:
    """``C`` with the game's simulated games read in.

    Two players' legs take the league's fitted mix of the table and the simulation, each leg of
    a pair the simulation cannot read keeping the table's. A game line beside a player's leg
    takes the simulation's read only where the table has none.

    Args:
        C: Leg-by-leg correlations off the pair table, NaN where it names no entry.
        offers: The legs, in ``C``'s order.
        simulated: The game's simulated games.
        mix: The league's weights by scope (``pair_correlation.mixes``), empty before any.
    """
    players = {name: at for at, name in enumerate(simulated.draws.players)}
    legs = offers.to_dict("records")
    outcomes = [leg_outcomes(simulated, leg, players) for leg in legs]
    read = np.array([at for at, outcome in enumerate(outcomes) if outcome is not None], dtype=int)
    if len(read) < 2:
        return C
    chances = pair_chances(np.asarray([outcomes[at] for at in read]), simulated.weights)
    first, second = np.triu_indices(len(read), 1)
    pairs = tuple(part[first, second] for part in chances)
    first, second = read[first], read[second]
    out = C.copy()

    def write(which: np.ndarray, rho: np.ndarray) -> None:
        out[first[which], second[which]] = out[second[which], first[which]] = rho

    is_line = np.array([team_legs.is_line(leg) for leg in legs])
    unnamed = (is_line[first] != is_line[second]) & np.isnan(C[first, second])
    one, other, both, _ = pairs
    live = np.minimum(one, other) > _CHANCE_LIMIT
    unnamed &= live & (np.maximum(one, other) < 1 - _CHANCE_LIMIT)
    write(
        unnamed,
        implied_rho(one[unnamed], other[unnamed], both[unnamed], pair_correlation.RHO_MAX),
    )

    names, teams = offers["Player"].to_numpy(), offers["Team"].to_numpy()
    two_players = ~is_line[first] & ~is_line[second] & (names[first] != names[second])
    scope = np.where(teams[first] == teams[second], "team", "opp")
    for name, weights in mix.items():
        own = np.flatnonzero(two_players & (scope == name))
        eta = pair_correlation.simulated_eta(*(part[own] for part in pairs))
        own, eta = own[~np.isnan(eta)], eta[~np.isnan(eta)]
        write(own, pair_correlation.mixed(C[first[own], second[own]], eta, weights))
    return out
