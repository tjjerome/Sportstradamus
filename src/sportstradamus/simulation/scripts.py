"""A game's scripts, and how a leg or several together fare inside each.

A script is a way the game can go: who wins, how high it scores, how far apart it ends. Each
is cut from the game's own simulated games, so no league needs a threshold of its own.
``pair_reads`` is the plain read of two legs together, kept nightly for the pair table.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.helpers.io import SCRIPT_COLS
from sportstradamus.simulation.anchor import even_line
from sportstradamus.simulation.draws import market_values, quantiles, ranked, stat_weights
from sportstradamus.simulation.run import Simulated

# What ``pair_reads`` says of two legs.
PAIR_COLUMNS = [
    "player_a",
    "market_a",
    "line_a",
    "player_b",
    "market_b",
    "line_b",
    "teammates",
    "sim_a",
    "sim_b",
    "sim_both",
    "effective",
]
# The masks that read as one script, a win, and which of the game's teams each is.
_WINNER = {"away_wins": 0, "home_wins": 1}
# The shares of a game's simulated games that end closer than a tight one and further apart
# than a lopsided one.
_TIGHT, _LOPSIDED = 0.25, 0.75
# A script is named only when it lifts the legs' chance by this much: the best of six scripts
# read on 10,000 simulated games carries about 0.02 of noise.
_LIFT_FLOOR = 0.05
# A script holding less of the legs' weight than this is not read: a chance inside a tenth of
# 10,000 games is good to about 0.015.
_MIN_MASS = 0.10


@dataclass(frozen=True)
class ScriptRead:
    """How some legs fare together: overall, and inside the script that lifts them most.

    Attributes:
        chance: The chance every leg wins, over the simulated games none pushes or sits in.
        script: The script with the largest lift, "" where none clears the floor: ``wins``,
            ``high_total``, ``low_total``, ``lopsided`` or ``tight``.
        script_chance: The same chance inside that script, NaN without one.
        mark: That script's threshold, NaN without one.
        team: The team that wins in a ``wins`` script, else "".
    """

    chance: float
    script: str = ""
    script_chance: float = np.nan
    mark: float = np.nan
    team: str = ""


@dataclass(frozen=True)
class GameScripts:
    """One game's scripts over its simulated games.

    Attributes:
        simulated: The game's simulated games.
        masks: By script, (simulations,) whether the simulated game follows it.
        marks: The threshold a script is cut at: the total of ``high_total`` and
            ``low_total``, the margin of ``lopsided`` and ``tight``. A win has none.
        players: Each listed player's place in the box.
    """

    simulated: Simulated
    masks: Mapping[str, np.ndarray]
    marks: Mapping[str, float]
    players: Mapping[str, int]

    def read(self, legs: Sequence[Mapping]) -> ScriptRead | None:
        """How ``legs`` fare together in one game, and the script that lifts them most.

        Args:
            legs: Player legs of the game, each as ``leg_outcomes`` reads one.

        Returns:
            None where a leg cannot be read or no simulated game has every leg live.
        """
        outcomes = [leg_outcomes(self.simulated, leg, self.players) for leg in legs]
        if any(outcome is None for outcome in outcomes):
            return None
        outcomes = np.asarray(outcomes)
        live = self.simulated.weights * (outcomes != 0).all(axis=0)
        if not live.any():
            return None
        won = live * (outcomes > 0).all(axis=0)
        chance = won.sum() / live.sum()
        best, lift = ScriptRead(chance), _LIFT_FLOOR
        for key, mask in self.masks.items():
            inside = live @ mask
            if inside < _MIN_MASS * live.sum():
                continue
            script_chance = (won @ mask) / inside
            if script_chance - chance >= lift:
                lift = script_chance - chance
                best = _named(self, key, chance, script_chance)
        return best

    def lifted(self, legs: Sequence[Mapping]) -> dict[str, list[int]]:
        """By script, the legs it lifts past the floor, each read alone, most lifted first.

        Args:
            legs: Legs of the game, each as ``leg_outcomes`` reads one; one it cannot read is
                lifted by no script.

        Returns:
            Each script's positions in ``legs``; a script that lifts none is left out.
        """
        read = [
            (at, outcome)
            for at, leg in enumerate(legs)
            if (outcome := leg_outcomes(self.simulated, leg, self.players)) is not None
        ]
        if not read:
            return {}
        at = np.asarray([position for position, _ in read])
        outcomes = np.asarray([outcome for _, outcome in read])
        live = (outcomes != 0) * self.simulated.weights
        won = (outcomes > 0) * self.simulated.weights
        masks = np.asarray(list(self.masks.values()), dtype=float).T
        mass = live.sum(axis=1)
        inside = live @ masks
        with np.errstate(invalid="ignore", divide="ignore"):
            lift = (won @ masks) / inside - (won.sum(axis=1) / mass)[:, None]
        lifts = np.where(
            (inside >= _MIN_MASS * mass[:, None]) & (lift >= _LIFT_FLOOR), lift, np.nan
        )
        out = {}
        for column, key in enumerate(self.masks):
            hit = ~np.isnan(lifts[:, column])
            if hit.any():
                out[key] = at[hit][np.argsort(-lifts[hit, column], kind="stable")].tolist()
        return out


def game_scripts(simulated: Simulated) -> GameScripts:
    """The six scripts of one game, cut from its own simulated games."""
    draws, weights = simulated.draws, simulated.weights
    margin = draws.score[:, 1] - draws.score[:, 0]
    total = draws.score.sum(axis=1)
    line = even_line(total, weights)
    gap = np.abs(margin)
    close, wide = quantiles(
        *ranked(gap[:, None], (weights / weights.sum())[:, None]), np.array([_TIGHT, _LOPSIDED])
    )[:, 0]
    return GameScripts(
        simulated,
        masks={
            "away_wins": margin < 0,
            "home_wins": margin > 0,
            "high_total": total > line,
            "low_total": total < line,
            "lopsided": gap >= wide,
            "tight": gap <= close,
        },
        marks={
            "high_total": line,
            "low_total": line,
            "lopsided": float(wide),
            "tight": float(close),
        },
        players={name: at for at, name in enumerate(draws.players)},
    )


def leg_outcomes(
    simulated: Simulated, leg: Mapping, players: Mapping[str, int]
) -> np.ndarray | None:
    """(simulations,) one player leg's result: 1 a win, -1 a loss, 0 a push or a game he sits.

    Args:
        simulated: The game's simulated games.
        leg: ``Player``, ``Stat`` (the market under the gamelog's name), ``Line`` and ``Bet``.
        players: Each listed player's place in the box.

    Returns:
        None where the game does not list the player or its box cannot form the market.
    """
    draws = simulated.draws
    at = players.get(leg["Player"])
    if at is None:
        return None
    weights = stat_weights(leg["Stat"], draws.stats, draws.scoring)
    if weights is None:
        return None
    values, share = market_values(draws, np.asarray([at]), weights, simulated.weights)
    value = values[:, 0]
    outcomes = np.where(np.isclose(value, leg["Line"]), 0, np.sign(value - leg["Line"]))
    if leg["Bet"] == "Under":
        outcomes = -outcomes
    return np.where(share[:, 0] > 0, outcomes, 0)


def pair_reads(simulated: Simulated, legs: pd.DataFrame) -> pd.DataFrame:
    """Each two of a game's player legs on two players, as its simulated games read both.

    Args:
        simulated: The game's simulated games.
        legs: The legs, each as ``leg_outcomes`` reads one. A leg it cannot read is left out.

    Returns:
        A row a pair: ``player``, ``market`` and ``line`` of each leg (``_a``, ``_b``),
        ``teammates``, and over the simulated games neither leg pushes or sits in (a pair
        with none is left out): ``sim_a`` and ``sim_b``, each leg's chance of a win,
        ``sim_both``, the chance both win, and ``effective``, those games' effective number.
    """
    draws = simulated.draws
    players = {name: at for at, name in enumerate(draws.players)}
    read = [
        (leg, outcome)
        for leg in legs.to_dict("records")
        if (outcome := leg_outcomes(simulated, leg, players)) is not None
    ]
    if not read:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    kept = pd.DataFrame([leg for leg, _ in read])
    outcomes = np.asarray([outcome for _, outcome in read])
    live, won = (outcomes != 0).astype(float), (outcomes > 0).astype(float)
    weights = simulated.weights
    mass = (live * weights) @ live.T
    names = kept["Player"].to_numpy()
    side = draws.side[kept["Player"].map(players).to_numpy()]
    first, second = np.triu_indices(len(kept), 1)
    paired = (names[first] != names[second]) & (mass[first, second] > 0)
    a, b = first[paired], second[paired]
    return pd.DataFrame(
        {
            "player_a": names[a],
            "market_a": kept["Stat"].to_numpy()[a],
            "line_a": kept["Line"].to_numpy()[a],
            "player_b": names[b],
            "market_b": kept["Stat"].to_numpy()[b],
            "line_b": kept["Line"].to_numpy()[b],
            "teammates": side[a] == side[b],
            "sim_a": ((won * weights) @ live.T)[a, b] / mass[a, b],
            "sim_b": ((live * weights) @ won.T)[a, b] / mass[a, b],
            "sim_both": ((won * weights) @ won.T)[a, b] / mass[a, b],
            # The effective number of weighted games, (sum w)^2 / sum w^2, pair by pair.
            "effective": mass[a, b] ** 2 / ((live * weights**2) @ live.T)[a, b],
        },
        columns=PAIR_COLUMNS,
    )


def _named(scripts: GameScripts, key: str, chance: float, script_chance: float) -> ScriptRead:
    if key not in _WINNER:
        return ScriptRead(chance, key, script_chance, scripts.marks[key])
    winner = scripts.simulated.draws.teams[_WINNER[key]]
    return ScriptRead(chance, "wins", script_chance, team=winner)


def offer_reads(
    games: Mapping[tuple[str, str, str], GameScripts], offers: pd.DataFrame
) -> pd.DataFrame:
    """``SCRIPT_COLS`` for a board's offers, on their index: each player offer read alone.

    Args:
        games: Each simulated game's scripts by league, date and the board's ``Game``.
        offers: The board: ``League``, ``Date``, ``Game``, ``Market Level``, and what
            ``leg_outcomes`` reads of a leg.

    Returns:
        A blank ``Script`` and NaN beside it for a game line, an offer of a game not
        simulated, and an offer no script lifts.
    """
    # By position: a board of several platforms repeats its row labels.
    reads = [("", np.nan, np.nan, "")] * len(offers)
    for at, leg in enumerate(offers.to_dict("records")):
        scripts = games.get((leg["League"], str(leg["Date"]), leg["Game"]))
        if scripts is None or leg["Market Level"] != "player":
            continue
        found = scripts.read([leg])
        if found is not None and found.script:
            reads[at] = (found.script, found.script_chance, found.mark, found.team)
    return pd.DataFrame(reads, index=offers.index, columns=SCRIPT_COLS)
