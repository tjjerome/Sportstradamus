"""A player's role, his position and how much he plays, and the league's rates by it.

A player's rates go with his playing time as much as with his position: a reserve ends fewer
plays than a starter and assists a half as often. So a player is read beside the league's
players of his own role. Each league names its rates in a table (``Rates``): the count a rate
is of, the tries it is out of, and whether it is read beside the league's as an odds ratio (a
share of his own tries) or as a plain multiple.
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from sportstradamus.simulation.rates import (
    Fits,
    best_half_lives,
    decayed_before,
    pull_error,
    shrunk,
)

Rates = Mapping[str, tuple[str, str, bool]]
# Tries a role's rate is pulled toward its position's by: a role seen for thousands keeps
# its own, and one nobody was seen in reads its position's.
ROLE_PRIOR = 50.0


def tiers(time: pd.Series | np.ndarray, cuts: Sequence[float]) -> np.ndarray:
    """The tier of each playing time, 0 the smallest: ``cuts`` holds the least of each above it."""
    return np.searchsorted(cuts, time, side="right")


def role_rates(
    players: pd.DataFrame, rates: Rates, time: str, cuts: Sequence[float]
) -> dict[str, dict[str, float]]:
    """The league's rate by role (``roles``), of each of ``rates``.

    A night counts at the tier of its player's other games of the season, not its own: a
    night's playing time follows how it went, a cold shooter sitting early, and a rate by it
    would read every short night's player a poor shooter.

    Args:
        players: One row per player and game: ``player id``, ``season``, ``position``, the
            column ``time`` and the counts of ``rates``.
        rates: The league's rates of a player.
        time: The column of playing time.
        cuts: ``tiers``'.

    Returns:
        By rate, the league's by role: each position's tiers and those of ``other``, a player
        of no known position.
    """
    season = players.groupby(["player id", "season"])[time]
    others = (season.transform("sum") - players[time]) / (season.transform("size") - 1)
    # A player's only game of a season counts at the league's usual playing time, as ``roles``
    # counts a player with no game behind him.
    known = players.assign(tier=tiers(others.fillna(players[time].mean()), cuts))
    of_any = pd.concat([known, known.assign(position="other")])
    by_position, by_role = of_any.groupby("position"), of_any.groupby(["position", "tier"])
    every = pd.MultiIndex.from_product([by_position.size().index, range(len(cuts) + 1)])
    of_role = {}
    for name, (events, tries, _) in rates.items():
        whole = by_position[events].sum() / by_position[tries].sum()
        counted = by_role[[events, tries]].sum().reindex(every, fill_value=0.0)
        toward = whole.reindex(every.get_level_values(0)).to_numpy()
        role = shrunk(counted[events], counted[tries], toward, ROLE_PRIOR)
        of_role[name] = {f"{position} {tier}": value for (position, tier), value in role.items()}
    return of_role


def roles(
    position: pd.Series, sums: pd.DataFrame, time: str, cuts: Sequence[float], unseen: float
) -> pd.Series:
    """Each row's role: its position and the tier of the playing time its sums hold.

    Args:
        position: Each row's position, ``other`` for none known.
        sums: The rows' summed ``time`` and ``games``, row for row.
        time: The column of playing time.
        cuts: ``tiers``'.
        unseen: The playing time of a player with no game behind him: the league's usual.
    """
    usual = (sums[time] / sums["games"]).fillna(unseen)
    return position.to_numpy() + pd.Series(tiers(usual, cuts), position.index).map(" {}".format)


def beside_role(
    sums: pd.DataFrame, role: pd.Series, rates: Rates, rate: Mapping[str, Mapping[str, float]]
) -> pd.DataFrame:
    """``sums`` with what league-average players of each row's role would have had off its tries."""
    return sums.assign(
        **{
            f"expected {events}": sums[tries] * role.map(rate[name]).to_numpy()
            for name, (events, tries, _) in rates.items()
        }
    )


def beside_league(sums: pd.DataFrame, rates: Rates, rate: Mapping[str, float]) -> pd.DataFrame:
    """``sums`` with what a league-average team would have had, or allowed, from the same tries."""
    return sums.assign(
        **{
            f"expected {events}": sums[tries] * rate[name]
            for name, (events, tries, _) in rates.items()
        }
    )


def pull(rates: Rates, name: str) -> tuple[str, str, str | None]:
    """``rates.multiplier``'s pull of one of ``rates``."""
    events, tries, odds = rates[name]
    return events, f"expected {events}", tries if odds else None


def errors(
    before: pd.DataFrame, game: pd.DataFrame, rates: Rates
) -> dict[str, Callable[[float], float]]:
    """By rate of ``rates``, how badly a prior foretold each game's count (``rates.pull_error``).

    Args:
        before: The sums each game found, with the expected columns.
        game: Each game's own counts, row for row, with the same.
        rates: The rates.
    """

    def error_of(name: str) -> Callable[[float], float]:
        return lambda prior: pull_error(before, game, pull(rates, name), prior)

    return {name: error_of(name) for name in rates}


def league_fits(
    frame: pd.DataFrame,
    entity: str,
    rates: Rates,
    rate: Mapping[str, float],
    since: pd.Timestamp,
    half_lives: tuple[float, ...],
) -> Fits:
    """The best half-life and prior of each rate read beside the league's (``beside_league``).

    Args:
        frame: One row per entity and game, oldest first, with its ``game_date``.
        entity: Column naming the player or team.
        rates: The rates.
        rate: The league's rate of each.
        since: The first game date foretold; earlier games only warm the sums.
        half_lives: The half-lives tried.
    """
    later = frame["game_date"] >= since
    game = beside_league(frame[later], rates, rate)

    def at(half_life: float) -> dict[str, Callable[[float], float]]:
        sums = decayed_before(frame, entity, half_life)[later]
        return errors(beside_league(sums, rates, rate), game, rates)

    return best_half_lives(half_lives, at)
