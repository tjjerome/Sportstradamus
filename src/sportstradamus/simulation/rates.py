"""Rates from counts: what the simulation expects, given how much it has seen.

A table cell or a player's rate is a count pulled toward a wider one, in proportion to how
little was seen (``pulled``, ``shrunk``, ``beside_expected``), with recent games weighing more
(``decayed_sums``) and a role held last season or for another team weighing less again
(``game_clock``). How hard to pull is itself read off the games: ``best_prior`` takes the
prior under which each game was best foretold by the ones before it (``decayed_before``).
A count that the field or the clock cut short is put back to what it would have been
(``uncensored``), and the share of a player who sits is handed to those who play
(``spread_absent``).
"""

from collections.abc import Callable
from typing import TypeVar

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from sportstradamus.simulation.sampling import scale_odds

# The span a fitted prior is searched over, in the trials or expected events it is worth.
PRIOR_RANGE = (0.05, 5_000.0)
# Stands in for an expected rate nobody has a trial of. The odds ratio read against it is 1
# whatever it is.
_UNSEEN_RATE = 0.5
# Keeps a foretold chance off 0 and 1, where one surprise would cost without bound.
_CHANCE_FLOOR = 1e-6
# A setting's fits by name: each a tuple ending in its error.
Fits = dict[str, tuple]
Setting = TypeVar("Setting")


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


def decayed_before(
    history: pd.DataFrame, entity: str, half_life: float, age: pd.Series | None = None
) -> pd.DataFrame:
    """``decayed_sums`` as each game found them: per row, the sums over the entity's earlier rows.

    Args:
        history: One row per entity and game, oldest first.
        entity: Column naming the player or team.
        half_life: Games back at which a row weighs half what the newest does.
        age: Each row's ``game_clock``; None puts an entity's rows one game apart.

    Returns:
        The weighted sums on ``history``'s index: zeros on an entity's first row.
    """
    if age is None:
        age = history.groupby(entity).cumcount()
    growth = np.power(2.0, age / half_life)
    grown = history.select_dtypes("number").mul(growth, axis=0)
    earlier = grown.groupby(history[entity]).cumsum() - grown
    return earlier.div(growth / np.power(2.0, 1 / half_life), axis=0)


def game_clock(
    rows: pd.DataFrame, entity: str, played: pd.Series, new_season: float, new_team: float
) -> pd.Series:
    """Each row's age clock: two rows of an entity lie as many games apart as theirs differ.

    A game played moves the clock by one. A season begun or a team changed in between moves
    it further: the role a player held before either says less of the one he holds now than
    as many games of play would have it.

    Args:
        rows: One row per entity and game, oldest first, with its ``season`` and ``team``.
        entity: Column naming the player.
        played: Whether the row is a game he played. One he is only listed for (a game he
            sat out, or the one about to be played) is read at the clock and does not move it.
        new_season: Games a new season counts as.
        new_team: Games a change of team counts as.
    """
    by_entity = rows.groupby(entity)
    games = played.groupby(rows[entity]).cumsum() - played
    seasons = rows["season"] - by_entity["season"].transform("first")
    moves = (by_entity["team"].shift() != rows["team"]).groupby(rows[entity]).cumsum()
    return games + new_season * seasons + new_team * moves


def beside_expected(events: pd.Series, expected: pd.Series, prior: float) -> pd.Series:
    """A count as a multiple of what was expected of the same tries.

    Pulled toward 1 by ``prior`` expected events, so a player or team nobody has seen reads
    the league's rate.
    """
    return (events + prior) / (expected + prior)


def odds_beside_expected(
    made: pd.Series,
    expected: pd.Series,
    tries: pd.Series,
    prior: float,
    lift: float | pd.Series = 1.0,
) -> pd.Series:
    """Odds ratio of a success rate to the rate expected of the same tries.

    Args:
        made: Successes.
        expected: Successes a league-average player would have had from those tries.
        tries: Trials.
        prior: Trials the rate is pulled toward the expected one by.
        lift: Odds ratio already owed to someone else (a passer's part of his receiver's
            catches), taken out of the answer.
    """
    fair = scale_odds((expected / tries).where(tries > 0, _UNSEEN_RATE), lift)
    rate = shrunk(made, tries, fair, prior)
    return (rate / (1 - rate)) / (fair / (1 - fair))


def multiplier(
    sums: pd.DataFrame,
    pull: tuple[str, str, str | None],
    prior: float,
    lift: float | pd.Series = 1.0,
) -> pd.Series:
    """One multiplier beside the league's, off a frame of sums.

    Args:
        sums: Summed counts per player or team.
        pull: The column of events, the column of what was expected of the same tries, and
            the column of tries where the multiplier is an odds ratio of the success rate
            (None for a plain multiple).
        prior: ``beside_expected``'s, or ``odds_beside_expected``'s.
        lift: ``odds_beside_expected``'s.
    """
    events, expected, tries = pull
    if tries is None:
        return beside_expected(sums[events], sums[expected], prior)
    return odds_beside_expected(sums[events], sums[expected], sums[tries], prior, lift)


def pull_error(
    before: pd.DataFrame,
    game: pd.DataFrame,
    pull: tuple[str, str, str | None],
    prior: float,
    lift: float | pd.Series = 1.0,
) -> float:
    """How badly a multiplier read off the games before foretold each game's own count.

    Args:
        before: ``decayed_before`` of the games, with the expected columns.
        game: Each game's own counts, row for row.
        pull: ``multiplier``'s.
        prior: The prior tried.
        lift: ``multiplier``'s; the game's chance is foretold with it put back.
    """
    events, expected, tries = pull
    foretold = multiplier(before, pull, prior, lift)
    if tries is None:
        return count_error(game[events], foretold * game[expected], game[expected])
    played = game[tries] > 0
    fair = game.loc[played, expected] / game.loc[played, tries]
    chance = scale_odds(fair, (foretold * lift)[played])
    return chance_error(game.loc[played, events], game.loc[played, tries], chance)


def count_error(events: pd.Series, foretold: pd.Series, league: pd.Series) -> float:
    """How far counts fell from what was foretold of them, each weighed by its own noise.

    A row's noise is read off what the league expected of its tries, never off the forecast
    scored: weighed by the forecast, a miss costs a high forecast less, so the prior that
    scored best pulled every player too far toward his role.
    """
    seen = league > 0
    return float(((events[seen] - foretold[seen]) ** 2 / league[seen]).sum())


def chance_error(made: pd.Series, tries: pd.Series, chance: pd.Series) -> float:
    """Binomial deviance of successes in ``tries`` against a foretold ``chance`` of each."""
    chance = np.clip(chance, _CHANCE_FLOOR, 1 - _CHANCE_FLOOR)
    return float(-(made * np.log(chance) + (tries - made) * np.log1p(-chance)).sum())


def excess_spread(events: pd.Series, tries: pd.Series, chance: pd.Series) -> float:
    """How far a chance moves from game to game beyond its tries' own noise, in log odds.

    A count of ``tries`` at a chance c varies by tries * c * (1 - c) on its own. Where the
    chance's log odds spread by s across games it varies by tries * (tries - 1) *
    (c * (1 - c) * s) ** 2 more, so the counts' excess over their own noise gives s. It
    reads 0 where they spread no wider than that noise, or no row tells.

    Args:
        events: Each game's count.
        tries: Its trials. Under two they say nothing of a spread and are left out, as a
            share of a team's count below one is.
        chance: The chance foretold of each.
    """
    return float(np.sqrt(_excess(events, tries, chance, noise_power=2)))


def shared_variance(events: pd.Series, tries: pd.Series, chance: pd.Series) -> float:
    """The part of a try's variance that every try of its game shares.

    Where a game's chance is a draw around ``chance`` with variance v * c * (1 - c), as a
    share dealt by a Dirichlet of focus 1 / v - 1 is, a count of ``tries`` varies by
    tries * c * (1 - c) * (1 + (tries - 1) * v). It reads 0 where counts spread no wider
    than their own noise, or no row tells.

    Args:
        events: Each game's count.
        tries: Its trials; under two they say nothing of it and are left out.
        chance: The chance foretold of each.
    """
    return _excess(events, tries, chance, noise_power=1)


def _excess(events: pd.Series, tries: pd.Series, chance: pd.Series, noise_power: int) -> float:
    """Counts' spread beyond their tries' noise, over pairs of tries weighed by noise ** power."""
    told = tries > 1
    events, tries, chance = events[told], tries[told], chance[told]
    noise = chance * (1 - chance)
    excess = ((events - tries * chance) ** 2 - tries * noise).sum()
    weight = (tries * (tries - 1) * noise**noise_power).sum()
    return float(max(excess, 0.0) / weight) if weight else 0.0


def best_prior(error: Callable[[float], float]) -> tuple[float, float]:
    """The prior inside ``PRIOR_RANGE`` with the least ``error``, and that error."""
    low, high = np.log(PRIOR_RANGE)
    found = minimize_scalar(
        lambda log_prior: error(np.exp(log_prior)), bounds=(low, high), method="bounded"
    )
    return float(np.exp(found.x)), float(found.fun)


def best_setting(
    options: tuple[Setting, ...], fits_at: Callable[[Setting], Fits]
) -> tuple[Setting, Fits]:
    """The option whose fits err least, each fit's error beside its own best.

    Args:
        options: The settings tried: half-lives, the games a change is worth, or pairs of
            those.
        fits_at: By name, a setting's fits, each ending in its error (``best_prior``'s).
    """
    by_option = {option: fits_at(option) for option in options}
    names = by_option[options[0]].keys()
    least = {name: min(fits[name][-1] for fits in by_option.values()) for name in names}
    best = min(
        options,
        key=lambda option: sum(by_option[option][name][-1] / least[name] for name in names),
    )
    return best, by_option[best]


def spread_absent(
    share: np.ndarray, active: np.ndarray, team: np.ndarray, group: np.ndarray, same_group: float
) -> np.ndarray:
    """Each active player's share once the absent players' shares are handed round.

    An absent player's share goes to his active teammates in proportion to their own shares,
    one of his own group counting ``same_group`` times: a receiver's targets go mostly to
    receivers.

    Args:
        share: (players,) or (games, players) each player's usual share.
        active: (games, players) whether he plays.
        team: (players,) index of each player's team.
        group: (players,) index of his position group.
        same_group: How many times more readily a share passes within a group than across.

    Returns:
        (games, players) shares, 0 where a player sits. A team's shares sum to what they
        summed to before, wherever one of its players is there to take them.
    """
    takers = active * share
    vacated = ~active * share
    reach = _among(takers, team, group, same_group)
    asked = np.divide(vacated, reach, out=np.zeros_like(reach), where=reach > 0)
    return takers * (1 + _among(asked, team, group, same_group))


def _among(
    amount: np.ndarray, team: np.ndarray, group: np.ndarray, same_group: float
) -> np.ndarray:
    """Per player, ``amount`` summed over his team, his own group counted ``same_group`` times."""
    games, groups = len(amount), group.max() + 1
    cell = team * groups + group
    cells = (team.max() + 1) * groups
    in_game = (np.arange(games)[:, None] * cells + cell).ravel()
    by_cell = np.bincount(in_game, amount.ravel(), games * cells).reshape(games, cells)
    by_team = by_cell.reshape(games, -1, groups).sum(axis=-1)
    return by_team[:, team] + (same_group - 1) * by_cell[:, cell]
