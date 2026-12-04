"""One game, from its inputs to simulated games that meet the book's line."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from sportstradamus.helpers import key_rng
from sportstradamus.simulation import anchor, store
from sportstradamus.simulation.draws import GameDraws, chance_over, market_values, stat_weights
from sportstradamus.simulation.inputs import Game, book_totals
from sportstradamus.simulation.store import Stored
from sportstradamus.spiderLogger import logger

# Simulated games behind every price: a chance read off them is good to about half a point.
N_SIMS = 10_000
# Paired with a game's league, date and teams (``key_rng``): both platforms and every run
# read the same simulated games, and a game's price moves only when its inputs do.
SEED = 3
# Simulated games a stored simulation must still be worth once weighed to a moved line
# (``anchor.effective_number``). Under it the game is simulated afresh at the new line.
EFFECTIVE_FLOOR = 8_000


@dataclass(frozen=True)
class Simulated:
    """A game's simulated games, and what makes them meet a line.

    Attributes:
        draws: The simulated games.
        strength: (2,) the strength shift they were simulated at.
        own: (2,) the engine's mean scores at no shift.
        targets: (2,) the mean scores the line asks of them (``anchor.meet_book``).
        weights: (simulations,) each simulated game's weight at the strength that meets
            ``targets`` (``anchor.weigh``).
    """

    draws: GameDraws
    strength: np.ndarray
    own: np.ndarray
    targets: np.ndarray
    weights: np.ndarray


def simulate_game(
    simulate: Callable[..., GameDraws],
    inputs,
    game: Game,
    book: np.ndarray | None,
    book_weight: float,
    n_sims: int = N_SIMS,
    seed: int = SEED,
) -> Simulated:
    """Simulate a game at the strength that meets the book's line.

    Args:
        simulate: The league's engine: ``simulate(inputs, n_sims, rng)``.
        inputs: The engine's inputs, a dataclass with a (2,) ``strength``.
        game: The game; its league, date and teams seed every run.
        book: (2,) the book's implied team totals, away then home; None when no book quotes
            the game, and the engine's own expectation stands.
        book_weight: Weight on the book in the target (``anchor.meet_book``).
        n_sims: Simulated games.
        seed: Another seed draws other games of the same matchup: how far two runs' prices
            lie apart is the simulation's own noise.
    """
    key = f"{game.league}/{game.date:%Y-%m-%d}/{game.away}@{game.home}"

    def at(strength: np.ndarray, sims: int) -> GameDraws:
        shifted = replace(inputs, strength=inputs.strength + strength)
        return simulate(shifted, sims, key_rng(seed, key))

    strength, own = anchor.solve_strength(
        lambda shift: at(shift, anchor.PILOT_SIMS), book, book_weight
    )
    simulated = anchored(at(strength, n_sims), strength, own, book, book_weight)
    if anchor.effective_number(simulated.weights) >= EFFECTIVE_FLOOR / N_SIMS * n_sims:
        return simulated
    # The pilots' noise left these games further from the line than they can be read across
    # in full. They are a better pilot than any, so the game is simulated once more where
    # they point.
    draws = simulated.draws
    _, shift = anchor.meet_book(draws.score.astype(float), own, book, book_weight, draws.tilt)
    return anchored(at(strength + shift, n_sims), strength + shift, own, book, book_weight)


def anchored(
    draws: GameDraws,
    strength: np.ndarray,
    own: np.ndarray,
    book: np.ndarray | None,
    book_weight: float,
) -> Simulated:
    """Simulated games weighed to meet the book's line as it now stands.

    Args:
        draws: The simulated games.
        strength: (2,) the strength shift they were simulated at.
        own: (2,) the engine's mean scores at no shift.
        book: (2,) the book's implied team totals; None when no book quotes the game.
        book_weight: Weight on the book in the target.
    """
    scores = draws.score.astype(float)
    if book is None:
        # With no book the simulated games are their own target, and weigh alike.
        targets, shift = scores.mean(axis=0), np.zeros(2)
    else:
        targets, shift = anchor.meet_book(scores, own, book, book_weight, draws.tilt)
    weights = anchor.weigh(draws.tilt, shift)
    return Simulated(draws=draws, strength=strength, own=own, targets=targets, weights=weights)


def read_game(
    module,
    league,
    game: Game,
    inputs,
    at: pd.Timestamp,
    quotes: pd.DataFrame,
    stored: Stored | None,
    may_simulate: bool,
) -> tuple[Simulated | None, Stored | None]:
    """A game's simulated games as a run at ``at`` reads them.

    The stored games stand while their inputs do and, weighed to the books' team totals as
    the run sees them, are still worth ``EFFECTIVE_FLOOR`` of them. Otherwise the game is
    simulated afresh at those totals where ``may_simulate``; where not, the stored games are
    read behind their news, at the new totals.

    Args:
        module: The league's module (``simulation.LEAGUES``).
        league: The league as its module loaded it.
        game: The game.
        inputs: The game's inputs as of ``at`` (the module's ``inputs``).
        at: The run's moment: the books' totals are read as of it.
        quotes: ``Archive.get_team_quotes`` of the league's team totals on the game's date.
        stored: The game's simulation kept from an earlier run, if any.
        may_simulate: Whether the run has time left to simulate.

    Returns:
        The simulated games, None where none are stored and none may be simulated; and the
        simulation to keep where the game was simulated afresh.
    """
    book = book_totals(quotes, game, at, module.TEAM_TOTAL_BAND)
    weight = league.rates["book_weight"]
    print_of_inputs = store.fingerprint(inputs)
    held = None
    if stored is not None:
        held = anchored(stored.draws, stored.strength, stored.own, book, weight)
        stands = stored.fingerprint == print_of_inputs
        if stands and anchor.effective_number(held.weights) >= EFFECTIVE_FLOOR:
            return held, None
    if may_simulate:
        simulated = simulate_game(module.simulate, inputs, game, book, weight)
        fresh = Stored(simulated.draws, simulated.strength, simulated.own, print_of_inputs, at)
        return simulated, fresh
    read_off = "no price" if stored is None else f"read off {stored.simulated_at:%m-%d %H:%M}'s"
    logger.warning(
        f"[{game.league}] {game.away}@{game.home} {game.date:%m-%d}: over the run's "
        f"simulation budget, {read_off}"
    )
    return held, None


def offer_chances(simulated: Simulated, offers: pd.DataFrame) -> pd.Series:
    """``Sim Prob`` of one game's offers, off its simulated games.

    NaN for a player the game does not list, one who sits in every simulated game, and a
    market its box cannot form.

    Args:
        simulated: The game's simulated games.
        offers: Its offers: ``Player``, ``Market`` (the gamelog's name), ``Line`` and ``Bet``.
    """
    draws = simulated.draws
    position = {name: at for at, name in enumerate(draws.players)}
    chances = pd.Series(np.nan, offers.index)
    listed = offers[offers["Player"].isin(position)]
    for market, rows in listed.groupby("Market"):
        weights = stat_weights(market, draws.stats, draws.scoring)
        if weights is None:
            continue
        players = rows["Player"].map(position).to_numpy()
        values, share = market_values(draws, players, weights, simulated.weights)
        over = chance_over(values, share, rows["Line"].to_numpy(float))
        chances[rows.index] = np.where(rows["Bet"] == "Over", over, 1 - over)
    return chances
