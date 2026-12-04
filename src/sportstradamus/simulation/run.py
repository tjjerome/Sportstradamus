"""One game, from its inputs to simulated games that meet the book's line."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from sportstradamus.helpers import key_rng
from sportstradamus.simulation import anchor
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.inputs import Game

# Simulated games behind every price: a chance read off them is good to about half a point.
N_SIMS = 10_000
# Paired with a game's league, date and teams (``key_rng``): both platforms and every run
# read the same simulated games, and a game's price moves only when its inputs do.
SEED = 3


@dataclass(frozen=True)
class Simulated:
    """A game's simulated games, and what makes them meet a line.

    Attributes:
        draws: The simulated games.
        strength: (2,) the strength shift they were simulated at.
        own: (2,) the engine's mean scores at no shift.
        targets: (2,) the mean scores ``weights`` meets.
        weights: (simulations,) each simulated game's weight (``anchor.reanchor``).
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
) -> Simulated:
    """Simulate a game at the strength that meets the book's line.

    Args:
        simulate: The league's engine: ``simulate(inputs, n_sims, rng)``.
        inputs: The engine's inputs, a dataclass with a (2,) ``strength``.
        game: The game; its league, date and teams seed every run.
        book: (2,) the book's implied team totals, away then home; None when no book quotes
            the game, and the engine's own expectation stands.
        book_weight: Weight on the book in the target (``anchor.target_scores``).
        n_sims: Simulated games.
    """
    key = f"{game.league}/{game.date:%Y-%m-%d}/{game.away}@{game.home}"

    def at(strength: np.ndarray, sims: int) -> GameDraws:
        shifted = replace(inputs, strength=inputs.strength + strength)
        return simulate(shifted, sims, key_rng(SEED, key))

    strength, own = anchor.solve_strength(
        lambda shift: at(shift, anchor.PILOT_SIMS).score.mean(axis=0), book, book_weight
    )
    return anchored(at(strength, n_sims), strength, own, book, book_weight)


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
    # With no book the simulated games are their own target, and weigh alike.
    targets = scores.mean(axis=0) if book is None else anchor.target_scores(own, book, book_weight)
    weights = anchor.reanchor(scores, targets)
    return Simulated(draws=draws, strength=strength, own=own, targets=targets, weights=weights)
