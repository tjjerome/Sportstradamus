"""A game's simulated box scores, and how a market is read off them."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sportstradamus.helpers import combo_props


@dataclass(frozen=True)
class GameDraws:
    """Every simulated game of one matchup.

    ``box`` and ``score`` are the full game; the ``first_`` pair is the same simulated games
    cut at the end of the league's first segment (first half, period or inning).

    Attributes:
        league: League code.
        teams: Away team, then home team.
        players: Player names, in ``box``'s player order.
        stats: Base stat names under the gamelog's spelling, in ``box``'s stat order.
        box: (simulations, players, stats) counts.
        first_box: The same at the first segment's end.
        score: (simulations, 2) points, away then home.
        first_score: The same at the first segment's end.
        played: (simulations, players) whether the player took the field in that simulated
            game.
        scoring: The league's markets that are weighted sums of others, beyond the plain
            sums every league shares (``helpers.combo_props``): fantasy points, by market,
            as points per unit of each market they count.
    """

    league: str
    teams: tuple[str, str]
    players: tuple[str, ...]
    stats: tuple[str, ...]
    box: np.ndarray
    first_box: np.ndarray
    score: np.ndarray
    first_score: np.ndarray
    played: np.ndarray
    scoring: Mapping[str, Mapping[str, float]]


def stat_weights(draws: GameDraws, market: str) -> np.ndarray | None:
    """(stats,) what one of each base stat adds to ``market``; None where the box lacks one."""
    parts = _parts(market, draws.scoring)
    if not parts.keys() <= set(draws.stats):
        return None
    weights = np.zeros(len(draws.stats))
    for stat, points in parts.items():
        weights[draws.stats.index(stat)] = points
    return weights


def _parts(market: str, scoring: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Points per unit of each base stat in ``market``; a market nothing defines is its own."""
    counted = scoring.get(market) or dict.fromkeys(combo_props.get(market, ()), 1.0)
    if not counted:
        return {market: 1.0}
    parts: dict[str, float] = {}
    for part, points in counted.items():
        for stat, each in _parts(part, scoring).items():
            parts[stat] = parts.get(stat, 0.0) + points * each
    return parts


def market_draws(
    draws: GameDraws,
    player: int,
    weights: np.ndarray,
    game_weights: np.ndarray | None = None,
    first: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """One player's market in each simulated game he took the field in.

    Args:
        draws: The simulated games.
        player: His index in ``draws.players``.
        weights: ``stat_weights`` of the market.
        game_weights: (simulations,) weight of each simulated game (``anchor.reanchor``);
            None weighs them alike.
        first: Read the first segment instead of the full game.

    Returns:
        The market's value per game and each game's share of the weight, summing to 1. Both
        are empty where he sits in every simulated game.
    """
    took_field = draws.played[:, player]
    box = draws.first_box if first else draws.box
    values = box[took_field, player] @ weights
    share = np.ones(len(values)) if game_weights is None else game_weights[took_field]
    return values, share / share.sum()


def chance_over(
    draws: GameDraws,
    players: np.ndarray,
    weights: np.ndarray,
    lines: np.ndarray,
    game_weights: np.ndarray | None = None,
    first: bool = False,
) -> np.ndarray:
    """Per offer of one market, the chance it lands over its line, a push counted as half.

    Each offer is read over the simulated games its player took the field in: a prop on a
    player who sits is void, so those games price nothing.

    Args:
        draws: The simulated games.
        players: (offers,) index of each offer's player in ``draws.players``.
        weights: ``stat_weights`` of the market.
        lines: (offers,) each offer's line.
        game_weights: (simulations,) weight of each simulated game; None weighs them alike.
        first: Read the first segment instead of the full game.

    Returns:
        (offers,) chances, NaN where the player sits in every simulated game.
    """
    box = draws.first_box if first else draws.box
    values = box[:, players] @ weights
    counted = draws.played[:, players].astype(float)
    if game_weights is not None:
        counted *= game_weights[:, None]
    over = np.where(np.isclose(values, lines), 0.5, values > lines)
    total = counted.sum(axis=0)
    chance = np.full(len(lines), np.nan)
    return np.divide((counted * over).sum(axis=0), total, out=chance, where=total > 0)


def quantiles(values: np.ndarray, share: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Per level, the smallest of ``values`` at or below which that share of the weight lies."""
    order = np.argsort(values)
    reached = np.cumsum(share[order])
    return values[order][np.searchsorted(reached, levels).clip(max=len(values) - 1)]
