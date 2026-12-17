"""A game's simulated box scores, and how a market is read off them."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from sportstradamus.helpers import combo_props

_FIRST_WINDOWS = {"NFL": "1h", "NBA": "1h", "WNBA": "1h", "NHL": "1p", "MLB": "1i"}


@dataclass(frozen=True)
class GameDraws:
    """Every simulated game of one matchup.

    ``box`` and ``score`` are the full game; the ``first_`` pair is the same simulated games
    cut at the end of the league's first segment (first half, period or inning).

    Attributes:
        league: League code.
        teams: Away team, then home team.
        players: Player names, in ``box``'s player order.
        side: (players,) 0 for a player of the away team, 1 for one of the home team.
        stats: Base stat names under the gamelog's spelling, in ``box``'s stat order.
        box: (simulations, players, stats) counts.
        first_box: The same at the first segment's end.
        score: (simulations, 2) points, away then home.
        first_score: The same at the first segment's end.
        played: (simulations, players) whether the player took the field in that simulated
            game.
        tilt: (simulations, 2) by team, what a strength shift weighs each simulated game by:
            a game drawn at one strength is ``exp(shift @ tilt)`` times as likely at a
            strength ``shift`` higher (``anchor.weigh``), but for what ``exposure`` takes off.
        scoring: The league's markets that are weighted sums of others, beyond the plain
            sums every league shares (``helpers.combo_props``): fantasy points, by market,
            as points per unit of each market they count.
        lean: (simulations, leans) the log of the leans the league's refit reads off its
            pilots (``anchor.fit_lean``), where it draws any: the NFL's on a team's odds of
            a pass, by team; the NBA's on a player's usage, by player. The store keeps none.
        exposure: (simulations, 2, streams) by team, for an engine whose strength speeds
            streams of events through the game: how many of each the rates it was drawn at
            led to expect, summed over the game as it went. ``tilt`` is then each stream's
            count times its load, summed. None where strength moves a pregame draw alone.
        loads: (streams,) the log rate a unit of strength adds to each stream.
    """

    league: str
    teams: tuple[str, str]
    players: tuple[str, ...]
    side: np.ndarray
    stats: tuple[str, ...]
    box: np.ndarray
    first_box: np.ndarray
    score: np.ndarray
    first_score: np.ndarray
    played: np.ndarray
    tilt: np.ndarray
    scoring: Mapping[str, Mapping[str, float]]
    lean: np.ndarray | None = None
    extra_scores: Mapping[str, np.ndarray] = field(default_factory=dict)
    exposure: np.ndarray | None = None
    loads: np.ndarray | None = None

    def scores(self, window: str) -> np.ndarray | None:
        """Away and home scores for one window across the same simulated paths."""
        if window == "full":
            return self.score
        if window == _FIRST_WINDOWS[self.league]:
            return self.first_score
        return self.extra_scores.get(window)


def stat_weights(
    market: str, stats: tuple[str, ...], scoring: Mapping[str, Mapping[str, float]]
) -> np.ndarray | None:
    """(stats,) what one of each base stat adds to ``market``; None where the box lacks one.

    Args:
        market: The market, under the gamelog's name.
        stats: A box's stat names (``GameDraws.stats``).
        scoring: Its league's weighted sums (``GameDraws.scoring``).
    """
    parts = _parts(market, scoring)
    if not parts.keys() <= set(stats):
        return None
    weights = np.zeros(len(stats))
    for stat, points in parts.items():
        weights[stats.index(stat)] = points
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


def market_values(
    draws: GameDraws,
    players: np.ndarray,
    weights: np.ndarray,
    game_weights: np.ndarray | None = None,
    first: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """One market, per simulated game, for each of several players.

    Each player is read over the simulated games he took the field in: a prop on a player
    who sits is void, so those games price nothing.

    Args:
        draws: The simulated games.
        players: (offers,) index of each offer's player in ``draws.players``.
        weights: ``stat_weights`` of the market.
        game_weights: (simulations,) weight of each simulated game (``anchor.meet_book``);
            None weighs them alike.
        first: Read the first segment instead of the full game.

    Returns:
        (simulations, offers) the market's value, and each simulated game's share of the
        player's weight: 0 where he sits, summing to 1 down a column, and NaN down the
        column of a player who sits in every simulated game.
    """
    box = draws.first_box if first else draws.box
    # Only the stats the market counts: most markets count one or two of the box's fifteen.
    counted_stats = np.flatnonzero(weights)
    values = box[:, np.asarray(players)[:, None], counted_stats] @ weights[counted_stats]
    counted = draws.played[:, players].astype(float)
    if game_weights is not None:
        counted *= game_weights[:, None]
    total = counted.sum(axis=0)
    share = np.divide(counted, total, out=np.full_like(counted, np.nan), where=total > 0)
    return values, share


def chance_over(values: np.ndarray, share: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Per offer, the chance its market lands over its line, a push counted as half.

    Args:
        values: (simulations, offers) ``market_values``.
        share: Their shares.
        lines: (offers,) each offer's line.
    """
    return (share * np.where(np.isclose(values, lines), 0.5, values > lines)).sum(axis=0)


def ranked(values: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each offer's ``market_values`` in rising order, and the share of its weight each holds."""
    order = np.argsort(values, axis=0)
    return np.take_along_axis(values, order, axis=0), np.take_along_axis(share, order, axis=0)


def quantiles(rising: np.ndarray, weight: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Per level and offer, the smallest value at or below which that share of the weight lies.

    Args:
        rising: (simulations, offers) ``ranked`` values.
        weight: Their weights.
        levels: (levels,) shares of the weight, 0 to 1.

    Returns:
        (levels, offers), NaN for a player who sits in every simulated game.
    """
    reached = np.cumsum(weight, axis=0)
    rank = (reached[None] < np.asarray(levels)[:, None, None]).sum(axis=1)
    found = np.take_along_axis(rising, rank.clip(max=len(rising) - 1), axis=0)
    return np.where(np.isnan(reached[-1]), np.nan, found)
