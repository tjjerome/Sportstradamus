"""Payouts and joint chances for a game contract combined with player picks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from scipy.stats import multivariate_normal, norm

from sportstradamus.prediction.payouts import PRICING_SEED

# Use the same sample precision as the standard push-aware entry calculation.
_SAMPLES = 50_000
QUOTE_GAME_RESULTS = ("loss", "push", "win", "half", "void")
_ALL_HIT = ("win", 0, 0)


@dataclass(frozen=True)
class MixedQuote:
    """Gross payout multipliers for the quoted contract and player result combinations."""

    payouts: Mapping[tuple[str, int, int], Decimal]

    @property
    def all_hit(self) -> Decimal:
        return self.payouts[_ALL_HIT]

    def records(self) -> list[dict[str, str | int]]:
        return [
            {
                "game_result": game_result,
                "player_losses": losses,
                "player_pushes": pushes,
                "payout": str(amount),
            }
            for (game_result, losses, pushes), amount in self.payouts.items()
        ]


def settled_quote_payout(
    records: Iterable[Mapping[str, str | int]],
    game_result: str,
    player_losses: int,
    player_pushes: int,
) -> Decimal:
    """Return the gross payout multiple for a settled mixed entry."""
    return next(
        (
            Decimal(str(row["payout"]))
            for row in records
            if (row["game_result"], row["player_losses"], row["player_pushes"])
            == (game_result, player_losses, player_pushes)
        ),
        Decimal(0),
    )


def all_hit_probability(win: np.ndarray, sigma: np.ndarray) -> float:
    """Joint probability that every leg wins outright."""
    if not win.prod():
        return 0.0
    if not np.triu(sigma, k=1).any():
        return float(win.prod())
    return float(multivariate_normal.cdf(norm.ppf(win), cov=sigma, rng=PRICING_SEED))


def quoted_value(
    win: np.ndarray,
    push: np.ndarray,
    sigma: np.ndarray,
    game_leg: int,
    quote: MixedQuote,
    all_hit: float,
    *,
    tie_result: str = "push",
) -> float:
    """Price the confirmed payout tiers against the fitted win, push and loss chances."""
    value = all_hit * float(quote.all_hit)
    paid = {
        tier: float(amount) for tier, amount in quote.payouts.items() if tier != _ALL_HIT and amount
    }
    if not paid:
        return value
    samples = np.random.default_rng(PRICING_SEED).multivariate_normal(
        np.zeros(len(win)), sigma, size=_SAMPLES
    )
    won = samples <= norm.ppf(win)
    pushed = (samples <= norm.ppf(win + push)) & ~won
    tie = QUOTE_GAME_RESULTS.index(tie_result)
    game_result = np.select([won[:, game_leg], pushed[:, game_leg]], [2, tie], default=0)
    loss_count = (len(win) - 1) - (won | pushed).sum(axis=1) + (won | pushed)[:, game_leg]
    push_count = pushed.sum(axis=1) - pushed[:, game_leg]
    for (result, losses, pushes), payout in paid.items():
        tier = (
            (game_result == QUOTE_GAME_RESULTS.index(result))
            & (loss_count == losses)
            & (push_count == pushes)
        )
        value += float(tier.mean()) * payout
    return value
