"""Payouts and joint chances for a game contract combined with player picks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from scipy.stats import multivariate_normal, norm

from sportstradamus.helpers import sleeper_payouts, underdog_payouts
from sportstradamus.prediction.payouts import PRICING_SEED

# Use the same sample precision as the standard push-aware entry calculation.
_SAMPLES = 50_000
QUOTE_GAME_RESULTS = ("loss", "push", "win", "half", "void")
_ALL_HIT = ("win", 0, 0)
_LINE_MISSED = ("loss", 0, 0)
# Underdog stakes this share of a Combo on the game line and holds the rest for the player
# picks, which then ride on what the line paid. Sleeper publishes no split; the owner takes
# Underdog's for it (docs/handoffs/dfs-products.md §3).
_LINE_SHARE = 0.9
# What the player picks beside a line pay when all hit, by how many there are.
PICK_TABLES = {"Underdog": underdog_payouts["power"], "Sleeper": sleeper_payouts["power"]}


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


def posted_quote(
    platform: str,
    boosts: np.ndarray,
    game_leg: int,
    win: np.ndarray,
    sigma: np.ndarray,
    modifier: float,
) -> MixedQuote | None:
    """The payouts an app's posted prices imply for a Combo, ``None`` past its pick table.

    ``modifier`` is the player pairs' own. Underdog also cuts a line that rises with the picks
    beside it, by an amount it does not post: its rule for players is the legs' independent
    chance over their joint one, never above 1, so the line's cut is read the same way off
    ``sigma``. A void pick drops the entry to the next table size at the picks' mean multiplier.
    """
    picks = np.delete(np.arange(len(boosts)), game_leg)
    table = PICK_TABLES[platform]
    if len(picks) not in table:
        return None
    apart = win[game_leg] * all_hit_probability(win[picks], sigma[np.ix_(picks, picks)])
    modifier *= min(1.0, apart / all_hit_probability(win, sigma))
    line = float(boosts[game_leg])
    returned = {"win": line, "loss": 0.0, "push": 1.0, "half": line / 2, "void": 1.0}
    payouts = {}
    for pushes in range(len(picks) + 1):
        left = len(picks) - pushes
        # One pick alone makes no entry: the app hands back what rode on it.
        power = (
            table[left] * modifier * float(boosts[picks].prod()) ** (left / len(picks))
            if left > 1
            else 1.0
        )
        for result, line_return in returned.items():
            held = 1 - _LINE_SHARE + _LINE_SHARE * line_return
            payouts[result, 0, pushes] = Decimal(str(power * held))
    return MixedQuote(payouts)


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
    if not push.any():
        paid = {
            (result, losses, pushes): amount
            for (result, losses, pushes), amount in paid.items()
            if result in {"win", "loss"} and not pushes
        }
    if paid.keys() <= {_LINE_MISSED}:
        picks = np.delete(np.arange(len(win)), game_leg)
        picks_hit = all_hit_probability(win[picks], sigma[np.ix_(picks, picks)])
        return value + (picks_hit - all_hit) * paid.get(_LINE_MISSED, 0.0)
    samples = np.random.default_rng(PRICING_SEED).multivariate_normal(
        np.zeros(len(win)), sigma, size=_SAMPLES
    )
    won = samples <= norm.ppf(win)
    pushed = (samples <= norm.ppf(win + push)) & ~won
    tie = QUOTE_GAME_RESULTS.index(tie_result)
    game_result = np.select([won[:, game_leg], pushed[:, game_leg]], [2, tie], default=0)
    loss_count = (len(win) - 1) - (won | pushed).sum(axis=1) + (won | pushed)[:, game_leg]
    push_count = pushed.sum(axis=1) - pushed[:, game_leg]
    shape = (len(QUOTE_GAME_RESULTS), len(win), len(win))
    seen = np.bincount(
        np.ravel_multi_index((game_result, loss_count, push_count), shape), minlength=np.prod(shape)
    ).reshape(shape)
    for (result, losses, pushes), payout in paid.items():
        value += seen[QUOTE_GAME_RESULTS.index(result), losses, pushes] / _SAMPLES * payout
    return value
