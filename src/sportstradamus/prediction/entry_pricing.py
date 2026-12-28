"""Power/Max and Flex gross returns for the Board, slip, replay and settlement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from itertools import product
from math import prod

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from sportstradamus.helpers import sleeper_payouts, underdog_payouts
from sportstradamus.prediction.mixed_entries import all_hit_probability
from sportstradamus.prediction.payouts import (
    LEG_LOSS,
    LEG_PUSH,
    PAYOUT_CLIP_HI,
    POWER_MAX_SIZE,
    UNDERDOG_FLEX_CAP,
    poisson_binomial_pmf,
    sample_leg_outcomes,
    sleeper_flex_payout_curve,
)

# The published five-to-four void ladder differs from the historical four-leg Flex quote.
# https://help.underdogsports.com/en/articles/13161362-pick-em-flex-flexed-payouts
_REDUCED_FOUR_FLEX = (6.0, 1.4)


def entry_tiers(
    legs: Sequence[Mapping], platform: str, pair_modifier: float, *, flex: bool
) -> tuple[float, ...]:
    """Estimate payouts by loss count. Empty means the composition needs an app quote."""
    size = len(legs)
    boosts = sorted(float(leg["boost"]) for leg in legs)
    if not flex:
        config = sleeper_payouts if platform == "Sleeper" else underdog_payouts
        base = config["power"].get(size)
        return () if base is None else (base * pair_modifier * prod(boosts),)
    if platform == "Sleeper":
        if size not in sleeper_payouts["flex_k"]:
            return ()
        chosen = np.array([leg["boost"] for leg in legs], dtype=float)
        opposite = np.array([leg.get("opp_boost") for leg in legs], dtype=float)
        if not (np.isfinite(opposite) & (opposite > 0)).all():
            return ()
        devig = opposite / (chosen + opposite)
        row = sleeper_flex_payout_curve(devig, sleeper_payouts["flex_k"])[size]
        return tuple(value * pair_modifier for value in row[: len(sleeper_payouts["flex_k"][size])])
    base = _REDUCED_FOUR_FLEX if size == 4 else underdog_payouts["flex"][size]
    return tuple(value * pair_modifier * prod(boosts[k:]) for k, value in enumerate(base))


def _reduced_tiers(legs, live, platform, modifier, tiers):
    kept = [leg for leg, remains in zip(legs, live, strict=True) if remains]
    if len(kept) < 2:
        return (1.0,) * (len(kept) + 1)
    teams = {(leg.get("league"), leg.get("team")) for leg in kept if leg.get("team")}
    if len(teams) == 1:
        return (1.0,) * (len(kept) + 1)
    # A five-pick Flex reduced to four stays Flex. At two picks both apps switch
    # to the all-or-nothing variant.
    flex = len(tiers) > 1 and len(kept) > 2
    return entry_tiers(kept, platform, modifier, flex=flex)


def settled_multiplier(
    legs: Sequence[Mapping],
    outcomes: Sequence[int],
    platform: str,
    *,
    tiers: Sequence[float],
    pair_modifier: float = 1.0,
) -> float | None:
    """Grade the locked quote, repricing only when a void changes the composition."""
    live = np.asarray(outcomes) != LEG_PUSH
    if not live.all():
        tiers = _reduced_tiers(legs, live, platform, pair_modifier, tiers)
    if not len(tiers):
        return None
    misses = np.count_nonzero(np.asarray(outcomes) == LEG_LOSS)
    return float(tiers[misses]) if misses < len(tiers) else 0.0


def expected_entry(
    legs: Sequence[Mapping],
    platform: str,
    tiers: Sequence[float],
    pair_modifier: float,
    p: np.ndarray | None,
    push: np.ndarray,
    sigma: np.ndarray,
    *,
    joint: float | None = None,
) -> float | None:
    """Price projected and settled outcomes on identical tiers. Fit chances exclude pushes."""
    if p is None:
        return None
    if len(tiers) == 1 and not push.any():
        return (all_hit_probability(p, sigma) if joint is None else joint) * tiers[0]
    if np.triu(sigma, k=1).any():
        outcomes = sample_leg_outcomes(p * (1 - push), push, sigma)
        return _sample_return(legs, platform, tiers, pair_modifier, outcomes)

    # Sum over void subsets, then convolve only the remaining Bernoulli trials.
    total = 0.0
    for voids in product((False, True), repeat=np.count_nonzero(push)):
        live = np.ones(len(p), dtype=bool)
        live[push > 0] = np.logical_not(voids)
        weight = float(np.where(live, 1 - push, push).prod())
        if not weight:
            continue
        row = tiers if live.all() else _reduced_tiers(legs, live, platform, pair_modifier, tiers)
        if not len(row):
            return None
        total += weight * float(poisson_binomial_pmf(p[live])[::-1][: len(row)] @ row)
    return total


def _sample_return(legs, platform, tiers, pair_modifier, outcomes):
    # Encode the pushed subset and loss count, so every reduced entry is priced once.
    masks = (outcomes == LEG_PUSH) @ (1 << np.arange(len(legs)))
    misses = (outcomes == LEG_LOSS).sum(axis=1)
    total = 0.0
    for mask in np.unique(masks):
        live = (mask & (1 << np.arange(len(legs)))) == 0
        row = _reduced_tiers(legs, live, platform, pair_modifier, tiers) if mask else tiers
        if not len(row):
            return None
        counts = np.bincount(misses[masks == mask], minlength=len(row))
        total += float(counts[: len(row)] @ row)
    return total / len(outcomes)


@lru_cache
def _reference(platform: str, size: int):
    """Neutral independent partners whose entry breaks even at the given size."""
    neutral = [{"boost": 1.0, "opp_boost": 1.0}] * size
    row = entry_tiers(neutral, platform, 1.0, flex=True)

    def returns(p):
        return poisson_binomial_pmf(np.full(size, p))[::-1][: len(row)] @ row - 1

    breakeven = brentq(returns, 0, 1)
    hits = poisson_binomial_pmf(np.full(size - 1, breakeven))[::-1][: len(row)]
    misses = np.r_[0.0, hits[:-1]]
    return row, hits, misses


def _reference_sleeper_tiers(offers: pd.DataFrame, size: int) -> np.ndarray:
    if "Opp Boost" in offers:
        opposite = offers["Opp Boost"]
    elif {"Payout Over", "Payout Under"} <= set(offers):
        opposite = offers["Payout Under"].where(offers["Bet"].eq("Over"), offers["Payout Over"])
    else:
        opposite = pd.Series(np.nan, index=offers.index)
    fair = (opposite.where(opposite.gt(0)) / (opposite + offers["Boost"])).to_numpy(float)
    k = np.asarray(sleeper_payouts["flex_k"][size])
    other = poisson_binomial_pmf(np.full(size - 1, 0.5))[::-1][: len(k)]
    exact = np.outer(other, fair) + np.outer(np.r_[0.0, other[:-1]], 1 - fair)
    return np.minimum(k[:, None] / exact, PAYOUT_CLIP_HI)


def power_root(platform: str, size: int) -> float:
    """One pick's share of a ``size``-pick Power entry's all-hit payout, its ``size``-th root:
    a pick at multiplier ``m`` and chance ``p`` returns ``p * m * power_root``.
    """
    config = sleeper_payouts if platform == "Sleeper" else underdog_payouts
    return config["power"].get(size, np.nan) ** (1 / size)


def contextual_ev(offers: pd.DataFrame, size: int, prob_col: str = "Fit Prob") -> pd.Series:
    """Gross return contribution beside neutral independent partners, by offer."""
    prices = pd.Series(np.nan, index=offers.index, dtype=float)
    if not 2 <= size <= UNDERDOG_FLEX_CAP:
        return prices
    for platform, rows in offers.groupby("Platform"):
        # A column of nothing but missing chances reads back from parquet as objects.
        p = rows[prob_col].astype(float)
        mult = rows["Boost"].where(rows["Boost"].gt(0))
        if size <= POWER_MAX_SIZE:
            prices.loc[rows.index] = p * mult * power_root(platform, size)
            continue
        row, hits, misses = _reference(platform, size)
        if platform == "Sleeper":
            tiers = _reference_sleeper_tiers(rows, size)
            win, loss = hits @ tiers, misses @ tiers
        else:
            # A reference estimate should not count a multiplier bonus on a missed pick.
            win = (hits @ row) * mult
            loss = (misses @ row) * mult.clip(upper=1)
        prices.loc[rows.index] = (p * win + (1 - p) * loss).where(mult.notna())
    return prices
