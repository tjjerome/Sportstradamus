"""Subset pricing for the story menu: the exact copula score and its cheap proxy.

The beam search and story presets share per-composition payouts and the same
correlation matrix. Use the independent proxy only to shortlist large subsets.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sportstradamus.leg_schema import build_leg
from sportstradamus.prediction.joint import psd_or_none
from sportstradamus.prediction.mixed_entries import all_hit_probability
from sportstradamus.prediction.parlay import GameScoringContext, price_subset, resolve_leg_stat
from sportstradamus.prediction.payouts import POWER_MAX_SIZE

# Exact-scored larger (flex) finalists per cluster; Power subsets are all
# exact-scored cheaply via the analytical mvn.cdf, so they bypass the cut.
_SHORTLIST_K: int = 8


def shortlist(combos: Sequence[tuple[int, ...]], sctx: GameScoringContext) -> list[tuple[int, ...]]:
    """Subsets worth an exact score: every Power subset, then the top-K larger ones by proxy."""
    combos = [c for c in combos if sctx.payout_base_by_size[len(c)]]
    power = [c for c in combos if len(c) <= POWER_MAX_SIZE]
    larger = sorted(
        (c for c in combos if len(c) > POWER_MAX_SIZE), key=lambda c: -_independent(c, sctx)
    )
    return power + larger[:_SHORTLIST_K]


def _independent(bet_id: Sequence[int], sctx: GameScoringContext) -> float:
    """Cheap proxy for the fitted value: independent all-hit chance times the payout."""
    g = sctx.g
    arr = np.asarray(bet_id)
    return float(np.prod(g.p_fit[arr]) * _boost(arr, g) * sctx.payout_base_by_size[len(arr)])


def _boost(arr, g):
    modifier = np.prod(g.M[np.ix_(arr, arr)][np.triu_indices(len(arr), 1)])
    return modifier * np.prod(g.boosts[arr])


def copula_ev(bet_id: Sequence[int], sctx: GameScoringContext, p: np.ndarray) -> float | None:
    """Price the fitted or model chances using the same tiers as the search."""
    arr = np.asarray(bet_id)
    g = sctx.g
    boost = _boost(arr, g)
    if not boost:
        return None
    sig = psd_or_none(g.C[np.ix_(arr, arr)])
    _, ev = price_subset(
        g, p, tuple(bet_id), boost, sig, sctx.platform, sctx.full_payouts, sctx.bet_df
    )
    return ev


def score_subset(
    bet_id: Sequence[int], sctx: GameScoringContext, stat_by_label: dict
) -> dict | None:
    """Gross return and outright joint chance, including on a multi-tier entry."""
    ev = copula_ev(bet_id, sctx, sctx.g.p_fit)
    if ev is None:
        return None
    g, arr = sctx.g, np.asarray(bet_id)
    win = g.p_fit[arr] * (1 - g.p_push[arr])
    if len(arr) <= POWER_MAX_SIZE and not g.p_push[arr].any():
        joint = ev / (sctx.payout_base_by_size[len(arr)] * _boost(arr, g))
    else:
        joint = all_hit_probability(win, psd_or_none(g.C[np.ix_(arr, arr)]))
    return {
        "bet_id": tuple(bet_id),
        "bet_size": len(bet_id),
        "ev": ev,
        "win_prob": joint,
        "legs": [
            build_leg(
                {
                    **sctx.bet_df[i],
                    "League": sctx.league,
                    "Game": sctx.game,
                    "Date": sctx.date,
                    "Platform": sctx.platform,
                    "Stat": resolve_leg_stat(sctx.bet_df[i]["Market"], stat_by_label),
                }
            )
            for i in bet_id
        ],
    }
