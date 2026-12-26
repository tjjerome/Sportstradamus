"""An entry's price for the story menu, on the search's own payouts and correlations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sportstradamus.leg_schema import build_leg
from sportstradamus.prediction import team_legs
from sportstradamus.prediction.joint import psd_or_none
from sportstradamus.prediction.mixed_entries import all_hit_probability
from sportstradamus.prediction.parlay import (
    GameScoringContext,
    combo_value,
    price_subset,
    resolve_leg_stat,
)


def entry_value(
    bet_id: Sequence[int], sctx: GameScoringContext, p: np.ndarray
) -> tuple[float, float | None]:
    """An entry's gross all-hit payout and expected return at the legs' chances ``p``."""
    g, arr = sctx.g, np.asarray(bet_id)
    legs = [sctx.bet_df[i] for i in bet_id]
    sig = psd_or_none(g.C[np.ix_(arr, arr)])
    if any(map(team_legs.is_line, legs)):
        win = p * (1 - g.p_push)
        joint = all_hit_probability(win[arr], sig)
        value = combo_value(bet_id, g, legs, sctx.platform, win, sig, joint)
        return value["Boost"], value["EV"]
    modifier = np.prod(g.M[np.ix_(arr, arr)][np.triu_indices(len(arr), 1)])
    boost = float(modifier * np.prod(g.boosts[arr]))
    return price_subset(
        g, p, tuple(bet_id), boost, sig, sctx.platform, sctx.full_payouts, sctx.bet_df
    )


def score_subset(
    bet_id: Sequence[int], sctx: GameScoringContext, stat_by_label: dict
) -> dict | None:
    """An entry's fitted value, payout and all-hit chance, None at a size the app does not pay."""
    g, arr = sctx.g, np.asarray(bet_id)
    payout, ev = entry_value(bet_id, sctx, g.p_fit)
    if ev is None:
        return None
    win = g.p_fit[arr] * (1 - g.p_push[arr])
    return {
        "bet_id": tuple(bet_id),
        "bet_size": len(bet_id),
        "ev": ev,
        "payout": payout,
        "win_prob": all_hit_probability(win, psd_or_none(g.C[np.ix_(arr, arr)])),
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
