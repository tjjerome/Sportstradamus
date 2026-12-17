"""How an entry's numbers read on the slip rail, the locked shelf, the tickets and the stories.

An entry's fitted value leads as EV with the model's claim beside it as Model EV, in the
format a leg prints them. An entry with no fitted value (the fit did not price one of its
legs, or it was stored before the fit existed) shows its Model EV alone, and one holding a
leg no model prices (a team, matchup or game line) shows its Model EV as "—".
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import pandas as pd

from sportstradamus.dashboard.columns import number_text
from sportstradamus.dashboard.slip_engine import SlipScore, payout_check
from sportstradamus.leg_schema import leg_label
from sportstradamus.prediction.payouts import UNDERDOG_FLEX_CAP


def ev_text(ev: float | None, model_ev: float | None) -> str:
    """``"EV 0.95 · Model EV 1.12"``, or ``"Model EV 1.12"`` when ``ev`` is None or NaN.

    A blank ``model_ev`` (a slip holding a line) reads ``"Model EV —"``.
    """
    return " · ".join(f"{label} {value}" for label, value in ev_metrics(ev, model_ev))


def ev_metrics(ev: float | None, model_ev: float | None) -> list[tuple[str, str]]:
    """:func:`ev_text` as ``(label, value)`` metric pairs: EV then Model EV, or Model EV alone."""
    claim = ("Model EV", number_text(model_ev, ".2f"))
    return [claim] if pd.isna(ev) else [("EV", f"{ev:.2f}"), claim]


def rail_lines(score: SlipScore, legs: Sequence[Mapping]) -> list[str]:
    """The rail's lines for a slip of two or more legs.

    A priced slip leads with EV beside Model EV, then the Kelly stake and the fitted joint,
    and the pays-at-least lines follow. A slip the fit did not price shows its Model EV and
    its stake, and names each leg it could not price. A slip the platform refuses has no
    lines: the pair note says why.
    """
    if score.banned:
        return []
    if score.play_type == "Combo":
        if score.joint_p is None:
            return []
        return [
            f"Joint win probability {score.joint_p:.1%}",
            *payout_check(legs, score.play_type, score.joint_p, score.payout),
            *(
                [f"Quoted payout {score.payout:.2f}x · EV {score.ev:.2f}"]
                if score.ev is not None
                else []
            ),
        ]
    if score.bet_size > UNDERDOG_FLEX_CAP:
        return [f"Remove a pick to price a slip of up to {UNDERDOG_FLEX_CAP} legs."]
    if score.payout == 0:
        return [
            f"{score.play_type} · Confirm the in-app payout to price this entry.",
            *payout_check(legs, score.play_type, score.joint_p, score.payout),
        ]
    numbers = f"{ev_text(score.ev, score.model_ev)} · Kelly stake ${score.stake}"
    if score.ev is None:
        unpriced = ", ".join(leg_label(leg) for leg in legs if leg["fit_prob"] is None)
        return [
            numbers,
            f"No fitted chance for {unpriced}."
            if unpriced
            else "No verified payout for a reduced entry after a void.",
        ]
    return [
        f"{numbers} · joint {score.joint_p:.0%}",
        *_tier_details(score),
        *payout_check(legs, score.play_type, score.joint_p, score.payout),
    ]


# A sub-basis-point numerical difference is invisible in the two-decimal lift.
_LIFT_EPS = 1e-6


def _tier_details(score: SlipScore) -> list[str]:
    details = []
    if score.play_type == "Flex":
        source = "Estimated" if score.payout_approximate else "Payout"
        tiers = " · ".join(
            f"{score.bet_size - misses}/{score.bet_size} {amount:.2f}x"
            for misses, amount in enumerate(score.tiers)
        )
        details.append(f"{source} tiers · {tiers}")
    if score.indep_p is not None and (
        score.pair_mods or abs(score.joint_p - score.indep_p) > _LIFT_EPS
    ):
        effect = math.prod(m for _, _, m in score.pair_mods)
        details.append(
            f"All-hit lift {100 * (score.joint_p - score.indep_p):+.2f} pp · Platform adjustment {effect - 1:+.1%}"
        )
    return details
