"""How an entry's numbers read on the slip rail, the locked shelf, the tickets and the stories.

An entry's fitted value leads as EV with the model's claim beside it as Model EV, in the
format a leg prints them. An entry with no fitted value (the fit did not price one of its
legs, or it was stored before the fit existed) shows its Model EV alone, and one holding a
leg no model prices (a team, matchup or game line) shows its Model EV as "—".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from sportstradamus.dashboard.columns import number_text
from sportstradamus.dashboard.slip_engine import SlipScore, payout_check
from sportstradamus.leg_schema import leg_label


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
    numbers = f"{ev_text(score.ev, score.model_ev)} · Kelly stake ${score.stake}"
    if score.ev is None:
        unpriced = ", ".join(leg_label(leg) for leg in legs if leg["fit_prob"] is None)
        return [numbers, f"Not priced: only one side is posted for {unpriced}."]
    return [
        f"{numbers} · joint {score.joint_p:.0%}",
        *payout_check(legs, score.play_type, score.joint_p, score.payout),
    ]
