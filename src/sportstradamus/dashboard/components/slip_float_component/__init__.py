"""Slip-float component: a locked slip's summary in a window that floats over the DFS app.

A phone browser can draw over another app only through the picture-in-picture window, and that
window takes a video. So ``build/main.js`` draws the slip on a canvas, streams the canvas into a
muted video and sends the video to picture-in-picture on a tap; the window's skip buttons walk
the app's slips. The served ``build/`` is **hand-authored static files** (no JS build toolchain,
the same pattern as ``line_slider_component``). Nothing comes back to Python.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import streamlit.components.v1 as components

from sportstradamus.dashboard.components.slip_state import DEFAULT_PLATFORM, offer_indices
from sportstradamus.dashboard.legs import bet_word, last_name, market_name
from sportstradamus.leg_schema import leg_label, leg_level

_BUILD_DIR = Path(__file__).parent / "build"
_component = components.declare_component("slip_float", path=str(_BUILD_DIR))


def _float_leg(leg: Mapping, idx: int | None, offers: pd.DataFrame) -> dict:
    if leg_level(leg) != "player":
        return {"label": leg_label(leg), "side": "", "line": ""}
    # The app opens a player's market on its main line, so only another line needs naming. A
    # leg the board no longer holds (its line moved, its game started) can't be called main.
    main = idx is not None and offers.at[idx, "Main Line"]
    return {
        "label": f"{last_name(leg['player'])} {market_name(leg)}",
        "side": bet_word(leg["bet"])[0],
        "line": "" if main else f"{leg['line']:.10g}",
    }


def float_payload(slips: pd.DataFrame, offers: pd.DataFrame) -> dict[str, list[dict]]:
    """Each app's locked slips as the floating window draws them, in the order given.

    A slip is ``{head, legs}``: ``head`` its entry type and stake, a leg ``{label, side, line}``
    with ``side`` ``O``/``U`` and ``line`` blank on a main line. A team, matchup or game line
    reads as its whole ``leg_label``, side and line blank. The default app leads.
    """
    apps: dict[str, list[dict]] = {}
    for row in slips.to_dict("records"):
        indices = offer_indices(row["legs"], row["platform"], offers)
        apps.setdefault(row["platform"], []).append(
            {
                "head": f"{row['play_type']} · ${row['stake']:,.2f}",
                "legs": [
                    _float_leg(leg, idx, offers)
                    for leg, idx in zip(row["legs"], indices, strict=True)
                ],
            }
        )
    return dict(sorted(apps.items(), key=lambda item: (item[0] != DEFAULT_PLATFORM, item[0])))


def render_slip_float(slips: pd.DataFrame, offers: pd.DataFrame) -> None:
    """One button per app holding locked slips; a tap floats that app's slips."""
    _component(payload=float_payload(slips, offers), key="slip_float", default=None)
