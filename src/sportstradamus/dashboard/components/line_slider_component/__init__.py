"""Line-slider component: the Model tab's fit curve with a draggable line and rung buttons.

Altair can draw the curve but cannot drag its line and print the win chance as it moves
without a rerun per step, so the offer-detail dialog's Model tab draws in this declared
component. The served ``build/`` is **hand-authored static files** (no JS build toolchain, the
same pattern as ``astrolabe_component``); ``build/main.js`` speaks the Streamlit postMessage
protocol directly. Pure readout: dragging and the rung buttons move the line in the browser and
send nothing back to Python. Import-safe: no Archive, no network at import.
"""

from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_BUILD_DIR = Path(__file__).parent / "build"
_component = components.declare_component("line_slider", path=str(_BUILD_DIR))


def render_line_slider(payload: dict, *, key: str) -> None:
    """Draw ``deep_dive_ladder.slider_payload``'s plain-JSON dict; the key keeps one iframe.

    The component keeps the line where the user left it across reruns of the same offer and
    starts at ``payload["line"]`` when that changes.
    """
    _component(payload=payload, key=key, default=None)
