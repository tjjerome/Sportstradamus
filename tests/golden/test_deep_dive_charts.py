"""Deep-dive History chart pins: colors, the app line, gold tag.

``history_chart`` draws a player's recent games as bars against the white dashed
``app_line_rule`` every deep-dive chart shares, gold-tagged with its value. These pins
assert the bars encode over/under with the theme green/red (P8 Phase C rev-3 recolor) and
a push — a result on an integer line — in the neutral gray.
"""

from __future__ import annotations

import pandas as pd

from sportstradamus.dashboard.components import deep_dive_charts
from sportstradamus.dashboard.components.deep_dive_charts import (
    build_recent_history,
    history_chart,
)
from sportstradamus.dashboard.theme import GOLD, GRAY, GREEN, RED

_APP_LINE = "#FFFFFF"
# Over green, under red, push gray — the one Side scale the deep-dive charts share.
_SIDE_SCALE = {"domain": ["Over", "Under", "Push"], "range": [GREEN, RED, GRAY]}


def _layers(chart) -> list[dict]:
    return chart.to_dict()["layer"]


def _rules(layers: list[dict]) -> list[dict]:
    return [
        lyr
        for lyr in layers
        if isinstance(lyr.get("mark"), dict) and lyr["mark"].get("type") == "rule"
    ]


def _marks_of_type(layers: list[dict], *types: str) -> list[dict]:
    return [
        lyr
        for lyr in layers
        if isinstance(lyr.get("mark"), dict) and lyr["mark"].get("type") in types
    ]


def _side_scale(chart) -> dict:
    """The Side color scale (domain and range), wherever it sits in the layer tree."""
    spec = chart.to_dict()
    stack = list(spec.get("layer", [spec]))
    while stack:
        node = stack.pop()
        if "layer" in node:
            stack.extend(node["layer"])
        scale = node.get("encoding", {}).get("color", {}).get("scale")
        if isinstance(scale, dict) and "range" in scale:
            return scale
    raise AssertionError("no Side color scale found")


def _history_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Label": ["@BOS", "vs NYK", "@PHI"],
            "StatValue": [22.0, 18.0, 26.0],
            "Side": ["Over", "Under", "Over"],
        }
    )


def test_history_bars_green_over_red_under_gray_push():
    chart = history_chart(_history_df(), 20.0)
    assert _side_scale(chart) == _SIDE_SCALE


_GAMELOG = pd.DataFrame(
    {
        "PLAYER_NAME": ["Star"] * 3,
        "GAME_DATE": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "PTS": [22.0, 20.0, 18.0],
    }
)
_SCHEMA = {"player": "PLAYER_NAME", "date": "GAME_DATE"}


def test_history_reads_a_game_on_an_integer_line_as_a_push(monkeypatch):
    """A tie pushes and the stake comes back, so the game is neither an Over nor an Under
    and its bar is neither green nor red."""
    monkeypatch.setattr(deep_dive_charts, "load_gamelog", lambda _league: _GAMELOG)
    df = build_recent_history(pd.Series({"Player": "Star"}), "NBA", "PTS", 20.0, _SCHEMA)
    assert df["Side"].tolist() == ["Over", "Push", "Under"]
    assert _side_scale(history_chart(df, 20.0)) == _SIDE_SCALE


def test_history_gold_line_tag_present():
    chart = history_chart(_history_df(), 23.5)
    texts = _marks_of_type(_layers(chart), "text")
    assert texts and texts[0]["mark"].get("color") == GOLD
    # The tag reads "line {x}" with the app line value, %.10g-formatted (no trailing zero).
    tag_row = texts[0]["encoding"]["text"]
    assert tag_row["field"] == "tag"


def test_history_app_line_still_white_dashed():
    rules = _rules(_layers(history_chart(_history_df(), 20.0)))
    assert len(rules) == 1
    assert rules[0]["mark"]["color"] == _APP_LINE and rules[0]["mark"].get("strokeDash")
    assert rules[0]["encoding"] == {"y": {"field": "Line", "type": "quantitative"}}
