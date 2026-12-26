"""The stories a board keeps for later audits of their text.

``current_game_stories.parquet`` is overwritten by every run, so nothing else records what a
story said of which legs. ``story_log_rows`` picks two stories a game and keeps, of each, the
text and the legs it was written from.
"""

from __future__ import annotations

import hashlib

import pandas as pd

# One menu: the stories one platform offers for one game.
_MENU = ["platform", "League", "Date", "Game"]
# What a leg is, without its prices: enough to check a text against.
_LEG_FIELDS = ("league", "player", "team", "stat", "bet", "line")
_KEPT = [
    *_MENU,
    "story_id",
    "headline",
    "dek",
    "lead",
    "lead_side",
    "lead_player",
    "sim_joint",
    "script",
    "script_joint",
    "script_team",
]


def story_log_rows(stories: pd.DataFrame) -> pd.DataFrame:
    """One row a logged story: its text and lead, and ``legs``, the legs both presets share.

    ``stories`` is the ``build_game_stories`` frame. A menu keeps the story it headlines and
    one other, chosen by a hash of the menu's key so a rerun keeps the same one and the log
    covers unled and split stories too.
    """
    builders = stories[stories["objective"] == "builder"].sort_values("story_id")
    moon_legs = stories[stories["objective"] == "moon"].set_index([*_MENU, "story_id"])["legs"]
    rows = []
    for menu, told in builders.groupby(_MENU, sort=False):
        rest = told[~told["lead"]]
        kept = [told[told["lead"]]]
        if not rest.empty:
            pick = int(hashlib.md5("|".join(menu).encode()).hexdigest(), 16) % len(rest)
            kept.append(rest.iloc[[pick]])
        for story in pd.concat(kept).to_dict("records"):
            moon = {_leg(leg) for leg in moon_legs[(*menu, story["story_id"])]}
            shared = [leg for leg in map(_leg, story["legs"]) if leg in moon]
            rows.append(
                {col: story[col] for col in _KEPT}
                | {"legs": [dict(zip(_LEG_FIELDS, leg, strict=True)) for leg in shared]}
            )
    return pd.DataFrame(rows, columns=[*_KEPT, "legs"])


def _leg(leg: dict) -> tuple:
    return tuple(leg[field] for field in _LEG_FIELDS)
