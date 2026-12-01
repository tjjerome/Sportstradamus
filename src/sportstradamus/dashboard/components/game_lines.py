"""Team, matchup and game lines on the Games page, or the scar that stands in for them.

A line (``Market Level`` team, matchup or game) has no model, and no simulation yet. The page
feature-detects the focus game's lines, so the scar (``scars.coming_scar``) gives way by itself
the night they arrive.
"""

from __future__ import annotations

import pandas as pd

from sportstradamus.dashboard.columns import add_market_display, number_text
from sportstradamus.dashboard.components.offer_cards import render_offer_cards
from sportstradamus.dashboard.components.scars import LINES_LANE, coming_scar
from sportstradamus.dashboard.components.slip_state import add_leg
from sportstradamus.dashboard.narrative import game_date_mask


def render_game_lines(
    offers: pd.DataFrame, strip: dict | None, *, platform: str, game: str, date: str
) -> None:
    """The focus game's lines on ``platform`` and ``date`` as offer cards, or the scar.

    Add puts a line on the Games slip beside the stars. The scar shows the book's Total,
    Spread and favorite from ``strip``, the hero's ``narrative.context_strip`` read, which is
    ``None`` for a game with no context row.
    """
    lines = offers.loc[
        game_date_mask(offers, game, date)
        & (offers["Platform"] == platform)
        & (offers["Market Level"] != "player")
    ]
    if not lines.empty:
        render_offer_cards(add_market_display(lines), add_leg=add_leg)
        return
    facts = ""
    if strip:
        facts = (
            f"Total `{number_text(strip['game_total'], '.1f')}` · "
            f"Spread `{number_text(strip['spread'], '.1f')}` · "
            f"Favorite `{strip['fav_team'] or '—'}`"
        )
    coming_scar("Game lines", LINES_LANE, facts)
