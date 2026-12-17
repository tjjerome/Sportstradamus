"""Render-only translation from a market slug to its human display name.

The slug (``PTS``, ``qb-yards``, ...) stays the logic key everywhere — training,
the archive, offer matching. This module only maps that key to prose for
display; nothing here is parsed back.
"""

import importlib.resources as pkg_resources
import json
from functools import cache

from sportstradamus import data
from sportstradamus.game_lines import WINDOW_LABELS
from sportstradamus.helpers.archive import archive_market

# What Underdog's team and match lines put before their stat slug (``match spread``), which the
# board keeps as the market when its platform map names the line no other way.
_APPEARANCE_PREFIXES = ("team ", "match ")


@cache
def _market_display() -> dict:
    with (pkg_resources.files(data) / "config/market_display.json").open() as f:
        return json.load(f)


def market_display_name(league: str, slug: str) -> str:
    """Display label for a market slug; the slug stays the logic key everywhere.

    The label is read under the league's own key, so a board name from a platform's
    map (NHL ``AST``, NBA ``fantasy points underdog``) reads like the league's other rows.
    A team or match line the table does not name reads as its stat slug, minus the
    appearance and league prefixes: ``match nba_1h_moneyline`` is ``1H Moneyline``.
    """
    key = archive_market(league, slug)
    names = _market_display().get(league, {})
    if key in names:
        return names[key]
    window, _, selection = key.partition(" ")
    market = selection.partition(" ")[0]
    if window in WINDOW_LABELS and market in {"moneyline", "spread", "total"}:
        return f"{WINDOW_LABELS[window]} {market}"
    if key.startswith(_APPEARANCE_PREFIXES):
        stat = key.partition(" ")[2].removeprefix(f"{league.lower()}_")
        return stat.replace("_", " ").title()
    return key
