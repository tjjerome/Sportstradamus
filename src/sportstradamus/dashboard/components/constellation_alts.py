"""Alternate rungs on the constellation: whose ladder each belongs to and how much room they take.

The base map draws each ladder's main rung (``Main Line``); the other rungs of a player's
market or a game line's ladder wait behind *look deeper*, where each clusters on its main.
A main rung keeps its ``corr_key``, so the slip, the pair map and the bans all read it as
before; an alternate takes the key with its line in it, which is what lets a click on one
add that exact rung. A slip leg is a plain canonical leg with no ``Main Line`` of its own, so
which rung it is comes from its line against the game's ladder mains (:func:`ladder_mains`).

A deep game can bring a hundred-odd rungs, more than the frame holds at star size, so
:func:`frame_y` opens the frame in y before they are placed, the way the wider lens's sky
opens it: the figure grows by exactly the added y-range, so px per unit, and with it every
star's size and clearance, is unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import pandas as pd

from sportstradamus.dashboard.components.constellation_spacing import (
    _FRAME_INSET,
    _STAR_GAP_PX,
    X_RANGE,
    Y_RANGE,
)
from sportstradamus.leg_schema import leg_field
from sportstradamus.prediction.team_legs import corr_key

# Share of the lattice the drawn glyphs may claim before the frame opens, each counted as
# the square it clears, gap included. On the 12-24 slate's biggest ladders settle first
# overlapped two glyphs near 0.9 on the phone; 0.6 keeps a third of that in hand.
FILL_CEILING = 0.6


class LadderMain(NamedTuple):
    """A ladder's main rung: its line and the star key it is drawn under."""

    line: float
    key: str


def _ladder(leg: Mapping) -> str:
    """One side of one ladder: the player's market, or a game line's market and outcome.

    A game rung's ``corr_key`` carries its option id, unique per rung, so the ladder is read
    without it; a line's ``Market`` already names its window and outcome.
    """
    return f"{leg_field(leg, 'player')}|{leg_field(leg, 'market')}|{leg_field(leg, 'bet')}"


def ladder_mains(pool: pd.DataFrame | None) -> dict[str, LadderMain]:
    """Each ladder side's main rung in the game's ``pool``."""
    if pool is None or pool.empty:
        return {}
    return {
        _ladder(row): LadderMain(float(row["Line"]), corr_key(row))
        for row in pool.loc[pool["Main Line"]].to_dict("records")
    }


def alt_parent(leg: Mapping, mains: Mapping[str, LadderMain]) -> LadderMain | None:
    """The main rung of ``leg``'s ladder when ``leg`` is an alternate; None on a main rung.

    A leg whose ladder has no main rung in the pool (an expired offer, another game's leg)
    reads as its own main.
    """
    main = mains.get(_ladder(leg))
    return main if main is not None and float(leg_field(leg, "line")) != main.line else None


def star_key(leg: Mapping, mains: Mapping[str, LadderMain]) -> str:
    """The key ``leg``'s star is drawn and clicked under: its line joins it on an alternate."""
    return corr_key(leg, explicit_line=alt_parent(leg, mains) is not None)


def star_bans(
    bans: Mapping[str, str], pool: pd.DataFrame, mains: Mapping[str, LadderMain]
) -> dict[str, str]:
    """``bans`` re-keyed onto every rung's star: a platform refuses a pair whatever its line."""
    return dict(bans) | {
        star_key(row, mains): bans[corr_key(row)]
        for row in pool.to_dict("records")
        if corr_key(row) in bans
    }


def frame_y(
    sizes: Mapping[str, float], sides: Mapping[str, float], px: tuple[float, float]
) -> float:
    """The y half-range that keeps every glyph in ``sizes`` under ``FILL_CEILING``.

    A star with a side has only its own team's half, so each half carries its own stars
    within half the frame, and the centre's game lines can go either way.
    """
    area = dict.fromkeys((-1.0, 0.0, 1.0), 0.0)
    for key, size in sizes.items():
        area[sides[key]] += (size + _STAR_GAP_PX) ** 2
    need = max(2 * area[-1.0], 2 * area[1.0], sum(area.values()))
    height = need / (FILL_CEILING * 2 * X_RANGE * _FRAME_INSET * px[0])
    return max(Y_RANGE, height / (2 * _FRAME_INSET * px[1]))
