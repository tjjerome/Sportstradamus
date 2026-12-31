"""The *look deeper* lens — the game's remaining legs, drawn inside the map.

An optional overlay on ``constellation.py``'s figure that obeys one rule: a lens
may add stars, never move the ones already drawn. A click grows only the clicked
star's own glyph, which may nudge the neighbours it touches, and nothing
animates. *Look deeper* fades the game's remaining legs in as small stars
**inside** the constellation, each settled beside the main star it correlates
with (or into its own team's open space) with its ties drawn, so the map gains
detail instead of a second ring around it.

A deep star lands *near* the main star it belongs to, never on it: seeded polar
throws into rings that start outside that main's clear air and step outward,
own main's ground before another's, so the tie still reads for as long as there
is room beside it. ``constellation_spacing.settle`` takes the throws it did not
use as candidates, so only a star whose every ring is full falls back to the
lattice — placing every star on the lattice drew a ring of identical dots around
each main, which is a grid, not a sky. Everything already on screen goes to
``settle`` as ``fixed``, which is what makes "revealing a lens never moves a
star" a property of the geometry rather than a convention. Size and opacity both
carry the star's EV, so the tier ranks itself in a band that starts over the
engraving and stops under the main map's floor.

Every draw — the scatter and the main star an untied deep star borrows — is an
md5 of the key it belongs to (the seeding ``constellation_shapes.assign_templates``
uses) and never ``hash()``, whose ``str`` ordering ``PYTHONHASHSEED`` randomizes
between runs. Keying it on the star rather than on its rank is the second half of
the rule: a running counter re-deals every star behind the one you just clicked.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from types import MappingProxyType

import plotly.graph_objects as go

from sportstradamus.dashboard.components.constellation_spacing import (
    FRAME_INSET,
    STAR_GAP_PX,
    X_RANGE,
    Y_RANGE,
    settle,
)
from sportstradamus.dashboard.components.constellation_traces import (
    bet_marker_line,
    card_row,
    fill_marker,
    fill_meta,
    star_symbols,
)

# The legs the fit did not price: a flat cool gray, distinct from both a team color
# and GRAY (the unknown-team fallback and the label color), so it reads as "not
# priced" rather than as one more desaturated candidate.
DEEP_COLOR = "#5f6b80"
# Over the engraving's FILLER_SIZE (6) so a lens star never reads as decoration,
# under the main map's floor (SIZE_MIN 14) so it never outranks a real star.
DEEP_SIZE_MIN, DEEP_SIZE_MAX = 7, 13
# A thumb needs ~12 px; 20 stays under the 22 px mobile main floor.
DEEP_SIZE_MIN_MOBILE, DEEP_SIZE_MAX_MOBILE = 12, 20
DEEP_ALPHA_MIN = 0.25  # the tier's floor: present, never a distraction
_SIDE_FALLBACK_X = 0.6  # where an untied deep star heads when its half holds no main star
# How far past clear air a deep star may drift from its main: its neighbourhood,
# never halfway to the next one.
DEEP_SCATTER_PX = 28
DEEP_DARTS = 12  # seeded throws per ring
# A crowded star spirals out one DEEP_SCATTER_PX ring at a time before it takes
# the lattice: a dense tier that fell back on the first ring drew a grid again.
DEEP_RINGS = 4
# The strongest ties are the ones that placed the star; a 12-way fan off a 10 px
# star is not a reading, and a whole tier's fans are a thousand traces of payload.
DEEP_EDGES_PER_STAR = 2
_NONE: Mapping = MappingProxyType({})  # an empty, read-only default for a mapping argument


def deep_tier(node_info: Mapping[str, dict], keys: Sequence[str]) -> list[str]:
    """Every known leg that is not a main star, highest ``EV`` first.

    The legs the fit did not price follow the rest, and within one EV the higher
    Model EV leads; a leg no model prices (every line) comes after those it ties.
    """
    main = set(keys)

    def rank(key: str) -> tuple:
        ev, model_ev = node_info[key]["ev"], node_info[key]["model_ev"]
        return (ev is None, -(ev or 0.0), model_ev is None, -(model_ev or 0.0), key)

    return sorted((key for key in node_info if key not in main), key=rank)


def deep_positions(
    tier: Sequence[str],
    main_pos: Mapping[str, tuple[float, float]],
    sizes: Mapping[str, float],
    edges: Sequence[tuple[str, str, float]],
    node_team: Mapping[str, str | None],
    teams: Sequence[str],
    px: tuple[float, float],
    *,
    placed: Mapping[str, tuple[float, float]] = _NONE,
    targets: Mapping[str, tuple[float, float]] = _NONE,
    frame: tuple[float, float] = (X_RANGE, Y_RANGE),
) -> dict[str, tuple[float, float]]:
    """Place the deeper lens's stars inside the map, beside what they correlate with.

    A tied star targets the |rho|-weighted centroid of the main stars it is tied
    to, so a single tie puts the target *on* that star. An untied star borrows one
    of its own half's main stars instead, which spreads the field through the
    constellation rather than piling one blob per side; with no main star to
    borrow it falls back to its half's midpoint. The star then scatters off that
    target by seeded throw (:func:`_scatter_darts`) and hands ``settle`` the
    throws it did not use, so a star with room keeps a float position of its own
    and only a crowded one takes a lattice cell.

    Args:
        tier: the deep keys — iteration order is placement priority, and the
            caller puts its promoted keys first because a promoted star is lit
            with the lens shut, so its place must not depend on the tier growing
            around it.
        main_pos: the drawn map in data units, passed to ``settle`` as ``fixed`` so
            no main star can be pushed by a lens.
        sizes: marker px for every tier key and every main key.
        edges: signed ``(a, b, rho)`` ties over the main stars and the tier together.
        node_team: team code per tier key.
        teams: the matchup's two codes, sorted — index 0 owns the left half.
        px: rendered css px per data unit, ``(x, y)``.
        placed: stars an earlier pass put down — fixed like ``main_pos``, but
            neither a tie target nor a borrowed main.
        targets: a star clustered on one star (an alternate rung on its main)
            anchors there and throws its rings around it, so a crowded one takes the
            lattice cell nearest that star.
        frame: the axis ranges the stars stay inside.

    Returns:
        key -> position in data units, for the ``tier`` keys only.
    """
    rest = set(tier)
    ties: defaultdict[str, list[tuple[float, str]]] = defaultdict(list)
    for node_a, node_b, rho in edges:
        for one, other in ((node_a, node_b), (node_b, node_a)):
            if one in rest and other in main_pos:
                ties[one].append((abs(rho), other))
    side = {key: team_half(node_team.get(key), teams) for key in tier}
    mains_px = {key: (x * px[0], y * px[1]) for key, (x, y) in main_pos.items()}
    anchors: dict[str, tuple[float, float]] = {}
    candidates: dict[str, list[tuple[float, float]]] = {}
    for key in tier:
        target = targets[key] if key in targets else _aim(key, ties[key], main_pos, side[key])
        darts = _scatter_darts(key, target, mains_px, sizes, side[key], px, frame)
        # A clustered star anchors on its main itself, so a crowded one falls back to
        # the lattice cell nearest that main rather than nearest a random throw.
        anchors[key], candidates[key] = (
            (target, darts) if key in targets or not darts else (darts[0], darts[1:])
        )
    return settle(
        anchors,
        sizes,
        px,
        fixed={**main_pos, **placed},
        side=side,
        frame=frame,
        candidates=candidates,
    )


def _aim(
    key: str,
    ties: list[tuple[float, str]],
    main_pos: Mapping[str, tuple[float, float]],
    side: float,
) -> tuple[float, float]:
    """Where a deep star heads before its throw: its ties' centroid, else a borrowed main."""
    return _tie_target(ties, main_pos) if ties else _open_target(key, main_pos, side)


def _scatter_darts(
    key: str,
    target: tuple[float, float],
    mains_px: Mapping[str, tuple[float, float]],
    sizes: Mapping[str, float],
    side: float,
    px: tuple[float, float],
    frame: tuple[float, float],
) -> list[tuple[float, float]]:
    """Seeded throws around ``target``, nearest ring first, own main's ground first.

    The first ring starts outside the clear air of ``target``'s nearest main star
    and reaches ``DEEP_SCATTER_PX`` further out; each ring after it reaches one
    ``DEEP_SCATTER_PX`` further, ``DEEP_RINGS`` deep. Within every ring the throws
    that land nearer that main than any other come first, so a star keeps
    "beside its tie" — and the borrowed-main reading of an untied star — for as
    long as its own ground has room, and only a star whose neighbourhood is full
    drifts onto another main's. A throw that would leave the frame or cross onto
    the other team's half is dropped rather than clamped, since a clamp piles
    stars along the line it clamps to.

    ``mains_px`` is ``main_pos`` in px; the rings are measured there because the
    frame's aspect flips with the viewport.
    """
    size = sizes[key]
    at = (target[0] * px[0], target[1] * px[1])
    home = min(mains_px, key=lambda main: math.dist(at, mains_px[main]), default=None)
    r_lo = size / 2 + STAR_GAP_PX + (sizes[home] / 2 if home else 0.0)
    rng = random.Random(int(hashlib.md5(key.encode(), usedforsecurity=False).hexdigest(), 16))
    own: list[tuple[float, float]] = []
    other: list[tuple[float, float]] = []
    for ring in range(DEEP_RINGS):
        for _ in range(DEEP_DARTS):
            angle = rng.uniform(0, math.tau)
            radius = r_lo + DEEP_SCATTER_PX * (ring + rng.random())
            dart = (at[0] + radius * math.cos(angle), at[1] + radius * math.sin(angle))
            x, y = dart[0] / px[0], dart[1] / px[1]
            if x * side < 0 or abs(x) > frame[0] * FRAME_INSET or abs(y) > frame[1] * FRAME_INSET:
                continue
            nearest = min(mains_px, key=lambda main: math.dist(dart, mains_px[main]), default=None)
            (own if nearest == home else other).append((x, y))
    return own + other


def _tie_target(
    ties: list[tuple[float, str]], main_pos: Mapping[str, tuple[float, float]]
) -> tuple[float, float]:
    weight = sum(rho for rho, _ in ties)
    return (
        sum(rho * main_pos[key][0] for rho, key in ties) / weight,
        sum(rho * main_pos[key][1] for rho, key in ties) / weight,
    )


def _open_target(
    key: str, main_pos: Mapping[str, tuple[float, float]], side: float
) -> tuple[float, float]:
    """The main star an untied deep star borrows, drawn from its own half by key.

    The draw has to be a property of the key alone. A running rank would re-deal
    every star behind the one that leaves the sequence — which is what promoting a
    star does — and a click is not animated, so those stars would teleport.
    """
    half = [main for main in sorted(main_pos) if side == 0 or main_pos[main][0] * side >= 0]
    if not half:
        return (side * _SIDE_FALLBACK_X, 0.0)
    return main_pos[
        half[int(hashlib.md5(key.encode(), usedforsecurity=False).hexdigest(), 16) % len(half)]
    ]


def team_half(team: str | None, teams: Sequence[str]) -> float:
    """-1 / +1 for the half a team owns; 0 for a team that is neither side."""
    return teams.index(team) * 2.0 - 1.0 if team in teams else 0.0


def add_deep_trace(
    fig: go.Figure,
    keys: Sequence[str],
    pos: Mapping[str, tuple[float, float]],
    node_info: Mapping[str, dict],
    *,
    colors: Sequence[Sequence[str]],
    flip_colors: Sequence[Sequence[str]],
    alphas: Sequence[float],
    sizes: Mapping[str, float],
) -> None:
    """The deeper lens's own stars, as the one fade-able trace named ``deep``.

    Everything arrives per point because the tier carries two readings and a
    ranking inside each: a priced leg the cut left behind wears the candidate
    look, sized and lit by its EV, and a leg the fit did not price the cool gray
    of the lens itself at the tier's floor. A star's colours are one per team it
    wears (a game line's two, drawn as a gradient by ``fill_marker``).
    ``flip_colors`` is the full team colours each star burns once a click puts it
    in the slip; they ride as ``meta`` so the component can paint them before the
    rerun promotes the star.
    """
    if not keys:
        return
    fig.add_trace(
        go.Scatter(
            x=[pos[key][0] for key in keys],
            y=[pos[key][1] for key in keys],
            mode="markers",
            name="deep",
            marker={
                "symbol": star_symbols(node_info, keys),
                "size": [sizes[key] for key in keys],
                **fill_marker(colors),
                "opacity": list(alphas),
                "line": bet_marker_line(node_info, keys),
            },
            customdata=[card_row(key, node_info, False) for key in keys],
            hovertext=[node_info[key]["hover"] for key in keys],
            hoverinfo="none",
            meta=fill_meta(flip_colors),
        )
    )
