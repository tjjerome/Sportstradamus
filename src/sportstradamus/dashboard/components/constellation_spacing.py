"""What the constellation shows and how close its stars may sit.

A busy game can offer more priced legs than the map can hold — a hundred
stars on a template's dozen vertices is a blob, not a reading. So the map draws a
bounded default set (:func:`default_stars`), the rest waits behind *look deeper*,
and whatever ends up drawn goes through one placement primitive
(:func:`settle`): the highest-priority stars keep their wanted position exactly
and only a star that would collide moves, to a free spot its caller offers or else the
nearest free cell of a fixed lattice, on its own team's half. Captions follow the same economy —
:func:`caption_positions` gives one only to the slip's stars and the biggest few
candidates, and only where the text box clears every glyph and every caption
already placed.

Distances are in screen px, not data units: the frame is far wider than it is
tall and flips shape between viewports, so two stars that read as separated on a
laptop can overlap on a phone at identical data coordinates. Everything here is
deterministic — a fixed lattice, ordered iteration, ties broken by first index —
because a golden pin on a star's position has to hold across processes.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Container, Mapping, Sequence

import numpy as np

from sportstradamus.leg_schema import is_priced, leg_field, leg_field_float
from sportstradamus.prediction.team_legs import is_line

X_RANGE, Y_RANGE = 1.6, 1.4  # the figure's locked axis ranges (constellation_traces.blank_figure)

# Data units to css px, per viewport: the desktop plot box is ~980x360 over the
# 3.2 x 2.8 unit frame, the phone's ~342 wide at the same height (measured on a
# 390 px viewport) — the aspect inversion SHAPE_SCALE_MOBILE is tuned for.
PX_PER_UNIT = (306.0, 128.6)
PX_PER_UNIT_MOBILE = (107.0, 128.6)

CELL_PX = 6  # lattice pitch: a nudged star lands within 6 px of ideal, invisible at star scale
STAR_GAP_PX = 6  # clear air between two glyphs' bounding circles
# Cells stay 12% inside each axis range — clear of the frame and the Cinzel team
# tags. The lattice therefore caps at |y| <= 1.232 while a desktop template vertex
# reaches 1.297, so a crowded edge star settles inward, never along the frame.
FRAME_INSET = 0.88

DEFAULT_STARS = 20  # the template's vertices plus stars along its drawing; 12 read thin
MIN_PER_TEAM = 6  # both halves populated — the floors scale with the cap, 4 + 4 is inert under 20
MAX_PER_PLAYER = 2  # one hot player's five markets must not own the map

CAPTION_TOP_K = 5  # captions for the slip plus the five biggest candidates; the rest hover
CHAR_WIDTH_EM = 0.6  # IBM Plex Mono's fixed advance — plotly cannot measure text server-side
_LINE_HEIGHT_EM = 1.25  # a caption is one line — plotly's single-line box at font_px
# A hairline between a caption and the glyph it labels: an abutting box differs
# from the glyph's edge by an ulp and the strict overlap test rejects the star's
# own caption at random positions.
_CAPTION_GAP_PX = 1
# Caption placements in the order tried, as plotly textposition plus the unit
# shift of the text box from the star: above, below, then beside it.
_PLACEMENTS = (
    ("top center", 0.0, 1.0),
    ("bottom center", 0.0, -1.0),
    ("middle right", 1.0, 0.0),
    ("middle left", -1.0, 0.0),
)


def settle(
    anchors: Mapping[str, tuple[float, float]],
    sizes: Mapping[str, float],
    px: tuple[float, float],
    *,
    fixed: Mapping[str, tuple[float, float]] | None = None,
    side: Mapping[str, float] | None = None,
    frame: tuple[float, float] = (X_RANGE, Y_RANGE),
    exclude: tuple[float, float, float, float] | None = None,
    candidates: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> dict[str, tuple[float, float]]:
    """Nearest free lattice cell to each anchor, given the stars already down.

    Args:
        anchors: key -> wanted position in data units. Iteration order is
            priority: an anchor with room keeps its position to the float, so
            passing the biggest stars first leaves them exactly on their vertices.
        sizes: marker px for every anchor and every ``fixed`` key.
        px: rendered css px per data unit, ``(x, y)`` — the whole solve runs in px
            because the frame's aspect (and so what "too close" means) flips with the
            viewport. A caller that rescales positions after the solve folds that
            factor in here, or the clearance it enforces is not the one drawn.
        fixed: stars that occupy space, never move, and are not returned.
        side: key -> -1 / +1 / 0, the half of the team axis a star may occupy.
            x = 0 is legal for both, mirroring ``constellation_layout._clamp_to_side``.
        frame: the figure's axis ranges; the lattice insets itself inside them.
        exclude: px rectangle ``(x0, y0, x1, y1)`` no star's centre may enter.
        candidates: key -> further data-unit positions to try in order once the
            anchor is taken, kept to the float like the anchor itself — a caller
            that scatters its anchors by seeded draw hands the draws it did not
            use here, and one that seats them on a drawing its other places on it, so a
            crowded star takes another of them before the lattice.

    Returns:
        key -> position in data units, for the ``anchors`` keys only.
    """
    # style: allow-complexity — one clear-air field built in one pass; the branches
    # are the placement rules themselves, not steps a helper could take away.
    grid = [
        np.arange(-limit * FRAME_INSET * scale, limit * FRAME_INSET * scale, CELL_PX)
        for limit, scale in zip(frame, px, strict=True)
    ]
    mesh = np.meshgrid(*grid)
    cells_x, cells_y = mesh[0].ravel(), mesh[1].ravel()
    clear = np.full(cells_x.shape, np.inf)  # px a newcomer's edge may still spread here
    if exclude is not None:
        x0, y0, x1, y1 = exclude
        inside = (cells_x >= x0) & (cells_x <= x1) & (cells_y >= y0) & (cells_y <= y1)
        clear[inside] = -np.inf
    occupied: list[tuple[float, float, float]] = []

    def occupy(x: float, y: float, size: float) -> None:
        np.minimum(clear, np.hypot(cells_x - x, cells_y - y) - size / 2 - STAR_GAP_PX, out=clear)
        occupied.append((x, y, size))

    for key, (x, y) in (fixed or {}).items():
        occupy(x * px[0], y * px[1], sizes[key])

    placed: dict[str, tuple[float, float]] = {}
    for key, anchor in anchors.items():
        size = sizes[key]
        for trial in (anchor, *(candidates or {}).get(key, ())):
            x, y = trial[0] * px[0], trial[1] * px[1]
            room = min(
                (
                    math.dist((x, y), (ox, oy)) - other / 2 - STAR_GAP_PX
                    for ox, oy, other in occupied
                ),
                default=math.inf,
            )
            banned = (
                exclude is not None
                and exclude[0] <= x <= exclude[2]
                and exclude[1] <= y <= exclude[3]
            )
            if room >= size / 2 and not banned:
                spot = trial
                break
        else:
            x, y = anchor[0] * px[0], anchor[1] * px[1]
            spot = anchor
            free = clear >= size / 2
            if side and side.get(key):
                free &= cells_x * side[key] >= 0
            reach = np.where(free, np.hypot(cells_x - x, cells_y - y), np.inf)
            nearest = int(np.argmin(reach))  # first index wins, so ties break deterministically
            if math.isfinite(reach[nearest]):  # nowhere legal to go: the anchor stands
                x, y = float(cells_x[nearest]), float(cells_y[nearest])
                spot = (x / px[0], y / px[1])
        placed[key] = spot
        occupy(x, y, size)
    return placed


def _question(line: Mapping) -> tuple:
    """What a line settles: one window's winner, spread or total, or one team's own market."""
    market = leg_field(line, "game_market")
    if isinstance(market, str):
        return leg_field(line, "game_window"), market
    return leg_field(line, "player"), leg_field(line, "market")


def default_stars(
    universe: Mapping[str, Mapping],
    teams: Sequence[str],
    *,
    cap: int = DEFAULT_STARS,
    per_team: int = MIN_PER_TEAM,
    per_player: int = MAX_PER_PLAYER,
) -> list[str]:
    """The game's strongest priced legs — the stars drawn before *look deeper*.

    Ranked by EV, but two floors bend the ranking so the map still reads
    as a matchup: each team fills ``per_team`` slots before the open ranking
    spends the rest, and no player carries more than ``per_player`` legs. Takes
    the defining rows (canonical legs or raw offer rows alike, via ``leg_field``)
    so the slate classifier can call it without building the figure's node info.

    ``cap`` bounds the open ranking, not the result: the team floors are filled
    first and keep what they took, so ``per_team`` times the number of teams
    overshoots ``cap`` when it is set above it (the shipped 6 + 6 sits under 20).

    A team, matchup or game line stands outside both floors and takes a slot only in
    the open ranking: a game's lines all carry its home team's code as their player,
    so read as one player they would cap at ``per_player`` and spend that team's floor.
    Only a question's highest-EV side competes: "A to win" and "B not to win" are one bet,
    and the other side repeats its ties with the signs flipped.
    """
    ranked = sorted(
        (key for key, leg in universe.items() if is_priced(leg)),
        key=lambda key: (-leg_field_float(universe[key], "ev"), key),
    )
    lines = {key for key in ranked if is_line(universe[key])}
    best_side: dict[tuple, str] = {}
    for key in ranked:
        if key in lines:
            best_side.setdefault(_question(universe[key]), key)
    folded = lines - set(best_side.values())
    ranked = [key for key in ranked if key not in folded]
    chosen: list[str] = []
    legs_of_player: Counter[str] = Counter()

    def fill(candidates: list[str], limit: int) -> None:
        for key in candidates:
            if len(chosen) >= limit:
                return
            player = str(leg_field(universe[key], "player"))
            if key not in chosen and legs_of_player[player] < per_player:
                chosen.append(key)
                legs_of_player[player] += key not in lines  # a line spends no player's cap

    for team in teams:
        own = [
            key for key in ranked if key not in lines and leg_field(universe[key], "team") == team
        ]
        fill(own, len(chosen) + per_team)
    fill(ranked, cap)
    return sorted(chosen)


def caption_positions(
    keys: Sequence[str],
    pos: Mapping[str, tuple[float, float]],
    sizes: Mapping[str, float],
    labels: Mapping[str, str],
    active: Container[str],
    px: tuple[float, float],
    *,
    font_px: int,
    top_k: int = CAPTION_TOP_K,
) -> dict[str, str]:
    """Key -> plotly ``textposition`` for the stars that get a caption; absent = none.

    The slip's stars come first, then the ``top_k`` biggest candidates — a
    caption marks importance, never selection (that stays fill + opacity, DESIGN
    §4a). Each tries above the star, below it, then beside it, and takes the
    first placement whose text box stays on the plot and clears every glyph and
    every caption already accepted — a caption the axis clips loses its first
    word, which on the phone was the player's name.
    """
    plot = (-X_RANGE * px[0], -Y_RANGE * px[1], X_RANGE * px[0], Y_RANGE * px[1])
    glyphs = [centered_box(pos[k][0] * px[0], pos[k][1] * px[1], sizes[k], sizes[k]) for k in keys]
    by_size = sorted(keys, key=lambda k: (-sizes[k], k))
    order = [k for k in by_size if k in active] + [k for k in by_size if k not in active][:top_k]

    boxes = list(glyphs)
    captions: dict[str, str] = {}
    for key in order:
        x, y = pos[key][0] * px[0], pos[key][1] * px[1]
        width = len(labels[key]) * CHAR_WIDTH_EM * font_px
        height = _LINE_HEIGHT_EM * font_px
        for placement, dx, dy in _PLACEMENTS:
            box = centered_box(
                x + dx * (sizes[key] / 2 + _CAPTION_GAP_PX + width / 2),
                y + dy * (sizes[key] / 2 + _CAPTION_GAP_PX + height / 2),
                width,
                height,
            )
            on_plot = (
                plot[0] <= box[0] and plot[1] <= box[1] and box[2] <= plot[2] and box[3] <= plot[3]
            )
            if on_plot and not any(_overlaps(box, other) for other in boxes):
                captions[key] = placement
                boxes.append(box)
                break
    return captions


def centered_box(
    x: float, y: float, width: float, height: float
) -> tuple[float, float, float, float]:
    return (x - width / 2, y - height / 2, x + width / 2, y + height / 2)


def _overlaps(box: tuple[float, ...], other: tuple[float, ...]) -> bool:
    return box[0] < other[2] and box[2] > other[0] and box[1] < other[3] and box[3] > other[1]


def throw_clash(
    disc: tuple[float, float, float],
    label: tuple[float, float, float, float],
    blocks: tuple[tuple[float, float, float, float], tuple[float, float, float, float]],
    rects: Sequence[tuple[float, float, float, float]],
    discs: Sequence[tuple[float, float, float]],
    frame: tuple[float, float, float, float],
) -> float:
    """How much of a throw lands on something already there; 0.0 when it clears.

    ``blocks`` is the map twice: the margin-grown footprint the disc must miss
    and the bare star box the label must miss. Boxes meet boxes by intersection
    area and circles by penetration depth — mixed units on purpose, since the sum
    is only ever read as a ranking between throws in a band too crammed for any
    of them to clear, and every term goes to zero exactly when the throw is clean.
    """
    x, y, radius = disc
    footprint, core = blocks

    def sink(cx: float, cy: float, reach: float, rect: tuple[float, float, float, float]) -> float:
        near = (min(max(cx, rect[0]), rect[2]), min(max(cy, rect[1]), rect[3]))
        return max(reach - math.dist((cx, cy), near), 0.0)

    def outside(rect: tuple[float, float, float, float]) -> float:
        return sum(
            max(gap, 0.0)
            for gap in (
                frame[0] - rect[0],
                frame[1] - rect[1],
                rect[2] - frame[2],
                rect[3] - frame[3],
            )
        )

    def area(
        one: tuple[float, float, float, float], two: tuple[float, float, float, float]
    ) -> float:
        return max(min(one[2], two[2]) - max(one[0], two[0]), 0.0) * max(
            min(one[3], two[3]) - max(one[1], two[1]), 0.0
        )

    total = outside((x - radius, y - radius, x + radius, y + radius)) + outside(label)
    total += sink(x, y, radius, footprint) + area(label, core)
    for rect in rects:
        total += sink(x, y, radius, rect) + area(label, rect)
    for other_x, other_y, other_radius in discs:
        total += max(radius + other_radius - math.dist((x, y), (other_x, other_y)), 0.0)
        total += sink(other_x, other_y, other_radius, label)
    return total
