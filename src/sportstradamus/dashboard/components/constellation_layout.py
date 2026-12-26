"""How a game's correlation graph becomes star positions on a shape template.

The catalog in :mod:`constellation_shapes` says what the shapes *are*; this
module decides which one a game gets and where its legs land on it. Two steps
happen here, both pure functions over plain data so they test without a browser:

* **Clustering.** Three legs on one player, wired to each other at ρ 0.7, are one
  idea, not three. They collapse into a supernode that occupies a single vertex
  and gets exploded back into a tight knot at render time — otherwise a single
  hot player eats half a template and the shape stops reading.
* **Classification.** A game whose legs hang off one player looks nothing like a
  game that stacks two lineups against each other. Naming that difference is what
  lets the assigner deal a radial template to the first and a two-lobed one to
  the second.

Every threshold arrives as an argument (production passes
:func:`constellation_shapes.tuning`, tests pass explicit values), so retuning the
engine is a JSON edit and a browser rerun.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Container, Sequence

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

# Fewest supernodes that can carry a shape at all. Below this the cascade answers
# "generic" before measuring anything — three points describe a triangle, not an
# object, and every metric below is noise at n=2.
_MIN_CLASSIFIABLE_NODES = 4

# Knot geometry. A 2-member cluster rings its vertex at _EXPLODE_R0; each further
# member widens it by _EXPLODE_DR up to _EXPLODE_RMAX, past which the knot stops
# reading as one bright point and starts reading as separate stars. The ceiling
# also keeps members apart at the 22px mobile touch floor.
_EXPLODE_R0, _EXPLODE_DR, _EXPLODE_RMAX = 0.05, 0.015, 0.11

# The x band each side's extra seats come from: its own half, and for a leg on neither team
# a strip about the axis, where the layout puts a cross-matchup star anyway.
_SEAT_BAND = {"L": (-1.0, 0.0), "R": (0.0, 1.0), None: (-0.2, 0.2)}

# A straight tie is sampled at this many points, and a point this close to a line of the
# drawing (template units, about a star's own radius) counts as running along it.
_TIE_CHECKS = 24
_ON_LINE = 0.05

# What a length of tie on the drawing costs, against 1 for the same length off it: enough to
# bring tied stars together where the drawing has no say.
_LENGTH_PULL = 0.1

# A trade of seats under this gain is float noise, and two of them could swap back and forth.
_WORTH_A_TRADE = 1e-9

_ZERO_READINGS = {
    "n": 0,
    "cross_share": 0.0,
    "top_share": 0.0,
    "mean_degree": 0.0,
    "diameter_frac": 0.0,
    "density": 0.0,
}


def cluster_players(
    nodes: list[str],
    edges: list[tuple[str, str, float]],
    rho_min: float,
    *,
    lines: Container[str] = frozenset(),
) -> dict[str, list[str]]:
    """Map supernode key -> its member leg keys, sorted.

    Leg keys are ``"Player|Market|Bet"``. Same-player legs merge along pairwise
    ``|rho| >= rho_min`` connected components; different players never merge, however
    correlated, because two players stacking is exactly the structure the star map
    exists to show. A team, matchup or game line (a key in ``lines``) never merges:
    a game's lines all carry its home team's code as their player, yet each is a bet
    of its own. Singletons pass through under their own key.
    """
    graph = nx.Graph()
    graph.add_nodes_from(sorted(nodes))
    for node_a, node_b, rho in edges:
        same_player = node_a.split("|")[0] == node_b.split("|")[0]
        if abs(rho) >= rho_min and same_player and node_a not in lines and node_b not in lines:
            graph.add_edge(node_a, node_b)
    clusters = {}
    for component in nx.connected_components(graph):
        members = sorted(component)
        clusters["+".join(members)] = members
    return clusters


def collapse_edges(
    edges: list[tuple[str, str, float]],
    clusters: dict[str, list[str]],
) -> list[tuple[str, str, float]]:
    """Rewrite ``edges`` onto supernodes, keeping the strongest member pair.

    Averaging instead would bury the adjacency signal clustering exists to
    expose. Edges that land inside one supernode disappear — they are the knot.
    """
    supernode_of = {member: key for key, members in clusters.items() for member in members}
    strongest: dict[tuple[str, str], float] = {}
    for node_a, node_b, rho in edges:
        pair = tuple(sorted((supernode_of[node_a], supernode_of[node_b])))
        if pair[0] != pair[1]:
            strongest[pair] = max(strongest.get(pair, 0.0), abs(rho))
    return [(a, b, weight) for (a, b), weight in sorted(strongest.items())]


def _graph_readings(
    supernodes: list[str],
    node_team: dict[str, str | None],
    edges: list[tuple[str, str, float]],
) -> dict:
    """The six raw metrics behind a topology verdict.

    Surfaced in the Games tuning expander so thresholds get set against observed
    values rather than guesses.
    """
    count = len(supernodes)
    if not edges or count < 2:
        return {**_ZERO_READINGS, "n": count}

    graph = nx.Graph()
    graph.add_nodes_from(sorted(supernodes))
    incident = dict.fromkeys(supernodes, 0.0)
    total = cross = 0.0
    for node_a, node_b, weight in edges:
        graph.add_edge(node_a, node_b)
        incident[node_a] += weight
        incident[node_b] += weight
        total += weight
        if node_team.get(node_a) != node_team.get(node_b):
            cross += weight

    diameter = max(nx.diameter(graph.subgraph(part)) for part in nx.connected_components(graph))
    return {
        "n": count,
        "cross_share": cross / total,
        "top_share": max(incident.values()) / (2 * total),
        "mean_degree": 2 * graph.number_of_edges() / count,
        "diameter_frac": diameter / count,
        "density": 2 * graph.number_of_edges() / (count * (count - 1)),
    }


def topology_class(
    supernodes: list[str],
    node_team: dict[str, str | None],
    edges: list[tuple[str, str, float]],
    cfg: dict,
) -> tuple[str, dict]:
    """Classify a collapsed game graph as ``hub``/``chain``/``twin``/``mesh``/``generic``.

    First match wins, and the order is deliberate: twin before hub, because a
    two-cluster graph usually *contains* a local hub per side and the two-lobe read
    is the truer one; hub before chain, because a star trivially satisfies low mean
    degree; mesh last, its being the densest signature and the hardest to fake.
    ``generic`` is the no-match answer — the game keeps the spring layout.
    """
    readings = _graph_readings(supernodes, node_team, edges)
    if readings["n"] < _MIN_CLASSIFIABLE_NODES or not edges:
        return "generic", readings

    two_teams = len({node_team.get(node) for node in supernodes}) > 1
    if two_teams and readings["cross_share"] < cfg["twin_cross_share"]:
        return "twin", readings
    if readings["top_share"] >= cfg["hub_top_share"]:
        return "hub", readings
    if (
        readings["mean_degree"] <= cfg["chain_mean_degree"]
        and readings["diameter_frac"] >= cfg["chain_diameter_frac"]
    ):
        return "chain", readings
    if readings["density"] >= cfg["mesh_density"]:
        return "mesh", readings
    return "generic", readings


def _clamp_to_side(x: float, reference: float) -> float:
    """Hold ``x`` on ``reference``'s side of the team axis.

    A star that drifts across x=0 reads as the other team's, which is the one
    thing the layout is not allowed to lie about. Stars whose reference sits on
    the axis (a centre vertex) are free to move either way.
    """
    if reference < 0:
        return min(x, 0.0)
    if reference > 0:
        return max(x, 0.0)
    return x


def _extra_seats(
    strokes: np.ndarray, side: str | None, taken: Sequence[tuple[float, float]], count: int
) -> list[tuple[float, float]]:
    """``count`` more seats on a side's half of the drawing, each as far as can be from the rest.

    A template has fewer vertices than a busy game has legs, and it is never stretched to
    fit one: it has to stay visibly the same shape across games. So the extras trace more
    of the drawing. Taking the emptiest stretch of line each time spreads them over the whole
    object and, unlike a seeded throw, deals the same game the same way with no draw at all.
    """
    low, high = _SEAT_BAND[side]
    points = strokes[(strokes[:, 0] >= low) & (strokes[:, 0] <= high)]
    room = np.min([np.hypot(*(points - seat).T) for seat in taken], axis=0)
    seats = []
    for _ in range(count):
        seat = points[int(np.argmax(room))]
        room = np.minimum(room, np.hypot(*(points - seat).T))
        seats.append((float(seat[0]), float(seat[1])))
    return seats


def _vertex_pools(vertices: dict[int, dict], teams: list[str]) -> dict[str | None, list[int]]:
    """Vertex ids each side may draw from, most prominent first.

    Centre vertices sit in every pool rather than being reserved: a template's
    spine is often its most important star (a medal's disc centre is prominence
    1), so withholding it from both teams would leave the shape headless. Sides
    draw from a shared used-set, so a contested centre goes to whoever picks
    first — and the caller lets the scarcer team pick first.
    """
    by_side = defaultdict(list)
    for vid in sorted(vertices, key=lambda v: (vertices[v]["prominence"], v)):
        by_side[vertices[vid]["side"]].append(vid)
    pools: dict[str | None, list[int]] = {
        side: by_side[side] + by_side["C"] for side in ("L", "R")[: len(teams)]
    }
    # A leg on neither team never takes a team's half: past the spine it is seated about the axis.
    pools[None] = by_side["C"]
    return pools


def _tie_costs(strokes: np.ndarray, seats: np.ndarray) -> np.ndarray:
    """What a straight tie between each two seats costs: the length it runs off the drawing."""
    ways = seats[:, None] - seats
    steps = np.linspace(0, 1, _TIE_CHECKS)[:, None, None, None]
    gap, _ = cKDTree(strokes).query(seats + steps * ways)
    return np.hypot(ways[..., 0], ways[..., 1]) * ((gap > _ON_LINE).mean(axis=0) + _LENGTH_PULL)


def _swap_to_fit(
    seat_of: np.ndarray, ties: np.ndarray, costs: np.ndarray, allowed: np.ndarray
) -> np.ndarray:
    """Trade seats, best trade first, until none lowers Σ ρ² · cost over the ties.

    A row past the last star is an empty seat, so a star moving to one is a trade as well.
    """
    seat_of = seat_of.copy()
    while True:
        held = costs[np.ix_(seat_of, seat_of)]
        moved = ties @ held  # what each row's ties would cost it from each other row's seat
        stay = np.diag(moved)
        change = moved + moved.T - stay[:, None] - stay + 2 * ties * held
        legal = allowed[:, seat_of]
        change[~(legal & legal.T)] = 0.0
        one, other = np.unravel_index(np.argmin(change), change.shape)
        if change[one, other] > -_WORTH_A_TRADE:
            return seat_of
        seat_of[[one, other]] = seat_of[[other, one]]


def assign_stars(
    supernodes: list[str],
    node_team: dict[str, str | None],
    teams: list[str],
    edges: list[tuple[str, str, float]],
    template: dict,
    strokes: np.ndarray,
) -> tuple[dict[str, tuple[float, float]], list[int]]:
    """Lay a game's supernodes onto a template's vertices, and past those onto its drawing.

    Returns ``(positions, filler_vertex_ids)`` — every supernode placed, plus the
    vertices nobody filled, which the renderer draws as faint stars so the shape
    still reads when a game is thinner than its template. Loose by design: a
    single-team game leaves the far side entirely to fillers, and that empty half
    is the truth about the game.

    A side with more supernodes than free vertices, the normal case, first gets more seats
    along ``strokes``, the drawing's lines (:func:`_extra_seats`). The busiest supernode takes
    the most prominent free seat, and so on down, which decides outright for an uncorrelated
    game. From there stars trade seats within their side so the straight gold ties run along
    the drawing as far as they can, the strongest counting most.
    """
    vertices = {vertex["id"]: vertex for vertex in template["vertices"]}
    seats = [(vertex["x"], vertex["y"]) for vertex in template["vertices"]]
    side_of_team = dict(zip(teams, ("L", "R"), strict=False))

    strength: dict[str, float] = dict.fromkeys(supernodes, 0.0)
    for node_a, node_b, weight in edges:
        strength[node_a] += abs(weight)
        strength[node_b] += abs(weight)

    members: dict[str | None, list[str]] = defaultdict(list)
    for node in sorted(supernodes, key=lambda n: (-strength[n], n)):
        members[side_of_team.get(node_team.get(node))].append(node)

    pools = _vertex_pools(vertices, teams)
    seat_of: dict[str, int] = {}
    # Scarcest side first, so a contested centre vertex goes where it is needed most.
    for side in sorted(members, key=lambda s: (len(pools[s]) - len(members[s]), s or "")):
        free = [seat for seat in pools[side] if seat not in seat_of.values()]
        short = max(len(members[side]) - len(free), 0)
        extra = _extra_seats(strokes, side, seats, short)
        added = range(len(seats), len(seats) + len(extra))
        seats += extra
        pools[side] = [*pools[side], *added]
        seat_of |= zip(members[side], [*free, *added], strict=False)

    nodes = list(seat_of)
    ties = np.zeros((len(seats), len(seats)))
    for node_a, node_b, weight in edges:
        one, other = nodes.index(node_a), nodes.index(node_b)
        # Squared, so a few strong ties are not outvoted by many weak ones.
        ties[one, other] = ties[other, one] = weight**2
    allowed = np.ones(ties.shape, dtype=bool)
    for row, node in enumerate(nodes):
        allowed[row] = np.isin(range(len(seats)), pools[side_of_team.get(node_team.get(node))])
    empty = sorted(set(range(len(seats))) - set(seat_of.values()))
    settled = _swap_to_fit(
        np.array([*seat_of.values(), *empty]), ties, _tie_costs(strokes, np.array(seats)), allowed
    )
    positions = {node: seats[seat] for node, seat in zip(nodes, settled, strict=False)}
    return positions, sorted(vid for vid in settled[len(nodes) :].tolist() if vid in vertices)


def explode_clusters(
    positions: dict[str, tuple[float, float]],
    clusters: dict[str, list[str]],
) -> dict[str, tuple[float, float]]:
    """Expand each supernode back into its member legs.

    A singleton sits exactly on its vertex. Two or more ring it, starting at -90°
    and equally spaced, tight enough to read as one bright point while every star
    stays its own leg you can tap. A knot beside the team axis clamps rather than
    spilling a leg onto the wrong team's half.
    """
    exploded = {}
    for key, members in clusters.items():
        origin = positions[key]
        if len(members) == 1:
            exploded[members[0]] = origin
            continue
        radius = min(_EXPLODE_R0 + _EXPLODE_DR * (len(members) - 2), _EXPLODE_RMAX)
        for index, member in enumerate(sorted(members)):
            angle = -math.pi / 2 + 2 * math.pi * index / len(members)
            exploded[member] = (
                _clamp_to_side(origin[0] + radius * math.cos(angle), origin[0]),
                origin[1] + radius * math.sin(angle),
            )
    return exploded
