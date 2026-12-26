"""Everything upstream of drawing a constellation's stars, plus the engraving under them.

One night's offers come in; per game this decides which legs are stars, what the
correlation web among them looks like, which sports-object template the game was
dealt, where each star lands on it, and how its art and outline get drawn.
``constellation.py`` owns the figure itself — the stars, the gold edges, the two
lenses; this owns the shape half. The catalog lives in ``constellation_shapes``
and the graph maths in ``constellation_layout``.

Dealing is per **date**, not per league. A shape is a game's identity for the
night, so no two games showing at once may wear the same one — which means the
deal has to see every league's slate at once. Each game still draws only from
what its own league is eligible for: the general library of unaffiliated objects
that most of the bank is, plus that league's own equipment. Another league's gear
is never on the table, so an NFL night cannot be dealt The Bat.

Uncached here: ``dashboard.data.load_slate_shapes`` caches the night's deal on both
snapshots and on the catalog file's mtime, because the catalog's ``tuning`` block is
the owner's live surface and an edit has to reclassify and re-deal on the very next
browser rerun.
"""

from __future__ import annotations

from collections.abc import Container, Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sportstradamus.dashboard.assets import constellation_layer, constellation_strokes
from sportstradamus.dashboard.components.constellation_alts import LadderMain, star_key
from sportstradamus.dashboard.components.constellation_layout import (
    assign_stars,
    cluster_players,
    collapse_edges,
    explode_clusters,
    topology_class,
)
from sportstradamus.dashboard.components.constellation_shapes import (
    assign_templates,
    shape_catalog,
    tuning,
)
from sportstradamus.dashboard.components.constellation_spacing import default_stars
from sportstradamus.leg_schema import is_priced, leg_field
from sportstradamus.prediction.team_legs import corr_key, is_line

# |ρ| floor for two legs to count as tied — the story-menu edge floor.
MIN_EDGE_RHO = 0.05
# |ρ| floor to draw a tie on the map and place stars by it, one for every game so a line always
# means the same strength. Higher, and basketball, whose ties are mostly 0.1 to 0.2, goes bare.
MIN_LINE_RHO = 0.1

# The Phase D decoration layer: an engraving under the stars, never gold. Gold is
# the correlation-edge color and nothing else, so no engraved stroke can be
# misread as a ρ tie.
#
# Art layers bake a 0.55 alpha peak (scripts/constellation_art.py); this opacity renders
# that peak at about 0.19, under the DESIGN §3 ceiling of 0.20 for static ambient art.
ART_OPACITY = 0.36
_OUTLINE_COLOR = "rgba(230,233,239,0.22)"  # theme TEXT #E6E9EF
_OUTLINE_GLOW_COLOR = "rgba(230,233,239,0.08)"  # the same stroke, wider and fainter
_FILLER_COLOR = "rgba(138,145,160,0.30)"  # theme GRAY #8A91A0
_OUTLINE_WIDTH, _OUTLINE_GLOW_WIDTH = 1, 4
FILLER_SIZE = 6  # under the star floor, so a filler can never be mistaken for a leg
DECORATION = "decoration"

# S1's star-bearing ceiling: a glyph any higher clips the frame once the renderer stretches y.
_SEAT_Y = 0.9
# Points an outline stroke is read at where a template has no drawing to trace.
_OUTLINE_POINTS = 20

# Templates are authored in a true square; the figure's frame is not one, and which
# way it leans flips with the viewport. Desktop puts 3.2 x-units across ~980px against
# 2.8 of y over a 380px figure — a circle renders ~2.4x wide. The phone is near-square
# at the same height and inverts it to ~0.87x, so one constant pair would round the
# medal and turn the diamond into a kite. Each viewport therefore carries its own
# (x, y), sized to fill the frame and land a circle ~1.2x wide: correcting the last of
# it would squeeze the desktop map into a portrait strip and throw away the left-right
# spread the two teams are read by, and ~1.2x is inside "loose".
SHAPE_SCALE = (0.69, 1.38)
SHAPE_SCALE_MOBILE = (1.30, 0.98)


def game_universe(
    pool: pd.DataFrame | None,
    slip_legs: Sequence[Mapping],
    mains: Mapping[str, LadderMain],
) -> dict[str, Mapping]:
    """``star key -> the row that defines it``: the main rungs the fit priced plus every slip leg.

    The static node set — it depends on the game's offers, not on which legs are in
    the slip (the slip only decides which stars light up) — so the map never
    reshuffles when a leg is added. The board's slate picks do not gate it: a slate
    flags at most ``live_fit.PICKS_PER_SLATE`` picks per pick kind, which leaves most
    games with few or none. Alternate rungs wait behind *look deeper*, but a slip leg is
    kept whichever rung it is or whether the fit priced it, under its own star key
    (``constellation_alts.star_key`` against the game's ``mains``), so a slip never loses
    one of its own stars. Returns the defining row rather than anything derived from it
    because the two callers want different things out of it: the figure reads a star's
    whole hover card, the classifier only its team.
    """
    universe: dict[str, Mapping] = {}
    if pool is not None and not pool.empty:
        for row in pool.loc[pool["Main Line"]].to_dict("records"):
            if is_priced(row):
                universe.setdefault(corr_key(row), row)
    for leg in slip_legs:
        universe.setdefault(star_key(leg, mains), leg)
    return universe


def teams_of(game: str) -> list[str]:
    """The matchup's two team codes, sorted — the two anchored sides."""
    return sorted(set(game.split("/"))) if game else []


def rho_map(corr: pd.DataFrame | None, league: str, game: str) -> dict[frozenset, float]:
    """Map ``frozenset(leg_a, leg_b) -> rho`` for one game's ``current_game_corr`` slice."""
    if corr is None or corr.empty:
        return {}
    slice_df = corr.loc[(corr["League"] == league) & (corr["Game"] == game)]
    return {
        frozenset((row.leg_a, row.leg_b)): float(row.rho)
        for row in slice_df.itertuples(index=False)
    }


def game_edges(
    keys: list[str], rho: Mapping[frozenset, float], floor: float
) -> list[tuple[str, str, float]]:
    """Every correlation tie among shown nodes (|ρ| ≥ ``floor``), signed and sorted.

    Sorted so the record order — hence the figure — is deterministic.
    """
    node_set = set(keys)
    out = []
    for pair, r in rho.items():
        if abs(r) < floor:
            continue
        a, b = sorted(pair)
        if a in node_set and b in node_set:
            out.append((a, b, r))
    return sorted(out)


def supernodes(
    nodes: list[str],
    node_team: dict[str, str | None],
    edges: list[tuple[str, str, float]],
    *,
    lines: Container[str] = frozenset(),
) -> tuple[dict[str, list[str]], dict[str, str | None], list[tuple[str, str, float]]]:
    """Collapse a game's legs into supernodes: ``(clusters, team per cluster, edges)``.

    Both the slate classifier and the per-game layout start here, so they always
    agree about how many nodes a game really has. ``lines`` never collapse
    (``cluster_players``).
    """
    clusters = cluster_players(nodes, edges, tuning()["cluster_rho"], lines=lines)
    return (
        clusters,
        {key: node_team[members[0]] for key, members in clusters.items()},
        collapse_edges(edges, clusters),
    )


def template_strokes(template: dict) -> np.ndarray:
    """Points along the lines a template's stars sit on: its drawing's, else its outline's."""
    if template["image"]:
        points = constellation_strokes(template["image"])
    else:
        xy = {v["id"]: np.array([v["x"], v["y"]]) for v in template["vertices"]}
        points = np.concatenate(
            [np.linspace(xy[a], xy[b], _OUTLINE_POINTS) for a, b in template["outline"]]
        )
    return points[np.abs(points[:, 1]) <= _SEAT_Y]


def spots_on_drawing(
    pos: Mapping[str, tuple[float, float]],
    template: dict,
    scale: tuple[float, float],
    px: tuple[float, float],
) -> dict[str, list[tuple[float, float]]]:
    """Each star's other places on the drawing, nearest first and on its own team's half.

    ``settle`` takes the first with room, so a star another one crowds slides along the
    drawing's lines rather than off into the sky beside them.
    """
    spots = template_strokes(template) * scale
    out = {}
    for key, (x, y) in pos.items():
        own = spots[spots[:, 0] * np.sign(x) >= 0]
        reach = np.hypot(*((own - (x, y)) * px).T)
        out[key] = [(float(a), float(b)) for a, b in own[np.argsort(reach, kind="stable")]]
    return out


def template_positions(
    nodes: list[str],
    node_team: dict[str, str | None],
    teams: list[str],
    edges: list[tuple[str, str, float]],
    template: dict,
    scale: tuple[float, float],
    *,
    lines: Container[str] = frozenset(),
) -> tuple[dict[str, tuple[float, float]], list[int]]:
    """Star positions on ``template``, plus the vertices no star filled.

    A player's tightly-tied legs first collapse into a supernode so a three-leg knot
    claims a single vertex rather than eating three, then the supernodes take
    vertices and explode back into their legs. Template coordinates never go through
    the spring layout's ``_rescale``: the stars have to land on the drawing, which
    sits in the same [-1, 1] box, and the same template has to stay visibly
    the same shape from one game to the next. The only thing applied to them is
    ``scale``, the viewport's aspect correction, which the engraving takes too.
    """
    clusters, super_team, collapsed = supernodes(nodes, node_team, edges, lines=lines)
    placed, fillers = assign_stars(
        sorted(clusters), super_team, teams, collapsed, template, template_strokes(template)
    )
    sx, sy = scale
    exploded = explode_clusters(placed, clusters)
    return {key: (x * sx, y * sy) for key, (x, y) in exploded.items()}, fillers


class GameShape(NamedTuple):
    """What one game was dealt for the night, and the reading behind it."""

    template: dict | None
    label: str | None
    topology: str
    n_supernodes: int
    readings: dict


def slate_shapes(
    offers: pd.DataFrame, corr: pd.DataFrame | None, date: str
) -> dict[str, GameShape]:
    """Deal every game on the night its own constellation, across every league at once.

    Keyed by game, over the whole date rather than one league or one platform, so a
    game keeps its shape when the user switches Underdog ↔ Sleeper or narrows the
    sport filter, and no two games showing at the same time wear the same shape.
    The stars classified are the ones actually drawn — the capped default star set,
    not every priced leg of the game — so ``n_supernodes`` describes what a viewer sees;
    their ties count from ``MIN_EDGE_RHO``, below the floor a line is drawn at. Team,
    matchup and game lines stay out of the deal, so a night's shapes hold when its lines
    arrive: the deal reads the player legs alone, and a game with no player leg is not dealt.
    """
    cfg = tuning()
    catalog = shape_catalog()["templates"]
    graphs = {}
    players = offers.loc[[not is_line(row) for row in offers.to_dict("records")]]
    for game, group in players.groupby("Game"):
        universe = game_universe(group, [], {})
        keys = default_stars(universe, teams_of(str(game)))
        node_team = {key: leg_field(universe[key], "team") for key in keys}
        league = str(group["League"].iloc[0])
        rho = rho_map(corr, league, str(game))
        edges = [(a, b, abs(r)) for a, b, r in game_edges(keys, rho, MIN_EDGE_RHO)]
        clusters, super_team, collapsed = supernodes(keys, node_team, edges)
        topo, readings = topology_class(sorted(clusters), super_team, collapsed, cfg)
        graphs[str(game)] = (league, topo, readings, len(clusters))

    dealt = assign_templates(
        date, [(game, league, topo, n) for game, (league, topo, _, n) in graphs.items()], cfg
    )
    return {
        game: GameShape(
            template=catalog[dealt[game]] if dealt[game] else None,
            label=catalog[dealt[game]]["label"] if dealt[game] else None,
            topology=topo,
            n_supernodes=n,
            readings=readings,
        )
        for game, (_, topo, readings, n) in graphs.items()
    }


def add_decoration(
    fig: go.Figure,
    template: dict,
    fillers: list[int],
    scale: tuple[float, float],
    focus_scale: float,
) -> None:
    """Draw the game's constellation beneath its stars: its art, engraved outline,
    and faint stars on the vertices no leg filled. A template with no art yet
    (``image`` null) draws the outline and fillers alone.

    Three deliberate constraints. The palette is the cool engraving family and
    never gold, so nothing here can be misread as a correlation edge. Every trace
    is named ``decoration`` with ``hoverinfo="skip"`` and carries no
    ``customdata``, which is what the component's JS gates click and hover on — so
    the layer is inert to the pointer without needing a guard, and the art is a
    layout image the pointer never reaches. And it takes both the viewport aspect
    correction and ``focus_scale``, exactly as the stars do, or the shape would
    detach from the map it belongs to under the "look wider" lens.
    """
    sx, sy = scale[0] * focus_scale, scale[1] * focus_scale
    if template["image"]:
        source, width, height = constellation_layer(template["image"])
        fig.add_layout_image(
            source=source,
            xref="x",
            yref="y",
            x=0,
            y=0,
            xanchor="center",
            yanchor="middle",
            sizex=2 * width * sx,
            sizey=2 * height * sy,
            sizing="stretch",
            opacity=ART_OPACITY,
            layer="below",
        )
    xy = {v["id"]: (v["x"] * sx, v["y"] * sy) for v in template["vertices"]}
    xs, ys = [], []
    for a, b in template["outline"]:
        xs += [xy[a][0], xy[b][0], None]
        ys += [xy[a][1], xy[b][1], None]
    for color, width in (
        (_OUTLINE_GLOW_COLOR, _OUTLINE_GLOW_WIDTH),
        (_OUTLINE_COLOR, _OUTLINE_WIDTH),
    ):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": color, "width": width},
                name=DECORATION,
                hoverinfo="skip",
                showlegend=False,
            )
        )
    if fillers:
        fig.add_trace(
            go.Scatter(
                x=[xy[vid][0] for vid in fillers],
                y=[xy[vid][1] for vid in fillers],
                mode="markers",
                marker={"size": FILLER_SIZE, "color": _FILLER_COLOR},
                name=DECORATION,
                hoverinfo="skip",
                showlegend=False,
            )
        )
