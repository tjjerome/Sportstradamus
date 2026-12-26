"""The constellation — an interactive star map of a game's priced legs.

The dashboard's signature element (DESIGN.md §4a) and the slip editor's primary
control. The legs the fit priced (the ones carrying an ``EV``) are stars — the top
``DEFAULT_STARS`` by EV with both teams represented and at most two per
player; the rest wait behind *look deeper* — each sized by its EV between
the lowest and the highest drawn, so the strongest read biggest. The layout
is **fixed per game** (the sports-object template the game was dealt, or a
team-anchored force-directed solve when it is too thin for one) and never moves
when you add legs to the slip; ``constellation_spacing.settle`` then nudges only the
stars that would collide, so the biggest keep their vertices exactly. Captions
are sparse for the same reason — the slip's stars plus the biggest few candidates
carry one, everything else reads from its hover card. A star you've added to the
slip burns at full team color; a candidate you haven't is the same color
desaturated and dimmed — selection is alpha + saturation, not a ring (a gold ring
read as a team color). Stories / Builder / Moon just pre-activate a subset.

Edges are pairwise correlations (gold, bolder and brighter with |ρ|, dashed when ρ < 0 —
"fights the thesis"). The ties that help are drawn as a **faint base layer** so the
correlation structure reads before any leg is added; a tie whose **both stars are in the slip**
brightens to full gold — the bright edges are the correlations among your slip's own
legs, sketched over the rest, and hovering any star previews the others that help it. A tie
that fights shows only once both its stars are in the slip, yet the *layout* reads every tie
drawn, so a star's placement reflects them all. Each team's most-connected leg is pinned to its side, so a cross-matchup leg floats
toward the centre and an unrepresented side leaves its half empty.

A team, matchup or game line is a star like any other (DESIGN.md §4a): a team or matchup
line fills with the team it backs and sits on that team's half, and a game line, which backs
neither, rides a trace of its own (``game``) on the centre band, filled with both teams'
colours as a gradient. One star stands for each question a game's lines ask, its highest-EV
side; the other sides wait behind *look deeper*. The lines stand outside the per-player and per-team floors, and no
model prices one, so its border makes no Over/Under call and no edge reaches it until the
pair model prices it.

Two optional lenses layer onto the same figure (P8 Task C6) instead of living as
separate expanders below the map; ``constellation_deep`` and ``constellation_wider``
draw one each:

* ``deep_pool`` — "look deeper": the game's remaining legs — priced legs the default
  cut left behind and every leg the fit did not price — as small stars *inside* the map,
  sized and lit by EV and scattered by seeded draw into the neighbourhood of the
  main star each correlates with, carrying its ties; then every alternate rung, clustered
  on its ladder's main rung (``constellation_alts``). The main stars are held fixed,
  so revealing the tier can never reshuffle the lit map.
* ``wider_groups`` — "look wider": the map recedes a little and other games' best
  legs fill the open sky around it in per-game clusters, each thrown by seeded
  draw into its band, team-coloured and labelled with their game key — never a
  ring around the edge.

An in-slip leg beyond the default cut is *promoted* rather than laid out: it takes
the position the deeper lens would have given it and burns as a full star with the
lens on or off, so adding one can never re-deal the template.

Stars are main lines: the base map draws each ladder's main rung, keyed ``Player|Market|Bet``,
and an alternate rung (lens or slip) takes its line into its key
(``constellation_alts.star_key``), so a click on it adds that rung.

The figure is pure (no Streamlit, no Archive): each node carries its
star key plus its hover-card fields as ``customdata`` (the key at
index 0 — a plotly click turns into an add/remove), and the main and deep star traces
carry in ``meta`` the fill a click flips each star to (both ends of a gradient), so the
component's JS can light or dim it before the rerun lands. Edges are not traces —
``Plotly.react``'s cost grows with trace count — but records in ``layout.meta`` that
``main.js`` draws as SVG lines beneath the stars: each carries its two endpoint keys, so
a hover can dim-in a star's incident ties, and ``lens`` marks a deeper-lens tie so the
JS fades it with its stars.
It locks its own axes (no zoom/pan) — the builder hides the modebar. Positions come
from ``constellation_slate`` when the game carries a template and from
``constellation_spring``'s force solve when it doesn't; ``constellation_traces`` owns
the node traces, the edge records and the text they carry, ``constellation_deep_layer``
the deeper lens's layer. The shape half — which template a night's games are dealt, where
the stars sit on one, and the engraving beneath them — all lives in
``constellation_slate``; this module is the figure's orchestrator.
Team fills read ``theme.team_colors(league, team)`` — real per-team primaries from
``team_assets.json``, never gold (gold is the correlation-edge color).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go

from sportstradamus.dashboard.components.constellation_alts import (
    LadderMain,
    alt_parent,
    ladder_mains,
    star_key,
)
from sportstradamus.dashboard.components.constellation_bans import add_ban_marks
from sportstradamus.dashboard.components.constellation_deep import (
    DEEP_SIZE_MAX,
    DEEP_SIZE_MAX_MOBILE,
    DEEP_SIZE_MIN,
    DEEP_SIZE_MIN_MOBILE,
)
from sportstradamus.dashboard.components.constellation_deep_layer import add_deep_layer
from sportstradamus.dashboard.components.constellation_slate import (
    MIN_LINE_RHO,
    SHAPE_SCALE,
    SHAPE_SCALE_MOBILE,
    add_decoration,
    game_edges,
    game_universe,
    spots_on_drawing,
    teams_of,
)
from sportstradamus.dashboard.components.constellation_spacing import (
    PX_PER_UNIT,
    PX_PER_UNIT_MOBILE,
    Y_RANGE,
    caption_positions,
    default_stars,
    settle,
)
from sportstradamus.dashboard.components.constellation_spring import star_positions
from sportstradamus.dashboard.components.constellation_traces import (
    INACTIVE_ALPHA,
    LABEL_FONT_SIZE,
    LABEL_FONT_SIZE_MOBILE,
    SIZE_MIN,
    SIZE_MIN_MOBILE,
    add_star_traces,
    add_team_tags,
    alt_note,
    blank_figure,
    edge_record,
    ev_scale,
    node_info,
)
from sportstradamus.dashboard.components.constellation_wider import (
    SKY_EXTRA_Y_MOBILE,
    WIDER_GAMES,
    WIDER_SCALE,
    WIDER_STAR_SIZE,
    WIDER_STAR_SIZE_MOBILE,
    add_wider_layer,
)
from sportstradamus.dashboard.legs import display_correlations
from sportstradamus.dashboard.theme import team_colors
from sportstradamus.prediction.team_legs import corr_key


def _side_sign(x: float) -> float:
    """-1 / 0 / +1 for ``settle``'s ``side`` — 0 at ``x == 0`` stays legal on either half."""
    return 1.0 if x > 0 else -1.0 if x < 0 else 0.0


def _pool_field(
    pool: pd.DataFrame | None, slip_legs: Sequence[Mapping], *, column: str, key: str
) -> str:
    """A single-valued matchup field — read from the candidate ``pool`` so it's
    static per game and renders before any leg is added; falls back to the slip's
    own legs when there is no pool (e.g. an active leg whose offer has expired).

    ``column`` names the raw ``pool`` column (``"Game"`` / ``"League"``); ``key``
    names the matching canonical-leg key (``"game"`` / ``"league"``). Reads the raw
    pool column directly rather than bridging through ``leg_field``: a single
    ``Game`` key never spans two leagues (team codes don't collide across leagues),
    so the first non-null value is always right.
    """
    if pool is not None and not pool.empty and column in pool.columns:
        values = pool[column].dropna()
        if not values.empty:
            return str(values.iloc[0])
    for leg in slip_legs:
        value = leg.get(key)
        if value:
            return str(value)
    return ""


def _nodes(
    pool: pd.DataFrame | None, slip_legs: Sequence[Mapping]
) -> tuple[dict[str, LadderMain], dict[str, Mapping], dict[str, LadderMain], dict[str, dict]]:
    """The base map's nodes: ``(ladder mains, universe, in-slip alternates' mains, node info)``."""
    mains = ladder_mains(pool)
    universe = game_universe(pool, slip_legs, mains)
    parents = {key: main for key, leg in universe.items() if (main := alt_parent(leg, mains))}
    info = {
        key: node_info(leg, main_line=parents[key].line if key in parents else None)
        for key, leg in universe.items()
    }
    return mains, universe, parents, info


def _parent_ties(
    rho: Mapping[frozenset, float], parents: Mapping[str, LadderMain]
) -> dict[frozenset, float]:
    """An in-slip alternate's ties, read under its main: the rungs of one ladder move together."""
    # Each main's pairs gathered in one pass over rho, in rho's order: scanning every pair once
    # per alternate took seconds on a game with many ladders.
    mains = {main.key for main in parents.values()}
    pairs_of = defaultdict(list)
    for pair, value in rho.items():
        for key in pair & mains:
            pairs_of[key].append((pair, value))
    return {
        frozenset(child if key == main.key else key for key in pair): value
        for child, main in parents.items()
        for pair, value in pairs_of[main.key]
    }


def constellation_figure(
    slip_legs: Sequence[Mapping],
    rho: Mapping[frozenset, float] | None,
    pool: pd.DataFrame | None = None,
    *,
    deep_pool: pd.DataFrame | None = None,
    wider_groups: list[tuple[str, list[dict]]] | None = None,
    mobile: bool = False,
    shape: dict | None = None,
    banned: Collection[str] = (),
) -> go.Figure:
    """Static star map of the game's priced legs, the slip's legs lit up.

    ``pool`` is the game's candidate offers — the static universe is its priced main
    rungs; ``slip_legs`` are the ones currently in the slip (drawn active). ``rho`` is
    the game's pair map (``slip_engine.rho_map``). Each node carries its star key as customdata
    for click handling; the layout never depends on the selection.

    ``deep_pool`` (the "look deeper" lens) and ``wider_groups`` (the "look wider"
    lens) are both ``None`` by default, which reproduces today's figure byte-for-byte
    — they are optional overlays, not a change to the base map. See the module
    docstring for what each draws. ``mobile`` lifts star sizes and label fonts to
    touch floors (positions untouched — DESIGN §4a grammar holds on both paths).

    ``shape`` is the constellation template this game was dealt for the night
    (``constellation_slate.slate_shapes``). ``None`` — a game too thin to carry
    one, or a slate with nothing left to deal — reproduces the spring layout
    byte-for-byte, so the shapeless path is exactly today's figure. The map is
    never captioned with the shape's name: an engraving a viewer has to be told
    the name of isn't reading, so the drawing has to carry it alone.

    ``banned`` keys the stars the platform won't pair with the slip; each gets an orange ×.
    """
    fig = blank_figure()
    mains, universe, parents, info = _nodes(pool, slip_legs)
    if not info:
        return fig
    game = _pool_field(pool, slip_legs, column="Game", key="game")
    league = _pool_field(pool, slip_legs, column="League", key="league")
    teams = teams_of(game)

    active = {star_key(leg, mains) for leg in slip_legs} & set(info)
    keys = default_stars({k: leg for k, leg in universe.items() if k not in parents}, teams)
    add_team_tags(fig, league, teams)
    team_color = {team: team_colors(league, team)[0] for team in teams}
    rho = _parent_ties(rho or {}, parents) | display_correlations(universe, rho or {})
    edges = game_edges(keys, rho, MIN_LINE_RHO)
    floor, label_size, shape_scale, px, lens_size, deep_span, sky_y = (
        (
            SIZE_MIN_MOBILE,
            LABEL_FONT_SIZE_MOBILE,
            SHAPE_SCALE_MOBILE,
            PX_PER_UNIT_MOBILE,
            WIDER_STAR_SIZE_MOBILE,
            (DEEP_SIZE_MIN_MOBILE, DEEP_SIZE_MAX_MOBILE),
            Y_RANGE + SKY_EXTRA_Y_MOBILE,
        )
        if mobile
        else (
            SIZE_MIN,
            LABEL_FONT_SIZE,
            SHAPE_SCALE,
            PX_PER_UNIT,
            WIDER_STAR_SIZE,
            (DEEP_SIZE_MIN, DEEP_SIZE_MAX),
            Y_RANGE,
        )
    )
    pos, fillers = star_positions(
        keys,
        {k: info[k]["team"] for k in keys},
        teams,
        [(a, b, abs(r)) for a, b, r in edges],
        shape,
        shape_scale,
        lines={k for k in keys if info[k]["level"] != "player"},
    )
    sizes = ev_scale(keys, info, floor=floor)
    focus_scale = WIDER_SCALE if wider_groups is not None else 1.0
    # Biggest first: a top-EV star keeps its vertex to the float, and only what
    # would collide with it moves, never across its own team's half of the axis.
    # Spaced against the px the viewer actually gets: "look wider" shrinks positions
    # but not marker sizes, so the solve has to see the shrunk scale, not the base one.
    shown_px = (px[0] * focus_scale, px[1] * focus_scale)
    pos = settle(
        {k: pos[k] for k in sorted(keys, key=lambda k: (-sizes[k], k))},
        sizes,
        shown_px,
        side={k: _side_sign(pos[k][0]) for k in keys},
        candidates=None if shape is None else spots_on_drawing(pos, shape, shape_scale, shown_px),
    )
    pos = {k: (x * focus_scale, y * focus_scale) for k, (x, y) in pos.items()}
    if shape is not None:
        add_decoration(fig, shape, fillers, shape_scale, focus_scale)
    edge_records: list[dict] = []
    promoted = add_deep_layer(
        fig,
        deep_pool,
        keys,
        info,
        pos,
        sizes,
        active=active,
        mains=mains,
        parents=parents,
        edges=edges,
        edge_records=edge_records,
        rho=rho,
        teams=teams,
        team_color=team_color,
        px=px,
        floor=floor,
        deep_span=deep_span,
    )
    keys += promoted
    captions = caption_positions(
        keys,
        pos,
        sizes,
        {k: info[k]["label"] for k in keys},
        active,
        px,
        font_px=label_size,
    )
    edge_records += [edge_record(a, b, pos[a], pos[b], r, active=active) for a, b, r in edges]
    add_star_traces(
        fig, keys, pos, info, sizes, team_color, captions, active=active, label_size=label_size
    )
    if wider_groups is not None:
        groups = wider_groups[:WIDER_GAMES]
        winfo = {corr_key(row): node_info(row) for _, rows in groups for row in rows}
        add_wider_layer(
            fig,
            groups,
            winfo,
            pos,
            sizes,
            px,
            size=lens_size,
            label_size=label_size,
            sky_y=max(sky_y, fig.layout.yaxis.range[1]),
        )
    add_ban_marks(fig, banned)
    fig.update_layout(
        meta={
            "alts": {key: alt_note(main.line) for key, main in parents.items()},
            "edges": edge_records,
            "dim_alpha": INACTIVE_ALPHA,
            "focus_scale": focus_scale,
        }
    )
    return fig
