"""The deeper lens on the figure — what ``constellation_figure`` draws for it.

``constellation_deep`` owns the lens's geometry (where a tier star lands) and its
trace; this module runs that for one figure: it folds the lens's rows into the
node info, promotes the slip's beyond-the-cut legs to full stars whether the lens
is on or not, sizes and places the tier and the alternate rungs clustered on their
mains, opens the frame when they would crowd it, and brings in the tier's ties as edge
records — capped per star, marked ``lens`` so ``main.js`` fades them with the stars they
belong to. An alternate rung draws no tie of its own: its main already draws them.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sportstradamus.dashboard.components.constellation_alts import (
    LadderMain,
    alt_parent,
    frame_y,
)
from sportstradamus.dashboard.components.constellation_deep import (
    DEEP_ALPHA_MIN,
    DEEP_EDGES_PER_STAR,
    add_deep_trace,
    deep_positions,
    deep_tier,
    team_half,
)
from sportstradamus.dashboard.components.constellation_slate import MIN_LINE_RHO, game_edges
from sportstradamus.dashboard.components.constellation_spacing import X_RANGE, Y_RANGE
from sportstradamus.dashboard.components.constellation_traces import (
    INACTIVE_ALPHA,
    edge_record,
    ev_scale,
    node_info,
    open_frame,
    star_fills,
)
from sportstradamus.dashboard.theme import GRAY_SECONDARY
from sportstradamus.prediction.team_legs import corr_key


def add_deep_layer(
    fig: go.Figure,
    deep_pool: pd.DataFrame | None,
    keys: list[str],
    info: dict[str, dict],
    pos: dict[str, tuple[float, float]],
    sizes: dict[str, float],
    *,
    active: set[str],
    mains: Mapping[str, LadderMain],
    parents: dict[str, LadderMain],
    edges: list[tuple[str, str, float]],
    edge_records: list[dict],
    rho: dict[frozenset, float],
    teams: list[str],
    team_color: dict[str, str],
    px: tuple[float, float],
    floor: float,
    deep_span: tuple[float, float],
) -> list[str]:
    """Draw the deeper lens and return the slip legs it promotes to full stars.

    ``info``, ``pos`` and ``sizes`` gain the drawn tier in place, ``parents`` the
    alternate rungs the lens brings (star key -> its ladder's main), and ``edge_records``
    its ties. An in-slip leg beyond the default cut is promoted whether or not the
    lens is on, because it has to burn in the spot the lens would have given it — so
    the promoted stars are placed first, on the base frame, and nothing the lens adds
    can move them. The tier's stars that are not in the slip, and their ties, are gated
    on the lens itself, so a lens-off figure with nothing beyond the cut stays
    byte-identical to the base map.

    A promoted leg is sized against the main stars' own EV range, clamped to its
    ends, so it can never move a main star's size: those are the sizes ``settle``
    already spaced against. ``deep_span`` is the lens tier's own size band, scaled
    over the tier's own EV range, so the two scales never share one. An alternate rung
    takes its main's scale, size and opacity both, so it reads as large as a main star
    of its EV would, and it clusters on that main in a pass after the tier's own.
    """
    if deep_pool is not None:
        _fold_rows(info, parents, deep_pool, mains)
    tier = deep_tier(info, keys)
    if not tier:
        return []
    promoted, deep, on_main, on_deep = _split(
        tier, keys, active, parents, info, lens=deep_pool is not None
    )
    alts = on_main + on_deep
    lo, hi = deep_span
    sizes |= ev_scale(deep + on_deep, info, floor=lo, ceiling=hi, among=deep) | ev_scale(
        promoted + on_main, info, floor=floor, among=keys
    )
    alphas = ev_scale(
        deep + on_deep, info, floor=DEEP_ALPHA_MIN, ceiling=INACTIVE_ALPHA, among=deep
    ) | ev_scale(on_main, info, floor=DEEP_ALPHA_MIN, ceiling=INACTIVE_ALPHA, among=keys)
    ties = game_edges(keys + promoted + deep, rho, MIN_LINE_RHO)
    _place(
        fig,
        pos,
        (keys, promoted, deep, alts),
        sizes,
        ties,
        {key: parents[key].key for key in parents},
        {key: info[key]["team"] for key in tier},
        teams,
        px,
    )
    shown = deep + alts
    full, dimmed = star_fills(shown, info, team_color)
    add_deep_trace(
        fig,
        shown,
        pos,
        info,
        sizes=sizes,
        # A priced leg the cut left behind is a candidate, just smaller; a leg the
        # fit did not price wears a flat gray darker than a team colour's dimmed fill or
        # the unknown team's GRAY, so it reads as "not priced" and not as one more
        # candidate — at both ends of a game line's gradient, so a click still paints
        # the two teams onto it.
        colors=[
            fill if info[k]["ev"] is not None else [GRAY_SECONDARY] * len(fill)
            for k, fill in zip(shown, dimmed, strict=True)
        ],
        flip_colors=full,
        alphas=[alphas[k] for k in shown],
    )
    _add_lens_edges(
        edge_records,
        ties,
        {(a, b) for a, b, _ in edges},
        pos,
        active=active,
        deep=set(deep),
    )
    return promoted


def _split(
    tier: list[str],
    keys: list[str],
    active: set[str],
    parents: Mapping[str, LadderMain],
    info: Mapping[str, dict],
    *,
    lens: bool,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """The tier as ``(promoted, deep, rungs of a main-scale star, rungs of a deep star)``.

    A rung whose main is not drawn at all stands in the deep tier like any other leg.
    Every list keeps the tier's EV order, which is its placement priority.
    """
    promoted = [key for key in tier if key in active]
    shown = [key for key in tier if key not in active] if lens else []
    alts = [key for key in shown if key in parents and parents[key].key in info]
    main_scale = {*keys, *promoted}
    on_main = [key for key in alts if parents[key].key in main_scale]
    return (
        promoted,
        [key for key in shown if key not in alts],
        on_main,
        [key for key in alts if key not in on_main],
    )


def _fold_rows(
    info: dict[str, dict],
    parents: dict[str, LadderMain],
    deep_pool: pd.DataFrame,
    mains: Mapping[str, LadderMain],
) -> None:
    """Fold the lens's rows into ``info`` under their star keys, best EV first.

    The snapshot is written EV-descending (``persist._normalize_offers``), so a key two
    rows share keeps its best-EV row.
    """
    for row in deep_pool.to_dict("records"):
        main = alt_parent(row, mains)
        key = corr_key(row, explicit_line=main is not None)
        if key in info:
            continue
        info[key] = node_info(row, main_line=None if main is None else main.line)
        if main is not None:
            parents[key] = main


def _place(
    fig: go.Figure,
    pos: dict[str, tuple[float, float]],
    tiers: tuple[list[str], list[str], list[str], list[str]],
    sizes: Mapping[str, float],
    ties: list[tuple[str, str, float]],
    parent: Mapping[str, str],
    node_team: Mapping[str, str | None],
    teams: list[str],
    px: tuple[float, float],
) -> None:
    """Put the lens's stars down in three passes, each fixed under the next.

    The promoted stars go first and on the base frame, so the lens can neither move them
    nor carry them off the frame it shuts back to. Before the lens tier comes down the
    frame opens in y as far as every glyph needs (``constellation_alts.frame_y``); then
    the tier, then the alternate rungs, each anchored on its main — highest EV first, so
    the strongest rungs sit nearest.
    """
    keys, promoted, deep, alts = tiers
    main_pos = {key: pos[key] for key in keys}
    clustered = {key: pos[parent[key]] for key in promoted if parent.get(key) in main_pos}
    pos |= deep_positions(promoted, main_pos, sizes, ties, node_team, teams, px, targets=clustered)
    if not deep and not alts:
        return
    sides = {key: float(np.sign(x)) for key, (x, _) in main_pos.items()}
    sides |= {key: team_half(node_team[key], teams) for key in promoted + deep + alts}
    frame = (X_RANGE, frame_y({key: sizes[key] for key in sides}, sides, px))
    if frame[1] > Y_RANGE:
        open_frame(fig, frame[1], px[1])
    placed = {key: pos[key] for key in promoted}
    pos |= deep_positions(
        deep, main_pos, sizes, ties, node_team, teams, px, placed=placed, frame=frame
    )
    pos |= deep_positions(
        alts,
        dict(pos),
        sizes,
        [],
        node_team,
        teams,
        px,
        targets={key: pos[parent[key]] for key in alts},
        frame=frame,
    )


def _add_lens_edges(
    edge_records: list[dict],
    edges: list[tuple[str, str, float]],
    main_pairs: set[tuple[str, str]],
    pos: dict[str, tuple[float, float]],
    *,
    active: set[str],
    deep: set[str],
) -> None:
    """The ties the deeper lens brings in, minus the ones the base web already drew.

    A promoted star is lit with the lens off too, so its ties are ordinary records;
    a deep star's ties are marked ``lens``, which is how ``main.js`` fades them in
    and out with its stars; a deep star keeps only its ``DEEP_EDGES_PER_STAR``
    strongest.
    """
    kept = _capped_deep_ties(edges, deep)
    for node_a, node_b, tie in edges:
        if (node_a, node_b) in main_pairs:
            continue
        lens = node_a in deep or node_b in deep
        if lens and (node_a, node_b) not in kept:
            continue
        edge_records.append(
            edge_record(node_a, node_b, pos[node_a], pos[node_b], tie, active=active, lens=lens)
        )


def _capped_deep_ties(edges: list[tuple[str, str, float]], deep: set[str]) -> set[tuple[str, str]]:
    """Each deep star's strongest ties by |rho|, at most ``DEEP_EDGES_PER_STAR``.

    Deep-to-deep ties never enter the pool — at lens size they are clutter with
    nothing to read against — so they are the pairs the cap drops outright.
    """
    incident: defaultdict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for node_a, node_b, rho in edges:
        if node_a in deep and node_b in deep:
            continue
        for key in (node_a, node_b):
            if key in deep:
                incident[key].append((node_a, node_b, rho))
    return {
        (node_a, node_b)
        for ties in incident.values()
        for node_a, node_b, _ in sorted(ties, key=lambda tie: (-abs(tie[2]), tie[:2]))[
            :DEEP_EDGES_PER_STAR
        ]
    }
