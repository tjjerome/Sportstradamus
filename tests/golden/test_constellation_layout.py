"""Pins for the constellation layout engine: clustering, classification, spacing and lenses.

``cluster_players`` collapses one player's tightly-correlated legs into a supernode and
``topology_class`` reads the collapsed graph's shape so a game gets a matching template;
``assign_stars`` keeps each star on its own team's half. The default star set is capped
(both teams represented, no player owning it) and spaced on a lattice with non-overlapping
captions. *Look deeper* fades the remaining legs in beside the main star they tie to;
*look wider* scatters other games' legs through the open sky, seeded by md5, never hash.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import math

import numpy as np
import pandas as pd
import pytest

from sportstradamus.dashboard.components import (
    constellation_deep,
    constellation_layout,
    constellation_sky,
    constellation_wider,
)
from sportstradamus.dashboard.components import constellation_shapes as cs
from sportstradamus.dashboard.components.constellation import constellation_figure
from sportstradamus.dashboard.components.constellation_layout import (
    assign_stars,
    cluster_players,
    topology_class,
)
from sportstradamus.dashboard.components.constellation_shapes import shape_catalog
from sportstradamus.dashboard.components.constellation_slate import (
    DECORATION,
    SHAPE_SCALE,
    template_strokes,
)
from sportstradamus.dashboard.components.constellation_spacing import (
    CHAR_WIDTH_EM,
    DEFAULT_STARS,
    FRAME_INSET,
    MIN_PER_TEAM,
    PX_PER_UNIT,
    PX_PER_UNIT_MOBILE,
    STAR_GAP_PX,
    X_RANGE,
    Y_RANGE,
    default_stars,
    settle,
)
from sportstradamus.dashboard.components.constellation_traces import (
    LABEL_FONT_SIZE,
    LABEL_FONT_SIZE_MOBILE,
    SIZE_MIN,
)
from sportstradamus.dashboard.components.constellation_wider import (
    WIDER_STAR_SIZE,
    WIDER_STAR_SIZE_MOBILE,
)
from sportstradamus.dashboard.theme import team_colors
from tests.golden.constellation_rows import offer_row as _dp_row
from tests.golden.constellation_rows import offer_row as _wd_row
from tests.golden.constellation_rows import star_key as _dp_key
from tests.golden.constellation_rows import star_key as _wd_key

TUNING = cs.tuning()


_W = 0.5  # uniform edge weight; these fixtures test shape, not weighting


def _legs(prefix: str, count: int) -> list[str]:
    """``count`` distinct players, one leg each, so nothing clusters."""
    return [f"{prefix}{i}|PTS|Over" for i in range(count)]


def _star():
    """1 center + 6 spokes. Spokes straddle both teams so the cross-team share
    stays well above the twin threshold — otherwise twin would fire first and the
    fixture would prove nothing about the hub branch."""
    nodes = _legs("P", 7)
    edges = [(nodes[0], nodes[i], _W) for i in range(1, 7)]
    teams = {node: ("AAA" if i <= 3 else "BBB") for i, node in enumerate(nodes)}
    return nodes, edges, teams


def _path():
    """A 6-node path with teams alternating along it, again to keep twin out."""
    nodes = _legs("P", 6)
    edges = [(nodes[i], nodes[i + 1], _W) for i in range(5)]
    teams = {node: ("AAA" if i % 2 == 0 else "BBB") for i, node in enumerate(nodes)}
    return nodes, edges, teams


def _two_lobes():
    """Two 4-cliques, one per team, joined by a single weak bridge."""
    left, right = _legs("L", 4), _legs("R", 4)
    edges = [(a, b, 0.6) for a, b in itertools.combinations(left, 2)]
    edges += [(a, b, 0.6) for a, b in itertools.combinations(right, 2)]
    edges.append((left[0], right[0], 0.1))
    teams = dict.fromkeys(left, "AAA") | dict.fromkeys(right, "BBB")
    return left + right, edges, teams


def _clique(count: int = 6):
    nodes = _legs("P", count)
    edges = [(a, b, _W) for a, b in itertools.combinations(nodes, 2)]
    teams = {node: ("AAA" if i % 2 == 0 else "BBB") for i, node in enumerate(nodes)}
    return nodes, edges, teams


def _sparse_web():
    """6-cycle plus two chords: dense enough to read mesh at 0.45, sparse enough
    that a plausible in-bounds retune (0.60) can push it back off."""
    nodes = _legs("P", 6)
    ring = [(nodes[i], nodes[(i + 1) % 6], _W) for i in range(6)]
    edges = [*ring, (nodes[0], nodes[3], _W), (nodes[1], nodes[4], _W)]
    teams = {node: ("AAA" if i % 2 == 0 else "BBB") for i, node in enumerate(nodes)}
    return nodes, edges, teams


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        (_star, "hub"),
        (_path, "chain"),
        (_two_lobes, "twin"),
        (_clique, "mesh"),
        (_sparse_web, "mesh"),
    ],
)
def test_topology_cascade_at_shipped_tuning(fixture, expected):
    nodes, edges, teams = fixture()
    label, _ = topology_class(nodes, teams, edges, TUNING)
    assert label == expected


def test_a_tuning_edit_moves_the_verdict_with_no_code_change():
    """The cockpit's premise: raise mesh_density past a game's reading and that
    game stops being a mesh."""
    nodes, edges, teams = _sparse_web()
    _, readings = topology_class(nodes, teams, edges, TUNING)
    assert readings["density"] == pytest.approx(16 / 30)

    retuned = {**TUNING, "mesh_density": 0.60}
    assert topology_class(nodes, teams, edges, retuned)[0] == "generic"


def test_one_players_tight_legs_collapse_to_a_single_supernode():
    legs = ["A|PTS|Over", "A|PRA|Over", "A|AST|Over"]
    edges = [(legs[0], legs[1], 0.7), (legs[1], legs[2], 0.6), (legs[0], legs[2], 0.65)]
    clusters = cluster_players(legs, edges, TUNING["cluster_rho"])
    assert clusters == {"A|AST|Over+A|PRA|Over+A|PTS|Over": sorted(legs)}


def test_two_players_never_merge_however_correlated():
    """The supernode exists to stop one player eating three vertices. Two players
    stacking is exactly the structure the star map is supposed to show."""
    legs = ["A|PTS|Over", "B|REB|Over"]
    clusters = cluster_players(legs, [(legs[0], legs[1], 0.95)], TUNING["cluster_rho"])
    assert clusters == {leg: [leg] for leg in legs}


def _template(vertices):
    """A bare template — assign_stars reads geometry only, never the decoration."""
    return {"vertices": vertices, "min_nodes": 2}


def _vertex(vid, x, y, side, prominence):
    return {"id": vid, "x": x, "y": y, "side": side, "prominence": prominence}


_MIRRORED = _template(
    [
        _vertex(0, -0.9, 0.9, "L", 1),
        _vertex(1, -0.9, 0.0, "L", 3),
        _vertex(2, -0.9, -0.9, "L", 5),
        _vertex(3, 0.9, 0.9, "R", 2),
        _vertex(4, 0.9, 0.0, "R", 4),
        _vertex(5, 0.9, -0.9, "R", 6),
    ]
)


def _two_by_two():
    nodes = ["A1|PTS|Over", "A2|PTS|Over", "B1|PTS|Over", "B2|PTS|Over"]
    teams = {nodes[0]: "AAA", nodes[1]: "AAA", nodes[2]: "BBB", nodes[3]: "BBB"}
    edges = [(nodes[0], nodes[2], 0.8), (nodes[1], nodes[3], 0.2)]
    return nodes, teams, edges


def test_a_star_never_lands_on_the_other_teams_half():
    """The one thing the layout is not allowed to lie about, past the last vertex too."""
    nodes, teams, edges = _two_by_two()
    extra = _legs("A9", 4)
    strokes = np.array([(x / 10, 0.45) for x in range(-9, 10) if x])
    teams |= dict.fromkeys(extra, "AAA") | {"total": None}
    positions, _ = assign_stars(
        [*nodes, *extra, "total"], teams, ["AAA", "BBB"], edges, _MIRRORED, strokes
    )
    assert len(set(positions.values())) == len(teams)
    assert abs(positions.pop("total")[0]) <= 0.2, "a leg on neither team holds the centre"
    for node, (x, _) in positions.items():
        assert (x < 0) == (teams[node] == "AAA"), node


def test_the_strongest_tie_runs_along_the_drawing():
    """Seats level with each other are nearer, but only the diagonal has a line to follow."""
    nodes, teams, edges = _two_by_two()
    strokes = np.array([(x / 10, -x / 10) for x in range(-9, 10)])
    positions, _ = assign_stars(nodes, teams, ["AAA", "BBB"], edges, _MIRRORED, strokes)
    assert (positions[nodes[0]], positions[nodes[2]]) == ((-0.9, 0.9), (0.9, -0.9))


def test_layout_never_calls_hash():
    """``hash()`` on a ``str`` is per-process randomized, so a field seeded on it
    would re-deal itself between two views of the same night."""
    called = {
        node.func.id
        for node in ast.walk(ast.parse(inspect.getsource(constellation_layout)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "hash" not in called


_PX = (100.0, 100.0)  # round px-per-unit so the primitive's distances are hand-checkable


_TEAMS = ("NYK", "SAS")


_HOURGLASS = shape_catalog()["templates"]["the-hourglass"]


def _row(player: str, team: str, ev: float | None, market: str = "PTS") -> dict:
    """An offer at ``ev`` (``None``: the fit did not price it), with no ``Pick`` column."""
    return {
        "Player": player,
        "Market": market,
        "Bet": "Over",
        "Line": 10.5,
        "Game": "NYK/SAS",
        "League": "NBA",
        "Team": team,
        # Kelly runs against EV, so a map ranked on the model's Kelly draws the wrong stars.
        "Kelly": 1.0 - (ev or 0.0),
        "Win Prob": 0.6,
        "Boost": 1.5,
        "Fit Prob": None if ev is None else ev / 1.5,
        "EV": ev,
        "Market Level": "player",
        "Offer Fit Prob": None if ev is None else ev / 1.5,
        "Fit Median": 11.0,
        "Main Line": True,
    }


def _ladder(n: int, *, top: float = 0.9, step: float = 0.03) -> pd.DataFrame:
    """``n`` one-leg priced offers, teams alternating, EV strictly descending."""
    return pd.DataFrame([_row(f"P{i:02d}", _TEAMS[i % 2], top - i * step) for i in range(n)])


def _key(i: int) -> str:
    return f"P{i:02d}|PTS|Over"


def _rect(cx: float, cy: float, width: float, height: float) -> tuple[float, ...]:
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


# How plotly draws a caption, so the test measures the box the page shows: a textposition
# as the unit shift of the text box from its star, one line 1.25 em tall, and the 1 px
# hairline the layout leaves between a glyph and its own caption.
_SHIFT = {
    "top center": (0.0, 1.0),
    "bottom center": (0.0, -1.0),
    "middle right": (1.0, 0.0),
    "middle left": (-1.0, 0.0),
}
_LINE_HEIGHT_EM = 1.25
_CAPTION_GAP_PX = 1


def _disjoint(one: tuple[float, ...], other: tuple[float, ...]) -> bool:
    return one[0] >= other[2] or one[2] <= other[0] or one[1] >= other[3] or one[3] <= other[1]


def _node_traces(fig) -> list:
    return [t for t in fig.data if t.mode and "markers" in t.mode and t.name != DECORATION]


def _stars(fig) -> dict:
    """key -> (position, marker px, caption text, textposition)."""
    stars = {}
    for trace in _node_traces(fig):
        rows = zip(
            trace.customdata,
            trace.x,
            trace.y,
            trace.marker.size,
            trace.text,
            trace.textposition,
            strict=True,
        )
        for card, x, y, size, text, place in rows:
            stars[card[0]] = ((float(x), float(y)), float(size), str(text), str(place))
    return stars


def test_a_moved_star_never_crosses_the_team_axis():
    # Two placed neighbours wall the star's own half, so the nearest free air is
    # across x=0. Left unmasked the star takes it — which is what the mask exists
    # to forbid, and what makes the second assertion mean something.
    anchors = {"left": (-0.02, 0.0)}
    sizes = {"left": 20.0, "twin": 20.0, "over": 38.0, "under": 38.0}
    fixed = {"twin": (-0.02, 0.0), "over": (-0.30, 0.30), "under": (-0.30, -0.30)}
    assert settle(anchors, sizes, _PX, fixed=fixed)["left"][0] > 0.0
    assert settle(anchors, sizes, _PX, fixed=fixed, side={"left": -1})["left"][0] <= 0.0


def test_default_set_guarantees_both_teams():
    rows = [_row(f"N{i:02d}", "NYK", 0.9 - i * 0.03) for i in range(DEFAULT_STARS + 2)]
    rows += [_row(f"S{i:02d}", "SAS", 0.05) for i in range(MIN_PER_TEAM)]
    universe = {f"{row['Player']}|PTS|Over": row for row in rows}
    chosen = default_stars(universe, list(_TEAMS))
    by_team = [universe[key]["Team"] for key in chosen]
    assert len(chosen) == DEFAULT_STARS
    assert by_team.count("SAS") == MIN_PER_TEAM  # the floor, over a lopsided EV ranking
    assert by_team.count("NYK") == DEFAULT_STARS - MIN_PER_TEAM


def test_default_set_caps_legs_per_player():
    markets = ("PTS", "REB", "AST", "STL", "BLK", "TOV")
    rows = [_row("Hot", "NYK", 0.9 - i * 0.04, market) for i, market in enumerate(markets)]
    rows += [_row(f"N{i}", "NYK", 0.3) for i in range(9)]
    rows += [_row(f"S{i}", "SAS", 0.3) for i in range(9)]
    universe = {f"{row['Player']}|{row['Market']}|Over": row for row in rows}
    chosen = default_stars(universe, list(_TEAMS))
    teams = [universe[key]["Team"] for key in chosen]
    assert len(chosen) == DEFAULT_STARS  # the two Hot legs plus every filler, exactly
    assert len([key for key in chosen if key.startswith("Hot|")]) == 2
    assert teams.count("NYK") >= MIN_PER_TEAM and teams.count("SAS") >= MIN_PER_TEAM


def test_each_game_line_question_gets_one_star_its_best_side():
    """The other sides are the same bet again or its mirror, and wait behind the lens."""
    sides = {
        "full moneyline home": ("full", "moneyline", 0.90),
        "full moneyline not_away": ("full", "moneyline", 0.95),
        "full moneyline away": ("full", "moneyline", 0.85),
        "1h moneyline away": ("1h", "moneyline", 0.80),
        "full total over": ("full", "total", 0.92),
        "full total under": ("full", "total", 0.93),
    }
    universe = {
        market: _row("NYK", "NYK", ev, market)
        | {"Market Level": "matchup", "Game Window": window, "Game Market": kind}
        for market, (window, kind, ev) in sides.items()
    }
    assert default_stars(universe, list(_TEAMS)) == [
        "1h moneyline away",
        "full moneyline not_away",
        "full total under",
    ]


def test_in_slip_leg_beyond_the_cut_is_still_a_star():
    pool = _ladder(DEFAULT_STARS + 3)
    weakest = pool.to_dict("records")[DEFAULT_STARS + 2]
    fig = constellation_figure([weakest], None, pool)
    active = next(t for t in fig.data if t.name == "active")
    assert [card[0] for card in active.customdata] == [_key(DEFAULT_STARS + 2)]


def test_main_stars_keep_their_clearance_on_both_viewports():
    """Both viewports, lens off and on.

    Distances are the rendered ones — the figure's own coordinates already carry
    the "look wider" shrink, which is exactly what makes that lens the hard case:
    it pulls the stars together without shrinking a single marker.
    """
    pool = _ladder(DEFAULT_STARS + 3)
    for (mobile, px), wider in itertools.product(
        ((False, PX_PER_UNIT), (True, PX_PER_UNIT_MOBILE)), (None, [])
    ):
        stars = _stars(
            constellation_figure(
                [], None, pool, shape=_HOURGLASS, mobile=mobile, wider_groups=wider
            )
        )
        assert len(stars) == DEFAULT_STARS
        for one, other in itertools.combinations(sorted(stars), 2):
            (ax, ay), size_a, *_ = stars[one]
            (bx, by), size_b, *_ = stars[other]
            apart = math.hypot((ax - bx) * px[0], (ay - by) * px[1])
            assert apart >= (size_a + size_b) / 2 + STAR_GAP_PX - 1e-9, (one, other, mobile, wider)


def test_a_busy_games_stars_all_sit_on_the_drawing():
    """More legs than the template has vertices: the rest trace the drawing, not the sky."""
    pool = _ladder(DEFAULT_STARS)
    assert len(_HOURGLASS["vertices"]) < DEFAULT_STARS
    spots = template_strokes(_HOURGLASS) * SHAPE_SCALE * PX_PER_UNIT
    for key, ((x, y), *_) in _stars(constellation_figure([], None, pool, shape=_HOURGLASS)).items():
        off = np.hypot(*(spots - (x * PX_PER_UNIT[0], y * PX_PER_UNIT[1])).T).min()
        assert off <= SIZE_MIN, key


@pytest.mark.slow
def test_caption_boxes_never_overlap():
    """No caption lands on a glyph or on another caption, on any shape in the bank.

    Only caption-involving pairs: ``settle`` separates the stars' bounding
    *circles*, so two glyph squares may still share a corner — a real overlap of
    two star boxes is not what a caption has to clear, and pinning it here would
    pin the wrong guarantee.
    """
    pool = _ladder(DEFAULT_STARS + 3)
    viewports = (
        (False, PX_PER_UNIT, LABEL_FONT_SIZE),
        (True, PX_PER_UNIT_MOBILE, LABEL_FONT_SIZE_MOBILE),
    )
    for template, (mobile, px, font_px) in itertools.product(
        shape_catalog()["templates"].values(), viewports
    ):
        boxes = []
        for (x, y), size, text, place in _stars(
            constellation_figure([], None, pool, shape=template, mobile=mobile)
        ).values():
            cx, cy = x * px[0], y * px[1]
            boxes.append((False, _rect(cx, cy, size, size)))
            if not text:
                continue
            height = _LINE_HEIGHT_EM * font_px
            width = len(text) * CHAR_WIDTH_EM * font_px
            dx, dy = _SHIFT[place]
            shift_x = dx * (size / 2 + _CAPTION_GAP_PX + width / 2)
            shift_y = dy * (size / 2 + _CAPTION_GAP_PX + height / 2)
            boxes.append((True, _rect(cx + shift_x, cy + shift_y, width, height)))
        for (one_is_caption, one), (other_is_caption, other) in itertools.combinations(boxes, 2):
            if one_is_caption or other_is_caption:
                assert _disjoint(one, other), (template["label"], mobile, one, other)
        for is_caption, box in boxes:
            if is_caption:
                assert -X_RANGE * px[0] <= box[0] and box[2] <= X_RANGE * px[0], (mobile, box)
                assert -Y_RANGE * px[1] <= box[1] and box[3] <= Y_RANGE * px[1], (mobile, box)


def _corr(*triples: tuple[str, str, float]) -> dict[frozenset, float]:
    return {frozenset((a, b)): r for a, b, r in triples}


def _dp_stars(fig, *names: str) -> dict[str, tuple[tuple[float, float], float]]:
    """key -> (position, marker px) over the named traces (all star traces by default)."""
    wanted = set(names) or None
    out = {}
    for trace in fig.data:
        if trace.customdata is None or trace.name == DECORATION:
            continue
        if wanted is not None and trace.name not in wanted:
            continue
        for card, x, y, size in zip(
            trace.customdata, trace.x, trace.y, trace.marker.size, strict=True
        ):
            out[card[0]] = ((float(x), float(y)), float(size))
    return out


def _apart(one, other, px) -> float:
    return math.hypot((one[0] - other[0]) * px[0], (one[1] - other[1]) * px[1])


def test_a_correlated_deep_star_sits_beside_its_tie_not_the_other_main_star():
    """A tie is what places a deep star: it lands next to the leg it moves with."""
    pool = pd.DataFrame(
        [_dp_row("A", "NYK", 0.4), _dp_row("B", "NYK", 0.3), _dp_row("Z", "SAS", 0.35)]
    )
    deep_pool = pd.DataFrame([_dp_row("D", "NYK", None)])
    fig = constellation_figure(
        [], _corr((_dp_key("A"), _dp_key("D"), 0.6)), pool, deep_pool=deep_pool
    )
    stars = _dp_stars(fig)
    deep = stars[_dp_key("D")][0]
    assert _apart(deep, stars[_dp_key("A")][0], PX_PER_UNIT) < _apart(
        deep, stars[_dp_key("B")][0], PX_PER_UNIT
    )


def test_deep_stars_clear_every_main_star():
    pool = pd.DataFrame(
        [_dp_row("A", "NYK", 0.4), _dp_row("B", "SAS", 0.3), _dp_row("C", "NYK", 0.2)]
    )
    deep_pool = pd.DataFrame([_dp_row(f"D{i}", ("NYK", "SAS")[i % 2], None) for i in range(4)])
    stars = _dp_stars(constellation_figure([], None, pool, deep_pool=deep_pool))
    for one, other in itertools.combinations(sorted(stars), 2):
        (pos_a, size_a), (pos_b, size_b) = stars[one], stars[other]
        gap = _apart(pos_a, pos_b, PX_PER_UNIT) - (size_a + size_b) / 2
        assert gap >= STAR_GAP_PX - 1e-9, (one, other, gap)


def test_deep_stars_never_leave_the_frame():
    pool = pd.DataFrame([_dp_row("A", "NYK", 0.4), _dp_row("Z", "SAS", 0.35)])
    deep_pool = pd.DataFrame([_dp_row(f"D{i:02d}", ("NYK", "SAS")[i % 2], None) for i in range(24)])
    for (x, y), _ in _dp_stars(constellation_figure([], None, pool, deep_pool=deep_pool)).values():
        assert abs(x) <= X_RANGE * FRAME_INSET and abs(y) <= Y_RANGE * FRAME_INSET


def _wd_ladder(n: int, *, teams: tuple[str, str] = ("NYK", "SAS")) -> pd.DataFrame:
    return pd.DataFrame([_wd_row(f"P{i:02d}", teams[i % 2], 0.9 - i * 0.03) for i in range(n)])


def _deep_pool(n: int) -> pd.DataFrame:
    return pd.DataFrame([_wd_row(f"Q{i:03d}", ("NYK", "SAS")[i % 2], None) for i in range(n)])


def _wider_groups(n: int, *, per_game: int = 4) -> list[tuple[str, list[dict]]]:
    matchups = [
        ("MIA/ORL", "MIA"),
        ("BOS/PHI", "BOS"),
        ("LAL/GSW", "LAL"),
        ("DAL/HOU", "DAL"),
        ("DEN/PHX", "DEN"),
        ("MIL/CHI", "MIL"),
        ("ATL/CLE", "ATL"),
    ][:n]
    return [
        (
            game,
            [_wd_row(f"{team}{i}", team, 0.3, market="3PM", game=game) for i in range(per_game)],
        )
        for game, team in matchups
    ]


def _trace(fig, name: str):
    return next((t for t in fig.data if getattr(t, "name", None) == name), None)


def test_wider_stars_cluster_by_game_and_wear_team_colors():
    groups = _wider_groups(2, per_game=3)
    fig = constellation_figure([], None, _wd_ladder(13), wider_groups=groups)
    wider = _trace(fig, "wider")
    at = {
        card[0]: (float(x), float(y))
        for card, x, y in zip(wider.customdata, wider.x, wider.y, strict=True)
    }
    clusters = [[_wd_key(row["Player"], "3PM") for row in rows] for _, rows in groups]
    intra = max(
        _apart(at[one], at[other], PX_PER_UNIT)
        for cluster in clusters
        for one, other in itertools.combinations(cluster, 2)
    )
    inter = min(
        _apart(at[one], at[other], PX_PER_UNIT) for one, other in itertools.product(*clusters)
    )
    assert intra < inter
    colors = dict(zip((card[0] for card in wider.customdata), wider.marker.color, strict=True))
    for game, rows in groups:
        for row in rows:
            assert colors[_wd_key(row["Player"], "3PM")] == team_colors("NBA", row["Team"])[0], game


def test_wider_sky_is_seeded_by_md5_not_hash():
    """``hash()`` on a ``str`` is per-process randomized, which would unpin every
    position here between two test runs."""
    for module in (constellation_deep, constellation_sky, constellation_wider):
        called = {
            node.func.id
            for node in ast.walk(ast.parse(inspect.getsource(module)))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "hash" not in called, module.__name__
    groups = _wider_groups(3)
    one = constellation_figure([], None, _wd_ladder(13), wider_groups=groups)
    two = constellation_figure([], None, _wd_ladder(13), wider_groups=groups)
    assert one.to_json() == two.to_json()


def _sky_boxes(
    fig, *, px=PX_PER_UNIT, size=WIDER_STAR_SIZE, font=LABEL_FONT_SIZE
) -> tuple[list[tuple], list[tuple]]:
    """The sky's label ink boxes and star boxes in px, as ``(game, x0, y0, x1, y1)``.

    A plotly text label is centred on its point; 0.6 em a character is the usual
    estimate for a proportional face and 1.25 its line height.
    """
    text_trace, sky = _trace(fig, "wider_labels"), _trace(fig, "wider")
    labels, stars = [], []
    for text, x, y in zip(text_trace.text, text_trace.x, text_trace.y, strict=True):
        half_w, half_h = len(text) * 0.6 * font / 2, 1.25 * font / 2
        cx, cy = float(x) * px[0], float(y) * px[1]
        labels.append((text, cx - half_w, cy - half_h, cx + half_w, cy + half_h))
    for card, x, y in zip(sky.customdata, sky.x, sky.y, strict=True):
        cx, cy = float(x) * px[0], float(y) * px[1]
        stars.append(
            (card[0].split("|")[0][:3], cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)
        )
    return labels, stars


def _clear(one: tuple, other: tuple) -> bool:
    return one[3] <= other[1] or other[3] <= one[1] or one[4] <= other[2] or other[4] <= one[2]


def _map_boxes(fig, px) -> list[tuple]:
    """Every main and deep star's px box, as ``("map", x0, y0, x1, y1)``."""
    boxes = []
    for trace in fig.data:
        if trace.name not in ("active", "candidate", "deep"):
            continue
        for x, y, size in zip(trace.x, trace.y, trace.marker.size, strict=True):
            cx, cy = float(x) * px[0], float(y) * px[1]
            boxes.append(("map", cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2))
    return boxes


def test_wider_label_boxes_clear_every_foreign_star_on_both_viewports():
    """The crammed fixture from the label test, on the phone too, where the labels
    are bigger and the bands are the pair the sky grew in y. A label may hang
    into the map's margin, where a sky star may not, so it is also held clear of
    every main and deep star."""
    names = ["CIN/CLE", "LAA/LAD", "PHI/PIT"]
    groups = [
        (
            game,
            [_wd_row(f"{game[:3]}{i}", game[:3], 0.3, market="3PM", game=game) for i in range(4)],
        )
        for game in names
    ]
    for mobile, px, size, font in (
        (False, PX_PER_UNIT, WIDER_STAR_SIZE, LABEL_FONT_SIZE),
        (True, PX_PER_UNIT_MOBILE, WIDER_STAR_SIZE_MOBILE, LABEL_FONT_SIZE_MOBILE),
    ):
        fig = constellation_figure(
            [], None, _wd_ladder(13), deep_pool=_deep_pool(190), wider_groups=groups, mobile=mobile
        )
        labels, stars = _sky_boxes(fig, px=px, size=size, font=font)
        assert {label[0] for label in labels} == set(names), mobile
        for one, other in itertools.combinations(labels, 2):
            assert _clear(one, other), (mobile, one[0], other[0])
        for label in labels:
            for star in stars + _map_boxes(fig, px):
                assert star[0] == label[0][:3] or _clear(label, star), (mobile, label[0], star[0])
