"""Pins for the dashboard constellation — the DESIGN §4a static, shape-dealt star map.

``constellation_figure`` is pure (networkx force layout + plotly draw, no Streamlit). The
node set is the game's strongest priced legs; selecting a leg never moves a star, it only
lights it up. A slip leg renders active (full team color, labelled), a candidate
desaturated and dim. Every tie is a gold edge riding in ``layout.meta``. These assert that
grammar, the static layout, the hover, the click-key and card ``customdata`` the in-app
editor and its JS card rely on, team/matchup/game lines as stars, the "won't pair" ×
overlay, and the hand-authored ``build/main.js`` frontends (no build step, so a call to an
undefined function — how ``fadeInWholeMap()`` shipped and threw on every "Look wider"
toggle for two months — is caught only here).
"""

from __future__ import annotations

import itertools
import json
import math
import pathlib
import re
import tokenize

import pandas as pd
import pytest

from sportstradamus.dashboard.components.constellation import constellation_figure
from sportstradamus.dashboard.components.constellation_bans import BAN_MARK_MIN, BAN_MARK_SCALE
from sportstradamus.dashboard.components.constellation_deep import (
    DEEP_RINGS,
    DEEP_SCATTER_PX,
    DEEP_SIZE_MAX,
    DEEP_SIZE_MIN,
)
from sportstradamus.dashboard.components.constellation_shapes import shape_catalog
from sportstradamus.dashboard.components.constellation_slate import (
    DECORATION,
    MIN_LINE_RHO,
    SHAPE_SCALE,
)
from sportstradamus.dashboard.components.constellation_spacing import (
    DEFAULT_STARS,
    PX_PER_UNIT,
    PX_PER_UNIT_MOBILE,
    STAR_GAP_PX,
    X_RANGE,
)
from sportstradamus.dashboard.components.constellation_traces import (
    EDGE_BASE_ALPHA,
    INACTIVE_ALPHA,
    INACTIVE_DESAT,
    LABEL_FONT_SIZE_MOBILE,
    SIZE_MAX,
    SIZE_MIN,
    SIZE_MIN_MOBILE,
    desaturate,
    star_label,
)
from sportstradamus.dashboard.theme import (
    DIVERGING_COLORS,
    GOLD,
    GREEN,
    ORANGE,
    RED,
    team_colors,
)
from tests.golden.constellation_rows import offer_row, star_key

_TEAMS = ("NYK", "SAS")  # sorted -> NYK anchors left (-x), SAS right (+x); real NBA codes


def _row(i: int, key: str, ev: float | None) -> dict:
    """An offer at ``ev`` (``None``: the fit did not price it); ``Kelly`` 0 and no ``Pick``
    column, so the map can be drawn off neither the model's Kelly nor the board's picks."""
    player, market, bet = key.split("|")
    return {
        "Player": player,
        "Market": market,
        "Bet": bet,
        "Line": 10.5,
        "Game": "NYK/SAS",
        "League": "NBA",
        "Team": _TEAMS[i % 2],
        "Kelly": 0.0,
        "Win Prob": 0.6,
        "Boost": 1.5,
        "Fit Prob": None if ev is None else ev / 1.5,
        "EV": ev,
        "Market Level": "player",
        "Offer Fit Prob": None if ev is None else ev / 1.5,
        "Fit Median": 11.0,
        "Main Line": True,
    }


def _slip(*keys: str) -> list[dict]:
    return [_row(i, key, 0.3) for i, key in enumerate(keys)]


def _pool(*specs) -> pd.DataFrame:
    """Rows from ``(key, ev)`` specs, or a bare key for a leg at EV 0.2."""
    rows = [_row(i, *s) if isinstance(s, tuple) else _row(i, s, 0.2) for i, s in enumerate(specs)]
    return pd.DataFrame(rows)


def _corr(*triples: tuple[str, str, float]) -> dict[frozenset, float]:
    return {frozenset((a, b)): r for a, b, r in triples}


def _trace(fig, name: str):
    return next((t for t in fig.data if getattr(t, "name", None) == name), None)


def _node_traces(fig) -> list:
    # The Phase D decoration layer draws markers and lines too, but carries no
    # customdata, so every helper below that zips against it has to skip it.
    return [t for t in fig.data if t.mode and "markers" in t.mode and t.name != DECORATION]


def _edges(fig) -> list[dict]:
    return fig.layout.meta["edges"]


def _decoration_traces(fig) -> list:
    return [t for t in fig.data if t.name == DECORATION]


def _shown_keys(fig) -> set:
    return {cd[0] for t in _node_traces(fig) for cd in t.customdata}


def _node_pos(fig) -> dict:
    pos = {}
    for t in _node_traces(fig):
        for cd, x, y in zip(t.customdata, t.x, t.y, strict=True):
            pos[cd[0]] = (round(float(x), 5), round(float(y), 5))
    return pos


def _sizes(fig) -> dict:
    out = {}
    for t in _node_traces(fig):
        for cd, s in zip(t.customdata, t.marker.size, strict=True):
            out[cd[0]] = s
    return out


def test_universe_is_the_legs_the_fit_priced():
    # A slate holds ten picks a pick kind, so most games hold few or none: the board's
    # pick flag does not gate a star (B and C are no picks), and neither does the model's
    # Kelly (D carries one but no EV).
    legs = _slip("A|PTS|Over")
    pool = pd.DataFrame(
        [
            {**_row(0, "A|PTS|Over", 0.95), "Pick": True},
            {**_row(1, "B|REB|Under", 0.90), "Pick": False},
            {**_row(2, "C|AST|Over", 0.97), "Pick": False},
            {**_row(3, "D|PTS|Under", None), "Pick": False, "Kelly": 0.3},
        ]
    )
    fig = constellation_figure(legs, _corr(("A|PTS|Over", "B|REB|Under", 0.3)), pool)
    assert _shown_keys(fig) == {"A|PTS|Over", "B|REB|Under", "C|AST|Over"}


def test_active_full_color_candidate_desaturated_and_dim():
    legs = _slip("A|PTS|Over")  # NYK, active
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.2))  # B = SAS candidate
    fig = constellation_figure(legs, _corr(("A|PTS|Over", "B|REB|Under", 0.3)), pool)
    active, cand = _trace(fig, "active"), _trace(fig, "candidate")
    nyk_primary = team_colors("NBA", "NYK")[0]
    assert list(active.marker.symbol) == ["star"]
    assert active.marker.opacity == 1.0
    assert list(active.marker.color) == [nyk_primary]  # full NYK fill
    assert list(active.marker.line.color) == [GREEN]  # A is an Over call
    assert cand.marker.opacity == INACTIVE_ALPHA
    assert cand.marker.color[0] != team_colors("NBA", "SAS")[0]  # blended toward gray, not raw
    assert list(cand.marker.line.color) == [RED]  # B is an Under call


def test_star_meta_is_the_fill_a_click_flips_it_to():
    """The component repaints a clicked star from its trace's ``meta`` before the rerun
    lands: a candidate lights to its full team fill, a slip star dims to the candidate tint."""
    legs = _slip("A|PTS|Over")  # NYK, active
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.2))  # B = SAS candidate
    fig = constellation_figure(legs, _corr(("A|PTS|Over", "B|REB|Under", 0.3)), pool)
    assert list(_trace(fig, "candidate").meta) == [team_colors("NBA", "SAS")[0]]
    nyk_dimmed = desaturate(team_colors("NBA", "NYK")[0], INACTIVE_DESAT)
    assert list(_trace(fig, "active").meta) == [nyk_dimmed]


def test_no_node_marker_color_equals_gold():
    # Team fills are NEVER gold (DESIGN §4a) — gold is reserved for correlation edges.
    legs = _slip("A|PTS|Over", "B|PTS|Over")
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.3), ("B|PTS|Over", 0.2))
    fig = constellation_figure(legs, _corr(("A|PTS|Over", "B|PTS|Over", 0.5)), pool)
    for trace in _node_traces(fig):
        assert all(c != GOLD for c in trace.marker.color)
        assert all(c != GOLD for c in trace.marker.line.color)


def test_star_size_runs_from_the_lowest_to_the_highest_ev_drawn():
    # EV spans a narrow band, so a scale from zero would draw every star near full size.
    pool = pd.DataFrame(
        [
            {**_row(0, "A|PTS|Over", 0.95), "Kelly": 0.01},
            {**_row(1, "B|REB|Under", 0.85), "Kelly": 0.30},
            _row(2, "C|AST|Over", 0.90),
        ]
    )
    sizes = _sizes(constellation_figure(_slip("A|PTS|Over"), _corr(), pool))
    assert sizes["A|PTS|Over"] == SIZE_MAX  # the game's highest EV maxes out
    assert sizes["B|REB|Under"] == SIZE_MIN  # its lowest sits at the floor
    assert sizes["C|AST|Over"] == pytest.approx((SIZE_MIN + SIZE_MAX) / 2)


def _ladder(n: int) -> pd.DataFrame:
    """``n`` one-leg priced offers, teams alternating, EV strictly descending."""
    return _pool(*[(f"P{i:02d}|PTS|Over", 0.9 - i * 0.03) for i in range(n)])


def test_layout_is_static_under_selection():
    # The picked leg is the pool's weakest, outside the default cut, so it joins the
    # map by promotion — the one case that could re-solve the layout if the node set
    # were ever allowed to depend on the selection.
    pool = _ladder(DEFAULT_STARS + 3)
    corr = _corr(("P00|PTS|Over", "P01|PTS|Over", 0.5))
    before = _node_pos(constellation_figure([], corr, pool))
    after = _node_pos(
        constellation_figure([pool.to_dict("records")[DEFAULT_STARS + 2]], corr, pool)
    )
    assert len(before) == DEFAULT_STARS
    assert all(after[key] == xy for key, xy in before.items())


def test_node_customdata_carries_card_fields():
    # customdata = [key, player, market, bet, line, win, boost, ev, model win, model ev,
    # in slip] — the JS card reads the fields after the key; the click path reads [0].
    fig = constellation_figure(_slip("A|PTS|Over"), _corr(), _pool(("A|PTS|Over", 0.93)))
    cd = _trace(fig, "active").customdata[0]
    assert cd[0] == "A|PTS|Over"
    assert [cd[1], cd[2], cd[3]] == ["A", "Points", "Over"]  # the card names the market too
    assert float(cd[4]) == 10.5  # line
    assert float(cd[5]) == pytest.approx(0.62)  # the fitted win chance, EV / payout
    assert float(cd[6]) == 1.5  # boost
    assert float(cd[7]) == pytest.approx(0.93)  # EV
    assert float(cd[8]) == pytest.approx(0.6)  # the model's win chance
    assert float(cd[9]) == pytest.approx(0.9)  # Model EV, 0.6 x 1.5
    assert cd[10] == 1  # in the slip


def test_team_hubs_anchor_to_opposite_sides():
    legs = _slip("A|PTS|Over", "B|PTS|Over")  # A = NYK, B = SAS
    pool = _pool(("A|PTS|Over", 0.4), ("B|PTS|Over", 0.3))
    pos = _node_pos(constellation_figure(legs, _corr(("A|PTS|Over", "B|PTS|Over", 0.5)), pool))
    assert pos["A|PTS|Over"][0] < 0 < pos["B|PTS|Over"][0]  # NYK left, SAS right


def _edge_by_pair(fig) -> dict:
    return {frozenset((e["a"], e["b"])): e for e in _edges(fig)}


def test_all_ties_drawn_with_endpoint_keys_and_dashed_negative():
    legs = _slip("A|PTS|Over")
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.3), ("C|AST|Over", 0.3))
    corr = _corr(
        ("A|PTS|Over", "B|REB|Under", -0.4),  # negative → dashed
        ("A|PTS|Over", "C|AST|Over", MIN_LINE_RHO),
        ("B|REB|Under", "C|AST|Over", MIN_LINE_RHO - 0.01),  # a tie, but too weak for a line
        ("A|PTS|Over", "C|AST|Over", MIN_LINE_RHO),  # dupe ignored by the rho map
    )
    edges = _edge_by_pair(constellation_figure(legs, corr, pool))
    assert set(edges) == {  # every |rho|>=floor pair, not a strongest-tie backbone
        frozenset(("A|PTS|Over", "B|REB|Under")),
        frozenset(("A|PTS|Over", "C|AST|Over")),
    }
    assert edges[frozenset(("A|PTS|Over", "B|REB|Under"))]["dash"] == "dot"  # negative
    assert edges[frozenset(("A|PTS|Over", "C|AST|Over"))]["dash"] == "solid"  # positive


def test_slip_edges_brighten_to_their_lit_alpha_over_the_faint_base_web():
    # Every tie carries its |rho|-scaled lit alpha and is drawn at its base alpha (the base
    # web) unless BOTH its endpoints are in the slip, which draws it lit. The JS reads both to
    # repaint a tie on a click before the rerun lands. A + B are in the slip, C is a
    # candidate: A-B is lit; B-C stays at the faint base and A-C, which fights, is hidden.
    legs = _slip("A|PTS|Over", "B|REB|Under")
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.3), ("C|AST|Over", 0.3))
    ab, ac, bc = (
        frozenset(("A|PTS|Over", "B|REB|Under")),
        frozenset(("A|PTS|Over", "C|AST|Over")),
        frozenset(("B|REB|Under", "C|AST|Over")),
    )
    rho = {ab: 0.4, ac: -0.3, bc: 0.9}
    edges = _edge_by_pair(constellation_figure(legs, rho, pool))
    for look in ("lit", "width"):
        assert edges[ac][look] < edges[ab][look] < edges[bc][look], "stronger reads stronger"
    assert edges[ab]["opacity"] == edges[ab]["lit"]  # both in slip
    assert edges[bc]["opacity"] == edges[bc]["base"] == EDGE_BASE_ALPHA  # candidate
    assert edges[ac]["opacity"] == edges[ac]["base"] == 0.0  # candidate that fights


def test_edges_ride_in_layout_meta_as_plain_json_never_as_traces():
    """Plotly.react's cost grows with trace count, so the web is data ``main.js`` strokes
    itself, in list order: the lens's ties beneath the main web. plotly.js 2.27 can't
    decode plotly 6's base64 arrays, so the records must survive a JSON round trip."""
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.3))
    corr = _corr(("A|PTS|Over", "B|REB|Under", -0.5), ("A|PTS|Over", "D|PTS|Under", 0.5))
    deep_pool = _pool(("D|PTS|Under", None))
    fig = constellation_figure(_slip("A|PTS|Over"), corr, pool, deep_pool=deep_pool)
    assert not {"edge", "deep_edge"} & {trace.name for trace in fig.data}
    assert [edge["lens"] for edge in _edges(fig)] == [True, False]
    assert json.loads(fig.to_json())["layout"]["meta"]["edges"] == _edges(fig)


def test_layout_is_deterministic():
    legs = _slip("A|PTS|Over", "B|PTS|Over")
    pool = _pool(("A|PTS|Over", 0.4), ("B|PTS|Over", 0.3))
    corr = _corr(("A|PTS|Over", "B|PTS|Over", 0.3))
    assert _node_pos(constellation_figure(legs, corr, pool)) == _node_pos(
        constellation_figure(legs, corr, pool)
    )


def test_hover_leads_with_the_fitted_ev_and_shows_the_models_claim():
    fig = constellation_figure(_slip("A|PTS|Over"), _corr(), _pool(("A|PTS|Over", 1.001)))
    hover = _trace(fig, "active").hovertext[0]
    assert hover.split("<br>")[1:] == [
        "Win 67% · 1.50x · EV 1.001",
        "Model win 60% · Model EV 0.90",
    ]
    assert "Kelly" not in hover


def test_no_legs_no_pool_is_blank():
    fig = constellation_figure([], None, None)
    assert _shown_keys(fig) == set()
    assert fig.layout.meta is None


def test_deep_pool_none_is_byte_stable_with_no_deep_trace():
    # Lenses off: no "deep" trace at all — the explicit regression guarantee.
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.2))
    fig = constellation_figure(_slip("A|PTS|Over"), _corr(), pool)
    assert _trace(fig, "deep") is None


def test_deep_pool_does_not_move_existing_stars():
    legs = _slip("A|PTS|Over")
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.2))
    corr = _corr(("A|PTS|Over", "B|REB|Under", 0.5))
    deep_pool = _pool(("D|PTS|Under", None))
    without = _node_pos(constellation_figure(legs, corr, pool))
    with_deep = _node_pos(constellation_figure(legs, corr, pool, deep_pool=deep_pool))
    for key, xy in without.items():
        assert with_deep[key] == xy


def _wider_row(player, market, bet, game, team, league, ev):
    return {
        "Player": player,
        "Market": market,
        "Bet": bet,
        "Line": 8.5,
        "Game": game,
        "League": league,
        "Team": team,
        "Kelly": 0.0,
        "Win Prob": 0.55,
        "Boost": 1.4,
        "Fit Prob": ev / 1.4,
        "EV": ev,
        "Market Level": "player",
        "Offer Fit Prob": ev / 1.4,
        "Fit Median": 11.0,
        "Main Line": True,
    }


def _sky(n: int, *, per_game: int = 4) -> list[tuple[str, list[dict]]]:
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
            [
                _wider_row(f"{team}{i}", "3PM", "Over", game, team, "NBA", 0.3)
                for i in range(per_game)
            ],
        )
        for game, team in matchups
    ]


def _map_footprint(fig, sky: set, px) -> tuple[list, tuple[float, float, float, float]]:
    """The drawn map's stars as ``(px position, px size)``, plus their px bounding box.

    ``sky`` names the wider lens's own keys, which are what the map is measured
    against — everything else on the figure, main and deep alike, is the map.
    """
    pos, sizes = _node_pos(fig), _sizes(fig)
    drawn = [((pos[k][0] * px[0], pos[k][1] * px[1]), sizes[k]) for k in pos if k not in sky]
    box = (
        min(x - size / 2 for (x, _), size in drawn),
        min(y - size / 2 for (_, y), size in drawn),
        max(x + size / 2 for (x, _), size in drawn),
        max(y + size / 2 for (_, y), size in drawn),
    )
    return drawn, box


def test_wider_stars_never_enter_the_constellations_footprint():
    """Both lenses at once: the sky stays outside the whole drawn map, deep stars
    included, and keeps a glyph's clear air from every one of them."""
    legs = _slip("A|PTS|Over")
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.2))
    deep_pool = _pool(("D|PTS|Under", None), ("E|AST|Over", None))
    fig = constellation_figure(legs, _corr(), pool, deep_pool=deep_pool, wider_groups=_sky(2))
    sky = {cd[0] for cd in _trace(fig, "wider").customdata}
    pos, sizes = _node_pos(fig), _sizes(fig)
    drawn, box = _map_footprint(fig, sky, PX_PER_UNIT)
    for key in sky:
        at = (pos[key][0] * PX_PER_UNIT[0], pos[key][1] * PX_PER_UNIT[1])
        assert not (box[0] <= at[0] <= box[2] and box[1] <= at[1] <= box[3]), key
        for other_at, other in drawn:
            assert math.dist(at, other_at) >= (sizes[key] + other) / 2 + STAR_GAP_PX - 1e-9, key


def test_mobile_figure_raises_size_floor_and_flags_slip_membership():
    """mobile=True lifts every star to the touch floor and appends the in-slip
    flag to customdata; mobile=False stays byte-identical to the no-arg figure."""
    legs = _slip("A|PTS|Over")
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Under", 0.2), ("C|AST|Over", 0.1))
    corr = _corr(("A|PTS|Over", "B|REB|Under", 0.3))
    baseline = constellation_figure(legs, corr, pool)
    desktop = constellation_figure(legs, corr, pool, mobile=False)
    assert desktop.to_json() == baseline.to_json()

    fig = constellation_figure(legs, corr, pool, mobile=True)
    node_traces = _node_traces(fig)
    assert node_traces
    for t in node_traces:
        assert min(t.marker.size) >= SIZE_MIN_MOBILE
        assert t.textfont.size == LABEL_FONT_SIZE_MOBILE
        for cd in t.customdata:
            assert len(cd) == 11
            assert cd[10] in (0, 1)
    active = _trace(fig, "active")
    assert all(cd[10] == 1 for cd in active.customdata)
    candidate = _trace(fig, "candidate")
    assert all(cd[10] == 0 for cd in candidate.customdata)


_HOURGLASS = shape_catalog()["templates"]["the-hourglass"]


def _shaped(*, wider=None, mobile=False, shape=_HOURGLASS):
    """A four-leg two-team game rendered onto a real template."""
    legs = _slip("A|PTS|Over")
    pool = _pool(("A|PTS|Over", 0.4), ("B|REB|Over", 0.3), ("C|AST|Over", 0.2), ("D|PTS|Over", 0.1))
    corr = _corr(("A|PTS|Over", "B|REB|Over", 0.5))
    return constellation_figure(legs, corr, pool, shape=shape, wider_groups=wider, mobile=mobile)


def test_the_decoration_layer_is_inert_to_the_pointer():
    """No customdata is what main.js gates click and hover on, so this layer needs
    no guard of its own — but it must stay customdata-free for that to hold."""
    for trace in _decoration_traces(_shaped()):
        assert trace.hoverinfo == "skip"
        assert trace.customdata is None
        assert trace.showlegend is False


def test_stars_land_on_template_vertices():
    frame = {
        (round(v["x"] * SHAPE_SCALE[0], 5), round(v["y"] * SHAPE_SCALE[1], 5))
        for v in _HOURGLASS["vertices"]
    }
    assert set(_node_pos(_shaped()).values()) <= frame


_GAME = "BOS/NYK"  # the sorted key: BOS takes the left half, NYK the right


@pytest.fixture
def lines(fixtures_dir) -> dict[str, dict]:
    """The fixture's three lines as ``current_offers`` rows, by level."""
    records = json.loads((fixtures_dir / "team_leg_records.json").read_text())
    return {
        row["Market Level"]: {**row, "Platform": "Underdog", "Game": _GAME, "Main Line": True}
        for row in records
    }


def _players(ev: float = 0.97) -> list[dict]:
    """Two legs a side, carrying no level: a blank is a player's."""
    return [
        offer_row("Jayson Tatum", "BOS", ev, game=_GAME),
        offer_row("Jaylen Brown", "BOS", ev - 0.04, market="REB", game=_GAME),
        offer_row("Jalen Brunson", "NYK", ev - 0.01, market="AST", game=_GAME),
        offer_row("Karl-Anthony Towns", "NYK", ev - 0.06, market="REB", game=_GAME),
    ]


def _ln_pool(lines: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame([*_players(), *lines.values()])


def _key(row: dict) -> str:
    return f"{row['Player']}|{row['Market']}|{row['Bet']}"


def _ln_trace(fig, name: str):
    return next((trace for trace in fig.data if trace.name == name), None)


def _stars(fig) -> list:
    return [t for t in fig.data if t.customdata is not None and t.name != DECORATION]


def _per_star(fig, read) -> dict:
    """key -> ``read(trace, i)`` over every star trace."""
    return {
        card[0]: read(trace, i) for trace in _stars(fig) for i, card in enumerate(trace.customdata)
    }


def test_a_team_star_fills_with_its_team_and_a_matchup_star_with_the_side_it_backs(lines):
    fig = constellation_figure([], None, _ln_pool(lines))
    candidate = _ln_trace(fig, "candidate")
    full = dict(zip((card[0] for card in candidate.customdata), candidate.meta, strict=True))
    assert full[_key(lines["team"])] == team_colors("NBA", "BOS")[0]
    # The spread's Under backs the away side, NYK +4.5, and sits on NYK's half.
    assert full[_key(lines["matchup"])] == team_colors("NBA", "NYK")[0]
    x = _per_star(fig, lambda trace, i: trace.x[i])
    assert x[_key(lines["team"])] < 0 < x[_key(lines["matchup"])]


def test_a_game_star_rides_its_own_trace_at_the_centre_in_both_teams_colours(lines):
    """No single team: the game total fills from the left team's primary to the right
    one's, dims both ends as a candidate, and ``meta`` holds both ends a click lights."""
    fig = constellation_figure([], None, _ln_pool(lines))
    assert [trace.name for trace in _stars(fig)] == ["candidate", "game"]
    game = _ln_trace(fig, "game")
    assert [card[0] for card in game.customdata] == [_key(lines["game"])]
    assert list(game.x) == [0.0]
    bos, nyk = team_colors("NBA", "BOS")[0], team_colors("NBA", "NYK")[0]
    dim_bos, dim_nyk = (desaturate(color, INACTIVE_DESAT) for color in (bos, nyk))
    assert list(game.marker.gradient.type) == ["horizontal"]
    assert (list(game.marker.color), list(game.marker.gradient.color)) == ([dim_bos], [dim_nyk])
    assert game.marker.opacity == INACTIVE_ALPHA
    assert game.meta == {"color": [bos], "gradient": [nyk]}
    assert GOLD not in {bos, nyk, dim_bos, dim_nyk}
    # The figure goes to main.js as JSON, gradient and flip look intact.
    sent = next(t for t in json.loads(fig.to_json())["data"] if t.get("name") == "game")
    assert sent["marker"]["gradient"] == {"color": [dim_nyk], "type": ["horizontal"]}
    assert sent["meta"] == {"color": [bos], "gradient": [nyk]}


def test_no_edge_touches_a_line_star(lines):
    """The pair model reads every pair holding a line at 0, so no tie reaches one."""
    pool = _ln_pool(lines)
    keys = [_key(row) for row in pool.to_dict("records")]
    rho = {frozenset(pair): 0.0 for pair in itertools.combinations(keys, 2)}
    rho[frozenset(("Jayson Tatum|PTS|Over", "Jaylen Brown|REB|Over"))] = 0.5
    edges = constellation_figure([], rho, pool).layout.meta["edges"]
    line_keys = {_key(row) for row in lines.values()}
    assert edges
    assert not any({edge["a"], edge["b"]} & line_keys for edge in edges)


def test_a_line_is_a_diamond_star_where_a_player_is_a_five_point_star(lines):
    fig = constellation_figure([], None, _ln_pool(lines))
    symbols = _per_star(fig, lambda trace, i: trace.marker.symbol[i])
    assert {symbols[_key(row)] for row in lines.values()} == {"star-diamond"}
    assert symbols["Jayson Tatum|PTS|Over"] == "star"


def test_a_line_star_reads_its_label_and_a_dash_where_no_model_prices_it(lines):
    assert star_label(lines["team"]) == "BOS Under 114.5 Points"
    assert star_label(lines["matchup"]) == "NYK +4.5 Spread"
    assert star_label(lines["game"]) == "NYK @ BOS Over 221.5 Points"
    fig = constellation_figure([], None, _ln_pool(lines))
    hover = _per_star(fig, lambda trace, i: trace.hovertext[i])
    assert hover[_key(lines["matchup"])].split("<br>") == [
        "NYK +4.5 Spread",
        "Win 50% · 1.83x · EV 0.924",
        "Model win — · Model EV —",
    ]
    assert hover[_key(lines["game"])].startswith("NYK @ BOS Over 221.5 Points<br>")
    assert hover["Jayson Tatum|PTS|Over"].split("<br>")[2] == "Model win 60% · Model EV 0.90"
    text = _per_star(fig, lambda trace, i: trace.text[i])
    assert {text[_key(row)] for row in lines.values()} <= {
        star_label(row) for row in lines.values()
    } | {""}


def _rung(player: str, team: str, ev: float | None, line: float) -> dict:
    """An alternate rung of ``player``'s PTS ladder, whose main ``offer_row`` posts at 10.5."""
    return {**offer_row(player, team, ev), "Line": line, "Main Line": False}


def _alt_pool() -> pd.DataFrame:
    """Three main stars (EV 0.4 / 0.3 / 0.2), alternates on two of them and on an unpriced main."""
    return pd.DataFrame(
        [
            _rung("A", "NYK", 0.45, 8.5),
            offer_row("A", "NYK", 0.4),
            offer_row("B", "SAS", 0.3),
            offer_row("C", "NYK", 0.2),
            _rung("A", "NYK", 0.2, 12.5),
            _rung("B", "SAS", 0.25, 9.5),
            _rung("D", "SAS", 0.5, 7.5),
            offer_row("D", "SAS", None),
        ]
    )


def test_lens_off_draws_main_rungs_only_and_an_in_slip_alternate_burns_under_its_own_key():
    pool = _alt_pool()
    assert _shown_keys(constellation_figure([], None, pool)) == {
        star_key("A"),
        star_key("B"),
        star_key("C"),
    }
    fig = constellation_figure([_rung("A", "NYK", 0.45, 8.5)], None, pool)
    active = _trace(fig, "active")
    assert [card[0] for card in active.customdata] == [f"{star_key('A')}|8.5"]
    assert active.hovertext[0].endswith("<br>alt line · main 10.5")
    assert fig.layout.meta["alts"] == {f"{star_key('A')}|8.5": "alt line · main 10.5"}
    assert _trace(fig, "deep") is None


def test_look_deeper_clusters_each_alternate_on_its_main_at_its_mains_scale():
    pool = _alt_pool()
    before = _node_pos(constellation_figure([], None, pool))
    fig = constellation_figure([], None, pool, deep_pool=pool)
    pos, sizes = _node_pos(fig), _sizes(fig)
    assert {key: pos[key] for key in before} == before
    alts = {
        f"{star_key('A')}|8.5": star_key("A"),
        f"{star_key('A')}|12.5": star_key("A"),
        f"{star_key('B')}|9.5": star_key("B"),
        f"{star_key('D')}|7.5": star_key("D"),
    }
    for alt, main in alts.items():
        (ax, ay), (mx, my) = pos[alt], pos[main]
        apart = math.hypot((ax - mx) * PX_PER_UNIT[0], (ay - my) * PX_PER_UNIT[1])
        rings = sizes[alt] / 2 + STAR_GAP_PX + sizes[main] / 2 + DEEP_RINGS * DEEP_SCATTER_PX
        assert apart <= rings, alt
    # A main star's rungs rank on the main stars' EV range, clamped to its ends; the
    # unpriced main D waits in the deep tier, so its rung takes the deep band.
    assert sizes[f"{star_key('A')}|8.5"] == SIZE_MAX
    assert sizes[f"{star_key('A')}|12.5"] == SIZE_MIN
    assert SIZE_MIN < sizes[f"{star_key('B')}|9.5"] < SIZE_MAX
    assert DEEP_SIZE_MIN <= sizes[f"{star_key('D')}|7.5"] <= DEEP_SIZE_MAX
    # Rungs draw no ties of their own: their main draws them.
    rho = {frozenset((star_key("A"), star_key("B"))): 0.5}
    edges = constellation_figure([], rho, pool, deep_pool=pool).layout.meta["edges"]
    assert {(edge["a"], edge["b"]) for edge in edges} == {(star_key("A"), star_key("B"))}


def _biggest_ladder(lines: dict[str, dict]) -> pd.DataFrame:
    """The 12-24 slate's biggest game: 35 total and 37 spread rungs a side, then 24 players
    with two markets of three rungs each. The main game lines carry the night's best EV, so
    their 140-odd rungs size on the main stars' scale, the largest glyphs a ladder can ask for.
    """
    rows = []
    for record, count, centre in ((lines["game"], 35, 221.5), (lines["matchup"], 37, -4.5)):
        for i, bet in itertools.product(range(count), ("Over", "Under")):
            line = centre + i - count // 2
            rows.append(
                {
                    **record,
                    "Bet": bet,
                    "Line": line,
                    "Game Option ID": f"{record['Market']}|{line}|{bet}",
                    "Main Line": i == count // 2,
                    "EV": 0.99 - abs(i - count // 2) * 0.005,
                }
            )
    for p, market, step in itertools.product(range(24), ("PTS", "REB"), (-2.0, 0.0, 2.0)):
        row = offer_row(f"P{p:02d}", ("BOS", "NYK")[p % 2], 0.9 - p * 0.01 - abs(step) * 0.02)
        rows.append({**row, "Market": market, "Game": _GAME, "Line": 10.5 + step})
        rows[-1]["Main Line"] = step == 0.0
    return pd.DataFrame(rows).sort_values("EV", ascending=False)


@pytest.mark.slow
def test_the_biggest_ladder_draws_every_rung_inside_the_frame_with_no_glyph_overlapping(lines):
    pool = _biggest_ladder(lines)
    for mobile, px in ((False, PX_PER_UNIT), (True, PX_PER_UNIT_MOBILE)):
        fig = constellation_figure([], None, pool, deep_pool=pool, mobile=mobile)
        y_range = fig.layout.yaxis.range[1]
        stars = {
            card[0]: (x, y, size)
            for trace in _node_traces(fig)
            for card, x, y, size in zip(
                trace.customdata, trace.x, trace.y, trace.marker.size, strict=True
            )
        }
        assert len(stars) == len(pool)
        # The frame grows in y with the figure, so px per unit, and every size, hold.
        assert (fig.layout.height - 20) / (2 * y_range) == pytest.approx(px[1], rel=1e-3)
        for x, y, size in stars.values():
            assert abs(x) * px[0] + size / 2 <= X_RANGE * px[0]
            assert abs(y) * px[1] + size / 2 <= y_range * px[1]
        for (xa, ya, sa), (xb, yb, sb) in itertools.combinations(stars.values(), 2):
            gap = math.hypot((xa - xb) * px[0], (ya - yb) * px[1]) - (sa + sb) / 2
            assert gap >= STAR_GAP_PX - 1e-6


_WIDER_GAME = "MIA/ORL"


def _banned(*keys: str) -> dict[str, str]:
    return dict.fromkeys(keys, "Sleeper won't pair this with A Points Over 10.5")


def _figure(**kwargs):
    """Slip leg ``A``, candidates ``B``/``C``, both lenses on — a star in every star trace.

    The deep tier holds a priced leg and a leg the fit did not price, so its per-point
    opacities differ.
    """
    pool = pd.DataFrame(
        [offer_row("A", "NYK", 0.4), offer_row("B", "SAS", 0.3), offer_row("C", "NYK", 0.2)]
    )
    deep_pool = pd.DataFrame([offer_row("L", "NYK", 0.9), offer_row("D", "SAS", None)])
    sky = [
        offer_row("W0", "MIA", 0.3, market="3PM", game=_WIDER_GAME),
        offer_row("W1", "MIA", 0.25, market="3PM", game=_WIDER_GAME, bet="Under"),
    ]
    return constellation_figure(
        [offer_row("A", "NYK", 0.4)],
        None,
        pool,
        deep_pool=deep_pool,
        wider_groups=[(_WIDER_GAME, sky)],
        **kwargs,
    )


def _bn_trace(fig, name: str):
    return next((t for t in fig.data if t.name == name), None)


def _index(trace, key: str) -> int:
    return [card[0] for card in trace.customdata].index(key)


def test_no_bans_draw_no_mark_and_leave_the_figure_byte_identical():
    """The figure calls for marks unconditionally, so an empty slip must cost nothing."""
    fig = _figure(banned={})
    assert [t.name for t in fig.data if t.name.endswith("_banned")] == []
    assert fig.to_json() == _figure().to_json()


def test_a_banned_candidate_is_crossed_where_it_stands():
    """Only the refused star is crossed: at its own position, scaled off its own size, no
    brighter than the dimmed candidate beneath it. The × carries no customdata and skips
    hover, so ``main.js`` and plotly's closest-point pick both land on the star under it."""
    fig = _figure(banned=_banned(star_key("B")))
    host, mark = _bn_trace(fig, "candidate"), _bn_trace(fig, "candidate_banned")
    at = _index(host, star_key("B"))
    assert len(host.x) == 2
    assert (list(mark.x), list(mark.y)) == ([host.x[at]], [host.y[at]])
    assert list(mark.marker.size) == [max(BAN_MARK_SCALE * host.marker.size[at], BAN_MARK_MIN)]
    assert mark.marker.symbol == "x-thin"
    assert mark.marker.line.color == ORANGE
    assert mark.marker.opacity == host.marker.opacity
    assert mark.customdata is None
    assert mark.hoverinfo == "skip"


COMPONENTS = pathlib.Path(__file__).resolve().parents[2] / "src/sportstradamus/dashboard/components"


CONSTELLATION_JS = COMPONENTS / "constellation_component/build/main.js"


ASTROLABE_JS = COMPONENTS / "astrolabe_component/build/main.js"


LINE_SLIDER_JS = COMPONENTS / "line_slider_component/build/main.js"


SLIP_FLOAT_JS = COMPONENTS / "slip_float_component/build/main.js"


# Statement keywords that a "(" follows without meaning a call.
_KEYWORDS = frozenset(
    {"if", "for", "while", "switch", "catch", "function", "return", "typeof"}
    | {"new", "delete", "void", "in", "of", "do", "else", "case"}
)


# Browser and language globals the two files actually call. Derived from the files, and
# deliberately short: anything else they call, they have to define.
_GLOBALS = frozenset({"Number", "String", "clearTimeout", "requestAnimationFrame", "setTimeout"})


# One left-to-right pass, so a "//" or "rotate(" inside a string stays string, and a quote
# inside a comment stays comment.
_NOT_CODE = re.compile(r"""'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*"|/\*.*?\*/|//[^\n]*""", re.S)


def _code(main_js: pathlib.Path) -> str:
    """The file with every string literal emptied and every comment blanked."""
    return _NOT_CODE.sub(
        lambda match: '""' if match.group()[0] in "'\"" else " ", main_js.read_text()
    )


@pytest.mark.parametrize(
    "main_js",
    [CONSTELLATION_JS, ASTROLABE_JS, LINE_SLIDER_JS, SLIP_FLOAT_JS],
    ids=["constellation", "astrolabe", "line_slider", "slip_float"],
)
def test_every_function_main_js_calls_is_one_it_defines(main_js):
    code = _code(main_js)
    defined = set(re.findall(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(", code))
    defined |= set(re.findall(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)", code))
    called = {
        match.group(1)
        for match in re.finditer(r"(?<![\w$.])([A-Za-z_$][\w$]*)\s*\(", code)
        if match.group(1) not in _KEYWORDS
    }
    assert called - defined - _GLOBALS == set()


def test_the_frame_height_is_posted_before_anything_that_can_throw():
    """The phone sizes the component's iframe from ``setFrameHeight``. Posting it
    after the lens animation is what clipped the grown sky off the bottom when the
    animation threw, so the post has to come first in ``render``: ahead of every
    plotly call, the advance and draw that make them, and any fade or recede."""
    body = _code(CONSTELLATION_JS).split("function render(")[1].split("\n  }")[0]
    risky = re.search(r"\bPlotly\.|\b(?:advance|draw|fade|recede)\w*\(", body)
    assert risky is not None
    assert body.index("setFrameHeight(") < risky.start()


def test_the_map_says_so_when_plotly_did_not_load():
    """The page takes plotly from a CDN. When that download failed, the first ``Plotly.react``
    threw and the frame stayed blank with no word of why."""
    page = (CONSTELLATION_JS.parent / "index.html").read_text()
    assert re.search(r'<div id="failed" role="alert" hidden>[^<]*Plotly[^<]*</div>', page)
    body = _code(CONSTELLATION_JS).split("function render(")[1].split("\n  }")[0]
    check = re.search(r"if \(!window\.Plotly\) \{(.*?)return;", body, re.S)
    assert check is not None
    assert "failed.hidden = false;" in check.group(1)
    assert "setFrameHeight(" in check.group(1)
    assert check.start() < body.index("JSON.parse(")


def test_the_docked_card_scrolls_into_view_without_motion_when_less_is_asked_for():
    """Every lens motion in ``main.js`` waits on ``REDUCED_MOTION``; the phone card's scroll
    into view was a smooth scroll whatever the reader had asked for."""
    scrolls = re.findall(r"scrollIntoView\(\{[^}]*\}\)", CONSTELLATION_JS.read_text())
    assert scrolls
    assert all("REDUCED_MOTION" in scroll for scroll in scrolls)


def test_the_map_page_loads_every_face_its_figure_names():
    """The map draws in its own frame, where the app's fonts don't reach: the Cinzel team tags
    fell back to a stock serif because the page never loaded Cinzel."""
    fig = constellation_figure([], None, _pool("a|x|Over", "b|x|Over"))
    named = {note.font.family.split(",")[0] for note in fig.layout.annotations}
    assert named == {"Cinzel"}
    page = (CONSTELLATION_JS.parent / "index.html").read_text()
    assert named <= set(re.findall(r"family=([A-Za-z+]+):", page))


def test_the_map_draws_in_theme_tokens_alone():
    """Four of the map's colours were hexes of its own: the two team tags, a slip star's
    caption and a deep star the fit did not price. The tags are the diverging ramp's light
    warm and cool steps, a pair mirrored about its centre."""
    fig = constellation_figure([], None, _pool("a|x|Over", "b|x|Over"))
    tags = [note.font.color for note in fig.layout.annotations]
    assert tags == [DIVERGING_COLORS[3], DIVERGING_COLORS[6]]
    for module in sorted(COMPONENTS.glob("constellation*.py")):
        with module.open(encoding="utf-8") as source:
            strings = [
                token.string
                for token in tokenize.generate_tokens(source.readline)
                if token.type == tokenize.STRING
            ]
        assert not re.search(r"#[0-9A-Fa-f]{6}\b", "".join(strings)), module.name


def test_the_cards_chart_rows_and_ladder_note_set_their_numerals_in_plex_mono():
    """DESIGN.md §6: a numeral is never set in the body face."""
    page = (CONSTELLATION_JS.parent / "index.html").read_text()
    spark_rule = re.search(r"\.cst-spark \{([^}]*)\}", page).group(1)
    assert '"IBM Plex Mono"' in spark_rule
    assert re.search(
        r"if \(alt\) leg\.push\([^;]*cst-num[^;]*esc\(alt\)", CONSTELLATION_JS.read_text()
    )


def test_the_line_slider_answers_a_sliders_keys_and_says_its_range():
    """``role="slider"`` promises the arrows both ways, Home and End, and a stated range: a
    screen reader read the default 0 to 100 whatever lines the ladder held. A posted line's
    button says it is the one on screen, which only its gold border did."""
    script = LINE_SLIDER_JS.read_text()
    for key in ("ArrowRight", "ArrowUp", "ArrowLeft", "ArrowDown", "Home", "End"):
        assert key in script, key
    for name in ("aria-valuemin", "aria-valuemax", "aria-valuetext", "aria-pressed"):
        assert name in script, name


def test_a_resent_payload_never_rebuilds_the_rungs_under_the_keyboard():
    """Streamlit re-sends unchanged args after a frame-height change, and rebuilding the rungs
    for one dropped the keyboard's place among them."""
    body = LINE_SLIDER_JS.read_text().split("function render(")[1].split("\n  }\n")[0]
    assert re.search(r"if \(!resent\) \{\s*drawRungs\(\);", body)


def test_the_slip_float_keeps_keyboard_focus_and_says_why_a_window_failed():
    """A press rebuilds the app buttons, which dropped the keyboard's place; the floated app
    was marked by a gold border alone; and a window that failed to open left no trace of why."""
    script = SLIP_FLOAT_JS.read_text()
    rebuild = script.split("function drawButtons(")[1].split("\n  }\n")[0]
    assert ".focus()" in rebuild
    assert '"aria-pressed"' in rebuild
    assert re.search(r"\.catch\(function \((\w+)\) \{\s*console\.error\(\1\);", script)
    page = (SLIP_FLOAT_JS.parent / "index.html").read_text()
    # The note said "This browser can't float a slip" for every cause, a blocked page and an
    # expired tap included. It takes its words from the error now, so the page holds none.
    assert re.search(r'<div id="note" role="alert" hidden></div>', page)
    causes = re.search(r"const FAILURES = \{(.*?)\n  \};", script, re.S).group(1)
    assert set(re.findall(r"^\s+(\w+):", causes, re.M)) == {
        "TypeError",
        "NotSupportedError",
        "SecurityError",
        "NotAllowedError",
        "InvalidStateError",
    }
    assert "note.textContent = FAILURES[error.name] ||" in script


def test_the_astrolabes_dials_are_decoration_to_a_screen_reader():
    """The readouts beside the dials say every number they draw; without the mark a reader hit
    the engraving's loose "CROWN" and "0%" between them."""
    page = (ASTROLABE_JS.parent / "index.html").read_text()
    assert re.search(r'<svg viewBox="0 0 300 300"[^>]* aria-hidden="true">', page)


def test_the_astrolabes_lift_and_edge_dots_take_the_color_of_their_marks():
    """The legend's Lift dot was always gold and its Edge dot always green, while the arc and
    the bead they key turn red below zero."""
    page = (ASTROLABE_JS.parent / "index.html").read_text()
    for sign, token in (("up", "green"), ("down", "red")):
        rule = re.search(rf'\.dot\[data-sign="{sign}"\] \{{([^}}]*)\}}', page)
        assert rule is not None, sign
        assert f"background: var(--{token});" in rule.group(1)
    script = ASTROLABE_JS.read_text()
    for dot, value in (("lift", "lift"), ("ev", "cur.ev")):
        assert re.search(rf'<span class="dot" id="dot-{dot}"></span>', page), dot
        assert f"el.{dot}Dot.dataset.sign = sign({value});" in script, dot


def test_the_star_map_is_walked_and_worked_from_the_keyboard():
    """The map is the only place the Games page adds a leg, and it answered the pointer alone."""
    page = (CONSTELLATION_JS.parent / "index.html").read_text()
    chart = re.search(r'<div\s+id="chart"([^>]*)>', page).group(1)
    assert 'tabindex="0"' in chart
    assert "aria-label=" in chart
    assert re.search(r'<div id="said"[^>]* role="status">', page)
    script = CONSTELLATION_JS.read_text()
    assert 'addEventListener("keydown", onKey)' in script
    keys = script.split("function onKey(")[1].split("\n  }\n")[0]
    for key in ("ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp", "Enter", "Escape"):
        assert key in keys, key


def test_every_star_trace_a_click_flips_out_of_the_slip_has_a_flip_opacity(fixtures_dir):
    """``look`` reads the opacity a star out of the slip flips to off its trace's name, so a
    star trace Python draws under a name ``FLIP_OPACITY`` lacks would flip to ``undefined``.
    ``active`` holds only slip stars, which dim to ``dim_alpha`` instead."""
    table = re.search(r"const FLIP_OPACITY = \{([^}]*)\}", CONSTELLATION_JS.read_text()).group(1)
    records = json.loads((fixtures_dir / "team_leg_records.json").read_text())
    lines = [
        {**row, "Platform": "Underdog", "Game": "BOS/NYK", "Main Line": True} for row in records
    ]
    players = [offer_row(f"P{i:02d}", ("BOS", "NYK")[i % 2], 0.99 - i * 0.02) for i in range(24)]
    pool = pd.DataFrame([{**row, "Game": "BOS/NYK"} for row in players] + lines)
    sky = [("DEN/PHX", [offer_row("Jokic", "DEN", 0.95, game="DEN/PHX")])]
    fig = constellation_figure(players[:1], None, pool, deep_pool=pool, wider_groups=sky)
    drawn = {trace.name for trace in fig.data if trace.customdata is not None}
    assert drawn == {"candidate", "active", "game", "deep", "wider"}
    assert drawn - {"active"} == set(re.findall(r"(\w+):", table))
