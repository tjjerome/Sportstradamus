"""Team, matchup and game lines on the constellation.

Underdog's lines reach the board beside the player props, each row naming its
``Market Level`` (a blank reads as a player's, ``leg_schema.leg_level``). On the map a
line is a star like any other, by the grammar the owner locked (DESIGN §4a; dfs-products
§4): a team or matchup line fills with the team it backs, a game line with a gradient of
both teams' colours on a trace of its own at the centre, and none draws an edge until the
pair model prices it. No model prices a line, so its model fields read "—" and its border
makes no Over/Under call. A line stands outside the per-player and per-team floors and the
night's shape deal. ``fixtures/team_leg_records.json`` holds one line of each level for
BOS (home) against NYK.
"""

from __future__ import annotations

import itertools
import json

import pandas as pd
import pytest

from sportstradamus.dashboard.components.constellation import constellation_figure
from sportstradamus.dashboard.components.constellation_deep import deep_tier
from sportstradamus.dashboard.components.constellation_layout import cluster_players
from sportstradamus.dashboard.components.constellation_slate import DECORATION, slate_shapes
from sportstradamus.dashboard.components.constellation_spacing import default_stars
from sportstradamus.dashboard.components.constellation_traces import (
    INACTIVE_ALPHA,
    INACTIVE_DESAT,
    NO_CALL_BORDER,
    desaturate,
    star_label,
)
from sportstradamus.dashboard.theme import GOLD, GREEN, team_colors
from tests.golden.constellation_rows import offer_row

_GAME = "BOS/NYK"  # the sorted key: BOS takes the left half, NYK the right
_PLAYER_CARD = 11  # key, nine card fields and the in-slip flag


@pytest.fixture
def lines(fixtures_dir) -> dict[str, dict]:
    """The fixture's three lines as ``current_offers`` rows, by level."""
    records = json.loads((fixtures_dir / "team_leg_records.json").read_text())
    return {row["Market Level"]: {**row, "Platform": "Underdog", "Game": _GAME} for row in records}


def _players(ev: float = 0.97) -> list[dict]:
    """Two legs a side, carrying no level: a blank is a player's."""
    return [
        offer_row("Jayson Tatum", "BOS", ev, game=_GAME),
        offer_row("Jaylen Brown", "BOS", ev - 0.04, market="REB", game=_GAME),
        offer_row("Jalen Brunson", "NYK", ev - 0.01, market="AST", game=_GAME),
        offer_row("Karl-Anthony Towns", "NYK", ev - 0.06, market="REB", game=_GAME),
    ]


def _pool(lines: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame([*_players(), *lines.values()])


def _key(row: dict) -> str:
    return f"{row['Player']}|{row['Market']}|{row['Bet']}"


def _trace(fig, name: str):
    return next((trace for trace in fig.data if trace.name == name), None)


def _stars(fig) -> list:
    return [t for t in fig.data if t.customdata is not None and t.name != DECORATION]


def _per_star(fig, read) -> dict:
    """key -> ``read(trace, i)`` over every star trace."""
    return {
        card[0]: read(trace, i) for trace in _stars(fig) for i, card in enumerate(trace.customdata)
    }


def test_a_team_star_fills_with_its_team_and_a_matchup_star_with_the_side_it_backs(lines):
    fig = constellation_figure([], None, _pool(lines))
    candidate = _trace(fig, "candidate")
    full = dict(zip((card[0] for card in candidate.customdata), candidate.meta, strict=True))
    assert full[_key(lines["team"])] == team_colors("NBA", "BOS")[0]
    # The spread's Under backs the away side, NYK +4.5, and sits on NYK's half.
    assert full[_key(lines["matchup"])] == team_colors("NBA", "NYK")[0]
    x = _per_star(fig, lambda trace, i: trace.x[i])
    assert x[_key(lines["team"])] < 0 < x[_key(lines["matchup"])]


def test_a_game_star_rides_its_own_trace_at_the_centre_in_both_teams_colours(lines):
    """No single team: the game total fills from the left team's primary to the right
    one's, dims both ends as a candidate, and ``meta`` holds both ends a click lights."""
    fig = constellation_figure([], None, _pool(lines))
    assert [trace.name for trace in _stars(fig)] == ["candidate", "game"]
    game = _trace(fig, "game")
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


def test_a_game_star_holds_the_centre_of_a_lopsided_game(lines):
    """The spring recentres a one-sided cloud on its own middle and its repulsion pushes a
    free star outward; a game star rides neither and stays on the axis between the halves."""
    players = [offer_row(f"B{i}", "BOS", 0.97 - i * 0.01, game=_GAME) for i in range(6)]
    players.append(offer_row("N0", "NYK", 0.95, game=_GAME))
    fig = constellation_figure([], None, pd.DataFrame([*players, lines["game"]]))
    assert list(_trace(fig, "game").x) == [0.0]


def test_a_game_trace_holding_both_states_draws_each_star_its_own(lines):
    """The candidate and active traces each hold one state; the game trace can hold both,
    so its opacity and caption colour go star by star."""
    period = {**lines["game"], "Market": "match 1h points", "Line": 110.5}
    fig = constellation_figure(
        [lines["game"]], None, pd.DataFrame([*_players(), period, lines["game"]])
    )
    game = _trace(fig, "game")
    lit = {card[0]: card[_PLAYER_CARD - 1] for card in game.customdata}
    assert sorted(lit.values()) == [0, 1]
    opacity = dict(zip(lit, game.marker.opacity, strict=True))
    label = dict(zip(lit, game.textfont.color, strict=True))
    assert {opacity[key] for key, on in lit.items() if on} == {1.0}
    assert {opacity[key] for key, on in lit.items() if not on} == {INACTIVE_ALPHA}
    assert len({label[key] for key in lit}) == 2
    assert list(game.x) == [0.0, 0.0]


def test_a_game_star_in_the_slip_burns_both_colours_and_dims_both_on_a_click(lines):
    fig = constellation_figure([lines["game"]], None, _pool(lines))
    game = _trace(fig, "game")
    bos, nyk = team_colors("NBA", "BOS")[0], team_colors("NBA", "NYK")[0]
    assert (list(game.marker.color), list(game.marker.gradient.color)) == ([bos], [nyk])
    assert game.marker.opacity == 1.0
    dimmed = [desaturate(color, INACTIVE_DESAT) for color in (bos, nyk)]
    assert game.meta == {"color": dimmed[:1], "gradient": dimmed[1:]}
    assert game.customdata[0][_PLAYER_CARD - 1] == 1
    assert _trace(fig, "active") is None  # the slip's only star is the game's


def test_no_edge_touches_a_line_star(lines):
    """The pair model reads every pair holding a line at 0, so no tie reaches one."""
    pool = _pool(lines)
    keys = [_key(row) for row in pool.to_dict("records")]
    rho = {frozenset(pair): 0.0 for pair in itertools.combinations(keys, 2)}
    rho[frozenset(("Jayson Tatum|PTS|Over", "Jaylen Brown|REB|Over"))] = 0.5
    edges = constellation_figure([], rho, pool).layout.meta["edges"]
    line_keys = {_key(row) for row in lines.values()}
    assert edges
    assert not any({edge["a"], edge["b"]} & line_keys for edge in edges)


def test_lines_stand_outside_the_per_player_and_per_team_floors(lines):
    """All three lines key on BOS, so read as one player they would cap at two and fill
    BOS's floor ahead of its players."""
    players = [offer_row("Tatum", "BOS", 0.80), offer_row("Brown", "BOS", 0.79)]
    players += [offer_row("Brunson", "NYK", 0.85), offer_row("Towns", "NYK", 0.84)]
    universe = {_key(row): row for row in [*players, *lines.values()]}
    chosen = default_stars(universe, ["BOS", "NYK"], cap=7, per_team=2)
    assert set(chosen) == set(universe)


def test_two_lines_of_one_game_never_knot_into_one_star(lines):
    keys = sorted(_key(row) for row in lines.values())
    edges = [(a, b, 0.9) for a, b in itertools.combinations(keys, 2)]
    clusters = cluster_players(keys, edges, 0.35, lines=set(keys))
    assert sorted(clusters.values()) == [[key] for key in keys]


def test_lines_stay_out_of_the_nights_deal(lines):
    """A line arriving never re-deals a shape: the deal reads the player legs alone, and
    a game with lines and no player leg is not dealt at all."""
    players = pd.DataFrame(
        [
            offer_row(f"P{i:02d}", ("BOS", "NYK")[i % 2], 0.9 - i * 0.02, game=_GAME)
            for i in range(12)
        ]
    )
    elsewhere = [
        {**row, "Game": "DEN/PHX", "Team": "DEN", "Opponent": "PHX", "Player": "DEN"}
        for row in lines.values()
    ]
    with_lines = pd.concat([players, pd.DataFrame([*lines.values(), *elsewhere])])
    assert slate_shapes(with_lines, None, "2026-12-04") == slate_shapes(players, None, "2026-12-04")


def test_the_deeper_lens_ranks_a_leg_no_model_prices_last():
    info = {
        "main": {"ev": 0.9, "model_ev": 1.0},
        "line": {"ev": 0.95, "model_ev": None},
        "priced": {"ev": 0.9, "model_ev": 1.2},
        "modelled": {"ev": None, "model_ev": 0.4},
        "bare": {"ev": None, "model_ev": None},
    }
    assert deep_tier(info, ["main"]) == ["line", "priced", "modelled", "bare"]


def test_a_line_stars_card_goes_on_past_the_slip_flag(lines):
    """Level first, then the book and simulation chances and the team codes the card
    shows where a face goes; a player's card ends at the in-slip flag."""
    fig = constellation_figure([lines["matchup"]], None, _pool(lines))
    cards = _per_star(fig, lambda trace, i: list(trace.customdata[i]))
    spread = cards[_key(lines["matchup"])]
    assert spread[1] == "NYK +4.5 Spread"  # named by its label, never a bare team code
    assert spread[8:] == [None, None, 1, "matchup", 0.51, None, ["NYK"]]
    assert cards[_key(lines["team"])][_PLAYER_CARD:] == ["team", 0.53, None, ["BOS"]]
    assert cards[_key(lines["game"])][_PLAYER_CARD:] == ["game", 0.52, None, ["NYK", "BOS"]]
    assert {len(cards[_key(row)]) for row in _players()} == {_PLAYER_CARD}


def test_a_line_star_reads_its_label_and_a_dash_where_no_model_prices_it(lines):
    assert star_label(lines["team"]) == "BOS Under 114.5 Points"
    assert star_label(lines["matchup"]) == "NYK +4.5 Spread"
    assert star_label(lines["game"]) == "NYK @ BOS Over 221.5 Points"
    fig = constellation_figure([], None, _pool(lines))
    hover = _per_star(fig, lambda trace, i: trace.hovertext[i])
    assert hover[_key(lines["matchup"])].split("<br>") == [
        "NYK +4.5 Spread",
        "Win 50% · 1.83x · EV 0.92",
        "Model win — · Model EV —",
    ]
    assert hover[_key(lines["game"])].startswith("NYK @ BOS Over 221.5 Points<br>")
    assert hover["Jayson Tatum|PTS|Over"].split("<br>")[2] == "Model win 60% · Model EV 0.90"
    text = _per_star(fig, lambda trace, i: trace.text[i])
    assert {text[_key(row)] for row in lines.values()} <= {
        star_label(row) for row in lines.values()
    } | {""}


def test_a_star_no_model_prices_makes_no_over_under_call(lines):
    fig = constellation_figure([], None, _pool(lines))
    border = _per_star(fig, lambda trace, i: trace.marker.line.color[i])
    assert {border[_key(row)] for row in lines.values()} == {NO_CALL_BORDER}
    assert border["Jayson Tatum|PTS|Over"] == GREEN


def test_the_wider_sky_fills_another_games_lines_by_the_same_rules(lines):
    other = [
        {**row, "Game": "DEN/PHX", "Team": "DEN", "Opponent": "PHX", "Player": "DEN"}
        for row in lines.values()
    ]
    fig = constellation_figure([], None, _pool(lines), wider_groups=[("DEN/PHX", other)])
    wider = _trace(fig, "wider")
    keys = [card[0] for card in wider.customdata]
    fill = dict(zip(keys, wider.marker.color, strict=True))
    end = dict(
        zip(
            keys,
            zip(wider.marker.gradient.type, wider.marker.gradient.color, strict=True),
            strict=True,
        )
    )
    den, phx = team_colors("NBA", "DEN")[0], team_colors("NBA", "PHX")[0]
    team, spread, total = (_key(other[i]) for i in range(3))
    assert (fill[team], end[team][0]) == (den, "none")
    assert (fill[spread], end[spread][0]) == (phx, "none")  # its Under backs PHX
    assert (fill[total], end[total]) == (den, ("horizontal", phx))
    assert {len(card) for card in wider.customdata} == {_PLAYER_CARD + 4}


def test_a_game_star_behind_the_cut_keeps_its_gradient_through_a_click(lines):
    """Twenty player legs outrank the lines, so the deeper lens draws them."""
    players = [
        offer_row(f"P{i:02d}", ("BOS", "NYK")[i % 2], 0.99 - i * 0.001, game=_GAME)
        for i in range(20)
    ]
    pool = pd.DataFrame([*players, *lines.values()])
    deep = _trace(constellation_figure([], None, pool, deep_pool=pool), "deep")
    keys = [card[0] for card in deep.customdata]
    at = keys.index(_key(lines["game"]))
    bos, nyk = team_colors("NBA", "BOS")[0], team_colors("NBA", "NYK")[0]
    assert deep.marker.gradient.type[at] == "horizontal"
    assert deep.marker.color[at] == desaturate(bos, INACTIVE_DESAT)
    assert deep.marker.gradient.color[at] == desaturate(nyk, INACTIVE_DESAT)
    assert (deep.meta["color"][at], deep.meta["gradient"][at]) == (bos, nyk)
    team = keys.index(_key(lines["team"]))
    assert deep.marker.gradient.type[team] == "none"
    assert deep.meta["color"][team] == bos


def test_a_player_only_map_draws_no_game_trace():
    pool = pd.DataFrame(_players())
    fig = constellation_figure([_players()[0]], None, pool)
    assert [trace.name for trace in _stars(fig)] == ["candidate", "active"]
    assert all(trace.marker.gradient.type is None for trace in _stars(fig))
