"""Pin the themed-grid contract: design-token colors, right-aligned numerals, lens math.

``dashboard/components/grid.py`` is the one place the stat grids turn a frame into
``gridOptions``. These goldens hold its three promises: numbers never center (DESIGN.md §4),
every color it paints is a committed design token, and the board lenses / edge derivation
read the EV columns as edge-vs-DFS (Consensus Edge = ``Market EV − 1``; a stance lens reads the
book's ``Market EV`` or the payout and ranks on the fitted ``EV``), with the board's picks a
lens of their own.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from sportstradamus.dashboard import lenses, theme
from sportstradamus.dashboard.columns import (
    CONSENSUS_EDGE,
    LABELS,
    MOVE,
    MOVE_SPARK,
    MOVE_SUMMARY,
    MOVE_TEXT,
    add_consensus_edge,
    add_line_movement,
    add_market_display,
    add_match_column,
)
from sportstradamus.dashboard.components.grid import (
    _HEAT_MILD_EDGE,
    _HEAT_STRONG_EDGE,
    _HEAT_TEXT,
    _OBSIDIAN_CSS,
    build_themed_grid_options,
)
from sportstradamus.dashboard.data import _load_current_line_movement_cached
from sportstradamus.dashboard.lenses import LENSES
from sportstradamus.helpers.io import LINE_MOVEMENT_COLS

_HEX = re.compile(r"#[0-9A-Fa-f]{6}")
# A signed percent column the generic grid tests paint as the heatmap.
_EDGE = "Edge"
_GRID_DF = pd.DataFrame(
    {
        "Player": ["A", "B", "C", "D"],
        _EDGE: [0.18, -0.05, 0.00, 0.50],
        CONSENSUS_EDGE: [0.02, 0.00, 0.05, -0.10],
        "Kelly": [0.10, 0.00, 0.02, 0.25],
    }
)
_NUMERIC = [_EDGE, CONSENSUS_EDGE, "Kelly"]


def _dumps(options: dict) -> str:
    """JSON-dump gridOptions, rendering st_aggrid ``JsCode`` cellStyles as their js text."""
    return json.dumps(options, default=lambda o: getattr(o, "js_code", str(o)))


def _column_defs(options: dict) -> dict[str, dict]:
    return {c["field"]: c for c in options["columnDefs"]}


def _cellstyle_text(cell_style) -> str:
    """The cellStyle as text whether it's a ``JsCode`` function or a plain style dict."""
    return getattr(cell_style, "js_code", None) or json.dumps(cell_style)


def test_numeric_cols_right_aligned_never_centered() -> None:
    options = build_themed_grid_options(_GRID_DF, numeric_cols=_NUMERIC, heatmap_col=_EDGE)
    defs = _column_defs(options)
    for col in _NUMERIC:
        style = _cellstyle_text(defs[col]["cellStyle"])
        assert "'textAlign':'right'" in style or '"textAlign": "right"' in style, (
            f"{col} numeric cell is not right-aligned"
        )
    assert "center" not in _dumps(options), "a grid cell centers a numeral (DESIGN §4)"


def test_grid_hexes_are_design_tokens() -> None:
    options = build_themed_grid_options(_GRID_DF, numeric_cols=_NUMERIC, heatmap_col=_EDGE)
    allowed = set(theme.DIVERGING_COLORS) | {_HEAT_TEXT}
    found = set(_HEX.findall(_dumps(options)))
    assert found, "heatmap baked no colors — expected the diverging ramp"
    assert found <= allowed, f"grid paints a non-token color: {found - allowed}"


def test_heatmap_is_jscode_on_its_column_only() -> None:
    options = build_themed_grid_options(_GRID_DF, numeric_cols=_NUMERIC, heatmap_col=_EDGE)
    defs = _column_defs(options)
    # The heatmap column must be a JsCode function (st_aggrid needs allow_unsafe_jscode);
    # a plain dict here means the heatmap silently never renders.
    assert hasattr(defs[_EDGE]["cellStyle"], "js_code"), "heatmap cellStyle is not JsCode"
    assert "backgroundColor" in defs[_EDGE]["cellStyle"].js_code
    for col in (CONSENSUS_EDGE, "Kelly"):
        assert "backgroundColor" not in _cellstyle_text(defs[col]["cellStyle"]), (
            f"{col} is painted but only the heatmap column should be"
        )


def test_percent_cols_get_a_value_formatter_value_stays_numeric() -> None:
    options = build_themed_grid_options(
        _GRID_DF,
        numeric_cols=_NUMERIC,
        heatmap_col=_EDGE,
        percent_cols=[_EDGE, CONSENSUS_EDGE],
    )
    defs = _column_defs(options)
    for col in (_EDGE, CONSENSUS_EDGE):
        fmt = defs[col].get("valueFormatter")
        assert fmt is not None and "%" in fmt.js_code  # display-only suffix
    assert "valueFormatter" not in defs["Kelly"]  # only percent_cols get it


def test_signed_percent_cols_get_a_sign_prefixed_formatter() -> None:
    options = build_themed_grid_options(
        _GRID_DF,
        numeric_cols=_NUMERIC,
        signed_percent_cols=[_EDGE],
        percent_cols=[CONSENSUS_EDGE],
    )
    defs = _column_defs(options)
    signed = defs[_EDGE]["valueFormatter"].js_code
    plain = defs[CONSENSUS_EDGE]["valueFormatter"].js_code
    # The signed formatter (edge columns) prefixes a "+" on positives; the plain one doesn't.
    assert ">0?'+'" in signed
    assert ">0?'+'" not in plain
    assert "%" in signed and "%" in plain


def test_decimal_cols_get_a_three_decimal_formatter_value_stays_numeric() -> None:
    """Gate matrix's Brier Skill Score renders at 3 dp (P8 Task R5.e) via a ``toFixed(3)``
    valueFormatter; the underlying value stays numeric so the grid still click-sorts on it.
    Only ``decimal_cols`` get it — an integer count column (n_fails) stays formatter-free.
    """
    df = pd.DataFrame({"brier_skill_score": [0.123456, -0.05], "n_fails": [1, 2]})
    options = build_themed_grid_options(
        df, numeric_cols=["brier_skill_score", "n_fails"], decimal_cols=["brier_skill_score"]
    )
    defs = _column_defs(options)
    assert "toFixed(3)" in defs["brier_skill_score"]["valueFormatter"].js_code
    assert "valueFormatter" not in defs["n_fails"]


def test_heatmap_thresholds_are_absolute_not_fraction_of_max() -> None:
    options = build_themed_grid_options(
        _GRID_DF, numeric_cols=_NUMERIC, heatmap_col=_EDGE, heatmap_center=0.0
    )
    js = _column_defs(options)[_EDGE]["cellStyle"].js_code
    # Bucket boundaries are the fixed ±MILD/±STRONG edges baked absolutely, independent of
    # the column's own max — so an edge-sorted first screen no longer paints solid (the old
    # fraction-of-column-max bug, where the max set the scale and everything looked extreme).
    assert repr(-_HEAT_STRONG_EDGE) in js and repr(_HEAT_STRONG_EDGE) in js
    assert repr(-_HEAT_MILD_EDGE) in js


def test_header_tooltips_attached() -> None:
    help_map = {_EDGE: "your edge vs DFS", CONSENSUS_EDGE: "book's view"}
    options = build_themed_grid_options(
        _GRID_DF, numeric_cols=_NUMERIC, heatmap_col=_EDGE, header_help=help_map
    )
    defs = _column_defs(options)
    assert defs[_EDGE]["headerTooltip"] == "your edge vs DFS"
    assert defs[CONSENSUS_EDGE]["headerTooltip"] == "book's view"


# One row per case the stance lenses must tell apart. Every row is an NBA Over and no slate fills
# its five places, so the stance alone decides. ``Model EV`` rides along as a decoy: no lens
# reads the model's claim, which is over break-even on the row the fit did not price. ``Boost``
# is the payout on Sleeper and a multiplier over the 1.83 baseline on Underdog.
_LENS_DF = pd.DataFrame(
    [
        # EV, Market EV, Consensus Line, Boost, Platform, Model EV, Date, Pick
        (0.95, 1.02, 10.5, 1.83, "Sleeper", 0.90, "2026-07-04", False),  # 0: book over 1.00
        (0.93, 0.95, 10.5, 1.82, "Sleeper", 0.90, "2026-07-04", True),  # 1: book at the sharp cut
        (0.925, 0.87, 4.5, 1.85, "Sleeper", 0.90, "2026-07-05", False),  # 2: book well under
        (0.925, 0.87, np.nan, 1.85, "Sleeper", 0.90, "2026-07-04", False),  # 3: no book line
        (0.90, 0.90, 4.5, 1.20, "Underdog", 0.90, "2026-07-05", True),  # 4: pays 2.196x
        (0.84, 1.10, 4.5, 2.40, "Sleeper", 1.30, "2026-07-05", False),  # 5: pays 2.40x, book over
        (np.nan, 1.00, 4.5, 2.30, "Sleeper", 1.20, "2026-07-05", False),  # 6: fit did not price
        (0.915, 1.05, 4.5, 1.09, "Underdog", 1.10, "2026-07-05", False),  # 7: pays 1.995x
    ],
    columns=["EV", "Market EV", "Consensus Line", "Boost", "Platform", "Model EV", "Date", "Pick"],
).assign(League="NBA", Bet="Over")


def test_each_lens_narrows() -> None:
    assert LENSES["All"](_LENS_DF).equals(_LENS_DF)
    for lens in LENSES:
        if lens == "All":
            continue
        out = LENSES[lens](_LENS_DF)
        assert set(out.index).issubset(_LENS_DF.index)
        assert len(out) < len(_LENS_DF), f"{lens} did not narrow the board"
    # Picks = the board's picks, whatever any EV says of them.
    assert set(LENSES["Picks"](_LENS_DF).index) == {1, 4}
    # Tonight = the soonest slate date present, so it degrades without wall-clock/timezone
    # parsing — here the minimum Date is 2026-07-04.
    assert set(LENSES["Tonight"](_LENS_DF).index) == {0, 1, 3}


def test_each_stance_lens_keeps_the_legs_that_meet_its_stance() -> None:
    """A stance lens keeps each leg that meets its stance, whatever ``EV`` the fit gave it.

    Sharp edges = the book is not against the leg; Consensus = the book itself scores it over
    break-even; Contrarian = a sportsbook prices it well under; Longshots = the side pays at
    least double. A leg the fit did not price is in none of them.
    """
    assert set(LENSES["Sharp edges"](_LENS_DF).index) == {0, 1, 5, 7}
    assert set(LENSES["Consensus"](_LENS_DF).index) == {0, 5, 7}
    assert set(LENSES["Contrarian"](_LENS_DF).index) == {2}
    assert set(LENSES["Longshots"](_LENS_DF).index) == {4, 5}


def test_a_stance_lens_lists_each_sides_best_a_slate(monkeypatch) -> None:
    """Of the legs that meet its stance a lens lists each side's best by the fitted ``EV``, per
    league, app and game date.

    Cut on ``EV``'s level instead, a lens is nearly all Unders, the way the apps' lines lean. A
    side short of its places leaves them empty: the NHL slate's second Under stays out though
    the slate has no Over.
    """
    monkeypatch.setattr(lenses, "_PLACES_A_SIDE", 1)
    board = pd.DataFrame(
        [
            # EV, Market EV, Model EV, League, Platform, Date, Bet
            (0.96, 0.97, 0.90, "NBA", "Underdog", "2026-07-04", "Under"),  # 0: the best Under
            (0.95, 0.96, 1.30, "NBA", "Underdog", "2026-07-04", "Under"),  # 1: the second Under
            (0.90, 0.96, 0.90, "NBA", "Underdog", "2026-07-04", "Over"),  # 2: the best Over
            (0.99, 0.90, 0.90, "NBA", "Underdog", "2026-07-04", "Over"),  # 3: book against it
            (np.nan, 0.99, 1.30, "NBA", "Sleeper", "2026-07-04", "Over"),  # 4: fit did not price
            (0.94, 0.98, 0.90, "NBA", "Sleeper", "2026-07-04", "Under"),  # 5: another app
            (0.93, 0.99, 0.90, "NHL", "Underdog", "2026-07-04", "Under"),  # 6: another league
            (0.91, 0.99, 0.90, "NHL", "Underdog", "2026-07-04", "Under"),  # 7: its second Under
            (0.92, 0.99, 0.90, "NBA", "Underdog", "2026-07-05", "Under"),  # 8: another date
        ],
        columns=["EV", "Market EV", "Model EV", "League", "Platform", "Date", "Bet"],
    )

    assert set(LENSES["Sharp edges"](board).index) == {0, 2, 5, 6, 8}


def test_tonight_lens_missing_date_col_unchanged() -> None:
    df = _LENS_DF.drop(columns="Date")
    assert LENSES["Tonight"](df).equals(df)


def test_add_consensus_edge_is_market_ev_minus_one() -> None:
    df = pd.DataFrame({"Model EV": [1.20, 1.00], "Market EV": [1.05, 0.90]})
    out = add_consensus_edge(df)
    assert out[CONSENSUS_EDGE].tolist() == [pytest.approx(0.05), pytest.approx(-0.10)]
    assert CONSENSUS_EDGE not in add_consensus_edge(df.drop(columns=["Market EV"])).columns


def test_add_match_column_player_team_first() -> None:
    df = pd.DataFrame(
        {
            "Team": ["LVA", "NYK"],
            "Opponent": ["IND", "SAS"],
            "Home": [True, False],
        }
    )
    out = add_match_column(df)
    assert out["Match"].tolist() == ["LVA v IND", "NYK @ SAS"]


def test_add_match_column_missing_home_defaults_to_away() -> None:
    # current_offers.parquet snapshots predating the upstream Home passthrough
    # fix lack the column entirely; must degrade to "@", not crash.
    df = pd.DataFrame({"Team": ["LVA", "NYK"], "Opponent": ["IND", "SAS"]})
    out = add_match_column(df)
    assert out["Match"].tolist() == ["LVA @ IND", "NYK @ SAS"]


def test_add_market_display_keeps_slug_column() -> None:
    df = pd.DataFrame({"League": ["NBA", "NFL"], "Market": ["PTS", "qb-yards"]})
    out = add_market_display(df)
    assert "Market" in out.columns and out["Market"].tolist() == ["PTS", "qb-yards"]
    assert "Market Display" in out.columns
    # An unmapped slug falls back to itself (helpers.market_display_name's own contract).


def test_add_market_display_reads_a_board_name_as_the_leagues_own_label() -> None:
    # The second row is a snapshot written while Stat still copied Market.
    df = pd.DataFrame(
        {
            "League": ["NHL", "NHL", "NBA"],
            "Market": ["AST", "AST", "fantasy points underdog"],
            "Stat": ["assists", "AST", "fantasy points prizepicks"],
        }
    )
    out = add_market_display(df)
    assert out["Market Display"].tolist() == ["Assists", "Assists", "Fantasy Points"]
    assert out["Market"].tolist() == df["Market"].tolist()


def test_add_market_display_leaves_a_row_with_no_market_name_blank() -> None:
    # The board maps a platform's label through its stat_map, so a label the map lacks
    # arrives with no Market, and reading an NBA name under the league's key is a string method.
    df = pd.DataFrame({"League": ["NBA", "NBA"], "Market": ["PTS", None]})
    assert add_market_display(df)["Market Display"].tolist() == ["Points", ""]


def test_arrow_col_adds_cellrenderer_and_hidden_cols_hide() -> None:
    df = pd.DataFrame({"Line": [23.5, 8.5], "Bet": ["Over", "Under"], "Market": ["PTS", "AST"]})
    options = build_themed_grid_options(
        df, numeric_cols=["Line"], arrow_col="Line", hidden_cols=["Bet", "Market"]
    )
    defs = _column_defs(options)
    renderer = defs["Line"]["cellRenderer"].js_code
    assert "Bet" in renderer
    # Must be a class renderer exposing getGui — a plain-function renderer returning an SVG
    # string renders it as escaped markup in AG Grid 34 (the exact P8 Board arrow bug).
    assert "getGui" in renderer, "arrow renderer is not class-based (would escape the SVG)"
    assert defs["Bet"]["hide"] is True
    assert defs["Market"]["hide"] is True


def test_spark_col_draws_the_hidden_svg_column_and_keeps_the_value_sortable() -> None:
    """The Board's Move column (L1): the cell's *value* stays the signed fair-line delta so
    the column click-sorts, while the finished sparkline SVG rides in a hidden column the
    cellRenderer reads — the same split ``arrow_col`` uses to leave Line sorting numerically.
    """
    df = pd.DataFrame({MOVE: [1.5, -2.0], MOVE_SPARK: ["<svg/>", "<svg/>"]})
    options = build_themed_grid_options(
        df, numeric_cols=[MOVE], spark_col=MOVE, spark_svg_col=MOVE_SPARK, hidden_cols=[MOVE_SPARK]
    )
    defs = _column_defs(options)
    renderer = defs[MOVE]["cellRenderer"].js_code
    # Must be a class renderer exposing getGui — a plain-function renderer returning an SVG
    # string renders it as escaped markup in AG Grid 34 (the P8 Board arrow bug, again).
    assert "getGui" in renderer, "spark renderer is not class-based (would escape the SVG)"
    assert MOVE_SPARK in renderer, "spark renderer does not read the hidden SVG column"
    assert defs[MOVE_SPARK]["hide"] is True
    # fit_columns_on_grid_load would otherwise size this column off its 4-letter header and
    # clip the fixed-width trace.
    assert defs[MOVE]["minWidth"] == defs[MOVE]["width"] > 78


def test_spark_col_formatter_is_a_plain_signed_number_not_a_percent() -> None:
    """A fair-line delta is +0.16 TDs, not +0.16% — the spark column brings its own signed
    formatter rather than colliding with the edge columns' signed-percent one. It prints two
    decimals: a price-only move on a TD prop shifts the fair line by hundredths, which one
    decimal would round to "+0.0".
    """
    df = pd.DataFrame({MOVE: [1.5], _EDGE: [6.0], MOVE_SPARK: ["<svg/>"]})
    options = build_themed_grid_options(
        df,
        numeric_cols=[MOVE, _EDGE],
        signed_percent_cols=[_EDGE],
        spark_col=MOVE,
        spark_svg_col=MOVE_SPARK,
    )
    defs = _column_defs(options)
    spark_fmt = defs[MOVE]["valueFormatter"].js_code
    assert ">0?'+'" in spark_fmt and "%" not in spark_fmt
    assert "toFixed(2)" in spark_fmt
    assert "%" in defs[_EDGE]["valueFormatter"].js_code


def test_spark_svg_colors_stay_out_of_grid_options() -> None:
    """The sparkline's green/red live in the DataFrame the renderer reads, never in
    gridOptions — so the hex-allowlist and never-centered goldens above still bind on a
    spark-configured grid.
    """
    df = pd.DataFrame({MOVE: [1.5], MOVE_SPARK: [f'<svg><polyline stroke="{theme.GREEN}"/></svg>']})
    dumped = _dumps(
        build_themed_grid_options(df, numeric_cols=[MOVE], spark_col=MOVE, spark_svg_col=MOVE_SPARK)
    )
    assert not _HEX.findall(dumped), "the spark path baked a color into gridOptions"
    assert "center" not in dumped


def test_spark_col_noop_without_the_svg_column_kwarg() -> None:
    df = pd.DataFrame({MOVE: [1.5]})
    options = build_themed_grid_options(df, numeric_cols=[MOVE], spark_col=MOVE)
    assert "cellRenderer" not in _column_defs(options)[MOVE]


_KEY = {
    "League": "NBA",
    "Platform": "Underdog",
    "Market": "PTS",
    "Player": "A",
    "Date": "2026-07-04",
}
_MOVE_CELLS = [MOVE_SPARK, MOVE_SUMMARY, MOVE_TEXT]


def _snapshot(*rows: dict) -> pd.DataFrame:
    """``current_line_movement`` rows on ``_KEY`` unless a row overrides a key, reindexed
    onto the real schema the way the loader does — a hand-copied column list drifts the
    moment a column is added, which is exactly how this fixture went stale once already.
    """
    return pd.DataFrame([{**_KEY, **row} for row in rows]).reindex(columns=LINE_MOVEMENT_COLS)


def test_add_line_movement_attaches_the_fair_move_its_spark_summary_and_phone_text() -> None:
    """``Move`` is the fair line's sortable delta, not the posted line's; ``Move Spark`` the
    grid's SVG, titled with ``Move Summary``; ``Move Text`` the phone card's posted-line
    text. An offer with no movement row — most of a same-day board — degrades to NaN/empty
    rather than crashing the join.
    """
    offers = pd.DataFrame(
        [{**_KEY, "Bet": "Over"}, {**_KEY, "Market": "AST", "Player": "B", "Bet": "Under"}],
        index=[7, 9],
    )
    movement = _snapshot(
        {
            "move": 2.5,
            "n_moves": 2,
            "series": "[21.0, 22.0, 23.5]",
            "n_price_moves": 1,
            "fair_move": 2.1,
            "fair_series": "[21.2, 22.1, 23.3]",
        }
    )
    out = add_line_movement(offers, movement)
    # The Board reads back through this index (detail_stack holds row labels), so the
    # join must not renumber the frame.
    assert out.index.tolist() == [7, 9]
    assert out.loc[7, MOVE] == pytest.approx(2.1)
    summary = "Fair 21.2 → 23.3 (+2.1) · line 21 → 23.5"
    assert out.loc[7, MOVE_SUMMARY] == summary
    assert out.loc[7, MOVE_SPARK].startswith("<svg")
    assert f"<title>{summary}</title>" in out.loc[7, MOVE_SPARK]
    assert out.loc[7, MOVE_TEXT] == "Line `21 → 23.5` ▲"
    assert pd.isna(out.loc[9, MOVE])
    assert out.loc[9, _MOVE_CELLS].tolist() == ["", "", ""]


def test_add_line_movement_held_offer_draws_a_rule_but_says_nothing_on_the_phone() -> None:
    """ "The app never moved this line or its price" is the common case and is itself an
    answer: the grid still draws a flat rule, while the phone card omits its movement line.
    """
    movement = _snapshot(
        {
            "move": 0.0,
            "n_moves": 0,
            "series": "[23.5, 23.5]",
            "n_price_moves": 0,
            "fair_move": 0.0,
            "fair_series": "[23.5, 23.5]",
        }
    )
    out = add_line_movement(pd.DataFrame([{**_KEY, "Bet": "Over"}]), movement)
    assert "<line" in out.loc[0, MOVE_SPARK] and "polyline" not in out.loc[0, MOVE_SPARK]
    assert out.loc[0, MOVE_SUMMARY] == "Held at 23.5"
    assert out.loc[0, MOVE_TEXT] == ""


def test_add_line_movement_price_only_move_draws_a_trace_but_no_phone_text() -> None:
    """A UD NFL TD prop: the multiplier moved, the line never did. ``n_price_moves`` has to
    reach ``movement_svg`` through the join or the cell falls back to the held rule — and
    the phone text stays blank, since it names the posted line only.
    """
    movement = _snapshot(
        {
            "move": 0.0,
            "n_moves": 0,
            "series": "[0.5, 0.5, 0.5]",
            "n_price_moves": 3,
            "fair_move": 0.16,
            "fair_series": "[0.5, 0.58, 0.66]",
        }
    )
    out = add_line_movement(pd.DataFrame([{**_KEY, "Bet": "Over"}]), movement)
    assert out.loc[0, MOVE] == pytest.approx(0.16)
    assert "polyline" in out.loc[0, MOVE_SPARK]
    assert out.loc[0, MOVE_SUMMARY] == "Fair 0.5 → 0.66 (+0.16) · line held at 0.5"
    assert out.loc[0, MOVE_TEXT] == ""


def test_add_line_movement_carries_n_moves_through_to_a_trace() -> None:
    """A line that moved and came back between two resample ticks leaves both series flat,
    so only ``n_moves`` tells it from a held line — it has to reach ``movement_svg`` through
    the join. This pins the wiring, not just the drawing.
    """
    movement = _snapshot(
        {
            "move": 0.0,
            "n_moves": 4,
            "series": "[23.5, 23.5]",
            "n_price_moves": 0,
            "fair_move": 0.0,
            "fair_series": "[23.5, 23.5]",
        }
    )
    out = add_line_movement(pd.DataFrame([{**_KEY, "Bet": "Over"}]), movement)
    assert "polyline" in out.loc[0, MOVE_SPARK]
    assert out.loc[0, MOVE_SUMMARY] == "Fair back at 23.5 · line back at 23.5"


def test_add_line_movement_phone_arrow_follows_the_posted_line_not_the_fair_line() -> None:
    """The fair line folds in the multiplier, so it can run against the posted line — a line
    raised a point while the Over's price swung harder the other way. The phone text names
    the posted line, so its arrow is the posted line's own, whatever ``Move`` says.
    """
    offers = pd.DataFrame([{**_KEY, "Bet": "Over"}, {**_KEY, "Player": "B", "Bet": "Over"}])
    movement = _snapshot(
        {
            "move": 1.0,
            "n_moves": 1,
            "series": "[21.5, 22.5]",
            "n_price_moves": 0,
            "fair_move": -0.3,
            "fair_series": "[22.4, 22.1]",
        },
        {
            "Player": "B",
            "move": -1.0,
            "n_moves": 1,
            "series": "[22.5, 21.5]",
            "n_price_moves": 0,
            "fair_move": 0.3,
            "fair_series": "[22.1, 22.4]",
        },
    )
    out = add_line_movement(offers, movement)
    assert out[MOVE].tolist() == pytest.approx([-0.3, 0.3])
    assert out[MOVE_TEXT].tolist() == ["Line `21.5 → 22.5` ▲", "Line `22.5 → 21.5` ▼"]


def test_add_line_movement_old_schema_snapshot_leaves_every_cell_blank() -> None:
    """A snapshot written before the fair-line columns — on disk until the next prophecize,
    and after a ``sync_from_prod`` — reads back with them blank. Its posted-only numbers
    must not stand in: they would draw every price move as held.
    """
    old = _snapshot({"move": 2.5, "n_moves": 2, "series": "[21.0, 22.0, 23.5]"})
    out = add_line_movement(pd.DataFrame([{**_KEY, "Bet": "Over"}]), old)
    assert pd.isna(out.loc[0, MOVE])
    assert out.loc[0, _MOVE_CELLS].tolist() == ["", "", ""]


def test_add_line_movement_with_no_export_leaves_every_cell_empty() -> None:
    """The export lands later than this column; an absent file reaches the loader as a
    column-stable empty frame and the Board must render with every Move cell blank.
    """
    out = add_line_movement(pd.DataFrame([{**_KEY, "Bet": "Over"}]), _snapshot())
    assert pd.isna(out.loc[0, MOVE])
    assert out.loc[0, _MOVE_CELLS].tolist() == ["", "", ""]


def test_line_movement_loader_reindexes_an_old_snapshot_onto_the_current_schema(tmp_path) -> None:
    """The dashboard reads whatever snapshot is on disk, and the smoke goldens read the real
    one: an old-schema file loads with the fair-line columns present and blank and its own
    columns intact, and an absent file loads column-stable and empty.
    """
    path = tmp_path / "current_line_movement.parquet"
    old_row = {**_KEY, "move": 2.5, "n_moves": 2, "series": "[21.0, 22.0, 23.5]"}
    pd.DataFrame([old_row]).to_parquet(path)
    loaded = _load_current_line_movement_cached(path, path.stat().st_mtime)
    assert loaded.columns.tolist() == LINE_MOVEMENT_COLS
    assert loaded.loc[0, "move"] == 2.5
    assert loaded[["n_price_moves", "fair_move", "fair_series", "changes"]].isna().all().all()
    absent = _load_current_line_movement_cached(tmp_path / "absent.parquet", 0.0)
    assert absent.empty and absent.columns.tolist() == LINE_MOVEMENT_COLS


def test_an_empty_board_joins_an_absent_export(tmp_path) -> None:
    """The Board opens on its picks, so a snapshot with none renders an empty board, and the
    absent export's keys must still join that board's string keys."""
    absent = _load_current_line_movement_cached(tmp_path / "absent.parquet", 0.0)
    out = add_line_movement(pd.DataFrame([{**_KEY, "Bet": "Over"}]).iloc[:0], absent)
    assert out.empty and MOVE in out.columns


def test_arrow_col_noop_without_bet_column() -> None:
    df = pd.DataFrame({"Line": [23.5, 8.5]})
    options = build_themed_grid_options(df, numeric_cols=["Line"], arrow_col="Line")
    defs = _column_defs(options)
    assert "cellRenderer" not in defs["Line"]
    assert "Bet" not in defs


def test_obsidian_skin_frames_the_grid_keeps_gold_as_chrome() -> None:
    """Owner-selected "Obsidian Tablet" table treatment (2026-07-15): the themed grids wear a
    dark-glass slab with a gold hairline frame, engraved small-caps headers, and gold-etched
    rows, injected into AG Grid's own DOM via custom_css (it renders in an iframe, so a
    page-level wrapper div can't reach it). Pin the shape only — the owner browser check is the
    real gate, since custom_css can pass this assertion yet still not render inside the iframe.
    """
    wrap = _OBSIDIAN_CSS[".ag-root-wrapper"]
    assert "linear-gradient" in wrap["background"], "no obsidian slab gradient"
    assert wrap["border"] == "1px solid rgba(201,162,39,0.45)", "no gold frame"
    assert "Cinzel" in _OBSIDIAN_CSS[".ag-header-cell-text"]["font-family"], "header not engraved"
    # Every color is a design token: the slab is surface→background, header ink is the neutral
    # gray token, gold appears only as chrome (frame/rules/hover) — no invented off-token colors.
    assert "#1A1D24" in wrap["background"] and "#0E1117" in wrap["background"]
    assert _OBSIDIAN_CSS[".ag-header-cell-text"]["color"] == theme.GRAY
    # AG Grid v34 paints row-hover through an absolutely-positioned ::before overlay covering a
    # .ag-row-hover{background-color} rule, so hover drives AG Grid's own --ag-row-hover-color
    # variable; the gold rail is a first-cell inset. Gold stays chrome, never a data-cell fill.
    assert wrap["--ag-row-hover-color"] == "rgba(201,162,39,0.09)"
    assert (
        _OBSIDIAN_CSS[".ag-row-hover .ag-cell:first-child"]["box-shadow"] == "inset 3px 0 0 #C9A227"
    )


def test_flag_col_adds_get_row_style_jscode() -> None:
    """Lab Diagnostics' amber rail (P8 Task B4): a row-conditional style needs AG Grid's
    ``getRowStyle`` callback, since the existing ``rowStyle`` dict is static/uniform.
    """
    df = pd.DataFrame({"Market": ["A", "B"], "BSS": [-0.02, 0.03]})
    options = build_themed_grid_options(df, numeric_cols=["BSS"], flag_col="BSS", flag_below=0.0)
    assert hasattr(options["getRowStyle"], "js_code")
    assert theme.ORANGE in options["getRowStyle"].js_code
    assert "boxShadow" in options["getRowStyle"].js_code


def test_flag_col_omitted_by_default() -> None:
    df = pd.DataFrame({"Market": ["A", "B"], "BSS": [-0.02, 0.03]})
    options = build_themed_grid_options(df, numeric_cols=["BSS"])
    assert "getRowStyle" not in options


def test_rail_col_adds_get_row_style_jscode_for_each_mapped_value() -> None:
    """Gate matrix's 3-state rail (P8 Task B5): a categorical string column, unlike
    ``flag_col``'s numeric threshold — needs its own ``getRowStyle`` keyed off a
    precomputed ``rail`` value rather than a live comparison.
    """
    df = pd.DataFrame({"Market": ["A", "B", "C"], "rail": ["amber", "red", "none"]})
    options = build_themed_grid_options(
        df,
        numeric_cols=[],
        rail_col="rail",
        rail_colors={"amber": theme.ORANGE, "red": theme.RED},
    )
    assert hasattr(options["getRowStyle"], "js_code")
    assert theme.ORANGE in options["getRowStyle"].js_code
    assert theme.RED in options["getRowStyle"].js_code
    assert "boxShadow" in options["getRowStyle"].js_code


def test_rail_col_survives_as_row_data_when_also_hidden() -> None:
    """A ``hide``-configured column still rides along in AG Grid's row data (only its own
    visible grid column is suppressed) — ``getRowStyle`` reads ``params.data[rail_col]``
    from that row data, so a caller that both hides ``rail`` (it's not meant to display)
    and uses it as ``rail_col`` must not lose the value the callback depends on. Regression
    for a real P8 Task B5 bug: an earlier ``gate_matrix.render_gate_matrix`` dropped the
    ``rail`` column from the frame entirely before calling ``AgGrid``, so the rail never
    painted despite ``getRowStyle`` being wired correctly — `hide=True` keeps the column
    (and its data) present, unlike dropping it from the DataFrame outright.
    """
    df = pd.DataFrame({"Market": ["A", "B"], "rail": ["amber", "none"]})
    options = build_themed_grid_options(
        df,
        numeric_cols=[],
        hidden_cols=["rail"],
        rail_col="rail",
        rail_colors={"amber": theme.ORANGE},
    )
    defs = _column_defs(options)
    assert defs["rail"]["hide"] is True
    assert hasattr(options["getRowStyle"], "js_code")
    assert theme.ORANGE in options["getRowStyle"].js_code


def test_rail_col_omitted_by_default() -> None:
    df = pd.DataFrame({"Market": ["A", "B"], "rail": ["amber", "none"]})
    options = build_themed_grid_options(df, numeric_cols=[])
    assert "getRowStyle" not in options


def test_glyph_cols_color_pass_fail_glyphs_green_red() -> None:
    """Gate matrix's ●/○ pass/fail glyphs (P8 Task B5) get a boolean-keyed cellStyle —
    green for the pass glyph, red for the fail glyph — never the gold accent, since
    this is a data mark (DESIGN §4a binds gold to decoration/interactive-highlight only).
    """
    df = pd.DataFrame({"g1_pass": ["●", "○"], "g2_pass": ["○", "●"]})
    options = build_themed_grid_options(
        df,
        numeric_cols=[],
        glyph_cols=["g1_pass", "g2_pass"],
        glyph_colors={"●": theme.GREEN, "○": theme.RED},
    )
    defs = _column_defs(options)
    for col in ("g1_pass", "g2_pass"):
        style = _cellstyle_text(defs[col]["cellStyle"])
        assert theme.GREEN in style
        assert theme.RED in style
        assert theme.GOLD not in style
        # R5.d: the glyph is colored TEXT, not a filled cell — a background swatch would
        # hide the ●/○ mark. The token must ride on 'color', never 'backgroundColor'.
        assert "backgroundColor" not in style


def test_glyph_cols_noop_without_kwarg() -> None:
    df = pd.DataFrame({"g1_pass": ["●", "○"]})
    options = build_themed_grid_options(df, numeric_cols=[])
    defs = _column_defs(options)
    assert "cellStyle" not in defs["g1_pass"]


def test_market_display_labels_back_to_market_header() -> None:
    """Market Display carries the slug's prose label but the grid header reads "Market"
    (mockup ``docs/mockups/p8-board.html:104``) — columns.LABELS renames it back, same
    mechanism as Consensus Edge -> Cons Edge and Fit Prob -> Win %.
    """
    assert LABELS["Market Display"] == "Market"
    df = pd.DataFrame({"Market Display": ["Points", "Assists"]}).rename(columns=LABELS)
    options = build_themed_grid_options(df, numeric_cols=[])
    defs = _column_defs(options)
    assert "Market" in defs and "Market Display" not in defs


def test_board_grid_omits_team_opponent_kelly_date() -> None:
    """Board 14->10 (+Move at L1): Team/Opponent/Bet/Kelly/Date must never resurface as
    displayed grid columns — Match/Market/Platform/League already cover what a viewer needs
    (Tonight lens covers the recency Date carried). Mirrors surfaces/board.py's own
    MAIN_COLS + hidden-cols contract without executing the Streamlit script (importing
    board.py runs the whole page against real snapshot data).
    """
    main_cols = [
        "League",
        "Match",
        "Player",
        "Market Display",
        "Line",
        MOVE,
        "Projection",
        "Boost",
        "Fit Prob",
        "EV",
        "Consensus Edge",
        "Platform",
    ]
    df = pd.DataFrame(
        {
            **{c: ["x", "y"] for c in main_cols},
            "Bet": ["Over", "Under"],
            "Market": ["PTS", "AST"],
            MOVE_SPARK: ["<svg/>", ""],
            # Columns that must NOT survive into display_cols even if present upstream.
            "Team": ["NYK", "LVA"],
            "Opponent": ["SAS", "IND"],
            "Kelly": [0.1, 0.2],
            "Date": ["2026-07-04", "2026-07-05"],
        }
    )
    display_cols = [c for c in [*main_cols, "Bet", "Market", MOVE_SPARK] if c in df.columns]
    grid_df = df[display_cols].rename(columns={"Market": "Market Slug"})
    grid_df = grid_df.rename(columns=LABELS)
    options = build_themed_grid_options(
        grid_df,
        numeric_cols=["Line", MOVE, "Boost"],
        arrow_col="Line",
        spark_col=MOVE,
        spark_svg_col=MOVE_SPARK,
        hidden_cols=["Bet", "Market Slug", MOVE_SPARK],
    )
    defs = _column_defs(options)
    for dropped in ("Team", "Opponent", "Kelly", "Date"):
        assert dropped not in defs, f"{dropped} leaked into the Board grid's columnDefs"
    assert "Match" in defs and "Market" in defs
    assert defs[MOVE_SPARK]["hide"] is True and defs[MOVE].get("hide") is None
