"""The dashboard's AG Grid tables and the columns joined onto them.

``grid_options`` aligns numbers right and never centers, scales its heatmap on absolute
thresholds (not a fraction of the column max), renders the Board's arrow as a cell renderer
(an HTML string renders as escaped markup in AG Grid 34, the P8 Board arrow bug), keeps the
Board to its condensed columns, and lights a glowing row by class beside the rail's style.
``add_line_movement`` joins the fair line's move, spark and phone text, and blanks every cell on
a snapshot from before those columns. The gate matrix pins a one-gate-short cell above
two-fail ones and keeps ``rail`` in the row data ``getRowStyle`` reads (a dropped ``rail`` once
left every row unpainted). Market labels read the league's own name, Underdog's renames
included. ``build_line_movement`` reads an offer's polls off the archive's ladder: the main line
is the rung priced nearest even, a price-only move registers in the fair line, and a missing
model std falls back to the CV spread rather than NaN.
"""

from __future__ import annotations

import datetime
import json
import re
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from scipy.stats import norm

from sportstradamus.dashboard import theme
from sportstradamus.dashboard.columns import (
    CONSENSUS_EDGE,
    LABELS,
    MOVE,
    MOVE_SPARK,
    MOVE_SUMMARY,
    MOVE_TEXT,
    add_line_movement,
)
from sportstradamus.dashboard.components.gate_matrix import (
    GATE_COLS,
    gate_matrix_frame,
    render_gate_matrix,
)
from sportstradamus.dashboard.components.grid import (
    build_themed_grid_options,
    render_themed_grid,
)
from sportstradamus.helpers import market_display_name, stat_meta
from sportstradamus.helpers.archive import cell_market
from sportstradamus.helpers.distributions import resolve_std
from sportstradamus.helpers.io import LINE_MOVEMENT_COLS
from sportstradamus.leg_schema import build_leg, leg_label
from sportstradamus.prediction import cli as prediction_cli
from sportstradamus.prediction.line_movement import build_line_movement
from tests.golden.test_design_tokens import _contrast, _rgb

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


def test_heatmap_thresholds_are_absolute_not_fraction_of_max() -> None:
    options = build_themed_grid_options(
        _GRID_DF, numeric_cols=_NUMERIC, heatmap_col=_EDGE, heatmap_center=0.0
    )
    js = _column_defs(options)[_EDGE]["cellStyle"].js_code
    # Bucket boundaries are the fixed mild and strong edges, 4 and 10 points either side of
    # the centre, baked absolutely, independent of the column's own max — so an edge-sorted
    # first screen no longer paints solid (the old fraction-of-column-max bug, where the max
    # set the scale and everything looked extreme).
    for edge in ("<= -10.0", "<= -4.0", "< 4.0", "< 10.0"):
        assert f"params.value {edge} ?" in js


# WCAG AA for text under 24px.
_AA_TEXT = 4.5


def test_every_heat_fill_carries_text_that_clears_aa() -> None:
    """The light text token sat on all four fills at 1.96 to 4.15:1. A light fill takes the
    dark token and a deep one the light, each fill a step of the diverging ramp."""
    options = build_themed_grid_options(_GRID_DF, numeric_cols=_NUMERIC, heatmap_col=_EDGE)
    js = _column_defs(options)[_EDGE]["cellStyle"].js_code
    painted = re.findall(r"'backgroundColor':'(#\w{6})','color':'(#\w{6})'", js)
    assert len(painted) == len(set(painted)) == 4
    for fill, ink in painted:
        assert fill in theme.DIVERGING_COLORS and ink in (theme.TEXT, theme.BACKGROUND)
        assert _contrast(_rgb(ink), _rgb(fill)) >= _AA_TEXT, (fill, ink)


def test_glow_col_adds_the_row_class_beside_the_rail() -> None:
    """A glowing row wears the ``row-corr`` class the skin paints, and the rail's
    ``getRowStyle`` still paints: an inline style would override the glow's or the rail's."""
    df = pd.DataFrame({"Player": ["A", "B"], "Rail": ["yes", "no"], "Glow": [True, False]})
    with patch("sportstradamus.dashboard.components.grid.AgGrid") as ag_grid:
        render_themed_grid(
            df, numeric_cols=[], rail_col="Rail", rail_colors={"yes": "#1F9D55"}, glow_col="Glow"
        )
    drawn = ag_grid.call_args.kwargs
    assert "'Glow'" in drawn["gridOptions"]["rowClassRules"]["row-corr"].js_code
    assert "'Rail'" in drawn["gridOptions"]["getRowStyle"].js_code
    assert ".ag-row.row-corr" in drawn["custom_css"]


def test_the_grids_own_stylesheet_loads_its_three_faces() -> None:
    """The grid draws in an iframe the page's fonts do not reach, so its headers, text cells
    and numerals fell back to the system's faces. st-aggrid writes each key as a rule's selector into one sheet, and
    an ``@import`` counts only ahead of every rule, so it leads the first key."""
    with patch("sportstradamus.dashboard.components.grid.AgGrid") as ag_grid:
        render_themed_grid(_GRID_DF, numeric_cols=_NUMERIC)
    sheet = "\n".join(
        selector + " {" + "".join(f"{k}: {v};" for k, v in rules.items()) + "}"
        for selector, rules in ag_grid.call_args.kwargs["custom_css"].items()
    )
    assert sheet.startswith(
        "@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600"
        "&family=IBM+Plex+Mono:wght@400;600&family=Spectral:wght@400;600&display=swap');"
        " .ag-root-wrapper {"
    )
    assert ".ag-cell {font-family: 'Spectral', Georgia, serif;}" in sheet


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
    assert out.loc[7, MOVE_TEXT] == "21 → 23.5 ▲"
    assert pd.isna(out.loc[9, MOVE])
    assert out.loc[9, _MOVE_CELLS].tolist() == ["", "", ""]


def test_add_line_movement_old_schema_snapshot_leaves_every_cell_blank() -> None:
    """A snapshot written before the fair-line columns — on disk until the next prophecize,
    and after a ``sync_from_prod`` — reads back with them blank. Its posted-only numbers
    must not stand in: they would draw every price move as held.
    """
    old = _snapshot({"move": 2.5, "n_moves": 2, "series": "[21.0, 22.0, 23.5]"})
    out = add_line_movement(pd.DataFrame([{**_KEY, "Bet": "Over"}]), old)
    assert pd.isna(out.loc[0, MOVE])
    assert out.loc[0, _MOVE_CELLS].tolist() == ["", "", ""]


def test_board_grid_omits_team_opponent_kelly_date() -> None:
    """Board 14->10 (+Move at L1): Team/Opponent/Bet/Kelly/Date must never resurface as
    displayed grid columns — Match/Market/Platform/League already cover what a viewer needs
    (Tonight lens covers the recency Date carried); the fit's median wears the Projection
    header, and Offer Row rides hidden. Mirrors surfaces/board.py's own MAIN_COLS +
    hidden-cols contract without executing the Streamlit script (importing board.py runs the
    whole page against real snapshot data).
    """
    main_cols = [
        "League",
        "Match",
        "Player",
        "Market Display",
        "Line",
        MOVE,
        "Fit Median",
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
    display_cols = [c for c in [*main_cols, "Bet", MOVE_SPARK] if c in df.columns]
    grid_df = df[display_cols].assign(**{"Offer Row": df.index}).rename(columns=LABELS)
    options = build_themed_grid_options(
        grid_df,
        numeric_cols=["Line", MOVE, "Proj", "Boost"],
        arrow_col="Line",
        spark_col=MOVE,
        spark_svg_col=MOVE_SPARK,
        hidden_cols=["Bet", MOVE_SPARK, "Offer Row"],
    )
    defs = _column_defs(options)
    for dropped in ("Team", "Opponent", "Kelly", "Date", "Fit Median"):
        assert dropped not in defs, f"{dropped} leaked into the Board grid's columnDefs"
    assert "Match" in defs and "Market" in defs and "Proj" in defs
    assert defs[MOVE_SPARK]["hide"] is True and defs[MOVE].get("hide") is None
    assert defs["Offer Row"]["hide"] is True


def _cell(market: str, fails: set[str], bss: float) -> dict:
    row = {"league": "NBA", "market": market, "brier_skill_score": bss}
    for col in GATE_COLS:
        row[col] = col not in fails
    return row


def _stats_every_failcount() -> pd.DataFrame:
    # One cell per fail-count 0..6, plus two extra n_fails==2 cells (different original
    # row order + different BSS) to exercise the within-tier BSS tiebreak and stability.
    rows = [
        _cell("ZERO", set(), 0.10),
        _cell("ONE", {"g3_pass"}, 0.05),
        _cell("TWO_A", {"g1_pass", "g2_pass"}, 0.02),
        _cell("TWO_B", {"g4_pass", "g5_pass"}, 0.02),
        _cell("THREE", {"g1_pass", "g2_pass", "g3_pass"}, -0.01),
        _cell("FOUR", {"g1_pass", "g2_pass", "g3_pass", "g4_pass"}, -0.02),
        _cell("FIVE", {"g1_pass", "g2_pass", "g3_pass", "g4_pass", "g5_pass"}, -0.03),
        _cell("SIX", set(GATE_COLS), -0.04),
    ]
    return pd.DataFrame(rows)


def test_one_gate_short_pinned_above_two_fail():
    out = gate_matrix_frame(_stats_every_failcount()).reset_index(drop=True)
    one_fail_pos = out.index[out["market"] == "ONE"][0]
    two_plus_pos = out.index[out["n_fails"] >= 2]
    assert out.loc[one_fail_pos, "n_fails"] == 1
    assert len(two_plus_pos) == 6  # TWO_A, TWO_B, THREE, FOUR, FIVE, SIX
    # Every n_fails==1 row must sort strictly above every n_fails>=2 row.
    assert one_fail_pos < two_plus_pos.min()


def test_render_gate_matrix_keeps_rail_in_row_data_as_hidden_column():
    """Regression: an earlier ``render_gate_matrix`` selected columns for display
    without including ``rail``, so ``getRowStyle`` (which reads ``params.data.rail``)
    always saw ``undefined`` and no row ever painted — despite ``rail_col="rail"``
    being passed correctly. ``rail`` must ride along in the frame AgGrid renders,
    hidden via ``hidden_cols`` rather than dropped from the DataFrame outright.
    """
    matrix = gate_matrix_frame(_stats_every_failcount())
    with patch("sportstradamus.dashboard.components.gate_matrix.render_themed_grid") as mock_render:
        render_gate_matrix(matrix)
    displayed_df = mock_render.call_args.args[0]
    kwargs = mock_render.call_args.kwargs
    assert "rail" in displayed_df.columns, "rail dropped from the frame AgGrid renders"
    assert kwargs.get("rail_col") == "rail"
    assert "rail" in kwargs.get("hidden_cols", ()), "rail must be hidden, not absent"
    gates = [f"G{n}" for n in range(1, len(GATE_COLS) + 1)]
    assert gates == list(kwargs.get("glyph_cols", ()))
    for col in gates:
        assert set(displayed_df[col].unique()) <= {"●", "○"}, f"{col} not glyph-mapped"
    assert "BSS" in kwargs.get("decimal_cols", ()), (
        "Brier Skill Score must render at 3 dp (R5.e), not as a long float"
    )


def test_every_stat_meta_cell_has_a_display_mapping():
    for league, markets in stat_meta.items():
        for market in markets:
            display = market_display_name(league, market)
            assert display != market, f"{league}/{market} has no display mapping"


def test_leg_label_renders_display_name():
    leg = build_leg(
        {
            "Player": "Luka Doncic",
            "Team": "LAL",
            "Market": "PTS",
            "Stat": "PTS",
            "Bet": "Over",
            "Line": 26.5,
            "League": "NBA",
            "Game": "LAL/GSW",
            "Date": "2026-07-03",
            "Platform": "Underdog",
            "Win Prob": 0.623,
        }
    )
    label = leg_label(leg)
    assert "Points" in label
    assert "PTS" not in label


@pytest.mark.parametrize(
    ("league", "platform", "label", "cell"),
    [
        ("NHL", "Underdog", "Shots on Goal", "shots"),
        ("NHL", "Underdog", "Faceoffs Won", "faceOffWins"),
        ("NHL", "Sleeper", "faceoffs_won", "faceOffWins"),
        # Underdog renamed these four on 2026-09-29; "Strikeouts" kept its label.
        ("MLB", "Underdog", "Pitching Outs Recorded", "pitching outs"),
        ("MLB", "Underdog", "Pitcher Hits Allowed", "hits allowed"),
        ("MLB", "Underdog", "Pitcher Walks Allowed", "walks allowed"),
        ("MLB", "Underdog", "Pitcher Earned Runs Allowed", "runs allowed"),
    ],
)
def test_app_label_reaches_its_cell(league, platform, label, cell):
    assert cell_market(league, platform, label) == cell


_BASE = pd.Timestamp("2026-09-05 08:00:00")


_lm_KEY = {
    "league": "NFL",
    "market": "receptions",
    "game_date": datetime.date(2026, 9, 13),
    "entity": "Travis Etienne",
    "book": "Underdog",
}


_SIGMA = 1.9


def _offers(**overrides) -> pd.DataFrame:
    row = {
        "League": "NFL",
        "Platform": "Underdog",
        "Market": "receptions",
        "Player": "Travis Etienne",
        "Date": "2026-09-13",
        "Line": 3.5,
        "Projection": 3.8,
        "Projection STD": _SIGMA,
        "CV": 0.5,
    }
    row.update(overrides)
    # The league's own key, which the ladder is filed under: for most markets, the
    # board's name too.
    row.setdefault("Stat", row["Market"])
    return pd.DataFrame([row])


def _ladder(*polls, **overrides) -> pd.DataFrame:
    """Rows for ``(minutes after _BASE, [(line, p_over), ...])`` polls, rungs a second apart."""
    key = {**_lm_KEY, **overrides}
    return pd.DataFrame(
        [
            {
                **key,
                "observed_at": _BASE + pd.Timedelta(minutes=minutes, seconds=i),
                "line": line,
                "p_over": p_over,
            }
            for minutes, rungs in polls
            for i, (line, p_over) in enumerate(rungs)
        ]
    )


def _observations(lines, offsets_minutes, **overrides) -> pd.DataFrame:
    """Single-rung polls at even money, the Underdog shape: the fair line is the posted one."""
    return _ladder(
        *[(minutes, [(line, 0.5)]) for line, minutes in zip(lines, offsets_minutes, strict=True)],
        **overrides,
    )


def test_open_close_and_move_are_the_endpoints():
    movement = build_line_movement(_observations([3.5, 4.5, 4.0], [0, 60, 120]), _offers())

    assert list(movement.columns) == LINE_MOVEMENT_COLS
    assert len(movement) == 1
    row = movement.iloc[0]
    assert row["open_line"] == 3.5
    assert row["close_line"] == 4.0
    assert row["move"] == 0.5
    assert row["first_seen"] == _BASE
    assert row["last_seen"] == _BASE + pd.Timedelta(minutes=120)

    series = json.loads(row["series"])
    assert series[0] == row["open_line"]
    assert series[-1] == row["close_line"]


def _nhl_assists() -> tuple[pd.DataFrame, pd.DataFrame]:
    """An NHL board row and its ladder: the board says ``AST``, the archive ``assists``."""
    offers = _offers(League="NHL", Market="AST", Stat="assists", Player="Connor McDavid")
    ladder = _observations(
        [0.5, 1.5], [0, 60], league="NHL", market="assists", entity="Connor McDavid"
    )
    return offers, ladder


def test_snapshot_asks_the_archive_under_the_leagues_key(monkeypatch):
    offers, ladder = _nhl_assists()
    asked = []

    def histories(keys, *, books, since):
        asked.append(keys)
        return ladder.merge(keys, on=["league", "entity", "market"])

    monkeypatch.setattr(
        prediction_cli, "archive", SimpleNamespace(get_book_line_histories=histories)
    )
    monkeypatch.setattr(prediction_cli, "write_line_movement", lambda movement: None)

    movement = prediction_cli.snapshot_line_movement(offers)

    assert asked[0].to_dict("records") == [
        {"league": "NHL", "entity": "Connor McDavid", "market": "assists"}
    ]
    assert movement["Market"].tolist() == ["AST"]


def test_main_line_is_the_rung_priced_nearest_even_not_the_lowest():
    # Sleeper posts cheap rungs either side of even money; add_dfs archives the balanced
    # one on the same rule, so its quote and this trend follow the same line.
    ladder = _ladder((0, [(0.5, 0.72), (1.5, 0.48), (2.5, 0.20)]), book="Sleeper")
    row = build_line_movement(ladder, _offers(Platform="Sleeper")).iloc[0]

    assert row["open_line"] == 1.5
    # Interpolated to even money against the 0.5 rung: 1.5 - 0.02 / 0.24.
    assert json.loads(row["fair_series"]) == [1.42]


def test_price_only_move_registers_in_the_fair_line():
    # Underdog reprices a touchdown prop by its multiplier and never moves the 0.5 line.
    sigma = 0.62
    ladder = _ladder((0, [(0.5, 0.5)]), (60, [(0.5, 0.6)]), market="tds")
    row = build_line_movement(ladder, _offers(Market="tds", **{"Projection STD": sigma})).iloc[0]

    assert row["n_moves"] == 0
    assert row["n_price_moves"] == 1
    assert row["fair_move"] == round(sigma * norm.ppf(0.6), 2)
    assert json.loads(row["series"]) == [0.5, 0.5]


def test_resolve_std_falls_back_when_projection_std_missing():
    # Model std present and positive → used as-is.
    assert resolve_std(2.0, 9.5, 0.55) == 2.0
    # NaN Projection STD (book-fallback offers carry none) → CV-implied spread, NOT NaN.
    # Regression: the old `Projection STD or ev*0.3` returned NaN because NaN is truthy.
    assert resolve_std(float("nan"), 9.5, 0.55) == pytest.approx(9.5 * 0.55)
    # Non-positive std also falls back to the CV spread.
    assert resolve_std(0.0, 9.5, 0.55) == pytest.approx(9.5 * 0.55)
    # CV also missing → last-resort 0.3 fraction of the mean.
    assert resolve_std(float("nan"), 10.0, float("nan")) == pytest.approx(3.0)
