"""Themed AG Grid helpers — the one place the stat grids speak the design tokens.

DESIGN.md §4: numbers right-align in tabular (Plex Mono) numerals, never centered;
conditional heatmaps use the diverging chart ramp (red ↔ neutral ↔ blue), never gold.
The Board builds its grid through here so the rules live once and
``tests/golden/test_grid_options.py`` has a single pure target.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
from st_aggrid import AgGrid, GridOptionsBuilder, JsCode

from sportstradamus.dashboard import theme
from sportstradamus.dashboard.narrative import bet_arrow

_MONO = "IBM Plex Mono, monospace"
# Static right-aligned mono style for non-heatmap numeric columns (no JS needed).
_RIGHT_STYLE = {"textAlign": "right", "fontFamily": _MONO}
# Same style as a JS object literal, for the heatmap expression's null / neutral branches.
_RIGHT_EXPR = "{'textAlign':'right','fontFamily':'IBM Plex Mono, monospace'}"
# Append a "%" to a numeric cell for display only — the underlying value stays numeric so
# sorting and the heatmap still see the number (the Board's percent columns are kept x100).
_PERCENT_FORMATTER = JsCode(
    "function(params){return (params.value==null||isNaN(params.value))?'':params.value.toFixed(1)+'%';}"
)
# Same as above but a leading "+" on positives — the edge columns read as signed deltas
# (a +6.0% edge, a -3.5% edge). The plain formatter is for always-positive percents (Win %).
# The second prints a blank as a dash, for an edge that has no number rather than none yet.
_SIGNED_PERCENT_JS = (
    "function(params){if(params.value==null||isNaN(params.value))return '%s';"
    "return (params.value>0?'+':'')+params.value.toFixed(1)+'%%';}"
)
_SIGNED_PERCENT_FORMATTER = JsCode(_SIGNED_PERCENT_JS % "")
_SIGNED_PERCENT_DASH_FORMATTER = JsCode(_SIGNED_PERCENT_JS % "—")
# Fixed 3-decimal display for score columns (e.g. the gate matrix's Brier Skill Score)
# that otherwise render as long floats. The value stays numeric so the grid still sorts.
_FIXED3_FORMATTER = JsCode(
    "function(params){return (params.value==null||isNaN(params.value))?'':params.value.toFixed(3);}"
)
# Signed delta with no unit suffix — the Board's Move column is a fair-line delta in the
# stat's own units (+4.00 points, -0.16 TDs), not a percentage, so the "%" the signed-percent
# formatter appends is wrong. Two decimals because a price-only move on a TD prop shifts the
# fair line by hundredths, which one decimal would print as "+0.0".
_SIGNED_FORMATTER = JsCode(
    "function(params){if(params.value==null||isNaN(params.value))return '';"
    "return (params.value>0?'+':'')+params.value.toFixed(2);}"
)
# A number no model gave reads as a dash, not an empty cell, which would pass for a missing
# read (no model projects a team, matchup or game line); a present value shows as it would
# with no formatter.
_DASH_FORMATTER = JsCode(
    "function(params){return (params.value==null||isNaN(params.value))?'—':String(params.value);}"
)
# Minutes to the start as "2h 05m" or "43m", "Live" once started: columns.format_countdown in
# JS, the cell value kept the number so the column sorts by start.
_COUNTDOWN_FORMATTER = JsCode(
    "function(params){var v=params.value;if(v==null||isNaN(v))return '';if(v<=0)return 'Live';"
    "var h=Math.floor(v/60),m=Math.floor(v%60);"
    "return h?h+'h '+String(m).padStart(2,'0')+'m':m+'m';}"
)

# The Board's columns fit its width at 1440px with little to spare, so its trace is drawn
# narrower than spark_svg's 78px box, which the hover card keeps: the SVG stretches to any width.
_SPARK_WIDTH = 48
# The sparkline cell holds the trace plus a signed delta of up to six characters. The grid fits
# its columns to its width (``autoSizeStrategy``), sharing it out from each header's text, which
# would clip the trace, so this column states its own width and holds it as the flex floor.
_SPARK_COL_WIDTH = 108
# Each Board column at its widest cell or header word, in the grid's own faces at 4px of side
# padding, so all fourteen fit the page at 1440px beside a classic scrollbar. Player takes what
# is left: a player's name and most team lines in full, while a game total's longer label ends in
# an ellipsis and reads in full in the cell's tooltip. Rows stay single-line: AG Grid measures
# wrapped cells before the spark renderer settles.
_BOARD_WIDTHS = {
    "League": 69,
    "Match": 82,
    "Starts": 65,
    "Player": 154,
    "Market": 113,
    "Line": 55,
    "Proj": 53,
    "Boost": 60,
    "Win %": 46,
    "EV": 46,
    "Kelly": 54,
    "App gap": 53,
    "Cons Edge": 53,
}
_BOARD_CSS = {
    ".ag-root": {"--ag-cell-horizontal-padding": "4px"},
    # A sorted column's arrow takes a line of its own; beside the word it broke the word in two.
    ".ag-header-cell-label": {"flex-wrap": "wrap"},
}

# Diverging buckets from theme.DIVERGING_COLORS: strong/mild red below the centre (negative
# edge), mild/strong blue above it. The neutral middle stays unpainted so only genuine
# outliers carry a tint. Each is a step whose text clears WCAG AA (4.5:1): the light text
# token on the two deep steps (6.27 and 5.94), the dark background token on the two light
# ones (6.25 and 7.93). On the steps between ([1] and [7]) neither token reaches 4.2.
_NEG_STRONG, _NEG_MILD = theme.DIVERGING_COLORS[0], theme.DIVERGING_COLORS[2]
_POS_MILD, _POS_STRONG = theme.DIVERGING_COLORS[6], theme.DIVERGING_COLORS[8]
_HEAT_INK = {
    _NEG_STRONG: theme.TEXT,
    _NEG_MILD: theme.BACKGROUND,
    _POS_MILD: theme.BACKGROUND,
    _POS_STRONG: theme.TEXT,
}
# Absolute |edge − centre| thresholds (in the heatmap column's own units — percentage
# points for the by-side panel's ROI) that split the buckets: below MILD stays unpainted,
# MILD..STRONG paints the mild bucket, at/beyond STRONG the saturated one. Absolute, not a
# fraction of the column max — the old fraction scheme painted the whole first screen as soon
# as the column was sorted high to low (the max set the scale, so everything looked extreme).
_HEAT_MILD_EDGE = 4.0
_HEAT_STRONG_EDGE = 10.0

# Obsidian Tablet — the owner-selected table treatment (2026-07-15). The themed grids render as a
# polished dark-glass slab (a surface→background gradient) with a gold hairline frame + corner
# brackets, engraved small-caps headers, gold-etched row separators, and a faint top sheen. It is
# injected into AG Grid's OWN DOM through custom_css because the grid renders in an iframe — a
# page-level wrapper div can't reach inside it, so the frame has to live on .ag-root-wrapper. Every
# color is a design token: the slab is surface/background, gold is chrome only (frame, brackets,
# rules, hover — never a data mark, DESIGN §2/§6), header ink is the neutral gray token.
# The page's fonts do not cross into the iframe, so the sheet loads its own three: Cinzel headers,
# Spectral text, Plex Mono numerals. st-aggrid writes each key below as a rule's selector into
# one sheet, and an @import counts only ahead of every rule, so it leads the first key.
_FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600"
    "&family=IBM+Plex+Mono:wght@400;600&family=Spectral:wght@400;600&display=swap');"
)
_SLAB_GRADIENT = f"linear-gradient(158deg,{theme.SURFACE} 0%,{theme.BACKGROUND} 100%)"
_FRAME_GOLD = "rgba(201,162,39,0.45)"  # 1px tablet frame (the GOLD token in rgba form)
_FRAME_HALO = "rgba(201,162,39,0.12)"  # faint ring just outside the frame
_HEADER_RULE_GOLD = "rgba(201,162,39,0.28)"  # heavier gold rule under the header band
_ETCH_GOLD = "rgba(201,162,39,0.10)"  # hairline gold-etched row separators
_ZEBRA_WASH = "rgba(255,255,255,0.018)"  # even-row lift, a hair above the slab
_ROW_HOVER_GOLD = "rgba(201,162,39,0.09)"  # gold row hover, composited over the slab
# A glowing row (glow_col): gold marks correlation strength (DESIGN §2). The wash sits under the
# hover alpha so hover still reads over it; the halo rides a ::after overlay because
# getRowStyle's inline rail box-shadow would override one on the row itself.
_GLOW_WASH = "rgba(201,162,39,0.05)"
_GLOW_HALO = "rgba(201,162,39,0.30)"
# Four L-shaped corner marks as a multi-stop background: a 12px horizontal + 12px vertical bar
# at each corner. pointer-events:none on the ::after keeps it from swallowing a row click.
_BRACKET_GOLD = "rgba(201,162,39,0.55)"
_CORNER_BRACKETS = ", ".join(
    f"linear-gradient({_BRACKET_GOLD},{_BRACKET_GOLD}) {corner} / {size} no-repeat"
    for corner in ("left top", "right top", "left bottom", "right bottom")
    for size in ("12px 1px", "1px 12px")
)

# AG Grid v34 paints row-hover through an absolutely-positioned ::before overlay that covers any
# .ag-row-hover{background-color} rule, so hover is driven by AG Grid's own --ag-row-hover-color
# variable (set on .ag-root-wrapper) plus a gold first-cell rail; both are painted by AG Grid's
# hover class client-side, so they never trigger a Streamlit rerun.
_OBSIDIAN_CSS = {
    _FONT_IMPORT + " .ag-root-wrapper": {
        "background": _SLAB_GRADIENT,
        "border": "1px solid " + _FRAME_GOLD,
        "border-radius": "4px",
        "box-shadow": "0 0 0 1px " + _FRAME_HALO + ", 0 14px 34px rgba(0,0,0,0.55)",
        "position": "relative",
        "overflow": "hidden",
        "--ag-background-color": "transparent",
        "--ag-header-background-color": "transparent",
        "--ag-odd-row-background-color": "transparent",
        "--ag-row-border-color": _ETCH_GOLD,
        "--ag-row-hover-color": _ROW_HOVER_GOLD,
        # The cell the keyboard is on; the stock blue is the primary button's.
        "--ag-range-selection-border-color": theme.TEXT,
    },
    ".ag-root-wrapper::before": {
        "content": "''",
        "position": "absolute",
        "top": "0",
        "left": "0",
        "right": "0",
        "height": "38%",
        "background": "linear-gradient(180deg,rgba(255,255,255,0.05),transparent)",
        "pointer-events": "none",
    },
    ".ag-root-wrapper::after": {
        "content": "''",
        "position": "absolute",
        "inset": "5px",
        "background": _CORNER_BRACKETS,
        "pointer-events": "none",
    },
    ".ag-header": {
        "background": "transparent",
        "border-bottom": "1px solid " + _HEADER_RULE_GOLD,
    },
    ".ag-header-cell-text": {
        "font-family": "'Cinzel', Georgia, serif",
        "font-weight": "600",
        "letter-spacing": "0.13em",
        "text-transform": "uppercase",
        "color": theme.GRAY,
        "text-shadow": "0 1px 0 rgba(0,0,0,0.7), 0 -1px 0 rgba(255,255,255,0.05)",
    },
    # Manuscript type (DESIGN §2): text cells take the serif body face; numeric cells carry their own
    # inline Plex Mono (set per-column below), which beats this class rule so figures stay tabular.
    # Georgia stands in until the sheet's own import lands, and if it never does.
    ".ag-cell": {"font-family": "'Spectral', Georgia, serif"},
    ".spark svg": {"width": f"{_SPARK_WIDTH}px"},
    ".ag-row-even": {"background-color": _ZEBRA_WASH},
    ".ag-row-hover .ag-cell:first-child": {"box-shadow": "inset 3px 0 0 " + theme.GOLD},
    ".ag-row.row-corr": {"background-color": _GLOW_WASH},
    ".ag-row.row-corr::after": {
        "content": "''",
        "position": "absolute",
        "inset": "0",
        "box-shadow": "inset 0 0 10px " + _GLOW_HALO,
        "pointer-events": "none",
    },
}


def _arrow_cellrenderer() -> JsCode:
    """A class-based AG Grid cellRenderer prefixing the row's ``Bet``-keyed Over/Under arrow
    ahead of the cell's own value.

    Must be a class exposing ``getGui`` (not a plain function): a function renderer that
    returns an SVG string renders it as an *escaped* text node in AG Grid 34 — the ``<svg>``
    shows as literal markup — whereas ``getGui``'s DOM element takes the SVG through
    ``innerHTML``. The cell value is left untouched, so the Line column still sorts
    numerically. ``narrative.bet_arrow`` stays the one source of the SVG strings. A row whose
    ``Market Level`` is "matchup" shows a blank cell: its stored line is the home team's
    handicap, while its label names the side it backs at that side's own line.
    """
    up, down = bet_arrow("Over"), bet_arrow("Under")
    return JsCode(
        "class ArrowCellRenderer{init(p){"
        "this.eGui=document.createElement('span');"
        "this.eGui.innerHTML=p.data['Market Level']==='matchup'?'':("
        "p.data.Bet==='Over'?" + repr(up) + ":" + repr(down) + ")"
        "+(p.value==null?'':p.value);"
        "}getGui(){return this.eGui;}}"
    )


def _spark_cellrenderer(svg_col: str) -> JsCode:
    """A class-based AG Grid cellRenderer drawing the row's finished sparkline SVG from
    ``svg_col`` ahead of the cell's own formatted value.

    Class-based for the same reason as :func:`_arrow_cellrenderer`: a plain-function
    renderer returning an SVG string renders it as an *escaped* text node in AG Grid 34.
    The SVG rides in its own (hidden) row-data column so the cell's *value* stays the
    numeric signed move and the column click-sorts on it. ``components.spark_svg`` stays
    the one source of the geometry — no sparkline is drawn in JavaScript; the skin's
    ``.spark svg`` rule only sets the width it is stretched to.
    """
    return JsCode(
        "class SparkCellRenderer{init(p){"
        "this.eGui=document.createElement('span');"
        "this.eGui.className='spark';"
        "this.eGui.innerHTML=(p.data[" + repr(svg_col) + "]||'')+' '+(p.valueFormatted||'');"
        "}getGui(){return this.eGui;}}"
    )


def _heat_expr(bg: str) -> str:
    return (
        "{'backgroundColor':'"
        + bg
        + "','color':'"
        + _HEAT_INK[bg]
        + "','textAlign':'right','fontFamily':'IBM Plex Mono, monospace'}"
    )


def _heatmap_cellstyle(center: float) -> JsCode:
    """A diverging cellStyle ``JsCode`` over ``params.value``, thresholds baked absolutely.

    Paints only the saturated tails (the outliers DESIGN §4 wants surfaced): a cell within
    ``_HEAT_MILD_EDGE`` of ``center`` stays unpainted, the mild bucket runs out to
    ``_HEAT_STRONG_EDGE``, and beyond that the saturated bucket — so an edge-sorted first
    screen shows a few tinted outliers over a mostly-clean column. ``JsCode`` requires the
    AgGrid call to pass ``allow_unsafe_jscode=True`` — without it st_aggrid drops the function.
    """
    lo2, lo1 = center - _HEAT_STRONG_EDGE, center - _HEAT_MILD_EDGE
    hi1, hi2 = center + _HEAT_MILD_EDGE, center + _HEAT_STRONG_EDGE
    expr = (
        "params.value==null||isNaN(params.value) ? "
        + _RIGHT_EXPR
        + " : params.value <= "
        + repr(lo2)
        + " ? "
        + _heat_expr(_NEG_STRONG)
        + " : params.value <= "
        + repr(lo1)
        + " ? "
        + _heat_expr(_NEG_MILD)
        + " : params.value < "
        + repr(hi1)
        + " ? "
        + _RIGHT_EXPR
        + " : params.value < "
        + repr(hi2)
        + " ? "
        + _heat_expr(_POS_MILD)
        + " : "
        + _heat_expr(_POS_STRONG)
    )
    return JsCode("function(params) { return (" + expr + "); }")


def _numeric_col_kwargs(
    col: str,
    *,
    heatmap_col: str | None,
    heatmap_center: float,
    formatter: JsCode | None,
    arrow_col: str | None,
    has_bet: bool,
    spark_col: str | None,
    spark_svg_col: str | None,
    tip: str | None,
) -> dict:
    """``configure_column`` kwargs for one numeric column: heatmap-or-plain cellStyle, its
    format bucket's ``formatter`` if any, an optional arrow or sparkline cellRenderer, an
    optional tooltip.

    The sparkline column brings its own signed-delta formatter and width rather than taking
    them from the format buckets: a trace plus a "%" suffix is not a combination any caller
    wants, and the fixed-width SVG can't survive header-width column fitting.
    """
    cell_style = _heatmap_cellstyle(heatmap_center) if col == heatmap_col else dict(_RIGHT_STYLE)
    kwargs = {"cellStyle": cell_style}
    if formatter:
        kwargs["valueFormatter"] = formatter
    if col == arrow_col and has_bet:
        kwargs["cellRenderer"] = _arrow_cellrenderer()
    elif col == spark_col and spark_svg_col:
        kwargs["cellRenderer"] = _spark_cellrenderer(spark_svg_col)
        kwargs["valueFormatter"] = _SIGNED_FORMATTER
        kwargs["width"] = kwargs["minWidth"] = _SPARK_COL_WIDTH
    if tip:
        kwargs["headerTooltip"] = tip
    return kwargs


def _get_row_style(flag_col: str, flag_below: float) -> JsCode:
    """A per-row ``getRowStyle`` callback painting the amber rail when ``flag_col`` is low.

    Mirrors ``_OBSIDIAN_CSS``'s row-hover gold rail shape (inset box-shadow), orange and
    row-conditional instead of gold and hover-conditional — AG Grid's ``rowStyle`` is a
    static dict applied to every row, so a data-dependent style needs this callback form.
    """
    return JsCode(
        "function(params){return params.data && params.data["
        + repr(flag_col)
        + "] < "
        + repr(flag_below)
        + " ? {boxShadow: 'inset 3px 0 0 "
        + theme.ORANGE
        + "'} : null;}"
    )


def _count_reclicks(col: str) -> JsCode:
    """An onRowClicked counting a row's clicks in its own data under ``col``.

    A click on the row already selected changes no selection, so the grid would report nothing:
    from the second click on, the row is selected afresh and comes back with a new count.
    """
    clicks = "params.data[" + repr(col) + "]"
    return JsCode(
        "function(params){"
        + clicks
        + "=("
        + clicks
        + "||0)+1;if("
        + clicks
        + ">1){params.node.setSelected(false);params.node.setSelected(true);}}"
    )


def _minutes_until(col: str) -> JsCode:
    """A valueGetter reading a start in epoch milliseconds as minutes from now, so the clock
    runs in the browser and the grid's rows stay the same from one rerun to the next.
    """
    start = "params.data[" + repr(col) + "]"
    return JsCode(
        "function(params){return !params.data||"
        + start
        + "==null?null:("
        + start
        + "-Date.now())/60000;}"
    )


def _get_row_style_for_rail(rail_col: str, rail_colors: Mapping[str, str]) -> JsCode:
    """A per-row ``getRowStyle`` callback painting a rail color keyed off a precomputed
    categorical ``rail_col`` value (e.g. the gate matrix's ``amber``/``red``/``none``).

    Same inset-box-shadow shape as :func:`_get_row_style`, but a value lookup rather
    than a numeric threshold — ``flag_col``'s single-color/single-threshold contract
    doesn't fit a multi-state category, so this is a separate callback rather than a
    ``flag_col`` generalization.
    """
    branches = "".join(
        "params.data[" + repr(rail_col) + "]===" + repr(value) + " ? {boxShadow: "
        "'inset 3px 0 0 " + color + "'} : "
        for value, color in rail_colors.items()
    )
    return JsCode("function(params){return params.data ? " + branches + "null : null;}")


def _glyph_expr(color: str) -> str:
    """Colored-text style for a glyph cell: the glyph itself is tinted, the cell stays
    unfilled. Distinct from :func:`_heat_expr`, which paints the whole cell background —
    a background swatch here would hide the ●/○ mark (DESIGN §4: the glyph is the datum).
    """
    return (
        "{'color':'"
        + color
        + "','fontWeight':600,'textAlign':'right','fontFamily':'IBM Plex Mono, monospace'}"
    )


def _glyph_cellstyle(glyph_colors: Mapping[str, str]) -> JsCode:
    """A ``cellStyle`` ``JsCode`` coloring a cell's own literal glyph value (e.g. ``●``/``○``)
    as tinted text — green pass / red fail — right-aligned mono, never a filled cell.
    """
    branches = "".join(
        "params.value===" + repr(glyph) + " ? " + _glyph_expr(color) + " : "
        for glyph, color in glyph_colors.items()
    )
    return JsCode("function(params) { return (" + branches + _RIGHT_EXPR + "); }")


def _row_style_options(
    flag_col: str | None,
    flag_below: float,
    rail_col: str | None,
    rail_colors: Mapping[str, str] | None,
) -> dict:
    """The ``getRowStyle`` grid-options fragment for whichever rail kind was requested.

    ``flag_col`` (numeric threshold) and ``rail_col`` (categorical lookup) both paint a
    row rail but via different callbacks; a caller passing both gets ``rail_col``'s
    style — checked first, always the winner regardless of kwarg order — rather than
    a silent combination of the two.
    """
    if rail_col is not None:
        return {"getRowStyle": _get_row_style_for_rail(rail_col, rail_colors or {})}
    if flag_col is not None:
        return {"getRowStyle": _get_row_style(flag_col, flag_below)}
    return {}


def _configure_remaining_columns(
    gb: GridOptionsBuilder,
    present: set[str],
    *,
    numeric_cols: Sequence[str],
    glyph_cols: Sequence[str],
    glyph_colors: Mapping[str, str] | None,
    help_map: Mapping[str, str],
    hidden_cols: Sequence[str],
    label_cols: Mapping[str, str],
    col_widths: Mapping[str, int],
) -> None:
    """The passes beyond the numeric styling: glyph cellStyles, the ``label_cols`` text shown in
    a column's place, the wrapping ``col_widths``, header tooltips on columns ``numeric_cols``
    didn't already cover, and ``hide`` on ``hidden_cols``.
    """
    for col in present.intersection(glyph_cols):
        gb.configure_column(col, cellStyle=_glyph_cellstyle(glyph_colors or {}))
    for col in present.intersection(col_widths):
        gb.configure_column(col, width=col_widths[col], wrapText=True, autoHeight=True)
    # A formatter, not a swapped value: the selected row hands back the column's own value,
    # which the caller matches its frame on.
    for col in present.intersection(label_cols):
        gb.configure_column(
            col,
            valueFormatter=JsCode(
                "function(params){return params.data[" + repr(label_cols[col]) + "];}"
            ),
        )
    for col, tip in help_map.items():
        if col not in numeric_cols and col in present:
            gb.configure_column(col, headerTooltip=tip)
    for col in hidden_cols:
        if col in present:
            gb.configure_column(col, hide=True)


def build_themed_grid_options(
    df: pd.DataFrame,
    *,
    numeric_cols: Sequence[str],
    heatmap_col: str | None = None,
    heatmap_center: float = 0.0,
    header_help: Mapping[str, str] | None = None,
    selection_mode: str = "single",
    percent_cols: Sequence[str] = (),
    signed_percent_cols: Sequence[str] = (),
    decimal_cols: Sequence[str] = (),
    dash_cols: Sequence[str] = (),
    countdown_cols: Sequence[str] = (),
    arrow_col: str | None = None,
    spark_col: str | None = None,
    spark_svg_col: str | None = None,
    hidden_cols: Sequence[str] = (),
    label_cols: Mapping[str, str] | None = None,
    col_widths: Mapping[str, int] | None = None,
    flag_col: str | None = None,
    flag_below: float = 0.0,
    rail_col: str | None = None,
    rail_colors: Mapping[str, str] | None = None,
    glow_col: str | None = None,
    click_count_col: str | None = None,
    glyph_cols: Sequence[str] = (),
    glyph_colors: Mapping[str, str] | None = None,
) -> dict:
    """Token-themed ``gridOptions``: right-aligned mono numerals, an optional diverging
    heatmap on ``heatmap_col``, per-column header tooltips, and a "%" display suffix on
    ``percent_cols`` (kept numeric underneath). ``signed_percent_cols`` is the same suffix
    with a leading "+" on positives, for signed deltas like the edge columns.
    ``decimal_cols`` renders at a fixed 3 decimals (e.g. a Brier Skill Score), value kept
    numeric so sorting is unaffected; ``dash_cols`` prints a blank cell as "—";
    ``countdown_cols`` holds a start in epoch milliseconds and reads the time left on the
    browser's clock as "2h 05m", "Live" once started. A column in
    several format buckets takes the first of signed percent, percent, decimal, countdown and
    dash, but a signed percent column that is also a dash column keeps its format and prints
    its blank as "—".
    Pure — no Streamlit call.

    ``arrow_col`` prefixes that column's cells with the row's Over/Under arrow, keyed
    off a ``Bet`` column in the row data. ``spark_col`` does the same with a sparkline,
    reading the finished SVG from the (normally hidden) ``spark_svg_col`` so the cell's
    own value stays the number the column sorts on. ``hidden_cols`` stays in the row data (so
    selection callbacks and JS renderers can still read it) without rendering as its
    own grid column — e.g. ``Bet`` for the arrow renderer, or a logic-only slug column
    that a display column already covers. ``flag_col`` paints an amber left-rail on any
    row whose value in that column is below ``flag_below`` (e.g. a negative Brier Skill
    Score) via AG Grid's ``getRowStyle``. ``rail_col``/``rail_colors`` is the categorical
    sibling of ``flag_col`` — a precomputed string column (e.g. ``amber``/``red``/``none``)
    mapped straight to a rail color, for cases a single numeric threshold can't express.
    Only one of ``flag_col``/``rail_col`` should be passed per call — both set
    ``getRowStyle`` and ``rail_col`` always wins if both are given, regardless of
    kwarg order (a fixed precedence, not "last kwarg wins"). ``glow_col`` names a boolean
    column whose true rows wear the ``row-corr`` class, a faint gold glow beside whichever rail
    paints. ``click_count_col`` names the key a selected row carries its click count under (absent
    before the first), so a caller can tell a second click on one row from a rerun.
    ``glyph_cols``/``glyph_colors`` color cells by their own literal value (e.g. a
    ●/○ pass/fail glyph) rather than by a numeric heatmap. ``label_cols`` maps a column to
    the (normally hidden) column whose text the cell shows in its place, the column's own
    value kept for sorting and for the selected row. ``col_widths`` gives each named column a
    width, shared out in proportion when the grid fits its columns, and runs text past it onto
    more lines.
    """
    help_map = dict(header_help or {})
    # Later buckets win, so the order is the precedence reversed.
    formatters = {
        **dict.fromkeys(dash_cols, _DASH_FORMATTER),
        **dict.fromkeys(countdown_cols, _COUNTDOWN_FORMATTER),
        **dict.fromkeys(decimal_cols, _FIXED3_FORMATTER),
        **dict.fromkeys(percent_cols, _PERCENT_FORMATTER),
        **dict.fromkeys(signed_percent_cols, _SIGNED_PERCENT_FORMATTER),
        **dict.fromkeys(
            set(signed_percent_cols).intersection(dash_cols), _SIGNED_PERCENT_DASH_FORMATTER
        ),
    }
    present = set(df.columns)
    has_bet = "Bet" in present
    gb = GridOptionsBuilder.from_dataframe(df)
    if arrow_col:
        gb.configure_default_column(
            wrapHeaderText=True,
            autoHeaderHeight=True,
            suppressHeaderFilterButton=True,
        )
        for col in present.intersection(_BOARD_WIDTHS):
            width = _BOARD_WIDTHS[col]
            gb.configure_column(
                col, width=width, minWidth=width, tooltipField=(label_cols or {}).get(col, col)
            )
    for col in present.intersection(countdown_cols):
        gb.configure_column(col, valueGetter=_minutes_until(col), tooltipField=None)
    gb.configure_selection(selection_mode=selection_mode, use_checkbox=False)
    # enableBrowserTooltips renders the header tooltips as native browser titles (reliable;
    # AG Grid's own tooltip component otherwise needs extra wiring and a long show delay).
    grid_opts = {
        "rowStyle": {"cursor": "pointer"},
        "enableBrowserTooltips": True,
        "autoSizeStrategy": {"type": "fitGridWidth"},
    }
    grid_opts.update(_row_style_options(flag_col, flag_below, rail_col, rail_colors))
    if glow_col is not None:
        grid_opts["rowClassRules"] = {
            "row-corr": JsCode(
                "function(params){return Boolean(params.data && params.data["
                + repr(glow_col)
                + "]);}"
            )
        }
    if click_count_col is not None:
        grid_opts["onRowClicked"] = _count_reclicks(click_count_col)
    gb.configure_grid_options(**grid_opts)
    for col in numeric_cols:
        if col not in present:
            continue
        kwargs = _numeric_col_kwargs(
            col,
            heatmap_col=heatmap_col,
            heatmap_center=heatmap_center,
            formatter=formatters.get(col),
            arrow_col=arrow_col,
            has_bet=has_bet,
            spark_col=spark_col,
            spark_svg_col=spark_svg_col,
            tip=help_map.get(col),
        )
        gb.configure_column(col, **kwargs)
    _configure_remaining_columns(
        gb,
        present,
        numeric_cols=numeric_cols,
        glyph_cols=glyph_cols,
        glyph_colors=glyph_colors,
        help_map=help_map,
        hidden_cols=hidden_cols,
        label_cols=label_cols or {},
        col_widths=col_widths or {},
    )
    return gb.build()


def render_themed_grid(
    df: pd.DataFrame,
    *,
    numeric_cols: Sequence[str],
    heatmap_col: str | None = None,
    heatmap_center: float = 0.0,
    header_help: Mapping[str, str] | None = None,
    selection_mode: str = "single",
    percent_cols: Sequence[str] = (),
    signed_percent_cols: Sequence[str] = (),
    decimal_cols: Sequence[str] = (),
    dash_cols: Sequence[str] = (),
    countdown_cols: Sequence[str] = (),
    arrow_col: str | None = None,
    spark_col: str | None = None,
    spark_svg_col: str | None = None,
    hidden_cols: Sequence[str] = (),
    label_cols: Mapping[str, str] | None = None,
    col_widths: Mapping[str, int] | None = None,
    flag_col: str | None = None,
    flag_below: float = 0.0,
    rail_col: str | None = None,
    rail_colors: Mapping[str, str] | None = None,
    glow_col: str | None = None,
    click_count_col: str | None = None,
    glyph_cols: Sequence[str] = (),
    glyph_colors: Mapping[str, str] | None = None,
    height: int = 720,
    key: str | None = None,
) -> list[dict]:
    """Render the themed grid; return the selected rows as dicts (empty when none).

    ``key`` disambiguates multiple grids rendered on one page. The grid wears the Obsidian
    tablet skin (``_OBSIDIAN_CSS``); row hover is a client-side gold rail that never reruns.
    """
    options = build_themed_grid_options(
        df,
        numeric_cols=numeric_cols,
        heatmap_col=heatmap_col,
        heatmap_center=heatmap_center,
        header_help=header_help,
        selection_mode=selection_mode,
        percent_cols=percent_cols,
        signed_percent_cols=signed_percent_cols,
        decimal_cols=decimal_cols,
        dash_cols=dash_cols,
        countdown_cols=countdown_cols,
        arrow_col=arrow_col,
        spark_col=spark_col,
        spark_svg_col=spark_svg_col,
        hidden_cols=hidden_cols,
        label_cols=label_cols,
        col_widths=col_widths,
        flag_col=flag_col,
        flag_below=flag_below,
        rail_col=rail_col,
        rail_colors=rail_colors,
        glow_col=glow_col,
        click_count_col=click_count_col,
        glyph_cols=glyph_cols,
        glyph_colors=glyph_colors,
    )
    grid = AgGrid(
        df,
        gridOptions=options,
        # A row click is all the page reads back: a sort or a filter stays in the browser.
        update_on=["selectionChanged"],
        allow_unsafe_jscode=True,
        custom_css=_OBSIDIAN_CSS | (_BOARD_CSS if arrow_col else {}),
        height=height,
        width="stretch",
        key=key,
    )
    selected = grid.selected_rows
    return [] if selected is None else selected.to_dict("records")
