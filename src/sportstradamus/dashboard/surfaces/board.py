"""Today's scored offers from the latest `prophecize` run."""

import pandas as pd
import streamlit as st

from sportstradamus.dashboard import columns, theme
from sportstradamus.dashboard.components.constellation_slate import MIN_EDGE_RHO
from sportstradamus.dashboard.components.deep_dive import init_detail_state, show_detail
from sportstradamus.dashboard.components.grid import render_themed_grid
from sportstradamus.dashboard.components.hero import empty_mark, page_hero, section
from sportstradamus.dashboard.components.offer_cards import render_offer_cards
from sportstradamus.dashboard.components.scars import LINES_LANE, coming_scar
from sportstradamus.dashboard.components.slip_builder import render_simple_builder
from sportstradamus.dashboard.components.slip_state import (
    EDIT_ID,
    LEGS,
    PLATFORM,
    add_to_simple_slip,
    holds_other_app,
    notify,
    platform_toggle,
)
from sportstradamus.dashboard.data import (
    format_ts,
    load_current_line_movement,
    load_current_meta,
    load_current_offers,
    load_pair_modifiers,
    load_pair_rho,
    load_user_slips,
    sport_filtered,
)
from sportstradamus.dashboard.legs import offer_subject
from sportstradamus.dashboard.lenses import price_board, unlocked
from sportstradamus.dashboard.viewport import is_mobile
from sportstradamus.helpers import market_display_name
from sportstradamus.helpers.config import OWNER_ZONE
from sportstradamus.prediction.team_legs import is_line
from sportstradamus.strategies.slip_engine import slip_correlation

meta = load_current_meta()
generated = format_ts(meta.get("generated_at", "no run on record"))
page_hero("THE BOARD", generated)

mobile = is_mobile()
snapshot = load_current_offers()
offers = sport_filtered(snapshot)

if offers.empty:
    empty_mark("No offers yet")
    st.stop()

MAIN_COLS = [
    "League",
    "Match",
    columns.STARTS,
    "Player",
    "Market Display",
    "Line",
    columns.MOVE,
    "Fit Median",
    "Boost",
    "Fit Prob",
    "EV",
    "Kelly",
    "App gap",
    columns.CONSENSUS_EDGE,
    "Platform",
]

# Each range slider's column and the format its handles read in.
RANGE_COLS = {"Fit Prob": "percent", "EV": "%.3f"}

# A range filter's slider divides its span into this many steps.
RANGE_SLIDER_STEPS = 100

# A team or game line's chip names its level, or a team's "Points" would share a player's chip.
LEVEL_PREFIX = {"team": "Team ", "game": "Game "}

# Sort by: each key's column and whether it runs ascending (the soonest start first).
SORTS = {
    "EV": ("EV", False),
    "Win %": ("Fit Prob", False),
    "Kelly": ("Kelly", False),
    "Starts": (columns.STARTS, True),
}

# The sort, the search and each filter as the Board last left them, by widget key, opening on
# these. Streamlit drops a widget's value when another page opens, whatever its key, so the
# page hands each widget its kept one before drawing it, as lab_filters does for the Lab's.
# The two range sliders are not kept: their ends are the rows' own, which every other filter
# moves.
_KEPT = "board_filters"
_OPENS_ON = {
    "board_sort": "EV",
    "board_search": "",
    "board_today": True,
    "board_alts": False,
    "board_corr": False,
    "board_level": "All",
    "board_side": "All",
    "board_leagues": [],
    "board_markets": [],
}
kept = st.session_state.setdefault(_KEPT, {})
for widget, opening in _OPENS_ON.items():
    st.session_state[widget] = kept[widget] = st.session_state.get(
        widget, kept.get(widget, opening)
    )

platform_col, sort_col, search_col = st.columns([1, 1.4, 2])
with platform_col:
    platform = platform_toggle(offers["Platform"].dropna().unique(), "board_platform")
other_platform = holds_other_app(platform)
sort_key = sort_col.segmented_control(
    "Sort by",
    list(SORTS),
    required=True,
    key="board_sort",
    label_visibility="collapsed",
)
query = search_col.text_input(
    "Search", placeholder="Player or team", key="board_search", label_visibility="collapsed"
)
offers = price_board(offers.loc[offers["Platform"].eq(platform)])
offers = columns.add_minutes_to_start(columns.add_consensus_edge(offers))
legs = st.session_state[LEGS]

if other_platform:
    st.info(f"Slip is on {st.session_state[PLATFORM]}. Clear it to add {platform} legs.")
filter_host = st.expander("Filters")
with filter_host:
    today_col, alt_col, corr_col = st.columns(3)
    today_only = today_col.toggle("Today only", key="board_today")
    show_alts = alt_col.toggle("Show alt lines", key="board_alts")
    corr_only = corr_col.toggle("Correlated with slip only", key="board_corr", disabled=not legs)
    level_col, side_col = st.columns(2)
    level = level_col.segmented_control(
        "Lines",
        ["All", "Players", "Teams"],
        required=True,
        key="board_level",
        wrap=True,
    )
    side = side_col.segmented_control(
        "Side",
        ["All", "Over", "Under"],
        required=True,
        key="board_side",
        wrap=True,
    )
    league_col, market_col = st.columns(2)
    with league_col:
        leagues = sorted(offers["League"].dropna().unique())
        selected_leagues = st.multiselect(
            "League",
            leagues,
            placeholder="All leagues",
            wrap=True,
            key="board_leagues",
            label_visibility="collapsed",
        )
    with market_col:
        # Streamlit keys a chip by its text, and several markets share a name (each app's fantasy
        # points, an NHL goalie's and a skater's): a chip per slug selected as one and hid the
        # others' offers, so one chip per name stands for every slug under it.
        market_chips: dict[str, set[str]] = {}
        for league, slug, market_level, game_market in (
            offers[["League", "Market", "Market Level", "Game Market"]]
            .dropna(subset=["Market"])
            .drop_duplicates()
            .sort_values("Market")
            .itertuples(index=False)
        ):
            name = market_display_name(league, slug)
            if pd.isna(game_market):
                name = LEVEL_PREFIX.get(market_level, "") + name
            market_chips.setdefault(name, set()).add(slug)
        chips = st.multiselect(
            "Market",
            list(market_chips),
            placeholder="All markets",
            wrap=True,
            key="board_markets",
            label_visibility="collapsed",
        )
        selected_markets = set().union(*(market_chips[chip] for chip in chips))


# Every filter is one more cut of the same frame, so any combination layers.
filtered = unlocked(offers, load_user_slips(), st.session_state[EDIT_ID])
if today_only:
    today = pd.Timestamp.now(OWNER_ZONE).date().isoformat()
    filtered = filtered.loc[filtered["Date"].astype(str).str[:10].eq(today)]
if not show_alts:
    filtered = filtered.loc[filtered["Main Line"]]
if level != "All":
    lines = filtered["Market Level"] != "player"
    filtered = filtered.loc[lines if level == "Teams" else ~lines]
if selected_leagues:
    filtered = filtered.loc[filtered["League"].isin(selected_leagues)]
if selected_markets:
    filtered = filtered.loc[filtered["Market"].isin(selected_markets)]
if query.strip():
    filtered = filtered.loc[columns.search_mask(filtered, query)]
if side != "All":
    # Scoring stores every game selection as Over, including away teams and unders.
    direction = filtered["Bet"]
    if filtered["Game Market"].notna().any():
        direction = direction.where(
            filtered["Game Market"].isna(), filtered["Game Outcome"].str.title()
        )
    filtered = filtered.loc[direction == side]

with filter_host:
    for slot, (col, fmt) in zip(st.columns(len(RANGE_COLS)), RANGE_COLS.items(), strict=True):
        series = pd.to_numeric(filtered[col], errors="coerce").dropna()
        if series.empty or series.min() == series.max():
            continue
        lo, hi = float(series.min()), float(series.max())
        sel = slot.slider(
            columns.LABELS.get(col, col),
            lo,
            hi,
            (lo, hi),
            step=(hi - lo) / RANGE_SLIDER_STEPS,
            format=fmt,
        )
        vals = pd.to_numeric(filtered[col], errors="coerce")
        filtered = filtered.loc[vals.between(sel[0], sel[1]) | vals.isna()]

filtered = filtered.assign(**{"Slip Corr": slip_correlation(filtered, legs, load_pair_rho())})
if corr_only and legs:
    filtered = filtered.loc[filtered["Slip Corr"] >= MIN_EDGE_RHO]

# A leg the fit did not price follows on every key, by the model's own EV; Projection is in
# each stat's own units, so it cannot rank across markets.
sort_col_name, ascending = SORTS[sort_key]
filtered = filtered.sort_values(
    [sort_col_name, "Model EV"], ascending=[ascending, False], na_position="last"
)

filtered = filtered.reset_index(drop=True)

init_detail_state()

filtered = columns.add_match_column(filtered)
filtered = columns.add_market_display(filtered)
filtered = columns.add_line_movement(filtered, load_current_line_movement())

# Bet and Market Level ride along hidden for the Line arrow cellRenderer's params.data,
# which leaves a matchup's cell blank. Move Spark carries the finished sparkline SVG the
# Move cellRenderer draws, and Subject the text the Player column shows: a line's label in
# place of its team code, marked "∿" where it pairs with the slip and "alt" off its ladder's
# main rung, so neither cue is the glow's color alone. Offer Row, the row's label in filtered,
# reads a click back as that very offer: another line or app of one player's market is
# another row, with its own Win % and EV. Slip Corr lights the row's glow. None of them is a
# displayed MAIN_COLS entry.
display_cols = [
    c for c in [*MAIN_COLS, "Bet", "Market Level", columns.MOVE_SPARK] if c in filtered.columns
]
grid_df = filtered[display_cols].copy()
paired = filtered["Slip Corr"] >= MIN_EDGE_RHO
grid_df["Subject"] = [
    f"{'∿ ' if pair else ''}{offer_subject(row)}{'' if row['Main Line'] else ' · alt'}"
    for row, pair in zip(filtered.to_dict("records"), paired, strict=True)
]
grid_df["Offer Row"] = filtered.index
# The start itself, for the grid to count down to: Streamlit knows an unkeyed grid by its
# rows, so minutes from now would make each rerun a new grid with the click on it forgotten.
grid_df[columns.STARTS] = columns.start_epoch_ms(filtered)
grid_df["Slip Corr"] = paired
# A line's label in the Player column already names its market.
grid_df.loc[filtered["Market Level"].ne("player"), "Market Display"] = ""
games = filtered["Game Market"].notna()
if games.any():
    grid_df.loc[games & grid_df["Boost"].eq(0), "Boost"] = None
    grid_df.loc[games & filtered["Game Market"].ne("total"), "Fit Median"] = None

# The win chance, Kelly and Consensus Edge (Market EV − 1) are kept numeric (0–100) so the
# columns click-sort; the "%" is a display-only valueFormatter (percent_cols below).
for col in ("Fit Prob", "Kelly", columns.CONSENSUS_EDGE, "App gap"):
    if col in grid_df.columns:
        grid_df[col] = (pd.to_numeric(grid_df[col], errors="coerce") * 100).round(1)
for col in ("Fit Median", "Boost"):
    if col in grid_df.columns:
        grid_df[col] = pd.to_numeric(grid_df[col], errors="coerce").round(2)
grid_df["Above break-even"] = (
    grid_df["EV"].gt(columns.EV_BREAK_EVEN).map({True: "yes", False: "no"})
)
grid_df = grid_df.rename(columns=columns.LABELS)

# columns.LABELS renames the columns before the grid ever sees the frame, so every lookup
# below keys off the post-rename name (Fit Prob -> Win %, Fit Median -> Proj,
# Consensus Edge -> Cons Edge).
numeric_cols = [
    c
    for c in (
        columns.STARTS,
        "Line",
        columns.MOVE,
        "Proj",
        "Boost",
        "Win %",
        "EV",
        "Kelly",
        "Cons Edge",
        "App gap",
    )
    if c in grid_df.columns
]
# One sport or one league chosen puts the same League in every row.
one_league = st.session_state["sport"] != "All" or len(selected_leagues) == 1
if level == "Teams" and (snapshot["Market Level"] == "player").all():
    selected_rows = []
    coming_scar("Game lines", LINES_LANE)
elif mobile:
    # Cards read the pre-rename filtered frame: the raw 0–1 win chance and EV.
    selected_rows = []
    render_offer_cards(filtered, can_add=not other_platform)
else:
    selected_rows = render_themed_grid(
        grid_df,
        numeric_cols=numeric_cols,
        header_help=columns.HELP,
        percent_cols=["Win %", "Kelly"],
        signed_percent_cols=["Cons Edge", "App gap"],
        dash_cols=["Proj", "Cons Edge"],
        decimal_cols=["EV"],
        countdown_cols=[columns.STARTS],
        rail_col="Above break-even",
        rail_colors={"yes": theme.GREEN},
        glow_col="Slip Corr",
        click_count_col="Clicks",
        arrow_col="Line",
        spark_col=columns.MOVE,
        spark_svg_col=columns.MOVE_SPARK,
        hidden_cols=[
            "Bet",
            "Market Level",
            "Subject",
            columns.MOVE_SPARK,
            "Offer Row",
            "Above break-even",
            "Platform",
            "Slip Corr",
            *(["League"] if one_league else []),
        ],
        label_cols={"Player": "Subject"},
    )

# The row comes back through AG-Grid's JSON, which need not keep the label an int.
clicked = int(selected_rows[0]["Offer Row"]) if selected_rows else None
if st.session_state.corr_nav:
    # Rerun from "View →" button — keep the stack as-is, just clear the flag.
    st.session_state.corr_nav = False
elif clicked is not None:
    # The count tells a second click on the row, which opens a closed offer again, from a rerun.
    click = (clicked, selected_rows[0].get("Clicks"))
    if click != st.session_state.last_grid_key:
        st.session_state.last_grid_key = click
        st.session_state.detail_stack = [clicked]
elif not mobile:
    # Grid reports no selection (tab switch, filter cleared the table, etc.)
    # — close popup and reset tracking. Mobile has no grid selection; its cards
    # set detail_stack directly, so the reset would race the card click.
    st.session_state.detail_stack = []
    st.session_state.last_grid_key = None

if st.session_state.detail_stack and st.session_state.detail_stack[-1] in filtered.index:
    row_idx = st.session_state.detail_stack[-1]
    show_detail(filtered.loc[row_idx], filtered)

if not mobile:
    # Mobile adds legs straight from each card; this selected-row path is grid-only.
    section("Cross-game slip", hint="Build a slip from legs across games")
    if clicked in filtered.index:
        full = filtered.loc[clicked]
        if full["Platform"] in ("Underdog", "Sleeper"):
            leg_text = (
                offer_subject(full)
                if is_line(full)
                else f"{full['Player']} {full['Bet']} {full['Line']:.10g}"
            )
            if st.button(f"Add {leg_text} to slip", key="board_add_slip", disabled=other_platform):
                if not add_to_simple_slip(full.to_dict()):
                    notify(f"{offer_subject(full)} is already in the slip")
                st.rerun()
render_simple_builder(load_pair_rho(), load_pair_modifiers())

with st.popover(
    "Snapshot info", icon=":material/data_object:", key="board_snapshot", help="Snapshot info"
):
    st.json(meta)
