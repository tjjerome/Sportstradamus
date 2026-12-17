"""Today's scored offers from the latest `prophecize` run."""

import pandas as pd
import streamlit as st

from sportstradamus.dashboard import columns, theme
from sportstradamus.dashboard.components.deep_dive import init_detail_state, show_detail
from sportstradamus.dashboard.components.grid import render_themed_grid
from sportstradamus.dashboard.components.hero import page_hero
from sportstradamus.dashboard.components.offer_cards import render_offer_cards
from sportstradamus.dashboard.components.scars import LINES_LANE, coming_scar
from sportstradamus.dashboard.components.slip_builder import render_simple_builder
from sportstradamus.dashboard.components.slip_state import (
    _EDIT_ID,
    _LEGS,
    _PLATFORM,
    add_to_simple_slip,
)
from sportstradamus.dashboard.data import (
    format_ts,
    load_current_line_movement,
    load_current_meta,
    load_current_offers,
    load_game_ctxs,
    load_pair_modifiers,
    load_user_slips,
    sport_filtered,
)
from sportstradamus.dashboard.legs import offer_subject
from sportstradamus.dashboard.lenses import LENSES, price_board, unlocked
from sportstradamus.dashboard.slip_engine import play_type_for
from sportstradamus.dashboard.viewport import is_mobile
from sportstradamus.helpers import market_display_name
from sportstradamus.prediction.payouts import POWER_MAX_SIZE, UNDERDOG_FLEX_CAP
from sportstradamus.prediction.team_legs import is_line

meta = load_current_meta()
generated = format_ts(meta.get("generated_at", "no run on record"))
page_hero("THE BOARD", "Today's Predictions", generated)

mobile = is_mobile()
snapshot = load_current_offers()
offers = sport_filtered(snapshot)

if offers.empty:
    st.info(
        "No current predictions found. Run `sportstradamus prophecize` to "
        "generate `current_offers.parquet`."
    )
    st.stop()

MAIN_COLS = [
    "League",
    "Match",
    "Player",
    "Market Display",
    "Line",
    columns.MOVE,
    "Fit Median",
    "Boost",
    "Fit Prob",
    "EV",
    "App gap",
    columns.CONSENSUS_EDGE,
    "Platform",
]

RANGE_COLS = ["EV", columns.CONSENSUS_EDGE]

# A range filter's slider divides its span into this many steps.
RANGE_SLIDER_STEPS = 100

# A team or game line's chip names its level, or a team's "Points" would share a player's chip.
LEVEL_PREFIX = {"team": "Team ", "game": "Game "}

platform_col, size_col, lens_col, player_col = st.columns([1, 1, 1, 2])
platforms = sorted(offers["Platform"].dropna().unique())
preferred = st.session_state.get("entry_platform", st.session_state[_PLATFORM])
platform = platform_col.selectbox(
    "Platform",
    platforms,
    index=platforms.index(preferred) if preferred in platforms else 0,
    key="board_platform",
)
st.session_state.entry_platform = platform
other_platform = bool(st.session_state[_LEGS]) and platform != st.session_state[_PLATFORM]
size = size_col.selectbox(
    "Entry size",
    list(range(2, UNDERDOG_FLEX_CAP + 1)),
    format_func=lambda n: f"{n} · {play_type_for(platform, n)}",
    index=st.session_state.get("entry_size", 2) - 2,
    key="board_size",
)
st.session_state.entry_size = size
lens = lens_col.selectbox("Lens", list(LENSES), index=list(LENSES).index("All"), key="board_lens")
player_query = player_col.text_input("Player search", placeholder="e.g. Jokic")
offers = price_board(offers.loc[offers["Platform"].eq(platform)], size)
if platform == "Sleeper" and size == POWER_MAX_SIZE:
    st.caption("Four-pick Max requires an in-app payout. Enter it on the slip to calculate EV.")
elif size > POWER_MAX_SIZE:
    st.caption(
        "Flex EV estimates one leg’s contribution alongside independent break-even picks. Check the complete slip and the app’s payout tiers."
    )
else:
    st.caption(
        "Player EV above 1.000 clears this pick’s share of the payout. Pairing rules can change the slip’s return."
    )

if other_platform:
    st.info(
        f"Your slip uses {st.session_state[_PLATFORM]}. Clear it before adding {platform} legs."
    )
filter_host = st.expander("Filters")
with filter_host:
    level_col, side_col, lock_col = st.columns(3)
    level = (
        level_col.segmented_control(
            "Markets", ["All", "Players", "Teams"], default="All", key="board_level", wrap=True
        )
        or "All"
    )
    side = side_col.segmented_control(
        "Side", ["All", "Over", "Under"], default="All", key="board_side", wrap=True
    )
    hide_locked = lock_col.toggle("Hide locked player stats", value=True, key="board_hide_locked")
    league_col, market_col = st.columns(2)
    with league_col:
        leagues = sorted(offers["League"].dropna().unique())
        selected_leagues = st.multiselect("League", leagues, placeholder="All leagues", wrap=True)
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
        chips = st.multiselect("Market", list(market_chips), placeholder="All markets", wrap=True)
        selected_markets = set().union(*(market_chips[chip] for chip in chips))


filtered = LENSES[lens](offers)
if hide_locked:
    filtered = unlocked(filtered, load_user_slips(), st.session_state[_EDIT_ID])
if level != "All":
    lines = filtered["Market Level"] != "player"
    filtered = filtered.loc[lines if level == "Teams" else ~lines]
if selected_leagues:
    filtered = filtered.loc[filtered["League"].isin(selected_leagues)]
if selected_markets:
    filtered = filtered.loc[filtered["Market"].isin(selected_markets)]
if player_query:
    filtered = filtered.loc[
        filtered["Player"].str.contains(player_query, case=False, na=False, regex=False)
    ]
if side and side != "All" and "Bet" in filtered.columns:
    # Scoring stores every game selection as Over, including away teams and unders.
    direction = filtered["Bet"]
    if filtered["Game Market"].notna().any():
        direction = direction.where(
            filtered["Game Market"].isna(), filtered["Game Outcome"].str.title()
        )
    filtered = filtered.loc[direction == side]

# Derive Consensus Edge before the sliders so its slider filters on the edge, not Market EV.
filtered = columns.add_consensus_edge(filtered)

range_cols = [c for c in RANGE_COLS if c in filtered.columns]
if range_cols:
    with filter_host:
        st.caption("Numeric range filters")
        rcols = st.columns(len(range_cols))
        for slot, col in zip(rcols, range_cols, strict=False):
            series = pd.to_numeric(filtered[col], errors="coerce").dropna()
            if series.empty:
                continue
            lo = float(series.min())
            hi = float(series.max())
            if lo == hi:
                continue
            sel = slot.slider(
                columns.LABELS.get(col, col), lo, hi, (lo, hi), step=(hi - lo) / RANGE_SLIDER_STEPS
            )
            vals = pd.to_numeric(filtered[col], errors="coerce")
            filtered = filtered.loc[vals.between(sel[0], sel[1]) | vals.isna()]

# EV ranks the board; a leg the fit did not price follows, by the model's own EV; Projection
# is in each stat's own units, so it cannot rank across markets.
filtered = filtered.sort_values(["EV", "Model EV"], ascending=False, na_position="last")

filtered = filtered.reset_index(drop=True)
st.caption(f"Showing **{len(filtered):,}** of {len(offers):,} offers")

init_detail_state()

filtered = columns.add_match_column(filtered)
filtered = columns.add_market_display(filtered)
filtered = columns.add_line_movement(filtered, load_current_line_movement())

# Bet and Market Level ride along hidden for the Line arrow cellRenderer's params.data,
# which leaves a matchup's cell blank. Move Spark carries the finished sparkline SVG the
# Move cellRenderer draws, and Subject the text the Player column shows: a line's label in
# place of its team code. Offer Row, the row's label in filtered, reads a click back as that
# very offer: another line or app of one player's market is another row, with its own Win %
# and EV. None of them is a displayed MAIN_COLS entry.
display_cols = [
    c for c in [*MAIN_COLS, "Bet", "Market Level", columns.MOVE_SPARK] if c in filtered.columns
]
grid_df = filtered[display_cols].copy()
grid_df["Subject"] = [offer_subject(row) for row in filtered.to_dict("records")]
grid_df["Offer Row"] = filtered.index
games = filtered["Game Market"].notna()
if games.any():
    grid_df.loc[games & grid_df["Boost"].eq(0), "Boost"] = None
    grid_df.loc[games & filtered["Game Market"].ne("total"), "Fit Median"] = None

# The win chance and Consensus Edge (Market EV − 1) are kept numeric (0–100) so the
# columns click-sort; the "%" is a display-only valueFormatter (percent_cols below).
for col in ("Fit Prob", columns.CONSENSUS_EDGE, "App gap"):
    if col in grid_df.columns:
        grid_df[col] = (pd.to_numeric(grid_df[col], errors="coerce") * 100).round(1)
for col in ("Fit Median", "Boost"):
    if col in grid_df.columns:
        grid_df[col] = pd.to_numeric(grid_df[col], errors="coerce").round(2)
grid_df["Above break-even"] = grid_df["EV"].gt(1.0).map({True: "yes", False: "no"})
grid_df = grid_df.rename(columns=columns.LABELS)

# columns.LABELS renames the columns before the grid ever sees the frame, so every lookup
# below keys off the post-rename name (Fit Prob -> Win %, Fit Median -> Projection,
# Consensus Edge -> Cons Edge).
numeric_cols = [
    c
    for c in ("Line", columns.MOVE, "Projection", "Boost", "Win %", "EV", "Cons Edge", "App gap")
    if c in grid_df.columns
]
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
        percent_cols=["Win %"],
        signed_percent_cols=["Cons Edge", "App gap"],
        dash_cols=["Projection"],
        decimal_cols=["EV"],
        rail_col="Above break-even",
        rail_colors={"yes": theme.GREEN},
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
        ],
        label_cols={"Player": "Subject"},
    )

# The row comes back through AG-Grid's JSON, which need not keep the label an int.
clicked = int(selected_rows[0]["Offer Row"]) if selected_rows else None
if st.session_state.corr_nav:
    # Rerun from "View →" button — keep the stack as-is, just clear the flag.
    st.session_state.corr_nav = False
elif clicked is not None:
    if clicked != st.session_state.last_grid_key:
        st.session_state.last_grid_key = clicked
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
else:
    st.caption("Click a row to see charts and correlated bets.")

if not mobile:
    # Mobile adds legs straight from each card; this selected-row path is grid-only.
    st.subheader("Build a cross-game slip")
    if clicked in filtered.index:
        full = filtered.loc[clicked]
        if full["Platform"] in ("Underdog", "Sleeper"):
            leg_text = (
                offer_subject(full)
                if is_line(full)
                else f"{full['Player']} {full['Bet']} {full['Line']:.10g}"
            )
            if st.button(f"Add {leg_text} to slip", key="board_add_slip", disabled=other_platform):
                add_to_simple_slip(full.to_dict())
                st.rerun()
        else:
            st.caption("Select an Underdog or Sleeper row to add it to a slip.")
    else:
        st.caption("Select a row above, then add it to your slip.")
render_simple_builder(filtered, load_game_ctxs(), load_pair_modifiers())

with st.expander("Snapshot info"):
    st.json(meta)
