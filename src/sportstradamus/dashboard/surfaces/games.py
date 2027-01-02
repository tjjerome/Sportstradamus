"""Games — pick a game, see its constellation, build a slip.

A shared platform + game picker drives the nebula hero (matchup, shape glyph naming itself
on hover, prophecy subline, Total/Spread), the game's team, matchup and game lines, and the
interactive constellation. A slip is then built by clicking individual stars.
"""

import html

import pandas as pd
import streamlit as st

from sportstradamus.blend import live_fit
from sportstradamus.dashboard.assets import ambient_css, constellation_credit
from sportstradamus.dashboard.components.constellation_slate import GameShape
from sportstradamus.dashboard.components.game_lines import render_game_lines
from sportstradamus.dashboard.components.glyphs import game_shape_glyph
from sportstradamus.dashboard.components.hero import (
    empty_mark,
    kicker_stat,
    oracle_scroll,
    page_hero,
    script_stats,
    section,
)
from sportstradamus.dashboard.components.slip_builder import render_constellation_builder
from sportstradamus.dashboard.components.slip_state import (
    BUILDER,
    EDIT_ID,
    LEGS,
    PLATFORM,
    REPLACE_ARMED_LABEL,
    armed,
    load_story,
    platform_toggle,
    press_to_replace,
    replace_confirmed,
)
from sportstradamus.dashboard.data import (
    format_ts,
    load_current_game_context,
    load_current_game_stories,
    load_current_meta,
    load_current_offers,
    load_current_parlays,
    load_current_sim_games,
    load_game_forecasts,
    load_pair_modifiers,
    load_pair_rho,
    load_slate_shapes,
    load_user_slips,
    sport_filtered,
)
from sportstradamus.dashboard.lenses import price_board, unlocked
from sportstradamus.dashboard.narrative import (
    SHAPE_DISPLAY,
    SHAPE_HELP,
    context_strip,
    game_headline,
    game_label,
    game_mask,
    home_away,
)
from sportstradamus.dashboard.theme import BORDER, GOLD, GRAY, SEQUENTIAL_COLORS, SURFACE, team_name
from sportstradamus.leg_schema import GameKey, game_key

# Hero shape glyph — matches the mockup's 74px .glyphwrap.
_HERO_GLYPH_SIZE = 74
# Nebula wash (DESIGN.md §3): blue radial stop off chartSequentialColors, gold held
# at 7% opacity, both well under the hero-card 12% gold ceiling — literal values
# ported from the mockup's own .hero background (docs/mockups/p8-games.html:35-39).
_HERO_BG_FALLBACK = (
    f"radial-gradient(ellipse at 82% -10%, {SEQUENTIAL_COLORS[6]}29, transparent 46%),"
    f"radial-gradient(ellipse at 12% 120%, {GOLD}12, transparent 45%),{SURFACE}"
)
# The ambient_games_hero manifest slot (the Receipts nebula, by owner request) replaces
# the wash when its file is present; empty, this is _HERO_BG_FALLBACK unchanged.
_HERO_BG = ambient_css("ambient_games_hero", _HERO_BG_FALLBACK)


def _candidate_games(
    offers: pd.DataFrame, platform: str, forecasts: pd.DataFrame
) -> dict[str, dict]:
    """Deduped ``{label: {league, game, date}}`` for games with a priced main-line leg on
    ``platform``.

    One entry per league, ``Game`` and date — the canonical key collapses a matchup's two
    per-team orderings — labelled by :func:`narrative.game_label` (home first via
    :func:`home_away`), as tonight.py's View-game handoff is. Alternate rungs
    don't count: a game posted only as alternates has no star on its base map.
    """
    pool = offers.loc[
        offers["Platform"].eq(platform)
        & offers["Main Line"]
        & (live_fit.playable(offers) | offers["Game Market"].notna())
    ]
    out: dict[str, dict] = {}
    for (league, game, date), group in pool.groupby(["League", "Game", "Date"], sort=True):
        home, away = home_away(group)
        out[game_label(league, home, away, date)] = {
            "league": league,
            "game": game,
            "date": str(date)[:10],
        }
    for row in forecasts.itertuples(index=False):
        date = str(row.Date)[:10]
        label = game_label(row.League, row.Home, row.Away, date)
        out.setdefault(label, {"league": row.League, "game": row.Game, "date": date})
    return out


def _apply_game_preselect(labels: list[str]) -> None:
    """Pre-select the game a Tonight card handed off in ``nav_game``.

    A stale value (e.g. the sport or platform switch narrowed the slate) is dropped
    so the picker falls back to the first game instead of an empty selection.
    """
    preselect = st.session_state.pop("nav_game", "")
    if preselect in labels:
        st.session_state["game_select"] = preselect
    if st.session_state.get("game_select") not in labels:
        st.session_state.pop("game_select", None)


def _render_hero(
    strip: dict | None,
    parlays: pd.DataFrame,
    stories: pd.DataFrame,
    platform: str,
    league: str,
    game: str,
    date: str,
    home: str,
    away: str,
) -> None:
    """Nebula game hero: matchup, shape glyph, prophecy subline, and the books' Total and Spread.

    ``strip`` is the game's :func:`narrative.context_strip` read; the hero is blank on a
    game with no context row (an unknown game). The matchup line speaks full team names (:func:`theme.team_name`, abbrev
    fallback); the prophecy subline is the story engine's lead headline for the game on
    ``platform`` (:func:`narrative.game_headline`).
    """
    if not strip:
        return
    fav, spread, total = strip["fav_team"], strip["spread"], strip["game_total"]
    # A figure no book has posted is left out: a dash here sat over the forecast panel's own.
    stats = "" if pd.isna(total) else kicker_stat("Total", f"{total:.1f}")
    if pd.notna(spread):
        stats += kicker_stat("Spread", f"{fav} -{spread:.1f}" if fav and spread > 0 else "Even")
    if stats:
        stats = (
            f'<div style="display:flex;flex-wrap:wrap;gap:12px 24px;margin-top:12px">{stats}</div>'
        )
    headline = game_headline(
        stories, parlays, league=league, game=game, date=date, platform=platform
    )
    shape = str(strip["shape"])
    glyph = game_shape_glyph(shape, size=_HERO_GLYPH_SIZE)
    shape_title = html.escape(f"{SHAPE_DISPLAY.get(shape, SHAPE_DISPLAY['even'])}: {SHAPE_HELP}")
    subline = (
        '<div class="celestial-headline" style="font-size:17px;margin-top:4px">'
        f"{html.escape(headline)}</div>"
        if headline
        else ""
    )
    st.markdown(
        f'<div style="overflow:hidden;border:1px solid {BORDER};border-radius:4px;'
        f'padding:16px;background:{_HERO_BG}">'
        '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px">'
        '<div style="min-width:0">'
        f'<div style="font-size:20px;font-weight:700;letter-spacing:.01em">'
        f"{html.escape(team_name(league, away))} "
        f'<span style="color:{GRAY};font-size:15px;font-weight:400">@</span> '
        f"{html.escape(team_name(league, home))}</div>"
        f"{subline}</div>"
        f'<div class="game-hero-glyph" title="{shape_title}" role="img" '
        f'aria-label="{shape_title}">{glyph}</div></div>{stats}</div>',
        unsafe_allow_html=True,
    )


def _story_menu(sub: pd.DataFrame, story_ids: list) -> tuple[dict, int]:
    """Selectbox labels per story and the index of the story the menu opens on.

    headline and lead are story-level (identical on both objective rows): the slate's
    lead story opens the menu (the first story when none is flagged).
    """
    heads = sub.drop_duplicates("story_id").set_index("story_id")
    labels = {sid: str(heads.loc[sid, "headline"]) or sid for sid in story_ids}
    opening = next((i for i, sid in enumerate(story_ids) if heads.loc[sid, "lead"]), 0)
    return labels, opening


# The two presets each story carries, by the menu's ``objective``.
_OBJECTIVES = {"builder": "Bankroll Builder", "moon": "Shoot the Moon"}


def _render_story(
    stories: pd.DataFrame, platform: str, focus: GameKey, offers: pd.DataFrame
) -> None:
    """Explore game scripts, and load a script's preset into the constellation on request."""
    # The stories snapshot lags offers (absent until the first prophecize writes it);
    # game_headline guards the hero the same way.
    if stories.empty:
        return
    league, date, game = focus
    in_game = game_mask(stories, league, game, date)
    sub = stories.loc[in_game & (stories["platform"] == platform)]
    if sub.empty:
        return
    story_ids = sorted(
        sub["story_id"].dropna().unique(), key=lambda s: int(str(s).rsplit("#", 1)[-1])
    )
    labels, opening = _story_menu(sub, story_ids)

    section("Game scripts", hint="Pick a script the simulation tells about this game")
    story_id = st.selectbox(
        "Game script",
        story_ids,
        index=opening,
        format_func=labels.get,
        key="cascade_story",
        label_visibility="collapsed",
    )
    rows = sub.loc[sub["story_id"] == story_id]
    # dek is story-level (identical on both objective rows); pre-dek snapshots lack it.
    dek = str(rows.iloc[0]["dek"]) if "dek" in rows.columns and rows.iloc[0]["dek"] else ""
    if dek:
        st.markdown(oracle_scroll(dek), unsafe_allow_html=True)
    # The read is story-level like the dek: the legs both presets share. A game not
    # simulated, or a story sharing one leg, has none.
    read = rows.iloc[0]
    if pd.notna(read["sim_joint"]):
        st.markdown(
            script_stats(
                "Land together",
                read["sim_joint"],
                read["script"],
                read["script_team"],
                read["script_mark"],
                read["script_joint"],
            ),
            unsafe_allow_html=True,
        )
    objective = st.radio(
        "Preset",
        list(_OBJECTIVES),
        format_func=_OBJECTIVES.get,
        horizontal=True,
        key="cascade_objective",
        label_visibility="collapsed",
    )
    preset = rows.loc[rows["objective"] == objective].iloc[0]
    # Loading replaces the slip, so over legs it takes a second press; choosing a script alone
    # leaves the slip untouched.
    load = f"load {story_id} {objective}"
    st.button(
        REPLACE_ARMED_LABEL if armed(load) else "Load into constellation",
        key="cascade_load",
        type="primary",
        on_click=press_to_replace,
        args=(load,),
    )
    if replace_confirmed(load):
        load_story(preset["legs"], platform, offers)
        st.rerun()


def _platform_selector(offers: pd.DataFrame) -> str:
    platforms = set(offers["Platform"].dropna())
    if not platforms:
        return st.session_state[PLATFORM]
    if st.session_state[LEGS]:
        return platform_toggle([st.session_state[PLATFORM]], "active_platform", locked=True)
    return platform_toggle(platforms, "game_platform")


def _game_select(games: dict[str, dict], legs: list[dict]) -> GameKey | None:
    """The game selectbox; returns the focus game, ``None`` with nothing to pick.

    A slip points the picker at its first leg's game when that game changes and when the page
    opens. After that a Tonight card's game or the reader's own choice wins, and the slip's
    legs from another game show as satellites.
    """
    slip_game = game_key(legs[0]) if legs else None
    if not games:
        if not slip_game:
            empty_mark("No priced games")
        return slip_game
    slip_moved = st.session_state.get("_slip_game") != slip_game
    st.session_state["_slip_game"] = slip_game
    if slip_moved or "game_select" not in st.session_state:
        for label, info in games.items():
            if (info["league"], info["date"], info["game"]) == slip_game:
                st.session_state["game_select"] = label
    _apply_game_preselect(list(games))
    choice = st.selectbox("Game", list(games), key="game_select", label_visibility="collapsed")
    return games[choice]["league"], games[choice]["date"], games[choice]["game"]


# Constellation lenses (P8 Task C6): a multi-select segmented control — tight, and gold
# when active via theme's shared selected-state rule. Each option maps to a
# session-state bool (`lens_deep` / `lens_wider`) that render_constellation_builder reads.
_LENS_LABELS = {"lens_deep": "Look deeper", "lens_wider": "Look wider"}
# The lock toggle's name, for a screen reader and in the hover title of its lock.
_HIDE_LOCKED = "Hide locked player stats"


def _render_lens_toggles() -> None:
    """Multi-select lens control over the map — either, both, or neither overlay.

    Both lenses are modes of the constellation figure itself
    (``constellation_figure``'s ``deep_pool`` / ``wider_groups``). Sets the two
    session-state bools ``render_constellation_builder`` reads.
    """
    selected = st.segmented_control(
        "Lenses",
        list(_LENS_LABELS),
        format_func=_LENS_LABELS.get,
        selection_mode="multi",
        key="lens_seg",
        label_visibility="collapsed",
    )
    for state_key in _LENS_LABELS:
        st.session_state[state_key] = state_key in (selected or [])


def _render_tuning_cockpit(
    shapes: dict[tuple[str, str], GameShape], focus: tuple[str, str]
) -> None:
    """Every reading behind tonight's dealing, so thresholds get set against numbers.

    The classifier's six metrics are what ``constellation_shapes.json``'s ``tuning``
    block is compared to, and the catalog reloads on file mtime — so the loop is:
    read a column here, edit the JSON, rerun the browser. No dashboard restart, and
    no caching on this path: a stale table would be worse than none.
    """
    with st.expander("Constellation tuning", expanded=False):
        table = pd.DataFrame(
            [
                {
                    "Game": ("▸ " if game == focus else "") + f"{game[0]} {game[1]}",
                    "Class": shape.topology,
                    "Shape": shape.label or "— spring layout —",
                    "Stars": shape.n_supernodes,
                    "cross_share": shape.readings["cross_share"],
                    "top_share": shape.readings["top_share"],
                    "mean_degree": shape.readings["mean_degree"],
                    "diameter_frac": shape.readings["diameter_frac"],
                    "density": shape.readings["density"],
                }
                for game, shape in sorted(shapes.items())
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")


meta = load_current_meta()
page_hero("THE CONSTELLATION", format_ts(meta.get("generated_at", "no run on record")))

offers = sport_filtered(load_current_offers()).reset_index(drop=True)
forecasts = sport_filtered(load_game_forecasts())
mods = load_pair_modifiers()
game_context = load_current_game_context()
pair_rho = load_pair_rho()
stories = sport_filtered(load_current_game_stories())
parlays = load_current_parlays()

# The picker (platform + game selectboxes side by side, then hero + game scripts full
# width) stays visible whether or not a slip is seeded.
legs = st.session_state[LEGS]
shapes: dict[tuple[str, str], GameShape] = {}
dealt: GameShape | None = None
focus: GameKey | None = None
if offers.empty and forecasts.empty:
    empty_mark("No offers yet")
else:
    st.session_state[BUILDER] = "constellation"
    pcol, gcol = st.columns([1, 2])
    with pcol:
        platform = _platform_selector(offers)
    st.session_state[PLATFORM] = platform
    games = _candidate_games(offers, platform, forecasts)
    if not offers.empty:
        offers = price_board(offers)
    with gcol:
        focus = _game_select(games, legs)
    if focus:
        league, focus_date, focus_game = focus
        group = offers.loc[game_mask(offers, league, focus_game, focus_date)]
        if not group.empty:
            home, away = home_away(group)
        else:
            matching = forecasts.loc[game_mask(forecasts, league, focus_game, focus_date)]
            home, away = matching[["Home", "Away"]].iloc[0] if not matching.empty else ("", "")
        # Dealt from the whole night — every league, every platform — so a game's shape
        # can't change under the user when they switch Underdog <-> Sleeper or narrow
        # the sport filter, and two games showing at once can't wear the same shape.
        shapes = load_slate_shapes(focus_date)
        dealt = shapes.get((league, focus_game))
        strip = context_strip(game_context, league=league, game=focus_game, date=focus_date)
        _render_hero(strip, parlays, stories, platform, league, focus_game, focus_date, home, away)
        render_game_lines(
            offers,
            load_current_sim_games(),
            strip,
            platform=platform,
            league=league,
            game=focus_game,
            date=focus_date,
            forecasts=forecasts,
        )
        _render_story(stories, platform, focus, offers)

st.divider()
if focus and group.empty:
    empty_mark("No offers yet")
    st.stop()
if focus:
    # The constellation and its wider lens must stay on the selected slate.
    offers = offers[offers["Date"].astype(str).eq(focus_date)]
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        _render_lens_toggles()
        with st.container(
            horizontal=True, vertical_alignment="center", gap="xsmall", width="content"
        ):
            # A toggle's label is read out as typed, icon code and all, so the label is the
            # words, unseen, and the lock stands beside the switch.
            hide_locked = st.toggle(
                _HIDE_LOCKED, value=True, key="games_hide_locked", label_visibility="collapsed"
            )
            st.markdown(":material/lock:", help=_HIDE_LOCKED, width="content")
    if hide_locked:
        offers = unlocked(offers, load_user_slips(), st.session_state[EDIT_ID])
render_constellation_builder(
    offers,
    pair_rho,
    mods,
    focus=focus,
    shape=dealt.template if dealt else None,
)
if shapes:
    _render_tuning_cockpit(shapes, (league, focus_game))
    if credit := constellation_credit():
        st.caption(credit)

# Reconciler handoff: the Modifiers page defaults to the session rail, so the
# current slip arrives loaded. Two legs is the reconciler's minimum.
if len(st.session_state[LEGS]) >= 2:
    st.page_link(
        "surfaces/lab_modifiers.py",
        label="Report payout",
        icon=":material/report:",
    )
