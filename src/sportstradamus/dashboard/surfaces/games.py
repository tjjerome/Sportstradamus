"""Games — pick a game, see its constellation, build a slip.

Folds the former Game + Slips surfaces together: a shared platform + game picker
drives the nebula hero (matchup, shape glyph, prophecy subline, Total/Spread/Shape),
the game's team, matchup and game lines, and the interactive constellation. A slip is
then built by clicking individual stars.
"""

import html

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.assets import ambient_css, constellation_credit
from sportstradamus.dashboard.columns import number_text
from sportstradamus.dashboard.components.constellation_slate import GameShape
from sportstradamus.dashboard.components.game_lines import render_game_lines
from sportstradamus.dashboard.components.glyphs import game_shape_glyph
from sportstradamus.dashboard.components.hero import kicker_stat, page_hero, script_stats
from sportstradamus.dashboard.components.slip_builder import render_constellation_builder
from sportstradamus.dashboard.components.slip_readout import ev_text
from sportstradamus.dashboard.components.slip_state import (
    _BUILDER,
    _EDIT_ID,
    _LEGS,
    _PLATFORM,
    load_story,
)
from sportstradamus.dashboard.data import (
    format_ts,
    load_current_game_context,
    load_current_game_stories,
    load_current_meta,
    load_current_offers,
    load_current_parlays,
    load_current_sim_games,
    load_game_ctxs,
    load_game_forecasts,
    load_pair_modifiers,
    load_slate_shapes,
    load_user_slips,
    sport_filtered,
)
from sportstradamus.dashboard.lenses import price_board, unlocked
from sportstradamus.dashboard.narrative import (
    SHAPE_DISPLAY,
    SHAPE_HELP,
    context_strip,
    game_date_mask,
    game_headline,
    home_away,
)
from sportstradamus.dashboard.slip_engine import play_type_for
from sportstradamus.dashboard.theme import GOLD, GRAY, SEQUENTIAL_COLORS, team_name
from sportstradamus.prediction.payouts import POWER_MAX_SIZE

# Hero shape glyph — matches the mockup's 74px .glyphwrap.
_HERO_GLYPH_SIZE = 74
# Nebula wash (DESIGN.md §3): blue radial stop off chartSequentialColors, gold held
# at 7% opacity, both well under the hero-card 12% gold ceiling — literal values
# ported from the mockup's own .hero background (docs/mockups/p8-games.html:35-39).
_HERO_BG_FALLBACK = (
    f"radial-gradient(ellipse at 82% -10%, {SEQUENTIAL_COLORS[6]}29, transparent 46%),"
    f"radial-gradient(ellipse at 12% 120%, {GOLD}12, transparent 45%),#1A1D24"
)
# The ambient_games_hero manifest slot (the Receipts nebula, by owner request) replaces
# the wash when its file is present; empty, this is _HERO_BG_FALLBACK unchanged.
_HERO_BG = ambient_css("ambient_games_hero", _HERO_BG_FALLBACK)


def _candidate_games(
    offers: pd.DataFrame, platform: str, forecasts: pd.DataFrame
) -> dict[str, dict]:
    """Deduped ``{label: {game, date}}`` for games with a priced leg on ``platform``.

    One entry per ``(Game, Date)`` — the canonical key collapses a matchup's two
    per-team orderings — labelled ``"{home} vs {away} · {date}"`` (home first via
    :func:`home_away`), matching tonight.py's View-game handoff format.
    """
    pool = offers.loc[
        offers["Platform"].eq(platform) & (offers["EV"].notna() | offers["Game Market"].notna())
    ]
    out: dict[str, dict] = {}
    for _, group in pool.groupby(["Game", "Date"], sort=True):
        home, away = home_away(group)
        date = str(group["Date"].iloc[0])
        out[f"{home} vs {away} · {date}"] = {"game": str(group["Game"].iloc[0]), "date": date}
    for row in forecasts.itertuples(index=False):
        date = str(row.Date)[:10]
        label = f"{row.Home} vs {row.Away} · {date}"
        out.setdefault(label, {"game": row.Game, "date": date})
    return out


def _apply_game_preselect(labels: list[str]) -> None:
    """Pre-select the Tonight "View game" handoff: session key wins, then ``?game=``.

    A stale value (e.g. the sport or platform switch narrowed the slate) is dropped
    so the picker falls back to the first game instead of an empty selection.
    """
    preselect = st.session_state.pop("nav_game", "") or st.query_params.get("game", "")
    # Consume the ?game= deep link once (Tonight's whole-card links set it): left in the
    # URL it would re-force game_select back to it every rerun, freezing the selectbox.
    if "game" in st.query_params:
        del st.query_params["game"]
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
    """Nebula game hero: matchup, shape glyph, prophecy subline, Total/Spread/Shape.

    ``strip`` is the game's :func:`narrative.context_strip` read; the hero is blank on a
    game with no context row (unknown game — same graceful no-op as the banner this
    replaces). The matchup line speaks full team names (:func:`theme.team_name`, abbrev
    fallback); the prophecy subline is the story engine's lead headline for the game on
    ``platform`` (:func:`narrative.game_headline`).
    """
    if not strip:
        return
    fav, spread = strip["fav_team"], strip["spread"]
    if pd.isna(spread):
        spread_text = "—"
    elif fav and spread > 0:
        spread_text = f"{fav} -{spread:.1f}"
    else:
        spread_text = "Even"
    headline = game_headline(stories, parlays, game=game, date=date, platform=platform)
    shape = str(strip["shape"])
    glyph = game_shape_glyph(shape, size=_HERO_GLYPH_SIZE)
    shape_name = SHAPE_DISPLAY.get(shape, SHAPE_DISPLAY["even"])
    subline = (
        '<div class="celestial-headline" style="font-size:17px;margin-top:2px">'
        f"{html.escape(headline)}</div>"
        if headline
        else ""
    )
    stats = "".join(
        (
            kicker_stat("Total", number_text(strip["game_total"], ".1f")),
            kicker_stat("Spread", spread_text),
            kicker_stat("Shape", shape_name, title=SHAPE_HELP, mono=False),
        )
    )
    st.markdown(
        f'<div style="overflow:hidden;border:1px solid #2A2E37;border-radius:4px;'
        f'padding:16px 18px;background:{_HERO_BG}">'
        '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px">'
        '<div style="min-width:0">'
        f'<div style="font-size:20px;font-weight:700;letter-spacing:.01em">'
        f"{html.escape(team_name(league, away))} "
        f'<span style="color:{GRAY};font-size:15px;font-weight:400">@</span> '
        f"{html.escape(team_name(league, home))}</div>"
        f"{subline}</div>"
        f'<div class="game-hero-glyph">{glyph}</div></div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:12px 22px;margin-top:12px">{stats}</div></div>',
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
    stories: pd.DataFrame, platform: str, game: str, date: str, offers: pd.DataFrame
) -> None:
    """Explore game scripts, and load a script's preset into the constellation on request."""
    # The stories snapshot lags offers (absent until the first prophecize writes it);
    # game_headline guards the hero the same way.
    if stories.empty:
        return
    sub = stories.loc[game_date_mask(stories, game, date) & (stories["platform"] == platform)]
    if sub.empty:
        return
    story_ids = sorted(
        sub["story_id"].dropna().unique(), key=lambda s: int(str(s).rsplit("#", 1)[-1])
    )
    labels, opening = _story_menu(sub, story_ids)

    story_id = st.selectbox(
        "Game script",
        story_ids,
        index=opening,
        format_func=labels.get,
        key="cascade_story",
    )
    rows = sub.loc[sub["story_id"] == story_id]
    # dek is story-level (identical on both objective rows); pre-dek snapshots lack it.
    dek = str(rows.iloc[0]["dek"]) if "dek" in rows.columns and rows.iloc[0]["dek"] else ""
    if dek:
        st.caption(dek)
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
    )
    preset = rows.loc[rows["objective"] == objective].iloc[0]
    st.caption(f"{int(preset['bet_size'])} legs · {ev_text(preset['ev'], preset['model_ev'])}")
    # Loading replaces the slip; choosing a script alone leaves it untouched.
    if st.button("Load into constellation", key="cascade_load", type="primary"):
        load_story(preset["legs"], platform, offers)
        st.rerun()


def _platform_selector(offers: pd.DataFrame) -> str:
    platforms = sorted(set(offers["Platform"].dropna()))
    if not platforms:
        return st.session_state[_PLATFORM]
    if st.session_state[_LEGS]:
        return st.selectbox(
            "Platform", [st.session_state[_PLATFORM]], disabled=True, key="active_platform"
        )
    preferred = st.session_state.get("entry_platform", st.session_state[_PLATFORM])
    index = platforms.index(preferred) if preferred in platforms else 0
    return st.selectbox("Platform", platforms, index=index, key="game_platform")


def _select_slip_label(games: dict[str, dict], leg: dict) -> None:
    """Point the game selectbox at the active slip's game when it's a listed candidate."""
    for label, info in games.items():
        if info["game"] == leg["game"] and info["date"] == leg["date"]:
            st.session_state["game_select"] = label
            return


def _game_select(games: dict[str, dict], legs: list[dict]) -> tuple[str, str]:
    """The game selectbox; returns the focus ``(game, date)``.

    Stays visible whether or not a slip is seeded. A live slip pins the focus (and the
    selectbox, when listed) to its own game so the map keeps matching the slip; clearing
    the slip frees the picker. Otherwise the Tonight "View game" handoff wins.
    """
    slip_game = legs[0]["game"] if legs else ""
    if not games:
        if not slip_game:
            st.info("No priced games on this platform right now.")
        return slip_game, (str(legs[0]["date"]) if legs else "")
    if slip_game:
        _select_slip_label(games, legs[0])
    else:
        _apply_game_preselect(list(games))
    choice = st.selectbox("Game", list(games), key="game_select")
    if slip_game:
        return slip_game, str(legs[0]["date"])
    return games[choice]["game"], games[choice]["date"]


# Constellation lenses (P8 Task C6): a multi-select segmented control — tight, and gold
# when active via theme's shared `segmented_controlActive` rule. Each option maps to a
# session-state bool (`lens_deep` / `lens_wider`) that render_constellation_builder reads.
_LENS_LABELS = {"lens_deep": "Look deeper", "lens_wider": "Look wider"}


def _render_lens_toggles() -> None:
    """Multi-select lens control over the map — either, both, or neither overlay.

    Replaces the old "Add a leg from another game" / "Add a leg the model doesn't
    like" expanders — both are now modes of the constellation figure itself
    (``constellation_figure``'s ``deep_pool`` / ``wider_groups``). Sets the two
    session-state bools ``render_constellation_builder`` reads.
    """
    selected = st.segmented_control(
        "Lenses",
        list(_LENS_LABELS),
        format_func=_LENS_LABELS.get,
        selection_mode="multi",
        key="lens_seg",
    )
    for state_key in _LENS_LABELS:
        st.session_state[state_key] = state_key in (selected or [])


def _render_tuning_cockpit(shapes: dict[str, GameShape], focus_game: str) -> None:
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
                    "Game": ("▸ " if game == focus_game else "") + game,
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
        st.caption(
            "Thresholds live in `data/config/constellation_shapes.json` → `tuning`. "
            "Edit and rerun — the catalog reloads on file change, no restart. "
            "`variety_lambda` is the knob for a night that comes up all one class."
        )


meta = load_current_meta()
page_hero("THE CONSTELLATION", "Games", format_ts(meta.get("generated_at", "no run on record")))

offers = sport_filtered(load_current_offers()).reset_index(drop=True)
forecasts = sport_filtered(load_game_forecasts())
mods = load_pair_modifiers()
game_context = load_current_game_context()
ctxs = load_game_ctxs()
stories = sport_filtered(load_current_game_stories())
parlays = load_current_parlays()

# The picker (platform + game selectboxes side by side, then hero + game scripts full
# width) stays visible whether or not a slip is seeded; a live slip pins it to that slip's
# game (see _game_select).
legs = st.session_state[_LEGS]
shapes: dict[str, GameShape] = {}
if offers.empty and forecasts.empty:
    st.info("No current predictions. Run `sportstradamus prophecize` to generate offers.")
    focus_game = ""
else:
    st.session_state[_BUILDER] = "constellation"
    pcol, gcol = st.columns([1, 2])
    with pcol:
        platform = _platform_selector(offers)
    st.session_state[_PLATFORM] = platform
    st.session_state.entry_platform = platform
    size = st.session_state.get("entry_size", 2)
    # Max 4 has no single-leg payout proxy. Stars need a priced reference to be visible.
    if platform == "Sleeper" and size == POWER_MAX_SIZE:
        size = 2
    games = _candidate_games(offers, platform, forecasts)
    if not offers.empty:
        offers = price_board(offers, size)
    with gcol:
        focus_game, focus_date = _game_select(games, legs)
    if focus_game:
        group = offers.loc[game_date_mask(offers, focus_game, focus_date)]
        if not group.empty:
            league = str(group["League"].iloc[0])
            home, away = home_away(group)
        else:
            matching = forecasts.loc[game_date_mask(forecasts, focus_game, focus_date)]
            league, home, away = (
                matching[["League", "Home", "Away"]].iloc[0] if not matching.empty else ("", "", "")
            )
        # Dealt from the whole night — every league, every platform — so a game's shape
        # can't change under the user when they switch Underdog <-> Sleeper or narrow
        # the sport filter, and two games showing at once can't wear the same shape.
        shapes = load_slate_shapes(focus_date)
        strip = context_strip(game_context, game=focus_game, date=focus_date)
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
        _render_story(stories, platform, focus_game, focus_date, offers)

st.divider()
if focus_game and group.empty:
    st.caption("No offers for this game yet.")
    st.stop()
if focus_game:
    # The constellation and its wider lens must stay on the selected slate.
    offers = offers[offers["Date"].astype(str).eq(focus_date)]
    st.caption(
        f"Star EV uses {size}-pick {play_type_for(platform, size)}. The slip prices its actual size."
    )
    if st.toggle("Hide locked player stats", value=True, key="games_hide_locked"):
        offers = unlocked(offers, load_user_slips(), st.session_state[_EDIT_ID])
    _render_lens_toggles()
render_constellation_builder(
    offers,
    ctxs,
    mods,
    focus_game=focus_game,
    shape=shapes[focus_game].template if focus_game in shapes else None,
)
if shapes:
    _render_tuning_cockpit(shapes, focus_game)
    if credit := constellation_credit():
        st.caption(credit)

# Reconciler handoff: the Modifiers page defaults to the session rail, so the
# current slip arrives loaded. Two legs is the reconciler's minimum.
if len(st.session_state[_LEGS]) >= 2:
    st.page_link(
        "surfaces/lab_modifiers.py",
        label="Payout incorrect? Report it",
        icon=":material/report:",
    )
