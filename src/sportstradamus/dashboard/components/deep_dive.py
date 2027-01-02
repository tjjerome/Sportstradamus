"""Offer-detail dialog and navigation for the dashboard.

The evidence-chain view a user opens on any offer: a themed header (Cinzel kicker, the
team-ringed face, player + market, the side's arrow and line, the omen seal, gold rule), the
model's "case" (the per-offer ``Why``), a game-context strip of glyphs, and six icon tabs
(History, Model, Comps, Other stats, Correlated, Movement). Symbols carry the read and the
words they stand for sit in hover titles (DESIGN §3). The Comps / Other-stats tabs read the
``current_offer_details`` sidecar prerendered at ``prophecize`` time so the server never
recomputes them live; the Model tab draws the fit's distribution of the offer's player-market
from every ``current_offers`` row of it, any app, line and side, and its leg in the
``current_sim_legs`` sidecar, as an alt-line explorer over the offer app's own lines
(``deep_dive_ladder``); the Movement tab reads the ``current_line_movement``
snapshot, matched on Platform too, because each app moves its own line.
Game selections read their window's distribution from the fitted game snapshot.
Other lines draw their distribution from the raw simulation snapshot.
"""

import html
from collections.abc import Sequence

import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus.dashboard.assets import headshot_disc, headshot_uris
from sportstradamus.dashboard.columns import number_text
from sportstradamus.dashboard.components.deep_dive_ladder import render_model_tab
from sportstradamus.dashboard.components.deep_dive_model import (
    render_game_forecast,
    render_line_simulation,
)
from sportstradamus.dashboard.components.deep_dive_movement import render_movement_tab
from sportstradamus.dashboard.components.deep_dive_tabs import (
    CORR_TAB,
    REOPEN_TAB,
    render_comps_tab,
    render_corr_tab,
    render_history_tab,
    render_other_stats_tab,
)
from sportstradamus.dashboard.components.glyphs import game_shape_glyph
from sportstradamus.dashboard.components.hero import oracle_scroll, script_stats, tap_note
from sportstradamus.dashboard.data import (
    load_current_game_context,
    load_current_line_movement,
    load_current_offer_details,
    load_current_offers,
    load_current_sim_games,
    load_current_sim_legs,
    load_game_forecasts,
)
from sportstradamus.dashboard.legs import offer_subject
from sportstradamus.dashboard.narrative import (
    SHAPE_DISPLAY,
    SHAPE_HELP,
    bet_arrow,
    context_strip,
    team_mark,
)
from sportstradamus.dashboard.theme import (
    BORDER,
    GOLD,
    GRAY,
    GREEN,
    RED,
    RED_TEXT,
    TEXT,
    team_colors,
)
from sportstradamus.helpers.io import LINE_MOVEMENT_KEYS, SIM_GAME_KEYS, SIM_LEG_KEYS
from sportstradamus.prediction.team_legs import is_line

_DETAIL_KEY = ("League", "Date", "Player", "Market", "Opponent")

# Compact glyph for the one-line context strip — smaller than Tonight's cards.
_STRIP_GLYPH_SIZE = 22

# The omen seal's geometry in its 80-unit box: the gold bezel, then the win-chance ring and the
# span of the model's tick across it.
_SEAL_BEZEL_R = 37
_SEAL_RING_R = 30
_SEAL_RING_W = 5
_SEAL_TICK = (24, 36)
# The strip's win-chance ring, in px, and its radius in its 20-unit box.
_RING_PX = 18
_RING_R = 8

# A shield outline: the strip's mark for how the opponent's defense treats this stat (DVPOA).
_SHIELD = (
    f'<svg viewBox="0 0 12 14" width="11" height="13"><path d="M6 1 11 3v4c0 3-2.2 5.2-5 6'
    f'-2.8-.8-5-3-5-6V3Z" fill="none" stroke="{GRAY}" stroke-width="1.3"/></svg>'
)


def init_detail_state() -> None:
    """Initialise the session-state keys the detail dialog navigates with."""
    if "detail_stack" not in st.session_state:
        st.session_state.detail_stack = []
    if "last_grid_key" not in st.session_state:
        st.session_state.last_grid_key = None
    if "corr_nav" not in st.session_state:
        st.session_state.corr_nav = False


def drop_detail_on_page_change(state, page_id: str) -> None:
    """Close an offer-detail dialog left open when the active surface changes.

    ``detail_stack`` is global session state shared by every dialog-owning surface
    (Board, Games), so a dialog left open on one page would re-open the moment you
    return to another. The app entry calls this once per run with the active page id;
    within a page (id unchanged) the stack and its correlation-nav history survive
    across reruns.
    """
    if state.get("_active_page") != page_id:
        state["detail_stack"] = []
        state["last_grid_key"] = None
        state["_active_page"] = page_id


def _seal_ring(p: float, color: str) -> str:
    """The seal's ring filled clockwise from 12 o'clock to ``p`` of the way round."""
    track = (
        f'<circle cx="40" cy="40" r="{_SEAL_RING_R}" fill="none" stroke="{BORDER}" '
        f'stroke-width="{_SEAL_RING_W}"/>'
    )
    if pd.isna(p):
        return track
    return track + (
        f'<circle cx="40" cy="40" r="{_SEAL_RING_R}" fill="none" stroke="{color}" '
        f'stroke-width="{_SEAL_RING_W}" pathLength="100" '
        f'stroke-dasharray="{p * 100:.1f} 100" transform="rotate(-90 40 40)"/>'
    )


def omen_ring(ev: float, win: float, px: int) -> str:
    """The seal's ring alone at ``px`` square: filled to ``win``, green when ``ev`` clears 1."""
    ring = _seal_ring(win if pd.notna(ev) else np.nan, GREEN if ev >= 1 else RED)
    return f'<svg viewBox="6 6 68 68" width="{px}" height="{px}">{ring}</svg>'


def _seal_tick(p: float) -> str:
    """The model's own win chance as a gray tick across the ring."""
    if pd.isna(p):
        return ""
    angle = np.radians(p * 360 - 90)
    (x1, y1), (x2, y2) = ((40 + r * np.cos(angle), 40 + r * np.sin(angle)) for r in _SEAL_TICK)
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{GRAY}" '
        'stroke-width="2" stroke-linecap="round"/>'
    )


def _omen_seal(row: pd.Series) -> str:
    """The fitted EV inside a ring filled to the fitted win chance, under a gold bezel.

    The ring is green when the EV clears 1 and red below it, empty on a leg the fit did not
    price; a gray tick marks the model's own win chance, which a game selection does not
    carry. The model's numbers ride in the hover title.
    """
    ev, win = row["EV"], row["Fit Prob"]
    game = pd.notna(row.get("Game Market"))
    title = f"EV {number_text(ev, '.3f')} · Win {number_text(win, '.1%')}"
    tick = ""
    if not game:
        title += (
            f" · Model EV {number_text(row['Model EV'], '.2f')}"
            f" · Model win {number_text(row['Win Prob'], '.0%')}"
        )
        tick = _seal_tick(row["Win Prob"])
    ring = _seal_ring(win if pd.notna(ev) else np.nan, GREEN if ev >= 1 else RED)
    numeral = f"{ev:.3f}" if pd.notna(ev) else "—"
    return (
        f'<div class="omen-seal" title="{title}"><svg viewBox="0 0 80 80" width="80" height="80">'
        f'<circle cx="40" cy="40" r="{_SEAL_BEZEL_R}" fill="none" stroke="{GOLD}" '
        'stroke-opacity=".55"/>'
        f'<path d="M40 0 43 3 40 6 37 3Z" fill="{GOLD}"/>'
        f"{ring}{tick}"
        '<text x="40" y="42" text-anchor="middle" class="seal-ev">'
        f"{numeral}</text>"
        '<text x="40" y="55" text-anchor="middle" class="seal-win">'
        f"{number_text(win, '.0%')}</text></svg></div>"
    )


def _esc_field(row: pd.Series, key: str) -> str:
    """HTML-escaped ``row[key]``, or escaped ``"?"`` when absent."""
    return html.escape(str(row.get(key, "?")))


def _render_header(row: pd.Series) -> None:
    """Cinzel kicker, the team-ringed face, player and market, the side's arrow and line, the
    matchup's team marks, and the omen seal, over a gold rule.

    A line's label names its side, its line and its market, so it stands for the title alone.
    """
    league = str(row.get("League", ""))
    market = html.escape(str(row.get("Market Display", row.get("Market", "?"))))
    bet = _esc_field(row, "Bet")
    title = _esc_field(row, "Player")
    sub = (
        f'{market} <span class="detail-chip" title="{bet}">{bet_arrow(bet)}'
        f"{_esc_field(row, 'Line')}</span>"
    )
    face = ""
    if is_line(row):
        title, sub = html.escape(offer_subject(row)), ""
    else:
        ring = team_colors(league, str(row.get("Team", "")))[0]
        disc = headshot_disc(row["Player"], headshot_uris(pd.DataFrame([row])))
        face = f'<span class="shot-ring" style="--ring:{ring}">{disc}</span>'
    matchup = (
        f"{team_mark(league, str(row.get('Team', '?')))}<span>·</span>"
        f"{team_mark(league, str(row.get('Opponent', '?')))}"
    )
    st.markdown(
        f'<div class="detail-head">{face}<div class="detail-id">'
        f'<div class="celestial-kicker">◈ {html.escape(league)} · '
        f"{_esc_field(row, 'Platform')}</div>"
        f'<div class="detail-title">{title}</div>'
        f'<div class="detail-sub">{sub}</div>'
        f'<div class="detail-matchup">{matchup}</div></div>'
        f"{_omen_seal(row)}</div>"
        '<div class="detail-rule"></div>',
        unsafe_allow_html=True,
    )


def _render_case(row: pd.Series) -> None:
    """The case for the pick: the per-offer ``Why`` prose, then the figures behind its foresight.

    The prose carries no number, so an offer whose script read names a script shows the
    simulated chance of its side overall and inside that script.
    """
    why = row.get("Why")
    if isinstance(why, str) and why.strip():
        st.markdown(oracle_scroll(why), unsafe_allow_html=True)
    script = row.get("Script")
    if isinstance(script, str) and script:
        st.markdown(
            script_stats(
                "Sim chance",
                row["Sim Prob"],
                script,
                row["Script Team"],
                row["Script Mark"],
                row["Script Prob"],
            ),
            unsafe_allow_html=True,
        )


def _lean_color(delta: float, bet: str) -> str:
    """Green where ``delta`` leans the bet's way (up for an Over, down for an Under)."""
    if delta == 0:
        return GRAY
    # The strip's figures are small text on a panel, where RED falls short of AA.
    return GREEN if (delta > 0) == (bet == "Over") else RED_TEXT


def _strip_cell(title: str, face: str) -> str:
    """One mark of the context strip, its words on hover and, by a tap or Enter, under it."""
    return tap_note(f'<span title="{title}">{face}</span>', title)


def _total_cell(row: pd.Series, strip: dict | None) -> str:
    """Σ and the implied team total, then its move off the season's average, arrowed."""
    ou = row.get("O/U")
    if not (pd.notna(ou) and isinstance(ou, int | float)):
        return _strip_cell("Implied team total", "Σ —")
    delta = ""
    if strip and not pd.isna(strip["baseline_total"]):
        move = ou - strip["baseline_total"] / 2
        arrow = "▲" if move >= 0 else "▼"
        color = _lean_color(move, str(row.get("Bet")))
        delta = f'<span style="color:{color}">{arrow}{abs(move):.1f}</span>'
    return _strip_cell("Implied team total, vs its season average", f"Σ {ou:.1f}{delta}")


def _win_cell(row: pd.Series) -> str:
    """The moneyline's chance the row's team wins, as a filled ring."""
    p = row["Moneyline"]
    title = f"{_esc_field(row, 'Team')} win chance"
    if pd.isna(p):
        return _strip_cell(title, "◯ —")
    ring = (
        f'<svg viewBox="0 0 20 20" width="{_RING_PX}" height="{_RING_PX}">'
        f'<circle cx="10" cy="10" r="{_RING_R}" fill="none" stroke="{BORDER}" stroke-width="3"/>'
        f'<circle cx="10" cy="10" r="{_RING_R}" fill="none" stroke="{TEXT}" stroke-width="3" '
        f'pathLength="100" stroke-dasharray="{p * 100:.1f} 100" '
        'transform="rotate(-90 10 10)"/></svg>'
    )
    return _strip_cell(title, f"{ring}{p:.0%}")


def _defense_cell(row: pd.Series) -> str:
    """The shield and how far the opponent's defense lets this stat run over its average."""
    title = "Opponent defense vs position"
    v = row.get("DVPOA")
    if not (pd.notna(v) and isinstance(v, int | float)):
        return _strip_cell(title, f"{_SHIELD}—")
    color = _lean_color(v, str(row.get("Bet")))
    return _strip_cell(title, f'{_SHIELD}<span style="color:{color}">{v * 100:+.1f}%</span>')


def _render_context_strip(row: pd.Series, game_context: pd.DataFrame) -> None:
    strip = context_strip(
        game_context,
        league=row.get("League", ""),
        game=row.get("Game", ""),
        date=row.get("Date", ""),
    )
    shape = strip["shape"] if strip else None
    shape_title = f"{SHAPE_DISPLAY.get(str(shape), '')}: {SHAPE_HELP}"
    glyph = (
        tap_note(
            f'<span title="{shape_title}" role="img" aria-label="{shape_title}">'
            f"{game_shape_glyph(str(shape), size=_STRIP_GLYPH_SIZE)}</span>",
            shape_title,
        )
        if shape
        else ""
    )
    st.markdown(
        f'<div class="detail-strip">{_total_cell(row, strip)}{_win_cell(row)}'
        f"{glyph}{_defense_cell(row)}</div>",
        unsafe_allow_html=True,
    )


def _detail_rows(row: pd.Series, frame: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """The rows of a snapshot matching this offer on ``keys``.

    Compared as text: the snapshots keep a key in different dtypes.
    """
    mask = pd.Series(True, index=frame.index)
    for col in keys:
        mask &= frame[col].astype(str) == str(row.get(col))
    return frame[mask]


def _detail_row(
    row: pd.Series, frame: pd.DataFrame, keys: Sequence[str] = _DETAIL_KEY
) -> pd.Series | None:
    """The row of a per-offer snapshot matching this offer on ``keys``, or ``None``."""
    if frame.empty:
        return None
    sub = _detail_rows(row, frame, keys)
    return sub.iloc[0] if not sub.empty else None


def close_detail() -> None:
    """Empty the dialog's stack when its own close button dismisses it.

    ``last_grid_key`` stays: the Board's row is still selected, and forgetting it would read
    that selection as a new click and open the offer again.
    """
    st.session_state.detail_stack = []


@st.dialog("◈", width="large", on_dismiss=close_detail)
def show_detail(row: pd.Series, filtered: pd.DataFrame) -> None:
    """The offer-detail dialog for ``row``; ``filtered`` is the pool its Correlated tab draws on."""
    if len(st.session_state.detail_stack) > 1 and st.button(
        "Back", icon=":material/arrow_back:", key="detail_back", help="Back", type="tertiary"
    ):
        st.session_state.detail_stack.pop()
        st.rerun()
    _render_header(row)
    if pd.notna(row.get("Game Market")):
        game = _detail_row(row, load_game_forecasts(), [*SIM_GAME_KEYS, "Game ID"])
        render_game_forecast(row, game)
        return
    _render_case(row)
    _render_context_strip(row, load_current_game_context())

    movement = _detail_row(row, load_current_line_movement(), LINE_MOVEMENT_KEYS)
    if is_line(row):
        render_line_simulation(row, _detail_row(row, load_current_sim_games(), SIM_GAME_KEYS))
        (movement_tab,) = st.tabs([":material/timeline:"])
        with movement_tab:
            render_movement_tab(movement, row)
        return
    detail = _detail_row(row, load_current_offer_details())
    # The board's filters can leave out the player-market's other lines and app: its curve
    # spans every row of it in the snapshot.
    player_market = _detail_rows(row, load_current_offers(), SIM_LEG_KEYS)
    leg = _detail_row(row, load_current_sim_legs(), SIM_LEG_KEYS)
    tabs = st.tabs(
        [
            ":material/history:",
            ":material/ssid_chart:",
            ":material/group:",
            ":material/insights:",
            CORR_TAB,
            ":material/timeline:",
        ],
        default=st.session_state.pop(REOPEN_TAB, None),
    )
    with tabs[0]:
        render_history_tab(row)
    with tabs[1]:
        render_model_tab(row, player_market, leg)
    with tabs[2]:
        render_comps_tab(detail, row)
    with tabs[3]:
        render_other_stats_tab(detail, row)
    with tabs[4]:
        render_corr_tab(row, filtered)
    with tabs[5]:
        render_movement_tab(movement, row)
