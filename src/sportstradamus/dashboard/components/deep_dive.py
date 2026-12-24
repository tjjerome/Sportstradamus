"""Offer-detail dialog and navigation for the dashboard.

The evidence-chain view a user opens on any offer: a themed header (Cinzel kicker,
player + market, side line, EV badge, gold rule), the model's "case"
(the per-offer ``Why``), a one-line game-context strip, and six tabs (History, Model, Comps,
Other stats, Correlated, Movement). The Comps / Other-stats tabs read the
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
    render_comps_tab,
    render_corr_tab,
    render_history_tab,
    render_other_stats_tab,
)
from sportstradamus.dashboard.components.glyphs import game_shape_glyph
from sportstradamus.dashboard.components.hero import script_stats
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
from sportstradamus.dashboard.narrative import SHAPE_HELP, bet_arrow, context_strip
from sportstradamus.dashboard.theme import GOLD, GRAY
from sportstradamus.helpers.io import LINE_MOVEMENT_KEYS, SIM_GAME_KEYS, SIM_LEG_KEYS
from sportstradamus.prediction.team_legs import is_line

_DETAIL_KEY = ("League", "Date", "Player", "Market", "Opponent")

# Compact glyph for the one-line context strip — smaller than Tonight's cards.
_STRIP_GLYPH_SIZE = 22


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


def _ev_badge(row: pd.Series) -> str:
    """The fitted EV and win chance over the model's own claim; a leg the fit did not
    price shows no EV of its own.
    """
    if pd.notna(row.get("Game Market")):
        ev = f"EV {row['EV']:.3f}" if pd.notna(row["EV"]) else "No EV"
        return f"**{ev}** · Win {number_text(row['Fit Prob'], '.1%')}"
    model = (
        f":gray[Model EV {number_text(row['Model EV'], '.2f')} · "
        f"Model win {number_text(row['Win Prob'], '.0%')}]"
    )
    if pd.isna(row["EV"]):
        return f"**No EV**  \n{model}"
    return f"**EV {row['EV']:.3f}** · Win {row['Fit Prob']:.0%}  \n{model}"


def _esc_field(row: pd.Series, key: str) -> str:
    """HTML-escaped ``row[key]``, or escaped ``"?"`` when absent."""
    return html.escape(str(row.get(key, "?")))


def _render_header(row: pd.Series) -> None:
    """Themed-workbench header: Cinzel kicker, Plex name + market, side line, gold rule.

    A line's label names its side, its line and its market, so it stands for the title and
    its side line is the game alone.
    """
    market = html.escape(str(row.get("Market Display", row.get("Market", "?"))))
    bet = _esc_field(row, "Bet")
    arrow = bet_arrow(bet) if bet in ("Over", "Under") else ""
    title = f"{_esc_field(row, 'Player')} — {market}"
    side = f"{arrow} {bet} {_esc_field(row, 'Line')} · "
    if is_line(row):
        title, side = html.escape(offer_subject(row)), ""
    face = "" if is_line(row) else headshot_disc(row["Player"], headshot_uris(pd.DataFrame([row])))
    head, badge = st.columns([4, 1])
    head.markdown(
        f'<div style="display:flex;align-items:center">{face}<div>'
        f'<div class="celestial-kicker">◈ {_esc_field(row, "League")} · '
        f"{_esc_field(row, 'Platform')}</div>"
        f'<div style="font-size:19px;font-weight:700;margin:2px 0 1px">{title}</div>'
        f'<div style="color:{GRAY};font-size:13px">{side}'
        f"{_esc_field(row, 'Team')} vs "
        f"{_esc_field(row, 'Opponent')}</div></div></div>",
        unsafe_allow_html=True,
    )
    badge.markdown(_ev_badge(row))
    st.markdown(
        f'<hr style="height:1px;border:0;margin:10px 0 4px;'
        f'background:linear-gradient(90deg,{GOLD},transparent)">',
        unsafe_allow_html=True,
    )


def _render_case(row: pd.Series) -> None:
    """The case for the pick: the per-offer ``Why`` prose, then the figures behind its foresight.

    The prose carries no number, so an offer whose script read names a script shows the
    simulated chance of its side overall and inside that script.
    """
    why = row.get("Why")
    if isinstance(why, str) and why.strip():
        st.info(why)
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


def _pct(v) -> str:
    return f"{v * 100:+.1f}%" if pd.notna(v) and isinstance(v, int | float) else "N/A"


def _team_total_text(ou, strip: dict | None) -> str:
    """``"88.2 team total (+3.1)"`` — implied team total and its delta vs the season avg."""
    if not (pd.notna(ou) and isinstance(ou, int | float)):
        return "team total N/A"
    if strip and not pd.isna(strip["baseline_total"]):
        return f"{ou:.1f} team total ({ou - strip['baseline_total'] / 2:+.1f})"
    return f"{ou:.1f} team total"


def _win_prob_text(row: pd.Series) -> str:
    """``"MIA 10% win prob"``: the moneyline's chance that the row's team wins.

    ``"win prob N/A"`` where no book quoted one.
    """
    if pd.isna(row["Moneyline"]):
        return "win prob N/A"
    return f"{_esc_field(row, 'Team')} {row['Moneyline']:.0%} win prob"


def _render_context_strip(row: pd.Series, game_context: pd.DataFrame) -> None:
    strip = context_strip(game_context, game=row.get("Game", ""), date=row.get("Date", ""))
    shape = strip["shape"] if strip else None
    glyph = (
        game_shape_glyph(str(shape), size=_STRIP_GLYPH_SIZE)
        if shape
        else f'<span style="color:{GRAY}">shape N/A</span>'
    )
    st.markdown(
        f'<div title="{SHAPE_HELP}" style="font-family:\'IBM Plex Mono\',monospace;'
        f"color:{GRAY};font-size:12px;display:flex;align-items:center;gap:8px;"
        f'flex-wrap:wrap;margin:2px 0 6px">'
        f"<span>{_team_total_text(row.get('O/U'), strip)}</span><span>·</span>"
        f"<span>{_win_prob_text(row)}</span><span>·</span>"
        f"{glyph}<span>·</span>"
        f"<span>DVPOA {_pct(row.get('DVPOA'))}</span></div>",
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


def _render_nav() -> None:
    nav = st.columns([1, 1, 6])
    if nav[0].button("Close", icon=":material/close:"):
        st.session_state.detail_stack = []
        st.session_state.last_grid_key = None
        st.rerun()
    if len(st.session_state.detail_stack) > 1:
        if nav[1].button("Back", icon=":material/arrow_back:"):
            st.session_state.detail_stack.pop()
            st.rerun()


@st.dialog("Offer detail", width="large")
def show_detail(row: pd.Series, filtered: pd.DataFrame) -> None:
    """The offer-detail dialog for ``row``; ``filtered`` is the pool its Correlated tab draws on."""
    _render_nav()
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
        (movement_tab,) = st.tabs([":material/timeline: Movement"])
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
            ":material/history: History",
            ":material/query_stats: Model",
            ":material/group: Comps",
            ":material/insights: Other stats",
            ":material/hub: Correlated",
            ":material/timeline: Movement",
        ]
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
