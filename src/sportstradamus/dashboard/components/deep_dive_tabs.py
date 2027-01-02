"""The History, Comps, Other-stats and Correlated tab bodies of the offer-detail dialog
(the Model tab is ``deep_dive_ladder``, the Movement tab ``deep_dive_movement``).

``deep_dive.show_detail`` builds the header/case/context strip and the ``st.tabs``
shell, then calls the four public renderers here. The Comps / Other-stats tabs read the
``current_offer_details`` sidecar prerendered at ``prophecize`` time and draw each row as a
name, a graphic and a numeral, the row's other figures in its hover title; the Correlated tab
prices each player partner beside the offer live through the slip rail's copula scorer
(``slip_engine.score_slip``) and lists the best pairs by their fitted EV, then the team,
matchup and game lines it correlates with by their lift. An empty tab shows one faint mark.
"""

import html
import json
from decimal import Decimal

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.columns import number_text
from sportstradamus.dashboard.components.deep_dive_charts import (
    build_h2h_history,
    build_recent_history,
    history_chart,
)
from sportstradamus.dashboard.components.hero import empty_mark
from sportstradamus.dashboard.components.slip_state import (
    add_to_simple_slip,
    holds_other_app,
    notify,
)
from sportstradamus.dashboard.components.spark_svg import trend_svg
from sportstradamus.dashboard.data import (
    GAMELOG_SCHEMA,
    load_pair_modifiers,
    load_pair_rho,
    load_stat_tooltips,
)
from sportstradamus.dashboard.legs import find_offer_idx, offer_subject
from sportstradamus.dashboard.narrative import team_mark
from sportstradamus.dashboard.theme import (
    BORDER,
    DIVERGING_COLORS,
    GOLD,
    GRAY,
    GREEN,
    RED,
    SEQUENTIAL_COLORS,
)
from sportstradamus.leg_schema import build_leg, leg_label
from sportstradamus.prediction.team_legs import is_line
from sportstradamus.strategies.slip_engine import SlipScore, score_slip

# Comps-tab deviation bars: the diverging ramp's buckets as grid.py cuts them (DESIGN §4), so a
# bar reads the way a painted cell does elsewhere. Only the tails take a hue (red below the
# comp's own average, blue above), the near-neutral middle stays gray. The ramp's mid steps,
# not its darkest ends, so a bar keeps its contrast on the dark surface.
_NEG_STRONG, _NEG = DIVERGING_COLORS[1], DIVERGING_COLORS[2]
_POS, _POS_STRONG = DIVERGING_COLORS[6], DIVERGING_COLORS[7]
_HEAT_STRONG_FRAC = 0.6
_HEAT_NEUTRAL_FRAC = 0.2
# A deviation bar's box (px): it grows from the centre, so either side gets half less a margin.
_BAR_W, _BAR_H = 140, 10

# Other-stats percentile meter: a SEQUENTIAL_COLORS fill (magnitude, not good/bad — a high
# turnovers percentile is not "good"), never gold (DESIGN §2: gold is never a data mark). Step 4
# of the ramp reads clearly against the border-token track while steering clear of the
# primary-button blue (SEQUENTIAL_COLORS[6]). A tick marks the median.
_METER_FILL = SEQUENTIAL_COLORS[3]
_METER_W, _METER_H = 110, 8

# The Correlated tab's pair-EV bar spans this far either side of an even 1.0 before it pins.
_EV_REACH = 0.25
_EV_BAR_W = 64

# Partners listed per side in the Correlated tab: under the fitted EV most pairs price
# below 1, so the tab ranks instead of filtering, and the best few fit the dialog unscrolled.
# The cap counts player pairs and lines together.
_CORR_PARTNERS_SHOWN = 5

# The correlated tab's label, and the session key a press there leaves it under when it reruns
# the whole page: that run builds the dialog anew, which would open on its first tab.
CORR_TAB = ":material/hub:"
REOPEN_TAB = "detail_reopen_tab"


def _decode(detail: pd.Series | None, col: str):
    """Parse a sidecar JSON column. ``[]`` when absent/empty; the payload otherwise
    (a list for comps/other_stats, a single dict for volume_trend, ``None`` for null).
    """
    if detail is None:
        return []
    raw = detail.get(col)
    return json.loads(raw) if isinstance(raw, str) and raw else []


def _heat_color(value: float, span: float) -> str:
    """The diverging-ramp color of a signed ``pct_diff`` (center 0), gray in the neutral band."""
    if value <= -_HEAT_STRONG_FRAC * span:
        return _NEG_STRONG
    if value <= -_HEAT_NEUTRAL_FRAC * span:
        return _NEG
    if value < _HEAT_NEUTRAL_FRAC * span:
        return GRAY
    if value < _HEAT_STRONG_FRAC * span:
        return _POS
    return _POS_STRONG


def _deviation_bar(value: float, span: float) -> str:
    """A bar from the centre rule, its length ``value``'s share of ``span``, in its bucket's hue."""
    mid = _BAR_W / 2
    end = mid + value / span * (mid - 2) if span else mid
    x, w = min(mid, end), abs(end - mid)
    return (
        f'<svg viewBox="0 0 {_BAR_W} {_BAR_H}" width="{_BAR_W}" height="{_BAR_H}">'
        f'<line x1="{mid}" y1="0" x2="{mid}" y2="{_BAR_H}" stroke="{BORDER}"/>'
        f'<rect x="{x:.1f}" y="1" width="{w:.1f}" height="{_BAR_H - 2}" rx="2" '
        f'fill="{_heat_color(value, span)}"/></svg>'
    )


def _comps_html(comps: list[dict], opp: str) -> str:
    """One row per comp, closest first: name, deviation bar, signed %; games and the comp's
    average against ``opp`` in the row's hover title.
    """
    span = float(max(abs(c["pct_diff"]) for c in comps))
    rows = "".join(
        f'<div class="detail-row" style="grid-template-columns:1fr {_BAR_W}px 52px" '
        f'title="{c["n_games"]} games · {c["avg_vs_opp"]:.1f} vs {html.escape(opp)}">'
        f"<span>{html.escape(c['comp'])}</span>{_deviation_bar(c['pct_diff'], span)}"
        f'<span class="num">{c["pct_diff"] * 100:+.0f}%</span></div>'
        for c in comps
    )
    return f'<div class="detail-rows">{rows}</div>'


def render_comps_tab(detail: pd.Series | None, row: pd.Series) -> None:
    """KNN comps who faced this opponent, each against their own 300-day norm."""
    comps = _decode(detail, "comps_vs_opp")
    opp = str(row.get("Opponent", ""))
    if not comps:
        empty_mark(f"No comps vs {opp}")
        return
    # comps_vs_opponent already returns closest-comp-first (KNN order); preserve it.
    st.markdown(
        f'<div class="detail-matchup">{team_mark(str(row.get("League", "")), opp)}</div>'
        f"{_comps_html(comps, opp)}",
        unsafe_allow_html=True,
    )


def _meter_svg(percentile: float) -> str:
    """A horizontal percentile meter: the fill's width is the percentile, a tick at the median."""
    fill = _METER_W * percentile
    mid = _METER_W / 2
    return (
        f'<svg viewBox="0 0 {_METER_W} {_METER_H}" width="100%" height="{_METER_H}" '
        'preserveAspectRatio="none">'
        f'<rect width="{_METER_W}" height="{_METER_H}" rx="3" fill="{BORDER}"/>'
        f'<rect width="{fill:.1f}" height="{_METER_H}" rx="3" fill="{_METER_FILL}"/>'
        f'<line x1="{mid}" y1="0" x2="{mid}" y2="{_METER_H}" stroke="{GRAY}"/></svg>'
    )


def _stat_row(entry: dict, tooltip: str | None) -> str:
    """Stat name, value, percentile meter and recent trend, the figures' words in hover titles."""
    pct = entry.get("percentile")
    meter = ""
    if pct is not None:
        meter = (
            f'<span title="{pct * 100:.0f}th percentile at the position">{_meter_svg(pct)}</span>'
        )
    series = entry.get("series")
    trend = f'<span class="trend">{trend_svg(series, "Recent games")}</span>' if series else ""
    name = html.escape(entry["stat"])
    tip = f' title="{html.escape(tooltip)}"' if tooltip else ""
    return (
        '<div class="detail-row stat-row">'
        f'<span class="stat-name"{tip}>{name}</span>'
        f'<span class="num">{entry["value"]:.3g}</span>{meter}{trend}</div>'
    )


def render_other_stats_tab(detail: pd.Series | None, row: pd.Series) -> None:
    """Volume trend plus supporting stats, each with a same-position percentile meter."""
    volume = _decode(detail, "volume_trend")
    volume = volume if isinstance(volume, dict) else None
    others = _decode(detail, "other_stats")
    if not volume and not others:
        empty_mark("No supporting stats")
        return
    tips = load_stat_tooltips().get(row.get("League", ""), {})
    rows = "".join(
        _stat_row(entry, tips.get(entry["stat"])) for entry in ([volume] if volume else []) + others
    )
    st.markdown(f'<div class="detail-rows">{rows}</div>', unsafe_allow_html=True)


def ranked_partners(
    items: list[dict],
    filtered: pd.DataFrame,
    focus_leg: dict,
    pair_rho: dict,
    mods: dict,
    platform: str | None,
) -> list[tuple[dict, int, SlipScore | None]]:
    """``(item, offer_idx, pair score)`` for the best partners: player pairs by pair EV,
    then lines by lift.

    Resolves each partner back to its offer row (``find_offer_idx`` pinned to the
    displayed offer's book). A player partner is priced as the two-leg pair the slip rail
    would build; one the platform refuses beside the focus, or one the fit did not price,
    has no pair EV and stays out. A team, matchup or game line enters no two-leg entry (an
    app takes a line only beside two or more players), so it comes back with no pair score,
    after the priced pairs, highest ``mult`` (the snapshot's both-hit lift) first. A partner
    that isn't in the current grid (``idx is None``, e.g. a Board selection narrower than
    the offer pool) stays out. At most ``_CORR_PARTNERS_SHOWN`` come back.
    """
    priced, lines = [], []
    for item in items:
        idx = find_offer_idx(item, filtered, platform=platform)
        if idx is None:
            continue
        partner = filtered.loc[idx]
        if is_line(partner):
            lines.append((item, idx, None))
            continue
        pair = score_slip(
            [focus_leg, build_leg(partner)],
            pair_rho,
            mods,
            platform=platform or "",
            bankroll=Decimal("0"),
        )
        if not pair.banned and pair.ev is not None:
            priced.append((item, idx, pair))
    priced.sort(key=lambda entry: entry[2].ev, reverse=True)
    lines.sort(key=lambda entry: entry[0]["mult"], reverse=True)
    return (priced + lines)[:_CORR_PARTNERS_SHOWN]


def _pair_ev_html(pair: SlipScore) -> str:
    """The pair's EV as a bar off an even 1.0 (green above, red below) and its numeral; the
    Model EV in the hover title.
    """
    mid = _EV_BAR_W / 2
    lean = max(-_EV_REACH, min(_EV_REACH, pair.ev - 1)) / _EV_REACH * (mid - 1)
    color = GREEN if pair.ev >= 1 else RED
    return (
        f'<div class="detail-row" style="grid-template-columns:{_EV_BAR_W}px 40px;border:0;'
        f'padding:4px 0" title="Pair EV {pair.ev:.2f} · Model EV {number_text(pair.model_ev, ".2f")}">'
        f'<svg viewBox="0 0 {_EV_BAR_W} 8" width="{_EV_BAR_W}" height="8">'
        f'<line x1="{mid}" y1="0" x2="{mid}" y2="8" stroke="{BORDER}"/>'
        f'<rect x="{min(mid, mid + lean):.1f}" y="1" width="{abs(lean):.1f}" height="6" rx="2" '
        f'fill="{color}"/></svg><span class="num">{pair.ev:.2f}</span></div>'
    )


def _lift_html(item: dict, partner: pd.Series) -> str:
    """A line's lift on the slip's both-hit chance, in the correlation's gold ∿ (DESIGN §2)."""
    return (
        f'<div title="Lift ×{item["mult"]:.2f} · Leg EV {number_text(partner["EV"], ".2f")}" '
        f"style=\"font-family:'IBM Plex Mono',monospace;color:{GOLD};padding:4px 0\">"
        f"∿×{item['mult']:.2f}</div>"
    )


def _render_corr_cards(
    ranked: list[tuple[dict, int, SlipScore | None]],
    heading: str,
    filtered: pd.DataFrame,
    tab_key_prefix: str,
) -> None:
    """Render one correlated-partner group under ``heading``, a team mark.

    ``ranked`` are the partners ``ranked_partners`` already resolved to their offer rows, so
    the row's view/add lookup is fixed to the displayed offer's own book (``find_correlation``
    runs once per platform; ``filtered`` can hold both books for a game, so the resolution is
    pinned). A pair draws its EV bar; a line, which has no pair price, its lift. The label
    reads off the offer row: the stored partner record has no market level, so it would label
    a line as a player's prop.
    """
    if not ranked:
        return
    st.markdown(f'<div class="detail-matchup">{heading}</div>', unsafe_allow_html=True)
    for i, (item, idx, pair) in enumerate(ranked):
        partner = filtered.loc[idx]
        col1, col2, col3, col4 = st.columns([4, 2, 1, 1], vertical_alignment="center")
        col1.markdown(leg_label(build_leg(partner)))
        col2.markdown(
            _lift_html(item, partner) if pair is None else _pair_ev_html(pair),
            unsafe_allow_html=True,
        )
        if col3.button(
            "Open",
            icon=":material/arrow_forward:",
            help="Open",
            key=f"{tab_key_prefix}_view_{i}",
            type="tertiary",
        ):
            st.session_state.detail_stack.append(idx)
            st.session_state.corr_nav = True
            st.rerun()
        if col4.button(
            "Add to slip",
            icon=":material/add:",
            help="Add to slip",
            key=f"{tab_key_prefix}_slip_{i}",
            type="tertiary",
            disabled=holds_other_app(partner["Platform"]),
        ):
            subject = offer_subject(partner)
            if add_to_simple_slip(partner):
                # A press in the dialog reruns the dialog alone, and the slip's count is drawn
                # on the page behind it.
                notify(f"Added {subject} to slip")
                st.session_state[REOPEN_TAB] = CORR_TAB
                st.rerun()
            st.toast(f"{subject} is already in the slip")


def _select_history_df(
    hist_df: pd.DataFrame, h2h_df: pd.DataFrame, league: str, opponent: str, player: str
) -> pd.DataFrame:
    if hist_df.empty or league == "NFL" or h2h_df.empty:
        return hist_df
    filter_opt = st.segmented_control(
        "Filter by opponent",
        options=["All games", f"vs {opponent}"],
        default="All games",
        required=True,
        key=f"h2h_filter_{league}_{player}_{opponent}",
        label_visibility="collapsed",
    )
    return h2h_df if filter_opt == f"vs {opponent}" else hist_df


def render_history_tab(row: pd.Series) -> None:
    """Recent-history sparkline, with an opponent filter when a H2H sample exists."""
    stat_key = row.get("Stat") or row.get("Market")
    line = row.get("Line")
    league = row.get("League", "")
    opponent = row.get("Opponent", "")
    schema = GAMELOG_SCHEMA.get(league, {})

    hist_df = pd.DataFrame()
    h2h_df = pd.DataFrame()
    if stat_key and schema:
        hist_df = build_recent_history(row, league, stat_key, line, schema)
        if league != "NFL" and opponent:
            h2h_df = build_h2h_history(row, league, stat_key, line, opponent, schema)

    display_df = _select_history_df(hist_df, h2h_df, league, opponent, row["Player"])
    if not display_df.empty:
        st.altair_chart(history_chart(display_df, line), width="stretch")
    elif hist_df.empty:
        empty_mark("No history")


def render_corr_tab(row: pd.Series, filtered: pd.DataFrame) -> None:
    """Same-team and opponent partners: each side's best pairs by fitted EV, then its lines."""
    # A parquet round-trip decodes a list<struct> cell to a numpy ndarray, not a
    # list — `x or []` on a >1-element ndarray raises (ambiguous truth value), so
    # branch on identity and convert explicitly instead of relying on truthiness.
    raw_same = row.get("Corr Same")
    raw_opp = row.get("Corr Opp")
    same_items = [] if raw_same is None else list(raw_same)
    opp_items = [] if raw_opp is None else list(raw_opp)
    platform = row.get("Platform")
    focus_leg = build_leg(row)
    pair_rho = load_pair_rho()
    mods = load_pair_modifiers()
    same = ranked_partners(same_items, filtered, focus_leg, pair_rho, mods, platform)
    opp = ranked_partners(opp_items, filtered, focus_leg, pair_rho, mods, platform)
    league = str(row.get("League", ""))
    _render_corr_cards(same, team_mark(league, str(row["Team"])), filtered, "corr_same")
    _render_corr_cards(opp, team_mark(league, str(row["Opponent"])), filtered, "corr_opp")
    if not same and not opp:
        empty_mark("No correlated legs")
