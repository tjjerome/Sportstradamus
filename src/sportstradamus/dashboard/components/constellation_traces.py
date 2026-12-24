"""What a star says and how it is drawn — the constellation's traces and their text.

``constellation.py`` orchestrates the figure; this module owns the pieces it and
the lenses draw with: the caption, hover text and card fields a node carries
(:func:`star_label`, :func:`node_info`, :func:`card_row`), the main map's star traces
(:func:`add_star_traces`; a game line's two-team stars ride one of their own) and edge
records, the two team tags, the blank locked frame, and the one EV scale the main map and
the deeper lens's tier both rank themselves by (:func:`ev_scale`). Nothing here decides
where a star sits — positions arrive from ``constellation_spring``,
``constellation_slate`` and the lens modules.
"""

from __future__ import annotations

from collections.abc import Container, Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go

from sportstradamus.dashboard.columns import number_text
from sportstradamus.dashboard.components.constellation_spacing import X_RANGE, Y_RANGE
from sportstradamus.dashboard.theme import GRAY, GREEN, RED, team_name
from sportstradamus.helpers import market_display_name, platform_payout
from sportstradamus.leg_schema import (
    build_leg,
    leg_field,
    leg_field_float,
    leg_label,
    leg_level,
    line_teams,
)

_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}

# Star size scales with the leg's EV, from the lowest to the highest EV drawn with it.
SIZE_MIN = 14
SIZE_MAX = 38
# A candidate (not-in-slip) star keeps most of its team hue — only a light blend toward
# gray plus reduced opacity marks it not yet added. The old 0.55/0.45 crushed dark
# franchise colors to near-gray, so candidates read as a colorless field.
INACTIVE_DESAT = 0.35
INACTIVE_ALPHA = 0.60
# Flat stroke width for the Over/Under border, every tier — matches the module's
# other flat stroke constants (_EDGE_WIDTH_MIN) rather than scaling with star size.
BET_BORDER_WIDTH = 1.5
# A star no model priced (every line) makes no Over/Under call, so its border draws
# nothing; a clear stroke keeps the trace's one border width.
NO_CALL_BORDER = "rgba(0,0,0,0)"

_EDGE_WIDTH_MIN = 1.0
_EDGE_WIDTH_SPAN = 6.0  # width at |ρ|=1 ≈ 7px; weak ties stay hairlines for contrast
_EDGE_ALPHA_MIN = 0.25
# The whole correlation web is drawn barely-there at this alpha so the structure reads
# before any leg is added without drowning the field; a tie whose both endpoints are in
# the slip brightens to full gold (edge_record), well above this base.
EDGE_BASE_ALPHA = 0.03
FIG_HEIGHT = 380
LABEL_FONT_SIZE = 11  # active-star caption — small enough to fit in a dense game

# Phase M touch floors: a fingertip needs ~22px; the label lifts with it. The EV
# ordering (size = EV) survives — the floor compresses the range, never reorders it.
SIZE_MIN_MOBILE = 22
LABEL_FONT_SIZE_MOBILE = 13
_ACTIVE_LABEL_COLOR = "#C7CEDA"  # in-slip captions read brighter than gray candidate labels
PLAYER_SYMBOL = "star"
LINE_SYMBOL = "star-diamond"  # owner 12-19: a team, matchup or game line reads apart from a player

# Cinzel team tags framing the two sides of the map (docs/mockups/p8-games.html .teamtag).
_TAG_LEFT_COLOR = "#e2909b"  # team[0] tag — warm, left side
_TAG_RIGHT_COLOR = "#8ea6c9"  # team[1] tag — cool, right side


def _last_name(player: str) -> str:
    parts = player.split()
    while len(parts) > 1 and parts[-1].rstrip(".").lower() in _NAME_SUFFIXES:
        parts.pop()
    return parts[-1] if parts else player


def _bet_word(bet) -> str:
    return "Over" if str(bet).lower().startswith("o") else "Under"


def bet_color(bet_word: str) -> str:
    """GREEN for an Over call, RED for Under — never gold (DESIGN.md §4a)."""
    return GREEN if bet_word == "Over" else RED


def star_symbols(info: Mapping[str, dict], keys: Sequence[str]) -> list[str]:
    """Each star's marker symbol: a team, matchup or game line is a four-point diamond star."""
    return [LINE_SYMBOL if info[k]["level"] != "player" else PLAYER_SYMBOL for k in keys]


def bet_marker_line(info: Mapping[str, dict], keys: Sequence[str]) -> dict:
    """Marker ``line`` style for a trace's Over/Under border, keyed off each key's ``border``."""
    return {"color": [info[k]["border"] for k in keys], "width": BET_BORDER_WIDTH}


def _market_name(leg: Mapping) -> str:
    """The Board's name for this leg's market, resolved per leg.

    The *wider* lens can put two leagues' games on one map, and the same slug
    reads differently in each.
    """
    return market_display_name(
        str(leg_field(leg, "league", "") or ""), str(leg_field(leg, "market"))
    )


def star_label(leg: Mapping) -> str:
    """Compact star caption: ``Lastname Market o/u Line`` (e.g. ``Brunson Points o25.5``).

    ``leg`` is a canonical lowercase leg or a raw uppercase ``current_offers``
    row — ``leg_field`` bridges the two shapes (the constellation draws both a
    game's candidate pool and the slip's own legs on one map). A team, matchup or
    game line names no player, so it reads as the slip names it (``leg_label``).
    """
    if leg_level(leg) != "player":
        return leg_label(leg if "market" in leg else build_leg(leg))
    ou = "o" if _bet_word(leg_field(leg, "bet")) == "Over" else "u"
    last_name = _last_name(str(leg_field(leg, "player")))
    return f"{last_name} {_market_name(leg)} {ou}{float(leg_field(leg, 'line')):.10g}"


def _number(value) -> float | None:
    """A leg's number, or None where it is blank: NaN, None, or a column the row lacks."""
    return None if pd.isna(value) else float(value)


def _line_fill(leg: Mapping) -> tuple[list[str], list[str]]:
    """A line's fill teams, left to right, and the codes its card shows where a face goes.

    A game line backs neither team: it fills with both in the map's order and its card
    shows both, away first, as its label reads.
    """
    home, away, backed = line_teams(leg)
    if backed is None:
        return sorted((home, away)), [away, home]
    return [backed], [backed]


def alt_note(main_line: float) -> str:
    """What an alternate rung's hover card says of its ladder."""
    return f"alt line · main {main_line:.10g}"


def node_info(leg: Mapping, *, main_line: float | None = None) -> dict:
    """Everything a node carries: its caption, team, numbers, hover text and card.

    ``fill`` is the team codes the star wears, one, or a game line's two (left to right),
    and ``team`` the one whose half it sits on, None for a game line, which takes the
    centre. ``ev`` is the fitted EV, None on a leg stored before the fit priced it;
    ``model_ev`` is the model's own claim, its win chance times the payout, None on a
    leg no model prices (every line), whose border then makes no Over/Under call. The
    hover leads with the fitted win chance and EV and gives the model's beside them, a
    blank one as "—", and ``card`` is what the component's hover card reads from
    ``customdata`` after the key: name, market, side, line, fitted win, boost, EV, model
    win, Model EV. A line's name is its label, and ``line_card`` is what its card reads
    past the in-slip flag: level, book and simulation chances, and its team codes.
    ``main_line`` marks an alternate rung, whose hover names its ladder's main line.
    """
    level = leg_level(leg)
    ev = _number(leg_field(leg, "ev"))
    fit = None if ev is None else float(leg_field(leg, "fit_prob"))
    win = _number(leg_field(leg, "win_prob"))
    boost = leg_field_float(leg, "boost", 1.0)
    payout = float(platform_payout(boost, leg_field(leg, "platform")))
    model_ev = None if win is None else win * payout
    market = _market_name(leg)
    bet = _bet_word(leg_field(leg, "bet"))
    line = float(leg_field(leg, "line"))
    label = star_label(leg)
    if level == "player":
        name = str(leg_field(leg, "player"))
        heading = f"{name} — {market} {bet} {line:.10g}"
        fill, line_card = [leg_field(leg, "team")], []
    else:
        name = heading = label
        fill, codes = _line_fill(leg)
        line_card = [level, _number(leg.get("Book Prob")), _number(leg.get("Sim Prob")), codes]
    fitted = (
        f"{boost:.2f}x · no EV" if ev is None else f"Win {fit:.0%} · {boost:.2f}x · EV {ev:.3f}"
    )
    model = f"Model win {number_text(win, '.0%')} · Model EV {number_text(model_ev, '.2f')}"
    alt = "" if main_line is None else f"<br>{alt_note(main_line)}"
    return {
        "label": label,
        "fill": fill,
        "team": fill[0] if len(fill) == 1 else None,
        "level": level,
        "ev": ev,
        "model_ev": model_ev,
        "border": NO_CALL_BORDER if win is None else bet_color(bet),
        "hover": f"{heading}<br>{fitted}<br>{model}{alt}",
        "card": [name, market, bet, line, fit, boost, ev, win, model_ev],
        "line_card": line_card,
    }


def card_row(key: str, info: Mapping[str, dict], in_slip: bool) -> list:
    """A star's ``customdata``: the key a click sends, its card and its in-slip flag.

    A line's own card fields follow, appended so a player star's row reads as it always has.
    """
    return [key, *info[key]["card"], int(in_slip), *info[key]["line_card"]]


def ev_scale(
    keys: Sequence[str],
    info: Mapping[str, dict],
    *,
    floor: float,
    ceiling: float = SIZE_MAX,
    among: Sequence[str] | None = None,
) -> dict[str, float]:
    """Per-node value in ``[floor, ceiling]`` by EV, lowest to highest EV of ``among``.

    Star size on the main map, size *and* opacity on the deeper lens's own tier —
    one scale so the two tiers rank themselves the same way at different volumes.
    EV spans a narrow band, so the scale runs from the lowest EV drawn (``among``,
    ``keys`` by default) to the highest, not from zero. A leg the fit did not price
    sits at the floor, a set of one EV sits at the ceiling, and a leg outside the
    ``among`` range clamps to its end, so sizing a newcomer against the drawn stars
    never resizes them.
    """
    evs = [info[k]["ev"] for k in (keys if among is None else among) if info[k]["ev"] is not None]
    lo, hi = min(evs, default=0.0), max(evs, default=0.0)

    def at(ev: float | None) -> float:
        if ev is None:
            return float(floor)
        share = (ev - lo) / (hi - lo) if hi > lo else float(ev >= hi)
        return floor + min(max(share, 0.0), 1.0) * (ceiling - floor)

    return {k: at(info[k]["ev"]) for k in keys}


def open_frame(fig: go.Figure, y_range: float, px_y: float) -> None:
    """Grow the frame to ``y_range`` by growing the figure with it, so px per unit holds."""
    fig.update_layout(
        height=FIG_HEIGHT + 2 * (y_range - Y_RANGE) * px_y, yaxis_range=[-y_range, y_range]
    )


def blank_figure() -> go.Figure:
    """The empty locked frame every constellation is drawn into (no zoom, no pan)."""
    fig = go.Figure()
    fig.update_layout(
        height=FIG_HEIGHT,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",  # transparent — the page starfield reads through the map
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        hovermode="closest",
        dragmode=False,  # no panning — this is a map, not a chart
        xaxis={"visible": False, "fixedrange": True, "range": [-X_RANGE, X_RANGE]},
        yaxis={"visible": False, "fixedrange": True, "range": [-Y_RANGE, Y_RANGE]},
    )
    return fig


def add_team_tags(fig: go.Figure, league: str, teams: list[str]) -> None:
    """Cinzel team-name tags framing the two sides (left = ``team[0]``, right = ``team[1]``).

    Ports the mockup's ``.teamtag`` labels; :func:`theme.team_name` gives the full name
    (abbrev fallback). No-op when the matchup isn't two-sided (an unrepresented side or a
    solo/combo game).
    """
    if len(teams) != 2:
        return
    for team, x, anchor, color in (
        (teams[0], 0.0, "left", _TAG_LEFT_COLOR),
        (teams[1], 1.0, "right", _TAG_RIGHT_COLOR),
    ):
        fig.add_annotation(
            text=team_name(league, team).upper(),
            xref="paper",
            yref="paper",
            x=x,
            y=1.0,
            xanchor=anchor,
            yanchor="top",
            showarrow=False,
            font={"family": "Cinzel, serif", "size": 11, "color": color},
        )


def edge_record(
    a: str,
    b: str,
    p0: tuple[float, float],
    p1: tuple[float, float],
    rho: float,
    *,
    active: set[str],
    lens: bool = False,
) -> dict:
    """One correlation edge as the ``layout.meta`` record ``main.js`` draws as an SVG line.

    Width ∝ |ρ|, dotted when ρ < 0, and no color: the JS strokes every edge in the
    gold design token. ``opacity`` is a faint base alpha (``EDGE_BASE_ALPHA``) so the
    whole web reads as a sketch, and ``lit`` — ``|ρ|``-scaled — only when **both**
    endpoints are in the slip, so the slip's own correlations stand out over the rest.
    Every record carries ``lit`` so a click can brighten a tie before the rerun lands.
    ``a`` and ``b`` let the JS faint-preview a star's other ties on hover; ``lens`` marks
    a tie one of the deeper lens's own stars owns, so it fades in and out with them.
    """
    lit = min(1.0, _EDGE_ALPHA_MIN + abs(rho))
    return {
        "a": a,
        "b": b,
        "x": [p0[0], p1[0]],
        "y": [p0[1], p1[1]],
        "width": _EDGE_WIDTH_MIN + abs(rho) * _EDGE_WIDTH_SPAN,
        "dash": "dot" if rho < 0 else "solid",
        "opacity": lit if a in active and b in active else EDGE_BASE_ALPHA,
        "lit": lit,
        "lens": lens,
    }


def star_fills(
    keys: Sequence[str], info: Mapping[str, dict], team_color: Mapping[str, str]
) -> tuple[list[list[str]], list[list[str]]]:
    """Each star's fill, full and as a candidate wears it: one colour per team it wears."""
    full = [[team_color.get(code, GRAY) for code in info[k]["fill"]] for k in keys]
    return full, [[desaturate(color, INACTIVE_DESAT) for color in star] for star in full]


def fill_marker(fills: Sequence[Sequence[str]]) -> dict:
    """Marker fill for stars of one colour or two.

    A two-colour star (a game line) runs left to right from its first colour to its
    second: plotly's horizontal gradient ends on ``gradient.color``. A trace with no
    such star carries no gradient at all, so a player-only figure is unchanged.
    """
    marker: dict = {"color": [fill[0] for fill in fills]}
    if any(len(fill) > 1 for fill in fills):
        marker["gradient"] = {
            "type": ["horizontal" if len(fill) > 1 else "none" for fill in fills],
            "color": [fill[-1] for fill in fills],
        }
    return marker


def fill_meta(fills: Sequence[Sequence[str]]) -> list[str] | dict[str, list[str]]:
    """The look ``main.js`` paints a clicked star in before the rerun.

    The fills alone, or the fills and their gradient ends on a trace whose stars wear one.
    """
    marker = fill_marker(fills)
    if "gradient" not in marker:
        return marker["color"]
    return {"color": marker["color"], "gradient": marker["gradient"]["color"]}


def add_star_traces(
    fig: go.Figure,
    keys: list[str],
    pos: dict,
    info: dict[str, dict],
    sizes: dict[str, float],
    team_color: dict[str, str],
    captions: Mapping[str, str],
    *,
    active: Container[str],
    label_size: int = LABEL_FONT_SIZE,
) -> None:
    """The main map's stars: in the slip = full team color, candidate = desaturated/dim.

    Up to three traces, each drawn only when it holds a star: the candidates, the slip's
    own over them, and the game lines' stars on a ``game`` trace of their own, which can
    hold both states and whose gradient ``main.js`` repaints on a click.
    ``captions`` (``constellation_spacing.caption_positions``) decides which stars
    are labelled and where; the rest carry empty text and read from the hover card.
    Both active and candidate stars are eligible and active stars render on top —
    the active/candidate signal is the star's fill color and opacity, never the label.
    ``meta`` holds each star's fill in the other state (:func:`fill_meta`), so the
    component can light or dim a clicked star before the rerun redraws it.
    """
    games = {k for k in keys if info[k]["level"] == "game"}
    for name, members in (
        ("candidate", [k for k in keys if k not in active and k not in games]),
        ("active", [k for k in keys if k in active and k not in games]),
        ("game", [k for k in keys if k in games]),
    ):
        if members:
            fig.add_trace(
                _star_trace(
                    name,
                    members,
                    pos,
                    info,
                    sizes,
                    team_color,
                    captions,
                    active=active,
                    label_size=label_size,
                )
            )


def _star_trace(
    name: str,
    keys: list[str],
    pos: dict,
    info: dict[str, dict],
    sizes: dict[str, float],
    team_color: dict[str, str],
    captions: Mapping[str, str],
    *,
    active: Container[str],
    label_size: int,
) -> go.Scatter:
    """One trace of stars.

    A trace whose stars share one state (the ``candidate`` and ``active`` traces always
    do) draws its opacity and caption colour once; the ``game`` trace can hold both, so
    it draws them star by star.
    """
    lit = [k in active for k in keys]
    full, dim = star_fills(keys, info, team_color)
    opacity = [1.0 if on else INACTIVE_ALPHA for on in lit]
    label_color = [_ACTIVE_LABEL_COLOR if on else GRAY for on in lit]
    if len(set(lit)) == 1:
        opacity, label_color = opacity[0], label_color[0]
    return go.Scatter(
        x=[pos[k][0] for k in keys],
        y=[pos[k][1] for k in keys],
        mode="markers+text",
        name=name,
        marker={
            "symbol": star_symbols(info, keys),
            "size": [sizes[k] for k in keys],
            **fill_marker([f if on else d for on, f, d in zip(lit, full, dim, strict=True)]),
            "opacity": opacity,
            "line": bet_marker_line(info, keys),
        },
        text=[info[k]["label"] if k in captions else "" for k in keys],
        textposition=[captions.get(k, "top center") for k in keys],
        textfont={"color": label_color, "size": label_size},
        customdata=[card_row(k, info, on) for k, on in zip(keys, lit, strict=True)],
        meta=fill_meta([d if on else f for on, f, d in zip(lit, full, dim, strict=True)]),
        hovertext=[info[k]["hover"] for k in keys],
        hoverinfo="none",  # the component draws the hover card; suppress the native tooltip
    )


def desaturate(hex_color: str, amount: float) -> str:
    """Blend ``hex_color`` toward gray by ``amount`` ∈ [0, 1] (1 = full gray)."""
    rgb = _hex_rgb(hex_color)
    gray = _hex_rgb(GRAY)
    mixed = tuple(round(c + (g - c) * amount) for c, g in zip(rgb, gray, strict=True))
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def _hex_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
