"""Pure helpers behind the deep-dive tab bodies (``deep_dive_tabs``): the sidecar JSON
decode, the derived P(over), the comps-tab diverging heatmap buckets, the Other-stats
percentile gauge geometry, the Correlated tab's ranking of partners by their pair's
fitted EV, and the ``Corr Same``/``Corr Opp`` → ``find_offer_idx`` platform-pinned lookup.

The render paths (``render_*_tab`` and their private ``_render_*`` helpers) call ``st.*``
directly and are Streamlit-runtime — verified manually, per the dashboard-wide precedent —
except the Correlated tab's, which an AppTest renders to pin how a pair's EV prints.
These pin the unit logic those renders depend on.
"""

from __future__ import annotations

import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from sportstradamus.dashboard.components.deep_dive_tabs import (
    _CORR_PARTNERS_SHOWN,
    _comps_table_html,
    _decode,
    _gauge_svg,
    _heat_css,
    _p_over,
    _ranked_partners,
)
from sportstradamus.dashboard.legs import find_offer_idx
from sportstradamus.dashboard.slip_engine import SlipScore, modifier_map, score_slip
from sportstradamus.helpers import stat_map
from sportstradamus.helpers.io import PAIR_MODIFIER_COLS
from sportstradamus.leg_schema import build_leg, leg_label
from sportstradamus.prediction.correlation import _corr_partners
from sportstradamus.prediction.stories.context import ctxs_from_frame


def test_decode_json_and_degenerate():
    payload = json.dumps([{"comp": "X", "n_games": 2}])
    row = pd.Series({"comps_vs_opp": payload, "volume_trend": "", "other_stats": None})
    assert _decode(row, "comps_vs_opp") == [{"comp": "X", "n_games": 2}]
    assert _decode(row, "volume_trend") == []
    assert _decode(row, "other_stats") == []
    assert _decode(None, "comps_vs_opp") == []


def test_p_over_flips_on_bet_side():
    # Win Prob is max(Model Over, Model Under); on an Over pick it *is* P(over)...
    assert _p_over(pd.Series({"Win Prob": 0.61, "Bet": "Over"})) == pytest.approx(0.61)
    # ...and on an Under pick P(over) is its complement.
    assert _p_over(pd.Series({"Win Prob": 0.61, "Bet": "Under"})) == pytest.approx(0.39)
    # Book-fallback rows with no Win Prob yield None (caller hides the line).
    assert _p_over(pd.Series({"Bet": "Over"})) is None


def test_heat_css_diverging_buckets_center_zero():
    # span = max abs deviation across the column; center 0 (pct_diff is already signed).
    # Mockup comps span 0.14: +14% strong-pos blue, +6% mild-pos blue, +1% unpainted,
    # -9% strong-neg red — same buckets grid.py paints.
    span = 0.14
    assert "background-color: #2351B4" in _heat_css(0.14, span)  # >= 0.6*span -> POS_STRONG
    assert "background-color: #3D72D6" in _heat_css(0.06, span)  # >= 0.2*span -> POS
    assert _heat_css(0.01, span) == ""  # < 0.2*span -> neutral band, unpainted
    assert "background-color: #9A2B2B" in _heat_css(-0.09, span)  # <= -0.6*span -> NEG_STRONG
    assert "background-color: #C0453E" in _heat_css(-0.04, span)  # <= -0.2*span -> NEG
    # Light text on every painted cell keeps contrast.
    assert "color: #E6E9EF" in _heat_css(0.14, span)


def test_heat_css_degenerate_span_and_nan():
    # A column with no spread (span 0) paints nothing, and a NaN cell stays neutral.
    assert _heat_css(0.5, 0.0) == ""
    assert _heat_css(float("nan"), 0.14) == ""


_MOCKUP_COMPS = [
    {"comp": "N. Ogwumike", "n_games": 4, "avg_vs_opp": 21.8, "pct_diff": 0.14},
    {"comp": "B. Griner", "n_games": 6, "avg_vs_opp": 19.2, "pct_diff": 0.06},
    {"comp": "A. Thomas", "n_games": 3, "avg_vs_opp": 17.5, "pct_diff": 0.01},
    {"comp": "J. Jones", "n_games": 5, "avg_vs_opp": 14.9, "pct_diff": -0.09},
]


def test_comps_table_html_preserves_knn_order():
    # comps_vs_opponent already returns closest-comp-first; the table must not re-sort
    # by pct_diff (that would silently swap "most similar" for "most different").
    span = float(max(abs(c["pct_diff"]) for c in _MOCKUP_COMPS))
    html = _comps_table_html(_MOCKUP_COMPS, "Avg vs IND", span)
    names = ["Ogwumike", "Griner", "Thomas", "Jones"]
    positions = [html.index(n) for n in names]
    assert positions == sorted(positions)


def test_comps_table_html_zebra_mono_right_align_and_heatmap():
    # DESIGN §4: zebra or 1px separators, right-aligned Plex Mono numerals; the last
    # column heatmapped on the diverging ramp. st.dataframe can't reach any of these on
    # a canvas-rendered grid, hence the plain <table> — this pins the rendered markup.
    span = float(max(abs(c["pct_diff"]) for c in _MOCKUP_COMPS))
    html = _comps_table_html(_MOCKUP_COMPS, "Avg vs IND", span)
    assert "<table" in html
    assert "background:rgba(255,255,255,.015)" in html  # zebra on alternating rows
    assert "font-family:'IBM Plex Mono',monospace;text-align:right" in html
    assert "Avg vs IND" in html and "vs their avg" in html  # header labels
    assert "+14%" in html and "-9%" in html
    assert "background-color: #2351B4" in html  # strong-positive heat on +14%
    assert "background-color: #9A2B2B" in html  # strong-negative heat on -9%


def test_gauge_svg_fill_fraction_is_percentile():
    # Bottom-anchored fill: height = 26 * pct, y = 2 + 26 - height. Mockup pins:
    # pct 0.81 -> h 21.06, y 6.94; pct 0.29 -> h 7.54, y 20.46.
    g81 = _gauge_svg(0.81)
    assert 'height="21.06"' in g81 and 'y="6.94"' in g81
    g29 = _gauge_svg(0.29)
    assert 'height="7.54"' in g29 and 'y="20.46"' in g29
    # A full-height track sits behind the fill in the border token.
    assert 'height="26.0"' in g81 and 'fill="#2A2E37"' in g81


def test_gauge_svg_fill_is_sequential_not_gold():
    # DESIGN §2: gold is never a data mark. The gauge fill (a magnitude encoding) is a
    # SEQUENTIAL_COLORS step, never the gold token, and never the primary-button blue.
    g = _gauge_svg(0.5)
    assert "#C9A227" not in g  # not gold
    assert 'fill="#7FAAE8"' in g  # SEQUENTIAL_COLORS[3]


def _corr_fixture() -> tuple[pd.DataFrame, dict, dict]:
    """A focus offer (idx 10) + two candidates (11, 12) on a non-0-based index, plus the
    per-game contexts carrying their positive rho — the shape ``_ranked_partners``
    resolves against. The fit and the claim rank the two pairs in opposite orders."""
    filtered = pd.DataFrame(
        {
            "Player": ["A. Wilson", "J. Young", "A. Boston"],
            "Team": ["LVA", "LVA", "IND"],
            "Market": ["PTS", "3PM", "PTS"],
            "Stat": ["PTS", "3PM", "PTS"],
            "Bet": ["Over", "Over", "Over"],
            "Line": [23.5, 2.5, 18.5],
            "League": ["WNBA", "WNBA", "WNBA"],
            "Game": ["LVA/IND", "LVA/IND", "LVA/IND"],
            "Date": ["2026-07-05", "2026-07-05", "2026-07-05"],
            "Platform": ["Underdog", "Underdog", "Underdog"],
            "Win Prob": [0.61, 0.58, 0.55],
            "Fit Prob": [0.5, 0.4, 0.46],
            "Boost": [1.0, 1.0, 1.0],
            "Push Prob": [0.0, 0.0, 0.0],
            "Kelly": [0.02, 0.03, 0.01],
        },
        index=[10, 11, 12],
    )
    focus_leg = build_leg(filtered.loc[10])
    corr = pd.DataFrame(
        {
            "Game": ["LVA/IND", "LVA/IND"],
            "leg_a": ["A. Wilson|PTS|Over", "A. Wilson|PTS|Over"],
            "leg_b": ["J. Young|3PM|Over", "A. Boston|PTS|Over"],
            "rho": [0.4, 0.3],
        }
    )
    return filtered, focus_leg, ctxs_from_frame(None, corr)


_NO_MODS: dict = {}


def _item(player: str, market: str, line: float) -> dict:
    return {"player": player, "market": market, "bet": "Over", "line": line, "mult": 1.1}


_YOUNG, _BOSTON = _item("J. Young", "3PM", 2.5), _item("A. Boston", "PTS", 18.5)


def _players(ranked: list[tuple[dict, int, SlipScore]]) -> list[str]:
    return [item["player"] for item, _idx, _pair in ranked]


def test_ranked_partners_list_every_priced_pair_best_ev_first():
    """Both pairs price under 1 and still show, by the fitted EV: the claim would put
    J. Young first."""
    filtered, focus_leg, ctxs = _corr_fixture()
    ranked = _ranked_partners([_YOUNG, _BOSTON], filtered, focus_leg, ctxs, _NO_MODS, "Underdog")

    assert [(item["player"], idx) for item, idx, _pair in ranked] == [
        ("A. Boston", 12),
        ("J. Young", 11),
    ]
    pairs = [
        score_slip(
            [focus_leg, build_leg(filtered.loc[idx])],
            ctxs,
            _NO_MODS,
            platform="Underdog",
            bankroll=Decimal("0"),
        )
        for idx in (12, 11)
    ]
    assert [pair.ev for *_, pair in ranked] == pytest.approx([pair.ev for pair in pairs])
    assert [pair.model_ev for *_, pair in ranked] == pytest.approx(
        [pair.model_ev for pair in pairs]
    )
    assert all(pair.ev < 1 for pair in pairs)
    assert pairs[1].model_ev > pairs[0].model_ev


def test_ranked_partners_leave_out_the_missing_the_refused_and_the_unpriced():
    filtered, focus_leg, ctxs = _corr_fixture()
    # A partner not in the current grid (idx None) has nothing to price.
    missing = _item("Nobody", "AST", 5.5)
    assert _ranked_partners([missing], filtered, focus_leg, ctxs, _NO_MODS, "Underdog") == []

    refused = modifier_map(
        pd.DataFrame(
            [["Underdog", "WNBA", "LVA/IND", "A. Wilson|PTS|Over", "J. Young|3PM|Over", 0.0]],
            columns=PAIR_MODIFIER_COLS,
        )
    )
    assert _players(
        _ranked_partners([_YOUNG, _BOSTON], filtered, focus_leg, ctxs, refused, "Underdog")
    ) == ["A. Boston"]

    unpriced = filtered.assign(**{"Fit Prob": [0.5, None, 0.46]})
    assert _players(
        _ranked_partners([_YOUNG, _BOSTON], unpriced, focus_leg, ctxs, _NO_MODS, "Underdog")
    ) == ["A. Boston"]


def test_ranked_partners_show_only_the_best_few():
    """Without a rho on record every pair is independent, so the best pairs are the
    partners with the highest fitted chance."""
    filtered, focus_leg, ctxs = _corr_fixture()
    n = _CORR_PARTNERS_SHOWN + 2
    board = pd.DataFrame(
        [{**filtered.loc[11], "Player": f"P{i}", "Fit Prob": 0.3 + 0.01 * i} for i in range(n)],
        index=range(20, 20 + n),
    )
    items = [_item(f"P{i}", "3PM", 2.5) for i in range(n)]
    ranked = _ranked_partners(items, board, focus_leg, ctxs, _NO_MODS, "Underdog")
    assert _players(ranked) == [f"P{i}" for i in reversed(range(2, n))]


def _corr_tab(row, filtered):  # an AppTest script body: it runs without this module's imports
    from sportstradamus.dashboard.components.deep_dive_tabs import render_corr_tab

    render_corr_tab(row, filtered)


def _render_corr_tab(monkeypatch, filtered: pd.DataFrame, ctxs: dict) -> AppTest:
    """The Correlated tab for offer 10, J. Young its same-team partner, A. Boston its opponent."""
    tabs = "sportstradamus.dashboard.components.deep_dive_tabs"
    monkeypatch.setattr(f"{tabs}.load_game_ctxs", lambda: ctxs)
    monkeypatch.setattr(f"{tabs}.load_pair_modifiers", lambda: _NO_MODS)
    row = pd.Series(
        {**filtered.loc[10], "Opponent": "IND", "Corr Same": [_YOUNG], "Corr Opp": [_BOSTON]},
        name=10,
    )
    at = AppTest.from_function(_corr_tab, args=(row, filtered), default_timeout=15)
    at.run()
    assert not at.exception
    return at


def test_corr_tab_prints_each_pairs_ev_over_its_model_ev(monkeypatch):
    filtered, focus_leg, ctxs = _corr_fixture()
    at = _render_corr_tab(monkeypatch, filtered, ctxs)

    lines = []
    for idx in (11, 12):
        pair = score_slip(
            [focus_leg, build_leg(filtered.loc[idx])],
            ctxs,
            _NO_MODS,
            platform="Underdog",
            bankroll=Decimal("0"),
        )
        lines.append(f"**EV {pair.ev:.2f}**  \n:gray[Model EV {pair.model_ev:.2f}]")
    shown = [m.value for m in at.markdown]
    assert shown == [
        "**Same team — LVA**",
        f"**{leg_label(_YOUNG)}**",
        lines[0],
        "**Opponent — IND**",
        f"**{leg_label(_BOSTON)}**",
        lines[1],
    ]


def test_corr_tab_prints_a_dash_for_a_pair_with_no_model_chance(monkeypatch):
    filtered, _focus_leg, ctxs = _corr_fixture()
    at = _render_corr_tab(monkeypatch, filtered.assign(**{"Win Prob": [0.61, None, 0.55]}), ctxs)
    young = [m.value for m in at.markdown][2]
    assert young.startswith("**EV ") and young.endswith(":gray[Model EV —]")


def test_corr_tab_of_an_offer_the_fit_did_not_price_lists_no_pair(monkeypatch):
    filtered, _focus_leg, ctxs = _corr_fixture()
    unpriced = filtered.assign(**{"Fit Prob": [None, 0.4, 0.46]})
    at = _render_corr_tab(monkeypatch, unpriced, ctxs)
    assert not at.markdown
    assert [c.value for c in at.caption] == ["No correlated pair with this offer has an EV."]


def _extract_corr_items(raw):
    """Mirrors ``render_corr_tab``'s ``Corr Same``/``Corr Opp`` extraction."""
    return [] if raw is None else list(raw)


def test_corr_same_opp_none_safe_extraction():
    """A ``None`` cell (an offer with no correlated partners on that side) must
    degrade to an empty list, not crash on ``_render_corr_cards``'s
    ``if not survivors: return`` guard."""
    row = pd.Series({"Corr Same": None, "Corr Opp": None, "Team": "NYK", "Opponent": "SAS"})
    assert _extract_corr_items(row.get("Corr Same")) == []
    assert _extract_corr_items(row.get("Corr Opp")) == []

    populated = pd.Series({"Corr Same": [{"player": "X"}], "Corr Opp": None})
    assert _extract_corr_items(populated.get("Corr Same")) == [{"player": "X"}]
    assert _extract_corr_items(populated.get("Corr Opp")) == []


def test_corr_items_survive_parquet_ndarray_roundtrip(tmp_path):
    """Regression: a list<struct> cell decodes to a numpy ndarray after a parquet
    round-trip, not a Python list — every real dashboard read of ``current_offers``
    goes through exactly this round-trip. ``x or []`` raises ValueError ("truth value
    of an array with more than one element is ambiguous") the moment an offer has 2+
    correlated partners on one side, which is the common case, not an edge case —
    caught here by actually writing+reading parquet rather than constructing an
    in-memory list that would mask the bug."""
    partners = [{"player": "A", "mult": 1.1}, {"player": "B", "mult": 1.2}]
    path = tmp_path / "corr_roundtrip.parquet"
    pd.DataFrame({"Corr Same": [partners], "Corr Opp": [None]}).to_parquet(path)
    row = pd.read_parquet(path).iloc[0]

    assert isinstance(row.get("Corr Same"), np.ndarray)  # confirms the round-trip shape
    assert _extract_corr_items(row.get("Corr Same")) == partners
    assert _extract_corr_items(row.get("Corr Opp")) == []


def test_corr_partner_lookup_pins_platform_across_markets_and_lines():
    """Regression for the retired ``_find_corr_row_idx``: it matched a correlated
    partner back to an offer row by player-name substring alone, with no market/line
    check — two different props on the same player would collide (and, since
    ``filtered`` can hold both platforms at once on Board, so could two books' rows).
    The structured partner record now carries player/market/bet/line, and
    ``_ranked_partners`` resolves it via ``find_offer_idx`` pinned to the *displayed
    offer's own* platform — the fix threaded through in this task."""
    filtered = pd.DataFrame(
        {
            "Player": ["Mitchell Robinson", "Mitchell Robinson", "Mitchell Robinson"],
            "Market": ["PRA", "REB", "PRA"],
            "Bet": ["Over", "Over", "Over"],
            "Line": [9.5, 5.5, 9.5],
            "Platform": ["Underdog", "Underdog", "Sleeper"],
            "Boost": [1.03, 1.06, 1.85],
        }
    )
    partner = {"player": "Mitchell Robinson", "market": "PRA", "bet": "Over", "line": 9.5}

    # Same player, same market/line, but two different books at different Boosts —
    # the platform-blind old code would grab whichever row's index came first.
    assert find_offer_idx(partner, filtered, platform="Underdog") == 0
    assert find_offer_idx(partner, filtered, platform="Sleeper") == 2

    # Same player, different market (REB vs PRA) — a substring match on "Mitchell
    # Robinson Over ... " alone (the old _find_corr_row_idx logic) couldn't tell
    # these apart; the structured lookup must not resolve the REB row for a PRA partner.
    reb_partner = {"player": "Mitchell Robinson", "market": "REB", "bet": "Over", "line": 5.5}
    assert find_offer_idx(reb_partner, filtered, platform="Underdog") == 1
    assert find_offer_idx(partner, filtered, platform="Underdog") != 1


def test_stored_partner_resolves_on_a_board_renamed_through_the_platform_map():
    """Scoring runs under the platform's labels and the board run then renames ``Market``
    through the platform's map, so a partner is stored under the mapped name. Stored
    under the label ("Receiving Yards") no Underdog partner met its board row, and every
    pairing card came up empty. The mapped name is the board's and not the league's own
    key: an NHL assists row is ``AST`` there."""
    scored = pd.DataFrame(
        {
            "League": ["NFL", "NHL"],
            "Player": ["Travis Kelce", "Connor McDavid"],
            "Market": ["Receiving Yards", "Assists"],
            "Bet": ["Over", "Under"],
            "Line": [60.5, 1.5],
            "Corr Mult": [1.08, 1.04],
        }
    )
    board = scored.assign(Market=scored["Market"].map(stat_map["Underdog"]), Platform="Underdog")

    partners = _corr_partners(scored, stat_map["Underdog"])

    assert [find_offer_idx(partner, board, platform="Underdog") for partner in partners] == [0, 1]
    assert [leg_label(partner) for partner in partners] == [
        "Travis Kelce Over 60.5 Receiving Yards",
        # The display map names NHL assists by the league's key, and the label is read under it.
        "Connor McDavid Under 1.5 Assists",
    ]
