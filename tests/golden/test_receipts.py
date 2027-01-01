"""Receipts: the realized ledger, the page that reads it, and the live gap per cell.

``realized.settled_offers`` counts each settled posted side once per platform (a moved line
once from ``COUNT_ONCE_FROM``), prices it at the platform payout and marks the recommended
band; ``cohort_summary``, ``worst_month`` and ``calibration_summary`` aggregate it. The
Receipts page reconciles with that ledger: its hero shows the recommended cohort the ledger
sums over the same window, its by-side grid and charts read the same rows, and the sport
switch narrows the by-side panel. The page runs in place through ``app.py`` with every
snapshot it reads pointed at a temp file. ``nightly.precompute_live_gap`` writes the
per-cell gap between the recommended legs' claimed and realized hit rate.
"""

from __future__ import annotations

import html
import importlib
import itertools
import json
import re
import tomllib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sportstradamus import nightly
from sportstradamus.analysis import PROFIT_SIM_STRATEGIES
from sportstradamus.dashboard import theme
from sportstradamus.dashboard.components.by_side import by_side_grid
from sportstradamus.dashboard.components.profit_sim import STRATEGY_COLORS
from sportstradamus.dashboard.components.receipts_hero import cohort_figures
from sportstradamus.dashboard.data import get_filtered_history
from sportstradamus.dashboard.surfaces.receipts_charts import (
    cumulative_profit_chart,
    rolling_accuracy_chart,
)
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE, platform_payout
from sportstradamus.helpers.frames import concat_rows
from sportstradamus.history_schema import HISTORY_COLS
from sportstradamus.nightly import (
    LIVE_GAP_COLUMNS,
    LIVE_METRICS_WINDOWS,
    precompute_live_gap,
    recommended_gap_by_cell,
)
from sportstradamus.realized import (
    COUNT_ONCE_FROM,
    REALIZED_WINDOWS,
    RECOMMENDED_PAYOUT_MAX,
    by_split,
    calibration_summary,
    cohort_summary,
    compute_realized_by_side,
    in_recommended_band,
    recommended,
    settled_offers,
    window,
    worst_month,
)

NOW = datetime(2026, 10, 10, 12)


# The first game date a moved prop counts once on, and three prophecize runs ahead of its games.
_GAME = f"{COUNT_ONCE_FROM:%Y-%m-%d}"


_RUNS = pd.date_range("2026-10-08 13:50", periods=3, freq="6h")


# Every posted Underdog leg here loses and every Sleeper payout is a binary fraction, so
# each Unit is exact in floating point and a sum of them is the same whatever the order —
# the page sums a cohort in one pass, the ledger per side.
_COLS = [
    "Player",
    "League",
    "Date",
    "Market",
    "Line",
    "Bet",
    "Platform",
    "Boost",
    "Win Prob",
    "Market Prob",
    "Actual",
    "Scored At",
]


_ROWS = [
    # The same prop on both platforms: two offers.
    ("A", "NBA", "2026-09-30", "PTS", 20.5, "Over", "Underdog", 1.0, 0.62, 0.55, 18.0),
    ("A", "NBA", "2026-09-30", "PTS", 20.5, "Over", "Sleeper", 1.75, 0.62, 0.55, 18.0),
    # B's line moved twice before its game, M's moved onto a side the platform never posted
    # and N's last line pushed. Their last value is the run that scored the line; no other
    # row was stamped.
    ("B", "NBA", _GAME, "REB", 10.5, "Under", "Sleeper", 1.75, 0.64, 0.52, 6.0, _RUNS[0]),
    ("B", "NBA", _GAME, "REB", 9.5, "Under", "Sleeper", 1.75, 0.64, 0.52, 6.0, _RUNS[1]),
    ("B", "NBA", _GAME, "REB", 8.5, "Under", "Sleeper", 1.75, 0.64, 0.52, 6.0, _RUNS[2]),
    ("M", "NBA", _GAME, "PTS", 20.5, "Over", "Sleeper", 1.75, 0.62, 0.55, 18.0, _RUNS[1]),
    ("M", "NBA", _GAME, "PTS", 21.5, "Over", "Sleeper", 0.0, 0.62, 0.55, 18.0, _RUNS[2]),
    ("N", "NBA", _GAME, "AST", 6.5, "Under", "Sleeper", 1.75, 0.64, 0.52, 5.0, _RUNS[0]),
    ("N", "NBA", _GAME, "AST", 5.5, "Under", "Sleeper", 1.75, 0.64, 0.52, 5.0, _RUNS[1]),
    ("N", "NBA", _GAME, "AST", 5.0, "Under", "Sleeper", 1.75, 0.64, 0.52, 5.0, _RUNS[2]),
    # C rides an alt line and D is book-priced (both stamped below).
    ("C", "NBA", "2026-09-20", "PTS", 30.5, "Under", "Underdog", 0.8, 0.8, 0.7, 33.0),
    ("D", "WNBA", "2026-09-15", "PTS", 18.5, "Over", "Underdog", 1.0, 0.61, 0.6, 15.0),
    # Bettable, never recommended: a payout past the 2.5x cap, then an edge under 5%.
    ("E", "NBA", "2026-09-25", "PTS", 12.5, "Over", "Sleeper", 3.0, 0.45, 0.33, 15.0),
    ("F", "WNBA", "2026-09-22", "REB", 6.5, "Under", "Sleeper", 1.875, 0.55, 0.5, 5.0),
    # Never a bet: a side the platform did not post, then a push.
    ("G", "NBA", "2026-09-29", "PTS", 20.5, "Over", "Underdog", 0.0, 0.7, 0.55, 25.0),
    ("H", "NBA", "2026-09-27", "PTS", 15.0, "Over", "Sleeper", 1.75, 0.62, 0.55, 15.0),
    # 30 to 90 days before NOW.
    ("I", "WNBA", "2026-08-15", "PTS", 14.5, "Over", "Sleeper", 1.5, 0.72, 0.6, 20.0),
    ("J", "WNBA", "2026-08-20", "AST", 4.5, "Under", "Underdog", 1.0, 0.66, 0.55, 6.0),
    # Older than both ledger windows.
    ("K", "WNBA", "2026-06-20", "PTS", 16.5, "Over", "Sleeper", 1.5, 0.72, 0.6, 20.0),
]


HISTORY = (
    pd.DataFrame(_ROWS, columns=_COLS)
    .assign(
        **{
            "Alt Line": lambda h: h["Player"] == "C",
            "Model Version": lambda h: h["Player"].map({"D": "book_fallback"}).fillna("v1"),
            "Market Projection": 20.0,
        }
    )
    .reindex(columns=HISTORY_COLS)
)


# Who each window and cohort holds: A twice (one offer per platform); B once, at the last
# of its three lines; G (unposted), H (push), M (last scored on an unposted side) and N (last
# line pushed) never; E (payout 3.0) and F (edge 3%) bettable only; K past 90 days.
_MEMBERS = {
    (30, "recommended"): ["A", "A", "B", "C", "D"],
    (30, "bettable"): ["A", "A", "B", "C", "D", "E", "F"],
    (90, "recommended"): ["A", "A", "B", "C", "D", "I", "J"],
    (90, "bettable"): ["A", "A", "B", "C", "D", "E", "F", "I", "J"],
}


def test_cohort_summary_equals_the_ledger_side_rows(subtests):
    ledger = compute_realized_by_side(HISTORY, now=NOW)
    for days, cohort in itertools.product(REALIZED_WINDOWS, ("bettable", "recommended")):
        with subtests.test(days=days, cohort=cohort):
            offers = window(settled_offers(HISTORY), days, NOW)
            if cohort == "recommended":
                offers = offers[offers["Recommended"]]
            page = cohort_summary(offers)
            sides = ledger[
                (ledger["window_days"] == days)
                & (ledger["cohort"] == cohort)
                & (ledger["split"] == "side")
                & (ledger["key"] == "all")
            ]
            n = sides["n"].sum()

            assert sorted(offers["Player"]) == _MEMBERS[(days, cohort)]
            assert page["n"] == n
            assert page["units"] == sides["units"].sum()
            assert page["hit_rate"] == pytest.approx(
                (sides["hit_rate"] * sides["n"]).sum() / n, abs=1e-12
            )
            # A side's breakeven is its n over its summed payout, so the sides' payouts sum back.
            assert page["breakeven_rate"] == pytest.approx(
                n / (sides["n"] / sides["breakeven_rate"]).sum(), abs=1e-12
            )


def test_the_page_filter_keeps_a_moved_prop_at_its_last_line_only():
    filtered = get_filtered_history(HISTORY)
    moved = filtered[filtered["Player"].isin(["B", "N"])]
    assert list(zip(moved["Player"], moved["Line"], strict=True)) == [("B", 8.5)]


_APP = Path(__file__).resolve().parents[2] / "src/sportstradamus/dashboard/app.py"


def _receipts_page(monkeypatch, tmp_path, history: pd.DataFrame = HISTORY) -> AppTest:
    history_path = tmp_path / "history.parquet"
    history.to_parquet(history_path)
    calibration_path = tmp_path / "calibration_summary.parquet"
    calibration_summary(settled_offers(HISTORY)).to_parquet(calibration_path)
    # Patch the module objects, never dotted strings: see test_dashboard_render_smoke.py's
    # fifth gap.
    io_module = importlib.import_module("sportstradamus.helpers.io")
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    for module in (io_module, data_module):
        monkeypatch.setattr(module, "HISTORY_PATH", history_path)
        monkeypatch.setattr(module, "USER_SLIPS_PATH", tmp_path / "user_slips.parquet")
        monkeypatch.setattr(
            module, "USER_SLIPS_SETTLED_PATH", tmp_path / "user_slips_settled.parquet"
        )
    monkeypatch.setattr(data_module, "CALIBRATION_SUMMARY_PATH", calibration_path)
    monkeypatch.setattr(data_module, "ENTRY_RESULTS_PATH", tmp_path / "entry_results.parquet")
    monkeypatch.setattr(data_module, "PROFIT_SIM_SUMMARY_PATH", tmp_path / "profit_sim.parquet")
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=60)
    at.run()
    at.switch_page("surfaces/receipts.py")
    at.run()
    assert not at.exception
    return at


def _hero_text(at: AppTest) -> str:
    # The card names its cohort for what it is: the rule the board ran before EV led it.
    hero = next(m.body for m in at.markdown if "-edge rule (old)" in m.body)
    return re.sub(r"<[^>]+>", "", hero)


def _by_side_grid_rows(at: AppTest) -> pd.DataFrame:
    grid = next(
        c for c in at.get("component_instance") if c.proto.id.endswith("receipts_by_side_grid")
    )
    rows = next(arg for arg in grid.proto.special_args if arg.key == "data")
    return pa.ipc.open_stream(rows.arrow_dataframe.data.data).read_all().to_pandas()


def test_hero_shows_the_reconciled_recommended_cohort(monkeypatch, tmp_path):
    at = _receipts_page(monkeypatch, tmp_path)
    offers = window(settled_offers(HISTORY), 90, NOW)
    recommended = cohort_summary(offers[offers["Recommended"]])
    posted = cohort_summary(offers)

    hero = _hero_text(at)
    # B's line moved twice before its game, M was last scored on an unposted side and N's last
    # line pushed. Every line counted would read 12 recommended legs, so the loader has to
    # carry Scored At.
    assert "· 7 legs" in hero
    assert f"{recommended['units']:+,.0f}u · {recommended['n']:,} legs" in hero
    assert f"{recommended['roi']:+.1%}" in hero
    assert f"All posted sides in the window: {posted['n']:,} legs" in hero
    # The rule's wording rides the kicker's hover title; a tab stop lets a tap or a Tab reach it.
    card = next(m.body for m in at.markdown if "-edge rule (old)" in m.body)
    assert '<div class="receipts-rule" tabindex="0" title="Model edge ≥ 5% at the platform' in card
    # The hero's Cinzel labels hold the 11px floor the theme's do.
    cinzel = re.findall(r"'Cinzel',serif;font-size:([\d.]+)px", card)
    assert len(cinzel) == 7 and {float(size) for size in cinzel} == {11.0}

    rendered = [
        *(m.body for m in at.markdown),
        *(h.body for h in at.get("html")),
        *(element.value for element in (*at.caption, *at.info, *at.warning, *at.subheader)),
        *(f"{m.label} {m.value} {m.delta}" for m in at.metric),
    ]
    assert not [text for text in rendered if "-110" in text or "−110" in text]


def test_settled_game_lines_count_at_their_own_result_and_posted_price(monkeypatch, tmp_path):
    """A game line settles by its ``Game Result`` at its posted decimal price, and one the model
    never priced counts in the money figures and not in the Brier score.

    The loader dropped the game columns, so an away moneyline that won a game the home side lost
    by eight read as a loss (Actual -8 under Line 0), at Underdog's pick'em payout.
    """
    shared = {
        "League": "NBA",
        "Date": "2026-09-28",
        "Line": 0.0,
        "Bet": "Over",
        "Platform": "Underdog",
        "Actual": -8.0,
        "Game Market": "moneyline",
        "Game Result": "win",
        "Game ID": "0022600399",
        "Market Level": "matchup",
    }
    games = [
        {
            "Player": "DEN",
            "Market": "full moneyline away loss",
            "Boost": 2.36,
            "Win Prob": 0.45,
            "Game Option ID": "full",
        },
        {
            "Player": "DEN",
            "Market": "1h moneyline away loss",
            "Boost": 2.5,
            "Game Option ID": "first-half",
        },
    ]
    rows = pd.DataFrame([shared | game for game in games]).reindex(columns=HISTORY_COLS)
    at = _receipts_page(monkeypatch, tmp_path, concat_rows([HISTORY, rows], ignore_index=True))

    players = window(settled_offers(HISTORY), 90, NOW)
    picks = players[players["Recommended"]]
    hero = _hero_text(at)
    assert f"{picks['Unit'].sum() + 1.36:+,.0f}u · {len(picks) + 1} legs" in hero
    roi = (players["Unit"].sum() + 1.36 + 1.5) / (len(players) + 2)
    assert f"All posted sides in the window: {len(players) + 2} legs" in hero
    assert f"ROI {roi:+.1%}" in hero

    skeptic = next(m.body for m in at.markdown if "CLV beat rate" in m.body)
    errors = [*(players["Win Prob"] - players["Hit"]) ** 2, (0.45 - 1) ** 2]
    assert f">{np.mean(errors):.4f}<" in skeptic
    assert f"{len(players) + 1} of {len(players) + 2} legs" in skeptic


def test_sport_filter_narrows_the_by_side_panel(monkeypatch, tmp_path):
    at = _receipts_page(monkeypatch, tmp_path)
    # A second click on a lit segment used to clear the switch while the page went on reading
    # its default, so nothing showed which window or split was in force.
    for key in ("receipts_window", "receipts_by_side_split"):
        assert at.segmented_control(key=key).proto.required
    at.segmented_control(key="_sport_widget").set_value("NBA").run()
    at.segmented_control(key="receipts_by_side_split").set_value("league").run()
    assert not at.exception
    assert set(_by_side_grid_rows(at)["League"]) == {"NBA"}


def test_a_page_with_no_recommended_leg_says_so_where_the_units_chart_goes(monkeypatch, tmp_path):
    """Neither E nor F is recommended, so there is no running total to draw."""
    at = _receipts_page(monkeypatch, tmp_path, HISTORY[HISTORY["Player"].isin(["E", "F"])])
    marks = [m.body for m in at.markdown if "empty-mark" in m.body]
    said = [mark for mark in marks if "No recommended legs settled in this window" in mark]
    assert len(said) == 2  # the running-units chart and the by-side panel


def test_the_calibration_chart_shows_every_bin(monkeypatch, tmp_path):
    """The axis started at 40%, so a bin that hit less often than that was drawn off the chart."""
    at = _receipts_page(monkeypatch, tmp_path)
    specs = [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]
    chart = next(s for s in specs if s["data"][0].get("name") == "Perfect calibration")
    posted = calibration_summary(settled_offers(HISTORY)).query("Cohort == 'posted'")
    assert posted["Actual"].min() < 0.4
    low, high = chart["layout"]["yaxis"]["range"]
    assert posted["Actual"].between(low, high).all()


def test_the_nightly_panels_say_the_page_filters_do_not_reach_them(monkeypatch, tmp_path):
    at = _receipts_page(monkeypatch, tmp_path)
    headings = [m.body for m in at.markdown if "section-kicker" in m.body]
    for name in ("Calibration", "Benchmark"):
        heading = next(h for h in headings if f"◈ {name}<" in h)
        assert "every sport, whatever this page's filters" in html.unescape(heading)


def test_a_night_that_failed_to_resolve_says_so_under_its_timestamp(monkeypatch, tmp_path):
    """The nightly run stamps its time even when a stage failed, so the page read as up to date."""
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    meta = {"last_run": "2026-12-30T09:00:00Z", "failed": ["history", "ledger"]}
    monkeypatch.setattr(data_module, "load_resolve_meta", lambda: meta)
    at = _receipts_page(monkeypatch, tmp_path)
    assert "The nightly run failed to resolve: history, ledger." in [w.value for w in at.warning]


def test_cohort_figures_carry_explicit_signs():
    gain = cohort_figures(
        {
            "n": 1234,
            "hit_rate": 0.496,
            "pred_rate": 0.65,
            "book_rate": 0.56,
            "payout": 1.83,
            "breakeven_rate": 0.5464,
            "units": 38.4,
            "roi": 0.0311,
        }
    )
    assert gain == {
        "n": "1,234",
        "roi": "+3.1%",
        "hit_rate": "49.6%",
        "pred_rate": "65.0%",
        "breakeven_rate": "54.6%",
        "payout": "1.83x",
        "record": "612–622",
        "units": "+38",
    }
    # A losing cohort reads "-1,296", never the "+-1296" a hard-coded plus produced.
    loss = cohort_figures(
        {
            "n": 12345,
            "hit_rate": 0.5,
            "pred_rate": 0.6,
            "book_rate": 0.55,
            "payout": 1.8,
            "breakeven_rate": 0.5556,
            "units": -1296.2,
            "roi": -0.105,
        }
    )
    assert (loss["units"], loss["roi"]) == ("-1,296", "-10.5%")


def test_edge_captured_is_the_realized_share_of_the_claimed_edge():
    stats = by_split(settled_offers(HISTORY))
    grid = by_side_grid(stats, stats, "cell")
    row = grid[(grid["Cell"] == "NBA/REB") & (grid["Side"] == "Under")].iloc[0]
    # B alone hit on a 0.64 read over a 0.52 book: (1 - 0.52) / (0.64 - 0.52).
    assert row["Edge captured"] == pytest.approx(4.0)


def test_edge_captured_reads_hit_model_and_book_on_the_legs_a_book_priced(monkeypatch, tmp_path):
    """A recommended leg no book priced has a result and a read but no book rate: counted in
    the first two alone it moved the ratio of the four Over legs a book did price."""
    unpriced = ("U", "NBA", "2026-09-28", "PTS", 20.5, "Over", "Sleeper", 1.75, 0.62, None, 25.0)
    history = concat_rows(
        [HISTORY, pd.DataFrame([unpriced], columns=_COLS[:-1]).assign(**{"Alt Line": False})],
        ignore_index=True,
    ).reindex(columns=HISTORY_COLS)
    over = _by_side_grid_rows(_receipts_page(monkeypatch, tmp_path, history)).iloc[0]
    assert (over["Side"], over["Bets"]) == ("Over", 5)
    # Every leg counts in the columns beside it: I and U hit, two of five.
    assert over["Hit%"] == pytest.approx(40.0)
    assert over["Book%"] == pytest.approx(57.5)
    # I alone hit of the four priced; reads 0.62, 0.62, 0.61, 0.72 over books 0.55, 0.55,
    # 0.60, 0.60.
    assert over["Edge captured"] == pytest.approx((0.25 - 0.575) / (0.6425 - 0.575))


def test_edge_captured_header_says_which_legs_it_reads(monkeypatch, tmp_path):
    """The header's tip gave a formula over Hit, Model and Book, which the columns beside it
    stopped reproducing once the number read the priced legs alone."""
    at = _receipts_page(monkeypatch, tmp_path)
    grid = next(
        c for c in at.get("component_instance") if c.proto.id.endswith("receipts_by_side_grid")
    )
    columns = json.loads(grid.proto.json_args)["gridOptions"]["columnDefs"]
    tip = next(c["headerTooltip"] for c in columns if c["headerName"] == "Edge captured")
    assert "legs a sportsbook priced" in tip
    assert "(Hit" not in tip


def _recommended_stats(history: pd.DataFrame = HISTORY) -> pd.DataFrame:
    offers = settled_offers(history)
    return by_split(offers[offers["Recommended"]])


def test_grid_sorts_keys_ascending_then_over_before_under():
    out = by_side_grid(_recommended_stats(), _recommended_stats(), "league")
    assert list(zip(out["League"], out["Side"], strict=True)) == [
        ("NBA", "Over"),
        ("NBA", "Under"),
        ("WNBA", "Over"),
        ("WNBA", "Under"),
    ]


def test_a_game_line_counts_under_its_own_side():
    """A game line's ``Bet`` reads "Over" for "this option hits", so a total's under and an
    away side counted as Overs; the option it names is its ``Game Outcome``."""
    shared = {
        "League": "NBA",
        "Date": "2026-09-28",
        "Bet": "Over",
        "Platform": "Underdog",
        "Game Result": "win",
        "Game ID": "0022600399",
        "Market Level": "matchup",
        "Win Prob": 0.6,
        "Boost": 1.9,
    }
    games = [
        {"Player": "DEN", "Market": "full total under push", "Line": 220.5, "Actual": 210.0}
        | {"Game Market": "total", "Game Outcome": "under", "Game Option ID": "under"},
        {"Player": "DEN", "Market": "full moneyline away loss", "Line": 0.0, "Actual": -8.0}
        | {"Game Market": "moneyline", "Game Outcome": "away", "Game Option ID": "away"},
    ]
    rows = pd.DataFrame([shared | game for game in games]).reindex(columns=HISTORY_COLS)
    stats = by_split(settled_offers(concat_rows([HISTORY, rows], ignore_index=True)))

    cells = stats[stats["split"] == "cell"].set_index("key")["side"]
    assert cells["NBA/full total under push"] == "Under"
    assert cells["NBA/full moneyline away loss"] == "Away"
    assert list(by_side_grid(stats, stats, "side")["Side"]) == ["Over", "Under", "Away"]


def test_grid_scales_rates_to_percentage_points():
    row = by_side_grid(_recommended_stats(), _recommended_stats(), "side").iloc[0]
    # The five Over legs: I and K hit; reads 0.62, 0.62, 0.61, 0.72, 0.72 over books
    # 0.55, 0.55, 0.60, 0.60, 0.60; the two Underdog legs pay the per-pick baseline and the
    # Sleeper legs 1.75, 1.5, 1.5.
    assert row["Hit%"] == pytest.approx(40.0)
    assert row["Breakeven%"] == pytest.approx(100 * 5 / (2 * UNDERDOG_BOOST_BASELINE + 4.75))
    assert row["Model%"] == pytest.approx(65.8)
    assert row["Book%"] == pytest.approx(58.0)
    assert row["Units"] == pytest.approx(-2.0)
    assert row["ROI"] == pytest.approx(-40.0)


def _daily_profit() -> pd.DataFrame:
    # Three months of daily rows; Feb nets the worst month (-41 units) after a strong Jan.
    dates = pd.to_datetime(
        ["2026-01-10", "2026-01-20", "2026-02-05", "2026-02-15", "2026-03-01", "2026-03-10"]
    ).date
    profit = [20.0, 15.0, -25.0, -16.0, 10.0, 12.0]
    df = pd.DataFrame({"_date": dates, "Profit": profit})
    df["Cumulative Profit"] = df["Profit"].cumsum()
    return df


_WM = {"month": "2026-02", "units": -41.0, "n": 612, "win_pct": 0.45}


def test_marker_lands_on_the_worst_months_final_row():
    """The month-end (last-matching-row) point is where the running total sat once
    that bad month finished — the daily-data analogue of the mockup's monthly vertex.
    """
    daily_profit = _daily_profit()
    fig = cumulative_profit_chart(daily_profit, _WM)
    marker = next(t for t in fig.data if t.mode and "markers" in t.mode)
    feb_rows = daily_profit.loc[daily_profit["_date"].astype(str).str.startswith("2026-02")]
    expected_point = feb_rows.iloc[-1]
    assert marker.x[0] == expected_point["_date"]
    assert marker.y[0] == pytest.approx(expected_point["Cumulative Profit"])
    # The label is small text, so it takes the red that clears AA; the dot is a mark.
    assert (marker.textfont.color, marker.marker.color) == (theme.RED_TEXT, theme.RED)


def test_the_units_chart_labels_days_on_a_window_under_a_month(subtests):
    """The axis ticked by month whatever it held, so a week's chart had no date on it."""
    day_ms = 24 * 60 * 60 * 1000
    for days, tick in (
        (7, (day_ms, "%b %-d")),
        (30, (7 * day_ms, "%b %-d")),
        (90, ("M1", "%b '%y")),
    ):
        dates = pd.date_range(end="2026-12-30", periods=days).date
        daily = pd.DataFrame({"_date": dates, "Profit": 1.0, "Cumulative Profit": range(days)})
        with subtests.test(days=days):
            axis = cumulative_profit_chart(daily, {}).layout.xaxis
            assert (axis.dtick, axis.tickformat) == tick


def test_rolling_accuracy_reference_line_sits_at_breakeven():
    offers = settled_offers(HISTORY).assign(_date=lambda o: pd.to_datetime(o["Date"]).dt.date)
    breakeven = cohort_summary(offers)["breakeven_rate"]
    fig = rolling_accuracy_chart(offers, breakeven)
    line = fig.layout.shapes[0]
    assert (line.y0, line.y1) == (breakeven, breakeven)
    assert line.line.dash == "dash"
    assert fig.layout.annotations[0].text == "breakeven"
    assert [trace.name for trace in fig.data] == ["NBA", "WNBA"]
    # NBA's five legs (B and E hit) sit inside one rolling window: 2 of 5 by the last date.
    assert fig.data[0].y[-1] == pytest.approx(0.4)


def test_each_backtest_strategy_wears_a_categorical_chart_colour_and_none_gold():
    """The backtest's fan chart drew four off-palette lines, one the brand gold, which
    DESIGN.md keeps off every data series."""
    with (Path(__file__).resolve().parents[2] / ".streamlit/config.toml").open("rb") as fh:
        palette = tomllib.load(fh)["theme"]["chartCategoricalColors"]
    assert list(STRATEGY_COLORS) == list(PROFIT_SIM_STRATEGIES)
    # Slots 6, 1, 5 and 3: none is the palette's green or red, which mean win and loss here.
    assert list(STRATEGY_COLORS.values()) == [palette[slot - 1] for slot in (6, 1, 5, 3)]
    assert theme.GOLD not in STRATEGY_COLORS.values()


# The first game date a moved prop counts once on, and the last that counts every line.
_ONCE = f"{COUNT_ONCE_FROM:%Y-%m-%d}"


_EVERY_LINE = f"{COUNT_ONCE_FROM - pd.Timedelta(days=1):%Y-%m-%d}"


# Three prophecize runs, each stamping the rows it scored.
_ro_RUNS = pd.date_range("2026-10-08 13:50", periods=3, freq="6h")


# The chosen Under at 20.5 hits on 18 and misses on 25.
_HIT, _MISS = 18.0, 25.0


# A settled Underdog Under that hit, posted at the flat payout (Boost 1.0 -> 1.83), with a
# servable sportsbook quote behind it.
_OFFER = {
    "Player": "A",
    "League": "NBA",
    "Date": "2026-09-30",
    "Market": "PTS",
    "Line": 20.5,
    "Boost": 1.0,
    "Platform": "Underdog",
    "Bet": "Under",
    "Win Prob": 0.6,
    "Market Prob": 0.55,
    "Alt Line": False,
    "Model Version": "v1",
    "Market Projection": 19.5,
    "Actual": _HIT,
}


_PRICED_COLS = {"Payout", "Breakeven", "Hit", "Unit", "Recommended", "Quote"}


_CAL_COLS = ["Cohort", "Alt Line", "Bin", "Predicted", "Actual", "N", "ECE", "ROI"]


def _frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=HISTORY_COLS)


def test_only_settled_posted_sides_count_once_per_platform():
    out = settled_offers(
        _frame(
            _OFFER,
            _OFFER,  # re-persisted: still one offer
            _OFFER | {"Platform": "Sleeper"},  # the same prop on Sleeper is a second bet
            _OFFER | {"Player": "B", "Boost": 0.0},  # side never posted
            _OFFER | {"Player": "C", "Actual": 20.5},  # push
            _OFFER | {"Player": "D", "Actual": np.nan},  # unsettled
        )
    )
    assert sorted(zip(out["Platform"], out["Player"], strict=True)) == [
        ("Sleeper", "A"),
        ("Underdog", "A"),
    ]
    assert set(HISTORY_COLS) | _PRICED_COLS <= set(out.columns)


@pytest.mark.parametrize(
    ("date", "lines"),
    [(_ONCE, [35.5]), (_EVERY_LINE, [33.5, 34.5, 35.5])],
    ids=["from the cutover", "before the cutover"],
)
def test_a_moved_line_counts_once_from_the_cutover(date, lines):
    # 33.5 -> 34.5 -> 35.5, the rows out of order so the stamp decides, not the position.
    moved = _OFFER | {"Date": date}
    out = settled_offers(
        _frame(
            moved | {"Line": 34.5, "Scored At": _ro_RUNS[1]},
            moved | {"Line": 35.5, "Scored At": _ro_RUNS[2]},
            moved | {"Line": 33.5, "Scored At": _ro_RUNS[0]},
        )
    )
    assert sorted(out["Line"]) == lines


def test_legs_price_at_the_platform_payout():
    out = settled_offers(
        _frame(
            _OFFER, _OFFER | {"Player": "B", "Platform": "Sleeper", "Boost": 2.0, "Actual": _MISS}
        )
    )
    np.testing.assert_allclose(out["Payout"], [UNDERDOG_BOOST_BASELINE, 2.0])
    np.testing.assert_allclose(out["Payout"], platform_payout(out["Boost"], out["Platform"]))
    np.testing.assert_allclose(out["Breakeven"], 1 / out["Payout"])
    assert out["Hit"].tolist() == [True, False]
    np.testing.assert_allclose(out["Unit"], [UNDERDOG_BOOST_BASELINE - 1, -1.0])


def test_the_recommended_band_opens_above_even_money_and_closes_at_the_cap():
    payout = pd.Series([1.0, 1.5, RECOMMENDED_PAYOUT_MAX, RECOMMENDED_PAYOUT_MAX + 0.01])
    assert in_recommended_band(payout).tolist() == [False, True, True, False]
    # The 5 %-edge rule reads the same band: a .9 claim clears its edge floor wherever a side pays.
    claim = pd.Series(0.9, index=payout.index)
    assert recommended(claim, payout).tolist() == [False, True, True, False]


def test_worst_month_sums_platform_units_and_ties_to_the_earliest():
    # Flat -110 would call August worst (1-2); its 3.0 hit makes it break even at the
    # platform payout. July and September tie at 0.2 - 1 = -0.8; July is earlier.
    hit = _OFFER | {"Platform": "Sleeper"}
    miss = _OFFER | {"Actual": _MISS}
    offers = settled_offers(
        _frame(
            hit | {"Date": "2026-07-10", "Boost": 1.2},
            miss | {"Date": "2026-07-11"},
            hit | {"Date": "2026-08-10", "Boost": 3.0},
            miss | {"Date": "2026-08-11"},
            miss | {"Date": "2026-08-12"},
            hit | {"Date": "2026-09-10", "Boost": 1.2},
            miss | {"Date": "2026-09-11"},
        )
    )
    assert worst_month(offers) == {
        "month": "2026-07",
        "units": pytest.approx(-0.8),
        "n": 2,
        "win_pct": 0.5,
    }
    assert worst_month(offers.iloc[:0]) == {}


def test_calibration_summary_per_cohort_and_alt_split():
    # Main: two recommended 0.62 legs at 2.0 (one hit), an unrecommended 0.52 hit at 1.8 and
    # a 0.35 miss under the first bin edge (in ROI, not ECE). Alt: two 0.82 hits, at 1.5
    # (recommended) and at 3.0 (past the payout cap, so posted only).
    sleeper = _OFFER | {"Platform": "Sleeper"}
    offers = settled_offers(
        _frame(
            sleeper | {"Player": "A", "Win Prob": 0.62, "Boost": 2.0},
            sleeper | {"Player": "B", "Win Prob": 0.62, "Boost": 2.0, "Actual": _MISS},
            sleeper | {"Player": "C", "Win Prob": 0.52, "Boost": 1.8},
            sleeper | {"Player": "D", "Win Prob": 0.35, "Boost": 1.5, "Actual": _MISS},
            sleeper | {"Player": "E", "Win Prob": 0.82, "Boost": 1.5, "Alt Line": True},
            sleeper | {"Player": "F", "Win Prob": 0.82, "Boost": 3.0, "Alt Line": True},
        )
    )
    out = calibration_summary(offers)
    assert list(out.columns) == _CAL_COLS
    splits = out.groupby(["Cohort", "Alt Line"]).agg(
        N=("N", "sum"), ECE=("ECE", "first"), ROI=("ROI", "first")
    )
    expected = {  # (binned N, ECE, ROI)
        ("posted", False): (3, (2 * 0.12 + 0.48) / 3, (1.0 - 1.0 + 0.8 - 1.0) / 4),
        ("posted", True): (2, 0.18, (0.5 + 2.0) / 2),
        ("recommended", False): (2, 0.12, 0.0),
        ("recommended", True): (1, 0.18, 0.5),
    }
    assert set(splits.index) == set(expected)
    for split, (n, ece, roi) in expected.items():
        assert splits.loc[split, "N"] == n
        assert splits.loc[split, "ECE"] == pytest.approx(ece)
        assert splits.loc[split, "ROI"] == pytest.approx(roi)


_NOW = datetime(2026, 10, 3, 12)


# A settled Underdog Under that hit (Actual below Line), posted at the flat payout
# (Boost 1.0 -> 1.83) with a 0.6 x 1.83 - 1 = 0.098 edge, so it sits in both cohorts.
_rb_OFFER = {
    "Player": "A",
    "League": "NBA",
    "Date": "2026-09-30",
    "Market": "PTS",
    "Line": 20.5,
    "Boost": 1.0,
    "Platform": "Underdog",
    "Bet": "Under",
    "Win Prob": 0.6,
    "Market Prob": 0.55,
    "Alt Line": False,
    "Model Version": "v1",
    "Market Projection": 19.5,
    "Actual": 18.0,
}


def _ledger(*rows: dict) -> pd.DataFrame:
    return compute_realized_by_side(pd.DataFrame(list(rows)), now=_NOW)


def _one(out, *, split="side", key="all", side="Under", cohort="bettable", window_days=30):
    rows = out[
        (out["window_days"] == window_days)
        & (out["cohort"] == cohort)
        & (out["split"] == split)
        & (out["key"] == key)
        & (out["side"] == side)
    ]
    assert len(rows) == 1
    return rows.iloc[0]


def test_units_price_at_the_platform_payout_not_fair_odds():
    # Fair odds on an 0.88 book favourite's Under would pay 1 / 0.12; Underdog pays Boost x
    # its flat baseline, and Sleeper's Boost is the whole decimal payout.
    out = _ledger(
        _rb_OFFER | {"Market Prob": 0.88},
        _rb_OFFER | {"Player": "B", "Platform": "Sleeper", "Boost": 1.5},
    )
    underdog = _one(out, split="platform", key="Underdog")
    assert underdog["units"] == pytest.approx(UNDERDOG_BOOST_BASELINE - 1)
    assert underdog["book_rate"] == pytest.approx(0.88)
    assert _one(out, split="platform", key="Sleeper")["units"] == pytest.approx(0.5)
    assert _one(out)["roi"] == pytest.approx((UNDERDOG_BOOST_BASELINE - 1 + 0.5) / 2)


def test_unposted_side_is_in_neither_cohort():
    # Boost 0 = the platform never posted the chosen side, so it was never a bet.
    out = _ledger(_rb_OFFER, _rb_OFFER | {"Player": "B", "Boost": 0.0, "Win Prob": 0.95})
    for cohort in ("bettable", "recommended"):
        row = _one(out, cohort=cohort)
        assert row["n"] == 1
        assert row["pred_rate"] == pytest.approx(0.6)


# A settled Underdog Under at the flat payout (Boost 1.0 -> 1.83): 0.6 x 1.83 - 1 = 0.098
# clears the recommended edge floor, 0.55 (edge 0.007) does not.
_lg_OFFER = {
    "Player": "A",
    "League": "NBA",
    "Date": "2026-09-26",
    "Market": "PTS",
    "Line": 20.5,
    "Boost": 1.0,
    "Platform": "Underdog",
    "Bet": "Under",
    "Win Prob": 0.6,
    "Market Prob": 0.55,
    "Alt Line": False,
    "Model Version": "v1",
    "Market Projection": 19.5,
    "Actual": _HIT,
}


# Four game days inside the 30-day window are the bootstrap's clusters; _OLD sits outside it.
_DAYS = ("2026-09-26", "2026-09-27", "2026-09-28", "2026-09-29")


_OLD = "2026-08-20"


_EXPECTED_DTYPES = {
    "league": "object",
    "market": "object",
    "computed_at": "datetime64[ns]",
    "window_days": "int16",
    "live_n": "int64",
    "live_gap": "float64",
    "live_gap_lo": "float64",
    "live_gap_hi": "float64",
}


# PTS: six recommended settled legs over the four days; the 0.55 leg, the unsettled leg
# and the recommended leg dated before the window do not count. REB: both recommended
# legs are dated before the window and the leg inside it is not recommended, so the cell
# is absent at 30 days and reads two legs at 90.
_PTS = [
    _lg_OFFER | {"Player": "A", "Date": _DAYS[0]},
    _lg_OFFER | {"Player": "B", "Date": _DAYS[0], "Actual": _MISS},
    _lg_OFFER | {"Player": "C", "Date": _DAYS[1], "Win Prob": 0.7},
    _lg_OFFER | {"Player": "D", "Date": _DAYS[2]},
    _lg_OFFER | {"Player": "E", "Date": _DAYS[2], "Win Prob": 0.7, "Actual": _MISS},
    _lg_OFFER | {"Player": "F", "Date": _DAYS[3]},
    _lg_OFFER | {"Player": "G", "Date": _DAYS[1], "Win Prob": 0.55},
    _lg_OFFER | {"Player": "H", "Date": _DAYS[2], "Actual": np.nan},
    _lg_OFFER | {"Player": "I", "Date": _OLD},
]


_REB = [
    _lg_OFFER | {"Player": "J", "Market": "REB", "Date": _OLD},
    _lg_OFFER | {"Player": "K", "Market": "REB", "Date": _OLD, "Actual": _MISS},
    _lg_OFFER | {"Player": "L", "Market": "REB", "Date": _DAYS[0], "Win Prob": 0.55},
]


# Win Prob - Hit over the six PTS legs: -0.4, 0.6, -0.3, -0.4, 0.7, -0.4.
_PTS_GAP = -0.2 / 6


def _history(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=HISTORY_COLS)


def _gaps(history, *, window_days=30):
    return recommended_gap_by_cell(
        settled_offers(history),
        window_days=window_days,
        now=_NOW,
        # Any fixed seed serves: the pins read the interval only as a bracket of the gap.
        rng=np.random.default_rng(0),
    )


def test_one_row_per_cell_with_recommended_legs_in_the_window():
    out = _gaps(_history(*_PTS, *_REB))
    assert list(out.columns) == list(LIVE_GAP_COLUMNS)
    assert out.dtypes.astype(str).to_dict() == _EXPECTED_DTYPES
    assert out[["league", "market"]].to_numpy().tolist() == [["NBA", "PTS"]]
    row = out.iloc[0]
    assert row["live_n"] == 6
    assert row["live_gap"] == pytest.approx(_PTS_GAP, abs=1e-12)
    assert row["live_gap_lo"] <= row["live_gap"] <= row["live_gap_hi"]
    assert row["live_gap_lo"] < row["live_gap_hi"]
    assert row["window_days"] == 30
    assert row["computed_at"] == pd.Timestamp(_NOW)


def test_precompute_writes_the_graduation_window(tmp_path, monkeypatch):
    path = tmp_path / "live_gap_per_cell.parquet"
    monkeypatch.setattr(nightly, "LIVE_GAP_PATH", path)
    # Dated off the wall clock: the writer anchors its window on now.
    today = datetime.now().date().isoformat()
    precompute_live_gap(_history(*(row | {"Date": today} for row in _PTS)))
    out = pd.read_parquet(path)
    assert out.dtypes.astype(str).to_dict() == _EXPECTED_DTYPES
    assert out["window_days"].tolist() == [max(LIVE_METRICS_WINDOWS)]
    assert out["live_n"].tolist() == [7]


def test_receipts_separates_paper_results_from_partial_replay(monkeypatch, tmp_path):
    day = (pd.Timestamp.now("America/Chicago") - pd.Timedelta(days=1)).date().isoformat()
    path = tmp_path / "entry_results.parquet"
    rows = [
        {
            "day": day,
            "source": source,
            "strategy": "strongest",
            "copy": 0,
            "entries": 2,
            "graded": 2,
            "expected": 0.10,
            "profit": pnl,
            "estimated": 0,
            "flex": 0,
            "sleeper": 0,
        }
        for source, pnl in [("Forward paper", -2.0), ("Partial history", 1.0)]
    ]
    pd.DataFrame(rows).to_parquet(path)
    at = _receipts_page(monkeypatch, tmp_path)
    # A screen reader names a button by its label, and an icon's is the icon's code name.
    assert [(b.proto.label, b.proto.icon) for b in at.get("download_button")] == [
        ("Download entry results", ":material/download:"),
        ("Export the filtered history (CSV)", ":material/download:"),
    ]
    assert at.selectbox(key="entry_evidence").value == "Partial history"
    assert at.dataframe[0].value["Graded ROI"].iloc[0] == 0.5
    # The entry mix sits a fold below the table: beside the rest it ran off the right edge.
    mix = ["Flex", "Sleeper", "Estimated payouts"]
    assert not set(mix) & set(at.dataframe[0].value.columns)
    assert at.expander[0].label == "Flex, Sleeper and estimated payouts"
    assert at.expander[0].dataframe[0].value.columns.tolist() == mix
    at.selectbox(key="entry_evidence").select("Forward paper").run()
    assert not at.exception
    assert at.dataframe[0].value["Graded ROI"].iloc[0] == -1


def _slip(slip_id: str, status: str, payout: float) -> dict:
    return {
        "slip_id": slip_id,
        "saved_at": "2026-12-20T12:00:00",
        "builder_type": "simple",
        "bet_size": 1,
        "platform": "Underdog",
        "play_type": "Power",
        "legs": [{"player": "A", "market": "PTS", "line": 20.5, "bet": "Over"}],
        "payout_multiplier": 3.0,
        "stake": 10.0,
        "model_ev": 1.1,
        "status": status,
        "payout_realized": payout,
    }


def test_your_slips_reads_settled_slips_from_the_archive_and_pending_from_the_shelf(
    monkeypatch, tmp_path
):
    pd.DataFrame([_slip("p", "pending", np.nan)]).to_parquet(tmp_path / "user_slips.parquet")
    settled = [_slip("w", "won", 3.0), _slip("v", "void", 1.0)]
    pd.DataFrame(settled).to_parquet(tmp_path / "user_slips_settled.parquet")

    at = _receipts_page(monkeypatch, tmp_path)

    assert "2 graded · 1 won · 1 pending" in [c.value for c in at.caption]


def test_your_slips_show_when_there_is_no_history_to_draw(monkeypatch, tmp_path, subtests):
    """The page ended at its first empty history section, ahead of the reader's own slips."""
    pd.DataFrame([_slip("w", "won", 3.0)]).to_parquet(tmp_path / "user_slips_settled.parquet")
    cases = {
        "no history": (HISTORY.iloc[:0], "All"),
        "none for the sport": (HISTORY, "MLB"),
        "nothing posted has settled": (HISTORY[HISTORY["Player"] == "G"], "All"),
    }
    for name, (history, sport) in cases.items():
        with subtests.test(name):
            at = _receipts_page(monkeypatch, tmp_path, history)
            at.segmented_control(key="_sport_widget").set_value(sport).run()
            assert not at.exception
            assert "1 graded · 1 won · 0 pending" in [c.value for c in at.caption]
