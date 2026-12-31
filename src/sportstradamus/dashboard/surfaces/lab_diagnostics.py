"""Lab Diagnostics — simulation health, the pillars, market diagnostics and forecast quality.

Opens on whether the game simulation needs someone (``components.sim_health``) and each pricing
pillar's nightly scorecard (``components.pillar_diagnostics``), then combines market-level
diagnostics with professional forecasting metrics following Gneiting & Raftery (2007) and
Murphy (1973). Accuracy, Brier, BSS and reliability score the posted offers
``realized.settled_offers`` keeps; interval coverage scores every prediction once, posted or
not, since it does not depend on the side.
"""

from functools import partial

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import brier_score_loss

from sportstradamus.analysis import (
    compute_brier_skill_score,
    interval_hits,
    murphy_decomposition,
)
from sportstradamus.dashboard.components.game_replay import render_game_replay
from sportstradamus.dashboard.components.grid import render_themed_grid
from sportstradamus.dashboard.components.hero import (
    Stat,
    desk_only_notice,
    empty_mark,
    page_hero,
    section,
    stat_strip,
)
from sportstradamus.dashboard.components.lab_filters import apply_lab_filters, render_lab_filters
from sportstradamus.dashboard.components.pillar_diagnostics import render_pillar_diagnostics
from sportstradamus.dashboard.components.sim_health import render_sim_health
from sportstradamus.dashboard.data import (
    get_prediction_history,
    load_resolved_history_or_stop,
    load_stat_meta,
    posted_offers_or_stop,
    sidebar_filters,
    sport_filtered,
)
from sportstradamus.dashboard.surfaces.lab_diagnostics_charts import (
    bias_bar,
    bias_color,
    bss_bar,
    coverage_bar,
    ev_divergence_bar,
    murphy_decomp_bar,
    reliability_diagram,
    sharpness_histogram,
)
from sportstradamus.dashboard.theme import GREEN, RED
from sportstradamus.helpers import archive_market

# Minimum predicted-probability std; markets below this cluster too tightly
# to discriminate, flagged as likely under-dispersed.
_LOW_SHARPNESS_STD = 0.04

# Fewest posted offers a league-market needs for a row of the accuracy table, and for a
# Murphy decomposition.
_MIN_ACCURACY_OFFERS = 5
_MIN_DECOMPOSITION_OFFERS = 20
_THIN_MARKETS = f"No league-market has {_MIN_ACCURACY_OFFERS} settled offers under these filters."
# Markets the sharpness view draws, the ones with the most offers first.
_SHARPNESS_MARKETS = 12
# Fewest predictions that make an interval's coverage worth reading: in all, and in one league.
_MIN_COVERAGE_PREDICTIONS = 20
_MIN_LEAGUE_COVERAGE_PREDICTIONS = 10
# An interval whose coverage lands within this of its nominal level reads "Good".
_COVERAGE_TOLERANCE = 0.05

# "Start here" strip width: the worst-BSS cells surfaced as metric tiles above the
# market table (spec: find-the-weak-spots framing, the opposite intent from Receipts).
_START_HERE_COUNT = 3

# The columns interval coverage reads: caching on them alone keeps the cache key's hash small.
_COVERAGE_COLS = ["Dist", "CV", "Projection", "Model Param", "Served Skew", "Gate", "Actual"]
# Filter settings kept: enough to flip between a few windows without recomputing.
_COVERAGE_CACHE_ENTRIES = 4


# Coverage inverts every prediction's distribution, about ten seconds over a 90-day window,
# so a rerun that leaves the filters alone reads it back instead.
@st.cache_data(max_entries=_COVERAGE_CACHE_ENTRIES, show_spinner="Scoring interval coverage...")
def _cached_interval_hits(predictions: pd.DataFrame) -> pd.DataFrame:
    return interval_hits(predictions)


page_hero("DIAGNOSTICS")
desk_only_notice()
# Ahead of the stops below: the simulation's health and the pillar scores are the recurring
# jobs' own files, not the history.
render_sim_health()
render_pillar_diagnostics()
render_game_replay()


stat_meta = load_stat_meta()
lab_sel = render_lab_filters(stat_meta, collapsed=False)

history = load_resolved_history_or_stop()

# Sport narrow runs before the sidebar builds its league multiselect, so the
# sidebar only offers that sport's leagues.
history = sport_filtered(history)
if history.empty:
    empty_mark("No data matches the current sport filter.")
    st.stop()

filters = sidebar_filters(history, key_prefix="mkt_", time_window_key="mkt_time")
cutoff = filters["cutoff"]

df = posted_offers_or_stop(filters)
df = apply_lab_filters(df, stat_meta, lab_sel)
if df.empty:
    empty_mark("No data matches the current Lab filter selection.")
    st.stop()

df["_date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date

if cutoff is not None:
    df = df.loc[df["_date"] >= cutoff]

if df.empty:
    empty_mark("No data for selected time window.")
    st.stop()

pred_df = get_prediction_history(
    history,
    leagues=filters["leagues"],
    date_range=filters["date_range"],
)
pred_df = apply_lab_filters(pred_df, stat_meta, lab_sel)
pred_df["_date"] = pd.to_datetime(pred_df["Date"], errors="coerce").dt.date
if cutoff is not None:
    pred_df = pred_df.loc[pred_df["_date"] >= cutoff]

section(
    "Accuracy",
    hint="Accuracy by league-market. Posted sides only: a side the platform never posted was "
    "never a bet. Each offer counts once per platform. A league-market with fewer than "
    f"{_MIN_ACCURACY_OFFERS} offers gets no row here, in Bias or in Skill. "
    "Game lines have no trained cell; Game line replay scores them.",
)
market_rows = []
for (league, market), grp in df.groupby(["League", "Market"]):
    if len(grp) < _MIN_ACCURACY_OFFERS:
        continue
    hits = grp["Hit"]
    pred_over_pct = (grp["Bet"] == "Over").mean()
    actual_over_pct = (grp["Result"] == "Over").mean()
    balance = pred_over_pct - actual_over_pct

    brier = brier_score_loss(hits, grp["Win Prob"].clip(0, 1))
    bss = compute_brier_skill_score(grp)

    row = {
        "League": league,
        "Market": market,
        "Accuracy": round(hits.mean(), 4),
        "Balance": round(balance, 4),
        "Brier": round(brier, 4),
        "BSS": round(bss, 4) if not np.isnan(bss) else None,
        "Samples": len(grp),
    }
    market_rows.append(row)

market_df = pd.DataFrame(market_rows)
if market_df.empty:
    empty_mark(_THIN_MARKETS)
else:
    # stat_meta names a cell by the league's own key, and history keeps the platform's
    # name for NBA and WNBA Underdog fantasy points.
    market_df["market"] = list(map(archive_market, market_df["League"], market_df["Market"]))
    market_df = market_df.merge(
        stat_meta[["league", "market", "dist", "target_normalization"]],
        left_on=["League", "market"],
        right_on=["league", "market"],
        how="left",
    ).rename(columns={"dist": "Family", "target_normalization": "Norm"})
    market_df = market_df.drop(columns=["league", "market"])
    market_df = market_df.sort_values("BSS", ascending=True, na_position="last")

    # Coverage is a diagnostics fact (share of posted offers carrying a stored distribution),
    # not a filter — it lives in the page body, not the shared sidebar filter panel.
    strip = [
        Stat(
            "Dist coverage",
            f"{df['Dist'].notna().mean():.0%}",
            title="Share of the posted offers in the current filter whose prediction stored "
            "a distribution family.",
        )
    ]
    strip += [
        Stat(
            f"{cell['League']} - {cell['Market']}",
            f"{cell['BSS']:+.3f}",
            title="Start here: lowest Brier Skill Score in the current filter.",
            color=RED if cell["BSS"] < 0 else GREEN,
        )
        for _, cell in market_df.dropna(subset=["BSS"]).head(_START_HERE_COUNT).iterrows()
    ]
    stat_strip(strip)

    render_themed_grid(
        market_df,
        numeric_cols=["Accuracy", "Balance", "Brier", "BSS", "Samples"],
        flag_col="BSS",
        flag_below=0.0,
        height=min(720, max(200, 40 + 32 * len(market_df))),
    )
    st.download_button(
        ":material/download:",
        partial(market_df.to_csv, index=False),
        "market_diagnostics.csv",
        "text/csv",
        help="Export the market table (CSV)",
        type="tertiary",
    )

section("Bias", hint="Prediction bias by market: predicted minus actual Over share.")
if market_df.empty:
    empty_mark(_THIN_MARKETS)
else:
    bias_df = market_df.copy()
    bias_df["abs_balance"] = bias_df["Balance"].abs()
    bias_df["Color"] = bias_df["Balance"].apply(bias_color)
    bias_df["Label"] = bias_df["League"] + " - " + bias_df["Market"]
    bias_df = bias_df.sort_values("Balance")
    st.plotly_chart(bias_bar(bias_df), width="stretch")

section(
    "Sharpness",
    hint="Prediction sharpness: the spread of Win Prob per market, for the "
    f"{_SHARPNESS_MARKETS} markets with the most offers.",
)
selected_league = st.selectbox(
    "League for sharpness view",
    ["All", *sorted(df["League"].unique())],
    key="sharp_league",
    label_visibility="collapsed",
)
sharp_df = df if selected_league == "All" else df.loc[df["League"] == selected_league]

if not sharp_df.empty:
    markets_to_show = sorted(sharp_df["Market"].value_counts().head(_SHARPNESS_MARKETS).index)
    sharp_subset = sharp_df.loc[sharp_df["Market"].isin(markets_to_show)]
    st.plotly_chart(sharpness_histogram(sharp_subset, "Win Prob"), width="stretch")

    sharpness_df = sharp_df.groupby("Market")["Win Prob"].std().reset_index()
    sharpness_df.columns = ["Market", "Std(Win Prob)"]
    sharpness_df = sharpness_df.sort_values("Std(Win Prob)")
    low_sharp = sharpness_df.loc[sharpness_df["Std(Win Prob)"] < _LOW_SHARPNESS_STD]
    if not low_sharp.empty:
        st.warning(
            f"Low sharpness (std < {_LOW_SHARPNESS_STD}) — predictions cluster too tightly: "
            f"{', '.join(low_sharp['Market'].tolist())}"
        )

section(
    "Divergence",
    hint="Accuracy by model-book divergence: |projection - line| / line, in quintiles.",
)
if "Projection" in df.columns and "Line" in df.columns:
    ev_df = df.dropna(subset=["Projection", "Line"]).copy()
    ev_df["EV_Div"] = (ev_df["Projection"] - ev_df["Line"]).abs() / ev_df["Line"].clip(lower=0.1)
    ev_df["Div_Bucket"] = pd.qcut(ev_df["EV_Div"], q=5, duplicates="drop")
    div_stats = (
        ev_df.groupby("Div_Bucket", observed=False)
        .agg(Accuracy=("Hit", "mean"), Count=("Hit", "count"))
        .reset_index()
    )
    div_stats["Div_Bucket"] = div_stats["Div_Bucket"].astype(str)
    st.plotly_chart(ev_divergence_bar(div_stats), width="stretch")

cal_df = df.copy()
bins = np.linspace(0.5, 1.0, 11)
cal_df["bin"] = pd.cut(cal_df["Win Prob"], bins=bins)
section(
    "Reliability",
    hint="Forecast quality by proper scoring rules: the reliability diagram. The "
    f"{cal_df['bin'].isna().sum():,} of {len(cal_df):,} offers at or under 50% are not drawn.",
)
cal_stats = (
    cal_df.groupby("bin", observed=False)
    .agg(
        Predicted=("Win Prob", "mean"),
        Actual=("Hit", "mean"),
        Count=("Hit", "count"),
    )
    .reset_index()
)
st.plotly_chart(reliability_diagram(cal_stats), width="stretch")

section("Skill", hint="Brier Skill Score by league-market.")
if market_df.empty:
    empty_mark(_THIN_MARKETS)
else:
    bss_df = market_df.dropna(subset=["BSS"]).copy()
    bss_df["Label"] = bss_df["League"] + " - " + bss_df["Market"]
    bss_df = bss_df.sort_values("BSS", ascending=True)
    st.plotly_chart(bss_bar(bss_df), width="stretch")

section(
    "Murphy decomposition",
    hint="Brier score decomposition (Murphy 1973): BS = Reliability - Resolution + "
    "Uncertainty. Good models have low reliability (well-calibrated) and high resolution "
    "(discriminative). A league-market with fewer than "
    f"{_MIN_DECOMPOSITION_OFFERS} offers gets no bar.",
)
decomp_rows = []
for (league, market), grp in df.groupby(["League", "Market"]):
    if len(grp) < _MIN_DECOMPOSITION_OFFERS:
        continue
    d = murphy_decomposition(grp)
    d["League"] = league
    d["Market"] = market
    decomp_rows.append(d)

if decomp_rows:
    decomp_df = pd.DataFrame(decomp_rows)
    decomp_df["Label"] = decomp_df["League"] + " - " + decomp_df["Market"]
    decomp_df = decomp_df.sort_values("Brier")
    st.plotly_chart(murphy_decomp_bar(decomp_df), width="stretch")
else:
    empty_mark(
        f"No league-market has {_MIN_DECOMPOSITION_OFFERS} settled offers under these filters."
    )

if "Dist" in pred_df.columns and "Actual" in pred_df.columns:
    cov_df = pred_df.dropna(subset=["Dist", "Actual"])
    if len(cov_df) >= _MIN_COVERAGE_PREDICTIONS:
        section(
            "Interval coverage",
            hint="Prediction interval coverage: share of actuals inside each nominal interval.",
        )
        hits = _cached_interval_hits(cov_df[_COVERAGE_COLS])
        cov_display = pd.DataFrame(
            [
                {
                    "Nominal Level": f"{int(level * 100)}%",
                    "Actual Coverage": f"{cov:.1%}",
                    "Status": "Good"
                    if abs(cov - level) < _COVERAGE_TOLERANCE
                    else ("Overconfident" if cov < level else "Underconfident"),
                }
                for level, cov in hits.mean().items()
            ]
        )
        st.dataframe(cov_display, width="stretch", hide_index=True)

        by_league = hits.groupby(cov_df["League"])
        league_cov = by_league.mean().loc[by_league.size() >= _MIN_LEAGUE_COVERAGE_PREDICTIONS]
        if not league_cov.empty:
            cov_rows = league_cov.melt(
                var_name="Nominal", value_name="Actual", ignore_index=False
            ).reset_index()
            st.plotly_chart(coverage_bar(cov_rows), width="stretch")
