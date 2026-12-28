"""Lab Correlations — correlation effectiveness, hit rates, parlay calibration."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sportstradamus.dashboard import theme
from sportstradamus.dashboard.components.hero import (
    Stat,
    desk_only_notice,
    empty_mark,
    page_hero,
    section,
    stat_strip,
)
from sportstradamus.dashboard.components.lab_filters import render_lab_filters
from sportstradamus.dashboard.data import (
    format_ts,
    load_corr_market_summary,
    load_history,
    load_parlays,
    load_resolve_meta,
    load_stat_meta,
    sidebar_filters,
    sport_filtered,
)
from sportstradamus.dashboard.surfaces.lab_correlations_charts import (
    MIN_PAIR_OBSERVATIONS,
    corr_heatmap,
    worst_driver_pair,
)

# Lab Correlations only ever plots/aggregates these scalar parlay columns; projecting the
# read skips the multi-GB list<float> struct columns (legs, Corr/Boost Pairs) of the
# parlay_hist/ day partitions, turning a multi-second load into a fast one.
_PARLAY_SCALAR_COLS = (
    "Date",
    "League",
    "Platform",
    "Legs Resolved",
    "Misses",
    "EV",
    "Fit Indep P",
    "Boost",
    "Bet Size",
)
# The value-add scatter draws one point per resolved parlay; cap the plotted sample so a full
# history (1.7M rows) can't choke the browser. The metrics below still use the full frame.
_SCATTER_MAX = 20_000
_SCATTER_SEED = 17
# The calibration chart's bins: this many, evenly from 0 to this quantile of the predicted
# probabilities. The section's hover counts the parlays outside them.
_CALIBRATION_BINS = 10
_CALIBRATION_TOP_QUANTILE = 0.95

# The pair matrix's scopes, as the summary names each and as the page words it.
_SCOPES = {"same_team": "Same team", "opposing": "Opposing"}

meta = load_resolve_meta()
page_hero("CORRELATIONS", format_ts(meta["last_run"]) if meta.get("last_run") else None)
desk_only_notice()


# Mounted for session consistency with the other two Lab pages (widget keys are
# shared across all three); this page's frames are one-row-per-parlay or a
# market-pair grid, neither of which fits apply_lab_filters' (league, market)
# join contract, so no frame here is re-filtered through the selection.
render_lab_filters(load_stat_meta(), collapsed=True)

history = load_history()
parlays = load_parlays(columns=_PARLAY_SCALAR_COLS)

if parlays.empty:
    st.warning("No parlay history found. Run `prophecize` first.")
    st.stop()

# Sport narrow runs before the sidebar builds its league multiselect, so the
# sidebar only offers that sport's leagues.
history = sport_filtered(history)
parlays = sport_filtered(parlays)
if parlays.empty:
    empty_mark("No parlays match the current sport filter.")
    st.stop()

filters = sidebar_filters(
    history if not history.empty else parlays, key_prefix="corr_", time_window_key="corr_time"
)
cutoff = filters["cutoff"]

pf = parlays.copy()
pf["_date"] = pd.to_datetime(pf["Date"], errors="coerce").dt.date
pf = pf.loc[pf["_date"].notna()]

if cutoff is not None:
    pf = pf.loc[pf["_date"] >= cutoff]

if filters["date_range"]:
    pf = pf.loc[
        (pf["_date"] >= filters["date_range"][0]) & (pf["_date"] <= filters["date_range"][1])
    ]
if filters["leagues"]:
    pf = pf.loc[pf["League"].isin(filters["leagues"])]
if filters["platforms"]:
    pf = pf.loc[pf["Platform"].isin(filters["platforms"])]

resolved = pf.dropna(subset=["Legs Resolved"]).copy()
if not resolved.empty:
    resolved[["Legs Resolved", "Misses"]] = resolved[["Legs Resolved", "Misses"]].astype(int)
    resolved["Hit"] = (resolved["Misses"] == 0).astype(int)

if resolved.empty:
    empty_mark("No resolved parlays match the current filters.")
    st.stop()

has_indep = resolved["Fit Indep P"].notna().any()
has_corr = resolved["EV"].notna().any()
# EV and Fit Indep P are payout-scaled values at the legs' fitted chances, so dividing by Boost,
# the payout, recovers the joint probabilities the charts want: p_corr is the copula-adjusted
# one, p_indep prices the parlay as if its legs were independent. Parlays stored before either
# column existed read blank and leave the charts that need it.
if has_corr:
    resolved["p_corr"] = resolved["EV"] / resolved["Boost"]
if has_indep:
    resolved["p_indep"] = resolved["Fit Indep P"] / resolved["Boost"]

# Hoisted so the diagnostic callout below and "Correlation Value-Add" further
# down share one boosted/not-boosted split instead of computing it twice.
scatter_df = pd.DataFrame()
above_line = pd.DataFrame()
below_line = pd.DataFrame()
if has_indep and has_corr:
    scatter_df = resolved.dropna(subset=["p_indep", "p_corr"]).copy()
    scatter_df["Outcome"] = scatter_df["Hit"].map({1: "Hit", 0: "Miss"})
    above_line = scatter_df.loc[scatter_df["p_corr"] > scatter_df["p_indep"]]
    below_line = scatter_df.loc[scatter_df["p_corr"] <= scatter_df["p_indep"]]

if len(above_line) > 0 and len(below_line) > 0:
    boosted_rate = above_line["Hit"].mean()
    unboosted_rate = below_line["Hit"].mean()
    if boosted_rate < unboosted_rate:
        driver = worst_driver_pair(above_line)
        driver_note = (
            f" {driver[0]} ↔ {driver[1]} is the most frequent driver pair — check it first."
            if driver is not None
            else ""
        )
        st.warning(
            f"Correlation isn't paying here: boosted parlays hit {boosted_rate:.1%} vs "
            f"{unboosted_rate:.1%} unboosted — the copula may be over-adjusting.{driver_note}"
        )

section(
    "Pair matrix",
    hint="Stat-pair correlation matrix for one league. A pair averaged over fewer than "
    f"{MIN_PAIR_OBSERVATIONS} team samples is left blank.",
)
# One matrix is per-league; reuse the sidebar's league selection instead of a second league
# picker. With exactly one league in scope there's nothing to choose, so the selectbox only
# appears when the sidebar leaves more than one league selected.
matrix_leagues = filters["leagues"] or sorted(parlays["League"].unique())
if len(matrix_leagues) == 1:
    heatmap_league = matrix_leagues[0]
else:
    heatmap_league = st.selectbox(
        "League", matrix_leagues, key="corr_heatmap_league", label_visibility="collapsed"
    )
corr_summary = load_corr_market_summary(heatmap_league)

if corr_summary.empty:
    empty_mark(f"No correlation matrices generated yet for {heatmap_league}: run correlate.")
else:
    scope = st.radio(
        "Scope",
        list(_SCOPES),
        format_func=_SCOPES.get,
        horizontal=True,
        key="corr_heatmap_scope",
        label_visibility="collapsed",
    )
    # Empirical-vs-model rho overlay is the §6.4 follow-up — not built here.
    if corr_summary["scope"].eq(scope).any():
        st.plotly_chart(corr_heatmap(corr_summary, heatmap_league, scope), width="stretch")
    else:
        empty_mark(f"No {_SCOPES[scope].lower()} pair is on record for {heatmap_league}.")

st.download_button(
    ":material/download:",
    lambda frame=resolved: frame.drop(
        columns=["Corr Pairs", "Boost Pairs", "Leg Probs"], errors="ignore"
    ).to_csv(index=False),
    "parlays_filtered.csv",
    "text/csv",
    help="Export the filtered parlays (CSV)",
    type="tertiary",
)

value_add_hint = "Independent vs correlation-adjusted joint probability, one point a parlay."
if len(scatter_df) > _SCATTER_MAX:
    value_add_hint += (
        f" Scatter shows a random {_SCATTER_MAX:,} of {len(scatter_df):,} resolved parlays; "
        "the metrics below use all of them."
    )
section("Value-add", hint=value_add_hint)

if scatter_df.empty:
    empty_mark("No parlay here carries both chances, independent and correlation-adjusted.")
else:
    plot_df = scatter_df
    if len(scatter_df) > _SCATTER_MAX:
        plot_df = scatter_df.sample(n=_SCATTER_MAX, random_state=_SCATTER_SEED)
    fig_scatter = px.scatter(
        plot_df,
        x="p_indep",
        y="p_corr",
        color="Outcome",
        color_discrete_map={"Hit": theme.GREEN, "Miss": theme.RED},
        # A shape beside the colour: green against red alone is lost to a colour-blind reader.
        symbol="Outcome",
        symbol_map={"Hit": "circle", "Miss": "x"},
        opacity=0.5,
        labels={
            "p_indep": "Independent joint probability",
            "p_corr": "Correlation-adjusted probability",
        },
    )
    lim = float(scatter_df[["p_indep", "p_corr"]].to_numpy().max())
    fig_scatter.add_trace(
        go.Scatter(
            x=[0, lim],
            y=[0, lim],
            mode="lines",
            line={"dash": "dash", "color": "gray"},
            name="No adjustment (independent)",
        )
    )
    fig_scatter.update_layout(height=500)
    st.plotly_chart(fig_scatter, width="stretch")

    stat_strip(
        [
            Stat("Boosted", f"{len(above_line):,}", title="Correlation-boosted parlays"),
            Stat(
                "Hit · boosted",
                f"{above_line['Hit'].mean():.1%}" if len(above_line) > 0 else "—",
            ),
            Stat(
                "Hit · not boosted",
                f"{below_line['Hit'].mean():.1%}" if len(below_line) > 0 else "—",
            ),
        ]
    )

section("Boost vs hit", hint="Hit rate by correlation boost quintile; bar labels count parlays.")
if "Boost" in resolved.columns:
    boost_df = resolved.copy()
    boost_df["Boost_Bucket"] = pd.qcut(boost_df["Boost"], q=5, duplicates="drop")

    boost_stats = (
        boost_df.groupby("Boost_Bucket", observed=False)
        .agg(
            Hit_Rate=("Hit", "mean"),
            Count=("Hit", "count"),
        )
        .reset_index()
    )
    boost_stats["Boost_Bucket"] = boost_stats["Boost_Bucket"].astype(str)

    fig_boost = px.bar(
        boost_stats,
        x="Boost_Bucket",
        y="Hit_Rate",
        text="Count",
        labels={"Boost_Bucket": "Boost Range", "Hit_Rate": "Hit Rate"},
    )
    fig_boost.update_layout(height=400)
    st.plotly_chart(fig_boost, width="stretch")

section("Parlay size", hint="Hit rate by parlay size, per platform.")

for platform in sorted(resolved["Platform"].unique()):
    plat_df = resolved.loc[resolved["Platform"] == platform]
    st.markdown(f"**{platform}**")

    size_data = []
    for size in sorted(plat_df["Bet Size"].unique()):
        sdf = plat_df.loc[plat_df["Bet Size"] == size]
        if len(sdf) == 0:
            continue
        row = {
            "Size": int(size),
            "Count": len(sdf),
            "Hit Rate": round(sdf["Hit"].mean(), 4),
            "Hit All": int((sdf["Misses"] == 0).sum()),
            "Missed 1": int((sdf["Misses"] == 1).sum()),
            "Missed 2+": int((sdf["Misses"] >= 2).sum()),
        }
        if "p_corr" in sdf.columns and sdf["p_corr"].notna().any():
            row["Predicted P"] = round(sdf["p_corr"].mean(), 4)
        if "p_indep" in sdf.columns and sdf["p_indep"].notna().any():
            row["Independent P"] = round(sdf["p_indep"].mean(), 4)
        size_data.append(row)

    if size_data:
        size_df = pd.DataFrame(size_data)
        st.dataframe(size_df, width="stretch", hide_index=True)

        miss_cols = ["Hit All", "Missed 1", "Missed 2+"]
        miss_df = size_df[["Size", *miss_cols]].melt(
            id_vars="Size", var_name="Outcome", value_name="Count"
        )
        fig_miss = px.bar(
            miss_df,
            x="Size",
            y="Count",
            color="Outcome",
            barmode="stack",
            color_discrete_map={
                "Hit All": theme.GREEN,
                "Missed 1": theme.ORANGE,
                "Missed 2+": theme.RED,
            },
            labels={"Size": "Parlay Size", "Count": "Parlays"},
        )
        fig_miss.update_layout(height=350)
        st.plotly_chart(fig_miss, width="stretch")

if "p_corr" in resolved.columns and resolved["p_corr"].notna().any():
    cal_df = resolved.dropna(subset=["p_corr"]).copy()
    bins = np.linspace(
        0, cal_df["p_corr"].quantile(_CALIBRATION_TOP_QUANTILE), _CALIBRATION_BINS + 1
    )
    cal_df["p_bin"] = pd.cut(cal_df["p_corr"], bins=bins)
    section(
        "Calibration",
        hint="Parlay calibration: predicted correlated probability vs hit rate, in "
        f"{_CALIBRATION_BINS} bins up to the predictions' {_CALIBRATION_TOP_QUANTILE:.0%} "
        f"quantile. The {cal_df['p_bin'].isna().sum():,} of {len(cal_df):,} parlays outside "
        "them are not drawn.",
    )
    cal_stats = (
        cal_df.groupby("p_bin", observed=False)
        .agg(
            Predicted=("p_corr", "mean"),
            Actual=("Hit", "mean"),
            Count=("Hit", "count"),
        )
        .reset_index()
        .dropna(subset=["Predicted"])
    )

    fig_pcal = go.Figure()
    fig_pcal.add_trace(
        go.Scatter(
            x=[0, cal_stats["Predicted"].max()],
            y=[0, cal_stats["Predicted"].max()],
            mode="lines",
            line={"dash": "dash", "color": "gray"},
            name="Perfect",
        )
    )
    fig_pcal.add_trace(
        go.Scatter(
            x=cal_stats["Predicted"],
            y=cal_stats["Actual"],
            mode="lines+markers",
            name="Model",
            text=[f"n={c}" for c in cal_stats["Count"]],
        )
    )
    fig_pcal.update_layout(
        xaxis_title="Predicted Correlated Probability",
        yaxis_title="Actual Hit Rate",
        height=400,
    )
    st.plotly_chart(fig_pcal, width="stretch")
