"""Receipts — the "prove it" surface.

The single-leg benchmark prices ``realized.settled_offers``: sides the platform posted, one bet per
platform, each graded at the platform's real payout. The hero is the model's recommended
legs (the 5 %-edge rule the board ran before EV led it) with every posted side as context;
beneath it the recommended legs' cumulative units, skeptic checks (CLV beat rate, Brier,
worst month — losers shown, never hidden), the realized-by-side panel, your tracked slips,
accuracy trends alongside the standard-vs-alt-line reliability diagram, the full CLV
breakdown, and the folded-in strategy simulator. A skeptic should be able to verify
profitability unaided.
"""

from datetime import UTC, datetime
from functools import partial

import pandas as pd
import streamlit as st
from sklearn.metrics import brier_score_loss

from sportstradamus import clv, realized
from sportstradamus.analysis import compute_book_brier_skill_score
from sportstradamus.dashboard.components.by_side import render_by_side
from sportstradamus.dashboard.components.hero import (
    Stat,
    desk_only_notice,
    empty_mark,
    page_hero,
    section,
    stat_strip,
)
from sportstradamus.dashboard.components.profit_sim import (
    render_entry_results,
    render_profit_sim,
    render_profit_sim_summary,
)
from sportstradamus.dashboard.components.receipts_hero import (
    WINDOW_LABELS,
    WINDOW_OPTIONS,
    render_receipts_hero,
    window_offers,
)
from sportstradamus.dashboard.components.tickets import build_tickets, render_tickets
from sportstradamus.dashboard.data import (
    format_ts,
    load_calibration_summary,
    load_entry_results,
    load_history,
    load_profit_sim_summary,
    load_resolve_meta,
    load_settled_slips,
    load_user_slips,
    posted_offers_or_stop,
    sidebar_filters,
    sport_filtered,
    warn_failed_resolution,
)
from sportstradamus.dashboard.surfaces.receipts_charts import (
    cumulative_profit_chart,
    reliability_diagram,
    rolling_accuracy_chart,
)

page_hero("THE RECEIPTS")
desk_only_notice()


section("Entry simulator", hint="Replayed entries built from the captured boards")
render_entry_results(load_entry_results())
section("Single legs", hint="The single-leg record of every posted side")
# The slip record stands below the history sections and is drawn ahead of them: a page with no
# history to show stops inside them.
history_sections = st.container()

section("Slip record", hint="Every slip you locked, graded nightly")
# The live file holds pending slips; nightly moves each settled one to the archive.
user_slips = pd.concat([load_user_slips(), load_settled_slips()], ignore_index=True)
if user_slips.empty:
    empty_mark("No locked slips")
else:
    has_status = "status" in user_slips.columns
    pending_n = int((user_slips["status"] == "pending").sum()) if has_status else len(user_slips)
    graded = (
        user_slips.loc[user_slips["status"] != "pending"] if has_status else user_slips.iloc[:0]
    )
    if not graded.empty:
        wins = int((graded["status"] == "won").sum())
        st.caption(f"{len(graded)} graded · {wins} won · {pending_n} pending")
    else:
        st.caption(f"{pending_n} pending")
    tickets = build_tickets(user_slips.sort_values("saved_at", ascending=False))
    render_tickets(tickets)

with history_sections:
    history = load_history()

    if history.empty:
        st.warning("No prediction history found. Run `prophecize` first.")
        st.stop()

    meta = load_resolve_meta()
    if meta.get("last_run"):
        st.caption(format_ts(meta["last_run"]))
    else:
        st.warning(
            "Nightly resolution has not run yet. Run `sportstradamus reflect` to resolve "
            "prediction outcomes."
        )
    warn_failed_resolution(meta)

    # Sport narrow runs before the sidebar builds its league multiselect, so the
    # sidebar only offers that sport's leagues.
    history = sport_filtered(history)
    if history.empty:
        empty_mark("No resolved predictions match the current sport filter")
        st.stop()

    filters = sidebar_filters(history, key_prefix="receipts_")
    df = posted_offers_or_stop(filters)
    df["_date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date

    # The window scopes the hero, its cumulative units and worst month, and the by-side
    # panel; every other df-consuming section below keeps reading the full filtered df.
    window = st.segmented_control(
        "Window",
        WINDOW_OPTIONS,
        default="All",
        required=True,
        format_func=lambda w: WINDOW_LABELS.get(w, w),
        key="receipts_window",
        label_visibility="collapsed",
    )
    df_windowed = window_offers(df, window, datetime.now(UTC))
    recommended = df_windowed[df_windowed["Recommended"]]
    render_receipts_hero(realized.cohort_summary(recommended), realized.cohort_summary(df_windowed))

    wm = realized.worst_month(recommended)
    daily_profit = recommended.groupby("_date").agg(Profit=("Unit", "sum")).reset_index()
    daily_profit["Cumulative Profit"] = daily_profit["Profit"].cumsum()
    if daily_profit.empty:
        empty_mark("No recommended legs settled in this window")
    else:
        st.plotly_chart(cumulative_profit_chart(daily_profit, wm), width="stretch")

    st.download_button(
        "Export the filtered history (CSV)",
        partial(df.to_csv, index=False),
        "history_filtered.csv",
        "text/csv",
        icon=":material/download:",
        type="tertiary",
    )

    section("Skeptic checks", hint="Closing-line value, Brier score and the worst month")
    clv_summary = clv.summarize(df)
    # A game line the model never priced has money to count and no chance to score.
    priced = df.dropna(subset=["Win Prob"])
    brier = brier_score_loss(priced["Hit"], priced["Win Prob"].clip(0, 1)) if len(priced) else None
    book_skill = compute_book_brier_skill_score(df)

    stat_strip(
        [
            Stat(
                "CLV beat rate",
                f"{clv_summary['frac_beat_close']:.1%}" if clv_summary["n"] else "—",
                f"{clv_summary['n']:,} legs with close"
                if clv_summary["n"]
                else "no close data yet",
            ),
            # A positive skill score is a Brier lower than the book's, so it reads green.
            Stat(
                "Brier",
                f"{brier:.4f}" if brier is not None else "—",
                f"{book_skill:+.1%} vs book" if pd.notna(book_skill) else "",
                good=bool(book_skill > 0) if pd.notna(book_skill) else None,
                title=f"Scored on the {len(priced):,} of {len(df):,} legs the model priced; the "
                "comparison, on those a sportsbook priced too.",
            ),
            # Losers are shown, never hidden: a losing worst month reads red.
            Stat(
                "Worst month",
                wm["month"] if wm else "—",
                f"{wm['units']:+.1f}u · {wm['n']} bets" if wm else "",
                good=wm["units"] >= 0 if wm else None,
            ),
        ]
    )

    section("By side", hint="Realized by side at platform payouts")
    render_by_side(
        realized.by_split(recommended),
        realized.by_split(recommended.dropna(subset=["Market Prob"])),
    )

trend_col, cal_col = st.columns(2)

with trend_col:
    section("Accuracy", hint="Rolling 30-day accuracy by league")
    breakeven = realized.cohort_summary(df)["breakeven_rate"]
    st.plotly_chart(rolling_accuracy_chart(df, breakeven), width="stretch")

with cal_col:
    section(
        "Calibration",
        hint="Predicted vs realized hit rate of every posted leg, nightly: every sport, "
        "whatever this page's filters",
    )
    cal_summary = load_calibration_summary()
    # A snapshot written before the cohort split has no Cohort column; the next nightly
    # reflect rewrites it.
    if cal_summary.empty or "Cohort" not in cal_summary.columns:
        empty_mark("No calibration yet")
    else:
        st.plotly_chart(reliability_diagram(cal_summary), width="stretch")
        posted_cal = cal_summary.loc[cal_summary["Cohort"] == "posted"]
        std_split = posted_cal.loc[~posted_cal["Alt Line"]]
        alt_split = posted_cal.loc[posted_cal["Alt Line"]]
        stat_strip(
            [
                Stat(
                    "Realized ECE",
                    f"{std_split['ECE'].iloc[0]:.1%}" if not std_split.empty else "—",
                ),
                Stat(
                    "Standard ROI",
                    f"{std_split['ROI'].iloc[0]:+.1%}" if not std_split.empty else "—",
                ),
                Stat(
                    "Alt / ladder ROI",
                    f"{alt_split['ROI'].iloc[0]:+.1%}" if not alt_split.empty else "—",
                ),
            ]
        )
        # A recommended leg's Win Prob clears the first bin edge (a 5% edge at a payout of
        # 2.5x or less needs 0.42), so N-weighting the bins of both alt-line splits gives
        # the whole cohort's ECE and ROI.
        rec_cal = cal_summary.loc[cal_summary["Cohort"] == "recommended"]
        rec_n = rec_cal["N"].sum()
        rec_error = (rec_cal["N"] * (rec_cal["Predicted"] - rec_cal["Actual"]).abs()).sum()
        stat_strip(
            [
                Stat("Recommended ECE", f"{rec_error / rec_n:.1%}" if rec_n else "—"),
                Stat(
                    "Recommended ROI",
                    f"{(rec_cal['N'] * rec_cal['ROI']).sum() / rec_n:+.1%}" if rec_n else "—",
                ),
            ]
        )

section("Closing line", hint="Closing-line value: how the posted line moved after the pick")
if clv_summary["n"] == 0:
    empty_mark("No closing lines yet")
else:
    model_clv = clv_summary["model_clv_mean"]
    stat_strip(
        [
            Stat(
                "Close coverage",
                f"{clv_summary['n'] / len(df):.1%}",
                f"{clv_summary['n']:,} of {len(df):,} legs",
            ),
            Stat("Mean market CLV", f"{clv_summary['market_clv_mean']:+.3f}"),
            Stat("Mean model CLV", f"{model_clv:+.3f}" if pd.notna(model_clv) else "—"),
            Stat("Beat-close rate", f"{clv_summary['frac_beat_close']:.1%}"),
        ]
    )

    segments = clv_summary["segments"]
    if not segments.empty:
        st.dataframe(
            segments,
            width="stretch",
            hide_index=True,
            column_config={
                "n": st.column_config.NumberColumn("Legs", format="%d"),
                "market_clv": st.column_config.NumberColumn("Market CLV", format="%+.3f"),
                "frac_beat_close": st.column_config.NumberColumn("Beat close", format="percent"),
            },
        )

section(
    "Benchmark",
    hint="Single-leg strategy benchmark, run nightly: every sport, whatever this page's filters. "
    "Tune the backtest follows the sport switch alone",
)
render_profit_sim_summary(load_profit_sim_summary())
# A collapsed expander still runs its body: open state gates the Monte Carlo, the slowest
# work on the page, so it runs only on request.
backtest = st.expander("Tune the backtest", key="receipts_backtest", on_change="rerun")
if backtest.open:
    with backtest:
        render_profit_sim(history)
