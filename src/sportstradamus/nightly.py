"""Nightly resolution script for Sportstradamus.

Runs after games finish to:
1. Fetch latest stats from league APIs (update)
2. Fill in Actual column in history
3. Fill in Close Market Prob / Market CLV / Model CLV per offer
4. Resolve parlay_hist (Legs Resolved/Misses), user slips and the simulated-bettor ledger
5. Write resolve_meta.json with last-run timestamp
6. Compute and persist per-(league, market) live metrics (Gate 2)
7. Persist the realized-by-side, live-gap, profit-sim and calibration summaries; fold the
   modifier overlay; write the money table
8. Store the night's games for the simulation, stamp the books' same-line price and
   the simulation's on history rows no scoring run stamped, write the EV fit's table,
   replay the finished games for the simulation's monitor, refit its weekly table where one
   is due, simulate the games of the days ahead, grade each pillar on the window the fit
   read and say how the simulation's health stands
9. Last, the upkeep stages in ``upkeep.py``: the odds backfill and the collectors and
   monthly jobs that are due

Each step is a named stage (``helpers/stages.py``): one that fails is recorded and the rest
still run, and the job exits 1 at its end. Cron runs it through
``scripts/run_job.sh reflect``; the schedule is in ``docs/OPERATIONS.md``.
"""

import importlib.resources as pkg_resources
import json
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from time import perf_counter

import click
import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus import clv, data, plays, realized, simulation
from sportstradamus.analysis import (
    annotate_offer_outcomes,
    check_bet,
    compute_book_brier_skill_score,
    game_leg_result,
    gameday_rows_for,
    precompute_profit_sim_summary,
    resolve_history,
    resolve_leg,
)
from sportstradamus.blend import live_fit, pillar_scores
from sportstradamus.blend.game_app_replay import (
    app_price_scorecard,
    captured_slate_starts,
    replay_legs,
)
from sportstradamus.blend.game_validation import (
    game_replay_starts,
    pregame_game_forecasts,
)
from sportstradamus.consensus import book_consensus
from sportstradamus.helpers import Archive, get_logger, model_changes
from sportstradamus.helpers.bootstrap import bootstrap_mean_ci_clustered
from sportstradamus.helpers.cli_options import LOG_LEVEL_OPTION
from sportstradamus.helpers.io import (
    BOOK_CONSENSUS_PATH,
    CALIBRATION_SUMMARY_PATH,
    GAME_APP_REPLAY_DIR,
    GAME_APP_REPLAY_SCORECARD_PATH,
    HISTORY_PATH,
    LIVE_FIT_PATH,
    LIVE_GAP_PATH,
    LIVE_METRICS_PATH,
    PARLAY_HIST_PATH,
    PILLAR_CALIBRATION_PATH,
    PILLAR_SCORES_PATH,
    PLAY_RECORD_PATH,
    PROFIT_SIM_SUMMARY_PATH,
    REALIZED_BY_SIDE_PATH,
    archive_settled_slips,
    atomic_write_json,
    atomic_write_parquet,
    read_history,
    read_parlay_hist,
    read_user_slips,
    write_history,
    write_parlay_hist,
    write_user_slips,
)
from sportstradamus.helpers.parlay_modifiers import fold_overlay
from sportstradamus.helpers.stages import Stages
from sportstradamus.prediction.entry_pricing import settled_multiplier
from sportstradamus.prediction.mixed_entries import settled_quote_payout
from sportstradamus.prediction.payouts import LEG_LOSS, LEG_PUSH, LEG_WIN
from sportstradamus.realized import calibration_summary, compute_realized_by_side, settled_offers
from sportstradamus.simulation import health, monitor
from sportstradamus.stats import StatsMLB, StatsNBA, StatsNFL, StatsNHL, StatsWNBA, pair_links
from sportstradamus.stats.game_scores import SettledGames
from sportstradamus.strategies import ledger_bankroll, ledger_settlement, ledger_store
from sportstradamus.strategies.entry_replay import write_entry_results
from sportstradamus.training import pair_mix
from sportstradamus.upkeep import run_upkeep

logger = get_logger("reflect")

LEAGUE_CLASSES = {
    "NBA": StatsNBA,
    "WNBA": StatsWNBA,
    "MLB": StatsMLB,
    "NFL": StatsNFL,
    "NHL": StatsNHL,
}

# The stages whose counts resolve_meta.json holds, by the word its closing line and the
# dashboard use for each: a failed one is named there, since it has no count to show.
RESOLVE_STAGES = {
    "grade history": "history",
    "grade parlays": "parlays",
    "grade slips": "slips",
    "settle ledger": "ledger",
}

# Rolling windows for live-metrics aggregation (Stage 0 deliverable 0.2).
# 7-day catches recency drift; 30-day is the graduation gate window.
LIVE_METRICS_WINDOWS = (7, 30)
# The columns of live_metrics_per_market.parquet, in order, with the dtypes its readers
# (check_graduation, the backfill script) join on. The schema is fixed: do not reorder,
# rename, or add columns without coordinating with them.
_LIVE_METRICS_DTYPES = {
    "league": "object",
    "market": "object",
    "computed_at": "datetime64[ns]",
    "window_days": "int16",
    "n_settled": "int64",
    "book_bss": "float64",
    "empirical_over_rate": "float64",
    "predicted_over_rate": "float64",
    "precision_over_live": "float64",
    "precision_under_live": "float64",
    "top_decile_mae": "float64",
    "profit_sim_yield": "float64",
    "profit_sim_kelly_yield": "float64",
}
LIVE_METRICS_COLUMNS = tuple(_LIVE_METRICS_DTYPES)
# The measured columns, NaN in a cell with nothing settled in its window.
_LIVE_METRICS_MEASURES = tuple(
    column for column, dtype in _LIVE_METRICS_DTYPES.items() if dtype == "float64"
)
# live_gap_per_cell.parquet, the live half of the selected-tail read
# (docs/handoffs/train-live-gap.md): the recommended cohort's (read - hit) per cell.
LIVE_GAP_COLUMNS = (
    "league",
    "market",
    "computed_at",
    "window_days",
    "live_n",
    "live_gap",
    "live_gap_lo",
    "live_gap_hi",
)
# Pinned so a run with nothing recommended writes the same parquet schema as a full one.
_LIVE_GAP_DTYPES = {
    "league": "object",
    "market": "object",
    "computed_at": "datetime64[ns]",
    "window_days": "int16",
    "live_n": "int64",
    **dict.fromkeys(["live_gap", "live_gap_lo", "live_gap_hi"], "float64"),
}
# Fixed bootstrap seed: reruns on the same history print the same intervals.
_LIVE_GAP_SEED = 0
# Fixed bootstrap seed: reruns on the same window print the same bounds.
_PILLAR_SCORES_SEED = 0
# Minimum offers needed in a window before _top_decile_mae returns a value;
# below this, the top decile would be a single row and the metric is noise.
_TOP_DECILE_MIN_OFFERS = 10
# Minimum bets-on-a-side needed before precision_{over,under}_live is reported.
# Below 30, the conditional hit rate is dominated by sampling noise (~9pp se).
# This is the per-side analogue of MIN_SETTLED_FOR_GRADUATION (which is the
# whole-cell threshold used by graduation.py).
MIN_BETS_FOR_PRECISION = 30
# Clip bookmaker probabilities to avoid divide-by-zero in fair-odds payouts.
_BOOKS_P_CLIP = 1e-3
# Kelly stake fraction cap of the live profit sim (display only, never a ship gate), mirroring
# the offline S3 sim's 5% per-bet ceiling. The live ROI is the dollar-weighted
# realized return on the staked dollars within the rolling window.
_KELLY_LIVE_CAP_FRAC: float = 0.05
# Below ~150 settled offers a proportion's se (~0.04) makes the warn gap indistinguishable from noise.
_CAL_DIVERGENCE_MIN_N = 150
# The 2026-08 WNBA PRA consensus poisoning ran a ~0.10 predicted-vs-empirical gap; 0.08 catches a repeat.
_CAL_DIVERGENCE_WARN_GAP = 0.08


def _empty_live_metrics_frame() -> pd.DataFrame:
    """Empty parquet-bound frame with the locked dtype layout for downstream joins."""
    return pd.DataFrame(columns=LIVE_METRICS_COLUMNS).astype(_LIVE_METRICS_DTYPES)


def _not_models_side(group: pd.DataFrame) -> pd.Series:
    """Which player rows name a side the model read under a half.

    A row names a side its app sold: the one side for sale, or the side the books and the
    simulation both read against the model's. A game line's row names one outcome of several,
    and its chance under a half is an ordinary priced side.
    """
    return group["Market Level"].eq("player") & group["Win Prob"].lt(0.5)


def _bettable(group: pd.DataFrame) -> pd.DataFrame:
    """The model's own bets: each row at the side it favoured, where the platform sold it.

    A row naming another side is turned to the model's where that side was for sale too
    (``realized.on_model_sides``). Where it was not, the row is no bet the model made and
    belongs in neither precision nor the profit sims. Nor does a row a board wrote before rows
    named the sold side, its ``Boost`` 0 for a side never offered. A legacy NaN ``Boost``
    reads as the flat 1.0.
    """
    bets = realized.on_model_sides(group.assign(Boost=group["Boost"].fillna(1.0)))
    return bets[(bets["Boost"] > 0) & ~_not_models_side(bets)]


def _side_precision(group: pd.DataFrame, side: str) -> float:
    """Hit rate among posted ``Bet == side`` rows (i.e. precision of side recommendations).

    Unposted rows (``Boost == 0``) are excluded because they hit ~83% and would mask every
    Under failure now that Gate 2 demotes on either side's precision. ``side`` is
    ``"Over"`` or ``"Under"``. Returns NaN when fewer than :data:`MIN_BETS_FOR_PRECISION`
    posted rows recommended that side — the conditional hit rate is too noisy at small n
    to gate a graduation decision.
    """
    bets = _bettable(group)
    bets = bets[bets["Bet"] == side]
    if len(bets) < MIN_BETS_FOR_PRECISION:
        return float("nan")
    return float((bets["Result"] == side).mean())


def _top_decile_mae(group: pd.DataFrame) -> float:
    """MAE of |Projection - Actual| on the top-decile offers by Line.

    Buckets by Line (no Stats loading at reflect time per Stage 0 locked
    decision #17 — the heavy MeanYr lookup lives in compression_eval's
    --live-window mode). Returns NaN when the group is too small for a
    meaningful decile.
    """
    if len(group) < _TOP_DECILE_MIN_OFFERS:
        return float("nan")
    threshold = group["Line"].quantile(0.9)
    top = group[group["Line"] >= threshold]
    if top.empty:
        return float("nan")
    return float((top["Projection"] - top["Actual"]).abs().mean())


def _fair_payout(bets: pd.DataFrame) -> np.ndarray:
    books_p = bets["Market Prob"].clip(_BOOKS_P_CLIP, 1 - _BOOKS_P_CLIP).to_numpy()
    # Sleeper's Boost is the posted payout, not a promo multiplier: the fair-odds sim prices
    # every leg at 1 / book probability, promo-scaled only where a promo multiplier exists.
    return np.where(bets["Platform"] == "Underdog", bets["Boost"], 1.0) / books_p


def _profit_sim_yield(group: pd.DataFrame) -> float:
    """Flat $1-stake realized ROI at fair-odds payouts (locked decision #7).

    ``Market Prob`` on the history frame is already the bet side's book probability,
    Over or Under alike, so every winning row pays :func:`_fair_payout` — no Under
    inversion. Rows with ``Boost == 0`` are excluded: the platform never posted that side,
    so there was no bet. ``yield`` = (sum(payout * Hit) - n) / n over the bettable rows;
    NaN when the window has none.
    """
    bets = _bettable(group)
    n = len(bets)
    if n == 0:
        return float("nan")
    payout = _fair_payout(bets)
    hit = bets["Hit"].fillna(0).to_numpy()
    return float((np.sum(payout * hit) - n) / n)


def _profit_sim_kelly_yield(group: pd.DataFrame) -> float:
    """Kelly-sized realized ROI, for display: realized money is never a ship gate.

    Per bettable offer (``Boost > 0``, see :func:`_bettable`): ``d`` is :func:`_fair_payout`
    and ``p`` is ``Win Prob``, both for the bet side whichever side it is (same convention
    as :func:`_profit_sim_yield`); Kelly fraction = ``clip((p * d - 1) / (d - 1), 0, 0.05)``.
    ROI is the dollar-weighted realized return — ``sum(stake * (b * hit - (1 - hit))) /
    sum(stake)`` — so cells with different bet counts are comparable. Returns NaN when no
    offer attracted a positive Kelly stake (no +EV bets in the window).
    """
    bets = _bettable(group)
    hit = bets["Hit"].fillna(0).to_numpy()
    model_p = bets["Win Prob"].clip(_BOOKS_P_CLIP, 1.0 - _BOOKS_P_CLIP).to_numpy()
    decimal_odds = _fair_payout(bets)
    b = decimal_odds - 1.0
    # b <= 0 ⇒ even-money or worse — Kelly always returns 0; skip those bets.
    raw_kelly = np.where(b > 0, (model_p * decimal_odds - 1.0) / b, 0.0)
    stake_frac = np.clip(raw_kelly, 0.0, _KELLY_LIVE_CAP_FRAC)
    total_stake = float(stake_frac.sum())
    if total_stake <= 0:
        return float("nan")
    pnl = stake_frac * (b * hit - (1.0 - hit))
    return float(pnl.sum() / total_stake)


def _build_cell_row(
    cell: tuple[str, str], group: pd.DataFrame, *, now: pd.Timestamp, window_days: int
) -> dict:
    """Compute one (league, market, window) live-metrics row."""
    row = {
        "league": cell[0],
        "market": cell[1],
        "computed_at": now,
        "window_days": window_days,
        "n_settled": len(group),
    }
    if group.empty:
        return row | dict.fromkeys(_LIVE_METRICS_MEASURES, float("nan"))
    return {
        **row,
        "book_bss": float(compute_book_brier_skill_score(group)),
        "empirical_over_rate": float((group["Result"] == "Over").mean()),
        # The side the model favoured: the row's, or the other where the row names that one.
        "predicted_over_rate": float((group["Bet"].eq("Over") ^ _not_models_side(group)).mean()),
        "precision_over_live": _side_precision(group, "Over"),
        "precision_under_live": _side_precision(group, "Under"),
        "top_decile_mae": _top_decile_mae(group),
        "profit_sim_yield": _profit_sim_yield(group),
        "profit_sim_kelly_yield": _profit_sim_kelly_yield(group),
    }


def _settled_offers(history: pd.DataFrame):
    """Annotate history with per-offer outcomes and parse ``_date``; None if none settled.

    Only decided offers survive: ``Result`` in Over/Under (needs Actual and
    Line; drops pushes, which the platforms void) plus non-null ``Bet`` and
    ``Win Prob``. ~13k legacy pre-flat-schema rows carry Actual with NaN
    Line/Bet/Win Prob — their outcome is underivable, deflating both over
    rates and NaN-poisoning the Kelly profit sim.
    """
    if history.empty:
        return None
    exploded = annotate_offer_outcomes(history)
    if exploded.empty or "Actual" not in exploded.columns:
        return None
    settled = exploded[
        exploded["Result"].isin(("Over", "Under"))
        & exploded["Bet"].notna()
        & exploded["Win Prob"].notna()
    ].copy()
    if settled.empty:
        return None
    settled["_date"] = pd.to_datetime(settled["Date"], errors="coerce")
    settled = settled[settled["_date"].notna()]
    if settled.empty:
        return None
    return settled


def compute_live_metrics(history: pd.DataFrame, *, now: datetime | None = None) -> pd.DataFrame:
    """Per-(league, market) Gate 2 metrics over 7- and 30-day rolling windows.

    Stage 0 deliverable 0.2. Writes are owned by the reflect pipeline; the
    backfill CLI reuses this helper. Returns a frame with
    ``LIVE_METRICS_COLUMNS`` exactly — two rows per cell (one per window in
    ``LIVE_METRICS_WINDOWS``). Cells with no offers in the 7-day window still
    emit a row with ``n_settled=0`` so downstream joins find every active cell.
    """
    settled = _settled_offers(history)
    if settled is None:
        return _empty_live_metrics_frame()

    now_ts = pd.Timestamp(now or datetime.now(UTC))
    if now_ts.tz is not None:
        now_ts = now_ts.tz_localize(None)

    catalog_cut = now_ts - pd.Timedelta(days=max(LIVE_METRICS_WINDOWS))
    catalog = settled[settled["_date"] >= catalog_cut]
    if catalog.empty:
        return _empty_live_metrics_frame()
    cells = list(catalog[["League", "Market"]].drop_duplicates().itertuples(index=False, name=None))

    rows: list[dict] = []
    for window_days in LIVE_METRICS_WINDOWS:
        cutoff = now_ts - pd.Timedelta(days=window_days)
        window = settled[settled["_date"] >= cutoff]
        for cell in cells:
            grp = window[(window["League"] == cell[0]) & (window["Market"] == cell[1])]
            rows.append(_build_cell_row(cell, grp, now=now_ts, window_days=window_days))

    return pd.DataFrame(rows, columns=LIVE_METRICS_COLUMNS).astype(_LIVE_METRICS_DTYPES)


def warn_calibration_divergence(metrics: pd.DataFrame) -> None:
    """WARN per cell whose 30-day bet mix diverges from realized outcomes.

    The 2026-08 WNBA PRA consensus poisoning sat invisible for ~4 weeks: CLV
    monitoring shares the poisoned consensus, but this frame already carries
    the smoking gun (predicted vs empirical over rate). Surface it nightly.
    """
    window = metrics[
        (metrics["window_days"] == max(LIVE_METRICS_WINDOWS))
        & (metrics["n_settled"] >= _CAL_DIVERGENCE_MIN_N)
    ]
    gap = (window["predicted_over_rate"] - window["empirical_over_rate"]).abs()
    for row in window[gap > _CAL_DIVERGENCE_WARN_GAP].itertuples():
        logger.warning(
            "Calibration divergence: %s %s predicted_over_rate=%.3f "
            "empirical_over_rate=%.3f n_settled=%d window_days=%d",
            row.league,
            row.market,
            row.predicted_over_rate,
            row.empirical_over_rate,
            row.n_settled,
            row.window_days,
        )


def _precompute_live_metrics(history):
    metrics = compute_live_metrics(history)
    atomic_write_parquet(metrics, LIVE_METRICS_PATH)
    logger.info(f"Live metrics: wrote {len(metrics)} rows to {LIVE_METRICS_PATH.name}")
    warn_calibration_divergence(metrics)


def _precompute_profit_sim(history):
    summary = precompute_profit_sim_summary(annotate_offer_outcomes(history))
    atomic_write_parquet(summary, PROFIT_SIM_SUMMARY_PATH)
    logger.info(
        f"Profit sim: wrote {len(summary)} strategy-horizon rows to {PROFIT_SIM_SUMMARY_PATH.name}"
    )


def precompute_calibration(history):
    summary = calibration_summary(settled_offers(history))
    atomic_write_parquet(summary, CALIBRATION_SUMMARY_PATH)
    logger.info(
        f"Calibration: wrote {len(summary)} bin-split rows to {CALIBRATION_SUMMARY_PATH.name}"
    )


def precompute_realized_by_side(history):
    ledger = compute_realized_by_side(history)
    atomic_write_parquet(ledger, REALIZED_BY_SIDE_PATH)
    window = max(LIVE_METRICS_WINDOWS)
    by_side = ledger[
        (ledger["window_days"] == window)
        & (ledger["cohort"] == "recommended")
        & (ledger["split"] == "side")
    ].set_index("side")["roi"]
    roi = {s: f"{by_side[s]:+.1%}" if s in by_side.index else "n/a" for s in ("Over", "Under")}
    logger.info(
        f"Realized by side: wrote {len(ledger)} rows to {REALIZED_BY_SIDE_PATH.name}; "
        f"{window}d recommended ROI Over {roi['Over']} Under {roi['Under']}"
    )


def recommended_gap_by_cell(
    offers: pd.DataFrame, *, window_days: int, now: datetime, rng: np.random.Generator
) -> pd.DataFrame:
    """The recommended cohort's read minus hit per (league, market) over a trailing window.

    Over the ``Recommended`` rows of ``realized.window(offers, window_days, now)``:
    ``live_n`` counts them, ``live_gap`` is the mean of ``Win Prob - Hit`` (the chosen
    side's read minus what happened, so positive reads high) and ``live_gap_lo`` /
    ``live_gap_hi`` its 95% day-block bootstrap interval, resampling game dates whole so
    one slate's shared swing is not counted as independent legs. A cell with no
    recommended settled row in the window is absent. ``computed_at`` is ``now``, tz-naive.

    Returns:
        ``LIVE_GAP_COLUMNS`` in order, one row per cell; empty, same dtypes, when nothing
        qualifies.
    """
    now_ts = pd.Timestamp(now).tz_localize(None)
    recent = realized.window(offers, window_days, now_ts)
    recent = recent[recent["Recommended"]]
    rows = []
    for (league, market), cell in recent.groupby(["League", "Market"]):
        gap, lo, hi = bootstrap_mean_ci_clustered(
            (cell["Win Prob"] - cell["Hit"]).to_numpy(), cell["Date"].to_numpy(), rng
        )
        rows.append((league, market, now_ts, window_days, len(cell), gap, lo, hi))
    return pd.DataFrame(rows, columns=LIVE_GAP_COLUMNS).astype(_LIVE_GAP_DTYPES)


def precompute_live_gap(history):
    window_days = max(LIVE_METRICS_WINDOWS)
    gaps = recommended_gap_by_cell(
        settled_offers(history),
        window_days=window_days,
        now=datetime.now(UTC),
        rng=np.random.default_rng(_LIVE_GAP_SEED),
    )
    atomic_write_parquet(gaps, LIVE_GAP_PATH)
    high, low = (gaps["live_gap_lo"] > 0).sum(), (gaps["live_gap_hi"] < 0).sum()
    logger.info(
        f"Live gap: wrote {len(gaps)} cell rows to {LIVE_GAP_PATH.name}; "
        f"{window_days}d recommended read runs high in {high} cells, low in {low}"
    )


def precompute_play_record(history):
    record = plays.trailing_record(
        settled_offers(history), datetime.now(UTC), np.random.default_rng(plays.RECORD_SEED)
    )
    atomic_write_parquet(record, PLAY_RECORD_PATH)
    logger.info(f"Play record: wrote {len(record)} play rows to {PLAY_RECORD_PATH.name}")


def precompute_live_fit(history, stats):
    # Only a scoring run can add evidence. A newer simulation or book table may know the result.
    today = simulation.game_day(pd.Timestamp.now("UTC").tz_localize(None))
    start = today - pd.Timedelta(days=live_fit.FIT_WINDOW_DAYS)
    dated = pd.to_datetime(history["Date"]).between(start, today, inclusive="left")
    offers = settled_offers(history.loc[dated], for_game_validation=True)
    games = offers.reindex(columns=["Game Market"])["Game Market"].notna()
    players = live_fit.published_players(offers.loc[~games])
    recent = players
    game_offers = offers.loc[games]
    slate_starts = None
    # History first: where both hold a selection's last pregame price, the fit keeps history's.
    seeded = pd.concat(
        [game_offers, replay_legs(GAME_APP_REPLAY_DIR, stats, (start, today), history)]
    )
    if not seeded.empty:
        # The replay's legs carry no history index; a label shared with a player offer would
        # align the fit's masks on the wrong rows.
        recent = pd.concat([players, seeded], ignore_index=True)
        slate_starts = captured_slate_starts(GAME_APP_REPLAY_DIR, seeded["League"].unique(), today)
    table = live_fit.fit(
        recent, changes=model_changes, game_as_of=today, game_slate_starts=slate_starts
    )
    atomic_write_parquet(table, LIVE_FIT_PATH)
    logger.info(
        f"EV fit: wrote {len(table)} fits on {table['n_legs'].sum()} legs to {LIVE_FIT_PATH.name}"
    )
    if game_offers.empty:
        return players
    settled_games = game_offers.loc[game_offers["Result"].isin(("Over", "Under"))]
    starts = game_replay_starts(game_offers, slate_starts)
    return pd.concat([players, pregame_game_forecasts(settled_games, starts)])


def _precompute_game_app_replay(stats, history: pd.DataFrame | None) -> None:
    today = simulation.game_day(pd.Timestamp.now("UTC").tz_localize(None))
    report = app_price_scorecard(GAME_APP_REPLAY_DIR, stats, today, history=history)
    atomic_write_parquet(report, GAME_APP_REPLAY_SCORECARD_PATH)
    logger.info(f"Game app replay: wrote {len(report)} score rows")


def precompute_pillar_scores(recent):
    start = perf_counter()
    scores = pillar_scores.scores(recent, np.random.default_rng(_PILLAR_SCORES_SEED))
    bins = pillar_scores.calibration(recent)
    atomic_write_parquet(scores, PILLAR_SCORES_PATH)
    atomic_write_parquet(bins, PILLAR_CALIBRATION_PATH)
    logger.info(
        f"Pillar scores: wrote {len(scores)} score rows to {PILLAR_SCORES_PATH.name} and "
        f"{len(bins)} calibration bins to {PILLAR_CALIBRATION_PATH.name} "
        f"on {len(recent)} legs in {perf_counter() - start:.0f} s"
    )


def refit_book_consensus(stats):
    stored = book_consensus.refit(Archive(), stats)
    atomic_write_json(stored, BOOK_CONSENSUS_PATH)
    logger.info(
        f"Book weights: wrote {len(stored['leagues'])} leagues to {BOOK_CONSENSUS_PATH.name}"
    )


def _fold_overrides():
    folded = fold_overlay()
    if folded["pairs"] or folded["rakes"]:
        logger.info(
            "Modifier overlay: folded %d pair modifiers + %d rakes into the committed configs",
            folded["pairs"],
            folded["rakes"],
        )


@click.command()
@click.option(
    "--league",
    type=click.Choice(list(LEAGUE_CLASSES)),
    default=None,
    help="Resolve only this league (default: all).",
)
@click.option(
    "--skip-update",
    is_flag=True,
    default=False,
    help="Skip stats.update() API calls — use cached gamelogs only.",
)
@click.option(
    "--history-only", is_flag=True, default=False, help="Skip parlay resolution (much faster)."
)
@LOG_LEVEL_OPTION
def run(league, skip_update, history_only, log_level):
    """Nightly resolution: update stats, fill Actual/Legs Resolved/Misses, save."""
    logger.setLevel(log_level)
    logger.info(
        "reflect invoked",
        extra={"league": league, "skip_update": skip_update, "history_only": history_only},
    )
    stages = Stages("reflect")
    stats = _load_league_stats(stages, league, skip_update)
    graded = ("grade history",)
    history, n_resolved_hist = stages.run("grade history", grade_history, stats) or (None, None)
    closed = stages.run("closing lines", _close_history, history, needs=graded)
    if closed is not None:
        history = closed
    n_resolved_parl = stages.run("grade parlays", _resolve_parlays, stats, history_only)
    n_resolved_slips, n_cleared_slips = stages.run(
        "grade slips", resolve_user_slips, stats, history_only
    ) or (None, None)
    n_resolved_ledger = stages.run("settle ledger", resolve_ledger, stats, history_only)
    # Needs nothing: a night whose grading failed still says so where the dashboard reads it.
    stages.run(
        "resolve meta",
        write_resolve_meta,
        history,
        n_resolved_hist,
        n_resolved_parl,
        n_resolved_slips,
        n_cleared_slips,
        n_resolved_ledger,
        failed=[label for stage, label in RESOLVE_STAGES.items() if stage in stages.failed],
    )
    stages.run("live metrics", _precompute_live_metrics, history, needs=graded)
    stages.run("realized by side", precompute_realized_by_side, history, needs=graded)
    stages.run("live gap", precompute_live_gap, history, needs=graded)
    stages.run("entry replay", write_entry_results, history, needs=graded)
    stages.run("profit sim", _precompute_profit_sim, history, needs=graded)
    stages.run("calibration", precompute_calibration, history, needs=graded)
    stages.run("fold overrides", _fold_overrides)
    stages.run("play record", precompute_play_record, history, needs=graded)
    if not skip_update:
        stages.run("sim update", simulation.update, stats)
    recent = stages.run("ev fit", precompute_live_fit, history, stats, needs=graded)
    stages.run("game app replay", _precompute_game_app_replay, stats, history)
    stages.run("book weights", refit_book_consensus, stats)
    if not skip_update:
        stages.run("pair links", pair_links.update, stats)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    # Ahead of the refit, so each finished game is replayed on the table that served it. The
    # archive is opened inside the stage, so a refused connection fails that stage alone.
    stages.run(
        "sim replay",
        lambda: monitor.replay_finished(stats, history, Archive(), now),
        needs=graded,
    )
    stages.run("pair mix", pair_mix.keep_evidence, stats, history, needs=graded)
    if not skip_update:
        stages.run("sim refit", simulation.refit_due, stats, now)
    stages.run("sim prewarm", lambda: simulation.prewarm(stats, Archive(), now))
    stages.run("pillar scores", precompute_pillar_scores, recent, needs=("ev fit",))
    stages.run("sim health", lambda: logger.info(health.check(stats, now)))
    if not skip_update:
        # Every upkeep stage makes requests, which --skip-update promises not to.
        run_upkeep(stages, date.today())
    stages.finish()


def _load_league_stats(stages, league, skip_update):
    """Each league whose gamelog loads, as a ``load <league>`` stage; exits when none does.

    A failed ``update <league>`` stage leaves the league its stored gamelog to grade on.
    """
    stats = {}
    for lg in tqdm([league] if league else list(LEAGUE_CLASSES), desc="Loading league stats"):
        stat_obj = LEAGUE_CLASSES[lg]()
        stages.run(f"load {lg}", stat_obj.load)
        if f"load {lg}" in stages.failed:
            continue
        if not skip_update:
            stages.run(f"update {lg}", stat_obj.update)
        if stat_obj.gamelog.empty:
            logger.warning(f"{lg}: gamelog empty, skipping")
            continue
        stats[lg] = stat_obj
    if not stats:
        logger.error("No league stats loaded. Aborting.")
        raise SystemExit(1)
    return stats


def grade_history(stats):
    history = read_history()
    if history.empty:
        raise ValueError("history.parquet is empty or missing")

    sold = realized.on_sold_sides(history)
    if sold is not history:
        shutil.copy2(HISTORY_PATH, HISTORY_PATH.with_name("history.pre_sold_sides.parquet"))
        logger.info(
            f"History: {len(history) - len(sold)} rows naming an unsold side dropped, the rest "
            "turned to the side sold"
        )
        history = sold

    if "Actual" not in history.columns:
        history["Actual"] = np.nan

    n_before_hist = int(history["Actual"].isna().sum())
    logger.info(f"Resolving {n_before_hist} pending history rows")
    history = resolve_history(history, stats)
    n_resolved_hist = n_before_hist - int(history["Actual"].isna().sum())
    logger.info(f"History: resolved {n_resolved_hist} / {n_before_hist} pending rows")
    return history, n_resolved_hist


def _close_history(history):
    history = clv.fill_from_archive(history, Archive())
    write_history(history)
    return history


def _resolve_parlays(stats, history_only):
    if history_only:
        return 0
    if Path(str(PARLAY_HIST_PATH)).is_file():
        # Legacy single-file history still present: full write migrates it into day
        # partitions before the partition-scoped read below can miss its rows.
        write_parlay_hist(read_parlay_hist())

    # Only a handful of days ever carry unresolved rows, so find them from the two
    # scalar columns and load just those partitions. Reading the whole history
    # rebuilds every nested `legs` list as Python objects -- ~16 GB of transient
    # allocation to grade a few thousand rows, which OOMs the production box.
    pending = read_parlay_hist(columns=["Date", "Legs Resolved"])
    unresolved_days = (
        sorted(pending.loc[pending["Legs Resolved"].isna(), "Date"].unique())
        if not pending.empty
        else []
    )
    n_before_parl = 0 if pending.empty else int(pending["Legs Resolved"].isna().sum())
    logger.info(
        f"Resolving {n_before_parl} pending parlay rows across "
        f"{len(unresolved_days)} day partitions"
    )
    if not unresolved_days:
        return 0

    parlays = read_parlay_hist(days=unresolved_days)
    unresolved = parlays.loc[parlays["Legs Resolved"].isna()]
    tqdm.pandas(desc="Resolving parlays")
    settled = SettledGames(stats)
    results = unresolved.progress_apply(lambda bet: check_bet(bet, stats, settled), axis=1).tolist()
    parlays.loc[parlays["Legs Resolved"].isna(), ["Legs Resolved", "Misses"]] = results
    # Whole partitions were loaded, so this rewrites their resolved rows too.
    write_parlay_hist(parlays, days=unresolved_days)
    n_resolved_parl = sum(
        1 for legs, _ in results if not (isinstance(legs, float) and np.isnan(legs))
    )
    logger.info(f"Parlays: resolved {n_resolved_parl} / {n_before_parl} pending rows")
    return n_resolved_parl


# Flex / Sleeper slips still cash with up to this many missed legs (partial tier).
_FLEX_MAX_MISS = 2
# And only with at least this many hits: one hit of three is inside that allowance and pays nothing.
_FLEX_MIN_HITS = 2


# A postponed game never gets a gamelog row, so a slip still ungradable this many days after
# its last leg's date is voided instead of waiting on the shelf forever.
_STALE_SLIP_DAYS = 3
# A voided slip is recorded as stake back: the apps refund or re-price a postponed leg, and
# grading can't tell which.
_VOID_PAYOUT = 1.0


def resolve_user_slips(stats, history_only):
    """Grade pending dashboard-built slips, archive every settled one, and clear it off the shelf.

    Mirrors :func:`_resolve_parlays` but resolves each leg against its own
    league/game/date (a slip may span games), so it reuses the per-leg
    ``analysis.resolve_leg`` rather than the single-game ``check_bet``.
    Returns ``(graded, cleared)``.
    """
    if history_only:
        return 0, 0
    slips = read_user_slips()
    if slips.empty:
        return 0, 0
    pending = slips.loc[slips["status"] == "pending"]
    graded = 0
    settled = SettledGames(stats)
    stale_before = (date.today() - timedelta(days=_STALE_SLIP_DAYS)).isoformat()
    for idx, row in pending.iterrows():
        outcome = _grade_slip(row, stats, settled)
        if outcome is not None:
            graded += 1
        elif max(leg["date"] for leg in row["legs"]) < stale_before:
            outcome = {
                "status": "void",
                "payout_realized": _VOID_PAYOUT,
                "graded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        else:
            continue
        for col, value in outcome.items():
            slips.loc[idx, col] = value
    done = slips.loc[slips["status"] != "pending"]
    if not done.empty:
        archive_settled_slips(done)
        # Re-read: the writer takes no lock, and a slip locked in during grading must survive.
        live = read_user_slips()
        write_user_slips(live.loc[~live["slip_id"].isin(done["slip_id"])])
    logger.info(f"User slips: graded {graded} / {len(pending)} pending, cleared {len(done)}")
    return graded, len(done)


def _grade_slip(row, stats, settled=None):
    """Resolve one slip; return the writeback dict, or ``None`` while a game is unplayed."""
    per_leg = []
    game_result, game_index = None, None
    for leg in row["legs"]:
        league = leg["league"]
        if league not in stats:
            return None
        if leg.get("game_market"):
            game_result = game_leg_result(leg, settled or SettledGames(stats))
            if game_result is None:
                return None
            game_index = len(per_leg)
            per_leg.append({"win": 0, "loss": 1}.get(game_result))
            continue
        stat_obj = stats[league]
        ls = stat_obj.log_strings
        game_rows = gameday_rows_for(
            stat_obj.gamelog, ls, leg["date"], leg["game"], leg.get("game_id")
        )
        if game_rows.empty:
            return None
        per_leg.append(resolve_leg(game_rows, ls, leg))
    return _slip_outcome(row, per_leg, game_index, game_result)


def _slip_outcome(row, per_leg, game_index, game_result):
    hits = sum(1 for o in per_leg if o == 0)
    effective = sum(1 for o in per_leg if o is not None)
    status = _slip_status(row["play_type"], hits, effective)
    realized = {"won": float(row["payout_multiplier"]), "push": 1.0, "lost": 0.0}.get(
        status, np.nan
    )
    if game_index is not None:
        quotes = row["mixed_payouts"]
        players = per_leg[:game_index] + per_leg[game_index + 1 :]
        status, realized = _mixed_settlement(quotes, game_result, players)
    elif row.get("pricing_version") == "entry_v1":
        outcomes = [{0: LEG_WIN, 1: LEG_LOSS, None: LEG_PUSH}[v] for v in per_leg]
        realized = settled_multiplier(
            row["legs"],
            outcomes,
            row["platform"],
            tiers=row["payout_tiers"],
            pair_modifier=row["pair_modifier"],
        )
        if realized is None:
            return None
        status = "won" if hits == effective else "partial"
        if realized in (0, 1):
            status = "lost" if realized == 0 else "push"
    return {
        "status": status,
        "legs_hit": hits,
        "result": json.dumps(per_leg),
        "payout_realized": realized,
        "graded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _mixed_settlement(quotes, game_result, players):
    losses, pushes = players.count(1), players.count(None)
    realized = settled_quote_payout(quotes, game_result, losses, pushes)
    if realized == 1:
        return "push", float(realized)
    if realized == 0:
        return "lost", 0.0
    status = "won" if game_result == "win" and losses == pushes == 0 else "partial"
    return status, float(realized)


def _slip_status(play_type, hits, effective):
    """Slip outcome from hits: Power all-or-nothing, Flex/Sleeper partial-cash."""
    if effective == 0:
        return "push"
    if hits == effective:
        return "won"
    if (
        play_type in ("Flex", "Sleeper")
        and hits >= _FLEX_MIN_HITS
        and effective - hits <= _FLEX_MAX_MISS
    ):
        return "partial"
    return "lost"


_LEDGER_ENTRIES_DIR = ledger_store.ENTRIES_DIR


def _ledger_entry_dates() -> list[date]:
    """Slate dates with an entries JSONL on disk, oldest first; ``[]`` before the ledger's first run."""
    if not _LEDGER_ENTRIES_DIR.exists():
        return []
    return sorted(date.fromisoformat(p.stem) for p in _LEDGER_ENTRIES_DIR.glob("*.jsonl"))


def resolve_ledger(stats, history_only):
    """Settle the simulated-bettor ledger's committed entries against final game logs.

    Mirrors :func:`resolve_user_slips`'s ``history_only`` gate; all
    resolution/payout logic is delegated to ``ledger_settlement`` /
    ``ledger_bankroll`` — this function is pure orchestration.
    """
    if history_only:
        return 0
    archive = Archive()
    dates = _ledger_entry_dates()
    total = 0
    for day in dates:
        rows = ledger_settlement.settle_day(day, stats, archive)
        if not rows:
            continue
        ledger_bankroll.write_settled_entries(rows)
        ledger_bankroll.update_bankroll(day, rows)
        total += len(rows)
    logger.info(f"Ledger: settled {total} entries across {len(dates)} slate dates")
    return total


def write_resolve_meta(
    history,
    n_resolved_hist,
    n_resolved_parl,
    n_resolved_slips,
    n_cleared_slips,
    n_resolved_ledger,
    *,
    failed: list[str],
):
    """Record the night's counts and print them; ``failed`` names what did not resolve.

    A failed stage hands back no count and, for the history, no table: its figures are null
    in the file and read "failed" in the closing line, so neither passes for a quiet night's 0.
    """
    graded = "history" not in failed
    meta = {
        "last_run": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "history_resolved": n_resolved_hist,
        "parlays_resolved": n_resolved_parl,
        "slips_resolved": n_resolved_slips,
        "slips_cleared": n_cleared_slips,
        "ledger_resolved": n_resolved_ledger,
        "history_total": len(history) if graded else None,
        "history_pending": int(history["Actual"].isna().sum()) if graded else None,
        "failed": failed,
    }
    # Atomic: the dashboard reads this file while the job runs and fails on half a file.
    atomic_write_json(meta, pkg_resources.files(data) / "runtime" / "resolve_meta.json")

    counts = {
        "history": f"{n_resolved_hist} resolved",
        "parlays": f"{n_resolved_parl} resolved",
        "slips": f"{n_resolved_slips} graded, {n_cleared_slips} cleared",
        "ledger": f"{n_resolved_ledger} settled",
    }
    closing = " ".join(
        f"{label.capitalize()}: {'failed' if label in failed else count}."
        for label, count in counts.items()
    )
    click.echo(f"Done. {closing} Last run: {meta['last_run']}")
