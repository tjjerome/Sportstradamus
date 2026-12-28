"""Settle historical decisions and summarize the paper ledger without exposing picks."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.books import PLATFORMS
from sportstradamus.helpers import archive_market
from sportstradamus.helpers.config import OWNER_ZONE
from sportstradamus.helpers.io import (
    ENTRY_RESULTS_PATH,
    atomic_write_parquet,
    read_parquet_safe,
)
from sportstradamus.history_schema import HISTORY_RETENTION_DAYS
from sportstradamus.prediction.entry_pricing import settled_multiplier
from sportstradamus.prediction.payouts import LEG_LOSS, LEG_PUSH, LEG_WIN, POWER_MAX_SIZE
from sportstradamus.strategies import entry_boards, ledger_bankroll, ledger_store
from sportstradamus.strategies.ledger import POLICY_VERSION
from sportstradamus.strategies.ledger_selection import (
    LEDGER_REPLICATES,
    PERSONAS,
    Entry,
    candidates,
    select_entries,
)

# Shared random paths are averaged within each game day before resampling dates.
_BOOTSTRAPS = 2000
_SEED = 1216


def graded_return(entry: Entry, actuals: dict) -> float | None:
    outcomes = []
    for leg in entry.legs:
        value = actuals.get((leg["league"], leg["player"], leg["stat"]))
        if value is None:
            return None
        if value == leg["line"]:
            outcomes.append(LEG_PUSH)
        else:
            win = (value > leg["line"]) == (leg["bet"] == "Over")
            outcomes.append(LEG_WIN if win else LEG_LOSS)
    return settled_multiplier(
        entry.legs, outcomes, entry.platform, tiers=entry.tiers, pair_modifier=entry.modifier
    )


def daily_rows(day, source, rows, replicates):
    # One row even on a no-play date. Replicates do not multiply the evidence.
    out = []
    for persona in PERSONAS:
        copies = 1 if persona == "strongest" else replicates
        for copy in range(copies):
            chosen = rows.get((persona, copy), [])
            graded = [r for r in chosen if pd.notna(r[1])]
            profit = sum((Decimal(str(r[1])) - 1 for r in graded), Decimal(0))
            out.append(
                {
                    "day": day,
                    "source": source,
                    "strategy": persona,
                    "copy": copy,
                    "entries": len(chosen),
                    "graded": len(graded),
                    "expected": sum(r[0] for r in graded),
                    "profit": float(profit),
                    "estimated": sum(r[2] for r in chosen),
                    "flex": sum(r[3] > POWER_MAX_SIZE for r in chosen),
                    "sleeper": sum(r[4] == "Sleeper" for r in chosen),
                }
            )
    return pd.DataFrame(out)


def replay_day(
    day: str, history: pd.DataFrame, replicates: int = LEDGER_REPLICATES
) -> pd.DataFrame:
    """Replay only recorded chances, price first and grade on the day's actuals afterward."""
    actual = history.dropna(subset=["Actual"])
    actuals = {
        (league, player, archive_market(league, market)): value
        for league, player, market, value in actual[
            ["League", "Player", "Market", "Actual"]
        ].itertuples(index=False, name=None)
    }
    paths = {path.parent.name: path for path in entry_boards.boards(day)}
    observed = []

    def batches():
        for frame, pairs in entry_boards.historical_boards(day, history):
            players = frame[frame.Platform.isin(PLATFORMS) & frame["Market Level"].eq("player")]
            if players.empty:
                continue
            if paths:
                stamp = players["Published At"].iloc[0].strftime(entry_boards.BOARD_STAMP)
                observed.append(paths[stamp].with_name("committed").exists())
            else:
                stamp = str(players["Scored At"].iloc[0])
            yield stamp, candidates(players, pairs)

    rows = {}
    for _, persona, copy, entry in select_entries(
        date.fromisoformat(day), batches(), [], replicates
    ):
        rows.setdefault((persona, copy), []).append(
            (
                entry.value - 1,
                graded_return(entry, actuals),
                entry.approximate,
                len(entry.legs),
                entry.platform,
            )
        )
    if paths and not observed:
        return pd.DataFrame()
    source = "Captured boards" if paths else "Partial history"
    return daily_rows(day, source, rows, replicates).assign(
        boards=len(observed), evaluated=sum(observed)
    )


def _forward(day, settled):
    committed = ledger_store.read_records(date.fromisoformat(day))
    rows = {}
    for rec in committed:
        if rec["policy_version"] != POLICY_VERSION:
            continue
        mult = settled.get((day, *ledger_store.entry_key(rec)))
        rows.setdefault((rec["persona"], rec["replicate_id"]), []).append(
            (rec["ev"], mult, rec["payout_approximate"], rec["entry_size"], rec["platform"])
        )
    return daily_rows(day, "Forward paper", rows, LEDGER_REPLICATES)


def replay(
    history: pd.DataFrame,
    today: date,
    prior: pd.DataFrame | None = None,
    *,
    since: date | None = None,
) -> pd.DataFrame:
    """Include active dates without decisions. Regrade pending results on later passes."""
    start = (pd.Timestamp(today) - pd.Timedelta(days=HISTORY_RETENTION_DAYS)).date()
    if since is not None:
        start = max(start, since)
    if start >= today:
        return pd.DataFrame()
    days = pd.date_range(start, periods=(today - start).days).strftime("%Y-%m-%d")
    if history.empty:
        history = pd.DataFrame(columns=["Date", "League", "Player", "Market", "Actual"])
    return _days(history[history.Date.isin(days)], days, prior)


def _days(history, days, prior):
    groups = history.groupby("Date")
    settled = read_parquet_safe(ledger_bankroll.SETTLED_ENTRIES_PATH)
    payouts = {
        (r.date, r.id, r.persona, r.replicate_id): r.realized_multiplier
        for r in settled.itertuples()
        if r.policy_version == POLICY_VERSION
    }
    cache = {}
    if prior is not None and "evaluated" in prior:
        cache = dict(tuple(prior[prior.source.ne("Forward paper")].groupby("day")))
    output = []
    for day in tqdm(days, desc="Entry replay"):
        rows = groups.get_group(day) if day in groups.indices else history.iloc[:0]
        captured = bool(entry_boards.boards(day))
        if not captured and ("Fit Prob" not in rows or not rows["Fit Prob"].notna().any()):
            continue
        cached = cache.get(day)
        if _refresh(cached, captured):
            cached = replay_day(day, rows)
        if cached.empty:
            continue
        output.append(cached)
        if cached.evaluated.iloc[0]:
            output.append(_forward(day, payouts))
    return pd.concat(output, ignore_index=True) if output else pd.DataFrame()


def _refresh(cached, captured):
    return (
        cached is None
        or (cached.entries > cached.graded).any()
        or (captured and cached.source.iloc[0] == "Partial history")
    )


def write_entry_results(history: pd.DataFrame) -> None:
    now = pd.Timestamp.now(OWNER_ZONE).date()
    results = replay(history, now, read_parquet_safe(ENTRY_RESULTS_PATH))
    atomic_write_parquet(results, ENTRY_RESULTS_PATH)


def _interval(daily: pd.DataFrame) -> tuple[float, float]:
    if len(daily) < 2 or (daily.graded > 0).sum() < 2:
        return np.nan, np.nan
    weights = np.random.default_rng(_SEED).multinomial(
        len(daily), np.full(len(daily), 1 / len(daily)), _BOOTSTRAPS
    )
    samples = weights @ daily[["profit", "graded"]].to_numpy()
    valid = samples[:, 1] > 0
    return tuple(np.percentile(samples[valid, 0] / samples[valid, 1], [2.5, 97.5]))


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """One source and period. Average copies inside dates, retain a per-copy drawdown."""
    rows = []
    for name, frame in results.groupby("strategy", sort=False):
        daily = frame.groupby("day")[
            ["entries", "graded", "profit", "expected", "estimated", "flex", "sleeper"]
        ].mean()
        n = daily.graded.sum()
        low, high = _interval(daily)
        balance = frame.pivot(index="day", columns="copy", values="profit").cumsum()
        drawdown = (balance.cummax().clip(lower=0) - balance).max().mean()
        rows.append(
            {
                "strategy": name,
                "days": len(daily),
                "entries": daily.entries.sum(),
                "settled": n,
                "expected": daily.expected.sum() / n if n else np.nan,
                "roi": daily.profit.sum() / n if n else np.nan,
                "low": low,
                "high": high,
                "units": daily.profit.sum(),
                "drawdown": drawdown,
                "profitable": frame.profit.gt(0).mean(),
                "two": frame.entries.ge(2).mean(),
                "three": frame.entries.ge(3).mean(),
                "estimated": daily.estimated.sum(),
                "flex": daily.flex.sum(),
                "sleeper": daily.sleeper.sum(),
            }
        )
    return pd.DataFrame(rows)
