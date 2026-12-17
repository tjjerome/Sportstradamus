"""Read-only top-five audit and chronological entry strategy comparison."""

import json
from datetime import datetime, timedelta
from decimal import Decimal
from itertools import combinations
from pathlib import Path

import click
import numpy as np
import pandas as pd
from scipy.special import ndtri
from tqdm import tqdm

from sportstradamus.blend.game_validation import game_replay_starts, pregame_game_board
from sportstradamus.game_lines import contract_ev, contract_profit
from sportstradamus.helpers import platform_payout
from sportstradamus.leg_schema import leg_level
from sportstradamus.prediction.entry_pricing import contextual_ev, entry_tiers
from sportstradamus.prediction.joint import pair_excess
from sportstradamus.prediction.payouts import UNDERDOG_FLEX_CAP
from sportstradamus.scripts.dashboard_pillars import app_prices
from sportstradamus.strategies import entry_replay
from sportstradamus.strategies._ledger_selection import candidates
from sportstradamus.strategies.entry_boards import retained_players
from sportstradamus.training.scorecard import _bootstrap_mean_ci_clustered

# The original dashboard audit has one slot per player or game and five slots per date.
_TOP = 5
_SEED = 1216


def _quoted_games(history):
    if "Game Market" not in history or not history["Game Market"].notna().any():
        return pd.DataFrame()
    games = history[history["Game Market"].notna()]
    starts = game_replay_starts(games)
    start = starts.reindex(pd.MultiIndex.from_frame(games[["League", "Date"]])).set_axis(
        games.index
    )
    games = (
        pregame_game_board(games, start, ["League", "Date"])
        .dropna(subset=["Fit Prob", "Game Cost", "Game Return", "Game ID"])
        .copy()
    )
    forecasts = []
    results = []
    for row in games.to_dict("records"):
        cost = Decimal(str(row["Game Cost"]))
        proceeds = Decimal(str(row["Game Return"]))
        forecasts.append(
            float(contract_ev(row["Fit Prob"], row["Push Prob"], cost, proceeds, row["Game Tie"]))
        )
        result = row["Game Result"]
        results.append(
            float(contract_profit(cost, proceeds, result)) if pd.notna(result) else np.nan
        )
    return games.assign(
        subject="game/" + games["Game ID"].astype(str), value=forecasts, unit=results
    )


def top_five(history: pd.DataFrame, size: int | None, *, by_gap: bool = False) -> pd.DataFrame:
    """Grade the selected side against its reference payout. Pending legs consume a slot."""
    players = retained_players(history)
    players = players[players.Boost.gt(0)].copy()
    players["Game"] = [
        "/".join(sorted((t, o))) for t, o in zip(players.Team, players.Opponent, strict=True)
    ]
    players["subject"] = "player/" + players.Player
    players["hit"] = players.Actual.gt(players.Line).eq(players.Bet.eq("Over")).astype(float)
    players.loc[players.Actual.isna(), "hit"] = np.nan
    if size is None:
        players["value"] = players.EV
        players["unit"] = players.hit * platform_payout(players.Boost, players.Platform) - 1
    else:
        players["value"] = contextual_ev(players, size)
        players["unit"] = contextual_ev(players, size, "hit") - 1
    players.loc[players.Actual.eq(players.Line), "unit"] = 0.0
    games = _quoted_games(history)
    if by_gap:
        if not players.empty:
            players["gap"] = players["Fit Prob"] - app_prices(players)
        if not games.empty:
            games["gap"] = games["Fit Prob"] - games["Game Fair Prob"]
    ranked = pd.concat([players, games])
    ranked = ranked[ranked.value.gt(1)]
    if ranked.empty:
        return ranked
    if by_gap:
        ranked = ranked[ranked.gap.gt(0)]
    return (
        ranked.sort_values(
            ["gap" if by_gap else "value", "Platform", "Player", "Market", "Line"],
            ascending=[False, True, True, True, True],
        )
        .drop_duplicates(["Date", "League", "subject"])
        .groupby("Date")
        .head(_TOP)
    )


def _pairs(top):
    players = top[top["Market Level"].eq("player")]
    rows = []
    for (day, _, _), g in players.groupby(["Date", "Platform", "Scored At"]):
        for i, j in combinations(g.index, 2):
            pair = g.loc[[i, j]]
            if pair.Game.nunique() != 2:
                continue
            # Only the two-pick benchmark is feasible with two individually positive legs.
            for entry in candidates(pair, pd.DataFrame()):
                actuals = {
                    (r.League, r.Player, r.Market): r.Actual
                    for r in pair.itertuples()
                    if pd.notna(r.Actual)
                }
                gross = entry_replay.graded_return(entry, actuals)
                rows.append((day, entry.value, gross - 1 if gross is not None else np.nan))
    return pd.DataFrame(rows, columns=["Date", "value", "unit"])


def _stats(name, selected):
    graded = selected.dropna(subset=["unit"])
    roi, low, high = _bootstrap_mean_ci_clustered(
        graded.unit.to_numpy(), graded.Date.to_numpy(), np.random.default_rng(_SEED)
    )
    return {
        "context": name,
        "selected": len(selected),
        "graded": len(graded),
        "days": selected.Date.nunique(),
        "expected": graded.value.mean() - 1,
        "observed": roi,
        "low": low,
        "high": high,
    }


def user_days(results: pd.DataFrame) -> pd.Series:
    """Measure an equal mix of the three sampled builders within one source, including idle days."""
    users = results[results.strategy.ne("strongest")]
    daily = (
        users.assign(two=users.entries.ge(2), three=users.entries.ge(3))
        .groupby("day")[["profit", "expected", "entries", "graded", "estimated", "two", "three"]]
        .mean()
    )

    def interval(values):
        mean, low, high = _bootstrap_mean_ci_clustered(
            values.to_numpy(), daily.index.to_numpy(), np.random.default_rng(_SEED)
        )
        return (mean, low, high) if len(daily) > 1 else (mean, np.nan, np.nan)

    # Both totals cover the same graded entries. Keep shared date shocks paired.
    mean, low, high = interval(daily.profit)
    gap, gap_low, gap_high = interval(daily.profit - daily.expected)
    pending = daily.entries - daily.graded
    return pd.Series(
        {
            "days": len(daily),
            "entries/day": daily.entries.mean(),
            "2+": daily.two.mean(),
            "3": daily.three.mean(),
            "predicted/day": daily.expected.mean(),
            "settled net/day": mean,
            "low": low,
            "high": high,
            "net minus forecast/day": gap,
            "gap low": gap_low,
            "gap high": gap_high,
            "net/day if pending lose": mean - pending.mean(),
            "pending": pending.sum(),
            "estimated": daily.estimated.sum(),
        }
    )


def _legacy_tiers(record, prices):
    legs = []
    stamps = set()
    for leg in record["canonical_legs"]:
        quote = prices.get(
            tuple(
                leg[k]
                for k in ("date", "league", "player", "stat", "line", "bet", "boost", "fit_prob")
            )
        )
        if quote is None:
            return ()
        stamp, opposite = quote
        stamps.add(stamp)
        legs.append(leg | {"opp_boost": opposite})
    if len(stamps) != 1 or stamps.pop() > pd.Timestamp(record["committed_at"]):
        return ()
    return entry_tiers(legs, "Sleeper", record["pair_modifier"], flex=True)


def legacy_flex(history: pd.DataFrame, ledger: Path) -> pd.DataFrame:
    """Audit v5 Sleeper settlements without overwriting any recorded return."""
    offers = history[history.Platform.eq("Sleeper") & history["Fit Prob"].notna()].copy()
    offers["opposite"] = offers["Payout Under"].where(offers.Bet.eq("Over"), offers["Payout Over"])
    offers = offers.dropna(subset=["Scored At"])
    offers["Scored At"] = pd.to_datetime(offers["Scored At"], utc=True)
    keys = ["Date", "League", "Player", "Market", "Line", "Bet", "Boost", "Fit Prob"]
    prices = {
        tuple(row[:-2]): row[-2:]
        for row in offers.loc[
            ~offers.duplicated(keys, keep=False), [*keys, "Scored At", "opposite"]
        ].itertuples(index=False, name=None)
    }
    settled = pd.read_parquet(ledger / "settled_entries.parquet")
    settled = settled[settled.policy_version.eq("policy_v5") & settled.pushes.eq(0)]
    outcomes = {
        (str(r.date), r.id, r.persona, r.replicate_id): (r.misses, r.realized_multiplier)
        for r in settled.itertuples()
    }
    rows = []
    paths = sorted((ledger / "entries").glob("*.jsonl"))
    first, last = history.Date.min(), history.Date.max()
    for path in tqdm(paths, desc="Audit legacy Flex"):
        if not first <= path.stem <= last:
            continue
        with path.open() as records:
            for line in records:
                rec = json.loads(line)
                key = (path.stem, rec["id"], rec["persona"], rec["replicate_id"])
                if (
                    key not in outcomes
                    or rec["platform"] != "Sleeper"
                    or rec["contest_variant"] != "flex"
                ):
                    continue
                misses, paid = outcomes[key]
                tiers = _legacy_tiers(rec, prices)
                estimate = (tiers[misses] if misses < len(tiers) else 0) if tiers else np.nan
                rows.append((misses, float(paid), estimate))
    return pd.DataFrame(rows, columns=["misses", "paid", "estimate"])


# Sensitivity to correlation alone, keeping the actual pair payout modifier fixed.
_RHO_SCALES = (0, 0.5, 1, 1.25, 1.5)


def pair_sensitivity(directory: Path, since: str, until: str) -> pd.DataFrame:
    """Conditional on both legs resolving, compare the saved search's two-leg forecasts."""
    columns = ["Date", "Corr Pairs", "legs", "Misses"]
    samples = []
    for path in tqdm(sorted(directory.glob("*.parquet")), desc="Same-game pairs"):
        if not since <= path.stem <= until:
            continue
        pairs = pd.read_parquet(
            path, columns=columns, filters=[("Bet Size", "=", 2), ("Legs Resolved", "=", 2)]
        )
        for day, correlations, legs, misses in pairs.itertuples(index=False, name=None):
            if all(leg_level(leg) == "player" for leg in legs):
                samples.append(
                    (day, correlations[0], *(leg.get("fit_prob") for leg in legs), int(misses == 0))
                )
    data = pd.DataFrame(samples, columns=["Date", "rho", "a", "b", "hit"]).dropna()
    if data.empty:
        return pd.DataFrame()
    za, zb = ndtri(data[["a", "b"]].to_numpy()).T
    errors = {}
    for scale in _RHO_SCALES:
        joint = data.a * data.b + pair_excess(za, zb, np.clip(data.rho.to_numpy() * scale, -1, 1))
        errors[scale] = (joint - data.hit) ** 2
    result = []
    for scale, error in errors.items():
        delta, low, high = _bootstrap_mean_ci_clustered(
            (error - errors[1]).to_numpy(), data.Date.to_numpy(), np.random.default_rng(_SEED)
        )
        result.append((scale, len(data), error.mean(), delta, low, high))
    return pd.DataFrame(result, columns=["scale", "pairs", "brier", "delta", "low", "high"])


def _reference_report(data):
    report = []
    for size in [None, *range(2, UNDERDOG_FLEX_CAP + 1)]:
        picks = top_five(data, size)
        report.append(_stats(size or "original", picks))
        if size == 2:
            report.append(_stats("same-time pairs", _pairs(picks)))
            report.append(_stats("2 by fair app gap", top_five(data, size, by_gap=True)))
    click.echo(
        "Daily top five at last retained prices. Size rows measure reference contribution, not cash returns."
    )
    click.echo(pd.DataFrame(report).to_string(index=False))


@click.command()
@click.argument("history", type=click.Path(exists=True, path_type=Path))
@click.option("--since", type=click.DateTime(), required=True)
@click.option("--until", type=click.DateTime(), required=True)
@click.option("--ledger-dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--parlay-dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def main(
    history: Path,
    since: datetime,
    until: datetime,
    ledger_dir: Path | None,
    parlay_dir: Path | None,
) -> None:
    """Compare top-five reference returns with entry ROI from posted HISTORY parquet."""
    data = pd.read_parquet(
        history, filters=[("Date", ">=", str(since.date())), ("Date", "<=", str(until.date()))]
    )
    if parlay_dir:
        click.echo(
            "Resolved same-game player pairs in the saved search. Conditional Brier sensitivity only."
        )
        click.echo(
            pair_sensitivity(parlay_dir, str(since.date()), str(until.date())).to_string(
                index=False
            )
        )
    if ledger_dir:
        audit = legacy_flex(data, ledger_dir)
        click.echo(
            "Policy v5 Sleeper Flex, no pushes. Estimated gross multipliers require exact pre-commit two-sided matches on every leg."
        )
        click.echo(
            audit.groupby("misses")
            .agg(
                records=("paid", "size"),
                zero=("paid", lambda p: p.eq(0).sum()),
                supported=("estimate", "count"),
                estimated_mean=("estimate", "mean"),
            )
            .to_string()
        )
    if not data.empty:
        _reference_report(data)
    results = entry_replay.replay(data, until.date() + timedelta(days=1), since=since.date())
    if results.empty:
        raise click.ClickException("No eligible captured Boards or fitted history in range")
    for source, group in results.groupby("source"):
        click.echo(source)
        if source == "Captured boards":
            daily = group.drop_duplicates("day")
            click.echo(
                f"Paper passes on {int(daily.evaluated.sum())} of {int(daily.boards.sum())} eligible Boards"
            )
        click.echo(
            "Sampled builders, equal weight. Pending entries retain their slots. Estimated payouts are provisional."
        )
        click.echo(user_days(group).to_frame().T.to_string(index=False))
        click.echo(entry_replay.summary(group).to_string(index=False))


if __name__ == "__main__":
    main()
