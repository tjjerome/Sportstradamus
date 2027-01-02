"""Read-only top-five audit and chronological entry strategy comparison."""

import json
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path

import click
import numpy as np
import pandas as pd
from scipy.special import ndtri
from tqdm import tqdm

from sportstradamus.helpers.bootstrap import bootstrap_mean_ci_clustered
from sportstradamus.leg_schema import leg_level
from sportstradamus.prediction.entry_pricing import entry_tiers
from sportstradamus.prediction.joint import pair_excess
from sportstradamus.prediction.payouts import UNDERDOG_FLEX_CAP
from sportstradamus.scripts import entry_ranking
from sportstradamus.strategies import entry_replay
from sportstradamus.strategies.ledger_selection import candidates

# Keep date resampling reproducible on reruns.
_SEED = 1216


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
    roi, low, high = bootstrap_mean_ci_clustered(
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
    # Apply the hurdles before averaging. One path with three slips cannot fill another's slots.
    daily = (
        users[["day", "profit", "expected", "entries", "graded", "estimated"]]
        .assign(
            two=users.entries.ge(2),
            three=users.entries.ge(3),
            graded_two=users.graded.ge(2),
            graded_three=users.graded.ge(3),
        )
        .groupby("day")
        .mean()
    )

    def interval(values):
        mean, low, high = bootstrap_mean_ci_clustered(
            values.to_numpy(), daily.index.to_numpy(), np.random.default_rng(_SEED)
        )
        return (mean, low, high) if len(daily) > 1 else (mean, np.nan, np.nan)

    # Both totals cover the same graded entries. Keep shared date shocks paired.
    mean, low, high = interval(daily.profit)
    gap, gap_low, gap_high = interval(daily.profit - daily.expected)
    pending = daily.entries - daily.graded
    stress, stress_low, stress_high = interval(daily.profit - pending)
    two, two_low, two_high = interval(daily.two)
    three, three_low, three_high = interval(daily.three)
    return pd.Series(
        {
            "days": len(daily),
            "entries/day": daily.entries.mean(),
            "2+": two,
            "2+ low": two_low,
            "2+ high": two_high,
            "3": three,
            "3 low": three_low,
            "3 high": three_high,
            "2+ graded": daily.graded_two.mean(),
            "3 graded": daily.graded_three.mean(),
            "predicted/day": daily.expected.mean(),
            "settled net/day": mean,
            "low": low,
            "high": high,
            "net minus forecast/day": gap,
            "gap low": gap_low,
            "gap high": gap_high,
            "net/day if pending lose": stress,
            "stress low": stress_low,
            "stress high": stress_high,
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
        delta, low, high = bootstrap_mean_ci_clustered(
            (error - errors[1]).to_numpy(), data.Date.to_numpy(), np.random.default_rng(_SEED)
        )
        result.append((scale, len(data), error.mean(), delta, low, high))
    return pd.DataFrame(result, columns=["scale", "pairs", "brier", "delta", "low", "high"])


def _reference_report(data):
    report = []
    for size in [None, *range(2, UNDERDOG_FLEX_CAP + 1)]:
        picks = entry_ranking.top_five(data, size)
        report.append(_stats(size or "original", picks))
        if size == 2:
            report.append(_stats("same-time pairs", _pairs(picks)))
            report.append(
                _stats("2 by fair app gap", entry_ranking.top_five(data, size, by_gap=True))
            )
    click.echo(
        "Daily top five at last retained prices. Size rows measure reference contribution, not cash returns."
    )
    click.echo(pd.DataFrame(report).to_string(index=False))


def _captured_report(data, days):
    peak, locked = entry_ranking.captured_top_five(data, days)
    report = []
    for label, picks in (("First five in time order", locked), ("Retrospective top five", peak)):
        row = _stats(label, picks)
        players = picks["Market Level"].eq("player").sum()
        report.append(
            row
            | {
                "pending": row["selected"] - row["graded"],
                "players": players,
                "games": len(picks) - players,
                "forecast/active day": (picks.value[picks.unit.notna()] - 1).sum() / len(days),
                "net/active day": picks.unit.sum() / len(days),
            }
        )
    click.echo(
        f"Captured Board gaps to fair app prices over {len(days)} active dates. "
        "Two-pick Power reference contributions and quoted game contracts share five daily slots. "
        "Days count dates with selections. Expected and observed returns are per graded slot. "
        "Daily totals also use graded slots and include idle dates."
    )
    click.echo(pd.DataFrame(report).to_string(index=False))


@click.command()
@click.argument("history", type=click.Path(exists=True, path_type=Path))
@click.option("--start", "since", type=click.DateTime(), required=True)
@click.option("--end", "until", type=click.DateTime(), required=True)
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
            _captured_report(data, daily.day)
            click.echo(
                f"Paper passes on {int(daily.evaluated.sum())} of {int(daily.boards.sum())} eligible Boards"
            )
        click.echo(
            "Sampled builders, equal weight. Pending entries retain their slots. Estimated payouts are provisional."
        )
        click.echo(user_days(group).to_string())
        click.echo(entry_replay.summary(group).to_string(index=False))


if __name__ == "__main__":
    main()
