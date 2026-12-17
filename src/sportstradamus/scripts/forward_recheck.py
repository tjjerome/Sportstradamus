"""Reconcile earlier-price paper decisions with their two publications and booked settlements."""

import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from sportstradamus.strategies import _ledger_store, entry_boards, entry_replay, ledger, recheck
from sportstradamus.strategies._ledger_selection import LEDGER_REPLICATES


def _settled(directory, since, until):
    path = directory / "settled_entries.parquet"
    if not path.exists():
        return {}
    keys = ["date", "id", "persona", "replicate_id"]
    cohort = pd.read_parquet(
        path,
        columns=[*keys, "realized_multiplier"],
        filters=[
            ("date", ">=", str(since)),
            ("date", "<=", str(until)),
            ("policy_version", "=", ledger.RECHECK_POLICY),
        ],
    )
    return cohort.set_index(keys, verify_integrity=True).realized_multiplier.to_dict()


def _match(records, expected, checked, deadlines):
    # Replay can disprove a decision, but never supply a missing commitment or its payout.
    proposals = {_ledger_store.entry_key(r): r for r in expected}
    matched = []
    for rec in records:
        proposal = proposals.pop(_ledger_store.entry_key(rec), None)
        if proposal is None:
            continue
        for key in ("committed_at", "run_slot"):
            proposal[key] = rec[key]
        if rec != proposal:
            continue
        placed = pd.Timestamp(rec["committed_at"]).tz_convert("UTC").tz_localize(None)
        cutoff = min(
            deadlines[tuple(leg[k.lower()] for k in recheck.LEG)] for leg in rec["canonical_legs"]
        )
        expires = pd.Timestamp(rec["board"]) + ledger.LEDGER_POOL_MAX_AGE
        if checked <= placed <= min(expires, cutoff - entry_boards.BET_MARGIN):
            matched.append(rec)
    return matched, len(proposals)


def _verify(path, current, previous, held, records, stats):
    marker = path.with_name("committed")
    run = json.loads(marker.read_text() or "{}") if marker.exists() else {}
    if run.get("policy") != ledger.RECHECK_POLICY:
        return []
    stamp = path.parent.name
    checked = pd.Timestamp(run["checked_at"])
    published = pd.Timestamp(stamp)
    if (
        not published <= checked <= published + ledger.LEDGER_POOL_MAX_AGE
        or not current["Published At"].eq(published).all()
        or not current["Scored At"].le(published).all()
        or run["count"] != len(records)
    ):
        return []
    stats["evaluated"] += 1
    stats["versions"].add(run["git_sha"])
    if previous is None:
        return []
    forecast, earlier = previous
    stable = recheck.repeated(earlier, current, pd.Timestamp(forecast), checked)
    expected = ledger.batch(
        date.fromisoformat(stats["day"]),
        "",
        held,
        stamp,
        run["git_sha"],
        recheck.pool(stable),
        forecast,
    )
    quotes = [frame[[*recheck.LEG, "Kickoff"]] for frame in (stable, current)]
    deadlines = pd.concat(quotes).groupby(recheck.LEG).Kickoff.min().to_dict()
    matches, missing = _match(records, expected, checked, deadlines)
    stats["missing"] += missing
    return matches


def _day(day, paths, records, payouts):
    stats = {
        "day": day,
        "boards": 0,
        "evaluated": 0,
        "recorded": len(records),
        "verified": 0,
        "missing": 0,
        "versions": set(),
    }
    previous = None
    held = []
    rows = defaultdict(list)
    for path in paths:
        frame, _ = entry_boards.read_board(path, day)
        current = recheck.players(frame)
        stamp = path.parent.name
        batch = [r for r in records if r["board"] == stamp]
        if not current.empty:
            stats["boards"] += 1
            stats["versions"].update(current["Board Version"].unique())
            for rec in _verify(path, current, previous, held, batch, stats):
                paid = payouts.get((day, *_ledger_store.entry_key(rec)))
                rows[rec["persona"], rec["replicate_id"]].append(
                    (rec["ev"], paid, rec["payout_approximate"], rec["entry_size"], rec["platform"])
                )
                stats["verified"] += 1
        # A failed verification cannot free a slot or allow a later substitute.
        held.extend(batch)
        previous = stamp, current
    result = entry_replay._daily(day, "Forward recheck", rows, LEDGER_REPLICATES)
    stats["invalid"] = len(records) - stats["verified"]
    stats["pending"] = stats["verified"] - int(result.graded.sum())
    stats["complete"] = (
        stats["boards"] == stats["evaluated"] > 0
        and not (stats["invalid"] or stats["missing"] or stats["pending"])
        and len(stats["versions"]) == 1
        and "unknown" not in stats["versions"]
    )
    stats["versions"] = ",".join(sorted(stats["versions"]))
    return result, stats


def audit(
    history: pd.DataFrame, root: Path, ledger_dir: Path, since: date, until: date
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preserve idle and unverified days. Grade only commitments with matching quotes and locks."""
    active = set(recheck.players(history).Date)
    payouts = _settled(ledger_dir, since, until)
    outcomes = []
    stats = []
    for day in tqdm(pd.date_range(since, until).strftime("%Y-%m-%d"), desc="Forward recheck"):
        paths = sorted((root / day).glob("*/offers.parquet"))
        records = [
            r
            for r in _ledger_store.read_records(
                date.fromisoformat(day), directory=ledger_dir / "entries"
            )
            if r["policy_version"] == ledger.RECHECK_POLICY
        ]
        result, summary = _day(day, paths, records, payouts)
        if day in active or records or summary["boards"]:
            outcomes.append(result)
            stats.append(summary)
    if not outcomes:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(outcomes, ignore_index=True), pd.DataFrame(stats)
