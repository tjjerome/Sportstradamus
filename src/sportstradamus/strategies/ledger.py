"""Commit the paper strategies on each newly published, still actionable board."""

from __future__ import annotations

import datetime
import hashlib
from zoneinfo import ZoneInfo

import click
import pandas as pd

from sportstradamus.helpers.provenance import git_sha
from sportstradamus.leg_schema import leg_label
from sportstradamus.prediction.payouts import POWER_MAX_SIZE
from sportstradamus.strategies import _ledger_store, entry_boards
from sportstradamus.strategies._ledger_selection import (
    FLAT_STAKE,
    RUN_SLOTS,
    Entry,
    candidates,
    select_entries,
)

# A new policy starts a fresh bankroll. IDs include the policy and platform.
POLICY_VERSION = "policy_v6"
# Preserve the CLI's two session labels while tracking individual board timestamps.
LEDGER_AFTERNOON_HOUR = 17
# One missed board run is still fresh, two is not.
LEDGER_POOL_MAX_AGE = datetime.timedelta(hours=2)


def _committed_record(candidate: Entry, date, run_slot, persona, copy, stamp, sha):
    labels = list(map(leg_label, candidate.legs))
    identity = "|".join([POLICY_VERSION, candidate.platform, *sorted(labels)])
    size = len(labels)
    return {
        "id": hashlib.sha256(identity.encode()).hexdigest()[:16],
        "legs": labels,
        "canonical_legs": list(candidate.legs),
        "legs_players": sorted(leg["player"] for leg in candidate.legs),
        "lines": [leg["line"] for leg in candidate.legs],
        "model_probs": [leg["fit_prob"] for leg in candidate.legs],
        "stake": str(FLAT_STAKE),
        "policy_version": POLICY_VERSION,
        "git_sha": sha,
        "committed_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "board": stamp,
        "persona": persona,
        "run_slot": run_slot,
        "replicate_id": copy,
        "game_span": len({leg["game"] for leg in candidate.legs}),
        "contest_variant": "power" if size <= POWER_MAX_SIZE else "flex",
        "entry_size": size,
        "joint_prob": candidate.probability,
        "payout_multiplier": candidate.tiers[0],
        "payout_tiers": list(candidate.tiers),
        "payout_approximate": candidate.approximate,
        "pricing_version": "entry_v1",
        "ev": candidate.value - 1,
        "date": date.isoformat(),
        "platform": candidate.platform,
        "pair_modifier": candidate.modifier,
    }


def run_commit(date: datetime.date, run_slot: str) -> int:
    if run_slot not in RUN_SLOTS:
        raise ValueError(f"unknown run slot {run_slot}")
    paths = entry_boards.boards(date.isoformat())
    if not paths:
        return 0
    stamp = paths[-1].parent.name
    previous = [
        r for r in _ledger_store.read_records(date) if r["policy_version"] == POLICY_VERSION
    ]
    marker = paths[-1].with_name("committed")
    if marker.exists() or any(r["board"] == stamp for r in previous):
        return 0
    now = pd.Timestamp.now("UTC").tz_localize(None)
    if now - pd.Timestamp(stamp) > LEDGER_POOL_MAX_AGE:
        raise RuntimeError(f"Board {stamp} is too old for a paper commitment")
    offers, pairs = entry_boards.read_board(paths[-1], date.isoformat(), now)
    pool = candidates(offers, pairs)
    sha = git_sha()
    records = [
        _committed_record(entry, date, run_slot, persona, copy, stamp, sha)
        for _, persona, copy, entry in select_entries(date, iter([(stamp, pool)]), previous)
    ]
    count = _ledger_store.append_entries(date, records)
    # Distinguish an evaluated board with no plays from a missed run.
    marker.touch()
    return count


def due_slot(now: datetime.datetime) -> str | None:
    local = now.astimezone(ZoneInfo(entry_boards.BOARD_ZONE))
    paths = entry_boards.boards(local.date().isoformat())
    if not paths:
        return None
    if paths[-1].with_name("committed").exists():
        return None
    return "afternoon" if local.hour >= LEDGER_AFTERNOON_HOUR else "morning"


def commit_slot(run_slot: str) -> None:
    today = datetime.datetime.now(ZoneInfo(entry_boards.BOARD_ZONE)).date()
    appended = run_commit(today, run_slot)
    click.echo(
        f"committed {appended} new {run_slot} entries -> {_ledger_store.entries_path(today)}"
    )


ledger_commit = click.command(
    "ledger-commit",
    params=[click.Option(["--run-slot"], type=click.Choice(RUN_SLOTS), required=True)],
    help="Commit the latest board to the forward paper ledger. Each refresh runs this automatically.",
)(commit_slot)


if __name__ == "__main__":
    ledger_commit()
