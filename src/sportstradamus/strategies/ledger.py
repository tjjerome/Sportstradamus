"""Commit the paper strategies on each newly published, still actionable board."""

from __future__ import annotations

import datetime
import hashlib

import click
import pandas as pd

from sportstradamus.helpers.config import OWNER_ZONE
from sportstradamus.helpers.io import atomic_write_json
from sportstradamus.helpers.provenance import git_sha
from sportstradamus.leg_schema import game_key, leg_label
from sportstradamus.prediction.payouts import POWER_MAX_SIZE
from sportstradamus.strategies import entry_boards, ledger_store, recheck
from sportstradamus.strategies.ledger_selection import (
    FLAT_STAKE,
    RUN_SLOTS,
    Entry,
    candidates,
    select_entries,
)

# A new policy starts a fresh bankroll. IDs include the policy and platform.
POLICY_VERSION = "policy_v6"
RECHECK_POLICY = "recheck_v1"
# Preserve the CLI's two session labels while tracking individual board timestamps.
LEDGER_AFTERNOON_HOUR = 17
# One missed board run is still fresh, two is not.
LEDGER_POOL_MAX_AGE = datetime.timedelta(hours=2)


class StaleBoardError(RuntimeError):
    """The latest board is older than ``LEDGER_POOL_MAX_AGE``."""


def _committed_record(candidate: Entry, date, run_slot, persona, copy, stamp, sha, policy):
    labels = list(map(leg_label, candidate.legs))
    identity = "|".join([policy, candidate.platform, *sorted(labels)])
    size = len(labels)
    return {
        "id": hashlib.sha256(identity.encode()).hexdigest()[:16],
        "legs": labels,
        "canonical_legs": list(candidate.legs),
        "legs_players": sorted(leg["player"] for leg in candidate.legs),
        "lines": [leg["line"] for leg in candidate.legs],
        "model_probs": [leg["fit_prob"] for leg in candidate.legs],
        "stake": str(FLAT_STAKE),
        "policy_version": policy,
        "git_sha": sha,
        "committed_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "board": stamp,
        "persona": persona,
        "run_slot": run_slot,
        "replicate_id": copy,
        "game_span": len(set(map(game_key, candidate.legs))),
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


def batch(
    date: datetime.date,
    run_slot: str,
    previous: list[dict],
    stamp: str,
    sha: str,
    pool: list[Entry],
    forecast_board: str | None = None,
) -> list[dict]:
    # Each policy has independent locks and draws at its own forecast timestamp.
    policy = RECHECK_POLICY if forecast_board else POLICY_VERSION
    held = [r for r in previous if r["policy_version"] == policy]
    batches = iter([(forecast_board or stamp, pool)])
    records = []
    for _, persona, copy, entry in select_entries(date, batches, held):
        record = _committed_record(entry, date, run_slot, persona, copy, stamp, sha, policy)
        if forecast_board:
            record["forecast_board"] = forecast_board
        records.append(record)
    return records


def run_commit(date: datetime.date, run_slot: str) -> int:
    if run_slot not in RUN_SLOTS:
        raise ValueError(f"unknown run slot {run_slot}")
    paths = entry_boards.boards(date.isoformat())
    if not paths:
        return 0
    stamp = paths[-1].parent.name
    previous = [
        r
        for r in ledger_store.read_records(date)
        if r["policy_version"] in (POLICY_VERSION, RECHECK_POLICY)
    ]
    marker = paths[-1].with_name("committed")
    if marker.exists() or any(r["board"] == stamp for r in previous):
        return 0
    now = pd.Timestamp.now("UTC").tz_localize(None)
    if now - pd.Timestamp(stamp) > LEDGER_POOL_MAX_AGE:
        raise StaleBoardError(f"Board {stamp} is too old for a paper commitment")
    offers, pairs = entry_boards.read_board(paths[-1], date.isoformat(), now)
    sha = git_sha()
    records = batch(date, run_slot, previous, stamp, sha, candidates(offers, pairs))
    checked = []
    if len(paths) > 1:
        forecast = paths[-2].parent.name
        earlier, _ = entry_boards.read_board(paths[-2], date.isoformat())
        stable = recheck.repeated(
            recheck.players(earlier), recheck.players(offers), pd.Timestamp(forecast), now
        )
        checked = batch(date, run_slot, previous, stamp, sha, recheck.pool(stable), forecast)
    count = ledger_store.append_entries(date, records + checked)
    # Distinguish a checked board with zero qualifying entries from a missed run.
    atomic_write_json(
        {
            "policy": RECHECK_POLICY,
            "checked_at": now.isoformat(),
            "count": len(checked),
            "git_sha": sha,
        },
        marker,
    )
    return count


def due_slot(now: datetime.datetime) -> str | None:
    local = now.astimezone(OWNER_ZONE)
    paths = entry_boards.boards(local.date().isoformat())
    if not paths:
        return None
    if paths[-1].with_name("committed").exists():
        return None
    return "afternoon" if local.hour >= LEDGER_AFTERNOON_HOUR else "morning"


def commit_slot(run_slot: str) -> None:
    today = datetime.datetime.now(OWNER_ZONE).date()
    appended = run_commit(today, run_slot)
    click.echo(f"committed {appended} new {run_slot} entries -> {ledger_store.entries_path(today)}")


@click.command(
    "ledger-commit",
    help="Commit the latest board to the forward paper ledger. The prophecize and confer jobs "
    "run this themselves when a slot is due.",
)
@click.option(
    "--run-slot",
    type=click.Choice(RUN_SLOTS),
    required=True,
    help=f"The slot the entries are filed under: afternoon from {LEDGER_AFTERNOON_HOUR}:00 "
    "Central, morning before.",
)
def ledger_commit(run_slot: str) -> None:
    # The ledger stage lets the error fail its job; an operator's retry gets the next step.
    try:
        commit_slot(run_slot)
    except StaleBoardError as err:
        hours = LEDGER_POOL_MAX_AGE // datetime.timedelta(hours=1)
        raise click.ClickException(f"{err} (over {hours} hours): run prophecize first.") from err


if __name__ == "__main__":
    ledger_commit()
