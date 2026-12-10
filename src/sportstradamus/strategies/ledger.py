"""Twice-daily commit orchestrator for the simulated-bettor ledger.

Implements ``docs/handoffs/sim-bettor-ledger.md`` §10. ``confer``'s ledger stage commits the
slot :func:`due_slot` names with :func:`commit_slot`; ``bet ledger-commit`` commits one by hand.
Each run builds the candidate pools once: one search per platform (Underdog and Sleeper) of the
records the board run scored feeds a shared pool of same-game and cross-game entries, and two
personas get pools of their own -- ``even_picks``'s, cross-game entries of the Underdog even
picks the product recommends, and ``ev_picks``'s, cross-game entries dealt evenly over each
platform's picks. Every persona then draws from its pool on each Monte-Carlo replicate, and the
entries are appended to the append-only JSONL ledger. Every persona but ``kelly_growth`` stakes
``_ledger_selection.FLAT_STAKE``; ``kelly_growth``'s draw is re-sized by a portfolio solve.

Pure orchestration over :mod:`sportstradamus.strategies._ledger_selection`,
:mod:`sportstradamus.strategies._ledger_cross_game`, and
:mod:`sportstradamus.strategies._ledger_store`: no selection or pricing logic lives here.
"""

from __future__ import annotations

import dataclasses
import datetime
import time
from decimal import Decimal

import click
import pandas as pd

from sportstradamus.helpers.io import LEDGER_POOL_PATH
from sportstradamus.helpers.logging import get_logger
from sportstradamus.helpers.provenance import git_sha
from sportstradamus.prediction import team_legs
from sportstradamus.prediction.payouts import POWER_MAX_SIZE, UNDERDOG_FLEX_CAP
from sportstradamus.strategies import _ledger_cross_game, _ledger_selection, _ledger_store
from sportstradamus.strategies._ledger_selection import LedgerCandidate
from sportstradamus.strategies.kelly import KellyCandidate, joint_kelly_portfolio
from sportstradamus.strategies.underdog_pickem import PickemConfig, construct_entries, pool_load

_logger = get_logger("ledger-commit")

# Names the rule a record was drawn and sized under; each version keeps its own paper
# bankrolls, so two rules are never pooled (docs/handoffs/sim-bettor-ledger.md §10).
POLICY_VERSION = "policy_v5"

# The variant split prediction.payouts prices: power takes 2 to POWER_MAX_SIZE legs, flex the
# sizes above it up to UNDERDOG_FLEX_CAP. Sleeper's Max/Flex split mirrors it.
_POWER_SIZES = tuple(range(2, POWER_MAX_SIZE + 1))
_FLEX_SIZES = tuple(range(POWER_MAX_SIZE + 1, UNDERDOG_FLEX_CAP + 1))
# Wider than the PickemConfig defaults ``bet pickem`` runs on: every size either variant pays,
# and a top_k deep enough that the cut ahead of the size partition keeps the valid entries
# (docs/handoffs/sim-bettor-ledger.md §10).
_SHARED_CONFIG = PickemConfig(
    entry_sizes=_POWER_SIZES + _FLEX_SIZES,
    contest_variants=("power", "flex"),
    top_k=100,
    max_overlap=2,
)
_PLATFORMS: tuple[str, ...] = ("Underdog", "Sleeper")
# The 17:05 confer slot.
LEDGER_AFTERNOON_HOUR = 17
# One missed board run is still fresh, two is not.
LEDGER_POOL_MAX_AGE = datetime.timedelta(hours=2)


def _partition_by_size_rule(candidates: list[LedgerCandidate]) -> list[LedgerCandidate]:
    """Drop the entries whose size their variant does not pay, like a 5-leg ``power`` hit.

    ``construct_entries`` searches both variants over every size, so its output needs this. The
    cross-game and dealt builders set an entry's variant from its size, so theirs does not.
    """
    return [
        c
        for c in candidates
        if (c.contest_variant == "power" and c.entry_size in _POWER_SIZES)
        or (c.contest_variant == "flex" and c.entry_size in _FLEX_SIZES)
    ]


def _platform_candidates(
    parlay_dfs: dict[str, pd.DataFrame],
    offers_df: pd.DataFrame,
    date: datetime.date,
    run_slot: str,
    platform: str,
) -> list[LedgerCandidate]:
    """One platform's same-game entries off ``parlay_dfs`` plus cross-game combos of its picks.

    ``construct_entries`` gets ``parlay_dfs`` so it does not search the pool a second time.
    """
    entries = construct_entries(_SHARED_CONFIG, parlay_dfs=parlay_dfs, platform=platform)
    # Reflect grades no team, matchup or game leg yet: analysis._resolve_leg finds no
    # gamelog row for one and settlement books it a push. Cross-game pools leave lines
    # out for the same reason (``_ledger_cross_game._fitted_legs``).
    same_game = _partition_by_size_rule(
        [
            _ledger_selection.from_recommended_entry(e)
            for e in entries
            if not any(map(team_legs.is_line, e.canonical_legs))
        ]
    )
    cross_game = _ledger_cross_game.build_cross_game_candidates(
        offers_df, date, run_slot, platform=platform
    )
    return same_game + cross_game


def build_candidate_universe(
    date: datetime.date, run_slot: str
) -> tuple[dict[str, list[LedgerCandidate]], list[str]]:
    """Build each persona's candidate pool from one search per platform of the board run's pool.

    ``pool_load`` searches each platform's records once and every candidate builder reuses
    that search. Every persona shares one universe except ``even_picks`` and ``ev_picks``, whose
    pools are built beside it. ``even_picks``'s comes from Underdog's offers alone: cross-game
    entries of the even picks the product recommends on ``date``'s games, whether or not the
    board picks them. ``ev_picks``'s holds both platforms' picks on ``date``'s games, dealt into
    entries of one platform each. No pool has a value floor: the personas' ranks choose among
    its entries. A platform whose search failed in ``pool_load`` has no board and adds nothing
    to any pool.

    Returns:
        ``(pools, failed)``: the candidates each persona draws from, keyed by persona, and
        the platforms whose search failed.
    """
    boards, failed = pool_load(_SHARED_CONFIG)
    universe: list[LedgerCandidate] = []
    even_picks_pool: list[LedgerCandidate] = []
    ev_picks_pool: list[LedgerCandidate] = []
    for platform in (p for p in _PLATFORMS if p in boards):
        parlay_dfs, offers_df = boards[platform]
        universe.extend(_platform_candidates(parlay_dfs, offers_df, date, run_slot, platform))
        ev_picks_pool.extend(
            _ledger_cross_game.build_ev_pick_candidates(offers_df, date, run_slot, platform)
        )
        if platform == "Underdog":
            even_picks_pool = _ledger_cross_game.build_even_pick_candidates(
                offers_df, date, run_slot
            )
    pools = dict.fromkeys(_ledger_selection.PERSONAS, universe) | {
        "even_picks": even_picks_pool,
        "ev_picks": ev_picks_pool,
    }
    return pools, failed


def _committed_record(
    candidate: LedgerCandidate,
    *,
    date: datetime.date,
    run_slot: str,
    persona: str,
    replicate_id: int,
) -> dict:
    """Build one JSONL record matching ``_ledger_store``'s expected schema.

    This is the ONLY place that constructs these records — ``_ledger_store``
    itself treats them as opaque dicts.
    """
    return {
        "id": candidate.id,
        "legs": list(candidate.legs),
        "canonical_legs": list(candidate.canonical_legs),
        "legs_players": sorted(candidate.players),
        "lines": list(candidate.lines),
        "model_probs": list(candidate.model_probs),
        "book_devig": list(candidate.book_devig),
        "stake": str(candidate.stake),
        "policy_version": POLICY_VERSION,
        "git_sha": git_sha(),
        "committed_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "persona": persona,
        "run_slot": run_slot,
        "replicate_id": replicate_id,
        "game_span": candidate.game_span,
        "contest_variant": candidate.contest_variant,
        "entry_size": candidate.entry_size,
        "joint_prob": candidate.joint_prob,
        "payout_multiplier": candidate.payout_multiplier,
        "ev": candidate.ev,
        "date": date.isoformat(),
        "platform": candidate.platform,
        "pair_modifier": candidate.pair_modifier,
    }


def _resize_kelly_growth(
    drawn: list[LedgerCandidate], date: datetime.date, replicate_id: int
) -> list[LedgerCandidate]:
    """Size ``drawn`` by one ``joint_kelly_portfolio`` solve on the day's remaining Kelly fraction.

    The draw already de-overlapped the candidates. A candidate the solve zeroes out or omits is
    dropped -- expected for this persona, not a bug to work around.
    """
    remaining_fraction = _ledger_selection.remaining_kelly_fraction(date, replicate_id)
    if remaining_fraction <= 0.0:
        return []

    kelly_candidates = [
        KellyCandidate(
            bet_id=c.id, win_prob=c.joint_prob, payout_multiplier=Decimal(repr(c.payout_multiplier))
        )
        for c in drawn
    ]
    stakes = joint_kelly_portfolio(
        _ledger_selection.BANKROLL_PER_REPLICATE, kelly_candidates, fraction=remaining_fraction
    )
    return [dataclasses.replace(c, stake=stakes[c.id]) for c in drawn if c.id in stakes]


def run_commit(date: datetime.date, run_slot: str) -> tuple[int, list[str]]:
    """Build the pools, draw each persona's entries on every replicate, and append them.

    A replicate that already holds a record from ``run_slot`` has drawn in it
    and is left alone, so a re-run of the slot adds nothing to it.

    Returns:
        ``(appended, failed)``: the count of newly-appended records (0 on an empty candidate
        universe or when a re-run finds nothing new to commit), and the platforms whose
        search failed while ``build_candidate_universe`` built the boards.

    Raises:
        ValueError: If ``run_slot`` is not one of ``_ledger_selection.RUN_SLOTS``.
    """
    if run_slot not in _ledger_selection.RUN_SLOTS:
        msg = f"run_slot must be one of {_ledger_selection.RUN_SLOTS}, got {run_slot!r}"
        raise ValueError(msg)

    pools, failed = build_candidate_universe(date, run_slot)
    if not any(pools.values()):
        _logger.info(
            "empty candidate universe for %s %s -- recording as an empty decision, not a failure",
            date.isoformat(),
            run_slot,
        )
        return 0, failed

    rngs = _ledger_selection.replicate_rngs(date, run_slot)
    already_drew = _ledger_store.committed_replicates(date, run_slot)
    total = 0
    for replicate_id, rng in enumerate(rngs):
        if replicate_id in already_drew:
            continue
        records: list[dict] = []
        for persona in _ledger_selection.PERSONAS:
            remaining, seen = _ledger_selection.remaining_budget_and_seen_players(
                date, persona, replicate_id
            )
            if remaining <= 0:
                continue
            drawn = _ledger_selection.draw_entries(
                pools[persona], _ledger_selection.PERSONA_SCORERS[persona], seen, remaining, rng
            )
            if not drawn:
                continue
            if persona == "kelly_growth":
                drawn = _resize_kelly_growth(drawn, date, replicate_id)
            records.extend(
                _committed_record(
                    c, date=date, run_slot=run_slot, persona=persona, replicate_id=replicate_id
                )
                for c in drawn
            )
        total += _ledger_store.append_entries(date, records)
    return total, failed


def due_slot(now: datetime.datetime) -> str | None:
    """The slot to commit at ``now``, local time, or None when neither is due.

    The afternoon is due from ``LEDGER_AFTERNOON_HOUR`` until today holds an afternoon record.
    Before that hour the morning is due once the board run has written its pool today, until
    today holds a morning record; a morning not drawn by then is missed, never drawn after
    the afternoon.
    """
    drawn = {record["run_slot"] for record in _ledger_store.read_records(now.date())}
    if now.hour >= LEDGER_AFTERNOON_HOUR:
        return None if "afternoon" in drawn else "afternoon"
    try:
        written = datetime.datetime.fromtimestamp(LEDGER_POOL_PATH.stat().st_mtime)
    except FileNotFoundError:
        # No board run has written a pool on this box yet.
        return None
    return "morning" if written.date() == now.date() and "morning" not in drawn else None


def commit_slot(run_slot: str) -> None:
    """Commit today's ``run_slot`` off the board run's pool.

    Raises:
        RuntimeError: If the pool is older than ``LEDGER_POOL_MAX_AGE``, before anything is
            drawn; or, once the other platforms' entries are committed, if a platform's search
            failed, so the job alerts without costing them.
    """
    age = datetime.timedelta(seconds=round(time.time() - LEDGER_POOL_PATH.stat().st_mtime))
    if age > LEDGER_POOL_MAX_AGE:
        msg = f"the board run's pool is {age} old, past {LEDGER_POOL_MAX_AGE}: no {run_slot} draw"
        raise RuntimeError(msg)
    today = datetime.date.today()
    appended, failed = run_commit(today, run_slot)
    click.echo(
        f"committed {appended} new {run_slot} entries -> {_ledger_store.entries_path(today)}"
    )
    if failed:
        msg = f"{', '.join(failed)} failed this {run_slot} slot (logged above); the rest committed"
        raise RuntimeError(msg)


ledger_commit = click.command(
    "ledger-commit",
    params=[
        click.Option(["--run-slot"], type=click.Choice(_ledger_selection.RUN_SLOTS), required=True)
    ],
    help="Twice-daily ledger commit: build each persona's pool, draw its entries, stake and "
    "append them.\n\nCommits today's slot by hand; confer commits each when it is due.",
)(commit_slot)


if __name__ == "__main__":
    ledger_commit()
