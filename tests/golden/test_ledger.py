"""Pin the twice-daily commit orchestrator of ``strategies.ledger``:
idempotency across repeat calls, the committed-record schema, invalid
run_slot handling, empty-universe no-op, Kelly-growth resizing, the
``even_picks`` and ``ev_picks`` personas' own pools and places in the draw order,
and the slot confer commits when (``due_slot``, ``commit_slot``).

Every test monkeypatches ``build_candidate_universe`` to small, fixed
synthetic ``LedgerCandidate`` pools and redirects ``_ledger_store.entries_path``
into ``tmp_path`` -- this repo runs pytest-xdist with ``-n auto``, so a test
touching the real ``data/ledger/`` path would race across parallel workers.
No test hits the network or runs a real scrape.
"""

from __future__ import annotations

import dataclasses
import datetime
import os
from decimal import Decimal

import pytest

from sportstradamus.strategies import _ledger_selection, _ledger_store, ledger
from sportstradamus.strategies._ledger_selection import LedgerCandidate, from_recommended_entry
from sportstradamus.strategies.underdog_pickem import RecommendedEntry

DATE = datetime.date(2026, 7, 12)


def _redirect_store(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        _ledger_store,
        "entries_path",
        lambda date: tmp_path / f"{date.isoformat()}.jsonl",
    )


def _canonical_leg(player: str, platform: str = "Underdog", boost: float = 1.0) -> dict:
    return {
        "player": player,
        "team": "",
        "market": "",
        "stat": "PTS",
        "bet": "Over",
        "line": 4.5,
        "league": "NBA",
        "game": "",
        "date": "2026-07-12",
        "platform": platform,
        "win_prob": 0.6,
        "boost": boost,
        "push_prob": 0.0,
        "kelly": 0.0,
    }


def _candidate(
    cand_id: str,
    players: frozenset[str],
    *,
    contest_variant: str = "power",
    entry_size: int = 2,
    joint_prob: float = 0.5,
    ev: float = 0.1,
    stake: Decimal = Decimal("10"),
    platform: str = "Underdog",
) -> LedgerCandidate:
    return LedgerCandidate(
        id=cand_id,
        contest_variant=contest_variant,
        entry_size=entry_size,
        legs=tuple(f"{p} Over 4.5 rebounds - 60.0%, 1.6x" for p in players),
        canonical_legs=tuple(_canonical_leg(p, platform=platform) for p in players),
        players=players,
        game_span=1,
        joint_prob=joint_prob,
        payout_multiplier=3.0,
        ev=ev,
        stake=stake,
        platform=platform,
        lines=tuple(4.5 for _ in players),
        model_probs=tuple(0.6 for _ in players),
        book_devig=tuple(0.55 for _ in players),
    )


def _small_universe() -> list[LedgerCandidate]:
    return [
        _candidate("cand-1", frozenset({"Player A", "Player B"})),
        _candidate("cand-2", frozenset({"Player C", "Player D"}), joint_prob=0.4, ev=0.2),
        _candidate("cand-3", frozenset({"Player E", "Player F"}), joint_prob=0.45, ev=0.15),
        _candidate("cand-4", frozenset({"Player G", "Player H"}), joint_prob=0.35, ev=0.3),
    ]


def _patch_universe(
    monkeypatch,
    universe: list[LedgerCandidate],
    own_pools: dict[str, list[LedgerCandidate]] | None = None,
    failed: tuple[str, ...] = (),
) -> None:
    """Fake ``build_candidate_universe``: every persona shares ``universe`` but
    ``even_picks`` and ``ev_picks``, which draw from ``own_pools`` (empty unless given), and
    ``failed`` names what failed to load."""
    pools = dict.fromkeys(_ledger_selection.PERSONAS, universe)
    pools |= {"even_picks": [], "ev_picks": []} | (own_pools or {})
    monkeypatch.setattr(
        ledger, "build_candidate_universe", lambda date, run_slot: (pools, list(failed))
    )


# --- from_recommended_entry platform threading ----------------------------------


def test_from_recommended_entry_preserves_sleeper_platform() -> None:
    entry = RecommendedEntry(
        id="entry-1",
        contest_variant="power",
        entry_size=2,
        legs=("Player A Over 4.5 rebounds - 60.0%, 1.6x",),
        joint_prob=0.5,
        payout_multiplier=3.0,
        ev=0.1,
        recommended_stake=Decimal("10"),
        canonical_legs=(_canonical_leg("Player A", platform="Sleeper"),),
        platform="Sleeper",
    )

    result = from_recommended_entry(entry)

    assert result.platform == "Sleeper"


def test_from_recommended_entry_defaults_to_underdog_platform() -> None:
    entry = RecommendedEntry(
        id="entry-2",
        contest_variant="power",
        entry_size=2,
        legs=("Player A Over 4.5 rebounds - 60.0%, 1.6x",),
        joint_prob=0.5,
        payout_multiplier=3.0,
        ev=0.1,
        recommended_stake=Decimal("10"),
        canonical_legs=(_canonical_leg("Player A"),),
    )

    result = from_recommended_entry(entry)

    assert result.platform == "Underdog"


# --- acceptance criterion: repeat run_commit is idempotent ---------------------


def test_run_commit_repeat_call_appends_nothing_new(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, _small_universe())

    first, _ = ledger.run_commit(DATE, "morning")
    second, _ = ledger.run_commit(DATE, "morning")

    assert first > 0
    assert second == 0


def test_every_copy_keeps_the_candidates_it_drew(monkeypatch, tmp_path) -> None:
    """Copies draw from one pool, so many draw the same candidate, and each keeps its own.
    Up to policy_v3 the store kept an id once per day and the later copies lost theirs."""
    draws = _morning_draws(monkeypatch, tmp_path, _ledger_selection.PERSONAS)

    drawn = sorted(
        (cand_id, persona, replicate_id)
        for replicate_id, by_persona in enumerate(draws)
        for persona, cand_ids in by_persona.items()
        for cand_id in cand_ids
    )
    assert sorted(map(_ledger_store.entry_key, _ledger_store.read_records(DATE))) == drawn
    assert len({cand_id for cand_id, _, _ in drawn}) < len(drawn)


def test_afternoon_run_adds_to_the_day_and_no_copy_holds_a_candidate_twice(
    monkeypatch, tmp_path
) -> None:
    """The afternoon pool holds the morning's candidates again. A copy may draw one it
    already holds and does not get it twice; a re-run of the afternoon adds nothing."""
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, _small_universe())

    morning, _ = ledger.run_commit(DATE, "morning")
    afternoon, _ = ledger.run_commit(DATE, "afternoon")

    records = _ledger_store.read_records(DATE)
    assert afternoon > 0
    assert len(records) == morning + afternoon
    assert len({_ledger_store.entry_key(rec) for rec in records}) == len(records)
    assert ledger.run_commit(DATE, "afternoon") == (0, [])


# --- _committed_record schema ---------------------------------------------------


def test_committed_record_has_full_schema_with_correct_types(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    candidate = _candidate("cand-schema", frozenset({"Player A", "Player B"}))

    record = ledger._committed_record(
        candidate, date=DATE, run_slot="morning", persona="safe", replicate_id=3
    )

    required_fields = {
        "id",
        "legs",
        "canonical_legs",
        "legs_players",
        "lines",
        "model_probs",
        "book_devig",
        "stake",
        "policy_version",
        "git_sha",
        "committed_at",
        "persona",
        "run_slot",
        "replicate_id",
        "game_span",
        "contest_variant",
        "entry_size",
        "joint_prob",
        "payout_multiplier",
        "ev",
        "date",
        "platform",
        "pair_modifier",
    }
    assert required_fields.issubset(record.keys())

    assert Decimal(record["stake"])  # round-trips without raising
    assert record["replicate_id"] in range(40)
    assert record["persona"] in _ledger_selection.PERSONAS
    assert record["run_slot"] in {"morning", "afternoon"}
    assert record["policy_version"] == ledger.POLICY_VERSION
    assert record["date"] == DATE.isoformat()
    assert record["legs_players"] == sorted(candidate.players)
    assert record["platform"] in {"Underdog", "Sleeper"}


def test_committed_record_includes_platform_field(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    candidate = _candidate("cand-sleeper", frozenset({"Player A", "Player B"}), platform="Sleeper")

    record = ledger._committed_record(
        candidate, date=DATE, run_slot="morning", persona="safe", replicate_id=3
    )

    assert record["platform"] == "Sleeper"


def test_committed_record_defaults_to_underdog_when_candidate_platform_unset(
    monkeypatch, tmp_path
) -> None:
    _redirect_store(monkeypatch, tmp_path)
    candidate = _candidate("cand-default", frozenset({"Player A", "Player B"}))

    record = ledger._committed_record(
        candidate, date=DATE, run_slot="morning", persona="safe", replicate_id=3
    )

    assert record["platform"] == "Underdog"


# --- invalid run_slot ------------------------------------------------------------


def test_run_commit_raises_value_error_for_invalid_run_slot(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, _small_universe())

    try:
        ledger.run_commit(DATE, "midday")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid run_slot")


# --- empty candidate universe ----------------------------------------------------


def test_run_commit_empty_universe_returns_zero_without_raising(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, [])

    assert ledger.run_commit(DATE, "morning") == (0, [])


def test_run_commit_hands_back_what_failed_to_load_whether_or_not_it_drew(
    monkeypatch, tmp_path
) -> None:
    """The CLI fails the job on what failed, after the commit: run_commit commits what
    loaded and hands the failures back, and on an empty universe too."""
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, _small_universe(), failed=("Sleeper",))

    appended, failed = ledger.run_commit(DATE, "morning")

    assert appended > 0
    assert failed == ["Sleeper"]
    _patch_universe(monkeypatch, [], failed=("Underdog", "Sleeper"))
    assert ledger.run_commit(DATE, "afternoon") == (0, ["Underdog", "Sleeper"])


# --- _resize_kelly_growth ----------------------------------------------------------


def test_resize_kelly_growth_drops_candidate_zeroed_by_solver(monkeypatch) -> None:
    drawn = [
        _candidate("keep-1", frozenset({"Player A"})),
        _candidate("drop-1", frozenset({"Player B"})),
    ]
    monkeypatch.setattr(
        ledger._ledger_selection, "remaining_kelly_fraction", lambda date, replicate_id: 0.25
    )
    monkeypatch.setattr(
        ledger,
        "joint_kelly_portfolio",
        lambda bankroll, candidates, fraction: {"keep-1": Decimal("12.34")},
    )

    result = ledger._resize_kelly_growth(drawn, DATE, 0)

    assert [c.id for c in result] == ["keep-1"]
    assert result[0].stake == Decimal("12.34")


def test_resize_kelly_growth_returns_empty_without_calling_solver_when_fraction_zero(
    monkeypatch,
) -> None:
    drawn = [_candidate("cand-1", frozenset({"Player A"}))]
    monkeypatch.setattr(
        ledger._ledger_selection, "remaining_kelly_fraction", lambda date, replicate_id: 0.0
    )

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("joint_kelly_portfolio must not be called when fraction is 0")

    monkeypatch.setattr(ledger, "joint_kelly_portfolio", _fail_if_called)

    assert ledger._resize_kelly_growth(drawn, DATE, 0) == []


# --- what settlement needs travels on the record ---------------------------------


def test_committed_record_carries_pair_modifier_and_each_legs_raw_multiplier() -> None:
    candidate = dataclasses.replace(
        _candidate("cand-priced", frozenset({"Player A", "Player B"})),
        canonical_legs=(
            _canonical_leg("Player A", boost=0.87),
            _canonical_leg("Player B", boost=1.16),
        ),
        pair_modifier=0.9,
    )

    record = ledger._committed_record(
        candidate, date=DATE, run_slot="morning", persona="safe", replicate_id=0
    )

    assert record["pair_modifier"] == 0.9
    assert [leg["boost"] for leg in record["canonical_legs"]] == [0.87, 1.16]


def test_a_same_game_entry_is_staked_flat_though_pickem_stakes_it_nothing() -> None:
    entry = RecommendedEntry(
        id="entry-4",
        contest_variant="power",
        entry_size=2,
        legs=("Player A Over 4.5 rebounds - 60.0%, 1.6x",),
        joint_prob=0.25,
        payout_multiplier=3.5,
        ev=-0.125,
        recommended_stake=Decimal("0"),
        canonical_legs=(_canonical_leg("Player A"),),
    )

    assert from_recommended_entry(entry).stake == _ledger_selection.FLAT_STAKE == Decimal("25.00")


def test_from_recommended_entry_carries_pair_modifier() -> None:
    entry = RecommendedEntry(
        id="entry-3",
        contest_variant="power",
        entry_size=2,
        legs=("Player A Over 4.5 rebounds - 60.0%, 1.6x",),
        joint_prob=0.5,
        payout_multiplier=3.0,
        ev=0.1,
        recommended_stake=Decimal("10"),
        canonical_legs=(_canonical_leg("Player A"),),
        pair_modifier=0.9,
    )

    assert from_recommended_entry(entry).pair_modifier == 0.9


# --- even_picks and ev_picks: their own pools, last in the draw order --------------

_EXISTING_PERSONAS = ("safe", "high_ev", "kelly_growth", "even_picks")


def _own_pool(prefix: str) -> list[LedgerCandidate]:
    return [
        _candidate(
            f"{prefix}-{i}",
            frozenset({f"{prefix} {i}A", f"{prefix} {i}B"}),
            joint_prob=0.30 + i * 0.02,
            ev=0.10 + i * 0.05,
        )
        for i in range(4)
    ]


def _morning_draws(monkeypatch, store_dir, personas: tuple[str, ...]) -> list[dict[str, list[str]]]:
    """Run one fresh morning commit under ``personas``: per replicate, the ids each drew."""
    monkeypatch.setattr(_ledger_selection, "PERSONAS", personas)
    _redirect_store(monkeypatch, store_dir)
    universe = _small_universe()
    # Each own pool shares two candidates with the universe, as the real pools can.
    own_pools = {
        "even_picks": universe[:2] + _own_pool("even"),
        "ev_picks": universe[2:] + _own_pool("ev"),
    }
    _patch_universe(monkeypatch, universe, own_pools)
    monkeypatch.setattr(
        ledger,
        "joint_kelly_portfolio",
        lambda bankroll, candidates, fraction: {c.bet_id: Decimal("10") for c in candidates},
    )
    draws: list[list[str]] = []
    real_draw = _ledger_selection.draw_entries

    def _spy(candidates, score_fn, seen, budget, rng):
        drawn = real_draw(candidates, score_fn, seen, budget, rng)
        draws.append([c.id for c in drawn])
        return drawn

    monkeypatch.setattr(_ledger_selection, "draw_entries", _spy)
    ledger.run_commit(DATE, "morning")
    monkeypatch.setattr(_ledger_selection, "draw_entries", real_draw)
    # run_commit draws persona by persona within a replicate, replicate by replicate.
    return [
        dict(zip(personas, draws[start : start + len(personas)], strict=True))
        for start in range(0, len(draws), len(personas))
    ]


def test_existing_personas_draw_the_same_with_ev_picks_appended(monkeypatch, tmp_path) -> None:
    live_order = _ledger_selection.PERSONAS
    assert live_order[:-1] == _EXISTING_PERSONAS
    assert live_order[-1] == "ev_picks"

    before = _morning_draws(monkeypatch, tmp_path / "four", _EXISTING_PERSONAS)
    after = _morning_draws(monkeypatch, tmp_path / "five", live_order)

    assert len(before) == len(after) == _ledger_selection.LEDGER_REPLICATES
    for four, five in zip(before, after, strict=True):
        assert {persona: five[persona] for persona in _EXISTING_PERSONAS} == four
    assert any(five["ev_picks"] for five in after), "ev_picks never drew: nothing was pinned"
    assert any(four["even_picks"] for four in before)


def test_even_picks_and_ev_picks_commit_only_from_their_own_pools(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    own_pools = {"even_picks": _own_pool("even"), "ev_picks": _own_pool("ev")}
    _patch_universe(monkeypatch, _small_universe(), own_pools)

    ledger.run_commit(DATE, "morning")

    committed: dict[str, set[str]] = {}
    for record in _ledger_store.read_records(DATE):
        persona = record["persona"] if record["persona"] in own_pools else "others"
        committed.setdefault(persona, set()).add(record["id"])
    for persona, pool in own_pools.items():
        assert committed[persona]
        assert committed[persona] <= {c.id for c in pool}
    assert committed["others"]
    assert not committed["others"] & {c.id for pool in own_pools.values() for c in pool}


# --- due_slot and commit_slot: the slot confer commits, and when ---------------------

_TODAY = datetime.date(2026, 12, 10)


def _at(hour: int, minute: int = 5, day: datetime.date = _TODAY) -> datetime.datetime:
    return datetime.datetime.combine(day, datetime.time(hour, minute))


def _pool_written(monkeypatch, tmp_path, at: datetime.datetime | None) -> None:
    """Point the ledger at a pool the board run wrote at ``at``, local time, or at none."""
    path = tmp_path / "ledger_pool.parquet"
    monkeypatch.setattr(ledger, "LEDGER_POOL_PATH", path)
    if at is not None:
        path.touch()
        os.utime(path, (at.timestamp(), at.timestamp()))


def _drawn(monkeypatch, tmp_path, *slots: str) -> None:
    """Today's ledger holds a record from each of ``slots``."""
    _redirect_store(monkeypatch, tmp_path)
    records = [
        {"id": slot, "persona": "safe", "replicate_id": 0, "run_slot": slot} for slot in slots
    ]
    _ledger_store.append_entries(_TODAY, records)


def test_the_morning_is_due_once_the_board_run_has_written_its_pool_today(
    monkeypatch, tmp_path
) -> None:
    _drawn(monkeypatch, tmp_path)
    _pool_written(monkeypatch, tmp_path, _at(20, 40, _TODAY - datetime.timedelta(days=1)))
    assert ledger.due_slot(_at(8)) is None

    _pool_written(monkeypatch, tmp_path, _at(10, 40))
    assert ledger.due_slot(_at(11)) == "morning"


def test_no_morning_is_due_before_a_board_run_has_written_a_pool(monkeypatch, tmp_path) -> None:
    _drawn(monkeypatch, tmp_path)
    _pool_written(monkeypatch, tmp_path, None)

    assert ledger.due_slot(_at(11)) is None


def test_the_afternoon_is_due_from_its_hour_and_wins_over_a_morning_still_due(
    monkeypatch, tmp_path
) -> None:
    _drawn(monkeypatch, tmp_path)
    _pool_written(monkeypatch, tmp_path, _at(16, 40))

    assert ledger.due_slot(_at(ledger.LEDGER_AFTERNOON_HOUR - 1, 59)) == "morning"
    assert ledger.due_slot(_at(ledger.LEDGER_AFTERNOON_HOUR)) == "afternoon"


def test_a_morning_not_drawn_by_the_afternoon_is_missed(monkeypatch, tmp_path) -> None:
    _pool_written(monkeypatch, tmp_path, _at(16, 40))
    _drawn(monkeypatch, tmp_path, "afternoon")

    assert ledger.due_slot(_at(18)) is None


def test_a_slot_today_holds_a_record_from_is_not_due_again(monkeypatch, tmp_path) -> None:
    _pool_written(monkeypatch, tmp_path, _at(10, 40))
    _drawn(monkeypatch, tmp_path, "morning")
    assert ledger.due_slot(_at(14)) is None

    _drawn(monkeypatch, tmp_path, "afternoon")
    assert ledger.due_slot(_at(20)) is None


def test_commit_slot_draws_nothing_off_a_pool_two_board_runs_old(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, _small_universe())
    stale = datetime.datetime.now() - ledger.LEDGER_POOL_MAX_AGE - datetime.timedelta(minutes=1)
    _pool_written(monkeypatch, tmp_path, stale)

    with pytest.raises(RuntimeError, match="old"):
        ledger.commit_slot("morning")

    assert _ledger_store.read_records(datetime.date.today()) == []


def test_commit_slot_commits_todays_slot_off_a_fresh_pool(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, _small_universe())
    _pool_written(monkeypatch, tmp_path, datetime.datetime.now() - datetime.timedelta(minutes=45))

    ledger.commit_slot("morning")

    records = _ledger_store.read_records(datetime.date.today())
    assert records
    assert {record["run_slot"] for record in records} == {"morning"}


def test_commit_slot_commits_the_platform_that_loaded_then_names_the_one_that_failed(
    monkeypatch, tmp_path
) -> None:
    """The job alerts on a failed platform without costing the other its entries."""
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, _small_universe(), failed=("Sleeper",))
    _pool_written(monkeypatch, tmp_path, datetime.datetime.now())

    with pytest.raises(RuntimeError, match="Sleeper"):
        ledger.commit_slot("afternoon")

    assert _ledger_store.read_records(datetime.date.today())
