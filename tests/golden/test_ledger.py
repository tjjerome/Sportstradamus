"""The simulated-bettor ledger's commit side (``strategies.ledger`` and its helpers).

The committed record's schema, the slot confer commits when, persona ranking and the
replicate RNG, the JSONL store's per-copy idempotency, the ledger pool's parquet round
trip, the cross-game and dealt pools, and ``pool_load``'s per-platform failure handling
(docs/handoffs/sim-bettor-ledger.md §10). ``tests/integration/test_ledger_fake_mode.py``
runs the whole commit through the CLI. Every test redirects the store into ``tmp_path``:
pytest-xdist would race on the real ``data/ledger/``.
"""

from __future__ import annotations

import datetime
import os
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from sportstradamus.blend.ev_stamp import EV_STAMP_COLS
from sportstradamus.books import PLATFORMS
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.helpers import io as helpers_io
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.strategies import _ledger_cross_game as xg
from sportstradamus.strategies import _ledger_selection, _ledger_store, ledger, underdog_pickem
from sportstradamus.strategies import _ledger_selection as sel
from sportstradamus.strategies._ledger_selection import (
    FLAT_STAKE,
    LedgerCandidate,
    from_recommended_entry,
)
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


def test_no_morning_is_due_before_a_board_run_has_written_a_pool(monkeypatch, tmp_path) -> None:
    _drawn(monkeypatch, tmp_path)
    _pool_written(monkeypatch, tmp_path, None)

    assert ledger.due_slot(_at(11)) is None


def test_run_commit_raises_value_error_for_invalid_run_slot(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, _small_universe())

    try:
        ledger.run_commit(DATE, "midday")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid run_slot")


def test_run_commit_empty_universe_returns_zero_without_raising(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    _patch_universe(monkeypatch, [])

    assert ledger.run_commit(DATE, "morning") == (0, [])


def test_draw_entries_never_exceeds_budget() -> None:
    candidates = [_candidate(f"c{i}", frozenset({f"Player{i}"})) for i in range(20)]
    rng = np.random.default_rng(0)

    chosen = sel.draw_entries(candidates, sel.PERSONA_SCORERS["safe"], [], budget=5, rng=rng)

    assert len(chosen) <= 5


def _recommended_entry(cand_id: str, player: str, platform: str) -> RecommendedEntry:
    return RecommendedEntry(
        id=cand_id,
        contest_variant="power",
        entry_size=2,
        legs=(f"{player} Over 4.5 rebounds - 60.0%, 1.6x",),
        joint_prob=0.5,
        payout_multiplier=3.0,
        ev=0.1,
        recommended_stake=Decimal("10"),
        canonical_legs=(_canonical_leg(player, platform=platform),),
        platform=platform,
    )


def _no_offers() -> pd.DataFrame:
    """A board with no offers, carrying the columns the ledger's builders read."""
    return pd.DataFrame(columns=["Boost", "Win Prob", "Fit Prob", "Pick", "Date", "Market Level"])


def test_build_candidate_universe_combines_both_platforms(monkeypatch) -> None:
    def _fake_pool_load(config):
        return dict.fromkeys(PLATFORMS, ({}, _no_offers())), []

    def _fake_construct_entries(config, *, parlay_dfs, platform):
        prefix = "ud" if platform == "Underdog" else "sl"
        return [_recommended_entry(f"{prefix}-same-1", f"{prefix.upper()} Same Player", platform)]

    def _fake_cross_game(offers_df, date, run_slot, *, platform):
        prefix = "ud" if platform == "Underdog" else "sl"
        return [
            _candidate(
                f"{prefix}-cross-1",
                frozenset({f"{prefix.upper()} Cross Player"}),
                platform=platform,
                joint_prob=0.5,
            )
        ]

    monkeypatch.setattr(ledger, "pool_load", _fake_pool_load)
    monkeypatch.setattr(ledger, "construct_entries", _fake_construct_entries)
    monkeypatch.setattr(ledger._ledger_cross_game, "build_cross_game_candidates", _fake_cross_game)

    pools, _ = ledger.build_candidate_universe(DATE, "morning")

    universe = pools["safe"]
    assert pools["high_ev"] is universe
    assert pools["kelly_growth"] is universe
    assert len(universe) == 4
    by_id = {c.id: c for c in universe}
    assert set(by_id) == {"ud-same-1", "ud-cross-1", "sl-same-1", "sl-cross-1"}
    for cand_id, candidate in by_id.items():
        expected_platform = "Underdog" if cand_id.startswith("ud-") else "Sleeper"
        assert candidate.platform == expected_platform


def _same_game_parlay(players: tuple[str, str], boosts: tuple[float, float], platform: str) -> dict:
    return {
        "League": "NBA",
        "Game": "BOS/LAL",
        "Bet Size": 2,
        "Boost": 3.5 * boosts[0] * boosts[1],
        "Boost Pairs": (1.0,),
        "EV": 0.95,
        "Model EV": 1.3,
        "legs": [
            _canonical_leg(player, platform=platform) | {"boost": boost}
            for player, boost in zip(players, boosts, strict=True)
        ],
    }


def _one_entry_a_platform(monkeypatch, evs: dict[str, float]) -> None:
    """Fake ``pool_load``: each platform's board is one same-game entry valued at its ``evs``
    figure, and no offer."""

    def _pool_load(config):
        boards = {}
        for platform in PLATFORMS:
            parlay = _same_game_parlay((f"{platform} A", f"{platform} B"), (1.0, 1.0), platform)
            parlays = pd.DataFrame([parlay | {"EV": evs[platform]}])
            boards[platform] = {"power": parlays, "flex": pd.DataFrame()}, _no_offers()
        return boards, []

    monkeypatch.setattr(ledger, "pool_load", _pool_load)


def test_personas_commit_the_flat_stake_while_kelly_growth_waits_for_a_value_above_one(
    monkeypatch, tmp_path
) -> None:
    """Every entry on the board is worth less than its stake. Kelly stakes nothing on such
    an entry, so kelly_growth commits nothing; the other personas commit each entry at the
    flat stake, and a silent persona or an empty pool is no error."""
    _redirect_store(monkeypatch, tmp_path)
    _one_entry_a_platform(monkeypatch, {"Underdog": 0.95, "Sleeper": 0.90})

    appended, _ = ledger.run_commit(DATE, "morning")

    assert appended > 0
    records = ledger._ledger_store.read_records(DATE)
    assert {rec["persona"] for rec in records} == {"safe", "high_ev"}
    assert {rec["stake"] for rec in records} == {str(_ledger_selection.FLAT_STAKE)}


def test_replicate_rngs_reproducible_across_separate_calls() -> None:
    first = sel.replicate_rngs(DATE, "morning")
    second = sel.replicate_rngs(DATE, "morning")

    assert len(first) == sel.LEDGER_REPLICATES
    assert len(second) == sel.LEDGER_REPLICATES
    for rng_a, rng_b in zip(first, second, strict=True):
        draws_a = rng_a.random(5)
        draws_b = rng_b.random(5)
        assert np.array_equal(draws_a, draws_b)


def test_ev_picks_draws_last_on_the_shared_stream() -> None:
    """Every persona of a replicate consumes one random stream in this order, so a
    persona placed anywhere but last would move the draws of those after it."""
    assert sel.PERSONAS == ("safe", "high_ev", "kelly_growth", "even_picks", "ev_picks")
    assert set(sel.PERSONA_SCORERS) == set(sel.PERSONAS)


def test_safe_ranks_by_hit_chance_and_every_other_persona_by_fitted_value() -> None:
    """With no entry worth its stake, EV per dollar times the hit chance ranked the likely
    entry below the long shot worth less; every persona but safe now ranks by the value
    itself, as pick'em ranks its entries."""
    candidates = [
        _candidate("likely", frozenset({"A"}), joint_prob=0.50, ev=-0.05),
        _candidate("best", frozenset({"B"}), joint_prob=0.05, ev=-0.02),
        _candidate("long_shot", frozenset({"C"}), joint_prob=0.10, ev=-0.20),
    ]

    ranks = {
        persona: sel._percentile_scores(candidates, sel.PERSONA_SCORERS[persona]).tolist()
        for persona in sel.PERSONAS
    }

    assert ranks.pop("safe") == [1.0, 0.0, 0.5]
    assert all(rank == [0.5, 1.0, 0.0] for rank in ranks.values())


def _store_record(
    rec_id: str,
    run_slot: str = "morning",
    persona: str = "safe",
    replicate_id: int = 0,
) -> dict:
    return {
        "id": rec_id,
        "legs": ["Player A Over 20.5 PTS"],
        "legs_players": ["Player A"],
        "lines": [20.5],
        "model_probs": [0.55],
        "book_devig": [0.52],
        "stake": "12.34",
        "policy_version": "policy_v1",
        "git_sha": "deadbeef",
        "committed_at": "2026-07-12T12:00:00Z",
        "persona": persona,
        "run_slot": run_slot,
        "replicate_id": replicate_id,
        "game_span": 1,
        "contest_variant": "power",
        "entry_size": 2,
        "joint_prob": 0.3,
        "payout_multiplier": 3.0,
        "ev": 0.1,
        "date": DATE.isoformat(),
    }


def test_copies_that_draw_the_same_candidate_each_keep_it(monkeypatch, tmp_path) -> None:
    """A candidate's id is the same whoever draws it. Up to policy_v3 the store kept an id
    once per day, so a copy lost every candidate an earlier copy had drawn."""
    _redirect_store(monkeypatch, tmp_path)
    _ledger_store.append_entries(DATE, [_store_record("shared", persona="safe", replicate_id=0)])

    written = _ledger_store.append_entries(
        DATE,
        [
            _store_record("shared", persona="safe", replicate_id=1),
            _store_record("shared", persona="high_ev", replicate_id=0),
        ],
    )

    assert written == 2
    assert sorted(_ledger_store.entry_key(rec) for rec in _ledger_store.read_records(DATE)) == [
        ("shared", "high_ev", 0),
        ("shared", "safe", 0),
        ("shared", "safe", 1),
    ]


def test_copy_cannot_hold_a_candidate_twice_in_a_day(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    morning = _store_record("shared", run_slot="morning", persona="safe", replicate_id=0)
    afternoon = _store_record("shared", run_slot="afternoon", persona="safe", replicate_id=0)

    assert _ledger_store.append_entries(DATE, [morning, dict(morning)]) == 1
    assert _ledger_store.append_entries(DATE, [afternoon]) == 0
    assert _ledger_store.read_records(DATE) == [morning]


def _scored_record(**values) -> dict:
    """One scored record with every column the scoring hands the search, typed as it leaves them."""
    record = dict.fromkeys([*SCORED_RECORD_COLS, *EV_STAMP_COLS], 0.5)
    record |= {
        "League": "NBA",
        "Date": "2026-12-10",
        "Commence": "2026-12-11T00:30:00Z",
        "Team": "BOS",
        "Opponent": "LAL",
        "Home": True,
        "Player": "Jayson Tatum",
        "Market": "Points",
        "Market Level": "player",
        "Line": 27.5,
        "Bet": "Over",
        "Player position": 3,
        "Dist": "SkewNormal",
        "Model Version": "20261124.none.f8bb8d74",
        "Model PIT Recal": None,
        "Skew Cal": 1.2,
        "Quote Source": "odds_api",
        "Quote Authenticity": "authentic",
        "Quote Observed At": pd.Timestamp("2026-12-10 14:05:50.541181"),
        "Book Count": 3,
        "Book Class": "A",
        "Book Observed At": pd.Timestamp("2026-12-10 14:05:50.541181"),
        "Sim Prob": np.nan,
        "Sim Mean": np.nan,
        "Pick": True,
    }
    return record | values


_UNQUOTED = {
    "Quote Source": None,
    "Quote Authenticity": None,
    "Quote Books": np.nan,
    "Quote Line": np.nan,
    "Quote Observed At": pd.NaT,
    "Book Prob": np.nan,
    "Book Mean": np.nan,
    "Book Count": 0,
    "Book Observed At": pd.NaT,
}


def _pool() -> dict[str, list[dict]]:
    """Both platforms' records: a quoted and an unquoted leg, a combo, a model with a PIT map
    and one without its skew calibration, Sleeper's blank tip-off and its unsimulated legs."""
    return {
        "Underdog": [
            _scored_record(),
            _scored_record(
                Player="Jaylen Brown",
                Home=False,
                Pick=False,
                **{"Player position": -1, "Model PIT Recal": '{"kind": "isotonic_pit"}'},
                **_UNQUOTED,
            ),
            _scored_record(Player="Jayson Tatum + Jaylen Brown", **{"Skew Cal": None}),
        ],
        "Sleeper": [
            _scored_record(League="NFL", Player="Josh Allen", Commence="", **_UNQUOTED),
            _scored_record(
                League="NFL", Player="James Cook", Commence="", Line=np.nan, **_UNQUOTED
            ),
        ],
    }


def test_the_pool_builds_the_frame_the_search_builds_from_the_records_written(
    monkeypatch, tmp_path
) -> None:
    """``find_correlation`` starts with ``pd.DataFrame(offers)``: the same frame, dtypes and all,
    an int ``Player position`` (it labels a slot only when it holds an int) and the dates and
    names it compares as strings among them."""
    monkeypatch.setattr(helpers_io, "LEDGER_POOL_PATH", tmp_path / "ledger_pool.parquet")
    pool = _pool()

    helpers_io.write_ledger_pool(pool)
    read = helpers_io.read_ledger_pool()

    for platform, records in pool.items():
        pd.testing.assert_frame_equal(pd.DataFrame(read[platform]), pd.DataFrame(records))
    assert type(read["Underdog"][0]["Player position"]) is int


def _offer_row(
    player: str,
    game: str,
    *,
    market: str = "Rebounds",
    league: str = "NBA",
    win_prob: float = 0.60,
    fit_prob: float | None = None,
    market_prob: float = 0.56,
    line: float = 4.5,
    boost: float = 1.0,
    push_prob: float = 0.0,
    platform: str = "Underdog",
    pick: bool = True,
) -> dict:
    team, opp = game.split("/")
    return {
        "Player": player,
        "Team": team,
        "Opponent": opp,
        "Market": market,
        "League": league,
        "Game": game,
        "Platform": platform,
        "Date": DATE.isoformat(),
        "Line": line,
        "Bet": "Over",
        "Win Prob": win_prob,
        "Fit Prob": win_prob if fit_prob is None else fit_prob,
        "Market Prob": market_prob,
        "Boost": boost,
        "Push Prob": push_prob,
        "Pick": pick,
        "Market Level": "player",
    }


def _offers_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


_BUILDERS = [
    xg.build_cross_game_candidates,
    xg.build_even_pick_candidates,
    xg.build_ev_pick_candidates,
]


_DEALERS = [xg.build_even_pick_candidates, xg.build_ev_pick_candidates]


def test_never_returns_same_game_combos() -> None:
    offers = _offers_df(
        [
            _offer_row("Player A", "BOS/MIA"),
            _offer_row("Player B", "BOS/MIA"),
            _offer_row("Player C", "LAL/DEN"),
            _offer_row("Player D", "LAL/DEN"),
        ]
    )
    candidates = xg.build_cross_game_candidates(offers, DATE, "morning")

    assert candidates
    assert all(c.game_span >= 2 for c in candidates)
    assert all(c.game_span != 1 for c in candidates)


def test_candidate_is_recorded_on_its_all_hit_payout_and_its_priced_ev() -> None:
    """Four 0.60 picks on Underdog's 4-pick Flex, one of them at 1.25x. All four hit
    13% of the time, and 13% of the bare 7.2 tier is under a dollar back, so a Kelly
    stake sized on that is nothing. The entry pays 7.2 * 1.25 = 9 when all four hit and
    is worth holding for its one-miss tier; the record kelly_growth sizes on has to see
    both."""
    offers = _offers_df(
        [
            _offer_row(f"Player {i}", f"G{i}A/G{i}B", market_prob=0.58, boost=boost)
            for i, boost in enumerate((1.0, 1.0, 1.0, 1.25))
        ]
    )

    candidates = xg.build_cross_game_candidates(offers, DATE, "morning")

    four_leg = next(c for c in candidates if c.entry_size == 4)
    assert four_leg.payout_multiplier == pytest.approx(9.0)
    assert four_leg.joint_prob * four_leg.payout_multiplier == pytest.approx(four_leg.ev + 1)
    assert four_leg.joint_prob > 0.6**4
    assert four_leg.stake == FLAT_STAKE


def test_only_recommended_even_picks_enter_the_even_pick_pool() -> None:
    """1.05 / 1.83 = 0.5738 is the weakest read recommended on an even pick. The
    discounted and the boosted pick clear the rule at their own payouts and are left
    out for the multiplier alone."""
    offers = _offers_df(
        [
            _offer_row("Even A", "BOS/MIA"),
            _offer_row("Even B", "LAL/DEN"),
            _offer_row("Weak Read", "NYK/CHI", win_prob=0.57),
            _offer_row("Discounted", "DAL/PHX", win_prob=0.70, boost=0.9),
            _offer_row("Boosted", "GSW/SAC", win_prob=0.70, boost=1.1),
        ]
    )

    candidates = xg.build_even_pick_candidates(offers, DATE, "morning")

    assert {c.players for c in candidates} == {frozenset({"Even A", "Even B"})}


@pytest.mark.slow
def test_a_pool_takes_only_legs_of_the_slate_dates_games(subtests) -> None:
    """A pick for a later game is taken on its own day, at that day's read. Taken today
    as well, it is staked on two days and stays open past the next settlement."""
    for build in _BUILDERS:
        with subtests.test(build=build):
            today = [_offer_row("Player A", "BOS/MIA"), _offer_row("Player B", "LAL/DEN")]
            pick = _offer_row("Player C", "NYK/CHI")
            tomorrow = (DATE + datetime.timedelta(days=1)).isoformat()

            later = build(_offers_df([*today, pick | {"Date": tomorrow}]), DATE, "morning")
            game_day = build(_offers_df([*today, pick]), DATE, "morning")

            assert {c.players for c in later} == {frozenset({"Player A", "Player B"})}
            assert any("Player C" in c.players for c in game_day)


def _thirty_even_picks() -> pd.DataFrame:
    """Thirty recommended even picks in thirty games, reads rising from 0.58 to 0.70."""
    return _offers_df(
        [
            _offer_row(f"Player {i:02d}", f"G{i:02d}A/G{i:02d}B", win_prob=float(read))
            for i, read in enumerate(np.linspace(0.58, 0.70, 30))
        ]
    )


def test_dealt_entries_spread_evenly_over_the_legs(monkeypatch, subtests) -> None:
    """The shared beam keeps the entries with the highest joint chance, and the strongest
    leg is in most of them. Dealt evenly, a leg is in about a fifth of thirty legs'
    six-pick entries, and no leg is left out of the pool."""
    for build in _DEALERS:
        with subtests.test(build=build):
            # A thousand entries take ten seconds to price, and the price is not what is read here.
            monkeypatch.setattr(xg, "_price_combo", lambda legs, rng, platform: 2.0)

            candidates = build(_thirty_even_picks(), DATE, "morning")

            six_pick = [c for c in candidates if c.entry_size == 6]
            assert sum("Player 29" in c.players for c in six_pick) < 0.4 * len(six_pick)
            assert len(six_pick) == xg._CROSS_GAME_BEAM_WIDTH
            assert set().union(*(c.players for c in candidates)) == {
                f"Player {i:02d}" for i in range(30)
            }


def _nhl_assists_and_points() -> list[dict]:
    return [
        _offer_row("Skater A", "BOS/TOR", market="Assists", league="NHL"),
        _offer_row("Skater B", "NYR/MTL", market="Points", league="NHL"),
    ]


def test_nhl_leg_carries_the_gamelogs_stat_not_the_platform_maps(subtests) -> None:
    """``stat_map`` names a market the same for every league: Underdog's Assists is AST.
    The NHL gamelog has no AST column, and settlement reads the gamelog by this key,
    where a missing column settles the leg as a push."""
    for build in _BUILDERS:
        with subtests.test(build=build):
            offers = _offers_df(_nhl_assists_and_points())

            (two_leg,) = build(offers, DATE, "morning")

            assert {leg["player"]: leg["stat"] for leg in two_leg.canonical_legs} == {
                "Skater A": "assists",
                "Skater B": "points",
            }


def test_leg_without_a_fitted_chance_never_enters_a_candidate(subtests) -> None:
    """A record the fit gave no price makes no leg, and neither does the record of a side
    the app does not post, which carries a zero multiplier."""
    for build in _BUILDERS:
        with subtests.test(build=build):
            unpriced = _offer_row("No Price", "BOS/MIA", fit_prob=float("nan"))
            offers = _offers_df(
                [_offer_row(f"Player {i}", f"G{i}A/G{i}B") for i in range(3)]
                + [unpriced, unpriced | {"Bet": "Under", "Boost": 0.0}]
            )

            candidates = build(offers, DATE, "morning")

            assert {c.entry_size for c in candidates} == {2, 3}
            assert all("No Price" not in c.players for c in candidates)


def _even_picks() -> dict[str, list[dict]]:
    """One record a platform, ``A``'s, an even pick at the ``Boost`` scoring hands back."""
    return {
        "Underdog": [
            {"League": "NBA", "Player": "A", "Market": "PTS", "Boost": UNDERDOG_BOOST_BASELINE}
        ],
        "Sleeper": [{"League": "NFL", "Player": "A", "Market": "PTS", "Boost": 1.0}],
    }


def _pool_load(
    monkeypatch,
    tmp_path,
    pool: dict[str, list[dict]] | None = None,
    log: dict[str, list] | None = None,
    raising: str = "",
    not_live: tuple[str, ...] = (),
) -> tuple[dict[str, tuple[dict[str, pd.DataFrame], pd.DataFrame]], list[str]]:
    """``pool_load`` on ``ledger._SHARED_CONFIG`` over ``pool`` (``_even_picks`` unless given),
    written where the board run writes it, with the league load and the search stubbed.

    The stubs log to ``log`` in call order: each league loaded, and each search's platform,
    variant, a copy of its records as it saw them, and its stats. A league in ``not_live``
    loads as no longer live. ``raising`` names the platform whose search raises once it has
    logged its call.
    """
    pool = _even_picks() if pool is None else pool
    log = {} if log is None else log

    def load_live(league, cls):
        log.setdefault("loaded", []).append(league)
        return None if league in not_live else cls

    def find_correlation(offers, stats, platform, *, contest_variant):
        log.setdefault("searched", []).append(
            (platform, contest_variant, [dict(offer) for offer in offers], stats)
        )
        if raising == platform:
            raise KeyError("Game")
        return pd.DataFrame(offers), pd.DataFrame({"Variant": [contest_variant]})

    monkeypatch.setattr(helpers_io, "LEDGER_POOL_PATH", tmp_path / "ledger_pool.parquet")
    helpers_io.write_ledger_pool(pool)
    leagues = tuple((league, f"{league} stats") for league in ("NBA", "NFL", "MLB", "NHL"))
    monkeypatch.setattr("sportstradamus.stats.live.LIVE_LEAGUES", leagues)
    monkeypatch.setattr("sportstradamus.stats.live.load_live", load_live)
    monkeypatch.setattr("sportstradamus.prediction.correlation.find_correlation", find_correlation)

    return underdog_pickem.pool_load(ledger._SHARED_CONFIG)


def test_pool_load_stamps_platform_on_offers(monkeypatch, tmp_path) -> None:
    """``pool_load`` is the ledger's only offers source, and ``build_leg`` /
    Sleeper flex pricing read ``Platform`` — a column the search never
    stamps (prophecize adds it to its own copies in prediction/cli.py). The
    fake ``pool_load``s elsewhere in the suite include the column in their
    fixtures, which is exactly how the missing stamp shipped unnoticed."""
    boards, _ = _pool_load(monkeypatch, tmp_path)

    for platform in PLATFORMS:
        _, offers_df = boards[platform]
        assert offers_df["Platform"].tolist() == [platform]


def test_pool_load_returns_the_raw_pick_multiplier(monkeypatch, tmp_path) -> None:
    """``process_offers`` scales an Underdog ``Boost`` by the per-pick baseline and
    leaves Sleeper's alone. The cross-game builder prices on this frame and the
    committed record stores its legs, so both need the multiplier the platform
    quotes: an even pick comes back as exactly 1.0."""
    moved = _even_picks()
    moved["Underdog"][0]["Boost"] *= 0.87
    moved["Sleeper"][0]["Boost"] = 1.9

    even_pick, _ = _pool_load(monkeypatch, tmp_path)
    discounted, _ = _pool_load(monkeypatch, tmp_path, moved)

    assert even_pick["Underdog"][1]["Boost"].tolist() == [1.0]
    assert discounted["Underdog"][1]["Boost"].tolist() == pytest.approx([0.87])
    assert discounted["Sleeper"][1]["Boost"].tolist() == [1.9]


def _plain(board: tuple[dict[str, pd.DataFrame], pd.DataFrame]) -> tuple[dict, list[dict]]:
    """A board's parlays per variant and its offers as plain records, to compare with ``==``."""
    parlay_dfs, offers_df = board
    return {v: df.to_dict("records") for v, df in parlay_dfs.items()}, offers_df.to_dict("records")


def test_pool_load_leaves_out_a_platform_whose_search_raises_and_builds_the_other_whole(
    monkeypatch, tmp_path
) -> None:
    """Underdog's search raises before Sleeper's runs: Underdog is named and has no board,
    and Sleeper's is the board a search where nothing fails builds."""
    whole, _ = _pool_load(monkeypatch, tmp_path)

    boards, failed = _pool_load(monkeypatch, tmp_path, raising="Underdog")

    assert failed == ["Underdog"]
    assert list(boards) == ["Sleeper"]
    assert _plain(boards["Sleeper"]) == _plain(whole["Sleeper"])
