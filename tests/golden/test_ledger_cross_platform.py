"""Pin the MERGE design for cross-platform candidate combination in
strategies.ledger: Sleeper and Underdog candidates share one universe and
one persona budget (docs/handoffs/sleeper-parity.md Stage 4 ledger line),
rather than tracking independent per-platform bankrolls/budgets. See
test_ledger.py for the rest of this module's coverage (idempotency, record
schema, kelly-growth resizing) -- this file is scoped to the platform-merge
behavior only.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
from itertools import chain

import pandas as pd
import pytest

from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.strategies import _ledger_selection, ledger, underdog_pickem
from sportstradamus.strategies._ledger_selection import LedgerCandidate
from sportstradamus.strategies.underdog_pickem import RecommendedEntry

DATE = datetime.date(2026, 7, 12)


def _redirect_store(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        ledger._ledger_store,
        "entries_path",
        lambda date: tmp_path / f"{date.isoformat()}.jsonl",
    )


def _canonical_leg(player: str, platform: str = "Underdog") -> dict:
    return {
        "player": player,
        "team": "",
        "market": "",
        "stat": "PTS",
        "bet": "Over",
        "line": 4.5,
        "league": "NBA",
        "game": "",
        "date": DATE.isoformat(),
        "platform": platform,
        "win_prob": 0.6,
        "boost": 1.0,
        "push_prob": 0.0,
        "kelly": 0.0,
    }


def _candidate(
    cand_id: str,
    players: frozenset[str],
    *,
    platform: str,
    joint_prob: float,
    ev: float = 0.1,
    stake: Decimal = Decimal("10"),
) -> LedgerCandidate:
    return LedgerCandidate(
        id=cand_id,
        contest_variant="power",
        entry_size=2,
        legs=tuple(f"{p} Over 4.5 rebounds - 60.0%, 1.6x" for p in players),
        canonical_legs=tuple(_canonical_leg(p, platform=platform) for p in players),
        players=players,
        game_span=1,
        joint_prob=joint_prob,
        payout_multiplier=3.0,
        ev=ev,
        stake=stake,
        platform=platform,
    )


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


# --- build_candidate_universe combines both platforms' scrapes -----------------


def test_build_candidate_universe_combines_both_platforms(monkeypatch) -> None:
    def _fake_live_load(config, stats):
        return dict.fromkeys(ledger._PLATFORMS, ({}, _no_offers())), []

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

    monkeypatch.setattr("sportstradamus.stats.load_live_leagues", lambda: ({}, []))
    monkeypatch.setattr(ledger, "live_load", _fake_live_load)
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


def test_build_candidate_universe_loads_the_leagues_once_for_both_platforms(monkeypatch) -> None:
    """Both platforms score on one league load in one scoring run, as they do in the board
    run. The load updates every league from its API, and the ledger job holds the archive
    lock while it runs."""
    loads, handed = [], []

    def _load_live_leagues():
        loads.append({"NBA": object()})
        return loads[-1], []

    def _fake_live_load(config, stats):
        handed.append(stats)
        return dict.fromkeys(ledger._PLATFORMS, ({}, _no_offers())), []

    monkeypatch.setattr("sportstradamus.stats.load_live_leagues", _load_live_leagues)
    monkeypatch.setattr(ledger, "live_load", _fake_live_load)

    ledger.build_candidate_universe(DATE, "morning")

    assert len(loads) == 1
    (stats,) = handed
    assert stats is loads[0]


# --- even_picks draws Underdog's recommended even picks, across games ----------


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


def _offer(player: str, game: str, boost: float, platform: str, win_prob: float = 0.60) -> dict:
    team, opponent = game.split("/")
    return {
        "Player": player,
        "Team": team,
        "Opponent": opponent,
        "Market": "Rebounds",
        "League": "NBA",
        "Game": game,
        "Platform": platform,
        "Date": DATE.isoformat(),
        "Line": 4.5,
        "Bet": "Over",
        "Win Prob": win_prob,
        "Fit Prob": 0.50,
        "Pick": True,
        "Market Prob": 0.50,
        "Boost": boost,
        "Market Level": "player",
    }


def _mixed_multiplier_frames(platform: str) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """What ``live_load`` hands back: same-game parlays and offers, some all even picks,
    some discounted or boosted, one even pick read too weakly to recommend. The Sleeper
    frames carry 1.0 multipliers too, so a pool that admitted them on the multiplier
    alone would show it. No leg or entry is worth its stake, as none is on the live
    board: every offer is fitted at a coin flip and every entry valued at 0.95.
    """
    if platform == "Sleeper":
        parlays = [_same_game_parlay(("SL A", "SL B"), (1.0, 1.0), platform)]
        offers = [
            _offer("SL X", "NYK/MIA", 1.0, platform),
            _offer("SL Y", "DAL/PHX", 1.0, platform),
        ]
    else:
        parlays = [
            _same_game_parlay(("Even A", "Even B"), (1.0, 1.0), platform),
            _same_game_parlay(("Even C", "Discount D"), (1.0, 0.87), platform),
            _same_game_parlay(("Boost E", "Boost F"), (1.2, 1.2), platform),
        ]
        offers = [
            _offer("Even X", "NYK/MIA", 1.0, platform),
            _offer("Even Y", "DAL/PHX", 1.0, platform),
            _offer("Weak Even V", "BKN/ORL", 1.0, platform, win_prob=0.55),
            _offer("Boost Z", "GSW/SAC", 1.1, platform),
            _offer("Discount W", "CHI/DET", 0.9, platform),
        ]
    return {"power": pd.DataFrame(parlays), "flex": pd.DataFrame()}, pd.DataFrame(offers)


def _load_mixed_multiplier_frames(monkeypatch) -> dict:
    """Fake the league load and ``live_load`` with the frames above. Returns the frames by
    platform."""
    frames = {platform: _mixed_multiplier_frames(platform) for platform in ledger._PLATFORMS}
    monkeypatch.setattr("sportstradamus.stats.load_live_leagues", lambda: ({}, []))
    monkeypatch.setattr(ledger, "live_load", lambda config, stats: (frames, []))
    return frames


def test_even_picks_pool_is_underdogs_recommended_even_picks_across_games(monkeypatch) -> None:
    """One entry: no all-even same-game parlay, no weakly read even pick, no moved
    multiplier, nothing of Sleeper's. The rule recommends on the served read, and the
    entry is priced at the fitted chance."""
    _load_mixed_multiplier_frames(monkeypatch)

    pools, _ = ledger.build_candidate_universe(DATE, "morning")

    (entry,) = pools["even_picks"]
    assert entry.players == frozenset({"Even X", "Even Y"})
    assert entry.game_span == 2
    assert entry.platform == "Underdog"
    assert entry.model_probs == (0.50, 0.50)


def test_shared_universe_is_every_candidate_whatever_its_multipliers(monkeypatch) -> None:
    """The even_picks pool is built beside the shared universe, never carved out of it:
    the other personas see what the builders give on the full frames."""
    frames = _load_mixed_multiplier_frames(monkeypatch)
    full_frame_candidates = [
        candidate
        for platform in ledger._PLATFORMS
        for candidate in ledger._platform_candidates(*frames[platform], DATE, "morning", platform)
    ]

    pools, _ = ledger.build_candidate_universe(DATE, "morning")

    assert pools["safe"] == full_frame_candidates
    multipliers = {leg["boost"] for c in pools["safe"] for leg in c.canonical_legs}
    assert {0.87, 0.9, 1.0, 1.1, 1.2} <= multipliers
    assert "Sleeper" in {c.platform for c in pools["safe"]}


def test_a_board_worth_less_than_its_stakes_still_fills_every_pool(monkeypatch) -> None:
    """The personas' ranks choose among entries none of which is worth its stake, so every
    pool still holds candidates, the shared one of both kinds."""
    _load_mixed_multiplier_frames(monkeypatch)

    pools, _ = ledger.build_candidate_universe(DATE, "morning")

    assert {c.game_span > 1 for c in pools["safe"]} == {False, True}
    assert pools["even_picks"]
    assert pools["ev_picks"]
    assert all(c.ev < 0 for pool in pools.values() for c in pool)


def test_ev_picks_deals_both_platforms_picks_into_entries_of_one_platform(monkeypatch) -> None:
    """Every pick on both boards is dealt into the pool, a game per leg, and no entry holds
    two platforms' picks: an entry is placed on one platform."""
    frames = _load_mixed_multiplier_frames(monkeypatch)

    pools, _ = ledger.build_candidate_universe(DATE, "morning")

    picks = {platform: set(frames[platform][1]["Player"]) for platform in ledger._PLATFORMS}
    for entry in pools["ev_picks"]:
        assert {leg["platform"] for leg in entry.canonical_legs} == {entry.platform}
        assert entry.players <= picks[entry.platform]
        assert entry.game_span == entry.entry_size
    dealt = {platform: set() for platform in ledger._PLATFORMS}
    for entry in pools["ev_picks"]:
        dealt[entry.platform] |= entry.players
    assert dealt == picks


def test_build_candidate_universe_builds_on_the_boards_that_loaded_and_hands_back_the_rest(
    monkeypatch,
) -> None:
    """Sleeper failed in ``live_load``: every pool is built from Underdog's board alone, and
    the failure goes back for the CLI to fail the job on once the rest is committed."""
    underdog = _mixed_multiplier_frames("Underdog")
    monkeypatch.setattr("sportstradamus.stats.load_live_leagues", lambda: ({}, []))
    monkeypatch.setattr(
        ledger, "live_load", lambda config, stats: ({"Underdog": underdog}, ["Sleeper"])
    )
    underdog_candidates = ledger._platform_candidates(*underdog, DATE, "morning", "Underdog")

    pools, failed = ledger.build_candidate_universe(DATE, "morning")

    assert failed == ["Sleeper"]
    assert pools["safe"] == underdog_candidates
    assert pools["even_picks"]
    assert pools["ev_picks"]
    assert {c.platform for pool in pools.values() for c in pool} == {"Underdog"}


# --- stakes: flat but for kelly_growth, which waits for a value above one --------


def _one_entry_a_platform(monkeypatch, evs: dict[str, float]) -> None:
    """Fake the league load and ``live_load``: each platform's board is one same-game entry
    valued at its ``evs`` figure, and no offer."""

    def _live_load(config, stats):
        boards = {}
        for platform in ledger._PLATFORMS:
            parlay = _same_game_parlay((f"{platform} A", f"{platform} B"), (1.0, 1.0), platform)
            parlays = pd.DataFrame([parlay | {"EV": evs[platform]}])
            boards[platform] = {"power": parlays, "flex": pd.DataFrame()}, _no_offers()
        return boards, []

    monkeypatch.setattr("sportstradamus.stats.load_live_leagues", lambda: ({}, []))
    monkeypatch.setattr(ledger, "live_load", _live_load)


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


def test_kelly_growth_sizes_an_entry_whose_fitted_value_clears_one(monkeypatch, tmp_path) -> None:
    """Underdog's entry is worth a cent more than its stake: kelly_growth commits it at the
    joint Kelly portfolio's stake, under the flat one, and leaves Sleeper's alone."""
    _redirect_store(monkeypatch, tmp_path)
    _one_entry_a_platform(monkeypatch, {"Underdog": 1.01, "Sleeper": 0.90})

    ledger.run_commit(DATE, "morning")

    kelly_growth = [
        rec for rec in ledger._ledger_store.read_records(DATE) if rec["persona"] == "kelly_growth"
    ]
    assert kelly_growth
    assert {rec["platform"] for rec in kelly_growth} == {"Underdog"}
    for rec in kelly_growth:
        assert Decimal("0") < Decimal(rec["stake"]) < _ledger_selection.FLAT_STAKE


# --- run_commit draws from one shared pool/budget per persona ------------------


def _six_candidate_universe() -> list[LedgerCandidate]:
    """3 Underdog + 3 Sleeper candidates, distinct players (no Jaccard penalty
    against each other) and slightly staggered joint_prob (breaks exact score
    ties so the weighted draw isn't degenerate) -- all comfortably above the
    "safe" persona's implicit bar since its scorer is bare joint_prob.
    """
    underdog = [
        _candidate(
            f"ud-{i}", frozenset({f"UD Player {i}"}), platform="Underdog", joint_prob=0.5 + i * 0.01
        )
        for i in range(3)
    ]
    sleeper = [
        _candidate(
            f"sl-{i}", frozenset({f"SL Player {i}"}), platform="Sleeper", joint_prob=0.5 + i * 0.01
        )
        for i in range(3)
    ]
    return underdog + sleeper


def _force_full_draw(monkeypatch) -> None:
    """draw_entries stops early on a DRAW_CONTINUE_PROB coin flip after every
    successful draw (see _ledger_selection.py), so a 6-candidate pool doesn't
    reliably fill a 5-slot budget under the real per-replicate RNG stream --
    most replicates stop after 1-2 draws, which would leave the "6 candidates
    contend for 5 shared slots" claim unproven by accident. Pushing the
    threshold above 1.0 makes `rng.random() >= DRAW_CONTINUE_PROB` always
    False, i.e. never stop early, so the draw runs until the budget (5) or the
    pool (6) is exhausted -- deterministic given DATE's fixed RNG seed.
    """
    monkeypatch.setattr(_ledger_selection, "DRAW_CONTINUE_PROB", 2.0)


def _patch_universe(monkeypatch, universe: list[LedgerCandidate]) -> None:
    pools = dict.fromkeys(_ledger_selection.PERSONAS, universe) | {"even_picks": [], "ev_picks": []}
    monkeypatch.setattr(ledger, "build_candidate_universe", lambda date, run_slot: (pools, []))


def _safe_persona_records(tmp_path) -> list[dict]:
    path = tmp_path / f"{DATE.isoformat()}.jsonl"
    records = ledger._ledger_store.read_records(DATE)
    assert path.exists()  # sanity: we're reading the redirected file, not the real archive
    return [rec for rec in records if rec["persona"] == "safe" and rec["replicate_id"] == 0]


def test_run_commit_persona_budget_shared_across_platforms(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    _force_full_draw(monkeypatch)
    _patch_universe(monkeypatch, _six_candidate_universe())

    ledger.run_commit(DATE, "morning")

    records = _safe_persona_records(tmp_path)
    assert len(records) == _ledger_selection.MAX_ENTRIES_PER_DAY
    platforms_drawn = {rec["platform"] for rec in records}
    assert platforms_drawn == {"Underdog", "Sleeper"}, (
        "expected both platforms to compete for and fill the one shared 5-slot "
        f"budget; got {platforms_drawn}"
    )


# --- committed records carry the correct platform after the shared draw --------


def test_committed_records_carry_correct_platform_after_shared_draw(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    _force_full_draw(monkeypatch)
    universe = _six_candidate_universe()
    id_to_platform = {c.id: c.platform for c in universe}
    _patch_universe(monkeypatch, universe)

    ledger.run_commit(DATE, "morning")

    records = _safe_persona_records(tmp_path)
    assert len(records) == _ledger_selection.MAX_ENTRIES_PER_DAY
    for rec in records:
        assert rec["platform"] == id_to_platform[rec["id"]]


# --- live_load scores both platforms, draws their curves, then searches each -----


def _even_picks() -> dict[str, list[dict]]:
    """One record a platform, ``A``'s, an even pick at the ``Boost`` scoring hands back."""
    boosts = {"Underdog": UNDERDOG_BOOST_BASELINE, "Sleeper": 1.0}
    return {
        platform: [{"Player": "A", "Market": "PTS", "Boost": boosts[platform]}]
        for platform in boosts
    }


def _live_load(
    monkeypatch,
    scored: dict[str, list[dict]] | None = None,
    log: dict[str, list] | None = None,
    raising: str = "",
) -> tuple[dict[str, tuple[dict[str, pd.DataFrame], pd.DataFrame]], list[str]]:
    """``live_load`` on ``ledger._SHARED_CONFIG`` with the scrape, scoring, curves and search
    stubbed.

    Each platform's scoring hands back a copy of its records in ``scored``
    (``_even_picks`` unless given). The stubs take the real ones' arguments, so a call the
    real ones would refuse fails here too, and they log to ``log`` in call order: each
    scoring's platform and run stamp, the stamp and records the curves were drawn under, and
    each search's platform, variant and a copy of its records as it saw them. ``raising``
    names the stub that raises once it has logged its call: ``"<platform> scoring"``,
    ``"<platform> search"`` or ``"curves"``, which, like the real curves, raises before it
    reprices a record.
    """
    scored = _even_picks() if scored is None else scored
    log = {} if log is None else log

    def process_offers(offer_dict, book, stats, *, scored_at):
        log.setdefault("scored", []).append((book, scored_at))
        if raising == f"{book} scoring":
            raise ConnectionError(f"{book}: Read timed out")
        return [dict(record) for record in scored[book]]

    def price_curves(records_by_platform, scored_at):
        log.setdefault("curves", []).append((scored_at, dict(records_by_platform)))
        if raising == "curves":
            raise ValueError("no curve drawn")
        for record in chain.from_iterable(records_by_platform.values()):
            record["Fit Prob"] = 0.5

    def find_correlation(offers, stats, platform, *, contest_variant):
        log.setdefault("searched", []).append(
            (platform, contest_variant, [dict(offer) for offer in offers])
        )
        if raising == f"{platform} search":
            raise KeyError("Game")
        return pd.DataFrame(offers), pd.DataFrame({"Variant": [contest_variant]})

    monkeypatch.setattr("sportstradamus.books.get_ud", dict)
    monkeypatch.setattr("sportstradamus.books.get_sleeper", dict)
    monkeypatch.setattr("sportstradamus.prediction.scoring.process_offers", process_offers)
    monkeypatch.setattr("sportstradamus.prediction.scoring.price_curves", price_curves)
    monkeypatch.setattr("sportstradamus.prediction.correlation.find_correlation", find_correlation)

    return underdog_pickem.live_load(ledger._SHARED_CONFIG, {})


def test_live_load_scores_both_platforms_and_their_curves_under_its_own_run_stamp(
    monkeypatch,
) -> None:
    """The scoring loop prices the books' quotes as of a run stamp and takes no default
    for it, and the curves read the simulation's legs kept under it. ``live_load`` is a
    scoring run of its own, so it hands both platforms and the curves the time it runs, in
    the tz-naive UTC every other stamp uses."""
    log: dict[str, list] = {}
    before = pd.Timestamp.now("UTC").tz_localize(None)

    _live_load(monkeypatch, log=log)

    (stamp,) = {scored_at for _, scored_at in log["scored"]}
    assert [platform for platform, _ in log["scored"]] == list(ledger._PLATFORMS)
    assert [scored_at for scored_at, _ in log["curves"]] == [stamp]
    assert stamp.tzinfo is None
    assert before <= stamp <= pd.Timestamp.now("UTC").tz_localize(None)


def test_live_load_searches_each_variant_once_on_records_priced_off_both_platforms_curves(
    monkeypatch,
) -> None:
    """One curve per player-market over both apps' lines, drawn before either search: every
    variant's search reads the records it repriced, and runs once."""
    log: dict[str, list] = {}

    boards, failed = _live_load(monkeypatch, log=log)

    assert failed == []
    (curves,) = log["curves"]
    assert list(curves[1]) == list(ledger._PLATFORMS)
    variants = ledger._SHARED_CONFIG.contest_variants
    assert [(platform, variant) for platform, variant, _ in log["searched"]] == [
        (platform, variant) for platform in ledger._PLATFORMS for variant in variants
    ]
    for platform, _, records in log["searched"]:
        assert records == curves[1][platform]
        assert [record["Fit Prob"] for record in records] == [0.5]
    for parlay_dfs, _ in boards.values():
        assert {variant: df["Variant"].tolist() for variant, df in parlay_dfs.items()} == {
            variant: [variant] for variant in variants
        }


def test_live_load_stamps_platform_on_offers(monkeypatch) -> None:
    """``live_load`` is the ledger's only offers source, and ``build_leg`` /
    Sleeper flex pricing read ``Platform`` — a column the search never
    stamps (prophecize adds it to its own copies in prediction/cli.py). The
    fake ``live_load``s elsewhere in the suite include the column in their
    fixtures, which is exactly how the missing stamp shipped unnoticed."""
    boards, _ = _live_load(monkeypatch)

    for platform in ledger._PLATFORMS:
        _, offers_df = boards[platform]
        assert offers_df["Platform"].tolist() == [platform]


def test_live_load_returns_the_raw_pick_multiplier(monkeypatch) -> None:
    """``process_offers`` scales an Underdog ``Boost`` by the per-pick baseline and
    leaves Sleeper's alone. The cross-game builder prices on this frame and the
    committed record stores its legs, so both need the multiplier the platform
    quotes: an even pick comes back as exactly 1.0."""
    moved = _even_picks()
    moved["Underdog"][0]["Boost"] *= 0.87
    moved["Sleeper"][0]["Boost"] = 1.9

    even_pick, _ = _live_load(monkeypatch)
    discounted, _ = _live_load(monkeypatch, moved)

    assert even_pick["Underdog"][1]["Boost"].tolist() == [1.0]
    assert discounted["Underdog"][1]["Boost"].tolist() == pytest.approx([0.87])
    assert discounted["Sleeper"][1]["Boost"].tolist() == [1.9]


# --- a platform or the curves that fail cost the load only their own part ---------


def _plain(board: tuple[dict[str, pd.DataFrame], pd.DataFrame]) -> tuple[dict, list[dict]]:
    """A board's parlays per variant and its offers as plain records, to compare with ``==``."""
    parlay_dfs, offers_df = board
    return {v: df.to_dict("records") for v, df in parlay_dfs.items()}, offers_df.to_dict("records")


def test_live_load_leaves_out_a_platform_whose_scoring_raises_and_draws_the_curves_without_it(
    monkeypatch,
) -> None:
    """On 2026-12-03 Sleeper's API timed out inside the ledger's live load, and the slot lost
    Underdog's entries with it. A platform whose scrape or scoring raises is named and left
    out: the curves are drawn over the other's lines, and its board is built."""
    log: dict[str, list] = {}

    boards, failed = _live_load(monkeypatch, log=log, raising="Sleeper scoring")

    assert failed == ["Sleeper"]
    assert list(boards) == ["Underdog"]
    (curves,) = log["curves"]
    assert list(curves[1]) == ["Underdog"]
    assert {platform for platform, _, _ in log["searched"]} == {"Underdog"}


def test_live_load_leaves_out_a_platform_whose_search_raises_and_builds_the_other_whole(
    monkeypatch,
) -> None:
    """Underdog's search raises before Sleeper's runs: Underdog is named and has no board,
    and Sleeper's is the board a load where nothing fails builds."""
    whole, _ = _live_load(monkeypatch)

    boards, failed = _live_load(monkeypatch, raising="Underdog search")

    assert failed == ["Underdog"]
    assert list(boards) == ["Sleeper"]
    assert _plain(boards["Sleeper"]) == _plain(whole["Sleeper"])


def test_live_load_builds_both_boards_on_the_records_as_scored_when_the_curves_raise(
    monkeypatch,
) -> None:
    """Curves that fail leave every offer the price its own stamp gave it: both platforms
    are searched on their records as scored, and the curves are named."""
    log: dict[str, list] = {}

    boards, failed = _live_load(monkeypatch, log=log, raising="curves")

    assert failed == ["fit curves"]
    assert list(boards) == list(ledger._PLATFORMS)
    scored = _even_picks()
    variants = ledger._SHARED_CONFIG.contest_variants
    assert [(platform, records) for platform, _, records in log["searched"]] == [
        (platform, scored[platform]) for platform in ledger._PLATFORMS for _ in variants
    ]
