"""Paper entries, the persisted ledger and pickem search inputs."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.blend.ev_stamp import EV_STAMP_COLS
from sportstradamus.books import PLATFORMS
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.helpers import io as helpers_io
from sportstradamus.helpers.config import OWNER_ZONE
from sportstradamus.helpers.provenance import git_sha
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.strategies import (
    entry_boards,
    entry_replay,
    ledger,
    ledger_store,
    underdog_pickem,
)
from sportstradamus.strategies import ledger_selection as sel

DATE = datetime.date(2026, 7, 12)


def _redirect_store(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        ledger_store,
        "entries_path",
        lambda date: tmp_path / f"{date.isoformat()}.jsonl",
    )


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
    ledger_store.append_entries(DATE, [_store_record("shared", persona="safe", replicate_id=0)])

    written = ledger_store.append_entries(
        DATE,
        [
            _store_record("shared", persona="safe", replicate_id=1),
            _store_record("shared", persona="high_ev", replicate_id=0),
        ],
    )

    assert written == 2
    assert sorted(ledger_store.entry_key(rec) for rec in ledger_store.read_records(DATE)) == [
        ("shared", "high_ev", 0),
        ("shared", "safe", 0),
        ("shared", "safe", 1),
    ]


def test_copy_cannot_hold_a_candidate_twice_in_a_day(monkeypatch, tmp_path) -> None:
    _redirect_store(monkeypatch, tmp_path)
    morning = _store_record("shared", run_slot="morning", persona="safe", replicate_id=0)
    afternoon = _store_record("shared", run_slot="afternoon", persona="safe", replicate_id=0)

    assert ledger_store.append_entries(DATE, [morning, dict(morning)]) == 1
    assert ledger_store.append_entries(DATE, [afternoon]) == 0
    assert ledger_store.read_records(DATE) == [morning]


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
    fit_prob = win_prob if fit_prob is None else fit_prob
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
        "Fit Prob": fit_prob,
        "EV": fit_prob * boost,
        "Offer Fit Prob": fit_prob,
        "Fit Median": line,
        "Market Prob": market_prob,
        "Boost": boost,
        "Push Prob": push_prob,
        "Pick": pick,
        "Market Level": "player",
    }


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
    """``pool_load`` on ``underdog_pickem.PickemConfig()`` over ``pool`` (``_even_picks`` unless given),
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

    return underdog_pickem.pool_load(underdog_pickem.PickemConfig())


def test_pool_load_stamps_platform_on_offers(monkeypatch, tmp_path) -> None:
    """``pool_load`` returns scored offers, and ``build_leg`` /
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


def test_positive_only_disjoint_selection_across_boards_apps_and_sizes():
    first = pd.DataFrame([_offer_row("A", "BOS/MIA", pick=False), _offer_row("B", "NYK/CHI")])
    later = pd.DataFrame(
        [
            _offer_row("A", "BOS/MIA", platform="Sleeper", boost=2.0, line=5.5) | {"Bet": "Under"},
            _offer_row("A", "BOS/MIA", platform="Sleeper", boost=2.0, market="Points"),
            _offer_row("C", "LAL/GSW", platform="Sleeper", boost=2.0),
            _offer_row("Below", "PHI/CHI", platform="Sleeper", boost=2.0, fit_prob=0.2),
            _offer_row("No Curve", "ATL/ORL", platform="Sleeper", boost=2.0, fit_prob=0.9)
            | {"Fit Median": np.nan},
            _offer_row("Missing", "DET/CHA", platform="Sleeper", boost=2.0, fit_prob=np.nan),
        ]
    )
    batches = [
        (str(i), sel.candidates(frame, pd.DataFrame())) for i, frame in enumerate([first, later])
    ]
    entries = list(sel.select_entries(DATE, iter(batches), [], replicates=1))
    assert entries == list(sel.select_entries(DATE, iter(batches), [], replicates=1))
    for strategy in sel.PERSONAS:
        one, two = [e for _, name, _, e in entries if name == strategy]
        assert one.keys.isdisjoint(two.keys)
        assert ("NBA", "A", "Points") in two.keys
        assert one.value == pytest.approx(0.6**2 * 3.5)
        assert two.value == pytest.approx(0.6**2 * 4)


def test_strongest_maximizes_total_over_non_overlapping_entries():
    offers = pd.DataFrame(
        [
            _offer_row(f"P{i}", f"T{i}/B", fit_prob=p)
            for i, p in enumerate([0.65, 0.63, 0.62, 0.61, 0.60, 0.59, 0.58])
        ]
    )
    pool = sel.candidates(offers, pd.DataFrame())
    assert {len(e.legs) for e in pool} == {2, 3, 4, 5, 6}
    chosen = [
        e
        for _, name, _, e in sel.select_entries(DATE, iter([("1", pool)]), [], replicates=1)
        if name == "strongest"
    ]
    assert 1 <= len(chosen) <= 3
    assert len(set.union(*(set(c.keys) for c in chosen))) == sum(len(c.legs) for c in chosen)
    from itertools import combinations

    feasible = [
        sum(e.value - 1 for e in (a, b))
        for a, b in combinations(pool, 2)
        if a.keys.isdisjoint(b.keys)
    ]
    assert sum(e.value - 1 for e in chosen) >= max(feasible) - 1e-10


def test_replay_requires_pair_prices_for_same_game_and_keeps_zero_days(monkeypatch, tmp_path):
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path)
    offers = pd.DataFrame(
        [_offer_row("A", "BOS/MIA"), _offer_row("B", "BOS/MIA") | {"Team": "MIA"}]
    )
    offers["Actual"] = 10
    offers["Commence"] = "2026-07-12T21:00:00Z"
    scored = pd.Timestamp("2026-07-12 15:00:00")
    pair = {
        "League": "NBA",
        "Platform": "Underdog",
        "Date": str(DATE),
        "Game": "BOS/MIA",
        "leg_a": "A|Rebounds|Over",
        "leg_b": "B|Rebounds|Over",
        "rho": 0.2,
        "modifier": 0.99,
    }
    for i, pairs in enumerate([[], [pair | {"modifier": 0}], [pair]]):
        entry_boards.capture_board(offers, pairs, scored, scored + pd.Timedelta(minutes=i))
        day = entry_replay.replay_day(str(DATE), offers, replicates=2)
        assert day.entries.eq(int(i == 2)).all()
    assert day.profit.eq(3.5 * 0.99 - 1).all()
    assert day.expected.gt(0.36 * 3.5 - 1).all()
    assert entry_replay.summary(day).roi.eq(day.profit.iloc[0]).all()

    # A board captured before its pairs carried a date reads them as the day's.
    board = entry_boards.boards(str(DATE))[-1]
    stored = board.with_name("pairs.parquet")
    pd.read_parquet(stored).drop(columns="Date").to_parquet(stored)
    assert entry_boards.read_board(board, str(DATE))[1]["Date"].eq(str(DATE)).all()


def test_replay_counts_captured_player_days_before_fitting_and_without_grades(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path)
    monkeypatch.setattr(
        entry_replay.ledger_bankroll, "SETTLED_ENTRIES_PATH", tmp_path / "settled.parquet"
    )
    _redirect_store(monkeypatch, tmp_path)
    offers = pd.DataFrame([_offer_row("A", "BOS/MIA"), _offer_row("B", "NYK/LAL")])
    tomorrow = DATE + datetime.timedelta(days=1)
    end = tomorrow + datetime.timedelta(days=1)
    scored = pd.Timestamp(DATE) + pd.Timedelta(hours=15)
    offers["Commence"] = "2026-07-12T21:00:00Z"
    entry_boards.capture_board(offers, [], scored, scored)
    later = scored + pd.Timedelta(days=1)
    future = offers.assign(Date=str(end), Commence="2026-07-14T21:00:00Z")
    entry_boards.capture_board(future, [], later, later)
    entry_boards.boards(str(tomorrow))[0].with_name("committed").touch()
    assert entry_replay.replay(pd.DataFrame(), end, since=tomorrow).empty

    missing = offers.assign(Date=str(tomorrow), Commence="2026-07-13T21:00:00Z")
    missing[["Fit Prob", "EV"]] = np.nan
    entry_boards.capture_board(missing, [], later, later + pd.Timedelta(minutes=1))
    result = entry_replay.replay(pd.DataFrame(), end, since=DATE)
    assert set(result.source) == {"Captured boards"}
    assert result.groupby("day").entries.max().to_dict() == {str(DATE): 1, str(tomorrow): 0}
    assert result.graded.eq(0).all()
    assert result.boards.eq(1).all() and result.evaluated.eq(0).all()

    entry_boards.boards(str(tomorrow))[-1].with_name("committed").touch()
    history = offers.assign(Actual=10).drop(columns="Fit Prob")
    graded = entry_replay.replay(history, end, since=DATE)
    assert graded[graded.day.eq(str(DATE))].profit.gt(0).all()
    paper = graded[graded.source.eq("Forward paper")]
    assert set(paper.day) == {str(tomorrow)} and paper.entries.eq(0).all()
    pd.testing.assert_frame_equal(graded, entry_replay.replay(history, end, graded, since=DATE))


def test_replay_cannot_see_later_or_unsettled_results(monkeypatch, tmp_path):
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path)
    offers = pd.DataFrame([_offer_row("A", "BOS/MIA"), _offer_row("B", "NYK/LAL")])
    offers["Actual"] = [np.nan, 10.0]
    offers["Payout Over"] = offers["Payout Under"] = 1.83
    offers["Scored At"] = pd.to_datetime(["2026-07-12 12:00", "2026-07-12 13:00"])
    assert entry_replay.replay_day(str(DATE), offers).entries.eq(0).all()
    offers["Scored At"] = offers["Scored At"].min()
    pending = entry_replay.replay_day(str(DATE), offers)
    assert pending.entries.eq(1).all() and pending.graded.eq(0).all()
    assert entry_replay.replay_day(str(DATE), offers.fillna({"Actual": 2})).profit.eq(-1).all()


def test_ledger_rejects_stale_inputs(monkeypatch, tmp_path):
    _redirect_store(monkeypatch, tmp_path)
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path)
    with pytest.raises(ValueError):
        ledger.run_commit(DATE, "bogus")
    assert ledger.run_commit(DATE, "morning") == 0
    stale = pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(hours=3)
    entry_boards.capture_board(pd.DataFrame([_offer_row("Player", "NYK/LAL")]), [], stale, stale)
    with pytest.raises(RuntimeError, match="too old"):
        ledger.run_commit(stale.tz_localize("UTC").tz_convert(OWNER_ZONE).date(), "morning")


def test_ledger_commit_command_answers_an_old_board_in_one_line(monkeypatch, tmp_path):
    """The stage raises on an old board; the command the operator retries with says what to run."""
    _redirect_store(monkeypatch, tmp_path)
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path)
    # Any board is old at once, so the capture lands in today's folder at any hour.
    monkeypatch.setattr(ledger, "LEDGER_POOL_MAX_AGE", datetime.timedelta(0))
    stamp = pd.Timestamp.now("UTC").tz_localize(None)
    entry_boards.capture_board(pd.DataFrame([_offer_row("Player", "NYK/LAL")]), [], stamp, stamp)

    result = CliRunner().invoke(ledger.ledger_commit, ["--run-slot", "morning"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert result.output.count("\n") == 1
    assert "run prophecize" in result.output
    with pytest.raises(RuntimeError, match="too old"):
        ledger.commit_slot("morning")


def test_the_code_stamp_does_not_depend_on_where_the_job_started(monkeypatch, tmp_path):
    """Every stamped artifact (ledger runs, entry boards, sweep rows, weekly fits) names the
    code that wrote it; started from outside the checkout, a job stamped "unknown"."""
    in_repo = git_sha()
    monkeypatch.chdir(tmp_path)
    assert git_sha() == in_repo != "unknown"
