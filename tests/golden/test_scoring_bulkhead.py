"""Scoring a platform: the bulkhead, each line's level, and the records' Kelly.

``prophecize`` scores each platform as one stage, so before the bulkhead in ``score_league``
one raising ``(league, market)`` cost that platform its scoring, its parlays and every
``archive.add_dfs`` capture not yet run: 305 blackouts across 1642 prod runs. Captures now
land ahead of anything that can raise, and the catches hold the blast radius at one game
date's pass and one market's records. Passes go one a game date, feature prep first.

``process_offers`` routes a player's markets to ``score_league`` and every other level to
``score_team_offers``; the level rides each record into the snapshot and the history.
``offer_records.finalize_records`` zeroes Kelly outside ``(1, MAX_FAVORED_PAYOUT]`` and trims
a player's rungs to the even pick; ``analysis.annotate_offer_outcomes`` must size the same
Kelly from the persisted row, or reflect sizes bets the board never would.
"""

from __future__ import annotations

import logging
import pickle
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import history_schema
from sportstradamus.analysis import annotate_offer_outcomes
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE, io, stat_map, stat_meta
from sportstradamus.model import offer_records, serve
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.prediction import persist, scoring

_BOOK = "Underdog"


_DATE = "2026-09-12"


@pytest.fixture(autouse=True)
def no_opening_night(monkeypatch):
    """No opening night known unless a test sets one, whatever feed snapshot the box holds."""
    monkeypatch.setattr(serve.odds_budget, "season_opener", lambda league: None)


class _ArchiveRecorder:
    """Stands in for the module's ``LazyArchive``, recording every ``add_dfs`` batch."""

    def __init__(self):
        self.calls = []

    def add_dfs(self, offers, platform, key):
        self.calls.append((platform, key, list(offers)))

    @property
    def markets(self):
        return sorted({offer["Market"] for _, _, batch in self.calls for offer in batch})


@pytest.fixture(autouse=True)
def recorder(monkeypatch):
    """Every test archives into a recorder, never the real DuckDB."""
    monkeypatch.setattr(serve, "archive", _ArchiveRecorder())
    return serve.archive


class _Pbar:
    def __init__(self):
        self.count = 0

    def update(self, n):
        self.count += n


class _StatsStub:
    """The ``Stats`` surface league feature prep touches, logging each call in ``events``.

    ``depth_error`` raises from ``get_depth`` on ``failing_day``, or on every day
    when that is None.
    """

    def __init__(self, depth_error=None, failing_day=None):
        self.depth_error = depth_error
        self.failing_day = failing_day
        self.events = []

    def get_depth(self, offers, date):
        self.depth_offers = offers
        self.events.append(("depth", date, _players(offers)))
        if self.depth_error is not None and self.failing_day in (None, date):
            raise self.depth_error

    def get_volume_stats(self, offers, date, pitcher=False):
        self.events.append(("volume", date, _players(offers), pitcher))


def _players(offers):
    return sorted(offer["Player"] for offer in offers)


def _dated_markets(*rows):
    """``{market: [offer, ...]}`` from ``(player, market, Date)`` rows, in row order."""
    markets = {}
    for player, market, game_date in rows:
        markets.setdefault(market, []).append(
            {"Player": player, "Market": market, "Line": 1.5, "Date": game_date}
        )
    return markets


def _nba_markets():
    return _dated_markets(("A", "PTS", _DATE), ("B", "REB", _DATE), ("C", "REB", _DATE))


def test_one_market_crash_costs_only_that_market(monkeypatch, caplog, recorder):
    def score(offers, league, market, book, stat_data, date):
        if market == "PTS":
            raise ValueError("unservable cell")
        return [{"Player": offer["Player"], "Market": market} for offer in offers]

    monkeypatch.setattr(serve, "_score_market", score)
    pbar = _Pbar()
    stats = {"NBA": _StatsStub()}

    with caplog.at_level(logging.ERROR, logger="log"):
        scored = serve.score_league("NBA", _nba_markets(), stats, _BOOK, pbar)

    assert [record["Player"] for record in scored] == ["B", "C"]
    assert recorder.markets == ["PTS", "REB"]
    assert [platform for platform, _, _ in recorder.calls] == [_BOOK, _BOOK]
    assert recorder.calls[0][1] is stat_map[_BOOK]
    assert pbar.count == 3
    assert "NBA PTS not scored" in caplog.text


def test_feature_prep_crash_scores_nothing_but_keeps_every_capture(monkeypatch, caplog, recorder):
    monkeypatch.setattr(serve, "_score_market", lambda *args: [{"scored": True}])
    pbar = _Pbar()
    stats = {"NBA": _StatsStub(depth_error=KeyError("proj carries loc"))}

    with caplog.at_level(logging.ERROR, logger="log"):
        scored = serve.score_league("NBA", _nba_markets(), stats, _BOOK, pbar)

    assert scored == []
    assert recorder.markets == ["PTS", "REB"]
    assert pbar.count == 3
    assert "NBA features unavailable" in caplog.text


def _score_every_offer(offers, league, market, book, stat_data, date):
    stat_data.events.append(("score", market, date, _players(offers)))
    return [{"Player": offer["Player"], "Market": market} for offer in offers]


def test_a_feature_prep_crash_costs_only_its_dates_pass(monkeypatch, caplog):
    monkeypatch.setattr(serve, "_score_market", _score_every_offer)
    today = date.today()
    later = today + timedelta(days=3)
    markets = _dated_markets(("A", "PTS", today.isoformat()), ("B", "PTS", later.isoformat()))
    stats = _StatsStub(depth_error=KeyError("proj carries loc"), failing_day=today)

    with caplog.at_level(logging.ERROR, logger="log"):
        scored = serve.score_league("NBA", markets, {"NBA": stats}, _BOOK, _Pbar())

    assert scored == [{"Player": "B", "Market": "PTS"}]
    assert "NBA features unavailable" in caplog.text
    assert today.isoformat() in caplog.text


def test_preseason_offers_are_archived_but_never_scored(monkeypatch, caplog, recorder):
    monkeypatch.setattr(serve, "_score_market", _score_every_offer)
    monkeypatch.setattr(serve.odds_budget, "season_opener", lambda league: date(2026, 9, 13))
    pbar = _Pbar()
    stats = {"NBA": _StatsStub()}

    with caplog.at_level(logging.INFO, logger="log"):
        scored = serve.score_league("NBA", _nba_markets(), stats, _BOOK, pbar)

    assert scored == []
    assert recorder.markets == ["PTS", "REB"]
    assert pbar.count == 3
    assert stats["NBA"].events == []
    assert "NBA: 3 offers before opening night 2026-09-13 not scored" in caplog.text


def test_match_offers_builds_as_of_its_date_and_zeroes_inf_as_training_does(monkeypatch, tmp_path):
    """The model reads its features as the training matrix ends them: NaN and ±inf as 0."""
    (tmp_path / "models").mkdir()
    with open(tmp_path / "models" / "NBA_PTS.mdl", "wb") as outfile:
        pickle.dump({"expected_columns": ["MeanYr", "Rate", "Unbuilt"]}, outfile)
    monkeypatch.setattr(io, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setitem(stat_meta["NBA"]["PTS"], "shipped", "devel")
    asked = []

    def get_stats(market, offers, day):
        asked.append((market, day))
        return pd.DataFrame(
            {
                "MeanYr": [np.nan, 20.0, 99.0],
                "Rate": [np.inf, -np.inf, 5.0],
                "Untrained": [1.0, 2.0, 3.0],
            },
            index=["A", "B", "A"],
        )

    stat_data = SimpleNamespace(gamelog=pd.DataFrame(columns=["PTS"]), get_stats=get_stats)
    later = date.today() + timedelta(days=3)

    built = serve.match_offers([], "NBA", "PTS", _BOOK, stat_data, later)

    assert asked == [("PTS", later)]
    assert list(built.columns) == ["MeanYr", "Rate", "Unbuilt"]
    assert built.to_dict("index") == {
        "A": {"MeanYr": 0.0, "Rate": 0.0, "Unbuilt": 0.0},
        "B": {"MeanYr": 20.0, "Rate": 0.0, "Unbuilt": 0.0},
    }


_SCORED_AT = pd.Timestamp("2026-11-30T18:20:00")


_TEAM_LABELS = ["match spread", "match total", "team points"]


def _offer(player: str, market: str, level: str) -> dict:
    return {"Player": player, "Market": market, "Market Level": level, "Date": "2026-11-30"}


def _slate() -> dict:
    """One NBA slate holding a line of every level, grouped by label as the scraper does."""
    return {
        "NBA": {
            "points": [_offer("Ann", "points", "player")],
            "team points": [_offer("BOS", "team points", "team")],
            "match spread": [_offer("BOS", "match spread", "matchup")],
            "match total": [_offer("BOS", "match total", "game")],
        }
    }


@pytest.fixture
def seen(monkeypatch):
    """Both scorers return one record each and log their calls; the stamp logs the records
    it is handed."""
    log = {"calls": [], "stamped": []}

    def score_league(league, markets, stats, book, pbar):
        log["calls"].append(("player", league, markets))
        return [{"Player": "Ann"}]

    def score_team_offers(league, markets, platform):
        log["calls"].append(("team", league, markets, platform))
        return [{"Player": "BOS"}]

    monkeypatch.setattr(scoring, "score_league", score_league)
    monkeypatch.setattr(scoring, "score_team_offers", score_team_offers)
    monkeypatch.setattr(
        scoring, "stamp_records", lambda records, *args: log["stamped"].extend(records)
    )
    return log


def test_a_slate_splits_by_level_between_the_two_scorers(seen):
    markets = _slate()["NBA"]

    records = scoring.process_offers({"NBA": markets}, _BOOK, {}, scored_at=_SCORED_AT)

    # The team lines go first, so they are archived whatever the player scoring then does.
    assert seen["calls"] == [
        ("team", "NBA", {label: markets[label] for label in _TEAM_LABELS}, _BOOK),
        ("player", "NBA", {"points": markets["points"]}),
    ]
    # What either scorer returns is stamped and handed back, a team's records with the rest.
    for handed in (seen["stamped"], records):
        assert sorted(record["Player"] for record in handed) == ["Ann", "BOS"]


def test_team_lines_are_archived_before_player_scoring_can_raise(monkeypatch, recorder):
    def crash(*args):
        raise RuntimeError("player scoring crashed")

    monkeypatch.setattr(scoring, "score_league", crash)

    with pytest.raises(RuntimeError, match="player scoring crashed"):
        scoring.process_offers(_slate(), _BOOK, {}, scored_at=_SCORED_AT)

    assert recorder.markets == _TEAM_LABELS


def test_the_board_snapshot_keeps_the_level_and_lists_every_column_once(tmp_path, monkeypatch):
    for name in ("CURRENT_OFFERS_PATH", "CURRENT_PARLAYS_PATH", "CURRENT_META_PATH"):
        monkeypatch.setattr(persist, name, tmp_path / getattr(persist, name).name)
    leg = {"Player": "BOS", "Market": "team points", "Market Level": "team", "Model EV": 1.1}

    persist.write_current_offers(pd.DataFrame([leg | {"EV": 1.0}]), pd.DataFrame(), [], [])

    assert pd.read_parquet(persist.CURRENT_OFFERS_PATH)["Market Level"].tolist() == ["team"]
    # A board with no offer is written under every column the snapshot keeps, and a column
    # listed twice would make that frame unwritable as parquet.
    persist.write_current_offers(pd.DataFrame(), pd.DataFrame(), [], [])
    kept = pd.read_parquet(persist.CURRENT_OFFERS_PATH).columns
    assert "Market Level" in kept and kept.is_unique


def test_a_scored_record_carries_the_level_history_stores():
    assert "Market Level" in SCORED_RECORD_COLS
    assert history_schema.PREDICTION_LEVEL_COLS.count("Market Level") == 1
    assert history_schema.HISTORY_COLS.count("Market Level") == 1
    # The writer selects HISTORY_COLS off the scored frame, so each prediction-level column
    # has to be one a record carries.
    assert set(history_schema.PREDICTION_LEVEL_COLS) <= set(SCORED_RECORD_COLS)


_LEAGUE = "NBA"


_MARKET = "points"


_DIST = "NegBin"


_CV = 0.5


_STEP = 1.0


_MODEL_VERSION = "test-version"


class _StubArchive:
    """Minimal archive surface finalize_records reads: default_totals only."""

    default_totals = {_LEAGUE: 220.0}


@pytest.fixture(autouse=True)
def _stub_record_archive(monkeypatch):
    # finalize_records reads default_totals off offer_records' own LazyArchive, so a
    # test that leaves it unpatched opens the real archive and, under xdist, waits on
    # whichever worker already holds its lock.
    monkeypatch.setattr(offer_records, "archive", _StubArchive())


def _row(player: str, model_over: float, model_under: float, boost_over: float) -> dict:
    """One minimal offer row: ``Model Over`` always wins so ``Bet`` resolves to "Over"
    and ``boost_over`` prices the chosen side."""
    return {
        "League": _LEAGUE,
        "Date": "2026-06-03",
        "Team": "LAL",
        "Opponent": "BOS",
        "Player": player,
        "Market": _MARKET,
        "Market Level": "player",
        "Line": 25.5,
        "Model Over": model_over,
        "Model Under": model_under,
        "Boost_Over": boost_over,
        "Boost_Under": np.nan,
        "Market EV": 0.5,
        "Projection": 25.5,
        "Push Prob": 0.0,
        "Market Projection": np.nan,
        "Books STD": np.nan,
        "Model Weight": 1.0,
        "Quote Source": None,
        "Quote Authenticity": None,
        "Quote Books": np.nan,
        "Quote Line": np.nan,
        "Quote Observed At": pd.NaT,
    }


def _finalize_all(rows: list[dict], platform: str) -> list[dict]:
    return offer_records.finalize_records(
        pd.DataFrame(rows), _LEAGUE, platform, _DIST, _CV, _STEP, None, 1.0, _MODEL_VERSION
    )


def _finalize(row: dict, platform: str) -> dict:
    records = _finalize_all([row], platform)
    assert len(records) == 1
    return records[0]


def test_underdog_payout_at_or_below_one_zeroes_kelly():
    # A raw Underdog multiplier whose full payout is 0.99x.
    rec = _finalize(_row("Case A", 0.90, 0.05, 0.99 / UNDERDOG_BOOST_BASELINE), "Underdog")
    assert rec["Model EV"] < 1
    assert rec["Kelly"] == 0.0


def test_payout_above_favored_cap_zeroes_kelly():
    # 3.0 is a full payout already (Sleeper), and sits above MAX_FAVORED_PAYOUT (2.5).
    rec = _finalize(_row("Case B", 0.5, 0.1, 3.0), "Sleeper")
    assert rec["Model EV"] == pytest.approx(1.5)
    assert rec["Kelly"] == 0.0


def test_every_posted_rung_of_a_player_keeps_its_row():
    # Six rungs, one a long shot past any even-pick multiple: each is a side the app sells.
    boosts = [1.40, 1.70, 1.78, 1.87, 2.40, 9.0]
    rows = [_row("Case D", 0.6, 0.4, boost) | {"Line": boost} for boost in boosts]

    assert {rec["Line"] for rec in _finalize_all(rows, "Sleeper")} == set(boosts)


def test_a_row_names_the_side_its_app_sells(subtests):
    for case, model_over, boost_over, boost_under, bet, win_prob, payout in [
        ("both sold: the model's side", 0.80, 1.5, 2.4, "Over", 0.80, 1.5),
        ("only the other side sold", 0.80, np.nan, 5.0, "Under", 0.20, 5.0),
        ("only the model's side sold", 0.80, 1.2, np.nan, "Over", 0.80, 1.2),
        # The pair is capped together: a 97 / 3 read prices its long side at the cap's rest.
        ("the long side of a capped read", 0.97, np.nan, 8.0, "Under", 0.10, 8.0),
    ]:
        with subtests.test(case=case):
            row = _row("Case F", model_over, 1 - model_over, boost_over) | {
                "Boost_Under": boost_under,
                "Standalone Prob": 0.7,
            }
            rec = _finalize(row, "Sleeper")

            assert rec["Bet"] == bet
            assert rec["Win Prob"] == pytest.approx(win_prob)
            assert rec["Boost"] == payout
            assert rec["Model EV"] == pytest.approx(win_prob * payout)
            assert rec["Standalone Prob"] == pytest.approx(0.7 if bet == "Over" else 0.3)


def test_an_offer_with_no_side_for_sale_gets_no_row():
    # Two rungs of one player, whose name the frame is indexed by on the scoring path.
    rows = [
        _row("Case G", 0.8, 0.2, boost) | {"Line": line}
        for boost, line in [(np.nan, 24.5), (1.5, 25.5)]
    ]
    offers = pd.DataFrame(rows).set_index("Player", drop=False)

    records = offer_records.finalize_records(
        offers, _LEAGUE, "Sleeper", _DIST, _CV, _STEP, None, 1.0, _MODEL_VERSION
    )

    assert [rec["Line"] for rec in records] == [25.5]


def test_unquoted_one_sided_market_prob_is_the_price_the_archive_stores():
    # clv subtracts a leg's Market Prob from the close the archive hands back. With no book
    # on the leg both are the platform's own price, so an unmoved rung has to read the same
    # in the two places or it shows a closing-line move that never happened.
    rec = _finalize(_row("Case E", 0.45, 0.1, 1.4) | {"Market EV": np.nan}, "Underdog")
    # Archive.add_dfs stores a one-sided Underdog rung at its full payout's break-even
    # (test_get_ev_robustness pins that write).
    assert rec["Market Prob"] == pytest.approx(1 / (1.4 * UNDERDOG_BOOST_BASELINE))


# (player, raw Over boost, Model Over) per platform; Over always wins the side.
_BOARD = {
    "Underdog": [
        ("flat", 1.0, 0.62),
        # A raw multiplier whose full payout is 0.99x.
        ("under even", 0.99 / UNDERDOG_BOOST_BASELINE, 0.80),
        # Model Over clips to 0.90 before Win Prob is set, so the persisted Win Prob is
        # already the clipped one and the clip cannot split the two rules.
        ("clipped", 1.2, 0.95),
    ],
    "Sleeper": [
        ("in range", 1.5, 0.75),
        ("over cap", offer_records.MAX_FAVORED_PAYOUT + 0.5, 0.50),
    ],
}


def _scored(platform: str) -> pd.DataFrame:
    offers = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Date": "2026-06-03",
                "Team": "LAL",
                "Opponent": "BOS",
                "Player": player,
                "Market": "points",
                "Market Level": "player",
                "Line": 25.5,
                "Model Over": model_over,
                "Model Under": 0.05,
                "Boost_Over": boost,
                "Boost_Under": np.nan,
                "Market EV": 0.5,
                "Projection": 25.5,
                "Push Prob": 0.0,
                "Market Projection": np.nan,
                "Model Weight": 1.0,
                "Quote Source": None,
                "Quote Authenticity": None,
                "Quote Books": np.nan,
                "Quote Line": np.nan,
                "Quote Observed At": pd.NaT,
            }
            for player, boost, model_over in _BOARD[platform]
        ]
    )
    records = offer_records.finalize_records(
        offers, "NBA", platform, "NegBin", 0.5, 1.0, None, 1.0, "test-version"
    )
    return pd.DataFrame(records).assign(Platform=platform)


def test_annotate_recomputes_the_board_kelly():
    board = pd.concat([_scored(platform) for platform in _BOARD], ignore_index=True)
    underdog = board["Platform"] == "Underdog"
    persisted = board.assign(
        Boost=board["Boost"].where(~underdog, board["Boost"] / UNDERDOG_BOOST_BASELINE)
    )

    annotated = annotate_offer_outcomes(persisted)

    np.testing.assert_allclose(annotated["Kelly"], board["Kelly"], rtol=0, atol=1e-12)
    zeroed = board.set_index("Player")["Kelly"].eq(0)
    assert sorted(zeroed[zeroed].index) == ["over cap", "under even"]
