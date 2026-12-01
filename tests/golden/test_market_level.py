"""A line's level: where each kind of line is scored, and how its level reaches the board.

Underdog's appearance type stamps ``Market Level`` where a line is scraped
(``test_books_get_ud.py``). ``process_offers`` routes on it: a player's markets go to
``score_league``, every other level to ``score_team_offers``, the seam the team-market pricer
fills. The level then rides each record into the board's snapshot and the history.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pandas as pd
import pytest

from sportstradamus import history_schema
from sportstradamus.helpers import stat_map
from sportstradamus.model import offer_records, serve
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.prediction import cli, persist, scoring
from tests.golden.test_offer_records_kelly import _finalize_all, _row, _StubArchive

_BOOK = "Underdog"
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


class _ArchiveRecorder:
    """Stands in for the serve module's ``LazyArchive``, keeping every ``add_dfs`` batch."""

    def __init__(self):
        self.calls = []

    def add_dfs(self, offers, platform, key):
        self.calls.append((platform, key, list(offers)))

    @property
    def markets(self):
        return sorted({offer["Market"] for _, _, batch in self.calls for offer in batch})


@pytest.fixture
def recorder(monkeypatch):
    monkeypatch.setattr(serve, "archive", _ArchiveRecorder())
    return serve.archive


@pytest.fixture
def seen(monkeypatch):
    """Both scorers return one record each and log their calls; the stamp and the
    correlation log the records they are handed."""
    log = {"calls": [], "stamped": [], "correlated": []}

    def score_league(league, markets, stats, book, pbar):
        log["calls"].append(("player", league, markets))
        return [{"Player": "Ann"}]

    def score_team_offers(league, markets, platform):
        log["calls"].append(("team", league, markets, platform))
        return [{"Player": "BOS"}]

    def find_correlation(offers, stats, book, **sinks):
        log["correlated"].extend(offers)
        return pd.DataFrame(offers), pd.DataFrame()

    monkeypatch.setattr(scoring, "score_league", score_league)
    monkeypatch.setattr(scoring, "score_team_offers", score_team_offers)
    monkeypatch.setattr(
        scoring, "stamp_records", lambda records, *args: log["stamped"].extend(records)
    )
    monkeypatch.setattr(scoring, "find_correlation", find_correlation)
    return log


def test_a_slate_splits_by_level_between_the_two_scorers(seen):
    markets = _slate()["NBA"]

    scoring.process_offers({"NBA": markets}, _BOOK, {}, scored_at=_SCORED_AT)

    # The team lines go first, so they are archived whatever the player scoring then does.
    assert seen["calls"] == [
        ("team", "NBA", {label: markets[label] for label in _TEAM_LABELS}, _BOOK),
        ("player", "NBA", {"points": markets["points"]}),
    ]
    # What either scorer returns is stamped and correlated, a team's records with the rest.
    for handed in (seen["stamped"], seen["correlated"]):
        assert sorted(record["Player"] for record in handed) == ["Ann", "BOS"]


@pytest.mark.parametrize(
    ("labels", "scorer"),
    [(["points"], "player"), (_TEAM_LABELS, "team")],
    ids=["only_player_lines", "only_team_lines"],
)
def test_a_slate_of_one_level_calls_only_its_scorer(seen, labels, scorer):
    markets = {label: lines for label, lines in _slate()["NBA"].items() if label in labels}

    scoring.process_offers({"NBA": markets}, _BOOK, {}, scored_at=_SCORED_AT)

    assert [call[0] for call in seen["calls"]] == [scorer]


def test_a_line_goes_by_its_own_level_not_its_markets(seen):
    markets = {"points": [_offer("Ann", "points", "player"), _offer("BOS", "points", "team")]}

    scoring.process_offers({"NBA": markets}, _BOOK, {}, scored_at=_SCORED_AT)

    assert [
        (call[0], [offer["Player"] for offer in call[2]["points"]]) for call in seen["calls"]
    ] == [
        ("team", ["BOS"]),
        ("player", ["Ann"]),
    ]


def test_team_lines_are_archived_before_player_scoring_can_raise(monkeypatch, recorder):
    def crash(*args):
        raise RuntimeError("player scoring crashed")

    monkeypatch.setattr(scoring, "score_league", crash)

    with pytest.raises(RuntimeError, match="player scoring crashed"):
        scoring.process_offers(_slate(), _BOOK, {}, scored_at=_SCORED_AT)

    assert recorder.markets == _TEAM_LABELS


def test_the_team_hook_archives_every_offer_and_prices_none(recorder, caplog):
    markets = {label: lines for label, lines in _slate()["NBA"].items() if label in _TEAM_LABELS}
    markets["team points"].append(_offer("NYK", "team points", "team"))

    with caplog.at_level(logging.INFO, logger="log"):
        records = scoring.score_team_offers("NBA", markets, _BOOK)

    assert records == []
    assert recorder.markets == _TEAM_LABELS
    assert sorted(len(batch) for _, _, batch in recorder.calls) == [1, 1, 2]
    assert all(call[:2] == (_BOOK, stat_map[_BOOK]) for call in recorder.calls)
    # One line a call, however many markets it holds.
    assert caplog.text.count("NBA: 4 team-level offers wait for their pricer") == 1


class _Bar:
    """Stands in for ``tqdm``: the total it was opened with and what was ticked off it."""

    def __init__(self, total):
        self.total, self.ticked = total, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def update(self, n):
        self.ticked += n


def test_every_offer_of_every_level_is_ticked_off_the_progress_bar(monkeypatch, recorder):
    bars = []

    def open_bar(total, **kwargs):
        bars.append(_Bar(total))
        return bars[-1]

    monkeypatch.setattr(scoring, "tqdm", open_bar)
    monkeypatch.setattr(serve.odds_budget, "season_opener", lambda league: None)
    monkeypatch.setattr(serve, "_score_market", lambda *args: [])
    monkeypatch.setattr(
        scoring, "find_correlation", lambda *args, **kwargs: (pd.DataFrame(), pd.DataFrame())
    )
    nba = SimpleNamespace(get_depth=lambda *args: None, get_volume_stats=lambda *args, **kw: None)

    scoring.process_offers(_slate(), _BOOK, {"NBA": nba}, scored_at=_SCORED_AT)

    (bar,) = bars
    assert (bar.total, bar.ticked) == (4, 4)
    # The player line was archived by score_league, the team lines by the hook.
    assert recorder.markets == [*_TEAM_LABELS[:2], "points", "team points"]


def test_a_non_player_line_keeps_its_raw_label_where_the_map_has_none():
    offers = pd.DataFrame(
        [
            {"League": "NHL", "Market": "Assists", "Market Level": "player"},
            {"League": "NBA", "Market": "team points", "Market Level": "team"},
            {"League": "NBA", "Market": "match spread", "Market Level": "matchup"},
            {"League": "NBA", "Market": "match nba_1h_moneyline", "Market Level": "game"},
        ]
    )

    named = cli._name_markets(offers, _BOOK)

    assert named[["Market", "Stat"]].values.tolist() == [
        ["AST", "assists"],
        ["team points", "team points"],
        ["match spread", "match spread"],
        ["match nba_1h_moneyline", "match nba_1h_moneyline"],
    ]


def test_a_player_market_the_map_lacks_stays_unnamed():
    offers = pd.DataFrame([{"League": "NBA", "Market": "unlisted stat", "Market Level": "player"}])

    named = cli._name_markets(offers, _BOOK)

    assert named[["Market", "Stat"]].isna().all(axis=None)


def test_a_non_player_label_the_map_names_is_named_by_it(monkeypatch):
    monkeypatch.setitem(stat_map[_BOOK], "team points", "TEAM_PTS")
    offers = pd.DataFrame([{"League": "NBA", "Market": "team points", "Market Level": "team"}])

    named = cli._name_markets(offers, _BOOK)

    assert named.loc[0, "Market"] == "TEAM_PTS"


def test_a_record_keeps_the_level_of_the_offer_it_scored(monkeypatch):
    monkeypatch.setattr(offer_records, "archive", _StubArchive())
    rows = [_row("Ann", 0.6, 0.1, 1.5), _row("BOS", 0.6, 0.1, 1.5) | {"Market Level": "team"}]

    records = _finalize_all(rows, "Sleeper")

    assert {record["Player"]: record["Market Level"] for record in records} == {
        "Ann": "player",
        "BOS": "team",
    }


def test_the_board_snapshot_keeps_the_level_and_lists_every_column_once():
    leg = {"Player": "BOS", "Market": "team points", "Market Level": "team", "Model EV": 1.1}

    snapshot = persist._normalize_offers(pd.DataFrame([leg | {"EV": 1.0}]))

    assert snapshot["Market Level"].tolist() == ["team"]
    # A column listed twice would make the frame unwritable as parquet.
    assert len(persist._OFFER_KEEP_COLS) == len(set(persist._OFFER_KEEP_COLS))


def test_a_scored_record_carries_the_level_history_stores():
    assert "Market Level" in SCORED_RECORD_COLS
    assert history_schema.PREDICTION_LEVEL_COLS.count("Market Level") == 1
    assert history_schema.HISTORY_COLS.count("Market Level") == 1
    # The writer selects HISTORY_COLS off the scored frame, so each prediction-level column
    # has to be one a record carries.
    assert set(history_schema.PREDICTION_LEVEL_COLS) <= set(SCORED_RECORD_COLS)
