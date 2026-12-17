"""Characterization of ``books.sleeper.get_sleeper`` — the Sleeper payload parser.

``get_sleeper`` is network-bound and stubbed (``-> dict``) in the integration
suite, so it has no behavioral coverage. This pins its output on a hand-built
payload that exercises every parse seam — the games map (dict-form vs
string-form team metadata), the ``available`` + ``alt`` line merge, per-line
outcome padding (over-only and under-only), opponent resolution, the
unknown-player skip, and the missing-game skip — so the CC-19 decomposition
can be proven behavior preserving. A second test pins the opponent of a team
whose code ``ABBR_MAP`` remaps; two more pin the fetch's retry of a timed-out feed.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http import HTTPStatus
from urllib.parse import parse_qs, urlparse

import pytest
import requests

from sportstradamus.books import sleeper
from sportstradamus.books.game_quotes import write_game_quote

_PLAYERS_NBA = {
    "p1": {"first_name": "LeBron", "last_name": "James", "team": "LAL"},
    "p2": {"first_name": "Jayson", "last_name": "Tatum", "team": "BOS"},
}

_GAMES = [
    {
        "sport": "NBA",
        "game_id": "g1",
        "metadata": {"home_team": {"team": "LAL"}, "away_team": "BOS"},
        "date": "2026-06-03",
    },
]

_AVAILABLE = [
    {
        "sport": "NBA",
        "subject_id": "p1",
        "game_id": "g1",
        "wager_type": "Points",
        "options": [
            {"outcome": "over", "outcome_value": 25.5, "payout_multiplier": 1.0},
            {"outcome": "under", "outcome_value": 25.5, "payout_multiplier": 1.2},
        ],
    },
    {
        "sport": "NBA",
        "subject_id": "p2",
        "game_id": "g1",
        "wager_type": "Rebounds",
        "options": [
            {"outcome": "over", "outcome_value": 8.5, "payout_multiplier": 0.9},
        ],
    },
    {
        "sport": "NBA",
        "subject_id": "ZZZ",
        "game_id": "g1",
        "wager_type": "Points",
        "options": [
            {"outcome": "over", "outcome_value": 1.5, "payout_multiplier": 1.0},
        ],
    },
    {
        "sport": "NBA",
        "subject_id": "p2",
        "game_id": "g9",
        "wager_type": "Blocks",
        "options": [
            {"outcome": "over", "outcome_value": 1.5, "payout_multiplier": 1.0},
            {"outcome": "under", "outcome_value": 1.5, "payout_multiplier": 1.0},
        ],
    },
]

_ALT = [
    {
        "sport": "NBA",
        "subject_id": "p1",
        "game_id": "g1",
        "wager_type": "Assists",
        "options": [
            {"outcome": "under", "outcome_value": 5.5, "payout_multiplier": 1.1},
        ],
    },
]

_ROUTES = {
    sleeper.SLEEPER_AVAILABLE_URL: _AVAILABLE,
    sleeper.SLEEPER_ALT_URL: _ALT,
    sleeper.SLEEPER_GAMES_URL: _GAMES,
    sleeper.SLEEPER_PLAYERS_URL.format(league="NBA"): _PLAYERS_NBA,
}


class _FakeResponse:
    def __init__(self, payload):
        self.status_code = HTTPStatus.OK
        self._payload = payload

    def json(self):
        # requests parses a fresh object per call. Handing back the shared fixture
        # lets get_sleeper's ``res.extend(alt)`` append to it permanently, so a
        # second call in the same module would see the alt lines twice.
        return copy.deepcopy(self._payload)


class _FakeRequests:
    @staticmethod
    def get(url, timeout=None):
        return _FakeResponse(_ROUTES[url])


_EXPECTED = {
    "NBA": {
        "Points": [
            {
                "Player": "Lebron James",
                "League": "NBA",
                "Team": "LAL",
                "Opponent": "BOS",
                "Date": "2026-06-03",
                "Market": "Points",
                "Market Level": "player",
                "Line": 25.5,
                "Boost_Over": 1.0,
                "Boost_Under": 1.2,
            },
        ],
        "Rebounds": [
            {
                "Player": "Jayson Tatum",
                "League": "NBA",
                "Team": "BOS",
                "Opponent": "LAL",
                "Date": "2026-06-03",
                "Market": "Rebounds",
                "Market Level": "player",
                "Line": 8.5,
                "Boost_Over": 0.9,
                "Boost_Under": 0.0,
            },
        ],
        "Assists": [
            {
                "Player": "Lebron James",
                "League": "NBA",
                "Team": "LAL",
                "Opponent": "BOS",
                "Date": "2026-06-03",
                "Market": "Assists",
                "Market Level": "player",
                "Line": 5.5,
                "Boost_Over": 0.0,
                "Boost_Under": 1.1,
            },
        ],
    },
}


def test_get_sleeper_parses_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sleeper, "requests", _FakeRequests)

    offers = sleeper.get_sleeper()

    # The Blocks prop's game is missing from the games feed: it is skipped.
    assert "Blocks" not in offers["NBA"]
    assert offers == _EXPECTED


def test_sleeper_manual_team_pick_requires_a_current_all_in_quote(monkeypatch, tmp_path) -> None:
    now = datetime.now(UTC)
    commence = now + timedelta(hours=1)
    quotes = tmp_path / "game_line_quotes.json"
    monkeypatch.setattr(sleeper, "GAME_QUOTES_PATH", quotes)
    monkeypatch.setattr(sleeper, "requests", _FakeRequests)
    selection = {
        "League": "NBA",
        "Team": "LAL",
        "Opponent": "BOS",
        "Date": commence.date().isoformat(),
        "Commence": commence.isoformat(),
        "Game Market": "moneyline",
        "Game Window": "full",
        "Game Outcome": "not_home",
        "Game Tie": "win",
        "Line": 0,
        "Platform Game ID": "game1",
        "Game Option ID": "home-wins-no",
    }
    for quoted_at, expected in ((now - timedelta(hours=1), 0), (now, 2.0)):
        write_game_quote(
            quotes,
            "Sleeper",
            selection,
            cost=Decimal("0.50"),
            payout=Decimal("1"),
            quoted_at=quoted_at,
        )
        offers = sleeper.get_sleeper()
        assert offers["NBA"]["Points"] == _EXPECTED["NBA"]["Points"]
        (pick,) = offers["NBA"]["full moneyline not_home win"]
        assert pick["Boost_Over"] == expected
        if expected:
            assert pick["Game Cost"] == Decimal("0.50")


def test_get_sleeper_prices_public_team_contracts_only_after_a_matching_preview(
    monkeypatch, tmp_path
) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    start = now + timedelta(hours=1)
    start_ms = int(start.timestamp() * 1000)
    quotes = tmp_path / "game_line_quotes.json"
    monkeypatch.setattr(sleeper, "GAME_QUOTES_PATH", quotes)
    game = {
        "sport": "nba",
        "game_id": "game1",
        "status": "pre_game",
        "date": start.date().isoformat(),
        "start_time": start_ms,
        "metadata": {
            "home_team": "LAL",
            "away_team": "BOS",
            "contract_event_ids": "event1,event2,event3,event4",
        },
    }
    market = {
        "market_id": "m1",
        "status": "active",
        "subject_id": "LAL",
        "yes_ask_dec": "59",
        "yes_bid_dec": "57",
        "no_ask_dec": "43",
        "no_bid_dec": "41",
        "updated_at": int(now.timestamp() * 1000),
    }
    event = {
        "sport": "nba",
        "game_id": "game1",
        "event_id": "event1",
        "status": "active",
        "provider_id": "KXNBAGAME-26DEC16BOSLAL",
        "market_type": "moneyline",
        "expected_start_time": start_ms,
        "display_data": {"home_id": "LAL", "away_id": "BOS"},
        "markets": [market, market | {"market_id": "m2", "status": "closed"}],
    }
    spread = event | {
        "event_id": "event3",
        "provider_id": "KXNBASPREAD-26DEC16BOSLAL",
        "market_type": "spread",
        "markets": [market | {"market_id": "m3", "subject_id": "BOS", "line": -4.5}],
    }
    total = event | {
        "event_id": "event4",
        "provider_id": "KXNBATOTAL-26DEC16BOSLAL",
        "market_type": "total",
        "markets": [market | {"market_id": "m4", "subject_id": None, "line": 224.5}],
    }

    def get(url, timeout=None):
        if url.startswith(sleeper.SLEEPER_EVENTS_URL):
            assert 0 < timeout <= sleeper._EVENT_BUDGET_S
            assert parse_qs(urlparse(url).query) == {
                "ids[]": ["event1", "event2", "event3", "event4"]
            }
            wrong_game = event | {"event_id": "event2", "game_id": "somewhere-else"}
            return _FakeResponse([event, wrong_game, spread, total])
        if url == sleeper.SLEEPER_GAMES_URL:
            return _FakeResponse([*_GAMES, game])
        return _FakeResponse(_ROUTES[url])

    monkeypatch.setattr(sleeper.requests, "get", get)
    offers = sleeper.get_sleeper()["NBA"]
    (yes,) = offers["full moneyline home loss"]
    (no,) = offers["full moneyline not_home win"]
    assert yes["Game Option ID"] == "m1:yes" and no["Game Option ID"] == "m1:no"
    assert (yes["Game Fair Prob"], no["Game Fair Prob"]) == (0.58, 0.42)
    assert (yes["Game Raw Price"], no["Game Raw Price"]) == ("0.59", "0.43")
    assert (yes["Game Public Cost"], no["Game Public Cost"]) == ("0.61", "0.45")
    assert yes["Game Price Observed At"] == now.isoformat()
    assert yes["Game Combinable"] is None and yes["Boost_Over"] == 0.0
    (away,) = offers["full spread away loss"]
    (over,) = offers["full total over loss"]
    assert (away["Line"], away["Game Option ID"]) == (4.5, "m3:yes")
    assert (over["Line"], over["Game Option ID"]) == (224.5, "m4:yes")
    write_game_quote(quotes, "Sleeper", yes, cost=Decimal("0.62"), payout=Decimal(1), quoted_at=now)
    (fresh,) = sleeper.get_sleeper()["NBA"]["full moneyline home loss"]
    assert fresh["Game Cost"] == Decimal("0.62") and fresh["Game Public Cost"] == "0.61"

    monkeypatch.setattr(sleeper, "_EVENT_BUDGET_S", 0)
    assert sleeper.get_sleeper()["NBA"]["Points"] == _EXPECTED["NBA"]["Points"]


def test_get_sleeper_retries_a_timed_out_or_dropped_feed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The games feed fails in transit, then answers on the last try: the board still builds.

    Every GET reads for ``SLEEPER_TIMEOUT_S``, not the shared 60 s the slow origin outran.
    """
    for error in (requests.Timeout, requests.ConnectionError):
        calls: list[str] = []

        def get(url, timeout=None, error=error, calls=calls):
            assert timeout == sleeper.SLEEPER_TIMEOUT_S
            calls.append(url)
            if url == sleeper.SLEEPER_GAMES_URL and calls.count(url) < sleeper.SLEEPER_ATTEMPTS:
                raise error
            return _FakeResponse(_ROUTES[url])

        monkeypatch.setattr(sleeper.requests, "get", get)

        assert sleeper.get_sleeper() == _EXPECTED
        assert calls.count(sleeper.SLEEPER_GAMES_URL) == sleeper.SLEEPER_ATTEMPTS


def test_get_sleeper_raises_once_every_try_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sustained outage stays loud: the last try's timeout propagates for the job's alert."""
    calls: list[str] = []

    def get(url, timeout=None):
        calls.append(url)
        raise requests.Timeout

    monkeypatch.setattr(sleeper.requests, "get", get)

    with pytest.raises(requests.Timeout):
        sleeper.get_sleeper()
    assert len(calls) == sleeper.SLEEPER_ATTEMPTS


def test_sleeper_opponent_of_a_remapped_team_code() -> None:
    """A team whose code is remapped (WSH to WAS) is never its own opponent, home or away."""
    players = {"p1": {"first_name": "Tom", "last_name": "Wilson"}}
    prop = {
        "subject_id": "p1",
        "game_id": "g1",
        "wager_type": "Goals",
        "options": [
            {"outcome": "over", "outcome_value": 0.5, "payout_multiplier": 1.0},
            {"outcome": "under", "outcome_value": 0.5, "payout_multiplier": 1.0},
        ],
    }
    for player_code, home, away, team, opponent in (
        ("WSH", "WSH", "NYR", "WAS", "NYR"),
        ("WSH", "NYR", "WSH", "WAS", "NYR"),
        ("NYR", "WSH", "NYR", "NYR", "WAS"),
        ("NYR", "NYR", "WSH", "NYR", "WAS"),
    ):
        games = sleeper._sleeper_games_map(
            [
                {
                    "sport": "NHL",
                    "game_id": "g1",
                    "metadata": {"home_team": home, "away_team": away},
                    "date": "2026-10-11",
                }
            ]
        )
        players["p1"]["team"] = player_code

        (offer,) = sleeper._sleeper_prop_offers(prop, players, "NHL", games)

        assert (offer["Team"], offer["Opponent"]) == (team, opponent)
