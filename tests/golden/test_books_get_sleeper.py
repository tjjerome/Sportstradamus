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
from http import HTTPStatus

import pytest
import requests

from sportstradamus.books import sleeper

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

    assert sleeper.get_sleeper() == _EXPECTED


def test_get_sleeper_skips_prop_whose_game_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sleeper, "requests", _FakeRequests)

    offers = sleeper.get_sleeper()

    assert "Blocks" not in offers["NBA"]
    assert offers == _EXPECTED


@pytest.mark.parametrize("error", [requests.Timeout, requests.ConnectionError])
def test_get_sleeper_retries_a_timed_out_or_dropped_feed(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    """The games feed fails in transit, then answers on the last try: the board still builds.

    Every GET reads for ``SLEEPER_TIMEOUT_S``, not the shared 60 s the slow origin outran.
    """
    calls: list[str] = []

    def get(url, timeout=None):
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


@pytest.mark.parametrize(
    ("player_code", "home", "away", "team", "opponent"),
    [
        ("WSH", "WSH", "NYR", "WAS", "NYR"),
        ("WSH", "NYR", "WSH", "WAS", "NYR"),
        ("NYR", "WSH", "NYR", "NYR", "WAS"),
        ("NYR", "NYR", "WSH", "NYR", "WAS"),
    ],
)
def test_sleeper_opponent_of_a_remapped_team_code(
    player_code: str, home: str, away: str, team: str, opponent: str
) -> None:
    """A team whose code is remapped (WSH to WAS) is never its own opponent, home or away."""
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
    players = {"p1": {"first_name": "Tom", "last_name": "Wilson", "team": player_code}}
    prop = {
        "subject_id": "p1",
        "game_id": "g1",
        "wager_type": "Goals",
        "options": [
            {"outcome": "over", "outcome_value": 0.5, "payout_multiplier": 1.0},
            {"outcome": "under", "outcome_value": 0.5, "payout_multiplier": 1.0},
        ],
    }

    (offer,) = sleeper._sleeper_prop_offers(prop, players, "NHL", games)

    assert (offer["Team"], offer["Opponent"]) == (team, opponent)
