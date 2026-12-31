"""Characterization of ``books.underdog.get_ud`` — the Underdog scraper.

``get_ud`` is network-bound and stubbed (``-> dict``) in the integration suite,
so this pins its output and its request plan on hand-built payloads. The feed
(list containers) carries a two-sided line with alternates, an MLB fantasy line,
a combo player, a suspended line, a season future with no game, a one-sided
line whose other side is suspended, and a solo-game line in an unmodeled
league. The NBA lobby payload (dict containers) carries a team total, a spread,
a moneyline, a yes/no line, a three-way period moneyline, a game total, a yes/no
game prop, a suspended line, a live line and a mass-option line. One lobby read per
modeled league in the feed asks for all four team and game categories; only the NBA
player line qualifies for an alternate-line fetch. The feed's NBA game title is listed
away-first so the lobby ``teams`` dict, not the title, must set the sides; the MLB lobby
answers empty so its sides come from the title. A copy of the feed with every
side at the app's decimal price drives the even-pick check, its line floor
patched down to the feed's four priced lines. A capture run adds, after the
alternate-line read, one read per PickemStat pill a modeled league's line in a
listed game points at (NBA and MLB; the NHL line's game is missing and tennis
has no model) and one of the lineup-status decode. The last tests pin ``Scrape``, the HTTP client under the
scrapers, fetching through a ScrapeOps outage on a static browser header.
"""

from __future__ import annotations

import json
import logging
import time
import types
from datetime import UTC, datetime, timedelta
from http import HTTPStatus

import pandas as pd
import pytest
import requests

from sportstradamus.books import underdog
from sportstradamus.collectors import capture
from sportstradamus.helpers import scraping
from sportstradamus.helpers.scraping import BROWSER_USER_AGENT, Scrape

_SCHEDULED = "2026-06-03T23:00:00Z"


def _line(line_id, appearance_id, stat, display_stat, stat_value, options, **flags):
    return {
        "id": line_id,
        "over_under_id": f"ou-{line_id}",
        "status": flags.get("status", "active"),
        "live_event": flags.get("live", False),
        "stat_value": stat_value,
        "over_under": {
            "has_alternates": flags.get("alternates", False),
            "appearance_stat": {
                "appearance_id": appearance_id,
                "pickem_stat_id": flags.get("pill"),
                "stat": stat,
                "display_stat": display_stat,
            },
        },
        "options": [
            {"choice": choice, "payout_multiplier": multiplier, "status": status}
            for choice, multiplier, status in options
        ],
    }


_EVEN = [("higher", "1.0", "active"), ("lower", "1.0", "active")]

_FEED = {
    "players": [
        {"id": "p1", "first_name": "LeBron", "last_name": "James", "sport_id": "NBA"},
        {"id": "p2", "first_name": "Jayson", "last_name": "Tatum", "sport_id": "NBA"},
        {"id": "p3", "first_name": "Aaron", "last_name": "Judge", "sport_id": "MLB"},
        {
            "id": "p4",
            "first_name": "LeBron James",
            "last_name": "+ Jayson Tatum",
            "sport_id": "NBACOMBOS",
        },
        {"id": "p5", "first_name": "Connor", "last_name": "McDavid", "sport_id": "NHL"},
        {"id": "p6", "first_name": "Novak", "last_name": "Djokovic", "sport_id": "TENNIS"},
    ],
    "games": [
        # Listed away-first, as esports titles are: the NBA lobby's teams dict,
        # read before the feed is parsed, decides the sides, not the title.
        {
            "id": 1,
            "home_team_id": "t1",
            "away_team_id": "t2",
            "sport_id": "NBA",
            "abbreviated_title": "BOS vs LAL",
            "scheduled_at": _SCHEDULED,
        },
        {
            "id": 2,
            "home_team_id": "t3",
            "away_team_id": "t4",
            "sport_id": "MLB",
            "abbreviated_title": "HOU @ NYY",
            "scheduled_at": _SCHEDULED,
        },
    ],
    "solo_games": [
        {"id": 3, "title": "Djokovic vs Alcaraz", "sport_id": "TENNIS", "scheduled_at": _SCHEDULED},
    ],
    "appearances": [
        {"id": "a1", "type": "Player", "player_id": "p1", "team_id": "t1", "match_id": 1},
        {"id": "a2", "type": "Player", "player_id": "p2", "team_id": "t2", "match_id": 1},
        {"id": "a3", "type": "Player", "player_id": "p3", "team_id": "t3", "match_id": 2},
        {"id": "a4", "type": "Player", "player_id": "p4", "team_id": "t1", "match_id": 1},
        {"id": "a5", "type": "Player", "player_id": "p5", "team_id": "t5", "match_id": 99},
        {"id": "a6", "type": "Player", "player_id": "p6", "team_id": None, "match_id": 3},
    ],
    "over_under_lines": [
        _line(
            "f1",
            "a1",
            "points",
            "Points",
            "25.5",
            [("higher", "1.0", "active"), ("lower", "1.2", "active")],
            alternates=True,
            pill="nba-points",
        ),
        _line("f2", "a3", "fantasy_points", "Fantasy Points", "7.5", _EVEN, pill="mlb-fantasy"),
        _line("f3", "a4", "points", "Points", "50.5", _EVEN, alternates=True, pill="nba-points"),
        _line("f4", "a5", "points", "Points", "120.5", _EVEN, alternates=True, pill="nhl-points"),
        _line("f5", "a2", "rebounds", "Rebounds", "8.5", _EVEN, status="suspended"),
        _line(
            "f6",
            "a2",
            "technical_fouls",
            "Technical Fouls",
            "0.5",
            [("higher", "1.9", "active"), ("lower", "1.5", "suspended")],
            alternates=True,
        ),
        _line("f7", "a6", "aces", "Aces", "8.5", _EVEN, alternates=True, pill="tennis-aces"),
    ],
}

# The feed had ``payout_multiplier`` moved to the decimal price the app shows
# (docs/underdog_api.md §7.4): every side at an even pick's 1.87, none left at 1.0.
_DECIMAL_FEED = {
    **_FEED,
    "over_under_lines": [
        {**line, "options": [{**option, "payout_multiplier": "1.87"} for option in line["options"]]}
        for line in _FEED["over_under_lines"]
    ],
}
# f1, f2, f6 and f7, the feed lines ``get_ud`` prices: the combo, season-future and
# suspended lines are dropped, and the lobby's five lines are not the feed's.
_FEED_LINES = 4

_NBA_LOBBY = {
    "teams": {"t1": {"id": "t1", "abbr": "LAL"}, "t2": {"id": "t2", "abbr": "BOS"}},
    "players": {},
    "games": {
        "1": {
            "id": 1,
            "home_team_id": "t1",
            "away_team_id": "t2",
            "sport_id": "NBA",
            "abbreviated_title": "BOS @ LAL",
            "scheduled_at": _SCHEDULED,
        }
    },
    "appearances": {
        "m1": {"id": "m1", "type": "Match", "player_id": None, "team_id": None, "match_id": 1},
        "h1": {"id": "h1", "type": "Team", "player_id": None, "team_id": "t1", "match_id": 1},
        "v1": {"id": "v1", "type": "Team", "player_id": None, "team_id": "t2", "match_id": 1},
    },
    "over_under_lines": {
        "c1": _line(
            "c1",
            "h1",
            "team_total_points",
            "Team Total Points",
            "112.5",
            [("higher", "0.9", "active"), ("lower", "1.0", "active")],
        ),
        "c2": _line(
            "c2",
            "m1",
            "spread",
            "Spread",
            "-3.5",
            [("away", "0.95", "active"), ("home", "0.95", "active")],
        ),
        "c3": _line(
            "c3",
            "m1",
            "moneyline",
            "Moneyline",
            None,
            [("away", "1.3", "active"), ("home", "0.7", "active")],
        ),
        "c4": _line(
            "c4",
            "v1",
            "team_first_basket",
            "First Basket",
            None,
            [("yes", "1.5", "active"), ("no", "0.5", "active")],
        ),
        "c5": _line(
            "c5",
            "m1",
            "period_1_moneyline",
            "1Q Moneyline",
            None,
            [("away", "1.2", "active"), ("draw", "4.0", "active"), ("home", "0.8", "active")],
        ),
        "c6": _line(
            "c6", "h1", "team_total_points", "Team Total Points", "110.5", _EVEN, status="suspended"
        ),
        "c7": _line("c7", "m1", "points", "Total Points", "225.5", _EVEN, live=True),
        "c9": _line("c9", "m1", "points", "Total Points", "225.5", _EVEN),
        "c10": _line(
            "c10",
            "m1",
            "overtime_yes_no",
            "Overtime",
            None,
            [("yes", "1.5", "active"), ("no", "0.5", "active")],
        ),
        # A mass-option market: yes / no repeated once per outcome in one line.
        "c8": _line(
            "c8",
            "m1",
            "winning_margin",
            "Winning Margin",
            None,
            [
                ("yes", "2.0", "active"),
                ("no", "0.8", "active"),
                ("yes", "3.0", "active"),
                ("no", "0.6", "active"),
            ],
        ),
    },
}

_ALT_F1 = {
    "projections": [
        {
            "id": "main",
            "is_main": True,
            "stat_value": "25.5",
            "options": [
                {"choice": "higher", "payout_multiplier": "1.0", "status": "active"},
                {"choice": "lower", "payout_multiplier": "1.2", "status": "active"},
            ],
        },
        {
            "id": "rung-high",
            "is_main": False,
            "stat_value": "30.5",
            "options": [{"choice": "higher", "payout_multiplier": "2.5", "status": "active"}],
        },
        {
            "id": "rung-low",
            "is_main": False,
            "stat_value": "20.5",
            "options": [
                {"choice": "higher", "payout_multiplier": "0.6", "status": "active"},
                {"choice": "lower", "payout_multiplier": "2.0", "status": "suspended"},
            ],
        },
    ]
}


def _core_url(sport: str) -> str:
    return (
        f"{underdog.UD_LOBBY_URL}/match_grouped_lines?sport_id={sport}&include_live=true"
        "&market_categories%5B%5D=core&market_categories%5B%5D=partial_core"
        "&market_categories%5B%5D=team_prop&market_categories%5B%5D=misc"
        # The state config and product experience every lobby read carries
        # (docs/underdog_api.md §5).
        "&product=fantasy"
        "&product_experience_id=b34dfd93-d0e8-4da3-8bf4-45c15c548dec"
        "&state_config_id=16fa6ed3-ea21-4654-bcee-fb32d2f31357"
    )


_ALT_F1_URL = underdog.UD_ALT_LINES_URL.format(over_under_id="ou-f1")


def _pill_url(sport: str, stat_id: str) -> str:
    return underdog.UD_PILL_URL.format(sport=sport, stat_id=stat_id)


# The run's Scored At, naive UTC, with the microseconds a real stamp carries.
_SCORED_AT = pd.Timestamp("2026-06-03 21:50:07.123456")
_NBA_PILL = {
    "lines": [
        {"over_under_line_id": "f1", "appearance_id": "a1", "entry_count": "1.2K", "header": "Pts"}
    ]
}
_STATUSES = {"lineup_statuses": [{"id": "s-q", "abbr": "Q", "display": "QUESTIONABLE"}]}
# The MLB pill answers empty: its rows are lost, the NBA pill's still land.
_CAPTURE_ROUTES = {
    underdog.UD_LINES_URL: _FEED,
    _core_url("MLB"): {},
    _core_url("NBA"): _NBA_LOBBY,
    _pill_url("MLB", "mlb-fantasy"): {},
    _pill_url("NBA", "nba-points"): _NBA_PILL,
    underdog.UD_LINEUP_STATUSES_URL: _STATUSES,
}


class _FakeScraper:
    def __init__(self, routes: dict):
        self.routes = routes
        self.calls: list[str] = []

    def get(self, url):
        self.calls.append(url)
        return self.routes[url]


class _FakeResponse:
    def __init__(self, payload):
        self.status_code = HTTPStatus.OK
        self._payload = payload

    def json(self):
        return self._payload


class _FakeSession:
    calls: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, timeout=None):
        _FakeSession.calls.append(url)
        return _FakeResponse({_ALT_F1_URL: _ALT_F1, **_CAPTURE_ROUTES}[url])


class _FakeRequests:
    RequestException = Exception
    Session = _FakeSession


def _offer(player, league, team, opponent, market, line, over, under, level="player", match=None):
    offer = {
        "Player": player,
        "League": league,
        "Team": team,
        "Opponent": opponent,
        "Date": "2026-06-03",
        "Commence": _SCHEDULED,
        "Market": market,
        "Market Level": level,
        "Line": line,
        "Boost_Over": over,
        "Boost_Under": under,
    }
    if match is not None:
        offer["Platform Game ID"] = str(match)
    return offer


_LEBRON = _offer("Lebron James", "NBA", "LAL", "BOS", "Points", 25.5, 1.0, 1.2, match=1)

_EXPECTED = {
    "MLB": {
        "Hitter Fantasy Points": [
            _offer(
                "Aaron Judge", "MLB", "NYY", "HOU", "Hitter Fantasy Points", 7.5, 1.0, 1.0, match=2
            )
        ],
    },
    "NBA": {
        "Points": [
            _LEBRON,
            {**_LEBRON, "Line": 30.5, "Boost_Over": 2.5, "Boost_Under": 0.0},
            {**_LEBRON, "Line": 20.5, "Boost_Over": 0.6, "Boost_Under": 0.0},
        ],
        "Technical Fouls": [
            _offer("Jayson Tatum", "NBA", "BOS", "LAL", "Technical Fouls", 0.5, 1.9, 0.0, match=1)
        ],
        "team team_total_points": [
            _offer("LAL", "NBA", "LAL", "BOS", "team team_total_points", 112.5, 0.9, 1.0, "team")
        ],
        "match spread": [
            _offer("LAL", "NBA", "LAL", "BOS", "match spread", -3.5, 0.95, 0.95, "matchup")
        ],
        "match moneyline": [
            _offer("LAL", "NBA", "LAL", "BOS", "match moneyline", 0.5, 0.7, 1.3, "matchup")
        ],
        "team team_first_basket": [
            _offer("BOS", "NBA", "BOS", "LAL", "team team_first_basket", 0.5, 1.5, 0.5, "team")
        ],
        "match period_1_moneyline": [
            _offer("LAL", "NBA", "LAL", "BOS", "match period_1_moneyline", 0.5, 0.8, 0.0, "matchup")
        ],
        "match points": [
            _offer("LAL", "NBA", "LAL", "BOS", "match points", 225.5, 1.0, 1.0, "game")
        ],
        "match overtime_yes_no": [
            _offer("LAL", "NBA", "LAL", "BOS", "match overtime_yes_no", 0.5, 1.5, 0.5, "game")
        ],
    },
    # Solo games carry no team id: the legacy quirk keeps Team empty and names
    # the home side as the opponent.
    "TENNIS": {
        "Aces": [_offer("Novak Djokovic", "TENNIS", "", "Djokovic", "Aces", 8.5, 1.0, 1.0, match=3)]
    },
}


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(underdog, "requests", _FakeRequests)
    monkeypatch.setattr(underdog, "get_mlb_pitchers", dict)
    monkeypatch.setattr(underdog, "nhl_goalies", set())
    _FakeSession.calls.clear()


def test_get_ud_parses_feed_and_lobby(monkeypatch: pytest.MonkeyPatch, offline) -> None:
    scraper = _FakeScraper(
        {underdog.UD_LINES_URL: _FEED, _core_url("MLB"): {}, _core_url("NBA"): _NBA_LOBBY}
    )
    monkeypatch.setattr(underdog, "_get_scraper", lambda: scraper)

    assert underdog.get_ud() == _EXPECTED
    assert scraper.calls == [underdog.UD_LINES_URL, _core_url("MLB"), _core_url("NBA")]
    assert _FakeSession.calls == [_ALT_F1_URL]


def test_get_ud_prices_each_posted_outcome_as_its_own_game_selection(monkeypatch, offline) -> None:
    line = _line(
        "g1",
        "m1",
        "nba_1h_moneyline",
        "1H Moneyline 3-Way",
        None,
        [("away", "1.2", "active"), ("draw", "4", "active"), ("home", "0.8", "active")],
    )
    line["provider_id"] = "udx"
    for option, raw_probability in zip(line["options"], ("0.40", "0.20", "0.45"), strict=True):
        option["raw_probability"] = raw_probability
        option["id"] = f"g1-{option['choice']}"
    lobby = {**_NBA_LOBBY, "over_under_lines": {"g1": line}}
    scraper = _FakeScraper(
        {underdog.UD_LINES_URL: _FEED, _core_url("MLB"): {}, _core_url("NBA"): lobby}
    )
    monkeypatch.setattr(underdog, "_get_scraper", lambda: scraper)

    nba = underdog.get_ud()["NBA"]
    contracts = [offer for offers in nba.values() for offer in offers if "Game Outcome" in offer]
    assert {offer["Game Outcome"] for offer in contracts} == {"home", "draw", "away"}
    assert all(offer["Game Window"] == "1h" and offer["Game Tie"] == "loss" for offer in contracts)
    assert all(offer["Line"] == 0 and offer["Boost_Over"] == 0 for offer in contracts)
    assert sum(offer["Game Fair Prob"] for offer in contracts) == pytest.approx(1)
    assert nba["1h moneyline draw loss"][0]["Game Option ID"] == "g1-draw"


def test_get_ud_recognizes_wnba_first_half_contract_names(monkeypatch, offline) -> None:
    game = {
        "id": 4,
        "home_team_id": "nyl",
        "away_team_id": "lv",
        "sport_id": "WNBA",
        "abbreviated_title": "LV @ NYL",
        "scheduled_at": _SCHEDULED,
    }
    sides = [("home", "1.0", "active"), ("away", "1.0", "active")]
    lines = {
        slug: {**_line(slug, "m4", slug, slug, threshold, options), "provider_id": "udx"}
        for slug, threshold, options in (
            ("1h_moneyline", None, sides),
            ("1h_spread", "-2.5", sides),
            ("1h_total_points", "79.5", _EVEN),
        )
    }
    for line in lines.values():
        for option in line["options"]:
            option["id"] = f"{line['id']}-{option['choice']}"
    lobby = {
        "teams": {"nyl": {"id": "nyl", "abbr": "NYL"}, "lv": {"id": "lv", "abbr": "LV"}},
        "games": {"4": game},
        "players": {},
        "appearances": {"m4": {"id": "m4", "type": "Match", "match_id": 4}},
        "over_under_lines": lines,
    }
    scraper = _FakeScraper(
        {
            underdog.UD_LINES_URL: {**_FEED, "games": [*_FEED["games"], game]},
            _core_url("MLB"): {},
            _core_url("NBA"): _NBA_LOBBY,
            _core_url("WNBA"): lobby,
        }
    )
    monkeypatch.setattr(underdog, "_get_scraper", lambda: scraper)

    contracts = underdog.get_ud()["WNBA"]
    assert {key: offers[0]["Line"] for key, offers in contracts.items()} == {
        "1h moneyline home half": 0,
        "1h moneyline away half": 0,
        "1h spread home push": -2.5,
        "1h spread away push": -2.5,
        "1h total over push": 79.5,
        "1h total under push": 79.5,
    }


def test_a_team_is_named_by_its_leagues_code_whatever_underdog_calls_it(
    monkeypatch, offline
) -> None:
    """Underdog's NBA Clippers are LA and its Knicks NY; the NFL gamelog spells the Rams LAR."""
    lines = _NBA_LOBBY["over_under_lines"]
    lobby = {
        **_NBA_LOBBY,
        "teams": {"t1": {"id": "t1", "abbr": "LA"}, "t2": {"id": "t2", "abbr": "NY"}},
        "players": {
            "p1": {"id": "p1", "first_name": "Jalen", "last_name": "Brunson", "sport_id": "NBA"}
        },
        "appearances": {
            **_NBA_LOBBY["appearances"],
            "a1": {"id": "a1", "type": "Player", "player_id": "p1", "team_id": "t2", "match_id": 1},
        },
        "over_under_lines": {
            "c1": lines["c1"],
            "c3": lines["c3"],
            "p1": _line("p1", "a1", "points", "Points", "24.5", _EVEN),
        },
    }
    boards = {}
    for sport in ("NBA", "NFL"):
        routes = {
            underdog.UD_LINES_URL: {**_FEED, "over_under_lines": []},
            _core_url("NBA"): lobby,
        }
        routes = json.loads(json.dumps(routes).replace("NBA", sport))
        scraper = _FakeScraper({**routes, _core_url("MLB"): {}})
        monkeypatch.setattr(underdog, "_get_scraper", lambda scraper=scraper: scraper)
        boards[sport] = [offer for market in underdog.get_ud()[sport].values() for offer in market]

    named = [(offer["Player"], offer["Team"], offer["Opponent"]) for offer in boards["NBA"]]
    rams = {(offer["Team"], offer["Opponent"]) for offer in boards["NFL"]}

    # The home team's total, the moneyline (keyed on the home team) and a visitor's points.
    assert named == [("LAC", "LAC", "NYK"), ("LAC", "LAC", "NYK"), ("Jalen Brunson", "NYK", "LAC")]
    assert rams == {("LAR", "NY"), ("NY", "LAR")}


def test_get_ud_capture_dir_writes_the_poll(
    monkeypatch: pytest.MonkeyPatch, offline, tmp_path, caplog
) -> None:
    scraper = _FakeScraper(_CAPTURE_ROUTES)
    # One log for both clients, so the order pins the pill reads after the rung reads.
    scraper.calls = _FakeSession.calls
    monkeypatch.setattr(underdog, "_get_scraper", lambda: scraper)

    with caplog.at_level(logging.WARNING, logger="log"):
        assert underdog.get_ud(capture_dir=tmp_path, scored_at=_SCORED_AT) == _EXPECTED
    assert scraper.calls == [
        underdog.UD_LINES_URL,
        _core_url("MLB"),
        _core_url("NBA"),
        _ALT_F1_URL,
        _pill_url("MLB", "mlb-fantasy"),
        _pill_url("NBA", "nba-points"),
        underdog.UD_LINEUP_STATUSES_URL,
    ]
    lines, matches, entries = (
        pd.read_parquet(tmp_path / table / "date=2026-06-03" / "215007.parquet")
        for table in ("lines", "matches", "entry_counts")
    )
    assert set(lines["source"]) == {"feed", "lobby:NBA"}
    assert len(lines) == len(_FEED["over_under_lines"]) + len(_NBA_LOBBY["over_under_lines"])
    assert matches.empty
    assert entries[["sport_id", "over_under_line_id", "entry_count"]].values.tolist() == [
        ["NBA", "f1", "1.2K"]
    ]
    assert (pd.concat([lines["polled_at"], entries["polled_at"]]) == _SCORED_AT).all()
    assert json.loads((tmp_path / "lineup_statuses.json").read_text()) == _STATUSES
    assert "1 Underdog pills answered empty: ['MLB/mlb-fantasy']" in caplog.text


def test_get_ud_captures_alternate_game_prices_at_their_observation_time(
    monkeypatch: pytest.MonkeyPatch, offline, tmp_path
) -> None:
    line = _line("g1", "m1", "points", "Total Points", "225.5", _EVEN, alternates=True)
    line["provider_id"] = "udx"
    selections = []
    for choice, probability, decimal in (
        ("higher", "0.38", "2.44"),
        ("lower", "0.64", "1.52"),
    ):
        selection = {
            "choice": choice,
            "id": f"alt-{choice}",
            "lookup_id": f"lookup-{choice}",
            "status": "active",
            "payout_multiplier": "1.1",
            "raw_probability": probability,
            "decimal_price": decimal,
        }
        selections.append(selection)
    line["options"] = [option | {"id": f"main-{option['choice']}"} for option in selections]
    alternatives = {
        "projections": [
            {"id": "g1", "is_main": True, "stat_value": "225.5", "options": line["options"]},
            {"id": "rung-g1", "is_main": False, "stat_value": "230.5", "options": selections},
        ]
    }
    alternate_url = underdog.UD_ALT_LINES_URL.format(over_under_id=line["over_under_id"])
    base_observed = _SCORED_AT.to_pydatetime() + timedelta(seconds=2)
    alternate_observed = base_observed + timedelta(seconds=45)

    class PollClock(datetime):
        observed = base_observed

        @classmethod
        def now(cls, tz=None):
            return cls.observed.replace(tzinfo=UTC).astimezone(tz) if tz else cls.observed

    class Session(_FakeSession):
        def get(self, url, timeout=None):
            if url == alternate_url:
                PollClock.observed = alternate_observed
                self.calls.append(url)
                return _FakeResponse(alternatives)
            return super().get(url, timeout)

    lobby = {**_NBA_LOBBY, "over_under_lines": {"g1": line}}
    scraper = _FakeScraper({**_CAPTURE_ROUTES, _core_url("NBA"): lobby})
    monkeypatch.setattr(underdog, "_get_scraper", lambda: scraper)
    monkeypatch.setattr(underdog, "datetime", PollClock)
    monkeypatch.setattr(
        underdog, "requests", types.SimpleNamespace(Session=Session, RequestException=Exception)
    )

    board = underdog.get_ud(capture_dir=tmp_path, scored_at=_SCORED_AT)["NBA"]
    offers = [offer for market in board.values() for offer in market if offer.get("Line") == 230.5]
    assert {offer["Game Option ID"] for offer in offers} == {"alt-higher", "alt-lower"}
    # Each rung is priced at its own displayed payout.
    assert sorted(offer["Game Display Payout"] for offer in offers) == ["1.52", "2.44"]
    lines = pd.read_parquet(tmp_path / "lines" / "date=2026-06-03" / "215007.parquet")
    game = lines.loc[lines["over_under_id"].eq("ou-g1")].set_index("line_id")
    assert set(game.index) == {"g1", "rung-g1"}
    assert game["polled_at"].eq(_SCORED_AT).all()
    assert game.loc["g1", "observed_at"] == base_observed
    alt = game.loc["rung-g1"]
    assert alt["observed_at"] == alternate_observed
    assert alt[["source", "provider_id", "home_team", "away_team"]].tolist() == [
        "alternates",
        "udx",
        "LAL",
        "BOS",
    ]
    assert alt["stat_value"] == 230.5
    assert alt[
        ["over_option_id", "under_lookup_id", "over_raw_probability", "under_decimal_price"]
    ].tolist() == ["alt-higher", "lookup-lower", "0.38", "1.52"]
    assert _FakeSession.calls.count(alternate_url) == 1


def test_get_ud_serves_the_board_when_the_capture_fails(
    monkeypatch: pytest.MonkeyPatch, offline, tmp_path, capsys
) -> None:
    scraper = _FakeScraper(_CAPTURE_ROUTES)
    monkeypatch.setattr(underdog, "_get_scraper", lambda: scraper)

    def _fail(*args, **kwargs):
        raise OSError("capture disk full")

    # The count lives for the process: drop what an earlier test's failed capture left in it.
    capture.note_failures()
    capsys.readouterr()
    for step in ("write_poll_capture", "_ud_pills", "write_entry_capture"):
        with monkeypatch.context() as patch:
            patch.setattr(underdog, step, _fail)

            assert underdog.get_ud(capture_dir=tmp_path / step, scored_at=_SCORED_AT) == _EXPECTED
        # The failure is counted for the job's summary, where the log line never reached.
        capture.note_failures()
        assert capsys.readouterr().out == "NOTE\t1 capture not written: Underdog poll\n"
        # The line states need no request, so only a failure writing them loses them.
        written = (tmp_path / step / "lines" / "date=2026-06-03" / "215007.parquet").is_file()
        assert written == (step != "write_poll_capture")


def _scrape(monkeypatch: pytest.MonkeyPatch, feed: dict, min_lines: int) -> dict:
    """``get_ud`` on ``feed`` with the even-pick check's line floor at ``min_lines``."""
    scraper = _FakeScraper(
        {underdog.UD_LINES_URL: feed, _core_url("MLB"): {}, _core_url("NBA"): _NBA_LOBBY}
    )
    monkeypatch.setattr(underdog, "_get_scraper", lambda: scraper)
    monkeypatch.setattr(underdog, "UD_EVEN_PICK_MIN_LINES", min_lines)
    return underdog.get_ud()


def test_get_ud_uses_the_game_log_name_on_the_primary_and_alternates(monkeypatch, offline):
    first, *others = _FEED["players"]
    player = {**first, "first_name": "Deuce", "last_name": "McBride"}
    feed = {**_FEED, "players": [player, *others]}

    points = _scrape(monkeypatch, feed, _FEED_LINES)["NBA"]["Points"]

    assert {row["Player"] for row in points} == {"Miles Mcbride"}
    assert {row["Line"] for row in points} == {20.5, 25.5, 30.5}


def test_get_ud_raises_on_a_full_feed_with_no_even_pick(
    monkeypatch: pytest.MonkeyPatch, offline
) -> None:
    """The feed at the app's decimal price stops the scrape before any alternate-line request.

    The lobby's team total keeps a side at 1.0: only the feed's own lines are read. One line
    short of the floor is a thin slate, not a price change: the scrape runs on.
    """
    with pytest.raises(RuntimeError, match=r"docs/underdog_api\.md §7\.4"):
        _scrape(monkeypatch, _DECIMAL_FEED, _FEED_LINES)
    assert _FakeSession.calls == []

    _scrape(monkeypatch, _DECIMAL_FEED, _FEED_LINES + 1)

    assert _FakeSession.calls == [_ALT_F1_URL]


def _ladder_feed(n_markets: int) -> dict:
    """``_FEED`` holding only ``n_markets`` LeBron points lines, each with alternates to read."""
    lines = [
        _line(str(i), "a1", "points", "Points", f"{i}.5", _EVEN, alternates=True)
        for i in range(n_markets)
    ]
    return {**_FEED, "over_under_lines": lines}


def test_alt_lines_stop_on_empty_streak(monkeypatch: pytest.MonkeyPatch, offline) -> None:
    """A rate-limited origin answers 200 with no projections; the pass must not burn the board."""
    calls: list[str] = []

    class _EmptySession(_FakeSession):
        def get(self, url, timeout=None):
            calls.append(url)
            time.sleep(0.005)
            return _FakeResponse({"projections": []})

    monkeypatch.setattr(
        underdog,
        "requests",
        types.SimpleNamespace(Session=_EmptySession, RequestException=Exception),
    )
    n_markets = 60

    points = _scrape(monkeypatch, _ladder_feed(n_markets), _FEED_LINES)["NBA"]["Points"]

    # The posted lines and no rung.
    assert [offer["Line"] for offer in points] == [i + 0.5 for i in range(n_markets)]
    assert underdog.UD_ALT_LINES_EMPTY_STREAK <= len(calls) < n_markets


def test_an_alternate_read_that_is_not_json_costs_its_market_not_the_board(
    monkeypatch, offline
) -> None:
    """A block page answers 200 with HTML: that market gets no rungs and the rest are read."""

    class _BlockPage(_FakeResponse):
        def json(self):
            raise requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)

    class _BlockedOnceSession(_FakeSession):
        def get(self, url, timeout=None):
            if url.endswith("/ou-0/alternate_projections"):
                return _BlockPage(None)
            return _FakeResponse(_ALT_F1)

    monkeypatch.setattr(
        underdog,
        "requests",
        types.SimpleNamespace(
            Session=_BlockedOnceSession, RequestException=requests.RequestException
        ),
    )

    points = _scrape(monkeypatch, _ladder_feed(2), _FEED_LINES)["NBA"]["Points"]

    # Both posted lines, then the read market's rungs once.
    assert [offer["Line"] for offer in points] == [
        0.5,
        1.5,
        *(float(p["stat_value"]) for p in _ALT_F1["projections"] if not p["is_main"]),
    ]


# Twenty NBA pills, one per line: more than the empty streak lets the pass read.
_TWENTY_PILLS = [f"s{i:02d}" for i in range(20)]
_TWENTY_PILL_FEED = {
    **_FEED,
    "over_under_lines": [
        _line(pill, "a1", "points", "Points", f"{i}.5", _EVEN, pill=pill)
        for i, pill in enumerate(_TWENTY_PILLS)
    ],
}


class _LinelessSession(_FakeSession):
    def get(self, url, timeout=None):
        _FakeSession.calls.append(url)
        return _FakeResponse({"lines": []})


def test_pills_stop_on_empty_streak(monkeypatch, offline, tmp_path, caplog) -> None:
    """A refusing lobby answers without lines; the capture must not walk every pill before the board."""
    scraper = _FakeScraper(
        {underdog.UD_LINES_URL: _TWENTY_PILL_FEED, _core_url("MLB"): {}, _core_url("NBA"): {}}
    )
    monkeypatch.setattr(underdog, "_get_scraper", lambda: scraper)
    monkeypatch.setattr(
        underdog,
        "requests",
        types.SimpleNamespace(Session=_LinelessSession, RequestException=Exception),
    )

    with caplog.at_level(logging.WARNING, logger="log"):
        underdog.get_ud(capture_dir=tmp_path, scored_at=_SCORED_AT)

    read = _TWENTY_PILLS[: underdog.UD_PILL_EMPTY_STREAK]
    assert _FakeSession.calls == [
        *(_pill_url("NBA", pill) for pill in read),
        underdog.UD_LINEUP_STATUSES_URL,
    ]
    assert f"stopped after {len(read)} of {len(_TWENTY_PILLS)} pills" in caplog.text
    assert "in a row without lines" in caplog.text


def _scrape_response(status, body, content_type):
    res = requests.Response()
    res.status_code = status
    res._content = body.encode()
    res.headers["content-type"] = content_type
    return res


def _serve_scrapeops_outage(monkeypatch, responses):
    """Answer ScrapeOps with the 502 page it served on 2026-10-23, every other GET in order."""
    sent = []

    def get(url, headers=None, **kwargs):
        if "scrapeops" in url:
            return _scrape_response(502, "<html><title>502 Bad Gateway</title></html>", "text/html")
        sent.append(headers)
        return responses.pop(0)

    monkeypatch.setattr(scraping.requests, "get", get)
    monkeypatch.setattr(scraping, "sleep", lambda _s: None)
    return sent


def test_scrapeops_outage_falls_back_to_the_static_browser_header(monkeypatch, caplog):
    _serve_scrapeops_outage(monkeypatch, [])
    scrape = Scrape()
    # CI's fixture key is empty, and "" is in every string.
    scrape._scrapeops_key = "secret-scrapeops-key"
    assert scrape.header == {"User-Agent": BROWSER_USER_AGENT}
    assert "ScrapeOps headers unavailable (502)" in caplog.text
    assert "secret-scrapeops-key" not in caplog.text


def test_get_csv_retries_a_soft_block_on_the_fallback_header(monkeypatch):
    sent = _serve_scrapeops_outage(
        monkeypatch,
        [
            _scrape_response(200, "<html>data license</html>", "text/html"),
            _scrape_response(200, "a,b\n1,2\n", "text/csv"),
        ],
    )
    frame = Scrape().get_csv("https://moneypuck.com/moneypuck/playerData/games/x.csv")
    assert frame.to_dict("records") == [{"a": 1, "b": 2}]
    assert sent == [{"User-Agent": BROWSER_USER_AGENT}] * 2


def test_a_body_that_will_not_parse_is_retried_then_read_as_no_data(monkeypatch):
    sent = _serve_scrapeops_outage(
        monkeypatch,
        [_scrape_response(200, "<html>", "application/json")] * 3
        + [_scrape_response(200, "", "text/csv")] * 3,
    )
    scrape = Scrape()
    assert scrape.get("https://api.example.com/lines") == {}
    assert scrape.get_csv("https://example.com/lines.csv").empty
    assert len(sent) == 6
