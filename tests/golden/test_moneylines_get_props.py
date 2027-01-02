"""The Odds API ingest: ``get_props``, ``get_moneylines`` and the per-event prop parser.

The integration suite runs ``confer --fixture-dir``, so it exercises
``_get_props_from_fixtures`` and the parser's common path, never the live ``get_props``
body (sports-index resolution, request building, the per-event fetch loop and the
``upcoming_events`` ledger) nor ``get_moneylines``, which ``confer`` calls only without a
fixture dir. These pin both on synthetic Odds API payloads: the governor's ``leagues``
narrowing, the credit-neutral region split, ``get_with_retry``'s one retry, the game-odds
writes and their historical stamp, the team-name fold, and the parser's ladder and
one-sided de-vig rules.

The props parser must invert each book price under the market's own
distribution and zero-inflation gate, not the ``get_ev`` SkewNormal default.

``stat_dist`` routes a count market (blocks/steals/tds) to ZINB/NegBin and
``book_gate`` supplies its zero-inflation gate; the parser threads both into
``get_ev`` so the archived book mean is the exact inverse of the gated
``get_odds`` call the book-fallback decode (``_book_cell_params``) reads it back
with. Whenever ``get_ev`` returns its ``SN_MAX_MEAN_FACTOR × line`` ceiling, no mean
reproduced the price, so the parser stores a NULL ev beside the shape-free quote
(the 2026-06 NFL tds poisoning fix) rather than persisting the bound. A gate
refuted by a sharp under-prob is one way to land there; an ungated family too
tight for a long price is another. A quote the family *can* reproduce still
inverts under it, landing on a different mean than the SkewNormal default would —
the routing this guards. Regression guard for the moneylines.py parser dist+gate
wiring.
"""

from __future__ import annotations

import time
import traceback
from datetime import UTC, datetime, timedelta
from http import HTTPStatus

import pytest
import requests
from scipy.stats import norm

from sportstradamus import moneylines
from sportstradamus.helpers import (
    abbreviations,
    book_gate,
    odds_budget,
    stat_cv,
    stat_dist,
)
from sportstradamus.helpers.config import OWNER_ZONE
from sportstradamus.helpers.distributions import (
    ONE_SIDED_JUICE,
    SN_MAX_MEAN_FACTOR,
    get_ev,
    no_vig_odds,
)

_CHICAGO = OWNER_ZONE
# Today's Chicago noon, so ``get_moneylines``' historical check reads False on any host.
_TODAY = datetime.now(_CHICAGO)
_DATE = datetime(_TODAY.year, _TODAY.month, _TODAY.day, 12, 0, tzinfo=_CHICAGO)
_COMMENCE = (_DATE + timedelta(days=1)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
_GAME_DATE = (_DATE + timedelta(days=1)).astimezone(_CHICAGO).strftime("%Y-%m-%d")

_KEYS = {"odds_api": "k", "odds_api_plus": "kp"}
_PROPS = {"NBA": {"player_points": "PTS"}}
_SPORTS = [{"key": "basketball_nba", "title": "NBA", "active": True}]
_SPORTS_TWO_LEAGUES = [*_SPORTS, {"key": "basketball_wnba", "title": "WNBA", "active": True}]
_EVENTS = [{"id": "ev1", "commence_time": _COMMENCE}]


def _outcome(player, side, point, price):
    return {"description": player, "name": side, "point": point, "price": price}


def _event(outcomes, market="player_points"):
    return {
        "home_team": "Los Angeles Lakers",
        "away_team": "Boston Celtics",
        "bookmakers": [
            {"key": "draftkings", "markets": [{"key": market, "outcomes": outcomes}]},
        ],
    }


_GAME = _event(
    [_outcome("LeBron James", "Over", 25.5, 1.9), _outcome("LeBron James", "Under", 25.5, 1.9)]
)


class _FakeResponse:
    def __init__(self, payload, status_code=HTTPStatus.OK):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeArchive:
    def __init__(self):
        self.player_books = []
        self.team_books = []
        self.ladder_calls = []
        self.quotes = {}

    def merge_player_books(
        self, league, market, gameDate, player, ev, lines, observed_at=None, book_quotes=None
    ):
        self.player_books.append((league, market, gameDate, player, ev, lines, observed_at))
        self.quotes[market, player] = book_quotes

    def set_team_books(self, league, market, gameDate, team, books, observed_at=None):
        self.team_books.append((league, market, gameDate, team, books, observed_at))

    def add_ladder(self, league, market, gameDate, player, book, rungs, observed_at=None):
        self.ladder_calls.append((league, market, gameDate, player, book, rungs, observed_at))


def _wire_props(monkeypatch, sports, calls, game=_GAME):
    routes = {moneylines.ODDS_API_SPORTS_URL: sports}
    for sport in sports:
        routes[moneylines.ODDS_API_EVENTS_URL.format(sport=sport["key"])] = _EVENTS
        routes[moneylines.ODDS_API_EVENT_ODDS_URL.format(sport=sport["key"], eventId="ev1")] = game

    def fake_get(url, params=None):
        calls.append(url)
        return _FakeResponse(routes[url])

    monkeypatch.setattr(moneylines, "get_with_retry", fake_get)
    monkeypatch.setattr(moneylines, "read_upcoming_events", list)


def _archive_event(monkeypatch, archive, game, props=_PROPS, sport=_SPORTS[0]) -> None:
    """Parse one event's odds payload into ``archive`` through a live ``get_props`` run."""
    _wire_props(monkeypatch, [sport], [], game)
    monkeypatch.setattr(moneylines, "write_upcoming_events", lambda events: None)
    moneylines.get_props(archive, "kp", props, date=_DATE)


def test_get_props_live_path(monkeypatch, assert_player_books_close) -> None:
    written = []
    _wire_props(monkeypatch, _SPORTS, [])
    monkeypatch.setattr(moneylines, "write_upcoming_events", written.append)
    archive = _FakeArchive()

    returned = moneylines.get_props(archive, "kp", _PROPS, date=_DATE)

    assert returned is archive
    assert_player_books_close(
        archive.player_books,
        [
            (
                "NBA",
                "PTS",
                _GAME_DATE,
                "Lebron James",
                {"draftkings": 25.50000000098013},
                [25.5],
                None,
            )
        ],
    )
    assert archive.team_books == []
    assert written == [
        [
            {
                "sport_key": "basketball_nba",
                "event_id": "ev1",
                "league": "NBA",
                "commence_time": _COMMENCE,
            }
        ]
    ]


class _DayAfterImport(datetime):
    """The clock one day on from the real one, as a run that crosses midnight reads it."""

    @classmethod
    def now(cls, tz=None):
        return super().now(tz) + timedelta(days=1)


# At any hour the first is a day ahead of Chicago or the second a day behind it.
_FAR_BOX_ZONES = ("Pacific/Kiritimati", "Pacific/Pago_Pago")


def test_a_run_on_the_day_after_its_import_is_live_whatever_the_box_zone(
    monkeypatch, subtests
) -> None:
    calls = []
    monkeypatch.setattr(
        moneylines, "get_with_retry", lambda url, params: calls.append(url) or _FakeResponse([])
    )
    monkeypatch.setattr(moneylines, "read_upcoming_events", list)
    monkeypatch.setattr(moneylines, "write_upcoming_events", lambda events: None)
    monkeypatch.setattr(moneylines, "datetime", _DayAfterImport)
    try:
        for zone in _FAR_BOX_ZONES:
            with subtests.test(zone=zone), monkeypatch.context() as clock:
                clock.setenv("TZ", zone)
                time.tzset()
                calls.clear()
                moneylines.get_props(_FakeArchive(), "kp", _PROPS)
                moneylines.get_moneylines(_TeamArchive(), _KEYS)
                # A historical fetch never reads the index of active sports.
                assert calls == [moneylines.ODDS_API_SPORTS_URL] * 2
    finally:
        time.tzset()


def test_get_props_leagues_filter(monkeypatch) -> None:
    calls = []
    _wire_props(monkeypatch, _SPORTS_TWO_LEAGUES, calls)
    monkeypatch.setattr(moneylines, "write_upcoming_events", lambda events: None)

    moneylines.get_props(_FakeArchive(), "kp", _PROPS, date=_DATE, leagues=("NBA",))

    # WNBA is active in the index but excluded by the governor's allowance:
    # its events endpoint is never hit.
    assert calls == [
        moneylines.ODDS_API_SPORTS_URL,
        moneylines.ODDS_API_EVENTS_URL.format(sport="basketball_nba"),
        moneylines.ODDS_API_EVENT_ODDS_URL.format(sport="basketball_nba", eventId="ev1"),
    ]


def test_game_markets_cover_the_soonest_early_windows_first_and_the_morning_skips_alternates(
    monkeypatch,
):
    calls, kinds = {}, set()
    now = datetime.now(UTC)
    events = [
        {"id": "later", "commence_time": (now + timedelta(days=2)).isoformat()},
        {"id": "soon", "commence_time": (now + timedelta(seconds=30)).isoformat()},
    ]

    def fake_get(url, params):
        if url == moneylines.ODDS_API_SPORTS_URL:
            return _FakeResponse(_SPORTS)
        if url.endswith("/events"):
            return _FakeResponse(events)
        calls[url.split("/")[-2]] = params["markets"].split(",")
        kinds.add(odds_budget.run_summary()["kind"])
        return _FakeResponse({**_GAME, "bookmakers": []})

    monkeypatch.setattr(moneylines, "get_with_retry", fake_get)
    early = {"totals_h1", "spreads_h1", "h2h_h1", "h2h_3_way_h1"}
    for credits, bought in ((4, {"soon"}), (8, {"soon", "later"}), (16, {"soon", "later"})):
        calls.clear()
        moneylines.get_game_markets(_FakeArchive(), "kp", credits)
        assert set(calls) == bought, credits
        assert sum(map(len, calls.values())) <= credits
        assert all(early.issubset(markets) for markets in calls.values())
        assert ("alternate_spreads_h1" in calls.get("later", ())) == (credits == 16)

    calls.clear()
    moneylines.get_game_markets(_FakeArchive(), "kp", 0, morning=True)
    assert calls == {"soon": [m for m in calls["soon"] if m in early]}
    assert kinds == {"broad_games", "morning_games"}


def test_region_split_is_credit_neutral() -> None:
    """A us2-only market moves regions without adding to the bill.

    The Odds API charges markets x regions, so the guard against cron spend rising is
    that every market appears in exactly one region's request. NBA TOV went dark for
    months because its last book (fliff) sits in us2 and we only ever asked us.
    MLB's first-inning total rides the us request; the early-window buys hold its spread.
    """
    props = {"NBA": {"player_points": "PTS", "player_turnovers": "TOV"}}

    calls = moneylines.region_market_calls("NBA", props)

    assert dict(calls) == {"us": ["player_points"], "us2": ["player_turnovers"]}
    billed = sum(len(markets) * len(regions.split(",")) for regions, markets in calls)
    assert billed == len(props["NBA"])

    us, us2 = moneylines.region_market_calls("MLB", {"MLB": {"batter_hits": "hits"}})
    assert us == ("us", ["batter_hits", "totals_1st_1_innings"])
    assert us2 == ("us2", [])


def _wire_http(monkeypatch, outcomes):
    """Play ``outcomes`` through ``requests.get`` in order, raising the exceptions among them."""
    gets, sleeps, recorded = [], [], []

    def fake_get(url, params=None, timeout=None):
        gets.append(url)
        outcome = outcomes[len(gets) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(moneylines.requests, "get", fake_get)
    monkeypatch.setattr(moneylines, "sleep", sleeps.append)
    monkeypatch.setattr(
        odds_budget, "record_response", lambda url, params, res: recorded.append(res)
    )
    return gets, sleeps, recorded


def test_get_with_retry_retries_a_blip_or_a_429_once(monkeypatch) -> None:
    throttled = _FakeResponse({}, status_code=HTTPStatus.TOO_MANY_REQUESTS)
    for first in (requests.ReadTimeout("blip"), requests.ConnectionError("blip"), throttled):
        ok = _FakeResponse({})
        gets, sleeps, recorded = _wire_http(monkeypatch, [first, ok])

        assert moneylines.get_with_retry(moneylines.ODDS_API_SPORTS_URL, {"apiKey": "k"}) is ok
        assert (len(gets), sleeps, recorded) == (2, [1], [ok])

    gets, _, recorded = _wire_http(
        monkeypatch, [requests.ReadTimeout("first"), requests.ReadTimeout("second")]
    )
    with pytest.raises(requests.ReadTimeout, match="second"):
        moneylines.get_with_retry(moneylines.ODDS_API_SPORTS_URL, {"apiKey": "k"})
    assert (len(gets), recorded) == (2, [])


def test_a_network_error_never_carries_the_api_key(monkeypatch) -> None:
    """requests names the whole URL in a connection error, and the stage runner prints it."""
    params = {"apiKey": "s3" + "cret"}
    refused = (
        "HTTPSConnectionPool(host='api.the-odds-api.com', port=443): Max retries exceeded "
        f"with url: /v4/sports/?apiKey={params['apiKey']}&regions=us (Caused by ...)"
    )
    _wire_http(monkeypatch, [requests.ConnectionError(refused), requests.ConnectionError(refused)])

    with pytest.raises(requests.ConnectionError, match="Max retries exceeded") as raised:
        moneylines.get_with_retry(moneylines.ODDS_API_SPORTS_URL, params)

    # The traceback quotes this test's source lines, so the key is never spelled whole here.
    assert params["apiKey"] not in "".join(traceback.format_exception(raised.value))


def test_a_blank_api_key_leaves_a_network_errors_text_as_it_was(monkeypatch) -> None:
    """The CI stub's keys are blank, and masking "" would thread the mask between every letter."""
    refused = "Max retries exceeded with url: /v4/sports/?apiKey=&regions=us (Caused by ...)"
    _wire_http(monkeypatch, [requests.ConnectionError(refused), requests.ConnectionError(refused)])

    with pytest.raises(requests.ConnectionError) as raised:
        moneylines.get_with_retry(moneylines.ODDS_API_SPORTS_URL, {"apiKey": ""})

    assert str(raised.value) == refused


def _game(home, away, commence=_COMMENCE):
    return {
        "commence_time": commence,
        "home_team": home,
        "away_team": away,
        "bookmakers": [
            {
                "key": "draftkings",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [{"name": home, "price": 1.6}, {"name": away, "price": 2.3}],
                    },
                    {
                        "key": "totals",
                        "outcomes": [
                            {"name": "Over", "point": 220.5, "price": 1.91},
                            {"name": "Under", "point": 220.5, "price": 1.91},
                        ],
                    },
                    {
                        "key": "spreads",
                        "outcomes": [
                            {"name": home, "point": -3.5, "price": 1.91},
                            {"name": away, "point": 3.5, "price": 1.91},
                        ],
                    },
                ],
            },
        ],
    }


class _TeamArchive:
    def __init__(self):
        self.calls = []
        self.stamps = []
        self.game_quotes = []

    def set_team_books(self, league, market, date, team, books, observed_at=None):
        self.calls.append((league, market, date, team, books))
        self.stamps.append(observed_at)

    def add_game_ladder(
        self, league, market, window, side, tie, date, home, away, start, book, rungs, stamp
    ):
        self.game_quotes.append((market, window, side, tie, rungs))


def test_get_moneylines_writes_team_books(monkeypatch) -> None:
    sports = [
        {"key": "basketball_nba", "title": "NBA", "active": True},
        {"key": "americanfootball_nfl", "title": "NFL", "active": False},
        {"key": "icehockey_nhl", "title": "NHL", "active": True},
        {"key": "basketball_wnba", "title": "WNBA", "active": True},
    ]
    routes = {
        moneylines.ODDS_API_SPORTS_URL: sports,
        moneylines.ODDS_API_ODDS_URL.format(sport="basketball_nba"): [
            _game("Los Angeles Lakers", "Boston Celtics")
        ],
        moneylines.ODDS_API_ODDS_URL.format(sport="icehockey_nhl"): [],
        moneylines.ODDS_API_ODDS_URL.format(sport="basketball_wnba"): [],
    }
    calls = []

    def fake_get(url, params=None):
        calls.append((url, dict(params)))
        return _FakeResponse(routes[url])

    monkeypatch.setattr(moneylines, "get_with_retry", fake_get)
    archive = _TeamArchive()

    returned = moneylines.get_moneylines(archive, _KEYS, date=_DATE)

    assert returned is archive
    # Decimal prices, as the feed sends them. The totals and the spread are priced even, so
    # the 220.5 points split by the 3.5 spread: 108.5 and 112.
    assert archive.calls == [
        ("NBA", "Moneyline", _GAME_DATE, "BOS", {"draftkings": 0.41025641025641024}),
        ("NBA", "Moneyline", _GAME_DATE, "LAL", {"draftkings": 0.5897435897435896}),
        ("NBA", "Totals", _GAME_DATE, "BOS", {"draftkings": 108.5}),
        ("NBA", "Totals", _GAME_DATE, "LAL", {"draftkings": 112.0}),
    ]
    # A live run passes no stamp, so the archive stamps each row with now.
    assert archive.stamps == [None] * 4
    assert ("spread", "full", "away", "push", [(-3.5, 0.5)]) in archive.game_quotes
    assert ("total", "full", "over", "push", [(220.5, 0.5)]) in archive.game_quotes
    # The sports-index probe and every odds request spend from the plus key.
    # NHL rides the 5-league LEAGUES_OF_INTEREST even with an empty slate.
    assert [(url, params["apiKey"]) for url, params in calls] == [
        (moneylines.ODDS_API_SPORTS_URL, "kp"),
        (moneylines.ODDS_API_ODDS_URL.format(sport="basketball_nba"), "kp"),
        (moneylines.ODDS_API_ODDS_URL.format(sport="icehockey_nhl"), "kp"),
        (moneylines.ODDS_API_ODDS_URL.format(sport="basketball_wnba"), "kp"),
    ]


def test_a_juiced_line_moves_by_its_price_times_the_leagues_own_spread(monkeypatch) -> None:
    """Over 52.2 % on 220.5 is an even bet a point higher, not thirteen."""
    game = _game("Los Angeles Lakers", "Boston Celtics")
    _, total, spread = game["bookmakers"][0]["markets"]
    for side, price in zip(total["outcomes"] + spread["outcomes"], (1.83, 2.0) * 2, strict=True):
        side["price"] = price
    monkeypatch.setattr(
        moneylines, "get_with_retry", lambda url, params=None: _FakeResponse([game])
    )
    monkeypatch.setattr(
        moneylines.game_line_spread, "spreads", lambda: {"NBA": {"total": 18, "margin": 14}}
    )
    archive = _TeamArchive()

    moneylines.get_moneylines(archive, _KEYS, date=_DATE, sport="NBA", key="basketball_nba")

    written = {team: books["draftkings"] for _, market, _, team, books in archive.calls[2:]}
    # The over and the home side, laying 3.5, are each priced at 2.00 / 3.83.
    past_even = norm.ppf(2.0 / 3.83)
    assert written["LAL"] + written["BOS"] == pytest.approx(220.5 + 18 * past_even)
    assert written["LAL"] - written["BOS"] == pytest.approx(3.5 + 14 * past_even)
    assert 18 * past_even == pytest.approx(1.0, abs=0.01)


def test_a_book_without_a_spread_is_left_out_of_the_team_totals_and_a_pickem_is_kept(
    monkeypatch,
) -> None:
    game = _game("Los Angeles Lakers", "Boston Celtics")
    draftkings = game["bookmakers"][0]
    moneyline, total, spread = draftkings["markets"]
    even = {**spread, "outcomes": [{**side, "point": 0} for side in spread["outcomes"]]}
    game["bookmakers"] += [
        {"key": "betus", "markets": [moneyline, total]},
        {"key": "fanduel", "markets": [moneyline, total, even]},
    ]
    monkeypatch.setattr(
        moneylines, "get_with_retry", lambda url, params=None: _FakeResponse([game])
    )
    archive = _TeamArchive()

    moneylines.get_moneylines(archive, _KEYS, date=_DATE, sport="NBA", key="basketball_nba")

    written = {(market, team): books for _, market, _, team, books in archive.calls}
    assert set(written["Moneyline", "LAL"]) == {"draftkings", "betus", "fanduel"}
    assert written["Totals", "LAL"] == pytest.approx({"draftkings": 112, "fanduel": 110.25})
    assert written["Totals", "BOS"] == pytest.approx({"draftkings": 108.5, "fanduel": 110.25})


def test_get_moneylines_stamps_a_historical_snapshot_with_its_as_of_time(monkeypatch) -> None:
    """A backfill run days after the game still stamps the time its quotes were taken.

    backfill_historical_odds builds its as-of in UTC, a confer run's default date is
    Chicago wall time: both shapes stamp the one instant.
    """
    games = [_game("Los Angeles Lakers", "Boston Celtics", commence="2025-06-02T00:00:00Z")]
    monkeypatch.setattr(
        moneylines, "get_with_retry", lambda url, params=None: _FakeResponse({"data": games})
    )
    for as_of in (
        datetime(2025, 6, 1, 6, 0, tzinfo=UTC),
        datetime(2025, 6, 1, 1, 0, tzinfo=_CHICAGO),
    ):
        archive = _TeamArchive()

        moneylines.get_moneylines(
            archive, {"odds_api_max": "km"}, date=as_of, sport="NBA", key="basketball_nba"
        )

        assert archive.stamps == [datetime(2025, 6, 1, 6, 0)] * 4


def test_the_day_window_is_whole_days_of_elapsed_time_across_a_clock_change(monkeypatch) -> None:
    """Clocks go forward on 2027-03-14, so the day after noon on the 13th holds 23 wall-clock
    hours: a game 23.5 hours out is inside the one-day window, one 24.5 hours out is not."""
    as_of = datetime(2027, 3, 13, 12, 0, tzinfo=_CHICAGO)
    for commence, stored in (("2027-03-14T17:30:00Z", 4), ("2027-03-14T18:30:00Z", 0)):
        games = [_game("Los Angeles Lakers", "Boston Celtics", commence=commence)]
        monkeypatch.setattr(
            moneylines,
            "get_with_retry",
            lambda url, params=None, games=games: _FakeResponse({"data": games}),
        )
        archive = _TeamArchive()

        moneylines.get_moneylines(
            archive, {"odds_api_max": "km"}, date=as_of, sport="NBA", key="basketball_nba"
        )

        assert len(archive.calls) == stored, commence


def test_close_ingest_stores_the_distinct_first_half_moneyline_outcomes(monkeypatch) -> None:
    home, away = "Los Angeles Lakers", "Boston Celtics"
    game = _game(home, away)
    game["bookmakers"][0]["markets"] = [
        {
            "key": "h2h_3_way_h1",
            "outcomes": [
                {"name": home, "price": 2},
                {"name": away, "price": 3},
                {"name": "Draw", "price": 6},
            ],
        }
    ]
    archive = _TeamArchive()
    _archive_event(monkeypatch, archive, game)

    actual = {side: (tie, rungs[0][1]) for _, _, side, tie, rungs in archive.game_quotes}
    assert set(actual) == {"home", "away", "draw", "not_home", "not_away", "not_draw"}
    assert actual["home"][0] == actual["draw"][0] == "loss"
    assert actual["not_home"][0] == "win"
    assert actual["draw"][1] == pytest.approx(1 / 6)
    assert actual["not_draw"][1] == pytest.approx(5 / 6)


def test_every_config_team_name_files_its_game_under_its_own_abbreviation(monkeypatch) -> None:
    """A fold clash would file one team's games under another team's abbreviation."""
    for league in moneylines.LEAGUES_OF_INTEREST:
        teams = abbreviations[league]
        # Each name hosts the next one in the config, so every name is on both sides once.
        fixtures = list(zip(teams, [*teams][1:] + [*teams][:1], strict=True))
        games = [_game(home, away) for home, away in fixtures]
        monkeypatch.setattr(
            moneylines, "get_with_retry", lambda url, params=None, g=games: _FakeResponse(g)
        )
        archive = _TeamArchive()

        moneylines.get_moneylines(archive, _KEYS, date=_DATE, sport=league, key="any")

        filed = [team for _, market, _, team, _ in archive.calls if market == "Moneyline"]
        assert filed == [teams[name] for home, away in fixtures for name in (away, home)], league


def test_get_moneylines_writes_both_sides_when_a_team_name_has_a_digit(monkeypatch) -> None:
    """``remove_accents`` respells "49ers" as "49Ers"; one team the lookup misses drops both."""
    for sport_key, league, home, away, home_abbr, away_abbr in (
        ("americanfootball_nfl", "NFL", "San Francisco 49ers", "Seattle Seahawks", "SF", "SEA"),
        ("basketball_nba", "NBA", "Boston Celtics", "Philadelphia 76ers", "BOS", "PHI"),
    ):
        game = _game(home, away)
        monkeypatch.setattr(
            moneylines, "get_with_retry", lambda url, params=None, g=game: _FakeResponse([g])
        )
        archive = _TeamArchive()

        moneylines.get_moneylines(archive, _KEYS, date=_DATE, sport=league, key=sport_key)

        assert [(market, team) for _, market, _, team, _ in archive.calls] == [
            ("Moneyline", away_abbr),
            ("Moneyline", home_abbr),
            ("Totals", away_abbr),
            ("Totals", home_abbr),
        ]


def test_archive_event_props_captures_full_ladder(monkeypatch) -> None:
    """Every offered alt-line rung is persisted, not just the even-money one the
    consensus collapses to (Anthony Davis offers 20.5 and 22.5)."""
    archive = _FakeArchive()
    game = _event(
        [
            _outcome("Anthony Davis", "Over", 20.5, 1.5),
            _outcome("Anthony Davis", "Under", 20.5, 2.5),
            _outcome("Anthony Davis", "Over", 22.5, 2.0),
            _outcome("Anthony Davis", "Under", 22.5, 2.0),
        ]
    )

    _archive_event(monkeypatch, archive, game)

    ladder = {(player, book): rungs for _, _, _, player, book, rungs, _ in archive.ladder_calls}
    davis = ladder[("Anthony Davis", "draftkings")]
    assert [r[0] for r in davis] == [20.5, 22.5]
    assert davis[0][1] == pytest.approx(0.625, abs=1e-6)
    assert davis[1][1] == pytest.approx(0.5, abs=1e-6)


def test_a_side_listed_twice_prices_one_sided_not_as_a_pair(monkeypatch) -> None:
    """Two Over rows at one point are one Over: ``no_vig_odds(p, p)`` would read 0.5.

    williamhill_us MLB home runs and betrivers NHL goals arrive this way; the stored quote
    must match the one-sided de-vig the same fetch's ladder rung already takes. The rows
    differ in price, so the quote matches the rung only if it comes from the row the
    ladder keeps (the last).
    """
    monkeypatch.setitem(moneylines.stat_cv.setdefault("MLB", {}), "home runs", 1.0)
    monkeypatch.setattr(moneylines, "book_gate", lambda *args: None)
    monkeypatch.setattr(moneylines, "get_ev", lambda *args, **kwargs: 0.2)
    over = _outcome("Slugger", "Over", 0.5, 5.5)
    archive = _FakeArchive()

    _archive_event(
        monkeypatch,
        archive,
        _event([over, {**over, "price": 5.6}], market="batter_home_runs"),
        props={"MLB": {"batter_home_runs": "home runs"}},
        sport={"key": "baseball_mlb", "title": "MLB", "active": True},
    )

    [(*_, [(rung_line, rung_over)], _)] = archive.ladder_calls
    line, under = archive.quotes["home runs", "Slugger"]["draftkings"]
    assert line == rung_line == 0.5
    assert under == pytest.approx(1 - rung_over)
    assert under > 0.8


def test_a_lone_under_at_a_near_certain_price_flips_to_a_long_shot_over(monkeypatch) -> None:
    """A lone Under at 1.004 is an Over at 251.0, priced .0037 after the juice.

    The flipped price is 100 or more whenever the Under is 1.0101 or shorter, so this rung
    is priced by the same rule as a posted long shot.
    """
    archive = _FakeArchive()
    rows = [_outcome("Slugger", "Over", 0.5, 4.0), _outcome("Slugger", "Under", 2.5, 1.004)]

    # An alternate market files its rungs and prices nothing else.
    _archive_event(
        monkeypatch,
        archive,
        _event(rows, market="player_points_alternate"),
        props={"NBA": {"player_points_alternate": "PTS"}},
    )

    [(*_, ladder, _)] = archive.ladder_calls
    rungs = dict(ladder)

    assert rungs[0.5] == pytest.approx(1 / 4.0 / ONE_SIDED_JUICE)
    assert rungs[2.5] == pytest.approx(1 / 251.0 / ONE_SIDED_JUICE)


class _CaptureArchive:
    def __init__(self):
        self.book_evs = {}

    def merge_player_books(
        self, league, market, date, player, book_evs, lines, observed_at=None, book_quotes=None
    ):
        self.book_evs[(market, player)] = dict(book_evs)

    def set_team_books(self, *args, **kwargs):
        pass

    def add_ladder(self, *args, **kwargs):
        pass


def _jokic_blocks(over_price, under_price):
    """One DraftKings 0.5-blocks line on Nikola Jokic at the given decimal prices."""
    outcomes = [
        {"description": "Nikola Jokic", "name": side, "price": price, "point": 0.5}
        for side, price in (("Over", over_price), ("Under", under_price))
    ]
    return {
        "commence_time": "2025-12-23T23:00:00Z",
        "home_team": "Denver Nuggets",
        "away_team": "Phoenix Suns",
        "bookmakers": [
            {"key": "draftkings", "markets": [{"key": "player_blocks", "outcomes": outcomes}]}
        ],
    }


def test_low_count_prop_ev_inverts_under_market_dist_and_gate(monkeypatch):
    # A center priced ~89% to clear 0.5 blocks: over short (1.05), under long
    # (9.0) → de-vigged under ~0.10, below NBA BLK's ~0.63 zero-inflation gate.
    # The parser must invert under the market's ZINB *and* book_gate; that exact
    # call is the inverse of the gated get_odds the fallback decode reads it with,
    # and it lands on the cap (2.5) here, distinct from the SkewNormal default's
    # ~2.02. A sub-band quote clamps to the cap rather than running away.
    game = _jokic_blocks(1.05, 9.0)
    archive = _CaptureArchive()
    _archive_event(monkeypatch, archive, game, props={"NBA": {"player_blocks": "BLK"}})

    ev = archive.book_evs[("BLK", "Nikola Jokic")]["draftkings"]
    dist = stat_dist["NBA"]["BLK"]
    under = no_vig_odds(1.05, 9.0)[1]
    gate = book_gate("NBA", "BLK", dist)
    # The de-vigged under (~0.10) sits below BLK's zero-inflation gate: the quote
    # refutes the population zero rate, so the parser must store a NULL ev (the
    # shape-free quote carries the price) — proof the gate was consulted. The
    # ungated SkewNormal default would have inverted to a real mean here.
    if not gate:
        pytest.skip("NBA BLK carries no zero-inflation gate in this calibration (CI stub)")
    assert under <= gate, "fixture must sit below the live gate"
    assert ev is None, f"gate-refuted quote must store NULL ev, got {ev}"


def test_count_prop_above_gate_inverts_under_market_dist(monkeypatch):
    # Same market, priced the other way: over long (4.5), under short (1.2) →
    # de-vigged under ~0.79, clear of BLK's gate (its zero rate, ~0.66, moves with
    # every meditate). The parser must invert under the
    # market's ZINB + gate — the exact inverse of the gated get_odds decode —
    # and land on a different mean than the SkewNormal default would.
    game = _jokic_blocks(4.5, 1.2)
    archive = _CaptureArchive()
    _archive_event(monkeypatch, archive, game, props={"NBA": {"player_blocks": "BLK"}})

    ev = archive.book_evs[("BLK", "Nikola Jokic")]["draftkings"]
    cv = stat_cv["NBA"]["BLK"]
    dist = stat_dist["NBA"]["BLK"]
    under = no_vig_odds(4.5, 1.2)[1]
    gate = book_gate("NBA", "BLK", dist)
    assert gate is None or under > gate, "fixture must sit above the live gate"
    # Expectation is derived from live calibration rather than pinned, because stat_cv/
    # stat_zi are recomputed by every meditate: what must hold is that the parser routes
    # through the market's own family and drops the ceiling, whichever side of the cap
    # this cell's current calibration puts the quote on.
    expected_ev = get_ev(0.5, under, cv, dist=dist, gate=gate)
    if expected_ev >= SN_MAX_MEAN_FACTOR * 0.5:
        assert ev is None, f"a clamped inversion is a bound, not a mean: {ev}"
    else:
        assert ev == pytest.approx(expected_ev), (
            f"parser must invert under {dist}+book_gate, got ev={ev:.4f} vs {expected_ev:.4f} "
            "(the SkewNormal default diverges here)"
        )


_NFL = {"key": "americanfootball_nfl", "title": "NFL", "active": True}


def _tds_prop(monkeypatch, dist, gate, over, under):
    """Parse one NFL tds quote under a pinned family and gate; the ev and the quote it stored."""
    monkeypatch.setitem(moneylines.stat_dist.setdefault("NFL", {}), "tds", dist)
    monkeypatch.setitem(moneylines.stat_cv.setdefault("NFL", {}), "tds", 0.35)
    monkeypatch.setattr(moneylines, "book_gate", lambda lg, mkt, d: gate)
    quote = [
        _outcome("Star Scorer", "Over", 0.5, over),
        _outcome("Star Scorer", "Under", 0.5, under),
    ]
    archive = _FakeArchive()
    _archive_event(
        monkeypatch,
        archive,
        _event(quote, market="player_tds"),
        props={"NFL": {"player_tds": "tds"}},
        sport=_NFL,
    )
    [(*_, book_evs, _, _)] = archive.player_books
    return book_evs["draftkings"], archive.quotes["tds", "Star Scorer"]["draftkings"]


def test_player_prop_gate_refuted_quote_stores_null_ev(monkeypatch):
    """A sharp quote whose under-prob sits below the calibrated gate has no implied mean
    (population zero rate against a quoted star's): the 2026-06+ NFL tds poisoning."""
    ev, (line, under) = _tds_prop(monkeypatch, "ZINB", 0.777, over=1.52, under=2.45)

    assert ev is None
    assert line == 0.5
    assert 0 < under < 0.777


def test_player_prop_clamped_by_an_ungated_family_stores_null_ev(monkeypatch):
    # A heavy over favourite (-1000) leaves a de-vigged under of ~0.12, below what an
    # ungated NegBin reaches at any mean up to the cap, so get_ev returns its ceiling.
    # The ceiling is a bound, not a mean, and must not be persisted just because
    # zero-inflation was not what made the inversion unsolvable.
    ev, _ = _tds_prop(monkeypatch, "NegBin", None, over=1.10, under=8.00)

    assert ev is None
