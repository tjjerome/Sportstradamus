"""Characterization of ``moneylines._archive_event_props`` — the per-event Odds
API prop parser.

This is the gnarliest parser in the module (CC 21): it splits an event's
bookmaker markets into player props, game totals, and spreads, with several
subtle player-prop normalizations. It IS exercised by the integration suite via
``_get_props_from_fixtures``, but the fixtures don't necessarily hit every
branch, so this pins the tricky ones directly on a synthetic event:

* multi-point dedup to the "true" line (price closest to even),
* the ``Yes``/``No`` -> ``Over``/``Under`` rename with the 0.5 point default,
* the single-``Under`` -> ``Over`` flip with its price inversion,
* a normal two-sided line,
* a ``totals`` market (whose bucket name parses to ``""``), and
* a ``spreads`` market.

It also pins a latent property preserved by the CC-21 decomposition: the
totals/spreads bucket blend looks up ``spread_*`` (keyed by the parsed
spread-name) with a *book* key, so the spread adjustment always resolves to 0
and the written value is simply ``total / 2``.

The stamp test pins that every row, the team totals included, carries the
``observed_at`` it is given: a quote archived after it was taken keeps the time it
was quoted. The last test pins the totals write for a team whose name carries a
digit (49ers, 76ers), which the name normalization respells.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from sportstradamus import moneylines
from sportstradamus.helpers.distributions import ONE_SIDED_JUICE

_PROPS = {"NBA": {"player_points": "PTS"}}

_GAME = {
    "home_team": "Los Angeles Lakers",
    "away_team": "Boston Celtics",
    "bookmakers": [
        {
            "key": "draftkings",
            "markets": [
                {
                    "key": "player_points",
                    "outcomes": [
                        {
                            "description": "LeBron James",
                            "name": "Over",
                            "point": 25.5,
                            "price": 1.9,
                        },
                        {
                            "description": "LeBron James",
                            "name": "Under",
                            "point": 25.5,
                            "price": 1.9,
                        },
                        {
                            "description": "Anthony Davis",
                            "name": "Over",
                            "point": 20.5,
                            "price": 1.5,
                        },
                        {
                            "description": "Anthony Davis",
                            "name": "Under",
                            "point": 20.5,
                            "price": 2.5,
                        },
                        {
                            "description": "Anthony Davis",
                            "name": "Over",
                            "point": 22.5,
                            "price": 2.0,
                        },
                        {
                            "description": "Anthony Davis",
                            "name": "Under",
                            "point": 22.5,
                            "price": 2.0,
                        },
                        {"description": "Stephen Curry", "name": "Yes", "price": 1.8},
                        {"description": "Stephen Curry", "name": "No", "price": 2.0},
                        {
                            "description": "Russell Westbrook",
                            "name": "Under",
                            "point": 5.5,
                            "price": 2.5,
                        },
                    ],
                },
                {
                    "key": "totals",
                    "outcomes": [
                        {"name": "Over", "point": 220.5, "price": 1.9},
                        {"name": "Under", "point": 220.5, "price": 1.9},
                    ],
                },
                {
                    "key": "spreads",
                    "outcomes": [
                        {"name": "Los Angeles Lakers", "point": -3.5, "price": 1.9},
                        {"name": "Boston Celtics", "point": 3.5, "price": 1.9},
                    ],
                },
            ],
        },
    ],
}


class _FakeArchive:
    def __init__(self):
        self.player_books = []
        self.player_quotes = []
        self.team_books = []
        self.ladder_calls = []

    def merge_player_books(
        self, league, market, gameDate, player, ev, lines, observed_at=None, book_quotes=None
    ):
        self.player_books.append((league, market, gameDate, player, ev, lines, observed_at))
        self.player_quotes.append((player, book_quotes))

    def set_team_books(self, league, market, gameDate, team, books, observed_at=None):
        self.team_books.append((league, market, gameDate, team, books, observed_at))

    def add_ladder(self, league, market, gameDate, player, book, rungs, observed_at=None):
        self.ladder_calls.append((league, market, gameDate, player, book, rungs, observed_at))


_EXPECTED_PLAYER = [
    ("NBA", "PTS", "2026-06-04", "Anthony Davis", {"draftkings": 22.50000000000054}, [22.5], None),
    ("NBA", "PTS", "2026-06-04", "Lebron James", {"draftkings": 25.500000000000618}, [25.5], None),
    (
        "NBA",
        "PTS",
        "2026-06-04",
        "Russell Westbrook",
        {"draftkings": 5.999344441953691},
        [5.5],
        None,
    ),
    ("NBA", "PTS", "2026-06-04", "Stephen Curry", {"draftkings": 0.5785114444497812}, [0.5], None),
]

_EXPECTED_TEAM = [
    ("NBA", "", "2026-06-04", "LAL", {"draftkings": 110.24999999999997}, None),
    ("NBA", "", "2026-06-04", "BOS", {"draftkings": 110.24999999999997}, None),
]


def test_archive_event_props_parses_event() -> None:
    archive = _FakeArchive()

    moneylines._archive_event_props(archive, _GAME, "NBA", _PROPS, "2026-06-04")

    # This synthetic event is built mostly from *degenerate* single-sided lines
    # (Westbrook Under-only, Curry Yes/No). get_ev extrapolates those one-sided
    # prices, and the extrapolation moves a few percent with the scipy version
    # and the (CI-stubbed) stat_cv calibration -- too much for the shared
    # assert_player_books_close 1e-4 band. Pin the parser structure exactly and
    # give the per-book EV a tolerant band; the tight symmetric-line EV pin lives
    # in test_moneylines_get_props.
    assert len(archive.player_books) == len(_EXPECTED_PLAYER)
    for got, exp in zip(archive.player_books, _EXPECTED_PLAYER, strict=True):
        *got_head, got_ev, got_line, got_obs = got
        *exp_head, exp_ev, exp_line, exp_obs = exp
        assert (got_head, got_line, got_obs) == (exp_head, exp_line, exp_obs)
        assert got_ev == pytest.approx(exp_ev, rel=0.15)
    # Each player's shape-free quotes cover exactly the books in its EV dict, with a real
    # (line, under-prob) pair -- the per-book plumbing WS1 threads through to the archive.
    for (_player, quotes), pb in zip(archive.player_quotes, archive.player_books, strict=True):
        assert set(quotes) == set(pb[4])
        for q_line, q_under in quotes.values():
            assert q_line >= 0 and 0.0 <= q_under <= 1.0
    assert archive.team_books == _EXPECTED_TEAM


def test_archive_event_props_captures_full_ladder() -> None:
    """Every offered alt-line rung is persisted, not just the even-money one the
    consensus collapses to (Anthony Davis offers 20.5 and 22.5)."""
    archive = _FakeArchive()

    moneylines._archive_event_props(archive, _GAME, "NBA", _PROPS, "2026-06-04")

    ladder = {(player, book): rungs for _, _, _, player, book, rungs, _ in archive.ladder_calls}
    davis = ladder[("Anthony Davis", "draftkings")]
    assert [r[0] for r in davis] == [20.5, 22.5]
    assert davis[0][1] == pytest.approx(0.625, abs=1e-6)
    assert davis[1][1] == pytest.approx(0.5, abs=1e-6)


def test_archive_event_props_stamps_every_row_with_the_given_time() -> None:
    archive = _FakeArchive()
    fetched = datetime(2026, 6, 4, 23, 40)

    moneylines._archive_event_props(archive, _GAME, "NBA", _PROPS, "2026-06-04", fetched)

    assert [row[-1] for row in archive.team_books] == [fetched, fetched]
    assert {row[-1] for row in archive.player_books + archive.ladder_calls} == {fetched}


@pytest.mark.parametrize(
    ("league", "home", "away", "home_abbr", "away_abbr"),
    [
        ("NFL", "San Francisco 49ers", "Seattle Seahawks", "SF", "SEA"),
        ("NBA", "Boston Celtics", "Philadelphia 76ers", "BOS", "PHI"),
    ],
    ids=["49ers-home", "76ers-away"],
)
def test_write_event_totals_writes_both_sides_when_a_team_name_has_a_digit(
    league, home, away, home_abbr, away_abbr
) -> None:
    """``remove_accents`` respells "49ers" as "49Ers"; one team the lookup misses drops both."""
    archive = _FakeArchive()
    game = {"home_team": home, "away_team": away}

    moneylines._write_event_totals(
        archive, game, league, "2026-06-04", {"": {"draftkings": 220.5}}, {}, {}
    )

    assert archive.team_books == [
        (league, "", "2026-06-04", home_abbr, {"draftkings": 110.25}, None),
        (league, "", "2026-06-04", away_abbr, {"draftkings": 110.25}, None),
    ]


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
    over = {"description": "Slugger", "name": "Over", "price": 5.5, "point": 0.5}
    odds = {}

    moneylines._event_player_props(
        {"key": "williamhill_us"},
        {"key": "batter_home_runs", "outcomes": [over, {**over, "price": 5.6}]},
        "MLB",
        {"MLB": {"batter_home_runs": "home runs"}},
        odds,
    )

    entry = odds["home runs"]["Slugger"]
    [(rung_line, rung_over)] = entry["Ladder"]["williamhill_us"]
    line, under = entry["Quotes"]["williamhill_us"]
    assert line == rung_line == 0.5
    assert under == pytest.approx(1 - rung_over)
    assert under > 0.8


def test_a_lone_under_at_a_near_certain_price_flips_to_a_long_shot_over() -> None:
    """A lone Under at 1.004 is an Over at 251.0, a quarter of a percent after the juice.

    The flipped price is 100 or more whenever the Under is 1.0101 or shorter, so this rung
    is priced by the same rule as a posted long shot.
    """
    rows = [
        {"name": "Over", "price": 4.0, "point": 0.5},
        {"name": "Under", "price": 1.004, "point": 2.5},
    ]

    rungs = dict(moneylines._devig_ladder(rows))

    assert rungs[0.5] == pytest.approx(1 / 4.0 / ONE_SIDED_JUICE)
    assert rungs[2.5] == pytest.approx(1 / 251.0 / ONE_SIDED_JUICE)
