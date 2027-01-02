"""WS1 shape-free storage + WS2 read re-encode for the ``odds`` table.

**Storage (WS1):** the table carries the book's ``(under_prob, line)`` quote alongside the
legacy ``ev``, and every write stays an exact inverse of ``get_ev``. Those pins are
calibration-*invariant*: they assert the round trip ``get_ev(line, stored_under, shape) ==
stored_ev`` rather than any frozen EV, and that team markets stay NULL so readers fall back
to ``ev``.

**Reads (WS2):** ``get_ev`` / ``to_pandas`` return the stored (symmetric-devigged) ``ev``
regardless of a fitted ``book_shape`` — the settling verdict routed the shaped book to the
book-only prediction leg, not the archive. The stored ``(under_prob, line)`` columns instead
back :meth:`Archive.get_composite_under_prob`, the book-weighted consensus de-vigged
under-probability the WS2 2d training feature reads shape-free.

The file also pins the archive's process-level contracts: ``LazyArchive`` never opens the
DuckDB file (and its lock) before a read, and ``helpers/io``'s atomic writes stage each
writer to its own temp file.
"""

from __future__ import annotations

import contextlib
import datetime
import importlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from sportstradamus import nightly
from sportstradamus.helpers import archive as archive_module
from sportstradamus.helpers import config, io
from sportstradamus.helpers.archive import Archive, LazyArchive
from sportstradamus.helpers.config import book_gate, stat_cv, stat_dist
from sportstradamus.helpers.distributions import get_ev
from sportstradamus.helpers.training_quotes import resolve_training_quote
from sportstradamus.stats import StatsMLB, StatsNHL

_TS = datetime.datetime(2026, 5, 8, 12, 0, 0)


# The fixture under-probs reach down to 0.45; a count cell whose structural-zero
# floor sits at or above that (home-runs-class zero rates) is un-invertible by
# construction, so the discovered cell must carry a smaller gate.
_MAX_COUNT_GATE = 0.4


def _first_cell(family, max_gate=None):
    for lg in sorted(stat_dist):
        for mkt in sorted(stat_dist[lg]):
            if stat_dist[lg][mkt] != family:
                continue
            if max_gate is not None and (book_gate(lg, mkt, family) or 0) >= max_gate:
                continue
            return lg, mkt
    return None


# One live cell per decode family class the shape-free scheme round-trips
# (continuous SkewNormal + gated count), discovered from the live config so a
# strategy sweep that reships a pinned cell under a new family can't rot these
# tests. Skipped gracefully if a future config drops a family entirely.
_SN_CELL = _first_cell("SkewNormal")
_COUNT_CELL = _first_cell("ZINB", max_gate=_MAX_COUNT_GATE)
_CELLS = [c for c in (_SN_CELL, _COUNT_CELL) if c]


@pytest.fixture
def archive(tmp_path, monkeypatch):
    db_path = tmp_path / "archive.duckdb"
    monkeypatch.setenv("SPORTSTRADAMUS_ARCHIVE_DB", str(db_path))
    if Archive._instance is not None:
        with contextlib.suppress(Exception):
            Archive._instance._connection.close()
        Archive._instance._initialized = False
    a = Archive()
    yield a
    with contextlib.suppress(Exception):
        a._connection.close()
    Archive._instance._initialized = False


def _shape(league, market):
    dist = stat_dist[league][market]
    return dist, stat_cv[league].get(market, 1), book_gate(league, market, dist)


def test_game_ladders_match_kickoff_and_exact_settlement(archive) -> None:
    day = "2026-07-01"
    early = f"{day}T17:00:00Z"
    late = f"{day}T21:00:00Z"
    before = datetime.datetime(2026, 7, 1, 16)
    after = datetime.datetime(2026, 7, 1, 18)
    market = ("MLB", "spread", "full", "home", "push", day, "NYY", "BOS")
    for start, rungs, stamp in (
        (early, [(-1.5, 0.48), (-1.0, 0.53)], before),
        (early, [(-1.5, 0.90)], after),
        (late, [(-1.5, 0.61)], after),
    ):
        archive.add_game_ladder(*market, start, "book", rungs, stamp)
    archive.write()

    matched = archive.get_game_rungs(*market, f"{day}T17:05:00Z", at=after)
    assert matched["p_over"].tolist() == [0.48, 0.53]
    matched = archive.get_game_rungs(*market, late, at=after)
    assert matched["p_over"].tolist() == [0.61]
    binary = archive.get_game_rungs(
        "MLB", "spread", "full", "home", "loss", day, "NYY", "BOS", early
    )
    assert binary["line"].tolist() == [-1.5]


def test_training_quote_batch_matches_scalar_rows_and_lines(archive):
    later = _TS + datetime.timedelta(hours=1)
    archive._connection.execute(
        "INSERT INTO odds (league, market, game_date, entity, book, ev, observed_at, "
        "under_prob, line) VALUES "
        "('WNBA', 'AST', DATE '2026-05-08', 'P', 'zeta', 2.0, ?, 0.40, 1.5), "
        "('WNBA', 'AST', DATE '2026-05-08', 'P', 'zeta', 3.0, ?, 0.60, 2.5), "
        "('WNBA', 'AST', DATE '2026-05-08', 'Q', 'alpha', 2.4, ?, 0.55, 1.5), "
        "('WNBA', 'AST', DATE '2026-05-08', 'Pickem', 'Underdog', 3.0, ?, 0.50, 3.5)",
        [_TS, later, later, later],
    )
    archive._connection.execute(
        "INSERT INTO lines (league, market, game_date, entity, line, observed_at) VALUES "
        "('WNBA', 'AST', DATE '2026-05-08', 'P', 2.5, ?), "
        "('WNBA', 'AST', DATE '2026-05-08', 'Q', 1.5, ?), "
        "('WNBA', 'AST', DATE '2026-05-08', 'Pickem', 3.5, ?)",
        [later, later, later],
    )
    entities = ["Q", "P", "Pickem", "Missing"]

    batch = archive.get_training_quote_inputs("WNBA", "AST", "2026-05-08", entities)

    for entity in entities:
        rows, line = batch[entity]
        assert rows == archive.get_training_book_quotes("WNBA", "AST", "2026-05-08", entity)
        assert line == archive.get_reference_line("WNBA", "AST", "2026-05-08", entity)
    # Only a pick'em platform lines this entry: a line of record, never a consensus.
    assert batch["Pickem"][1] == 3.5
    assert archive.get_line("WNBA", "AST", "2026-05-08", "Pickem") == 0.0


def test_unpriced_pickem_line_resolves_as_the_platforms_own_symmetric_quote(archive):
    """DFS priced rows begin only in 2026, so pre-2026 pick'em entries archived a bare
    line. That line is the platform's own 50/50 quote, not an absent book — but only
    where nothing priced the entry, and only where the market names the platform."""
    archive._connection.execute(
        "INSERT INTO lines (league, market, game_date, entity, line, observed_at) VALUES "
        "('NFL', 'fantasy points underdog', DATE '2026-05-08', 'P', 11.5, ?), "
        "('NFL', 'fantasy points underdog', DATE '2026-05-08', 'Priced', 9.5, ?), "
        "('NFL', 'receiving yards', DATE '2026-05-08', 'P', 46.5, ?)",
        [_TS, _TS, _TS],
    )
    archive._connection.execute(
        "INSERT INTO odds (league, market, game_date, entity, book, ev, observed_at, "
        "under_prob, line) VALUES "
        "('NFL', 'fantasy points underdog', DATE '2026-05-08', 'Priced', 'Underdog', "
        "10.2, ?, 0.42, 9.5)",
        [_TS],
    )

    def resolve(market, entity):
        rows, legacy = archive.get_training_quote_inputs("NFL", market, "2026-05-08", [entity])[
            entity
        ]
        return rows, resolve_training_quote(
            rows, legacy_line=legacy, fallback_line=5.0, fallback_ev=None, dist="Gamma", cv=1.0
        )

    rows, quote = resolve("fantasy points underdog", "P")
    assert [row.book for row in rows] == ["Underdog"]
    assert (quote.line, quote.over_probability, quote.source) == (11.5, 0.5, "book_direct")
    assert (quote.authenticity, quote.observed_at) == ("pickem", _TS)

    # A real quote outranks the stand-in — a boost prices away from 50/50 and must survive.
    # Its mean is re-derived at the resolving cell's cv/dist, so it need not match the 10.2
    # the boost encoded under whatever config was live then.
    _, priced = resolve("fantasy points underdog", "Priced")
    assert (priced.over_probability, priced.ev) == (
        pytest.approx(0.58),
        pytest.approx(17.4268, abs=1e-4),
    )

    # A sportsbook market's bare line is unattributable: `lines` has no book column.
    rows, unattributed = resolve("receiving yards", "P")
    assert rows == []
    assert (unattributed.source, unattributed.authenticity) == ("neutral_fallback", "synthetic")


def test_auto_migrate_adds_columns_preserving_ev(tmp_path, monkeypatch):
    """Opening a pre-WS1 (7-column) DB heals it: columns added, ev untouched, under NULL."""
    db = tmp_path / "old.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE odds (league TEXT, market TEXT, game_date DATE, entity TEXT, "
        "book TEXT, ev DOUBLE, observed_at TIMESTAMP); "
        "CREATE TABLE lines (league TEXT, market TEXT, game_date DATE, entity TEXT, "
        "line DOUBLE, observed_at TIMESTAMP)"
    )
    con.execute(
        "INSERT INTO odds (league, market, game_date, entity, book, ev, observed_at) "
        "VALUES ('WNBA', 'AST', DATE '2026-05-08', 'P', 'pinnacle', 2.4, ?)",
        [_TS],
    )
    con.close()

    monkeypatch.setenv("SPORTSTRADAMUS_ARCHIVE_DB", str(db))
    if Archive._instance is not None:
        with contextlib.suppress(Exception):
            Archive._instance._connection.close()
        Archive._instance._initialized = False
    a = Archive()
    try:
        assert {"under_prob", "line"} <= a._table_columns("odds")
        row = a._connection.execute("SELECT ev, under_prob, line FROM odds").fetchone()
        assert row == (2.4, None, None)
    finally:
        a._connection.close()
        Archive._instance._initialized = False


def test_add_dfs_write_round_trips(archive):
    """``add_dfs`` stores ``(under_prob, line)`` that re-encode to the stored ``ev``."""
    for league, market in _CELLS:
        dist, cv, gate = _shape(league, market)
        offer = {
            "League": league,
            "Market": market,
            "Player": "Test Player",
            "Date": "2026-05-08",
            "Line": 3.5,
            "Boost": 1.0,
            "Boost_Over": 1.0,
            "Boost_Under": 1.0,
        }
        archive.add_dfs([offer], "Underdog", {})
        archive.write()
        ev, under, line = archive._connection.execute(
            "SELECT ev, under_prob, line FROM odds WHERE entity='Test Player' AND league=? "
            "AND market=?",
            [league, market],
        ).fetchone()
        assert under is not None and line == 3.5
        assert get_ev(line, under, cv, dist=dist, gate=gate) == pytest.approx(ev, abs=1e-6)


def test_one_sided_discounted_offer_stores_payout_implied_under(archive):
    """The 2026-08 Sleeper WNBA poisoning: a one-sided discounted offer (only an
    over at decimal payout 1.35 on a moved 24.5 line) is the platform's own
    claim and must store its payout-implied under-probability — never the
    fabricated fair 50/50 that let the moved line read as market truth."""
    offer = {
        "League": "WNBA",
        "Market": "PRA",
        "Player": "Angel Reese",
        "Date": "2026-08-28",
        "Line": 24.5,
        "Boost_Over": 1.35,
        "Boost_Under": 0.0,
    }
    archive.add_dfs([offer], "Sleeper", {})
    archive.write()

    under, line = archive._connection.execute(
        "SELECT under_prob, line FROM odds WHERE entity='Angel Reese'"
    ).fetchone()
    assert line == 24.5
    assert under == pytest.approx(1 - 1 / 1.35)  # ~0.259, NOT 0.5

    ladder = archive._connection.execute(
        "SELECT line, p_over FROM ladder WHERE entity='Angel Reese'"
    ).fetchall()
    assert ladder == [(24.5, pytest.approx(1 / 1.35))]


def test_multi_tier_ingest_keeps_one_odds_row_and_ladders_every_tier(archive):
    """Two-plus lines for one (Player, Market): exactly one odds row — the tier
    priced nearest even money, higher line winning the tie — while every tier's
    (line, p_over) lands in the ladder table.

    A proportional devig prices each rung at ``p_over = under_payout / (over_payout
    + under_payout)``, so this ladder runs 0.83 / 0.67 / 0.51 over: the platform's
    real number is the near-even 24.5 rung, and that is the rung
    ``prediction.line_movement`` tracks. Ranking on the raw ``Boost_Over`` instead
    would keep the cheap 20.5 rung — a full payout of 1.0 implies certainty, not a
    neutral price.
    """
    base = {
        "League": "WNBA",
        "Market": "PRA",
        "Player": "Tier Player",
        "Date": "2026-08-28",
    }
    offers = [
        {**base, "Line": 24.5, "Boost_Over": 1.95, "Boost_Under": 2.05},
        {**base, "Line": 20.5, "Boost_Over": 1.20, "Boost_Under": 6.00},
        {**base, "Line": 22.5, "Boost_Over": 1.50, "Boost_Under": 3.00},
    ]
    archive.add_dfs(offers, "Sleeper", {})
    archive.write()

    odds = archive._connection.execute(
        "SELECT line, under_prob FROM odds WHERE entity='Tier Player'"
    ).fetchall()
    assert odds == [(24.5, pytest.approx(1.95 / (1.95 + 2.05)))]

    lines = archive._connection.execute(
        "SELECT line FROM lines WHERE entity='Tier Player'"
    ).fetchall()
    assert lines == [(24.5,)]

    ladder = archive._connection.execute(
        "SELECT line, p_over FROM ladder WHERE entity='Tier Player' ORDER BY line"
    ).fetchall()
    assert ladder == [
        (20.5, pytest.approx(6.00 / (1.20 + 6.00))),
        (22.5, pytest.approx(3.00 / (1.50 + 3.00))),
        (24.5, pytest.approx(2.05 / (1.95 + 2.05))),
    ]


def test_confer_prop_write_keeps_shapefree_quote(archive, tmp_path, monkeypatch):
    """Durability guard: the live confer prop-write path must keep the shape-free scheme.

    Replays a synthetic Odds-API event through ``get_props`` (the ``confer --fixture-dir``
    path: the real parser, then ``merge_player_books``) into a real archive, flushes, and
    asserts every player-prop row persists a ``(under_prob, line)`` quote that round-trips
    to its stored ``ev``. Were the write path to regress to ev-only, the quote would silently
    erode from the archive. One row per (player, book): each book stores its OWN line (LeBron
    is priced at 25.5 on DK, 26.5 on FD). Team markets stay ev-only by design
    (``_TEAM_ONLY_MARKETS``) and are not asserted here.
    """
    from sportstradamus import moneylines

    props = {"NBA": {"player_points": "PTS"}}
    game = {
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
                                "price": 1.91,
                            },
                            {
                                "description": "LeBron James",
                                "name": "Under",
                                "point": 25.5,
                                "price": 1.95,
                            },
                            {
                                "description": "Anthony Davis",
                                "name": "Over",
                                "point": 18.5,
                                "price": 1.83,
                            },
                            {
                                "description": "Anthony Davis",
                                "name": "Under",
                                "point": 18.5,
                                "price": 2.05,
                            },
                        ],
                    }
                ],
            },
            {
                "key": "fanduel",
                "markets": [
                    {
                        "key": "player_points",
                        "outcomes": [
                            {
                                "description": "LeBron James",
                                "name": "Over",
                                "point": 26.5,
                                "price": 2.0,
                            },
                            {
                                "description": "LeBron James",
                                "name": "Under",
                                "point": 26.5,
                                "price": 1.87,
                            },
                        ],
                    }
                ],
            },
        ],
    }

    feed = tmp_path / "feed"
    feed.mkdir()
    event = {"id": "ev1", "commence_time": "2026-06-05T00:00:00Z"}
    for name, payload in (
        ("sports.json", [{"key": "basketball_nba", "title": "NBA", "active": True}]),
        ("events_basketball_nba.json", [event]),
        ("odds_basketball_nba_ev1.json", game),
    ):
        (feed / name).write_text(json.dumps(payload))
    # The replay keeps the upcoming-events ledger, which lives in the package's runtime data.
    monkeypatch.setattr(moneylines, "read_upcoming_events", list)
    monkeypatch.setattr(moneylines, "write_upcoming_events", lambda events: None)

    as_of = datetime.datetime(2026, 6, 4, 12, tzinfo=datetime.UTC)
    moneylines.get_props(archive, None, props, date=as_of, fixture_dir=feed)
    archive.write()

    dist, cv, gate = _shape("NBA", "PTS")
    rows = archive._connection.execute(
        "SELECT entity, book, ev, under_prob, line FROM odds WHERE league='NBA' AND market='PTS'"
    ).fetchall()

    assert len(rows) == 3  # Davis@DK, LeBron@DK, LeBron@FD
    for ent, book, ev, under_prob, line in rows:
        assert under_prob is not None and line is not None, f"{ent}/{book} wrote ev-only"
        assert 0.0 <= under_prob <= 1.0 and line > 0
        assert get_ev(line, under_prob, cv, dist=dist, gate=gate) == pytest.approx(ev, abs=1e-6)


# --- WS2 read: NO shape re-encode (collapse-to-cv per the settling verdict) ---
# The settling experiment routed the shaped book to the book-only prediction leg
# (model_prob._book_over_prob), not the archive. get_ev / to_pandas return the stored
# (symmetric-devigged) ev regardless of a fitted book_shape; the WS1 (under_prob, line)
# columns stay for the 2d prob-space feature, not a mean re-encode.

_PLANTED_SHAPE = {"a": 1.3, "b": 1.1, "skew_c": 0.6, "skew_d": -0.1, "n_bins": 9}


def _insert_book_row(archive, league, market, entity, book, ev, under_prob, line):
    archive._connection.execute(
        "INSERT INTO odds (league, market, game_date, entity, book, ev, observed_at, "
        "under_prob, line) VALUES (?, ?, DATE '2026-05-08', ?, ?, ?, ?, ?, ?)",
        [league, market, entity, book, float(ev), _TS, float(under_prob), float(line)],
    )


def test_to_pandas_ignores_book_shape(archive, monkeypatch):
    """to_pandas returns the stored ev whether or not a book_shape is fitted.

    ``fit_book_weights`` weighs every column it is handed, so each one must be a book.
    """
    league, market = "WNBA", "AST"
    _insert_book_row(archive, league, market, "P", "pinnacle", 5.0, 0.62, 1.5)
    archive._connection.execute(
        "INSERT INTO lines (league, market, game_date, entity, line, observed_at) VALUES "
        "('WNBA', 'AST', DATE '2026-05-08', 'P', 1.5, ?)",
        [_TS],
    )

    df0 = archive.to_pandas(league, market)
    assert float(df0.loc[("2026-05-08", "P"), "pinnacle"]) == 5.0
    assert list(df0.columns) == ["pinnacle"]

    monkeypatch.setitem(config.stat_meta[league][market], "book_shape", _PLANTED_SHAPE)
    df1 = archive.to_pandas(league, market)
    assert float(df1.loc[("2026-05-08", "P"), "pinnacle"]) == 5.0


def test_to_pandas_keeps_old_game_lines_only(archive):
    """Rows before the 2023-05-03 prop-format cutoff survive for the two game-line markets only."""
    for market, kept in (("Totals", True), ("Moneyline", True), ("AST", False)):
        archive._connection.execute(
            "INSERT INTO odds (league, market, game_date, entity, book, ev, observed_at, "
            "under_prob, line) VALUES "
            "('WNBA', ?, DATE '2022-06-01', 'P', 'fanduel', 5.0, ?, 0.5, 1.5)",
            [market, _TS],
        )

        assert (("2022-06-01", "P") in archive.to_pandas("WNBA", market).index) is kept, market


def test_composite_under_prob_weights_books(archive):
    """get_composite_under_prob returns the book-weighted mean of the stored under_prob."""
    league, market = "WNBA", "AST"
    _insert_book_row(archive, league, market, "P", "pinnacle", 2.4, 0.55, 1.5)
    _insert_book_row(archive, league, market, "P", "fanduel", 2.6, 0.65, 1.5)

    weights = config.book_weights.get(league, {}).get(market, {})
    wp, wf = weights.get("pinnacle", 1), weights.get("fanduel", 1)
    expected = (wp * 0.55 + wf * 0.65) / (wp + wf)

    got = archive.get_composite_under_prob(league, market, "2026-05-08", "P")
    assert got == pytest.approx(expected)
    # No book quote -> NaN, so the caller falls back to the symmetric get_odds feature.
    assert np.isnan(archive.get_composite_under_prob(league, market, "2026-05-08", "ghost"))


def test_team_market_readers_split_defaulting_from_null_on_a_miss(archive):
    """An unquoted game reads NaN through ``get_team_market``, defaulted through the pair.

    Both semantics are load-bearing and must not converge. ``get_moneyline`` /
    ``get_total`` default because the gamelog builds the same feature columns with the
    same miss values — the model would otherwise see different inputs in training and
    serving. ``get_team_market`` stays NaN so snapshot writers can tell an unquoted
    game from a real pick'em; collapsing that distinction once hid a whole league
    going unfetched behind a plausible-looking 0.5.
    """
    assert np.isnan(archive.get_team_market("MLB", "Moneyline", "2026-05-08", "ATH"))
    assert np.isnan(archive.get_team_market("MLB", "Totals", "2026-05-08", "ATH"))

    assert archive.get_moneyline("MLB", "2026-05-08", "ATH") == 0.5
    assert archive.get_total("MLB", "2026-05-08", "ATH") == archive.default_totals["MLB"]

    _insert_book_row(archive, "MLB", "Moneyline", "ATH", "pinnacle", 0.62, 0.5, 0.0)
    assert archive.get_moneyline("MLB", "2026-05-08", "ATH") == pytest.approx(0.62)
    assert archive.get_team_market("MLB", "Moneyline", "2026-05-08", "ATH") == pytest.approx(0.62)


def test_an_unquoted_game_reads_the_average_total_reflect_fitted(archive, tmp_path, monkeypatch):
    path = tmp_path / "default_totals.json"
    monkeypatch.setattr(nightly, "DEFAULT_TOTALS_PATH", path)
    monkeypatch.setattr(archive_module, "DEFAULT_TOTALS_PATH", path)
    nhl = StatsNHL()
    nhl.gamelog = pd.DataFrame(
        {
            # Game 1's second skater repeats its team's total; game 4 is over a year old.
            "gameId": [1, 1, 1, 2, 4],
            "team": ["BOS", "BOS", "NYR", "BOS", "BOS"],
            "gameDate": ["2026-12-20", "2026-12-20", "2026-12-20", "2026-12-28", "2025-12-01"],
            "totals": [3.5, 3.5, 2.5, 3.3, 9.0],
        }
    )
    nightly.refit_default_totals({"NHL": nhl, "MLB": StatsMLB()})

    archive._initialized = False
    archive = Archive()

    assert archive.get_total("NHL", "2026-12-30", "BOS") == pytest.approx(3.1)
    # A league with no log keeps the typed total.
    assert (
        archive.get_total("MLB", "2026-12-30", "NYY") == archive_module.DEFAULT_TEAM_TOTALS["MLB"]
    )


def _reset_archive_singleton() -> None:
    inst = Archive._instance
    if inst is None:
        return
    con = getattr(inst, "_connection", None)
    if con is not None:
        with contextlib.suppress(Exception):
            con.close()
    inst._initialized = False
    Archive._instance = None


def test_lazy_archive_construction_does_not_open_db(tmp_path, monkeypatch):
    """LazyArchive defers the DuckDB lock until the first attribute read.

    The production regression: the Streamlit dashboard transitively imports
    ``sportstradamus.stats``, which once did ``archive = Archive()`` at module top, so the
    long-lived dashboard held the archive lock forever and every overlapping cron job
    (prophecize, confer, vigil) crashed on import.
    """
    archive_db = tmp_path / "archive.duckdb"
    monkeypatch.setenv("SPORTSTRADAMUS_ARCHIVE_DB", str(archive_db))
    _reset_archive_singleton()
    try:
        proxy = LazyArchive()
        assert Archive._instance is None, "LazyArchive() must not construct the Archive singleton"
        assert not archive_db.exists(), (
            "LazyArchive() must not create the DuckDB file at construction time"
        )

        # First attribute access realizes the singleton and opens the DB.
        _ = proxy.default_totals
        assert Archive._instance is not None
        assert archive_db.exists()
    finally:
        _reset_archive_singleton()


def test_stats_module_import_does_not_open_archive(tmp_path, monkeypatch):
    """``from sportstradamus.stats.base import archive`` must not acquire the DuckDB lock.

    This is the exact import pattern every Stats subclass uses (mlb.py,
    nba.py, nfl.py, etc.) and the path the dashboard hits transitively.
    """
    archive_db = tmp_path / "archive.duckdb"
    monkeypatch.setenv("SPORTSTRADAMUS_ARCHIVE_DB", str(archive_db))
    _reset_archive_singleton()
    try:
        from sportstradamus.stats import base

        importlib.reload(base)

        assert Archive._instance is None, (
            "Importing sportstradamus.stats.base must not construct Archive"
        )
        assert type(base.archive).__name__ == "LazyArchive", (
            f"base.archive should be LazyArchive, got {type(base.archive).__name__}"
        )
        assert not archive_db.exists(), "Importing the module must not create the DuckDB file"
    finally:
        _reset_archive_singleton()


# Enough writers, and rows per write, that the writes overlap: a shared temp file then
# loses a rename or tears the target.
_WRITERS = 8
_ROWS = 20_000


def test_concurrent_writers_of_one_target_all_land_a_whole_file(tmp_path):
    """Every atomic write in ``helpers/io.py`` stages to a temp file of its own.

    The temp name used to be fixed (``<path>.tmp``), so writers of one target shared it: on
    2026-11-23 four parallel MLB re-quotes rewrote ``leagues/MLB/game_starts.parquet``
    together, two died on the rename and the store came out corrupt.
    """
    target = tmp_path / "game_starts.parquet"
    frames = [pd.DataFrame({"writer": writer, "row": range(_ROWS)}) for writer in range(_WRITERS)]
    start = threading.Barrier(_WRITERS)

    def write(frame):
        start.wait()
        io.atomic_write_parquet(frame, target)

    with ThreadPoolExecutor(_WRITERS) as pool:
        list(pool.map(write, frames))

    landed = pd.read_parquet(target)
    assert landed.equals(frames[landed["writer"].iloc[0]])
    assert list(tmp_path.iterdir()) == [target]


class _FailsMidWrite:
    """A frame whose parquet write dies after half writing its file."""

    def to_parquet(self, path, **_kwargs):
        Path(path).write_bytes(b"PAR1 half a file")
        raise OSError("disk full")


def test_a_failed_write_removes_its_temp_and_keeps_the_target(tmp_path):
    target = tmp_path / "game_starts.parquet"
    stored = pd.DataFrame({"row": [1, 2, 3]})
    io.atomic_write_parquet(stored, target)

    with pytest.raises(OSError, match="disk full"):
        io.atomic_write_parquet(_FailsMidWrite(), target)

    pd.testing.assert_frame_equal(pd.read_parquet(target), stored)
    assert list(tmp_path.iterdir()) == [target]
