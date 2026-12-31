"""The I6d levelled training read, against docs/handoffs/i6d-decode-preregistration.md.

Pins the protocol's read-time rules on hand-built rows: the stamp layer (§2), the producer
class (§3), a migrated row's decode block (§4), the pre-registered decodes (§7) and every §11
levelling rule; then the source a levelled cohort resolves to, the archive read that joins each
row's same-observation ladder rung, and the training join asking for that read. The decode
table is a fixture throughout; ``scripts/fit_book_decode.py`` writes the committed one.

Then the report-only book level on a cell's test-half sportsbook rows (prereg §13(iv)), which no
gate reads, and ``Archive.get_book_line_histories``: every posted rung from ``ladder`` with its
de-vigged ``p_over``, visible only once :meth:`Archive.write` flushes them, which is why
prophecize snapshots line movement after its flush.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import math
import sys
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import book_levelling
from sportstradamus.helpers.archive import Archive
from sportstradamus.helpers.book_levelling import (
    WS1_NATIVE_FROM,
    BlockVerdict,
    block_key,
    decode_under,
    is_native,
    level_book_rows,
    stamp_layer,
)
from sportstradamus.helpers.io import market_file_slug
from sportstradamus.helpers.training_quotes import (
    AUTHENTIC,
    LADDER_REPAIRED,
    REDECODED,
    ArchivedBookQuote,
    resolve_training_quote,
)
from sportstradamus.stats import base as base_mod
from sportstradamus.stats import combo_quote
from sportstradamus.training.report import write_model_stats

report_module = sys.modules["sportstradamus.training.report"]

_LEAGUE, _MARKET = "NFL", "receptions"
_LINE, _EV = 4.5, 4.1
# Before the WS1 writer: a migrated midnight stamp, in one live epoch.
_OLD_GAME = datetime.date(2025, 11, 2)
_MIDNIGHT = datetime.datetime(2025, 11, 2)
_EPOCH = (_LEAGUE, _MARKET, "live", "2025-11")
# After it: a native live poll and a backfill stamp.
_NEW_GAME = datetime.date(2026, 9, 13)
_NEW_POLL = datetime.datetime(2026, 9, 13, 11, 37)
_NEW_STAMP = datetime.datetime(2026, 9, 13, 1)


@pytest.fixture
def table(monkeypatch):
    """Install a fixture decode table; ``decode_table`` is cached, so patch the name."""

    def install(verdicts):
        monkeypatch.setattr(book_levelling, "decode_table", lambda: verdicts)

    return install


def test_a_rows_layer_producer_and_block():
    """Only an exact stamp hour is a stamp layer; a backfill blocks by season, the rest by month."""
    layers = [
        (datetime.datetime(2025, 1, 5, 1), "01:00"),
        (datetime.datetime(2025, 1, 5, 1, 0, 0, 500), "live"),
        (datetime.datetime(2025, 1, 5, 3), "live"),
        (datetime.datetime(2025, 1, 5), "00:00"),
        (datetime.datetime(2025, 1, 5, 23), "23:00"),
    ]
    assert [stamp_layer(observed_at) for observed_at, _ in layers] == [layer for _, layer in layers]

    assert not is_native("00:00", _NEW_POLL, 0.4)
    assert not is_native("live", WS1_NATIVE_FROM - datetime.timedelta(seconds=1), None)
    assert is_native("live", WS1_NATIVE_FROM, None)
    assert is_native("01:00", _NEW_STAMP, 0.55)
    assert not is_native("01:00", _NEW_STAMP, None)

    blocks = [
        ("NFL", datetime.date(2024, 1, 7), "01:00", ("01:00", "2023")),
        ("NBA", datetime.date(2025, 10, 21), "01:00", ("01:00", "2025")),
        ("MLB", datetime.date(2025, 4, 2), "02:00", ("02:00", "2025")),
        ("NHL", datetime.date(2025, 11, 3), "00:00", ("live", "2025-11")),
        ("NHL", datetime.date(2025, 11, 3), "live", ("live", "2025-11")),
    ]
    for league, game_date, layer, key in blocks:
        assert block_key(league, game_date, layer) == key, (league, game_date, layer)


def test_the_negbin_decode_keeps_its_dispersion_at_cv_one():
    """At cv 1 with no ``r`` get_odds reads NegBin as Poisson; the decode passes r = 1/cv."""
    negbin = decode_under("NegBin", 0.5, 0.4, 1.0)

    assert negbin == pytest.approx(1 / 1.4)  # geometric P(X = 0) at mean 0.4
    assert negbin != pytest.approx(decode_under("Poisson", 0.5, 0.4, None))
    assert decode_under("Poisson", 0.5, 0.4, None) == pytest.approx(math.exp(-0.4))
    with pytest.raises(ValueError, match="DPO"):
        decode_under("DPO", 0.5, 0.4, 1.0)


def test_a_midnight_row_in_an_accepted_block_is_redecoded(table):
    table({_EPOCH: BlockVerdict("NegBin", 0.6)})
    row = ArchivedBookQuote("draftkings", _EV, 0.47, _LINE, _MIDNIGHT)

    [levelled] = level_book_rows(_LEAGUE, _MARKET, _OLD_GAME, [row])

    assert levelled == dataclasses.replace(
        row, under_probability=decode_under("NegBin", _LINE, _EV, 0.6), levelling=REDECODED
    )


def test_an_even_native_row_without_a_rung_drops_only_under_sure_books(table):
    table({})
    cases = [
        ((0.82, 0.85), _LINE, False),
        ((0.82, 0.85), _LINE + 1, True),
        ((0.60, 0.70), _LINE, True),
        # §11 asks the median to exceed .70; at .70 the even price stands.
        ((0.70, 0.70), _LINE, True),
    ]
    for others, others_line, kept in cases:
        even = ArchivedBookQuote("draftkings", _EV, 0.5, _LINE, _NEW_POLL)
        rows = [
            even,
            *(
                ArchivedBookQuote(book, _EV, under, others_line, _NEW_POLL)
                for book, under in zip(("fanduel", "betmgm"), others, strict=True)
            ),
            # A pick'em platform is never book evidence, however sure it reads.
            ArchivedBookQuote("Underdog", _EV, 0.95, _LINE, _NEW_POLL),
        ]
        expected = rows if kept else rows[1:]
        assert level_book_rows(_LEAGUE, _MARKET, _NEW_GAME, rows) == expected, others


def test_a_levelled_cohort_names_its_source_and_stays_authentic():
    cases = [
        ((REDECODED, LADDER_REPAIRED), "book_redecoded"),
        ((REDECODED, None), "book_redecoded"),
        ((LADDER_REPAIRED, None), "book_ladder_repaired"),
        ((None, None), "book_direct"),
    ]
    for levellings, source in cases:
        rows = [
            ArchivedBookQuote(book, _EV, 0.45, _LINE, _NEW_POLL, levelling=levelling)
            for book, levelling in zip(("draftkings", "fanduel"), levellings, strict=True)
        ]
        quote = resolve_training_quote(
            rows, legacy_line=_LINE, fallback_line=_LINE, fallback_ev=None, dist="NegBin", cv=0.6
        )
        assert (quote.source, quote.authenticity) == (source, AUTHENTIC), levellings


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


def test_the_archive_read_levels_against_the_same_observation_rung(archive, table):
    table({_EPOCH: BlockVerdict("NegBin", 0.6)})
    stamp = datetime.datetime(2025, 11, 2, 1)
    cell = [_LEAGUE, _MARKET, _OLD_GAME, "P"]
    archive._connection.executemany(
        "INSERT INTO odds (league, market, game_date, entity, book, ev, observed_at, "
        "under_prob, line) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            [*cell, "draftkings", _EV, stamp, 0.45, _LINE],
            [*cell, "fanduel", _EV, _MIDNIGHT, 0.47, _LINE],
        ],
    )
    archive._connection.executemany(
        "INSERT INTO ladder (league, market, game_date, entity, book, line, p_over, "
        "observed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            # Two rungs on the row's own line and observation average to its rung, .61.
            [*cell, "draftkings", _LINE, 0.60, stamp],
            [*cell, "draftkings", _LINE, 0.62, stamp],
            # Neither another line nor another observation is the row's rung.
            [*cell, "draftkings", _LINE + 1, 0.30, stamp],
            [*cell, "draftkings", _LINE, 0.90, stamp - datetime.timedelta(minutes=30)],
        ],
    )
    at = datetime.datetime(2025, 11, 2, 12)

    stored, stored_line = archive.get_training_quote_inputs(
        _LEAGUE, _MARKET, _OLD_GAME, ["P"], at=at
    )["P"]
    (repaired, redecoded), line = archive.get_training_quote_inputs(
        _LEAGUE, _MARKET, _OLD_GAME, ["P"], at=at, levelled=True
    )["P"]

    assert stored == [
        ArchivedBookQuote("draftkings", _EV, 0.45, _LINE, stamp),
        ArchivedBookQuote("fanduel", _EV, 0.47, _LINE, _MIDNIGHT),
    ]
    assert (repaired.book, repaired.levelling) == ("draftkings", LADDER_REPAIRED)
    assert repaired.ladder_over_probability == pytest.approx(0.61)
    assert repaired.under_probability == pytest.approx(0.39)
    assert redecoded == dataclasses.replace(
        stored[1], under_probability=decode_under("NegBin", _LINE, _EV, 0.6), levelling=REDECODED
    )
    assert line == stored_line == _LINE


class _RecordingArchive:
    def __init__(self):
        self.calls = []

    def get_training_quote_inputs(self, _league, market, _date, entities, **kwargs):
        self.calls.append((market, kwargs))
        return dict.fromkeys(entities, ([], 0.0))


class _Stub:
    league = "WNBA"
    resolve_player_market_odds = base_mod.Stats.resolve_player_market_odds

    def check_combo_markets(self, *args, **kwargs):
        return np.nan


def test_the_training_join_reads_every_quote_levelled(monkeypatch):
    archive = _RecordingArchive()
    monkeypatch.setattr(base_mod, "archive", archive)
    monkeypatch.setattr(combo_quote, "archive", archive)
    at = datetime.datetime(2026, 5, 8, 16)
    stats = pd.DataFrame({"Avg10": [20.0]}, index=["P"])

    _Stub().resolve_player_market_odds(stats, "PRA", "2026-05-08", at)

    # The unpriced player takes the combo pass, whose component and combo reads level too.
    assert {market for market, _ in archive.calls} == {"PRA", "PTS", "REB", "AST"}
    assert all(kwargs == {"at": at, "levelled": True} for _, kwargs in archive.calls)


_CLASSES = ("native", "redecoded", "ladder")


def _levelled_frame() -> pd.DataFrame:
    """Two authentic rows per levelling class, with two pick'em rows interleaved.

    Book over = 1 - Odds, so the authentic gaps (book over - y) are -.40 and .45 for
    ``book_direct``, .70 and -.62 for ``book_redecoded``, -.48 and .30 for
    ``book_ladder_repaired``; the pick'em rows' -.10 and .10 must not count.
    """
    return pd.DataFrame(
        {
            "Odds": [0.40, 0.10, 0.30, 0.48, 0.90, 0.55, 0.62, 0.70],
            "Line": [4.5, 3.5, 2.5, 6.5, 3.5, 4.5, 2.5, 6.5],
            "Result": [6.0, 9.0, 1.0, 7.0, 0.0, 3.0, 4.0, 2.0],
            "QuoteAuthenticity": [
                "authentic",
                "pickem",
                "authentic",
                "authentic",
                "pickem",
                "authentic",
                "authentic",
                "authentic",
            ],
            "QuoteSource": [
                "book_direct",
                "book_direct",
                "book_redecoded",
                "book_ladder_repaired",
                "book_direct",
                "book_direct",
                "book_redecoded",
                "book_ladder_repaired",
            ],
        }
    )


def _reported(tmp_path, frame: pd.DataFrame) -> pd.Series:
    """The cell's ``model_stats`` row the report persists with ``frame`` as its dumped test set."""
    frame = frame.assign(MeanYr=3.0, Blended_EV=3.0)
    frame.to_csv(tmp_path / f"{market_file_slug('NBA', 'FGA')}.csv", index=False)
    model = {
        "distribution": "SkewNormal",
        "metrics": {"model": {}, "book_baseline": {}},
        "diagnostics": {},
        "params": {},
        "hist_gate": 0.0,
    }
    stats = tmp_path / "model_stats.parquet"
    gates = {"ship": True, **dict.fromkeys(report_module.GATE_TWIN_COLUMNS.values(), 0.01)}
    with (
        mock.patch.object(report_module, "_TEST_SETS_DIR", tmp_path),
        mock.patch.object(report_module, "MODEL_STATS_PATH", stats),
        mock.patch.object(report_module, "MODEL_STATS_CSV_PATH", stats.with_suffix(".csv")),
        mock.patch.object(report_module, "compute_gates", return_value=gates),
    ):
        write_model_stats({"NBA": {"FGA": model}}, {}, {})
    return pd.read_parquet(stats).iloc[0]


def test_book_citl_splits_the_sportsbook_rows_by_levelling_class(tmp_path):
    out = _reported(tmp_path, _levelled_frame())

    assert out["book_citl_offline"] == pytest.approx(-0.05 / 6)
    assert out["book_citl_native"] == pytest.approx(0.025)
    assert out["book_citl_redecoded"] == pytest.approx(0.04)
    assert out["book_citl_ladder"] == pytest.approx(-0.09)
    for name in _CLASSES:
        assert out[f"book_share_{name}"] == pytest.approx(1 / 3)
    # The monitor layers beside the gates, from the same dumped test set.
    assert bool(out["ship"]) is True


def test_a_push_counts_as_half_an_over(tmp_path):
    frame = pd.DataFrame(
        {
            "Odds": [0.30, 0.50],
            "Line": [4.0, 2.5],
            "Result": [4.0, 3.0],
            "QuoteAuthenticity": "authentic",
            "QuoteSource": "book_direct",
        }
    )
    # .70 - .5 at the push and .50 - 1 on the over; reading the push as an under gives .10,
    # as an over -.40.
    assert _reported(tmp_path, frame)["book_citl_offline"] == pytest.approx(-0.15)


_DAY = datetime.date(2026, 9, 6)


_T0 = datetime.datetime(2026, 9, 6, 15, 0, 0)


_LATER = _T0 + datetime.timedelta(minutes=30)


def _keys(*triples: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(triples, columns=["league", "entity", "market"])


def test_every_rung_comes_back_with_its_price_in_poll_order(archive):
    later_rungs = [(0.5, 0.70), (1.5, 0.44), (2.5, 0.21)]
    first_rungs = [(0.5, 0.72), (1.5, 0.41), (2.5, 0.18)]
    # Staged out of order: the reader, not the insert order, owns the chronology.
    archive.add_ladder("NFL", "tds", _DAY, "Player A", "Sleeper", later_rungs, _LATER)
    archive.add_ladder("NFL", "tds", _DAY, "Player A", "Sleeper", first_rungs, _T0)
    archive.write()

    got = archive.get_book_line_histories(
        _keys(("NFL", "Player A", "tds")), books=["Sleeper"], since=_DAY
    )

    assert list(got.columns) == [
        "league",
        "market",
        "game_date",
        "entity",
        "book",
        "observed_at",
        "line",
        "p_over",
    ]
    assert got["observed_at"].is_monotonic_increasing
    polls = {
        stamp: sorted(zip(rows["line"], rows["p_over"], strict=True))
        for stamp, rows in got.groupby("observed_at")
    }
    assert polls == {pd.Timestamp(_T0): first_rungs, pd.Timestamp(_LATER): later_rungs}


def test_staged_rungs_stay_invisible_until_flushed(archive):
    archive.add_ladder("NFL", "tds", _DAY, "Player A", "Underdog", [(0.5, 0.55)], _T0)
    keys = _keys(("NFL", "Player A", "tds"))

    assert archive.get_book_line_histories(keys, books=["Underdog"], since=_DAY).empty
    archive.write()
    assert len(archive.get_book_line_histories(keys, books=["Underdog"], since=_DAY)) == 1
