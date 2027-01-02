"""DuckDB-backed odds/EV archive.

The :class:`Archive` singleton is the only authorized entrypoint for reading
and writing the on-disk odds archive at ``archive/archive.duckdb``.
Consumers share the single instance so that in-memory transactions stay
consistent across the scrape/predict pipeline.

Schema (created on first connect):

* ``odds(league, market, game_date, entity, book, ev, observed_at, under_prob,
  line)`` — one row per (slate-entry, book, observation). ``entity`` is a
  player name for player props or a team name for moneyline / totals /
  spreads / team markets. ``observed_at`` is set at write time so successive
  polls accrue a time-series rather than overwriting per-book EVs.
  ``under_prob``/``line`` are the shape-free quote (see the DDL below).
* ``lines(league, market, game_date, entity, line, observed_at)`` — the
  line-of-record log: every observed line value with its observation
  timestamp. Skipped for moneyline / totals / spreads / team-only markets,
  which are pure EV. No ``book`` column, so a reader cannot tell a DFS line
  from a sharp one: the consensus line is read from ``odds.line``
  (:meth:`Archive.get_line`) and this log is only what an entry with no
  sportsbook line is graded at (:meth:`Archive.get_reference_line`).
* ``ladder(league, market, game_date, entity, book, line, p_over,
  observed_at)`` — every rung a book posted on every poll. ``odds`` keeps
  only one tier per player-market, so this is the sole record of how a
  book's own number moved (``prediction.line_movement``).

:func:`clean_archive` drops dates older than ``cutoff_date`` and prunes
combo / matchup pseudo-entities (``" + "``, ``" vs. "``).
"""

from __future__ import annotations

import datetime
import operator
import os
import time
import warnings
from collections.abc import Iterable, Sequence
from datetime import timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from sportstradamus.helpers.book_levelling import level_book_rows
from sportstradamus.helpers.config import book_gate, book_weights, stat_cv, stat_dist, stat_map
from sportstradamus.helpers.distributions import (
    UNDERDOG_BOOST_BASELINE,
    dfs_boost_probs,
    ev_ceiling,
    get_ev,
)
from sportstradamus.helpers.io import DEFAULT_TOTALS_PATH, read_json
from sportstradamus.helpers.text import remove_accents
from sportstradamus.helpers.training_quotes import (
    DFS_PLATFORM_BOOKS,
    ArchivedBookQuote,
    pickem_quote,
    sportsbook_cohort,
)

# Markets whose value schema is per-book EV only (no Lines table rows).
_TEAM_ONLY_MARKETS = frozenset({"Moneyline", "Totals", "1st 1 innings"})

# Columns _book_rows may interpolate into SQL; anything else is an injection vector.
_BOOK_VALUE_COLS = frozenset({"ev", "under_prob"})

# Guards on the weighted book consensus: a DFS platform reposting a moved or
# discounted line (the 2026-08 Sleeper WNBA incident) must not read as market truth.
# A median line is only meaningful with at least this many lined book rows.
_DIVERGENCE_MIN_BOOKS = 3
# Normal cross-book jitter is half a point; only lines at least this far off the median drop.
_DIVERGENCE_ABS_FLOOR = 2.0
# High lines jitter proportionally, so the tolerance also scales with the median.
_DIVERGENCE_REL_FACTOR = 0.25
DEFAULT_DB_PATH = Path("archive/archive.duckdb")

# clean_archive's default cutoff: the retention window carried over from the
# original klepto-backed archive.
_ARCHIVE_RETENTION_DAYS = 365 * 4

# get_book_line_histories joins the caller's key frame through this DuckDB view.
_KEY_JOIN_VIEW = "book_line_history_keys"
_BOOK_LINE_HISTORY_COLS = [
    "league",
    "market",
    "game_date",
    "entity",
    "book",
    "observed_at",
    "line",
    "p_over",
]

# A poll stamps its rungs seconds apart; rungs within this of a book's last stamp are one poll.
LADDER_POLL_TOLERANCE_S = 300
_LADDER_RUNG_COLS = ["entity", "book", "line", "p_over", "observed_at"]
# Scheduled starts vary slightly across feeds. Keep the nearest event inside one hour so
# separate games between the same clubs cannot silently share a ladder.
_GAME_START_TOLERANCE_S = 60 * 60
_GAME_ENTITY_TIME = "%Y%m%d%H%M%S"
# get_pregame_rungs joins the caller's games through this DuckDB view.
_STARTS_JOIN_VIEW = "pregame_rung_starts"
_PREGAME_RUNG_COLS = ["market", "game_date", "entity", "book", "line", "p_over", "observed_at"]

# A training row reads the books' quotes this many hours before its game starts: the last board
# before the game, as live serving prices it (owner, 2026-11-20).
TRAINING_LOOKBACK_HOURS: int = 1
TRAINING_LOOKBACK = timedelta(hours=TRAINING_LOOKBACK_HOURS)

# Game lines for a finished game are read as of 15:00 UTC on its game date: after the
# morning confer poll (13:30 UTC, 14:30 in winter) and before any regular US start.
GAME_LINE_TRAINING_CUTOFF = timedelta(hours=15)

# Total seconds to wait for a conflicting writer (e.g. a confer pass that's
# still flushing) to release the DuckDB file lock before giving up. DuckDB
# holds the lock for the lifetime of the connection, so this is sized to
# absorb a typical concurrent job wrapping up while the next one starts.
# Override via ``SPORTSTRADAMUS_ARCHIVE_LOCK_WAIT_SECONDS`` for tuning;
# set to 0 to disable retries (the legacy behaviour).
_LOCK_WAIT_SECONDS_DEFAULT: float = 120.0
_LOCK_BACKOFF_INITIAL: float = 2.0
_LOCK_BACKOFF_MAX: float = 16.0

# Typed team totals, used in two places. ``Archive.default_totals`` reads one for a league
# ``reflect`` has fitted no average for yet: a box with no game log. ``totals gain`` is a slope
# per this many points (``Stats.profile_market``): a unit, which the trained trees split on and
# the stored matrices hold, so it stays put where the average moves.
DEFAULT_TEAM_TOTALS = {
    "MLB": 4.671,
    "NBA": 111.667,
    "WNBA": 81.667,
    "NFL": 22.668,
    "NHL": 2.674,
}

# The version ``Archive._upgrade_schema`` leaves an archive at, kept in its ``schema_version``
# table. An archive stamped with it skips the upgrade on connect, so bump it with every change
# to the schema or the upgrade.
_SCHEMA_VERSION = 1

# No PRIMARY KEY: DuckDB's PK creates an ART index that bloats the DB ~10x for
# this row count. Lookups don't need the index — zone-map pruning on naturally
# sorted data scans 15M rows in ~1ms. ``observed_at`` is left nullable in DDL
# so the auto-migration path below can backfill in place against pre-rework
# DBs without rebuilding the table.
#
# ``under_prob`` / ``line`` are the shape-free book quote (the de-vigged
# under-probability and the line it was quoted at), stored so the distribution
# shape need not be baked into ``ev``. They are nullable: team-market writes and
# rows whose quote was never recovered leave them NULL, and readers fall back to
# ``ev``. Player-prop writes populate them.
_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS odds (
    league       TEXT NOT NULL,
    market       TEXT NOT NULL,
    game_date    DATE NOT NULL,
    entity       TEXT NOT NULL,
    book         TEXT NOT NULL,
    ev           DOUBLE,
    observed_at  TIMESTAMP,
    under_prob   DOUBLE,
    line         DOUBLE
);
CREATE TABLE IF NOT EXISTS lines (
    league       TEXT NOT NULL,
    market       TEXT NOT NULL,
    game_date    DATE NOT NULL,
    entity       TEXT NOT NULL,
    line         DOUBLE NOT NULL,
    observed_at  TIMESTAMP
);
CREATE TABLE IF NOT EXISTS ladder (
    league       TEXT NOT NULL,
    market       TEXT NOT NULL,
    game_date    DATE NOT NULL,
    entity       TEXT NOT NULL,
    book         TEXT NOT NULL,
    line         DOUBLE NOT NULL,
    p_over       DOUBLE NOT NULL,
    observed_at  TIMESTAMP
);
"""


def _utc_now() -> datetime.datetime:
    """The current UTC time without a zone, the form every archive timestamp column holds."""
    return datetime.datetime.now(datetime.UTC).replace(tzinfo=None)


def _safe_date(d: str | datetime.date | None) -> datetime.date | None:
    """Return a :class:`date` for ISO-format strings, ``None`` for junk input."""
    if d is None or d == "":
        return None
    if isinstance(d, datetime.date):
        return d
    try:
        return datetime.datetime.strptime(str(d)[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def _consensus_line(values: list[float]) -> float:
    """Median of observed lines floored to the half-point; ``0.0`` when nothing usable."""
    if not values:
        return 0.0
    line = np.floor(2 * np.median(values)) / 2
    return 0.0 if np.isnan(line) else float(line)


def _sportsbook_line(quotes: Iterable[tuple[str, float | None]]) -> float:
    """Consensus over the lines the sportsbooks post; ``0.0`` when none posts one.

    A pick'em platform's line never counts: it is the entry being graded, not
    evidence of where the market sits.
    """
    return _consensus_line(
        [line for book, line in quotes if line is not None and book not in DFS_PLATFORM_BOOKS]
    )


def dfs_offer_probs(offer: dict, platform: str) -> list[float]:
    """Payout-implied ``[p_over, p_under]`` for one DFS offer.

    ``Boost_Over``/``Boost_Under`` are full decimal payouts on Sleeper but
    modifiers on the standard slot payout on Underdog, so Underdog converts
    through ``UNDERDOG_BOOST_BASELINE`` before the devig. A genuinely one-sided
    offer keeps its missing side missing — fabricating the symmetric twin let
    moved lines archive as fair 50/50 quotes.
    """
    over = offer.get("Boost_Over", 0)
    under = offer.get("Boost_Under", 0)
    if platform == "Underdog":
        over, under = over * UNDERDOG_BOOST_BASELINE, under * UNDERDOG_BOOST_BASELINE
    return dfs_boost_probs(over, under)


def _drop_divergent_lines(
    rows: list[tuple[str, float | None, float | None]],
) -> list[tuple[str, float | None, float | None]]:
    """Drop rows whose line sits far off the cohort median line.

    A row that far from the pack is quoting a different offer (a DFS platform's
    moved/discounted tier). The median only means anything with at least
    ``_DIVERGENCE_MIN_BOOKS`` lined rows — below that the filter is inert — and
    NULL-line rows (team markets, pre-migration history) are never dropped.
    """
    lined = [float(row[2]) for row in rows if row[2] is not None and np.isfinite(row[2])]
    if len(lined) < _DIVERGENCE_MIN_BOOKS:
        return rows
    median_line = float(np.median(lined))
    allowed = max(_DIVERGENCE_ABS_FLOOR, _DIVERGENCE_REL_FACTOR * median_line)
    return [
        row
        for row in rows
        if row[2] is None or not np.isfinite(row[2]) or abs(float(row[2]) - median_line) <= allowed
    ]


def archive_market(league: str, market: str) -> str:
    """Archive key for a market label already renamed through its platform's ``stat_map``."""
    if league == "NHL":
        market = {"AST": "assists", "PTS": "points", "BLK": "blocked"}.get(market, market)
    if league in ("NBA", "WNBA"):
        market = market.replace("underdog", "prizepicks")
    return market


def cell_market(league: str, platform: str, label: str) -> str | None:
    """The league's own cell key for a platform's market label; ``None`` when it has no cell.

    A label the platform's ``stat_map`` lacks has no cell. The map names a market
    the same for every league, while the model cell, the gamelog column and the
    archive go by the league's own name: NHL ``AST`` is the ``assists`` cell.
    ``label`` is the platform's raw label, not a name the map has already renamed.
    """
    mapped = stat_map[platform].get(label)
    return None if mapped is None else archive_market(league, mapped)


def _resolve_market(league: str, raw_market: str, key: dict) -> str:
    """Rename a sportsbook-native market string to its canonical per-league name."""
    market = raw_market.replace("H2H ", "")
    return archive_market(league, key.get(market, market))


def clean_archive(cutoff_date: datetime.date | None = None) -> None:
    """Drop stale dates and combo/matchup pseudo-entities from the archive.

    Operates on the singleton :class:`Archive`'s connection. ``cutoff_date``
    defaults to four years before today (the original klepto window).
    """
    if cutoff_date is None:
        cutoff_date = (
            datetime.datetime.today() - datetime.timedelta(days=_ARCHIVE_RETENTION_DAYS)
        ).date()
    a = Archive()
    con = a._connection
    con.execute("DELETE FROM odds WHERE game_date < ?", [cutoff_date])
    con.execute("DELETE FROM lines WHERE game_date < ?", [cutoff_date])
    con.execute("DELETE FROM odds WHERE entity LIKE '% + %' OR entity LIKE '% vs. %'")
    con.execute("DELETE FROM lines WHERE entity LIKE '% + %' OR entity LIKE '% vs. %'")
    con.commit()


class Archive:
    """Singleton wrapper around the DuckDB-backed odds archive.

    On first instantiation the connection is opened against
    ``archive/archive.duckdb`` (created if missing) and the schema is
    applied. All public read methods are point-lookups by
    ``(league, market, game_date, entity)``; write methods accumulate into
    a transaction that is committed by :meth:`write`.
    """

    _instance: Archive | None = None

    @staticmethod
    def _connect_once(db_path: Path) -> duckdb.DuckDBPyConnection:
        read_only = os.environ.get("SPORTSTRADAMUS_ARCHIVE_READ_ONLY") == "1"
        if read_only:
            return duckdb.connect(str(db_path), read_only=True)
        # DuckDB <=1.1.x can leave a .wal that replays a bare CREATE TABLE
        # against an already-checkpointed catalog after a hard kill — the
        # connection then refuses to open at all. Quarantine the stale WAL
        # so the next run heals itself; the schema DDL below is idempotent.
        try:
            return duckdb.connect(str(db_path))
        except duckdb.CatalogException as exc:
            if "Failure while replaying WAL" not in str(exc):
                raise
            wal = Path(str(db_path) + ".wal")
            if not wal.exists():
                raise
            ts = _utc_now().strftime("%Y%m%dT%H%M%SZ")
            quarantined = wal.with_name(wal.name + f".corrupt-{ts}")
            wal.rename(quarantined)
            warnings.warn(
                f"Discarded stale DuckDB WAL: moved {wal} -> {quarantined}. "
                "Any uncheckpointed odds writes from the previous run are lost; "
                "re-run the affected pipeline to repopulate.",
                stacklevel=2,
            )
            return duckdb.connect(str(db_path))

    @staticmethod
    def _connect_with_wal_recovery(db_path: Path) -> duckdb.DuckDBPyConnection:
        # DuckDB's file lock is held for the entire lifetime of a peer
        # connection (not just during writes), so two production jobs that
        # overlap by a few seconds will collide. Retry with bounded
        # exponential backoff before giving up so a confer pass wrapping up
        # while prophecize starts no longer crashes the cron entry.
        wait_budget = float(
            os.environ.get("SPORTSTRADAMUS_ARCHIVE_LOCK_WAIT_SECONDS", _LOCK_WAIT_SECONDS_DEFAULT)
        )
        deadline = time.monotonic() + wait_budget
        backoff = _LOCK_BACKOFF_INITIAL
        while True:
            try:
                return Archive._connect_once(db_path)
            except duckdb.IOException as exc:
                if "Could not set lock on file" not in str(exc):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0 or wait_budget <= 0:
                    raise
                sleep_for = min(backoff, remaining)
                warnings.warn(
                    f"DuckDB archive {db_path} is locked by another process; "
                    f"retrying in {sleep_for:.1f}s ({remaining:.0f}s remaining "
                    f"of {wait_budget:.0f}s budget): {exc}",
                    stacklevel=2,
                )
                time.sleep(sleep_for)
                backoff = min(backoff * 2, _LOCK_BACKOFF_MAX)

    def __new__(cls):
        """Return the process-wide singleton, creating it on first call."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Open (or reuse) the DuckDB connection and reset write buffers.

        Idempotent: the singleton is initialized once per process, so repeat
        constructions short-circuit on the ``_initialized`` guard.
        """
        if self._initialized:
            return
        self._initialized = True

        db_path = Path(os.environ.get("SPORTSTRADAMUS_ARCHIVE_DB", DEFAULT_DB_PATH))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = self._connect_with_wal_recovery(db_path)
        if (
            os.environ.get("SPORTSTRADAMUS_ARCHIVE_READ_ONLY") != "1"
            and self._stored_schema_version() != _SCHEMA_VERSION
        ):
            self._upgrade_schema()

        # What a game no book quoted reads as (:meth:`get_total`), in serving and in the rows the
        # gamelog gains. A row logged earlier keeps the value of its day.
        self.default_totals = DEFAULT_TEAM_TOTALS | read_json(DEFAULT_TOTALS_PATH, {})

        # Pending-write buffers. Append-only since observed_at distinguishes
        # successive observations; flushed in bulk by :meth:`write`.
        self._pending_odds: list[tuple] = []
        self._pending_lines: list[tuple] = []
        self._pending_ladder: list[tuple] = []

    def _stored_schema_version(self) -> int | None:
        try:
            stamp = self._connection.execute("SELECT version FROM schema_version").fetchall()
        except duckdb.CatalogException:
            return None
        return stamp[0][0]

    def _upgrade_schema(self) -> None:
        """Bring an archive of any age to today's schema, then stamp it with the version."""
        self._connection.execute(_SCHEMA_DDL)
        self._auto_migrate_observed_at()
        self._auto_migrate_shapefree_columns()
        # Stamped last, in one statement: a run killed mid-upgrade leaves the old stamp or none,
        # and the next connect runs the whole idempotent pass again.
        self._connection.execute(
            f"CREATE OR REPLACE TABLE schema_version AS SELECT {_SCHEMA_VERSION} AS version"
        )

    def _table_columns(self, table: str) -> set[str]:
        return {
            row[0]
            for row in self._connection.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
                [table],
            ).fetchall()
        }

    def _auto_migrate_observed_at(self) -> None:
        """In-place upgrade for pre-time-series schemas.

        Adds ``observed_at`` to ``odds`` / ``lines`` if missing, backfills
        from any ``sample_ts`` column left over from earlier in-progress
        work (else from ``game_date`` midnight), and drops ``sample_ts``.
        Idempotent: a fresh DB or post-migration DB has no work to do.
        """
        for table in ("odds", "lines"):
            cols = self._table_columns(table)
            if "observed_at" not in cols:
                self._connection.execute(f"ALTER TABLE {table} ADD COLUMN observed_at TIMESTAMP")
                if "sample_ts" in cols:
                    self._connection.execute(
                        f"UPDATE {table} SET observed_at = sample_ts "
                        "WHERE observed_at IS NULL AND sample_ts IS NOT NULL"
                    )
                self._connection.execute(
                    f"UPDATE {table} SET observed_at = CAST(game_date AS TIMESTAMP) "
                    "WHERE observed_at IS NULL"
                )
            if "sample_ts" in self._table_columns(table):
                self._connection.execute(f"ALTER TABLE {table} DROP COLUMN sample_ts")
        self._connection.commit()

    def _auto_migrate_shapefree_columns(self) -> None:
        """Add the nullable shape-free ``under_prob`` / ``line`` columns to ``odds``.

        Idempotent. Readers fall back to ``ev`` while the columns are NULL.
        """
        cols = self._table_columns("odds")
        for col in ("under_prob", "line"):
            if col not in cols:
                self._connection.execute(f"ALTER TABLE odds ADD COLUMN {col} DOUBLE")
        self._connection.commit()

    def _weighted_book_ev(
        self, league: str, market: str, rows: list[tuple[str, float | None, float | None]]
    ) -> float:
        """Weighted consensus over latest per-book rows, guarded against DFS poisoning.

        The rows narrow to their sportsbooks first, under the same
        :func:`sportsbook_cohort` policy the shape-free quote resolver applies, so
        both consensus reads price off one rule rather than two and a pick'em
        platform's line never sets the median a sportsbook is judged against. Of
        those, rows quoting a line far from the cohort median are a different offer
        and drop out; NULL-line rows (team markets, pre-migration history) never do.
        """
        usable = _drop_divergent_lines(
            sportsbook_cohort([row for row in rows if row[1] is not None], operator.itemgetter(0))
        )
        if not usable:
            return float("nan")

        weights = book_weights.get(league, {}).get(market, {})
        values = np.array([row[1] for row in usable], dtype=float)
        ws = np.array([weights.get(row[0], 1) for row in usable], dtype=float)
        return float(np.average(values, weights=ws))

    def _book_rows(
        self,
        league: str,
        market: str,
        date: str | datetime.date,
        entity: str,
        *,
        at: datetime.datetime | None = None,
        case_insensitive_entity: bool = False,
        value_col: str = "ev",
    ) -> list[tuple[str, float, float | None]]:
        """Return ``[(book, value, line), ...]`` — latest ``value_col`` observation per book at-or-before ``at``.

        ``value_col`` selects the per-book column to read: ``"ev"`` (the consensus mean) or the
        shape-free ``"under_prob"`` (backs :meth:`get_composite_under_prob`). ``line`` is the
        same physical row's quoted line (NULL for team markets and pre-migration history),
        carried so the consensus reducer can drop divergent-line quotes.

        ``at=None`` means "latest available", i.e. as-of-now.

        ``case_insensitive_entity`` compares ``entity`` via ``UPPER()`` on
        both sides. Set by the team-market readers (:meth:`get_moneyline`,
        :meth:`get_total`, :meth:`get_team_market`) so callers passing
        uppercase abbreviations like ``"BUF"`` still match legacy
        title-case archive rows like ``"Buf"`` written under the klepto
        backend. Player-prop callers leave this off — player names are
        already canonicalized via :func:`remove_accents` and proper-case
        names like ``"DeAndre Hopkins"`` would be corrupted by a
        case-folding match.
        """
        d = _safe_date(date)
        if d is None:
            return []
        params: list = [league, market, d, entity]
        entity_clause = "UPPER(entity)=UPPER(?)" if case_insensitive_entity else "entity=?"
        if value_col not in _BOOK_VALUE_COLS:
            raise ValueError(
                f"value_col must be one of {sorted(_BOOK_VALUE_COLS)}, got {value_col!r}"
            )
        sql = (
            f"SELECT book, {value_col}, line FROM ("
            f"  SELECT book, {value_col}, line, observed_at, "
            "         ROW_NUMBER() OVER (PARTITION BY book ORDER BY observed_at DESC) AS rn "
            "  FROM odds "
            f"  WHERE league=? AND market=? AND game_date=? AND {entity_clause}"
        )
        if at is not None:
            sql += " AND observed_at <= ?"
            params.append(at)
        # The weighted reducers consume this sequence directly. SQL row order is
        # otherwise undefined, and changing the book iteration order can move a
        # floating-point weighted mean by a few ULPs across independent rebuilds.
        sql += ") WHERE rn = 1 ORDER BY book"
        return [
            (book, val, line)
            for book, val, line in self._connection.execute(sql, params).fetchall()
        ]

    def get_training_book_quotes(
        self,
        league: str,
        market: str,
        date: str | datetime.date,
        entity: str,
        *,
        at: datetime.datetime | None = None,
    ) -> list[ArchivedBookQuote]:
        """Return one coherent latest row per book for pure training resolution.

        Line, direct under-probability, EV, and observation time come from the
        same physical archive row. Stable tie-breaking and final book ordering
        keep weighted reductions byte-reproducible across rebuild processes.
        """
        d = _safe_date(date)
        if d is None:
            return []
        params: list = [league, market, d, entity]
        sql = (
            "SELECT book, ev, under_prob, line, observed_at FROM ("
            "  SELECT book, ev, under_prob, line, observed_at, "
            "         ROW_NUMBER() OVER ("
            "             PARTITION BY book "
            "             ORDER BY observed_at DESC, line DESC NULLS LAST, "
            "                      under_prob DESC NULLS LAST, ev DESC NULLS LAST"
            "         ) AS rn "
            "  FROM odds "
            "  WHERE league=? AND market=? AND game_date=? AND entity=?"
        )
        if at is not None:
            sql += " AND observed_at <= ?"
            params.append(at)
        sql += ") WHERE rn = 1 ORDER BY book"
        return [
            ArchivedBookQuote(book, ev, under_prob, line, observed_at)
            for book, ev, under_prob, line, observed_at in self._connection.execute(
                sql, params
            ).fetchall()
        ]

    def get_training_quote_inputs(
        self,
        league: str,
        market: str,
        date: str | datetime.date,
        entities: list[str],
        *,
        at: datetime.datetime | None = None,
        levelled: bool = False,
    ) -> dict[str, tuple[list[ArchivedBookQuote], float]]:
        """Batch coherent book rows and reference lines for an entire training slate.

        ``levelled`` is the training read: each book-row is levelled against its
        same-observation ladder rung and the committed decode table
        (``book_levelling.level_book_rows``), and a row that is not a price drops out.
        Serving reads the live board's native rows as stored.
        """
        d = _safe_date(date)
        ordered_entities = sorted(set(entities))
        if d is None or not ordered_entities:
            return {}
        placeholders = ",".join("?" for _ in ordered_entities)
        odds_params: list = [league, market, d, *ordered_entities]
        latest = (
            "SELECT entity, book, ev, under_prob, line, observed_at, "
            "       ROW_NUMBER() OVER ("
            "           PARTITION BY entity, book "
            "           ORDER BY observed_at DESC, line DESC NULLS LAST, "
            "                    under_prob DESC NULLS LAST, ev DESC NULLS LAST"
            "       ) AS rn "
            "FROM odds "
            f"WHERE league=? AND market=? AND game_date=? AND entity IN ({placeholders})"
        )
        if at is not None:
            latest += " AND observed_at <= ?"
            odds_params.append(at)
        rung, rung_join = "NULL", ""
        if levelled:
            rung = "l.p_over"
            rung_join = (
                " LEFT JOIN ("
                "  SELECT entity, book, line, observed_at, AVG(p_over) AS p_over FROM ladder"
                f"  WHERE league=? AND market=? AND game_date=? AND entity IN ({placeholders})"
                "  GROUP BY ALL"
                ") l ON l.entity = o.entity AND l.book = o.book AND l.line = o.line"
                " AND l.observed_at = o.observed_at"
            )
            odds_params += [league, market, d, *ordered_entities]
        odds_sql = (
            f"SELECT o.entity, o.book, o.ev, o.under_prob, o.line, o.observed_at, {rung} AS p_over "
            f"FROM ({latest}) o{rung_join} WHERE o.rn = 1 ORDER BY o.entity, o.book"
        )

        grouped: dict[str, list[ArchivedBookQuote]] = {entity: [] for entity in ordered_entities}
        for entity, book, ev, under_prob, line, observed_at, p_over in self._connection.execute(
            odds_sql, odds_params
        ).fetchall():
            grouped[entity].append(
                ArchivedBookQuote(book, ev, under_prob, line, observed_at, p_over)
            )

        observed_lines = self._observed_lines(league, market, d, ordered_entities, at)
        inputs = {}
        for entity in ordered_entities:
            values, seen_at = observed_lines.get(entity, ([], None))
            line_of_record = _consensus_line(values)
            raw = grouped[entity]
            priced = level_book_rows(league, market, d, raw) if levelled else raw
            rows = priced or pickem_quote(market, line_of_record, seen_at)
            # Levelling moves prices, not lines: a row dropped as no price still votes on the line.
            line = _sportsbook_line((row.book, row.line) for row in raw)
            inputs[entity] = (rows, line or line_of_record)
        return inputs

    def _observed_lines(
        self,
        league: str,
        market: str,
        d: datetime.date,
        entities: list[str],
        at: datetime.datetime | None,
    ) -> dict[str, tuple[list[float], datetime.datetime | None]]:
        """Distinct logged lines per entity, with the freshest observation time.

        ``lines`` holds each pick'em platform's main rung beside the sportsbook medians
        with no book to tell them apart, so the median of what this returns is a line of
        record, never a consensus.
        """
        placeholders = ",".join("?" for _ in entities)
        params: list = [league, market, d, *entities]
        sql = (
            "SELECT entity, list(DISTINCT line), max(observed_at) FROM lines "
            f"WHERE league=? AND market=? AND game_date=? AND entity IN ({placeholders}) "
            "AND line IS NOT NULL"
        )
        if at is not None:
            sql += " AND observed_at <= ?"
            params.append(at)
        sql += " GROUP BY entity"
        return {
            entity: ([float(line) for line in values], observed_at)
            for entity, values, observed_at in self._connection.execute(sql, params).fetchall()
        }

    def get_ev_line_inputs(
        self,
        league: str,
        market: str,
        date: str | datetime.date,
        entities: list[str],
        *,
        at: datetime.datetime | None = None,
    ) -> dict[str, tuple[float, float]]:
        """Batch the legacy weighted EV and reference line for one slate."""
        d = _safe_date(date)
        ordered_entities = sorted(set(entities))
        if d is None or not ordered_entities:
            return {}
        placeholders = ",".join("?" for _ in ordered_entities)

        odds_params: list = [league, market, d, *ordered_entities]
        odds_sql = (
            "SELECT entity, book, ev, line FROM ("
            "  SELECT entity, book, ev, line, observed_at, "
            "         ROW_NUMBER() OVER ("
            "             PARTITION BY entity, book ORDER BY observed_at DESC"
            "         ) AS rn "
            "  FROM odds "
            f"  WHERE league=? AND market=? AND game_date=? AND entity IN ({placeholders})"
        )
        if at is not None:
            odds_sql += " AND observed_at <= ?"
            odds_params.append(at)
        odds_sql += ") WHERE rn = 1 ORDER BY entity, book"
        ev_rows: dict[str, list[tuple[str, float, float | None]]] = {
            entity: [] for entity in ordered_entities
        }
        for entity, book, ev, line in self._connection.execute(odds_sql, odds_params).fetchall():
            ev_rows[entity].append((book, ev, line))

        observed_lines = self._observed_lines(league, market, d, ordered_entities, at)
        inputs = {}
        for entity in ordered_entities:
            rows = ev_rows[entity]
            ev = self._weighted_book_ev(league, market, rows) if rows else float("nan")
            line = _sportsbook_line((book, book_line) for book, _, book_line in rows)
            values, _ = observed_lines.get(entity, ([], None))
            inputs[entity] = (ev, line or _consensus_line(values))
        return inputs

    def get_ev(self, league, market, date, player, *, at: datetime.datetime | None = None):
        """Weighted-average player-prop EV across books for one slate entry.

        ``at=None`` returns the most recent observation per book; pass a
        ``datetime`` to read the at-or-before-``at`` snapshot for each book.
        """
        rows = self._book_rows(league, market, date, player, at=at)
        if not rows:
            return np.nan
        return self._weighted_book_ev(league, market, rows)

    def get_composite_under_prob(
        self, league, market, date, player, *, at: datetime.datetime | None = None
    ):
        """Book-weighted consensus de-vigged under-probability for one slate entry.

        Reads the stored shape-free ``under_prob`` per book directly — no distribution
        round-trip — so the training feature it backs (``1 - p_under``) is shape-invariant
        and Jensen-free. Books whose quote was un-invertible (NULL ``under_prob``) drop out;
        returns ``np.nan`` when none remain, so the caller falls back to the legacy
        ``get_odds(line, ev)`` feature.
        """
        rows = self._book_rows(league, market, date, player, at=at, value_col="under_prob")
        return self._weighted_book_ev(league, market, rows)

    def get_team_market(self, league, market, date, team, *, at: datetime.datetime | None = None):
        """Weighted-average team-market EV, ``np.nan`` when no book quoted the game.

        The null-returning read behind :meth:`get_moneyline` and :meth:`get_total`,
        and what snapshot writers call directly when an unquoted game must stay
        distinguishable from a real neutral quote.

        Matches ``team`` case-insensitively: gamelogs carry uppercase
        abbreviations (``"BUF"``) while the legacy klepto-migrated rows
        store title case (``"Buf"``). See ``_book_rows``.
        """
        rows = self._book_rows(league, market, date, team, at=at, case_insensitive_entity=True)
        if not rows:
            return np.nan
        return self._weighted_book_ev(league, market, rows)

    def get_moneyline(self, league, date, team, *, at: datetime.datetime | None = None):
        """Weighted-average moneyline EV across books, ``0.5`` when nobody quoted.

        The neutral default exists for the model-feature path: the gamelog builds
        ``moneyline`` with the same ``0.5`` miss value (:meth:`get_team_market_map`
        callers), so training and serving have to agree on it. Anything that needs
        to *see* the miss calls :meth:`get_team_market` instead.
        """
        ev = self.get_team_market(league, "Moneyline", date, team, at=at)
        return 0.5 if np.isnan(ev) else ev

    def get_total(self, league, date, team, *, at: datetime.datetime | None = None):
        """Weighted-average game-total EV, the per-league default when nobody quoted.

        Same train/serve-parity contract as :meth:`get_moneyline`; use
        :meth:`get_team_market` when an unquoted game must stay visible as one.
        """
        ev = self.get_team_market(league, "Totals", date, team, at=at)
        return self.default_totals.get(league, 1) if np.isnan(ev) else ev

    def get_team_market_map(
        self,
        league: str,
        market: str,
        *,
        cutoff: timedelta,
        dates: Iterable[str | datetime.date] | None = None,
    ) -> dict[tuple[str, str], float]:
        """Bulk weighted-average EV map for one ``(league, market)`` across many entities.

        Returns ``{("YYYY-MM-DD", entity): ev}`` for every ``(date, entity)``
        a book quoted by the cutoff for the league/market. ``dates`` restricts the
        scan to the slice the caller cares about (typical: the unique
        ``game_date`` values present in a freshly fetched gamelog). When
        ``dates`` is omitted, every date is scanned.

        Missing keys mean "no book quoted that slot by the cutoff"; callers should pass
        a fallback to :py:meth:`dict.get` (e.g. ``0.5`` for moneyline,
        :attr:`default_totals` for totals) to preserve the per-row
        semantics of :meth:`get_moneyline` / :meth:`get_total` when
        replacing row-by-row ``DataFrame.apply`` loops.

        Team names in the returned dict are uppercased so callers using
        the canonical uppercase abbreviation from :data:`abbreviations`
        (e.g. ``"BUF"``) match both legacy title-case archive rows
        (``"Buf"``, written under the klepto backend) and the current
        uppercase write path. See ``_book_rows`` for the read-side
        rationale.

        Args:
            league: League code (e.g., 'NBA', 'NFL').
            market: Market name (e.g., 'Moneyline', 'Totals').
            cutoff: Each book counts at its newest quote stamped at or before
                ``game_date + cutoff``; a slot quoted only after that has no key.
                An offset rather than an instant, since one instant cannot
                stand for each row's own game date.
            dates: Restrict scan to these game dates. ``None`` scans all dates.

        Returns:
            Dict mapping ``("YYYY-MM-DD", UPPER(entity))`` to weighted-average EV.
            Keys absent from the dict mean no book quoted that slot by the cutoff.
        """
        params: list = [league, market, cutoff]
        sql = (
            "SELECT game_date, entity, book, ev, line FROM ("
            "  SELECT game_date, entity, book, ev, line, observed_at, "
            "         ROW_NUMBER() OVER ("
            "             PARTITION BY game_date, entity, book "
            "             ORDER BY observed_at DESC"
            "         ) AS rn "
            "  FROM odds "
            "  WHERE league=? AND market=? AND observed_at <= game_date + ?"
        )
        if dates is not None:
            normalized = sorted({_safe_date(d) for d in dates} - {None})
            if not normalized:
                return {}
            placeholders = ",".join(["?"] * len(normalized))
            sql += f" AND game_date IN ({placeholders})"
            params.extend(normalized)
        sql += ") WHERE rn = 1"

        grouped: dict[tuple[str, str], list[tuple[str, float, float | None]]] = {}
        for game_date, entity, book, ev, line in self._connection.execute(sql, params).fetchall():
            key = (game_date.isoformat(), entity.upper())
            grouped.setdefault(key, []).append((book, ev, line))
        return {key: self._weighted_book_ev(league, market, rows) for key, rows in grouped.items()}

    def get_team_quotes(
        self, league: str, market: str, dates: Iterable[str | datetime.date]
    ) -> pd.DataFrame:
        """Every stored poll of one team market on ``dates``: a row a team, book and poll.

        For a caller that forms its own consensus as of a moment, as the game simulation
        does for the line it meets. :meth:`get_team_market` gives the weighted mean of
        each book's newest quote, which one junk quote moves and which, read after a
        game, holds the quotes taken while it was played.

        Returns:
            ``game_date`` (datetime64), ``entity`` (upper case), ``book``, ``ev`` and
            ``observed_at``; no rows when no date is given.
        """
        days = sorted({_safe_date(day) for day in dates} - {None})
        # With no date ``IN (NULL)`` matches no row; DuckDB does not parse ``IN ()``.
        placeholders = ",".join("?" * len(days)) or "NULL"
        sql = (
            "SELECT game_date, UPPER(entity) AS entity, book, ev, observed_at FROM odds "
            f"WHERE league=? AND market=? AND game_date IN ({placeholders})"
        )
        quotes = self._connection.execute(sql, [league, market, *days]).df()
        return quotes.assign(game_date=pd.to_datetime(quotes["game_date"]))

    def get_line(self, league, market, date, player, *, at: datetime.datetime | None = None):
        """Sportsbook consensus line for ``player`` on ``date``: median, floored to ½.

        The median runs over each sportsbook's latest posted line at-or-before ``at``
        (``at=None``: latest available). ``0.0`` when no sportsbook has posted one. A
        pick'em platform's line is never a consensus; :meth:`get_reference_line` falls
        back to it.
        """
        quotes = self.get_training_book_quotes(league, market, date, player, at=at)
        return _sportsbook_line((quote.book, quote.line) for quote in quotes)

    def get_reference_line(
        self, league, market, date, player, *, at: datetime.datetime | None = None
    ):
        """The line an entry is graded at: the sportsbook consensus, else its line of record.

        The line of record is the median of every distinct line the archive logged for the
        entry: a pick'em platform's own main rung, or a pre-2025 sportsbook row archived
        without its line. It anchors a price that has no sportsbook line beside it. It is
        never a consensus and never feeds one.
        """
        line = self.get_line(league, market, date, player, at=at)
        d = _safe_date(date)
        if line or d is None:
            return line
        values, _ = self._observed_lines(league, market, d, [player], at).get(player, ([], None))
        return _consensus_line(values)

    def get_slate_lines(
        self, league: str, market: str, date: str | datetime.date, players: list[str]
    ) -> dict[str, tuple[float, float]]:
        """Each player's :meth:`get_line` and :meth:`get_reference_line`, in one read of the slate.

        Returns:
            ``(consensus, reference)`` by player, the two methods' own answers.
        """
        if _safe_date(date) is None:
            return dict.fromkeys(players, (0.0, 0.0))
        quoted = self.get_training_quote_inputs(league, market, date, players)
        return {
            player: (_sportsbook_line((row.book, row.line) for row in rows), reference)
            for player, (rows, reference) in quoted.items()
        }

    def to_pandas(self, league, market):
        """Flatten one league/market into a wide DataFrame.

        Indexed by ``(date, player)``, one column per book. Drops
        pre-2023-05-03 rows (the player props' stale format) for every market
        but the two game lines, ``Moneyline`` and ``Totals``.

        Selects the latest observation per ``(date, player, book)`` so
        time-series storage does not change the per-book column semantics
        downstream consumers like ``fit_book_weights`` rely on.
        """
        cutoff = pd.Timestamp("2023-05-03")
        odds_df = self._connection.execute(
            "SELECT game_date, entity, book, ev FROM ("
            "  SELECT game_date, entity, book, ev, "
            "         ROW_NUMBER() OVER ("
            "             PARTITION BY game_date, entity, book "
            "             ORDER BY observed_at DESC"
            "         ) AS rn "
            "  FROM odds WHERE league=? AND market=?"
            ") WHERE rn = 1",
            [league, market],
        ).fetchdf()
        if odds_df.empty:
            return pd.DataFrame()

        odds_df["game_date"] = pd.to_datetime(odds_df["game_date"])
        if market not in ("Moneyline", "Totals"):
            odds_df = odds_df[odds_df["game_date"] >= cutoff]
            if odds_df.empty:
                return pd.DataFrame()

        odds_df["game_date"] = odds_df["game_date"].dt.strftime("%Y-%m-%d")
        wide = odds_df.pivot_table(
            index=["game_date", "entity"], columns="book", values="ev", aggfunc="first"
        )
        wide.columns.name = None
        wide.index.names = ["date", "player"]
        return wide

    def get_book_line_histories(
        self, keys: pd.DataFrame, *, books: Sequence[str], since: datetime.date
    ) -> pd.DataFrame:
        """Bulk per-book ladder time-series for many ``(league, entity, market)`` keys.

        Reads ``ladder``, the one table that keeps every rung a DFS book posted on
        every poll together with its de-vigged ``p_over``. ``odds`` cannot say how a
        book's own number moved: ``add_dfs`` keeps only the nearest-even-money rung
        there per player-market — the same rung ``build_line_movement`` calls the
        main line — and drops every other tier. ``lines`` has no book column at
        all. Choosing each poll's main rung is the caller's job
        (``prediction.line_movement``).

        One scan joins every key at once; a per-entity loop over a full slate is
        thousands of round trips against the same table pages. Rungs staged this run
        stay invisible until :meth:`write` flushes them.

        Args:
            keys: Frame carrying ``league``, ``entity`` and ``market`` columns.
                Extra columns are ignored, duplicates collapsed.
            books: Books to keep, e.g. ``("Underdog", "Sleeper")``.
            since: Earliest ``game_date`` to scan, inclusive.

        Returns:
            ``[league, market, game_date, entity, book, observed_at, line, p_over]``
            sorted by key then ``observed_at``; a ladder poll contributes one row per
            rung. Column-stable and empty when ``keys`` or ``books`` is empty.
        """
        wanted = keys[["league", "entity", "market"]].drop_duplicates()
        if wanted.empty or not books:
            return pd.DataFrame(columns=_BOOK_LINE_HISTORY_COLS)

        placeholders = ", ".join("?" * len(books))
        self._connection.register(_KEY_JOIN_VIEW, wanted)
        try:
            return self._connection.execute(
                "SELECT l.league, l.market, l.game_date, l.entity, l.book, "
                "       l.observed_at, l.line, l.p_over "
                f"FROM ladder l JOIN {_KEY_JOIN_VIEW} k "
                "  ON l.league = k.league AND l.entity = k.entity AND l.market = k.market "
                f"WHERE l.book IN ({placeholders}) AND l.game_date >= ? "
                "ORDER BY l.league, l.market, l.game_date, l.entity, l.book, l.observed_at",
                [*books, since],
            ).fetchdf()
        finally:
            self._connection.unregister(_KEY_JOIN_VIEW)

    def get_ladder_rungs(
        self,
        league: str,
        market: str,
        date: str | datetime.date,
        entities: Sequence[str],
        *,
        exclude_books: Sequence[str] = (),
        at: datetime.datetime | None = None,
    ) -> pd.DataFrame:
        """Each book's ladder at its latest poll for a slate.

        A book's poll is every rung observed within :data:`LADDER_POLL_TOLERANCE_S` of its last
        stamp; ``at`` bounds the stamps (a replay at a decision time); ``exclude_books`` drops the
        DFS boards when the caller wants the sportsbooks alone. Returns
        ``[entity, book, line, p_over, observed_at]`` (``p_over``: de-vigged over-probability)
        sorted by entity, book, line; column-stable and empty when nothing was polled.
        """
        d = _safe_date(date)
        if d is None or not len(entities):
            return pd.DataFrame(columns=_LADDER_RUNG_COLS)
        params: dict = {
            "league": league,
            "market": market,
            "date": d,
            "entities": list(entities),
            "exclude": list(exclude_books),
            "tolerance": LADDER_POLL_TOLERANCE_S,
        }
        cutoff = ""
        if at is not None:
            cutoff = " AND observed_at <= $at"
            params["at"] = pd.Timestamp(at).to_pydatetime()
        return self._connection.execute(
            "WITH scope AS ("
            "  SELECT entity, book, line, p_over, observed_at FROM ladder"
            "  WHERE league = $league AND market = $market AND game_date = $date"
            "    AND list_contains($entities, entity) AND NOT list_contains($exclude, book)"
            f"{cutoff}"
            "), polls AS (SELECT entity, book, max(observed_at) AS last_poll "
            "FROM scope GROUP BY ALL) "
            "SELECT s.entity, s.book, s.line, arg_max(s.p_over, s.observed_at) AS p_over, "
            "  max(s.observed_at) AS observed_at "
            "FROM scope s JOIN polls p USING (entity, book) "
            "WHERE s.observed_at >= p.last_poll - to_seconds($tolerance) "
            "GROUP BY ALL ORDER BY entity, book, line",
            params,
        ).fetchdf()

    def get_ladder_dates(self, league: str) -> list[datetime.date]:
        """Every game date a league's ladder holds a rung for."""
        rows = self._connection.execute(
            "SELECT DISTINCT game_date FROM ladder WHERE league = ?", [league]
        ).fetchall()
        return [row[0] for row in rows]

    def get_game_rungs(
        self,
        league: str,
        market: str,
        window: str,
        outcome: str,
        tie: str,
        day: str | datetime.date,
        home: str,
        away: str,
        commence: str,
        *,
        at: datetime.datetime | None = None,
    ) -> pd.DataFrame:
        """Pregame sportsbook quotes for the same game and conditional win event."""
        start = pd.to_datetime(commence, utc=True).tz_convert(None)
        cutoff = min(start, pd.to_datetime(at, utc=True).tz_convert(None)) if at else start
        # A half-dollar settlement and a sportsbook push both exclude ties from the
        # conditional win chance. Cash settlement is applied separately in the EV stamp.
        conditional = market != "moneyline" or tie == "half"
        sportsbook_rule = "push" if conditional else tie
        alternate_rule = market == "moneyline" and window == "full" and league != "NFL"
        outcomes = [f"@game/{window}/{market}/{outcome}/{sportsbook_rule}"]
        if alternate_rule and sportsbook_rule == "loss":
            outcomes += [f"@game/{window}/{market}/{outcome}/push"]
        return self._connection.execute(
            """
            WITH scope AS (
                SELECT entity, book, line, p_over, observed_at,
                       abs(epoch(strptime(split_part(entity, '|', 3), $format) - $start)) AS gap
                FROM ladder
                WHERE league = $league AND game_date = $day
                  AND list_contains($markets, market) AND starts_with(entity, $prefix)
                  AND observed_at <= $cutoff AND ($whole OR line != floor(line))
            ), closest AS (
                SELECT DISTINCT entity FROM scope
                WHERE gap = (SELECT min(gap) FROM scope) AND gap <= $tolerance
            ), matched AS (
                SELECT * FROM scope
                WHERE entity = (SELECT min(entity) FROM closest HAVING count(*) = 1)
            ), polls AS (
                SELECT book, max(observed_at) AS last_poll FROM matched GROUP BY book
            )
            SELECT $home AS entity, book, line, arg_max(p_over, observed_at) AS p_over,
                   max(observed_at) AS observed_at
            FROM matched JOIN polls USING (book)
            WHERE observed_at >= last_poll - to_seconds($poll_window)
            GROUP BY book, line ORDER BY book, line
            """,
            {
                "format": _GAME_ENTITY_TIME,
                "start": start.to_pydatetime(),
                "cutoff": cutoff.to_pydatetime(),
                "league": league,
                "day": _safe_date(day),
                "markets": outcomes,
                "prefix": f"{home}|{away}|",
                "whole": market == "moneyline" or tie == "push",
                "tolerance": _GAME_START_TOLERANCE_S,
                "home": home,
                "poll_window": LADDER_POLL_TOLERANCE_S,
            },
        ).fetchdf()

    def get_pregame_rungs(
        self, league: str, starts: pd.DataFrame, *, exclude_books: Sequence[str] = ()
    ) -> pd.DataFrame:
        """Each book's last quote before the game at every rung of some players' props.

        Args:
            league: The props' league.
            starts: A row a player's game: ``entity``, ``game_date`` (a ``datetime.date``)
                and ``start`` (naive UTC). Only these players' props on these dates are
                read, and only quotes observed before ``start``.
            exclude_books: Books to leave out, e.g. the DFS boards.

        Returns:
            ``[market, game_date, entity, book, line, p_over, observed_at]``, a row a rung a
            book posted: its last quote. Column-stable and empty when ``starts`` is empty.
        """
        if starts.empty:
            return pd.DataFrame(columns=_PREGAME_RUNG_COLS)
        self._connection.register(_STARTS_JOIN_VIEW, starts[["entity", "game_date", "start"]])
        try:
            # The date bounds let the scan skip every block outside the games asked for.
            return self._connection.execute(
                "SELECT market, game_date, entity, book, line, p_over, observed_at FROM ("
                "  SELECT l.market, l.game_date, l.entity, l.book, l.line, l.p_over,"
                "    l.observed_at, row_number() OVER ("
                "      PARTITION BY l.market, l.game_date, l.entity, l.book, l.line"
                "      ORDER BY l.observed_at DESC) AS newest_first"
                f"  FROM ladder l JOIN {_STARTS_JOIN_VIEW} s"
                "    ON l.game_date = s.game_date AND l.entity = s.entity"
                "  WHERE l.league = $league AND l.game_date BETWEEN $first AND $last"
                "    AND l.observed_at < s.start AND NOT list_contains($exclude, l.book)"
                ") WHERE newest_first = 1",
                {
                    "league": league,
                    "first": starts["game_date"].min(),
                    "last": starts["game_date"].max(),
                    "exclude": list(exclude_books),
                },
            ).fetchdf()
        finally:
            self._connection.unregister(_STARTS_JOIN_VIEW)

    def _stage_book_ev(
        self,
        league: str,
        market: str,
        date: datetime.date,
        entity: str,
        book: str,
        ev: float | None,
        observed_at: datetime.datetime | None = None,
        under_prob: float | None = None,
        line: float | None = None,
    ) -> None:
        """Buffer a per-book EV observation; flushed by :meth:`write`.

        ``observed_at`` defaults to now; the historical backfill passes the
        snapshot's as-of time so point-in-time training reads pick it up.
        ``under_prob`` / ``line`` are the shape-free book quote; left NULL when
        the caller has only the encoded ``ev`` (readers fall back to ``ev``).
        ``ev=None`` stores a NULL — the gate-refuted-quote row from
        ``merge_player_books`` — which the consensus reader's None-skip drops.
        """
        self._pending_odds.append(
            (
                league,
                market,
                date,
                entity,
                book,
                None if ev is None else float(ev),
                observed_at or _utc_now(),
                None if under_prob is None else float(under_prob),
                None if line is None else float(line),
            )
        )

    def _stage_line(
        self,
        league: str,
        market: str,
        date: datetime.date,
        entity: str,
        line: float,
        observed_at: datetime.datetime | None = None,
    ) -> None:
        """Buffer a line observation; flushed by :meth:`write`."""
        self._pending_lines.append(
            (league, market, date, entity, float(line), observed_at or _utc_now())
        )

    def _stage_ladder(
        self,
        league: str,
        market: str,
        date: datetime.date,
        entity: str,
        book: str,
        line: float,
        p_over: float,
        observed_at: datetime.datetime | None = None,
    ) -> None:
        """Buffer one alt-line rung's de-vigged over-probability; flushed by :meth:`write`."""
        self._pending_ladder.append(
            (
                league,
                market,
                date,
                entity,
                book,
                float(line),
                float(p_over),
                observed_at or _utc_now(),
            )
        )

    def add_ladder(
        self,
        league: str,
        market: str,
        date: str | datetime.date,
        entity: str,
        book: str,
        rungs: list[tuple[float, float]],
        observed_at: datetime.datetime | None = None,
    ) -> None:
        """Append every offered alt-line rung for one ``(player, book)``.

        ``rungs`` is a list of ``(line, de-vigged over-prob)`` captured before the
        consensus collapse, so the full ladder survives for later book-CDF fitting.
        The consensus ``ev`` / ``Lines`` path is unaffected — this is additive.
        """
        d = _safe_date(date)
        if d is None:
            return
        entity = remove_accents(entity)
        for line, p_over in rungs:
            if line is None or p_over is None:
                continue
            self._stage_ladder(league, market, d, entity, book, line, p_over, observed_at)

    def add_game_ladder(
        self,
        league: str,
        market: str,
        window: str,
        outcome: str,
        tie: str,
        day: str | datetime.date,
        home: str,
        away: str,
        commence: str,
        book: str,
        rungs: list[tuple[float, float]],
        observed_at: datetime.datetime | None = None,
    ) -> None:
        """Archive sportsbook rungs under their own fixture and settlement, apart from props."""
        start = pd.to_datetime(commence, utc=True).tz_convert(None)
        stamp = observed_at or _utc_now()
        if stamp >= start:
            return
        key = f"@game/{window}/{market}/{outcome}/{tie}"
        entity = f"{home}|{away}|{start.strftime(_GAME_ENTITY_TIME)}"
        for line, probability in rungs:
            self._stage_ladder(league, key, _safe_date(day), entity, book, line, probability, stamp)

    def add_dfs(self, offers, platform, key):
        """Add a batch of scraped DFS offers to the archive for one ``platform``.

        ``offers`` is accepted as a list or single dict. Every tier's
        ``(line, p_over)`` is appended to the ladder table; per
        ``(Player, Market)`` the tier priced nearest even money (higher line
        on a tie) additionally becomes the platform's odds and lines rows,
        storing its payout-implied under-probability beside the encoded
        ``ev``. That is the rule ``prediction.line_movement`` picks a poll's
        main rung by, so the archived tier and the tracked line agree. The
        lines row is the entry's line of record (:meth:`get_reference_line`),
        never part of the consensus line (:meth:`get_line`). The
        ``key`` mapping renames sportsbook-native market strings into the
        canonical per-league market names used elsewhere in the pipeline.
        """
        if not isinstance(offers, list):
            offers = [offers]

        # Rank tiers by distance from even money, higher line breaking a tie: the main-rung
        # rule prediction.line_movement applies, so the archived tier is the one that book's
        # tracked line follows. The raw boost can't rank them — a 1.0 payout is certainty.
        priced = sorted(
            ((o, *dfs_offer_probs(o, platform)) for o in offers if o["Line"]),
            key=lambda tier: (abs(tier[1] - 0.5), -float(tier[0]["Line"])),
        )

        quoted: set[tuple[str, str]] = set()
        for o, p_over, p_under in priced:
            d = _safe_date(o["Date"])
            if d is None:
                continue

            league = o["League"]
            market = _resolve_market(league, o["Market"], key)
            line = float(o["Line"])
            self.add_ladder(league, market, d, o["Player"], platform, [(line, p_over)])

            if (o["Player"], market) in quoted:
                continue
            quoted.add((o["Player"], market))

            cv = stat_cv.get(league, {}).get(market, 1)
            dist = stat_dist.get(league, {}).get(market, "Gamma")
            gate = book_gate(league, market, dist)
            player = remove_accents(o["Player"])
            ev = get_ev(line, p_under, cv, dist=dist, gate=gate)

            # Same rule the sportsbook writer follows: get_ev returns its ceiling when no
            # mean reproduces the price, and a bound is not a mean. It binds constantly here
            # — an unboosted pick prices at 0.5, which sits below book_gate's population zero
            # rate on every high-zi count cell, so one prophecize wrote 6,055 of these. They
            # reach further than the sportsbook kind did: _sanitize_book_ev's runaway test is
            # 10x line and deliberately spares 5x, so the placeholder rode into the served
            # blend. Storing NULL drops the platform from _weighted_book_ev instead; the quote
            # and the line beside it are untouched and still carry the entry.
            clamped = ev >= ev_ceiling(line)
            self._stage_book_ev(
                league,
                market,
                d,
                player,
                platform,
                None if clamped else ev,
                under_prob=p_under,
                line=line,
            )
            self._stage_line(league, market, d, player, line)

    def merge_player_books(
        self,
        league: str,
        market: str,
        date: str | datetime.date,
        player: str,
        book_evs: dict[str, float | None],
        lines: list[float] | None = None,
        observed_at: datetime.datetime | None = None,
        book_quotes: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        """Append per-book EVs and any new lines for one player entry.

        Append-only under the time-series schema: every call adds new
        ``observed_at`` rows; the latest-per-book reader returns the
        freshest observations. ``observed_at`` defaults to now; the
        historical backfill passes the snapshot's as-of time. ``book_quotes``
        maps each book to its ``(line, under_prob)`` shape-free quote; when
        present the per-book row stores it so readers need not invert ``ev``.
        A ``None`` value in ``book_evs`` is a gate-refuted quote, not a missing
        one: it still writes a row (NULL ``ev``, real quote) as long as
        ``book_quotes`` has that book's entry; a book absent from both is
        skipped entirely.
        """
        d = _safe_date(date)
        if d is None:
            return
        player = remove_accents(player)
        book_quotes = book_quotes or {}
        for book, ev in book_evs.items():
            q_line, q_under = book_quotes.get(book, (None, None))
            # A None ev with a real quote is a gate-refuted price (moneylines):
            # the shape-free (under_prob, line) row still writes, ev stays NULL
            # so the consensus reader skips the book. No quote either → nothing
            # to store.
            if ev is None and q_under is None:
                continue
            self._stage_book_ev(
                league, market, d, player, book, ev, observed_at, under_prob=q_under, line=q_line
            )
        for line in lines or []:
            if line is None:
                continue
            self._stage_line(league, market, d, player, line, observed_at)

    def set_team_books(
        self,
        league: str,
        market: str,
        date: str | datetime.date,
        team: str,
        book_evs: dict[str, float],
        observed_at: datetime.datetime | None = None,
    ) -> None:
        """Append per-book EVs for a team-market entry (Moneyline / Totals / Spreads).

        With time-series storage every observation is preserved; the
        ``set_*`` name is retained for caller compatibility but semantics
        are append-only — the latest-per-book reader returns the freshest.
        ``observed_at`` defaults to now; a historical fetch passes its
        snapshot time.
        """
        d = _safe_date(date)
        if d is None:
            return
        for book, ev in book_evs.items():
            if ev is None:
                continue
            self._stage_book_ev(league, market, d, team, book, ev, observed_at)

    def write(self):
        """Flush pending writes to disk.

        Append-only: every staged observation is inserted with its
        ``observed_at`` timestamp. ``observed_at`` distinguishes successive
        polls of the same ``(league, market, date, entity, book)`` — readers
        pick the latest by default and an explicit ``at=`` snapshot when
        needed.
        """
        con = self._connection

        if self._pending_odds:
            _odds_cols = [
                "league",
                "market",
                "game_date",
                "entity",
                "book",
                "ev",
                "observed_at",
                "under_prob",
                "line",
            ]
            odds_df = pd.DataFrame(  # noqa: F841 — referenced via DuckDB DataFrame replacement
                self._pending_odds,
                columns=_odds_cols,
            )
            con.execute(f"INSERT INTO odds ({', '.join(_odds_cols)}) SELECT * FROM odds_df")

        if self._pending_lines:
            lines_df = pd.DataFrame(  # noqa: F841 — referenced via DuckDB DataFrame replacement
                self._pending_lines,
                columns=["league", "market", "game_date", "entity", "line", "observed_at"],
            )
            con.execute("INSERT INTO lines SELECT * FROM lines_df")

        if self._pending_ladder:
            ladder_df = pd.DataFrame(  # noqa: F841 — referenced via DuckDB DataFrame replacement
                self._pending_ladder,
                columns=[
                    "league",
                    "market",
                    "game_date",
                    "entity",
                    "book",
                    "line",
                    "p_over",
                    "observed_at",
                ],
            )
            con.execute("INSERT INTO ladder SELECT * FROM ladder_df")

        con.commit()
        self._pending_odds.clear()
        self._pending_lines.clear()
        self._pending_ladder.clear()


class LazyArchive:
    """Proxy that defers :class:`Archive` instantiation until first use.

    DuckDB takes an exclusive file lock the moment a read-write connection
    is opened, and holds it for the connection's lifetime. The production
    modules historically bound ``archive = Archive()`` at module top, which
    meant any process that merely imported them — most importantly the
    long-lived Streamlit dashboard — grabbed the lock at startup and held
    it forever, blocking every cron job that opened the archive.

    ``LazyArchive`` looks and quacks exactly like an :class:`Archive`
    instance — every attribute read forwards to the live singleton — but
    constructing it does not touch the database. The lock is only acquired
    on the first attribute access from a code path that actually queries
    or writes the archive. :class:`Archive` is itself a singleton, so the
    forwarded call is bit-identical to the legacy direct binding.
    """

    __slots__ = ()

    def __getattr__(self, name: str):
        """Forward attribute lookups to the live :class:`Archive` singleton."""
        return getattr(Archive(), name)
