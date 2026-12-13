"""The sportsbooks' weighted consensus: how a line's quotes pool into one price.

The refit grades each book's last pre-game quote at a rung against a scratch archive's ladder
beside a two-skater box score (no start is fetched) and fits the tables ``reflect`` writes.

The archive's own ``get_ev`` read guards against the 2026-08 Sleeper WNBA incident: the platform
posted discounted/moved lines (PRA 24.5 against a 33.5 sportsbook median) whose fabricated 50/50
pricing dominated the weighted consensus (~92% effective Sleeper weight). ``_weighted_book_ev``
narrows to the sportsbooks whenever one priced the entry and drops the rows among them whose line
diverges from the cohort median; ``dfs_boost_probs`` prices one-sided offers at their
payout-implied breakeven. The fake ``XLG``/``XMKT`` cell keeps ``book_weights`` lookups empty.
"""

import contextlib
import datetime
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from sportstradamus.consensus import book_consensus
from sportstradamus.helpers import config
from sportstradamus.helpers.archive import Archive
from sportstradamus.helpers.distributions import ONE_SIDED_JUICE, dfs_boost_probs, no_vig_odds
from sportstradamus.moneylines import LEAGUES_OF_INTEREST

# A two-sided quote and the two ways a book posts one side of a rung: a lone Over, and a lone
# Under at 1.6, which ``moneylines._devig_ladder`` flips to the Over price 1.6 / 0.6.
TWO_SIDED = no_vig_odds(1.87, 1.95)[0]
LONE_OVER = no_vig_odds(1.87)[0]
LONE_UNDER = no_vig_odds(1.6 / 0.6)[0]

# How far each book's quote strays from a line's true log-odds.
UNEQUAL = {"sharp": 0.05, "plain": 0.15, "soft": 0.45}
EQUAL = {"a": 0.15, "b": 0.15, "c": 0.15}


def test_a_quote_devigged_from_one_posted_side_is_recognised():
    quotes = np.array([TWO_SIDED, LONE_OVER, LONE_UNDER, 0.5])

    assert book_consensus.one_sided(quotes).tolist() == [False, True, True, False]


def test_a_quote_reads_its_books_weight_for_its_side_and_its_markets_tilt():
    table = {
        "book": {"fanduel": [0.3, -0.5], "other": [0.1, -0.2]},
        "market": {"PTS": {"fanduel": 0.2, "other": -0.1}},
    }
    books = ["fanduel", "fanduel", "betmgm", "betmgm"]
    quotes = np.array([TWO_SIDED, LONE_OVER, TWO_SIDED, LONE_OVER])

    # A book the table does not name reads the weight of the books fitted together.
    assert book_consensus.quote_weights(books, quotes, "PTS", table) == pytest.approx(
        np.exp([0.5, -0.3, 0.0, -0.3])
    )
    # A market the table does not name tilts no book.
    assert book_consensus.quote_weights(books, quotes, "REB", table) == pytest.approx(
        np.exp([0.3, -0.5, 0.1, -0.2])
    )


def _graded(
    rng, n_lines: int, noise: dict[str, dict[str, float]], *, lone_noise: float | None = None
) -> pd.DataFrame:
    """Every book's quote at ``n_lines`` prop-lines, graded on outcomes drawn from the truth.

    ``noise`` gives, per market and book, how far the book's quote strays from the line's true
    log-odds. With ``lone_noise`` a quarter of the quotes are posted one-sided and stray that
    far instead. ``truth`` is each line's true chance.
    """
    markets = list(noise)
    books = list(noise[markets[0]])
    line_id = np.repeat(np.arange(n_lines), len(books))
    book = np.tile(books, n_lines)
    market = np.asarray(markets)[line_id % len(markets)]
    stray = np.array([noise[m][b] for m, b in zip(market, book, strict=True)])
    lone = np.zeros(len(line_id), dtype=bool)
    if lone_noise is not None:
        lone = rng.random(len(line_id)) < 0.25
        stray = np.where(lone, lone_noise, stray)
    truth = rng.normal(0, 0.7, n_lines)
    quote = expit(truth[line_id] + rng.normal(0, 1, len(line_id)) * stray)
    # A lone side is stored as its two-decimal price with the flat juice off.
    posted = np.round(1 / (quote * ONE_SIDED_JUICE), 2)
    hit = (rng.random(n_lines) < expit(truth)).astype(float)
    return pd.DataFrame(
        {
            "line_id": line_id,
            "market": market,
            "book": book,
            "p_over": np.where(lone, 1 / (posted * ONE_SIDED_JUICE), quote),
            "hit": hit[line_id],
            "truth": expit(truth)[line_id],
        }
    )


def _prices(quotes: pd.DataFrame, table) -> np.ndarray:
    """Each prop-line's weighted mean under ``table``, in ``line_id`` order."""
    weight = pd.Series(np.nan, index=quotes.index)
    for market, part in quotes.groupby("market"):
        weight[part.index] = book_consensus.quote_weights(
            part["book"], part["p_over"].to_numpy(), market, table
        )
    by_line = (weight * quotes["p_over"]).groupby(quotes["line_id"]).sum()
    return (by_line / weight.groupby(quotes["line_id"]).sum()).to_numpy()


def _log_weight(table, book: str, market: str = "PTS", side: int = 0) -> float:
    return table["book"][book][side] + table["market"][market][book]


def test_fit_weighs_the_sharper_book_more():
    rng = np.random.default_rng(31)
    table = book_consensus.fit(_graded(rng, 60_000, {"PTS": UNEQUAL}))

    assert _log_weight(table, "sharp") > _log_weight(table, "plain") > _log_weight(table, "soft")
    fresh = _graded(rng, 20_000, {"PTS": UNEQUAL})
    truth = fresh.drop_duplicates("line_id")["truth"].to_numpy()
    even = fresh.groupby("line_id")["p_over"].mean().to_numpy()
    assert np.abs(_prices(fresh, table) - truth).mean() < 0.6 * np.abs(even - truth).mean()


def test_fit_gives_a_market_its_own_tilt():
    noise = {
        "PTS": {"a": 0.05, "b": 0.45, "c": 0.15},
        "REB": {"a": 0.45, "b": 0.05, "c": 0.15},
    }

    table = book_consensus.fit(_graded(np.random.default_rng(34), 60_000, noise))

    assert table["market"]["PTS"]["a"] > 0.5 > -0.5 > table["market"]["PTS"]["b"]
    assert table["market"]["REB"]["b"] > 0.5 > -0.5 > table["market"]["REB"]["a"]


def test_fit_weighs_a_books_one_sided_quotes_apart():
    quotes = _graded(np.random.default_rng(35), 60_000, {"PTS": EQUAL}, lone_noise=0.6)

    table = book_consensus.fit(quotes)

    for book in EQUAL:
        two_sided, lone = table["book"][book]
        assert two_sided - lone > 1.0


def test_the_nightly_tables_are_read_ahead_of_the_committed_ones(tmp_path, monkeypatch):
    nightly = {"NHL": {"book": {"other": [0.5, 0.0]}, "market": {}}}
    path = tmp_path / "book_consensus.json"
    monkeypatch.setattr(book_consensus, "BOOK_CONSENSUS_PATH", path)
    # Uncached, so neither read outlives the test.
    monkeypatch.setattr(book_consensus, "tables", book_consensus.tables.__wrapped__)
    committed = book_consensus.tables()
    path.write_text(json.dumps({"fitted": {}, "leagues": nightly}))

    assert set(committed) == set(LEAGUES_OF_INTEREST)
    assert book_consensus.tables() == nightly


def test_the_committed_tables_weigh_every_league_the_board_scores():
    tables = book_consensus.tables()

    assert set(tables) == set(LEAGUES_OF_INTEREST)
    for table in tables.values():
        assert book_consensus.OTHER_BOOK in table["book"]
        tilts = [tilt for market in table["market"].values() for tilt in market.values()]
        terms = np.r_[np.ravel([*table["book"].values()]), tilts]
        assert np.isfinite(terms).all()
        assert np.abs(terms).max() <= book_consensus.MAX_LOG_WEIGHT


START = pd.Timestamp("2026-11-10 00:00")


BEFORE = START - pd.Timedelta(minutes=20)


NHL_KEYS = {"player": "playerName", "date": "gameDate", "game": "gameId"}


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTSTRADAMUS_ARCHIVE_DB", str(tmp_path / "archive.duckdb"))
    if Archive._instance is not None:
        with contextlib.suppress(Exception):
            Archive._instance._connection.close()
        Archive._instance._initialized = False
    a = Archive()
    yield a
    with contextlib.suppress(Exception):
        a._connection.close()
    Archive._instance._initialized = False


@pytest.fixture
def skaters(monkeypatch):
    """One NHL game: Aa Bé shot 4 times and scored once, Cc Dd shot twice."""
    monkeypatch.setattr(
        book_consensus, "game_starts", lambda league, games: pd.Series({"g1": START})
    )
    log = pd.DataFrame(
        {
            "playerName": ["Aa Bé", "Cc Dd"],
            "gameDate": ["2026-11-09", "2026-11-09"],
            "gameId": ["g1", "g1"],
            "shots": [4, 2],
            "goals": [1, 0],
        }
    )
    return SimpleNamespace(gamelog=log, log_strings=NHL_KEYS)


@pytest.fixture
def graded(archive, skaters):
    """The graded quotes of a ladder holding some rows, in a fixed order.

    A row is (market, entity, book, line, p_over, observed_at), all on the one game.
    """

    def grade(rows: list[tuple]) -> pd.DataFrame:
        for market, entity, book, line, p_over, observed_at in rows:
            archive.add_ladder(
                "NHL", market, "2026-11-09", entity, book, [(line, p_over)], observed_at
            )
        archive.write()
        quotes = book_consensus.graded_quotes(archive, "NHL", skaters)
        return quotes.sort_values(["market", "book", "p_over"]).reset_index(drop=True)

    return grade


def test_a_quote_is_graded_with_the_players_box_score(graded):
    quotes = graded(
        [
            # The box score's accented name is the ladder's plain one.
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Aa Be", "draftkings", 3.5, 0.57, BEFORE),
            ("shots", "Aa Be", "fanduel", 4.5, 0.30, BEFORE),
            ("shots", "Cc Dd", "fanduel", 1.5, 0.60, BEFORE),
        ]
    )

    assert quotes["p_over"].tolist() == [0.57, 0.30, 0.55, 0.60]
    assert quotes["line"].tolist() == [3.5, 4.5, 3.5, 1.5]
    assert quotes["hit"].tolist() == [1.0, 0.0, 1.0, 1.0]
    assert quotes["market"].eq("shots").all()
    # The two books at Aa Be's 3.5 price one prop-line; every other rung is its own.
    assert quotes["line_id"].nunique() == 3
    assert quotes["line_id"][0] == quotes["line_id"][2]
    assert str(quotes["game_date"].max()) == "2026-11-09"


def test_a_gamelog_whose_index_is_not_its_row_order_grades_the_same_rows(graded, skaters):
    """A league's nightly update drops and dedupes rows without renumbering them."""
    # Read as positions, these labels swap the two skaters' box scores.
    skaters.gamelog.index = [1, 0]

    quotes = graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Cc Dd", "fanduel", 3.5, 0.45, BEFORE),
        ]
    )

    assert quotes[["p_over", "hit"]].to_numpy().tolist() == [[0.45, 0.0], [0.55, 1.0]]


def test_a_books_last_quote_before_the_start_is_the_one_kept(graded):
    quotes = graded(
        [
            ("shots", "Aa Be", "fanduel", 3.5, 0.50, START - pd.Timedelta(minutes=50)),
            ("shots", "Aa Be", "fanduel", 3.5, 0.55, BEFORE),
            ("shots", "Aa Be", "fanduel", 3.5, 0.90, START + pd.Timedelta(minutes=5)),
        ]
    )

    assert quotes["p_over"].tolist() == [0.55]


def test_a_rung_priced_above_a_lower_rung_of_its_book_is_left_out(graded):
    """A book's chance falls as its line rises; a rung that breaks that is not a price.

    Until the collector read every price as decimal, a rung quoted at 100.0 or longer was
    stored near a third: 2.5 goals at .27, three home runs at .31.
    """
    quotes = graded(
        [
            ("goals", "Aa Be", "fanduel", 0.5, 0.35, BEFORE),
            ("goals", "Aa Be", "fanduel", 1.5, 0.05, BEFORE),
            ("goals", "Aa Be", "fanduel", 2.5, 0.27, BEFORE),
            # Under the rung just below it, and still above the 1.5.
            ("goals", "Aa Be", "fanduel", 3.5, 0.10, BEFORE),
            # Each book's ladder is its own: .30 here sits above fanduel's .05 at the line.
            ("goals", "Aa Be", "draftkings", 0.5, 0.40, BEFORE),
            ("goals", "Aa Be", "draftkings", 1.5, 0.30, BEFORE),
        ]
    )

    assert quotes[["book", "line", "p_over"]].to_numpy().tolist() == [
        ["draftkings", 1.5, 0.30],
        ["draftkings", 0.5, 0.40],
        ["fanduel", 1.5, 0.05],
        ["fanduel", 0.5, 0.35],
    ]


def _weekly_shooter(archive, monkeypatch, quoted: pd.DatetimeIndex, unquoted: pd.DatetimeIndex):
    """One skater with a game on every day given, his shots quoted on the ``quoted`` ones."""
    days = quoted.append(unquoted)
    log = pd.DataFrame(
        {
            "playerName": "Aa Be",
            "gameDate": days.strftime("%Y-%m-%d"),
            "gameId": [f"g{number}" for number in range(len(days))],
            "shots": 4,
        }
    )
    starts = pd.Series((days + pd.Timedelta(hours=24)).to_numpy(), index=log["gameId"].to_numpy())
    monkeypatch.setattr(book_consensus, "game_starts", lambda league, games: starts)
    for day in quoted:
        archive.add_ladder(
            "NHL",
            "shots",
            day.date(),
            "Aa Be",
            "fanduel",
            [(3.5, 0.55)],
            day + pd.Timedelta(hours=20),
        )
    archive.write()
    return SimpleNamespace(gamelog=log, log_strings=NHL_KEYS)


def test_only_the_last_weeks_with_a_quoted_game_are_graded(archive, monkeypatch):
    """A week with no quoted game does not count, so a young season reaches into the last one."""
    last_season = pd.date_range("2026-01-05", periods=20, freq="7D")
    # Three weeks into the new season, the newest with two game days.
    this_season = pd.to_datetime(["2026-10-05", "2026-10-12", "2026-10-20", "2026-10-22"])
    # Exhibition weeks between the two, played and never quoted.
    exhibition = pd.date_range("2026-09-07", periods=4, freq="7D")
    skater = _weekly_shooter(archive, monkeypatch, last_season.append(this_season), exhibition)

    quotes = book_consensus.graded_quotes(archive, "NHL", skater)

    assert book_consensus.FIT_WEEKS == 13
    assert sorted(quotes["game_date"]) == [*last_season[10:].date, *this_season.date]


def _two_book_ladder(archive, monkeypatch) -> SimpleNamespace:
    """Thirty skaters' shots over one night, each quoted by a sharp book and a noisy one."""
    rng = np.random.default_rng(53)
    names = [f"Skater {number}" for number in range(30)]
    truth = rng.uniform(0.3, 0.7, len(names))
    log = pd.DataFrame(
        {
            "playerName": names,
            "gameDate": "2026-11-09",
            "gameId": "g1",
            "shots": np.where(rng.random(len(names)) < truth, 4, 2),
        }
    )
    monkeypatch.setattr(
        book_consensus, "game_starts", lambda league, games: pd.Series({"g1": START})
    )
    for name, chance in zip(names, truth, strict=True):
        archive.add_ladder("NHL", "shots", "2026-11-09", name, "sharp", [(3.5, chance)], BEFORE)
        noisy = float(np.clip(chance + rng.normal(0, 0.1), 0.05, 0.95))
        archive.add_ladder("NHL", "shots", "2026-11-09", name, "noisy", [(3.5, noisy)], BEFORE)
    archive.write()
    return SimpleNamespace(gamelog=log, log_strings=NHL_KEYS)


def test_refit_replaces_the_fitted_leagues_and_keeps_the_rest(archive, monkeypatch, tmp_path):
    current = {
        "fitted": {"NBA": {"from": "2026-08-01", "through": "2026-11-01", "lines": 9}},
        "leagues": {"NBA": {"book": {"other": [0.25, 0.0]}, "market": {}}},
    }
    path = tmp_path / "book_consensus.json"
    path.write_text(json.dumps(current))
    monkeypatch.setattr(book_consensus, "BOOK_CONSENSUS_PATH", path)
    skaters = _two_book_ladder(archive, monkeypatch)

    refitted = book_consensus.refit(archive, {"NHL": skaters})

    assert refitted["leagues"]["NBA"] == current["leagues"]["NBA"]
    assert refitted["fitted"]["NBA"] == current["fitted"]["NBA"]
    assert refitted["fitted"]["NHL"] == {"from": "2026-11-09", "through": "2026-11-09", "lines": 30}
    # Too few quotes to name a book: both are fitted as the thin books' one weight.
    assert sorted(refitted["leagues"]["NHL"]["book"]) == [book_consensus.OTHER_BOOK]
    assert sorted(refitted["leagues"]["NHL"]["market"]) == ["shots"]


_LG, _MKT = "XLG", "XMKT"
_TS = datetime.datetime(2026, 8, 28, 12, 0, 0)


_DATE = "2026-08-28"


def _insert(archive, book, ev, line):
    archive._connection.execute(
        "INSERT INTO odds (league, market, game_date, entity, book, ev, observed_at, "
        "under_prob, line) VALUES (?, ?, DATE '2026-08-28', 'P', ?, ?, ?, NULL, ?)",
        [_LG, _MKT, book, ev, _TS, line],
    )


def test_divergent_line_row_is_dropped_from_consensus(archive):
    """A 9-point-off line is a different offer and drops; half-point jitter survives."""
    _insert(archive, "fanduel", 30.0, 33.5)
    _insert(archive, "draftkings", 31.0, 33.5)
    _insert(archive, "betmgm", 30.5, 34.0)
    # A sportsbook, so it reaches the filter: a platform row leaves with the cohort first.
    _insert(archive, "caesars", 24.0, 24.5)

    # median 33.5, tolerance max(2.0, 0.25 * 33.5) = 8.375: |24.5 - 33.5| = 9 drops,
    # |34.0 - 33.5| = 0.5 survives.
    assert archive.get_ev(_LG, _MKT, _DATE, "P") == pytest.approx((30.0 + 31.0 + 30.5) / 3)


def test_dfs_platform_drops_out_when_a_real_book_remains(archive, monkeypatch):
    """A sportsbook on the entry prices it alone, whatever weight the platform carries."""
    monkeypatch.setitem(config.book_weights, _LG, {_MKT: {"Sleeper": 12.0, "fanduel": 1.0}})
    _insert(archive, "fanduel", 20.0, 24.5)
    _insert(archive, "Sleeper", 40.0, 24.5)

    # Sleeper's normalized 12/13 ~ 0.92 is the live WNBA PRA failure mode, but even an
    # even split misprices: a pick'em platform's implied probability sits near 0.5
    # however far the truth is, so it contributes no signal beside a real book.
    assert archive.get_ev(_LG, _MKT, _DATE, "P") == pytest.approx(20.0)


def test_dfs_lines_cannot_drop_a_sportsbook_as_divergent(archive):
    """The platforms leave before the median is taken, so their line never sets it."""
    _insert(archive, "fanduel", 21.0, 20.5)
    _insert(archive, "Sleeper", 15.0, 14.5)
    _insert(archive, "Underdog", 14.0, 14.5)

    # Counted, the platforms put the median at 14.5 and the tolerance at 3.625,
    # so the one sportsbook would drop as the divergent row.
    assert archive.get_ev(_LG, _MKT, _DATE, "P") == pytest.approx(21.0)


def test_dfs_boost_probs_price_a_platforms_own_claim():
    """Two sides devig proportionally; one offered side stores 1/odds with no hold shave."""
    assert dfs_boost_probs(1.9, 2.05) == pytest.approx(no_vig_odds(1.9, 2.05))
    assert dfs_boost_probs(1.53, 1.53) == [0.5, 0.5]
    assert dfs_boost_probs(1.78, 1.78) == [0.5, 0.5]
    assert dfs_boost_probs(1.35, 0) == pytest.approx([1 / 1.35, 1 - 1 / 1.35])
    assert dfs_boost_probs(0, 1.35) == pytest.approx([1 - 1 / 1.35, 1 / 1.35])
    assert dfs_boost_probs(1.35, float("nan")) == pytest.approx([1 / 1.35, 1 - 1 / 1.35])
    assert dfs_boost_probs(0, 0) == [0.5, 0.5]
