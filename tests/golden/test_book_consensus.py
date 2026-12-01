"""The sportsbooks' weighted consensus: how a line's quotes pool into one price."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from sportstradamus.consensus import book_consensus
from sportstradamus.helpers.distributions import ONE_SIDED_JUICE, no_vig_odds
from sportstradamus.moneylines import LEAGUES_OF_INTEREST
from tests.conftest import BLANK_CONSENSUS as BLANK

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


def test_a_blank_table_weighs_every_quote_alike():
    quotes = np.array([0.40, TWO_SIDED, LONE_OVER])

    weights = book_consensus.quote_weights(["a", "b", "c"], quotes, "PTS", BLANK)

    assert weights == pytest.approx([1.0, 1.0, 1.0])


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


def test_fit_weighs_equally_reliable_books_alike():
    # Equals that stray far apart: the outcomes say plenty, and what they say is no difference.
    equals = dict.fromkeys("abc", 0.3)
    table = book_consensus.fit(_graded(np.random.default_rng(32), 60_000, {"PTS": equals}))

    weights = book_consensus.quote_weights(["a", "b", "c"], np.full(3, 0.5), "PTS", table)

    assert weights / weights.mean() == pytest.approx([1.0, 1.0, 1.0], abs=0.25)


def test_fit_with_no_evidence_weighs_every_book_alike():
    table = book_consensus.fit(_graded(np.random.default_rng(33), 40, {"PTS": UNEQUAL}))

    terms = np.r_[np.ravel([*table["book"].values()]), [*table["market"]["PTS"].values()]]
    assert terms == pytest.approx(0.0, abs=0.3)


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


def test_fit_pools_a_thin_book_with_the_other_thin_books():
    rng = np.random.default_rng(36)
    quotes = _graded(rng, 30_000, {"PTS": EQUAL})
    quotes.loc[rng.choice(len(quotes), 300, replace=False), "book"] = "rare"

    table = book_consensus.fit(quotes)

    assert sorted(table["book"]) == ["a", "b", "c", "other"]
    assert sorted(table["market"]["PTS"]) == ["a", "b", "c", "other"]


def test_fit_leaves_out_a_quote_beyond_the_clip():
    quotes = _graded(np.random.default_rng(37), 30_000, {"PTS": EQUAL})
    wild = quotes.head(2_000).assign(p_over=0.999, hit=0.0, book="wild")

    table = book_consensus.fit(pd.concat([quotes, wild], ignore_index=True))

    assert table == book_consensus.fit(quotes)


def test_recent_play_reaches_into_last_season_when_this_one_is_young():
    last_season = pd.date_range("2026-01-05", periods=20, freq="7D")
    # Three weeks into the new season, the newest with two game days.
    this_season = pd.to_datetime(["2026-10-05", "2026-10-12", "2026-10-20", "2026-10-22"])
    days = last_season.append(this_season)
    quotes = pd.DataFrame({"game_date": days.date, "line_id": np.arange(len(days))})

    kept = book_consensus.recent_play(quotes)

    assert book_consensus.FIT_WEEKS == 13
    assert kept["game_date"].tolist() == [*last_season[10:].date, *this_season.date]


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
