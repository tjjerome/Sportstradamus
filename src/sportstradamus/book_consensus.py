"""The sportsbooks' weighted consensus: every book's quote at one line, pooled into one price.

The books are not equally reliable, and a price devigged from one posted side is a rougher
read than a two-sided one. A league's table holds each book's weight, by whether its quote
was posted two-sided or one-sided, and what each market adds to it; a line's price is the
weighted mean of its quotes (``quote_weights``). ``fit`` estimates a table from the books'
own graded quotes over the league's last ``FIT_WEEKS`` weeks of play (``recent_play``), and
books the outcomes do not tell apart come out weighing alike.
``scripts/fit_book_consensus.py`` writes every league's to ``data/config/book_consensus.json``,
which ``tables`` reads (docs/handoffs/profit-engine.md 7, M1).
"""

import functools
import importlib.resources as pkg_resources
import json
from collections.abc import Sequence
from typing import TypedDict

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from sportstradamus import data
from sportstradamus.helpers.distributions import ONE_SIDED_JUICE

# The fit leaves out a quote this near 0 or 1: a feed glitch more often than a price.
QUOTE_CLIP = 0.01
# The books too thin to fit alone are fitted together under this name, and a book a table
# does not name reads their weight.
OTHER_BOOK = "other"
# How near a whole number of cents a decimal price must sit to count as one a book posted.
_PRICE_TOL = 1e-6
# A book with fewer graded quotes than this is fitted with the other thin books.
MIN_BOOK_QUOTES = 2000
# The weights are fitted on the league's last 13 weeks with a game: three months of its play.
FIT_WEEKS = 13
# The ridge holding each log-weight at zero, where every book weighs alike: on a book's own
# two terms, then on a market's tilt. A heavier one returns even weights whatever the books
# are; a lighter one chases noise when the books are equals (docs/handoffs/profit-engine.md
# 7, M1).
BOOK_RIDGE = 1.0
TILT_RIDGE = 3.0
# No term passes this: at e^4, 55 to 1, one book is the whole mean.
MAX_LOG_WEIGHT = 4.0


class LeagueWeights(TypedDict):
    """One league's table, in log-weights: zero everywhere weighs every quote alike."""

    # Per book: its term on a two-sided quote, then on a one-sided one.
    book: dict[str, list[float]]
    # Per market, per book: what the market adds to the book's term.
    market: dict[str, dict[str, float]]


@functools.cache
def tables() -> dict[str, LeagueWeights]:
    """Every league's table, as ``scripts/fit_book_consensus.py`` last wrote them."""
    path = pkg_resources.files(data) / "config" / "book_consensus.json"
    return json.loads(path.read_text())["leagues"]


def one_sided(p_over: np.ndarray) -> np.ndarray:
    """Whether each stored over-probability was devigged from one posted side.

    ``moneylines._devig_ladder`` takes a flat ``ONE_SIDED_JUICE`` off a lone Over, and off a
    lone Under after flipping it, so the stored value times the juice is the reciprocal of a
    two-decimal price on one side or the other.
    """
    implied = np.asarray(p_over, dtype=float) * ONE_SIDED_JUICE
    with np.errstate(divide="ignore", invalid="ignore"):
        cents = np.stack([100 / implied, 100 / (1 - implied)])
        return (np.abs(cents - np.round(cents)) < _PRICE_TOL).any(axis=0)


def quote_weights(
    books: Sequence[str], p_over: np.ndarray, market: str, table: LeagueWeights
) -> np.ndarray:
    """Each quote's weight in its line's mean: its book's for the quote's side, tilted by ``market``.

    A book the table does not name weighs as ``OTHER_BOOK``; a market it does not name tilts
    no book.
    """
    own = table["book"]
    tilt = table["market"].get(market, {OTHER_BOOK: 0.0})
    return np.exp(
        [
            own.get(book, own[OTHER_BOOK])[side] + tilt.get(book, tilt[OTHER_BOOK])
            for book, side in zip(books, one_sided(p_over).astype(int), strict=True)
        ]
    )


def recent_play(quotes: pd.DataFrame) -> pd.DataFrame:
    """The graded quotes (``game_date``) of the league's last ``FIT_WEEKS`` weeks with a game.

    A week with no game does not count, so a young season's fit reaches back into the last
    season instead of standing on a few nights.
    """
    week = pd.to_datetime(quotes["game_date"]).dt.to_period("W-SUN").dt.start_time
    return quotes[week >= week.drop_duplicates().nlargest(FIT_WEEKS).min()]


def fit(quotes: pd.DataFrame) -> LeagueWeights:
    """One league's table, from its books' graded quotes.

    ``quotes`` has a row a quote: ``line_id`` (the prop-line it prices), ``market``, ``book``,
    ``p_over`` and ``hit`` (1.0 when the line's Over hit, 0.0 when it did not). A quote beyond
    ``QUOTE_CLIP`` is left out, and a book with fewer than ``MIN_BOOK_QUOTES`` is fitted as
    ``OTHER_BOOK``.

    The terms maximise the likelihood of the outcomes under each line's weighted mean. A
    line's price moves only with its own books' weights against one another, so the ridges
    settle the common level, and they return even weights where the outcomes do not tell
    the books apart.
    """
    quotes = quotes[quotes["p_over"].between(QUOTE_CLIP, 1 - QUOTE_CLIP)]
    counts = quotes["book"].map(quotes["book"].value_counts())
    fitted_book = quotes["book"].where(counts >= MIN_BOOK_QUOTES, OTHER_BOOK)
    books = sorted({*fitted_book, OTHER_BOOK})
    markets = sorted(quotes["market"].unique())
    line = quotes.groupby("line_id", sort=False).ngroup().to_numpy()
    hit = quotes["hit"].to_numpy(float)[~pd.Series(line).duplicated().to_numpy()]
    quote = quotes["p_over"].to_numpy(float)
    book = np.searchsorted(books, fitted_book)
    # A quote reads two terms: its book's for its side, and its market's tilt for its book.
    own = book * 2 + one_sided(quote)
    tilt = len(books) * 2 + np.searchsorted(markets, quotes["market"]) * len(books) + book
    ridge = np.r_[
        np.full(len(books) * 2, BOOK_RIDGE), np.full(len(markets) * len(books), TILT_RIDGE)
    ]

    def penalized_loss(terms: np.ndarray) -> tuple[float, np.ndarray]:
        weight = np.exp(terms[own] + terms[tilt])
        total = np.bincount(line, weight)
        price = np.bincount(line, weight * quote) / total
        loss = -(hit * np.log(price) + (1 - hit) * np.log1p(-price)).sum()
        # How the loss moves with one quote's log-weight: its line's score, times how far
        # the quote pulls the line's price.
        pull = ((price - hit) / (price * (1 - price)))[line] * weight * (quote - price[line])
        pull /= total[line]
        slope = np.bincount(own, pull, len(ridge)) + np.bincount(tilt, pull, len(ridge))
        return loss + 0.5 * ridge @ terms**2, slope + ridge * terms

    terms = minimize(
        penalized_loss,
        np.zeros(len(ridge)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-MAX_LOG_WEIGHT, MAX_LOG_WEIGHT)] * len(ridge),
    ).x
    by_book = terms[: len(books) * 2].reshape(-1, 2)
    by_market = terms[len(books) * 2 :].reshape(len(markets), -1)
    return {
        "book": dict(zip(books, by_book.tolist(), strict=True)),
        "market": {
            market: dict(zip(books, row.tolist(), strict=True))
            for market, row in zip(markets, by_market, strict=True)
        },
    }
