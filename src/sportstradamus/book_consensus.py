"""The sportsbooks' weighted consensus: every book's quote at one line, pooled into one price.

The books are not equally reliable, and a price devigged from one posted side is a rougher
read than a two-sided one. A league's table holds each book's weight, by whether its quote
was posted two-sided or one-sided, and what each market adds to it; a line's price is the
weighted mean of its quotes (``quote_weights``). ``fit`` estimates a table from the books'
own graded quotes (``graded_quotes``: each book's last pre-game quote at a rung, over the
league's last ``FIT_WEEKS`` weeks of play), and books the outcomes do not tell apart come out
weighing alike. Reflect refits every league nightly (``refit``) into
``data/runtime/book_consensus.json``, which ``tables`` reads
(docs/handoffs/profit-engine.md 7, M1).
"""

import functools
import importlib.resources as pkg_resources
import json
from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from sportstradamus import data
from sportstradamus.helpers import Archive, remove_accents
from sportstradamus.helpers.archive import LADDER_POLL_TOLERANCE_S
from sportstradamus.helpers.distributions import ONE_SIDED_JUICE
from sportstradamus.helpers.io import BOOK_CONSENSUS_PATH
from sportstradamus.helpers.training_quotes import DFS_PLATFORM_BOOKS
from sportstradamus.stats import Stats
from sportstradamus.stats.game_starts import game_starts

# The stamps of one poll of a prop sit this close together.
SAME_POLL = pd.Timedelta(seconds=LADDER_POLL_TOLERANCE_S)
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
# A stored term is rounded to this many places: a price moves under 1e-4.
_PLACES = 4
_GRADED_COLS = ["line_id", "market", "line", "book", "p_over", "hit", "game_date"]


class LeagueWeights(TypedDict):
    """One league's table, in log-weights: zero everywhere weighs every quote alike."""

    # Per book: its term on a two-sided quote, then on a one-sided one.
    book: dict[str, list[float]]
    # Per market, per book: what the market adds to the book's term.
    market: dict[str, dict[str, float]]


def _stored() -> dict:
    """The tables file: reflect's last nightly fit, else the committed one it started from."""
    try:
        return json.loads(BOOK_CONSENSUS_PATH.read_text())
    except FileNotFoundError:
        return json.loads(
            (pkg_resources.files(data) / "config" / "book_consensus.json").read_text()
        )


@functools.cache
def tables() -> dict[str, LeagueWeights]:
    """Every league's table, as the last fit left them."""
    return _stored()["leagues"]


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
    """Each quote's weight in its line's mean: its book's for its side, tilted by ``market``.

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


def newest_poll(quotes: pd.DataFrame, prop: list[str]) -> pd.DataFrame:
    """The quotes (``observed_at``) of each prop's newest poll, whatever its age.

    ``prop`` names the columns that key a prop. A book missing from the newest poll no
    longer posts the prop, so its earlier quote is left out.
    """
    newest = quotes.groupby(prop)["observed_at"].transform("max")
    return quotes[newest - quotes["observed_at"] <= SAME_POLL]


def recent_play(games: pd.DataFrame) -> pd.DataFrame:
    """The rows (``game_date``) of the league's last ``FIT_WEEKS`` weeks with a game.

    A week with no game does not count, so a young season's fit reaches back into the last
    season instead of standing on a few nights.
    """
    week = pd.to_datetime(games["game_date"]).dt.to_period("W-SUN").dt.start_time
    return games[week >= week.drop_duplicates().nlargest(FIT_WEEKS).min()]


def graded_quotes(archive: Archive, league: str, stat_data: Stats) -> pd.DataFrame:
    """Each book's last pre-game quote at every rung of a league's recent props, graded.

    Only the league's last ``FIT_WEEKS`` weeks with a quoted game are read
    (``recent_play``). A prop's quotes are those of its newest pre-game poll (``newest_poll``)
    at any age: unlike the scoring run, the fit has no run to age a poll from. A rung priced
    above a lower rung of the same book is dropped. A market the gamelog holds no column for,
    a game with no stored start and a push are left out.

    Returns:
        ``fit``'s frame (``line_id``, ``market``, ``book``, ``p_over``, ``hit``) with each
        quote's ``line`` and ``game_date``.
    """
    keys, log = stat_data.log_strings, stat_data.gamelog
    games = pd.DataFrame(
        {
            "entity": log[keys["player"]].map(remove_accents).to_numpy(),
            "game_date": pd.to_datetime(log[keys["date"]].astype(str).str[:10]).dt.date.to_numpy(),
            "game_id": log[keys["game"]].astype(str).to_numpy(),
        }
    )
    quoted = games["game_date"].isin(archive.get_ladder_dates(league))
    # A player's first game on a date is the one a training row is keyed by.
    games = recent_play(games[quoted & ~games.duplicated(["entity", "game_date"])])
    # ``games`` is built from arrays, so its index is the gamelog's row positions whatever
    # labels the gamelog's own index carries.
    log = log.iloc[games.index]
    # The start store fetches the games it lacks, so only the window's are asked of it.
    starts = game_starts(league, games.rename(columns={"game_date": "date"}))
    player_starts = games.assign(start=games["game_id"].map(starts)).dropna(subset="start")
    quotes = archive.get_pregame_rungs(league, player_starts, exclude_books=DFS_PLATFORM_BOOKS)
    if quotes.empty:
        return pd.DataFrame(columns=_GRADED_COLS)

    prop = ["market", "game_date", "entity"]
    quotes = newest_poll(quotes, prop)
    # A book's chance falls as its line rises, so a rung priced above a lower rung of the same
    # book is not a price. Until 2026-11 the collector read a price of 100.0 or longer as
    # American odds and stored it near a third (2.5 goals at .27, three home runs at .31).
    quotes = quotes.sort_values("line")
    quotes = quotes[quotes["p_over"] == quotes.groupby([*prop, "book"])["p_over"].cummin()]
    markets = [market for market in quotes["market"].unique() if market in log.columns]
    outcomes = (
        log[markets]
        .assign(entity=games["entity"].to_numpy(), game_date=games["game_date"].to_numpy())
        .melt(["entity", "game_date"], var_name="market", value_name="stat")
        .dropna(subset="stat")
    )
    graded = quotes.assign(game_date=pd.to_datetime(quotes["game_date"]).dt.date).merge(
        outcomes, on=prop
    )
    graded = graded[graded["stat"] != graded["line"]]
    return graded.assign(
        line_id=graded.groupby([*prop, "line"]).ngroup(),
        hit=(graded["stat"] > graded["line"]).astype(float),
    )[_GRADED_COLS]


def fit(quotes: pd.DataFrame) -> LeagueWeights:
    """One league's table, from its books' graded quotes.

    ``quotes`` has a row a quote: ``line_id`` (the prop-line it prices), ``market``, ``book``,
    ``p_over`` and ``hit`` (1.0 when the line's Over hit, 0.0 when it did not). A quote closer
    than ``QUOTE_CLIP`` to 0 or 1 is left out, and a book with fewer than ``MIN_BOOK_QUOTES`` is
    fitted as ``OTHER_BOOK``.

    The terms maximise the likelihood of the outcomes under each line's weighted mean. A
    line's price moves only with its own books' weights against one another, so the ridges
    settle the common level, and they return even weights where the outcomes do not tell
    the books apart.

    Returns:
        The table, in log-weights with every term within ``MAX_LOG_WEIGHT`` of zero.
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
    # The terms run each book's two (two-sided, one-sided), then each market's tilt per book;
    # a quote reads two of them: its book's for its side, and its market's tilt for its book.
    tilt_start = len(books) * 2
    own = book * 2 + one_sided(quote)
    tilt = tilt_start + np.searchsorted(markets, quotes["market"]) * len(books) + book
    ridge = np.r_[np.full(tilt_start, BOOK_RIDGE), np.full(len(markets) * len(books), TILT_RIDGE)]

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
    by_book = terms[:tilt_start].reshape(-1, 2)
    by_market = terms[tilt_start:].reshape(len(markets), -1)
    return {
        "book": dict(zip(books, by_book.tolist(), strict=True)),
        "market": {
            market: dict(zip(books, row.tolist(), strict=True))
            for market, row in zip(markets, by_market, strict=True)
        },
    }


def refit(archive: Archive, stats: Mapping[str, Stats]) -> dict:
    """The tables file with the leagues in ``stats`` refitted on their graded quotes.

    A league with no graded quote keeps the table it has, as does every league ``stats``
    leaves out.

    Returns:
        ``tables``'s file: every league's table under ``leagues``, and under ``fitted`` the
        game dates and the count of prop-lines each rests on.
    """
    stored = _stored()
    for league, stat_data in stats.items():
        quotes = graded_quotes(archive, league, stat_data)
        if quotes.empty:
            continue
        stored["leagues"][league] = json.loads(
            json.dumps(fit(quotes)), parse_float=lambda text: round(float(text), _PLACES)
        )
        stored["fitted"][league] = {
            "from": str(quotes["game_date"].min()),
            "through": str(quotes["game_date"].max()),
            "lines": int(quotes["line_id"].nunique()),
        }
    return stored
