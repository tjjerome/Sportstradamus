"""A validation's rows as the scorecard judges them: the lines to price, the usual, the gates."""

from collections.abc import Iterable
from importlib import resources

import pandas as pd

from sportstradamus import data
from sportstradamus.helpers.io import market_file_slug
from sportstradamus.training.scorecard import compute_gates

# The cached training matrices, a file a cell.
MATRIX_DIR = resources.files(data) / "training_data"
# A posted line the apps or a sportsbook really offered (CLAUDE.md, "Judging model changes").
PRICED = ("authentic", "pickem")
# Days of a player's earlier games behind ``MeanYr``, the scorecard's own window.
USUAL_DAYS = 365
_MATRIX_COLUMNS = [
    "Date", "Player", "Line", "Odds", "Result", "QuoteAuthenticity", "QuoteSource", "MeanYr",
]  # fmt: skip


def posted_lines(league: str, markets: Iterable[str], since: pd.Timestamp) -> pd.DataFrame:
    """The priced lines of the cached training matrices from ``since``, with their results.

    Returns:
        ``market`` and the matrix's ``Date`` (as a day), ``Player``, ``Line``, ``Result``,
        ``QuoteAuthenticity``, ``QuoteSource`` and ``MeanYr``, with ``Odds`` as the scorecard
        reads it: the book's chance of the under, where the matrix holds the over's.
    """
    frames = []
    for market in markets:
        path = MATRIX_DIR / f"{market_file_slug(league, market)}.parquet"
        matrix = pd.read_parquet(path, columns=_MATRIX_COLUMNS)
        day = pd.to_datetime(matrix["Date"])
        priced = matrix[matrix["QuoteAuthenticity"].isin(PRICED) & (day >= since)]
        frames.append(
            priced.assign(
                market=market, Date=day.dt.strftime("%Y-%m-%d"), Odds=1.0 - priced["Odds"]
            )
        )
    return pd.concat(frames, ignore_index=True)


def usual(games: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """Each player's mean of every column over his games in the ``USUAL_DAYS`` before each.

    Args:
        games: ``player id`` and ``game_date`` per row.
        values: The same rows' values, a column a market.
    """
    order = games.sort_values(["player id", "game_date"], kind="stable").index
    dated = values.loc[order].set_index(games.loc[order, "game_date"])
    earlier = dated.groupby(games.loc[order, "player id"].to_numpy()).rolling(
        f"{USUAL_DAYS}D", closed="left"
    )
    return earlier.mean().set_axis(order).loc[games.index]


def summarize(rows: pd.DataFrame, by: list[str], league: str) -> pd.DataFrame:
    """One row per group of scored rows: its plain errors, then the scorecard's gates.

    Args:
        rows: ``read_rows`` frames with ``Date``, ``Player`` and ``MeanYr``, and for priced
            rows ``Odds`` and ``QuoteAuthenticity``.
        by: The columns naming a group; the first names its market to the scorecard.
        league: League code.
    """
    out = []
    for key, group in rows.groupby(by, sort=False):
        error = group["EV"] - group["Result"]
        out.append(
            dict(zip(by, key, strict=True))
            | {
                "n": len(group),
                "mean_result": group["Result"].mean(),
                "mean_error": error.mean(),
                "mae": error.abs().mean(),
                "mae_usual": (group["MeanYr"] - group["Result"]).abs().mean(),
                "crps": group["CRPS"].mean(),
            }
            | compute_gates(group, league=league, market=str(key[0]))
        )
    return pd.DataFrame(out)
