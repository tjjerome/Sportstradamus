"""The sportsbooks' price at an offer's own line, as the offer's scoring run saw the archive.

``book_inputs`` pools one slate's ladder into that price with the league's book weights
(``book_consensus``) and names the offer's class of sportsbook coverage, the stratum the EV
fit prices it in (``live_fit``; docs/handoffs/profit-engine.md 5.1). ``stamp`` does that for
one scoring run's offers using its loaded ``Archive``.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from sportstradamus.consensus import book_consensus
from sportstradamus.helpers.frames import concat_rows
from sportstradamus.helpers.training_quotes import DFS_PLATFORM_BOOKS

# What names one game selection in the archive's game ladder, in the argument order of
# ``Archive.get_game_rungs``, which takes them unpacked.
_BOOK_KEYS = [
    "League",
    "Game Market",
    "Game Window",
    "Game Outcome",
    "Game Tie",
    "Date",
    "Team",
    "Opponent",
    "Commence",
]

# What a run stamps on each offer: the books' chance of the side the offer took (their
# weighted consensus, then the plain mean of the same quotes, kept to read it against), how
# many price its line, its class of coverage and the newest of those quotes.
COLS: list[str] = ["Book Prob", "Book Mean", "Book Count", "Book Class", "Book Observed At"]

# A poll older than this at the run is no quote. Walk-forward, the picks a quote past eight
# hours drove lost, and its fitted weight was indistinguishable from nil
# (docs/handoffs/profit-engine.md 5.1).
BOOK_MAX_AGE = pd.Timedelta(hours=8)


def book_inputs(
    rungs: pd.DataFrame,
    players: Sequence[str],
    lines: np.ndarray,
    scored_at: pd.Timestamp,
    market: str,
    table: book_consensus.LeagueWeights,
) -> pd.DataFrame:
    """What the sportsbooks said about each offer, as its scoring run saw them.

    ``rungs`` is ``Archive.get_ladder_rungs`` output for the offers' game date and ``market``,
    sportsbooks only; ``table`` is their league's book weights. Only the quotes of a player's
    newest poll count (``book_consensus.newest_poll``), and none of a poll older than
    ``BOOK_MAX_AGE`` at ``scored_at``.

    Returns:
        Positional over ``players`` and ``lines``: ``Book Over`` (the weighted mean of the
        books' quotes at the offer's own line, NaN when none prices it), ``Book Mean Over``
        (the plain mean of the same quotes), ``Book Count``, ``Book Observed At`` (the newest
        of those quotes) and ``Book Class``: ``A`` when a book prices the line, ``B`` when the
        books price only other lines, ``C`` when none quotes the player.
    """
    offers = pd.DataFrame({"entity": players, "offered": lines})
    latest = book_consensus.newest_poll(rungs, ["entity"])
    fresh = latest[scored_at - latest["observed_at"] <= BOOK_MAX_AGE]
    quoted = offers.reset_index().merge(fresh, on="entity")
    # The cast is for the archive's empty read, whose columns carry no type.
    priced = quoted[np.isclose(quoted["line"].astype(float), quoted["offered"])]
    weight = book_consensus.quote_weights(priced["book"], priced["p_over"], market, table)
    at_line = (
        priced.assign(weight=weight, weighted=weight * priced["p_over"])
        .groupby("index")
        .agg(
            weight=("weight", "sum"),
            weighted=("weighted", "sum"),
            over=("p_over", "mean"),
            count=("book", "size"),
            newest=("observed_at", "max"),
        )
        .reindex(offers.index)
    )
    count = at_line["count"].fillna(0).astype(int)
    return pd.DataFrame(
        {
            "Book Over": at_line["weighted"] / at_line["weight"],
            "Book Mean Over": at_line["over"],
            "Book Count": count,
            "Book Observed At": pd.to_datetime(at_line["newest"]),
            "Book Class": np.select(
                [count > 0, offers.index.isin(quoted["index"])], ["A", "B"], "C"
            ),
        }
    )


def stamp(
    offers: pd.DataFrame, archive, scored_at: pd.Timestamp, *, at: pd.Timestamp | None = None
) -> pd.DataFrame:
    """``COLS`` for one scoring run's offers, read off each slate's ladder.

    Args:
        offers: ``League``, ``Market`` (the archive's name for it), ``Date``, ``Player``,
            ``Line`` and ``Bet``.
        archive: A loaded ``Archive``.
        scored_at: The run's stamp, which a quote's age is measured from.
        at: The newest quote stamp the run could read, for a run replayed later; None reads
            up to the scoring time.

    Returns:
        ``COLS`` on ``offers``' index, ``Book Prob`` and ``Book Mean`` on the side ``Bet`` names.
    """
    at = scored_at if at is None else min(scored_at, at)
    game = offers.reindex(columns=["Game Window"])["Game Window"].notna()
    if game.any():
        pieces = [_game_prices(offers[game], archive, scored_at, at)]
        if (~game).any():
            pieces.append(stamp(offers[~game], archive, scored_at, at=at))
        return pd.concat(pieces).reindex(offers.index)
    tables = book_consensus.tables()
    slates = []
    for (league, market, day), slate in offers.groupby(["League", "Market", "Date"]):
        rungs = archive.get_ladder_rungs(
            league,
            market,
            day,
            sorted(slate["Player"].unique()),
            exclude_books=DFS_PLATFORM_BOOKS,
            at=at,
        )
        inputs = book_inputs(
            rungs,
            slate["Player"].to_numpy(),
            slate["Line"].to_numpy(),
            scored_at,
            market,
            tables[league],
        )
        slates.append(inputs.set_axis(slate.index))
    books = concat_rows(slates).reindex(offers.index)
    over = offers["Bet"].eq("Over")
    books["Book Prob"] = books["Book Over"].where(over, 1 - books["Book Over"])
    books["Book Mean"] = books["Book Mean Over"].where(over, 1 - books["Book Mean Over"])
    return books[COLS]


def _game_prices(
    offers: pd.DataFrame, archive, scored_at: pd.Timestamp, at: pd.Timestamp
) -> pd.DataFrame:
    """Sportsbook consensus at the exact event, line, and pregame time."""
    tables = book_consensus.tables()
    stamps = []
    for key, rows in offers.groupby(_BOOK_KEYS):
        rungs = archive.get_game_rungs(*key, at=at)
        league, market = key[:2]
        stamps.append(
            book_inputs(
                rungs, rows["Team"], rows["Line"].to_numpy(float), scored_at, market, tables[league]
            ).set_axis(rows.index)
        )
    if not stamps:
        return pd.DataFrame(index=offers.index, columns=COLS)
    return (
        pd.concat(stamps)
        .rename(columns={"Book Over": "Book Prob", "Book Mean Over": "Book Mean"})
        .reindex(index=offers.index, columns=COLS)
    )
