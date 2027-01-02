"""The sportsbooks' price at an offer's line: read from the ladder, stamped per run."""

import warnings

import numpy as np
import pandas as pd
import pytest

from sportstradamus.consensus import book_consensus, book_stamp
from sportstradamus.helpers.training_quotes import DFS_PLATFORM_BOOKS
from tests.conftest import BLANK_CONSENSUS as BLANK

pytestmark = pytest.mark.usefixtures("blank_consensus")

SCORED_AT = pd.Timestamp("2026-11-20 23:50:00")
# DraftKings' two-sided quote on shots weighs e times another book's: its own .6, the market's .4.
WEIGHTED = {
    "book": {"dk": [0.6, 0.0], "other": [0.0, 0.0]},
    "market": {"shots": {"dk": 0.4, "other": 0.0}},
}
# What that table makes of DraftKings at .60 beside one other book at .50.
WEIGHTED_PRICE = (np.e * 0.60 + 0.50) / (np.e + 1)


def _rungs(rows):
    frame = pd.DataFrame(rows, columns=["entity", "book", "line", "p_over", "minutes_old"])
    frame["observed_at"] = SCORED_AT - pd.to_timedelta(frame.pop("minutes_old"), unit="min")
    return frame


def _book_inputs(rows, players, lines, table=BLANK):
    return book_stamp.book_inputs(
        _rungs(rows), players, np.array(lines, dtype=float), SCORED_AT, "shots", table
    )


class _Ladder:
    """Stands in for ``Archive.get_ladder_rungs``: each slate's rungs, and the reads made."""

    def __init__(self, slates):
        self.slates, self.reads = slates, []

    def get_ladder_rungs(self, league, market, date, entities, *, exclude_books=(), at=None):
        self.reads.append(
            {"slate": (league, market, date), "exclude_books": set(exclude_books), "at": at}
        )
        rungs = self.slates.get((league, market, date), _rungs([]))
        return rungs[rungs["entity"].isin(entities)]


def _offers(rows, index=None):
    return pd.DataFrame(
        rows, columns=["League", "Market", "Date", "Player", "Line", "Bet"], index=index
    )


def test_book_inputs_pool_the_books_at_the_offered_line():
    inputs = _book_inputs(
        [
            ("Ann", "dk", 24.5, 0.50, 10),
            ("Ann", "fd", 24.5, 0.56, 12),
            ("Ann", "fd", 25.5, 0.40, 12),
        ],
        ["Ann"],
        [24.5],
    )

    assert inputs["Book Over"].iat[0] == pytest.approx(0.53)
    assert inputs["Book Mean Over"].iat[0] == pytest.approx(0.53)
    assert inputs["Book Count"].iat[0] == 2
    assert inputs["Book Observed At"].iat[0] == SCORED_AT - pd.Timedelta(minutes=10)
    assert inputs["Book Class"].iat[0] == "A"


def test_book_inputs_class_b_for_another_line_and_c_for_no_quote():
    inputs = _book_inputs(
        [("Ann", "dk", 25.5, 0.40, 10), ("Bob", "dk", 24.5, 0.50, 10)],
        ["Ann", "Cal", "Bob"],
        [24.5, 24.5, 24.5],
    )

    assert inputs["Book Class"].tolist() == ["B", "C", "A"]
    assert inputs.index.tolist() == [0, 1, 2]
    assert np.isnan(inputs["Book Over"].iat[0])
    assert np.isnan(inputs["Book Mean Over"].iat[0])
    assert inputs["Book Count"].iat[0] == 0
    assert pd.isna(inputs["Book Observed At"].iat[0])

    # Archive.get_ladder_rungs answers a date it cannot parse with an untyped empty frame.
    empty = pd.DataFrame(columns=["entity", "book", "line", "p_over", "observed_at"])
    inputs = book_stamp.book_inputs(empty, ["Ann"], np.array([24.5]), SCORED_AT, "shots", BLANK)

    assert inputs["Book Class"].tolist() == ["C"]
    assert inputs["Book Count"].tolist() == [0]
    assert inputs["Book Observed At"].isna().all()


def test_book_inputs_read_no_poll_older_than_the_bound():
    bound = book_stamp.BOOK_MAX_AGE / pd.Timedelta(minutes=1)
    inputs = _book_inputs(
        [
            ("Ann", "dk", 24.5, 0.50, bound),
            ("Bob", "dk", 24.5, 0.50, bound + 1),
            ("Cal", "dk", 25.5, 0.40, bound),
            ("Dee", "dk", 25.5, 0.40, bound + 1),
        ],
        ["Ann", "Bob", "Cal", "Dee"],
        [24.5, 24.5, 24.5, 24.5],
    )

    # A poll past the bound is no quote, at the offered line or at another.
    assert inputs["Book Class"].tolist() == ["A", "C", "B", "C"]
    assert inputs["Book Count"].tolist() == [1, 0, 0, 0]
    assert inputs["Book Over"].iat[0] == pytest.approx(0.50)
    assert inputs["Book Over"].iloc[1:].isna().all()


def test_book_inputs_read_only_the_books_of_a_props_newest_poll():
    # A book missing from a prop's newest poll no longer posts it. FanDuel left Ann's prop;
    # Bob's line was priced only before his newest poll, which prices another.
    inputs = _book_inputs(
        [
            ("Ann", "dk", 24.5, 0.50, 10),
            ("Ann", "fd", 24.5, 0.60, 200),
            ("Bob", "dk", 24.5, 0.50, 200),
            ("Bob", "fd", 25.5, 0.40, 10),
        ],
        ["Ann", "Bob"],
        [24.5, 24.5],
    )

    assert inputs["Book Count"].tolist() == [1, 0]
    assert inputs["Book Over"].iat[0] == pytest.approx(0.50)
    assert inputs["Book Class"].tolist() == ["A", "B"]


def test_stamp_prices_the_side_each_offer_took():
    ladder = _Ladder(
        {
            ("NHL", "shots", "2026-11-20"): _rungs(
                [("Ann", "dk", 2.5, 0.60, 10), ("Bob", "dk", 3.5, 0.45, 20)]
            )
        }
    )
    offers = _offers(
        [
            ("NHL", "shots", "2026-11-20", "Ann", 2.5, "Over"),
            ("NHL", "shots", "2026-11-20", "Ann", 2.5, "Under"),
            ("NHL", "shots", "2026-11-20", "Bob", 2.5, "Over"),
            ("NHL", "shots", "2026-11-20", "Cy", 2.5, "Under"),
        ],
        index=[7, 3, 9, 1],
    )

    stamp = book_stamp.stamp(offers, ladder, SCORED_AT)

    assert stamp.columns.tolist() == book_stamp.COLS
    assert stamp.index.tolist() == [7, 3, 9, 1]
    assert stamp["Book Prob"].tolist() == pytest.approx([0.60, 0.40, np.nan, np.nan], nan_ok=True)
    assert stamp["Book Mean"].tolist() == pytest.approx([0.60, 0.40, np.nan, np.nan], nan_ok=True)
    assert stamp["Book Count"].tolist() == [1, 1, 0, 0]
    assert stamp["Book Class"].tolist() == ["A", "A", "B", "C"]
    assert stamp["Book Observed At"].tolist()[:2] == [SCORED_AT - pd.Timedelta(minutes=10)] * 2
    assert stamp["Book Observed At"].isna().tolist() == [False, False, True, True]


def test_a_slate_no_book_quotes_never_changes_the_stamp_s_types():
    """The archive stamps its polls in microseconds; a slate with no ladder has only blanks.
    Stacked, the stamp keeps the quoted slate's types, and pandas has nothing to warn about."""
    quoted = _rungs([("Ann", "dk", 2.5, 0.60, 10)])
    quoted["observed_at"] = quoted["observed_at"].astype("datetime64[us]")
    ladder = _Ladder({("NHL", "shots", "2026-11-20"): quoted})
    offers = _offers(
        [
            ("NHL", "shots", "2026-11-20", "Ann", 2.5, "Over"),
            ("NHL", "shots", "2026-11-21", "Bob", 2.5, "Over"),
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stamp = book_stamp.stamp(offers, ladder, SCORED_AT)

    assert stamp.dtypes.astype(str).to_dict() == {
        "Book Prob": "float64",
        "Book Mean": "float64",
        "Book Count": "int64",
        "Book Class": "object",
        "Book Observed At": "datetime64[us]",
    }
    assert stamp["Book Observed At"].tolist() == [SCORED_AT - pd.Timedelta(minutes=10), pd.NaT]


def test_stamp_prices_each_league_with_its_own_table(monkeypatch):
    monkeypatch.setattr(book_consensus, "tables", lambda: {"NHL": WEIGHTED, "NBA": BLANK})
    ladder = _Ladder(
        {
            ("NHL", "shots", "2026-11-20"): _rungs(
                [("Ann", "dk", 2.5, 0.60, 10), ("Ann", "fd", 2.5, 0.50, 10)]
            ),
            ("NBA", "PTS", "2026-11-20"): _rungs(
                [("Bob", "dk", 2.5, 0.60, 10), ("Bob", "fd", 2.5, 0.50, 10)]
            ),
        }
    )
    offers = _offers(
        [
            ("NHL", "shots", "2026-11-20", "Ann", 2.5, "Over"),
            ("NHL", "shots", "2026-11-20", "Ann", 2.5, "Under"),
            ("NBA", "PTS", "2026-11-20", "Bob", 2.5, "Over"),
        ]
    )

    stamp = book_stamp.stamp(offers, ladder, SCORED_AT)

    assert stamp["Book Prob"].tolist() == pytest.approx([WEIGHTED_PRICE, 1 - WEIGHTED_PRICE, 0.55])
    assert stamp["Book Mean"].tolist() == pytest.approx([0.55, 0.45, 0.55])


def test_stamp_reads_each_slate_once_from_the_sportsbooks_alone():
    # The same player and line on two slates: a read that pooled them would price both alike.
    ladder = _Ladder(
        {
            ("NHL", "shots", "2026-11-20"): _rungs([("Ann", "dk", 2.5, 0.60, 10)]),
            ("NHL", "shots", "2026-11-21"): _rungs([("Ann", "dk", 2.5, 0.30, 10)]),
            ("NHL", "saves", "2026-11-20"): _rungs([("Ann", "dk", 2.5, 0.70, 10)]),
        }
    )
    offers = _offers(
        [
            ("NHL", "shots", "2026-11-21", "Ann", 2.5, "Over"),
            ("NHL", "saves", "2026-11-20", "Ann", 2.5, "Over"),
            ("NHL", "shots", "2026-11-20", "Ann", 2.5, "Over"),
            ("NHL", "shots", "2026-11-20", "Bob", 2.5, "Over"),
        ]
    )
    cut = SCORED_AT - pd.Timedelta(seconds=60)

    stamp = book_stamp.stamp(offers, ladder, SCORED_AT, at=cut)

    assert stamp["Book Prob"].tolist() == pytest.approx([0.30, 0.70, 0.60, np.nan], nan_ok=True)
    assert sorted(read["slate"] for read in ladder.reads) == sorted(ladder.slates)
    assert all(read["exclude_books"] == set(DFS_PLATFORM_BOOKS) for read in ladder.reads)
    assert all(read["at"] == cut for read in ladder.reads)
