"""The flat history parquet store: what a run writes, keeps and grades.

One row per prediction and book offer survives a parquet round trip, older files read
through the same fill and heal when written back. A row whose game starts inside the
betting margin of the run's publish, or has started, is never stored and leaves the last
in-time row alone. The decision-time and EV-stamp columns upsert over older rows.
``analysis.resolve_history`` grades as the per-row lookup it replaced did. The nightly
calibration WARN fires on the 2026-08 WNBA PRA book-consensus poisoning signature
(predicted over rate 0.743 vs empirical 0.640 over 3292 settled offers).
"""

from __future__ import annotations

import logging
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import nightly
from sportstradamus.analysis import resolve_history
from sportstradamus.blend.ev_stamp import EV_STAMP_COLS
from sportstradamus.helpers import io
from sportstradamus.history_schema import DECISION_COLS, HISTORY_COLS
from sportstradamus.nightly import warn_calibration_divergence
from sportstradamus.prediction.cli import recordable_rows, upserted_history

# The columns a file written before them reads as NaN, in the order the read adds them.
_FILLED = [
    "Sim Prob",
    "Sim Mean",
    "Offer Fit Prob",
    "Model Share",
    "Book Share",
    "Sim Share",
    "Fit Mean",
    "Fit Median",
    "Fit Prob",
    "Fit Prob Low",
    "EV",
    "Pick",
    "Board Bet",
]


def _patch_path(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "HISTORY_PATH", tmp_path / "history.parquet")


def _flat_history():
    return pd.DataFrame(
        [
            {
                "Player": "Player A",
                "League": "NBA",
                "Team": "BOS",
                "Date": "2026-05-04",
                "Market": "points",
                "Projection": 24.5,
                "Dist": "SkewNormal",
                "Line": 24.5,
                "Boost": 1.0,
                "Platform": "Underdog",
                "Bet": "Over",
                "Win Prob": 0.58,
                "Market Prob": 0.52,
                "Close Market Prob": np.nan,
                "Market CLV": np.nan,
                "Model CLV": np.nan,
                "Alt Line": False,
                "Payout Over": 1.78,
                "Payout Under": 1.78,
                "Actual": np.nan,
            },
            {
                "Player": "Player A",
                "League": "NBA",
                "Team": "BOS",
                "Date": "2026-05-04",
                "Market": "points",
                "Projection": 24.5,
                "Dist": "SkewNormal",
                "Line": 26.5,
                "Boost": 1.0,
                "Platform": "Sleeper",
                "Bet": "Under",
                "Win Prob": 0.55,
                "Market Prob": 0.50,
                "Close Market Prob": 0.60,
                "Market CLV": 0.10,
                "Model CLV": 0.05,
                "Alt Line": True,
                "Payout Over": 1.85,
                "Payout Under": 1.9,
                "Actual": 22.0,
            },
        ]
    )


def test_write_then_read_preserves_flat_shape_and_values(tmp_path, monkeypatch):
    _patch_path(tmp_path, monkeypatch)
    original = _flat_history()
    io.write_history(original)
    back = io.read_history()

    assert len(back) == len(original) == 2
    assert "Offers" not in back.columns
    # The read adds the columns this file predates, after the ones it holds.
    assert list(back.columns) == [*original.columns, "Market Level", *_FILLED]
    assert back.loc[0, "Line"] == 24.5
    assert back.loc[0, "Platform"] == "Underdog"
    assert np.isnan(back.loc[0, "Close Market Prob"])
    assert back.loc[1, "Line"] == 26.5
    assert back.loc[1, "Close Market Prob"] == 0.60
    assert bool(back.loc[1, "Alt Line"]) is True
    assert back.loc[0, "Payout Over"] == 1.78
    assert back.loc[1, "Payout Under"] == 1.9


def test_a_history_stored_before_the_level_reads_its_rows_as_players(tmp_path, monkeypatch):
    _patch_path(tmp_path, monkeypatch)
    io.write_history(_flat_history())

    back = io.read_history()

    assert back["Market Level"].tolist() == ["player", "player"]
    # Nor did a run simulate a row of it, draw its fit distribution or keep the offer fit's own
    # chance beside the curve's.
    unstamped = back[_FILLED]
    assert unstamped.isna().all(axis=None)
    assert (unstamped.dtypes == np.float64).all()


def test_the_ev_stamp_columns_keep_their_types(tmp_path, monkeypatch):
    """As one run writes them: a leg a sportsbook prices beside one none quotes."""
    _patch_path(tmp_path, monkeypatch)
    stamp = pd.DataFrame(
        {
            "Book Prob": [0.56, np.nan],
            "Book Mean": [0.57, np.nan],
            "Book Count": [2, 0],
            "Book Class": ["A", "C"],
            "Book Observed At": [pd.Timestamp("2026-05-04T17:45:00"), pd.NaT],
            "Sim Prob": [np.nan, np.nan],
            "Sim Mean": [np.nan, np.nan],
            "Offer Fit Prob": [0.52, 0.5],
            "Fit Prob": [0.53, 0.5],
            "Fit Prob Low": [0.5, 0.5],
            "EV": [0.97, 0.89],
            "Model Share": [0.35, 1.0],
            "Book Share": [0.65, 0.0],
            "Sim Share": [0.0, 0.0],
            "Fit Mean": [25.1, 24.2],
            "Fit Median": [24.9, 24.1],
            "Pick": [True, False],
        }
    )
    io.write_history(_flat_history().join(stamp))

    back = io.read_history()

    # Dtypes too: whole-number counts stay integers and a missing quote time stays NaT.
    pd.testing.assert_frame_equal(back[EV_STAMP_COLS], stamp)


PUBLISHED = pd.Timestamp("2026-11-24T00:46:00")


_KICKOFF = "2026-11-24T01:10:00Z"


_STARTED = "2026-11-24T00:10:00Z"


def _ticked_row(player: str, team: str, platform: str, commence, **extra) -> dict:
    return {
        "Player": player,
        "League": "NBA",
        "Date": "2026-11-23",
        "Market": "points",
        "Team": team,
        "Line": 24.5,
        "Platform": platform,
        "Commence": commence,
        "Win Prob": 0.6,
        "Close Market Prob": np.nan,
        "First Scored At": pd.NaT,
    } | extra


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=list(_ticked_row("", "", "", "")))


def test_a_row_whose_game_has_started_is_not_recorded():
    # The started game sits between two live ones, so a filter that reads position
    # instead of each row's own kickoff keeps the wrong rows.
    scored = pd.DataFrame(
        [
            _ticked_row("A", "BOS", "Underdog", _KICKOFF),
            _ticked_row("B", "LAL", "Underdog", _STARTED),
            _ticked_row("C", "MIA", "Underdog", _KICKOFF),
        ]
    )

    assert recordable_rows(_empty(), scored, PUBLISHED)["Player"].tolist() == ["A", "C"]


def test_a_late_rescore_leaves_the_stored_row_of_the_last_run_in_time():
    in_time = pd.Timestamp("2026-11-23T23:46:00")
    stored = pd.DataFrame(
        [_ticked_row("B", "LAL", "Underdog", _STARTED, **{"First Scored At": in_time})]
    )
    rescored = pd.DataFrame([_ticked_row("B", "LAL", "Underdog", _STARTED, **{"Win Prob": 0.9})])

    history = upserted_history(stored, recordable_rows(stored, rescored, PUBLISHED))

    assert history[["Win Prob", "First Scored At"]].to_dict("records") == [
        {"Win Prob": 0.6, "First Scored At": in_time}
    ]


def test_a_row_with_no_start_time_borrows_its_teams_from_a_stored_row():
    """Sleeper posts no start time, and Underdog drops a game's offers once it locks: on
    the late run the only row that still knows the kickoff is one stored earlier."""
    stored = pd.DataFrame([_ticked_row("B", "LAL", "Underdog", _STARTED)])
    scored = pd.DataFrame(
        [
            _ticked_row("D", "LAL", "Sleeper", ""),
            _ticked_row("A", "BOS", "Sleeper", ""),
            _ticked_row("E", "BOS", "Underdog", _KICKOFF),
        ]
    )

    assert recordable_rows(stored, scored, PUBLISHED)["Player"].tolist() == ["A", "E"]


def _decision_row(line: float, platform: str, **extra) -> dict:
    base = dict.fromkeys(HISTORY_COLS, np.nan)
    base.update(
        {
            "Player": "Player A",
            "League": "NBA",
            "Date": "2026-10-04",
            "Market": "points",
            "Line": line,
            "Platform": platform,
            "Bet": "Over",
            "Win Prob": 0.6,
            "Market Prob": 0.55,
            "Boost": 1.0,
        }
    )
    base.update(extra)
    return base


def test_upsert_over_pre_schema_rows_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "HISTORY_PATH", tmp_path / "history.parquet")
    old = pd.DataFrame([_decision_row(24.5, "Underdog")]).drop(columns=DECISION_COLS)
    stamp = pd.Timestamp("2026-10-04T18:30:00")
    new = pd.DataFrame(
        [
            _decision_row(
                24.5,
                "Sleeper",
                **{
                    "Scored At": stamp,
                    "First Scored At": stamp,
                    "Quote Source": "book_direct",
                    "Quote Books": 3.0,
                    "Quote Observed At": stamp,
                    "Model Weight": 0.4,
                    "Market Prob Implied": False,
                },
            )
        ]
    )
    io.write_history(upserted_history(old, new))
    back = io.read_history().set_index("Platform")

    # concat appends the columns the older rows lacked; readers go by name, not order. A file
    # written before Sim Prob reads it as a column of NaN.
    assert set(back.columns) == (set(HISTORY_COLS) | {"Sim Prob"}) - {"Platform"}
    assert back.loc["Sleeper", "Quote Source"] == "book_direct"
    assert back.loc["Sleeper", "Scored At"] == stamp
    assert back.loc["Sleeper", "First Scored At"] == stamp
    # A flag beside the older rows' NaN survives the parquet write as a flag.
    np.testing.assert_equal(back.loc["Sleeper", "Market Prob Implied"], False)
    assert pd.isna(back.loc["Underdog", "Quote Source"])
    assert pd.isna(back.loc["Underdog", "Scored At"])
    assert pd.isna(back.loc["Underdog", "First Scored At"])
    assert pd.isna(back.loc["Underdog", "Market Prob Implied"])
    assert np.isnan(back.loc["Underdog", "Model Weight"])


_STAMP = {
    "Book Prob": 0.56,
    "Book Mean": 0.57,
    "Book Count": 2,
    "Book Class": "A",
    "Book Observed At": pd.Timestamp("2026-10-04T18:20:00"),
    "Sim Prob": 0.54,
    "Sim Mean": 23.9,
    "Offer Fit Prob": 0.52,
    "Fit Prob": 0.53,
    "Fit Prob Low": 0.5,
    "EV": 0.97,
    "Model Share": 0.3,
    "Book Share": 0.5,
    "Sim Share": 0.2,
    "Fit Mean": 24.8,
    "Fit Median": 24.6,
    "Pick": True,
}


def test_a_history_stored_before_the_ev_stamp_takes_stamped_rows(tmp_path, monkeypatch):
    """The first run after the stamp ships: stored rows hold every column but the stamp's."""
    monkeypatch.setattr(io, "HISTORY_PATH", tmp_path / "history.parquet")
    stored = pd.DataFrame([_decision_row(24.5, "Underdog"), _decision_row(25.5, "Underdog")]).drop(
        columns=EV_STAMP_COLS
    )
    unquoted = _STAMP | {
        "Book Prob": np.nan,
        "Book Mean": np.nan,
        "Book Count": 0,
        "Book Class": "C",
        "Book Observed At": pd.NaT,
    }
    # A re-score of a stored key, and a key new this run that no sportsbook quotes.
    scored = pd.DataFrame(
        [_decision_row(24.5, "Underdog", **_STAMP), _decision_row(23.5, "Underdog", **unquoted)]
    )

    io.write_history(upserted_history(stored, scored))
    back = io.read_history().set_index("Line")[EV_STAMP_COLS]

    assert back.loc[24.5].to_dict() == _STAMP
    assert back.loc[23.5, ["Book Count", "Book Class", "EV"]].tolist() == [0, "C", 0.97]
    assert back.loc[23.5, ["Book Prob", "Book Mean", "Book Observed At"]].isna().all()
    # The stored key this run did not re-score reads unstamped.
    assert back.loc[25.5].isna().all()
    assert back["Book Observed At"].dtype == "datetime64[ns]"


_FIRST = pd.Timestamp("2026-10-03T13:50:00")


_RUN = pd.Timestamp("2026-10-04T18:50:00")


def test_a_rescore_keeps_the_stamp_its_key_was_first_stored_with():
    stored = pd.DataFrame(
        [
            # reflect closed this one, so the dedup keeps it over its re-score.
            _decision_row(
                26.5, "Underdog", **{"Close Market Prob": 0.52, "First Scored At": _FIRST}
            ),
            _decision_row(24.5, "Underdog", **{"First Scored At": _FIRST}),
            # Stored before the column existed.
            _decision_row(25.5, "Underdog"),
        ]
    )
    # Listed apart from the stored order, with a new rung among the re-scores.
    rescored = pd.DataFrame(
        [
            _decision_row(line, "Underdog", **{"Win Prob": 0.7, "First Scored At": _RUN})
            for line in (25.5, 23.5, 24.5, 26.5)
        ]
    )

    upserted = upserted_history(stored, rescored).set_index("Line")

    assert sorted(upserted.index) == [23.5, 24.5, 25.5, 26.5]
    # The re-scored row is the one kept, under the stamp its key was stored with.
    assert upserted.loc[24.5, ["Win Prob", "First Scored At"]].tolist() == [0.7, _FIRST]
    assert upserted.loc[26.5, ["Close Market Prob", "First Scored At"]].tolist() == [0.52, _FIRST]
    assert upserted.at[25.5, "Win Prob"] == 0.7
    assert pd.isna(upserted.at[25.5, "First Scored At"])
    assert upserted.at[23.5, "First Scored At"] == _RUN


_LS = {"date": "gameDate", "player": "playerName", "team": "team"}


_TODAY = date.today().isoformat()


def _stats() -> dict:
    # Ace's doubleheader rows are apart and the index is not positional, so a lookup that
    # took the last game, or read labels as positions, would grade differently.
    gamelog = pd.DataFrame(
        {
            "gameDate": [
                "2025-06-01",
                "2025-06-01",
                "2025-06-01",
                "2025-06-01",
                "2025-06-02",
                "2025-06-02",
                "2025-06-02",
                _TODAY,
            ],
            "playerName": ["Ace", "Bo", "Cy", "Ace", "Ace", "Dee", "Dee", "Bo"],
            "team": ["NYY", "BOS", "BOS", "NYY", "NYY", "TOR", "TOR", "BOS"],
            "hits": [2.0, 3.0, np.nan, 1.0, 4.0, 1.0, np.nan, 5.0],
        },
        index=[40, 7, 22, 3, 15, 31, 9, 50],
    )
    return {"MLB": SimpleNamespace(gamelog=gamelog, log_strings=_LS)}


# (League, Player, Market, Date, Actual already held) -> the Actual grading leaves.
_CASES = [
    ("MLB", "Ace", "hits", "2025-06-01", np.nan, 2.0),  # doubleheader: first game
    ("MLB", "Bo", "hits", "2025-06-01", np.nan, 3.0),
    ("MLB", "Cy", "hits", "2025-06-01", np.nan, np.nan),  # NaN value
    ("MLB", "Zed", "hits", "2025-06-01", np.nan, np.nan),  # no game that date
    ("MLB", "Ace + Bo", "hits", "2025-06-01", np.nan, 5.0),
    ("MLB", "Bo + Zed", "hits", "2025-06-01", np.nan, np.nan),  # combo lacks a player
    ("MLB", "Bo + Cy", "hits", "2025-06-01", np.nan, np.nan),  # combo with a NaN value
    ("MLB", "Bo", "steals", "2025-06-01", np.nan, np.nan),  # no gamelog column
    ("MLB", "Zed + Bo", "steals", "2025-06-01", np.nan, np.nan),
    ("MLB", "Dee", "hits", "2025-06-02", np.nan, np.nan),  # one of two rows NaN
    ("MLB", "Ace", "hits", "2025-06-02", np.nan, 4.0),
    ("MLB", "Bo", "hits", "2025-06-01", 9.0, 9.0),  # already graded
    ("NBA", "Bo", "hits", "2025-06-01", np.nan, np.nan),  # league not loaded
    ("MLB", "Bo", "hits", _TODAY, np.nan, np.nan),  # not yet past
    ("MLB", "Bo", "hits", "TBD", np.nan, np.nan),  # unparseable date
]


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        [case[:5] for case in _CASES],
        columns=["League", "Player", "Market", "Date", "Actual"],
        index=range(100, 100 + len(_CASES)),
    )


def _naive_value(gamelog, ls, player, market, day):
    rows = gamelog.loc[
        (gamelog[ls["player"]] == player) & (pd.to_datetime(gamelog[ls["date"]]).dt.date == day)
    ]
    if rows.empty or rows[market].isna().any():
        return None
    return rows.iloc[0][market]


def _naive_resolve(history, stats):
    """The per-row lookup: every pending row filters, and re-parses, its league's log."""
    out = history.copy()
    days = pd.to_datetime(out["Date"], errors="coerce").dt.date
    for i, row in out.loc[out["Actual"].isna() & (days < date.today())].iterrows():
        if row["League"] not in stats:
            continue
        stat_obj = stats[row["League"]]
        day = pd.to_datetime(row["Date"]).date()
        try:
            values = [
                _naive_value(stat_obj.gamelog, stat_obj.log_strings, name, row["Market"], day)
                for name in row["Player"].split(" + ")
            ]
        except KeyError:
            continue
        if None not in values:
            out.at[i, "Actual"] = sum(values)
    return out


def test_resolve_history_grades_as_the_per_row_lookup_did():
    expected = _naive_resolve(_history(), _stats())
    resolved = resolve_history(_history(), _stats())

    pd.testing.assert_series_equal(resolved["Actual"], expected["Actual"])
    pd.testing.assert_series_equal(
        resolved["Actual"],
        pd.Series([case[5] for case in _CASES], index=_history().index, name="Actual"),
    )


def _metric_row(league, market, *, n_settled, predicted, empirical, window_days=30):
    return {
        "league": league,
        "market": market,
        "window_days": window_days,
        "n_settled": n_settled,
        "predicted_over_rate": predicted,
        "empirical_over_rate": empirical,
    }


@pytest.fixture
def plain_logger(monkeypatch):
    # The structured logger disables propagation; swap in a plain stdlib
    # logger for the test so caplog can capture the WARN records.
    plain = logging.getLogger("nightly-cal-test")
    plain.setLevel(logging.WARNING)
    monkeypatch.setattr(nightly, "logger", plain)
    return plain


def test_warn_fires_only_on_divergent_30d_cell(caplog, plain_logger):
    metrics = pd.DataFrame(
        [
            _metric_row("WNBA", "PRA", n_settled=3292, predicted=0.743, empirical=0.640),
            _metric_row(
                "WNBA", "PRA", n_settled=700, predicted=0.743, empirical=0.640, window_days=7
            ),
            _metric_row("NBA", "PTS", n_settled=2000, predicted=0.520, empirical=0.500),
            _metric_row("NHL", "shots", n_settled=40, predicted=0.900, empirical=0.500),
        ]
    )
    with caplog.at_level(logging.WARNING, logger="nightly-cal-test"):
        warn_calibration_divergence(metrics)

    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1
    msg = warns[0].getMessage()
    assert "WNBA" in msg
    assert "PRA" in msg
    assert "predicted_over_rate=0.743" in msg
    assert "empirical_over_rate=0.640" in msg
    assert "n_settled=3292" in msg
