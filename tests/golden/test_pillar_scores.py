"""The pillar scorecard: each pillar read against what happened and against the app's price."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.blend import pillar_scores

_DEFAULTS = {
    "League": "NBA",
    "Market": "PTS",
    "Date": "2026-11-01",
    "Platform": "Underdog",
    "Market Level": "player",
    "Book Class": "A",
    # An even pick: the app's fair price of either side is one half.
    "Payout Over": 1.83,
    "Payout Under": 1.83,
    "Bet": "Over",
    "Result": "Over",
    "Line": 20.5,
    "Actual": 25.0,
    "Model Version": "v1",
    **dict.fromkeys([column for pair in pillar_scores.PILLARS.values() for column in pair], np.nan),
}


def _settled(**columns) -> pd.DataFrame:
    """Settled posted sides: ``columns`` as lists, every other column at its default."""
    frame = pd.DataFrame(_DEFAULTS | columns)
    return frame.assign(Hit=frame["Bet"].eq(frame["Result"]))


def _board() -> pd.DataFrame:
    """Five sides over two leagues and two game dates, the app's price one half on each.

    NBA's fantasy points are one archive market under Underdog's label and Sleeper's. The
    third side is a withheld cell's, its model number the books'; the simulation did not
    price the fourth.
    """
    return _settled(
        League=["NBA", "NBA", "NBA", "NHL", "NHL"],
        Date=["2026-11-01", "2026-11-02", "2026-11-02", "2026-11-01", "2026-11-02"],
        Platform=["Underdog", "Sleeper", "Underdog", "Underdog", "Underdog"],
        Market=["fantasy points underdog", "fantasy points prizepicks", "PTS", "shots", "shots"],
        Bet=["Over", "Under", "Over", "Under", "Over"],
        Result=["Over", "Over", "Under", "Under", "Over"],
        Line=[30.5, 40.5, 20.5, 2.5, 3.5],
        Actual=[36.0, 44.0, 18.0, 1.0, 5.0],
        **{
            "Model Version": ["v1", "v1", "book_fallback", "v1", "v1"],
            "Book Prob": [0.8, 0.4, 0.65, 0.55, 0.5],
            "Win Prob": [0.9, 0.55, 0.65, 0.65, 0.8],
            "Sim Prob": [0.75, 0.25, 0.35, np.nan, 0.9],
            "Fit Prob": [0.85, 0.45, 0.55, 0.62, 0.75],
            "Market Projection": [33.0, 42.0, 21.0, 2.4, 3.6],
            "Projection": [34.0, 39.0, 21.0, 2.2, 3.8],
            "Sim Mean": [35.0, 43.0, 19.0, np.nan, 4.0],
            "Fit Mean": [34.5, 41.0, 20.0, 2.3, 3.9],
        },
    )


def _cell(table, pillar, metric, *, league="all", market="all", rows="priced") -> pd.Series:
    cell = table[
        (table["league"] == league)
        & (table["market"] == market)
        & (table["pillar"] == pillar)
        & (table["rows"] == rows)
        & (table["metric"] == metric)
    ]
    assert len(cell) == 1
    return cell.iloc[0]


def test_a_pillar_right_where_the_app_is_wrong_beats_it_on_brier_and_log_loss():
    # The app prices the Over at .4 (2.4 against 1.6) and the Over hits: the books lean to it
    # on both sides' rows, the model away from it.
    settled = _settled(
        Bet=["Over", "Under"],
        **{
            "Payout Over": 2.4,
            "Payout Under": 1.6,
            "Book Prob": [0.7, 0.3],
            "Win Prob": [0.2, 0.8],
        },
    )

    table = pillar_scores.scores(settled, np.random.default_rng(0))

    assert table.columns.tolist() == pillar_scores.SCORE_COLS
    books = _cell(table, "Books", "brier")
    assert (books["score"], books["app_score"]) == pytest.approx((0.09, 0.36))
    assert books["estimate"] == pytest.approx(0.27)
    assert _cell(table, "Books", "log_loss")["estimate"] == pytest.approx(np.log(0.7 / 0.4))
    assert _cell(table, "Model", "brier")["estimate"] == pytest.approx(0.36 - 0.64)
    assert _cell(table, "Model", "log_loss")["estimate"] == pytest.approx(-np.log(2))


def test_each_pillar_is_read_on_the_rows_it_priced():
    table = pillar_scores.scores(_board(), np.random.default_rng(0))

    brier = table[(table["metric"] == "brier") & (table["rows"] == "priced")]
    by_pillar = brier.set_index(["league", "pillar"])
    # The model's number on the withheld cell's side is the books', so the model is read on
    # served sides alone; the simulation did not price NHL's Under.
    assert by_pillar["n_legs"].to_dict() == {
        ("NBA", "Books"): 3,
        ("NBA", "Model"): 2,
        ("NBA", "Simulation"): 3,
        ("NBA", "Fit"): 3,
        ("NHL", "Books"): 2,
        ("NHL", "Model"): 2,
        ("NHL", "Simulation"): 1,
        ("NHL", "Fit"): 2,
        ("all", "Books"): 5,
        ("all", "Model"): 4,
        ("all", "Simulation"): 4,
        ("all", "Fit"): 5,
    }
    assert by_pillar.at[("NBA", "Model"), "coverage"] == pytest.approx(2 / 3)
    assert by_pillar.at[("NHL", "Simulation"), "coverage"] == pytest.approx(0.5)
    assert by_pillar.at[("all", "Model"), "coverage"] == pytest.approx(0.8)
    assert by_pillar.at[("all", "Model"), "n_dates"] == 2
    assert by_pillar.at[("NHL", "Simulation"), "n_dates"] == 1
    assert set(brier["market"]) == {"all"}


def test_common_rows_are_the_served_rows_every_pillar_priced():
    table = pillar_scores.scores(_board(), np.random.default_rng(0))

    common = table[(table["rows"] == "common") & (table["metric"] == "brier")]
    # NBA's withheld side and NHL's unsimulated one are out: sides 1, 2 and 5 are left.
    assert common.set_index(["league", "pillar"])["n_legs"].to_dict() == {
        (league, pillar): n_legs
        for league, n_legs in (("NBA", 2), ("NHL", 1), ("all", 3))
        for pillar in pillar_scores.PILLARS
    }
    pooled = common[common["league"] == "all"].set_index("pillar")
    assert pooled["coverage"].tolist() == pytest.approx([0.6] * 4)
    # The mean of .25, .25 and .1 squared.
    assert pooled.at["Simulation", "score"] == pytest.approx(0.045)


def test_brier_log_loss_and_bias_read_each_pillar_beside_the_apps_price():
    table = pillar_scores.scores(_board(), np.random.default_rng(0))

    books = _cell(table, "Books", "brier")
    # The mean of .2, .4, .65, .45 and .5 squared, beside the app's .25 on every side.
    assert (books["score"], books["app_score"]) == pytest.approx((0.215, 0.25))
    assert books["estimate"] == pytest.approx(0.035)
    model = _cell(table, "Model", "brier")
    # The mean of .1, .55, .35 and .2 squared: the withheld side is not the model's.
    assert (model["score"], model["estimate"]) == pytest.approx((0.11875, 0.13125))
    assert _cell(table, "Fit", "log_loss")["app_score"] == pytest.approx(np.log(2))
    bias = _cell(table, "Books", "bias")
    # Mean chance .58 beside the app's .5; chance less hit: (-.2 + .4 + .65 - .45 - .5) / 5.
    assert (bias["score"], bias["app_score"]) == pytest.approx((0.58, 0.5))
    assert bias["estimate"] == pytest.approx(-0.02)


def test_bounds_resample_whole_game_dates():
    table = pillar_scores.scores(_board(), np.random.default_rng(0))

    books = _cell(table, "Books", "brier", league="NBA")
    # Each side's app Brier less the books': .21 on the first date, .09 and -.1725 on the
    # second. Drawn whole, two dates give three means: .21, .0425 and -.04125.
    assert books["estimate"] == pytest.approx(0.0425)
    assert (books["lo"], books["hi"]) == pytest.approx((-0.04125, 0.21))


def test_a_side_without_the_apps_price_is_left_out_of_the_comparisons_with_it():
    # Scored before the payouts were recorded: the app's price cannot be read.
    board = _board()
    board.loc[0, ["Payout Over", "Payout Under"]] = np.nan

    table = pillar_scores.scores(board, np.random.default_rng(0))

    for metric in ("brier", "log_loss", "bias"):
        assert _cell(table, "Books", metric)["n_legs"] == 4, metric
    assert _cell(table, "Books", "mean_error")["n_legs"] == 5


def test_mean_error_reads_each_archive_market_against_the_line():
    table = pillar_scores.scores(_board(), np.random.default_rng(0))

    error = table[(table["metric"] == "mean_error") & (table["rows"] == "priced")]
    assert set(error.loc[error["league"] == "NBA", "market"]) == {
        "fantasy points prizepicks",
        "PTS",
        "all",
    }
    assert set(error.loc[error["league"] == "all", "market"]) == {"all"}
    books = _cell(table, "Books", "mean_error", league="NBA", market="fantasy points prizepicks")
    # |33 - 36| and |42 - 44| beside the lines' |30.5 - 36| and |40.5 - 44|.
    assert (books["n_legs"], books["n_dates"], books["coverage"]) == (2, 2, 1.0)
    assert (books["score"], books["app_score"]) == pytest.approx((2.5, 4.5))
    assert books["estimate"] == pytest.approx(-2.5)
    # NBA's only PTS side is the withheld cell's: no model cell, never a blank one.
    nba_pts = error[(error["league"] == "NBA") & (error["market"] == "PTS")]
    assert set(nba_pts["pillar"]) == {"Books", "Simulation", "Fit"}
    model = _cell(table, "Model", "mean_error")
    # Errors 2, 5, 1.2 and 1.2 beside the lines' 5.5, 3.5, 1.5 and 1.5; signed -2, -5, 1.2, -1.2.
    assert (model["n_legs"], model["coverage"]) == (4, pytest.approx(0.8))
    assert (model["score"], model["app_score"]) == pytest.approx((2.35, 3.0))
    assert model["estimate"] == pytest.approx(-1.75)


def test_a_frame_from_before_the_new_means_reads_those_pillars_chances_alone():
    board = _board().drop(columns=["Sim Mean", "Fit Mean"])

    table = pillar_scores.scores(board, np.random.default_rng(0))

    assert set(table.loc[table["metric"] == "mean_error", "pillar"]) == {"Books", "Model"}
    assert set(table.loc[table["metric"] == "brier", "pillar"]) == set(pillar_scores.PILLARS)


def test_a_sure_price_that_missed_costs_a_bounded_log_loss():
    # The simulation called the Under certain; the Over hit.
    settled = _settled(Bet=["Under"], **{"Sim Prob": 1.0})

    table = pillar_scores.scores(settled, np.random.default_rng(0))

    assert _cell(table, "Simulation", "log_loss")["score"] == pytest.approx(np.log(1000))


def test_calibration_bins_each_pillars_priced_rows():
    board = _board()
    board.loc[4, "Sim Prob"] = 1.0

    table = pillar_scores.calibration(board)

    assert table.columns.tolist() == pillar_scores.CALIBRATION_COLS
    books = table[(table["league"] == "all") & (table["pillar"] == "Books")]
    # Chances .8, .4, .65, .55 and .5; the sides they named hit, missed, missed, hit, hit.
    assert books["bin_lo"].tolist() == pytest.approx([0.4, 0.5, 0.6, 0.8])
    assert books["bin_hi"].tolist() == pytest.approx([0.5, 0.6, 0.7, 0.9])
    assert books["n_legs"].tolist() == [1, 2, 1, 1]
    assert books["said"].tolist() == pytest.approx([0.4, 0.525, 0.65, 0.8])
    assert books["hit"].tolist() == pytest.approx([0.0, 1.0, 0.0, 1.0])
    model = table[(table["league"] == "all") & (table["pillar"] == "Model")]
    # The withheld side's .65 that missed is the books' number, not the model's.
    sixties = model[np.isclose(model["bin_lo"], 0.6)]
    assert (sixties["n_legs"].tolist(), sixties["hit"].tolist()) == ([1], [1.0])
    top = table[(table["league"] == "all") & (table["pillar"] == "Simulation")].iloc[-1]
    assert (top["bin_lo"], top["bin_hi"], top["said"]) == pytest.approx((0.9, 1.0, 1.0))
    nhl = table[(table["league"] == "NHL") & (table["pillar"] == "Books")]
    assert (nhl["n_legs"].tolist(), nhl["said"].tolist()) == ([2], [pytest.approx(0.525)])


def test_empty_input_comes_back_empty_with_the_columns():
    empty = _board().iloc[:0]

    table = pillar_scores.scores(empty, np.random.default_rng(0))
    bins = pillar_scores.calibration(empty)

    assert table.empty
    assert table.columns.tolist() == pillar_scores.SCORE_COLS
    assert bins.empty
    assert bins.columns.tolist() == pillar_scores.CALIBRATION_COLS
