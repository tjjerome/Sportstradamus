"""The EV stamp on scored records: the books' price at each offer's own line, the fit's EV, then
the one curve of each player-market that reprices its offers."""

import copy
import logging
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from sportstradamus import simulation
from sportstradamus.blend import ev_stamp, fit_curve, live_fit
from sportstradamus.blend.ev_stamp import EV_STAMP_COLS, price_curves, stamp_records
from sportstradamus.consensus import book_stamp
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.history_schema import HISTORY_COLS
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.prediction import persist, scoring
from sportstradamus.prediction.correlation import find_correlation
from tests.golden.test_correlation_helpers import (
    _WNBA_TOKENS,
    _stats_for,
    _stub_corr_sources,
    _wnba_offers,
)

pytestmark = pytest.mark.usefixtures("blank_consensus")

SCORED_AT = pd.Timestamp("2026-11-20 23:50:00")
DAY = "2026-11-20"


@pytest.fixture(autouse=True)
def fit_path(tmp_path, monkeypatch):
    """Where the stamp looks for the nightly fit table: absent until a test writes one."""
    path = tmp_path / "live_fit.parquet"
    monkeypatch.setattr(ev_stamp, "LIVE_FIT_PATH", path)
    return path


def _rungs(rows):
    """Ladder rungs from ``(entity, book, line, p_over, minutes old at SCORED_AT)``."""
    frame = pd.DataFrame(rows, columns=["entity", "book", "line", "p_over", "minutes_old"])
    frame["observed_at"] = SCORED_AT - pd.to_timedelta(frame.pop("minutes_old"), unit="min")
    return frame


class _Ladder:
    """Stands in for ``Archive.get_ladder_rungs``: each slate's rungs, and the slates read."""

    def __init__(self, slates):
        self.slates, self.reads = slates, []

    def get_ladder_rungs(self, league, market, date, entities, *, exclude_books=(), at=None):
        self.reads.append((league, market, date))
        rungs = self.slates.get((league, market, date), _rungs([]))
        return rungs[rungs["entity"].isin(entities)]


def _record(
    player,
    bet,
    *,
    market="Shots",
    line=2.5,
    boost_over=UNDERDOG_BOOST_BASELINE,
    boost_under=UNDERDOG_BOOST_BASELINE,
    win_prob=0.6,
) -> dict:
    """A scored NHL record under Underdog's market label, an even pick unless a payout is given.

    Its model projects the line, and no book's distribution rides with it.
    """
    payout = boost_over if bet == "Over" else boost_under
    return dict.fromkeys(SCORED_RECORD_COLS) | {
        "League": "NHL",
        "Market Level": "player",
        "Date": DAY,
        "Player": player,
        "Market": market,
        "Line": line,
        "Bet": bet,
        "Boost": payout,
        "Boost_Over": boost_over,
        "Boost_Under": boost_under,
        "Win Prob": win_prob,
        "Model EV": win_prob * payout,
        "Kelly": (win_prob * payout - 1) / (payout - 1),
        "Model Version": "v1",
        "Dist": "NegBin",
        "CV": 0.5,
        "Projection": line,
    }


def test_each_record_takes_the_books_price_of_its_own_offer_and_side():
    ladder = _Ladder(
        {
            ("NHL", "shots", DAY): _rungs(
                [
                    ("Ann", "dk", 2.5, 0.60, 10),
                    ("Ann", "fd", 2.5, 0.56, 12),
                    ("Bob", "dk", 3.5, 0.45, 20),
                ]
            ),
            ("NHL", "saves", DAY): _rungs([("Cy", "dk", 27.5, 0.30, 5)]),
        }
    )
    # Listed apart from slate order: a stamp laid on slate by slate would land on other records.
    records = [
        _record("Cy", "Under", market="Saves", line=27.5),
        _record("Ann", "Over"),
        _record("Dee", "Over"),
        _record("Ann", "Under"),
        _record("Bob", "Over"),
    ]

    stamp_records(records, "Underdog", SCORED_AT, ladder, {})

    stamped = pd.DataFrame(records)
    # Every book weighs alike here, so the consensus is the plain mean that rides beside it.
    for column in ("Book Prob", "Book Mean"):
        assert stamped[column].tolist() == pytest.approx(
            [0.70, 0.58, np.nan, 0.42, np.nan], nan_ok=True
        )
    assert stamped["Book Count"].tolist() == [1, 2, 0, 2, 0]
    assert stamped["Book Class"].tolist() == ["A", "A", "C", "A", "B"]
    newest = SCORED_AT - pd.to_timedelta([5, 10, 10], unit="min")
    assert stamped["Book Observed At"].dropna().tolist() == newest.tolist()
    assert stamped["Book Observed At"].isna().tolist() == [False, False, True, False, True]
    # The records hold plain values, so the frame history is cut from types them as the stamp did.
    assert stamped[["Book Count", "Book Observed At"]].dtypes.astype(str).tolist() == [
        "int64",
        "datetime64[ns]",
    ]


# A label on each platform that the NHL's archive files under another name: Underdog's Assists
# is AST on the board and assists in the archive. Neither is a label on the other platform.
_NHL_LABELS = pytest.mark.parametrize(
    ("platform", "label", "archive_name"),
    [("Underdog", "Assists", "assists"), ("Sleeper", "blocked_shots", "blocked")],
)


@_NHL_LABELS
def test_the_archive_is_read_under_its_own_name_for_the_market(platform, label, archive_name):
    ladder = _Ladder({("NHL", archive_name, DAY): _rungs([("Ann", "dk", 2.5, 0.60, 10)])})
    records = [_record("Ann", "Over", market=label)]

    stamp_records(records, platform, SCORED_AT, ladder, {})

    assert ladder.reads == [("NHL", archive_name, DAY)]
    assert records[0]["Book Class"] == "A"


def test_a_quotes_age_is_measured_from_the_runs_stamp():
    # SCORED_AT is long past: aged against the clock, the fresh quote would be stale too.
    cut = book_stamp.BOOK_MAX_AGE / pd.Timedelta(minutes=1)
    ladder = _Ladder(
        {
            ("NHL", "shots", DAY): _rungs(
                [("Ann", "dk", 2.5, 0.60, cut - 1), ("Bob", "dk", 2.5, 0.60, cut + 1)]
            )
        }
    )
    records = [_record("Ann", "Over"), _record("Bob", "Over")]

    stamp_records(records, "Underdog", SCORED_AT, ladder, {})

    assert [record["Book Class"] for record in records] == ["A", "C"]


def test_before_the_first_fit_table_an_offer_prices_at_the_apps_fair_price():
    records = [_record("Ann", "Over"), _record("Bob", "Under", boost_over=1.5, boost_under=2.4)]

    stamp_records(records, "Underdog", SCORED_AT, _Ladder({}), {})

    even, modified = records
    assert even["Fit Prob"] == pytest.approx(0.5)
    assert even["Fit Prob Low"] == pytest.approx(0.5)
    assert even["EV"] == pytest.approx(0.5 * UNDERDOG_BOOST_BASELINE)
    # The cut removed from the posted pair, on the Under the record took.
    fair_under = (1 / 2.4) / (1 / 1.5 + 1 / 2.4)
    assert modified["Fit Prob"] == pytest.approx(fair_under)
    assert modified["EV"] == pytest.approx(fair_under * 2.4)
    assert even["EV"] < 1 and modified["EV"] < 1


def test_the_fit_values_are_the_nightly_tables_price_of_each_stamped_offer(fit_path):
    # One fitted stratum, NHL even picks a book prices at the line: w_book and w_model.
    fitted = dict.fromkeys(live_fit.FIT_COLS, np.nan) | {
        "league": "NHL",
        "kind": "underdog_even",
        "book_class": "A",
        "w_book": 0.9,
        "w_model": 0.2,
        "cov": (0.01 * np.eye(2)).ravel().tolist(),
    }
    pd.DataFrame([fitted]).to_parquet(fit_path)
    ladder = _Ladder({("NHL", "shots", DAY): _rungs([("Ann", "dk", 2.5, 0.60, 10)])})
    records = [
        _record("Ann", "Over", win_prob=0.62),
        _record("Ann", "Under", win_prob=0.57),
        _record("Dee", "Over", win_prob=0.55),
    ]

    stamp_records(records, "Underdog", SCORED_AT, ladder, {})

    offers = pd.DataFrame(
        {
            "League": "NHL",
            "Platform": "Underdog",
            "Market Level": "player",
            "Payout Over": UNDERDOG_BOOST_BASELINE,
            "Payout Under": UNDERDOG_BOOST_BASELINE,
            "Bet": ["Over", "Under", "Over"],
            "Win Prob": [0.62, 0.57, 0.55],
            "Book Prob": [0.60, 0.40, np.nan],
            "Sim Prob": np.nan,
            "Model Version": "v1",
            "Book Class": ["A", "A", "C"],
        }
    )
    priced = live_fit.score(offers, pd.read_parquet(fit_path))
    pd.testing.assert_frame_equal(pd.DataFrame(records)[priced.columns], priced)
    # The table holds a stratum for the two legs a book prices, and moves only those.
    assert np.isclose(priced["Fit Prob"], 0.5).tolist() == [False, False, True]


def test_an_offer_is_priced_in_its_own_platforms_stratum_of_the_table(fit_path):
    # One fitted stratum, Sleeper picks no book quotes: a weight on the model and nothing else.
    w_model = 0.5
    fitted = dict.fromkeys(live_fit.FIT_COLS, np.nan) | {
        "league": "NHL",
        "kind": "sleeper",
        "book_class": "C",
        "w_model": w_model,
        "cov": [0.01],
    }
    pd.DataFrame([fitted]).to_parquet(fit_path)
    on_sleeper = [_record("Ann", "Over", market="blocked_shots", win_prob=0.62)]
    on_underdog = [_record("Ann", "Over", win_prob=0.62)]

    stamp_records(on_sleeper, "Sleeper", SCORED_AT, _Ladder({}), {})
    stamp_records(on_underdog, "Underdog", SCORED_AT, _Ladder({}), {})

    # An even pick's fair logit is zero, so the fitted chance is the model's term alone.
    assert on_sleeper[0]["Fit Prob"] == pytest.approx(expit(w_model * logit(0.62)))
    assert on_underdog[0]["Fit Prob"] == pytest.approx(0.5)


def test_every_record_carries_the_simulations_price_nan_in_a_league_it_does_not_simulate():
    records = [_record("Ann", "Over"), _record("Bob", "Under")]

    stamp_records(records, "Underdog", SCORED_AT, _Ladder({}), {})

    assert np.isnan([record["Sim Prob"] for record in records]).all()
    # It rides to the board snapshot and to history with the rest of the stamp.
    assert "Sim Prob" in EV_STAMP_COLS
    assert "Sim Prob" in HISTORY_COLS


def test_the_fit_weighs_the_simulations_price_of_each_record(fit_path, monkeypatch):
    # One fitted stratum, NHL even picks no book quotes: a weight on the simulation alone.
    fitted = dict.fromkeys(live_fit.FIT_COLS, np.nan) | {
        "league": "NHL",
        "kind": "underdog_even",
        "book_class": "C",
        "level": "player",
        "w_sim": 1.0,
        "cov": [0.0],
    }
    pd.DataFrame([fitted]).to_parquet(fit_path)
    runs = []

    def simulate(offers, scored_at, stats, archive):
        runs.append((offers["Market"].tolist(), scored_at, stats, archive))
        return pd.DataFrame({"Sim Prob": 0.62, "Sim Mean": 2.9}, index=offers.index)

    monkeypatch.setattr(simulation, "stamp", simulate)
    records = [_record("Ann", "Over"), _record("Bob", "Under")]
    ladder, stats = _Ladder({}), {"NHL": object()}

    stamp_records(records, "Underdog", SCORED_AT, ladder, stats)

    # The simulation reads each market under the gamelog's name, not the platform's label.
    assert runs == [(["shots", "shots"], SCORED_AT, stats, ladder)]
    assert [(record["Sim Prob"], record["Sim Mean"]) for record in records] == [(0.62, 2.9)] * 2
    # An even pick's fair logit is zero, so at a weight of one the fitted chance is the
    # simulation's, on whichever side the record took.
    assert [record["Fit Prob"] for record in records] == pytest.approx([0.62, 0.62])


def test_a_record_with_one_side_posted_gets_its_book_stamp_and_a_price():
    ladder = _Ladder({("NHL", "shots", DAY): _rungs([("Ann", "dk", 2.5, 0.60, 10)])})
    records = [_record("Ann", "Over", boost_under=0.0), _record("Bob", "Under", boost_under=0.0)]

    stamp_records(records, "Underdog", SCORED_AT, ladder, {})

    posted, unposted = records
    assert (posted["Book Class"], posted["Book Count"]) == ("A", 1)
    assert posted["Book Prob"] == pytest.approx(0.60)
    # No two-sided offer sits beside it, so before a fit the lone side returns 1 / (1 + the
    # app's stored overround).
    assert posted["EV"] == pytest.approx(1 / (1 + live_fit.LONE_SIDE_OVERROUND["Underdog"]))
    assert posted["Fit Prob"] == pytest.approx(posted["EV"] / UNDERDOG_BOOST_BASELINE)
    # The model took the side the app does not post: nothing to price.
    assert np.isnan([unposted["Fit Prob"], unposted["Fit Prob Low"], unposted["EV"]]).all()
    assert not unposted["Pick"]


@pytest.mark.parametrize("players", [[], ["Ann"]], ids=["alone", "beside_a_players_line"])
def test_a_team_line_is_stamped_with_no_curve_and_costs_a_players_curve_nothing(players, caplog):
    # A level no model scores: its records carry none of the columns a curve is drawn from.
    team_line = {
        "League": "NHL",
        "Market Level": "team",
        "Date": DAY,
        "Team": "EDM",
        "Player": "EDM",
        "Market": "Goals",
        "Line": 3.5,
        "Boost_Over": UNDERDOG_BOOST_BASELINE,
        "Boost_Under": UNDERDOG_BOOST_BASELINE,
        "Win Prob": np.nan,
        "Model Version": np.nan,
    }
    records = [team_line | {"Bet": "Over"}, team_line | {"Bet": "Under"}]
    records += [_record(player, "Over") for player in players]

    with caplog.at_level(logging.ERROR, logger="log"):
        stamp_records(records, "Underdog", SCORED_AT, _Ladder({}), {})
        price_curves({"Underdog": records}, SCORED_AT)

    assert not caplog.records
    stamped = pd.DataFrame(records)
    assert stamped.loc[:1, fit_curve.COLS].isna().all(axis=None)
    assert stamped.loc[2:, fit_curve.COLS].notna().all(axis=None)
    # The rest of the stamp prices a team line as it does a player's: here at the app's price.
    assert stamped.loc[:1, "Fit Prob"].tolist() == pytest.approx([0.5, 0.5])


def test_the_stamp_adds_its_columns_and_changes_no_key_a_record_already_had():
    ladder = _Ladder({("NHL", "shots", DAY): _rungs([("Ann", "dk", 2.5, 0.60, 10)])})
    records = [_record("Ann", "Over"), _record("Bob", "Under", boost_over=1.5, boost_under=2.4)]
    before = [dict(record) for record in records]

    stamp_records(records, "Underdog", SCORED_AT, ladder, {})
    price_curves({"Underdog": records}, SCORED_AT)

    for record, was in zip(records, before, strict=True):
        assert list(record) == [*was, *EV_STAMP_COLS]
        assert {key: record[key] for key in was} == was


def test_stamp_records_prices_each_offer_alone_and_leaves_its_curve_blank(fit_path):
    _model_led_fit(fit_path)
    records = [_record("Ann", "Over", win_prob=0.62), _record("Ann", "Under", win_prob=0.4)]

    stamp_records(records, "Underdog", SCORED_AT, _Ladder({}), {})

    stamped = pd.DataFrame(records)
    # The offer's own fitted chance, twice: the control the scoreboard reads beside the price
    # its player-market's curve gives it once price_curves has drawn one.
    assert stamped["Offer Fit Prob"].tolist() == stamped["Fit Prob"].tolist()
    assert stamped["Fit Prob"].tolist() == pytest.approx([0.62, 0.4])
    assert stamped[["Fit Mean", "Fit Median"]].isna().all(axis=None)
    # The model earned the stratum's only weight, so it has the whole of each pool.
    shares = stamped[["Model Share", "Book Share", "Sim Share"]].to_numpy()
    np.testing.assert_array_equal(shares, [[1.0, 0.0, 0.0]] * 2)


def test_price_curves_reprices_each_offer_off_its_player_markets_one_curve(fit_path):
    fitted = dict.fromkeys(live_fit.FIT_COLS, np.nan) | {
        "league": "NHL",
        "kind": "underdog_even",
        "book_class": "C",
        "w_model": 1.0,
        "cov": [0.04],
    }
    pd.DataFrame([fitted]).to_parquet(fit_path)
    teams = {"Ann": {"Team": "EDM"}, "Bob": {"Team": "CGY"}}
    underdog = [
        _record("Ann", "Over", win_prob=0.51) | teams["Ann"],
        _record("Ann", "Under", win_prob=0.49) | teams["Ann"],
        _record("Bob", "Over", win_prob=0.55) | teams["Bob"],
    ]
    # Sleeper's payouts price Ann's Over at the same line well under Underdog's model.
    on_sleeper = {"market": "shots", "boost_over": 2.1, "boost_under": 1.6}
    sleeper = [_record("Ann", "Over", **on_sleeper) | teams["Ann"]]
    stamp_records(underdog, "Underdog", SCORED_AT, _Ladder({}), {})
    stamp_records(sleeper, "Sleeper", SCORED_AT, _Ladder({}), {})
    before = pd.concat(
        [
            pd.DataFrame(underdog).assign(Platform="Underdog"),
            pd.DataFrame(sleeper).assign(Platform="Sleeper"),
        ],
        ignore_index=True,
    )

    price_curves({"Underdog": underdog, "Sleeper": sleeper}, SCORED_AT)

    after = pd.DataFrame([*underdog, *sleeper])
    ann = fit_curve.curve(before.loc[[0, 1, 3]], None)
    bob = fit_curve.curve(before.loc[[2]], None)
    # One line on two apps: the curve reads the mean of the two offers' chances of the Over.
    fair_over = (1 / 2.1) / (1 / 2.1 + 1 / 1.6)
    assert ann.win(2.5, "Over") == pytest.approx((0.51 + fair_over) / 2, abs=1e-9)
    curves = [ann, ann, bob, ann]
    reads = [
        curve.win(line, bet)
        for curve, line, bet in zip(curves, after["Line"], after["Bet"], strict=True)
    ]
    assert after["Fit Prob"].tolist() == pytest.approx(reads, abs=1e-12)
    assert after["Offer Fit Prob"].tolist() == before["Fit Prob"].tolist()
    # The lower bound keeps its log-odds gap to the price; EV is the price times the payout.
    np.testing.assert_allclose(
        logit(after["Fit Prob Low"]) - logit(after["Fit Prob"]),
        logit(before["Fit Prob Low"]) - logit(before["Fit Prob"]),
        atol=1e-12,
    )
    payouts = [UNDERDOG_BOOST_BASELINE] * 3 + [2.1]
    np.testing.assert_allclose(after["EV"], after["Fit Prob"] * payouts, rtol=1e-12)
    for column, read in (("Fit Mean", "mean"), ("Fit Median", "median")):
        assert after[column].tolist() == [getattr(curve, read) for curve in curves]
    # The curve favours Ann's Under on Underdog, so her pick moves to it.
    assert before["Pick"].tolist() == [True, False, True, True]
    assert after["Pick"].tolist() == [False, True, True, True]


def test_the_board_snapshot_keeps_the_stamp():
    ladder = _Ladder({("NHL", "shots", DAY): _rungs([("Ann", "dk", 2.5, 0.60, 10)])})
    records = [_record("Ann", "Over"), _record("Dee", "Under", win_prob=0.55)]
    stamp_records(records, "Underdog", SCORED_AT, ladder, {})
    scored = pd.DataFrame(records)

    snapshot = persist._normalize_offers(scored)

    assert snapshot["Player"].tolist() == ["Ann", "Dee"]
    pd.testing.assert_frame_equal(snapshot[EV_STAMP_COLS], scored[EV_STAMP_COLS])


def test_the_board_snapshot_lists_priced_legs_by_ev_then_the_rest_by_model_ev():
    """The fitted number orders the snapshot; the model's claim orders only the legs the
    fit did not price, after them."""
    scored = pd.DataFrame(
        {
            "Player": ["Ann", "Bob", "Cy", "Dee"],
            "EV": [0.90, np.nan, 0.95, np.nan],
            "Model EV": [1.40, 1.10, 0.80, 1.30],
        }
    )

    snapshot = persist._normalize_offers(scored)

    assert snapshot["Player"].tolist() == ["Cy", "Ann", "Dee", "Bob"]


@_NHL_LABELS
def test_process_offers_hands_back_its_records_stamped(monkeypatch, platform, label, archive_name):
    ladder = _Ladder({("NHL", archive_name, DAY): _rungs([("Ann", "dk", 2.5, 0.60, 10)])})
    monkeypatch.setattr(scoring, "archive", ladder)
    scored = [_record("Ann", "Under", market=label)]
    monkeypatch.setattr(scoring, "score_league", lambda *league_pass: scored)

    offer = {"Market Level": "player"}
    (record,) = scoring.process_offers({"NHL": {label: [offer]}}, platform, {}, scored_at=SCORED_AT)

    assert list(record)[-len(EV_STAMP_COLS) :] == EV_STAMP_COLS
    # The run's own stamp aged the quote, and the platform named the market.
    assert (record["Book Class"], record["Book Prob"]) == ("A", pytest.approx(0.40))


def test_process_offers_refuses_a_call_without_the_runs_stamp():
    # No default: a caller that left it out would age every quote against some other clock.
    with pytest.raises(TypeError, match="scored_at"):
        scoring.process_offers({}, "Underdog", {})


def test_process_offers_leaves_a_platform_with_no_records_alone(monkeypatch):
    ladder = _Ladder({})
    monkeypatch.setattr(scoring, "archive", ladder)

    records = scoring.process_offers({}, "Underdog", {}, scored_at=SCORED_AT)
    offers, parlays = find_correlation(records, {}, "Underdog")

    assert ladder.reads == []
    assert records == []
    assert offers.empty and parlays.empty
    # The search's empty frame still names the stamp's columns, as it does every scored record's.
    assert set(EV_STAMP_COLS) <= set(offers.columns)


def _stub_scoring(monkeypatch, scored: dict[str, list[dict]]) -> list[tuple]:
    """Stand in for ``process_offers``, which hands back each platform's records in ``scored``,
    and ``price_curves``; return both stand-ins' calls, in order."""
    calls = []

    def process_offers(offer_dict, book, stats, *, scored_at):
        calls.append(("scored", book, offer_dict, stats, scored_at))
        return scored[book]

    def price_curves(records_by_platform, scored_at):
        calls.append(("curves", dict(records_by_platform), scored_at))

    monkeypatch.setattr(scoring, "process_offers", process_offers)
    monkeypatch.setattr(scoring, "price_curves", price_curves)
    return calls


def test_score_platforms_prices_every_platforms_records_in_one_call_under_the_runs_stamp(
    monkeypatch,
):
    scored = {"Underdog": [_record("Ann", "Over")], "Sleeper": [_record("Bob", "Under")]}
    calls = _stub_scoring(monkeypatch, scored)
    offer = {"Market Level": "player"}
    underdog, sleeper = {"NHL": {"Shots": [offer]}}, {"NHL": {"shots": [offer]}}
    stats = {"NHL": object()}

    records, failed = scoring.score_platforms(
        {"Underdog": lambda: underdog, "Sleeper": lambda: sleeper}, stats, scored_at=SCORED_AT
    )

    assert failed == []
    assert records == scored
    assert calls == [
        ("scored", "Underdog", underdog, stats, SCORED_AT),
        ("scored", "Sleeper", sleeper, stats, SCORED_AT),
        ("curves", scored, SCORED_AT),
    ]


def test_score_platforms_leaves_out_a_platform_that_fails_and_prices_the_rest(monkeypatch, caplog):
    scored = {"Sleeper": [_record("Bob", "Under")]}
    calls = _stub_scoring(monkeypatch, scored)
    stalled = TimeoutError("Underdog feed stalled")

    def stalled_feed():
        raise stalled

    with caplog.at_level(logging.ERROR, logger="log"):
        records, failed = scoring.score_platforms(
            {"Underdog": stalled_feed, "Sleeper": dict}, {}, scored_at=SCORED_AT
        )

    assert failed == ["Underdog"]
    assert records == scored
    assert calls == [("scored", "Sleeper", {}, {}, SCORED_AT), ("curves", scored, SCORED_AT)]
    (logged,) = caplog.records
    assert "Underdog" in logged.getMessage()
    assert logged.exc_info[1] is stalled


def test_score_platforms_keeps_every_offers_own_price_when_the_curves_fail(monkeypatch, caplog):
    scored = {"Underdog": [_record("Ann", "Over")], "Sleeper": [_record("Bob", "Under")]}
    as_scored = copy.deepcopy(scored)
    _stub_scoring(monkeypatch, scored)
    no_curve = RuntimeError("no curve")

    def broken(records_by_platform, scored_at):
        raise no_curve

    monkeypatch.setattr(scoring, "price_curves", broken)

    with caplog.at_level(logging.ERROR, logger="log"):
        records, failed = scoring.score_platforms(
            {"Underdog": dict, "Sleeper": dict}, {}, scored_at=SCORED_AT
        )

    assert failed == ["fit curves"]
    assert records == as_scored
    (logged,) = caplog.records
    assert logged.exc_info[1] is no_curve


def test_find_correlation_carries_the_stamp_and_builds_entries_from_it(monkeypatch):
    _stub_corr_sources(monkeypatch, dict.fromkeys(permutations(_WNBA_TOKENS, 2), 0.2))
    even_pick = {
        "Market Level": "player",
        "Boost_Over": UNDERDOG_BOOST_BASELINE,
        "Boost_Under": UNDERDOG_BOOST_BASELINE,
        "Model Version": "v1",
        "Dist": "NegBin",
        "CV": 0.5,
    }
    # Records as scoring hands them over, each model projecting its own line.
    records = [
        dict.fromkeys(SCORED_RECORD_COLS) | leg | even_pick | {"Projection": leg["Line"]}
        for leg in _wnba_offers()
    ]
    ladder = _Ladder(
        {("WNBA", "PTS", "2026-05-08"): _rungs([("Aja Wilson", "dk", 22.5, 0.60, 10)])}
    )
    stamp_records(records, "Underdog", SCORED_AT, ladder, {})
    stats = {
        "WNBA": _stats_for("WNBA", [leg["Player"] for leg in records], "MIN short", "USG_PCT short")
    }

    def search(slate):
        return find_correlation(slate, stats, "Underdog", contest_variant="power")

    offers, parlays = search(records)

    by_player = offers.set_index("Player")
    assert by_player["Book Class"].to_dict() == {
        "Aja Wilson": "A",
        **dict.fromkeys(set(by_player.index) - {"Aja Wilson"}, "C"),
    }
    assert by_player.at["Aja Wilson", "Book Observed At"] == SCORED_AT - pd.Timedelta(minutes=10)
    assert offers[["Fit Prob", "Fit Prob Low", "EV"]].notna().all(axis=None)
    assert len(offers) == len(records)
    # No fit table yet, so each even pick prices at the app's fair half: every leg sits under
    # break-even, and the game still builds its entries.
    assert offers["EV"].max() < 1
    assert not parlays.empty
    for leg in parlays["legs"].iloc[0]:
        stamped = by_player.loc[leg["player"]]
        assert (leg["fit_prob"], leg["ev"], leg["pick"]) == (
            stamped["Fit Prob"],
            stamped["EV"],
            stamped["Pick"],
        )

    # The search reads the fitted number. The legs pay and correlate alike, so the best
    # two-leg entry is each team's leg the fit likes most: turn the fitted chances around
    # and it is two other players. By the model's chances it would be Wilson and Jones both times.
    def best_pair(fit_probs):
        refit = [
            record | {"Fit Prob": fit_prob, "EV": fit_prob * record["Boost"]}
            for record, fit_prob in zip(records, fit_probs, strict=True)
        ]
        pairs = search(refit)[1].query("`Bet Size` == 2")
        return {leg["player"] for leg in pairs.loc[pairs["EV"].idxmax(), "legs"]}

    rising = np.linspace(0.45, 0.55, len(records))
    assert best_pair(rising) == {"Kelsey Plum", "Jonquel Jones"}
    assert best_pair(rising[::-1]) == {"Aja Wilson", "Sabrina Ionescu"}

    # A slate the fit did not price keeps its place on the board and builds no entry.
    unpriced = [record | dict.fromkeys(live_fit.SCORE_COLS, np.nan) for record in records]
    bare_offers, bare_parlays = search(unpriced)
    assert len(bare_offers) == len(records)
    assert bare_parlays.empty


def _model_led_fit(fit_path, league: str = "NHL") -> None:
    """A fit table whose one stratum prices a league's even pick no book quotes at the model's chance."""
    fitted = dict.fromkeys(live_fit.FIT_COLS, np.nan) | {
        "league": league,
        "kind": "underdog_even",
        "book_class": "C",
        "w_model": 1.0,
        "cov": [0.0],
    }
    pd.DataFrame([fitted]).to_parquet(fit_path)


def _ranked(count: int, teams: int = 12) -> list[dict]:
    """``count`` even picks on one slate of ``teams`` teams, each its own player, highest EV first."""
    return [
        _record(f"P{rank}", "Over", win_prob=0.61 - rank / 100) | {"Team": f"T{rank % teams}"}
        for rank in range(count)
    ]


def _picks(records: list[dict]) -> list[bool]:
    stamp_records(records, "Underdog", SCORED_AT, _Ladder({}), {})
    return [record["Pick"] for record in records]


def test_a_slates_picks_are_its_players_with_the_highest_ev_ten_at_most(fit_path):
    _model_led_fit(fit_path)
    # Lowest first: a rule that took the first ten records would keep the wrong players.
    records = _ranked(12)[::-1]

    assert live_fit.PICKS_PER_SLATE == 10
    assert _picks(records) == [False, False] + [True] * 10
    # Plain flags, so the frame history is cut from types the column as a flag.
    assert pd.DataFrame(records)["Pick"].dtype == bool


def test_a_slate_of_fewer_than_ten_teams_has_one_place_a_team(fit_path):
    _model_led_fit(fit_path)
    # One game: two places, taken by the highest EV wherever it sits, here both on one team.
    one_game = _ranked(6, teams=2)
    one_game[1]["Team"] = "T0"

    assert _picks(one_game) == [True, True, False, False, False, False]


def test_a_combo_adds_its_players_teams_to_the_slate_and_no_team_of_its_own(fit_path):
    _model_led_fit(fit_path)
    records = [*_ranked(4, teams=2), _record("P0 + P1", "Over", win_prob=0.4) | {"Team": "T0/T1"}]

    assert _picks(records) == [True, True, False, False, False]


def test_a_player_holds_one_pick_at_the_offer_with_the_highest_ev(fit_path):
    _model_led_fit(fit_path)
    ann = {"Team": "T0"}
    records = [
        _record("Ann", "Over", line=2.5, win_prob=0.70) | ann,
        _record("Ann", "Over", line=3.5, win_prob=0.72) | ann,
        *_ranked(10),
    ]

    picks = _picks(records)

    assert picks[:2] == [False, True]
    # Ann holds one of the ten places, not two: nine of the others follow her.
    assert picks[2:] == [True] * 9 + [False]


def test_each_game_date_league_and_pick_kind_ranks_its_own_picks(fit_path):
    _model_led_fit(fit_path)
    # Each stands alone on its slate at a lower EV than the eleventh even pick, which is cut.
    alone = [
        _record("modified", "Under", boost_over=1.4, boost_under=2.2) | {"Team": "T0"},
        _record("next day", "Over", win_prob=0.45) | {"Team": "T0", "Date": "2026-11-21"},
        _record("other league", "Over") | {"Team": "T0", "League": "NBA"},
    ]
    records = [*_ranked(11), *alone]

    assert _picks(records) == [True] * 10 + [False] + [True] * 3
    assert max(record["EV"] for record in records[11:]) < records[10]["EV"]


def test_an_offer_the_fit_does_not_price_is_no_pick_on_a_slate_with_places_to_spare(fit_path):
    _model_led_fit(fit_path)
    unpriced = _record("side not posted", "Under", win_prob=0.9, boost_under=0.0) | {"Team": "T0"}

    assert _picks([unpriced, *_ranked(3)]) == [False, True, True, True]
