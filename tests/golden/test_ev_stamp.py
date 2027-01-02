"""The EV stamp on scored records: the books' price at each offer's own line, the fit's EV, then
the one curve of each player-market that reprices its offers."""

import logging
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

from sportstradamus import simulation
from sportstradamus.blend import ev_stamp, fit_curve, game_lines, live_fit
from sportstradamus.blend.ev_stamp import EV_STAMP_COLS, price_curves, stamp_records
from sportstradamus.books.game_quotes import game_offer
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION, HISTORY_COLS
from sportstradamus.model.game_line_model import ScoreDistribution
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.prediction import persist, scoring
from sportstradamus.prediction.correlation import select_bet_offers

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


def test_every_record_carries_the_simulations_price_nan_in_a_league_it_does_not_simulate():
    records = [_record("Ann", "Over"), _record("Bob", "Under")]

    stamp_records(records, "Underdog", SCORED_AT, _Ladder({}), {})

    assert np.isnan([record["Sim Prob"] for record in records]).all()
    # It rides to the board snapshot and to history with the rest of the stamp.
    assert "Sim Prob" in EV_STAMP_COLS
    assert "Sim Prob" in HISTORY_COLS


def test_a_two_sided_row_names_the_side_the_fit_prices_higher(fit_path):
    fitted = dict.fromkeys(live_fit.FIT_COLS, np.nan) | {
        "league": "NHL",
        "kind": "underdog_modified",
        "book_class": "C",
        "level": "player",
        "w_model": 1.0,
        "cov": [0.04],
    }
    pd.DataFrame([fitted]).to_parquet(fit_path)
    # The model reads each Over at 0.55, and the fit prices each offer at the model's chance.
    # Ann: the Under pays 2.3, so its 0.45 is worth more than the Over's 0.55 at 1.7. Bob: it
    # pays 2.0 and is worth less. Cy: the app sells no Under.
    records = [
        _record("Ann", "Over", boost_over=1.7, boost_under=2.3, win_prob=0.55) | {"Team": "EDM"},
        _record("Bob", "Over", boost_over=1.7, boost_under=2.0, win_prob=0.55) | {"Team": "CGY"},
        _record("Cy", "Over", boost_over=1.7, boost_under=0, win_prob=0.55) | {"Team": "VAN"},
    ]
    stamp_records(records, "Underdog", SCORED_AT, _Ladder({}), {})
    gap = logit(records[0]["Fit Prob Low"]) - logit(records[0]["Fit Prob"])

    price_curves({"Underdog": records}, SCORED_AT)

    ann, bob, cy = records
    assert (ann["Bet"], ann["Boost"]) == ("Under", 2.3)
    assert (ann["Win Prob"], ann["Offer Fit Prob"]) == pytest.approx((0.45, 0.45))
    assert ann["Model EV"] == pytest.approx(0.45 * 2.3)
    assert ann["Kelly"] == pytest.approx((0.45 * 2.3 - 1) / 1.3)
    # The curve's price of the Under, worth more than its price of the Over.
    assert ann["Fit Prob"] == pytest.approx(0.45, abs=0.02)
    assert ann["EV"] == pytest.approx(ann["Fit Prob"] * 2.3)
    assert ann["EV"] > (1 - ann["Fit Prob"]) * 1.7
    # The bound sits as far under the new side's price as it sat under the old one's.
    assert logit(ann["Fit Prob Low"]) - logit(ann["Fit Prob"]) == pytest.approx(gap)
    for record in (bob, cy):
        assert (record["Bet"], record["Boost"], record["Win Prob"]) == ("Over", 1.7, 0.55)
        assert record["Fit Prob"] == pytest.approx(0.55, abs=0.02)


def test_an_offer_held_off_the_board_is_priced_at_the_boards_margin():
    """A lone side's cut is its board's mean, so the same offer reads the same on it and off it."""

    def lone():
        return _record("Ann", "Over", boost_over=1.7, boost_under=0)

    board = [lone(), *(_record(name, "Over", boost_over=1.75, boost_under=1.9) for name in "BCD")]
    stamp_records(board, "Underdog", SCORED_AT, _Ladder({}), {})
    before = [dict(record) for record in board]

    gated = [lone()]
    stamp_records(gated, "Underdog", SCORED_AT, _Ladder({}), {}, board=board)

    assert gated[0]["EV"] == pytest.approx(board[0]["EV"], rel=1e-12)
    pd.testing.assert_frame_equal(pd.DataFrame(board), pd.DataFrame(before))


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


def test_the_stamp_preserves_raw_predictions_and_prices_pushes_from_the_shared_curve():
    ladder = _Ladder({("NHL", "shots", DAY): _rungs([("Ann", "dk", 2.5, 0.60, 10)])})
    records = [_record("Ann", "Over"), _record("Bob", "Under", boost_over=1.5, boost_under=2.4)]
    before = [dict(record) for record in records]

    stamp_records(records, "Underdog", SCORED_AT, ladder, {})
    price_curves({"Underdog": records}, SCORED_AT)

    for record, was in zip(records, before, strict=True):
        assert list(record) == [*was, *EV_STAMP_COLS]
        assert {key: record[key] for key in was} == was | {"Push Prob": 0.0}


def test_an_offer_without_a_curve_shows_its_own_price_and_is_never_played():
    # A book fallback without a book distribution leaves the pool empty.
    missing = _record("Ann", "Over") | {"Model Version": BOOK_FALLBACK_VERSION, "Team": "EDM"}
    priced = _record("Bob", "Over") | {"Team": "CGY"}
    records = [missing, priced]
    stamp_records(records, "Underdog", SCORED_AT, _Ladder({}), {})
    own = {field: missing[field] for field in live_fit.SCORE_COLS}

    price_curves({"Underdog": records}, SCORED_AT)

    assert {field: missing[field] for field in live_fit.SCORE_COLS} == own
    assert own["EV"] == pytest.approx(0.5 * UNDERDOG_BOOST_BASELINE)
    assert np.isnan([missing["Fit Mean"], missing["Fit Median"]]).all()
    assert [missing["Pick"], priced["Pick"]] == [False, True]
    # Nor is it a leg of an entry: the search's pool and the ledger's read one rule.
    board = pd.DataFrame(records).assign(**{"Main Line": True})
    assert live_fit.playable(board).tolist() == [False, True]
    assert select_bet_offers(board)["Player"].tolist() == ["Bob"]


def test_a_lone_side_priced_under_even_keeps_its_own_offers_price(fit_path):
    # The board's one pair is an even pick, so the long shot's cut is the nightly table's.
    nightly = {"league": "NBA", "kind": "underdog_modified", "overround": 0.16}
    pd.DataFrame([nightly], columns=live_fit.FIT_COLS).to_parquet(fit_path)
    main = _record("Ann", "Over") | {"Team": "EDM"}
    # An alternate rung Underdog sells the Over of alone, at 6x.
    long_shot = _record("Ann", "Over", line=5.5, boost_over=6.0, boost_under=0.0, win_prob=0.1)
    records = [main, long_shot | {"Team": "EDM"}]
    stamp_records(records, "Underdog", SCORED_AT, _Ladder({}), {})
    own = {field: records[1][field] for field in live_fit.SCORE_COLS}
    alone = [dict(main)]
    price_curves({"Underdog": alone}, SCORED_AT)

    price_curves({"Underdog": records}, SCORED_AT)

    assert {field: records[1][field] for field in live_fit.SCORE_COLS} == own
    assert records[1]["EV"] == pytest.approx(records[1]["Offer Fit Prob"] * 6.0)
    for field in (*live_fit.SCORE_COLS, "Fit Mean", "Fit Median"):
        assert records[0][field] == alone[0][field]
    assert records[1]["Fit Median"] == records[0]["Fit Median"]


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
    ).rename(columns={"Boost_Over": "Payout Over", "Boost_Under": "Payout Under"})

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
    # The curve prices Ann's Under on Underdog over her Over: the row that named the Over
    # turns, its own offer's price with it.
    assert after["Bet"].tolist() == ["Under", "Under", "Over", "Over"]
    own = before["Fit Prob"].where(after["Bet"].eq(before["Bet"]), 1 - before["Fit Prob"])
    assert after["Offer Fit Prob"].tolist() == pytest.approx(own.tolist(), abs=1e-12)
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
    # Both of Ann's Underdog rows now name her Under at one price: one of them is the pick.
    assert before["Pick"].tolist() == [True, False, True, True]
    assert after["Pick"].sum() == 3
    assert after["Pick"].tolist()[2:] == [True, True]


def test_the_board_snapshot_keeps_the_stamp(tmp_path, monkeypatch):
    for name in ("CURRENT_OFFERS_PATH", "CURRENT_PARLAYS_PATH", "CURRENT_META_PATH"):
        monkeypatch.setattr(persist, name, tmp_path / getattr(persist, name).name)
    ladder = _Ladder({("NHL", "shots", DAY): _rungs([("Ann", "dk", 2.5, 0.60, 10)])})
    records = [_record("Ann", "Over"), _record("Dee", "Under", win_prob=0.55)]
    stamp_records(records, "Underdog", SCORED_AT, ladder, {})
    scored = pd.DataFrame(records)

    persist.write_current_offers(scored, pd.DataFrame(), ["NHL"], ["Underdog"])

    snapshot = pd.read_parquet(persist.CURRENT_OFFERS_PATH)
    assert snapshot["Player"].tolist() == ["Ann", "Dee"]
    pd.testing.assert_frame_equal(snapshot[EV_STAMP_COLS], scored[EV_STAMP_COLS])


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


def test_a_line_is_priced_at_the_price_its_app_posts(monkeypatch):
    monkeypatch.setattr(scoring, "archive_markets", lambda *_: None)
    schedule = SimpleNamespace(league="NFL", upcoming_games={}, upcoming_games_by_date={})
    posted = game_offer(
        {
            "League": "NFL",
            "Team": "BUF",
            "Opponent": "NE",
            "Date": DAY,
            "Commence": "2026-11-21T00:15:00Z",
            "Game Market": "total",
            "Game Window": "full",
            "Game Outcome": "over",
            "Game Tie": "push",
            "Line": 44.5,
            "Platform Game ID": "g1",
            "Game Option ID": "g1-over",
        }
    )
    sleeper = posted | {"Game Public Cost": "0.54"}
    underdog = posted | {"Game Display Payout": "1.85"}

    records = scoring.score_team_offers(
        "NFL", {posted["Market"]: [sleeper, underdog]}, "Underdog", stat_data=schedule
    )

    prices = [(record["Game Cost"], record["Game Return"], record["Boost"]) for record in records]
    assert prices == [("0.54", "1", pytest.approx(1 / 0.54)), ("1", "1.85", 1.85)]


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


# A game line the books quote fits in its market's class-B stratum.
_FIT_ROW = dict.fromkeys(live_fit.FIT_COLS, np.nan) | {
    "league": "NFL",
    "kind": "underdog_game",
    "book_class": "B",
    "w_model": 0.5,
    "level": "game_full",
    "cov": [0.04],
    "game_validated": True,
}


def _priced_game_lines(monkeypatch, fit_rows, selection=None):
    """A full-game total (or the ``selection`` fields' other line) and a first-half total on
    Underdog and the full total unquoted on Sleeper, stamped and repriced under a fit table
    of ``fit_rows``."""

    class GameArchive:
        def get_game_rungs(self, *_args, at):
            assert at == SCORED_AT
            return _rungs([("BUF", "dk", 10.0, 0.57, 10), ("BUF", "dk", 4.5, 0.58, 10)])

    game_id = "2026_11_NE_BUF"
    model = ScoreDistribution(np.array([[4, 4], [4, 6], [7, 8]]), np.array([0.1, 0.5, 0.4]))
    monkeypatch.setattr(game_lines, "model_distributions", lambda *_: ("v1", {game_id: model}))
    full = np.array([[4, 4], [4, 6], [7, 8], [8, 9]])
    half = np.array([[0, 0], [3, 3], [4, 4], [7, 7]])
    weights = np.full(len(full), 1 / len(full))
    draws = SimpleNamespace(teams=("NE", "BUF"), scores={"full": full, "1h": half}.get)
    simulated = SimpleNamespace(draws=draws, weights=weights, book=None)
    monkeypatch.setattr(simulation, "game_draws", lambda *_: simulated)
    monkeypatch.setattr(
        simulation,
        "stamp",
        lambda offers, *_: pd.DataFrame({"Sim Prob": 0.67, "Sim Mean": 10.4}, index=offers.index),
    )
    pd.DataFrame(fit_rows).to_parquet(ev_stamp.LIVE_FIT_PATH)
    total = (
        _record(
            "BUF", "Over", market="full total over push", line=10.0, boost_over=2.1, boost_under=0
        )
        | {
            "League": "NFL",
            "Team": "BUF",
            "Opponent": "NE",
            "Market Level": "game",
            "Commence": "2026-11-21T00:15:00Z",
            "Game ID": game_id,
            "Game Market": "total",
            "Game Window": "full",
            "Game Outcome": "over",
            "Game Tie": "push",
            "Game Fair Prob": 0.5,
            "Game Cost": "0.5",
            "Game Return": "1.05",
        }
        | (selection or {})
    )
    # No app previewed these: they carry the public price, as ``score_team_offers`` reads it.
    unquoted = total | {"Boost_Over": 1 / 0.52, "Game Cost": "0.52", "Game Return": "1"}
    underdog = [
        total,
        unquoted
        | {"Market": "1h total over loss", "Game Window": "1h", "Line": 4.5, "Game Tie": "loss"},
    ]
    sleeper = [unquoted.copy()]
    stats = {"NFL": SimpleNamespace(league="NFL")}
    stamp_records(underdog, "Underdog", SCORED_AT, GameArchive(), stats)
    stamp_records(sleeper, "Sleeper", SCORED_AT, GameArchive(), stats)

    price_curves({"Underdog": underdog, "Sleeper": sleeper}, SCORED_AT)
    return underdog, sleeper


def test_game_lines_use_a_single_full_game_and_first_half_distribution(monkeypatch):
    underdog, sleeper = _priced_game_lines(monkeypatch, [_FIT_ROW, _FIT_ROW | {"level": "game_1h"}])
    full_row, half_row = underdog
    forecast = game_lines.forecasts(SCORED_AT).iloc[0]

    assert full_row["Book Prob"] == pytest.approx(0.57)
    assert full_row["Win Prob"] == pytest.approx(0.8)
    assert full_row["Game Model Push Prob"] == pytest.approx(0.5)
    assert full_row["Game Sim Push Prob"] == pytest.approx(0.25)
    assert full_row["Game Validated"]
    # Sleeper has no fit row of its own: its selection stays at its own fair price.
    assert sleeper[0]["Fit Prob"] == pytest.approx(0.5)
    for unquoted in (sleeper[0], half_row):
        public = game_lines.contract_ev(
            unquoted["Fit Prob"],
            unquoted["Push Prob"],
            Decimal("0.52"),
            Decimal(1),
            unquoted["Game Tie"],
        )
        assert unquoted["EV"] == pytest.approx(float(public))
    expected = full_row["Fit Prob"] * (1 - full_row["Push Prob"]) * 2.1 + full_row["Push Prob"]
    assert full_row["EV"] == pytest.approx(expected)
    values, mass = forecast["First Total Values"], forecast["First Total Mass"]
    assert half_row["Fit Prob"] == pytest.approx(mass[values > 4.5].sum())
    assert forecast["First Home Score"] <= forecast["Home Score"]


def test_a_tilt_the_optimiser_cannot_fit_says_so_and_keeps_the_untilted_scores(monkeypatch, caplog):
    def failed(objective, start, **_options):
        return SimpleNamespace(success=False, message="ABNORMAL", x=start)

    monkeypatch.setattr(game_lines, "minimize", failed)

    with caplog.at_level(logging.WARNING, logger="log"):
        underdog, _ = _priced_game_lines(monkeypatch, [_FIT_ROW])

    # The simulation's untilted draws: half over the 10, a quarter on it.
    assert underdog[0]["Fit Prob"] == pytest.approx(0.5 / 0.75)
    assert "NFL 2026_11_NE_BUF: game-line tilt failed (ABNORMAL)" in caplog.text


def test_an_unvalidated_fit_prices_a_line_off_the_apps_price_but_never_picks_it(monkeypatch):
    underdog, _ = _priced_game_lines(monkeypatch, [_FIT_ROW | {"game_validated": False}])
    full_row = underdog[0]

    assert full_row["Fit Prob"] != pytest.approx(full_row["Game Fair Prob"])
    assert full_row["EV"] > 1
    assert not full_row["Game Validated"]
    assert not full_row["Pick"]


_FIRST_LINES = {
    "total": {},
    "spread": {
        "Market Level": "matchup",
        "Game Market": "spread",
        "Game Outcome": "home",
        "Line": -1.5,
        "Game Tie": "push",
    },
    "moneyline": {
        "Market Level": "matchup",
        "Game Market": "moneyline",
        "Game Outcome": "home",
        "Line": 0.0,
        "Game Tie": "loss",
    },
}


def test_a_line_of_a_kind_no_fit_row_covers_still_prices_at_the_apps_fair_price(
    monkeypatch, subtests
):
    """The first line of a kind meets a fit table of players alone, and a line left without an
    EV never reaches the board or the history the fit is later built from: add a case here
    for each kind of line a platform can post."""
    for name, selection in _FIRST_LINES.items():
        with subtests.test(kind=name):
            underdog, _ = _priced_game_lines(
                monkeypatch, [_FIT_ROW | {"kind": "underdog_over", "level": "player"}], selection
            )
            line = underdog[0]

            expected = game_lines.contract_ev(
                0.5, line["Push Prob"], Decimal("0.5"), Decimal("1.05"), line["Game Tie"]
            )
            assert line["Fit Prob"] == pytest.approx(0.5)
            assert line["Fit Prob Low"] == pytest.approx(0.5)
            assert line["EV"] == pytest.approx(float(expected))
            assert not line["Game Validated"]
            assert not line["Pick"]
