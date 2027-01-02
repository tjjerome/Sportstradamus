"""The money table: posted sides, the play rules and the exact cross-game entry return."""

import math
from datetime import timedelta
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from sportstradamus import plays, realized
from sportstradamus.helpers import underdog_payouts


def _offer(**fields) -> dict:
    """One ``realized.settled_offers`` row: an Underdog even pick the model took Over, and won."""
    return {
        "Date": "2026-11-01",
        "League": "NHL",
        "Player": "A",
        "Team": "BOS",
        "Opponent": "NYR",
        "Platform": "Underdog",
        "Bet": "Over",
        "Result": "Over",
        "Boost": 1.0,
        "Payout Over": 1.83,
        "Payout Under": 1.83,
        "Win Prob": 0.6,
        "Recommended": True,
        "Board Bet": np.nan,
        "Pick": np.nan,
        "Fit Prob": np.nan,
        "Fit Prob Low": np.nan,
        "EV": np.nan,
        "Market Level": "player",
        "Offer Fit Prob": np.nan,
        "Fit Median": np.nan,
    } | fields


# What the EV fit priced the model's side at: a .56 chance, .53 at its lower bound.
_FIT = {"Fit Prob": 0.56, "Fit Prob Low": 0.53, "EV": 1.02}


def test_posted_sides_grades_the_other_side_at_its_own_payout():
    offers = pd.DataFrame(
        [_offer(Boost=1.2, Result="Under", **{"Payout Over": 2.196, "Payout Under": 1.5006})]
    )
    chosen, other = plays.posted_sides(offers).to_dict("records")

    assert (chosen["Side"], chosen["Kind"]) == ("Over", "underdog_raised")
    assert chosen["Payout"] == pytest.approx(2.196)
    assert (chosen["Hit"], chosen["Unit"], chosen["Recommended"]) == (False, -1.0, True)
    assert chosen["Win Prob"] == pytest.approx(0.6)

    assert (other["Side"], other["Kind"]) == ("Under", "underdog_cut")
    assert other["Multiplier"] == pytest.approx(0.82)
    assert other["Payout"] == pytest.approx(1.5006)
    assert other["Breakeven"] == pytest.approx(1 / 1.5006)
    assert (other["Hit"], other["Recommended"]) == (True, False)
    assert other["Unit"] == pytest.approx(0.5006)
    assert other["Win Prob"] == pytest.approx(0.4)


def test_posted_sides_grades_a_game_line_at_its_own_price(subtests):
    # History keeps a game line's decimal price in Boost, a prop's app multiplier.
    for platform, kind in [("Underdog", "underdog_cut"), ("Sleeper", "sleeper")]:
        with subtests.test(platform=platform):
            line = _offer(
                Platform=platform,
                Boost=1.2,
                **{"Game Market": "moneyline", "Payout Over": 1.2, "Payout Under": 0.0},
            )
            (side,) = plays.posted_sides(pd.DataFrame([line])).to_dict("records")

            assert side["Payout"] == pytest.approx(1.2)
            assert side["Unit"] == pytest.approx(0.2)
            assert side["Kind"] == kind


def test_posted_sides_leaves_out_a_side_the_app_never_posted(subtests):
    for unposted in [0.0, np.nan]:
        with subtests.test(unposted=unposted):
            offers = pd.DataFrame([_offer(**{"Payout Under": unposted})])
            sides = plays.posted_sides(offers)
            assert list(sides["Side"]) == ["Over"]


def test_play_rules_pick_their_sides():
    offers = pd.DataFrame(
        [
            _offer(),
            _offer(Player="B", Recommended=False),
            _offer(Player="C", Boost=1.2, **{"Payout Over": 2.196, "Payout Under": 1.5006}),
        ]
    )
    sides = plays.posted_sides(offers)
    picked = {name: sides[rule(sides)] for name, rule in plays.PLAYS.items()}

    assert list(picked["model_edge"]["Player"]) == ["A", "C"]
    assert picked["model_edge"]["Side"].eq("Over").all()
    assert sorted(picked["under"]["Player"]) == ["A", "B"]
    assert picked["under"]["Side"].eq("Under").all()
    assert len(picked["all"]) == len(sides) == 6


def test_an_offer_priced_off_no_curve_is_never_an_ev_play():
    offers = pd.DataFrame(
        [
            _offer(Player=player, **_FIT | {"Fit Prob Low": 0.56, "Offer Fit Prob": 0.56}, **curve)
            for player, curve in (("A", {"Fit Median": 2.9}), ("B", {}))
        ]
    )
    sides = plays.posted_sides(offers)

    for play in ("ev_edge", "ev_rank"):
        assert set(sides.loc[plays.PLAYS[play](sides), "Player"]) == {"A"}


def test_a_side_the_board_named_against_the_model_carries_its_pick_and_the_fits_price():
    # History keeps the model's Over, which the fit priced at .45; the board named the Under
    # for its payout.
    payouts = {"Payout Over": 1.5006, "Payout Under": 2.196}
    fit = {"Fit Prob": 0.45, "Fit Prob Low": 0.42, "EV": 0.45 * 1.5006}
    offers = pd.DataFrame(
        [_offer(Boost=0.82, Pick=True, **{"Board Bet": "Under"}, **payouts, **fit)]
    )

    models, boards = plays.posted_sides(offers).to_dict("records")

    assert (models["Side"], models["Recommended"], models["Pick"]) == ("Over", True, False)
    assert np.isnan([models[column] for column in fit]).all()
    assert (boards["Side"], boards["Recommended"], boards["Pick"]) == ("Under", False, True)
    assert boards["Fit Prob"] == pytest.approx(0.55)
    assert boards["EV"] == pytest.approx(0.55 * 2.196)
    # The bound sits as far under the Under's price, in log odds, as it sat under the Over's.
    gap = math.log(0.42 / 0.58) - math.log(0.45 / 0.55)
    low = boards["Fit Prob Low"]
    assert math.log(low / (1 - low)) - math.log(0.55 / 0.45) == pytest.approx(gap)


def test_ev_pick_takes_the_sides_the_board_stamped_as_picks():
    offers = pd.DataFrame(
        [
            _offer(Player="A", Pick=True, **_FIT),
            _offer(Player="B", Pick=False, **_FIT),
            # Scored before the board flagged picks.
            _offer(Player="C", Pick=np.nan, **_FIT),
        ]
    )
    sides = plays.posted_sides(offers)
    picked = sides[plays.PLAYS["ev_pick"](sides)]

    assert list(picked["Player"]) == ["A"]
    # The flag is the model's side's: the other side of a pick is not one.
    assert picked["Side"].eq("Over").all()


@pytest.mark.slow
def test_a_play_draws_after_the_plays_registered_before_it(monkeypatch):
    earlier_count = 3
    rng = np.random.default_rng(5)
    # Sleeper legs at payouts all their own, so a bound moves with the draws behind it.
    offers = pd.DataFrame(
        [
            _offer(
                Date=f"2026-11-{day:02d}",
                Player=f"P{pick}",
                Team=f"T{pick}",
                Opponent=f"O{pick}",
                Platform="Sleeper",
                Boost=payout,
                Result=rng.choice(["Over", "Under"]),
                Recommended=pick == 0,
                **{"Payout Over": payout, "Payout Under": rng.uniform(1.5, 2.4)},
                **_FIT | {"Fit Prob Low": 0.7 if pick == 1 else 0.3, "EV": 0.9 + pick / 100},
                Pick=pick == 2,
            )
            for day in range(1, 13)
            for pick, payout in enumerate(rng.uniform(1.5, 2.4, 3))
        ]
    )
    sides = plays.posted_sides(offers)
    record = plays.play_record(sides, np.random.default_rng(0))
    registered = list(plays.PLAYS)
    assert registered == ["model_edge", "under", "all", "ev_edge", "ev_rank", "ev_pick"]
    earlier = registered[:earlier_count]
    monkeypatch.setattr(plays, "PLAYS", {name: plays.PLAYS[name] for name in earlier})
    before = plays.play_record(sides, np.random.default_rng(0))

    assert set(registered[earlier_count:]) <= set(record["play"])
    pd.testing.assert_frame_equal(record[record["play"].isin(earlier)], before)


def test_power_entry_returns_equal_brute_force_over_every_one_leg_per_game_entry():
    rng = np.random.default_rng(7)
    n = 12
    legs = pd.DataFrame(
        {
            "Date": "2026-11-01",
            "Platform": "Underdog",
            "Game": rng.choice(["g1", "g2", "g3", "g4", "g5"], n),
            "Multiplier": rng.choice([0.82, 1.0, 1.2], n),
            "Hit": rng.random(n) < 0.6,
        }
    )
    returns = plays.power_entry_returns(legs).set_index("size")

    for size in plays.POWER_ENTRY_SIZES:
        entries = [
            list(combo)
            for combo in combinations(range(n), size)
            if legs["Game"].iloc[list(combo)].nunique() == size
        ]
        paid = [
            underdog_payouts["power"][size]
            * math.prod(legs["Multiplier"].iloc[entry])
            * legs["Hit"].iloc[entry].all()
            for entry in entries
        ]
        assert returns.at[size, "entries"] == len(entries)
        assert returns.at[size, "roi"] == pytest.approx(np.mean(paid) - 1)


def _four_recommended_offers() -> pd.DataFrame:
    """Two NHL even picks on one day (a hit and a miss), then an NBA even pick and a Sleeper leg."""
    return pd.DataFrame(
        [
            _offer(Player="A"),
            _offer(Player="B", Team="CHI", Opponent="DET", Result="Under"),
            _offer(Player="C", League="NBA", Team="LAL", Opponent="GSW", Date="2026-11-02"),
            _offer(
                Player="D",
                Platform="Sleeper",
                Date="2026-11-02",
                Boost=1.7,
                **{"Payout Over": 1.7, "Payout Under": 2.0},
            ),
        ]
    )


@pytest.mark.slow
def test_play_record_scores_a_plays_legs_per_league_and_kind():
    sides = plays.posted_sides(_four_recommended_offers())
    record = plays.play_record(sides, np.random.default_rng(0))

    assert list(record.columns) == plays.PLAY_RECORD_COLS
    nhl_even = record.set_index(["play", "league", "kind"]).loc[
        ("model_edge", "NHL", "underdog_even")
    ]
    assert (nhl_even["n"], nhl_even["dates"]) == (2, 1)
    assert nhl_even["first_date"] == nhl_even["last_date"] == "2026-11-01"
    assert nhl_even["claim"] == pytest.approx(0.6)
    assert nhl_even["hit_rate"] == 0.5
    assert nhl_even["breakeven_rate"] == pytest.approx(1 / 1.83)
    assert nhl_even["roi"] == pytest.approx(0.5 * 1.83 - 1)
    assert nhl_even["excess"] == pytest.approx(0.5 - 1 / 1.83)
    assert nhl_even["cs_lo"] < nhl_even["excess"] < nhl_even["cs_hi"]


def test_play_record_of_no_sides_is_empty_with_its_columns():
    sides = plays.posted_sides(_four_recommended_offers().iloc[:0])
    record = plays.play_record(sides, np.random.default_rng(0))

    assert record.empty
    assert list(record.columns) == plays.PLAY_RECORD_COLS


def _every_side(record: pd.DataFrame) -> pd.Series:
    return record.set_index(["play", "league", "kind"]).loc[("all", "all", "all")]


def test_trailing_record_leaves_out_games_from_before_a_prop_counted_once():
    start = realized.COUNT_ONCE_FROM
    offers = pd.DataFrame(
        [
            _offer(Date=start.strftime("%Y-%m-%d")),
            _offer(Date=(start - timedelta(days=1)).strftime("%Y-%m-%d"), Player="B"),
        ]
    )

    record = plays.trailing_record(offers, start + timedelta(days=30), np.random.default_rng(0))

    assert _every_side(record)["first_date"] == start.strftime("%Y-%m-%d")
    assert _every_side(record)["n"] == 2


def _entry(**fields) -> dict:
    """One parlay-history row: an Underdog 2-pick NFL entry, every leg graded, none missed."""
    return {
        "Date": "2026-11-01",
        "League": "NFL",
        "Platform": "Underdog",
        "Bet Size": 2,
        "Boost": 3.5,
        "EV": 2.1,
        "Legs Resolved": 2.0,
        "Misses": 0.0,
    } | fields


def test_entry_record_pays_an_entry_only_when_no_leg_missed():
    entries = pd.DataFrame(
        [
            _entry(),
            _entry(Misses=1.0),
            _entry(Date="2026-11-02", Misses=2.0),
            _entry(Date="2026-11-02", Boost=7.0, Misses=1.0, EV=2.5),
        ]
    )
    record = plays.entry_record(entries, np.random.default_rng(0))

    assert list(record.columns) == plays.ENTRY_RECORD_COLS
    (row,) = record.to_dict("records")
    assert (row["league"], row["platform"], row["size"]) == ("NFL", "Underdog", 2)
    assert (row["n"], row["dates"]) == (4, 2)
    assert (row["first_date"], row["last_date"]) == ("2026-11-01", "2026-11-02")
    assert row["ev"] == pytest.approx(2.2)
    assert row["payout"] == pytest.approx(4.375)
    assert row["hit_rate"] == 0.25
    assert row["breakeven_rate"] == pytest.approx((3 / 3.5 + 1 / 7.0) / 4)
    assert row["roi"] == pytest.approx(3.5 / 4 - 1)
    assert row["excess"] == pytest.approx(0.25 - (3 / 3.5 + 1 / 7.0) / 4)
    assert row["cs_lo"] < row["excess"] < row["cs_hi"]
    assert row["roi_lo"] <= row["roi"] <= row["roi_hi"]


def test_entry_record_leaves_out_an_entry_with_an_ungraded_or_pushed_leg():
    entries = pd.DataFrame(
        [
            _entry(),
            _entry(**{"Legs Resolved": 1.0}),
            _entry(**{"Legs Resolved": np.nan}, Misses=np.nan),
        ]
    )
    record = plays.entry_record(entries, np.random.default_rng(0))
    assert list(record["n"]) == [1]
