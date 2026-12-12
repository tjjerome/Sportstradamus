"""Basketball's league tables counted off a hand-written game's play-by-play."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation.basketball import fit, pbp
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.history import TIERS
from sportstradamus.simulation.basketball.tables import compile_tables

HOME, AWAY = (1, 2, 3), (11, 12, 13)
NOBODY = 0


def event(period: int, left: float, player: int, kind: str, sub: str = "", **fields) -> dict:
    return {
        "game_id": "g",
        "period": period,
        "seconds_left": left,
        "team": "AWY" if player in AWAY else "HOM",
        "player": player,
        "kind": kind,
        "sub_type": sub,
        "made": False,
        "points": 0,
        "second": 0,
        "offensive": False,
        "personal": False,
        "home_score": 0,
        "away_score": 0,
    } | fields


def shot(period: int, left: float, player: int, points: int, made: bool, **fields) -> dict:
    return event(period, left, player, pbp.SHOT, made=made, points=points, **fields)


def throw(left: float, player: int, sub: str, made: bool) -> dict:
    return event(1, left, player, pbp.FREE_THROW, f"Free Throw {sub}", made=made, points=1)


def board(period: int, left: float, player: int, offensive: bool, **fields) -> dict:
    return event(period, left, player, pbp.REBOUND, "Unknown", offensive=offensive, **fields)


def foul(left: float, player: int, sub: str) -> dict:
    return event(1, left, player, pbp.FOUL, sub, personal=True)


# Fourteen plays: nine shots, three turnovers by a player and two trips to the line.
GAME = [
    shot(1, 710, 1, 2, True, second=2),
    shot(1, 700, 11, 3, False),
    event(1, 700, 3, pbp.BLOCK),
    board(1, 698, 12, True),
    # A made two with the foul, off the offensive rebound.
    shot(1, 690, 12, 2, True),
    foul(690, 3, "Shooting"),
    throw(690, 12, "1 of 1", True),
    event(1, 680, 1, pbp.TURNOVER, "Bad Pass"),
    event(1, 680, 11, pbp.STEAL),
    event(1, 670, 11, pbp.TURNOVER, "Offensive Foul Turnover"),
    foul(670, 11, "Offensive Charge"),
    foul(661, 13, "Shooting"),
    throw(660, 2, "1 of 2", False),
    # The feed's own filler between two throws: no rebound at all.
    board(1, 660, NOBODY, True, team="HOM"),
    throw(660, 2, "2 of 2", False),
    board(1, 658, 12, False),
    shot(1, 650, 12, 2, False),
    board(1, 648, NOBODY, True, team="AWY"),
    shot(1, 640, 11, 3, True, second=12),
    foul(631, 13, "Shooting"),
    throw(630, 1, "1 of 3", True),
    throw(630, 1, "2 of 3", True),
    throw(630, 1, "3 of 3", False),
    board(1, 628, 3, True),
    shot(1, 620, 3, 2, False),
    board(1, 619, 12, False),
    # A foul that sends nobody to the line, and a technical's throw, which is no trip.
    foul(610, 2, "Personal"),
    throw(600, 1, "Technical", True),
    shot(1, 590, 13, 3, False),
    board(1, 588, 2, False),
    # A flagrant's last throw leaves the ball with the fouled team: its miss is no rebound.
    throw(580, 1, "Flagrant 2 of 2", False),
    board(1, 580, NOBODY, True, team="HOM"),
    event(1, 1, NOBODY, pbp.HEAVE, team="AWY"),
    board(1, 0, NOBODY, False, team="HOM"),
    # A play a minute into a period counts as the longest a play is told apart at.
    shot(2, 660, 1, 2, True),
    event(2, 655, NOBODY, pbp.TURNOVER, "Shot Clock Turnover", team="AWY"),
    event(2, 650, 11, pbp.TURNOVER, "Traveling"),
    # An overtime begins at its own length.
    shot(5, 290, 2, 2, False),
    board(5, 288, NOBODY, True, team="HOM"),
]


def late_play(
    left: float, player: int, lead: int, kind: str, sub: str = "", period: int = 4, **fields
) -> list:
    """A play of the fourth period, after a whistle that shows the score it finds."""
    ours, theirs = ("home_score", "away_score") if player in HOME else ("away_score", "home_score")
    score = {ours: 10 + lead, theirs: 10}
    return [
        event(period, left, NOBODY, pbp.FOUL, "Personal", team="HOM", **score),
        event(period, left, player, kind, sub, **score, **fields),
    ]


# A third period that ends on a three by a team down three, which is no closing play; then
# the fourth's: two that began before its last 24 seconds, one that began on them and five
# inside. A play begins as the one before it ended.
LATE_GAME = [
    *GAME,
    *late_play(20, 11, 0, pbp.SHOT, period=3, points=2),
    *late_play(14, 1, -3, pbp.SHOT, period=3, points=3),
    shot(4, 700, 1, 2, True, home_score=2),
    *late_play(24, 11, 2, pbp.SHOT, points=2),
    *late_play(22, 2, -1, pbp.SHOT, points=2),
    # Down three: a missed three after six seconds, a made one, a made two.
    *late_play(16, 1, -3, pbp.SHOT, points=3),
    # Up three, and sent to the line after four seconds.
    *late_play(12, 11, 3, pbp.FREE_THROW, "Free Throw 1 of 2", points=1, made=True),
    *late_play(10, 2, -3, pbp.SHOT, points=3, made=True),
    *late_play(6, 3, -3, pbp.SHOT, points=2, made=True),
    *late_play(1, 12, 0, pbp.SHOT, points=2),
]


def events(rows: list[dict] = GAME) -> pd.DataFrame:
    frame = pd.DataFrame(rows).assign(order=range(len(rows)))
    return frame.astype(pbp.EVENT_DTYPES)[list(pbp.EVENT_DTYPES)]


NO_STINTS = pd.DataFrame(
    {
        "game_id": ["g"],
        "team": ["HOM"],
        "player": [1],
        "period": [1],
        "start_left": [720.0],
        "end_left": [0.0],
    }
).astype(pbp.STINT_DTYPES)


def fitted(rows: list[dict] = GAME) -> dict[str, np.ndarray]:
    return fit.fit(events(rows), NO_STINTS, pd.Series({1: 2000.0}))


@pytest.fixture
def unpooled(monkeypatch):
    monkeypatch.setattr(fit, "SPARSE_PLAYS", 0.0)


def test_the_late_table_reads_each_band_of_the_offenses_lead_beside_all_plays(monkeypatch):
    monkeypatch.setattr(fit, "LATE_PRIOR", 0.0)

    late = fitted(LATE_GAME)["late"]

    def odds(share: float) -> float:
        return share / (1 - share)

    down_three, down_one, level, up_three = 3, 5, 6, 7
    assert late.shape == (pl.LATE_STAGES, 5)
    # The game's 24 plays: 18 shots, 6 of them threes, and 3 trips; 2 of its 6 threes fell.
    assert late[down_three, pl.LATE_THREE] == pytest.approx(odds(2 / 3) / odds(6 / 18))
    assert late[down_three, pl.LATE_TRIP] == 0.0
    assert late[down_three, pl.LATE_MAKE + 1] == pytest.approx(odds(1 / 2) / odds(2 / 6))
    assert late[level, pl.LATE_THREE] == 0.0 and late[level, pl.LATE_MAKE] == 0.0
    # The play that began with 24 seconds left is the window's first: a missed two.
    assert late[down_one, pl.LATE_THREE] == 0.0 and late[down_one, pl.LATE_MAKE] == 0.0
    # The 18 plays that began outside the last seconds hold 2 of the trips.
    assert late[0, pl.LATE_TRIP] == pytest.approx(odds(2 / 18) / odds(3 / 24))
    assert late[0, pl.LATE_THREE] == pytest.approx(odds(4 / 13) / odds(6 / 18))
    # A band's seconds are read off the plays that began in the window's earlier half.
    assert late[down_three, pl.LATE_PACE] / late[up_three, pl.LATE_PACE] == pytest.approx(6 / 4)


def test_a_band_of_the_late_table_nobody_played_in_reads_as_any_play():
    late = fitted(LATE_GAME)["late"]

    down_seven, down_three = 1, 3
    assert late[down_seven] == pytest.approx(1.0)
    # A band a few plays were seen in is pulled most of the way to any play.
    assert 1 < late[down_three, pl.LATE_THREE] < 2


def test_a_plays_seconds_run_from_the_play_before_it_by_how_it_began(unpooled):
    seconds = fitted()["seconds"]

    assert seconds.shape == (len(pl.BEGAN), fit.SECONDS_CAP + 1)
    assert seconds.sum(axis=1) == pytest.approx(1.0)
    # Two periods and the overtime open on a play of ten seconds, the second period on one
    # a minute in, which counts as the longest a play is told apart at.
    assert seconds[pl.PERIOD_START, [10, fit.SECONDS_CAP]] == pytest.approx([2 / 3, 1 / 3])
    # The one play after a miss came thirty seconds on: a foul and a technical lay between.
    assert seconds[pl.AFTER_MISS, 30] == 1.0
    # Three after a make and one after a made shot's free throw, one after a steal, one
    # after the charge, one after a trip, and three off an offensive rebound.
    for began in (pl.AFTER_MAKE, pl.AFTER_STEAL, pl.DEAD_BALL, pl.AFTER_THROWS, pl.KEPT):
        assert seconds[began, 10] == 1.0


def test_a_beginnings_few_plays_are_pulled_toward_all_plays():
    tables = fitted()

    # One play after a miss, of thirty seconds, counts beside one more play shaped as all
    # fourteen are: twelve of ten seconds, one of thirty and one capped.
    assert tables["seconds"][pl.AFTER_MISS, [10, 30]] == pytest.approx(
        [(12 / 14) / 2, (1 + 1 / 14) / 2]
    )
    # Two of three twos a period opened on fell, and half of all twos.
    assert tables["began_make"][pl.PERIOD_START, 0] == pytest.approx(2.5 / 1.5)
    # The one three off an offensive rebound fell, where a third of all threes do: beside
    # one more three shaped as all are, two in three, at four times the odds of one in three.
    assert tables["began_make"][pl.KEPT, 1] == pytest.approx(4.0)


def test_a_shot_falls_by_how_its_play_began_against_all_shots_of_its_value(unpooled):
    make = fitted()["began_make"]

    # Half of all twos fall. Of the three off an offensive rebound two are twos, one made;
    # of the three a period opened on, two were made.
    assert make[pl.KEPT, 0] == pytest.approx(1.0)
    assert make[pl.PERIOD_START, 0] == pytest.approx(2.0)
    # A third of all threes fall, and the one three off an offensive rebound did.
    assert make[pl.AFTER_MISS, 1] == 0.0
    assert np.isinf(make[pl.KEPT, 1])


def halves_of(answer: float, games: int = 4000) -> pd.DataFrame:
    """Lined games whose second half's margin leans ``answer`` of the first's back."""
    rng = np.random.default_rng(7)
    first = rng.normal(0.0, 11.0, games)
    return pd.DataFrame({"first": first, "second": answer * first + rng.normal(0.0, 9.0, games)})


def test_a_second_half_that_gives_the_first_back_pulls_on_a_leaders_shots():
    halves = halves_of(-0.2)
    slope = halves["first"].cov(halves["second"]) / halves["first"].var()

    pull = fit.lead_pull(halves, pairs=50.0, shot_weight=0.5, form_sd=0.08)

    # With form the engine holds all game, a lead worn at ``rate`` a half keeps exp(-rate)
    # of it and adds what form carries: the pull found plays the measured slope back.
    rate = -50.0 * np.log1p(-pull * 2 * 0.5)
    form = 2 * (0.08 * 0.5 * 50.0) ** 2 / halves["first"].var()
    carried = (1 - np.exp(-rate)) / rate
    assert np.exp(-rate) - 1 + carried**2 * form == pytest.approx(slope, abs=1e-9)
    assert rate > -np.log1p(slope)
    assert fit.lead_pull(halves_of(-0.4), pairs=50.0, shot_weight=0.5, form_sd=0.08) > pull
    # Twice the plays, each worth half as much, wear a lead as fast at the same pull.
    assert fit.lead_pull(halves, 100.0, 0.25, form_sd=0.08) == pytest.approx(pull, rel=0.02)
    # A wider form would add more to a lead, so the same answer takes a harder pull.
    assert fit.lead_pull(halves, pairs=50.0, shot_weight=0.5, form_sd=0.16) > pull


def test_halves_that_answer_no_more_than_form_explains_pull_on_nothing():
    assert fit.lead_pull(halves_of(0.3), pairs=50.0, shot_weight=0.5, form_sd=0.08) == 0.0
    # No form at all explains no answer, so the same halves then pull.
    assert fit.lead_pull(halves_of(-0.1), pairs=50.0, shot_weight=0.5, form_sd=0.0) > 0.0


def test_the_fit_reads_a_halfs_plays_and_what_a_shots_odds_are_worth_for_the_pull():
    tables = fitted()

    assert "lead_pull" not in tables
    # Thirteen of the fourteen plays fall in regulation: its two teams', over two halves.
    assert tables["half_pairs"] == pytest.approx(13 / 4)
    # A unit of log odds on every shot adds each value's points times its makes' spread:
    # six twos, half made, and three threes, a third. A play in fourteen is no shot at all.
    assert tables["shot_weight"] == pytest.approx((2 * 6 * 0.25 + 3 * 3 * 2 / 9) / 14)


def test_the_events_are_read_in_the_feeds_order_whatever_the_stores():
    shuffled = events().sample(frac=1.0, random_state=0)

    again = fit.fit(shuffled, NO_STINTS, pd.Series({1: 2000.0}))

    for name, table in fitted().items():
        assert np.array_equal(again[name], table), name


def test_shots_are_counted_by_their_value():
    tables = fitted()

    # Three twos and a three made, one of each assisted.
    assert tables["assisted"] == pytest.approx([(1 / 3) / (2 / 4), (1 / 1) / (2 / 4)])
    # Three twos and two threes missed, one three blocked.
    assert tables["blocked"] == pytest.approx([0.0, (1 / 2) / (1 / 5)])
    # One made two drew the foul; the technical after a miss is nobody's and-one.
    assert tables["and_one"] == pytest.approx([1 / 3, 0.0])


def test_a_trip_is_two_or_three_throws_with_no_shot_counted():
    tables = fitted()

    assert tables["three_shots"] == pytest.approx(1 / 2)
    # Four whistles on the defense, three of them behind the two trips and the and-one,
    # over the eleven plays that sent nobody to the line.
    assert tables["loose_foul"] == pytest.approx(1 / 11)
    # Of the two turnovers nobody stole, one was an offensive foul; a team's own is no play.
    assert tables["charge"] == pytest.approx(1 / 2)
    # One technical free throw over the fourteen plays.
    assert tables["technical"] == pytest.approx(1 / 14)


def test_a_rebound_follows_a_missed_shot_or_a_missed_last_free_throw():
    tables = fitted()

    # Off a shot: three of five the offense's. Off a last free throw: one of two.
    assert tables["free_throw_board"] == pytest.approx((0.5 / 0.5) / (0.6 / 0.4))
    # Five rebounds by a player; two at the offense's end nobody was credited.
    assert tables["team_board"] == pytest.approx([2 / 5, 0.0])


def third_period(*rows: dict) -> list[dict]:
    """``GAME`` with ``rows`` played in its third period."""
    return [*GAME[:-2], *(row | {"period": 3} for row in rows), *GAME[-2:]]


def test_a_made_shots_free_throw_is_one_of_one():
    # The shooter is sent for two straight after his make, as a foul away from the ball does.
    rows = third_period(
        shot(3, 700, 1, 2, True),
        throw(690, 1, "1 of 2", True),
        throw(690, 1, "2 of 2", True),
    )

    # One of four made twos was fouled for one more, where it was one of three.
    assert fitted(rows)["and_one"].tolist() == [1 / 4, 0.0]
    assert fitted()["and_one"].tolist() == [1 / 3, 0.0]


def test_a_rebound_after_a_heave_follows_no_shot():
    rows = third_period(
        shot(3, 2, 2, 2, True),
        event(3, 1, NOBODY, pbp.HEAVE, team="AWY"),
        board(3, 0, NOBODY, False, team="HOM"),
    )

    tables = fitted(rows)

    for name in ("team_board", "free_throw_board"):
        assert np.array_equal(tables[name], fitted()[name]), name


def test_a_throw_by_another_player_is_no_and_one():
    rows = [dict(row) for row in GAME]
    rows[6] = throw(690, 13, "1 of 1", True)

    assert fitted(rows)["and_one"].tolist() == [0.0, 0.0]


def test_the_tables_compile_for_the_engine():
    court = {
        name: np.full(TIERS, level)
        for name, level in (
            ("minutes_spread", 0.3),
            ("minutes_stretch", 1.0),
            ("minutes_cover", 0.1),
        )
    }

    # What the games' boxes and the lined games add to the store's own tables.
    drawn = {"usage_sd": 0.1, "pace_sd": 0.02, "form_sd": 0.07, "lead_pull": 0.004}

    tables = compile_tables(fitted() | court | {name: np.array(of) for name, of in drawn.items()})

    assert {name: getattr(tables, name) for name in drawn} == pytest.approx(drawn)
    assert tables.bench_margins.tolist() == list(fit.BENCH_MARGINS)
    assert tables.bench.shape == (len(fit.BENCH_MARGINS) + 1, TIERS)
    assert tables.charge == pytest.approx(0.5)


STAR, STARTER, DEEP = 1, 2, 3
USUAL = pd.Series({STAR: 36 * 60.0, STARTER: 35 * 60.0, DEEP: 6 * 60.0})


def score(game: str, period: int, left: float, home: int, away: int) -> dict:
    return event(period, left, STAR, pbp.SHOT) | {
        "game_id": game,
        "home_score": home,
        "away_score": away,
    }


def stint(game: str, player: int, period: int, start: float, end: float) -> dict:
    return {
        "game_id": game,
        "team": "HOM",
        "player": player,
        "period": period,
        "start_left": start,
        "end_left": end,
    }


def test_the_bench_table_reads_the_last_periods_court_share_by_margin_and_tier():
    scores = events(
        [
            score("close", 3, 0, 80, 80),
            # Down 22 into the last period, and 10 with five minutes left: a band begins
            # at its margin.
            score("rout", 3, 0, 60, 82),
            score("rout", 4, 300, 75, 85),
            # A margin in overtime is read for no chunk.
            score("rout", 5, 100, 90, 130),
        ]
    )
    stints = pd.DataFrame(
        [
            stint("close", STAR, 4, 720, 0),
            # On the court early only: a row of every chunk all the same, at none of it.
            stint("close", STARTER, 1, 720, 0),
            stint("close", DEEP, 4, 720, 690),
            stint("rout", STAR, 4, 720, 540),
            stint("rout", DEEP, 4, 540, 0),
            # An overtime's court time is no part of the last period's.
            stint("rout", STAR, 5, 300, 0),
        ]
    ).astype(pbp.STINT_DTYPES)

    bench = fit.bench_table(scores, stints, USUAL, "NBA")

    assert bench.shape == (len(fit.BENCH_MARGINS) + 1, TIERS)
    top, low = TIERS - 1, 1
    # Each cell is beside the tier's share of every chunk: the two starters' 15 of 36, and
    # the deep man's nine and a half of 24.
    all_top, all_low = 15 / 36, 9.5 / 24
    # Close: the starters average half the period, the deep man half a minute of twelve.
    assert bench[0, top] == pytest.approx(0.5 / all_top)
    assert bench[0, low] == pytest.approx((0.5 / 12) / all_low)
    # Down 20 to 25, seven chunks: the star three of them, the deep man the other four.
    assert bench[3, top] == pytest.approx((3 / 7) / all_top)
    assert bench[3, low] == pytest.approx((4 / 7) / all_low)
    # Down 10 to 15, the last five: the deep man all of them.
    assert bench[1, top] == 0.0
    assert bench[1, low] == pytest.approx(1.0 / all_low)
    # A margin or a tier nobody was seen at moves nothing.
    assert bench[2].tolist() == bench[4].tolist() == [1.0] * TIERS
    assert bench[:, 3].tolist() == [1.0] * (len(fit.BENCH_MARGINS) + 1)


def test_a_player_with_no_usual_minutes_counts_in_the_lowest_tier():
    scores = events([score("close", 3, 0, 80, 80), score("rout", 3, 0, 60, 82)])
    stints = pd.DataFrame([stint("close", 99, 4, 720, 360), stint("rout", 99, 4, 720, 0)]).astype(
        pbp.STINT_DTYPES
    )

    bench = fit.bench_table(scores, stints, USUAL, "NBA")

    # Half of a close last period and all of a rout's: three quarters of them together.
    assert bench[:, 0].tolist() == pytest.approx([0.5 / 0.75, 1.0, 1.0, 1.0 / 0.75, 1.0])
