"""Football's scrimmage tables near the goal line, fitted from a handful of made-up plays."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation.football import fit, fit_clock, fit_plays
from sportstradamus.simulation.football import situation as sit

POSITIONS = pd.Series({"back": "RB", "wideout": "WR"})
# Plays of a kind in each made-up situation: enough that a cell's own count outweighs the
# pooled cells it is pulled toward.
PLAYS = 2000


def _chance_of(distribution: np.ndarray, yards: int) -> float:
    """Chance a yardage distribution gives of gaining ``yards`` or more."""
    return distribution[sit.yard_index(np.array(yards)) :].sum()


def _runs(to_goal: int, scored: float) -> pd.DataFrame:
    """Goal-to-go runs from ``to_goal`` yards out: a share score, the rest are stopped cold."""
    score = np.arange(PLAYS) < scored * PLAYS
    return pd.DataFrame(
        {
            "rusher_player_id": "back",
            "ydstogo": to_goal,
            "yardline_100": to_goal,
            "yards_gained": np.where(score, to_goal, 0),
            "fumble_lost": 0.0,
        }
    )


def _throws(
    to_goal: int, air: int, caught: float, after: np.ndarray | int = 0, plays: int = PLAYS
) -> pd.DataFrame:
    """Throws to the wideout from ``to_goal`` yards out, ``air`` yards deep.

    Args:
        to_goal: Yards to the goal at the snap.
        air: Air yards of every throw.
        caught: Share caught.
        after: Yards run after each catch, one per throw or the same for all.
        plays: How many throws.
    """
    complete = np.arange(plays) < caught * plays
    after = np.broadcast_to(after, plays)
    return pd.DataFrame(
        {
            "game_id": "g",
            "posteam": "AWY",
            "play_type": "pass",
            "down": 1,
            "ydstogo": min(10, to_goal),
            "yardline_100": to_goal,
            "score_differential": 0,
            "clock": 0,
            "sack": 0.0,
            "interception": 0.0,
            "fumble_lost": 0.0,
            "return_yards": 0.0,
            "passer_player_id": "passer",
            "rusher_player_id": None,
            "receiver_player_id": "wideout",
            "air_yards": float(air),
            "complete_pass": complete.astype(float),
            "yards_after_catch": np.where(complete, after, np.nan),
            "yards_gained": np.where(complete, np.minimum(air + after, to_goal), 0),
        }
    )


def test_a_run_scores_from_each_of_the_last_yards_as_often_as_it_did_from_there():
    # A defense stops a run at its own 1 unlike one at its 3: read together, the runs from
    # the 3 that gained nothing would pass for failures from the 1 as well.
    runs = pd.concat([_runs(1, 0.5), _runs(3, 0.1)], ignore_index=True)

    yards = fit_plays.run_tables(runs, POSITIONS)["run_yards"]

    back = sit.RUSHER_GROUP["RB"]
    short_yardage = sit.COARSE_TOGO[np.digitize(1, sit.TOGO_EDGES)]
    from_the_1 = yards[back, sit.field_cell(np.array(1)), short_yardage]
    from_the_3 = yards[back, sit.field_cell(np.array(3)), short_yardage]
    assert _chance_of(from_the_1, 1) == pytest.approx(0.5, abs=0.02)
    assert _chance_of(from_the_3, 3) == pytest.approx(0.1, abs=0.02)


def test_a_throw_into_the_end_zone_counts_as_one_that_went_at_least_that_far():
    # The play-by-play stops a throw's air yards at the goal line. From the 8 and from the 10
    # alike, four throws in ten reach the end zone; counted as the 8 and 10 yards they are
    # logged at, a draw from the 10 would find the end zone half as often.
    throws = pd.concat(
        [
            _throws(to_goal, air, caught=0.5, plays=plays)
            for to_goal in (8, 10)
            for air, plays in ((to_goal, 800), (1, 1200))
        ],
        ignore_index=True,
    )

    air_yards = fit_plays.dropback_tables(throws, POSITIONS)["air_yards"]

    wideout = sit.RECEIVER_GROUP["WR"]
    distance = sit.COARSE_TOGO[np.digitize(10, sit.TOGO_EDGES)]
    from_the_10 = air_yards[wideout, sit.field_cell(np.array(10)), distance]
    assert sit.field_cell(np.array(8)) == sit.field_cell(np.array(10))
    assert _chance_of(from_the_10, 10) == pytest.approx(0.4, abs=0.02)


def test_a_throw_into_the_end_zone_is_caught_at_its_own_rate():
    # From the 8, a throw 9 yards deep comes down in the end zone and one 6 deep at the 2:
    # the same depth of throw, covered unlike.
    throws = pd.concat([_throws(8, 9, caught=0.3), _throws(8, 6, caught=0.8)], ignore_index=True)

    completion = fit_plays.dropback_tables(throws, POSITIONS)["completion"]

    wideout = sit.RECEIVER_GROUP["WR"]
    depth = sit.air_bucket(np.array(9))
    assert depth == sit.air_bucket(np.array(6))
    in_the_end_zone = sit.room_cell(np.array(8), np.array(9))
    short_of_it = sit.room_cell(np.array(8), np.array(6))
    assert completion[wideout, in_the_end_zone, depth] == pytest.approx(0.3, abs=0.02)
    assert completion[wideout, short_of_it, depth] == pytest.approx(0.8, abs=0.02)


def test_the_run_after_a_catch_is_read_by_the_room_left_to_the_goal():
    # A catch 2 yards from the goal is run in one time in five; the same throw in the open
    # field always runs for 10. Read together, the open field's runs would score from the 2.
    scores = np.where(np.arange(PLAYS) < PLAYS // 5, 2, 0)
    throws = pd.concat(
        [_throws(8, 6, caught=1.0, after=scores), _throws(50, 6, caught=1.0, after=10)],
        ignore_index=True,
    )

    after_catch = fit_plays.dropback_tables(throws, POSITIONS)["after_catch"]

    wideout = sit.RECEIVER_GROUP["WR"]
    depth = sit.air_bucket(np.array(6))
    near_the_goal = after_catch[wideout, sit.room_cell(np.array(8), np.array(6)), depth]
    in_the_open = after_catch[wideout, sit.room_cell(np.array(50), np.array(6)), depth]
    assert _chance_of(near_the_goal, 2) == pytest.approx(0.2, abs=0.02)
    assert _chance_of(in_the_open, 10) == pytest.approx(1.0, abs=0.02)


def _snaps(
    down: int, to_goal: int, call: int, flagged: str | None = None, clock: int = 0
) -> pd.DataFrame:
    """Snaps of one call in one situation: five yards to go, level, in one clock bucket."""
    return pd.DataFrame(
        {
            "down": down,
            "ydstogo": 5,
            "yardline_100": to_goal,
            "score_differential": 0,
            "clock": clock,
            "call": call,
            "posteam": "AWY",
            "penalty_team": flagged,
            "penalty_yards": 5.0 if flagged else np.nan,
            "first_down_penalty": 0.0,
        },
        index=range(PLAYS),
    )


def test_fourth_down_reads_the_field_finer_than_the_downs_before_it():
    # A fourth down is kicked from the 32 and punted from the 37, five yards on. A third down
    # is thrown from the one and run from the other by chance alone, and is read as one spot.
    snaps = pd.concat(
        [
            _snaps(4, 32, sit.FIELD_GOAL),
            _snaps(4, 37, sit.PUNT),
            _snaps(3, 32, sit.PASS),
            _snaps(3, 37, sit.RUN),
            _snaps(1, 50, sit.PENALTY, flagged="AWY"),
            _snaps(1, 50, sit.PENALTY, flagged="HOM"),
        ],
        ignore_index=True,
    )

    call = fit._call_tables(snaps)["call"].reshape(-1, sit.N_CALLS)

    def called(down: int, to_goal: int) -> np.ndarray:
        situation = (down, 5, to_goal, 0, 0)
        return call[sit.call_cell(*(np.array(value) for value in situation))]

    assert called(4, 32)[sit.FIELD_GOAL] == pytest.approx(1.0, abs=0.02)
    assert called(4, 37)[sit.PUNT] == pytest.approx(1.0, abs=0.02)
    assert called(3, 32)[sit.PASS] == pytest.approx(0.5, abs=0.02)
    assert called(3, 37)[sit.PASS] == pytest.approx(0.5, abs=0.02)


def test_the_last_minute_of_a_half_is_called_apart_from_the_minute_before_it():
    # With 50 seconds left an offense content with the score kneels; with 100 left it has to
    # run a play first. Read together, it would kneel half the time at either.
    last_minute, minute_before = (
        int(sit.clock_bucket(np.array(2), np.array(seconds))) for seconds in (50, 100)
    )
    snaps = pd.concat(
        [
            _snaps(1, 50, sit.KNEEL, clock=last_minute),
            _snaps(1, 50, sit.RUN, clock=minute_before),
            _snaps(1, 50, sit.PENALTY, flagged="AWY"),
            _snaps(1, 50, sit.PENALTY, flagged="HOM"),
        ],
        ignore_index=True,
    )

    call = fit._call_tables(snaps)["call"].reshape(-1, sit.N_CALLS)

    def called(clock: int) -> np.ndarray:
        situation = (1, 5, 50, 0, clock)
        return call[sit.call_cell(*(np.array(value) for value in situation))]

    assert called(last_minute)[sit.KNEEL] == pytest.approx(1.0, abs=0.02)
    assert called(minute_before)[sit.RUN] == pytest.approx(1.0, abs=0.02)


def _late_runs(half: int, next_snap_at: float) -> pd.DataFrame:
    """Runs at midfield by an offense a touchdown ahead, 20 seconds from the end of a half.

    Args:
        half: 1 or 2.
        next_snap_at: Seconds left at the offense's next snap, NaN where the half ran out.
    """
    return pd.DataFrame(
        {
            "half": half,
            "half_seconds_remaining": 20.0,
            "next_half_seconds_remaining": next_snap_at,
            "score_differential": 7,
            "yardline_100": 50,
            "yards_gained": 3.0,
            "call": sit.RUN,
            "play_type": "run",
            "posteam": "AWY",
            "next_posteam": "AWY",
            "touchdown": 0.0,
            "sack": 0.0,
            "complete_pass": 0.0,
        },
        index=range(PLAYS),
    )


def test_a_team_ahead_hurries_before_halftime_and_lets_the_game_run_out():
    # Ahead late in the first half an offense still wants points and snaps again; ahead late
    # in the second it lets the clock run. Read together, each would do a bit of both.
    snaps = pd.concat([_late_runs(1, 8.0), _late_runs(2, np.nan)], ignore_index=True)

    seconds_left = fit_clock.closing_table(snaps)

    def at_the_next_snap(half: int) -> np.ndarray:
        situation = (sit.RUSH, half, 7, 47, 20)
        return seconds_left[sit.closing_cell(*(np.array(value) for value in situation))]

    assert at_the_next_snap(1)[8] == pytest.approx(1.0, abs=0.02)
    assert at_the_next_snap(2)[0] == pytest.approx(1.0, abs=0.02)
