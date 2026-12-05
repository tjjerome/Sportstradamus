"""The health check: drift over replayed games, the plumbing behind them, and what is kept."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus import simulation
from sportstradamus.simulation import failures, health, inputs, monitor, report, validate
from sportstradamus.simulation.drift import drift
from sportstradamus.simulation.football import walk
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.plumbing import Facts, plumbing
from tests.golden.simulation_world import EARLY, LATE, World

# The last game date of a night's window: it runs 42 days, to here.
END = pd.Timestamp("2026-12-08")
# The night's check, 2:30 in Chicago on the day after ``END``.
NOW = pd.Timestamp("2026-12-09 08:30")
TODAY = pd.Timestamp("2026-12-09")
DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)
KNOWN = ("Questionable", "Doubtful", "Out")


def days(count: int, last: pd.Timestamp = END) -> list[str]:
    """``count`` dates, a day apart, the last of them ``last``."""
    return [f"{last - back * DAY:%Y-%m-%d}" for back in reversed(range(count))]


def posted(
    dates: list[str],
    per_day: int = 10,
    over: float = 0.5,
    chance: float = 0.5,
    inside: float = 0.8,
    market: str = "targets",
) -> pd.DataFrame:
    """Posted lines: ``per_day`` a date, ``over`` of them gone over, priced at ``chance`` over,
    ``inside`` of their results in the middle of the simulation."""
    rank = np.tile(np.arange(per_day), len(dates))
    day = np.repeat(dates, per_day)
    return pd.DataFrame(
        {
            "game_id": day,
            "Date": day,
            "market": market,
            "Line": 4.5,
            "Result": np.where(rank < round(over * per_day), 6.0, 3.0),
            "P": chance,
            "Odds": 0.5,
            "EV": 5.0,
            "SUM_CDF": np.where(rank < round(inside * per_day), 0.5, 0.97),
            "SUM_PMF": 0.0,
        }
    )


def game_lines(dates: list[str], place: float = 0.5, games: int = 2) -> pd.DataFrame:
    """Each game's total and spread, run at the book's line, the result at ``place`` of the
    simulation."""
    rows = [
        (f"{day} {number}", day, market, "full", "book", 40.0, 41.0, place, 0.0)
        for day in dates
        for number in range(games)
        for market in ("total", "spread")
    ]
    columns = [
        "game_id",
        "Date",
        "market",
        "segment",
        "run",
        "Line",
        "Result",
        "SUM_CDF",
        "SUM_PMF",
    ]
    return pd.DataFrame(rows, columns=columns)


# A team game's real box, and a simulation of it that matches.
BOX = {
    "attempts": 35.0,
    "completions": 22.0,
    "passing yards": 240.0,
    "sacks taken": 2.0,
    "carries": 25.0,
    "rushing yards": 100.0,
}


def team_box(dates: list[str], games: int = 2, **simulated) -> pd.DataFrame:
    """Each team game's stats, simulated as ``BOX`` but for ``simulated``."""
    rows = [
        (f"{day} {number}", day, side, stat, (BOX | simulated)[stat], BOX[stat], "NFL")
        for day in dates
        for number in range(games)
        for side in ("away", "home")
        for stat in BOX
    ]
    columns = ["game_id", "Date", "side", "stat", "EV", "Result", "league"]
    return pd.DataFrame(rows, columns=columns)


def frames(**held) -> dict[str, pd.DataFrame]:
    """Replay frames, each empty but those given."""
    return {name: held.get(name, pd.DataFrame()) for name in monitor.FRAMES}


def judged(rows: pd.DataFrame, check: str, scope: str = "") -> pd.Series:
    (row,) = rows[(rows["check"] == check) & (rows["scope"] == scope)].to_dict("records")
    return pd.Series(row)


def test_a_bias_past_its_limit_in_two_windows_a_week_apart_is_a_developers():
    rows = drift(frames(posted=posted(days(49), over=0.4)), END)

    row = judged(rows, "posted bias", "targets")
    assert row["family"] == "drift" and row["status"] == "developer"
    # The simulation called a coin flip what went over 4 times in 10, over 42 days' lines.
    assert row["value"] == pytest.approx(0.1) and row["n"] == 420
    assert row["limit"] == 0.04 and row["z"] > 3
    assert "targets" in row["detail"]


@pytest.mark.parametrize(
    ("earlier", "recent"),
    [
        # Nothing a week ago to breach the same way.
        (None, posted(days(6), per_day=30, over=0.0)),
        # A window a week earlier that breached nothing.
        (posted(days(42, END - 7 * DAY), per_day=4), posted(days(7), per_day=100, over=0.0)),
        # One that breached the other way.
        (
            posted(days(42, END - 7 * DAY), per_day=20, over=0.6),
            posted(days(7), per_day=300, over=0.0),
        ),
    ],
    ids=["no-earlier-rows", "earlier-within", "earlier-the-other-way"],
)
def test_a_bias_past_its_limit_in_this_window_alone_is_a_watch(earlier, recent):
    lines = recent if earlier is None else pd.concat([earlier, recent], ignore_index=True)

    row = judged(drift(frames(posted=lines), END), "posted bias", "targets")

    assert row["status"] == "watch" and row["value"] > 0.04 and row["z"] > 3


@pytest.mark.parametrize(
    ("lines", "status"),
    [
        (posted(days(14), over=0.3), "waiting"),
        # One date's lines cannot say how far another's would move them.
        (posted(days(1), per_day=200, over=0.3), "waiting"),
        # Three points off is within the limit.
        (posted(days(49), chance=0.53), "ok"),
        # Ten points off, but whole dates go all over or all under, and weigh as one.
        (
            pd.concat(
                [
                    posted(days(49)[::2], over=1.0, chance=0.45),
                    posted(days(49)[1::2], over=0.0, chance=0.35),
                ],
                ignore_index=True,
            ),
            "ok",
        ),
    ],
    ids=["too-few-lines", "one-date", "within", "not-past-the-noise"],
)
def test_a_bias_the_window_cannot_pin_down_is_no_breach(lines, status):
    assert judged(drift(frames(posted=lines), END), "posted bias", "targets")["status"] == status


def test_a_push_is_half_an_over():
    lines = posted(days(49)).assign(Result=4.5)

    row = judged(drift(frames(posted=lines), END), "posted bias", "targets")

    assert row["value"] == 0.0 and row["status"] == "ok"


def test_coverage_reads_each_result_over_the_share_of_the_simulation_it_took():
    # Each result took the games from .85 to .95 of the simulated ones: half its share lies
    # in the middle four fifths.
    lines = posted(days(49)).assign(SUM_CDF=0.95, SUM_PMF=0.1)
    short = posted(days(49), inside=0.6, market="receptions")
    unpriced = posted(days(49), market="carries").assign(P=np.nan, SUM_CDF=np.nan)

    rows = drift(frames(posted=pd.concat([lines, short, unpriced], ignore_index=True)), END)

    assert judged(rows, "posted 80% coverage", "targets")["value"] == pytest.approx(0.5 - 0.8)
    row = judged(rows, "posted 80% coverage", "receptions")
    assert row["value"] == pytest.approx(0.6 - 0.8) and row["status"] == "developer"
    # A line the simulation could not price judges nothing.
    assert "carries" not in rows["scope"].tolist()


def test_the_games_own_spread_of_totals_and_spreads_is_watched_at_the_books_line():
    held = game_lines(days(49), place=0.97)
    unread = pd.concat(
        [
            held.assign(run="own"),
            held.assign(segment="first"),
            held.assign(market="moneyline"),
            # A game no book quoted.
            held.assign(Line=np.nan),
        ]
    ).assign(SUM_CDF=0.5)

    rows = drift(frames(lines=pd.concat([held, unread], ignore_index=True)), END)

    for scope in ("total", "spread"):
        wide = judged(rows, "game 80% coverage", scope)
        assert wide["value"] == pytest.approx(-0.8) and wide["n"] == 84
        assert wide["status"] == "developer" and wide["limit"] == 0.08
        # The middle half is never a developer's.
        narrow = judged(rows, "game 50% coverage", scope)
        assert narrow["value"] == pytest.approx(-0.5) and narrow["status"] == "watch"
    few = drift(frames(lines=game_lines(days(49), games=1).iloc[-40:]), END)
    assert judged(few, "game 80% coverage", "total")["status"] == "waiting"


def test_a_team_rate_is_the_simulations_window_over_the_real_one_less_one():
    # Simulated carries gain a tenth more, and the simulation throws four more times a game.
    box = team_box(days(49), **{"rushing yards": 110.0, "attempts": 39.0, "completions": 24.51})

    rows = drift(frames(teams=box), END)

    carry = judged(rows, "team rate", "yards per carry")
    assert carry["value"] == pytest.approx(0.1) and carry["status"] == "developer"
    assert carry["n"] == 84 and carry["limit"] == 0.05
    plays = judged(rows, "team rate", "plays per team game")
    assert plays["value"] == pytest.approx(66.0 / 62.0 - 1) and plays["status"] == "developer"
    share = judged(rows, "team rate", "pass share")
    assert share["value"] == pytest.approx((41 / 66) / (37 / 62) - 1) and share["status"] == "ok"
    sacks = judged(rows, "team rate", "sack rate")
    assert sacks["value"] == pytest.approx((2 / 41) / (2 / 37) - 1)
    assert judged(rows, "team rate", "completion rate")["status"] == "ok"
    assert set(rows.loc[rows["check"] == "team rate", "scope"]) == set(walk.TEAM_RATES)


def test_a_team_rates_noise_is_its_ratios_resampled_by_game_date():
    rng = np.random.default_rng(2)
    box = team_box(days(42), games=3)
    # Each date its own real running game, so the ratio moves from one resample to the next.
    scale = dict(zip(days(42), rng.uniform(0.6, 1.4, 42), strict=True))
    rushed = box["stat"] == "rushing yards"
    box.loc[rushed, "Result"] *= box.loc[rushed, "Date"].map(scale) * rng.uniform(0.8, 1.2, 252)

    row = judged(drift(frames(teams=box), END), "team rate", "yards per carry")

    yards = box[rushed].groupby("Date")[["EV", "Result"]].sum()
    ratio = yards["EV"].sum() / yards["Result"].sum() - 1
    assert row["value"] == pytest.approx(ratio)
    picks = rng.integers(0, len(yards), (4000, len(yards)))
    simulated, real = (yards[column].to_numpy()[picks].sum(axis=1) for column in ("EV", "Result"))
    assert row["value"] / row["z"] == pytest.approx((simulated / real).std(), rel=0.1)


def test_what_is_only_shown_is_never_judged():
    lines = posted(days(49), over=0.3, chance=0.4).assign(Odds=0.7, EV=5.5)
    games = pd.DataFrame(
        {"game_id": days(49), "Date": days(49), "book": 20.0, "own": 23.0, "posted_lines": 10}
    )

    rows = drift(frames(posted=lines, games=games), END)

    shown = rows[rows["status"] == "info"]
    assert shown[["limit", "z"]].isna().all().all()
    # The book had the under at .7: over 0.3 of the time, a Brier score of .21.
    brier = judged(shown, "posted Brier less book's", "targets")
    assert brier["value"] == pytest.approx((0.7 * 0.16 + 0.3 * 0.36) - 0.21)
    error = judged(shown, "posted mean error", "targets")
    assert error["value"] == pytest.approx(5.5 - (0.3 * 6 + 0.7 * 3)) and error["n"] == 420
    own = judged(shown, "own team totals less book's")
    assert own["value"] == pytest.approx(3.0) and own["n"] == 42


def test_a_game_replayed_twice_is_read_as_its_newest_replay_logged():
    biased, mended = posted(days(49), over=0.0), posted(days(49))
    stamps = [NOW - DAY, NOW, NOW + DAY]
    lines = pd.concat(
        [
            biased.assign(replayed_at=stamps[0]),
            mended.assign(replayed_at=stamps[1]),
            # A replay that died before its log: nothing it wrote counts.
            biased.assign(replayed_at=stamps[2]),
        ],
        ignore_index=True,
    )
    games = pd.DataFrame(
        {"game_id": days(49) * 2, "Date": days(49) * 2, "replayed_at": np.repeat(stamps[:2], 49)}
    )

    row = judged(drift(frames(posted=lines, games=games), END), "posted bias", "targets")

    assert row["value"] == 0.0 and row["n"] == 420


def test_what_a_first_replay_wrote_before_it_died_counts_for_nothing():
    died = {"replayed_at": NOW}
    held = frames(
        posted=posted(days(49), over=0.0).assign(**died),
        teams=team_box(days(49), **{"rushing yards": 150.0}).assign(**died),
    )

    rows = drift(held, END)

    assert "targets" not in rows["scope"].tolist()
    assert "team rate" not in rows["check"].tolist()


def test_a_walks_frames_which_hold_no_team_box_or_stamp_are_judged():
    held = {"posted": posted(days(49), over=0.4), "lines": game_lines(days(49)), "games": days(49)}
    held["games"] = pd.DataFrame({"game_id": days(49), "Date": days(49), "book": 20.0, "own": 21.0})

    rows = drift(held, END)

    assert judged(rows, "posted bias", "targets")["status"] == "developer"
    assert judged(rows, "game 80% coverage", "total")["n"] == 84
    assert judged(rows, "own team totals less book's")["value"] == 1.0
    assert "team rate" not in rows["check"].tolist()


def test_a_team_rate_with_no_game_in_the_window_waits():
    rows = drift(frames(teams=team_box(days(10, END - 60 * DAY))), END)

    waiting = rows[rows["check"] == "team rate"]
    assert set(waiting["scope"]) == set(walk.TEAM_RATES)
    assert (waiting["status"] == "waiting").all() and (waiting["n"] == 0).all()


def test_a_night_before_any_replay_waits():
    rows = drift(frames(), END)

    assert (rows["status"] == "waiting").sum() == 4 and (rows["n"] == 0).all()
    assert set(rows["status"]) == {"waiting", "info"}
    # A dashboard prints the sentence as it stands.
    assert not rows["detail"].str.contains("nan").any()


def scheduled(date: str, number: int = 0) -> Game:
    return Game("NFL", f"{date} {number}", pd.Timestamp(date), 2026, "AWY", "HOM")


GAMES = [scheduled("2026-11-29"), scheduled("2026-12-06"), scheduled("2026-12-13")]
PLAYED = [game.game_id for game in GAMES[:2]]


def stored(games: list[str], weather: list[bool]) -> pd.DataFrame:
    dates = pd.to_datetime([game.split()[0] for game in games])
    return pd.DataFrame({"game_id": games, "game_date": dates, "weather": weather})


def replay_log(games: list[str], lines: int = 10, priced: int = 9) -> dict[str, pd.DataFrame]:
    """Replays of ``games``: ``lines`` posted lines each, ``priced`` of them priced."""
    dates = [game.split()[0] for game in games]
    log = pd.DataFrame({"game_id": games, "Date": dates, "posted_lines": lines, "replayed_at": NOW})
    rows = pd.DataFrame(
        {"game_id": np.repeat(games, priced), "Date": np.repeat(dates, priced)}
    ).assign(P=0.5, replayed_at=NOW)
    return frames(games=log, posted=rows)


def refits(*bounds: tuple[str, str, list[bool]]) -> pd.DataFrame:
    """The settings record: per setting and group, whether each refit left it at a range end."""
    rows = [
        (NOW - (len(held) - at) * 7 * DAY, "NFL", setting, group, 0.5, bound)
        for setting, group, held in bounds
        for at, bound in enumerate(held)
    ]
    columns = ["time", "league", "setting", "group", "value", "at_bound"]
    return pd.DataFrame(rows[::-1], columns=columns)


# A night on which nothing is wrong.
SOUND = Facts(
    now=NOW,
    failures=pd.DataFrame(columns=failures.COLUMNS).astype({"time": "datetime64[ns]"}),
    table={"layout": 1, "fitted_at": "2026-12-02T08:00:00", "through": "2026-11-30"},
    games=GAMES,
    stored=stored(PLAYED, [True, True]),
    offers=pd.DataFrame({"Sim Prob": [0.5] * 32 + [np.nan] * 8}),
    statuses=pd.Series(["Questionable", "Out"]),
    known=KNOWN,
    replays=replay_log(PLAYED),
    fits=refits(("home_edge", "", [False, False]), ("prior", "WR", [True, True])),
)


def failed(*failures_ago: tuple[str, str, float]) -> pd.DataFrame:
    """Failures of each step with a kind, so many hours before the check."""
    rows = [(NOW - hours * HOUR, "NFL", step, kind, "boom") for step, kind, hours in failures_ago]
    return pd.DataFrame(rows, columns=failures.COLUMNS)


def found(**changed) -> pd.DataFrame:
    return plumbing(replace(SOUND, **changed))


def test_a_sound_night_finds_nothing_wrong():
    rows = plumbing(SOUND)

    assert set(rows["status"]) == {"ok"}
    assert (rows["family"] == "plumbing").all() and rows["detail"].str.len().gt(0).all()
    assert rows["check"].tolist() == [
        "failures",
        "table age",
        "period store",
        "offers priced",
        "injury statuses",
        "games not replayed",
        "posted lines unpriced",
        "weather history",
        "settings at a range end",
    ]


@pytest.mark.parametrize(
    ("recorded", "statuses"),
    [
        # Older than the 36 hours looked back.
        ([("fill_league", "KeyError", 37)], {"": "ok"}),
        ([("fill_league", "KeyError", 30)], {"fill_league": "watch"}),
        # A step that failed one night and the night before it.
        (
            [("fill_league", "KeyError", 2), ("fill_league", "OSError", 26)],
            {"fill_league": "developer"},
        ),
        # Twice in one night, or two steps once each.
        (
            [("fill_league", "KeyError", 2), ("fill_league", "KeyError", 3)],
            {"fill_league": "watch"},
        ),
        (
            [("fill_league", "KeyError", 2), ("prewarm_league", "KeyError", 26)],
            {"fill_league": "watch", "prewarm_league": "watch"},
        ),
        # A refit that refused its own table needs someone at once.
        ([("refit_if_due", "RefitRefused", 20)], {"refit_if_due": "developer"}),
        # A step run after the night's clock is read: last night's is under a day old.
        (
            [("replay_league", "KeyError", -0.2), ("replay_league", "KeyError", 23.8)],
            {"replay_league": "developer"},
        ),
        # Every scoring run of one day alone.
        (
            [("stamp_league", "KeyError", hours) for hours in (6, 12, 18)],
            {"stamp_league": "watch"},
        ),
    ],
    ids=[
        "too-old",
        "once",
        "two-nights",
        "twice-a-night",
        "two-steps",
        "refused-refit",
        "two-nights-after-the-clock",
        "one-days-scoring-runs",
    ],
)
def test_a_failed_step_is_a_watch_and_a_persisting_one_or_a_refused_refit_a_developers(
    recorded, statuses
):
    rows = found(failures=failed(*recorded)).query("check == 'failures'")

    assert dict(zip(rows["scope"], rows["status"], strict=True)) == statuses


@pytest.mark.parametrize(
    ("table", "status"),
    [
        ({"fitted_at": "2026-11-30T08:30:00"}, "ok"),
        ({"fitted_at": "2026-11-30T08:29:00"}, "watch"),
        ({"fitted_at": "2026-11-23T08:30:00"}, "watch"),
        ({"fitted_at": "2026-11-23T08:29:00"}, "developer"),
        # A table from before its fit was stamped is as old as the games it read.
        ({"fitted_at": None, "through": "2026-11-20"}, "developer"),
        # Every stored game read, however long ago.
        ({"fitted_at": "2026-10-01T08:00:00", "through": "2026-12-06"}, "ok"),
    ],
    ids=["nine-days", "over-nine", "sixteen", "over-sixteen", "unstamped", "nothing-unread"],
)
def test_a_table_that_leaves_games_unread_ages(table, status):
    assert judged(found(table=SOUND.table | table), "table age")["status"] == status


def test_no_table_is_a_developers_only_with_a_game_in_a_week():
    assert judged(found(table=None), "table age")["status"] == "developer"
    later = [scheduled("2026-12-17")]
    assert judged(found(table=None, games=later), "table age")["status"] == "ok"


@pytest.mark.parametrize(
    ("date", "status"),
    [
        ("2026-12-07", "ok"),
        ("2026-12-06", "watch"),
        ("2026-12-03", "watch"),
        ("2026-12-02", "developer"),
    ],
    ids=["two-days", "three", "six", "seven"],
)
def test_a_game_the_period_store_lacks_ages(date, status):
    games = [scheduled(date, 9), *GAMES]

    row = judged(found(games=games), "period store")

    assert row["status"] == status and row["n"] == 1 and date in row["detail"]


@pytest.mark.parametrize(
    ("priced", "offers", "status"),
    [(19, 19, "waiting"), (10, 20, "ok"), (9, 20, "watch"), (2, 20, "watch"), (1, 20, "developer")],
    ids=["too-few", "half", "under-half", "a-tenth", "under-a-tenth"],
)
def test_current_offers_without_a_sim_prob_are_a_watch(priced, offers, status):
    held = pd.DataFrame({"Sim Prob": [0.5] * priced + [np.nan] * (offers - priced)})

    row = judged(found(offers=held), "offers priced")

    assert row["status"] == status and row["n"] == offers


def test_an_injury_status_the_roster_has_not_seen_is_named():
    held = pd.Series(["Questionable", "PUP", "PUP", "Day-To-Day"])

    rows = found(statuses=held).query("check == 'injury statuses'")

    assert dict(zip(rows["scope"], rows["status"], strict=True)) == {
        "Day-To-Day": "watch",
        "PUP": "watch",
    }
    assert judged(rows, "injury statuses", "PUP")["value"] == 2
    none = found(statuses=pd.Series([], dtype=object))
    assert judged(none, "injury statuses")["status"] == "waiting"


@pytest.mark.parametrize(
    ("date", "status"),
    [("2026-12-02", "watch"), ("2026-12-03", "ok")],
    ids=["a-week", "six-days"],
)
def test_a_finished_game_not_replayed_in_a_week_is_a_watch(date, status):
    games = [scheduled(date, 9), *GAMES]
    held = stored([f"{date} 9", *PLAYED], [True] * 3)

    row = judged(found(games=games, stored=held), "games not replayed")

    assert row["status"] == status


def test_no_finished_game_old_enough_to_have_been_replayed_waits():
    assert judged(found(games=GAMES[2:]), "games not replayed")["status"] == "waiting"


@pytest.mark.parametrize(
    ("replays", "status"),
    [
        (replay_log(PLAYED, lines=10, priced=8), "ok"),
        (replay_log(PLAYED, lines=10, priced=7), "watch"),
        (replay_log(PLAYED, lines=0, priced=0), "waiting"),
        # A game older than the window is no part of its share.
        (
            frames(
                **{
                    name: pd.concat(
                        [replay_log(PLAYED)[name], replay_log(["2026-10-27 0"], priced=0)[name]]
                    )
                    for name in ("games", "posted")
                }
            ),
            "ok",
        ),
    ],
    ids=["a-fifth", "over-a-fifth", "none-posted", "before-the-window"],
)
def test_posted_lines_going_unpriced_are_a_watch(replays, status):
    row = judged(found(replays=replays), "posted lines unpriced")

    assert row["status"] == status


@pytest.mark.parametrize(
    ("games", "weather", "status"),
    [
        (["2026-11-15 0", "2026-12-06 0"], [True, False], "ok"),
        (["2026-11-14 0", "2026-12-06 0"], [True, False], "watch"),
        (["2026-12-06 0"], [False], "watch"),
        ([], [], "waiting"),
    ],
    ids=["three-weeks", "over", "none-held", "nothing-stored"],
)
def test_a_weather_history_far_behind_the_period_store_is_a_watch(games, weather, status):
    row = judged(found(stored=stored(games, weather)), "weather history")

    assert row["status"] == status


def test_a_setting_that_came_to_rest_at_an_end_of_its_range_is_flagged_as_it_stays():
    held = refits(
        ("home_edge", "", [False, True]),
        ("book_weight", "", [False, True, True, True]),
        ("prior", "WR", [True, True, True]),
        ("prior", "RB", [True, False]),
        ("half_life", "team", [False, True, True]),
    )

    rows = found(fits=held).query("check == 'settings at a range end'")

    assert dict(zip(rows["scope"], rows["status"], strict=True)) == {
        "book_weight": "developer",
        "half_life team": "watch",
        "home_edge": "watch",
    }
    assert judged(rows, "settings at a range end", "book_weight")["value"] == 3
    unrecorded = found(fits=held.iloc[:0])
    assert judged(unrecorded, "settings at a range end")["status"] == "waiting"


@pytest.fixture
def season(tmp_path, monkeypatch):
    """The made-up league with a table, a store, current offers and a report, files on
    ``tmp_path``."""
    world = World()
    world.held_fit = lambda: dict(SOUND.table)
    held = pd.DataFrame(
        {"game_id": ["early", "late"], "game_date": [EARLY.date, LATE.date], "weather": True}
    )
    world.stored_games = lambda: held
    world.KNOWN_STATUSES = KNOWN

    def played(league, game, players):
        box = np.tile([50.0, 12.0], (len(players), 1))
        return validate.Past(
            box=box,
            first_box=box // 2,
            score=np.array([17.0, 24.0]),
            first_score=np.array([7.0, 10.0]),
            appeared=np.ones(len(players), dtype=bool),
            book=None,
            home_win=np.nan,
            offers=pd.DataFrame(),
        )

    rates = {"yards per carry": (("rushing yards",), ("carries",))}
    monkeypatch.setattr(simulation, "LEAGUES", {"NFL": world})
    monkeypatch.setattr(report, "WALKS", {"NFL": SimpleNamespace(played=played, TEAM_RATES=rates)})
    monkeypatch.setattr(monitor, "SIM_REPLAY_DIR", tmp_path / "sim_replay")
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    monkeypatch.setattr(health, "SIM_HEALTH_PATH", tmp_path / "sim_health.parquet")
    monkeypatch.setattr(health, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(health, "CURRENT_OFFERS_PATH", tmp_path / "current_offers.parquet")
    monkeypatch.setattr(inputs, "INJURY_CAPTURE_DIR", tmp_path / "injuries")
    offers = pd.DataFrame(
        {
            "League": ["NFL"] * 22 + ["NBA", "NFL", "NFL"],
            "Date": ["2026-12-13"] * 22 + ["2026-12-13", "2026-12-08", "2026-12-13"],
            "Market Level": ["player"] * 24 + ["team"],
            "Sim Prob": [np.nan] * 21 + [0.5] + [0.5] * 3,
        }
    )
    offers.to_parquet(tmp_path / "current_offers.parquet")
    return world


def test_a_nights_check_keeps_its_rows_and_names_what_needs_looking_at(season):
    history = pd.DataFrame(
        columns=["League", "Date", "Team", "Player", "Market", "Market Level", "Line", "Bet",
                 "Book Prob", "Alt Line", "Actual", "Scored At"]
    ).astype({"Player": str, "Scored At": "datetime64[ns]"})  # fmt: skip
    monitor.replay_finished({"NFL": season.stats()}, history, season, NOW)

    line = health.check({"NFL": season.stats()}, NOW)

    rows = pd.read_parquet(health.SIM_HEALTH_PATH)
    assert rows.columns.tolist() == [
        "checked_at", "league", "family", "check", "scope", "value", "limit", "z", "n", "status",
        "detail",
    ]  # fmt: skip
    assert (rows["checked_at"] == NOW).all() and (rows["league"] == "NFL").all()
    assert set(rows["family"]) == {"drift", "plumbing"}
    assert rows.query("check == 'team rate'")["scope"].tolist() == ["yards per carry"]
    # Of 22 offers of games from today on, one carries a Sim Prob; the made-up league has no
    # injury report captured and has recorded no refit.
    assert judged(rows, "offers priced")[["value", "n"]].tolist() == [pytest.approx(1 / 22), 22]
    assert line.startswith("Simulation health: NFL developer: offers priced")
    assert "watch" not in line

    later = health.check({"NFL": season.stats()}, NOW + DAY)
    assert pd.read_parquet(health.SIM_HEALTH_PATH)["checked_at"].nunique() == 2
    assert later.startswith("Simulation health: NFL")


def test_a_season_with_no_schedule_is_recorded_as_a_failed_step(season, monkeypatch):
    monkeypatch.setattr(season, "games", lambda stat_data: [])
    # The record stamps a failure with the clock, as a night's own run would.
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)

    line = health.check({"NFL": season.stats()}, now)

    assert failures.recorded()["step"].tolist() == ["season_games"]
    rows = pd.read_parquet(health.SIM_HEALTH_PATH)
    assert judged(rows, "failures", "season_games")["status"] == "watch"
    assert judged(rows, "period store")["status"] == "waiting"
    assert "failures season_games" in line


def test_a_night_checked_again_keeps_only_the_later_rows(season):
    health.check({"NFL": season.stats()}, NOW)
    first = pd.read_parquet(health.SIM_HEALTH_PATH)

    health.check({"NFL": season.stats()}, NOW + HOUR)

    rows = pd.read_parquet(health.SIM_HEALTH_PATH)
    assert len(rows) == len(first) and (rows["checked_at"] == NOW + HOUR).all()


def test_a_league_whose_check_fails_is_recorded_and_costs_the_night_nothing(season, monkeypatch):
    monkeypatch.setattr(season, "stored_games", lambda: pd.DataFrame(columns=["game_id"]))

    line = health.check({"NFL": season.stats()}, NOW)

    assert line == "Simulation health: NFL could not be checked"
    assert failures.recorded()["step"].tolist() == ["check_league"]
    assert health.check({}, NOW) == "Simulation health: no simulated league loaded"


def test_a_clean_night_is_said_to_be_ok(season, monkeypatch):
    monkeypatch.setattr(health, "drift", lambda frames, end: pd.DataFrame(columns=health.ROW))
    monkeypatch.setattr(health, "plumbing", lambda facts: pd.DataFrame(columns=health.ROW))

    assert health.check({"NFL": season.stats()}, NOW) == "Simulation health: NFL ok"
