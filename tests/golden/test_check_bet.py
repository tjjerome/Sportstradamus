"""Settlement grading of :func:`analysis.check_bet`.

``check_bet`` resolves one parlay row against game logs and returns
``(legs, misses)`` — the grading kernel every resolved-parlay P&L number
downstream depends on. Pinned with synthetic fixtures: Over/Under hit and
miss grading, the push rule (``result == line`` skips the leg entirely),
combo (``" + "``) legs summing both players, and the unresolvable
short-circuits returning NaN — never a graded loss. The game's rows themselves come
from :func:`analysis._gameday_rows_for`, pinned against the whole-log lookup it narrowed.
"""

from __future__ import annotations

import pandas as pd
import pytest

from sportstradamus.analysis import _gameday_rows_for, check_bet


class _FakeStats:
    def __init__(self, gamelog: pd.DataFrame, log_strings: dict[str, str]) -> None:
        self.gamelog = gamelog
        self.log_strings = log_strings


_LS = {"date": "GAME_DATE", "player": "PLAYER_NAME", "team": "TEAM_ABBREVIATION"}


def _nba_stats() -> dict[str, _FakeStats]:
    gamelog = pd.DataFrame(
        {
            "GAME_DATE": ["2025-01-15"] * 3,
            "PLAYER_NAME": ["LeBron James", "Anthony Davis", "Stephen Curry"],
            "TEAM_ABBREVIATION": ["LAL", "LAL", "GSW"],
            "points": [30.0, 10.0, 28.0],
            "assists": [8.0, 3.0, 5.0],
        }
    )
    return {"NBA": _FakeStats(gamelog, _LS)}


def _bet(legs, **overrides) -> pd.Series:
    row = {
        "League": "NBA",
        "Platform": "PrizePicks",
        "Date": "2025-01-15",
        "Game": "LAL/GSW",
        "legs": legs,
    }
    row.update(overrides)
    return pd.Series(row)


def test_grades_over_under_hit_miss_and_skips_push():
    legs = [
        {"player": "LeBron James", "bet": "Over", "line": 25.5, "stat": "points"},  # 30>25.5 hit
        {"player": "Stephen Curry", "bet": "Under", "line": 6.5, "stat": "assists"},  # 5<6.5 hit
        {"player": "Anthony Davis", "bet": "Over", "line": 12.5, "stat": "points"},  # 10<12.5 miss
        {"player": "Stephen Curry", "bet": "Under", "line": 4.5, "stat": "assists"},  # 5>4.5 miss
        {"player": "LeBron James", "bet": "Over", "line": 30, "stat": "points"},  # 30==30 push
    ]
    assert check_bet(_bet(legs), _nba_stats()) == (4, 2)


def test_plus_combo_leg_sums_both_players():
    legs = [
        {
            "player": "LeBron James + Anthony Davis",
            "bet": "Over",
            "line": 35.5,
            "stat": "points",
        }  # 30+10=40 > 35.5
    ]
    assert check_bet(_bet(legs), _nba_stats()) == (1, 0)


def test_league_absent_returns_nan_not_a_loss():
    bet = _bet([{"player": "X", "bet": "Over", "line": 1.5, "stat": "points"}], League="MLB")
    legs, misses = check_bet(bet, _nba_stats())
    assert pd.isna(legs) and pd.isna(misses)


def test_no_gameday_rows_returns_nan_not_a_loss():
    bet = _bet(
        [{"player": "LeBron James", "bet": "Over", "line": 1.5, "stat": "points"}],
        Date="2025-02-01",
    )
    legs, misses = check_bet(bet, _nba_stats())
    assert pd.isna(legs) and pd.isna(misses)


def _naive_gameday_rows(gamelog, ls, date, game):
    """The lookup before it narrowed to the game's teams: the whole log's dates parsed."""
    game_dates = pd.to_datetime(gamelog[ls["date"]]).dt.date
    return gamelog.loc[
        (game_dates == pd.to_datetime(date).date()) & gamelog[ls["team"]].isin(str(game).split("/"))
    ]


@pytest.mark.parametrize(
    ("date", "game"),
    [
        ("2025-01-15", "LAL/GSW"),
        ("2025-01-15", "GSW/BOS"),  # one team played that night
        ("2025-01-16", "BOS/LAL"),
        ("2025-02-01", "LAL/GSW"),  # no game that date
        ("2025-01-15", "NYK/MIA"),  # teams absent from the log
    ],
)
def test_gameday_rows_match_the_whole_log_lookup(date, game):
    gamelog = pd.DataFrame(
        {
            "GAME_DATE": [
                "2025-01-15T00:00:00",
                "2025-01-16T00:00:00",
                "2025-01-15T00:00:00",
                "2025-01-16T00:00:00",
                "2025-01-15T00:00:00",
            ],
            "PLAYER_NAME": [
                "LeBron James",
                "LeBron James",
                "Stephen Curry",
                "Jayson Tatum",
                "Anthony Davis",
            ],
            "TEAM_ABBREVIATION": ["LAL", "LAL", "GSW", "BOS", "LAL"],
            "points": [30.0, 24.0, 28.0, 31.0, 10.0],
        },
        index=[12, 4, 30, 8, 17],
    )

    pd.testing.assert_frame_equal(
        _gameday_rows_for(gamelog, _LS, date, game), _naive_gameday_rows(gamelog, _LS, date, game)
    )
