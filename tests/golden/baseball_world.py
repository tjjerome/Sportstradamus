"""A hand-written MLB game as the stats API's play-by-play gives it, and its gamelog."""

import pandas as pd

from sportstradamus.stats.mlb import StatsMLB

FEED_GAME = 823001
FEED_DAY = "2026-04-10"
# The visitors' five batters and two pitchers, then the home side's.
A1, A2, A3, A4, A5, STARTER_A = 101, 102, 103, 104, 105, 190
H1, H2, H3, H4, H5, STARTER_H, RELIEVER_H = 201, 202, 203, 204, 205, 290, 291
_TEAMS = {
    "AWY": (A1, A2, A3, A4, A5, STARTER_A),
    "HOM": (H1, H2, H3, H4, H5, STARTER_H, RELIEVER_H),
}
# Each player's gamelog counts in the game; a stat left out is 0.
_BOX = {
    A1: {"plateAppearances": 1, "walks": 1, "runs": 1, "stolen bases": 1},
    A2: {"plateAppearances": 1, "singles": 1, "rbi": 1},
    A3: {"plateAppearances": 1, "batter strikeouts": 1},
    A4: {"plateAppearances": 1, "home runs": 1, "runs": 1, "rbi": 1},
    A5: {"plateAppearances": 1},
    STARTER_A: {
        "batters faced": 4, "walks allowed": 1, "hits allowed": 1, "pitching outs": 3,
        "pitches thrown": 9, "runs allowed": 1,
    },
    H1: {"plateAppearances": 1, "doubles": 1, "runs": 1},
    H2: {"plateAppearances": 1, "walks": 1},
    H3: {"plateAppearances": 1},
    H4: {"plateAppearances": 1},
    STARTER_H: {
        "batters faced": 4, "pitcher strikeouts": 1, "walks allowed": 1, "hits allowed": 2,
        "home runs allowed": 1, "pitching outs": 2, "pitches thrown": 12, "runs allowed": 2,
    },
    RELIEVER_H: {"batters faced": 1, "pitching outs": 1, "pitches thrown": 1},
}  # fmt: skip
_COUNTS = (
    "plateAppearances", "batter strikeouts", "walks", "singles", "doubles", "triples",
    "home runs", "runs", "rbi", "stolen bases", "batters faced", "pitcher strikeouts",
    "walks allowed", "hits allowed", "home runs allowed", "pitching outs", "pitches thrown",
    "runs allowed",
)  # fmt: skip
_PITCH = {"isPitch": True, "details": {}}


def _action(kind: str, player: int, **more) -> dict:
    return {"isPitch": False, "details": {"eventType": kind}, "player": {"id": player}, **more}


def _move(runner, origin, end, at, kind, reason=None, out=False, charged=None) -> dict:
    """One runner's step on the event ``at`` of a play: from ``origin`` to ``end``."""
    return {
        "movement": {"originBase": origin, "start": origin, "end": end, "isOut": out},
        "details": {
            "eventType": kind,
            "movementReason": reason,
            "runner": {"id": runner},
            "responsiblePitcher": charged and {"id": charged},
            "playIndex": at,
        },
    }


def _play(index, top, batter, pitcher, kind, events, runners, outs, score, post=(), rbi=0) -> dict:
    """A play of the first inning: ``post`` is who it leaves on first, second and third."""
    bases = zip(("postOnFirst", "postOnSecond", "postOnThird"), post, strict=False)
    return {
        "atBatIndex": index,
        "about": {
            "inning": 1,
            "isTopInning": top,
            "startTime": f"2026-04-10T23:{10 + index}:00.000Z",
        },
        "matchup": {
            "batter": {"id": batter},
            "pitcher": {"id": pitcher},
            "batSide": {"code": "L" if batter % 2 else "R"},
            "pitchHand": {"code": "R"},
            **{name: {"id": runner} for name, runner in bases if runner},
        },
        "result": {"eventType": kind, "rbi": rbi, "awayScore": score[0], "homeScore": score[1]},
        "count": {"outs": outs},
        "playEvents": events,
        "runners": runners,
    }


def feed_payload() -> dict:
    """One inning a side that holds each kind of play the parse tells apart.

    The visitors: a walk; a steal of second, then a single that scores the runner; a strikeout
    with the runner caught stealing on the third strike; a home run; and, a new pitcher in, a
    fly out. The home side: a double; a wild pitch, then a hit batter; a double play a run
    scores on; a batter safe on an error; and a runner caught stealing for the third out with
    the next batter two pitches in.
    """
    steal, wild = _action("stolen_base_2b", A1), _action("wild_pitch", H1)
    change = _action("pitching_substitution", RELIEVER_H, replacedPlayer={"id": STARTER_H})
    return {
        "allPlays": [
            _play(0, True, A1, STARTER_H, "walk", [_PITCH] * 4, [_move(A1, None, "1B", 3, "walk")], 0, (0, 0), (A1,)),
            _play(
                1, True, A2, STARTER_H, "single", [_PITCH, steal, _PITCH],
                [
                    _move(A1, "1B", "2B", 1, "stolen_base_2b", "r_stolen_base_2b"),
                    _move(A2, None, "1B", 2, "single"),
                    _move(A1, "2B", "score", 2, "single", "r_adv_play", charged=STARTER_H),
                ],
                0, (1, 0), (A2,), rbi=1,
            ),
            _play(
                2, True, A3, STARTER_H, "strikeout_double_play", [_PITCH] * 3,
                [
                    _move(A3, None, None, 2, "strikeout_double_play", out=True),
                    _move(A2, "1B", None, 2, "caught_stealing_2b", "r_caught_stealing_2b", out=True),
                ],
                2, (1, 0),
            ),
            _play(3, True, A4, STARTER_H, "home_run", [_PITCH] * 3, [_move(A4, None, "score", 2, "home_run", charged=STARTER_H)], 2, (2, 0), rbi=1),
            _play(4, True, A5, RELIEVER_H, "field_out", [change, _PITCH], [_move(A5, None, None, 1, "field_out", out=True)], 3, (2, 0)),
            _play(5, False, H1, STARTER_A, "double", [_PITCH] * 2, [_move(H1, None, "2B", 1, "double")], 0, (2, 0), (None, H1)),
            _play(
                6, False, H2, STARTER_A, "hit_by_pitch", [_PITCH, wild, _PITCH],
                [_move(H1, "2B", "3B", 1, "wild_pitch", "r_adv_play"), _move(H2, None, "1B", 2, "hit_by_pitch")],
                0, (2, 0), (H2, None, H1),
            ),
            _play(
                7, False, H3, STARTER_A, "grounded_into_double_play", [_PITCH],
                [
                    _move(H3, None, None, 0, "grounded_into_double_play", out=True),
                    _move(H2, "1B", None, 0, "grounded_into_double_play", "r_force_out", out=True),
                    _move(H1, "3B", "score", 0, "grounded_into_double_play", "r_adv_play", charged=STARTER_A),
                ],
                2, (2, 1),
            ),
            _play(8, False, H4, STARTER_A, "field_error", [_PITCH] * 2, [_move(H4, None, "1B", 1, "field_error")], 2, (2, 1), (H4,)),
            _play(
                9, False, H5, STARTER_A, "caught_stealing_2b", [_PITCH, _PITCH, _action("caught_stealing_2b", H4)],
                [_move(H4, "1B", None, 2, "caught_stealing_2b", "r_caught_stealing_2b", out=True)],
                3, (2, 1),
            ),
        ]
    }  # fmt: skip


def feed_gamelog(*games: int) -> pd.DataFrame:
    """The hand-written game's gamelog rows, under each id of ``games``."""
    return pd.DataFrame(
        [
            {
                "gameId": game,
                "gameDate": FEED_DAY,
                "playerId": player,
                "playerName": f"Player {player}",
                "team": team,
                "home": team == "HOM",
                **dict.fromkeys(_COUNTS, 0),
                **_BOX.get(player, {}),
            }
            for game in games or (FEED_GAME,)
            for team, players in _TEAMS.items()
            for player in players
        ]
    )


def loaded(gamelog: pd.DataFrame) -> dict[str, StatsMLB]:
    """Reflect's stats for MLB: its ``Stats`` with ``gamelog`` loaded."""
    stats = StatsMLB()
    stats.gamelog = gamelog
    return {"MLB": stats}
