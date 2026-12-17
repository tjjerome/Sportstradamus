"""A made-up hockey matchup and the feed of a hand-written game, for the simulation's tests."""

import pandas as pd

from sportstradamus.stats import StatsNHL

FEED_GAME, FEED_DAY = 2025020601, "2026-01-10"
TOR, BOS = 10, 6
MATTHEWS, NYLANDER, RIELLY, WOLL = 8479318, 8477939, 8476853, 8479361
PASTRNAK, MCAVOY, SWAYMAN = 8477956, 8479325, 8480280
_PEOPLE = {
    MATTHEWS: ("Auston Matthews", "TOR", "C"),
    NYLANDER: ("William Nylander", "TOR", "W"),
    RIELLY: ("Morgan Rielly", "TOR", "D"),
    WOLL: ("Joseph Woll", "TOR", "G"),
    PASTRNAK: ("David Pastrnak", "BOS", "W"),
    MCAVOY: ("Charlie McAvoy", "BOS", "D"),
    SWAYMAN: ("Jeremy Swayman", "BOS", "G"),
}
# The gamelog's counts of the hand-written game, by player: those it sums to.
_BOX = {
    MATTHEWS: {"goals": 2, "shots": 3, "faceOffWins": 1},
    NYLANDER: {"assists": 2, "shots": 1, "hits": 1},
    RIELLY: {"assists": 1, "blocked": 1},
    WOLL: {"saves": 1, "goalsAgainst": 1},
    PASTRNAK: {"goals": 2, "shots": 3},
    MCAVOY: {"assists": 1},
    SWAYMAN: {"saves": 2, "goalsAgainst": 2},
}


def _play(order: int, period: int, clock: str, kind: str, situation: str = "1551", **details):
    ended = {4: "OT", 5: "SO"}.get(period, "REG")
    return {
        "sortOrder": order,
        "periodDescriptor": {"number": period, "periodType": ended},
        "timeInPeriod": clock,
        "situationCode": situation,
        "typeDescKey": kind,
        "details": details,
    }


def feed_payload(game: int = FEED_GAME) -> dict:
    """api-web's play-by-play of Boston at Toronto, trimmed to the keys the parse reads.

    Toronto wins 3-2 in a shootout. Matthews scores on the power play, Pastrnak evens it and
    puts Boston ahead into an empty net, and Matthews levels it with the net empty. A shot of
    Pastrnak's hits his own teammate, another is blocked, and each side tries the shootout.
    """
    toronto, boston = {"eventOwnerTeamId": TOR}, {"eventOwnerTeamId": BOS}
    plays = [
        _play(1, 1, "00:00", "period-start"),
        _play(
            2, 1, "00:00", "faceoff", winningPlayerId=MATTHEWS, losingPlayerId=PASTRNAK, **toronto
        ),
        _play(3, 1, "03:10", "stoppage", reason="icing"),
        _play(4, 1, "05:00", "penalty", typeCode="MIN", descKey="hooking", duration=2,
              committedByPlayerId=MCAVOY, drawnByPlayerId=NYLANDER, **boston),
        _play(5, 1, "05:40", "shot-on-goal", "1451", shootingPlayerId=NYLANDER,
              goalieInNetId=SWAYMAN, **toronto),
        _play(6, 1, "06:15", "goal", "1451", scoringPlayerId=MATTHEWS, assist1PlayerId=NYLANDER,
              assist2PlayerId=RIELLY, goalieInNetId=SWAYMAN, **toronto),
        _play(7, 1, "20:00", "period-end"),
        _play(8, 2, "01:00", "hit", hittingPlayerId=NYLANDER, hitteePlayerId=MCAVOY, **toronto),
        _play(9, 2, "02:30", "blocked-shot", shootingPlayerId=PASTRNAK, blockingPlayerId=RIELLY,
              reason="blocked", **boston),
        _play(10, 2, "02:50", "blocked-shot", shootingPlayerId=PASTRNAK, blockingPlayerId=MCAVOY,
              reason="teammate-blocked", **boston),
        _play(11, 2, "04:00", "goal", scoringPlayerId=PASTRNAK, assist1PlayerId=MCAVOY,
              goalieInNetId=WOLL, **boston),
        _play(12, 2, "09:00", "missed-shot", shootingPlayerId=MATTHEWS, reason="wide-left",
              goalieInNetId=SWAYMAN, **toronto),
        _play(13, 3, "18:30", "goal", "1560", scoringPlayerId=PASTRNAK, **boston),
        _play(14, 3, "19:30", "goal", "1560", scoringPlayerId=MATTHEWS, assist1PlayerId=NYLANDER,
              goalieInNetId=SWAYMAN, **toronto),
        _play(15, 4, "01:00", "shot-on-goal", "1331", shootingPlayerId=PASTRNAK,
              goalieInNetId=WOLL, **boston),
        _play(16, 4, "02:00", "shot-on-goal", "1331", shootingPlayerId=MATTHEWS,
              goalieInNetId=SWAYMAN, **toronto),
        _play(17, 5, "00:00", "goal", "0101", scoringPlayerId=MATTHEWS, goalieInNetId=SWAYMAN,
              **toronto),
        _play(18, 5, "00:00", "shot-on-goal", "1010", shootingPlayerId=PASTRNAK,
              goalieInNetId=WOLL, **boston),
    ]  # fmt: skip
    return {
        "id": game,
        "gameType": 2,
        "startTimeUTC": "2026-01-11T00:00:00Z",
        "awayTeam": {"id": BOS, "abbrev": "BOS", "score": 2},
        "homeTeam": {"id": TOR, "abbrev": "TOR", "score": 3},
        "gameOutcome": {"lastPeriodType": "SO"},
        "plays": plays,
    }


def feed_gamelog(*games: int) -> pd.DataFrame:
    """The hand-written game's gamelog rows, under each id of ``games``."""
    counts = ("goals", "assists", "shots", "blocked", "hits", "faceOffWins", "saves",
              "goalsAgainst")  # fmt: skip
    return pd.DataFrame(
        [
            {
                "gameId": game,
                "gameDate": FEED_DAY,
                "playerId": str(player),
                "playerName": name,
                "team": team,
                "position": position,
                **dict.fromkeys(counts, 0.0),
                **{stat: float(count) for stat, count in _BOX[player].items()},
            }
            for game in games or (FEED_GAME,)
            for player, (name, team, position) in _PEOPLE.items()
        ]
    )


def loaded(gamelog: pd.DataFrame) -> dict[str, StatsNHL]:
    """Reflect's stats for the NHL: its ``Stats`` with ``gamelog`` loaded."""
    stats = StatsNHL()
    stats.gamelog = gamelog
    return {"NHL": stats}
