"""A made-up hockey matchup and the feed of a hand-written game, for the simulation's tests."""

import numpy as np
import pandas as pd

from sportstradamus.simulation.hockey import pbp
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


# A made-up league of two teams for the tests of the history, the fits, the engine and the
# walk: twelve forwards, six defensemen and two goalies a side, by falling ice time.
SEASON_TEAMS = ("AWY", "HOM")
FORWARDS, DEFENSE = 12, 6
MINUTES = np.array([20.0] * 3 + [17] * 3 + [14] * 3 + [9] * 3 + [24] * 2 + [20] * 2 + [16] * 2)
POSITIONS = ("C", "W", "W") * 4 + ("D",) * 6
STARTER, BACKUP = FORWARDS + DEFENSE, FORWARDS + DEFENSE + 1
# Games of the two seasons, 2025-26 then 2026-27; the last of the first is a playoff one.
SEASON_GAMES = (12, 8)
# The home team's first forward shoots this many times as often as his ice time would have him.
STAR_SHOTS = 2.0
# Seconds between one play and the next of a side, by kind: a goal, a save, a block, a hit, a
# faceoff.
_EVERY = {pbp.GOAL: 1300, pbp.SHOT: 150, pbp.BLOCK: 250, pbp.HIT: 170, pbp.FACEOFF: 130}
# When each period's two power plays begin: the home team's, then the visitors'.
_POWER_PLAYS = {300: 1, 700: 0}


def player_id(team: str, slot: int) -> int:
    return 100 * (SEASON_TEAMS.index(team) + 1) + slot


def player_name(team: str, slot: int) -> str:
    position = POSITIONS[slot] if slot < STARTER else "G"
    return f"{team} {position}{slot}"


def game_number(number: int) -> int:
    first = SEASON_GAMES[0]
    if number < first:
        return (2025030000 if number == first - 1 else 2025020000) + number
    return 2026020000 + number


def game_date(number: int) -> pd.Timestamp:
    """Every other day of January 2026, then of November 2026 for the second season."""
    first = SEASON_GAMES[0]
    if number < first:
        return pd.Timestamp("2026-01-01") + pd.Timedelta(days=2 * number)
    return pd.Timestamp("2026-11-01") + pd.Timedelta(days=2 * (number - first))


def season(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The league's games, AWY at HOM each time; the backups start every fourth.

    Returns:
        The play-by-play store's ``events``, ``box`` and ``games``, and the gamelog.
    """
    rng = np.random.default_rng(seed)
    events, games, log = [], [], []
    for number in range(sum(SEASON_GAMES)):
        goalie = BACKUP if number % 4 == 3 else STARTER
        rows, score = _played(rng, goalie)
        events.append(rows.assign(game_id=str(game_number(number))))
        games.append(
            {
                "game_id": str(game_number(number)),
                "away": "AWY",
                "home": "HOM",
                "away_score": score[0],
                "home_score": score[1],
                "ended": "OT" if rows["period"].max() > 3 else "REG",
                "playoff": number == SEASON_GAMES[0] - 1,
                "start": game_date(number) + pd.Timedelta(hours=24),
                "away_power_play": 360,
                "home_power_play": 360,
            }
        )
        for team in SEASON_TEAMS:
            for slot in (*range(STARTER), goalie):
                log.append(
                    {
                        "gameId": game_number(number),
                        "gameDate": f"{game_date(number):%Y-%m-%d}",
                        "playerId": str(player_id(team, slot)),
                        "playerName": player_name(team, slot),
                        "team": team,
                        "opponent": SEASON_TEAMS[1 - SEASON_TEAMS.index(team)],
                        "home": team == "HOM",
                        "position": "G" if slot == goalie else POSITIONS[slot],
                        "timeOnIce": 60.0 if slot == goalie else MINUTES[slot],
                    }
                )
    plays = pd.concat(events, ignore_index=True)[list(pbp.EVENT_DTYPES)].astype(pbp.EVENT_DTYPES)
    held = pd.DataFrame(games)[list(pbp.GAME_DTYPES)].astype(pbp.GAME_DTYPES)
    return plays, pbp.box(plays, held), held, pd.DataFrame(log)


def _played(rng: np.random.Generator, goalie: int) -> tuple[pd.DataFrame, list[int]]:
    """One game's plays and final score: three periods, and an overtime for a level one."""
    rows, score, period = [], [0, 0], 1
    while period <= 3 or score[0] == score[1]:
        rows.append(_row(period, 0, pbp.PERIOD_START, score))
        found = [
            (second, kind, side)
            for side in range(2)
            for kind, every in _EVERY.items()
            for second in rng.integers(1, 1200, rng.poisson(1200 / every))
        ]
        if period > 3 and not any(kind == pbp.GOAL for _, kind, _ in found):
            found.append((1199, pbp.GOAL, int(rng.integers(2))))
        found += [(second, pbp.PENALTY, 1 - side) for second, side in _POWER_PLAYS.items()]
        for second, kind, side in sorted(found):
            # A trailing side has its goalie off for the last two minutes.
            empty = [period == 3 and second > 1080 and score[at] < score[1 - at] for at in (0, 1)]
            if kind == pbp.SHOT and empty[1 - side]:
                continue
            rows.append(_play_of(rng, period, int(second), kind, side, score, empty, goalie))
            if period > 3 and kind == pbp.GOAL:
                break
        rows.append(_row(period, 1200, pbp.PERIOD_END, score))
        period += 1
    frame = pd.DataFrame(rows)
    return frame.assign(order=range(len(frame))), score


def _play_of(rng, period, second, kind, side, score, empty, goalie) -> dict:
    """One play of ``side``'s, its people drawn by their ice time; a goal adds to ``score``."""
    sides = [SEASON_TEAMS[side], SEASON_TEAMS[1 - side]]
    leans = np.ones((2, STARTER))
    if side and kind in (pbp.GOAL, pbp.SHOT):
        leans[0, 0] = STAR_SHOTS
    weights = MINUTES * leans / (MINUTES * leans).sum(axis=1, keepdims=True)
    ours = [player_id(sides[0], slot) for slot in rng.choice(STARTER, 3, False, weights[0])]
    theirs = player_id(sides[1], int(rng.choice(STARTER, p=weights[1])))
    people = {
        pbp.GOAL: ours,
        pbp.BLOCK: [ours[0], theirs],
        pbp.HIT: [ours[0], theirs],
        pbp.FACEOFF: [ours[0], theirs],
        pbp.PENALTY: [ours[0], theirs],
    }.get(kind, ours[:1])
    up = next((at for start, at in _POWER_PLAYS.items() if start < second <= start + 120), None)
    if kind == pbp.GOAL:
        score[side] += 1
    return _row(period, second, kind, score) | {
        "team": sides[0],
        **dict(zip(("player", "second", "third"), people, strict=False)),
        "sub_type": "hooking" if kind == pbp.PENALTY else "",
        "minutes": 2 if kind == pbp.PENALTY else 0,
        "goalie": player_id(sides[1], goalie)
        if kind in (pbp.GOAL, pbp.SHOT) and not empty[1 - side]
        else 0,
        "away_skaters": 5 - (up == 1) + empty[0],
        "home_skaters": 5 - (up == 0) + empty[1],
        "away_empty": empty[0],
        "home_empty": empty[1],
    }


def _row(period: int, second: int, kind: str, score: list[int]) -> dict:
    return {
        "period": period,
        "seconds": second,
        "team": "",
        "player": 0,
        "second": 0,
        "third": 0,
        "kind": kind,
        "sub_type": "",
        "minutes": 0,
        "goalie": 0,
        "away_skaters": 5,
        "home_skaters": 5,
        "away_empty": False,
        "home_empty": False,
        "away_score": score[0],
        "home_score": score[1],
    }
