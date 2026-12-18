"""A made-up basketball matchup at about the league's rates, a made-up league's games, and two
hand-built games of play-by-play: one in the feed's shape, one as the store holds its events."""

import numpy as np
import pandas as pd

from sportstradamus.simulation.basketball import fit, pbp
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.inputs import BasketballInputs
from sportstradamus.simulation.basketball.tables import compile_tables

# Each team: five starters, four off the bench by falling minutes, and its ``other`` slot.
MINUTES = np.array([34.0, 34, 34, 34, 34, 22, 18, 14, 10, 4])
TEAM_SIZE = len(MINUTES)
STAR, SIXTH, DEEP, OTHER = 0, 5, 8, TEAM_SIZE - 1
# Each slot's position: the two reserves of one tier, one at the star's and one at another
# starter's.
SPOT = np.array([0, 1, 2, 3, 4, 0, 1, 0, 4, 5])
TIERS = 6
TIER = np.searchsorted([5, 12, 20, 28, 34], MINUTES, side="right")


def seconds_pmf(mean: float, longest: int = 40) -> np.ndarray:
    """A play's seconds, spread like a Poisson count around ``mean``."""
    seconds = np.arange(longest)
    weights = np.exp(-((seconds - mean) ** 2) / (2 * mean))
    return weights / weights.sum()


def fitted_tables() -> dict[str, np.ndarray]:
    return {
        "seconds": np.stack(
            [seconds_pmf(6.0 if began == pl.KEPT else 14.0) for began in range(len(pl.BEGAN))]
        ),
        "began_make": np.ones((len(pl.BEGAN), 2)),
        "lead_pull": np.array(0.0),
        "and_one": np.array([0.035, 0.008]),
        "three_shots": np.array(0.04),
        "assisted": np.array([0.85, 1.35]),
        "blocked": np.array([1.4, 0.3]),
        "charge": np.array(0.12),
        "loose_foul": np.array(0.06),
        "technical": np.array(0.004),
        "free_throw_board": np.array(0.45),
        "team_board": np.array([0.03, 0.03]),
        "bench_margins": np.array([15.0, 25.0]),
        "bench": np.ones((3, TIERS)),
        "late": np.ones((pl.LATE_STAGES, 7)),
        "minutes_spread": np.full(TIERS, 0.25),
        "minutes_stretch": np.array([2.0, 1.6, 1.2, 1.0, 0.8, 0.6]),
        "minutes_cover": np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.05]),
        "usage_sd": np.array(0.18),
        "pace_sd": np.array(0.02),
        "form_sd": np.array(0.08),
    }


def game_inputs() -> BasketballInputs:
    n_players = 2 * TEAM_SIZE
    each = np.ones(n_players)
    return BasketballInputs(
        league="NBA",
        tables=compile_tables(fitted_tables()),
        rules=pl.RULES["NBA"],
        teams=("AWY", "HOM"),
        players=tuple(f"{side}{slot}" for side in "AH" for slot in range(TEAM_SIZE)),
        team=np.repeat([0, 1], TEAM_SIZE),
        other=np.array([OTHER, TEAM_SIZE + OTHER]),
        play_chance=each,
        promoted_chance=each,
        ahead=np.zeros((n_players, n_players), dtype=bool),
        seconds=np.tile(MINUTES * 60, 2),
        tier=np.tile(TIER, 2),
        spot=np.tile(SPOT, 2),
        usage=0.2 * each,
        turnover=0.124 * each,
        trip=0.09 * each,
        three=0.42 * each,
        make=np.tile([0.545, 0.36], (n_players, 1)),
        free_throw=0.78 * each,
        and_one=each,
        technical=each,
        assist=0.155 * each,
        offensive_board=0.045 * each,
        defensive_board=0.142 * each,
        steal=0.11 * each,
        block=0.02 * each,
        foul=each,
        pace=np.ones(2),
        turnovers_forced=np.ones(2),
        trips_allowed=np.ones(2),
        threes_allowed=np.ones(2),
        makes_allowed=np.ones((2, 2)),
        strength=np.zeros(2),
    )


# A made-up league of two teams for the tests of the history, the fits and the walk. Each
# team's nine listed players by falling minutes, and one more the gamelog never lists.
SEASON_TEAMS = ("AWY", "HOM")
LISTED_MINUTES = (36.0, 36, 34, 32, 30, 26, 22, 16, 6)
UNLISTED_MINUTES = 2.0
POSITIONS = ("B", "W", "F", "P", "C", "B", "W", "F", "C")
UNLISTED_SLOT = 99
# Games of the two seasons, 2025-26 then 2026-27.
SEASON_GAMES = (10, 6)
# The home team's first player ends half again as many plays as anyone else.
STAR_USAGE = 1.5
# Events a minute on the court, for everyone alike.
_PER_MINUTE = {
    "twos": 0.25, "FG3A": 0.16, "trips": 0.04, "TOV": 0.05, "OREB": 0.03, "DREB": 0.12,
    "AST": 0.09, "STL": 0.025, "BLK": 0.015, "PF": 0.06,
}  # fmt: skip
_ENDS_A_PLAY = ("twos", "FG3A", "trips", "TOV")


def player_id(team: str, slot: int) -> int:
    return 100 * (SEASON_TEAMS.index(team) + 1) + slot


def player_name(team: str, slot: int) -> str:
    return f"{team} {POSITIONS[slot]}{slot}"


def game_id(number: int) -> str:
    return f"00225{number:05d}"


def game_date(number: int) -> pd.Timestamp:
    """Every other day of January 2026, then of November 2026 for the second season."""
    first = SEASON_GAMES[0]
    if number < first:
        return pd.Timestamp("2026-01-01") + pd.Timedelta(days=2 * number)
    return pd.Timestamp("2026-11-01") + pd.Timedelta(days=2 * (number - first))


def season(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The league's games, AWY at HOM each time.

    Returns:
        The play-by-play store's box (a row per game, team, player and period of four) and
        the gamelog of the same games.
    """
    rng = np.random.default_rng(seed)
    # The counts added since the first tests were pinned draw off a generator of their own.
    later = np.random.default_rng(seed + 1000)
    slots = [*range(len(LISTED_MINUTES)), UNLISTED_SLOT]
    minutes = np.array([*LISTED_MINUTES, UNLISTED_MINUTES])
    periods = pl.RULES["NBA"].periods
    box, log = [], []
    for number in range(sum(SEASON_GAMES)):
        for team in SEASON_TEAMS:
            ids = np.array([player_id(team, slot) for slot in slots])
            lean = np.ones(len(slots))
            lean[0] = STAR_USAGE if team == "HOM" else 1.0
            for period in range(1, periods + 1):
                count = {
                    name: rng.poisson(
                        rate * minutes / periods * (lean if name in _ENDS_A_PLAY else 1.0)
                    )
                    for name, rate in _PER_MINUTE.items()
                }
                made_two = rng.binomial(count["twos"], 0.54)
                made_three = rng.binomial(count["FG3A"], 0.36)
                throws = 2 * count["trips"]
                made_throws = rng.binomial(throws, 0.78)
                box.append(
                    pd.DataFrame(
                        {
                            "game_id": game_id(number),
                            "team": team,
                            "player": ids,
                            "period": period,
                            **{name: count[name] for name in _PER_MINUTE if name != "twos"},
                            "PTS": 2 * made_two + 3 * made_three + made_throws,
                            "FGM": made_two + made_three,
                            "FGA": count["twos"] + count["FG3A"],
                            "FG3M": made_three,
                            "FTM": made_throws,
                            "FTA": throws,
                            "fouled twos": later.binomial(made_two, 0.05),
                            "technical throws": later.poisson(0.02 * minutes / periods),
                            "seconds": minutes * 60 / periods,
                        }
                    )
                )
            log.append(
                pd.DataFrame(
                    {
                        "PLAYER_ID": ids[:-1],
                        "PLAYER_NAME": [player_name(team, slot) for slot in slots[:-1]],
                        "POS": POSITIONS,
                        "GAME_ID": game_id(number),
                        "TEAM_ABBREVIATION": team,
                        "OPP": SEASON_TEAMS[1 - SEASON_TEAMS.index(team)],
                        "GAME_DATE": f"{game_date(number):%Y-%m-%d}",
                        "SEASON_YEAR": "2025-26" if number < SEASON_GAMES[0] else "2026-27",
                        "HOME": team == "HOM",
                    }
                )
            )
    box = pd.concat(box, ignore_index=True).astype(pbp.BOX_DTYPES)
    return box[list(pbp.BOX_DTYPES)], pd.concat(log, ignore_index=True)


# One hand-built game in the play-by-play feed's shape, carrying every rule of the parse:
# Boston at home to Denver over two periods and an overtime, 14-8.
FEED_GAME, FEED_DAY = "0022500601", "2026-01-15"
_TEAMS = {
    "BOS": (1610612738, "h"),
    "DEN": (1610612743, "v"),
    "NOP": (1610612740, "v"),
    "PHO": (1611661317, "h"),
}
# The feed's codes for New Orleans and for the WNBA's Phoenix are not the gamelog's.
_GAMELOG_CODES = {"NOP": "NO", "PHO": "PHX"}
TATUM, JAYLEN, WHITE, HOLIDAY, PORZINGIS, JABARI, PRITCHARD, KORNET = range(11, 19)
JOKIC, MURRAY, GORDON, BRAUN, PORTER, WATSON, STRAWTHER = range(21, 28)
MURPHY, ALVARADO, HAWKINS = range(31, 34)
# A WNBA player, for a game of that league's.
COPPER = 41
# A Strawther who left Denver before the game: the gamelog knows him from another night.
_NAMESAKE = 28
_COACH = 999
# Each player's team, the feed's ``playerName`` and the gamelog's ``PLAYER_NAME``: the feed
# keeps an accent and a suffix the gamelog drops, and calls both of Boston's Browns "Brown".
_PLAYERS = {
    TATUM: ("BOS", "Tatum", "Jayson Tatum"),
    JAYLEN: ("BOS", "Brown", "Jaylen Brown"),
    WHITE: ("BOS", "White", "Derrick White"),
    HOLIDAY: ("BOS", "Holiday", "Jrue Holiday"),
    PORZINGIS: ("BOS", "Porziņģis", "Kristaps Porzingis"),
    JABARI: ("BOS", "Brown", "Jabari Brown"),
    PRITCHARD: ("BOS", "Pritchard", "Payton Pritchard"),
    KORNET: ("BOS", "Kornet", "Luke Kornet"),
    JOKIC: ("DEN", "Jokić", "Nikola Jokic"),
    MURRAY: ("DEN", "Murray", "Jamal Murray"),
    GORDON: ("DEN", "Gordon", "Aaron Gordon"),
    BRAUN: ("DEN", "Braun", "Christian Braun"),
    PORTER: ("DEN", "Porter Jr.", "Michael Porter"),
    WATSON: ("DEN", "Watson", "Peyton Watson"),
    STRAWTHER: ("DEN", "Strawther", "Julian Strawther"),
    _NAMESAKE: ("DEN", "Strawther", "Jordan Strawther"),
    MURPHY: ("NOP", "Murphy III", "Trey Murphy"),
    ALVARADO: ("NOP", "Alvarado", "Jose Alvarado"),
    HAWKINS: ("NOP", "Hawkins", "Jordan Hawkins"),
    COPPER: ("PHO", "Copper", "Kahleah Copper"),
}
# What the game's actions sum to, by player; a stat not listed is 0. Kornet plays its last
# thirty seconds of the first period and nothing else, so the gamelog has no row of his.
_BOX = {
    TATUM: {"PTS": 5, "FGM": 2, "FGA": 3, "FG3M": 1, "FG3A": 1, "AST": 1, "TOV": 1},
    JAYLEN: {"FGA": 1, "FG3A": 1, "OREB": 1, "DREB": 1, "AST": 1, "STL": 1, "TOV": 1, "PF": 1},
    WHITE: {"PTS": 2, "FGA": 1, "FTM": 2, "FTA": 2, "AST": 1, "PF": 1},
    HOLIDAY: {"FGA": 1, "FG3A": 1, "DREB": 1, "PF": 1},
    PORZINGIS: {"PTS": 2, "FGM": 1, "FGA": 1, "AST": 1, "BLK": 1},
    JABARI: {"PTS": 5, "FGM": 2, "FGA": 2, "FG3M": 1, "FG3A": 1},
    PRITCHARD: {},
    JOKIC: {"PTS": 4, "FGM": 2, "FGA": 3, "AST": 1},
    MURRAY: {"PTS": 1, "FGA": 2, "FG3A": 2, "FTM": 1, "FTA": 1, "AST": 1, "STL": 1, "TOV": 1},
    GORDON: {"FGA": 1, "DREB": 1},
    BRAUN: {"PTS": 2, "FGM": 1, "FGA": 1, "TOV": 1, "PF": 1},
    PORTER: {"PTS": 1, "FTM": 1, "FTA": 2, "DREB": 1, "PF": 1},
    WATSON: {"DREB": 1, "BLK": 1},
    STRAWTHER: {},
}


def _action(period, clock, who, kind, text, sub="", value=0, score=("", ""), **overrides) -> dict:
    """A ``PlayByPlayV3`` action, trimmed to the keys the parse reads.

    ``who`` is a player's id, a tricode for a team's own action (the feed writes the team's
    id as the person, and no team), or None for an action of nobody's.
    """
    minutes, seconds = clock.split(":")
    team = _PLAYERS[who][0] if who in _PLAYERS else who
    team_id, side = _TEAMS.get(team, (0, ""))
    return {
        "period": period,
        "clock": f"PT{int(minutes):02d}M{float(seconds):05.2f}S",
        "teamId": team_id if who in _PLAYERS else 0,
        "teamTricode": team if who in _PLAYERS else "",
        "personId": who if who in _PLAYERS else team_id,
        "playerName": _PLAYERS[who][1] if who in _PLAYERS else "",
        "playerNameI": f"{_PLAYERS[who][2][0]}. {_PLAYERS[who][1]}" if who in _PLAYERS else "",
        "location": side,
        "actionType": kind,
        "subType": sub,
        "description": text,
        "shotValue": value,
        "scoreHome": str(score[0]),
        "scoreAway": str(score[1]),
    } | overrides


def _first_period() -> list[dict]:
    return [
        _action(1, "12:00", None, "period", "Start of 1st Period", "start", score=(0, 0)),
        _action(1, "12:00", PORZINGIS, "Jump Ball", "Jump Ball Porzingis vs. Jokic"),
        _action(
            1, "11:40", TATUM, "Made Shot", "Tatum 26' 3PT Jump Shot (3 PTS) (Jay. Brown 1 AST)",
            "Jump Shot", 3, (3, 0),
        ),
        _action(1, "11:20", JOKIC, "Missed Shot", "MISS Jokic 5' Hook Shot", "Hook Shot", 2),
        _action(1, "11:20", PORZINGIS, "", "Porzingis BLOCK (1 BLK)"),
        _action(1, "11:18", "DEN", "Rebound", "Nuggets Rebound", "Unknown"),
        _action(1, "11:05", MURRAY, "Turnover", "Murray Bad Pass Turnover (P1.T1)", "Bad Pass"),
        _action(1, "11:05", JAYLEN, "", "Brown STEAL (1 STL)"),
        _action(1, "10:50", HOLIDAY, "Missed Shot", "MISS Holiday 25' 3PT Jump Shot", value=3),
        _action(1, "10:48", GORDON, "Rebound", "Gordon REBOUND (Off:0 Def:1)", "Unknown"),
        _action(
            1, "10:30", BRAUN, "Made Shot", "Braun 2' Cutting Layup Shot (2 PTS) (Jokic 1 AST)",
            "Cutting Layup Shot", 2, (3, 2),
        ),
        _action(1, "10:10", WHITE, "Foul", "White S.FOUL (P1.T1)", "Shooting"),
        _action(
            1, "10:10", PORTER, "Free Throw", "MISS Porter Jr. Free Throw 1 of 2",
            "Free Throw 1 of 2",
        ),
        _action(1, "10:10", "DEN", "Rebound", "Nuggets Rebound", "Normal Rebound"),
        _action(
            1, "10:10", PORTER, "Free Throw", "Porter Jr. Free Throw 2 of 2 (1 PTS)",
            "Free Throw 2 of 2", score=(3, 3),
        ),
        _action(1, "9:00", TATUM, "Substitution", "SUB: Jab. Brown FOR Tatum"),
        _action(
            1, "8:30", JABARI, "Made Shot", "Brown 2' Layup Shot (2 PTS) (Porzingis 1 AST)",
            "Layup Shot", 2, (5, 3),
        ),
        _action(1, "8:00", None, "Foul", "Joe Mazzulla Foul:T.FOUL", "Technical", personId=_COACH),
        _action(1, "8:00", None, "Instant Replay", "Instant Replay", "Support Ruling"),
        _action(
            1, "8:00", MURRAY, "Free Throw", "Murray Free Throw Technical (1 PTS)",
            "Free Throw Technical", score=(5, 4),
        ),
        _action(1, "6:00", GORDON, "Substitution", "SUB: Watson FOR Gordon"),
        _action(1, "4:00", HOLIDAY, "Substitution", "SUB: Pritchard FOR Holiday"),
        _action(1, "0:30", PORZINGIS, "Substitution", "SUB: Kornet FOR Porzingis"),
        _action(1, "0:00.7", None, "Heave", "CELTICS Heave", "Team Field Goal Attempt", location="h"),
        _action(1, "0:00.7", None, "", "Watson BLOCK (1 BLK)", location="v"),
        _action(1, "0:00", "BOS", "Rebound", "CELTICS Rebound", "Unknown"),
        _action(1, "0:00", None, "period", "End of 1st Period", "end"),
    ]  # fmt: skip


def _second_period() -> list[dict]:
    return [
        _action(2, "12:00", None, "period", "Start of 2nd Period", "start"),
        _action(
            2, "11:30", TATUM, "Made Shot", "Tatum 8' Driving Layup Shot (5 PTS)", value=2,
            score=(7, 4),
        ),
        _action(
            2, "11:00", JOKIC, "Made Shot", "Jokic 3' Hook Shot (2 PTS) (Murray 1 AST)", value=2,
            score=(7, 6),
        ),
        _action(2, "10:40", WHITE, "Missed Shot", "MISS White 12' Pullup Jump Shot", value=2),
        _action(2, "10:38", JAYLEN, "Rebound", "Brown REBOUND (Off:1 Def:1)", "Unknown"),
        _action(2, "10:30", JAYLEN, "Missed Shot", "MISS Brown 24' 3PT Jump Shot", value=3),
        _action(2, "10:28", PORTER, "Rebound", "Porter Jr. REBOUND (Off:0 Def:1)", "Unknown"),
        _action(2, "10:00", BRAUN, "Turnover", "Braun Traveling Turnover (P1.T2)", "Traveling"),
        _action(2, "9:30", HOLIDAY, "Foul", "Holiday P.FOUL (P1.T1)", "Personal"),
        _action(
            2, "9:00", PORZINGIS, "Made Shot", "Porzingis 1' Dunk Shot (2 PTS) (Tatum 1 AST)",
            value=2, score=(9, 6),
        ),
        _action(2, "8:00", JABARI, "Foul", "Brown T.FOUL (P1.T3)", "Technical", location=""),
        _action(2, "7:00", BRAUN, "Foul", "Braun Defense 3 Second (P1.T2)", "Defense 3 Second"),
        _action(2, "6:00", GORDON, "Substitution", "SUB: Watson FOR Gordon"),
        _action(2, "5:40", TATUM, "Missed Shot", "MISS Tatum 15' Fadeaway Jump Shot", value=2),
        _action(2, "5:38", WATSON, "Rebound", "Watson REBOUND (Off:0 Def:1)", "Unknown"),
        _action(2, "5:10", MURRAY, "Missed Shot", "MISS Murray 27' 3PT Jump Shot", value=3),
        _action(2, "5:08", JAYLEN, "Rebound", "Brown REBOUND (Off:1 Def:1)", "Unknown"),
        _action(2, "0:00", None, "period", "End of 2nd Period", "end"),
    ]  # fmt: skip


def _overtime() -> list[dict]:
    return [
        _action(5, "5:00", None, "period", "Start of 1st OT", "start"),
        _action(
            5, "4:40", JABARI, "Made Shot", "Brown 25' 3PT Jump Shot (5 PTS) (White 1 AST)",
            value=3, score=(12, 6),
        ),
        _action(5, "4:20", GORDON, "Missed Shot", "MISS Gordon 4' Layup", value=2),
        _action(5, "4:18", HOLIDAY, "Rebound", "Holiday REBOUND (Off:0 Def:1)", "Unknown"),
        _action(5, "4:00", TATUM, "Turnover", "Tatum Lost Ball Turnover (P1.T1)", "Lost Ball"),
        _action(5, "4:00", MURRAY, "", "Murray STEAL (1 STL)"),
        _action(5, "3:40", JOKIC, "Made Shot", "Jokic 2' Layup (4 PTS)", value=2, score=(12, 8)),
        _action(5, "3:00", JAYLEN, "Foul", "Brown OFF.Foul (P2.T1)", "Offensive"),
        _action(
            5, "3:00", JAYLEN, "Turnover", "Brown Offensive Foul Turnover (P1.T2)",
            "Offensive Foul Turnover",
        ),
        _action(5, "2:30", BRAUN, "Foul", "Braun S.FOUL (P1.T1)", "Shooting"),
        _action(
            5, "2:30", WHITE, "Free Throw", "White Free Throw 1 of 2 (1 PTS)", "Free Throw 1 of 2",
            score=(13, 8),
        ),
        _action(
            5, "2:30", WHITE, "Free Throw", "White Free Throw 2 of 2 (2 PTS)", "Free Throw 2 of 2",
            score=(14, 8),
        ),
        _action(5, "2:00", MURRAY, "Missed Shot", "MISS Murray 26' 3PT Jump Shot", value=3),
        _action(5, "1:58", "BOS", "Rebound", "Celtics Rebound", "Unknown"),
        _action(5, "1:00", PORTER, "Substitution", "SUB: Strawther FOR Porter Jr."),
        _action(5, "1:00", PORTER, "Foul", "Porter Jr. P.FOUL (P1.T2)", "Personal"),
        _action(5, "0:00", None, "period", "End of 1st OT", "end"),
    ]  # fmt: skip


def _numbered(game: str, actions: list[dict]) -> dict:
    """``PlayByPlayV3(...).get_dict()`` for a game of ``actions``."""
    numbered = [action | {"actionId": number} for number, action in enumerate(actions, start=1)]
    return {"meta": {"version": 1}, "game": {"gameId": game, "actions": numbered}}


def feed_payload() -> dict:
    """The hand-built game's payload."""
    return _numbered(FEED_GAME, [*_first_period(), *_second_period(), *_overtime()])


def quiet_payload(game: str, who: int = KORNET) -> dict:
    """A payload in which ``who`` wins the tip and nothing else happens: no action gives a
    score, so it reads 0-0 throughout."""
    return _numbered(
        game,
        [
            _action(1, "12:00", None, "period", "Start of 1st Period", "start"),
            _action(1, "12:00", who, "Jump Ball", "Jump Ball"),
            _action(1, "0:00", None, "period", "End of 1st Period", "end"),
        ],
    )


def feed_log_rows(game: str, day: str, box: dict[int, dict[str, int]]) -> pd.DataFrame:
    """The gamelog's rows of a game: each player of ``box`` with his stats."""
    return pd.DataFrame(
        [
            {
                "GAME_ID": game,
                "GAME_DATE": f"{day}T00:00:00",
                "PLAYER_ID": player,
                "PLAYER_NAME": _PLAYERS[player][2],
                "TEAM_ABBREVIATION": _GAMELOG_CODES.get(_PLAYERS[player][0], _PLAYERS[player][0]),
                **dict.fromkeys(pbp.STATS, 0),
                **stats,
            }
            for player, stats in box.items()
        ]
    )


def feed_gamelog(*quiet: tuple[str, str]) -> pd.DataFrame:
    """The hand-built game's rows, then a row of Kornet's and of the other Strawther's for each
    ``(game, day)`` of ``quiet``: the gamelog knows both from another night."""
    quiet = quiet or (("0022500590", "2026-01-13"),)
    others = [feed_log_rows(game, day, {KORNET: {}, _NAMESAKE: {}}) for game, day in quiet]
    return pd.concat([feed_log_rows(FEED_GAME, FEED_DAY, _BOX), *others], ignore_index=True)


# A hand-written game's events, as the store holds them, for the league tables' fit.
_HAND_AWAY = (11, 12, 13)
_NOBODY = 0


def _event(period: int, left: float, player: int, kind: str, sub: str = "", **fields) -> dict:
    return {
        "game_id": "g",
        "period": period,
        "seconds_left": left,
        "team": "AWY" if player in _HAND_AWAY else "HOM",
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


def _shot(period: int, left: float, player: int, points: int, made: bool, **fields) -> dict:
    return _event(period, left, player, pbp.SHOT, made=made, points=points, **fields)


def _throw(left: float, player: int, sub: str, made: bool) -> dict:
    return _event(1, left, player, pbp.FREE_THROW, f"Free Throw {sub}", made=made, points=1)


def _board(period: int, left: float, player: int, offensive: bool, **fields) -> dict:
    return _event(period, left, player, pbp.REBOUND, "Unknown", offensive=offensive, **fields)


def _foul(left: float, player: int, sub: str) -> dict:
    return _event(1, left, player, pbp.FOUL, sub, personal=True)


# Fourteen plays: nine shots, three turnovers by a player and two trips to the line.
_HAND_GAME = [
    _shot(1, 710, 1, 2, True, second=2),
    _shot(1, 700, 11, 3, False),
    _event(1, 700, 3, pbp.BLOCK),
    _board(1, 698, 12, True),
    # A made two with the foul, off the offensive rebound.
    _shot(1, 690, 12, 2, True),
    _foul(690, 3, "Shooting"),
    _throw(690, 12, "1 of 1", True),
    _event(1, 680, 1, pbp.TURNOVER, "Bad Pass"),
    _event(1, 680, 11, pbp.STEAL),
    _event(1, 670, 11, pbp.TURNOVER, "Offensive Foul Turnover"),
    _foul(670, 11, "Offensive Charge"),
    _foul(661, 13, "Shooting"),
    _throw(660, 2, "1 of 2", False),
    # The feed's own filler between two throws: no rebound at all.
    _board(1, 660, _NOBODY, True, team="HOM"),
    _throw(660, 2, "2 of 2", False),
    _board(1, 658, 12, False),
    _shot(1, 650, 12, 2, False),
    _board(1, 648, _NOBODY, True, team="AWY"),
    _shot(1, 640, 11, 3, True, second=12),
    _foul(631, 13, "Shooting"),
    _throw(630, 1, "1 of 3", True),
    _throw(630, 1, "2 of 3", True),
    _throw(630, 1, "3 of 3", False),
    _board(1, 628, 3, True),
    _shot(1, 620, 3, 2, False),
    _board(1, 619, 12, False),
    # A foul that sends nobody to the line, and a technical's throw, which is no trip.
    _foul(610, 2, "Personal"),
    _throw(600, 1, "Technical", True),
    _shot(1, 590, 13, 3, False),
    _board(1, 588, 2, False),
    # A flagrant's last throw leaves the ball with the fouled team: its miss is no rebound.
    _throw(580, 1, "Flagrant 2 of 2", False),
    _board(1, 580, _NOBODY, True, team="HOM"),
    _event(1, 1, _NOBODY, pbp.HEAVE, team="AWY"),
    _board(1, 0, _NOBODY, False, team="HOM"),
    # A play a minute into a period counts as the longest a play is told apart at.
    _shot(2, 660, 1, 2, True),
    _event(2, 655, _NOBODY, pbp.TURNOVER, "Shot Clock Turnover", team="AWY"),
    _event(2, 650, 11, pbp.TURNOVER, "Traveling"),
    # An overtime begins at its own length.
    _shot(5, 290, 2, 2, False),
    _board(5, 288, _NOBODY, True, team="HOM"),
]


def _hand_events(rows: list[dict] = _HAND_GAME) -> pd.DataFrame:
    frame = pd.DataFrame(rows).assign(order=range(len(rows)))
    return frame.astype(pbp.EVENT_DTYPES)[list(pbp.EVENT_DTYPES)]


_NO_STINTS = pd.DataFrame(
    {
        "game_id": ["g"],
        "team": ["HOM"],
        "player": [1],
        "period": [1],
        "start_left": [720.0],
        "end_left": [0.0],
    }
).astype(pbp.STINT_DTYPES)


def hand_fitted(rows: list[dict] = _HAND_GAME) -> dict[str, np.ndarray]:
    return fit.fit(_hand_events(rows), _NO_STINTS, pd.Series({1: 2000.0}), "NBA")
