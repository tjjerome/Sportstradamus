"""A made-up basketball matchup at about the league's rates, and a made-up league's games."""

import numpy as np
import pandas as pd

from sportstradamus.simulation.basketball import pbp
from sportstradamus.simulation.basketball import plays as pl
from sportstradamus.simulation.basketball.inputs import BasketballInputs
from sportstradamus.simulation.basketball.tables import compile_tables

# Each team: five starters, four off the bench by falling minutes, and its ``other`` slot.
MINUTES = np.array([34.0, 34, 34, 34, 34, 22, 18, 14, 10, 4])
TEAM_SIZE = len(MINUTES)
STAR, SIXTH, DEEP, OTHER = 0, 5, 8, TEAM_SIZE - 1
# Each slot's position: the two reserves of one tier, ``COVER`` at the star's and ``APART``
# at another starter's.
SPOT = np.array([0, 1, 2, 3, 4, 0, 1, 0, 4, 5])
APART, COVER = 6, 7
HOME_STAR = TEAM_SIZE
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
        "late": np.ones((pl.LATE_STAGES, 5)),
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
