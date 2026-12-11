"""The basketball box score, a league's rules, and the uniform draws one play takes."""

from dataclasses import dataclass

from sportstradamus.stats.nba import NBA_FANTASY_WEIGHTS

# Base stats of the box score, under the gamelog's names; ``SEC`` is seconds on the court.
# The stats of the player who ends a play come first, so one play writes them as one block.
STATS = (
    "PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "TOV", "OREB", "DREB", "AST", "STL",
    "BLK", "PF", "SEC",
)  # fmt: skip
(PTS, FGM, FGA, FG3M, FG3A, FTM, FTA, TOV, OREB, DREB, AST, STL, BLK, PF, SEC) = range(len(STATS))
ENDING = slice(PTS, TOV + 1)
# The gamelog's markets that are weighted sums of the box: minutes, rebounds at both ends, and
# fantasy points per unit of each market they count.
SCORING = {
    "MIN": {"SEC": 1 / 60},
    "REB": {"OREB": 1.0, "DREB": 1.0},
    "fantasy points prizepicks": dict(NBA_FANTASY_WEIGHTS),
}

# How a play begins: what the play before it left. The fit counts plays by these and the
# engine moves from one to the next, so both name them here.
BEGAN = (
    "a make", "a miss", "a steal", "a dead ball", "free throws", "an offensive rebound",
    "a period's start",
)  # fmt: skip
(AFTER_MAKE, AFTER_MISS, AFTER_STEAL, DEAD_BALL, AFTER_THROWS, KEPT, PERIOD_START) = range(
    len(BEGAN)
)

# Columns of the uniform block every play draws from. Two draws share a column only where one
# play cannot need both: a shot's kind and a trip's length, the foul on a made shot and the
# one a turnover was.
N_UNIFORMS = 18
(
    U_CLOCK, U_ROUND, U_BUZZER, U_WHO, U_CALL, U_KIND, U_MAKE, U_FOUL, U_HELP, U_HELPER,
    U_LOOSE, U_FOULER, U_BOARD, U_REBOUNDER, U_TIP,
) = range(15)  # fmt: skip
# The three columns a trip's free throws are read off.
U_THROWS = slice(15, N_UNIFORMS)
MOST_THROWS = 3
ON_COURT = 5


@dataclass(frozen=True)
class Rules:
    """What a league's games are played to.

    Attributes:
        periods: Periods of regulation.
        first_periods: Those of them the first half holds.
        period_seconds: Seconds a period lasts.
        overtime_seconds: Seconds an overtime lasts.
        foul_limit: The personal foul a player leaves the game on.
    """

    periods: int
    first_periods: int
    period_seconds: int
    overtime_seconds: int
    foul_limit: int

    @property
    def regulation_seconds(self) -> int:
        """Seconds of a game's regulation periods, overtimes aside."""
        return self.periods * self.period_seconds


RULES = {"NBA": Rules(4, 2, 720, 300, 6)}
