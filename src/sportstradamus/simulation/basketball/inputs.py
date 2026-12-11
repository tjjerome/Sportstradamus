"""One basketball game as the engine reads it."""

from dataclasses import dataclass

import numpy as np

from sportstradamus.simulation.basketball.plays import Rules
from sportstradamus.simulation.basketball.tables import BasketballTables


@dataclass(frozen=True)
class BasketballInputs:
    """A game's rosters, court time and rates.

    Players are listed away team first, and each team's last player is its ``other`` slot:
    the court time of everyone the roster does not list. A rate named for a play is a chance
    per play of its kind; one named ``_allowed`` or ``_forced`` is a team's defense beside the
    league's, 1 the league's, an ``odds`` multiplying the odds of the rate and the rest the
    rate itself. A pair is a two-point shot's value, then a three's.

    Attributes:
        league: League code.
        tables: The league's tables.
        rules: What its games are played to.
        teams: Away team, then home team.
        players: Player names.
        team: 0 (away) or 1 (home) per player.
        other: (2,) each team's ``other`` slot, which no foul count sends off.
        play_chance: Chance each player plays.
        promoted_chance: The same where a teammate he waits on does not (``roster.active``).
        ahead: (players, players) whether the row's player waits on the column's.
        seconds: Seconds of a regulation game he is on the court for when he plays.
        tier: The band of those seconds (``history.MINUTE_TIERS``).
        usage: Share of his team's plays he ends while on the court.
        turnover: Of the plays he ends, the share he turns the ball over on.
        trip: The share he is sent to the line on without a shot counted.
        three: Of his shots, the share from three.
        make: (players, 2) chance he makes a shot, as a pair.
        free_throw: Chance he makes a free throw.
        assist: Share of his teammates' made shots he assists while on the court.
        offensive_board: Share of the rebounds at his team's basket he takes while on it.
        defensive_board: The same at the other basket.
        steal: Share of the other team's turnovers he steals while on the court.
        block: Share of its missed shots he blocks.
        foul: His weight among the five on defense when one of them fouls.
        pace: Per team, scale on the seconds its plays take.
        pace_allowed: Per team, the same on the plays it defends.
        turnovers_forced: Per team, its defense's scale on turnovers.
        trips_allowed: Per team, on trips to the line.
        threes_allowed: Per team, odds a shot against it is a three.
        makes_allowed: (2, 2) per team, odds a shot against it is made, as a pair.
        strength: Per team, the shift on its offense's form (log odds of a made shot) that
            the book's game line sets.
    """

    league: str
    tables: BasketballTables
    rules: Rules
    teams: tuple[str, str]
    players: tuple[str, ...]
    team: np.ndarray
    other: np.ndarray
    play_chance: np.ndarray
    promoted_chance: np.ndarray
    ahead: np.ndarray
    seconds: np.ndarray
    tier: np.ndarray
    usage: np.ndarray
    turnover: np.ndarray
    trip: np.ndarray
    three: np.ndarray
    make: np.ndarray
    free_throw: np.ndarray
    assist: np.ndarray
    offensive_board: np.ndarray
    defensive_board: np.ndarray
    steal: np.ndarray
    block: np.ndarray
    foul: np.ndarray
    pace: np.ndarray
    pace_allowed: np.ndarray
    turnovers_forced: np.ndarray
    trips_allowed: np.ndarray
    threes_allowed: np.ndarray
    makes_allowed: np.ndarray
    strength: np.ndarray
