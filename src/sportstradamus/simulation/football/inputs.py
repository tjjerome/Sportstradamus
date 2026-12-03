"""One football game as the engine reads it."""

from dataclasses import dataclass

import numpy as np

from sportstradamus.simulation.football.tables import FootballTables


@dataclass(frozen=True)
class FootballInputs:
    """A game's rosters, shares and efficiencies.

    Players are listed away team first, and each team's last player is its ``other`` slot:
    the touches of everyone the gamelog does not hold. A share sums to 1 within a team. An
    ``odds`` field multiplies the odds of a league rate, a ``rate`` field the rate itself and
    a ``scale`` field yards gained; 1 is the league's. Per-player arrays carry one extra
    entry at the end, the sink a thrown-away pass is charged to.

    Attributes:
        tables: The league's play tables.
        teams: Away team, then home team.
        players: Player names.
        team: 0 (away) or 1 (home) per player.
        receiver_group: ``situation.RECEIVER_GROUP`` of each player.
        rusher_group: ``situation.RUSHER_GROUP`` of each player.
        play_chance: Chance each player is active.
        quarterbacks: Per team, its quarterbacks' player indices in depth order.
        target_share: Share of the team's aimed throws.
        red_zone_target_share: The same inside the 20.
        carry_share: Share of the team's designed runs.
        red_zone_carry_share: The same inside the 20.
        depth_scale: Scale on the air yards of a throw to the player.
        catch_odds: Odds a throw to him is caught.
        after_catch_scale: Scale on his yards after the catch.
        rush_scale: Scale on his yards per carry.
        completion_odds: Odds a pass he throws is caught.
        sack_rate: Rate he is sacked per dropback.
        scramble_rate: Rate he scrambles per dropback.
        interception_rate: Rate his incompletions are intercepted.
        pass_odds: Per team, odds it passes rather than runs.
        pace: Per team, scale on the seconds a running clock takes between its snaps.
        completion_odds_allowed: Per team, its defense's effect on completion odds.
        pass_scale_allowed: Per team, its defense's scale on yards after the catch.
        rush_scale_allowed: Per team, its defense's scale on run yards.
        sack_rate_forced: Per team, its defense's rate of sacks.
        interception_rate_forced: Per team, its defense's rate of interceptions.
        strength: Per team, the shift on its offense's form (log scale) that the book's
            game line sets.
        kick_odds: Odds a field goal is good, for the weather.
        playoff: Whether a tie after overtime is played off.
    """

    tables: FootballTables
    teams: tuple[str, str]
    players: tuple[str, ...]
    team: np.ndarray
    receiver_group: np.ndarray
    rusher_group: np.ndarray
    play_chance: np.ndarray
    quarterbacks: tuple[tuple[int, ...], tuple[int, ...]]
    target_share: np.ndarray
    red_zone_target_share: np.ndarray
    carry_share: np.ndarray
    red_zone_carry_share: np.ndarray
    depth_scale: np.ndarray
    catch_odds: np.ndarray
    after_catch_scale: np.ndarray
    rush_scale: np.ndarray
    completion_odds: np.ndarray
    sack_rate: np.ndarray
    scramble_rate: np.ndarray
    interception_rate: np.ndarray
    pass_odds: np.ndarray
    pace: np.ndarray
    completion_odds_allowed: np.ndarray
    pass_scale_allowed: np.ndarray
    rush_scale_allowed: np.ndarray
    sack_rate_forced: np.ndarray
    interception_rate_forced: np.ndarray
    strength: np.ndarray
    kick_odds: float
    playoff: bool
