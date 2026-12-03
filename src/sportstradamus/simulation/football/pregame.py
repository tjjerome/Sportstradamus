"""What a simulated football game draws before its first snap.

Who is active, who is under center, how the day's targets and carries lean, and each team's
form. They are drawn once per simulated game and held for all of it, which is what makes one
team's players rise and fall together.
"""

from dataclasses import dataclass

import numpy as np

from sportstradamus.simulation.football.inputs import FootballInputs
from sportstradamus.simulation.rates import spread_absent
from sportstradamus.simulation.sampling import cumulative_rows

# Spread of a team's form across games, on the log scale its strength shift is on.
FORM_SD = 0.12
# Spread of a team's pass-or-run lean across games, in log odds.
PASS_LEAN_SD = 0.2
# Gamma shape of a player's share of the day's targets or carries around his usual share:
# its spread across games is 1 / sqrt(shape).
USAGE_SHAPE = 20.0
# How a team's form loads on each part of its offense: full weight on completion odds, half
# on yards gained, and against the sacks and interceptions a struggling offense gives up.
COMPLETION_LOAD = 1.0
YARDS_LOAD = 0.5
HAVOC_LOAD = 1.0
# How much more readily an absent player's targets or carries pass to a teammate of his own
# position group than to one of another.
SAME_POSITION = 3.0


@dataclass(frozen=True)
class Pregame:
    """One row per simulated game, or per game and team (``key`` = game * 2 + team).

    Attributes:
        played: (games, players) whether each player takes the field: active, and for a
            quarterback, under center.
        quarterback: (keys,) player index of the team's quarterback.
        target_cumulative: (keys * 2, slots + 1) cumulative target shares, the row at
            key * 2 + 1 for snaps inside the 20; the last slot is a throw-away.
        carry_cumulative: The same for designed runs; its last slot is never drawn.
        target_slot: (2, slots + 1) player index of each team's slot; a throw-away and an
            empty slot point at the sink.
        carry_slot: The same for designed runs.
        completion_odds: (keys,) odds on the offense's completions.
        sack_rate: (keys,) rate multiplier on its sacks.
        scramble_rate: (keys,) on its scrambles.
        interception_rate: (keys,) on its interceptions.
        pass_scale: (keys,) scale on its yards after the catch.
        rush_scale: (keys,) scale on its run yards.
        pass_odds: (keys,) odds it calls a pass.
    """

    played: np.ndarray
    quarterback: np.ndarray
    target_cumulative: np.ndarray
    carry_cumulative: np.ndarray
    target_slot: np.ndarray
    carry_slot: np.ndarray
    completion_odds: np.ndarray
    sack_rate: np.ndarray
    scramble_rate: np.ndarray
    interception_rate: np.ndarray
    pass_scale: np.ndarray
    rush_scale: np.ndarray
    pass_odds: np.ndarray


def draw_pregame(inputs: FootballInputs, n_sims: int, rng: np.random.Generator) -> Pregame:
    """Draw every simulated game's lineup, usage lean and team form."""
    n_players = len(inputs.players)
    team = inputs.team[:n_players]
    active = rng.random((n_sims, n_players)) < inputs.play_chance[:n_players]
    usage = rng.gamma(USAGE_SHAPE, 1 / USAGE_SHAPE, (2, n_sims, n_players))
    form = inputs.strength + FORM_SD * rng.standard_normal((n_sims, 2))
    lean = np.exp(PASS_LEAN_SD * rng.standard_normal((n_sims, 2)))

    members = [np.flatnonzero(team == side) for side in (0, 1)]
    quarterback = np.column_stack(
        [
            _first_active(depth, active, fallback=team_members[-1])
            for depth, team_members in zip(inputs.quarterbacks, members, strict=True)
        ]
    )
    # A quarterback not under center takes no snaps and leaves no share behind: the one who
    # is has his own.
    idle = np.zeros((n_sims, n_players), dtype=bool)
    for depth, under_center in zip(inputs.quarterbacks, quarterback.T, strict=True):
        for passer in depth:
            idle[:, passer] = under_center != passer
    played = active & ~idle

    target_cumulative, target_slot = _slot_shares(
        (inputs.target_share, inputs.red_zone_target_share),
        played,
        usage[0] * ~idle,
        _alike(team, inputs.receiver_group[:n_players]),
        members,
        inputs.tables.throwaway,
    )
    carry_cumulative, carry_slot = _slot_shares(
        (inputs.carry_share, inputs.red_zone_carry_share),
        played,
        usage[1] * ~idle,
        _alike(team, inputs.rusher_group[:n_players]),
        members,
        0.0,
    )
    defense = np.array([1, 0])
    return Pregame(
        played=played,
        quarterback=quarterback.reshape(-1),
        target_cumulative=target_cumulative,
        carry_cumulative=carry_cumulative,
        target_slot=target_slot,
        carry_slot=carry_slot,
        completion_odds=_per_key(
            np.exp(COMPLETION_LOAD * form)
            * inputs.completion_odds[quarterback]
            * inputs.completion_odds_allowed[defense]
        ),
        sack_rate=_per_key(
            np.exp(-HAVOC_LOAD * form)
            * inputs.sack_rate[quarterback]
            * inputs.sack_rate_forced[defense]
        ),
        scramble_rate=_per_key(inputs.scramble_rate[quarterback]),
        interception_rate=_per_key(
            np.exp(-HAVOC_LOAD * form)
            * inputs.interception_rate[quarterback]
            * inputs.interception_rate_forced[defense]
        ),
        pass_scale=_per_key(np.exp(YARDS_LOAD * form) * inputs.pass_scale_allowed[defense]),
        rush_scale=_per_key(np.exp(YARDS_LOAD * form) * inputs.rush_scale_allowed[defense]),
        pass_odds=_per_key(inputs.pass_odds * lean),
    )


def _per_key(by_game_and_team: np.ndarray) -> np.ndarray:
    return by_game_and_team.reshape(-1).astype(np.float32)


def _first_active(depth: tuple[int, ...], played: np.ndarray, fallback: int) -> np.ndarray:
    """Per simulated game, the first player of ``depth`` who is active, else ``fallback``."""
    starter = np.full(played.shape[0], fallback)
    for player in reversed(depth):
        starter = np.where(played[:, player], player, starter)
    return starter


def _alike(team: np.ndarray, group: np.ndarray) -> np.ndarray:
    """(players, players) how readily one player's share passes to another (``spread_absent``)."""
    same_group = group[:, None] == group[None, :]
    return (team[:, None] == team[None, :]) * np.where(same_group, SAME_POSITION, 1.0)


def _slot_shares(
    shares: tuple[np.ndarray, np.ndarray],
    played: np.ndarray,
    lean: np.ndarray,
    alike: np.ndarray,
    members: list[np.ndarray],
    spare: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative shares per game, team and field (open, then red zone), and the slot map.

    Args:
        shares: Open-field and red-zone share per player.
        played: (games, players) whether each player takes the field.
        lean: (games, players) the day's multiplier on each player's share; 0 for a player
            whose share nobody inherits.
        alike: ``_alike`` of the players.
        members: Player indices of each team.
        spare: Probability of the extra last slot, which belongs to no player.

    Returns:
        (games * 4, slots + 1) cumulative rows at index (game * 2 + team) * 2 + red zone, and
        the (2, slots + 1) player index of each slot, the sink where a slot is empty.
    """
    n_games, n_players = played.shape
    slots = max(team.size for team in members)
    slot_player = np.full((2, slots + 1), n_players)
    weights = np.zeros((n_games, 2, 2, slots + 1))
    for field, share in enumerate(shares):
        spread = spread_absent(share[:n_players] * (lean > 0), played, alike) * lean
        for side, team in enumerate(members):
            slot_player[side, : team.size] = team
            weights[:, side, field, : team.size] = spread[:, team]
    weights[..., :slots] *= (1 - spare) / weights[..., :slots].sum(axis=-1, keepdims=True)
    weights[..., slots] = spare
    return cumulative_rows(weights).reshape(n_games * 4, slots + 1), slot_player
