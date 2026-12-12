"""What a simulated football game draws before its first snap.

Who is active, who is under center, how the day's targets and carries lean, and each team's
form. They are drawn once per simulated game and held for all of it, which is what makes one
team's players rise and fall together.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sportstradamus.simulation import roster
from sportstradamus.simulation.anchor import FORM_RANGE
from sportstradamus.simulation.football.inputs import FootballInputs
from sportstradamus.simulation.rates import spread_absent
from sportstradamus.simulation.sampling import cumulative_rows

# The spread of a team's form the weekly fit's pilots are drawn at, on the log scale its
# strength shift is on; the fit reads the league's own off them (``anchor.fit_form``).
FORM_START = 0.12
# What a table fitted before the usage focus was (layout 2) is read at until its refit: the
# focus at which the old hand-set lean spread a 0.2 target share and a 0.6 carry share.
UNFITTED_FOCUS = {
    "targets": 100.0,
    "red zone targets": 100.0,
    "designed carries": 33.0,
    "red zone carries": 33.0,
}
# The spread of a team's pass-or-run lean across games, in log odds, that the weekly fit's
# pilots are drawn at and a table fitted before the lean was (layout 3) is read at.
PASS_LEAN_START = 0.2
# How a team's form loads on each part of its offense: full weight on completion odds, half
# on yards gained, and against the sacks and interceptions a struggling offense gives up.
COMPLETION_LOAD = 1.0
YARDS_LOAD = 0.5
HAVOC_LOAD = 1.0


@dataclass(frozen=True)
class Pregame:
    """One row per simulated game, or per game and team (``key`` = game * 2 + team).

    Attributes:
        played: (games, players) whether each player takes the field: active, and for a
            quarterback, under center.
        quarterback: (keys,) player index of the team's starting quarterback.
        relief: (keys,) player index of the one who takes over should the starter leave: the
            next quarterback active, else the team's ``other`` slot.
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
        pass_lean: (games, 2) the log of each team's lean on those odds.
        tilt: (games, 2) each team's form above its strength, as a strength shift weighs it
            (``GameDraws.tilt``).
    """

    played: np.ndarray
    quarterback: np.ndarray
    relief: np.ndarray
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
    pass_lean: np.ndarray
    tilt: np.ndarray


def draw_pregame(inputs: FootballInputs, n_sims: int, rng: np.random.Generator) -> Pregame:
    """Draw every simulated game's lineup, usage lean and team form."""
    n_players = len(inputs.players)
    active = roster.active(
        rng.random((n_sims, n_players)),
        inputs.play_chance[:n_players],
        inputs.promoted_chance[:n_players],
        inputs.ahead[:n_players, :n_players],
    )
    usage = [
        _lean(inputs.usage_focus[name], getattr(inputs, name)[:n_players], n_sims, rng)
        for name in ("target_share", "carry_share")
    ]
    luck = rng.standard_normal((n_sims, 2))
    form = inputs.strength + inputs.form_sd * luck
    pass_lean = inputs.pass_lean_sd * rng.standard_normal((n_sims, 2))

    quarterback, relief, idle = _quarterbacks(inputs, active)
    played = active & ~idle

    target_cumulative, target_slot = _slot_shares(
        inputs,
        ("target_share", "red_zone_target_share"),
        played,
        usage[0] * ~idle,
        inputs.receiver_group,
        inputs.tables.throwaway,
    )
    carry_cumulative, carry_slot = _slot_shares(
        inputs,
        ("carry_share", "red_zone_carry_share"),
        played,
        usage[1] * ~idle,
        inputs.rusher_group,
        0.0,
    )
    defense = np.array([1, 0])
    return Pregame(
        played=played,
        quarterback=quarterback.reshape(-1),
        relief=relief.reshape(-1),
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
        pass_odds=_per_key(inputs.pass_odds * np.exp(pass_lean)),
        pass_lean=pass_lean,
        # Strength reaches a game through its form alone, and a normal draw ``luck`` spreads
        # above its mean is exp(shift * luck / spread) times as likely at a mean ``shift`` higher.
        tilt=(luck / inputs.form_sd).astype(np.float32),
    )


def _lean(focus: float, share: np.ndarray, n_sims: int, rng: np.random.Generator) -> np.ndarray:
    """(games, players) each player's lean on his share: a gamma of mean 1 that, dealt, draws a
    game's shares as a Dirichlet of ``focus`` around the usual ones.

    An infinite focus leans nobody, nor is a player with no open-field share leaned: his
    red-zone share, read under the same lean, is kept.
    """
    if np.isinf(focus):
        return np.ones((n_sims, share.size))
    shape = focus * share
    at = np.where(shape > 0, shape, 1.0)
    return np.where(shape > 0, rng.standard_gamma(at, (n_sims, share.size)) / at, 1.0)


def _per_key(by_game_and_team: np.ndarray) -> np.ndarray:
    return by_game_and_team.reshape(-1).astype(np.float32)


def _quarterbacks(
    inputs: FootballInputs, active: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each team's quarterback under center in every simulated game, his relief, and who sits.

    Args:
        inputs: The game.
        active: (games, players) whether each player is active.

    Returns:
        (games, 2) player index of each team's starter and of the one who takes over should
        he leave, and (games, players) whether each player is a quarterback not under center.
    """
    n_games, n_players = active.shape
    team = inputs.team[:n_players]
    members = [np.flatnonzero(team == side) for side in (0, 1)]
    quarterback = np.column_stack(
        [
            _first_active(depth, active, fallback=team_members[-1])
            for depth, team_members in zip(inputs.quarterbacks, members, strict=True)
        ]
    )
    behind = active.copy()
    np.put_along_axis(behind, quarterback, False, axis=1)
    relief = np.column_stack(
        [
            _first_active(depth, behind, fallback=team_members[-1])
            for depth, team_members in zip(inputs.quarterbacks, members, strict=True)
        ]
    )
    # A quarterback not under center takes no snaps and leaves no share behind: the one who
    # is has his own.
    idle = np.zeros((n_games, n_players), dtype=bool)
    for depth, under_center in zip(inputs.quarterbacks, quarterback.T, strict=True):
        for passer in depth:
            idle[:, passer] = under_center != passer
    return quarterback, relief, idle


def _first_active(depth: tuple[int, ...], played: np.ndarray, fallback: int) -> np.ndarray:
    """Per simulated game, the first player of ``depth`` who is active, else ``fallback``."""
    starter = np.full(played.shape[0], fallback)
    for player in reversed(depth):
        starter = np.where(played[:, player], player, starter)
    return starter


def _slot_shares(
    inputs: FootballInputs,
    shares: tuple[str, str],
    played: np.ndarray,
    lean: np.ndarray,
    group: np.ndarray,
    spare: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative shares per game, team and field (open, then red zone), and the slot map.

    Args:
        inputs: The game.
        shares: Its open-field and its red-zone share, by name.
        played: (games, players) whether each player takes the field.
        lean: (games, players) the day's multiplier on each player's share; 0 for a player
            whose share nobody inherits.
        group: Position group per player, among which a sitting player's share mostly passes.
        spare: Probability of the extra last slot, which belongs to no player.

    Returns:
        (games * 4, slots + 1) cumulative rows at index (game * 2 + team) * 2 + red zone, and
        the (2, slots + 1) player index of each slot, the sink where a slot is empty.
    """
    n_games, n_players = played.shape
    team = inputs.team[:n_players]
    members = [np.flatnonzero(team == side) for side in (0, 1)]
    slots = max(side.size for side in members)
    slot_player = np.full((2, slots + 1), n_players)
    weights = np.zeros((n_games, 2, 2, slots + 1))
    for field, name in enumerate(shares):
        usual = getattr(inputs, name)[:n_players] * (lean > 0)
        same_position = inputs.same_position[name]
        spread = spread_absent(usual, played, team, group[:n_players], same_position) * lean
        for side, mates in enumerate(members):
            slot_player[side, : mates.size] = mates
            weights[:, side, field, : mates.size] = spread[:, mates]
    weights[..., :slots] *= (1 - spare) / weights[..., :slots].sum(axis=-1, keepdims=True)
    weights[..., slots] = spare
    return cumulative_rows(weights).reshape(n_games * 4, slots + 1), slot_player


def pass_logit(passed: np.ndarray, ran: np.ndarray) -> np.ndarray:
    """A team's log odds of passing, from its dropbacks that did not end in a scramble and
    its other snaps; half a snap each way keeps a game of only one kind finite.
    """
    return np.log((passed + 0.5) / (ran + 0.5))


def fit_pass_lean(
    drawn: Sequence[np.ndarray],
    leans: Sequence[np.ndarray],
    played: np.ndarray,
    drawn_at: float,
) -> float:
    """The spread of a team's pass lean at which simulated games' pass odds spread around
    their mean as played ones do.

    A pilot's log odds of passing part into what its drawn lean told, their fit on the lean,
    and the rest. Its play calls answer the game as it goes, so a game's pass odds carry only
    part of its lean: the fit's slope. A played game misses the pilots' mean by the rest and
    by its own lean, carried as far, so the lean is what the misses show over the rest, read
    back through the slope.

    Args:
        drawn: Per pilot game, (simulations, 2) each team's log odds of passing
            (``pass_logit``).
        leans: Per pilot game, (simulations, 2) the lean each team drew (``Pregame.pass_lean``).
        played: (games, 2) each team's log odds of passing in the game played.
        drawn_at: The lean's spread the pilots were drawn at.

    Returns:
        The spread, held inside ``anchor.FORM_RANGE`` of ``drawn_at``.
    """
    carried = rest = missed = 0.0
    for odds, lean, seen in zip(drawn, leans, played, strict=True):
        for team in range(2):
            design = np.column_stack([np.ones(len(lean)), lean[:, team]])
            fitted, *_ = np.linalg.lstsq(design, odds[:, team], rcond=None)
            carried += fitted[1] ** 2
            rest += (odds[:, team] - design @ fitted).var()
            missed += (seen[team] - odds[:, team].mean()) ** 2
    wider = np.sqrt(max(missed - rest, 0.0) / carried) / drawn_at
    return float(drawn_at * np.clip(wider, *FORM_RANGE))
