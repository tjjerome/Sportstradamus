"""What a simulated basketball game draws before the tip.

Who plays, how the night's court time and plays lean among them, how fast the game runs and
each team's form. They are drawn once per simulated game and held for all of it, which is
what makes one team's players rise and fall together.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from sportstradamus.simulation import roster
from sportstradamus.simulation.basketball.inputs import BasketballInputs
from sportstradamus.simulation.basketball.plays import ON_COURT

# The spread of a team's form the weekly fit's pilots are drawn at, in the log odds of a made
# shot: the fit reads its own off them (``anchor.fit_form``), and every game is drawn at
# that one (``BasketballTables.form_sd``).
FORM_START = 0.08
# Rounds ``play_weights`` runs: a team's weights settle to a thousandth of themselves in ten.
WEIGHT_ROUNDS = 20
# Newton steps of a team's lift, each held to ``LIFT_STEP``: a team short four starters
# lands within a hundredth of a player of five on the court in six.
LIFT_STEPS = 8
LIFT_STEP = 2.0
# The furthest a lift may run: past it a team has fewer than five who play.
LIFT_LIMIT = 12.0
# The usage spread a refit's pilots are drawn at: near where its read off them lands (0.19
# to 0.21 over 2025-26), so the slopes it reads through hold at the spread it reads.
USAGE_START = 0.18
# A share whose log odds are spread normally by s around m averages close to the share at
# m / sqrt(1 + _MEAN_OF_SPREAD * s^2): the probit reading of a logistic-normal mean.
_MEAN_OF_SPREAD = np.pi / 8


@dataclass(frozen=True)
class Pregame:
    """One row per simulated game.

    Attributes:
        active: (games, players) whether each player plays.
        share: (games, players) the share of the game each is on the court for; a team's sum
            to five.
        usage: (games, players) each player's weight among the five on the court when one of
            them ends a play.
        lean: (games, players) the log of each player's lean on his weight, drawn at the
            table's ``usage_sd``.
        form: (games, 2) odds on each team's shots.
        pace: (games,) scale on the seconds a play takes.
        tilt: (games, 2) each team's form above its strength, as a strength shift weighs it
            (``GameDraws.tilt``).
    """

    active: np.ndarray
    share: np.ndarray
    usage: np.ndarray
    lean: np.ndarray
    form: np.ndarray
    pace: np.ndarray
    tilt: np.ndarray


def draw_pregame(inputs: BasketballInputs, n_sims: int, rng: np.random.Generator) -> Pregame:
    """Draw every simulated game's lineup, court time, usage lean, pace and team form."""
    n_players = len(inputs.players)
    active = roster.active(
        rng.random((n_sims, n_players)), inputs.play_chance, inputs.promoted_chance, inputs.ahead
    )
    tables = inputs.tables
    lean = tables.usage_sd * rng.standard_normal((n_sims, n_players))
    luck = rng.standard_normal((n_sims, 2))
    tempo = np.exp(tables.pace_sd * rng.standard_normal(n_sims))
    night = rng.standard_normal((n_sims, n_players))
    return Pregame(
        active=active,
        share=court_shares(inputs, active, night).astype(np.float32),
        usage=(play_weights(inputs) * np.exp(lean)).astype(np.float32),
        lean=lean,
        form=np.exp(inputs.strength + tables.form_sd * luck).astype(np.float32),
        pace=(tempo * inputs.pace.prod()).astype(np.float32),
        # Strength reaches a game through its form alone, and a normal draw ``luck`` spreads
        # above its mean is exp(shift * luck / spread) times as likely at a mean ``shift`` higher.
        tilt=(luck / tables.form_sd).astype(np.float32),
    )


def play_weights(inputs: BasketballInputs) -> np.ndarray:
    """Each player's weight among the five on the court when one of them ends a play.

    A usage is the share of his team's plays a player ended while on the court, beside
    whoever shared it with him. Dealt by the usages themselves, a star beside four usual
    teammates ends fewer plays than his share, the five's usages summing past the whole,
    and five reserves each end more. A weight is what ends a player his usage beside four
    teammates met as often as each is on the court: his usage's odds, times the mean weight
    of those four. The weights of a team are solved together, round by round.
    """
    weight = inputs.usage.astype(float)
    for side in range(2):
        mine = inputs.team == side
        usage, time = inputs.usage[mine], (inputs.seconds * inputs.play_chance)[mine]
        level = time @ usage
        own = usage.copy()
        for _ in range(WEIGHT_ROUNDS):
            others = (time @ own - time * own) / (time.sum() - time)
            own = usage / (1 - usage) * (ON_COURT - 1) * others
            own *= level / (time @ own)
        weight[mine] = own
    return weight


def court_shares(inputs: BasketballInputs, active: np.ndarray, night: np.ndarray) -> np.ndarray:
    """Each player's share of a simulated game on the court, a team's summing to five.

    A player's share moves with the night, by his tier's spread, in log odds, around the
    level that leaves his nights averaging his usual share: a spread about the usual share's
    own log odds would lift every share under half the game. One of the team's top five by
    usual court time who sits moves the teammates of his position up by their tier's cover:
    his minutes go first to those who play his part. A team whose players' shares
    then come short of five on the court, as one missing a starter's do, is lifted until
    they do not, each player by his tier's stretch: the minutes a sitting player leaves go
    mostly to the bench, and a share never passes the whole game.

    Args:
        inputs: The game.
        active: (games, players) whether each player plays.
        night: (games, players) standard normal draws.
    """
    tables = inputs.tables
    spread = tables.minutes_spread[inputs.tier]
    usual = logit(inputs.seconds / inputs.rules.regulation_seconds)
    level = usual * np.sqrt(1 + _MEAN_OF_SPREAD * spread**2) + spread * night
    stretch = tables.minutes_stretch[inputs.tier]
    sides = (inputs.team[:, None] == np.arange(2)).astype(float)
    fifth = [np.sort(inputs.seconds[inputs.team == side])[-ON_COURT] for side in range(2)]
    top = inputs.seconds >= np.take(fifth, inputs.team)
    # A team's players of one position share a cell.
    cell = inputs.team * (inputs.spot.max() + 1) + inputs.spot
    cells = (cell[:, None] == np.arange(cell.max() + 1)).astype(np.float32)
    sitting = (~active & top).astype(np.float32) @ cells
    level = level + tables.minutes_cover[inputs.tier] * (sitting[:, cell] > 0)
    lift = np.zeros((len(active), 2))
    for _ in range(LIFT_STEPS):
        share = active * expit(level + stretch * lift[:, inputs.team])
        slope = (share * (1 - share) * stretch) @ sides
        step = (ON_COURT - share @ sides) / np.maximum(slope, 1e-9)
        lift = np.clip(lift + np.clip(step, -LIFT_STEP, LIFT_STEP), -LIFT_LIMIT, LIFT_LIMIT)
    return active * expit(level + stretch * lift[:, inputs.team])
