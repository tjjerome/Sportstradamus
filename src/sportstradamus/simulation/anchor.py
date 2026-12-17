"""Meeting the book's game line.

The book's implied team totals set the level of a simulated game; the simulation sets
everything else. A team's strength is the one handle on that level. ``solve_strength`` finds
the shift that brings each team's mean score to the book's total before the full simulation,
and ``meet_book`` then reads the simulated games at the strength where they meet the book's
line as a book states it (as likely over its total as under): that takes out what the solve
left, and follows a small move of the line since.

Games are read at another strength by weight (``weigh``): each counts as often as it would
have been drawn there, so every count in it moves as a fresh simulation at that strength
would move it. The further the shift, the fewer games the weights are worth
(``effective_number``), which is what sends a game whose line has moved far back to be
simulated afresh.
"""

from collections.abc import Callable, Iterable, Sequence

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from sportstradamus.simulation.draws import GameDraws

# Simulated games of a pilot run: enough to place a team's mean score within about 1 %.
PILOT_SIMS = 2_000
# Pilot runs after the first that the solve may take.
MAX_STEPS = 4
# Share of its games a pilot must still be worth at the shift read off it for that shift to
# stand. Under it the shift is a rough one, and a pilot run there reads the rest.
PILOT_TRUST = 0.5
# How far one reading may shift a set of games, in spreads of their tilt. With both teams
# at it under a seventh of the games carry the weight: too few to read a mean score off.
TILT_LIMIT = 1.0
# How far ``fit_form`` may move a form spread from the one its pilots were drawn at, as
# multiples of it. A pilot's points answer its form in a straight line only near where it
# was drawn, and a spread at either end is one the health check asks someone to read.
FORM_RANGE = (0.5, 2.0)
# Newton steps of the shift's solve, and the gap in points at which it stops; it converges
# in a handful.
TILT_STEPS = 25
TILT_TOLERANCE = 1e-9
# What a home edge adds to each team's strength, away then home: the home team plays that far
# above its own strength and the away team as far below.
EDGE_BY_TEAM = np.array([-1.0, 1.0])
# Four rounds usually align the total. Allow more when the median is thinly sampled.
LIFT_INITIAL_ROUNDS = 4
LIFT_ROUNDS = 10
# Each team receives half of the lift, so this resolves the total to a hundredth of a point.
LIFT_TOLERANCE = 0.005


def target_scores(own: np.ndarray, book: np.ndarray | None, book_weight: float) -> np.ndarray:
    """Each team's target mean score: the engine's own and the book's, blended on the log scale.

    Args:
        own: (2,) the engine's mean scores at no strength shift.
        book: (2,) the book's implied team totals, None when no book quotes the game.
        book_weight: Weight on the book, 0 to 1.
    """
    if book is None:
        return own
    return np.exp((1 - book_weight) * np.log(own) + book_weight * np.log(book))


def solve_strength(
    pilot: Callable[[np.ndarray], GameDraws],
    book: np.ndarray | None,
    book_weight: float,
    home_win: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The strength shift per team at which the engine's games meet the book's line.

    A pilot's games, read at the strength where they meet the line (``meet_book``), say how
    far that strength lies from the pilot's. Where it lies so far that the pilot is worth
    under ``PILOT_TRUST`` of its games there, the reading is a rough one, and a pilot run at
    it reads the rest. Each pilot runs on the game's own seed.

    Args:
        pilot: A pilot's simulated games at a given (2,) strength shift.
        book: (2,) the book's implied team totals, None when no book quotes the game.
        book_weight: Weight on the book in the target.
        home_win: ``meet_book``'s.

    Returns:
        The (2,) strength shift, and the (2,) mean scores at no shift: the engine's own
        expectation, which ``target_scores`` reads again when the line moves.
    """
    strength = np.zeros(2)
    games = pilot(strength)
    own = games.score.mean(axis=0)
    if book is None:
        return strength, own
    for pilots_left in reversed(range(1 + MAX_STEPS)):
        _, shift = meet_book(games, own, book, book_weight, home_win)
        strength = strength + shift
        worth = effective_number(weigh(games, shift))
        if worth >= PILOT_TRUST * len(games.tilt) or not pilots_left:
            break
        games = pilot(strength)
    return strength, own


def weigh(games: GameDraws, shift: np.ndarray) -> np.ndarray:
    """Simulated games' weights at a strength ``shift`` from the one they were drawn at.

    A strength that moves a pregame draw makes a game ``exp(shift @ tilt)`` times as likely.
    One that speeds a stream of events through the game multiplies its likelihood by the
    stream's speed-up once per event, and takes off what the faster stream was to add over
    the game's own course: ``exposure`` times the speed-up less one.

    Args:
        games: The simulated games.
        shift: (2,) the strength shift.

    Returns:
        (simulations,) weights summing to 1.
    """
    likelihood = games.tilt @ shift
    if games.exposure is not None:
        likelihood = likelihood - np.einsum(
            "gts,ts->g", games.exposure, np.expm1(np.multiply.outer(shift, games.loads))
        )
    weights = np.exp(likelihood)
    return weights / weights.sum()


def _answer(games: GameDraws, shift: np.ndarray) -> np.ndarray:
    """(simulations, 2) how each game's log weight answers each team's strength at ``shift``."""
    if games.exposure is None:
        return games.tilt
    speed = games.loads * np.exp(np.multiply.outer(shift, games.loads))
    return games.tilt - np.einsum("gts,ts->gt", games.exposure, speed)


def shift_to(values: np.ndarray, targets: np.ndarray, games: GameDraws) -> np.ndarray:
    """The strength shift at which two means read off simulated games meet their targets.

    Newton steps on the two means. The shift is held within ``TILT_LIMIT`` spreads of the
    games' tilt, so a target further off than the games can be read is left unmet; how few
    games the weights are then worth says so (``effective_number``).

    Args:
        values: (simulations, 2) what each simulated game gave: its scores, or another pair
            the two teams' strengths move.
        targets: (2,) target means.
        games: The simulated games.

    Returns:
        The (2,) shift; ``weigh`` gives its weights.
    """
    shift = np.zeros(2)
    limit = TILT_LIMIT / _answer(games, shift).std(axis=0)
    for _ in range(TILT_STEPS):
        weights = weigh(games, shift)
        mean = weights @ values
        gap = targets - mean
        if np.abs(gap).max() < TILT_TOLERANCE:
            break
        # How each mean answers each team's shift: its covariance with the answer of the log
        # weight to it.
        answer = _answer(games, shift)
        response = (values * weights[:, None]).T @ answer - np.outer(mean, weights @ answer)
        shift = np.clip(shift + np.linalg.solve(response, gap), -limit, limit)
    return shift


def even_line(values: np.ndarray, weights: np.ndarray) -> float:
    """The line a whole-number count is as likely to land over as under, a push split.

    Each whole number's weight is spread over the step around it, which prices a half-point
    line with no push and a whole line with half of it on either side.

    Args:
        values: (simulations,) whole numbers.
        weights: (simulations,) their weights.
    """
    levels, mass = weighed_counts(values, weights)
    reached = np.cumsum(mass)
    half = reached[-1] / 2
    at = np.searchsorted(reached, half)
    return float(levels[at] - 0.5 + (half - (reached[at] - mass[at])) / mass[at])


def weighed_counts(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct ``values``, rising, and the weight on each.

    Args:
        values: (simulations,) whole numbers.
        weights: (simulations,) their weights.
    """
    levels, slot = np.unique(values, return_inverse=True)
    return levels, np.bincount(slot, weights)


def as_means(book: np.ndarray, total: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """A book's team totals as mean scores.

    A book's total is the line it prices evenly: the game is as likely to go over it as
    under. A game's total runs further over that line than under it, so its mean lies
    above, and each team's book total is lifted by half that gap. The margin is left be:
    played margins lie as far to one side of the book's as to the other.

    Args:
        book: (2,) the book's implied team totals.
        total: (simulations,) simulated total scores.
        weights: (simulations,) their weights, summing to 1.
    """
    return book + (weights @ total - even_line(total, weights)) / 2


def meet_book(
    games: GameDraws,
    own: np.ndarray,
    book: np.ndarray,
    book_weight: float,
    home_win: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Target mean scores for a book's line, and the strength shift that meets them.

    The book's totals are read ``as_means`` of the weighted games before ``target_scores``
    weighs the engine's own expectation in. At full weight on the book the weighted games
    go over its total as often as under, and their mean margin is the book's.

    Args:
        games: The simulated games.
        own: (2,) the engine's mean scores at no strength shift.
        book: (2,) the book's implied team totals.
        book_weight: Weight on the book, 0 to 1.
        home_win: The book's chance the home team wins, for a league whose margins it prices
            better by it than by a spread: ``book`` then gives the game's total alone, and
            the margin is the one at which the home team wins that often, in a league whose
            games never end level. None reads the margin off ``book``.

    Returns:
        The (2,) target mean scores, and the (2,) strength shift whose weights (``weigh``)
        meet them.
    """
    scores = games.score.astype(float)
    total = scores.sum(axis=1)

    def means(shift: np.ndarray) -> np.ndarray:
        """The book's line as mean scores, its total lifted as the games weigh at ``shift``."""
        lifted = as_means(book, total, weigh(games, shift))
        if home_win is None:
            return lifted
        read = np.column_stack([total, scores[:, 1] > scores[:, 0]])
        met = shift_to(read, np.array([lifted.sum(), home_win]), games)
        return weigh(games, met) @ scores

    shift = np.zeros(2)
    lifted = previous = means(shift)
    for round_number in range(1, LIFT_ROUNDS + 1):
        targets = target_scores(own, lifted, book_weight)
        shift = shift_to(scores, targets, games)
        revised = means(shift)
        step = revised[0] - lifted[0]
        if round_number >= LIFT_INITIAL_ROUNDS:
            if abs(step) < LIFT_TOLERANCE:
                break
            # A discrete total can put successive weighted medians on opposite sides of the line.
            if step * (lifted[0] - previous[0]) < 0:
                revised = (lifted + revised) / 2
        previous, lifted = lifted, revised
    return targets, shift


def fit_edge(pilots: Sequence[GameDraws], gap: float) -> float:
    """The home edge: the strength a home team plays above its own, and an away team below.

    The edge is the one that parts their scores by ``gap``. A team's score answers the other
    team's strength as well as its own, so an edge parts the two scores by more than its own
    size. Pilots of past games at no edge, read at each edge tried (``weigh``), say by how much.

    Args:
        pilots: Pilot games of past matchups, simulated at no edge.
        gap: Half the log of home points over away points, as the league's games were played.

    Raises:
        ValueError: ``gap`` lies further than the pilots can be read (``TILT_LIMIT``).
    """

    def parted(edge: float) -> float:
        points = sum(weigh(games, edge * EDGE_BY_TEAM) @ games.score for games in pilots)
        return np.log(points[1] / points[0]) / 2

    still = np.zeros(2)
    limit = TILT_LIMIT / max(_answer(games, still).std(axis=0).max() for games in pilots)
    level = parted(0.0)
    return float(brentq(lambda edge: parted(edge) - level - gap, -limit, limit))


def fit_form(pilots: Sequence[GameDraws], drawn_at: float, seen: float) -> float:
    """The spread of a team's form at which simulated points spread as wide as played ones.

    A pilot's points part into what its teams' form drew, their fit on the ``tilt``, and the
    rest. Form's part grows with the square of its spread and the rest stands, so the spread
    that makes up what played points show over the rest is read off the pilots as they are.

    Args:
        pilots: Pilot games of past matchups.
        drawn_at: The form spread they were simulated at.
        seen: Variance of a team's played points around the book's total for it.

    Returns:
        The spread, held inside ``FORM_RANGE`` of ``drawn_at``.
    """
    form = rest = 0.0
    for games in pilots:
        design = np.column_stack([np.ones(len(games.tilt)), games.tilt])
        score = games.score.astype(float)
        told = design @ np.linalg.lstsq(design, score, rcond=None)[0]
        form += told.var(axis=0).mean()
        rest += (score - told).var(axis=0).mean()
    wider = np.sqrt(max(seen * len(pilots) - rest, 0.0) / form)
    return float(drawn_at * np.clip(wider, *FORM_RANGE))


def fit_lean(units: Iterable[tuple[np.ndarray, np.ndarray, float]], drawn_at: float) -> float:
    """The lean spread at which simulated values spread around their mean as played ones do.

    A pilot's values part into what the leans drawn beside them told, their fit on the
    leans, and the rest. The engine answers a game as it goes, so a value carries only part
    of a lean, and teammates' leans move it too: the fit's slopes. A played game misses the
    pilots' mean by the rest and by its own leans, carried as far, so the spread is what the
    misses show over the rest, read back through the slopes.

    Args:
        units: Per value of a pilot game: its (simulations,) values, the (simulations,
            leans) leans drawn beside them on the log scale, and its value in the game
            played.
        drawn_at: The spread the pilots' leans were drawn at.

    Returns:
        The spread, held inside ``FORM_RANGE`` of ``drawn_at``.
    """
    carried = rest = missed = 0.0
    for value, leans, seen in units:
        design = np.column_stack([np.ones(len(value)), leans])
        fitted, *_ = np.linalg.lstsq(design, value, rcond=None)
        left = value - design @ fitted
        noise = left @ left / (len(value) - design.shape[1])
        # A slope fitted on noise alone squares to more than nothing; its own variance
        # comes off, or a dozen leans that move nothing would read as carried.
        own = noise * np.diag(np.linalg.pinv(design.T @ design))[1:]
        carried += (fitted[1:] ** 2 - own).sum()
        rest += noise
        missed += (seen - value.mean()) ** 2
    wider = np.sqrt(max(missed - rest, 0.0) / carried) / drawn_at
    return float(drawn_at * np.clip(wider, *FORM_RANGE))


def fit_book_weight(
    pilots: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    book: np.ndarray,
    played: np.ndarray,
) -> float:
    """The weight on the book's team totals under which past scores were best foretold.

    The weight is the one whose blend of the engine's own expectation and the book's totals
    (``target_scores``, the totals ``as_means`` of each game's pilot) misses the scores
    played by the least squares.

    Args:
        pilots: Per game, the (simulations, 2) scores of a pilot run.
        weights: Per game, the (simulations,) weights its pilot is read by.
        book: (games, 2) the book's team totals at the close.
        played: (games, 2) the scores played.
    """
    own = np.array([weight @ scores for weight, scores in zip(weights, pilots, strict=True)])
    lifted = np.array(
        [
            as_means(quote, scores.sum(axis=1), weight)
            for quote, scores, weight in zip(book, pilots, weights, strict=True)
        ]
    )
    found = minimize_scalar(
        lambda book_weight: ((played - target_scores(own, lifted, book_weight)) ** 2).sum(),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    return float(found.x)


def effective_number(weights: np.ndarray) -> float:
    """How many equally weighted simulated games the weighted ones are worth."""
    return float(weights.sum() ** 2 / (weights**2).sum())
