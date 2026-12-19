"""A game's simulation set against what happened in it, in the scorecard's test-set columns.

Every row a validation reads (a player's market, a posted line, a game line) carries the
result, the simulated mean and where the result fell among the simulated games, under the
names ``training.scorecard`` reads off a model's test set. So a simulation is judged on the
six gates a model is, by the same code (``gates.summarize``).
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from sportstradamus.simulation import anchor
from sportstradamus.simulation.draws import (
    GameDraws,
    chance_over,
    market_values,
    quantiles,
    ranked,
    stat_weights,
)
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import Simulated, simulate_game
from sportstradamus.simulation.scripts import pair_reads
from sportstradamus.training.scorecard import COMPONENT_SUM_QUANTILE_COLUMNS

SEGMENTS = {"full": False, "first": True}
# A box's sides and a score's columns, in their order.
SIDES = ("away", "home")
# A game's lines as ``game_lines`` reads them off scores. The spread is the home team's score
# less the away team's, and the moneyline is it again, priced at a line of 0.
GAME_LINES = ("total", "spread", "moneyline", "away", "home")
# The book's chance of the under at its own main total or spread.
MAIN_LINE_UNDER = 0.5


@dataclass(frozen=True)
class Past:
    """A game already played: what happened in it, and what was posted before it.

    Attributes:
        box: (players, stats) each simulated player's stats, in the simulation's order.
        first_box: The same at the first segment's end.
        score: (2,) points, away then home.
        first_score: The same at the first segment's end.
        appeared: (players,) whether the player has a row in the game.
        book: (2,) the book's implied team totals, away then home; None where it quoted none.
        home_win: The book's chance the home team wins, its hold removed; NaN without one.
        offers: The game's posted player lines: ``Player``, ``market``, ``Line``, ``Result``
            and whatever else a report reads of them.
    """

    box: np.ndarray
    first_box: np.ndarray
    score: np.ndarray
    first_score: np.ndarray
    appeared: np.ndarray
    book: np.ndarray | None
    home_win: float
    offers: pd.DataFrame


def replay(
    simulate: Callable,
    inputs,
    game: Game,
    past: Past,
    book_weight: float,
    markets: Iterable[str],
    marks: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    *,
    pairs: bool = False,
) -> dict[str, pd.DataFrame]:
    """Simulate a game already played, at the engine's own rating and at the book's line.

    The engine's own rating is read off a pilot's worth of simulated games; the run at the
    book's line is the one a board serves, at its count.

    Args:
        simulate: The league's engine.
        inputs: The game's inputs as of its date.
        game: The game.
        past: What happened in it.
        book_weight: Weight on the book in the target.
        markets: Player markets to score, each one the engine's box can form.
        marks: By name, a league's yes-or-no reading of (games, 2) scores (a margin of 3):
            its rows' ``EV`` is the chance and ``Result`` 1 where it happened.
        pairs: Also read each two posted lines on two players together: the nightly replay
            asks, a walk over seasons of games does not.

    Returns:
        By name, each frame with the game's ``game_id``, ``Date`` and ``league``: ``games``
        (a row a team: the book's total, the engine's ``own``, the ``strength`` solved and
        the ``mean`` score under the weights; and for the game, the ``even`` total the
        weighted games are as likely over as under, the weights' ``effective`` number, the
        ``book_weight``, the ``posted_lines`` in markets the box can form, the
        ``unlisted_lines`` of them naming a player it did not list, and the seconds each
        step took), ``lines`` (``line_rows`` of both runs, ``run`` naming ``own`` and
        ``book``), ``players`` (``player_rows`` at the book's line), ``posted``
        (``posted_rows``), ``teams`` (``team_rows``) and, where asked, ``pairs``
        (``scripts.pair_reads`` of the posted lines' overs).
    """
    clock = [perf_counter()]
    own = simulate_game(simulate, inputs, game, None, book_weight, n_sims=anchor.PILOT_SIMS)
    clock.append(perf_counter())
    served = simulate_game(simulate, inputs, game, past.book, book_weight)
    clock.append(perf_counter())
    offers = _formable(served.draws, past.offers)
    posted = posted_rows(served, offers)
    frames = {
        "lines": pd.concat(
            [
                line_rows(own, past, marks).assign(run="own"),
                line_rows(served, past, marks).assign(run="book"),
            ],
            ignore_index=True,
        ),
        "players": player_rows(served, past, markets),
        "posted": posted,
        "teams": team_rows(served, past),
    }
    if pairs:
        overs = offers.rename(columns={"market": "Stat"}).assign(Bet="Over")
        frames["pairs"] = pair_reads(served, overs)
    clock.append(perf_counter())
    seconds = dict(
        zip(("seconds own", "seconds book", "seconds read"), np.diff(clock), strict=True)
    )
    frames["games"] = pd.DataFrame(
        {
            "side": SIDES,
            "team": [game.away, game.home],
            "book": np.nan if past.book is None else past.book,
            "own": served.own,
            "strength": served.strength,
            "mean": served.weights @ served.draws.score,
        }
    ).assign(
        even=anchor.even_line(served.draws.score.sum(axis=1), served.weights),
        effective=anchor.effective_number(served.weights),
        book_weight=book_weight,
        posted_lines=len(offers),
        unlisted_lines=len(offers) - len(posted),
        **seconds,
    )
    stamp = {"game_id": game.game_id, "Date": f"{game.date:%Y-%m-%d}", "league": game.league}
    return {name: frame.assign(**stamp) for name, frame in frames.items()}


def read_rows(
    values: np.ndarray, share: np.ndarray, result: np.ndarray, line: np.ndarray | None = None
) -> pd.DataFrame:
    """Simulated values beside what happened, one row per column of ``values``.

    Args:
        values: (simulations, rows) what each simulated game gave.
        share: (simulations, rows) each simulated game's share of the row's weight.
        result: (rows,) what happened.
        line: (rows,) a line to price each row at; NaN prices nothing.

    Returns:
        ``Result``; ``EV`` and ``Blended_EV``, the simulated mean; ``SUM_CDF`` and
        ``SUM_PMF``, the chance of the result or less and of the result itself; the ``SUM_Q``
        quantiles; ``CRPS``; and with ``line``, ``Line`` and ``P``, the chance over it, a
        push counted as half.
    """
    rising, weight = ranked(values, share)
    reached = np.cumsum(weight, axis=0)
    same = np.isclose(rising, result)
    mean = (weight * rising).sum(axis=0)
    levels = list(COMPONENT_SUM_QUANTILE_COLUMNS)
    # E|X - y| less half of E|X - X'|, the second read off the rising order.
    crps = weight * (np.abs(rising - result) - rising * (2 * reached - weight - 1))
    frame = pd.DataFrame(
        {
            "Result": result,
            "EV": mean,
            "Blended_EV": mean,
            "SUM_CDF": (weight * ((rising < result) | same)).sum(axis=0),
            "SUM_PMF": (weight * same).sum(axis=0),
            **dict(
                zip(
                    COMPONENT_SUM_QUANTILE_COLUMNS.values(),
                    quantiles(rising, weight, levels),
                    strict=True,
                )
            ),
            "CRPS": crps.sum(axis=0),
        }
    )
    if line is not None:
        frame["Line"] = line
        frame["P"] = np.where(np.isnan(line), np.nan, chance_over(values, share, line))
    return frame


def player_rows(sim: Simulated, past: Past, markets: Iterable[str]) -> pd.DataFrame:
    """``read_rows`` of every market of every player who appeared, by ``market`` and ``segment``.

    No rows where ``markets`` names none.
    """
    draws = sim.draws
    appeared = np.flatnonzero(past.appeared)
    names = np.asarray(draws.players)[appeared]
    frames = []
    for market in markets:
        weights = stat_weights(market, draws.stats, draws.scoring)
        for segment, first in SEGMENTS.items():
            box = past.first_box if first else past.box
            simulated = market_values(draws, appeared, weights, sim.weights, first)
            rows = read_rows(*simulated, box[appeared] @ weights)
            frames.append(rows.assign(Player=names, market=market, segment=segment))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def posted_rows(sim: Simulated, offers: pd.DataFrame) -> pd.DataFrame:
    """A game's posted player lines with ``read_rows`` of each, at its line and result.

    A line in a market the box cannot form, or naming a player the simulation did not
    list, is left out.
    """
    offers = _formable(sim.draws, offers)
    if offers.empty:
        return offers
    draws = sim.draws
    position = {name: at for at, name in enumerate(draws.players)}
    listed = offers[offers["Player"].isin(position)]
    frames = []
    for market, posted in listed.groupby("market", sort=False):
        players = posted["Player"].map(position).to_numpy()
        weights = stat_weights(market, draws.stats, draws.scoring)
        simulated = market_values(draws, players, weights, sim.weights)
        rows = read_rows(
            *simulated, posted["Result"].to_numpy(float), posted["Line"].to_numpy(float)
        )
        frames.append(posted.drop(columns=["Result", "Line"]).reset_index(drop=True).join(rows))
    return pd.concat(frames, ignore_index=True) if frames else listed


def team_rows(sim: Simulated, past: Past) -> pd.DataFrame:
    """Each team's box stats, summed over its players, its ``other`` slot among them.

    Returns:
        ``side``, ``team``, ``stat``, ``EV`` (the weighted simulated mean) and ``Result``.
    """
    draws = sim.draws
    frames = []
    for number, side in enumerate(SIDES):
        theirs = draws.side == number
        frames.append(
            pd.DataFrame(
                {
                    "side": side,
                    "team": draws.teams[number],
                    "stat": draws.stats,
                    "EV": sim.weights @ draws.box[:, theirs].sum(axis=1),
                    "Result": past.box[theirs].sum(axis=0),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _formable(draws: GameDraws, offers: pd.DataFrame) -> pd.DataFrame:
    """The offers in markets the box can form; a frame holding no offer is returned as it is."""
    if offers.empty:
        return offers
    formed = [
        market
        for market in offers["market"].unique()
        if stat_weights(market, draws.stats, draws.scoring) is not None
    ]
    return offers[offers["market"].isin(formed)]


def game_lines(score: np.ndarray) -> np.ndarray:
    """(games, 5) ``GAME_LINES`` of (games, 2) scores."""
    spread = score[:, 1] - score[:, 0]
    return np.column_stack([score.sum(axis=1), spread, spread, score]).astype(float)


def line_rows(
    sim: Simulated, past: Past, marks: Mapping[str, Callable[[np.ndarray], np.ndarray]]
) -> pd.DataFrame:
    """``read_rows`` of a game's lines and the league's marks, by ``market`` and ``segment``.

    A full-game total and spread are priced at the book's own (``Line``, with ``Odds`` its
    chance of the under) and the moneyline at 0 against the book's win chance. ``MeanYr`` is
    the book's number for the row: the total, the spread or the team's total.
    """
    book = np.full(2, np.nan) if past.book is None else past.book
    total, spread = book.sum(), book[1] - book[0]
    blank = np.full(len(GAME_LINES) + len(marks), np.nan)
    posted, under = blank.copy(), blank.copy()
    posted[:3] = total, spread, 0.0
    under[:3] = MAIN_LINE_UNDER, MAIN_LINE_UNDER, 1 - past.home_win
    frames = []
    for segment, first in SEGMENTS.items():
        simulated = sim.draws.first_score if first else sim.draws.score
        happened = (past.first_score if first else past.score)[None]
        values, result = (
            np.column_stack([game_lines(score), *(mark(score) for mark in marks.values())])
            for score in (simulated, happened)
        )
        share = np.broadcast_to(sim.weights[:, None], values.shape)
        rows = read_rows(values, share, result[0], blank if first else posted)
        frames.append(
            rows.assign(
                market=[*GAME_LINES, *marks],
                segment=segment,
                Odds=blank if first else under,
                MeanYr=[total, spread, spread, *book, *[total] * len(marks)],
            )
        )
    return pd.concat(frames, ignore_index=True)
