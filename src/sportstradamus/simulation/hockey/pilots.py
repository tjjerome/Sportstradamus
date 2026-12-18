"""What hockey's pilots say of the spreads drawn before a game, and of a strong side's saves.

A pilot is one past game simulated at no strength shift (``run.strength_fits``). Beside the
game as it was played it shows how far a night leans a skater's shots, blocks and hits and a
side's shots, and, read at the strength the book's line sets, how many more shots on goal a
strong side takes for the goals it scores.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from sportstradamus.simulation import anchor
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.hockey import plays as pl
from sportstradamus.simulation.hockey.engine import lean_of
from sportstradamus.simulation.hockey.history import History
from sportstradamus.simulation.inputs import Game

# The spreads the pilots are drawn at, near those the first fit read off them: a spread is
# held inside ``anchor.FORM_RANGE`` of its start.
LEAN_START = {"shot_sd": 0.2, "block_sd": 0.25, "hit_sd": 0.3, "flow_sd": 0.08}
# The box stat each skater's lean moves.
_LEANT = {"shot_sd": pl.SHOTS, "block_sd": pl.BLOCKED, "hit_sd": pl.HITS}
# What a unit of strength may add to the log rate of saved shots; a goal's is 1.
SAVE_LOADS = (-0.5, 1.5)


@dataclass
class PilotReads:
    """What each pilot told as it was run; ``keep`` then lets its box go.

    A pilot's box and its leans are five megabytes, and the pilots number thousands.

    Attributes:
        box: By game id, the played counts of ``_LEANT`` by player name.
        told: By ``LEAN_START`` name, ``anchor.lean_told`` of each value.
        saved: Per pilot, the (simulations, 2) shots saved of each side.
        flow: Per pilot, the (simulations, 2) leans on them, on the log scale.
    """

    box: dict[str, pd.DataFrame]
    told: dict[str, list[np.ndarray]] = field(default_factory=lambda: {name: [] for name in _LEANT})
    saved: list[np.ndarray] = field(default_factory=list)
    flow: list[np.ndarray] = field(default_factory=list)

    @classmethod
    def of(cls, history: History, games: Sequence[Game]) -> "PilotReads":
        """Reads of pilots of ``games``, beside their boxes in ``history``."""
        ids = {game.game_id for game in games}
        rows = history.players[history.players["game_id"].isin(ids)]
        named = rows.assign(name=rows["player id"].map(history.names))
        stats = [pl.STATS[stat] for stat in _LEANT.values()]
        return cls(
            {
                game_id: box.drop_duplicates("name").set_index("name")[stats]
                for game_id, box in named.groupby("game_id")
            }
        )

    def keep(self, game: Game, pilot: GameDraws) -> GameDraws:
        """Read a pilot, and hand it back without its box."""
        played = self.box[game.game_id].reindex(pilot.players).to_numpy(float)
        for column, (name, stat) in enumerate(_LEANT.items()):
            leans = lean_of(pilot, name)
            for at in np.flatnonzero(~np.isnan(played[:, column])):
                value = pilot.box[:, at, stat].astype(float)
                self.told[name].append(anchor.lean_told(value, leans[:, [at]], played[at, column]))
        shots = np.column_stack(
            [pilot.box[:, pilot.side == side, pl.SHOTS].sum(axis=1) for side in range(2)]
        )
        goals = np.column_stack(
            [pilot.box[:, pilot.side == side, pl.GOALS].sum(axis=1) for side in range(2)]
        )
        self.saved.append((shots - goals).astype(float))
        # A view would hold the array it is of: every skater's leans here, the box below.
        self.flow.append(lean_of(pilot, "flow_sd").copy())
        none = pilot.box[:, :0].copy()
        return replace(pilot, box=none, first_box=none, lean=None)


def spreads(
    reads: PilotReads,
    pilots: Sequence[GameDraws],
    books: np.ndarray,
    saved: np.ndarray,
    rates: dict,
) -> dict[str, np.ndarray]:
    """The table's leans and ``save_load``, off the pilots as ``keep`` left them.

    Args:
        reads: What they told.
        pilots: The pilots, at no strength shift and a ``save_load`` of 0.
        books: (games, 2) the book's closing team totals.
        saved: (games, 2) the shots of each side saved in the games played.
        rates: The league's ``home_edge`` and ``book_weight``.

    Returns:
        By ``HockeyTables`` field, its value.
    """
    shifts, expected = np.empty(saved.shape), np.empty(saved.shape)
    edge = rates["home_edge"] * anchor.EDGE_BY_TEAM
    for at, (pilot, book) in enumerate(zip(pilots, books, strict=True)):
        own = anchor.weigh(pilot, edge) @ pilot.score
        _, shifts[at] = anchor.meet_book(pilot, own, book, rates["book_weight"])
        expected[at] = anchor.weigh(pilot, shifts[at]) @ reads.saved[at]
    load = fit_save_load(shifts, expected, saved)
    foretold = expected * np.exp(load * shifts)
    foretold *= saved.sum() / foretold.sum()
    flow = []
    for at, (shots, leans) in enumerate(zip(reads.saved, reads.flow, strict=True)):
        for side in range(2):
            # The game played missed what its book foretold, which the pilot was not run at.
            seen = saved[at, side] - foretold[at, side] + shots[:, side].mean()
            flow.append(anchor.lean_told(shots[:, side], leans[:, [side]], seen))
    told = reads.told | {"flow_sd": flow}
    return {"save_load": np.array(load)} | {
        name: np.array(anchor.fit_lean(told[name], start)) for name, start in LEAN_START.items()
    }


def fit_save_load(shifts: np.ndarray, expected: np.ndarray, saved: np.ndarray) -> float:
    """The log rate of saved shots a unit of strength adds.

    The load is the one under which sides' saved shots were likeliest, as Poisson counts that
    go with ``expected`` times ``exp(load * shift)`` at whatever level they were played.

    Args:
        shifts: Each side's strength shift at the book's line.
        expected: Its saved shots there at a load of 0.
        saved: Its saved shots as played.
    """

    def unlikely(load: float) -> float:
        speed = load * shifts
        return saved.sum() * np.log((expected * np.exp(speed)).sum()) - (saved * speed).sum()

    return float(minimize_scalar(unlikely, bounds=SAVE_LOADS, method="bounded").x)
