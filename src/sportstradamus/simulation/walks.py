"""What every league's walk-forward shares: a played game laid out, the usual, the replays as one."""

from collections.abc import Collection, Mapping, Sequence

import numpy as np
import pandas as pd

from sportstradamus.simulation import gates
from sportstradamus.simulation.draws import stat_weights
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.validate import Past

# The columns a player's row of a replay is known by.
ROW = ["game_id", "Player", "market", "segment"]


def laid_out(
    game: Game,
    players: tuple[str, ...],
    playing: Collection[str],
    touches: pd.DataFrame,
    points: pd.DataFrame,
    stats: Sequence[str],
    line: pd.Series,
    offers: pd.DataFrame,
) -> Past:
    """What happened in ``game``, laid out in the order of its simulated ``players``.

    Args:
        game: The game.
        players: The simulation's player names.
        playing: The names of those the roster has playing.
        touches: The game's stored rows: each player's display ``name``, his ``team``, the
            ``stats`` and ``first``, whether the row falls in the first segment.
        points: Its score rows: ``team``, ``points`` and ``first``.
        stats: The engine's box stats, in its order.
        line: The book's ``away`` and ``home`` team totals and ``home_win``, NaN where it
            quoted none.
        offers: Its posted player lines.
    """
    position = {name: at for at, name in enumerate(players)}
    # A touch of anyone the simulation did not list is its team's ``other`` slot's.
    slots = touches["name"].where(touches["name"].isin(position), touches["team"] + " other")
    at = slots.map(position).to_numpy()
    early = touches["first"].to_numpy()
    counts = touches[list(stats)].to_numpy()
    box, first_box = (np.zeros((len(players), len(stats))) for _ in range(2))
    np.add.at(box, at, counts)
    np.add.at(first_box, at[early], counts[early])
    home = points["team"] == game.home
    score, first_score = (
        np.array([rows.loc[~home, "points"].sum(), rows.loc[home, "points"].sum()])
        for rows in (points, points[points["first"]])
    )
    book = line[["away", "home"]].to_numpy(float)
    return Past(
        box=box,
        first_box=first_box,
        score=score,
        first_score=first_score,
        appeared=np.isin(players, playing),
        book=None if np.isnan(book).any() else book,
        home_win=float(line["home_win"]),
        offers=offers,
    )


def usual(
    segments: Mapping[str, pd.DataFrame],
    stats: tuple[str, ...],
    scoring: Mapping[str, Mapping[str, float]],
    markets: list[str],
    names: pd.Series,
    scored: pd.Series,
) -> pd.DataFrame:
    """``MeanYr`` by ``ROW``: a player's mean over the year before each game.

    Args:
        segments: By segment, one row per player and game, every segment in one order:
            ``game_id``, ``game_date``, ``player id`` and the ``stats``.
        stats: The engine's box stats.
        scoring: Its league's weighted sums (``GameDraws.scoring``).
        markets: The markets.
        names: Display name by player id.
        scored: Which of the rows to return a mean for.
    """
    weights = np.column_stack([stat_weights(market, stats, scoring) for market in markets])
    frames = []
    for segment, games in segments.items():
        values = pd.DataFrame(games[list(stats)].to_numpy() @ weights, columns=markets)
        means = gates.usual(games, values)[scored].assign(
            game_id=games["game_id"], Player=games["player id"].map(names)
        )
        long = means.melt(["game_id", "Player"], var_name="market", value_name="MeanYr")
        frames.append(long.assign(segment=segment))
    return pd.concat(frames, ignore_index=True).drop_duplicates(ROW)


def gathered(
    replays: list[dict[str, pd.DataFrame]], means: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """A walk's replays as one frame a name, the players' with ``usual``'s ``MeanYr``."""
    frames = {
        name: pd.concat([each[name] for each in replays], ignore_index=True) for name in replays[0]
    }
    frames["players"] = frames["players"].merge(means, on=ROW, how="left")
    return frames
