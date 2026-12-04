"""Who is listed for a game, and how likely each is to play."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from sportstradamus.simulation.inputs import Game


def games_since(appearances: pd.DataFrame, team: str, date: pd.Timestamp, games: int) -> pd.Series:
    """By player, how many of ``team``'s games it is since his last, the one on ``date`` included.

    1 for a player in its last game before ``date``, 2 for one who sat that game out. A
    player whose last game was for another team is left out: he was traded or cut.

    Args:
        appearances: One row per player and game: ``game_id``, ``game_date``, ``team`` and
            ``player id``, oldest first.
        team: The team's code.
        date: Only games before this count.
        games: The most a listed player may read; one longer gone is left out.

    Returns:
        The count by ``player id``.
    """
    # Only the columns read: a league's appearances run to a hundred, and every game of a
    # run cuts them at its date.
    earlier = appearances.loc[appearances["game_date"] < date, ["game_date", "team", "player id"]]
    latest = earlier.drop_duplicates("player id", keep="last")
    latest = latest[latest["team"] == team]
    played = earlier.loc[earlier["team"] == team, "game_date"].drop_duplicates().to_numpy()
    since = (played[None, :] > latest["game_date"].to_numpy()[:, None]).sum(axis=1) + 1
    return pd.Series(since, latest["player id"].to_numpy())[since <= games]


def past(appearances: pd.DataFrame, game: Game, games: int) -> pd.DataFrame:
    """The roster of a game already played: who appeared, and who of late did not.

    A player who appeared plays; one who was in his team's last ``games`` games and did not
    appear sits, so his share is handed to those who played. This is what a run before the
    game could know only if every inactive list were certain.

    Returns:
        ``player id``, ``side`` (0 away, 1 home) and ``play_chance`` (1 or 0).
    """
    played = appearances[appearances["game_id"] == game.game_id]
    sides = []
    for side, team in enumerate((game.away, game.home)):
        appeared = played.loc[played["team"] == team, "player id"]
        sat = set(games_since(appearances, team, game.date, games).index) - set(appeared)
        sides.append(
            pd.DataFrame(
                {
                    "player id": [*appeared, *sorted(sat)],
                    "side": side,
                    "play_chance": [1.0] * len(appeared) + [0.0] * len(sat),
                }
            )
        )
    return pd.concat(sides, ignore_index=True)


def listed(
    appearances: pd.DataFrame, game: Game, report: pd.DataFrame, play_share: Mapping
) -> pd.DataFrame:
    """The roster a run before the game can know: who played of late, and what the report says.

    A player the report names plays at the share players of his status went on to play, and
    not at all under a status that leaves no game open. One it does not name plays at the
    share of unlisted players as many of their team's games on from their last: few of those
    who have missed one since, who have mostly left the active roster without a report
    saying so, and most of those in its last game, the more surely the larger his part in it.

    Args:
        appearances: As ``games_since`` reads them, with ``tier``: the league's whole-number
            band of the player's part in the game, 0 the smallest.
        game: The game.
        report: The injury report: ``team``, ``player id`` and ``status``. A row counts for
            the player of that id on that team.
        play_share: ``listed``, the share who played by status; ``unlisted``, the same for
            players no report named by ``games_since``, 1 first, its length how far back
            the roster looks; ``last_game``, the same for those in their team's last game by
            the ``tier`` of their part in it.

    Returns:
        ``player id``, ``side`` (0 away, 1 home) and ``play_chance``.
    """
    unlisted, last_game = np.asarray(play_share["unlisted"]), np.asarray(play_share["last_game"])
    status = report.drop_duplicates(["team", "player id"]).set_index(["team", "player id"])
    earlier = appearances.loc[appearances["game_date"] < game.date, ["player id", "tier"]]
    tier = earlier.drop_duplicates("player id", keep="last").set_index("player id")["tier"]
    sides = []
    for side, team in enumerate((game.away, game.home)):
        since = games_since(appearances, team, game.date, len(unlisted))
        named = status["status"].reindex([(team, player) for player in since.index])
        chance = named.map(play_share["listed"]).fillna(0.0)
        unnamed = np.where(since == 1, last_game[tier[since.index]], unlisted[since - 1])
        sides.append(
            pd.DataFrame(
                {
                    "player id": since.index,
                    "side": side,
                    "play_chance": chance.where(named.notna(), unnamed).to_numpy(),
                }
            )
        )
    return pd.concat(sides, ignore_index=True)
