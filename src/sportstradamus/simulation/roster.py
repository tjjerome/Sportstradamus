"""Who is listed for a game, and how likely each is to play."""

import pandas as pd

from sportstradamus.simulation.inputs import Game


def recent_players(appearances: pd.DataFrame, team: str, date: pd.Timestamp, games: int) -> list:
    """Players who appeared for ``team`` in its last ``games`` games before ``date``.

    A player who has since appeared for another team is left out: he was traded or cut.

    Args:
        appearances: One row per player and game: ``game_id``, ``game_date``, ``team`` and
            ``player id``, oldest first.
        team: The team's code.
        date: Only games before this count.
        games: How many of the team's latest games to look back over.
    """
    earlier = appearances[appearances["game_date"] < date]
    of_team = earlier[earlier["team"] == team]
    window = of_team.drop_duplicates("game_id", keep="last")["game_id"].tail(games)
    seen = of_team.loc[of_team["game_id"].isin(window), "player id"].unique()
    latest = earlier[earlier["player id"].isin(seen)].drop_duplicates("player id", keep="last")
    return latest.loc[latest["team"] == team, "player id"].tolist()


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
        sat = set(recent_players(appearances, team, game.date, games)) - set(appeared)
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
