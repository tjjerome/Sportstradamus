"""One game as every engine is handed it: who meets whom, and when."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Game:
    """A game to simulate.

    Attributes:
        league: League code.
        game_id: The gamelog's id of the game.
        date: Game date, midnight.
        season: The season it belongs to, as the league's gamelog numbers them.
        away: Away team's gamelog code.
        home: Home team's gamelog code.
        playoff: Whether it is a postseason game.
    """

    league: str
    game_id: str
    date: pd.Timestamp
    season: int
    away: str
    home: str
    playoff: bool = False
