"""One game as every engine is handed it, and what a run reads of it as of its own moment."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.helpers import remove_accents
from sportstradamus.helpers.io import INJURY_CAPTURE_DIR

REPORT_COLUMNS = ["team", "name", "status"]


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


def book_totals(
    quotes: pd.DataFrame, game: Game, at: pd.Timestamp, band: tuple[float, float]
) -> np.ndarray | None:
    """The books' implied team totals for a game as a run at ``at`` saw them.

    A book counts by its newest quote at or before ``at``, and a team's total is the median
    over the books whose quote lies inside ``band``. The archive holds quotes no game could
    reach (a total of 582, or of -74), and one such quote moves a mean, never this median.

    Args:
        quotes: ``Archive.get_team_quotes`` of the league's ``Totals`` market.
        game: The game.
        at: The run's stamp.
        band: The lowest and the highest team total a game of the league can be quoted at.

    Returns:
        (2,) away then home; None where either team has no quote left.
    """
    known = quotes[(quotes["game_date"] == game.date) & (quotes["observed_at"] <= at)]
    newest = known.sort_values("observed_at").drop_duplicates(["entity", "book"], keep="last")
    sound = newest[newest["ev"].between(*band)]
    totals = sound.groupby("entity")["ev"].median().reindex([game.away, game.home])
    return None if totals.isna().any() else totals.to_numpy()


def listed_statuses(league: str, at: pd.Timestamp) -> pd.DataFrame:
    """A league's injury report as a run at ``at`` saw it: the newest capture no later than it.

    Returns:
        ``team`` under the report's own code, ``name`` as the gamelogs spell one
        (``remove_accents``) and ``status``; no rows where no capture is that old.
    """
    day, clock = f"date={at:%Y-%m-%d}", f"{at:%H%M%S}.parquet"
    days = sorted(path.name for path in (INJURY_CAPTURE_DIR / league).glob("date=*"))
    for held in reversed([name for name in days if name <= day]):
        polls = sorted(path.name for path in (INJURY_CAPTURE_DIR / league / held).iterdir())
        polls = [name for name in polls if held < day or name <= clock]
        if polls:
            report = pd.read_parquet(
                INJURY_CAPTURE_DIR / league / held / polls[-1], columns=REPORT_COLUMNS
            )
            return report.assign(name=report["name"].map(remove_accents))
    return pd.DataFrame(columns=REPORT_COLUMNS)
