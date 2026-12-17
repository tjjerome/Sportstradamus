"""One game as every engine is handed it, and what a run reads of it as of its own moment."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TypeVar

import numpy as np
import pandas as pd

from sportstradamus.helpers import remove_accents
from sportstradamus.helpers.io import INJURY_CAPTURE_DIR, newest_capture

REPORT_COLUMNS = ["team", "name", "status"]
# The archive's market of a book's implied team total.
TEAM_TOTALS = "Totals"
League = TypeVar("League")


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
        start: When it starts, naive UTC; None where the schedule gives no hour.
    """

    league: str
    game_id: str
    date: pd.Timestamp
    season: int
    away: str
    home: str
    playoff: bool = False
    start: pd.Timestamp | None = None


def book_totals(
    quotes: pd.DataFrame, game: Game, at: pd.Timestamp, band: tuple[float, float]
) -> np.ndarray | None:
    """The books' implied team totals for a game as a run at ``at`` saw them.

    A book counts by its newest quote at or before ``at`` and the game's start: the books
    go on quoting a game while it is played, and those quotes follow its score. A team's
    total is the median over the books whose quote lies inside ``band``. The archive holds
    quotes no game could reach (a total of 582, or of -74), and one such quote moves a mean,
    never this median.

    Args:
        quotes: ``Archive.get_team_quotes`` of the league's ``Totals`` market.
        game: The game.
        at: The run's stamp.
        band: The lowest and the highest team total a game of the league can be quoted at.

    Returns:
        (2,) away then home; None where either team has no quote left.
    """
    last = at if game.start is None else min(at, game.start)
    known = quotes[(quotes["game_date"] == game.date) & (quotes["observed_at"] <= last)]
    newest = known.sort_values("observed_at").drop_duplicates(["entity", "book"], keep="last")
    sound = newest[newest["ev"].between(*band)]
    totals = sound.groupby("entity")["ev"].median().reindex([game.away, game.home])
    return None if totals.isna().any() else totals.to_numpy()


def as_of(league: League, day: pd.Timestamp) -> League:
    """The league with the games before ``day`` alone: what a run of that day had stored.

    Args:
        league: A league module's ``League``: its ``history`` holds ``players`` and
            ``teams``, each row with its ``game_date``.
        day: The run's day.
    """
    history = league.history
    known = replace(
        history,
        players=history.players[history.players["game_date"] < day],
        teams=history.teams[history.teams["game_date"] < day],
    )
    return replace(league, history=known)


def named_games(
    games: Iterable[Game], offers: pd.DataFrame, board_teams: Mapping[str, str]
) -> pd.Series:
    """Each offer's game: the id of the one its ``Team`` plays on its ``Date``.

    Args:
        games: The season's games.
        offers: Offers under history's column names.
        board_teams: The league's ``helpers.BOARD_TEAMS``: a history row scored before the
            scrape named teams by the league's codes carries the board's own.

    Returns:
        By offer; None where the season holds no such game.
    """
    games = tuple(games)
    id_of = {(game.date, team): game.game_id for game in games for team in (game.away, game.home)}
    keys = zip(pd.to_datetime(offers["Date"]), offers["Team"].replace(board_teams), strict=True)
    ids = pd.Series([id_of.get(key) for key in keys], offers.index, dtype=object)
    if "Game Window" in offers:
        game_rows = offers.loc[offers["Game Window"].notna()]
        known = {game.game_id for game in games}
        fixtures = pd.DataFrame(
            [(game.date, frozenset((game.away, game.home)), game.game_id) for game in games],
            columns=["date", "teams", "id"],
        )
        unique = fixtures.drop_duplicates(["date", "teams"], keep=False).set_index(
            ["date", "teams"]
        )
        for index, row in game_rows.iterrows():
            if row["Game ID"] in known:
                ids.loc[index] = row["Game ID"]
                continue
            teams = frozenset(
                board_teams.get(row[side], row[side]) for side in ("Team", "Opponent")
            )
            key = (pd.Timestamp(row["Date"]), teams)
            ids.loc[index] = unique["id"].get(key)

    return ids


def listed_statuses(league: str, at: pd.Timestamp) -> pd.DataFrame:
    """A league's injury report as a run at ``at`` saw it: the newest capture no later than it.

    Returns:
        ``team`` under the report's own code, ``name`` as the gamelogs spell one
        (``remove_accents``) and ``status``; no rows where no capture is that old.
    """
    capture = newest_capture(INJURY_CAPTURE_DIR / league, at)
    if capture is None:
        return pd.DataFrame(columns=REPORT_COLUMNS)
    report = pd.read_parquet(capture, columns=REPORT_COLUMNS)
    return report.assign(name=report["name"].map(remove_accents))
