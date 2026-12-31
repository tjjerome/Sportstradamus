"""One game as every engine is handed it, and what a run reads of it as of its own moment."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import NamedTuple, TypeVar

import numpy as np
import pandas as pd
from scipy.stats import norm

from sportstradamus.helpers import remove_accents
from sportstradamus.helpers.io import INJURY_CAPTURE_DIR, newest_capture
from sportstradamus.stats.wnba import TEAM_ABBR_FIXUPS as WNBA_CODES

REPORT_COLUMNS = ["team", "name", "status"]
# A game's date is its day in this zone.
GAME_DAY_ZONE = "US/Eastern"
# The archive's market of a book's implied team total.
TEAM_TOTALS = "Totals"
# Its market of a team's chance to win, the hold removed.
MONEYLINE = "Moneyline"
# The leagues whose margin is read off the moneyline. The archive's hockey and baseball team
# totals split a game's by the 1.5-goal puck line and the 1.5-run line, whose margin runs two
# thirds too wide (the NHL's 2022-23 to 2026-27, MLB's 2024 to 2026).
WIN_PRICED = ("NHL", "MLB")
# The lowest and the highest chance to win a book quotes a team of theirs at before a game;
# one taken while a game is played runs past them.
_WIN_BAND = (0.05, 0.95)
# The codes the archive's older rows name a league's teams by, to its gamelog's: the WNBA's game
# lines of 2022 to 2024, and Portland's of early 2026, were stored under the books' own.
_QUOTED_AS = {"WNBA": WNBA_CODES}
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


def line_quotes(archive, league: str, dates: Iterable) -> pd.DataFrame:
    """The books' quotes a league's game lines are read off (``book_totals``), by ``market``.

    Each ``entity`` is the team's code as the league's gamelog writes it.

    Args:
        archive: The ``Archive``.
        league: League code.
        dates: The games' dates.
    """
    markets = (TEAM_TOTALS, MONEYLINE) if league in WIN_PRICED else (TEAM_TOTALS,)
    quoted = [
        archive.get_team_quotes(league, market, dates).assign(market=market) for market in markets
    ]
    quotes = pd.concat(quoted, ignore_index=True)
    return quotes.assign(entity=quotes["entity"].replace(_QUOTED_AS.get(league, {})))


class Margin(NamedTuple):
    """How ``book_totals`` reads a margin off a moneyline.

    Attributes:
        spread: How many square roots of a game's total its margin spreads by: 1 where
            scores come one by one at steady rates, more where they come in bunches.
        home: The home side's margin in a game either side is as likely to win: 0 where
            both sides play the same game, under it where a home side ahead forgoes its
            last turn at bat.
    """

    spread: float = 1.0
    home: float = 0.0


def margin_of(rates: Mapping) -> Margin:
    """A league's ``Margin``: what its weekly table fitted, or a count's where it fits none."""
    return Margin(rates.get("margin_spread", 1.0), rates.get("margin_home", 0.0))


def book_totals(
    quotes: pd.DataFrame,
    game: Game,
    at: pd.Timestamp,
    band: tuple[float, float],
    margin: Margin = Margin(),
) -> np.ndarray | None:
    """The books' implied team totals for a game as a run at ``at`` saw them.

    A book counts by its newest quote at or before ``at`` and the game's start: the books
    go on quoting a game while it is played, and those quotes follow its score. A team's
    total is the median over the books whose quote lies inside ``band``. The archive holds
    quotes no game could reach (a total of 582, or of -74), and one such quote moves a mean,
    never this median.

    A league of ``WIN_PRICED`` keeps the two totals' sum and parts it by the margin at which
    the home team wins as often as the moneyline says. Goals come one by one at steady rates,
    so a margin spreads by the square root of the goals expected; the hockey engine's own
    games hold to that within 0.02 of a goal. Runs come in bunches and a home side ahead
    does not bat last, which ``margin`` says of a league.

    Args:
        quotes: ``line_quotes`` of the league.
        game: The game.
        at: The run's stamp.
        band: The lowest and the highest team total a game of the league can be quoted at.
        margin: ``margin_of`` the league.

    Returns:
        (2,) away then home; None where either team has no quote left in a market read.
    """
    totals = _consensus(quotes[quotes["market"] == TEAM_TOTALS], game, at, band)
    if totals is None or game.league not in WIN_PRICED:
        return totals
    chances = _consensus(quotes[quotes["market"] == MONEYLINE], game, at, _WIN_BAND)
    if chances is None:
        return None
    even = margin.spread * np.sqrt(totals.sum()) * norm.ppf(chances[1] / chances.sum())
    apart = margin.home + even
    return totals.mean() + np.array([-apart, apart]) / 2


def _consensus(
    quotes: pd.DataFrame, game: Game, at: pd.Timestamp, band: tuple[float, float]
) -> np.ndarray | None:
    """One market's two medians, as ``book_totals`` reads each."""
    last = at if game.start is None else min(at, game.start)
    known = quotes[(quotes["game_date"] == game.date) & (quotes["observed_at"] <= last)]
    newest = known.sort_values("observed_at").drop_duplicates(["entity", "book"], keep="last")
    sound = newest[newest["ev"].between(*band)]
    medians = sound.groupby("entity")["ev"].median().reindex([game.away, game.home])
    return None if medians.isna().any() else medians.to_numpy()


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
