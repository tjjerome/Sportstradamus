"""What a run before each stored game could have read: the books' closing totals and the injuries.

A league's weekly table and its walk read both: the book weight off the closing totals, and how
often a listed player goes on to play off the reports as they stood so long before a start.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import norm

from sportstradamus.helpers import remove_accents
from sportstradamus.simulation import roster
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.inputs import (
    WIN_PRICED,
    Game,
    Margin,
    book_totals,
    line_quotes,
    listed_statuses,
)

# ``roster.play_shares``' pull on a thin cell, in players.
CELL_PRIOR = 5.0
# How long before a start the reports the play shares are fitted on were read. An NBA player
# nobody names eight hours out sits one game in twenty; by the tip, one in five hundred. A run
# reads the shares of the lead nearest its own.
REPORT_LEADS = (pd.Timedelta(0), pd.Timedelta(hours=3), pd.Timedelta(hours=8))
# The fewest games with an injury capture the play shares are fitted on: a share by tier and
# by games gone has two dozen cells, and a hundred games list some three thousand players.
CAPTURED_GAMES = 100
# How far past its date a game with no stored start is read to: every quote of the date, and
# none of the next day's, is as the run saw it.
UNSTARTED_READ_PAST = pd.Timedelta(days=2)


def closing_lines(
    archive,
    games: Sequence[Game],
    starts: pd.Series,
    band: tuple[float, float],
    margin: Margin = Margin(),
) -> pd.DataFrame:
    """Each game's closing team totals: the archive's books at its start.

    Args:
        archive: The ``Archive``.
        games: One league's games.
        starts: By ``game_id``, when each started, naive UTC; a game it lacks is read to
            ``UNSTARTED_READ_PAST``.
        band: The league's ``TEAM_TOTAL_BAND``.
        margin: ``inputs.margin_of`` the league.

    Returns:
        By ``game_id``, for the games a book quoted: the implied ``away`` and ``home`` team
        totals (``inputs.book_totals``), and ``home_win``, the book's chance the home team
        wins, NaN in a league whose moneyline is not read.
    """
    league = games[0].league
    quotes = line_quotes(archive, league, {game.date for game in games})
    by_day = dict(tuple(quotes.groupby("game_date")))
    rows = {}
    for game in games:
        start = starts.get(game.game_id)
        timed = replace(game, start=None if pd.isna(start) else start)
        last = game.date + UNSTARTED_READ_PAST
        totals = book_totals(by_day.get(game.date, quotes.iloc[:0]), timed, last, band, margin)
        if totals is not None:
            rows[game.game_id] = totals
    lines = pd.DataFrame.from_dict(rows, orient="index", columns=["away", "home"])
    if league not in WIN_PRICED:
        return lines.assign(home_win=np.nan)
    # The chance ``book_totals`` read the margin off, back again.
    apart, total = lines["home"] - lines["away"], lines["home"] + lines["away"]
    even = (apart - margin.home) / (margin.spread * np.sqrt(total))
    return lines.assign(home_win=norm.cdf(even))


def resolved(names: pd.Series, report: pd.DataFrame, codes: Mapping[str, str]) -> pd.DataFrame:
    """ESPN's injury report under the gamelog's team codes, with each named player's id.

    The report names a player by team and name, so a row counts for the gamelog's player of
    that name only on that team.

    Args:
        names: Display name by player id (``history.names``).
        report: ``inputs.listed_statuses``.
        codes: The report's own team codes to the gamelog's, where they differ.
    """
    ids = dict(zip(names.map(remove_accents), names.index, strict=True))
    return report.assign(
        team=report["team"].replace(codes), **{"player id": report["name"].map(ids)}
    )


def captured_reports(
    league: str, history, starts: pd.Series, lead: pd.Timedelta, codes: Mapping[str, str]
) -> tuple[pd.DataFrame, list[str]]:
    """Each stored game's injury report as a run ``lead`` before its start read it.

    Args:
        league: League code.
        history: The league's games: ``teams`` and ``names``.
        starts: When each started, by ``game_id``.
        lead: How long before.
        codes: ``resolved``'s.

    Returns:
        The reports (``game_id``, ``team``, ``player id`` and ``status``), and the id of
        every game a capture was that old for.
    """
    reports, reported = [], []
    for game_id, start in starts.reindex(history.teams["game_id"].unique()).dropna().items():
        report = listed_statuses(league, start - lead)
        # No capture is that old, or the feed was down: it lists a hundred players any day.
        if report.empty:
            continue
        reported.append(game_id)
        reports.append(resolved(history.names, report, codes).assign(game_id=game_id))
    columns = ["game_id", "team", "player id", "status"]
    if not reports:
        return pd.DataFrame(columns=columns), reported
    return pd.concat(reports, ignore_index=True)[columns], reported


def play_shares(
    league: str,
    history,
    starts: pd.Series,
    codes: Mapping[str, str],
    game_time: Collection[str],
    recent_games: int,
    tiers: int,
) -> dict:
    """``roster.play_shares`` by how long before a start the report was read.

    Args:
        league: League code.
        history: The league's games: ``players``, whose ``position`` groups those a named
            teammate stands ahead of, ``teams`` and ``names``.
        starts: When each started, by ``game_id``; a game with none is left out.
        codes: ``resolved``'s.
        game_time: The statuses that leave a player's game open.
        recent_games: ``roster.play_shares``'.
        tiers: The same.

    Returns:
        ``lead_hours`` (``REPORT_LEADS``) and ``by_lead``, each lead's ``play_share``.

    Raises:
        RefitRefused: A capture was old enough for fewer than ``CAPTURED_GAMES`` games.
    """
    by_lead = []
    for lead in REPORT_LEADS:
        reports, reported = captured_reports(league, history, starts, lead, codes)
        if len(reported) < CAPTURED_GAMES:
            raise RefitRefused(
                f"the injury captures cover {len(reported)} stored games "
                f"{lead / pd.Timedelta(hours=1):.0f} h before their starts, "
                f"under {CAPTURED_GAMES}"
            )
        by_lead.append(
            roster.play_shares(
                history.players,
                history.teams,
                reports,
                reported,
                game_time,
                CELL_PRIOR,
                recent_games,
                tiers,
            )
        )
    return {
        "lead_hours": [lead / pd.Timedelta(hours=1) for lead in REPORT_LEADS],
        "by_lead": by_lead,
    }


def at_lead(shares: dict, lead: pd.Timedelta | None):
    """What ``shares`` holds ``by_lead`` nearest ``lead`` before a start; without one, the longest's."""
    if lead is None:
        return shares["by_lead"][-1]
    nearest = np.abs(np.subtract(shares["lead_hours"], lead / pd.Timedelta(hours=1))).argmin()
    return shares["by_lead"][nearest]
