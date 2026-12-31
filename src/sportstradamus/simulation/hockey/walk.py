"""The NHL's walk-forward: each season replayed on a table fitted on the games before it."""

from dataclasses import replace

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.simulation import gates, validate, walks
from sportstradamus.simulation.hockey import plays, usage
from sportstradamus.simulation.hockey.engine import simulate
from sportstradamus.simulation.hockey.history import (
    WHOLE_GAME,
    History,
    games_of,
    past_roster,
)
from sportstradamus.simulation.hockey.inputs import League, build_inputs
from sportstradamus.simulation.hockey.league import (
    LEAGUE,
    TEAM_CODES,
    as_league,
    closing_lines,
    fit_tables,
    play_shares,
    roster_at,
    start_shares,
    stored_history,
)
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.past import REPORT_LEADS, captured_reports
from sportstradamus.training.markets import ALL_MARKETS

# The first day of the seasons a validation scores unless told otherwise: 2024-25, 2025-26
# and the season under way, the first on a table warmed by two seasons of games.
SCORED_SINCE = pd.Timestamp("2024-10-01")
# How long before its start a listed replay reads a game's injury report and lineups.
LISTED_LEAD = REPORT_LEADS[0]
# A game one goal apart, one out of reach, and one a side never scored in.
MARKS = {
    "by 1": lambda score: np.abs(score[:, 1] - score[:, 0]) == 1,
    "by 3 or more": lambda score: np.abs(score[:, 1] - score[:, 0]) >= 3,
    "shutout": lambda score: score.min(axis=1) == 0,
}
# The team metrics the health check holds the simulation to, as the box stats summed over
# the numerator and over the denominator; an empty denominator counts team games.
TEAM_RATES = {
    "goals per shot": (("goals",), ("shots",)),
    "assists per goal": (("assists",), ("goals",)),
    "shots per team game": (("shots",), ()),
    "blocks per team game": (("blocked",), ()),
    "hits per team game": (("hits",), ()),
    "power play points per team game": (("powerPlayPoints",), ()),
}
_STATS = list(plays.STATS)
_KEYS = ["game_id", "game_date", "player id"]


def walk(
    since: pd.Timestamp, until: pd.Timestamp, gamelog: pd.DataFrame, listed: bool = False
) -> dict[str, pd.DataFrame]:
    """Replay every stored game of a stretch of days, each season on tables fitted before it.

    A game's roster is who appeared in it and the goalies who started it
    (``history.past_roster``) and its line the archive's books at its start; everything else
    is cut at its date.

    Args:
        since: The first game date to score.
        until: The last.
        gamelog: The gamelog (``history.load_history``).
        listed: Replay each game on the roster the injury report and the lineups captured
            ``LISTED_LEAD`` before its start implied (``history.listed_roster``), which a run
            before the game could know, in place of who went on to appear. The shares of
            listed players who play and of named goalies who start are then read off the
            captured games before ``since``, which the captures must reach behind.

    Returns:
        ``walks.gathered``'s frames over every game. No first period's ice time is among
        them: the store times a player's games alone.
    """
    events = usage.read(LEAGUE, "events")
    history = stored_history(gamelog)
    markets = list(ALL_MARKETS[LEAGUE])
    scored = history.teams["game_date"].between(since, until)
    seasons = sorted(history.teams.loc[scored, "season"].unique())
    starts = history.games["start"]
    lines = closing_lines(history)
    shares, started, named = None, None, {}
    if listed:
        earlier = _before(history, "game_date", since)
        shares, started = play_shares(earlier), start_shares(earlier)
        reports, _ = captured_reports(LEAGUE, history, starts, LISTED_LEAD, TEAM_CODES)
        named = dict(tuple(reports.groupby("game_id")))
    posted_lines = gates.posted_lines(LEAGUE, markets, since)
    offers = dict(tuple(posted_lines.groupby("Date")))
    touches = dict(tuple(_touches(history.periods, history.names).groupby("game_id")))
    replays = []
    for season in seasons:
        table = fit_tables(events, _before(history, "season", season), lines, shares, started)
        league = as_league(history, table)
        games = games_of(history.teams[scored & (history.teams["season"] == season)])
        for game in tqdm(games, desc=f"NHL {season}", unit="game"):
            appeared = past_roster(history, game)
            roster = appeared
            if listed:
                report = named.get(game.game_id, pd.DataFrame(columns=["team", "player id"]))
                start = starts[game.game_id]
                roster = roster_at(league, replace(game, start=start), report, start - LISTED_LEAD)
            inputs = build_inputs(league, game, roster)
            # A day nothing was posted for still hands on the lines' columns.
            posted = offers.get(f"{game.date:%Y-%m-%d}", posted_lines.iloc[:0])
            # Each league's walk hands the core its replays alike, over a past of its own.
            # pylint: disable=duplicate-code
            past = _past(
                game,
                inputs.players,
                touches[game.game_id],
                history.games.loc[game.game_id],
                lines.reindex([game.game_id]).iloc[0],
                posted[posted["Player"].isin(inputs.players)],
            )
            replays.append(
                validate.replay(
                    simulate, inputs, game, past, league.rates["book_weight"], markets, MARKS
                )
            )
    frames = walks.gathered(replays, _usual(history, markets, since, until))
    rows = frames["players"]
    untimed = (rows["market"] == "timeOnIce") & (rows["segment"] == "first")
    return frames | {"players": rows[~untimed]}


def played(league: League, game: Game, players: tuple[str, ...]) -> validate.Past | None:
    """What happened in a stored game, laid out for its simulated ``players``.

    Args:
        league: The league as loaded.
        game: The game.
        players: The simulation's player names.

    Returns:
        The game with no book line and no posted offers; None while the store lacks it.
    """
    history = league.history
    periods = history.periods[history.periods["game_id"] == game.game_id]
    if periods.empty:
        return None
    unlined = pd.Series(np.nan, index=["away", "home", "home_win"])
    touches = _touches(periods, history.names)
    return _past(game, players, touches, history.games.loc[game.game_id], unlined, pd.DataFrame())


def _before(history: History, column: str, end) -> History:
    """``history`` with the rows whose ``column`` falls short of ``end``."""
    players, goalies, teams = (
        frame[frame[column] < end] for frame in (history.players, history.goalies, history.teams)
    )
    return replace(history, players=players, goalies=goalies, teams=teams)


def _touches(periods: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    """The store's box by player and period, as ``walks.laid_out`` reads a game's rows."""
    return periods.assign(name=periods["player"].map(names), first=periods["period"] == 1)


def _past(
    game: Game,
    players: tuple[str, ...],
    touches: pd.DataFrame,
    ended: pd.Series,
    line: pd.Series,
    offers: pd.DataFrame,
) -> validate.Past:
    """``walks.laid_out`` of a game whose first period's score is its players' goals.

    Its final score is the store's (``ended``): a shootout's goal is in no player's box.
    """
    early = touches[touches["first"]].groupby("team")["goals"].sum()
    points = pd.DataFrame(
        [
            {"team": team, "first": first, "points": goals}
            for team, score in ((game.away, ended["away_score"]), (game.home, ended["home_score"]))
            for opening in (early.get(team, 0),)
            for first, goals in ((True, opening), (False, score - opening))
        ]
    )
    playing = touches.loc[touches["period"] == WHOLE_GAME, "name"]
    return walks.laid_out(game, players, playing, touches, points, _STATS, line, offers)


def _usual(
    history: History, markets: list[str], since: pd.Timestamp, until: pd.Timestamp
) -> pd.DataFrame:
    """``walks.usual`` of the full game and of its first period."""
    boxes = history.periods.rename(columns={"player": "player id"})
    rows = pd.concat([history.players[_KEYS], history.goalies[_KEYS]], ignore_index=True)
    segments = {
        name: rows.merge(
            part.groupby(["game_id", "player id"], as_index=False)[_STATS].sum(),
            on=["game_id", "player id"],
            how="left",
        ).fillna(0.0)
        for name, part in (("full", boxes), ("first", boxes[boxes["period"] == 1]))
    }
    in_span = rows["game_date"].between(since, until)
    return walks.usual(segments, plays.STATS, plays.SCORING, markets, history.names, in_span)
