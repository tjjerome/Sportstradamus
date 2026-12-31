"""Basketball's walk-forward: each season replayed on a table fitted on the games before it."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.simulation import gates, validate, walks
from sportstradamus.simulation.basketball import plays, usage
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.history import (
    History,
    games_of,
    listed_roster,
    load_history,
    past_roster,
)
from sportstradamus.simulation.basketball.inputs import League, build_inputs
from sportstradamus.simulation.basketball.league import (
    as_league,
    closing_lines,
    fit_tables,
    play_shares,
    tips,
)
from sportstradamus.simulation.basketball.pbp import TEAM_CODES
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.past import REPORT_LEADS, at_lead, captured_reports
from sportstradamus.training.markets import ALL_MARKETS

# The first day of the seasons a validation scores unless told otherwise. The NBA's: 2024-25,
# 2025-26 and the season under way, the first on a table warmed by the spring of 2024 alone.
# The WNBA's: 2025 and 2026, on tables warmed since 2021.
SCORED_SINCE = {"NBA": pd.Timestamp("2024-10-01"), "WNBA": pd.Timestamp("2025-05-01")}
# How long before its tip a listed replay reads a game's injury report.
LISTED_LEAD = REPORT_LEADS[0]
# The margins of one possession and of two, and of a game out of reach.
MARKS = {
    "within 3": lambda score: np.abs(score[:, 1] - score[:, 0]) <= 3,
    "within 6": lambda score: np.abs(score[:, 1] - score[:, 0]) <= 6,
    "by 15 or more": lambda score: np.abs(score[:, 1] - score[:, 0]) >= 15,
}
# The team metrics the health check holds the simulation to, as the box stats summed over
# the numerator and over the denominator; an empty denominator counts team games.
TEAM_RATES = {
    "field goal rate": (("FGM",), ("FGA",)),
    "three point rate": (("FG3M",), ("FG3A",)),
    "three point share": (("FG3A",), ("FGA",)),
    "free throw rate": (("FTM",), ("FTA",)),
    "offensive rebound share": (("OREB",), ("OREB", "DREB")),
    "assists per make": (("AST",), ("FGM",)),
    "shots per team game": (("FGA",), ()),
    "turnovers per team game": (("TOV",), ()),
    "free throws per team game": (("FTA",), ()),
}
_STATS = list(plays.STATS)
_KEYS = ["game_id", "game_date", "player id"]


def walk(
    code: str,
    since: pd.Timestamp,
    until: pd.Timestamp,
    gamelog: pd.DataFrame,
    listed: bool = False,
) -> dict[str, pd.DataFrame]:
    """Replay every stored game of a stretch of days, each season on tables fitted before it.

    A game's roster is who appeared in it (``history.past_roster``) and its line the
    archive's books at its tip; everything else is cut at its date.

    Args:
        code: The league.
        since: The first game date to score.
        until: The last.
        gamelog: Its gamelog (``history.load_history``).
        listed: Replay each game on the roster the injury report captured ``LISTED_LEAD``
            before its tip implied (``history.listed_roster``), which a run before the game
            could know, in place of who went on to appear. The play shares are then read
            off the captured games before ``since``, which the captures must reach behind.

    Returns:
        ``walks.gathered``'s frames over every game.
    """
    events, stints = usage.read_store(code)
    history = load_history(usage.read_box(code), gamelog, code)
    markets = list(ALL_MARKETS[code])
    scored = history.teams["game_date"].between(since, until)
    seasons = sorted(history.teams.loc[scored, "season"].unique())
    starts = tips(history)
    lines = closing_lines(history, starts)
    shares, named = None, {}
    if listed:
        earlier = _before(history, history.players["game_date"] < since)
        shares = play_shares(earlier, starts)
        reports, _ = captured_reports(code, history, starts, LISTED_LEAD, TEAM_CODES[code])
        named = dict(tuple(reports.groupby("game_id")))
    posted_lines = gates.posted_lines(code, markets, since)
    offers = dict(tuple(posted_lines.groupby("Date")))
    touches = dict(tuple(_touches(history).groupby("game_id")))
    replays = []
    for season in seasons:
        before = _before(history, history.players["season"] < season)
        table = fit_tables(events, stints, before, lines, shares)
        league = as_league(history, table)
        games = games_of(history.teams[scored & (history.teams["season"] == season)], code)
        for game in tqdm(games, desc=f"{code} {season}", unit="game"):
            appeared = past_roster(history, game)
            roster = appeared
            if listed:
                report = named.get(game.game_id, pd.DataFrame(columns=["team", "player id"]))
                share = at_lead(league.rates["play_share"], LISTED_LEAD)
                roster = listed_roster(history, game, report, share)
            inputs = build_inputs(league, game, roster)
            # A day nothing was posted for still hands on the lines' columns.
            posted = offers.get(f"{game.date:%Y-%m-%d}", posted_lines.iloc[:0])
            past = _past(
                game,
                inputs.players,
                appeared.loc[appeared["play_chance"] > 0, "name"],
                touches[game.game_id],
                lines.reindex([game.game_id]).iloc[0],
                posted[posted["Player"].isin(inputs.players)],
            )
            replays.append(
                validate.replay(
                    simulate, inputs, game, past, league.rates["book_weight"], markets, MARKS
                )
            )
    in_span = history.players["game_date"].between(since, until)
    return walks.gathered(replays, _usual(history, markets, in_span))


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
    of_game = history.periods[history.periods["game_id"] == game.game_id]
    touches = _touches(replace(history, periods=of_game))
    if touches.empty:
        return None
    unlined = pd.Series(np.nan, index=["away", "home", "home_win"])
    return _past(game, players, touches["name"], touches, unlined, pd.DataFrame())


def _before(history: History, earlier: pd.Series) -> History:
    """``history`` with the players' rows ``earlier`` marks, and their games' team rows."""
    players = history.players[earlier]
    teams = history.teams[history.teams["game_id"].isin(players["game_id"])]
    return replace(history, players=players, teams=teams)


def _touches(history: History) -> pd.DataFrame:
    """The store's box by player and period, as ``walks.laid_out`` reads a game's rows."""
    periods = history.periods
    return periods.assign(
        name=periods["player"].map(history.names),
        first=periods["period"] <= plays.RULES[history.league].first_periods,
        SEC=periods["seconds"],
    )


def _past(
    game: Game,
    players: tuple[str, ...],
    playing: pd.Series,
    touches: pd.DataFrame,
    line: pd.Series,
    offers: pd.DataFrame,
) -> validate.Past:
    """``walks.laid_out`` of a game whose score is its players' points."""
    points = touches.rename(columns={"PTS": "points"})[["team", "first", "points"]]
    return walks.laid_out(game, players, playing, touches, points, _STATS, line, offers)


def _usual(history: History, markets: list[str], scored: pd.Series) -> pd.DataFrame:
    """``walks.usual`` of the full game and of its first half."""
    full = history.players.assign(SEC=history.players["seconds"])
    early = _touches(history)
    early = early[early["first"]].rename(columns={"player": "player id"})
    halves = early.groupby(["game_id", "player id"], as_index=False)[_STATS].sum()
    halves = full[_KEYS].merge(halves, on=["game_id", "player id"], how="left").fillna(0.0)
    return walks.usual(
        {"full": full, "first": halves}, plays.STATS, plays.SCORING, markets, history.names, scored
    )


# What ``report.WALKS`` asks of a league's walk, for each league the engine serves.
WALKS = {
    code: SimpleNamespace(
        MARKS=MARKS,
        SCORED_SINCE=since,
        TEAM_RATES=TEAM_RATES,
        played=played,
        walk=partial(walk, code),
    )
    for code, since in SCORED_SINCE.items()
}
