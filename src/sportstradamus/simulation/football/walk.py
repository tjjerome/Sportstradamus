"""The NFL's walk-forward: each season replayed on a table fitted on the games before it."""

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.simulation import gates, validate, walks
from sportstradamus.simulation.football import plays, usage
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import (
    History,
    games_of,
    listed_roster,
    load_history,
    past_roster,
)
from sportstradamus.simulation.football.inputs import League, build_inputs
from sportstradamus.simulation.football.league import (
    PLAY_SEASONS,
    as_league,
    closing_lines,
    fit_tables,
    load_plays,
    official_reports,
)
from sportstradamus.simulation.football.weather import in_weather
from sportstradamus.simulation.inputs import Game
from sportstradamus.stats.weather_features import history_weather
from sportstradamus.training.markets import ALL_MARKETS

FIRST_HALF_QUARTERS = 2
# The first day of the seasons a validation scores unless told otherwise: 2024, 2025 and the
# season under way, on tables warmed by 2020 to 2023.
SCORED_SINCE = pd.Timestamp("2024-09-01")
# The margins a field goal and a touchdown leave, and a game level after overtime.
MARKS = {
    "by 3": lambda score: np.abs(score[:, 1] - score[:, 0]) == 3,
    "by 7": lambda score: np.abs(score[:, 1] - score[:, 0]) == 7,
    "tied": lambda score: score[:, 1] == score[:, 0],
}
# The team metrics the health check holds the simulation to, as the box stats summed over
# the numerator and over the denominator; an empty denominator counts team games.
TEAM_RATES = {
    "yards per carry": (("rushing yards",), ("carries",)),
    "completion rate": (("completions",), ("attempts",)),
    "yards per attempt": (("passing yards",), ("attempts",)),
    "sack rate": (("sacks taken",), ("attempts", "sacks taken")),
    "pass share": (("attempts", "sacks taken"), ("attempts", "sacks taken", "carries")),
    "plays per team game": (("attempts", "sacks taken", "carries"), ()),
}
_STATS = list(plays.STATS)


def walk(
    since: pd.Timestamp, until: pd.Timestamp, gamelog: pd.DataFrame, listed: bool = False
) -> dict[str, pd.DataFrame]:
    """Replay every stored game of a stretch of days, each season on tables fitted before it.

    A game's roster is who appeared in it (``history.past_roster``), its line the nflverse
    schedule's closing line and its weather the stored forecast of the day before; everything
    else is cut at its date.

    Args:
        since: The first game date to score.
        until: The last.
        gamelog: The gamelog (``history.load_history``).
        listed: Replay each game on the roster its week's injury report implied
            (``history.listed_roster``), which a run before the game could know, in place
            of who went on to appear. The gap between the two walks is what not knowing
            the inactive list costs.

    Returns:
        ``validate.replay``'s frames over every game, the players' with ``MeanYr``.
    """
    periodlog, period_scores, fielded = usage.read_store()
    history = load_history(periodlog, period_scores, fielded, gamelog)
    markets = list(ALL_MARKETS["NFL"])
    scored = history.teams["game_date"].between(since, until)
    seasons = sorted(history.teams.loc[scored, "season"].unique())
    stored = list(range(usage.FIRST_SEASON, max(seasons) + 1))
    lines = closing_lines(stored)
    reports = official_reports(stored)
    forecasts = history_weather("NFL")
    week = history.teams[["season", "week", "team", "game_id"]]
    named = dict(tuple(reports.merge(week, on=["season", "week", "team"]).groupby("game_id")))
    offers = dict(tuple(gates.posted_lines("NFL", markets, since).groupby("Date")))
    named_touches = periodlog.assign(
        name=periodlog["player id"].map(history.names),
        first=periodlog["qtr"] <= FIRST_HALF_QUARTERS,
    )
    touches = dict(tuple(named_touches.groupby("game_id")))
    halved = period_scores.assign(first=period_scores["qtr"] <= FIRST_HALF_QUARTERS)
    points = dict(tuple(halved.groupby("game_id")))
    replays = []
    for season in seasons:
        before = [frame[frame["season"] < season] for frame in (history.players, history.teams)]
        earlier = list(range(max(season - PLAY_SEASONS, usage.FIRST_SEASON), season))
        table = fit_tables(
            load_plays(earlier),
            History(*before, history.names, history.positions),
            lines,
            reports[reports["season"] < season],
            forecasts,
        )
        league = as_league(history, table)
        games = games_of(history.teams[scored & (history.teams["season"] == season)])
        for game in tqdm(games, desc=f"NFL {season}", unit="game"):
            appeared = past_roster(history, game)
            roster = appeared
            if listed:
                report = named.get(game.game_id, reports.iloc[:0])
                roster = listed_roster(history, game, report, league.rates["play_share"])
            inputs = in_weather(
                build_inputs(league, game, roster), forecasts, game.game_id, league.rates["weather"]
            )
            posted = offers.get(f"{game.date:%Y-%m-%d}", pd.DataFrame(columns=["Player"]))
            past = walks.laid_out(
                game,
                inputs.players,
                appeared.loc[appeared["play_chance"] > 0, "name"],
                touches[game.game_id],
                points[game.game_id],
                plays.STATS,
                lines.reindex([game.game_id]).iloc[0],
                posted[posted["Player"].isin(inputs.players)],
            )
            replays.append(
                validate.replay(
                    simulate, inputs, game, past, league.rates["book_weight"], markets, MARKS
                )
            )
    in_span = history.players["game_date"].between(since, until)
    return walks.gathered(replays, _usual(history, periodlog, markets, in_span))


def played(league: League, game: Game, players: tuple[str, ...]) -> validate.Past | None:
    """What happened in a stored game, laid out for its simulated ``players``.

    Args:
        league: The league as loaded.
        game: The game.
        players: The simulation's player names.

    Returns:
        The game with no book line and no posted offers; None while the store lacks it.
    """
    periodlog, period_scores, _ = usage.read_store()
    touches = periodlog[periodlog["game_id"] == game.game_id]
    if touches.empty:
        return None
    touches = touches.assign(
        name=touches["player id"].map(league.history.names),
        first=touches["qtr"] <= FIRST_HALF_QUARTERS,
    )
    points = period_scores[period_scores["game_id"] == game.game_id]
    points = points.assign(first=points["qtr"] <= FIRST_HALF_QUARTERS)
    unlined = pd.Series(np.nan, index=["away", "home", "home_win"])
    return walks.laid_out(
        game, players, touches["name"], touches, points, plays.STATS, unlined, pd.DataFrame()
    )


def _usual(
    history: History, periodlog: pd.DataFrame, markets: list[str], scored: pd.Series
) -> pd.DataFrame:
    """``walks.usual`` of the full game and of its first half.

    Args:
        history: The usage history.
        periodlog: The period store's player rows, for the first half.
        markets: The markets.
        scored: Which of ``history.players``' rows to return a mean for.
    """
    keys = ["game_id", "game_date", "player id"]
    early = periodlog[periodlog["qtr"] <= FIRST_HALF_QUARTERS]
    halves = early.assign(game_date=pd.to_datetime(early["game_date"]))
    halves = halves.groupby(keys, as_index=False)[_STATS].sum()
    halves = history.players[keys].merge(halves, on=keys, how="left").fillna(0.0)
    return walks.usual(
        {"full": history.players, "first": halves},
        plays.STATS,
        plays.SCORING,
        markets,
        history.names,
        scored,
    )
