"""The NFL's walk-forward: each season replayed on a table fitted on the games before it."""

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.simulation import gates, validate
from sportstradamus.simulation.draws import stat_weights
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
    touches = dict(
        tuple(periodlog.assign(name=periodlog["player id"].map(history.names)).groupby("game_id"))
    )
    points = dict(tuple(period_scores.groupby("game_id")))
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
            past = _past(
                game,
                inputs.players,
                appeared.loc[appeared["play_chance"] > 0, "name"],
                touches[game.game_id],
                points[game.game_id],
                lines.reindex([game.game_id]).iloc[0],
                posted[posted["Player"].isin(inputs.players)],
            )
            replays.append(
                validate.replay(
                    simulate, inputs, game, past, league.rates["book_weight"], markets, MARKS
                )
            )
    frames = {
        name: pd.concat([each[name] for each in replays], ignore_index=True) for name in replays[0]
    }
    frames["players"] = frames["players"].merge(
        _usual(history, periodlog, markets, history.players["game_date"].between(since, until)),
        on=["game_id", "Player", "market", "segment"],
        how="left",
    )
    return frames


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
    touches = touches.assign(name=touches["player id"].map(league.history.names))
    points = period_scores[period_scores["game_id"] == game.game_id]
    unlined = pd.Series(np.nan, index=["away", "home", "home_win"])
    return _past(game, players, touches["name"], touches, points, unlined, pd.DataFrame())


def _past(
    game: Game,
    players: tuple[str, ...],
    playing: pd.Series,
    touches: pd.DataFrame,
    points: pd.DataFrame,
    line: pd.Series,
    offers: pd.DataFrame,
) -> validate.Past:
    """What happened in ``game``, laid out in the order of its simulated ``players``.

    Args:
        game: The game.
        players: The simulation's player names.
        playing: The names of those the roster has playing.
        touches: The game's period store rows, with each player's display ``name``.
        points: Its period score rows.
        line: Its ``closing_lines`` row, NaN where the book quoted none.
        offers: Its posted player lines.
    """
    position = {name: at for at, name in enumerate(players)}
    # A touch of anyone the simulation did not list is its team's ``other`` slot's.
    slots = touches["name"].where(touches["name"].isin(position), touches["team"] + " other")
    at = slots.map(position).to_numpy()
    early = (touches["qtr"] <= FIRST_HALF_QUARTERS).to_numpy()
    box, first_box = (np.zeros((len(players), len(_STATS))) for _ in range(2))
    np.add.at(box, at, touches[_STATS].to_numpy())
    np.add.at(first_box, at[early], touches.loc[early, _STATS].to_numpy())
    home = points["team"] == game.home
    halves = points["qtr"] <= FIRST_HALF_QUARTERS
    score, first_score = (
        np.array([rows.loc[~home, "points"].sum(), rows.loc[home, "points"].sum()])
        for rows in (points, points[halves])
    )
    book = line[["away", "home"]].to_numpy(float)
    return validate.Past(
        box=box,
        first_box=first_box,
        score=score,
        first_score=first_score,
        appeared=np.isin(players, playing),
        book=None if np.isnan(book).any() else book,
        home_win=float(line["home_win"]),
        offers=offers,
    )


def _usual(
    history: History, periodlog: pd.DataFrame, markets: list[str], scored: pd.Series
) -> pd.DataFrame:
    """``MeanYr`` by game, player, market and segment: his mean over the year before the game.

    Args:
        history: The usage history.
        periodlog: The period store's player rows, for the first half.
        markets: The markets.
        scored: Which of ``history.players``' rows to return a mean for.
    """
    weights = np.column_stack(
        [stat_weights(market, plays.STATS, plays.SCORING) for market in markets]
    )
    keys = ["game_id", "game_date", "player id"]
    early = periodlog[periodlog["qtr"] <= FIRST_HALF_QUARTERS]
    halves = early.assign(game_date=pd.to_datetime(early["game_date"]))
    halves = halves.groupby(keys, as_index=False)[_STATS].sum()
    halves = history.players[keys].merge(halves, on=keys, how="left").fillna(0.0)
    frames = []
    for segment, games in (("full", history.players), ("first", halves)):
        values = pd.DataFrame(games[_STATS].to_numpy() @ weights, columns=markets)
        means = gates.usual(games, values)[scored].assign(
            game_id=games["game_id"], Player=games["player id"].map(history.names)
        )
        long = means.melt(["game_id", "Player"], var_name="market", value_name="MeanYr")
        frames.append(long.assign(segment=segment))
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["game_id", "Player", "market", "segment"]
    )
