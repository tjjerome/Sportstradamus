"""MLB's walk-forward: each season replayed on a table fitted on the games before it."""

from dataclasses import replace

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.simulation import gates, validate, walks
from sportstradamus.simulation.baseball import plays as pl
from sportstradamus.simulation.baseball import usage
from sportstradamus.simulation.baseball.engine import simulate
from sportstradamus.simulation.baseball.history import LEAGUE, History, games_of
from sportstradamus.simulation.baseball.inputs import League, build_inputs
from sportstradamus.simulation.baseball.league import (
    as_league,
    closing_lines,
    fit_tables,
    spread_lines,
    stored_history,
)
from sportstradamus.simulation.baseball.lineups import past_cards, projected_cards
from sportstradamus.simulation.inputs import Game, margin_of
from sportstradamus.training.markets import ALL_MARKETS

# The first day of the seasons a validation scores unless told otherwise: 2025 and 2026, the
# first on a table warmed by a season of games.
SCORED_SINCE = pd.Timestamp("2025-03-01")
# A game one run apart, one out of reach, one a side never scored in, and whether anybody
# scored: of a first inning, the run it is bet to hold or not.
MARKS = {
    "by 1": lambda score: np.abs(score[:, 1] - score[:, 0]) == 1,
    "by 5 or more": lambda score: np.abs(score[:, 1] - score[:, 0]) >= 5,
    "shutout": lambda score: score.min(axis=1) == 0,
    "a run": lambda score: score.sum(axis=1) > 0,
}
# The team metrics the health check holds the simulation to, as the box stats summed over
# the numerator and over the denominator; an empty denominator counts team games.
TEAM_RATES = {
    "runs per plate appearance": (("runs",), ("plateAppearances",)),
    "strikeouts per plate appearance": (("batter strikeouts",), ("plateAppearances",)),
    "walks per plate appearance": (("walks",), ("plateAppearances",)),
    "home runs per plate appearance": (("home runs",), ("plateAppearances",)),
    "plate appearances per team game": (("plateAppearances",), ()),
    "stolen bases per team game": (("stolen bases",), ()),
    "starter outs per team game": (("pitching outs",), ()),
    "starter pitches per team game": (("pitches thrown",), ()),
}
_STATS = list(pl.STATS)
# What the box counts of a pitcher, which the simulation keeps for a starter alone.
_PITCHED = _STATS[pl.FACED : pl.RUNS_ALLOWED + 1]
# A starter's stats the store's innings do not part: they lie on his whole game.
_DECIDED = ["earned runs", "innings", "quality start", "pitcher win"]
_KEYS = ["game_id", "game_date", "player id"]


def walk(
    since: pd.Timestamp, until: pd.Timestamp, gamelog: pd.DataFrame, listed: bool = False
) -> dict[str, pd.DataFrame]:
    """Replay every stored game of a stretch of days, each season on tables fitted before it.

    A game's batting orders are those it began with (``lineups.past_cards``) and its line the
    archive's books at its start; everything else is cut at its date.

    Args:
        since: The first game date to score.
        until: The last.
        gamelog: The gamelog (``history.load_history``).
        listed: Replay each game on the orders a run before its lineups could project
            (``lineups.projected_cards``) in place of those it began with; its starting
            pitchers stand, and no injury report is read.

    Returns:
        ``walks.gathered``'s frames over every game. A first inning holds no row of what a
        starter's whole game decides (his earned runs, his win).
    """
    events = usage.read(LEAGUE, "events")
    history = stored_history(gamelog)
    markets = list(ALL_MARKETS[LEAGUE])
    scored = history.teams["game_date"].between(since, until)
    seasons = sorted(history.teams.loc[scored, "season"].unique())
    quoted = closing_lines(history)
    posted_lines = gates.posted_lines(LEAGUE, markets, since)
    offers = dict(tuple(posted_lines.groupby("Date")))
    touches = dict(tuple(_touches(history).groupby("game_id")))
    replays = []
    for season in seasons:
        table = fit_tables(events, _before(history, season), quoted)
        league = as_league(history, table)
        lines = spread_lines(quoted, margin_of(league.rates))
        games = games_of(history.teams[scored & (history.teams["season"] == season)])
        for game in tqdm(games, desc=f"MLB {season}", unit="game"):
            cards = past_cards(league.history, game)
            began = np.concatenate([card.orders[0] for card in cards])
            if listed:
                half_life = league.rates["half_life"]["order"]
                cards = projected_cards(league.history, game, pd.Series(dtype=int), half_life)
            inputs = build_inputs(league, game, cards)
            # A day nothing was posted for still hands on the lines' columns.
            posted = offers.get(f"{game.date:%Y-%m-%d}", posted_lines.iloc[:0])
            # Each league's walk hands the core its replays alike, over a past of its own.
            # pylint: disable=duplicate-code
            past = _past(
                league.history,
                game,
                inputs.players,
                began,
                touches[game.game_id],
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
    undecided = (rows["segment"] == "first") & rows["market"].isin(
        ["pitcher fantasy points underdog"]
    )
    return frames | {"players": rows[~undecided]}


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
    if game.game_id not in history.games.index:
        return None
    here = replace(history, box=history.box[history.box["game_id"] == game.game_id])
    began = np.concatenate([card.orders[0] for card in past_cards(history, game)])
    unlined = pd.Series(np.nan, index=["away", "home", "home_win"])
    return _past(history, game, players, began, _touches(here), unlined, pd.DataFrame())


def _before(history: History, season: int) -> History:
    """``history`` with the games of the seasons before ``season`` alone."""
    cut = {
        name: frame[frame["season"] < season]
        for name in ("players", "pitchers", "pens", "teams", "orders", "parks")
        for frame in (getattr(history, name),)
    }
    return replace(history, **cut)


def _touches(history: History) -> pd.DataFrame:
    """The store's box by player and inning, as ``walks.laid_out`` reads a game's rows.

    A reliever's pitching is nobody's: the simulation keeps a starter's alone. What a
    starter's whole game decides lies on a row of no inning.
    """
    counted = [name for name in _STATS if name not in _DECIDED]
    box = history.box.groupby(["game_id", "team", "player", "inning"], as_index=False)[
        counted
    ].sum()
    ended = history.games.loc[box["game_id"]]
    starters = ended[["away_starter", "home_starter"]].to_numpy()
    relief = (box["player"].to_numpy()[:, None] != starters).all(axis=1)
    box.loc[relief, _PITCHED] = 0
    starts = history.pitchers[history.pitchers["started"]]
    whole = starts["pitching outs"] // pl.OUTS_AN_INNING
    earned = starts["earned runs"].fillna(starts["runs allowed"])
    decided = pd.DataFrame(
        {
            "game_id": starts["game_id"],
            "team": starts["team"],
            "player": starts["player id"],
            "inning": 0,
            "earned runs": earned,
            "innings": whole,
            "quality start": (starts["pitching outs"] >= pl.QUALITY_OUTS)
            & (earned <= pl.QUALITY_RUNS),
            "pitcher win": starts["pitcher win"].fillna(0),
        }
    )
    rows = pd.concat([box, decided], ignore_index=True).fillna(0)
    return rows.assign(name=rows["player"].map(history.names), first=rows["inning"] == 1)


def _past(
    history: History,
    game: Game,
    players: tuple[str, ...],
    began: np.ndarray,
    touches: pd.DataFrame,
    line: pd.Series,
    offers: pd.DataFrame,
) -> validate.Past:
    """``walks.laid_out`` of a game whose first inning's score is its batters' runs.

    Its final score is the store's, and those who play in it the batters its orders began
    with (``began``) and its two starting pitchers.
    """
    ended = history.games.loc[game.game_id]
    early = touches[touches["first"]].groupby("team")["runs"].sum()
    points = pd.DataFrame(
        [
            {"team": team, "first": first, "points": runs}
            for team, score in ((game.away, ended["away_score"]), (game.home, ended["home_score"]))
            for opening in (early.get(team, 0),)
            for first, runs in ((True, opening), (False, score - opening))
        ]
    )
    playing = history.names.reindex([*began, ended["away_starter"], ended["home_starter"]])
    return walks.laid_out(game, players, playing.dropna(), touches, points, _STATS, line, offers)


def _usual(
    history: History, markets: list[str], since: pd.Timestamp, until: pd.Timestamp
) -> pd.DataFrame:
    """``walks.usual`` of the full game and of its first inning."""
    boxes = _touches(history).rename(columns={"player": "player id"})
    rows = pd.concat([history.players[_KEYS], history.pitchers[_KEYS]], ignore_index=True)
    # One who bats and pitches in a game has one row of it.
    rows = rows.drop_duplicates(["game_id", "player id"], ignore_index=True)
    segments = {
        name: rows.merge(
            part.groupby(["game_id", "player id"], as_index=False)[_STATS].sum(),
            on=["game_id", "player id"],
            how="left",
        ).fillna(0.0)
        for name, part in (("full", boxes), ("first", boxes[boxes["first"]]))
    }
    in_span = rows["game_date"].between(since, until)
    return walks.usual(segments, pl.STATS, pl.SCORING, markets, history.names, in_span)
