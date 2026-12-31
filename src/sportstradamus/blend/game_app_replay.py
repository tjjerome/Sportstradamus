"""Grade shared game forecasts and replay pre-slate app prices."""

from collections.abc import Collection, Iterable, Mapping
from decimal import Decimal
from pathlib import Path

import pandas as pd

from sportstradamus.analysis import GAME_RESULTS
from sportstradamus.blend.game_validation import (
    game_replay_starts,
    game_replay_windows,
    pregame_game_board,
)
from sportstradamus.blend.replay import SCORE_COLS, replay_scorecard
from sportstradamus.books.game_quotes import GAME_QUOTE_MAX_AGE, market_level
from sportstradamus.history_schema import HISTORY_RETENTION_DAYS
from sportstradamus.stats.base import Stats
from sportstradamus.stats.game_scores import SettledGames

_PILLARS = {
    "Model": ("Win Prob", "Game Model Push Prob"),
    "Simulation": ("Sim Prob", "Game Sim Push Prob"),
}
_GAME_COLUMNS = {"Window": "Game Window", "Market": "Game Market"}
_REPLAY_COLUMNS = {
    "Game Window": "Window",
    "Game Market": "Market",
    "Game ID": "Subject",
    "Game Outcome": "Side",
    "Game Option ID": "Option",
    "Game Tie": "Tie",
    "_cost": "Cost",
    "_proceeds": "Proceeds",
    "_settled": "Settlement",
    "_rollup": "Pool",
}
_APP_LEAGUE = ["Platform", "League"]
_APP_DATE = ["Platform", "Date"]
_GAME = ["League", "_date", "Game ID"]
_MARKET = ["League", "Date", "Game ID", "Game Window", "Game Market"]
_EVENT = [*_GAME, "Game Window", "Game Market", "Game Outcome", "Line"]
_CONTRACT = [*_EVENT, "_contract_tie"]
_SLATE = ["League", "Date"]
_START = "Slate Start"
_BOOK_MARKET = ["League", "Date", "Game ID", "Game Window", "Game Market"]
_LINE = ["Platform", *_BOOK_MARKET, "Line"]


def app_price_scorecard(
    replay_dir: Path,
    stats: Mapping[str, Stats],
    as_of: pd.Timestamp,
    *,
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Grade each posted outcome once and pool app prices for weekly edge rankings."""
    dates = game_replay_windows(as_of)["3mo"]
    captured = _read_captured_boards(replay_dir, stats, dates)
    resolver = SettledGames(stats)
    public = _public_board(captured, resolver)
    saved = _read_replay_files(sorted((replay_dir / "Shared").glob("*")), dates)
    saved = _public_board(saved.loc[saved["League"].isin(stats)], resolver)
    published, posted = _history_boards(history, captured, stats, dates)
    observed_boards = [part for part in (public, saved, published) if not part.empty]
    if not observed_boards:
        return pd.DataFrame(columns=SCORE_COLS).rename(columns=_GAME_COLUMNS)
    observed = pd.concat(observed_boards, ignore_index=True)
    observed["_contract_tie"] = _contract_ties(observed)
    shared = _shared_public_board(public, captured, saved).assign(_rollup="All leagues")
    boards = _pooled_prices(public, shared, posted)
    observed["_settled"] = observed.groupby(_CONTRACT)["_settled"].transform("first")
    if "Sim Prob" in observed:
        observed["Sim Prob"] = _first_game_simulation(observed)
    outcomes = _physical_outcomes(observed)
    forecasts, prices = [], []
    for pillar, (chance, push) in _PILLARS.items():
        if chance not in observed:
            continue
        forecasts.append(_accuracy_board(outcomes, chance, push).assign(Pillar=pillar))
        if not boards.empty:
            prices.append(_price_board(boards, observed, chance, push).assign(Pillar=pillar))
    return replay_scorecard(
        pd.concat(forecasts).rename(columns=_REPLAY_COLUMNS) if forecasts else pd.DataFrame(),
        pd.concat(prices).rename(columns=_REPLAY_COLUMNS) if prices else pd.DataFrame(),
        as_of,
    ).rename(columns=_GAME_COLUMNS)


def replay_legs(
    replay_dir: Path,
    stats: Mapping[str, Stats],
    dates: tuple[pd.Timestamp, pd.Timestamp],
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Each selection of the apps' captured pre-slate boards, shaped as the EV fit reads it.

    A capture holds an app's whole board, where history holds only the lines that reached
    ours, so the captures give the game fit many more legs. ``Result`` is the settlement as
    the Over side reads it, blank while the game is pending. A line books price is book class
    ``A``; any other takes its market's class on the recorded board: ``B`` where books quote
    the market at some line, ``C`` where none does. A market history never recorded has no
    class and is left out.
    """
    board = _public_board(_read_captured_boards(replay_dir, stats, dates), SettledGames(stats))
    if board.empty:
        return board
    recorded = history.loc[history["Game Market"].notna()]
    quoted = (
        recorded["Book Class"]
        .isin(("A", "B"))
        .groupby([recorded[column] for column in _BOOK_MARKET])
        .any()
    )
    market = quoted.reindex(pd.MultiIndex.from_frame(board[_BOOK_MARKET])).set_axis(board.index)
    legs = board.assign(
        **{
            "Game Fair Prob": _underdog_fair(board).combine_first(
                board.reindex(columns=["Game Fair Prob"])["Game Fair Prob"]
            ),
            "Bet": "Over",
            "Market Level": board["Game Market"].map(market_level),
            "Book Class": market.map({True: "B", False: "C"}).mask(board["Book Prob"].notna(), "A"),
            "Game Result": board["_settled"],
            "Result": board["_settled"].map(GAME_RESULTS),
            "Game Cost": board["_cost"],
            "Game Return": board["_proceeds"],
        }
    )
    return legs.loc[legs["Book Class"].notna(), ~legs.columns.str.startswith("_")]


def _underdog_fair(board):
    # An Underdog capture keeps each side's raw price alone. Its fair price is the side's share
    # of the line's sides, as ``underdog_game._fair_prices`` reads the lobby, where both exist.
    raw = pd.to_numeric(board["Game Raw Price"]).where(board["Platform"].eq("Underdog"))
    raw = raw.where(raw.gt(0) & raw.lt(1))
    line = [board[column] for column in _LINE]
    side = board["Game Outcome"]
    first = side.isin(("over", "home")).where(raw.notna(), False).groupby(line).transform("any")
    second = side.isin(("under", "away")).where(raw.notna(), False).groupby(line).transform("any")
    return (raw / raw.groupby(line).transform("sum")).where(first & second)


def _price_board(boards, observed, chance, push):
    # Freeze the earliest available forecast before comparing prices from later polls.
    forecasts = observed.dropna(subset=[chance]).sort_values("_published", kind="stable")
    fixed = forecasts.drop_duplicates(_CONTRACT)
    prices = boards.drop(columns=[chance, push, "_settled"], errors="ignore").merge(
        fixed.reindex(columns=[*_CONTRACT, chance, push, "_settled", "_published"]).rename(
            columns={"_published": "_forecast_at"}
        ),
        on=_CONTRACT,
        validate="many_to_one",
    )
    prices = prices.loc[prices["_forecast_at"].le(prices["_decision"])]
    can_push = prices["Game Tie"].isin(("half", "push")) & prices["Line"].mod(1).eq(0)
    fields = [
        *_MARKET,
        "Platform",
        "Game Option ID",
        "Game Tie",
        "_cost",
        "_proceeds",
        "_settled",
        "_rollup",
    ]
    return prices[fields].assign(Probability=prices[chance], Push=prices[push].where(can_push, 0.0))


def captured_slate_starts(
    replay_dir: Path, leagues: Collection[str], as_of: pd.Timestamp
) -> pd.Series:
    """Read the official start for each saved league slate without loading its offers."""
    boards = _read_captured_boards(
        replay_dir,
        leagues,
        (as_of - pd.Timedelta(days=HISTORY_RETENTION_DAYS), as_of),
        columns=[*_SLATE, _START],
    )
    return _official_starts(boards)


def _read_captured_boards(replay_dir, leagues, dates, *, columns=None):
    folders = (
        folder
        for league in sorted(leagues)
        for folder in (replay_dir / league, replay_dir / league / "Sleeper")
    )
    return _read_replay_files(folders, dates, columns=columns)


def _read_replay_files(folders: Iterable[Path], dates, *, columns=None):
    first, end = (day.date().isoformat() for day in dates)
    parts = [
        pd.read_parquet(path, columns=columns)
        for folder in folders
        for path in sorted(folder.glob("*.parquet"))
        if first <= path.stem < end
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*_SLATE, _START])


def _official_starts(boards):
    starts = pd.to_datetime(boards.set_index(_SLATE)[_START], utc=True)
    return starts.groupby(level=_SLATE).min()


def _public_board(board, resolver):
    if board.empty:
        return board
    published = pd.to_datetime(board["Game Published At"], utc=True)
    start = pd.to_datetime(board[_START], utc=True)
    observed = pd.to_datetime(board["Game Price Observed At"], utc=True)
    fresh = observed.le(published) & (published - observed).le(GAME_QUOTE_MAX_AGE)
    sleeper = board["Platform"].eq("Sleeper")
    price_columns = board.reindex(columns=["Game Public Cost", "Game Display Payout"])
    cost = price_columns["Game Public Cost"].where(sleeper, "1")
    proceeds = price_columns["Game Display Payout"].where(~sleeper, "1")
    board = board.assign(
        _date=pd.to_datetime(board["Date"]),
        _published=published,
        _decision=published,
        _cost=cost.where(fresh).dropna().map(Decimal),
        _proceeds=proceeds.where(fresh).dropna().map(Decimal),
    ).loc[published.lt(start)]
    settlements = [resolver.resolve(row) for row in board.to_dict("records")]
    return board.assign(
        _settled=[result[1] if result is not None else None for result in settlements]
    )


def _shared_public_board(board, captured, saved):
    if board.empty:
        return saved
    first = _official_starts(captured).groupby(level="Date").min()
    published = board["_published"]
    historical = board.loc[published.lt(board["Date"].map(first))]
    if not saved.empty:
        saved_dates = pd.MultiIndex.from_frame(saved[_APP_DATE])
        historical = historical.loc[
            ~pd.MultiIndex.from_frame(historical[_APP_DATE]).isin(saved_dates)
        ]
    spans_leagues = historical.groupby("Platform")["League"].transform("nunique").gt(1)
    historical = historical.loc[spans_leagues]
    decision = (
        published.loc[historical.index]
        .groupby([historical["Platform"], historical["Date"]])
        .transform("max")
    )
    age = decision - pd.to_datetime(historical["Game Price Observed At"], utc=True)
    fresh = age.le(GAME_QUOTE_MAX_AGE)
    fallback = historical.assign(
        _decision=decision,
        _cost=historical["_cost"].where(fresh),
        _proceeds=historical["_proceeds"].where(fresh),
    )
    boards = [rows for rows in (saved, fallback) if not rows.empty]
    return pd.concat(boards or [fallback], ignore_index=True)


def _history_boards(history, captured, leagues, dates):
    if history is None or "Game Market" not in history:
        return pd.DataFrame(), pd.DataFrame()
    in_window = pd.to_datetime(history["Date"]).between(*dates, inclusive="left")
    games = history.loc[
        in_window & history["Game Market"].notna() & history["League"].isin(leagues)
    ]
    starts = game_replay_starts(games, _official_starts(captured))
    first = starts.reindex(pd.MultiIndex.from_frame(games[_SLATE])).set_axis(games.index)
    published = pd.to_datetime(games["Game Published At"], utc=True)
    forecasts = games.assign(
        _date=pd.to_datetime(games["Date"]), _published=published, _settled=games["Game Result"]
    ).loc[published.lt(first)]
    priced = forecasts.dropna(subset=["Game Cost", "Game Return"])
    if priced.empty:
        return forecasts, priced
    board = pregame_game_board(priced, first.loc[priced.index], [*_APP_LEAGUE, "Date"])
    return forecasts, board.assign(
        _decision=published.loc[board.index],
        _cost=board["Game Cost"].map(Decimal),
        _proceeds=board["Game Return"].map(Decimal),
    )


def _pooled_prices(public, shared, posted):
    prices = pd.concat([public, shared, posted], ignore_index=True)
    if prices.empty:
        return prices
    return (
        prices.dropna(subset=["_cost", "_proceeds"])
        .assign(_contract_tie=_contract_ties(prices))
        .sort_values("_decision", kind="stable")
        .drop_duplicates(["Platform", "_rollup", *_CONTRACT], keep="last")
    )


def _contract_ties(rows):
    # A total or spread with a fractional strike cannot push on integer scores.
    fractional = rows["Line"].mod(1).ne(0) & rows["Game Market"].ne("moneyline")
    return rows["Game Tie"].mask(fractional, "")


def _first_game_simulation(observed):
    # Later runs can supply prices and settlements, but mixing their forecasts breaks the
    # link between a game's first-half and final scores.
    scored = pd.to_datetime(observed.reindex(columns=["Scored At"])["Scored At"], utc=True)
    run = scored.fillna(observed["_published"]).where(observed["Sim Prob"].notna())
    first = run.groupby([observed[field] for field in _GAME]).transform("min")
    return observed["Sim Prob"].where(run.eq(first))


def _physical_outcomes(observed):
    side = observed["Game Outcome"]
    complements = {"not_home": "home", "not_away": "away", "not_draw": "draw"}
    flip = side.isin(complements)
    threshold = observed["_contract_tie"].ne("") & ~side.isin(("draw", "not_draw"))
    inclusive = threshold & observed["Game Tie"].eq("win")
    # A stored inclusive threshold forecast cannot identify the outright win by itself.
    keep = ~inclusive | flip
    outcomes = observed.loc[keep].assign(
        _complement=flip,
        _can_push=threshold & observed["Game Tie"].isin(("half", "push")),
        **{"Game Outcome": side.replace(complements)},
    )
    settled = outcomes["_settled"]
    outright = settled.eq("win").ne(outcomes["_complement"]).where(settled.notna())
    outcomes["_actual_win"] = outright.groupby([outcomes[key] for key in _EVENT]).transform("first")
    return outcomes


def _accuracy_board(outcomes, chance, push):
    void = outcomes.reindex(columns=[push])[push].where(outcomes["_can_push"], 0.0)
    outright = outcomes[chance] * (1 - void)
    probability = outright.where(~outcomes["_complement"], 1 - outright)
    return (
        outcomes[[*_MARKET, "Game Outcome", "Line", "_published"]]
        .assign(Probability=probability, Hit=outcomes["_actual_win"])
        .sort_values("_published", kind="stable")
    )
