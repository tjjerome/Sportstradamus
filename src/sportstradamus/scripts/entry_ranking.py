"""Top-five reference returns from retained lines or the actual publication sequence."""

from collections.abc import Iterable
from decimal import Decimal

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.blend.game_validation import (
    _GAME_SELECTION,
    game_replay_starts,
    pregame_game_board,
)
from sportstradamus.books import PLATFORMS
from sportstradamus.books.game_quotes import GAME_QUOTE_MAX_AGE
from sportstradamus.game_lines import contract_ev, contract_profit
from sportstradamus.helpers import archive_market, platform_payout
from sportstradamus.prediction.entry_pricing import contextual_ev
from sportstradamus.scripts.dashboard_pillars import app_prices
from sportstradamus.strategies import entry_boards

# One slot per player or game in the daily dashboard benchmark.
_TOP = 5


def _retained_games(history):
    if "Game Market" not in history or not history["Game Market"].notna().any():
        return pd.DataFrame()
    games = history[history["Game Market"].notna()]
    starts = game_replay_starts(games)
    start = starts.reindex(pd.MultiIndex.from_frame(games[["League", "Date"]])).set_axis(
        games.index
    )
    return pregame_game_board(games, start, ["League", "Date"])


def _contracts(games):
    games = games.dropna(subset=["Fit Prob", "Game Cost", "Game Return", "Game ID"])
    forecasts = []
    results = []
    for row in games.to_dict("records"):
        cost = Decimal(str(row["Game Cost"]))
        proceeds = Decimal(str(row["Game Return"]))
        forecasts.append(
            float(contract_ev(row["Fit Prob"], row["Push Prob"], cost, proceeds, row["Game Tie"]))
        )
        result = row["Game Result"]
        results.append(
            float(contract_profit(cost, proceeds, result)) if pd.notna(result) else np.nan
        )
    return games.assign(
        subject="game/" + games["Game ID"].astype(str), value=forecasts, unit=results
    )


def _priced(players, games, size, by_gap):
    players = players[players.Boost.gt(0)].copy()
    players["subject"] = "player/" + players.Player
    players["hit"] = players.Actual.gt(players.Line).eq(players.Bet.eq("Over")).astype(float)
    players.loc[players.Actual.isna(), "hit"] = np.nan
    if size is None:
        players["value"] = players.EV
        players["unit"] = players.hit * platform_payout(players.Boost, players.Platform) - 1
    else:
        players["value"] = contextual_ev(players, size)
        players["unit"] = contextual_ev(players, size, "hit") - 1
    players.loc[players.Actual.eq(players.Line), "unit"] = 0.0
    if not games.empty:
        games = _contracts(games)
    if by_gap:
        if not players.empty:
            players["gap"] = players["Fit Prob"] - app_prices(players)
        if not games.empty:
            games["gap"] = games["Fit Prob"] - games["Game Fair Prob"]
    rows = pd.concat([players, games])
    rows = rows[rows.value.gt(1)]
    return rows[rows.gap.gt(0)] if by_gap and not rows.empty else rows


def _rank(rows, by_gap, *, lock=False):
    if rows.empty:
        return rows
    ordered = rows.sort_values(
        ["gap" if by_gap else "value", "Platform", "Player", "Market", "Line"],
        ascending=[False, True, True, True, True],
    )
    if lock:
        # Preserve gap order within a publication while locking the first eligible price.
        ordered = ordered.sort_values("Published At", kind="stable")
    return ordered.drop_duplicates(["Date", "League", "subject"]).groupby("Date").head(_TOP)


def top_five(history: pd.DataFrame, size: int | None, *, by_gap: bool = False) -> pd.DataFrame:
    """Grade the last retained side against its reference payout, including pending slots."""
    players = entry_boards.retained_players(history)
    players["Game"] = [
        "/".join(sorted((t, o))) for t, o in zip(players.Team, players.Opponent, strict=True)
    ]
    return _rank(_priced(players, _retained_games(history), size, by_gap), by_gap)


def _with_grades(rows, history, keys, field):
    # Grades can repeat across apps and scoring runs. Conflicting records stay pending.
    if history.empty or field not in history:
        return rows.assign(**{field: np.nan})
    grades = history[[*keys, field]].dropna(subset=[field]).drop_duplicates()
    grades = grades.drop_duplicates(keys, keep=False).set_index(keys)
    return rows.join(grades, on=keys, validate="m:1")


def _published(frame, history):
    players = frame[frame["Market Level"].eq("player")].rename(
        columns={"Boost_Over": "Payout Over", "Boost_Under": "Payout Under"}
    )
    players = _with_grades(players, history, ["League", "Player", "Stat"], "Actual")
    games = pd.DataFrame()
    if "Game Quote At" in frame:
        games = frame[frame["Game Quote At"].notna()]
        # A preview attached to history after publication was never on this Board.
        age = pd.to_datetime(games["Published At"], utc=True) - pd.to_datetime(
            games["Game Quote At"], format="ISO8601", utc=True
        )
        games = games[age.between(pd.Timedelta(0), GAME_QUOTE_MAX_AGE)]
        games = _with_grades(games, history, ["League", *_GAME_SELECTION], "Game Result")
    return _priced(players, games, 2, True)


def captured_top_five(
    history: pd.DataFrame, days: Iterable[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank the largest positive app gaps per date, retrospectively and in publication order."""
    daily = []
    for day in tqdm(days, desc="Captured top five"):
        labels = history[history.Date.eq(day)].copy()
        labels["Stat"] = [
            archive_market(l, m) for l, m in zip(labels.League, labels.Market, strict=True)
        ]
        for path in entry_boards.boards(day):
            frame, _ = entry_boards.read_board(path, day)
            frame = frame[frame.Platform.isin(PLATFORMS)]
            if frame.empty:
                continue
            prices = _published(frame, labels)
            # Even with four earlier locks, the first five unique subjects cover all
            # remaining slots. Discard the rest before loading the next publication.
            daily.append(_rank(prices, True))
    rows = pd.concat(daily, ignore_index=True)
    return _rank(rows, True), _rank(rows, True, lock=True)
