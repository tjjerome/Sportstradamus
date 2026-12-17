"""Release gate on outcomes scored live before their games started."""

from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd

from sportstradamus.books.game_quotes import GAME_QUOTE_MAX_AGE
from sportstradamus.game_lines import contract_edge, contract_profit, first_game_start

GAME_DAILY_WAGER_LIMIT = 3

# Resample the whole slate to keep correlated bets and results on one date together.
_BOOTSTRAPS = 1000
_UPPER_TAIL = 0.95
_EVEN_BRIER = 0.25
_GAME_CONTROLS = ["Game Fair Prob", "Book Prob"]
_PILLAR_PUSH = {"Win Prob": "Game Model Push Prob", "Sim Prob": "Game Sim Push Prob"}
_GAME_SELECTION = ["Game Window", "Game ID", "Game Market", "Game Outcome", "Game Tie", "Line"]
# The short replay measures current form across two weekly slates.
_RECENT_DAYS = 14


def game_replay_windows(as_of: date | pd.Timestamp) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Calendar windows ending before the current game date, shortest first."""
    end = pd.Timestamp(as_of).tz_localize(None).normalize()
    return {
        "14d": (end - pd.Timedelta(days=_RECENT_DAYS), end),
        "3mo": (end - pd.DateOffset(months=3), end),
    }


def game_replay_starts(offers: pd.DataFrame, captured: pd.Series | None = None) -> pd.Series:
    """Use the earliest known start, including the official slate start when captured."""
    starts = first_game_start(offers)
    if captured is None or captured.empty:
        return starts
    schedule = pd.to_datetime(captured, utc=True)
    return pd.concat([starts, schedule]).groupby(level=["League", "Date"]).min()


def validated_game_prices(
    rows: pd.DataFrame,
    min_legs: int,
    min_dates: int,
    *,
    as_of: date | pd.Timestamp,
    first_start: pd.Series,
    simulate: bool,
    full_game: bool,
) -> bool:
    """Require accuracy and a positive return from the top three daily edges in both windows."""
    pillars = (["Win Prob"] if full_game else []) + (["Sim Prob"] if simulate else [])
    own = ["Fit Prob", *pillars]
    fields = [
        "Date",
        "Game Cost",
        "Game Return",
        "Game Quote At",
        "Game Published At",
        *_GAME_SELECTION,
    ]
    windows = game_replay_windows(as_of)
    start, end = windows["3mo"]
    in_window = pd.to_datetime(rows["Date"]).between(start, end, inclusive="left")
    quoted = rows.loc[in_window].reindex(columns=fields).dropna()
    board = rows.loc[pregame_game_board(quoted, quoted["Date"].map(first_start), ["Date"]).index]
    wins_and_losses = board.loc[board["Result"].isin(("Over", "Under"))]
    errors = wins_and_losses.reindex(columns=[*own, *_GAME_CONTROLS]).sub(
        wins_and_losses["Result"].eq("Over"), axis=0
    )
    dates = wins_and_losses["Date"]
    short_start, _ = windows["14d"]
    recent = pd.to_datetime(dates).ge(short_start)
    scored = errors[own]
    if not _enough_game_forecasts(scored, dates, min_legs, min_dates) or not all(
        part.pow(2).mean().lt(_EVEN_BRIER).all() for part in (scored, scored.loc[recent])
    ):
        return False
    controls = _paired_game_controls(
        errors, dates, min_legs, min_dates, allow_app_only=simulate and not full_game
    )
    if not controls:
        return False
    long_returns = _largest_edge_returns(board, [*own, *controls])
    own_returns, control_returns = long_returns[: len(own)], long_returns[len(own) :]
    recent_board = board.loc[pd.to_datetime(board["Date"]).ge(short_start)]
    recent_returns = _largest_edge_returns(recent_board, own)
    return own_returns[0] >= max(control_returns) and min(own_returns + recent_returns) > 0


def _enough_game_forecasts(
    errors: pd.DataFrame, dates: pd.Series, min_legs: int, min_dates: int
) -> bool:
    seen = errors.notna()
    return bool(
        seen.sum().ge(min_legs).all() and seen.groupby(dates).any().sum().ge(min_dates).all()
    )


def _paired_game_controls(
    errors: pd.DataFrame,
    dates: pd.Series,
    min_legs: int,
    min_dates: int,
    *,
    allow_app_only: bool,
) -> list[str]:
    candidates = [_GAME_CONTROLS, _GAME_CONTROLS[:1]] if allow_app_only else [_GAME_CONTROLS]
    for controls in candidates:
        paired = errors[["Fit Prob", *controls]].dropna()
        paired_dates = dates.loc[paired.index]
        ordered = sorted(paired_dates.unique())
        if len(paired) >= min_legs and len(ordered) >= min_dates:
            positions = pd.Categorical(paired_dates, categories=ordered, ordered=True).codes
            return (
                controls if _beats_controls(paired.to_numpy(float), positions, len(ordered)) else []
            )
    return []


def pregame_game_board(
    rows: pd.DataFrame, first_start: pd.Series, scope: list[str]
) -> pd.DataFrame:
    """Retain each selection's newest fresh quote at the slate's pregame decision time."""
    quote_at = pd.to_datetime(rows["Game Quote At"], utc=True)
    published_at = pd.to_datetime(rows["Game Published At"], utc=True)
    available = quote_at.where(quote_at.ge(published_at), published_at)
    before_start = available.where(available.lt(first_start))
    latest = before_start.groupby([rows[column] for column in scope]).transform("max")
    fresh = before_start.notna() & (latest - quote_at).le(GAME_QUOTE_MAX_AGE)
    # An app can assign a new option ID when it reprices the same selection.
    return (
        rows.assign(_quoted=quote_at, _published=published_at)
        .loc[fresh]
        .sort_values(["_quoted", "_published"], ascending=False, kind="stable")
        .drop_duplicates([*scope, *_GAME_SELECTION])
        .drop(columns=["_quoted", "_published"])
    )


def pregame_game_forecasts(rows: pd.DataFrame, first_start: pd.Series) -> pd.DataFrame:
    """Return the latest fit-eligible forecast published before the slate began."""
    slate = pd.MultiIndex.from_frame(rows[["League", "Date"]])
    start = first_start.reindex(slate).set_axis(rows.index)
    published = pd.to_datetime(rows["Game Published At"], utc=True)
    quoted = pd.to_datetime(rows.reindex(columns=["Game Quote At"])["Game Quote At"], utc=True)
    # An attached preview can supply the fit's fair probability after publication.
    timely = published.lt(start) & (quoted.isna() | quoted.lt(start))
    return (
        rows.assign(_published=published, _quoted=quoted)
        .loc[timely]
        .sort_values(["_published", "_quoted"], ascending=False, kind="stable")
        .drop_duplicates(["Platform", "League", "Date", *_GAME_SELECTION])
        .drop(columns=["_published", "_quoted"])
    )


def rank_game_edges(rows: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Take up to three strictly positive edges per slate, breaking ties by option ID."""
    return (
        rows.loc[rows["_edge"].gt(0)]
        .sort_values(["_edge", "Game Option ID"], ascending=[False, True], kind="stable")
        .groupby(date_col, sort=False)
        .head(GAME_DAILY_WAGER_LIMIT)
    )


def _beats_controls(error: np.ndarray, positions: np.ndarray, count: int) -> bool:
    bias = abs(error.mean(axis=0))
    if (bias[0] > bias[1:]).any():
        return False
    difference = error[:, :1] ** 2 - error[:, 1:] ** 2
    date_error = np.zeros((count, difference.shape[1]))
    np.add.at(date_error, positions, difference)
    date_count = np.bincount(positions)
    sampled = np.random.default_rng(0).integers(count, size=(_BOOTSTRAPS, count))
    draws = date_error[sampled].sum(axis=1) / date_count[sampled].sum(axis=1)[:, None]
    return bool((np.quantile(draws, _UPPER_TAIL, axis=0) <= 0).all())


def _largest_edge_returns(rows: pd.DataFrame, columns: list[str]) -> list[Decimal]:
    push_columns = [_PILLAR_PUSH.get(column, "Push Prob") for column in columns]
    push = rows.reindex(columns=list(dict.fromkeys(push_columns)))
    can_push = rows["Game Tie"].isin(["half", "push"]) & rows["Line"].mod(1).eq(0)
    push.loc[~can_push, :] = 0.0
    costs = rows["Game Cost"].map(lambda cost: Decimal(str(cost)))
    proceeds = rows["Game Return"].map(lambda winnings: Decimal(str(winnings)))
    settled = rows["Game Result"]
    slate = rows[["Date", "Game Option ID"]].assign(
        _unit=[
            contract_profit(cost, winnings, result) if pd.notna(result) else None
            for cost, winnings, result in zip(costs, proceeds, settled, strict=True)
        ]
    )
    returns = []
    for column, mass in zip(columns, push_columns, strict=True):
        quoted = zip(rows[column], push[mass], costs, proceeds, rows["Game Tie"], strict=True)
        edge = [
            contract_edge(prob, void, cost, winnings, tie)
            if pd.notna(prob) and pd.notna(void)
            else None
            for prob, void, cost, winnings, tie in quoted
        ]
        chosen = rank_game_edges(slate.assign(_edge=edge), "Date")
        # A pending pick leaves the slate ungraded for this pillar.
        pending = chosen.loc[chosen["_unit"].isna(), "Date"]
        units = chosen.loc[~chosen["Date"].isin(pending), "_unit"]
        returns.append(Decimal(0) if units.empty else sum(units) / len(units))
    return returns
