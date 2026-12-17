"""Preserve each app's last complete public boards before the games start."""

from pathlib import Path

import pandas as pd

from sportstradamus.game_lines import GAME_FIELDS
from sportstradamus.helpers.io import _atomic_write_parquet, read_parquet_safe

_FORECAST_COLS = [
    "League",
    "Date",
    "Team",
    "Opponent",
    "Platform",
    "Platform Game ID",
    *GAME_FIELDS.values(),
    "Line",
    "Model Version",
    "Projection",
    "Win Prob",
    "Sim Prob",
    "Fit Prob",
    "Book Prob",
    "Push Prob",
    "Game Model Push Prob",
    "Game Sim Push Prob",
]
_OPTION_KEYS = ["League", "Platform Game ID", "Game Option ID"]
_SIDES = ("over", "under", "draw")
_PRICE_COLS = {
    "option_id": "Game Option ID",
    "raw_probability": "Game Raw Price",
    "decimal_price": "Game Display Payout",
}
_SLEEPER_PRICE_COLS = [
    "Game Raw Price", "Game Public Cost", "Game Public Fair Prob", "Game Price Observed At",
    "Game Price Provider",
]  # fmt: skip
_CAPTURE_ORDER = pd.CategoricalDtype(["feed", "lobby", "alternates"], ordered=True)


def _observed_prices(capture: pd.DataFrame, published_at: pd.Timestamp) -> pd.DataFrame:
    alternate = capture["source"].eq("alternates")
    line_active = capture["status"].eq("active") | (alternate & capture["status"].isna())
    observed_at = pd.to_datetime(capture["observed_at"], utc=True)
    lines = capture.loc[
        capture["appearance_type"].eq("Match")
        & line_active
        & ~capture["live_event"]
        & observed_at.le(published_at)
    ].assign(observed_at=observed_at)
    common = ["sport_id", "match_id", "observed_at", "provider_id", "source"]
    options = pd.concat(
        [
            lines.loc[
                lines[f"{side}_status"].fillna("active").eq("active")
                & lines[f"{side}_option_id"].notna(),
                [*common, *(f"{side}_{field}" for field in _PRICE_COLS)],
            ].rename(columns={f"{side}_{field}": name for field, name in _PRICE_COLS.items()})
            for side in _SIDES
        ],
        ignore_index=True,
    ).rename(
        columns={
            "sport_id": "League",
            "match_id": "Platform Game ID",
            "observed_at": "Game Price Observed At",
            "provider_id": "Game Price Provider",
        }
    )
    options[_OPTION_KEYS] = options[_OPTION_KEYS].astype("string")
    # The scraper takes the first offer for an option from the feed, lobbies, then alternates.
    source = options.pop("source")
    priority = source.mask(source.str.startswith("lobby:"), "lobby").astype(_CAPTURE_ORDER)
    return (
        options.assign(priority=priority)
        .sort_values("priority", kind="stable")
        .drop_duplicates(_OPTION_KEYS)
        .drop(columns="priority")
    )


def _write_slate(
    slate: pd.DataFrame,
    path: Path,
    scored_at: pd.Timestamp,
    published_at: pd.Timestamp,
    start: pd.Timestamp,
) -> None:
    prior = read_parquet_safe(path, columns=["Scored At", "Slate Start"])
    if not prior.empty:
        if scored_at <= prior["Scored At"].iloc[0]:
            return
        # An early game dropping off a later schedule cannot reopen the slate.
        start = min(start, prior["Slate Start"].iloc[0])
    if published_at < start:
        _atomic_write_parquet(
            slate.assign(
                **{"Scored At": scored_at, "Game Published At": published_at, "Slate Start": start}
            ),
            path,
        )


def _write_league_boards(board, platform, slate_starts, replay_dir, scored_at, published_at):
    for (league, day), slate in board.groupby(["League", "Date"], sort=False):
        start = slate_starts.get((league, day), pd.NaT)
        if published_at < start:
            directory = replay_dir / league
            if platform == "Sleeper":
                directory /= "Sleeper"
            _write_slate(slate, directory / f"{day}.parquet", scored_at, published_at, start)


def capture_app_board(
    offers: pd.DataFrame,
    scored_at: pd.Timestamp,
    published_at: pd.Timestamp,
    slate_starts: pd.Series,
    capture_dir: Path,
    replay_dir: Path,
    *,
    shared_starts: pd.Series | None = None,
) -> None:
    """Save a complete pre-slate board with public prices from its own poll."""
    if "Game Market" not in offers:
        return
    games = offers.loc[offers["Game Market"].notna()]
    if games.empty:
        return
    scored_at, published_at = (
        pd.to_datetime(stamp, utc=True) for stamp in (scored_at, published_at)
    )
    if shared_starts is None:
        shared_starts = slate_starts.groupby(level=1).min()
    for platform, posted in games.groupby("Platform", sort=False):
        if platform == "Underdog":
            board = _underdog_board(posted, capture_dir, scored_at, published_at)
        else:
            board = posted.reindex(columns=[*_FORECAST_COLS, *_SLEEPER_PRICE_COLS]).rename(
                columns={"Game Public Fair Prob": "Game Fair Prob"}
            )
            board["Game Price Observed At"] = pd.to_datetime(
                board["Game Price Observed At"], format="ISO8601", utc=True
            )
        if board.empty:
            continue
        _write_league_boards(board, platform, slate_starts, replay_dir, scored_at, published_at)
        for day, slate in board.groupby("Date", sort=False):
            start = shared_starts.get(day, pd.NaT)
            if published_at < start:
                path = replay_dir / "Shared" / platform / f"{day}.parquet"
                _write_slate(slate, path, scored_at, published_at, start)


def _underdog_board(posted, capture_dir, scored_at, published_at):
    path = capture_dir / "lines" / f"date={scored_at:%Y-%m-%d}" / f"{scored_at:%H%M%S}.parquet"
    capture = read_parquet_safe(path)
    if "observed_at" not in capture:
        return pd.DataFrame()
    same_poll = capture.loc[pd.to_datetime(capture["polled_at"], utc=True).eq(scored_at)]
    if same_poll.empty:
        return pd.DataFrame()
    prices = _observed_prices(same_poll, published_at)
    board = posted.reindex(columns=_FORECAST_COLS)
    board[_OPTION_KEYS] = board[_OPTION_KEYS].astype("string")
    return board.merge(prices, on=_OPTION_KEYS, how="left", validate="many_to_one")
