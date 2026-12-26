"""Point-in-time inputs for the paper bettor and Receipts replay."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from sportstradamus import clv
from sportstradamus.helpers import archive_market
from sportstradamus.helpers.io import ENTRY_BOARDS_DIR, _atomic_write_parquet
from sportstradamus.helpers.provenance import git_sha
from sportstradamus.realized import last_scored_lines

# Use the same margin as the public board's posted-offer history.
BET_MARGIN = pd.Timedelta(minutes=5)
# The daily paper budget and its locks reset at midnight Central.
BOARD_ZONE = "America/Chicago"
BOARD_STAMP = "%Y%m%dT%H%M%S.%f"


def capture_board(
    offers: pd.DataFrame, pairs: list[dict], scored: pd.Timestamp, published: pd.Timestamp
) -> bool:
    """Freeze the observable board. The offers file marks a complete capture."""
    if offers.empty:
        return False
    # Only the scoring process holds these distributions. Receipts reads parquet only.
    from sportstradamus import simulation
    from sportstradamus.blend.game_lines import forecasts

    frame = offers.drop(columns=["Corr Same", "Corr Opp", "Why"], errors="ignore").reset_index(
        drop=True
    )
    frame["Scored At"] = scored
    frame["Published At"] = published
    frame["Board Version"] = git_sha()
    frame["Kickoff"] = clv.known_commence_times(frame)
    day = published.tz_localize("UTC").tz_convert(BOARD_ZONE).date().isoformat()
    path = ENTRY_BOARDS_DIR / day / published.strftime(BOARD_STAMP)
    pair = ["Platform", "League", "Date", "Game", "leg_a", "leg_b"]
    corr = pd.DataFrame(pairs, columns=[*pair, "rho", "modifier"]).drop_duplicates(pair)
    _atomic_write_parquet(corr, path / "pairs.parquet", compression="zstd")
    _atomic_write_parquet(simulation.legs(scored), path / "sim_legs.parquet", compression="zstd")
    _atomic_write_parquet(simulation.games(scored), path / "sim_games.parquet", compression="zstd")
    _atomic_write_parquet(forecasts(scored), path / "game_forecasts.parquet", compression="zstd")
    _atomic_write_parquet(frame, path / "offers.parquet", compression="zstd")
    return True


def boards(day: str) -> list[Path]:
    return sorted((ENTRY_BOARDS_DIR / day).glob("*/offers.parquet"))


def read_board(
    path: Path, day: str, now: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_parquet(path)
    cutoff = frame["Published At"].iloc[0] if now is None else now
    active = frame.Date.astype(str).str[:10].eq(day) & (frame.Kickoff >= cutoff + BET_MARGIN)
    pairs = pd.read_parquet(path.with_name("pairs.parquet"))
    # A board captured before its pairs carried a date kept one row a matchup and pair,
    # read here as ``day``'s.
    if "Date" not in pairs:
        pairs["Date"] = day
    return frame[active], pairs


def retained_players(history: pd.DataFrame) -> pd.DataFrame:
    """Last captured rungs, rejecting known late scores even on older incomplete boards."""
    players = history.loc[last_scored_lines(history) & history["Market Level"].eq("player")]
    kickoff = clv.known_commence_times(players)
    return players.loc[kickoff.isna() | (players["Scored At"] + BET_MARGIN <= kickoff)].copy()


def historical_boards(day: str, rows: pd.DataFrame) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Old history retains each line's last score. Never join different scoring runs."""
    paths = boards(day)
    if paths:
        for path in paths:
            yield read_board(path, day)
        return
    players = retained_players(rows)
    local = pd.to_datetime(players["Scored At"], utc=True).dt.tz_convert(BOARD_ZONE)
    players = players[local.dt.strftime("%Y-%m-%d").eq(day)].copy()
    players["Game"] = [
        "/".join(sorted((t, o))) for t, o in zip(players.Team, players.Opponent, strict=True)
    ]
    players["Stat"] = [
        archive_market(league, market)
        for league, market in zip(players.League, players.Market, strict=True)
    ]
    players["Opp Boost"] = np.where(
        players.Bet.eq("Over"), players["Payout Under"], players["Payout Over"]
    )
    for _, frame in players.groupby("Scored At", sort=True):
        yield frame, pd.DataFrame()
