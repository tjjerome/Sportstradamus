"""Compare two entry-building orders at successive published Boards, without placing picks."""

from bisect import bisect_right
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import click
import pandas as pd
from tqdm import tqdm

from sportstradamus.helpers import archive_market
from sportstradamus.helpers.config import OWNER_ZONE
from sportstradamus.scripts import forward_recheck
from sportstradamus.scripts.entry_audit import user_days
from sportstradamus.strategies import entry_boards, entry_replay, recheck
from sportstradamus.strategies.ledger_selection import (
    LEDGER_REPLICATES,
    select_entries,
)

# Match the development replay's Central-time visit windows and eligible population.
_WINDOWS = (9, 13, 17)
_ORDERS = ("choose first", "check first")


def _observations(paths, day):
    for path in paths:
        frame, _ = entry_boards.read_board(path, day)
        stamp = datetime.strptime(path.parent.name, entry_boards.BOARD_STAMP)
        yield pd.Timestamp(stamp), recheck.players(frame)


def _select(day, stamp, pool, locked, repeated):
    slot = stamp.strftime(entry_boards.BOARD_STAMP)
    accepted = []
    for _, persona, copy, entry in select_entries(
        date.fromisoformat(day), iter([(slot, pool)]), locked
    ):
        if repeated is not None and any(
            tuple(leg[k.lower()] for k in recheck.LEG) not in repeated for leg in entry.legs
        ):
            continue
        accepted.append((persona, copy, entry))
        locked.append({"persona": persona, "replicate_id": copy, "canonical_legs": entry.legs})
    return accepted


def _settle(day, chosen, history):
    actuals = {
        (league, player, archive_market(league, market)): value
        for league, player, market, value in history.dropna(subset="Actual")[
            ["League", "Player", "Market", "Actual"]
        ].itertuples(index=False, name=None)
    }
    daily = []
    for order in _ORDERS:
        rows = defaultdict(list)
        for persona, copy, entry in chosen[order]:
            gross = entry_replay.graded_return(entry, actuals)
            rows[persona, copy].append(
                (entry.value - 1, gross, entry.approximate, len(entry.legs), entry.platform)
            )
        daily.append(entry_replay.daily_rows(day, order, rows, LEDGER_REPLICATES))
    return pd.concat(daily, ignore_index=True)


def _visits(observations, every):
    seen = {0}
    previous = None
    for now, later in observations:
        if previous is not None:
            stamp, board = previous
            hour = stamp.tz_localize("UTC").tz_convert(OWNER_ZONE).hour
            window = bisect_right(_WINDOWS, hour)
            if not board.empty and (every or window not in seen):
                seen.add(window)
                yield stamp, board, now, later
        previous = now, later


def replay(
    history: pd.DataFrame, root: Path, since: date, until: date, *, every: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Include active dates with no repeatable entries and identify missing captures."""
    players = recheck.players(history)
    days = []
    counts = []
    for day in tqdm(pd.date_range(since, until).strftime("%Y-%m-%d"), desc="Board recheck"):
        paths = sorted((root / day).glob("*/offers.parquet"))
        labels = players[players.Date.eq(day)]
        observed = list(_observations(paths, day))
        if labels.empty and not any(not f.empty for _, f in observed):
            continue
        chosen = defaultdict(list)
        locked = defaultdict(list)
        attempts = quotes = repeats = 0
        for stamp, board, now, later in _visits(observed, every):
            stable = recheck.repeated(board, later, stamp, now)
            attempts += 1
            quotes += len(board)
            repeats += len(stable)
            if stable.empty:
                continue
            repeated = set(stable.set_index(recheck.LEG).index)
            for order, frame, check in (
                ("choose first", board, repeated),
                ("check first", stable, None),
            ):
                chosen[order].extend(_select(day, stamp, recheck.pool(frame), locked[order], check))
        counts.append((day, len(paths), attempts, quotes, repeats))
        days.append(_settle(day, chosen, labels))
    if not days:
        raise click.ClickException("No supported dates in this period")
    stats = pd.DataFrame(counts, columns=["day", "boards", "checks", "quotes", "repeated"])
    return pd.concat(days, ignore_index=True), stats


@click.command()
@click.argument("history", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--boards-dir", type=click.Path(path_type=Path), default=entry_boards.ENTRY_BOARDS_DIR
)
@click.option("--start", "since", type=click.DateTime(), required=True)
@click.option("--end", "until", type=click.DateTime(), required=True)
@click.option(
    "--every", is_flag=True, help="Use every publication instead of three visits per day."
)
@click.option(
    "--ledger-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Audit recorded paper rechecks on every refresh instead of simulating decisions.",
)
def main(
    history: Path,
    boards_dir: Path,
    since: datetime,
    until: datetime,
    every: bool,
    ledger_dir: Path | None,
) -> None:
    """Audit successive Boards. Repeated prices do not establish accepted bets."""
    frame = pd.read_parquet(
        history,
        filters=[("Date", ">=", str(since.date())), ("Date", "<=", str(until.date()))],
        columns=["League", "Platform", "Date", "Player", "Market", "Market Level", "Actual"],
    )
    if ledger_dir is None:
        results, stats = replay(frame, boards_dir, since.date(), until.date(), every=every)
        click.echo("Provisional, cross-game only. Counts by active date")
    else:
        results, stats = forward_recheck.audit(
            frame, boards_dir, ledger_dir, since.date(), until.date()
        )
        if stats.empty:
            raise click.ClickException("No supported dates in this period")
        click.echo(
            "Recorded paper rechecks across all refreshes. Only verified entries contribute."
        )
        if not stats.complete.all() or stats.versions.nunique() != 1:
            click.echo("Provisional. Incomplete records, pending settlements or mixed versions.")
        else:
            click.echo("All recorded days reconciled under one version. Paper results only.")
    click.echo(stats.to_string(index=False))
    for order, data in results.groupby("source", sort=False):
        click.echo(order)
        click.echo(user_days(data).to_string())
        click.echo(entry_replay.summary(data).to_string(index=False))


if __name__ == "__main__":
    main()
