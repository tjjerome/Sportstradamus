"""A league's weekly table on disk: its fit's stamp, when a refit falls due, its settings on record."""

from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd

from sportstradamus.helpers.io import (
    SIM_FITS_PATH,
    _atomic_write_json,
    _atomic_write_parquet,
    _read_json,
    read_parquet_safe,
)
from sportstradamus.helpers.provenance import git_sha
from sportstradamus.simulation.failures import RefitRefused

# A fitted prior or weight within this ratio of an end of its search has run out of it.
_AT_END = 1.01
# A book weight this near 0 or 1 sits at that end.
_BOOK_WEIGHT_END = 0.001


def held_fit(path: Path) -> dict | None:
    """What the table at ``path`` says of its fit (``fitted``); None without one.

    A table written before its fit was stamped reads as layout 0, fitted at no known time.
    """
    table = _read_json(path, None)
    return None if table is None else {"layout": 0, "fitted_at": None} | table["fitted"]


def require_stored(
    league: str, ids: pd.Series, dates: pd.Series, held: pd.Series, years: int, share: float
) -> None:
    """Refuse a refit whose play-by-play store holds too few of the gamelog's games.

    Args:
        league: The league's code.
        ids: The gamelog's game ids, a row a player.
        dates: Their dates, row for row.
        held: The ids of the games the store holds.
        years: The years of games a table is fitted on.
        share: The least share of them the store must hold.

    Raises:
        RefitRefused: Naming the backfill that fills the store.
    """
    since = dates.max() - pd.DateOffset(years=years)
    played = ids[dates >= since].drop_duplicates()
    stored = played.isin(held).mean()
    if stored < share:
        raise RefitRefused(
            f"the play-by-play store holds {stored:.0%} of the gamelog's {len(played)} games "
            f"since {since:%Y-%m-%d}, under {share:.0%}: "
            f"run `sportstradamus admin backfill-play-by-play --league {league}`"
        )


def due(
    held: dict | None,
    layout: int,
    weekday: int,
    now: pd.Timestamp,
    newest: Callable[[], pd.Timestamp],
) -> str | None:
    """Why a weekly table wants a refit.

    It does where there is none, where its layout is not the code's, and each week: where
    it was fitted before the latest ``weekday`` 00:00 UTC and a game has been stored after
    its ``through``.

    Args:
        held: ``held_fit`` of the table.
        layout: The layout the code reads.
        weekday: The weekday, Monday 0, a week's refit falls due.
        now: Naive UTC.
        newest: Reads the date of the newest stored game; asked only of a table a week old.

    Returns:
        The reason, or None while the table stands.
    """
    if held is None:
        return "no table yet"
    if held["layout"] != layout:
        return f"its layout is {held['layout']}, this code's {layout}"
    fell_due = now.normalize() - pd.Timedelta(days=(now.weekday() - weekday) % 7)
    if pd.Timestamp(held["fitted_at"]) >= fell_due:
        return None
    last = newest()
    if last <= pd.Timestamp(held["through"]):
        return None
    return f"games through {last:%Y-%m-%d} have come in, its fit read to {held['through']}"


def fitted(through: pd.Timestamp, layout: int, own_miss: float, **read: int) -> dict:
    """The stamp a fit leaves on its table.

    Args:
        through: The newest game date read.
        layout: The table's layout.
        own_miss: The points by which the engine's own expected total of a pilot game, at
            the fitted home edge, runs over the book's closing total on average.
        **read: How much of what was read (the NFL's ``plays``).

    Returns:
        Those, with when it was fitted (``fitted_at``, naive UTC) by what code (``git_sha``).
    """
    return {
        "through": f"{through:%Y-%m-%d}",
        **read,
        "fitted_at": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H:%M:%S}",
        "git_sha": git_sha(),
        "layout": layout,
        "own_miss": own_miss,
    }


def keep(league: str, table: dict, path: Path, chosen: pd.DataFrame, max_own_miss: float) -> None:
    """Write a refit's table, and add the settings it chose to the record of every refit's.

    Args:
        league: League code.
        table: The table, its ``fitted`` stamped by ``fitted``.
        path: Where the league's table is kept.
        chosen: ``settings`` of the table.
        max_own_miss: Points a game the pilots' own expected totals may miss the book's
            closing totals by on average.

    Raises:
        RefitRefused: The games read end before those of the table held, or the engine's
            own game totals miss the book's by too much. Nothing is written.
    """
    stamp, held = table["fitted"], held_fit(path)
    if held and stamp["through"] < held["through"]:
        raise RefitRefused(
            f"the games read end {stamp['through']}, before the held table's {held['through']}"
        )
    if abs(stamp["own_miss"]) > max_own_miss:
        raise RefitRefused(
            f"the engine's own game totals miss the book's by {stamp['own_miss']:+.2f} points "
            f"on average, more than {max_own_miss}"
        )
    _atomic_write_json(table, path)
    fit = pd.DataFrame(
        {
            "time": pd.Timestamp(stamp["fitted_at"]),
            "league": league,
            "through": stamp["through"],
            "git_sha": stamp["git_sha"],
            "layout": stamp["layout"],
        },
        index=chosen.index,
    )
    rows = pd.concat([fit, chosen], axis=1)
    record = pd.concat([read_parquet_safe(SIM_FITS_PATH), rows], ignore_index=True)
    _atomic_write_parquet(record, SIM_FITS_PATH)


def settings(
    chosen: Mapping[str, Mapping[str, float]], ran_out: Mapping[str, Callable[[float], bool]]
) -> pd.DataFrame:
    """The settings a table's fits chose, a row each.

    Args:
        chosen: By setting, its value by group: the family, prior, change, stat or report
            status it was fitted for, "" where the league has one.
        ran_out: By setting searched in a range, whether a value sits at an end of it.

    Returns:
        ``setting``, ``group``, ``value`` and ``at_bound``, False for a setting searched in
        no range.
    """
    rows = [
        (setting, group, float(value), setting in ran_out and ran_out[setting](value))
        for setting, values in chosen.items()
        for group, value in values.items()
    ]
    return pd.DataFrame(rows, columns=["setting", "group", "value", "at_bound"])


def at_end(value: float, span: tuple[float, float]) -> bool:
    """Whether a fitted prior or weight has run to an end of the ``span`` it was searched in."""
    return value <= span[0] * _AT_END or value >= span[1] / _AT_END


def book_weight_at_end(weight: float) -> bool:
    """Whether a fitted book weight sits at 0 or 1."""
    return not _BOOK_WEIGHT_END < weight < 1 - _BOOK_WEIGHT_END
