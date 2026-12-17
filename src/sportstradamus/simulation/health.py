"""Whether the simulation is still good, said nightly: OK, watch, or needs a developer.

``reflect`` calls ``check`` once ``monitor.replay_finished`` has run. Each league's rows are
its drift over the replayed games (``drift``) and its plumbing (``plumbing``), each
``ok``; ``watch``, past a limit; ``developer``, past it in two windows a week apart, or a
fault that stays until someone mends it; ``waiting``, too little yet to judge; or ``info``,
shown and never judged. Every night's rows are kept (``helpers.io.SIM_HEALTH_PATH``) for Lab
Diagnostics to draw; a night checked again keeps the later rows.
"""

from collections.abc import Mapping

import pandas as pd

from sportstradamus import simulation
from sportstradamus.helpers.io import (
    CURRENT_OFFERS_PATH,
    SIM_FITS_PATH,
    SIM_HEALTH_PATH,
    _atomic_write_parquet,
    read_parquet_safe,
)
from sportstradamus.simulation import failures, monitor, play_store
from sportstradamus.simulation.drift import ROW, drift
from sportstradamus.simulation.failures import guarded
from sportstradamus.simulation.inputs import Game, listed_statuses
from sportstradamus.simulation.plumbing import Facts, plumbing
from sportstradamus.stats.base import Stats

# What ``SIM_HEALTH_PATH`` holds: every night's rows, under the night and the league.
COLUMNS = ["checked_at", "league", *ROW]


def check(stats: Mapping[str, Stats], now: pd.Timestamp) -> str:
    """Judge each simulated league tonight, keep the rows, and say what wants looking at.

    A league whose check fails is recorded behind the bulkhead and costs no other.

    Args:
        stats: The loaded ``Stats`` by league.
        now: Naive UTC.

    Returns:
        One line naming each league's ``developer`` and ``watch`` checks.
    """
    said = []
    for code in simulation.LEAGUES.keys() & stats.keys():
        rows = guarded(_check_league, code, stats[code], now)
        said.append(f"{code} {'could not be checked' if rows is None else _summary(rows)}")
    return f"Simulation health: {' | '.join(said) or 'no simulated league loaded'}"


def _check_league(code: str, stat_data: Stats, now: pd.Timestamp) -> pd.DataFrame:
    """Add one league's rows of tonight to ``SIM_HEALTH_PATH``; returns them."""
    replays = monitor.read_replays(code)
    today = simulation.game_day(now)
    yesterday = today - pd.Timedelta(days=1)
    judged = [drift(replays, yesterday), plumbing(_facts(code, stat_data, replays, now))]
    rows = pd.concat(judged, ignore_index=True).assign(checked_at=now, league=code)[COLUMNS]
    rows = rows.astype({"value": float, "limit": float, "z": float, "n": int})
    held = read_parquet_safe(SIM_HEALTH_PATH)
    if len(held):
        rerun = (held["league"] == code) & (held["checked_at"].map(simulation.game_day) == today)
        held = held[~rerun]
    _atomic_write_parquet(pd.concat([held, rows], ignore_index=True), SIM_HEALTH_PATH)
    return rows


def _summary(rows: pd.DataFrame) -> str:
    """A league's ``developer`` and ``watch`` checks, or ``ok``."""
    found = []
    for status in ("developer", "watch"):
        flagged = rows[rows["status"] == status]
        if len(flagged):
            names = (flagged["check"] + " " + flagged["scope"]).str.strip()
            found.append(f"{status}: {', '.join(names)}")
    return "; ".join(found) or "ok"


def _facts(
    code: str, stat_data: Stats, replays: Mapping[str, pd.DataFrame], now: pd.Timestamp
) -> Facts:
    """What the plumbing checks read of a league, the league's own through its module."""
    module = simulation.LEAGUES[code]
    offers = read_parquet_safe(CURRENT_OFFERS_PATH).reindex(
        columns=["League", "Date", "Market Level", "Sim Prob"]
    )
    current = (
        (offers["League"] == code)
        & (offers["Market Level"] == "player")
        & (pd.to_datetime(offers["Date"]) >= simulation.game_day(now))
    )
    # Read ahead of the failures, so a schedule that cannot be read is among tonight's.
    games = guarded(_season_games, code, stat_data) or []
    failed = failures.recorded()
    fits = read_parquet_safe(SIM_FITS_PATH).reindex(
        columns=["time", "league", "setting", "group", "value", "at_bound"]
    )
    return Facts(
        now=now,
        failures=failed[failed["league"] == code],
        table=module.held_fit(),
        games=games,
        stored=module.stored_games(),
        given_up=play_store.given_up(code),
        offers=offers[current],
        statuses=listed_statuses(code, now)["status"],
        known=module.KNOWN_STATUSES,
        replays=replays,
        fits=fits[fits["league"] == code],
    )


def _season_games(code: str, stat_data: Stats) -> list[Game]:
    """The league's games of the season.

    A failed schedule fetch lists no game rather than raising, so an empty list raises here.
    """
    games = simulation.LEAGUES[code].games(stat_data)
    if not games:
        raise RuntimeError(f"the {code} season's schedule lists no game")
    return games
