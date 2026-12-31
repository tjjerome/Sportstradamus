"""Whether the machinery behind the simulation still runs: what failed, aged or fell behind.

``plumbing`` takes one league's ``Facts`` of the night and says, a row a check, what wants a
look (``watch``) and what stays broken until someone mends it (``developer``).
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus import simulation
from sportstradamus.simulation import monitor
from sportstradamus.simulation.drift import ROW, in_window, newest_replays
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.inputs import Game

# How recent a failure must be for its step to be listed: tonight's run and last night's.
FAILURE_LOOKBACK_HOURS = 36
FAILURE_LOOKBACK = pd.Timedelta(hours=FAILURE_LOOKBACK_HOURS)
# A failure this young is tonight's and one up to a day older is last night's, however the two
# runs' clocks jitter: a step that failed on both sides keeps failing.
TONIGHT = pd.Timedelta(hours=20)
LAST_NIGHT = TONIGHT + pd.Timedelta(days=1)
# Days the weekly table may leave stored games unread: its Wednesday refit missed once,
# then twice.
TABLE_WATCH_DAYS, TABLE_DEVELOPER_DAYS = 9, 16
# How near a game makes a missing table urgent.
TABLE_NEEDED = pd.Timedelta(days=7)
# Days after its date a finished game may still be missing from the period store: nflverse
# posts a game's plays within a day or two.
MISSING_WATCH_DAYS, MISSING_DEVELOPER_DAYS = 3, 7
# The share of the games of so many days, of at least so many games, that the store may give up
# on. Neither the NBA's nor the NHL's has refused 10 % of any two weeks since 2022, so past
# twice that the feed or its parse has broken.
GIVEN_UP_SHARE, GIVEN_UP_DAYS, GIVEN_UP_GAMES = 0.2, 14, 20
# The share of current player offers carrying a Sim Prob under which something is off, and
# under which the pillar has all but stopped, over at least this many offers.
SIM_PROB_WATCH, SIM_PROB_DEVELOPER, SIM_PROB_OFFERS = 0.5, 0.1, 20
# Days after its date a finished game ought to have been replayed.
REPLAY_DUE_DAYS = 7
# The share of a window's posted lines the replays may leave unpriced: the players the
# roster missed or sat.
UNPRICED_WATCH = 0.2
# Days the weather history may trail the period store; every refit tops it up.
WEATHER_WATCH_DAYS = 21
# Refits running at an end of its range at which a setting is a watch, then a developer's.
BOUND_WATCH_REFITS, BOUND_DEVELOPER_REFITS = 1, 3


@dataclass(frozen=True)
class Facts:
    """What the plumbing checks read of one league.

    Attributes:
        now: Naive UTC.
        failures: The league's rows of ``failures.recorded``.
        table: What its weekly table says of its fit (``held_fit``), or None.
        games: Its season's games; none where no schedule was read.
        stored: ``stored_games``.
        given_up: The games its store no longer asks for (``play_store.given_up``).
        offers: Its current player offers of games from today on, with their ``Sim Prob``.
        statuses: Each listed player's status on its newest injury report capture.
        known: ``KNOWN_STATUSES``.
        replays: Its replay frames (``monitor.read_replays``).
        fits: Its rows of the record of every refit's settings.
    """

    now: pd.Timestamp
    failures: pd.DataFrame
    table: dict | None
    games: list[Game]
    stored: pd.DataFrame
    given_up: set[str]
    offers: pd.DataFrame
    statuses: pd.Series
    known: tuple[str, ...]
    replays: Mapping[str, pd.DataFrame]
    fits: pd.DataFrame


def plumbing(facts: Facts) -> pd.DataFrame:
    """Each plumbing check of one league tonight.

    Returns:
        ``ROW``, a row a check; the failures, statuses and settings give a row each fault.
    """
    today = simulation.game_day(facts.now)
    replays = newest_replays(facts.replays)
    rows = [
        *_failure_rows(facts),
        _table_row(facts, today),
        _store_row(facts, today),
        _offer_row(facts),
        *_status_rows(facts),
        _replayed_row(facts, today, replays),
        _priced_row(today, replays),
        # Only a league played outdoors stores whether the weather history holds a game.
        *([_weather_row(facts)] if "weather" in facts.stored else []),
        *_setting_rows(facts),
    ]
    return pd.DataFrame(rows, columns=ROW)


def _row(
    check: str,
    status: str,
    detail: str,
    scope: str = "",
    value: float = np.nan,
    limit: float = np.nan,
    n: int = 0,
) -> dict:
    """A plumbing check's row."""
    return {
        "family": "plumbing",
        "check": check,
        "scope": scope,
        "value": value,
        "limit": limit,
        "z": np.nan,
        "n": n,
        "status": status,
        "detail": detail,
    }


def _failure_rows(facts: Facts) -> list[dict]:
    """A row for each step that failed of late.

    It is a developer's where the step failed in each of the last two nights, or where a
    refit refused its own table.
    """
    failed = facts.failures
    recent = failed[failed["time"] > facts.now - FAILURE_LOOKBACK]
    if recent.empty:
        quiet = f"No step has failed in the last {FAILURE_LOOKBACK_HOURS} hours."
        return [_row("failures", "ok", quiet, value=0)]
    rows = []
    for step, mine in recent.groupby("step"):
        age = facts.now - failed.loc[failed["step"] == step, "time"]
        kept_on = (age <= TONIGHT).any() and ((age > TONIGHT) & (age <= LAST_NIGHT)).any()
        refused = (mine["kind"] == RefitRefused.__name__).any()
        last = mine.sort_values("time").iloc[-1]
        detail = (
            f"Failures of {step} in the last {FAILURE_LOOKBACK_HOURS} hours: {len(mine)}, the last "
            f"{last['kind']}: {last['message']}"
        )
        status = "developer" if kept_on or refused else "watch"
        rows.append(
            _row("failures", status, detail, scope=step, value=len(mine), limit=0, n=len(mine))
        )
    return rows


def _table_row(facts: Facts, today: pd.Timestamp) -> dict:
    """How long the weekly table has left stored games unread."""
    if facts.table is None:
        near = sum(today <= game.date <= today + TABLE_NEEDED for game in facts.games)
        detail = f"There is no weekly table, and games within a week: {near}."
        return _row("table age", "developer" if near else "ok", detail, n=near)
    through = pd.Timestamp(facts.table["through"])
    unread = int((facts.stored["game_date"] > through).sum())
    # A table from before its fit was stamped is read as fitted on its last game's day.
    fitted_at = pd.Timestamp(facts.table["fitted_at"] or through)
    age = (facts.now - fitted_at) / pd.Timedelta(days=1)
    status, limit = "ok", TABLE_WATCH_DAYS
    if unread and age > TABLE_DEVELOPER_DAYS:
        status, limit = "developer", TABLE_DEVELOPER_DAYS
    elif unread and age > TABLE_WATCH_DAYS:
        status = "watch"
    detail = f"The weekly table is {age:.0f} days old; stored games it has not read: {unread}."
    return _row("table age", status, detail, value=age, limit=limit, n=unread)


def _store_row(facts: Facts, today: pd.Timestamp) -> dict:
    """How long the oldest finished game the period store still lacks has been over.

    A game the store gave up on is not missing: it would be for good. Many at once are a fault.
    """
    if not facts.games:
        detail = "No schedule was read to check the period store against."
        return _row("period store", "waiting", detail, limit=MISSING_WATCH_DAYS)
    held = set(facts.stored["game_id"])
    lacked = [game for game in facts.games if game.date < today and game.game_id not in held]
    recent = [game for game in facts.games if 0 < (today - game.date).days <= GIVEN_UP_DAYS]
    lost = sum(game.game_id in facts.given_up - held for game in recent)
    if len(recent) >= GIVEN_UP_GAMES and lost > GIVEN_UP_SHARE * len(recent):
        detail = (
            f"The period store gave up on {lost} of the {len(recent)} games of the last "
            f"{GIVEN_UP_DAYS} days: their play-by-play does not match their box scores."
        )
        share = lost / len(recent)
        return _row("period store", "developer", detail, value=share, limit=GIVEN_UP_SHARE, n=lost)
    missing = [game for game in lacked if game.game_id not in facts.given_up]
    if not missing:
        detail = f"The period store holds every finished game; games it gave up on: {len(lacked)}."
        return _row("period store", "ok", detail, limit=MISSING_WATCH_DAYS)
    oldest = min(missing, key=lambda game: game.date)
    age = (today - oldest.date).days
    status, limit = "ok", MISSING_WATCH_DAYS
    if age >= MISSING_DEVELOPER_DAYS:
        status, limit = "developer", MISSING_DEVELOPER_DAYS
    elif age >= MISSING_WATCH_DAYS:
        status = "watch"
    detail = (
        f"{oldest.away}@{oldest.home} of {oldest.date:%Y-%m-%d} is still missing from the "
        f"period store; finished games missing: {len(missing)}."
    )
    return _row("period store", status, detail, value=age, limit=limit, n=len(missing))


def _offer_row(facts: Facts) -> dict:
    """The share of the current player offers the simulation priced."""
    n = len(facts.offers)
    if n < SIM_PROB_OFFERS:
        detail = f"Current player offers: {n}, and it takes {SIM_PROB_OFFERS} to judge."
        return _row("offers priced", "waiting", detail, limit=SIM_PROB_WATCH, n=n)
    share = facts.offers["Sim Prob"].notna().mean()
    status, limit = "ok", SIM_PROB_WATCH
    if share < SIM_PROB_DEVELOPER:
        status, limit = "developer", SIM_PROB_DEVELOPER
    elif share < SIM_PROB_WATCH:
        status = "watch"
    detail = f"{share:.0%} of the {n} current player offers carry a Sim Prob."
    return _row("offers priced", status, detail, value=share, limit=limit, n=n)


def _status_rows(facts: Facts) -> list[dict]:
    """A row each injury report status the roster has not been seen to read."""
    listed = facts.statuses
    if listed.empty:
        return [_row("injury statuses", "waiting", "No injury report capture to read.")]
    unknown = listed[~listed.isin(facts.known)].value_counts()
    if unknown.empty:
        detail = "The roster knows every status on the injury report."
        return [_row("injury statuses", "ok", detail, value=0, limit=0, n=len(listed))]
    return [
        _row(
            "injury statuses",
            "watch",
            f"Players the injury report lists as {status}: {count}, a status new to the "
            "roster, which sits them; confirm it should.",
            scope=status,
            value=count,
            limit=0,
            n=count,
        )
        for status, count in unknown.items()
    ]


def _replayed_row(facts: Facts, today: pd.Timestamp, replays: Mapping[str, pd.DataFrame]) -> dict:
    """Whether every finished game gets replayed within a week."""
    over = monitor.finished(facts.games, today)
    due = [game for game in over if (today - game.date).days >= REPLAY_DUE_DAYS]
    if not due:
        return _row("games not replayed", "waiting", "No finished game is a week old yet.", limit=0)
    replayed = set(replays["games"]["game_id"])
    late = [game for game in due if game.game_id not in replayed]
    detail = "Every finished game a week old has been replayed."
    if late:
        # ``finished`` lists the newest first.
        oldest = late[-1]
        detail = (
            f"Finished games a week old and not replayed: {len(late)}, the oldest "
            f"{oldest.away}@{oldest.home} of {oldest.date:%Y-%m-%d}."
        )
    status = "watch" if late else "ok"
    return _row("games not replayed", status, detail, value=len(late), limit=0, n=len(due))


def _priced_row(today: pd.Timestamp, replays: Mapping[str, pd.DataFrame]) -> dict:
    """The share of the window's posted lines its replays could not price."""
    yesterday = today - pd.Timedelta(days=1)
    games = in_window(replays["games"], yesterday).drop_duplicates("game_id")
    asked = int(games["posted_lines"].sum())
    if not asked:
        detail = "No replay of the window has had a posted line."
        return _row("posted lines unpriced", "waiting", detail, limit=UNPRICED_WATCH)
    unpriced = 1 - in_window(replays["posted"], yesterday)["P"].notna().sum() / asked
    status = "watch" if unpriced > UNPRICED_WATCH else "ok"
    detail = f"{unpriced:.0%} of the {asked} posted lines replayed in the window went unpriced."
    return _row(
        "posted lines unpriced", status, detail, value=unpriced, limit=UNPRICED_WATCH, n=asked
    )


def _weather_row(facts: Facts) -> dict:
    """How far the weather history trails the period store."""
    stored = facts.stored
    if stored.empty:
        return _row("weather history", "waiting", "The period store holds no game yet.")
    covered = stored.loc[stored["weather"], "game_date"]
    if covered.empty:
        detail = "The weather history holds none of the stored games."
        return _row("weather history", "watch", detail, limit=WEATHER_WATCH_DAYS)
    behind = (stored["game_date"].max() - covered.max()).days
    status = "watch" if behind > WEATHER_WATCH_DAYS else "ok"
    detail = f"Days the newest stored game with weather trails the newest stored: {behind}."
    return _row(
        "weather history", status, detail, value=behind, limit=WEATHER_WATCH_DAYS, n=len(covered)
    )


def _setting_rows(facts: Facts) -> list[dict]:
    """A row each setting that came to rest at an end of its range in the latest refits.

    One at its end since its first refit is how its range was set, not drift.
    """
    check = "settings at a range end"
    if facts.fits.empty:
        return [_row(check, "waiting", "No refit has recorded its settings yet.")]
    rows = []
    for (setting, group), mine in facts.fits.sort_values("time").groupby(["setting", "group"]):
        bound = mine["at_bound"].to_numpy(dtype=bool)
        if bound.all() or not bound[-1]:
            continue
        running = len(bound) - 1 - np.flatnonzero(~bound)[-1]
        scope = f"{setting} {group}".strip()
        status, limit = "watch", BOUND_WATCH_REFITS
        if running >= BOUND_DEVELOPER_REFITS:
            status, limit = "developer", BOUND_DEVELOPER_REFITS
        detail = (
            f"{scope} came to rest at an end of its range, {mine['value'].iloc[-1]:g}; refits "
            f"running there: {running}."
        )
        rows.append(
            _row(check, status, detail, scope=scope, value=running, limit=limit, n=len(mine))
        )
    detail = "No setting has come to rest at an end of its range."
    return rows or [_row(check, "ok", detail, value=0, limit=BOUND_WATCH_REFITS)]
