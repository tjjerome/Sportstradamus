"""Credit-budget pacing governor for The Odds API.

The plus key (``odds_api_plus``) carries ``cycle_credits`` (20,000) per
monthly billing cycle, resetting on ``cycle_reset_day``. The quota headers
on every response — ``X-Requests-Remaining`` / ``X-Requests-Used`` /
``X-Requests-Last`` — are the source of truth for budget left; the ledger
below never decides remaining credits, it only feeds cost *estimation*.

Every governed response appends one JSON line to
``helpers.io.ODDS_USAGE_LEDGER_PATH`` with the schema::

    {ts, run, kind, key, endpoint, sport_key, league, cost, used, remaining, status}

``run``/``kind`` come from :func:`set_run_context` ("morning" or "broad" confer vs
"close_lines"), and per-game market calls inside a run from :func:`buying`
("morning_games", "broad_games", "backfill_games"); ``key`` is the keys.json entry
*name*, never the secret.

Floor invariant: vigil's closing-line pass and the morning quote's early windows (each of
the day's games' first-half or first-period markets, no alternates) are the daily floor,
never governed. The morning quote's props come next: a day's share of what the floor
reserve leaves, the longest-unbought league first when the share cannot buy every league.
Before a later broad run, :func:`broad_run_allowance` reserves the projected floor spend
to cycle end (the recent cost/day of close lines and morning early windows, and whole
mornings' props at each league's run cost, x days left x ``floor_safety_factor``), then a
small game-line reserve — the live slate keeps buying cheap game lines down to the close floor
even when props stop. The remainder is split across the later broad slots left in the
cycle, each run's share half to props and half to per-game markets (early windows, then
alternates). Props are admitted in ``league_priority`` order while each estimated per-run
cost (recent-ledger mean per league, else the config's ``league_seed_costs`` estimate,
else ``default_league_run_cost``) still fits the props half, plus a once-a-day starvation
escape that lets one aging live league take a whole day's share. What the game half and
the morning's props share leave unspent by night buys past games' early windows
(:func:`game_backfill_allowance`), so the safety pad, once props need none of it, buys
history rather than more props.
Config lives in ``data/config/odds_api_budget.json`` — loaded eagerly here, not by
``helpers.config``.

That split leaves no credit idle, so a historical backfill on the same key
has no leftover to find on the governor's books. :func:`backfill_allowance`
prices it against the pace instead: on the cycle's last day it grants what
remains above the reserve and a whole day of broad runs at their recent rate.

League activity is derived from the free Odds API events feed instead of
hand-maintained season-start constants. Each broad run tiers every league
of interest by days to its next scheduled game (:func:`classify_tier`):
``live`` once a game is within ``promote_within_days`` — sticky through
mid-season gaps (NFL weekdays, all-star breaks) while any game stays inside
``poll_horizon_days`` — and ``preseason`` from ``poll_horizon_days`` out,
admitted after every live league. Leagues with nothing inside the horizon
are idle: not polled, kept in the snapshot at
``helpers.io.LEAGUE_ACTIVITY_PATH`` only as an ``idle`` record remembering
the last seen game and the season's opening night.
:func:`league_is_live` serves the snapshot to the
prophecize, meditate and bet pickem offer loops (``SPORTSTRADAMUS_HOLD_LEAGUES``
holds named leagues out of them regardless of tier), and
:func:`update_window_open` gates ``Stats.update`` itself (10 days before
the next game to 10 days after the last; ``SPORTSTRADAMUS_FORCE_UPDATE=1``
bypasses). Season-start constants remain only as the stale-snapshot
fallback and for training semantics.
"""

from __future__ import annotations

import calendar
import importlib.resources as pkg_resources
import json
import os
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from http import HTTPStatus
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

import pytz

from sportstradamus import creds, data
from sportstradamus.helpers.io import ODDS_USAGE_LEDGER_PATH, _atomic_tmp, read_league_activity

with (pkg_resources.files(data) / "config" / "odds_api_budget.json").open() as infile:
    BUDGET_CFG: dict = json.load(infile)

# Ledger records label calls by key NAME so the secret value never hits disk.
with (pkg_resources.files(creds) / "keys.json").open() as infile:
    _KEY_NAMES = {v: k for k, v in json.load(infile).items() if k.startswith("odds_api")}

_SPORT_KEY_LEAGUE = {
    "basketball_nba": "NBA",
    "americanfootball_nfl": "NFL",
    "basketball_wnba": "WNBA",
    "baseball_mlb": "MLB",
    "icehockey_nhl": "NHL",
}

# ~1.5 cycles of ledger history: covers the estimate window plus a full-cycle
# retrospective while keeping the file small.
_LEDGER_RETENTION_DAYS = 45

# Broad confer refreshes the activity snapshot ~5x/day; older than this means
# confer is down, so the update gates fall back to season-start constants.
_ACTIVITY_STALE_DAYS = 3

# Legacy pre-season update window, kept as the activity-snapshot fallback.
_SEASON_START_LEAD_DAYS = 7

# Longer than any in-season break (35 days, the WNBA's 2021 Olympic break), shorter than any
# off-season (about 100 days, the NHL's): a wider gap between games starts a new season.
OFFSEASON_GAP_DAYS = 60

# Operator override for `league_is_live`: comma-separated league keys to keep
# out of the offer loops regardless of what the feed says. Set on the cron line
# (nothing to deploy, nothing to unwind) while a league's models are unfit to
# serve -- a retrain in flight, a schema break.
_HOLD_ENV_VAR = "SPORTSTRADAMUS_HOLD_LEAGUES"

# Gamelog refresh runs from this many days before a league's next scheduled
# game to this many days after its last one (owner-set: 10 either side).
_UPDATE_WINDOW_DAYS = 10

# /odds bills markets x regions: h2h,totals,spreads x us (see
# moneylines._moneyline_request); keep in step with that market list.
GAME_LINE_RUN_COST = 3

# A live league unbought this long may take a whole day's slot share once: strict
# per-slot priority otherwise starves any league whose run cost exceeds per_slot
# forever (the 2026-07/08 MLB incident). The window doubles as the cadence limiter.
STARVED_PROPS_AFTER_DAYS = 1.0

# Leftover only exists against a pace, and a pace only predicts the reset from close
# by: any earlier, what looks spare is the end-of-cycle ramp the governor is about to
# hand to props (2,522 credits three days out in August 2026, 1,305 really unspent).
BACKFILL_WINDOW_DAYS = 1.0

# The last day's broad slots sit ahead of the reset and each buys the whole slate, so
# the clock understates what is still to come: 1,028 credits in the final 0.61 day of
# September 2026 against 651 a day that week.
BACKFILL_PACE_FLOOR_DAYS = 1.0

# The ledgered run kinds of the daily floor: the morning quote's early windows and vigil.
# Later runs reserve the morning's props off each league's run cost instead, which holds
# them from the first day, before the ledger has seen a morning run.
_FLOOR_KINDS = ("morning_games", "close_lines")
# The run kinds whose per-event spend is player props, the basis of a league's run cost.
_PROPS_KINDS = ("morning", "broad")
# The owner's clock: a day, and so its morning run, starts at midnight Central.
_CENTRAL = pytz.timezone("America/Chicago")
# The day's first broad slot is the morning quote, paid from the floor reserve; the rest
# share what the reserve leaves.
_MORNING_SLOTS = 1
# The last-paid stamp of a league never bought: older than any other.
_NEVER = datetime.min.replace(tzinfo=UTC)

# "unknown" so backfill scripts that import moneylines still record ledger
# lines without tagging a run kind.
_run = {
    "kind": "unknown",
    "run_id": datetime.now(UTC).isoformat(),
    "calls": 0,
    "cost": 0,
    "failed": 0,
}


def set_run_context(kind: str) -> None:
    """Stamp the run context ("morning", "broad" or "close_lines") and zero the totals."""
    _run.update(kind=kind, run_id=datetime.now(UTC).isoformat(), calls=0, cost=0, failed=0)


@contextmanager
def buying(kind: str) -> Iterator[None]:
    """Tag the calls inside as ``kind`` in the ledger, then restore the run's own kind."""
    run_kind = _run["kind"]
    _run["kind"] = kind
    try:
        yield
    finally:
        _run["kind"] = run_kind


def run_summary() -> dict:
    """Return ``{kind, run_id, calls, cost, failed}`` for the end-of-run log line."""
    return dict(_run)


def _endpoint_kind(path: str) -> str:
    hist = "/historical/" in path or "/odds-history" in path
    prefix = "hist_" if hist else ""
    trimmed = path.rstrip("/")
    if "/events/" in path and trimmed.endswith("/odds"):
        return prefix + "event_odds"
    if trimmed.endswith("/events"):
        return prefix + "events"
    if trimmed.endswith(("/odds", "/odds-history")):
        return prefix + "odds"
    return prefix + "sports_index"


def _sport_key(path: str) -> str | None:
    parts = path.split("/")
    try:
        sport = parts[parts.index("sports") + 1]
    except (ValueError, IndexError):
        return None
    return sport or None


def record_response(url: str, params: dict | None, res) -> None:
    """Append one ledger line for an Odds API ``requests.Response``.

    No ledger line when ``X-Requests-Remaining`` is absent — error/malformed
    responses carry no quota headers, so there is nothing to account. A non-200
    response still adds to the run's ``failed`` count, headers or not.
    """
    if res.status_code != HTTPStatus.OK:
        _run["failed"] += 1
    remaining = res.headers.get("X-Requests-Remaining")
    if remaining is None:
        return
    path = urlsplit(url).path
    sport_key = _sport_key(path)
    cost = int(res.headers.get("X-Requests-Last", 0))
    record = {
        "ts": datetime.now(UTC).isoformat(),
        "run": _run["run_id"],
        "kind": _run["kind"],
        "key": _KEY_NAMES.get((params or {}).get("apiKey"), "unknown"),
        "endpoint": _endpoint_kind(path),
        "sport_key": sport_key,
        "league": _SPORT_KEY_LEAGUE.get(sport_key),
        "cost": cost,
        "used": int(res.headers.get("X-Requests-Used", 0)),
        "remaining": int(remaining),
        "status": res.status_code,
    }
    ledger = Path(str(ODDS_USAGE_LEDGER_PATH))
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps(record) + "\n")
    _run["calls"] += 1
    _run["cost"] += cost


def cycle_bounds(now: datetime, reset_day: int) -> tuple[datetime, datetime]:
    """Return ``(cycle_start, cycle_end)`` around ``now`` for a monthly reset.

    ``reset_day`` is clamped per month (day 31 in February resolves to the
    28th/29th), and the clamped day is what ``now`` is compared against.
    """
    year, month = now.year, now.month
    if now.day < min(reset_day, calendar.monthrange(year, month)[1]):
        year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    return (
        _month_anchor(year, month, reset_day, now.tzinfo),
        _month_anchor(next_year, next_month, reset_day, now.tzinfo),
    )


def _month_anchor(year: int, month: int, reset_day: int, tz) -> datetime:
    day = min(reset_day, calendar.monthrange(year, month)[1])
    return datetime(year, month, day, tzinfo=tz)


def _read_ledger(ledger: Path) -> list[tuple[datetime, str, dict]]:
    """Parse the JSONL ledger into ``(ts, raw_line, record)`` triples.

    A torn final line (process killed mid-append) is skipped; any other
    malformed content fails loud.
    """
    if not ledger.is_file():
        return []
    with ledger.open() as f:
        lines = f.readlines()
    entries = []
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                continue
            raise
        entries.append((datetime.fromisoformat(record["ts"]), line, record))
    return entries


def morning_due(now: datetime) -> bool:
    """True until a morning run has touched the API since midnight Central."""
    midnight = _CENTRAL.localize(
        datetime.combine(now.astimezone(_CENTRAL).date(), datetime.min.time())
    )
    return not any(
        ts >= midnight and r["kind"] == "morning"
        for ts, _, r in _read_ledger(Path(str(ODDS_USAGE_LEDGER_PATH)))
    )


def _league_props_history(recent: list[dict]) -> tuple[dict[str, float], dict[str, datetime]]:
    """Mean cost and newest timestamp of the broad runs that *bought* a league's props.

    Only ``event_odds`` rows count as props spend: game-line rows land as
    endpoint ``odds`` and ride broad runs even for leagues without props
    admission, so folding them in would register a 3-credit game-line-only
    run as a paid run and drag a starved league's props mean toward 3. Runs
    costing this league nothing are excluded, and a league with no paid run
    in the window reports none at all so the caller keeps its seed cost. Averaging
    the free ``events`` tiering probes in instead makes the estimate measure how
    often a league was skipped rather than what it costs, which decays a starved
    league toward zero and then admits it on a price that was never real — MLB
    once read 37.5 against a true 218.5, and an out-of-season league read 0.0.
    """
    props_rows = [
        r
        for r in recent
        if r["kind"] in _PROPS_KINDS and r["league"] and r["endpoint"] == "event_odds"
    ]
    run_totals: dict[tuple[str, str], float] = defaultdict(float)
    for r in props_rows:
        run_totals[(r["run"], r["league"])] += r["cost"]
    paid_runs = {key: total for key, total in run_totals.items() if total > 0}
    per_league: dict[str, list[float]] = defaultdict(list)
    for (_, league), total in paid_runs.items():
        per_league[league].append(total)
    means = {league: sum(runs) / len(runs) for league, runs in per_league.items()}
    last_paid: dict[str, datetime] = {}
    for r in props_rows:
        if (r["run"], r["league"]) in paid_runs:
            ts = datetime.fromisoformat(r["ts"])
            last_paid[r["league"]] = max(ts, last_paid.get(r["league"], ts))
    return means, last_paid


def _plus_window(entries: list[tuple[datetime, str, dict]], now: datetime, cfg: dict) -> list[dict]:
    """``odds_api_plus`` records inside the estimate window: the basis of every spend rate."""
    window_start = now - timedelta(days=cfg["estimate_window_days"])
    return [r for ts, _, r in entries if ts >= window_start and r["key"] == "odds_api_plus"]


def estimate_costs(now: datetime, cfg: dict) -> tuple[float, dict[str, float], dict[str, datetime]]:
    """Estimate spend rates from the usage ledger.

    Returns ``(floor_per_day, league_costs, last_paid)``: recent morning game-market and
    close-lines burn per day (floored at ``floor_min_per_day``), the mean broad-run props
    cost per league, and each league's newest paid-props timestamp, all over
    the last ``estimate_window_days`` of ``odds_api_plus`` records.
    ``league_seed_costs`` from the config bootstrap leagues the ledger hasn't
    seen yet (fresh deploy, season start); a ledger mean always wins over its
    seed. Opportunistically prunes records older than the retention horizon.
    """
    ledger = Path(str(ODDS_USAGE_LEDGER_PATH))
    entries = _read_ledger(ledger)

    recent = _plus_window(entries, now, cfg)
    floor_total = sum(r["cost"] for r in recent if r["kind"] in _FLOOR_KINDS)
    floor_per_day = max(floor_total / cfg["estimate_window_days"], cfg["floor_min_per_day"])
    means, last_paid = _league_props_history(recent)
    league_costs = {**cfg.get("league_seed_costs", {}), **means}

    keep_cutoff = now - timedelta(days=_LEDGER_RETENTION_DAYS)
    if any(ts < keep_cutoff for ts, _, _ in entries):
        with _atomic_tmp(ledger) as tmp, tmp.open("w") as f:
            f.writelines(line for ts, line, _ in entries if ts >= keep_cutoff)

    return floor_per_day, league_costs, last_paid


def classify_tier(days_to_next: float | None, previous_tier: str | None, cfg: dict) -> str | None:
    """Tier a league by days to its next scheduled game.

    ``live`` within ``promote_within_days`` (in-progress games count — a
    negative gap is within), or whenever the league was already live and
    still has a game inside ``poll_horizon_days``: the sticky bit keeps NFL
    weekdays and all-star breaks from demoting a mid-season league.
    ``preseason`` inside ``poll_horizon_days``; ``None`` (idle) beyond it or
    when no game is scheduled at all.
    """
    if days_to_next is None or days_to_next > cfg["poll_horizon_days"]:
        return None
    if days_to_next <= cfg["promote_within_days"] or previous_tier == "live":
        return "live"
    return "preseason"


def _fresh_leagues() -> dict | None:
    """The activity snapshot's leagues map when fresh, else ``None``.

    ``None`` sends callers to their season-start-constant fallback: the
    snapshot is missing (fresh deploy) or older than ``_ACTIVITY_STALE_DAYS``
    (confer is down), and a stale feed must never freeze the pipelines.
    """
    activity = read_league_activity()
    updated = activity.get("updated")
    if updated is None:
        return None
    if datetime.now(UTC) - datetime.fromisoformat(updated) > timedelta(days=_ACTIVITY_STALE_DAYS):
        return None
    return activity["leagues"]


def league_is_live(league: str, season_start: date) -> bool:
    """Gate for the per-league offer loops (prophecize, meditate, bet pickem).

    A league is live when the feed-derived activity snapshot tiers it
    ``live`` or ``preseason`` (both poll — preseason starts
    ``poll_horizon_days`` before opening night). A missing or stale snapshot
    falls back to the legacy ``season_start`` window. Leagues named in
    ``SPORTSTRADAMUS_HOLD_LEAGUES`` are never live; the variable is read per
    call so a cron picks up the hold without a restart.
    """
    held = {lg.strip().upper() for lg in os.environ.get(_HOLD_ENV_VAR, "").split(",")}
    if league.upper() in held:
        return False
    leagues = _fresh_leagues()
    if leagues is not None:
        return leagues.get(league, {}).get("tier") in ("live", "preseason")
    return datetime.now(UTC).date() > season_start - timedelta(days=_SEASON_START_LEAD_DAYS)


def season_opener(league: str) -> date | None:
    """Feed-observed opening-night date for the league's current season.

    Captured by the activity classifier in the preseason window that ends an
    off-season and frozen once play starts. Mid-season breaks and idle
    records keep it, so through an off-season it still names the season just
    played until the next one's is captured. ``Stats.update`` adopts it as
    ``season_start`` only when it opens a season later than the one the
    class holds. The commence timestamp is converted to an America/Chicago
    date to match the archive's game-date convention. ``None`` when
    unobserved (league seen only mid-season) or the snapshot is stale.
    """
    leagues = _fresh_leagues()
    if leagues is None:
        return None
    opener = leagues.get(league, {}).get("opener")
    if opener is None:
        return None
    return datetime.fromisoformat(opener).astimezone(pytz.timezone("America/Chicago")).date()


def update_window_open(league: str, season_start: date) -> bool:
    """Season gate consulted by ``Stats.update`` before hitting league APIs.

    Open within ``_UPDATE_WINDOW_DAYS`` of a scheduled game on either side:
    from 10 days before the league's next game (season approach) to 10 days
    after its last seen one (post-season ingest tail). Set
    ``SPORTSTRADAMUS_FORCE_UPDATE=1`` to bypass for offseason rebuilds and
    backfills. A league the fresh snapshot has never seen is closed; a
    missing or stale snapshot falls back to the ``season_start`` constant
    (which has no season-end memory).
    """
    if os.environ.get("SPORTSTRADAMUS_FORCE_UPDATE"):
        return True
    leagues = _fresh_leagues()
    if leagues is None:
        return datetime.now(UTC).date() > season_start - timedelta(days=_UPDATE_WINDOW_DAYS)
    record = leagues.get(league, {})
    window = timedelta(days=_UPDATE_WINDOW_DAYS)
    now = datetime.now(UTC)
    next_game = record.get("next_game")
    if next_game is not None and datetime.fromisoformat(next_game) - now <= window:
        return True
    last_game = record.get("last_game")
    return last_game is not None and now - datetime.fromisoformat(last_game) <= window


class BudgetDecision(NamedTuple):
    """Outcome of the broad-run budget check."""

    allowed_leagues: tuple[str, ...]
    gameline_leagues: tuple[str, ...]
    # Props admission outcome: "ok" | "partial" | "floor_reserve" | "no_fit" | "idle"
    reason: str
    reserve: float
    per_slot: float
    spendable: float
    # Credits a later run may spend on per-game markets: half its slot. The morning's
    # early windows are floor, bought whole.
    game_credits: float


def _admit(order: list[str], run_costs: dict[str, float], allowance: float) -> list[str]:
    """The leagues of ``order`` whose run costs fit ``allowance`` in turn, greedily."""
    allowed = []
    for league in order:
        if run_costs[league] <= allowance:
            allowed.append(league)
            allowance -= run_costs[league]
    return allowed


def _starved_escape(
    unbought: list[str],
    allowed: list[str],
    league_tiers: dict[str, str],
    run_costs: dict[str, float],
    day_share: float,
) -> list[str]:
    """The first unbought live league left out whose run fits ``day_share``, if any.

    One escape per run: the next probe's live remaining header re-paces around it.
    """
    starved = [
        lg
        for lg in unbought
        if league_tiers[lg] == "live" and lg not in allowed and run_costs[lg] <= day_share
    ]
    return starved[:1]


def _reason(allowed: list[str], admit_order: list[str]) -> str:
    if len(allowed) == len(admit_order):
        return "ok"
    return "partial" if allowed else "no_fit"


def _morning_decision(
    above_floor: float,
    days_left: float,
    admit_order: list[str],
    league_tiers: dict[str, str],
    run_costs: dict[str, float],
    last_paid: dict[str, datetime],
) -> BudgetDecision:
    """The morning's props on a day's share of ``above_floor``, the stalest leagues first."""
    if above_floor <= 0:
        return BudgetDecision((), (), "floor_reserve", 0.0, 0.0, above_floor, 0.0)
    day_share = above_floor / max(days_left, 1.0)
    stalest = sorted(
        admit_order, key=lambda lg: (league_tiers[lg] != "live", last_paid.get(lg, _NEVER))
    )
    allowed = _admit(stalest, run_costs, day_share)
    return BudgetDecision(
        tuple(allowed),
        tuple(admit_order),
        _reason(allowed, admit_order),
        0.0,
        day_share,
        above_floor,
        0.0,
    )


def broad_run_allowance(
    now: datetime,
    remaining: int,
    league_tiers: dict[str, str],
    floor_per_day: float,
    league_costs: dict[str, float],
    last_paid: dict[str, datetime],
    cfg: dict,
    *,
    morning: bool = False,
) -> BudgetDecision:
    """Decide which leagues a broad confer run may fetch within budget.

    ``remaining`` is the live ``X-Requests-Remaining`` header value. The
    close-lines floor to cycle end (x ``floor_safety_factor``) is reserved
    first, the morning's early windows with it. The morning run's props take a
    day's share of what is left above it: live leagues before preseason ones,
    the longest unbought first, while each league's props fit.
    Later runs reserve whole mornings to come too, plus a small game-line
    reserve for the slate: game lines are the cheapest product, so
    ``gameline_leagues`` keeps every live and preseason league buying them down
    to the close floor, past the point props stop. The rest is split across the
    later broad slots left in the cycle, half to per-game markets and half
    handed out as props admission while each league's estimated run cost still
    fits — live leagues in ``league_priority`` order, then preseason leagues
    likewise. At most one live league per run whose props have gone unbought
    past ``STARVED_PROPS_AFTER_DAYS`` is then admitted against the whole day's
    props share instead of the single slot.
    """
    admit_order = [lg for lg in cfg["league_priority"] if league_tiers.get(lg) == "live"] + [
        lg for lg in cfg["league_priority"] if league_tiers.get(lg) == "preseason"
    ]
    if not admit_order:
        return BudgetDecision((), (), "idle", 0.0, 0.0, 0.0, 0.0)
    _, cycle_end = cycle_bounds(now, cfg["cycle_reset_day"])
    days_left = (cycle_end - now).total_seconds() / 86400
    run_costs = {lg: league_costs.get(lg, cfg["default_league_run_cost"]) for lg in admit_order}
    close_reserve = floor_per_day * days_left * cfg["floor_safety_factor"]
    gameline_leagues = tuple(admit_order) if remaining > close_reserve else ()
    if morning:
        return _morning_decision(
            remaining - close_reserve, days_left, admit_order, league_tiers, run_costs, last_paid
        )._replace(reserve=close_reserve)
    morning_reserve = sum(run_costs.values()) * days_left * cfg["floor_safety_factor"]
    gameline_reserve = (
        GAME_LINE_RUN_COST * len(admit_order) * cfg["broad_slots_per_day"] * days_left
    )
    reserve = close_reserve + morning_reserve + gameline_reserve
    spendable = remaining - reserve
    if spendable <= 0:
        return BudgetDecision((), gameline_leagues, "floor_reserve", reserve, 0.0, spendable, 0.0)
    later_slots = cfg["broad_slots_per_day"] - _MORNING_SLOTS
    per_slot = spendable / max(later_slots * days_left, 1.0)
    props_share = per_slot / 2
    allowed = _admit(admit_order, run_costs, props_share)
    stale_cutoff = now - timedelta(days=STARVED_PROPS_AFTER_DAYS)
    unbought = [lg for lg in admit_order if last_paid.get(lg, _NEVER) < stale_cutoff]
    allowed += _starved_escape(
        unbought, allowed, league_tiers, run_costs, props_share * later_slots
    )
    return BudgetDecision(
        tuple(allowed),
        gameline_leagues,
        _reason(allowed, admit_order),
        reserve,
        per_slot,
        spendable,
        per_slot / 2,
    )


def _paced_decision(
    now: datetime, remaining: int, cfg: dict, *, morning: bool = False
) -> BudgetDecision:
    """A broad run's decision on the activity snapshot and the ledger's spend rates."""
    tiers = {league: record["tier"] for league, record in (_fresh_leagues() or {}).items()}
    floor_per_day, league_costs, last_paid = estimate_costs(now, cfg)
    return broad_run_allowance(
        now, remaining, tiers, floor_per_day, league_costs, last_paid, cfg, morning=morning
    )


def backfill_allowance(now: datetime, remaining: int, cfg: dict) -> float:
    """Credits a historical backfill may spend now, out of what live polling would leave.

    The governor's spendable balance (``remaining`` less its close-lines, morning and
    game-line reserve) less the broad runs still to come: their spend per day over
    ``estimate_window_days``, padded by ``floor_safety_factor``, for the days left
    and never fewer than ``BACKFILL_PACE_FLOOR_DAYS``. Zero until the cycle's last
    ``BACKFILL_WINDOW_DAYS``, and on a stale activity snapshot or an all-idle slate,
    where the governor reports nothing spendable.
    """
    _, cycle_end = cycle_bounds(now, cfg["cycle_reset_day"])
    days_left = (cycle_end - now).total_seconds() / 86400
    if days_left > BACKFILL_WINDOW_DAYS:
        return 0.0
    spendable = _paced_decision(now, remaining, cfg).spendable
    recent = _plus_window(_read_ledger(Path(str(ODDS_USAGE_LEDGER_PATH))), now, cfg)
    broad_spend = sum(r["cost"] for r in recent if r["kind"] in ("broad", "broad_games"))
    days_held = max(days_left, BACKFILL_PACE_FLOOR_DAYS)
    pace = broad_spend / cfg["estimate_window_days"] * days_held * cfg["floor_safety_factor"]
    return max(spendable - pace, 0.0)


def game_backfill_allowance(now: datetime, remaining: int, cfg: dict) -> float:
    """Credits the early-window history may spend now: what the day's polling left unspent.

    Two shares go unspent: the game half of the later runs (one run's ``game_credits``
    for each later broad slot, less the per-game markets those runs bought over the last
    day) and the morning's props share (its day share less the morning's spend over the
    last day). The floor reserve's ``floor_safety_factor`` pad flows into the morning
    share as the cycle runs down, so once every league's props fit, the pad buys history,
    not more props. On the cycle's last day :func:`backfill_allowance` grants more when
    its leftover is larger.
    """
    later = _paced_decision(now, remaining, cfg)
    morning = _paced_decision(now, remaining, cfg, morning=True)
    day_ago = now - timedelta(days=1)
    spent: dict[str, float] = defaultdict(float)
    for ts, _, r in _read_ledger(Path(str(ODDS_USAGE_LEDGER_PATH))):
        if ts >= day_ago:
            spent[r["kind"]] += r["cost"]
    later_slots = cfg["broad_slots_per_day"] - _MORNING_SLOTS
    game_left = max(later.game_credits * later_slots - spent["broad_games"], 0.0)
    morning_left = max(morning.per_slot - spent["morning"], 0.0)
    return max(game_left + morning_left, backfill_allowance(now, remaining, cfg))
