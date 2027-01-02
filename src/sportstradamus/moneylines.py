"""Odds API ingest for game-level and player-prop markets.

Entry points: ``confer`` (``sportstradamus confer``) and ``vigil`` (``sportstradamus vigil``).
Two internal workhorses:

* :func:`get_moneylines` — fetches h2h / totals / spreads for every active
  league of interest and writes book-level EVs to the archive's
  ``Moneyline`` / ``Totals`` buckets.
* :func:`get_props` — fetches per-event player prop markets, computes a
  no-vig EV per book, and writes them to the per-market archive buckets.

Both support a historical mode (``date != today``) that routes the request
through ``the-odds-api.com``'s historical endpoints; that path spends from
the dedicated high-limit ``odds_api_max`` backfill key (the free tier has
no history), while live confer/vigil stay on ``odds_api``/``odds_api_plus``.

Credit budgeting — the usage ledger and the broad-run pacing governor —
lives in ``sportstradamus.helpers.odds_budget``. Game lines are decoupled
from props admission: they are bought for the whole live slate whenever
the close-lines floor holds, even on runs where props fit nothing.

``confer`` runs as named stages (``helpers/stages.py``): the governor, game lines and
their archive write, props and theirs, the per-game markets (:func:`get_game_markets`:
early windows, then alternates) and theirs, then the simulated-bettor ledger's slot when
one is due. The day's first run is the morning quote: the props its share buys and each
of the day's games' early window, no alternates. A failed stage does not stop the ones
after it; the job then exits 1 naming it.

``vigil`` is the cheap targeted pass. It fetches each game in
``data/runtime/upcoming_events.json`` (refreshed by every broad ``confer`` run) once,
shortly before the last ``prophecize`` run that can record it, spools the payload to
``data/runtime/close_line_captures.json``, then archives the spool. The archive lock is
held for that write alone, and a busy lock leaves the spool to a later tick. With
nothing due and nothing spooled it touches neither the network, the lock nor the
archive. Its cron schedule is in docs/OPERATIONS.md.
"""

import json
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from time import sleep
from typing import NamedTuple

import click
import numpy as np
import requests
from tqdm import tqdm

from sportstradamus.books.odds_game import (
    FULL_GAME_MARKETS,
    archive_game_quotes,
    event_game_markets,
    game_market_key,
)
from sportstradamus.helpers import (
    Archive,
    abbreviations,
    book_gate,
    get_ev,
    get_logger,
    no_vig_odds,
    odds_budget,
    remove_accents,
    stat_cv,
    stat_dist,
    stat_map,
)
from sportstradamus.helpers.archive import TRAINING_LOOKBACK
from sportstradamus.helpers.cli_options import LOG_LEVEL_OPTION
from sportstradamus.helpers.config import OWNER_ZONE, read_keys
from sportstradamus.helpers.distributions import ev_ceiling
from sportstradamus.helpers.io import (
    read_close_line_captures,
    read_league_activity,
    read_upcoming_events,
    write_close_line_captures,
    write_league_activity,
    write_upcoming_events,
)
from sportstradamus.helpers.locks import ARCHIVE_LOCK_FILE, LockTimeoutError, file_lock
from sportstradamus.helpers.plain_log import logger
from sportstradamus.helpers.scraping import REQUEST_TIMEOUT_S
from sportstradamus.helpers.stages import Stages

# `vigil` buys each game once, and the quote is worth most fresh on the last board a bettor
# can act on: production's settled props weight a sportsbook quote under 90 minutes old at
# 1.1 and an older one near 0.3. So the fetch opens shortly before the last `prophecize` run
# that can record the game and stays open until the game is this close.
CLOSING_LEAD_MIN = 5
# `prophecize`'s cron line (docs/OPERATIONS.md, couplings): this minute of each hour, the
# day's last run in this hour, Central.
SCORING_MINUTE = 20
LAST_SCORING_HOUR = 20
# A run publishes at its end, inside its 20-minute limit, and history records a game only
# from a board out five minutes before it (`entry_boards.BET_MARGIN`): a run started later
# than this before a game is not sure to record it.
SCORING_LEAD = timedelta(minutes=25)
# `vigil` ticks every ten minutes: a window opened this far ahead of a read holds one tick
# at least five minutes before it, time to fetch and archive.
CAPTURE_AHEAD = timedelta(minutes=15)

# Outlasts a broad confer's 15-105 s archive hold; prophecize and reflect hold it 17-90
# min and a confer committing a ledger slot several, so a tick behind them spools and a
# later tick archives.
CLOSE_LINES_LOCK_WAIT_S = 120

# Leagues with live odds we care about. All five tracked leagues since the
# 2026-07 MLB/NHL activation; the budget governor decides which get fetched
# on a given broad run, so an expensive slate throttles itself.
LEAGUES_OF_INTEREST = ("NBA", "NFL", "WNBA", "MLB", "NHL")

# Odds API team names pass through remove_accents (it folds "Montréal"), which also
# title-cases the letter after a digit ("49Ers"); the config's keys are folded the
# same way so both spellings meet.
_TEAM_ABBR = {
    league: {remove_accents(name): abbr for name, abbr in teams.items()}
    for league, teams in abbreviations.items()
}

_ODDS_API_BASE = "https://api.the-odds-api.com/v4"
ODDS_API_SPORTS_URL = f"{_ODDS_API_BASE}/sports/"
ODDS_API_EVENTS_URL = f"{_ODDS_API_BASE}/sports/{{sport}}/events"
ODDS_API_EVENT_ODDS_URL = f"{_ODDS_API_BASE}/sports/{{sport}}/events/{{eventId}}/odds"
ODDS_API_ODDS_URL = f"{_ODDS_API_BASE}/sports/{{sport}}/odds/"
ODDS_API_HISTORICAL_EVENTS_URL = f"{_ODDS_API_BASE}/historical/sports/{{sport}}/events"
ODDS_API_HISTORICAL_EVENT_ODDS_URL = (
    f"{_ODDS_API_BASE}/historical/sports/{{sport}}/events/{{eventId}}/odds"
)
ODDS_API_HISTORICAL_ODDS_URL = f"{_ODDS_API_BASE}/sports/{{sport}}/odds-history/"

# How many days ahead of the run date to ingest games for. Live runs sweep a
# multi-day slate; historical backfill is anchored to a single day.
_LIVE_DAY_WINDOW = 6
_HIST_DAY_WINDOW = 1

# Markets whose main line has left the `us` region entirely: the only books still
# quoting them (fliff, ballybet, betparx, hardrockbet, espnbet) sit in `us2`, so a
# us-only request archives nothing and the cell silently loses its book. Billing is
# per market per region, so routing these to a second us2 request instead of folding
# them into the us one costs exactly what a us-only request cost. NBA TOV went dark on
# 2025-10-29 and was found this way; re-probe when a market goes quiet. Markets that
# merely have *more* books in us2 stay here deliberately -- buying that depth would add
# a region to every market, and the us pool is deep enough.
US2_ONLY_MARKETS = {
    "NBA": ("player_turnovers",),
}

# Game lines (totals, spreads) are symmetric: the no-vig median price IS the
# implied value, so their EV must invert under a symmetric distribution. Pin the
# family explicitly rather than lean on get_ev's default — a 2026-03 default flip
# to "Gamma" silently inflated every archived NBA total by 1/ln(2) (Gamma at cv=1
# is exponential, mean = median/ln(2)) before it was caught. "Normal" forces
# alpha=0 and is immune to any future change of get_ev's default.
_GAME_LINE_DIST = "Normal"


class OddsAPIAuthError(RuntimeError):
    """Raised on an Odds API ``401`` — out of usage credits or a bad key.

    Both are unrecoverable for the current run, so we fail loud rather than
    silently writing an empty archive. The historical backfill catches this
    to checkpoint progress and exit cleanly for a later resume.
    """


def _active_in_scope(sport, leagues=None):
    """True if an Odds API ``/sports`` entry is active and league-of-interest.

    Shared by the budget probe and the two ``*_sports`` resolvers so the
    ``LEAGUES_OF_INTEREST`` / ``leagues`` filter logic lives in one place.
    """
    allowed = LEAGUES_OF_INTEREST if leagues is None else leagues
    return sport["title"] in allowed and sport["active"]


# Back-off before get_with_retry's single retry, in seconds.
_RETRY_DELAY_S = 1


def _get_without_key_in_error(url, params):
    """GET ``url``; a network failure re-raises with the API key masked out of its text.

    requests writes the whole request URL, query string included, into a connection
    error, and the stage runner prints a failure's text to the job log and its ping.
    """
    try:
        return requests.get(url, params=params, timeout=REQUEST_TIMEOUT_S)
    except requests.RequestException as exc:
        text, key = str(exc), params["apiKey"]
        # A test or CI stub's key is blank, and replacing "" would riddle the text with masks.
        raise type(exc)(text.replace(key, "<apiKey>") if key else text) from None


def get_with_retry(url, params):
    """GET ``url``, retrying a 429 or a network blip once. Returns the ``requests.Response``.

    The Odds API hands back 429s under bursty load, and connection drops and read
    timeouts are just as transient; a single short retry clears either in
    practice. Unretried, one read timeout cost a broad confer every league's staged
    props. A second network error raises. As the single chokepoint for all Odds API
    HTTP, every response is fed to the :mod:`odds_budget` usage ledger. A
    ``401`` (out of credits / bad key) raises :class:`OddsAPIAuthError`;
    other non-200 statuses, a second 429 included, propagate back so callers
    can decide whether to ``continue`` or bail.
    """
    try:
        res = _get_without_key_in_error(url, params)
    except (requests.ConnectionError, requests.Timeout):
        res = None
    if res is None or res.status_code == HTTPStatus.TOO_MANY_REQUESTS:
        sleep(_RETRY_DELAY_S)
        res = _get_without_key_in_error(url, params)
    # Before the 401 raise so exhausted-key responses still hit the ledger.
    odds_budget.record_response(url, params, res)
    if res.status_code == HTTPStatus.UNAUTHORIZED:
        raise OddsAPIAuthError(f"Odds API 401 at {url}: {res.text[:200]}")
    return res


def _is_opening_night(tier: str, last_game: str | None, next_game: datetime) -> bool:
    """True when a league's next game opens its season.

    A league whose feed emptied over a mid-season break comes back tiered
    preseason, exactly as one approaching opening night, so the tier alone
    cannot tell them apart: the next game must also fall more than
    ``odds_budget.OFFSEASON_GAP_DAYS`` after the last one seen. A league never seen
    with a past game is taken at its tier.
    """
    if tier != "preseason":
        return False
    if last_game is None:
        return True
    gap = next_game - datetime.fromisoformat(last_game)
    return gap > timedelta(days=odds_budget.OFFSEASON_GAP_DAYS)


def _league_activity_record(prev, commences, now):
    """Build one league's snapshot record from its feed commence times.

    ``last_game`` is the most recent commence seen slip into the past —
    rolled forward from the previous record — and is what keeps
    ``Stats.update`` running through the post-season ingest tail.
    ``opener`` is the season's first game: tracked live off the feed while
    the league is preseason after an off-season (the earliest upcoming game
    IS opening night, see :func:`_is_opening_night`), then frozen so
    ``Stats`` can adopt it as ``season_start``. Every later record carries
    it, an idle one included, until the next season's capture replaces it.
    Returns ``None`` for a league with nothing scheduled and nothing to
    remember.
    """
    past = [c for c in (prev.get("next_game"), prev.get("last_game")) if c is not None]
    past += commences
    past = [c for c in past if datetime.fromisoformat(c) <= now]
    last_game = max(past, default=None)
    days_to_next = None
    if commences:
        next_game = datetime.fromisoformat(commences[0])
        days_to_next = (next_game - now).total_seconds() / 86400
    tier = odds_budget.classify_tier(days_to_next, prev.get("tier"), odds_budget.BUDGET_CFG)
    opener = prev.get("opener")
    if tier is not None:
        record = {"tier": tier, "next_game": commences[0]}
        if _is_opening_night(tier, last_game, next_game):
            opener = commences[0]
    elif prev or last_game:
        record = {"tier": "idle"}
    else:
        return None
    if opener is not None:
        record["opener"] = opener
    if last_game is not None:
        record["last_game"] = last_game
    return record


def classify_league_activity(key, sports):
    """Tier each index-active league of interest via its free events feed.

    Fetches ``/events`` (cost 0) per league, tiers by days to the earliest
    commence time (:func:`odds_budget.classify_tier` — sticky through
    mid-season gaps), and persists the snapshot the prophecize, meditate and
    bet pickem gates read. Leagues that go idle keep an ``idle`` record
    (the last game, which is season-end memory for the ``Stats.update`` window,
    and the opener, which a mid-season break must not lose), including leagues
    the sports index no longer lists. A non-OK events response carries the
    league's previous record forward so one bad response can't silently
    black out a league.
    """
    previous = read_league_activity().get("leagues", {})
    now = datetime.now(UTC)
    leagues = {}
    for sport in sports:
        league = sport["title"]
        res = get_with_retry(ODDS_API_EVENTS_URL.format(sport=sport["key"]), params={"apiKey": key})
        if res.status_code != HTTPStatus.OK:
            if league in previous:
                leagues[league] = previous[league]
            continue
        record = _league_activity_record(
            previous.get(league, {}), sorted(e["commence_time"] for e in res.json()), now
        )
        if record is not None:
            leagues[league] = record
    for league in previous.keys() - {s["title"] for s in sports}:
        leagues[league] = _league_activity_record(previous[league], [], now)
    write_league_activity({"updated": now.isoformat(), "leagues": leagues})
    return {lg: rec["tier"] for lg, rec in leagues.items() if rec["tier"] != "idle"}


class _Admission(NamedTuple):
    props_leagues: tuple[str, ...] | None
    gameline_leagues: tuple[str, ...] | None
    skip_run: bool
    game_credits: int
    morning: bool


def _resolve_broad_run_leagues(keys, cli_log):
    """Stamp the run as the day's morning quote or a later run, then decide what it may fetch.

    The two league tuples are independent admissions: props are paced per slot, while
    game lines (3 credits/league) cover the whole live slate whenever the close-lines
    floor holds — a props ``no_fit`` run becomes a cheap gameline-only run instead of a
    full skip. ``game_credits`` caps the run's per-game markets. Both tuples are
    ``None`` for an unrestricted run (probe failure, or the governor not enforcing),
    which buys no per-game markets; ``skip_run`` is ``True`` only when enforcement is on
    and both are empty (every league idle, or the close-lines floor breached).
    """
    morning = odds_budget.morning_due(datetime.now(UTC))
    odds_budget.set_run_context("morning" if morning else "broad")
    # The sports index is a free endpoint; its quota headers feed the governor.
    res = get_with_retry(ODDS_API_SPORTS_URL, params={"apiKey": keys["odds_api_plus"]})
    if res.status_code != HTTPStatus.OK:
        cli_log.warning(
            "budget probe failed, proceeding ungoverned", extra={"status": res.status_code}
        )
        return _Admission(None, None, False, 0, morning)

    active = [s for s in res.json() if _active_in_scope(s)]
    remaining = int(res.headers["X-Requests-Remaining"])
    cfg = odds_budget.BUDGET_CFG
    tiers = classify_league_activity(keys["odds_api_plus"], active)
    now = datetime.now(UTC)
    floor_per_day, league_costs, last_paid = odds_budget.estimate_costs(now, cfg)
    decision = odds_budget.broad_run_allowance(
        now, remaining, tiers, floor_per_day, league_costs, last_paid, cfg, morning=morning
    )
    cli_log.info(
        "budget decision",
        extra={
            "enforce": cfg["enforce"],
            "tiers": tiers,
            "allowed": list(decision.allowed_leagues),
            "gameline": list(decision.gameline_leagues),
            "reason": decision.reason,
            "reserve": round(decision.reserve),
            "per_slot": round(decision.per_slot),
            "spendable": round(decision.spendable),
            "game_credits": round(decision.game_credits),
            "remaining": remaining,
            "floor_per_day": round(floor_per_day),
        },
    )
    if cfg["enforce"] and not decision.allowed_leagues and not decision.gameline_leagues:
        # Exit 0: a governor skip is success, not a healthchecks FAIL.
        cli_log.info("budget skip: nothing admitted", extra={"reason": decision.reason})
        return _Admission(None, None, True, 0, morning)
    if cfg["enforce"]:
        return _Admission(
            decision.allowed_leagues,
            decision.gameline_leagues,
            False,
            int(decision.game_credits),
            morning,
        )
    return _Admission(None, None, False, 0, morning)


@click.command()
@click.option(
    "--fixture-dir",
    "fixture_dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help=(
        "Read canned Odds API responses from this directory instead of hitting the "
        "live API. Used by the integration test suite. Skips the budget governor, "
        "game-level moneyline fetches and the ledger slot; player props are loaded from "
        "<fixture_dir>/sports.json, <fixture_dir>/events_<sport_key>.json, and "
        "<fixture_dir>/odds_<sport_key>_<event_id>.json."
    ),
)
@LOG_LEVEL_OPTION
def confer(fixture_dir: Path | None, log_level: str):
    """Fetch current odds and player props into the archive, then commit a due ledger slot."""
    cli_log = get_logger("confer")
    cli_log.setLevel(log_level)
    cli_log.info("confer invoked", extra={"fixture_dir": str(fixture_dir)})
    keys = read_keys()
    stages = Stages("confer")

    admission = _Admission(None, None, False, 0, False)
    if fixture_dir is None:
        admission = stages.run("governor", _resolve_broad_run_leagues, keys, cli_log) or admission
    props_leagues, gameline_leagues, skip_run, game_credits, morning = admission

    # A budget skip leaves the fetch stages out on purpose and exits 0; a failed governor
    # skips them through `needs`, which fails the job.
    if not skip_run:
        archive = Archive()
        if fixture_dir is None:
            stages.run(
                "game lines",
                get_moneylines,
                archive,
                keys,
                leagues=gameline_leagues,
                needs=("governor",),
            )
            # Flush now so staged game lines survive a props failure.
            stages.run("archive write", archive.write)
        # None (ungoverned or fixture mode) must run; only the governor's explicit () skips.
        if props_leagues != ():
            stages.run(
                "props",
                get_props,
                archive,
                keys["odds_api_plus"],
                stat_map["Odds API"],
                fixture_dir=fixture_dir,
                leagues=props_leagues,
                needs=("governor",),
            )
            stages.run("archive write props", archive.write)
        if morning or game_credits > 0:
            stages.run(
                "game markets",
                get_game_markets,
                archive,
                keys["odds_api_plus"],
                game_credits,
                leagues=gameline_leagues,
                morning=morning,
                needs=("governor",),
            )
            stages.run("archive write game markets", archive.write)
        cli_log.info("run usage", extra=odds_budget.run_summary())

    # A fixture run belongs to the integration suite, which must never commit a real slot.
    if fixture_dir is None:
        # Imported here: the ledger pulls in the scoring stack, which vigil never needs.
        from sportstradamus.strategies.ledger import commit_slot, due_slot

        slot = due_slot(datetime.now())
        if slot:
            stages.run(f"ledger {slot}", commit_slot, slot)
    stages.finish()


def _moneyline_sports(apikey, sport, key, historical, leagues=None):
    """Resolve ``[(odds_api_sport_key, league), ...]`` for the game-line fetch.

    Returns ``None`` to signal the caller to bail without touching the
    archive. ``sport="All"`` enumerates active leagues from the Odds API sports
    index filtered to ``LEAGUES_OF_INTEREST`` (or ``leagues`` when the budget
    governor narrows the slate); an explicit ``sport`` requires the caller to
    pass the Odds API ``key`` directly (used by the backfill script).
    """
    if sport != "All":
        if key is None:
            logger.warning("Key needed for sports other than All")
            return None
        return [(key, sport)]
    if historical:
        logger.warning("All sports only supported if date is today")
        return None
    res = get_with_retry(ODDS_API_SPORTS_URL, params={"apiKey": apikey["odds_api_plus"]})
    if res.status_code != HTTPStatus.OK:
        return None
    return [(s["key"], s["title"]) for s in res.json() if _active_in_scope(s, leagues)]


def _moneyline_request(apikey, date, historical):
    markets = ",".join(FULL_GAME_MARKETS)
    if historical:
        # Historical fetches are the backfill path — funded by the dedicated
        # high-limit key, never the live confer/vigil keys.
        return (
            ODDS_API_HISTORICAL_ODDS_URL,
            _HIST_DAY_WINDOW,
            {
                "apiKey": apikey["odds_api_max"],
                "regions": "us",
                "date": date.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "markets": markets,
            },
        )
    return (
        ODDS_API_ODDS_URL,
        _LIVE_DAY_WINDOW,
        {
            "apiKey": apikey["odds_api_plus"],
            "regions": "us",
            "markets": markets,
        },
    )


def _parse_market_books(game):
    """Parse one game's bookmakers into per-book no-vig EV dicts.

    Returns ``(moneyline_home, moneyline_away, totals, spread_home,
    spread_away)``, each keyed by book; the caller blends ``totals`` with the
    spreads into the archive's ``Totals`` bucket.
    """
    moneyline_home, moneyline_away = {}, {}
    totals = {}
    spread_home, spread_away = {}, {}
    for book in game["bookmakers"]:
        for market in book["markets"]:
            if market["key"] == "h2h":
                odds = no_vig_odds(market["outcomes"][0]["price"], market["outcomes"][1]["price"])
                if market["outcomes"][0]["name"] == game["home_team"]:
                    moneyline_home[book["key"]] = odds[0]
                    moneyline_away[book["key"]] = odds[1]
                else:
                    moneyline_home[book["key"]] = odds[1]
                    moneyline_away[book["key"]] = odds[0]
            elif market["key"] == "totals":
                outcomes = sorted(market["outcomes"], key=itemgetter("name"))
                odds = no_vig_odds(outcomes[0]["price"], outcomes[1]["price"])
                totals[book["key"]] = get_ev(outcomes[1]["point"], odds[1], dist=_GAME_LINE_DIST)
            elif market["key"] == "spreads" and market["outcomes"][0].get("point"):
                outcomes = sorted(market["outcomes"], key=itemgetter("point"))
                odds = no_vig_odds(outcomes[0]["price"], outcomes[1]["price"])
                spread = get_ev(outcomes[1]["point"], odds[1], dist=_GAME_LINE_DIST)
                if outcomes[0]["name"] == game["home_team"]:
                    spread_home[book["key"]] = spread
                    spread_away[book["key"]] = -spread
                else:
                    spread_home[book["key"]] = -spread
                    spread_away[book["key"]] = spread
    return moneyline_home, moneyline_away, totals, spread_home, spread_away


def _window_end(start: datetime, days: int) -> datetime:
    """The instant ``days`` whole days after ``start``, in UTC.

    Two datetimes in one zoneinfo zone add and compare by wall clock, which is an hour off
    across a clock change; against a UTC datetime they compare as instants.
    """
    return start.astimezone(UTC) + timedelta(days=days)


def _store_game_moneylines(archive, game, league, date, day_delta, observed_at):
    """Resolve one game's date + teams and write its moneyline/totals books."""
    game_date = datetime.fromisoformat(game["commence_time"]).astimezone(OWNER_ZONE)
    if game_date > _window_end(date, day_delta):
        return
    game_date = game_date.strftime("%Y-%m-%d")

    home_team = _TEAM_ABBR[league].get(remove_accents(game["home_team"]))
    away_team = _TEAM_ABBR[league].get(remove_accents(game["away_team"]))
    if home_team is None or away_team is None:
        return

    archive_game_quotes(archive, game, league, game_date, home_team, away_team, observed_at)
    moneyline_home, moneyline_away, totals, spread_home, spread_away = _parse_market_books(game)
    archive.set_team_books(league, "Moneyline", game_date, away_team, moneyline_away, observed_at)
    archive.set_team_books(league, "Moneyline", game_date, home_team, moneyline_home, observed_at)
    archive.set_team_books(
        league,
        "Totals",
        game_date,
        away_team,
        {k: (v + spread_away.get(k, 0)) / 2 for k, v in totals.items()},
        observed_at,
    )
    archive.set_team_books(
        league,
        "Totals",
        game_date,
        home_team,
        {k: (v + spread_home.get(k, 0)) / 2 for k, v in totals.items()},
        observed_at,
    )


def get_moneylines(
    archive,
    apikey,
    date=None,
    sport="All",
    key=None,
    leagues=None,
):
    """Fetch h2h / totals / spreads into archive's Moneyline & Totals buckets.

    When ``sport="All"`` (the ``confer`` default), enumerates active leagues
    from the Odds API sports index and filters to ``LEAGUES_OF_INTEREST`` —
    or to ``leagues`` when the broad-run budget governor passes an allowance.
    When called with an explicit ``sport`` + ``key`` the caller supplies
    the Odds API sport key directly (used by ``scripts/backfill_historical_odds.py``);
    rows fetched for a historical ``date`` are stamped with that as-of time, not
    with the time of the run. ``date`` defaults to the time of the call.
    """
    date = date or datetime.now(OWNER_ZONE)
    historical = date.date() != datetime.now(OWNER_ZONE).date()
    # A historical snapshot keeps its own as-of time, not the day the backfill ran, so the
    # training cutoff reads it as the pre-game quote it is.
    observed_at = date.astimezone(UTC).replace(tzinfo=None) if historical else None
    sports = _moneyline_sports(apikey, sport, key, historical, leagues)
    if sports is None:
        return archive

    url_template, day_delta, params = _moneyline_request(apikey, date, historical)
    for sport_key, league in sports:
        res = get_with_retry(url_template.format(sport=sport_key), params=params)
        if res.status_code != HTTPStatus.OK:
            logger.warning(f"moneylines: {league} ({sport_key}) returned status {res.status_code}")
            continue
        games = res.json()["data"] if historical else res.json()
        for game in tqdm(games, desc=f"Getting {league} Game Data", unit="game"):
            _store_game_moneylines(archive, game, league, date, day_delta, observed_at)

    return archive


def _props_sports(apikey, sport, key, historical, leagues=None):
    """Resolve ``[(odds_api_sport_key, league), ...]`` for the prop fetch.

    Returns ``None`` to signal the caller to bail without touching the archive.
    ``sport="All"`` enumerates active leagues from the Odds API sports index
    filtered to ``LEAGUES_OF_INTEREST`` (or ``leagues`` when the budget governor
    narrows the slate); an explicit ``sport`` requires the caller to pass the
    Odds API ``key`` directly.
    """
    if sport != "All":
        if key is None:
            logger.warning("Key needed for sports other than All")
            return None
        return [(key, sport)]
    if historical:
        logger.warning("All sports only supported if date is today")
        return None
    res = get_with_retry(ODDS_API_SPORTS_URL, params={"apiKey": apikey})
    if res.status_code != HTTPStatus.OK:
        return None
    return [(s["key"], s["title"]) for s in res.json() if _active_in_scope(s, leagues)]


class _PropsRequest(NamedTuple):
    event_url_template: str
    odds_url_template: str
    day_delta: int
    params: dict
    historical: bool


def _props_request(apikey, date, historical):
    if historical:
        return _PropsRequest(
            ODDS_API_HISTORICAL_EVENTS_URL,
            ODDS_API_HISTORICAL_EVENT_ODDS_URL,
            _HIST_DAY_WINDOW,
            {"apiKey": apikey, "date": date.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")},
            historical,
        )
    return _PropsRequest(
        ODDS_API_EVENTS_URL,
        ODDS_API_EVENT_ODDS_URL,
        _LIVE_DAY_WINDOW,
        {"apiKey": apikey},
        historical,
    )


def region_market_calls(league, props, *, extra=()):
    """Split one league's market list into the ``(region, markets)`` calls to make.

    Every market lands in exactly one region, so the ``markets x regions`` bill matches
    a single us-only request while :data:`US2_ONLY_MARKETS` still get archived.
    """
    markets = list(props[league])
    if league == "MLB":
        markets += ["totals_1st_1_innings", "spreads_1st_1_innings"]
    markets = list(dict.fromkeys([*markets, *extra]))
    us2 = US2_ONLY_MARKETS.get(league, ())
    return (
        ("us", [m for m in markets if m not in us2]),
        ("us2", [m for m in markets if m in us2]),
    )


def _fetch_event_odds(req, sport, event_id, region_markets):
    """One event's odds, one request per region, merged into a single payload.

    Returns ``False`` when the endpoint 404s (a broad run aborts; vigil skips the
    event), ``None`` when no region returned anything usable, else the payload with
    every region's bookmakers concatenated. The regions carry disjoint market lists, so
    no book can contribute the same market twice.
    """
    merged, bookmakers = None, []
    for region, markets in region_markets:
        if not markets:
            continue
        res = get_with_retry(
            req.odds_url_template.format(sport=sport, eventId=event_id),
            params={**req.params, "markets": ",".join(markets), "regions": region},
        )
        if res.status_code != HTTPStatus.OK:
            logger.warning(f"props: {sport} {event_id} {region} returned status {res.status_code}")
            if res.status_code == HTTPStatus.NOT_FOUND:
                return False
            continue
        payload = res.json()["data"] if req.historical else res.json()
        merged = merged or payload
        bookmakers.extend(payload.get("bookmakers", []))
    if merged is None:
        return None
    merged["bookmakers"] = bookmakers
    return merged


def _event_slate(sports, props, date, req):
    """Every admitted league's events inside the request's day window, with their prop calls."""
    slate = []
    for sport, league in sports:
        params = {**req.params, "markets": ",".join(props[league])}
        events = get_with_retry(req.event_url_template.format(sport=sport), params=params)
        if events.status_code != HTTPStatus.OK:
            logger.warning(f"props: {league} events feed returned status {events.status_code}")
            continue
        for event in events.json()["data"] if req.historical else events.json():
            game_date = datetime.fromisoformat(event["commence_time"]).astimezone(OWNER_ZONE)
            if game_date <= _window_end(date, req.day_delta):
                slate.append((sport, league, event, game_date, region_market_calls(league, props)))
    return slate


def _record_upcoming_event(ledger, sport, event, league):
    """Refresh an event's entry in the upcoming-events ledger vigil reads."""
    ledger[(sport, event["id"])] = {
        "sport_key": sport,
        "event_id": event["id"],
        "league": league,
        "commence_time": event["commence_time"],
    }


def get_props(
    archive,
    apikey,
    props,
    date=None,
    sport="All",
    key=None,
    fixture_dir: Path | None = None,
    observed_at_hour=None,
    leagues=None,
):
    """Fetch per-event player-prop markets and store book-level EVs.

    ``observed_at_hour`` overrides the historical snapshot stamp (default
    game-day 01:00): close-layer backfills stamp 23:00 (:func:`historical_observed_at`
    says which training reads take it). ``leagues`` narrows the ``sport="All"`` slate
    (the broad-run budget governor passes its allowance). ``date`` defaults to the time
    of the call.
    """
    date = date or datetime.now(OWNER_ZONE)
    historical = date.date() != datetime.now(OWNER_ZONE).date()

    if fixture_dir is not None:
        return _get_props_from_fixtures(archive, props, Path(fixture_dir), date)

    sports = _props_sports(apikey, sport, key, historical, leagues)
    if sports is None:
        return archive

    req = _props_request(apikey, date, historical)
    ledger = {(e["sport_key"], e["event_id"]): e for e in read_upcoming_events()}
    slate = _event_slate(sports, props, date, req)
    for sport_key, league, event, game_date, region_markets in slate:
        payload = _fetch_event_odds(req, sport_key, event["id"], region_markets)
        if payload is False:
            return archive
        if payload is None:
            continue

        observed_at = historical_observed_at(req.historical, game_date, observed_at_hour)
        archive_event_props(
            archive,
            payload,
            league,
            props,
            game_date.strftime("%Y-%m-%d"),
            observed_at,
        )
        if not req.historical:
            _record_upcoming_event(ledger, sport_key, event, league)

    if not historical:
        write_upcoming_events(_prune_upcoming_events(list(ledger.values())))

    return archive


def _game_slate(sports, req, as_of, today_only):
    """``(start, sport_key, league, event)`` for each game after ``as_of``, soonest first."""
    horizon = _window_end(datetime.now(UTC), req.day_delta)
    slate = []
    for sport_key, league in sports:
        events = get_with_retry(req.event_url_template.format(sport=sport_key), params=req.params)
        if events.status_code != HTTPStatus.OK:
            logger.warning(f"game markets: {league} events feed returned {events.status_code}")
            continue
        for event in events.json()["data"] if req.historical else events.json():
            start = datetime.fromisoformat(event["commence_time"]).astimezone(OWNER_ZONE)
            same_day = start.date() == as_of.astimezone(OWNER_ZONE).date()
            if as_of.astimezone(UTC) < start <= horizon and (same_day or not today_only):
                slate.append((start, sport_key, league, event))
    return sorted(slate, key=itemgetter(0))


def _pick_game_markets(slate, credits, early_only):
    """Each slate game's markets to buy: every early window, then alternates, soonest first.

    Capped at ``credits`` markets unless ``early_only``, which buys every early window.
    """
    picks: dict[int, list[str]] = {}
    for tier in (0,) if early_only else (0, 1):
        for i, (_, _, league, _) in enumerate(slate):
            markets = event_game_markets(league)[tier]
            if markets and (early_only or len(markets) <= credits):
                picks.setdefault(i, []).extend(markets)
                credits -= len(markets)
    return picks


def get_game_markets(
    archive, apikey, credits, *, leagues=None, sport="All", key=None, morning=False, date=None
):
    """Buy each upcoming game's per-event markets: its early window, then its alternates.

    ``leagues``, ``sport`` and ``key`` pick the slate as in :func:`get_props`. Games are
    covered soonest first, every early window on the slate before any alternate, while
    their market count (one credit a market, charged whether or not a book has posted it
    yet) fits ``credits``. The morning run buys every early window of today's games and
    nothing more, whatever ``credits`` says: they are floor. A historical ``date`` (an
    aware as-of time) does the same for that day's games still to start, stamped at the
    snapshot: the caller prices a date whole. Each call is ledgered under its own
    game-market run kind.
    """
    historical = date is not None
    sports = _props_sports(apikey, sport, key, historical, leagues)
    if sports is None:
        return archive
    as_of = date or datetime.now(OWNER_ZONE)
    req = _props_request(apikey, as_of, historical)
    observed_at = as_of.astimezone(UTC).replace(tzinfo=None) if historical else None
    kind = "backfill_games" if historical else "morning_games" if morning else "broad_games"
    early_only = morning or historical
    with odds_budget.buying(kind):
        slate = _game_slate(sports, req, as_of, today_only=early_only)
        for i, markets in _pick_game_markets(slate, credits, early_only).items():
            start, sport_key, league, event = slate[i]
            payload = _fetch_event_odds(req, sport_key, event["id"], (("us", markets),))
            if payload is False:
                return archive
            if payload:
                day = start.strftime("%Y-%m-%d")
                archive_event_props(archive, payload, league, {}, day, observed_at)
    return archive


def historical_observed_at(historical, game_date, hour=None):
    """Snapshot stamp for backfilled rows, or ``None`` for live runs.

    Live writes default to the current UTC time. Backfilled rows stamp game-day
    01:00 so they beat the migrated midnight (``00:00``) rows on recency
    while staying before the training read (start minus ``TRAINING_LOOKBACK``)
    of every game that starts after 02:00 UTC. ``hour`` overrides that for
    close-layer backfills (23:00), which land after the read of every game
    starting before midnight UTC; a later game's read takes them.
    """
    if not historical:
        return None
    return datetime(game_date.year, game_date.month, game_date.day, hour or 1, 0, 0)


_PROP_SIDE_RENAME = {"Yes": "Over", "No": "Under"}


def _resolve_prop_lines(lines):
    """Normalize one player's raw option rows to the one or two lines we price.

    Defaults a missing point to 0.5, renames ``Yes``/``No`` to ``Over``/
    ``Under``, collapses a multi-point quote to the line whose price is closest
    to even, keeps the last row of each side (as :func:`_devig_ladder` does, so
    the stored quote is the same fetch's ladder rung), and flips a lone ``Under``
    to an ``Over`` with the inverted price. Keying by side matters: a book that
    lists one side twice would otherwise be priced as a pair, and
    ``no_vig_odds(p, p)`` is exactly 0.5 whatever the price.
    """
    lines = list(lines)
    for line in lines:
        line.setdefault("point", 0.5)
        line["name"] = _PROP_SIDE_RENAME.get(line["name"], line["name"])

    if len({line["point"] for line in lines}) > 1:
        trueline = min(lines, key=lambda line: (abs(line["price"] - 2), line["name"]))["point"]
        lines = [line for line in lines if line["point"] == trueline]
    by_side = {line["name"]: line for line in lines}
    lines = [by_side[side] for side in ("Over", "Under") if side in by_side]
    if len(lines) == 1 and lines[0]["name"] == "Under":
        lines[0]["name"] = "Over"
        under = lines[0]["price"]
        lines[0]["price"] = under / (under - 1)
    return lines


def _devig_ladder(rows):
    """De-vig every offered point in one ``(player, book)`` quote.

    Returns ``[(line, p_over), ...]`` across all alt-line rungs — the full ladder
    the consensus collapse discards. A lone ``Under`` is flipped to an ``Over``
    price (matching :func:`_resolve_prop_lines`); a lone ``Over`` de-vigs one-sided.
    Rungs keep first-appearance order.
    """
    by_point: dict[float, dict[str, float]] = {}
    for row in rows:
        name = _PROP_SIDE_RENAME.get(row["name"], row["name"])
        by_point.setdefault(row.get("point", 0.5), {})[name] = row["price"]
    rungs = []
    for point, sides in by_point.items():
        over, under = sides.get("Over"), sides.get("Under")
        if over is None and under is None:
            continue
        if over is None:
            over, under = under / (under - 1), None
        rungs.append((point, no_vig_odds(over, under)[0]))
    return rungs


def _event_player_props(book, market, league, props, odds):
    """Accumulate one book's player-prop market into ``odds`` (mutated).

    ``*_alternate`` market keys (requested only by close-layer backfills; they
    map onto the same market name as their primary key) contribute their rungs
    to the ladder and nothing else — pricing an alt rung as the book's EV would
    corrupt the consensus.
    """
    market_name = props[league].get(market["key"])
    is_alternate = market["key"].endswith("_alternate")
    odds.setdefault(market_name, {})

    outcomes = [
        o for o in market["outcomes"] if "description" in o and "name" in o and o["price"] > 1
    ]
    outcomes = sorted(outcomes, key=itemgetter("description", "name"))

    for description, quoted in groupby(outcomes, itemgetter("description")):
        player = remove_accents(description).replace(" Total", "")
        entry = odds[market_name].setdefault(
            player, {"EV": {}, "Lines": [], "Ladder": {}, "Quotes": {}}
        )
        quotes = list(quoted)
        rungs = _devig_ladder(quotes)
        if rungs:
            entry["Ladder"].setdefault(book["key"], []).extend(rungs)
        if is_alternate:
            continue
        lines = _resolve_prop_lines(quotes)
        line = lines[0].get("point", 0.5)
        entry["Lines"].append(line)
        price = no_vig_odds(*[x["price"] for x in lines])
        dist = stat_dist.get(league, {}).get(market_name, "SkewNormal")
        gate = book_gate(league, market_name, dist)
        ev = get_ev(line, price[1], stat_cv[league].get(market_name, 1), dist=dist, gate=gate)
        # get_ev returns its ceiling (ev_ceiling) when no mean up to it reproduces the
        # price, so the value is a bound, not a mean — persisting it is how every 2026-06+
        # NFL tds row went bad. A gate refuted by a sharp quote is one cause (population zi
        # 0.78 vs quoted-star unders ~0.42); an ungated family too tight for an extreme
        # price is another, and both poison training identically. Store a NULL ev with the
        # shape-free quote instead; the consensus reader None-skips the book. The DFS path
        # (add_dfs) keeps its pinned clamp semantics — guarded downstream.
        clamped = ev >= ev_ceiling(line)
        entry["EV"][book["key"]] = None if clamped else ev
        entry["Quotes"][book["key"]] = (line, price[1])


def _event_totals_book(market, book, totals):
    """Accumulate one book's totals sub-market into ``totals`` (mutated)."""
    spread_name = " ".join(market["key"].split("_")[1:])
    outcomes = sorted(market["outcomes"], key=itemgetter("name"))
    sub_odds = no_vig_odds(outcomes[0]["price"], outcomes[1]["price"])
    totals.setdefault(spread_name, {})
    totals[spread_name][book["key"]] = get_ev(
        outcomes[1]["point"], sub_odds[1], dist=_GAME_LINE_DIST
    )


def _event_spread_book(market, book, game, spread_home, spread_away):
    """Accumulate one book's spread sub-market into the spread dicts (mutated)."""
    spread_name = " ".join(market["key"].split("_")[1:])
    outcomes = sorted(market["outcomes"], key=itemgetter("point"))
    sub_odds = no_vig_odds(outcomes[0]["price"], outcomes[1]["price"])
    spread = get_ev(outcomes[1]["point"], sub_odds[1], dist=_GAME_LINE_DIST)
    spread_home.setdefault(spread_name, {})
    spread_away.setdefault(spread_name, {})
    if outcomes[0]["name"] == game["home_team"]:
        spread_home[spread_name][book["key"]] = spread
        spread_away[spread_name][book["key"]] = -spread
    else:
        spread_home[spread_name][book["key"]] = -spread
        spread_away[spread_name][book["key"]] = spread


def _write_event_game_markets(
    archive, game, league, game_date, totals, spread_home, spread_away, observed_at=None
):
    """Write game ladders and the legacy implied team-total buckets."""
    home_team = _TEAM_ABBR[league].get(remove_accents(game["home_team"]))
    away_team = _TEAM_ABBR[league].get(remove_accents(game["away_team"]))
    if home_team is None or away_team is None:
        return
    archive_game_quotes(archive, game, league, game_date, home_team, away_team, observed_at)
    for market in totals:
        # spread_home/away are keyed by spread-name; totals is keyed by book.
        # The .get(k, 0) always falls through to 0, so the written value is
        # simply total / 2. Intentional: preserve the archived behavior.
        archive.set_team_books(
            league,
            market,
            game_date,
            home_team,
            {k: (v + spread_home.get(k, 0)) / 2 for k, v in totals[market].items()},
            observed_at,
        )
        archive.set_team_books(
            league,
            market,
            game_date,
            away_team,
            {k: (v + spread_away.get(k, 0)) / 2 for k, v in totals[market].items()},
            observed_at,
        )


def archive_event_props(archive, game, league, props, game_date, observed_at=None):
    """Parse one Odds API event response and write its odds into ``archive``.

    Splits markets into player props (per-player EV and consensus lines),
    totals (game-total team buckets), and spreads (used to fold home/away
    team-total adjustments back into the totals write). ``observed_at`` stamps every
    row written, team totals included; ``None`` lets the archive stamp the current time.
    """
    odds = {}
    totals = {}
    spread_home = {}
    spread_away = {}

    for book in game["bookmakers"]:
        for market in book["markets"]:
            key = market["key"]
            if key == "totals_1st_1_innings":
                _event_totals_book(market, book, totals)
            elif key == "spreads_1st_1_innings":
                _event_spread_book(market, book, game, spread_home, spread_away)
            elif game_market_key(key) is None:
                _event_player_props(book, market, league, props, odds)

    for market in odds:
        for player, entry in odds[market].items():
            if entry["EV"]:
                line = np.median(entry["Lines"])
                archive.merge_player_books(
                    league,
                    market,
                    game_date,
                    player,
                    entry["EV"],
                    [line],
                    observed_at=observed_at,
                    book_quotes=entry["Quotes"],
                )
            for book, rungs in entry["Ladder"].items():
                archive.add_ladder(
                    league, market, game_date, player, book, rungs, observed_at=observed_at
                )

    _write_event_game_markets(
        archive, game, league, game_date, totals, spread_home, spread_away, observed_at
    )


def _get_props_from_fixtures(archive, props, fixture_dir: Path, date):
    """Replay canned Odds API responses from ``fixture_dir`` into ``archive``.

    Mirrors the live ``get_props`` flow but swaps the three HTTP touchpoints
    (sports index, per-sport events, per-event odds) for JSON files on disk.
    The downstream pipeline — archive writes, ledger updates, prop parsing
    via :func:`archive_event_props` — is path-identical to a live run so
    the integration test exercises the same code paths.

    Expected fixture layout::

        <fixture_dir>/sports.json
        <fixture_dir>/events_<sport_key>.json
        <fixture_dir>/odds_<sport_key>_<event_id>.json

    ``sports.json`` filters which sport keys are processed; only entries
    whose ``title`` is in :data:`LEAGUES_OF_INTEREST` and whose ``active``
    flag is true are considered.
    """
    sports_path = fixture_dir / "sports.json"
    with sports_path.open() as infile:
        sports_payload = json.load(infile)
    sports = [
        (s["key"], s["title"])
        for s in sports_payload
        if s["title"] in LEAGUES_OF_INTEREST and s["active"]
    ]

    ledger = {(e["sport_key"], e["event_id"]): e for e in read_upcoming_events()}

    for sport, league in sports:
        events_path = fixture_dir / f"events_{sport}.json"
        if not events_path.is_file():
            continue
        with events_path.open() as infile:
            events = json.load(infile)

        for event in events:
            game_date = datetime.fromisoformat(event["commence_time"]).astimezone(OWNER_ZONE)
            if game_date > _window_end(date, _LIVE_DAY_WINDOW):
                continue
            game_date_str = game_date.strftime("%Y-%m-%d")

            odds_path = fixture_dir / f"odds_{sport}_{event['id']}.json"
            if not odds_path.is_file():
                continue
            with odds_path.open() as infile:
                game = json.load(infile)

            archive_event_props(archive, game, league, props, game_date_str)
            _record_upcoming_event(ledger, sport, event, league)

    write_upcoming_events(_prune_upcoming_events(list(ledger.values())))
    return archive


def _prune_upcoming_events(events):
    """Drop events whose commence_time is in the past (UTC)."""
    now = datetime.now(UTC)
    return [e for e in events if datetime.fromisoformat(e["commence_time"]) > now]


@click.command()
@LOG_LEVEL_OPTION
def vigil(log_level: str):
    """Capture each game's lines ahead of its last scoring run, then archive the capture spool.

    Fetches each game in data/runtime/upcoming_events.json that is due its capture
    into data/runtime/close_line_captures.json, then archives that spool once the
    archive lock frees, else leaves it to a later run. Exits without touching API, lock or
    archive when nothing is due or spooled.
    """
    cli_log = get_logger("vigil")
    cli_log.setLevel(log_level)
    keys = read_keys()
    # The usage ledger's stored kind for this pass, kept from before the job was renamed.
    odds_budget.set_run_context("close_lines")
    _close_lines_pass(keys, stat_map["Odds API"])
    cli_log.info("run usage", extra=odds_budget.run_summary())


def _capture_from(commence: datetime) -> datetime:
    """When a game's capture opens: ``CAPTURE_AHEAD`` of the first read that should see it.

    Two reads want the capture: the last scoring run that can record the game, and the
    game's training row, which reads ``TRAINING_LOOKBACK`` before the start so that it
    prices as that board did.
    """
    latest_start = (commence - SCORING_LEAD).astimezone(OWNER_ZONE)
    run = latest_start.replace(minute=SCORING_MINUTE, second=0, microsecond=0)
    if run > latest_start:
        run -= timedelta(hours=1)
    if run.hour > LAST_SCORING_HOUR:
        run = run.replace(hour=LAST_SCORING_HOUR)
    return min(run, commence - TRAINING_LOOKBACK) - CAPTURE_AHEAD


def _close_lines_pass(keys, props):
    """Fetch the games due their capture, then archive the capture spool.

    An event in ``upcoming_events.json`` is fetched once (on ``odds_api_plus``, falling
    back once to the ``odds_api`` margin key) from :func:`_capture_from` until
    ``CLOSING_LEAD_MIN`` minutes before it starts, and spooled with its fetch time; a
    failed fetch stays due for the next tick. Only the archive write waits on the lock. A
    tick with nothing due and nothing spooled makes no API call, takes no lock and writes
    no file.
    """
    captures = read_close_line_captures()
    captured = {(c["sport_key"], c["event_id"]) for c in captures}
    now = datetime.now(UTC)
    due = []
    for e in _prune_upcoming_events(read_upcoming_events()):
        commence = datetime.fromisoformat(e["commence_time"])
        fresh = (e["sport_key"], e["event_id"]) not in captured
        open_until = commence - timedelta(minutes=CLOSING_LEAD_MIN)
        if fresh and _capture_from(commence) <= now <= open_until:
            due.append(e)
    if due:
        logger.info(f"vigil: {len(due)} event(s) due")
    req = _props_request(keys["odds_api_plus"], now, historical=False)
    for e in due:
        # No alternate ladders: this pass runs outside the budget governor, so it buys the least.
        early, _ = event_game_markets(e["league"])
        region_markets = region_market_calls(e["league"], props, extra=(*FULL_GAME_MARKETS, *early))
        try:
            game = _fetch_event_odds(req, e["sport_key"], e["event_id"], region_markets)
        except OddsAPIAuthError:
            # One fallback per run: later events reuse the margin key, whose 401 propagates.
            if req.params["apiKey"] == keys["odds_api"]:
                raise
            logger.warning("vigil: plus key exhausted, falling back to margin key")
            req = req._replace(params={**req.params, "apiKey": keys["odds_api"]})
            game = _fetch_event_odds(req, e["sport_key"], e["event_id"], region_markets)
        # False (a 404) or None (nothing usable) leaves the event due for the next tick.
        if game:
            observed_at = datetime.now(UTC).replace(tzinfo=None).isoformat()
            captures.append({**e, "observed_at": observed_at, "game": game})
            # Per event, so a later raise cannot lose a fetch already paid for.
            write_close_line_captures(captures)
    if any(c["game"] for c in captures):
        _ingest_close_line_captures(captures, props)


def _ingest_close_line_captures(captures, props):
    """Archive the spooled captures that still hold a payload, under the archive lock.

    A lock busy past ``CLOSE_LINES_LOCK_WAIT_S`` leaves the spool for a later tick; any
    other failure raises with the spool intact. A capture archives at its fetch time and
    under its game's Chicago date however late it lands, then stays spooled without its
    payload (so it is never refetched) until its game starts.
    """
    pending = [c for c in captures if c["game"]]
    try:
        with file_lock(
            ARCHIVE_LOCK_FILE,
            timeout_s=CLOSE_LINES_LOCK_WAIT_S,
            label="vigil",
            contention_hint="A later tick archives the spool.",
        ):
            archive = Archive()
            for c in pending:
                game_date = (
                    datetime.fromisoformat(c["commence_time"])
                    .astimezone(OWNER_ZONE)
                    .strftime("%Y-%m-%d")
                )
                observed_at = datetime.fromisoformat(c["observed_at"])
                archive_event_props(archive, c["game"], c["league"], props, game_date, observed_at)
            archive.write()
    except LockTimeoutError as exc:
        logger.info(f"vigil: {len(pending)} capture(s) spooled; {exc}")
        return
    write_close_line_captures([{**c, "game": None} for c in _prune_upcoming_events(captures)])
    logger.info(f"vigil: archived {len(pending)} capture(s)")


if __name__ == "__main__":
    confer()
