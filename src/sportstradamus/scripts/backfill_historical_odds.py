"""Backfill real two-sided book EVs for markets whose archived ``ev`` is a
degenerate consensus-line seed.

The live odds archive stores only de-vigged ``ev`` (raw American prices are
never persisted). The NFL passing family (``passing yards``, ``attempts``,
``completions``, ``passing tds``, ``interceptions`` …) was seeded into the old
klepto archive with the median line stamped as *every* book's ``ev`` — so the
reconstructed book probability is a flat ``0.5`` coin flip and the ship gates
grade the model against a non-existent book. See
``project_passing_book_degenerate`` for the diagnosis.

This driver re-fetches real historical two-sided prices through the existing
:func:`sportstradamus.moneylines.get_props` historical path and writes them
with a game-day ``01:00`` ``observed_at`` so point-in-time training reads
prefer them over the midnight seed rows.

Validate before spending: ``--dry-run`` makes the same paid API calls but
routes the parsed result into a capturing stub (no archive write) and prints
the per-book ``ev`` spread per market. A non-zero cross-book std means real
de-vig came back; a zero std means the source is degenerate too and a backfill
will not help. For a market with no archived rows yet (the NFL combo markets),
``--dates-from Moneyline`` seeds the game-dates from an archived market,
``--props-only`` skips the sport-level game-line call those windows already
hold, and ``--key-name`` picks which ``creds/keys.json`` entry pays.

    poetry run python -m sportstradamus.scripts.backfill_historical_odds \
        --league NFL --markets "passing yards,attempts,completions" \
        --start 2023-10-29 --end 2023-10-29 --max-dates 1 --dry-run

A pull paid from the key live polling runs on takes ``--surplus-only``: it buys
only the dates the credit cycle's leftover covers
(:func:`sportstradamus.helpers.odds_budget.backfill_allowance`), and with
``--newest-first`` the history it holds is always one unbroken block ending at
``--end``. Reflect's ``odds backfill`` stage (``sportstradamus/upkeep.py``) runs it that way.
Its ``early window backfill`` stage runs :func:`backfill_early_windows`, which buys past
games' first-half and first-period markets with what the day's polling left unspent.
"""

import bisect
import datetime
import importlib.resources as pkg_resources
import itertools
import json
from operator import itemgetter
from pathlib import Path

import click
import duckdb
import numpy as np

from sportstradamus import data
from sportstradamus.books.odds_game import event_game_markets
from sportstradamus.helpers import Archive, odds_budget
from sportstradamus.helpers.config import read_keys
from sportstradamus.helpers.io import atomic_write_json
from sportstradamus.moneylines import (
    ODDS_API_SPORTS_URL,
    OddsAPIAuthError,
    get_game_markets,
    get_moneylines,
    get_props,
    get_with_retry,
    region_market_calls,
)

# Matches Archive's default DB location (resolved relative to the repo cwd). Opened read-write,
# Archive's own configuration: DuckDB refuses a read-only connection beside the Archive() a host
# process such as reflect already holds, and shares a same-configuration one.
ARCHIVE_DB = Path("archive/archive.duckdb")
# Per-date resume log: maps a job signature to its completed game-dates so a
# credit-exhausted run can be re-launched and skip what already landed.
PROGRESS_PATH = Path("archive/backfill_progress.json")

# creds/keys.json entry funding paid historical fetches; get_props takes the
# key string itself while get_moneylines takes the whole creds dict.
HISTORICAL_KEY_NAME = "odds_api_max"

# The Odds API bills a historical events list one credit and each event's odds
# call ten per market (one region a market).
HISTORICAL_EVENTS_COST = 1
HISTORICAL_MARKET_COST = 10

# Games priced beyond a date's archived count: a 49ers game has left no Moneyline rows since
# 2024 (docs/handoffs/honest-receipts.md), and an unpriced game spends past the leftover.
EXTRA_GAMES_PRICED = 1

# Historical *_alternate market keys (availability probed 2026-07-09, all
# five leagues) mapped onto the primary market's stat_map name so their rungs
# merge into the same ladder. Deliberately NOT in stat_map: live confer must
# never request them.
ALT_MARKET_KEYS = {
    "MLB": {
        "batter_home_runs_alternate": "home runs",
        "batter_hits_alternate": "hits",
        "batter_total_bases_alternate": "total bases",
        "pitcher_strikeouts_alternate": "pitcher strikeouts",
        # No book has quoted a batter-strikeouts main line since betmgm, the last
        # holdout, dropped it on 2026-06-26 -- the alt ladder is the only surviving
        # record of the market. It feeds book-CDF fitting, not the training quote.
        "batter_strikeouts_alternate": "batter strikeouts",
    },
    "NHL": {
        "player_points_alternate": "points",
        "player_assists_alternate": "assists",
        "player_shots_on_goal_alternate": "shots",
        "player_goals_alternate": "goals",
    },
    "NBA": {
        "player_points_alternate": "PTS",
        "player_rebounds_alternate": "REB",
        "player_assists_alternate": "AST",
        "player_threes_alternate": "FG3M",
        "player_points_rebounds_assists_alternate": "PRA",
        "player_points_rebounds_alternate": "PR",
        "player_points_assists_alternate": "PA",
        "player_rebounds_assists_alternate": "RA",
    },
    "WNBA": {
        "player_points_alternate": "PTS",
        "player_rebounds_alternate": "REB",
        "player_assists_alternate": "AST",
        "player_threes_alternate": "FG3M",
        "player_points_rebounds_assists_alternate": "PRA",
        "player_points_rebounds_alternate": "PR",
        "player_points_assists_alternate": "PA",
        "player_rebounds_assists_alternate": "RA",
    },
    "NFL": {
        "player_pass_yds_alternate": "passing yards",
        "player_rush_yds_alternate": "rushing yards",
        "player_reception_yds_alternate": "receiving yards",
        "player_receptions_alternate": "receptions",
    },
}

# Close-layer rows stamp game-day 23:00 UTC: after the training read (start minus
# TRAINING_LOOKBACK) of every game starting before midnight UTC, which never reads
# them; a game starting later reads them as its last board.
CLOSE_LAYER_HOUR = 23
# Feature-layer content (stamped 01:00) must predate the training read or backfilled
# lines would leak information the live pipeline never had; 12:00 UTC precedes the
# read of every game starting from 13:00 UTC, which holds every regular US start.
FEATURE_SNAPSHOT_MAX_HOUR = 12

ODDS_API_SPORT_KEYS = {
    "NFL": "americanfootball_nfl",
    "NBA": "basketball_nba",
    "WNBA": "basketball_wnba",
    "NHL": "icehockey_nhl",
    "MLB": "baseball_mlb",
}


# The Odds API's history of period markets starts here.
EARLY_WINDOW_HISTORY_START = "2023-05-03"
# 16:00 UTC is 10am Central, before every regular US start, so the snapshot holds each
# game's pregame early-window board.
EARLY_WINDOW_SNAPSHOT_HOUR = 16


class _CaptureArchive:
    """Stand-in archive for ``--dry-run``: records writes, never persists."""

    def __init__(self):
        self.book_evs = {}
        self.ladder_rungs = {}

    def merge_player_books(
        self, league, market, date, player, book_evs, lines, observed_at=None, book_quotes=None
    ):
        self.book_evs.setdefault(market, {})[(date, player)] = dict(book_evs)

    def add_ladder(self, league, market, date, entity, book, rungs, observed_at=None):
        self.ladder_rungs[market] = self.ladder_rungs.get(market, 0) + len(rungs)

    def set_team_books(self, *args, **kwargs):
        pass

    def write(self, *args, **kwargs):
        pass


def _load_keys_and_props(league, markets=None, alt_mode=None):
    """Return ``(apikey, props_subset)`` for the requested markets and alt mode."""
    apikey = read_keys()
    with open(pkg_resources.files(data) / "config" / "stat_map.json") as f:
        full = json.load(f)["Odds API"][league]
    if markets is None:
        subset = dict(full)
    else:
        want = {m.strip() for m in markets.split(",")}
        subset = {key: name for key, name in full.items() if name in want}
        missing = want - set(subset.values())
        if missing:
            raise click.ClickException(
                f"markets not in stat_map[Odds API][{league}]: {sorted(missing)}"
            )
    if alt_mode:
        alt = ALT_MARKET_KEYS.get(league)
        if not alt:
            raise click.ClickException(f"no alternate market keys defined for {league}")
        subset = dict(alt) if alt_mode == "altonly" else {**subset, **alt}
    return apikey, {league: subset}


def _game_dates(league, markets, start, end):
    """Distinct archived game-dates for ``markets`` in ``[start, end]``."""
    with duckdb.connect(str(ARCHIVE_DB)) as con:
        rows = con.execute(
            "SELECT DISTINCT game_date FROM odds "
            "WHERE league=? AND market = ANY(?) AND game_date BETWEEN ? AND ? "
            "ORDER BY game_date",
            [league, list(markets), start, end],
        ).fetchall()
    return [r[0] for r in rows]


def _games_per_date(league, dates):
    """Games on each archived game-date, from its Moneyline rows: two team entities a game."""
    with duckdb.connect(str(ARCHIVE_DB)) as con:
        rows = con.execute(
            "SELECT game_date, COUNT(DISTINCT entity) FROM odds "
            "WHERE league=? AND market='Moneyline' AND game_date = ANY(?) GROUP BY game_date",
            [league, dates],
        ).fetchall()
    # A game with one side archived still costs a whole event call.
    return {game_date: (teams + 1) // 2 for game_date, teams in rows}


def _affordable_runs(dates, league, props, paying_key):
    """Yield the leading runs of ``dates`` the credit cycle's leftover pays for.

    The leftover is :func:`odds_budget.backfill_allowance` on the paying key's live
    remaining-credits header (the sports index is free). A date is priced at one events
    call plus ``HISTORICAL_MARKET_COST`` per market for each archived game and
    ``EXTRA_GAMES_PRICED`` more, so a bought run costs less than it was priced at and
    leaves credits over. Each run is planned on the balance the one before it left, until
    the next date does not fit; a run ends there rather than buying a cheaper date behind it.
    """
    per_game = HISTORICAL_MARKET_COST * sum(len(m) for _, m in region_market_calls(league, props))
    games = _games_per_date(league, dates)
    while dates:
        quota = get_with_retry(ODDS_API_SPORTS_URL, params={"apiKey": paying_key})
        remaining = int(quota.headers["X-Requests-Remaining"])
        allowance = odds_budget.backfill_allowance(
            datetime.datetime.now(datetime.UTC), remaining, odds_budget.BUDGET_CFG
        )
        spend = list(
            itertools.accumulate(
                HISTORICAL_EVENTS_COST + per_game * (games.get(d, 0) + EXTRA_GAMES_PRICED)
                for d in dates
            )
        )
        n_affordable = bisect.bisect_right(spend, allowance)
        click.echo(
            f"surplus: {remaining} credits remaining, {allowance:.0f} spare -> {n_affordable} "
            f"date(s), priced at most {spend[n_affordable - 1] if n_affordable else 0} credits"
        )
        if not n_affordable:
            return
        yield dates[:n_affordable]
        dates = dates[n_affordable:]


def _report_dry_run(capture):
    """Print per-book ev spread so the probe shows if real de-vig returned."""
    for market, entries in capture.book_evs.items():
        spreads = [np.std(list(be.values())) for be in entries.values() if len(be) >= 2]
        if not spreads:
            click.echo(f"  {market}: no multi-book entries fetched")
            continue
        n_real = sum(s > 1e-9 for s in spreads)
        click.echo(
            f"  {market}: {len(spreads)} player-entries, "
            f"mean cross-book std={np.mean(spreads):.3f}, "
            f"{n_real}/{len(spreads)} with real de-vig spread"
        )
        sample = next(iter(entries.items()))
        click.echo(f"    sample {sample[0][1]}: {sample[1]}")
    for market, n in capture.ladder_rungs.items():
        click.echo(f"  ladder rungs {market}: {n}")


def _job_sig(
    league, props, alt_mode=None, layer="feature", game_lines_only=False, props_only=False
):
    """Stable key for the resume log: league + market set, tagged by mode.

    Alt-mode, close-layer, game-lines-only and props-only runs fetch different
    data for the same market names, so they must not share resume state with
    the plain feature job (whose historical sig format stays untouched).
    """
    sig = f"{league}|{','.join(sorted(props[league].values()))}"
    if alt_mode:
        sig += f"|{alt_mode}"
    if layer != "feature":
        sig += f"|{layer}"
    if game_lines_only:
        sig += "|gamelines"
    if props_only:
        sig += "|propsonly"
    return sig


def _logged_day(entry):
    """A resume-log entry as ``YYYY-MM-DD``.

    A ``--check-all`` run once logged its dates with a midnight time, which no archived-date
    run matched, so the same date was bought again.
    """
    return datetime.datetime.fromisoformat(entry).date().isoformat()


def _load_done(job_sig):
    """Completed game-dates (``YYYY-MM-DD``) for this job from the resume log."""
    if not PROGRESS_PATH.exists():
        return set()
    return set(map(_logged_day, json.loads(PROGRESS_PATH.read_text()).get(job_sig, [])))


def _mark_done(job_sig, iso_date):
    """Append one completed game-date to the resume log (durable per date)."""
    log = json.loads(PROGRESS_PATH.read_text()) if PROGRESS_PATH.exists() else {}
    held = map(_logged_day, log.get(job_sig, []))
    log[job_sig] = list(dict.fromkeys([*held, iso_date]))
    atomic_write_json(log, PROGRESS_PATH)


def _as_of(d, snapshot_hour):
    return datetime.datetime(d.year, d.month, d.day, snapshot_hour, tzinfo=datetime.UTC)


def _probe(apikey, props, league, sport_key, dates, snapshot_hour, layer="feature"):
    """Dry run: fetch + parse into a capturing stub, print ev spread, no write."""
    archive = _CaptureArchive()
    observed_at_hour = CLOSE_LAYER_HOUR if layer == "close" else None
    for d in dates:
        click.echo(f"  fetching {d} (as-of {_as_of(d, snapshot_hour):%Y-%m-%d %H:%MZ})")
        get_props(
            archive,
            apikey[HISTORICAL_KEY_NAME],
            props,
            date=_as_of(d, snapshot_hour),
            sport=league,
            key=sport_key,
            observed_at_hour=observed_at_hour,
        )
    click.echo("DRY RUN — per-market book-ev spread:")
    _report_dry_run(archive)


def _backfill(
    apikey,
    props,
    league,
    sport_key,
    dates,
    snapshot_hour,
    alt_mode=None,
    layer="feature",
    game_lines_only=False,
    props_only=False,
    surplus_only=False,
):
    """Fetch each date, flushing + checkpointing per date so a credit-out exit
    is safe and the same command resumes from where it stopped."""
    job_sig = _job_sig(league, props, alt_mode, layer, game_lines_only, props_only)
    done = _load_done(job_sig)
    remaining = [d for d in dates if d.isoformat() not in done]
    click.echo(f"{league}: {len(done)} done, {len(remaining)} to fetch this run")

    archive = Archive()
    observed_at_hour = CLOSE_LAYER_HOUR if layer == "close" else None
    for i, d in enumerate(remaining, 1):
        click.echo(
            f"  [{i}/{len(remaining)}] {d} (as-of {_as_of(d, snapshot_hour):%Y-%m-%d %H:%MZ})"
        )
        failed_before = odds_budget.run_summary()["failed"]
        try:
            if layer == "feature" and not props_only:
                get_moneylines(
                    archive, apikey, date=_as_of(d, snapshot_hour), sport=league, key=sport_key
                )
            if not game_lines_only:
                get_props(
                    archive,
                    apikey[HISTORICAL_KEY_NAME],
                    props,
                    date=_as_of(d, snapshot_hour),
                    sport=league,
                    key=sport_key,
                    observed_at_hour=observed_at_hour,
                )
        except OddsAPIAuthError as e:
            raise click.ClickException(
                f"STOP (401) at {d}: {e}. {len(done)} date(s) saved; partial {d} discarded. "
                "Refill credits and re-run the SAME command to resume."
            ) from e
        # The fetch logs a failed call and moves on. A leftover pull runs unattended and
        # its block must stay whole, so a date with one is left for the next cycle.
        if surplus_only and odds_budget.run_summary()["failed"] > failed_before:
            raise click.ClickException(f"{d}: an Odds API call failed; date not marked done")
        archive.write()
        _mark_done(job_sig, d.isoformat())
        done.add(d.isoformat())
    click.echo(f"backfill complete: {len(done)} date(s) total.")


@click.command()
@click.option("--league", default="NFL", help="League whose props to backfill.")
@click.option(
    "--markets",
    required=False,
    default=None,
    help="Comma-separated market names (stat_map values).",
)
@click.option("--start", required=True, help="First game-date, YYYY-MM-DD.")
@click.option("--end", required=True, help="Last game-date, YYYY-MM-DD.")
@click.option("--snapshot-hour", default=6, help="UTC hour for the as-of API snapshot.")
@click.option("--max-dates", default=0, help="Process at most N game-dates this run (0 = all).")
@click.option("--check-all", is_flag=True, help="Check all dates even if not in archive.")
@click.option("--dry-run", is_flag=True, help="Fetch + parse but do not write (prints ev spread).")
@click.option(
    "--alternates",
    "alt_mode",
    flag_value="alt",
    default=None,
    help="Also fetch *_alternate market keys (ladder rungs only).",
)
@click.option(
    "--alternates-only",
    "alt_mode",
    flag_value="altonly",
    help="Fetch ONLY *_alternate market keys (ladder rungs only).",
)
@click.option(
    "--layer",
    type=click.Choice(["feature", "close"]),
    default="feature",
    help="feature: pre-read snapshot (props observed_at 01:00; game lines at the snapshot hour). "
    "close: closing snapshot (observed_at 23:00, props only; only games starting after "
    "midnight UTC read it).",
)
@click.option(
    "--game-lines-only",
    is_flag=True,
    help="Fetch only h2h/totals/spreads, skipping the per-event prop calls. "
    "For repairing a window where game lines went unfetched but props did not.",
)
@click.option(
    "--key-name",
    default=HISTORICAL_KEY_NAME,
    show_default=True,
    help="creds/keys.json entry that funds the paid historical calls.",
)
@click.option(
    "--dates-from",
    default=None,
    help="Comma-separated archived markets whose game-dates seed the run, for markets "
    "with no archived rows yet (e.g. Moneyline).",
)
@click.option(
    "--props-only",
    is_flag=True,
    help="Skip the sport-level game-line call (h2h/totals/spreads) when the window's "
    "Moneyline/Totals rows already exist; add missing game lines later with "
    "--game-lines-only, never the plain command.",
)
@click.option(
    "--newest-first",
    is_flag=True,
    help="Walk the game-dates newest to oldest, so a pull that stops early holds one "
    "unbroken block ending at --end.",
)
@click.option(
    "--surplus-only",
    is_flag=True,
    help="Fetch only the dates the live polling key's leftover pays for, per the budget "
    "governor: nothing until its credit cycle's last day, and a date with a failed call "
    "stays unbought. Needs --props-only and that key in --key-name.",
)
def main(
    league,
    markets,
    start,
    end,
    snapshot_hour,
    max_dates,
    check_all,
    dry_run,
    alt_mode,
    layer,
    game_lines_only,
    key_name,
    dates_from,
    props_only,
    newest_first,
    surplus_only,
):
    """Re-fetch real historical book EVs for degenerate-seed markets.

    Resumable: completed game-dates are logged to ``PROGRESS_PATH`` after each
    date's write, so a run that hits the Odds API credit limit (HTTP 401) stops
    with a non-zero exit and the same invocation picks up where it left off.
    """
    if layer == "feature" and snapshot_hour > FEATURE_SNAPSHOT_MAX_HOUR:
        raise click.ClickException(
            f"feature-layer snapshots must be <= {FEATURE_SNAPSHOT_MAX_HOUR}:00 UTC "
            "(before the training read of every regular US start) — later content would "
            "leak post-read lines"
        )
    if layer == "close" and snapshot_hour <= FEATURE_SNAPSHOT_MAX_HOUR:
        raise click.ClickException(
            f"close-layer snapshots belong late in the day (hour > {FEATURE_SNAPSHOT_MAX_HOUR})"
        )
    if game_lines_only and layer != "feature":
        raise click.ClickException("--game-lines-only needs --layer feature; close is props-only")
    if game_lines_only and dry_run:
        # --dry-run reports per-book prop ev spread, which this mode never fetches;
        # letting it through would pay the full prop bill the flag exists to avoid.
        raise click.ClickException("--dry-run probes prop ev spread; nothing to probe here")
    if props_only and game_lines_only:
        raise click.ClickException("--props-only and --game-lines-only are opposites")
    if props_only and layer != "feature":
        raise click.ClickException("--layer close is already props-only")
    if dates_from and check_all:
        raise click.ClickException(
            "--dates-from seeds dates from the archive; --check-all walks the calendar"
        )
    if surplus_only and not props_only:
        raise click.ClickException(
            "--surplus-only prices the per-event prop calls only; pass --props-only"
        )
    if surplus_only and dry_run:
        raise click.ClickException(
            "--surplus-only sizes a real run; --dry-run pays for every date it probes"
        )
    if surplus_only and check_all:
        raise click.ClickException(
            "--surplus-only prices archived game-dates; --check-all walks the calendar"
        )
    apikey, props = _load_keys_and_props(league, markets, alt_mode)
    # moneylines' historical game-line path reads the odds_api_max slot by name.
    apikey[HISTORICAL_KEY_NAME] = apikey[key_name]
    sport_key = ODDS_API_SPORT_KEYS[league]
    if check_all:
        first, last = datetime.date.fromisoformat(start), datetime.date.fromisoformat(end)
        dates = [first + datetime.timedelta(days=i) for i in range((last - first).days + 1)]
    else:
        seed = [m.strip() for m in dates_from.split(",")] if dates_from else props[league].values()
        dates = _game_dates(league, seed, start, end)
    if newest_first:
        dates = dates[::-1]
    click.echo(
        f"{league}: {len(dates)} archived game-date(s) {start}..{end}, markets={list(props[league].values())}"
    )

    if dry_run:
        _probe(
            apikey, props, league, sport_key, dates[: max_dates or len(dates)], snapshot_hour, layer
        )
        return

    if max_dates or surplus_only:
        job_sig = _job_sig(league, props, alt_mode, layer, game_lines_only, props_only)
        done = _load_done(job_sig)
        dates = [d for d in dates if d.isoformat() not in done][: max_dates or None]
    runs = _affordable_runs(dates, league, props, apikey[key_name]) if surplus_only else [dates]
    for run in runs:
        _backfill(
            apikey,
            props,
            league,
            sport_key,
            run,
            snapshot_hour,
            alt_mode,
            layer,
            game_lines_only,
            props_only,
            surplus_only,
        )
    click.echo(f"credits spent this run: {odds_budget.run_summary()['cost']}")


def backfill_early_windows(key_name: str, today: datetime.date) -> None:
    """Buy past games' early-window markets, newest date first, with what polling left unspent.

    Every simulated league's archived game-dates before ``today`` back to
    ``EARLY_WINDOW_HISTORY_START`` are priced as :func:`_affordable_runs` prices a date and
    bought while :func:`odds_budget.game_backfill_allowance` covers them, stopping at the
    first that does not fit, so the history held stays one unbroken block ending
    yesterday. Each date is written and logged done on its own; a date with a failed call
    stops the pull unlogged.
    """
    paying_key = read_keys()[key_name]
    yesterday = (today - datetime.timedelta(days=1)).isoformat()
    candidates = []
    for league, sport_key in ODDS_API_SPORT_KEYS.items():
        early = event_game_markets(league)[0]
        if not early:
            continue
        done = _load_done(f"{league}|early-windows")
        dates = [
            d
            for d in _game_dates(league, ["Moneyline"], EARLY_WINDOW_HISTORY_START, yesterday)
            if d.isoformat() not in done
        ]
        games = _games_per_date(league, dates)
        per_game = HISTORICAL_MARKET_COST * len(early)
        candidates += [
            (
                d,
                league,
                sport_key,
                HISTORICAL_EVENTS_COST + per_game * (games.get(d, 0) + EXTRA_GAMES_PRICED),
            )
            for d in dates
        ]
    quota = get_with_retry(ODDS_API_SPORTS_URL, params={"apiKey": paying_key})
    allowance = odds_budget.game_backfill_allowance(
        datetime.datetime.now(datetime.UTC),
        int(quota.headers["X-Requests-Remaining"]),
        odds_budget.BUDGET_CFG,
    )
    click.echo(f"early windows: {len(candidates)} date(s) to buy, {allowance:.0f} credits spare")
    archive = Archive()
    for d, league, sport_key, price in sorted(candidates, key=itemgetter(0), reverse=True):
        if price > allowance:
            break
        failed_before = odds_budget.run_summary()["failed"]
        get_game_markets(
            archive,
            paying_key,
            0,
            sport=league,
            key=sport_key,
            date=_as_of(d, EARLY_WINDOW_SNAPSHOT_HOUR),
        )
        if odds_budget.run_summary()["failed"] > failed_before:
            raise click.ClickException(
                f"{league} {d}: an Odds API call failed; date not marked done"
            )
        archive.write()
        _mark_done(f"{league}|early-windows", d.isoformat())
        allowance -= price
        click.echo(f"  {league} {d}: bought, {allowance:.0f} credits left")


if __name__ == "__main__":
    main()
