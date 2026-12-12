"""What a run reads to simulate NBA games, and the weekly fit that writes it.

``load`` joins the play-by-play store's box (``usage``, brought up nightly by the fetch it
shares with ``stats.pair_links``) with the table ``refit`` writes each week: the league
tables, the league's rates, the fitted half-lives and priors, the home edge, the share of
games a listed player goes on to play, and the weight on the book's team totals.
"""

import json
from dataclasses import replace
from time import perf_counter

import click
import numpy as np
import pandas as pd

from sportstradamus.helpers import Archive, remove_accents
from sportstradamus.helpers.io import LEAGUES_DIR, read_parquet_safe
from sportstradamus.simulation import anchor, roster, weekly
from sportstradamus.simulation.basketball import fit, usage
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.history import (
    RECENT_GAMES,
    TIERS,
    History,
    baselines,
    games_of,
    load_history,
    past_roster,
)
from sportstradamus.simulation.basketball.inputs import League, build_inputs
from sportstradamus.simulation.basketball.plays import PTS, RULES
from sportstradamus.simulation.basketball.pregame import FORM_START, USAGE_START
from sportstradamus.simulation.basketball.priors import fit_pulls, fitted_settings
from sportstradamus.simulation.basketball.tables import compile_tables
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.inputs import TEAM_TOTALS, Game, book_totals, listed_statuses
from sportstradamus.simulation.run import strength_fits
from sportstradamus.stats.base import Stats
from sportstradamus.stats.game_starts import game_starts
from sportstradamus.stats.nba import TEAM_ABBR_FIXUPS

LEAGUE = "NBA"
TABLE_PATH = LEAGUES_DIR / "nba" / "sim_tables.json"
# The table's shape; bumped when new code needs a refit before it reads one as meant.
TABLE_LAYOUT = 5
# What ``fit_pulls`` reads for the pregame draws: kept among the play tables the engine
# compiles, not among the league's rates.
DRAWN_TABLES = ("minutes_spread", "minutes_stretch", "minutes_cover", "pace_sd")
# Years of games the half-lives, priors, spreads and home edge are read off.
FIT_YEARS = 2
# Latest games with a closing line the home edge and the book weight are fitted on; each
# costs a pilot run.
BOOK_FIT_GAMES = 400
# The weekday, Monday 0, a week's refit falls due: Monday, once the weekend's games are in.
REFIT_WEEKDAY = 0
# ``weekly.keep``'s bound on the pilots' miss of the book's closing totals, in points a game.
# The first fit's pilots ran 4.3 points over on games of 228; twice that says the store or
# the tables have gone wrong.
MAX_OWN_MISS = 8.0
# ``roster.play_shares``' pull on a thin cell, in players.
CELL_PRIOR = 5.0
# The lowest and the highest team total a book quotes before a game. Three seasons of
# archived quotes ran from 89 to 134 before a tip. Those taken while a game is played run
# far outside, and the rows of March and April 2026 the archive holds scaled by 1.44 start
# at 138.
TEAM_TOTAL_BAND = (85.0, 137.0)
# Report statuses that leave a player's game open; any other listed status sits him.
GAME_TIME_STATUSES = ("Day-To-Day",)
# The statuses the injury report captures have held. One new to them sits its player too,
# which the health check asks someone to confirm.
KNOWN_STATUSES = (*GAME_TIME_STATUSES, "Out", "Suspension")
# How long before a tip the reports the play shares are fitted on were read. A player nobody
# names eight hours out sits one game in twenty; by the tip, one in five hundred. A run reads
# the shares of the lead nearest its own.
REPORT_LEADS = (pd.Timedelta(0), pd.Timedelta(hours=3), pd.Timedelta(hours=8))
# The fewest games with an injury capture the play shares are fitted on: a share by tier and
# by games gone has two dozen cells, and a hundred games list some three thousand players.
CAPTURED_GAMES = 100
# The least of the gamelog's games of the years fitted on the play-by-play store may hold: a
# box still being backfilled fits no table on the newest few weeks alone.
STORED_SHARE = 0.9
# How far past its date a game with no stored start is read to: every quote of the date, and
# none of the next day's, is as the run saw it.
UNSTARTED_READ_PAST = pd.Timedelta(days=2)


def load(stat_data: Stats) -> League:
    """The league as the play-by-play store and the newest weekly table hold it."""
    with TABLE_PATH.open() as file:
        table = json.load(file)
    return as_league(load_history(usage.read_box(LEAGUE), stat_data.gamelog), table)


def as_league(history: History, table: dict) -> League:
    """A league from its history and a table ``fit_tables`` built."""
    plays = {name: np.asarray(values) for name, values in table["plays"].items()}
    return League(history=history, tables=compile_tables(plays), rates=table["league"])


def update(stat_data: Stats) -> int:
    """The gamelog's newest season; the store itself is brought up by ``stats.pair_links.update``.

    A game's play-by-play is fetched once for both stores, so the nightly fetch belongs to
    neither alone.
    """
    return int(stat_data.gamelog["SEASON_YEAR"].max()[:4])


def due(stat_data: Stats, now: pd.Timestamp) -> str | None:
    """Why the weekly table wants a refit (``weekly.due``); None while it stands.

    Args:
        stat_data: The league's ``Stats``; the store's own files say what it holds.
        now: Naive UTC.
    """
    return weekly.due(held_fit(), TABLE_LAYOUT, REFIT_WEEKDAY, now, stored_games()["game_date"].max)


def held_fit() -> dict | None:
    """What the weekly table held says of its fit (``fit_tables``' ``fitted``); None without one."""
    return weekly.held_fit(TABLE_PATH)


def stored_games() -> pd.DataFrame:
    """The games the play-by-play store holds.

    Returns:
        ``game_id`` and ``game_date``; no rows before the first store. The store holds no
        dates, so they are the gamelog file's.
    """
    held = usage.read_box(LEAGUE)["game_id"].unique()
    columns = ["GAME_ID", "GAME_DATE"]
    log = read_parquet_safe(LEAGUES_DIR / "nba" / "gamelog.parquet", columns=columns)
    games = log.reindex(columns=columns).drop_duplicates("GAME_ID")
    games = games[games["GAME_ID"].isin(held)]
    return pd.DataFrame(
        {"game_id": games["GAME_ID"], "game_date": pd.to_datetime(games["GAME_DATE"])}
    )


def refit(stat_data: Stats) -> None:
    """Write a new weekly table off the play-by-play store.

    Raises:
        RefitRefused: The store holds too few of the gamelog's games, the injury captures
            too few games, or ``weekly.keep`` refused the table.
    """
    start = perf_counter()
    history = load_history(usage.read_box(LEAGUE), stat_data.gamelog)
    log = stat_data.gamelog
    since = pd.to_datetime(log["GAME_DATE"]).max() - pd.DateOffset(years=FIT_YEARS)
    played = log.loc[pd.to_datetime(log["GAME_DATE"]) >= since, "GAME_ID"].unique()
    stored = np.isin(played, history.teams["game_id"]).mean()
    if stored < STORED_SHARE:
        raise RefitRefused(
            f"the play-by-play store holds {stored:.0%} of the gamelog's {len(played)} games "
            f"since {since:%Y-%m-%d}, under {STORED_SHARE:.0%}: "
            "run `sportstradamus admin backfill-play-by-play`"
        )
    starts = tips(history)
    shares = play_shares(history, starts)
    table = fit_tables(
        *usage.read_store(LEAGUE), history, closing_lines(games_of(history.teams), starts), shares
    )
    chosen = fitted_settings(table["league"], table["plays"])
    weekly.keep(LEAGUE, table, TABLE_PATH, chosen, MAX_OWN_MISS)
    rates, fitted = table["league"], table["fitted"]
    click.echo(
        f"[NBA] simulation tables: {fitted['events']:,} events, through {fitted['through']}; "
        f"half-lives {rates['half_life']}; home edge {rates['home_edge']:.3f}; "
        f"book weight {rates['book_weight']:.2f}; fitted in {perf_counter() - start:.0f} s"
    )


def fit_tables(
    events: pd.DataFrame,
    stints: pd.DataFrame,
    history: History,
    lines: pd.DataFrame,
    shares: dict | None,
) -> dict:
    """The table ``refit`` writes, from the games ``history`` holds alone.

    Args:
        events: The store's events; those of games ``history`` lacks are left out.
        stints: Its stints, the same.
        history: The history; a validation cuts it at a date.
        lines: ``closing_lines`` of its games.
        shares: ``play_shares``; None for a table no listed roster will be read off.

    Returns:
        ``plays`` (the league tables), ``league`` (its rates) and ``fitted``
        (``weekly.fitted``, with the ``events`` read).
    """
    last = history.players["game_date"].max()
    since = last - pd.DateOffset(years=FIT_YEARS)
    held = history.teams["game_id"].unique()
    events, stints = (frame[frame["game_id"].isin(held)] for frame in (events, stints))
    rates = baselines(history)
    pulls = fit_pulls(history, rates, since, RULES[LEAGUE])
    drawn = {name: np.asarray(pulls.pop(name)) for name in DRAWN_TABLES}
    rates |= pulls
    rates["play_share"] = shares
    usual = history.players.groupby("player id")["regulation seconds"].mean()
    plays = fit.fit(events, stints, usual, LEAGUE) | drawn
    halves = _halves(history, lines)

    def at_form(form_sd: float) -> dict[str, np.ndarray]:
        """Form's spread and the lead's pull that goes with it."""
        pull = fit.lead_pull(halves, plays["half_pairs"], plays["shot_weight"], form_sd)
        return {"form_sd": np.array(form_sd), "lead_pull": np.array(pull)}

    plays |= at_form(FORM_START) | {"usage_sd": np.array(USAGE_START)}
    # The pilots the edge is read off are run at none.
    rates["home_edge"] = 0.0
    league = League(history=history, tables=compile_tables(plays), rates=rates)
    recent = history.teams[history.teams["game_date"] >= since]
    by_side = recent.groupby("home")["PTS"].mean()
    gap = float(np.log(by_side[True] / by_side[False]) / 2)
    lined = recent[recent["game_id"].isin(lines.index)]
    games = games_of(lined)[-BOOK_FIT_GAMES:]
    pilots = (build_inputs(league, game, past_roster(history, game)) for game in games)
    scores = lined.pivot(index="game_id", columns="home", values="PTS")
    pilot_fits, own_miss, simulated = strength_fits(
        simulate, pilots, games, lines.loc[scores.index], scores, gap, FORM_START
    )
    plays |= at_form(pilot_fits.pop("form_sd"))
    plays["usage_sd"] = np.array(_usage_spread(simulated, games, history))
    rates |= pilot_fits
    return {
        "fitted": weekly.fitted(last, TABLE_LAYOUT, own_miss, events=len(events)),
        "league": rates,
        "plays": {name: np.asarray(table).tolist() for name, table in plays.items()},
    }


def _usage_spread(pilots: list[GameDraws], games: list[Game], history: History) -> float:
    """Usage's spread read off the pilots, drawn at ``USAGE_START``, beside the points
    played (``anchor.fit_lean``).

    Read off the box, how far a night's share of the plays spreads, it ran half as wide:
    a player's points miss by more than his plays do, and points are what the lines price.
    Each player's points count over the simulated games he played, beside every lean drawn
    for his team; one who sat the game played, or who played too few simulated games to
    part his team's leans, tells nothing.
    """
    played = history.players[history.players["seconds"] > 0]
    named = zip(played["game_id"], played["player id"].map(history.names), strict=True)
    scored = dict(zip(named, played["PTS"], strict=True))
    units = []
    for pilot, game in zip(pilots, games, strict=True):
        for at, name in enumerate(pilot.players):
            on, mates = pilot.played[:, at], pilot.side == pilot.side[at]
            seen = scored.get((game.game_id, name))
            if seen is not None and on.sum() > mates.sum() + 1:
                units.append((pilot.box[on, at, PTS], pilot.lean[on][:, mates], seen))
    return anchor.fit_lean(units, USAGE_START)


def _halves(history: History, lines: pd.DataFrame) -> pd.DataFrame:
    """Each lined game's two halves of regulation, the home margin less half the book's spread."""
    rules = RULES[LEAGUE]
    home = history.teams.loc[history.teams["home"]].set_index("game_id")["team"]
    periods = history.periods
    played = periods[periods["game_id"].isin(home.index) & (periods["period"] <= rules.periods)]
    ours = played["team"] == played["game_id"].map(home)
    half = np.where(played["period"] <= rules.first_periods, "first", "second")
    margin = played["PTS"].where(ours, -played["PTS"]).groupby([played["game_id"], half]).sum()
    spread = (lines["home"] - lines["away"]) / 2
    return margin.unstack().sub(spread, axis=0).dropna()


def tips(history: History) -> pd.Series:
    """Each stored game's start, naive UTC, by ``game_id`` (``stats.game_starts``)."""
    games = history.teams.drop_duplicates("game_id")
    asked = pd.DataFrame({"game_id": games["game_id"], "date": games["game_date"].dt.date})
    return game_starts(LEAGUE, asked).reindex(games["game_id"])


def closing_lines(games: list, starts: pd.Series) -> pd.DataFrame:
    """Each game's closing team totals: the archive's books at its start.

    Args:
        games: The games (``history.games_of``).
        starts: ``tips`` of them.

    Returns:
        By ``game_id``, for the games a book quoted: the implied ``away`` and ``home`` team
        totals (``inputs.book_totals``), and ``home_win``, NaN: no moneyline is read.
    """
    quotes = Archive().get_team_quotes(LEAGUE, TEAM_TOTALS, {game.date for game in games})
    by_day = dict(tuple(quotes.groupby("game_date")))
    rows = {}
    for game in games:
        tip = starts.get(game.game_id)
        timed = replace(game, start=None if pd.isna(tip) else tip)
        last = game.date + UNSTARTED_READ_PAST
        totals = book_totals(by_day.get(game.date, quotes.iloc[:0]), timed, last, TEAM_TOTAL_BAND)
        if totals is not None:
            rows[game.game_id] = totals
    lines = pd.DataFrame.from_dict(rows, orient="index", columns=["away", "home"])
    return lines.assign(home_win=np.nan)


def resolved(history: History, report: pd.DataFrame) -> pd.DataFrame:
    """ESPN's injury report under the gamelog's team codes, with each named player's id.

    The report names a player by team and name, so a row counts for the gamelog's player of
    that name only on that team.
    """
    ids = dict(zip(history.names.map(remove_accents), history.names.index, strict=True))
    return report.assign(
        team=report["team"].replace(TEAM_ABBR_FIXUPS), **{"player id": report["name"].map(ids)}
    )


def captured_reports(
    history: History, starts: pd.Series, lead: pd.Timedelta
) -> tuple[pd.DataFrame, list[str]]:
    """Each stored game's injury report as a run ``lead`` before its start read it.

    Returns:
        The reports (``game_id``, ``team``, ``player id`` and ``status``), and the id of
        every game a capture was that old for.
    """
    reports, reported = [], []
    for game_id, tip in starts.reindex(history.teams["game_id"].unique()).dropna().items():
        report = listed_statuses(LEAGUE, tip - lead)
        # No capture is that old, or the feed was down: it lists a hundred players any day.
        if report.empty:
            continue
        reported.append(game_id)
        reports.append(resolved(history, report).assign(game_id=game_id))
    columns = ["game_id", "team", "player id", "status"]
    if not reports:
        return pd.DataFrame(columns=columns), reported
    return pd.concat(reports, ignore_index=True)[columns], reported


def play_shares(history: History, starts: pd.Series) -> dict:
    """``roster.play_shares`` by how long before a tip the report was read.

    Args:
        history: The games.
        starts: ``tips`` of them; a game with no start is left out.

    Returns:
        ``lead_hours`` (``REPORT_LEADS``) and ``by_lead``, each lead's ``play_share``.

    Raises:
        RefitRefused: A capture was old enough for fewer than ``CAPTURED_GAMES`` games.
    """
    one_group = history.players.assign(position="")
    by_lead = []
    for lead in REPORT_LEADS:
        reports, reported = captured_reports(history, starts, lead)
        if len(reported) < CAPTURED_GAMES:
            raise RefitRefused(
                f"the injury captures cover {len(reported)} stored games "
                f"{lead / pd.Timedelta(hours=1):.0f} h before their tips, "
                f"under {CAPTURED_GAMES}"
            )
        by_lead.append(
            roster.play_shares(
                one_group,
                history.teams,
                reports,
                reported,
                GAME_TIME_STATUSES,
                CELL_PRIOR,
                RECENT_GAMES,
                TIERS,
            )
        )
    return {
        "lead_hours": [lead / pd.Timedelta(hours=1) for lead in REPORT_LEADS],
        "by_lead": by_lead,
    }


def shares_at(play_share: dict, lead: pd.Timedelta | None) -> dict:
    """The ``play_share`` fitted nearest ``lead`` before a tip; the longest lead's without one."""
    hours = play_share["lead_hours"]
    if lead is None:
        return play_share["by_lead"][-1]
    nearest = np.abs(np.subtract(hours, lead / pd.Timedelta(hours=1))).argmin()
    return play_share["by_lead"][nearest]
