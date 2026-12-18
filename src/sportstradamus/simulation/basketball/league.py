"""What a run reads to simulate a basketball league's games, and the weekly fit that writes it.

``load`` joins the play-by-play store's box (``usage``, brought up nightly by the fetch it
shares with ``stats.pair_links``) with the table ``refit`` writes each week: the league
tables, the league's rates, the fitted half-lives and priors, the home edge, the share of
games a listed player goes on to play, and the weight on the book's team totals.
"""

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import click
import numpy as np
import pandas as pd

from sportstradamus.helpers import Archive
from sportstradamus.helpers.io import LEAGUES_DIR, read_parquet_safe
from sportstradamus.simulation import anchor, past, weekly
from sportstradamus.simulation.basketball import fit, usage
from sportstradamus.simulation.basketball.engine import simulate
from sportstradamus.simulation.basketball.history import (
    RECENT_GAMES,
    History,
    baselines,
    games_of,
    load_history,
    past_roster,
)
from sportstradamus.simulation.basketball.inputs import League, build_inputs
from sportstradamus.simulation.basketball.pbp import TEAM_CODES
from sportstradamus.simulation.basketball.plays import PTS, RULES, TIERS
from sportstradamus.simulation.basketball.pregame import FORM_START, USAGE_START
from sportstradamus.simulation.basketball.priors import fit_pulls, fitted_settings
from sportstradamus.simulation.basketball.tables import compile_tables
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import strength_fits
from sportstradamus.spiderLogger import logger
from sportstradamus.stats.base import Stats
from sportstradamus.stats.game_starts import game_starts

# The table's shape; bumped when new code needs a refit before it reads one as meant.
TABLE_LAYOUT = 6
# What ``fit_pulls`` reads for the pregame draws: kept among the play tables the engine
# compiles, not among the league's rates.
DRAWN_TABLES = ("minutes_spread", "minutes_stretch", "minutes_cover", "pace_sd")
# Years of games the half-lives, priors, spreads and home edge are read off. The WNBA plays
# under a quarter of the NBA's games a year: on two years its half-lives changed from one
# quarter's cut of the store to the next, and on four none moved.
FIT_YEARS = {"NBA": 2, "WNBA": 4}
# Latest games with a closing line the home edge and the book weight are fitted on; each
# costs a pilot run. Over five cuts of the store the WNBA's book weight ran from 0.70 to 0.92
# on 400 games and from 0.82 to 0.88 on 800.
BOOK_FIT_GAMES = {"NBA": 400, "WNBA": 800}
# The weekday, Monday 0, a week's refit falls due: Monday, once the weekend's games are in.
REFIT_WEEKDAY = 0
# ``weekly.keep``'s bound on the pilots' miss of the book's closing totals, in points a game.
# The NBA's first fit's pilots ran 4.3 points over on games of 228; twice that says the store
# or the tables have gone wrong. The WNBA's is as large a part of its games of 165.
MAX_OWN_MISS = {"NBA": 8.0, "WNBA": 6.0}
# The lowest and the highest team total a book quotes before a game. Three seasons of
# archived NBA quotes ran from 89 to 134 before a tip. Those taken while a game is played run
# far outside, and the rows of March and April 2026 the archive holds scaled by 1.44 start
# at 138. The WNBA's of 2026 ran from 66 to 108.
TEAM_TOTAL_BAND = {"NBA": (85.0, 137.0), "WNBA": (58.0, 112.0)}
# The first day a league's archived game lines are read from, where its older ones are not
# sound. The WNBA's rows of 2022 put a team's total on the other side about as often as not:
# their spreads miss a game's margin by 11.4 points on average, where calling every game level
# misses by 11.3 and the spreads of 2023 by 8.7.
LINED_SINCE = {"WNBA": pd.Timestamp("2023-01-01")}
# Report statuses that leave a player's game open; any other listed status sits him.
GAME_TIME_STATUSES = ("Day-To-Day",)
# The statuses the injury report captures have held. One new to them sits its player too,
# which the health check asks someone to confirm.
KNOWN_STATUSES = (*GAME_TIME_STATUSES, "Out", "Suspension")
# The league whose play shares a league reads while its own injury captures reach fewer than
# ``past.CAPTURED_GAMES`` games. The WNBA's captures began after its 2026 season ended; the
# report words a status the same in both leagues, and a tier is the same part of a game.
BORROWED_SHARES = {"WNBA": "NBA"}
# The least of the gamelog's games of the years fitted on the play-by-play store may hold: a
# box still being backfilled fits no table on the newest few weeks alone.
STORED_SHARE = 0.9


def table_path(code: str) -> Path:
    """Where a league's weekly table is kept."""
    return LEAGUES_DIR / code.lower() / "sim_tables.json"


def load(stat_data: Stats) -> League:
    """The league as the play-by-play store and the newest weekly table hold it."""
    code = stat_data.league
    with table_path(code).open() as file:
        table = json.load(file)
    return as_league(load_history(usage.read_box(code), stat_data.gamelog, code), table)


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
    code = stat_data.league
    newest = stored_games(code)["game_date"].max
    return weekly.due(held_fit(code), TABLE_LAYOUT, REFIT_WEEKDAY, now, newest)


def held_fit(code: str) -> dict | None:
    """What a league's weekly table says of its fit (``fit_tables``' ``fitted``); None without one."""
    return weekly.held_fit(table_path(code))


def stored_games(code: str) -> pd.DataFrame:
    """The games a league's play-by-play store holds.

    Returns:
        ``game_id`` and ``game_date``; no rows before the first store. The store holds no
        dates, so they are the gamelog file's.
    """
    held = usage.read_box(code)["game_id"].unique()
    columns = ["GAME_ID", "GAME_DATE"]
    log = read_parquet_safe(LEAGUES_DIR / code.lower() / "gamelog.parquet", columns=columns)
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
    start, code = perf_counter(), stat_data.league
    history = load_history(usage.read_box(code), stat_data.gamelog, code)
    log = stat_data.gamelog
    since = pd.to_datetime(log["GAME_DATE"]).max() - pd.DateOffset(years=FIT_YEARS[code])
    played = log.loc[pd.to_datetime(log["GAME_DATE"]) >= since, "GAME_ID"].unique()
    stored = np.isin(played, history.teams["game_id"]).mean()
    if stored < STORED_SHARE:
        raise RefitRefused(
            f"the play-by-play store holds {stored:.0%} of the gamelog's {len(played)} games "
            f"since {since:%Y-%m-%d}, under {STORED_SHARE:.0%}: "
            f"run `sportstradamus admin backfill-play-by-play --league {code}`"
        )
    starts = tips(history)
    shares = play_shares(history, starts)
    table = fit_tables(*usage.read_store(code), history, closing_lines(history, starts), shares)
    chosen = fitted_settings(table["league"], table["plays"])
    weekly.keep(code, table, table_path(code), chosen, MAX_OWN_MISS[code])
    rates, fitted = table["league"], table["fitted"]
    click.echo(
        f"[{code}] simulation tables: {fitted['events']:,} events, through {fitted['through']}; "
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
    code, last = history.league, history.players["game_date"].max()
    since = last - pd.DateOffset(years=FIT_YEARS[code])
    held = history.teams["game_id"].unique()
    events, stints = (frame[frame["game_id"].isin(held)] for frame in (events, stints))
    rates = baselines(history)
    pulls = fit_pulls(history, rates, since, RULES[code])
    drawn = {name: np.asarray(pulls.pop(name)) for name in DRAWN_TABLES}
    rates |= pulls
    rates["play_share"] = shares
    usual = history.players.groupby("player id")["regulation seconds"].mean()
    plays = fit.fit(events, stints, usual, code) | drawn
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
    games = games_of(lined, code)[-BOOK_FIT_GAMES[code] :]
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
    told = []
    for pilot, game in zip(pilots, games, strict=True):
        for at, name in enumerate(pilot.players):
            on, mates = pilot.played[:, at], pilot.side == pilot.side[at]
            seen = scored.get((game.game_id, name))
            if seen is not None and on.sum() > mates.sum() + 1:
                told.append(
                    anchor.lean_told(pilot.box[on, at, PTS], pilot.lean[on][:, mates], seen)
                )
    return anchor.fit_lean(told, USAGE_START)


def _halves(history: History, lines: pd.DataFrame) -> pd.DataFrame:
    """Each lined game's two halves of regulation, the home margin less half the book's spread."""
    rules = RULES[history.league]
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
    return game_starts(history.league, asked).reindex(games["game_id"])


def closing_lines(history: History, starts: pd.Series) -> pd.DataFrame:
    """``past.closing_lines`` of the stored games since ``LINED_SINCE``, at their ``tips``."""
    code = history.league
    sound = history.teams["game_date"] >= LINED_SINCE.get(code, pd.Timestamp.min)
    games = games_of(history.teams[sound], code)
    return past.closing_lines(Archive(), games, starts, TEAM_TOTAL_BAND[code])


def play_shares(history: History, starts: pd.Series) -> dict:
    """``past.play_shares`` of the stored games: a sitting teammate may promote any other.

    A league of ``BORROWED_SHARES`` whose captures reach too few games yet reads the other
    league's table's.

    Raises:
        RefitRefused: The captures reach too few games, and the league borrows from none.
    """
    one_group = replace(history, players=history.players.assign(position=""))
    code = history.league
    try:
        return past.play_shares(
            code, one_group, starts, TEAM_CODES[code], GAME_TIME_STATUSES, RECENT_GAMES, TIERS
        )
    except RefitRefused as too_few:
        if code not in BORROWED_SHARES:
            raise
        lender = BORROWED_SHARES[code]
        logger.warning(f"[{code}] play shares read off the {lender}'s table: {too_few}")
        with table_path(lender).open() as file:
            return json.load(file)["league"]["play_share"]
