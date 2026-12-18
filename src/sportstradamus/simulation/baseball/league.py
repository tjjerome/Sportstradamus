"""What a run reads to simulate MLB games, and the weekly fit that writes it.

``load`` joins the play-by-play store (``usage``, brought up nightly by the fetch
``stats.pair_links`` makes) with the table ``refit`` writes each week: the league tables, the
league's rates, the fitted half-lives and priors, each park's multiples, the home edge, the
weight on the book's game line, how a margin is read off the moneyline and each kind's load.
"""

import json
from time import perf_counter

import click
import numpy as np
import pandas as pd

from sportstradamus.helpers import Archive
from sportstradamus.helpers.io import LEAGUES_DIR, read_parquet_safe
from sportstradamus.simulation import past, weekly
from sportstradamus.simulation.baseball import fit, usage
from sportstradamus.simulation.baseball import plays as pl
from sportstradamus.simulation.baseball.engine import simulate
from sportstradamus.simulation.baseball.history import (
    BATTED,
    LEAGUE,
    History,
    baselines,
    games_of,
    load_history,
    parked,
)
from sportstradamus.simulation.baseball.inputs import League, build_inputs
from sportstradamus.simulation.baseball.lineups import past_cards
from sportstradamus.simulation.baseball.pilots import PilotReads, fit_loads, loaded
from sportstradamus.simulation.baseball.priors import (
    fit_leash,
    fit_parks,
    fit_pulls,
    fitted_settings,
    usual_before,
)
from sportstradamus.simulation.baseball.tables import compile_tables
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.inputs import Margin
from sportstradamus.simulation.run import pilot_fits, piloted
from sportstradamus.stats.base import Stats

TABLE_PATH = LEAGUES_DIR / "mlb" / "sim_tables.json"
# The table's shape; bumped when new code needs a refit before it reads one as meant.
TABLE_LAYOUT = 1
# Years of games the half-lives, priors, parks, home edge and margin are read off.
FIT_YEARS = 2
# Latest games with a closing line the pilots are run of, two regular seasons: the home edge,
# the book weight and the loads are read off them. A game of nine runs says little of a side.
BOOK_FIT_GAMES = 4860
# The weekday, Monday 0, a week's refit falls due: Monday, once the weekend's games are in.
REFIT_WEEKDAY = 0
# ``weekly.keep``'s bound on the pilots' miss of the book's closing totals, in runs a game of
# nine.
MAX_OWN_MISS = 0.9
# The lowest and the highest team total a book quotes before a game. Three seasons of
# archived quotes ran from 2.2 to 8.6 before a first pitch; those taken while a game is
# played run past them.
TEAM_TOTAL_BAND = (1.5, 9.5)
# The least of the gamelog's games of the years fitted on the play-by-play store may hold: a
# store still being backfilled fits no table on the newest few weeks alone.
STORED_SHARE = 0.9


def load(stat_data: Stats) -> League:
    """The league as the play-by-play store and the newest weekly table hold it."""
    with TABLE_PATH.open() as file:
        table = json.load(file)
    return as_league(stored_history(stat_data.gamelog), table)


def stored_history(gamelog: pd.DataFrame) -> History:
    """The play-by-play store's games (``history.load_history``)."""
    return load_history(usage.read(LEAGUE, "box"), usage.read(LEAGUE, "games"), gamelog)


def as_league(history: History, table: dict) -> League:
    """A league from its history and a table ``fit_tables`` built."""
    plays = {name: np.asarray(values) for name, values in table["plays"].items()}
    rates = table["league"]
    return League(parked(history, rates["park"]), tables=compile_tables(plays), rates=rates)


def update(stat_data: Stats) -> int:
    """The gamelog's newest season; the store itself is brought up by ``stats.pair_links.update``."""
    return int(pd.to_datetime(stat_data.gamelog["gameDate"]).dt.year.max())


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
        ``game_id`` and ``game_date``, the gamelog file's; no rows before the first store.
    """
    log = read_parquet_safe(LEAGUES_DIR / "mlb" / "gamelog.parquet", columns=["gameId", "gameDate"])
    games = log.reindex(columns=["gameId", "gameDate"]).drop_duplicates("gameId")
    ids = games["gameId"].astype(str)
    games = pd.DataFrame({"game_id": ids, "game_date": pd.to_datetime(games["gameDate"])})
    return games[ids.isin(usage.read(LEAGUE, "games")["game_id"])]


def refit(stat_data: Stats) -> None:
    """Write a new weekly table off the play-by-play store.

    Raises:
        RefitRefused: The store holds too few of the gamelog's games, or ``weekly.keep``
            refused the table.
    """
    start = perf_counter()
    log = stat_data.gamelog
    history = stored_history(log)
    dates = pd.to_datetime(log["gameDate"])
    since = dates.max() - pd.DateOffset(years=FIT_YEARS)
    played = log.loc[dates >= since, "gameId"].astype(str).unique()
    stored = np.isin(played, history.teams["game_id"]).mean()
    if stored < STORED_SHARE:
        raise RefitRefused(
            f"the play-by-play store holds {stored:.0%} of the gamelog's {len(played)} games "
            f"since {since:%Y-%m-%d}, under {STORED_SHARE:.0%}: "
            "run `sportstradamus admin backfill-play-by-play --league MLB`"
        )
    table = fit_tables(usage.read(LEAGUE, "events"), history, closing_lines(history))
    chosen = fitted_settings(table["league"], table["plays"])
    weekly.keep(LEAGUE, table, TABLE_PATH, chosen, MAX_OWN_MISS)
    rates, fitted = table["league"], table["fitted"]
    click.echo(
        f"[MLB] simulation tables: {fitted['events']:,} events, through {fitted['through']}; "
        f"home edge {rates['home_edge']:.3f}; book weight {rates['book_weight']:.2f}; "
        f"margin spread {rates['margin_spread']:.2f}, {rates['margin_home']:+.2f} at home; "
        f"postseason leash {rates['postseason_leash']:.2f}; "
        f"loads {np.round(table['plays']['loads'], 2)}; "
        f"fitted in {perf_counter() - start:.0f} s"
    )


def fit_tables(events: pd.DataFrame, history: History, lines: pd.DataFrame) -> dict:
    """The table ``refit`` writes, from the games ``history`` holds alone.

    Args:
        events: The store's events; those of games ``history`` lacks are left out.
        history: The history, no park yet weighed in; a validation cuts it at a date.
        lines: ``closing_lines`` of its games.

    Returns:
        ``plays`` (the league tables), ``league`` (its rates) and ``fitted``
        (``weekly.fitted``, with the ``events`` read).
    """
    last = history.teams["game_date"].max()
    since = last - pd.DateOffset(years=FIT_YEARS)
    events = fit.prepared(events[events["game_id"].isin(history.teams["game_id"])], history.games)
    parks = fit_parks(history.parks, since)
    history = parked(history, parks["park"])
    pens = history.pens
    rates = baselines(history) | {
        "park": parks["park"],
        "left": pens["left"].sum() / pens["batters faced"].sum(),
    }
    pulls = fit_pulls(history, rates, since)
    rates |= {name: parks[name] | pulls[name] for name in ("half_life", "prior")}
    rates["postseason_leash"] = fit_leash(history, rates)
    # The pilots the edge and the loads are read off are run at none.
    rates["home_edge"] = 0.0
    plays = fit.fit(events) | {
        "hook": fit.exits(events, usual_before(history, rates)),
        "earned": np.array(rates["earned"]),
        "loads": np.zeros(pl.STREAMS),
    }
    league = League(history=history, tables=compile_tables(plays), rates=rates)
    recent = history.teams[history.teams["game_date"] >= since]
    by_side = recent.groupby("home")["score"].mean()
    gap = float(np.log(by_side[True] / by_side[False]) / 2)
    lined = recent[recent["game_id"].isin(lines.index)]
    scores = lined.pivot(index="game_id", columns="home", values="score")
    margin = fit_margin(lines, scores)
    rates |= {"margin_spread": margin.spread, "margin_home": margin.home}
    lines = spread_lines(lines, margin)
    games = games_of(lined)[-BOOK_FIT_GAMES:]
    ids = [game.game_id for game in games]
    reads = PilotReads()
    pilots = piloted(
        simulate,
        (build_inputs(league, game, past_cards(history, game)) for game in games),
        games,
        reads.keep,
    )
    played = np.stack(
        [
            lined.pivot(index="game_id", columns="home", values=stat).loc[ids].to_numpy()
            for stat in BATTED.values()
        ],
        axis=-1,
    )
    books = lines.loc[ids, ["away", "home"]].to_numpy()
    plays["loads"] = fit_loads(reads, pilots, books, played)
    # An even game already parts the sides, its home side batting in fewer ninths: the edge is
    # what parts them as they scored from there.
    even = sum(pilot.score.mean(axis=0) for pilot in pilots)
    pilot_rates, own_miss = pilot_fits(
        loaded(reads, pilots, plays["loads"]),
        games,
        lines,
        scores,
        gap - float(np.log(even[1] / even[0]) / 2),
        None,
    )
    rates |= pilot_rates
    return {
        "fitted": weekly.fitted(last, TABLE_LAYOUT, own_miss, events=len(events)),
        "league": rates,
        "plays": {name: np.asarray(table).tolist() for name, table in plays.items()},
    }


def closing_lines(history: History) -> pd.DataFrame:
    """``past.closing_lines`` of the stored games, each margin read as a count's is.

    ``spread_lines`` then reads each as the league's margins run.
    """
    return past.closing_lines(
        Archive(), games_of(history.teams), history.games["start"], TEAM_TOTAL_BAND
    )


def fit_margin(lines: pd.DataFrame, scores: pd.DataFrame) -> Margin:
    """How the league's margins run beside those its moneylines imply (``inputs.Margin``).

    The line of the margins played on those implied at a count's spread: its slope is how
    much wider runs spread, coming in bunches, and its height the home side's margin in an
    even game, under 0 because a home side ahead does not bat in the ninth.

    Args:
        lines: ``closing_lines``.
        scores: By ``game_id``, the runs scored, the away side's column first.
    """
    implied = (lines["home"] - lines["away"]).reindex(scores.index)
    spread, home = np.polyfit(implied, scores[True] - scores[False], 1)
    return Margin(float(spread), float(home))


def spread_lines(lines: pd.DataFrame, margin: Margin) -> pd.DataFrame:
    """``closing_lines`` with each game's margin read as ``margin`` has the league's."""
    half = (margin.home + margin.spread * (lines["home"] - lines["away"])) / 2
    middle = (lines["home"] + lines["away"]) / 2
    return lines.assign(away=middle - half, home=middle + half)
