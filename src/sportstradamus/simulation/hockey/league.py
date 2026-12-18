"""What a run reads to simulate NHL games, and the weekly fit that writes it.

``load`` joins the play-by-play store (``usage``, brought up nightly by the fetch it shares
with ``stats.pair_links``) with the table ``refit`` writes each week: the league tables, the
league's rates, the fitted half-lives and priors, the home edge, the weight on the book's game
line, and the shares of listed skaters who go on to play and of named goalies who start.
"""

import json
from dataclasses import replace
from time import perf_counter

import click
import numpy as np
import pandas as pd

from sportstradamus.helpers import ABBR_MAP, BOARD_TEAMS, Archive, remove_accents
from sportstradamus.helpers.io import (
    LEAGUES_DIR,
    LINEUP_CAPTURE_DIR,
    newest_capture,
    read_parquet_safe,
)
from sportstradamus.simulation import past, weekly
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.hockey import fit, usage
from sportstradamus.simulation.hockey.engine import simulate
from sportstradamus.simulation.hockey.history import (
    GOALIE,
    RECENT_GAMES,
    TIERS,
    History,
    baselines,
    by_group,
    games_of,
    listed_goalies,
    listed_roster,
    load_history,
    past_roster,
)
from sportstradamus.simulation.hockey.inputs import League, build_inputs
from sportstradamus.simulation.hockey.levels import fit_levels, leveled
from sportstradamus.simulation.hockey.pilots import LEAN_START, PilotReads, spreads
from sportstradamus.simulation.hockey.priors import fit_pulls, fitted_settings
from sportstradamus.simulation.hockey.tables import compile_tables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import strength_fits
from sportstradamus.stats.base import Stats

LEAGUE = "NHL"
# The injury report's team codes to the gamelog's, where they differ (``helpers.team_code``).
TEAM_CODES = ABBR_MAP | BOARD_TEAMS[LEAGUE]
TABLE_PATH = LEAGUES_DIR / "nhl" / "sim_tables.json"
# The table's shape; bumped when new code needs a refit before it reads one as meant.
TABLE_LAYOUT = 2
# Years of games the half-lives, priors, spreads and home edge are read off.
FIT_YEARS = 2
# Latest games with a closing line the pilots are run of, two regular seasons: the home edge,
# the book weight, the saved shots' load and the leans are read off them. A game of six goals
# says little of a side: read off 800, the book weight ran from 0.30 to 0.76 from one stretch
# of games to the next.
BOOK_FIT_GAMES = 2600
# The weekday, Monday 0, a week's refit falls due: Monday, once the weekend's games are in.
REFIT_WEEKDAY = 0
# ``weekly.keep``'s bound on the pilots' miss of the book's closing totals, in goals a game of
# six.
MAX_OWN_MISS = 0.6
# The lowest and the highest team total a book quotes before a game. Four seasons of archived
# quotes ran from 1.9 to 4.6 before a first faceoff; those taken while a game is played run
# past them.
TEAM_TOTAL_BAND = (1.5, 5.5)
# Report statuses that leave a player's game open; any other listed status sits him.
GAME_TIME_STATUSES = ("Day-To-Day",)
# The statuses the injury report captures have held. One new to them sits its player too,
# which the health check asks someone to confirm.
KNOWN_STATUSES = (*GAME_TIME_STATUSES, "Injured Reserve", "Out", "Suspension")
# The least of the gamelog's games of the years fitted on the play-by-play store may hold: a
# store still being backfilled fits no table on the newest few weeks alone.
STORED_SHARE = 0.9
_LINEUP_COLUMNS = ["team", "opponent", "home", "player"]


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
    return League(leveled(history, rates["level"]), tables=compile_tables(plays), rates=rates)


def update(stat_data: Stats) -> int:
    """The gamelog's newest season; the store itself is brought up by ``stats.pair_links.update``.

    A game's play-by-play is fetched once for both stores, so the nightly fetch belongs to
    neither alone.
    """
    return int(stat_data.gamelog["gameId"].max() // 1_000_000)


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
    log = read_parquet_safe(LEAGUES_DIR / "nhl" / "gamelog.parquet", columns=["gameId", "gameDate"])
    games = log.reindex(columns=["gameId", "gameDate"]).drop_duplicates("gameId")
    ids = games["gameId"].astype(str)
    games = pd.DataFrame({"game_id": ids, "game_date": pd.to_datetime(games["gameDate"])})
    return games[ids.isin(usage.read(LEAGUE, "games")["game_id"])]


def refit(stat_data: Stats) -> None:
    """Write a new weekly table off the play-by-play store.

    Raises:
        RefitRefused: The store holds too few of the gamelog's games, the captures too few
            games, or ``weekly.keep`` refused the table.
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
            "run `sportstradamus admin backfill-play-by-play --league NHL`"
        )
    table = fit_tables(
        usage.read(LEAGUE, "events"),
        history,
        closing_lines(history),
        play_shares(history),
        start_shares(history),
    )
    chosen = fitted_settings(table["league"], table["plays"])
    weekly.keep(LEAGUE, table, TABLE_PATH, chosen, MAX_OWN_MISS)
    rates, fitted = table["league"], table["fitted"]
    click.echo(
        f"[NHL] simulation tables: {fitted['events']:,} events, through {fitted['through']}; "
        f"half-lives {rates['half_life']}; home edge {rates['home_edge']:.3f}; "
        f"book weight {rates['book_weight']:.2f}; fitted in {perf_counter() - start:.0f} s"
    )


def fit_tables(
    events: pd.DataFrame,
    history: History,
    lines: pd.DataFrame,
    shares: dict | None,
    starts: dict | None,
) -> dict:
    """The table ``refit`` writes, from the games ``history`` holds alone.

    Args:
        events: The store's events; those of games ``history`` lacks are left out.
        history: The history; a validation cuts it at a date.
        lines: ``closing_lines`` of its games.
        shares: ``play_shares``; None for a table no listed roster will be read off.
        starts: ``start_shares``, the same.

    Returns:
        ``plays`` (the league tables), ``league`` (its rates) and ``fitted``
        (``weekly.fitted``, with the ``events`` read).
    """
    last = history.players["game_date"].max()
    since = last - pd.DateOffset(years=FIT_YEARS)
    events = events[events["game_id"].isin(history.teams["game_id"])]
    minutes = history.players.groupby("player id")["minutes"].mean()
    plays, playoff = fit.fit(events, history.games, minutes, history.positions)
    level = fit_levels(history.teams, since, playoff)
    history = leveled(history, level)
    rates = baselines(history) | {"level": level}
    pulls = fit_pulls(history, rates, since)
    drawn = {"ice_spread": np.asarray(pulls.pop("ice_spread"))}
    rates |= pulls
    rates |= {"play_share": shares, "starts": starts}
    plays |= drawn | {name: np.array(spread) for name, spread in LEAN_START.items()}
    # The pilots the edge and the load are read off are run at none.
    plays["save_load"], rates["home_edge"] = np.array(0.0), 0.0
    league = League(history=history, tables=compile_tables(plays), rates=rates)
    recent = history.teams[history.teams["game_date"] >= since]
    by_side = recent.groupby("home")["score"].mean()
    gap = float(np.log(by_side[True] / by_side[False]) / 2)
    lined = recent[recent["game_id"].isin(lines.index)]
    games = games_of(lined)[-BOOK_FIT_GAMES:]
    scores = lined.pivot(index="game_id", columns="home", values="score")
    reads = PilotReads.of(history, games)
    pilot_fits, own_miss, pilots = strength_fits(
        simulate,
        (build_inputs(league, game, past_roster(history, game)) for game in games),
        games,
        lines,
        scores,
        gap,
        None,
        reads.keep,
    )
    rates |= pilot_fits
    ids = [game.game_id for game in games]
    books = lines.loc[ids, ["away", "home"]].to_numpy()
    saved = lined.assign(saved=lined["shots"] - lined["goals"])
    saved = saved.pivot(index="game_id", columns="home", values="saved").loc[ids].to_numpy()
    plays |= spreads(reads, pilots, books, saved, rates)
    return {
        "fitted": weekly.fitted(last, TABLE_LAYOUT, own_miss, events=len(events)),
        "league": rates,
        "plays": {name: np.asarray(table).tolist() for name, table in plays.items()},
    }


def closing_lines(history: History) -> pd.DataFrame:
    """``past.closing_lines`` of the stored games, at the start the feed gave each."""
    return past.closing_lines(
        Archive(), games_of(history.teams), history.games["start"], TEAM_TOTAL_BAND
    )


def play_shares(history: History) -> dict:
    """``past.play_shares`` of the stored games' skaters."""
    skaters = replace(history, players=by_group(history.players))
    return past.play_shares(
        LEAGUE,
        skaters,
        history.games["start"],
        TEAM_CODES,
        GAME_TIME_STATUSES,
        RECENT_GAMES,
        TIERS,
    )


def start_shares(history: History) -> dict:
    """How often the goalie a run saw named started, by how long before the start it ran.

    Returns:
        ``lead_hours`` (``past.REPORT_LEADS``) and ``by_lead``, each lead's share.

    Raises:
        RefitRefused: The captures name goalies for fewer than ``past.CAPTURED_GAMES`` games.
    """
    started = history.goalies[history.goalies["started"]]
    starter = started.set_index(["game_id", "team"])["player id"]
    games = games_of(history.teams)
    by_lead = []
    for lead in past.REPORT_LEADS:
        held = [
            starter[game.game_id, team] == goalie
            for game in games
            for team, goalie in named_starters(
                history, game, history.games.at[game.game_id, "start"] - lead
            ).items()
        ]
        if len(held) < 2 * past.CAPTURED_GAMES:
            raise RefitRefused(
                f"the lineup captures name {len(held)} goalies "
                f"{lead / pd.Timedelta(hours=1):.0f} h before their games, "
                f"under {2 * past.CAPTURED_GAMES}"
            )
        by_lead.append(float(np.mean(held)))
    return {
        "lead_hours": [lead / pd.Timedelta(hours=1) for lead in past.REPORT_LEADS],
        "by_lead": by_lead,
    }


def named_starters(history: History, game: Game, at: pd.Timestamp) -> dict[str, int]:
    """By team, the goalie the newest lineup capture a run at ``at`` could read names for ``game``.

    A capture holds each team's next game alone, so one whose next is another names nobody
    for this one; nor does it name a goalie the gamelog has never held.
    """
    capture = newest_capture(LINEUP_CAPTURE_DIR / LEAGUE, at)
    if capture is None:
        return {}
    goalies = history.names[history.positions == GOALIE]
    ids = dict(zip(goalies.map(remove_accents), goalies.index, strict=True))
    sheet = pd.read_parquet(capture, columns=_LINEUP_COLUMNS)
    sheet = sheet.assign(goalie=sheet["player"].map(ids)).dropna(subset="goalie")
    found = {}
    for team, opponent, home in ((game.away, game.home, False), (game.home, game.away, True)):
        next_game = (sheet["opponent"] == opponent) & (sheet["home"] == home)
        for goalie in sheet.loc[next_game & (sheet["team"] == team), "goalie"]:
            found[team] = int(goalie)
    return found


def roster_at(league: League, game: Game, report: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    """A game's roster as a run at ``at`` can know it.

    Its skaters are ``history.listed_roster``'s under the injury ``report`` (``past.resolved``)
    and its goalies ``history.listed_goalies``'s under the newest lineup capture, each at the
    shares of the run's lead on the start (``past.at_lead``).
    """
    history, rates = league.history, league.rates
    lead = None if game.start is None else game.start - at
    starters, share = named_starters(history, game, at), past.at_lead(rates["starts"], lead)
    goalies = listed_goalies(history, game, report, starters, share)
    return listed_roster(history, game, report, past.at_lead(rates["play_share"], lead), goalies)
