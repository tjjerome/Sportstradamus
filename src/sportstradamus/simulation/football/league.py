"""What a run reads to simulate NFL games, and the weekly fit that writes it.

``load`` joins the period store (``usage.update``, nightly) with the table ``refit`` writes
each week: the play tables, the league's rates, the fitted half-lives and priors, the home
edge, the share of games a questionable or doubtful player plays, rough weather's pull on
pass calls, and the weight on the book's team totals.
"""

import json
from time import perf_counter

import click
import nflreadpy as nflr
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from sportstradamus.collectors import weather_history
from sportstradamus.helpers import key_rng
from sportstradamus.helpers.io import (
    LEAGUES_DIR,
    SIM_FITS_PATH,
    _atomic_write_json,
    _atomic_write_parquet,
    _read_json,
    read_parquet_safe,
)
from sportstradamus.helpers.provenance import git_sha
from sportstradamus.simulation import anchor, roster
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.football import fit, usage, weather
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import (
    RECENT_GAMES,
    TIERS,
    History,
    baselines,
    games_of,
    load_history,
    past_roster,
)
from sportstradamus.simulation.football.inputs import League, build_inputs
from sportstradamus.simulation.football.priors import fit_pulls, fitted_settings
from sportstradamus.simulation.football.tables import compile_tables
from sportstradamus.simulation.rates import shrunk
from sportstradamus.simulation.run import SEED
from sportstradamus.spiderLogger import logger
from sportstradamus.stats.base import Stats
from sportstradamus.stats.weather_features import history_weather

TABLE_PATH = LEAGUES_DIR / "nfl" / "sim_tables.json"
# The table's shape; bumped when new code needs a refit before it reads one as meant.
TABLE_LAYOUT = 2
# Seasons of play-by-play behind the play tables: enough plays for their sparse cells, few
# enough that the game they describe is today's.
PLAY_SEASONS = 6
# Years of games the half-lives, priors and home edge are read off.
FIT_YEARS = 3
# Latest games with a closing line the home edge and the book weight are fitted on; each
# costs a pilot run.
BOOK_FIT_GAMES = 256
# The weekday, Monday 0, a week's refit falls due: Wednesday, once Monday night's game is in.
REFIT_WEEKDAY = 2
# Open-Meteo calls a refit may spend on the weather history: a week's games cost about 70,
# and the free tier's 10,000 a day are shared with the box's per-run capture.
REFIT_WEATHER_COST = 200
# Points a game the pilots' own expected totals may miss the book's closing totals by on
# average: they ran within 0.8 of them in each 2024-2026 replayed season.
MAX_OWN_MISS = 3.0
# Players a promoted share is pulled toward the share of those nobody sat ahead of: a cell
# nobody was promoted in promotes nobody.
PROMOTED_PRIOR = 5.0
# Report statuses that leave a player's game open; any other listed status sits him.
GAME_TIME_STATUSES = ("Questionable", "Doubtful")
# The statuses the injury report captures have held. One new to them sits its player too,
# which the health check asks someone to confirm.
KNOWN_STATUSES = (*GAME_TIME_STATUSES, "Out", "Injured Reserve", "Suspension")
# What a reader takes of nflverse's weekly injury reports.
REPORT_COLUMNS = ["season", "week", "team", "gsis_id", "report_status"]


def load(stat_data: Stats) -> League:
    """The league as the period store and the newest weekly table hold it."""
    with TABLE_PATH.open() as file:
        table = json.load(file)
    return as_league(load_history(*usage.read_store(), stat_data.gamelog), table)


def as_league(history: History, table: dict) -> League:
    """A league from its usage history and a table ``fit_tables`` built."""
    plays = {name: np.asarray(values) for name, values in table["plays"].items()}
    return League(history=history, tables=compile_tables(plays), rates=table["league"])


def update(stat_data: Stats) -> int:
    """Store the games played since the period store was last brought up to date.

    Returns:
        The gamelog's newest season, the one read anew.
    """
    season = int(stat_data.gamelog["season"].max())
    usage.update(season)
    return season


def due(stat_data: Stats, now: pd.Timestamp) -> str | None:
    """Why the weekly table wants a refit.

    It does where there is none, where its layout is not this code's, and each week: where
    it was fitted before the latest ``REFIT_WEEKDAY`` 00:00 UTC and the period store holds a
    game after its ``through``.

    Args:
        stat_data: The league's ``Stats``, its gamelog loaded.
        now: Naive UTC.

    Returns:
        The reason, or None while the table stands.
    """
    fitted = held_fit()
    if fitted is None:
        return "no table yet"
    if fitted["layout"] != TABLE_LAYOUT:
        return f"its layout is {fitted['layout']}, this code's {TABLE_LAYOUT}"
    fell_due = now.normalize() - pd.Timedelta(days=(now.weekday() - REFIT_WEEKDAY) % 7)
    if pd.Timestamp(fitted["fitted_at"]) >= fell_due:
        return None
    newest = load_history(*usage.read_store(), stat_data.gamelog).players["game_date"].max()
    if newest <= pd.Timestamp(fitted["through"]):
        return None
    return f"games through {newest:%Y-%m-%d} have come in, its fit read to {fitted['through']}"


def held_fit() -> dict | None:
    """What the weekly table held says of its fit (``fit_tables``' ``fitted``); None without one.

    A table written before its fit was stamped reads as layout 0, fitted at no known time.
    """
    table = _read_json(TABLE_PATH, None)
    return None if table is None else {"layout": 0, "fitted_at": None} | table["fitted"]


def stored_games() -> pd.DataFrame:
    """The games the period store holds, and whether the weather history holds each.

    Returns:
        ``game_id``, ``game_date`` and ``weather``; no rows before the first store.
    """
    columns = ["game_id", "game_date"]
    scores = read_parquet_safe(usage.PERIOD_SCORES_PATH, columns=columns).reindex(columns=columns)
    games = scores.drop_duplicates("game_id", ignore_index=True)
    return games.assign(
        game_date=pd.to_datetime(games["game_date"]),
        weather=games["game_id"].isin(history_weather("NFL").index),
    )


def refit(stat_data: Stats) -> None:
    """Bring the period store and the weather history up to date, and write a new weekly table.

    Raises:
        RefitRefused: nflverse gave no plays of a season read, the games end before those of
            the table held, or the engine's own game totals miss the book's by too much.
    """
    start = perf_counter()
    season = update(stat_data)
    try:
        logger.info(weather_history.backfill(("NFL",), max_cost=REFIT_WEATHER_COST))
    except (requests.RequestException, click.ClickException) as failure:
        logger.warning(f"[NFL] weather history not topped up, fitting on the stored: {failure}")
    history = load_history(*usage.read_store(), stat_data.gamelog)
    seasons = list(range(season - PLAY_SEASONS + 1, season + 1))
    pbp = load_plays(seasons)
    unplayed = sorted(set(seasons) - set(pbp["season"]))
    if unplayed:
        raise RefitRefused(f"nflverse gave no plays of {', '.join(map(str, unplayed))}")
    table = fit_tables(
        pbp, history, closing_lines(seasons), official_reports(seasons), history_weather("NFL")
    )
    fitted = table["fitted"]
    held = held_fit()
    if held and fitted["through"] < held["through"]:
        raise RefitRefused(
            f"the games read end {fitted['through']}, before the held table's {held['through']}"
        )
    if abs(fitted["own_miss"]) > MAX_OWN_MISS:
        raise RefitRefused(
            f"the engine's own game totals miss the book's by {fitted['own_miss']:+.2f} points "
            f"on average, more than {MAX_OWN_MISS}"
        )
    _atomic_write_json(table, TABLE_PATH)
    _record_settings(table)
    rates = table["league"]
    click.echo(
        f"[NFL] simulation tables: {len(pbp):,} plays of {seasons[0]} to {seasons[-1]}, "
        f"through {fitted['through']}; half-lives {rates['half_life']}; "
        f"home edge {rates['home_edge']:.3f}; book weight {rates['book_weight']:.2f}; "
        f"play shares {rates['play_share']}; weather {rates['weather']}; "
        f"fitted in {perf_counter() - start:.0f} s"
    )


def _record_settings(table: dict) -> None:
    """Add the settings ``table``'s fits chose to the record of every refit's."""
    fitted = table["fitted"]
    settings = fitted_settings(table["league"])
    stamp = pd.DataFrame(
        {
            "time": pd.Timestamp(fitted["fitted_at"]),
            "league": "NFL",
            "through": fitted["through"],
            "git_sha": fitted["git_sha"],
            "layout": fitted["layout"],
        },
        index=settings.index,
    )
    rows = pd.concat([stamp, settings], axis=1)
    record = pd.concat([read_parquet_safe(SIM_FITS_PATH), rows], ignore_index=True)
    _atomic_write_parquet(record, SIM_FITS_PATH)


def load_plays(seasons: list[int]) -> pd.DataFrame:
    """The nflverse play-by-play of ``seasons``: the columns the play tables are fitted on."""
    return pd.concat(
        [nflr.load_pbp(year).select(fit.COLUMNS).to_pandas() for year in seasons],
        ignore_index=True,
    )


def fit_tables(
    pbp: pd.DataFrame,
    history: History,
    lines: pd.DataFrame,
    reports: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> dict:
    """The table ``refit`` writes, from games that ``history`` and ``pbp`` hold alone.

    Args:
        pbp: nflverse play-by-play, ``fit.COLUMNS``.
        history: The usage history; a validation cuts it, and ``pbp``, at a date.
        lines: ``closing_lines`` of the history's games.
        reports: ``official_reports`` of its seasons.
        forecasts: ``stats.weather_features.history_weather``'s frame.

    Returns:
        ``plays`` (the play tables), ``league`` (its rates) and ``fitted``: the newest game
        date read (``through``), the plays read, when it was fitted (``fitted_at``, naive
        UTC) by what code (``git_sha``) in what ``layout``, and ``own_miss``: the points by
        which the engine's own expected total of a pilot game, at the fitted home edge,
        runs over the book's closing total on average.
    """
    last = history.players["game_date"].max()
    since = last - pd.DateOffset(years=FIT_YEARS)
    rates = baselines(history)
    rates |= fit_pulls(history, rates, since)
    recent = history.teams[history.teams["game_date"] >= since]
    by_side = recent.groupby("home")["points"].mean()
    rates["play_share"] = _play_shares(history, reports)
    rates["weather"] = weather.fit(history.teams, forecasts)
    plays = fit.fit(pbp, history.positions)
    # The pilots the edge is read off are run at none.
    rates["home_edge"] = 0.0
    league = League(history=history, tables=compile_tables(plays), rates=rates)
    gap = float(np.log(by_side[True] / by_side[False]) / 2)
    pilot_fits, own_miss = _strength_fits(league, lines, gap)
    rates |= pilot_fits
    return {
        "fitted": {
            "through": f"{last:%Y-%m-%d}",
            "plays": len(pbp),
            "fitted_at": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H:%M:%S}",
            "git_sha": git_sha(),
            "layout": TABLE_LAYOUT,
            "own_miss": own_miss,
        },
        "league": rates,
        "plays": {name: table.tolist() for name, table in plays.items()},
    }


def closing_lines(seasons: list[int]) -> pd.DataFrame:
    """Each game's closing line from the nflverse schedule.

    Returns:
        By ``game_id``: the book's implied ``away`` and ``home`` team totals, and
        ``home_win``, its chance the home team wins with the hold removed.
    """
    schedule = nflr.load_schedules(seasons).to_pandas()
    lined = schedule.dropna(subset=["spread_line", "total_line"]).set_index("game_id")
    price = lined[["away_moneyline", "home_moneyline"]]
    # An American price as the chance it implies, the book's hold still in it.
    implied = price.abs().where(price < 0, 100.0) / (price.abs() + 100.0)
    return pd.DataFrame(
        {
            "away": (lined["total_line"] - lined["spread_line"]) / 2,
            "home": (lined["total_line"] + lined["spread_line"]) / 2,
            "home_win": implied["home_moneyline"] / implied.sum(axis=1),
        }
    )


def official_reports(seasons: list[int]) -> pd.DataFrame:
    """The NFL's weekly injury reports of ``seasons`` under the history's team codes and player ids.

    Returns:
        ``season``, ``week``, ``team``, ``player id`` and ``status``: None for a player a
        report names without one, as it does one limited in practice and cleared to play.
    """
    reports = nflr.load_injuries(seasons).select(REPORT_COLUMNS).to_pandas()
    return reports.assign(team=reports["team"].replace(usage.TEAM_CODES)).rename(
        columns={"gsis_id": "player id", "report_status": "status"}
    )


def _play_shares(history: History, reports: pd.DataFrame) -> dict:
    """How often a player a roster lists went on to play, by what the report said of him.

    A player counts toward each of his team's next ``RECENT_GAMES`` games after one he took
    the field in, until he does so for another team: the games ``roster.listed`` lists him
    for. Only games of the weeks ``reports`` hold count: in any other, a player a report
    ruled out would pass for one it never named.

    Returns:
        ``listed``: by game-time status, the share who played. ``unlisted``: the same for
        the players no report gave a status, by ``roster.games_since``, 1 first; 0 where
        nobody has been that long gone. ``last_game``: the same for those of them in their
        team's last game, by the tier of their part in it (``history.tiers``); a tier nobody
        was in reads the share of them all. Those three leave out an unlisted player a named
        teammate ahead of whom sat (``roster.named_ahead``); ``promoted`` holds ``unlisted``
        and ``last_game`` for them, each pulled toward the share above it by
        ``PROMOTED_PRIOR`` players.
    """
    slot = ["season", "week", "team"]
    teams = history.teams
    numbered = teams[[*slot, "game_date"]].assign(number=teams.groupby("team").cumcount())
    fielded = history.players[[*slot, "player id", "tier", "position"]].merge(numbered, on=slot)
    following = fielded.groupby("player id")[["team", "game_date"]].shift(-1)
    fielded = fielded.assign(next_team=following["team"], next_date=following["game_date"])
    ahead = pd.concat(
        [
            fielded.assign(number=fielded["number"] + since, since=since)
            for since in range(1, RECENT_GAMES + 1)
        ]
    ).drop(columns=["season", "week", "game_date"])
    # His latest game for the team is the one fewest games back.
    ahead = ahead.sort_values("since").drop_duplicates(["player id", "team", "number"])
    listed = ahead.merge(numbered, on=["team", "number"])
    moved = (listed["next_team"] != listed["team"]) & (listed["next_date"] < listed["game_date"])
    reported = reports[["season", "week"]].drop_duplicates()
    listed = listed[~moved].merge(reported, on=["season", "week"])
    listed = listed.merge(
        reports.drop_duplicates([*slot, "player id"]), on=[*slot, "player id"], how="left"
    )
    again = fielded.set_index(["player id", "team", "number"]).index
    listed["played"] = listed.set_index(["player id", "team", "number"]).index.isin(again)
    listed["named"] = listed["status"].notna()
    waits = roster.named_ahead(listed, ["team", "number"])
    sat = ~listed["played"].to_numpy()[waits["ahead"]]
    promoted = listed.index.isin(waits.loc[sat, "behind"])
    (by_since, by_tier), (promoted_since, promoted_tier) = (
        (
            rows.groupby("since")["played"]
            .agg(["sum", "count"])
            .reindex(range(1, RECENT_GAMES + 1), fill_value=0),
            rows[rows["since"] == 1]
            .groupby("tier")["played"]
            .agg(["sum", "count"])
            .reindex(range(TIERS), fill_value=0),
        )
        for rows in (listed[~listed["named"] & ~promoted], listed[~listed["named"] & promoted])
    )
    unlisted = (by_since["sum"] / by_since["count"]).fillna(0.0)
    last_game = (by_tier["sum"] / by_tier["count"]).fillna(unlisted[1])
    named = listed[listed["status"].isin(GAME_TIME_STATUSES)]
    return {
        "listed": named.groupby("status")["played"].mean().to_dict(),
        "unlisted": unlisted.tolist(),
        "last_game": last_game.tolist(),
        "promoted": {
            "unlisted": shrunk(
                promoted_since["sum"], promoted_since["count"], unlisted, PROMOTED_PRIOR
            ).tolist(),
            "last_game": shrunk(
                promoted_tier["sum"], promoted_tier["count"], last_game, PROMOTED_PRIOR
            ).tolist(),
        },
    }


def _strength_fits(
    league: League, lines: pd.DataFrame, gap: float
) -> tuple[dict[str, float], float]:
    """The home edge and the weight on the book's team totals, off pilots of the latest lined games.

    Each game is run as a pilot at no home edge. Read at an edge, the pilots say how far it
    parts home and away points, which gives the edge that parts them as the league's games
    did (``anchor.fit_edge``). Read at that edge they are the engine's own expectation, set
    beside each closing line and the score played (``anchor.fit_book_weight``).

    Args:
        league: The league, its ``home_edge`` at 0.
        lines: ``closing_lines`` of its games.
        gap: Half the log of home points over away points in the league's games.

    Returns:
        ``home_edge`` and ``book_weight``, and the engine's own expected total of a pilot
        game at that edge less the book's closing total, in points, on average.
    """
    teams = league.history.teams
    lined = teams[teams["game_id"].isin(lines.index)]
    games = games_of(lined)[-BOOK_FIT_GAMES:]
    pilots = [
        simulate(
            build_inputs(league, game, past_roster(league.history, game)),
            anchor.PILOT_SIMS,
            key_rng(SEED, game.game_id),
        )
        for game in tqdm(games, desc="NFL strength fits", unit="game")
    ]
    edge = anchor.fit_edge(pilots, gap)
    weights = [anchor.weigh(pilot.tilt, edge * anchor.EDGE_BY_TEAM) for pilot in pilots]
    ids = [game.game_id for game in games]
    played = lined.pivot(index="game_id", columns="home", values="points").loc[ids].to_numpy()
    scores = [pilot.score for pilot in pilots]
    quoted = lines.loc[ids, ["away", "home"]].to_numpy()
    book_weight = anchor.fit_book_weight(scores, weights, quoted, played)
    own = np.array([weight @ score for weight, score in zip(weights, scores, strict=True)])
    own_miss = float((own - quoted).sum(axis=1).mean())
    return {"home_edge": edge, "book_weight": book_weight}, own_miss
