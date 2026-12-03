"""What a run reads to simulate NFL games, and the weekly fit that writes it.

``load`` joins the period store (``usage.update``, nightly) with the table ``refit`` writes
each week: the play tables, the league's rates, the fitted half-lives and priors, the home
edge, the share of games a questionable or doubtful player plays, and the weight on the
book's team totals.
"""

import json

import click
import nflreadpy as nflr
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from tqdm import tqdm

from sportstradamus.collectors.tabular import PLAYER_DATA_BASE
from sportstradamus.helpers import key_rng
from sportstradamus.helpers.io import LEAGUES_DIR, _atomic_write_json
from sportstradamus.simulation import anchor
from sportstradamus.simulation.football import fit, usage
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import (
    RECENT_GAMES,
    History,
    baselines,
    games_of,
    load_history,
    past_roster,
)
from sportstradamus.simulation.football.inputs import League, build_inputs
from sportstradamus.simulation.football.priors import fit_pulls
from sportstradamus.simulation.football.tables import compile_tables
from sportstradamus.simulation.run import SEED
from sportstradamus.stats.availability import stored_lists
from sportstradamus.stats.base import Stats

TABLE_PATH = LEAGUES_DIR / "nfl" / "sim_tables.json"
# Seasons of play-by-play behind the play tables: enough plays for their sparse cells, few
# enough that the game they describe is today's.
PLAY_SEASONS = 6
# Years of games the half-lives, priors and home edge are read off.
FIT_YEARS = 3
# Latest games with a closing line the book weight is fitted on; each costs a pilot run.
BOOK_FIT_GAMES = 256
# Report statuses that leave a player's game open; any other listed status sits him.
GAME_TIME_STATUSES = ("Questionable", "Doubtful")
# What the fit reads of the NFL's stored weekly injury reports.
REPORT_COLUMNS = ["season", "week", "team", "gsis_id", "report_status"]


def load(gamelog: pd.DataFrame) -> League:
    """The league as the period store and the newest weekly table hold it."""
    with TABLE_PATH.open() as file:
        table = json.load(file)
    stored = (pd.read_parquet(path) for path in (usage.PERIODLOG_PATH, usage.PERIOD_SCORES_PATH))
    return as_league(load_history(*stored, gamelog), table)


def as_league(history: History, table: dict) -> League:
    """A league from its usage history and a table ``fit_tables`` built."""
    plays = {name: np.asarray(values) for name, values in table["plays"].items()}
    return League(history=history, tables=compile_tables(plays), rates=table["league"])


def refit(stat_data: Stats) -> None:
    """Bring the period store up to date, fit the NFL's weekly table and write it."""
    season = int(stat_data.gamelog["season"].max())
    usage.update(season)
    stored = (pd.read_parquet(path) for path in (usage.PERIODLOG_PATH, usage.PERIOD_SCORES_PATH))
    history = load_history(*stored, stat_data.gamelog)
    seasons = list(range(season - PLAY_SEASONS + 1, season + 1))
    pbp = pd.concat(
        [nflr.load_pbp(year).select(fit.COLUMNS).to_pandas() for year in seasons],
        ignore_index=True,
    )
    reports = stored_lists("NFL", PLAYER_DATA_BASE, REPORT_COLUMNS)
    table = fit_tables(pbp, history, closing_lines(seasons), reports)
    _atomic_write_json(table, TABLE_PATH)
    rates = table["league"]
    click.echo(
        f"[NFL] simulation tables: {len(pbp):,} plays of {seasons[0]} to {seasons[-1]}, "
        f"through {table['fitted']['through']}; half-lives {rates['half_life']}; "
        f"home edge {rates['home_edge']:.3f}; book weight {rates['book_weight']:.2f}; "
        f"play shares {rates['play_share']}"
    )


def fit_tables(
    pbp: pd.DataFrame, history: History, lines: pd.DataFrame, reports: pd.DataFrame
) -> dict:
    """The table ``refit`` writes, from games that ``history`` and ``pbp`` hold alone.

    Args:
        pbp: nflverse play-by-play, ``fit.COLUMNS``.
        history: The usage history; a validation cuts it, and ``pbp``, at a date.
        lines: ``closing_lines`` of the history's games.
        reports: ``REPORT_COLUMNS`` of the NFL's stored injury reports.
    """
    last = history.players["game_date"].max()
    since = last - pd.DateOffset(years=FIT_YEARS)
    rates = baselines(history)
    rates |= fit_pulls(history, rates, since)
    recent = history.teams[history.teams["game_date"] >= since]
    by_side = recent.groupby("home")["points"].mean()
    rates["home_edge"] = float(np.log(by_side[True] / by_side[False]) / 2)
    rates["play_share"] = _play_shares(history, reports)
    plays = fit.fit(pbp, history.positions)
    league = League(history=history, tables=compile_tables(plays), rates=rates)
    rates["book_weight"] = _book_weight(league, lines)
    return {
        "fitted": {"through": f"{last:%Y-%m-%d}", "plays": len(pbp)},
        "league": rates,
        "plays": {name: table.tolist() for name, table in plays.items()},
    }


def closing_lines(seasons: list[int]) -> pd.DataFrame:
    """Each game's closing line from the nflverse schedule.

    Returns:
        By ``game_id``: the book's implied ``away`` and ``home`` team totals, and the two
        American moneylines.
    """
    schedule = nflr.load_schedules(seasons).to_pandas()
    lined = schedule.dropna(subset=["spread_line", "total_line"]).set_index("game_id")
    return pd.DataFrame(
        {
            "away": (lined["total_line"] - lined["spread_line"]) / 2,
            "home": (lined["total_line"] + lined["spread_line"]) / 2,
            "away_moneyline": lined["away_moneyline"],
            "home_moneyline": lined["home_moneyline"],
        }
    )


def _play_shares(history: History, reports: pd.DataFrame) -> dict[str, float]:
    """Share of his games a player listed questionable, or doubtful, went on to play.

    Playing is read as a touch in the game, which tells a regular who played from one who
    sat and says little of a reserve, who can play a game through without one. So a listing
    counts by how many of his team's last ``RECENT_GAMES`` games the player had a touch in,
    and not at all where he had none: the roster would not list him either.
    """
    slot = ["season", "week", "team"]
    teams = history.teams
    numbered = teams[slot].assign(number=teams.groupby("team").cumcount())
    touched = history.players.merge(numbered, on=slot)[["player id", "team", "number"]]
    listed = reports[reports["report_status"].isin(GAME_TIME_STATUSES)]
    listed = listed.assign(team=listed["team"].replace(usage.TEAM_CODES)).merge(numbered, on=slot)
    near = listed.merge(
        touched, left_on=["gsis_id", "team"], right_on=["player id", "team"], suffixes=("", " of")
    )
    back = near["number"] - near["number of"]
    listing = (
        near.assign(played=back == 0, recent=back.between(1, RECENT_GAMES))
        .groupby([*slot, "gsis_id", "report_status"], as_index=False)[["played", "recent"]]
        .sum()
    )
    by_status = listing.assign(played=listing["played"] * listing["recent"]).groupby(
        "report_status"
    )
    return (by_status["played"].sum() / by_status["recent"].sum()).to_dict()


def _book_weight(league: League, lines: pd.DataFrame) -> float:
    """The weight on the book's team totals under which the latest scores were best foretold.

    Each game is run as a pilot for the engine's own expectation; the weight is the one
    whose blend of that and the closing line (``anchor.target_scores``) misses the scores
    played by the least squares.
    """
    teams = league.history.teams
    lined = teams[teams["game_id"].isin(lines.index)]
    games = games_of(lined)[-BOOK_FIT_GAMES:]
    own = np.array(
        [
            simulate(
                build_inputs(league, game, past_roster(league.history, game)),
                anchor.PILOT_SIMS,
                key_rng(SEED, game.game_id),
            ).score.mean(axis=0)
            for game in tqdm(games, desc="NFL book weight", unit="game")
        ]
    )
    ids = [game.game_id for game in games]
    played = lined.pivot(index="game_id", columns="home", values="points").loc[ids].to_numpy()
    book = lines.loc[ids, ["away", "home"]].to_numpy()
    found = minimize_scalar(
        lambda weight: ((played - anchor.target_scores(own, book, weight)) ** 2).sum(),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    return float(found.x)
