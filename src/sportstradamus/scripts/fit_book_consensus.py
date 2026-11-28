"""Fit the sportsbooks' consensus weights: ``data/config/book_consensus.json``.

For each league, every book's last pre-game quote at each rung it posted (the archive's
``ladder`` table) is graded with the gamelog's stat, and ``book_consensus.fit`` estimates the
league's weights from its last three months of play. Dev-side: it reads the whole ladder and
every league's gamelog and game starts, and opens the archive read-only. Run it beside the
weekly retrain, after a sync from production, and commit the table:

    sportstradamus admin fit-book-consensus
"""

from __future__ import annotations

import importlib.resources as pkg_resources
import json
import os
from pathlib import Path

import click
import duckdb
import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus import book_consensus, data
from sportstradamus.book_stamp import BOOK_MAX_AGE
from sportstradamus.helpers import remove_accents
from sportstradamus.helpers.io import read_gamelog
from sportstradamus.helpers.training_quotes import DFS_PLATFORM_BOOKS
from sportstradamus.stats import StatsMLB, StatsNBA, StatsNFL, StatsNHL, StatsWNBA
from sportstradamus.stats.game_starts import game_starts

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_ARCHIVE = os.environ.get("SPORTSTRADAMUS_ARCHIVE_DB") or str(
    _REPO_ROOT / "archive" / "archive.duckdb"
)
_TABLE_PATH = Path(str(pkg_resources.files(data) / "config" / "book_consensus.json"))
_LEAGUE_CLASSES = {
    "MLB": StatsMLB,
    "NBA": StatsNBA,
    "NFL": StatsNFL,
    "NHL": StatsNHL,
    "WNBA": StatsWNBA,
}
# A table's values are written to this many places: a price moves under 1e-4.
_PLACES = 4

_LAST_QUOTES = """
    SELECT market, game_date, entity, book, line, p_over, observed_at FROM (
        SELECT l.market, l.game_date, l.entity, l.book, l.line, l.p_over, l.observed_at,
               row_number() OVER (
                   PARTITION BY l.market, l.game_date, l.entity, l.book, l.line
                   ORDER BY l.observed_at DESC
               ) AS newest_first
        FROM ladder l
        JOIN player_starts s ON CAST(l.game_date AS DATE) = s.game_date AND l.entity = s.entity
        WHERE l.league = $league AND l.observed_at < s.start
          AND NOT list_contains($dfs, l.book)
    ) WHERE newest_first = 1
"""


def graded_quotes(connection: duckdb.DuckDBPyConnection, league: str) -> pd.DataFrame:
    """Each book's last pre-game quote at every rung of a league's props, with its outcome.

    A quote more than ``BOOK_MAX_AGE`` older than the newest at its prop is dropped, as the
    scoring run drops it, and so is a rung priced above a lower rung of the same book. A
    market the gamelog holds no column for, a game with no stored start and a push are left
    out.

    Returns:
        ``book_consensus.fit``'s frame (``line_id``, ``market``, ``book``, ``p_over``,
        ``hit``) with each quote's ``line`` and ``game_date``.
    """
    keys = _LEAGUE_CLASSES[league]().log_strings
    log = read_gamelog(league.lower())["gamelog"]
    games = pd.DataFrame(
        {
            "entity": log[keys["player"]].map(remove_accents).to_numpy(),
            "game_date": pd.to_datetime(log[keys["date"]].astype(str).str[:10]).dt.date,
            "game_id": log[keys["game"]].astype(str).to_numpy(),
        }
    )
    quoted_dates = connection.execute(
        "SELECT DISTINCT game_date FROM ladder WHERE league = $league", {"league": league}
    ).df()["game_date"]
    # A player's first game on a date is the one a training row is keyed by. Only dates the
    # ladder holds are asked of the start store, which fetches the games it lacks.
    kept = (
        ~games.duplicated(["entity", "game_date"]) & games["game_date"].isin(quoted_dates.dt.date)
    ).to_numpy()
    games, log = games[kept], log[kept]
    starts = game_starts(league, games.rename(columns={"game_date": "date"}))
    player_starts = games.assign(start=games["game_id"].map(starts)).dropna(subset="start")
    connection.register("player_starts", player_starts[["entity", "game_date", "start"]])
    quotes = connection.execute(
        _LAST_QUOTES, {"league": league, "dfs": sorted(DFS_PLATFORM_BOOKS)}
    ).df()
    connection.unregister("player_starts")

    prop = ["market", "game_date", "entity"]
    newest = quotes.groupby(prop)["observed_at"].transform("max")
    quotes = quotes[newest - quotes["observed_at"] <= BOOK_MAX_AGE]
    # A book's chance falls as its line rises, so a rung priced above a lower rung of the same
    # book is not a price. Until 2026-11 the collector read a price of 100.0 or longer as
    # American odds and stored it near a third (2.5 goals at .27, three home runs at .31).
    quotes = quotes.sort_values("line")
    quotes = quotes[quotes["p_over"] == quotes.groupby([*prop, "book"])["p_over"].cummin()]
    markets = [market for market in quotes["market"].unique() if market in log.columns]
    stats = (
        log[markets]
        .assign(entity=games["entity"].to_numpy(), game_date=games["game_date"].to_numpy())
        .melt(["entity", "game_date"], var_name="market", value_name="stat")
        .dropna(subset="stat")
    )
    graded = quotes.assign(game_date=pd.to_datetime(quotes["game_date"]).dt.date).merge(
        stats, on=prop
    )
    graded = graded[graded["stat"] != graded["line"]]
    return graded.assign(
        line_id=graded.groupby([*prop, "line"]).ngroup(),
        hit=(graded["stat"] > graded["line"]).astype(float),
    )[["line_id", "market", "line", "book", "p_over", "hit", "game_date"]]


@click.command()
@click.option(
    "--league",
    "leagues",
    multiple=True,
    type=click.Choice(sorted(_LEAGUE_CLASSES)),
    help="Fit only these leagues (repeatable); needs --out.",
)
@click.option(
    "--archive",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=_DEFAULT_ARCHIVE,
    help="Odds archive, opened read-only (default: $SPORTSTRADAMUS_ARCHIVE_DB or the "
    "repository's archive/archive.duckdb).",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Where to write the tables (default: the committed data/config/book_consensus.json).",
)
def main(leagues: tuple[str, ...], archive: Path, out: Path | None) -> None:
    """Fit each league's sportsbook weights on its last three months of graded quotes."""
    if leagues and out is None:
        raise click.UsageError(
            "--league needs --out: a partial file would leave every other league without a table"
        )
    connection = duckdb.connect(str(archive), read_only=True)
    fitted, tables = {}, {}
    for league in tqdm(leagues or sorted(_LEAGUE_CLASSES), desc="fitting consensus weights"):
        quotes = graded_quotes(connection, league)
        if quotes.empty:
            # A fit on nothing names no book, and the stamp reads the unnamed books' weight.
            raise click.ClickException(f"{league}: no graded quotes, so no table is written")
        recent = book_consensus.recent_play(quotes)
        table = book_consensus.fit(recent)
        tables[league] = json.loads(
            json.dumps(table), parse_float=lambda text: round(float(text), _PLACES)
        )
        fitted[league] = {
            "from": str(recent["game_date"].min()),
            "through": str(recent["game_date"].max()),
            "lines": int(recent["line_id"].nunique()),
        }
        weights = np.exp(pd.DataFrame(table["book"], index=["two-sided", "one-sided"]).T)
        print(
            f"{league}: {fitted[league]['lines']:,} prop-lines, {fitted[league]['from']} to "
            f"{fitted[league]['through']}; each book's weight before its market tilts:\n"
            f"{weights.round(2).to_string()}"
        )
    connection.close()
    out = out or _TABLE_PATH
    out.write_text(json.dumps({"fitted": fitted, "leagues": tables}, indent=1))
    print(f"wrote {len(tables)} leagues to {out}")
