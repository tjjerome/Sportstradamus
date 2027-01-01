"""The validation: the command that walks a league's past games, and its tables.

The tables are ``gates.summarize``'s, so each row is the scorecard's reading of its rows:
``error`` is the simulated mean less the result, ``brier-book`` the Brier score at the line
less the book's with its interval, ``star z`` and ``bench z`` the size of the mean error
among the top tenth and the bottom quarter of players by their usual, in spreads of their
results, ``pit ks`` how far the results lie from even across their simulated distributions,
and ``cov50`` and ``cov80`` how often a result falls in the middle half and four fifths.
"""

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import click
import numpy as np
import pandas as pd
from tabulate import tabulate

from sportstradamus import simulation
from sportstradamus.helpers.io import market_file_slug
from sportstradamus.simulation import gates, render
from sportstradamus.simulation.baseball import walk as baseball_walk
from sportstradamus.simulation.basketball import walk as basketball_walk
from sportstradamus.simulation.football import walk as football_walk
from sportstradamus.simulation.hockey import walk as hockey_walk

# Each league's validation module: ``walk`` (its past games replayed), ``played`` (what
# happened in a stored game), ``MARKS`` (its yes-or-no readings of a score),
# ``SCORED_SINCE`` (the first day a validation scores unless told otherwise) and
# ``TEAM_RATES`` (the team metrics ``drift`` reads off a replay's boxes).
WALKS = {
    "NFL": football_walk,
    "NBA": basketball_walk.WALKS["NBA"],
    "NHL": hockey_walk,
    "MLB": baseball_walk,
    "WNBA": basketball_walk.WALKS["WNBA"],
}
DAY = click.DateTime(["%Y-%m-%d"])
# The columns of ``gates.summarize`` a table shows, under the headers it shows them by.
COLUMNS = {
    "n": "n",
    "mean_result": "result",
    "mean_error": "error",
    "mae": "mae",
    "mae_usual": "mae usual",
    "crps": "crps",
    "g1_brier_diff_mean": "brier-book",
    "g1_brier_diff_ci_lo": "lo",
    "g1_brier_diff_ci_hi": "hi",
    "g2_star_z": "star z",
    "g3_bench_z": "bench z",
    "g4_pit_ks": "pit ks",
    "central50_coverage": "cov50",
    "central80_coverage": "cov80",
    "g5_ece_debiased": "ece",
}
# A chance is kept this far from 0 and 1 before its log is taken.
LOG_FLOOR = 1e-6


@click.command(name="validate")
@click.argument("league", type=click.Choice(sorted(WALKS)))
@click.option(
    "--start",
    "since",
    type=DAY,
    help="The first game date to score. Default: the first day of the league's standing "
    "validation.",
)
@click.option("--end", "until", type=DAY, help="The last game date to score. Default: today.")
@click.option(
    "--out",
    type=click.Path(file_okay=False, path_type=Path),
    help="Write the walk's frames here as parquet, and each market's posted lines as a CSV.",
)
@click.option(
    "--listed",
    is_flag=True,
    help="Replay each game on the roster its injury report implied, not on who appeared.",
)
def validation_report(
    league: str, since: datetime | None, until: datetime | None, out: Path | None, listed: bool
) -> None:
    """Replay past games, each on tables fitted before it, and score the simulation."""
    walks = WALKS[league]
    first = pd.Timestamp(since or walks.SCORED_SINCE)
    last = pd.Timestamp(until or pd.Timestamp.now().normalize())
    frames = walks.walk(first, last, simulation.LEAGUES[league].stats().gamelog, listed)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, frame in frames.items():
            frame.to_parquet(out / f"{name}.parquet")
        for market, rows in frames["posted"].groupby("market"):
            rows.to_csv(out / f"{market_file_slug(league, market)}.csv", index=False)
    roster = "the roster its injury report implied" if listed else "the players who appeared"
    click.echo(
        render.banner(
            league,
            [
                "validation",
                f"{league}  {first:%Y-%m-%d} to {last:%Y-%m-%d}",
                f"each game on {roster}",
            ],
        )
    )
    click.echo("\n" + validation(frames, league))


def validation(frames: Mapping[str, pd.DataFrame], league: str) -> str:
    """The validation's tables.

    Args:
        frames: ``validate.replay``'s frames over a walk's games.
        league: League code.
    """
    lines = frames["lines"].assign(
        Player=frames["lines"]["game_id"],
        QuoteAuthenticity=np.where(frames["lines"]["Odds"].notna(), "authentic", None),
    )
    players = frames["players"]
    tables = [
        _run(frames["games"]),
        "game lines (run own: the engine's own rating; run book: weighed to the book)\n"
        + _table(gates.summarize(lines, ["market", "segment", "run"], league), 3),
        _moneyline(lines),
        "player stats, every player-game with a year of games behind it\n"
        + _table(gates.summarize(players[players["MeanYr"] > 0], ["segment", "market"], league), 2),
    ]
    # A span before the first cached matrix (the NBA's 2024-25) has no posted line to read.
    if frames["posted"].empty:
        return "\n\n".join([*tables, "posted lines: none in these games"])
    posted = frames["posted"].drop_duplicates(["Player", "Date", "market", "Line"])
    priced = posted.dropna(subset="P")
    tables.append(
        f"posted lines: {len(posted):,} rows, {len(posted) - len(priced):,} the simulation "
        "could not price\n"
        + _table(gates.summarize(priced, ["market"], league).sort_values("n", ascending=False), 1)
    )
    return "\n\n".join(tables)


def _table(summary: pd.DataFrame, keys: int) -> str:
    """A ``gates.summarize`` frame as text: its ``keys`` naming columns, then ``COLUMNS``."""
    shown = [name for name in COLUMNS if name in summary.columns]
    table = summary[[*summary.columns[:keys], *shown]].rename(columns=COLUMNS)
    return tabulate(table, headers="keys", tablefmt="simple", floatfmt=".3f", showindex=False)


def _run(games: pd.DataFrame) -> str:
    """How the walk ran: its games, the seconds a game took and how the weights met the book."""
    each = games.drop_duplicates("game_id")
    lined = games.dropna(subset="book")
    seconds = each[["seconds own", "seconds book", "seconds read"]].mean()
    by_game = lined.groupby("game_id")
    even = by_game["even"].first() - by_game["book"].sum()
    over = lined["mean"] - lined["book"]
    total = over.groupby(lined["game_id"]).sum()
    spread = over.where(lined["side"] == "home", -over).groupby(lined["game_id"]).sum()
    apart = lined["own"] - lined["book"]
    return (
        f"{len(each):,} games; seconds a game: {seconds['seconds own']:.2f} at the engine's own "
        f"rating, {seconds['seconds book']:.2f} weighed to the book, "
        f"{seconds['seconds read']:.2f} read\n"
        f"weight on the book's team totals: least {lined['book_weight'].min():.2f}, "
        f"most {lined['book_weight'].max():.2f}\n"
        f"weighed games' even total against the book's total: largest gap "
        f"{even.abs().max():.3f}; mean spread against the book's: largest gap "
        f"{spread.abs().max():.3f}; mean total over the book's: {total.mean():+.2f}\n"
        f"effective number of games: least {lined['effective'].min():,.0f}, "
        f"middle {lined['effective'].median():,.0f}\n"
        f"the engine's own team total less the book's: mean {apart.mean():+.2f}, "
        f"mean size {apart.abs().mean():.2f}"
    )


def _moneyline(lines: pd.DataFrame) -> str:
    """The win chance beside the book's own, by run: Brier score and log loss."""
    money = lines[(lines["market"] == "moneyline") & (lines["segment"] == "full")]
    rows = []
    for run, games in money.dropna(subset="Odds").groupby("run"):
        won = np.where(games["Result"] == 0, 0.5, games["Result"] > 0)
        chances = {"simulation": games["P"], "book": 1 - games["Odds"]}
        row = {"run": run, "n": len(games)}
        for name, quoted in chances.items():
            chance = quoted.clip(LOG_FLOOR, 1 - LOG_FLOOR)
            row[f"brier {name}"] = np.mean((chance - won) ** 2)
            row[f"log loss {name}"] = -np.mean(
                won * np.log(chance) + (1 - won) * np.log(1 - chance)
            )
        rows.append(row)
    return "home win chance beside the book's\n" + tabulate(
        rows, headers="keys", tablefmt="simple", floatfmt=".4f"
    )
