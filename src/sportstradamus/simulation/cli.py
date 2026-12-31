"""``sportstradamus simulate``: one game's report, a day's slate, and the validation.

The commands only read. None writes a gamelog, the archive, or the stored simulations a
scoring run reads, so a report can be run beside any cron job.
"""

import os
from datetime import datetime

import click
import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus import simulation
from sportstradamus.helpers import Archive
from sportstradamus.simulation import anchor, render, report, store
from sportstradamus.simulation.draws import GameDraws, stat_weights
from sportstradamus.simulation.inputs import (
    GAME_DAY_ZONE,
    Game,
    book_totals,
    line_quotes,
    margin_of,
)
from sportstradamus.simulation.run import (
    N_SIMS,
    SEED,
    Simulated,
    anchored,
    read_game,
    simulate_game,
)
from sportstradamus.simulation.validate import SEGMENTS, Past
from sportstradamus.training.markets import ALL_MARKETS

_BASKETBALL_HEADLINES = {"MIN": 5, "PTS": 5, "REB": 4, "AST": 4, "FG3M": 3}
# The markets a game's report lists by team, with how many of a team's players each.
HEADLINES = {
    "NFL": {
        "passing yards": 1,
        "passing tds": 1,
        "rushing yards": 2,
        "receiving yards": 4,
        "receptions": 4,
        "tds": 4,
    },
    "NBA": _BASKETBALL_HEADLINES,
    "NHL": {"goals": 4, "shots": 5, "points": 4, "hits": 3, "blocked": 3, "saves": 1},
    "MLB": {
        "hits": 4,
        "total bases": 4,
        "home runs": 3,
        "runs": 3,
        "pitcher strikeouts": 1,
        "pitching outs": 1,
    },
    "WNBA": _BASKETBALL_HEADLINES,
}
# A slate lists this many leaders of each headline market.
SLATE_LEADERS = 5
# A game already played is read as of this long into its day (UTC): before any kickoff or
# first pitch, with the reports of the days before in hand.
MORNING = pd.Timedelta(hours=12)
LEAGUE = click.Choice(sorted(simulation.LEAGUES))
AT = click.option(
    "--at",
    # To the minute, as a report prints its moment, or to the second, as history stamps a run.
    type=click.DateTime(["%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"]),
    help="Read as of this moment, UTC. Default: now, or the morning of a day that has come.",
)


@click.group()
def simulate() -> None:
    """Game simulations: one game's report, a day's slate, and the validation."""
    # A report must never hold the lock a cron job writes the archive under.
    os.environ["SPORTSTRADAMUS_ARCHIVE_READ_ONLY"] = "1"


simulate.add_command(report.validation_report)


@simulate.command(name="game")
@click.argument("league", type=LEAGUE)
@click.argument("matchup")
@click.option(
    "--date", "day", type=report.DAY, help="The game's date. Default: the matchup's next game."
)
@AT
@click.option("--sims", default=N_SIMS, show_default=True, help="Simulated games.")
@click.option(
    "--seed", default=SEED, show_default=True, help="Another seed shows the simulation's noise."
)
@click.option(
    "--no-book", is_flag=True, help="Leave out the books' totals: the engine's own rating."
)
@click.option(
    "--stored",
    "read_stored",
    is_flag=True,
    help="Report the simulation the board last read, and simulate nothing.",
)
@click.option(
    "--player",
    "players",
    multiple=True,
    help="A player to drill into. Twice, each with --market and --line: the chance of both.",
)
@click.option("--market", "markets", multiple=True, help="The market of the --player it follows.")
@click.option("--line", "lines", multiple=True, type=float, help="The line to price it at.")
@click.option(
    "--segment",
    type=click.Choice(list(SEGMENTS)),
    default="full",
    show_default=True,
    help="Price a --line on the full game or its first segment (half, period or inning).",
)
def game_report(
    league: str,
    matchup: str,
    day: datetime | None,
    at: datetime | None,
    sims: int,
    seed: int,
    no_book: bool,
    read_stored: bool,
    players: tuple[str, ...],
    markets: tuple[str, ...],
    lines: tuple[float, ...],
    segment: str,
) -> None:
    """One game's simulation. MATCHUP is AWAY@HOME in the gamelog's team codes."""
    if len(markets) != len(lines) or len(markets) not in (0, len(players)):
        raise click.UsageError("give each --player its --market and --line, or none of them any")
    module = simulation.LEAGUES[league]
    stats = module.stats()
    game = _find(module.games(stats), matchup, day)
    moment, loaded = _as_of(module, stats, game.date, at)
    inputs = module.inputs(loaded, game, moment)
    quotes = line_quotes(Archive(), league, {game.date})
    margin = margin_of(loaded.rates)
    book = None if no_book else book_totals(quotes, game, moment, module.TEAM_TOTAL_BAND, margin)
    weight = loaded.rates["book_weight"]
    if read_stored:
        simulated, source = _stored(game, inputs, book, weight)
    else:
        simulated = simulate_game(module.simulate, inputs, game, book, weight, sims, seed)
        source = f"simulated afresh, seed {seed}"
    draws = simulated.draws
    walks = report.WALKS[league]
    past = walks.played(loaded, game, draws.players)
    own = ", ".join(
        f"{team} {points:.1f}" for team, points in zip(draws.teams, simulated.own, strict=True)
    )
    click.echo(
        render.banner(
            league,
            [
                "game simulation",
                f"{league}  {game.date:%a %Y-%m-%d}  {len(simulated.weights):,} simulated games",
                f"as of {moment:%Y-%m-%d %H:%M} UTC  {source}",
                f"worth {anchor.effective_number(simulated.weights):,.0f} at the line; "
                f"own rating {own}",
            ],
        )
    )
    click.echo(render.scoreboard(simulated, book, walks.MARKS, past) + "\n")
    click.echo(_detail(simulated, players, markets, lines, SEGMENTS[segment], past))


def _as_of(module, stats, day: pd.Timestamp, at: datetime | None) -> tuple:
    """The moment a day's games are read at, and the league as a run of that hour held it.

    The moment is ``at``, else now, and once the day has come its morning: a game already
    played is read as it stood before it, never with what followed.
    """
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    moment = pd.Timestamp(at or min(now, day + MORNING))
    # The games stored by the moment's night, as a scoring run of that hour held them.
    stored_through = (moment - simulation.NIGHTLY_STORE_LAG).normalize()
    return moment, module.as_of(module.load(stats), min(day, stored_through))


def _stored(
    game: Game, inputs, book: np.ndarray | None, book_weight: float
) -> tuple[Simulated, str]:
    """The game's stored simulation weighed to the line, and how it stands to its inputs."""
    kept = store.read(game)
    if kept is None:
        raise click.ClickException(f"no simulation of {game.away}@{game.home} is stored")
    stands = kept.fingerprint == store.fingerprint(inputs)
    standing = "its inputs stand" if stands else "behind its news"
    simulated = anchored(kept.draws, kept.strength, kept.own, book, book_weight)
    return simulated, f"stored {kept.simulated_at:%m-%d %H:%M} UTC, {standing}"


def _detail(
    simulated: Simulated,
    players: tuple[str, ...],
    markets: tuple[str, ...],
    lines: tuple[float, ...],
    first: bool,
    past: Past | None,
) -> str:
    """The report under the scoreboard: the teams' tables, or the players or legs asked for.

    Args:
        simulated: The simulated games.
        players: The names to drill into; none for the teams' tables.
        markets: Each named player's market, where a line is to be priced.
        lines: Each named player's line.
        first: Price the lines on the first segment.
        past: What happened in the game, once it has been played.
    """
    draws = simulated.draws
    if not players:
        return render.team_tables(simulated, HEADLINES[draws.league], past)
    found = [_player(draws, name) for name in players]
    if not lines:
        every = ALL_MARKETS[draws.league]
        return "\n\n".join(render.player_table(simulated, at, every, past) for at in found)
    for market in markets:
        if stat_weights(market, draws.stats, draws.scoring) is None:
            raise click.ClickException(f"the simulation holds no market {market!r}")
    return render.line_report(simulated, list(zip(found, markets, lines, strict=True)), first)


@simulate.command(name="slate")
@click.argument("league", type=LEAGUE)
@click.option(
    "--date", "day", type=report.DAY, help="The slate's date. Default: the next with a game."
)
@AT
def slate_report(league: str, day: datetime | None, at: datetime | None) -> None:
    """One line a game of a day's slate, and the leaders of each headline market.

    A game whose stored simulation still stands is read off it; any other is simulated.
    """
    module = simulation.LEAGUES[league]
    stats = module.stats()
    games = module.games(stats)
    date = pd.Timestamp(day) if day else _next_day(games)
    slated = [game for game in games if game.date == date]
    if not slated:
        raise click.ClickException(f"the schedule holds no {league} game on {date:%Y-%m-%d}")
    moment, loaded = _as_of(module, stats, date, at)
    quotes = line_quotes(Archive(), league, {date})
    rows, leaders = [], []
    for game in tqdm(slated, desc=f"{league} {date:%m-%d}", unit="game"):
        kept = store.read(game)
        inputs = module.inputs(loaded, game, moment)
        simulated, fresh = read_game(module, loaded, game, inputs, moment, quotes, kept, True)
        book = book_totals(quotes, game, moment, module.TEAM_TOTAL_BAND, margin_of(loaded.rates))
        read = "afresh" if fresh is not None else f"stored {kept.simulated_at:%m-%d %H:%M}"
        rows.append(_slate_row(game, simulated, book, read))
        leaders += _leaders(simulated, HEADLINES[league])
    click.echo(
        render.banner(
            league,
            [
                "slate",
                f"{league}  {date:%a %Y-%m-%d}  {len(slated)} games",
                f"as of {moment:%Y-%m-%d %H:%M} UTC",
            ],
        )
    )
    headers = ["game", "away", "home", "home win", "over/under", "book", ""]
    click.echo(render.table(headers, rows, texts=1) + "\n")
    best = pd.DataFrame(leaders, columns=["market", "player", "team", "expected"])
    best = best.sort_values("expected", ascending=False).groupby("market", sort=False)
    listed = [
        [market if nth == 0 else "", row.player, row.team, f"{row.expected:.1f}", ""]
        for market in HEADLINES[league]
        for nth, row in enumerate(best.get_group(market).head(SLATE_LEADERS).itertuples())
    ]
    click.echo(render.table(["leaders", "", "", "expected", ""], listed, texts=3))


def _today() -> pd.Timestamp:
    """Today, at midnight, where games are dated."""
    return pd.Timestamp.now(tz=GAME_DAY_ZONE).normalize().tz_localize(None)


def _next_day(games: list[Game]) -> pd.Timestamp:
    """The first day from today on with a game on it."""
    today = _today()
    ahead = [game.date for game in games if game.date >= today]
    if not ahead:
        raise click.ClickException("the schedule holds no game from today on")
    return min(ahead)


def _slate_row(game: Game, simulated: Simulated, book: np.ndarray | None, read: str) -> list[str]:
    """A slate's line of one game: its mean scores, the home win chance and the totals.

    The simulated total is the one the game is as likely to go over as under, as a book's is.
    """
    score = simulated.draws.score.astype(int)
    points = simulated.weights @ score
    return [
        f"{game.away}@{game.home}",
        f"{points[0]:.1f}",
        f"{points[1]:.1f}",
        f"{simulated.weights @ (score[:, 1] > score[:, 0]):.1%}",
        f"{anchor.even_line(score.sum(axis=1), simulated.weights):.1f}",
        "" if book is None else f"{book.sum():.1f}",
        read,
    ]


def _leaders(simulated: Simulated, headlines: dict[str, int]) -> list[tuple]:
    """A game's leaders of each headline market, as (market, player, team, expected add) rows."""
    draws = simulated.draws
    everyone = np.arange(len(draws.players))
    leaders = []
    for market in headlines:
        expected = render.read_market(simulated, everyone, market, None)["expected"]
        leaders += [
            (market, draws.players[at], draws.teams[draws.side[at]], expected[at])
            for at in np.argsort(-expected)[:SLATE_LEADERS]
            if expected[at] > 0
        ]
    return leaders


def _find(games: list[Game], matchup: str, day: datetime | None) -> Game:
    """The game a matchup names: on ``day``, else its next from today, else its last."""
    away, _, home = matchup.upper().partition("@")
    meetings = sorted(
        (game for game in games if (game.away, game.home) == (away, home)),
        key=lambda game: game.date,
    )
    if day is not None:
        meetings = [game for game in meetings if game.date == pd.Timestamp(day)]
    if not meetings:
        raise click.ClickException(f"the schedule holds no such game: {matchup}")
    today = _today()
    return next((game for game in meetings if game.date >= today), meetings[-1])


def _player(draws: GameDraws, name: str) -> int:
    """A player's index by his name, or by a part of it only he has; the case is ignored."""
    wanted = name.casefold()
    exact = [at for at, player in enumerate(draws.players) if player.casefold() == wanted]
    partial = [at for at, player in enumerate(draws.players) if wanted in player.casefold()]
    found = exact or partial
    if len(found) != 1:
        close = ", ".join(draws.players[at] for at in found) or ", ".join(draws.players)
        raise click.ClickException(f"{name!r} names no one player of this game: {close}")
    return found[0]
