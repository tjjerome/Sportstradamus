"""Fill the simulation's play-by-play store with the games of a league's gamelog it lacks.

The nightly job stores each game as it is played, and only since
``stats.pair_links.FIRST_DATE``. This reads the past: every game of the gamelog the store
still asks for (``simulation.play_store.lacking``), newest first, from the league's own feed
through the nightly job's fetch, or from saved payloads with ``--from-files``. It writes the
simulation's store alone.
"""

import gzip
import json
from itertools import islice
from pathlib import Path

import click
from tqdm import tqdm

from sportstradamus.helpers.io import read_gamelog
from sportstradamus.simulation import play_store
from sportstradamus.stats import pair_links

# Games between writes: a pull of the past runs for some twenty minutes, and one stopped by a
# payload the parse cannot read keeps all but its last batch.
_GAMES_A_WRITE = 100
# Each league's game id and date, as its gamelog names them.
_GAME_COLUMNS = {
    "NBA": ["GAME_ID", "GAME_DATE"],
    "NHL": ["gameId", "gameDate"],
    "MLB": ["gameId", "gameDate"],
    "WNBA": ["GAME_ID", "GAME_DATE"],
}


@click.command()
@click.option(
    "--league",
    type=click.Choice(list(_GAME_COLUMNS)),
    default="NBA",
    show_default=True,
    help="The league whose store to fill.",
)
@click.option(
    "--from-files",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Read each game's saved payload, <game id>.json.gz in this directory, and make no "
    "request; a game with no file there is passed over.",
)
@click.option("--limit", type=int, help="Read at most this many games, the newest.")
def main(league: str, from_files: Path | None, limit: int | None) -> None:
    """Store the play-by-play of the games the simulation's store lacks."""
    gamelog = read_gamelog(league.lower())["gamelog"]
    game_id, date = _GAME_COLUMNS[league]
    games = gamelog.drop_duplicates(game_id).sort_values([date, game_id], ascending=False)
    games = games[game_id].astype(str)
    lacking = play_store.lacking(league, games)
    wanted = [
        game
        for game in games
        if game in lacking and (from_files is None or (from_files / f"{game}.json.gz").exists())
    ][:limit]
    reading = tqdm(wanted, desc=f"{league} play-by-play", unit="game")
    if from_files is None:
        payloads = pair_links.play_by_plays(league, reading)
    else:
        payloads = (
            (game, json.loads(gzip.decompress((from_files / f"{game}.json.gz").read_bytes())))
            for game in reading
        )
    # One payload iterator shared by every pass: each pass takes the next batch off it.
    stored = sum(
        pair_links.PLAY_STORES[league].update(league, islice(payloads, _GAMES_A_WRITE), gamelog)
        for _ in range(0, len(wanted), _GAMES_A_WRITE)
    )
    click.echo(f"games stored: {stored} of {len(wanted)} read; each game refused is logged")


if __name__ == "__main__":
    main()
