"""Fill the simulation's NBA play-by-play store with the gamelog's games it lacks.

The nightly job stores each game as it is played, and only since
``stats.pair_links.FIRST_DATE``. This reads the past: every game of the gamelog the store
still asks for (``simulation.basketball.usage.lacking``), newest first, from stats.nba.com
through the nightly job's own fetch, or from saved payloads with ``--from-files``. It writes
the simulation's store alone.
"""

import gzip
import json
from itertools import islice
from pathlib import Path

import click
from tqdm import tqdm

from sportstradamus.helpers.io import read_gamelog
from sportstradamus.simulation.basketball import usage
from sportstradamus.stats import pair_links

# Games between writes: a pull of the past runs for some twenty minutes, and one stopped by a
# payload the parse cannot read keeps all but its last batch.
_GAMES_A_WRITE = 100


@click.command()
@click.option(
    "--from-files",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Read each game's saved PlayByPlayV3 payload, <GAME_ID>.json.gz in this directory, "
    "and make no request; a game with no file there is passed over.",
)
@click.option("--limit", type=int, help="Read at most this many games, the newest.")
def main(from_files: Path | None, limit: int | None) -> None:
    """Store the play-by-play of the NBA games the simulation's store lacks."""
    gamelog = read_gamelog("nba")["gamelog"]
    games = gamelog.drop_duplicates("GAME_ID").sort_values(
        ["GAME_DATE", "GAME_ID"], ascending=False
    )["GAME_ID"]
    lacking = usage.lacking("NBA", games)
    wanted = [
        game_id
        for game_id in games
        if game_id in lacking
        and (from_files is None or (from_files / f"{game_id}.json.gz").exists())
    ][:limit]
    reading = tqdm(wanted, desc="NBA play-by-play", unit="game")
    if from_files is None:
        payloads = pair_links.play_by_plays("NBA", reading)
    else:
        payloads = (
            (game_id, json.loads(gzip.decompress((from_files / f"{game_id}.json.gz").read_bytes())))
            for game_id in reading
        )
    # One payload iterator shared by every pass: each pass takes the next batch off it.
    stored = sum(
        usage.update("NBA", islice(payloads, _GAMES_A_WRITE), gamelog)
        for _ in range(0, len(wanted), _GAMES_A_WRITE)
    )
    click.echo(f"games stored: {stored} of {len(wanted)} read; each game refused is logged")


if __name__ == "__main__":
    main()
