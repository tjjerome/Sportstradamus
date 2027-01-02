"""Each finished game replayed on the table that served it, kept for ``health`` to judge.

``reflect`` calls ``replay_finished`` nightly, once the night's games are stored. A replay
changes no price: it simulates the game as a run at its start could know it, sets what
happened and the posted lines against it (``validate.replay``), and appends the frames under
``helpers.io.SIM_REPLAY_DIR``, each row stamped with the table's ``layout`` and fit. A game
is replayed once under each table layout, when its posted lines are graded: the gamelog
grades them a day or so after the period store holds its box. Beside the frames, a game the
table had not read keeps, once, how its simulated games read each two posted lines on two
players together (``pair_file``): the history ``training.pair_mix`` weighs the simulation's
correlations on.
"""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pandas as pd
from tqdm import tqdm

from sportstradamus import simulation
from sportstradamus.helpers import BOARD_TEAMS
from sportstradamus.helpers.archive import Archive, archive_market
from sportstradamus.helpers.io import SIM_REPLAY_DIR, atomic_write_parquet, read_parquet_safe
from sportstradamus.helpers.plain_log import logger
from sportstradamus.simulation import report, validate
from sportstradamus.simulation.failures import guarded
from sportstradamus.simulation.inputs import Game, book_totals, line_quotes, margin_of
from sportstradamus.stats.base import Stats

# Days back a finished game is still replayed: the drift window and its week's lag, with two
# weeks to spare for games the period store got late.
REPLAY_DAYS = 63
# Seconds one night's replays may take; a backlog is replayed newest first over a few nights.
HEALTH_BUDGET_S = 600.0
# Where the schedule gives a game no hour, it is read as starting 17:00 UTC on its date, an
# NFL Sunday's early kickoff.
UNLISTED_START = pd.Timedelta(hours=17)
# The frames kept of a replay. ``games`` is written last: it is the log of the games
# replayed, so a game whose frames are half written is replayed again.
FRAMES = ("posted", "lines", "teams", "games")
# A leg of two players, which no one row of a box answers.
TWO_PLAYERS = r" (?:\+|vs\.) "


def replay_finished(
    stats: Mapping[str, Stats], history: pd.DataFrame, archive: Archive, now: pd.Timestamp
) -> None:
    """Replay every finished game not yet logged under the table layout serving it.

    A game waits until one of its posted lines is graded. One logged with no posted line is
    replayed again once it has a graded one, and a game no run posted a line of is replayed
    all the same, once. Newest first, until ``HEALTH_BUDGET_S`` is spent. A failure of a
    game, or of a league's whole step, is logged and recorded and costs no other.

    Args:
        stats: The loaded ``Stats`` by league, their gamelogs updated.
        history: The history frame, its settled rows holding their ``Actual``.
        archive: A loaded ``Archive``.
        now: Naive UTC.
    """
    deadline = perf_counter() + HEALTH_BUDGET_S
    for code in simulation.LEAGUES.keys() & stats.keys():
        guarded(_replay_league, code, stats[code], history, archive, now, deadline)


def finished(games: Iterable[Game], today: pd.Timestamp) -> list[Game]:
    """The games a replay reads, newest first: over, since the first capture, within reach."""
    first = max(simulation.FIRST_CAPTURE, today - pd.Timedelta(days=REPLAY_DAYS))
    return sorted(
        (game for game in games if first <= game.date < today),
        key=lambda game: game.date,
        reverse=True,
    )


def pair_file(game: Game) -> Path:
    """Where a game's pair reads are kept: one file a game, written at its first replay."""
    return (
        SIM_REPLAY_DIR / "pairs" / game.league / f"{game.date:%Y-%m-%d}" / f"{game.game_id}.parquet"
    )


def pair_files(league: str) -> list[Path]:
    """Every pair file (``pair_file``) of a league, oldest game first."""
    return sorted((SIM_REPLAY_DIR / "pairs" / league).glob("*/*.parquet"))


def read_replays(league: str) -> dict[str, pd.DataFrame]:
    """A league's replay frames by name (``FRAMES``); one never written holds no rows."""
    frames = {}
    for name in FRAMES:
        held = read_parquet_safe(SIM_REPLAY_DIR / f"{name}.parquet")
        frames[name] = held[held["league"] == league] if len(held) else held
    return frames


def _replay_league(
    code: str,
    stat_data: Stats,
    history: pd.DataFrame,
    archive,
    now: pd.Timestamp,
    deadline: float,
) -> None:
    """Replay one league's games its held table has not, newest first, until ``deadline``."""
    module, start = simulation.LEAGUES[code], perf_counter()
    league = module.load(stat_data)
    table = module.held_fit()
    log = read_replays(code)["games"].reindex(columns=["game_id", "layout", "posted_lines"])
    held = log[log["layout"] == table["layout"]]
    logged = set(held["game_id"])
    done = set(held.loc[held["posted_lines"] > 0, "game_id"])
    over = finished(module.games(stat_data), simulation.game_day(now))
    pending = [game for game in over if game.game_id not in done]
    quotes = line_quotes(archive, code, {game.date for game in pending})
    lines = main_lines(history, code)
    replayed = 0
    for game in tqdm(pending, desc=f"{code} replays", unit="game"):
        if perf_counter() >= deadline:
            break
        at = game.start or game.date + UNLISTED_START
        posted = _posted(lines, game, at)
        graded = posted[posted["Result"].notna()]
        if graded.empty and (game.game_id in logged or not posted.empty):
            continue
        replayed += bool(guarded(_replay_game, code, league, table, game, at, quotes, graded, now))
    logger.info(
        f"[{code}] simulation replays: {replayed} of {len(pending)} pending games "
        f"in {perf_counter() - start:.0f} s"
    )


def _replay_game(
    code: str,
    league,
    table: dict,
    game: Game,
    at: pd.Timestamp,
    quotes: pd.DataFrame,
    offers: pd.DataFrame,
    now: pd.Timestamp,
) -> bool:
    """Replay one game as of ``at`` against its graded ``offers`` and keep its frames.

    False while the period store lacks it.
    """
    logger.info(f"[{code}] replaying {game.away}@{game.home} of {game.date:%Y-%m-%d}")
    module = simulation.LEAGUES[code]
    then = module.as_of(league, game.date)
    inputs = module.inputs(then, game, at)
    past = report.WALKS[code].played(then, game, inputs.players)
    if past is None:
        return False
    book = book_totals(quotes, game, at, module.TEAM_TOTAL_BAND, margin_of(then.rates))
    past = replace(past, book=book, offers=offers)
    in_sample = game.date <= pd.Timestamp(table["through"])
    # The pair reads are a fit's history, so they are kept once, of a game the table had not
    # read: a later replay, under a table that has, would flatter a slope fitted on them.
    pairs = not in_sample and not pair_file(game).exists()
    frames = validate.replay(
        module.simulate,
        inputs,
        game,
        past,
        then.rates["book_weight"],
        markets=(),
        marks={},
        pairs=pairs,
    )
    stamps = {
        "layout": table["layout"],
        "fitted_at": pd.Timestamp(table["fitted_at"]),
        "replayed_at": now,
        "in_sample": in_sample,
    }
    if pairs:
        atomic_write_parquet(frames["pairs"].assign(**stamps), pair_file(game))
    for name in FRAMES:
        _keep(name, frames[name].assign(**stamps), game.game_id, table["layout"])
    return True


def main_lines(history: pd.DataFrame, code: str) -> pd.DataFrame:
    """The league's player main lines, in the columns a replay's posted lines carry.

    ``market`` is named as the box names it, ``Team`` as the schedule names it, ``Result`` is
    ``Actual`` (NaN until the line is graded), and ``Odds`` is the books' chance of the under
    (``Book Prob`` is their chance of the side ``Bet`` names).
    """
    mine = history[
        (history["League"] == code)
        & (history["Market Level"] == "player")
        & ~history["Player"].str.contains(TWO_PLAYERS)
        & history["Alt Line"].ne(True)
    ]
    return mine.assign(
        market=[archive_market(code, market) for market in mine["Market"]],
        Team=mine["Team"].replace(BOARD_TEAMS.get(code, {})),
        Result=mine["Actual"],
        Odds=mine["Book Prob"].where(mine["Bet"] == "Under", 1 - mine["Book Prob"]),
    )


def _posted(lines: pd.DataFrame, game: Game, at: pd.Timestamp) -> pd.DataFrame:
    """The game's main lines as the last run before ``at`` scored them, one a player and market."""
    seen = lines[
        (lines["Date"] == f"{game.date:%Y-%m-%d}")
        & lines["Team"].isin([game.away, game.home])
        & (lines["Scored At"] <= at)
    ]
    latest = seen.sort_values("Scored At", kind="stable").drop_duplicates(
        ["Player", "market"], keep="last"
    )
    return latest[["Player", "market", "Line", "Result", "Odds"]]


def _keep(name: str, rows: pd.DataFrame, game_id: str, layout: int) -> None:
    """Add a game's rows to a replay frame, in place of any it holds under the same layout."""
    path = SIM_REPLAY_DIR / f"{name}.parquet"
    held = read_parquet_safe(path)
    if len(held):
        replaced = (held["game_id"] == game_id) & (held["layout"] == layout)
        # A frame without a row adds none, so it is left out and its column types with it:
        # pandas 3 would count them, and a file's stamps are read back in another unit than
        # new rows carry.
        filled = [frame for frame in (held[~replaced], rows) if len(frame)]
        if filled:
            rows = pd.concat(filled, ignore_index=True)
    atomic_write_parquet(rows, path)
