"""What the pair table's correlations are worth against the simulation's, one game at a time.

Two estimates read how two players' legs move together: the pair table, off games already
played, and the game's own simulated games. ``pair_correlation.mixes`` weighs them by how each
has done, and this module keeps the evidence. ``reflect`` calls ``keep_evidence`` nightly, after
the finished games are replayed: what each estimate said before a game is set against the pairs
of posted props the game settled, and summed (``pair_table.mix_evidence``). Neither estimate had
seen the game: a pair file holds only games its simulation tables had not read, and a game the
pair table was fitted on is left out.

The evidence starts from past seasons replayed the same way, each game simulated on tables
fitted before its season and read by a pair table fitted without its dates
(docs/handoffs/pair-correlation.md section 5, "The mix").
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from sportstradamus.helpers.io import PAIR_MIX_PATH, atomic_write_parquet, read_parquet_safe
from sportstradamus.helpers.plain_log import logger
from sportstradamus.prediction import pair_correlation
from sportstradamus.simulation import monitor
from sportstradamus.simulation.failures import guarded
from sportstradamus.stats import Stats, pair_links
from sportstradamus.training import pair_fit, pair_table

# What names a pair in the replay's reads.
_PAIR = ["date", "player_a", "market_a", "player_b", "market_b"]
# A line no sportsbook priced ranks among its market's prices as an even one.
_NO_BOOK = 0.5


def keep_evidence(stats: Mapping[str, Stats], history: pd.DataFrame) -> None:
    """Judge every replayed game not yet judged and add it to the evidence.

    Args:
        stats: The loaded ``Stats`` by league, their gamelogs updated.
        history: The history frame, its settled rows holding their ``Actual``.
    """
    held = read_parquet_safe(PAIR_MIX_PATH).reindex(columns=pair_correlation.EVIDENCE)
    fresh = [
        judged
        for league in sorted(stats.keys() & pair_correlation.tables().keys())
        if (judged := guarded(_judge_new, league, stats[league], history, set(held["game_id"])))
        is not None
    ]
    if fresh:
        atomic_write_parquet(pd.concat([held, *fresh], ignore_index=True), PAIR_MIX_PATH)
        pair_correlation.mixes.cache_clear()
    for league, mix in pair_correlation.mixes().items():
        logger.info(f"[{league}] pair mix: {mix}")


def _judge_new(
    league: str, stat_data: Stats, history: pd.DataFrame, judged: set[str]
) -> pd.DataFrame | None:
    """The evidence of a league's games not in ``judged`` that its pair table had not read."""
    through = pair_correlation.fitted_through(league)
    files = [
        file
        for file in monitor.pair_files(league)
        if file.stem not in judged and file.parent.name > through
    ]
    if not files:
        return None
    lines = monitor.main_lines(history, league).sort_values("Scored At", kind="stable")
    posted = lines.drop_duplicates(["Player", "Date", "market"], keep="last")
    # A prop with no listed position has no role; MLB's are read off the lineup.
    needed = ["Result"] if league == "MLB" else ["Result", "Player position"]
    posted = posted.dropna(subset=needed).fillna({"Odds": _NO_BOOK})
    props = pair_fit.in_games(posted, stat_data)
    links = None
    if league in pair_correlation.LINK_MARKETS:
        links = pair_links.trailing(league, stat_data.gamelog, stat_data.log_strings)
    return evidence(props, files, league, pair_correlation.tables()[league], links)


def evidence(
    props: pd.DataFrame,
    files: Sequence[Path],
    league: str,
    table: pair_correlation.LeagueTable,
    links: pd.DataFrame | None,
) -> pd.DataFrame:
    """What some games' settled pairs say of the two estimates (``pair_correlation.EVIDENCE``).

    Args:
        props: The league's settled props, those games' among them (``pair_fit.in_games``).
        files: The games' pair files (``simulation.monitor.pair_file``).
        league: The league.
        table: Its pair table, fitted without those games.
        links: Its teammates' links (``pair_links.trailing``), None where its table reads none.
    """
    reads = _simulated(files)
    of_games = props[props["date"].isin(reads["date"].unique())]
    pairs = pair_fit.pairs_by_date(of_games, league).merge(reads, on=_PAIR)
    pairs = pairs.assign(link=np.nan) if links is None else pair_fit.with_links(pairs, links)
    pairs["date"] = pd.to_datetime(pairs["date"]).dt.strftime("%Y-%m-%d")
    pairs["eta_table"] = pair_table.table_eta(table, pairs)
    judged = pair_table.mix_evidence(pairs).assign(league=league)
    return judged[pair_correlation.EVIDENCE]


def _simulated(files: Sequence[Path]) -> pd.DataFrame:
    """The simulation's eta of each two posted legs of some games, named in both orders."""
    reads = pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)
    reads["date"] = reads["Date"].astype(str).str[:10]
    chances = reads[["sim_a", "sim_b", "sim_both", "effective"]].to_numpy(float).T
    reads["eta_simulation"] = pair_correlation.simulated_eta(*chances)
    reads = reads.dropna(subset="eta_simulation")[[*_PAIR, "game_id", "eta_simulation"]]
    turned = {"player_a": "player_b", "player_b": "player_a"}
    turned |= {"market_a": "market_b", "market_b": "market_a"}
    return pd.concat([reads, reads.rename(columns=turned)], ignore_index=True)
