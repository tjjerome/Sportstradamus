"""Main ``prophecize`` CLI entrypoint.

Orchestrates the full prediction pipeline as named stages (``helpers.stages``): a stage that
raises is logged, a stage that needs it is skipped and the rest go on, and the run exits 1 at
its end so the job alerts.

1. Load and update ``Stats`` objects for active leagues
2. Scrape DFS offers (Underdog, Sleeper), score each app's (feature extraction +
   distributional model, then the EV stamp: :func:`score_platform`) and reprice both apps'
   offers off each player-market's one curve (``price_curves``)
3. Build each app's entries from those prices (:func:`find_correlation`)
4. Snapshot scored offers + parlays as parquet for the Streamlit dashboard, and the new
   parlays to the ``data/runtime/parlay_hist/`` day partitions
5. Persist a rolling year of predictions to ``data/runtime/history.parquet``, a row only
   while its game is still ahead of the board (:func:`recordable_rows`)
6. Write the scored records the searches read to ``data/runtime/ledger_pool.parquet``
"""

from __future__ import annotations

import datetime
import importlib.resources as pkg_resources
from concurrent.futures import ThreadPoolExecutor
from functools import partial, partialmethod
from pathlib import Path

import click
import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus import clv, data, realized, simulation
from sportstradamus.blend.ev_stamp import price_curves, stamp_records
from sportstradamus.blend.game_app_replay import captured_slate_starts
from sportstradamus.blend.game_lines import forecasts
from sportstradamus.blend.game_validation import game_replay_starts
from sportstradamus.books import PLATFORMS, get_sleeper, get_ud
from sportstradamus.collectors import capture
from sportstradamus.collectors.injury_capture import capture_injuries
from sportstradamus.collectors.lineup_capture import capture_lineups
from sportstradamus.collectors.weather import nfl_kickoffs
from sportstradamus.collectors.weather_capture import capture_weather
from sportstradamus.game_lines import first_game_start
from sportstradamus.helpers import (
    UNDERDOG_BOOST_BASELINE,
    LazyArchive,
    archive_market,
    cell_market,
    get_logger,
    stat_dist,
    stat_map,
)
from sportstradamus.helpers.cli_options import LOG_LEVEL_OPTION
from sportstradamus.helpers.io import (
    GAME_APP_REPLAY_DIR,
    GATED_OFFERS_PATH,
    SCRIPT_COLS,
    UNDERDOG_CAPTURE_DIR,
    read_history,
    trim_parlay_hist,
    upsert_parlay_hist,
    write_history,
    write_ledger_pool,
)
from sportstradamus.helpers.plain_log import logger
from sportstradamus.helpers.stages import Stages
from sportstradamus.history_schema import HISTORY_COLS, HISTORY_RETENTION_DAYS, PREDICTION_KEY
from sportstradamus.model import offer_records
from sportstradamus.model.feature_log import prune_feature_log
from sportstradamus.prediction.correlation import find_correlation
from sportstradamus.prediction.game_replay_capture import capture_app_board
from sportstradamus.prediction.line_movement import build_line_movement
from sportstradamus.prediction.persist import (
    write_current_game_context,
    write_current_game_corr,
    write_current_game_stories,
    write_current_offer_details,
    write_current_offers,
    write_current_sim_games,
    write_current_sim_legs,
    write_game_forecasts,
    write_line_movement,
    write_story_log,
)
from sportstradamus.prediction.scoring import score_platform
from sportstradamus.prediction.stories import (
    attach_offer_why,
    attach_parlay_theses,
    build_game_context,
    build_game_stories,
)
from sportstradamus.prediction.stories.details import build_offer_details
from sportstradamus.prediction.stories.lead import attach_prominence
from sportstradamus.prediction.stories.lineup import attach_lineup_columns
from sportstradamus.stats.game_scores import lineup_games
from sportstradamus.stats.live import LIVE_LEAGUES, load_live
from sportstradamus.strategies.entry_boards import BET_MARGIN, capture_board
from sportstradamus.strategies.ledger import commit_slot, due_slot

pd.set_option("mode.chained_assignment", None)
pd.set_option("future.no_silent_downcasting", True)

# LazyArchive defers DuckDB lock acquisition until the first attribute
# access. See LazyArchive docstring in helpers/archive.py.
archive = LazyArchive()

# Alt-Line flag ladder/alt rungs vs the standard line: count stats move in 0.5
# steps, continuous (yardage) lines drift +/-1-2 without being a different rung.
_ALT_LINE_TOL_COUNT = 0.75
_ALT_LINE_TOL_CONTINUOUS = 2.5
# Count-stat distribution families (per stat_meta.json "dist"); everything else
# routes to the continuous tolerance.
_COUNT_DISTS = {"NegBin", "ZINB", "Poisson", "DPO"}

# Per-league gamelog volume-stat column for the deep-dive volume trend. NFL maps by
# base position (the snapshot's depth-rank suffix is stripped before lookup) so each
# player shows their own opportunity stat — pass attempts, carries, or targets.
_VOLUME_STAT: dict[str, str | dict[str, str]] = {
    "NBA": "MIN",
    "WNBA": "MIN",
    "NFL": {"QB": "attempts", "RB": "carries", "WR": "targets", "TE": "targets"},
    "MLB": "plateAppearances",
    "NHL": "TimeShare",
}
# Leagues whose comps use the KNN ``_comp_pairs`` table; MLB's pitcher/hitter comps
# have a different structure and are deferred (empty comps-vs-opponent panel).
_COMP_PAIR_LEAGUES = {"NBA", "WNBA", "NFL", "NHL"}
# Recency window for the detail gamelog — covers the 300-day comps window with margin
# while bounding the per-offer work. ``self.gamelog`` is the full multi-year log.
_DETAIL_GAMELOG_DAYS = 400
_FEATURE_IMPORTANCES_PATH = pkg_resources.files(data) / "training" / "feature_importances.csv"


def _offer_details_frame(snapshot_offers: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Assemble the per-offer detail prerender from the scored slate + Stats objects.

    Uses ``sd.gamelog`` (always loaded) not ``short_gamelog`` (only set inside
    ``get_stats``, absent for book-fallback leagues); the detail helpers window it
    to the comps / sparkline ranges they need.
    """
    today = datetime.date.today()
    if snapshot_offers.empty:
        return build_offer_details(
            snapshot_offers, {}, pd.DataFrame(), exclude=frozenset(), today=today
        )
    # Drift-monitoring SHAP CSV is meditate output; absent on a fresh checkout or
    # before the first train. The detail builder treats an empty frame as "no
    # SHAP-derived other-stats" (details.py returns [] on a missing market column).
    try:
        importances = pd.read_csv(_FEATURE_IMPORTANCES_PATH, index_col=0)
    except FileNotFoundError:
        importances = pd.DataFrame()
    empty_pairs = pd.DataFrame(columns=["player", "comp"])
    cutoff = pd.Timestamp(today - datetime.timedelta(days=_DETAIL_GAMELOG_DAYS))
    offer_leagues = set(snapshot_offers["League"].unique())
    league_data = {}
    for league, sd in stats.items():
        if league not in offer_leagues:
            continue
        dcol = sd.log_strings["date"]
        gl = sd.gamelog.copy()
        gl[dcol] = pd.to_datetime(gl[dcol])
        league_data[league] = {
            "comp_pairs": sd._comp_pairs() if league in _COMP_PAIR_LEAGUES else empty_pairs,
            "gamelog": gl[gl[dcol] >= cutoff],
            "cols": sd.log_strings,
            "volume_stat": _VOLUME_STAT.get(league, ""),
        }
    return build_offer_details(
        snapshot_offers, league_data, importances, exclude=frozenset(), today=today
    )


def snapshot_line_movement(offers: pd.DataFrame) -> pd.DataFrame:
    """Snapshot how each offer's DFS line and price have moved since it was posted.

    Reads the ladder — every rung the offers' own platforms posted on every poll,
    each with its price — folds it into one row per offer (main line, fair line,
    change log; see ``build_line_movement``), and writes the dashboard snapshot.

    Must run after ``archive.write()``: rungs staged this run stay invisible to
    reads until that flush, so an earlier snapshot misses the run's own poll and
    gives an offer first posted this run no row at all.

    Returns:
        The frame that was written.
    """
    observations = pd.DataFrame()
    if not offers.empty:
        # Stat, not Market: the archive files a ladder under the league's own market key.
        keys = (
            offers[["League", "Player", "Stat"]]
            .drop_duplicates()
            .rename(columns={"League": "league", "Player": "entity", "Stat": "market"})
        )
        observations = archive.get_book_line_histories(
            keys,
            books=sorted(offers["Platform"].unique()),
            since=datetime.date.fromisoformat(offers["Date"].min()),
        )
    movement = build_line_movement(observations, offers)
    write_line_movement(movement)
    return movement


def _name_markets(offers: pd.DataFrame, platform: str) -> pd.DataFrame:
    """Give a platform's scored offers their two market names, ``Stat`` and ``Market``.

    ``Stat`` is the league's own key for the market, the name its gamelog column, model
    cell and archive rows go by. ``Market`` becomes the board's name for it, which is not
    that key for every league: NHL assists is AST on the board. Both are read off the
    platform's raw label, so ``Stat`` is set before ``Market`` is renamed.

    A team, matchup or game line the map does not name keeps its raw label (``match spread``)
    for both: it has no model cell, and the archive files its lines under that label.
    """
    labels = offers["Market"]
    offers["Stat"] = [
        cell_market(league, platform, label)
        for league, label in zip(offers["League"], labels, strict=True)
    ]
    offers["Market"] = labels.map(stat_map[platform])
    is_player = offers["Market Level"] == "player"
    for column in ("Stat", "Market"):
        offers[column] = offers[column].where(offers[column].notna() | is_player, labels)
    return offers


def _stamp_alt_line(offers: pd.DataFrame) -> pd.DataFrame:
    """Flag rows whose ``Line`` diverges from ``Reference Line`` beyond tolerance.

    The reference is the sportsbook consensus line, else the entry's line of record
    (``Archive.get_reference_line``), so an entry no sportsbook posts is judged
    against its platform's own main rung. Tolerance is picked per-row from the
    cell's distribution family in ``stat_meta.json`` (count stats move in coarser
    steps than continuous ones); NaN ``Reference Line`` (no archive line yet)
    leaves ``Alt Line`` False.
    """
    dist = offers.apply(lambda r: stat_dist.get(r["League"], {}).get(r["Market"]), axis=1)
    tol = np.where(dist.isin(_COUNT_DISTS), _ALT_LINE_TOL_COUNT, _ALT_LINE_TOL_CONTINUOUS)
    diff = (offers["Line"] - offers["Reference Line"]).abs()
    offers["Alt Line"] = (diff > tol).where(offers["Reference Line"].notna(), False)
    return offers


@click.command()
@click.option("--progress/--no-progress", default=True, help="Display progress bars")
@click.option(
    "--contest-variant",
    type=click.Choice(["pooled", "power", "flex"]),
    default="pooled",
    help=(
        "Payout pool for parlay scoring. Default 'pooled' prices the smaller "
        "entries on power and the larger on flex; 'power' or 'flex' prices "
        "every entry on that pool alone."
    ),
)
@LOG_LEVEL_OPTION
def main(progress, contest_variant, log_level):
    """Run the full prediction pipeline and write parquet snapshots for the dashboard."""
    # style: allow-complexity — prophecize entrypoint: the job's stages in their order, the
    # per-league and per-platform loops among them, and the guards on what a failed stage
    # left behind. Kept together so the stages read as the one list the job's alert names.
    cli_log = get_logger("prophecize")
    cli_log.setLevel(log_level)
    cli_log.info(
        "prophecize invoked",
        extra={"contest_variant": contest_variant},
    )
    tqdm.__init__ = partialmethod(tqdm.__init__, disable=(not progress))
    # One stamp per run: every history row and capture this run writes carries it, so a
    # leg joins the archive state and the captures its own run saw, which is what
    # point-in-time research needs.
    scored_at = pd.Timestamp.now("UTC").tz_localize(None)
    stages = Stages("prophecize")
    # Underdog's scrape mostly waits on its alternate-line reads (a two-minute budget), so it
    # runs beside the leagues' updates and Sleeper's scoring rather than ahead of them.
    pool = ThreadPoolExecutor(max_workers=1)
    underdog = pool.submit(get_ud, capture_dir=UNDERDOG_CAPTURE_DIR, scored_at=scored_at)

    stats = {}
    for league, cls in LIVE_LEAGUES:
        struct = stages.run(f"load {league}", load_live, league, cls)
        if struct is None:
            continue
        stages.run(f"update {league}", struct.update)
        # Not scored on its cached gamelog, which lacks the day's schedule (stats.live).
        if f"update {league}" not in stages.failed:
            stats[league] = struct
    stages.run("captures", _capture, stats, scored_at, optional=True)

    # Sleeper first: its scoring runs while Underdog's scrape finishes.
    scrapes = {"Sleeper": get_sleeper, "Underdog": underdog.result}
    scored = {
        platform: stages.run(
            f"score {platform}", score_platform, scrape, platform, stats, scored_at=scored_at
        )
        for platform, scrape in scrapes.items()
    }
    pool.shutdown()
    # Here, once Underdog's scrape has ended: its poll capture runs inside it.
    capture.note_failures()
    # The later stages read the apps Underdog first, the order the curves pool their lines in.
    records = {platform: scored[platform] for platform in PLATFORMS if scored[platform] is not None}
    if records:
        # Until the apps share a curve, their individual stamps can disagree at the same line.
        stages.run("fit curves", price_curves, records, scored_at, stats=stats)

    all_offers: list[pd.DataFrame] = []
    parlay_df = pd.DataFrame()
    platforms_run: list[str] = []
    corr_sink: list[dict] = []
    story_sink: list = []
    for platform in PLATFORMS:
        built = stages.run(
            f"entries {platform}",
            _build_entries,
            records.get(platform),
            stats,
            platform,
            contest_variant,
            scored_at,
            needs=[f"score {platform}", "fit curves"],
        )
        # Merged only from a search that finished, so a raise mid-search cannot leave this
        # platform's parlays or corr slices in state the snapshot publishes without its offers.
        if built is None:
            continue
        offers, parlays, corr, stories = built
        parlay_df = pd.concat([parlay_df, parlays])
        all_offers.append(offers)
        platforms_run.append(platform)
        corr_sink.extend(corr)
        story_sink.extend(stories)

    # With no platform scored there is no board to publish: the last one stays up.
    published = None
    if records:
        published = stages.run(
            "publish",
            _publish,
            all_offers,
            parlay_df,
            platforms_run,
            corr_sink,
            story_sink,
            stats,
            scored_at,
            contest_variant,
            needs=["fit curves"],
        )
    # Needs nothing: the DFS lines this run staged are archived whatever became of its board.
    stages.run("archive write", archive.write)
    if records:
        snapshot_offers, published_at = published or (None, None)
        captured = stages.run(
            "entry replay board",
            capture_board,
            snapshot_offers,
            corr_sink,
            scored_at,
            published_at,
            needs=["publish"],
        )
        # After the flush, or the snapshot misses the ladder rungs this run just staged.
        stages.run(
            "line movement",
            snapshot_line_movement,
            snapshot_offers,
            needs=["archive write", "publish"],
        )
        slate_starts = stages.run(
            "game replay board",
            record_game_replay,
            snapshot_offers,
            stats,
            scored_at,
            published_at,
            needs=["publish"],
        )
        stages.run(
            "history",
            record_history,
            all_offers,
            snapshot_offers,
            scored_at,
            published_at,
            slate_starts=slate_starts,
            needs=["publish"],
        )
        stages.run("ledger pool", write_ledger_pool, records, needs=["fit curves"])
        if captured and (slot := due_slot(pd.Timestamp.now("UTC"))):
            stages.run(f"ledger {slot}", commit_slot, slot)
        stages.run(
            "gated offers",
            record_gated_offers,
            records,
            stats,
            scored_at,
            published_at,
            needs=["publish"],
            optional=True,
        )
    stages.run("prune feature log", prune_feature_log, optional=True)
    stages.finish()
    logger.info("Success!")


def _capture(stats: dict, scored_at: pd.Timestamp) -> None:
    capture_lineups(stats, scored_at)
    capture_weather(stats, scored_at)
    capture_injuries(scored_at)


def record_game_replay(
    offers: pd.DataFrame, stats: dict, scored_at: pd.Timestamp, published_at: pd.Timestamp
) -> pd.Series | None:
    if "Game Market" not in offers or not offers["Game Market"].notna().any():
        return None
    dates = []
    for league, league_stats in stats.items():
        if league == "NFL":
            slate = league_stats.schedule
            dates.extend(
                (league, str(day)[:10], start)
                for day, start in zip(slate["gameday"], nfl_kickoffs(slate), strict=True)
            )
        else:
            dates.extend(
                (league, day, start)
                for (day, _, _), fixtures in lineup_games(league_stats).items()
                for _, start in fixtures
            )
    if not dates:
        return None
    official = first_game_start(pd.DataFrame(dates, columns=["League", "Date", "Commence"]))
    starts = game_replay_starts(offers, official).reindex(official.index)
    eligible = official.notna() & starts.ge(pd.to_datetime(published_at + BET_MARGIN, utc=True))
    capture_app_board(
        offers,
        scored_at,
        published_at,
        starts[eligible],
        UNDERDOG_CAPTURE_DIR,
        GAME_APP_REPLAY_DIR,
        shared_starts=starts.groupby(level="Date").min(),
    )
    return starts


def _build_entries(
    priced: list[dict], stats: dict, platform: str, contest_variant: str, scored_at: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list]:
    """One platform's entries off its priced records: its offers, parlays, corr slices, stories."""
    corr, stories = [], []
    offers, parlays = find_correlation(
        priced,
        stats,
        platform,
        contest_variant=contest_variant,
        corr_sink=corr,
        story_sink=stories,
        scored_at=scored_at,
    )
    lost = {(r["League"], r["Market Level"]) for r in priced} - set(
        zip(offers["League"], offers["Market Level"], strict=True)
    )
    for league, level in sorted(lost):
        logger.warning(f"{platform} {league} {level} lines scored but none reached the board")
    return _as_posted(offers, platform), parlays, corr, stories


def _as_posted(offers: pd.DataFrame, platform: str) -> pd.DataFrame:
    """A platform's scored offers under the board's market names, at the boost the app shows."""
    offers = _name_markets(offers, platform)
    if platform == "Underdog":
        # model_prob pre-multiplied Boost by UNDERDOG_BOOST_BASELINE so that
        # ``Model = Model P * Boost`` is per-$1 EV. The persisted snapshot
        # (current_offers.parquet, history.parquet) is consumed downstream
        # (dashboard display, nightly profit-sim) as the raw UD promo
        # multiplier, so divide the baseline back out here. Matches what the
        # user sees on Underdog (1.00 = no promo, 1.05 = 5% promo). Sleeper's
        # Boost is already its raw multiplier.
        players = offers["Market Level"].eq("player")
        offers.loc[players, "Boost"] = offers.loc[players, "Boost"] / UNDERDOG_BOOST_BASELINE
    offers["Platform"] = platform
    return offers


def _publish(
    all_offers: list[pd.DataFrame],
    parlay_df: pd.DataFrame,
    platforms_run: list[str],
    corr_sink: list[dict],
    story_sink: list,
    stats: dict,
    scored_at: pd.Timestamp,
    contest_variant: str,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Write the board's snapshots and the parlay history.

    Returns:
        ``(snapshot_offers, published_at)``: the board's offers, their archive lines read,
        and when the board went out.
    """
    snapshot_offers = pd.concat(all_offers) if all_offers else pd.DataFrame()
    if not parlay_df.empty:
        parlay_df.sort_values("EV", ascending=False, inplace=True)
        # subset excludes "legs" (list[dict]) — unhashable, so a full-row dedup
        # would raise; every other column agreeing implies the same legs too.
        dedup_cols = [c for c in parlay_df.columns if c != "legs"]
        parlay_df.drop_duplicates(subset=dedup_cols, inplace=True)
        parlay_df.reset_index(drop=True, inplace=True)
        parlay_df[["Legs Resolved", "Misses", "Profit"]] = np.nan

    if not snapshot_offers.empty:
        snapshot_offers = _attach_archive_lines(snapshot_offers)

    snapshot_offers = attach_lineup_columns(snapshot_offers, stats)
    snapshot_offers = attach_prominence(snapshot_offers)
    board_scripts = simulation.board_scripts(scored_at)
    snapshot_offers[SCRIPT_COLS] = simulation.scripts.offer_reads(board_scripts, snapshot_offers)
    snapshot_offers = attach_offer_why(snapshot_offers)
    game_context = build_game_context(snapshot_offers, archive.default_totals)
    parlay_df = attach_parlay_theses(parlay_df, snapshot_offers)
    game_stories = build_game_stories(story_sink, snapshot_offers, board_scripts)
    offer_details = _offer_details_frame(snapshot_offers, stats)

    # The legs go first, so the board never points at a leg file older than its curves.
    write_current_sim_legs(simulation.legs(scored_at), snapshot_offers)
    write_current_sim_games(simulation.games(scored_at))
    simulation.record_scores(scored_at)
    write_game_forecasts(forecasts(scored_at))
    write_current_offers(
        snapshot_offers,
        parlay_df,
        list(stats),
        platforms_run,
        contest_variant=contest_variant,
    )
    write_current_game_corr(corr_sink)
    write_current_game_context(game_context)
    write_current_game_stories(game_stories)
    write_story_log(game_stories, scored_at)
    write_current_offer_details(offer_details)
    # The board is out: history records a row only if its game was still ahead of this.
    published_at = pd.Timestamp.now("UTC").tz_localize(None)

    if not parlay_df.empty:
        tracked = (
            parlay_df.loc[~parlay_df["Entry Type"].eq("Combo")]
            if "Entry Type" in parlay_df
            else parlay_df
        )
        if not tracked.empty:
            upsert_parlay_hist(tracked, dedup_subset=["Model EV", "Market EV"])
    # Outside the empty check: a stretch of slates that build no parlays must not
    # stop retention, or the history grows past the window unnoticed.
    trim_parlay_hist(HISTORY_RETENTION_DAYS)
    return snapshot_offers, published_at


def _attach_archive_lines(snapshot_offers: pd.DataFrame) -> pd.DataFrame:
    """Read each offer's team quotes (``O/U``, ``Moneyline``) and lines back off the archive."""
    # Re-read letting a miss stay NaN, unlike the feature path's 0.5 / league-total
    # default (needed there for train/serve parity). The game-context classifier
    # must tell "unquoted game" from a real pick'em -- a defaulted 0.5 here hid a
    # whole league going unfetched.
    team_keys = ["League", "Date", "Team"]
    for column, market in (("O/U", "Totals"), ("Moneyline", "Moneyline")):
        if column not in snapshot_offers.columns:
            continue
        quotes = {
            (league, date, team): archive.get_team_market(league, market, date, team)
            for league, date, team in snapshot_offers[team_keys]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        }
        snapshot_offers[column] = [
            quotes[key] for key in snapshot_offers[team_keys].itertuples(index=False, name=None)
        ]

    key_cols = ["League", "Market", "Date", "Player"]
    # The archive files a row under its own market key, not the board's label
    # (an NHL board says AST where the archive says assists). A label missing from
    # its platform's stat_map arrives NaN: it has no key, so it reads no line.
    archive_keys = [
        (league, archive_market(league, market), date, player)
        for league, market, date, player in snapshot_offers[key_cols]
        .fillna({"Market": ""})
        .itertuples(index=False, name=None)
    ]
    # One read a slate (a league's market on a date), not one a player: the board holds
    # thousands of players and a few hundred slates.
    slates: dict[tuple, set[str]] = {}
    for *slate, player in set(archive_keys):
        slates.setdefault(tuple(slate), set()).add(player)
    lines = {
        (*slate, player): pair
        for slate, players in slates.items()
        for player, pair in archive.get_slate_lines(*slate, sorted(players)).items()
    }
    snapshot_offers["Consensus Line"] = [lines[key][0] or np.nan for key in archive_keys]
    snapshot_offers["Reference Line"] = [lines[key][1] or np.nan for key in archive_keys]
    return snapshot_offers


def record_history(
    all_offers: list[pd.DataFrame],
    snapshot_offers: pd.DataFrame,
    scored_at: pd.Timestamp,
    published_at: pd.Timestamp,
    *,
    slate_starts: pd.Series | None = None,
    path: Path | None = None,
) -> None:
    logger.info("Checking historical predictions")

    history = read_history(path)
    if history.empty:
        history = pd.DataFrame(columns=HISTORY_COLS)

    if all_offers:
        all_df = pd.concat(all_offers)
        if not snapshot_offers.empty and "Consensus Line" in snapshot_offers.columns:
            all_df = all_df.merge(
                snapshot_offers[
                    [*PREDICTION_KEY, "Consensus Line", "Reference Line"]
                ].drop_duplicates(PREDICTION_KEY),
                on=PREDICTION_KEY,
                how="left",
            )
        # History names a leg by its model cell except on NBA and WNBA, which keep the
        # platform's "... underdog" markets: only the NHL names are folded here, and only
        # a player's, since a team line's label names no cell.
        nhl = (all_df["League"] == "NHL") & (all_df["Market Level"] == "player")
        all_df.loc[nhl, "Market"] = all_df.loc[nhl, "Market"].map(partial(archive_market, "NHL"))
        all_df.dropna(subset="Market", inplace=True, ignore_index=True)
        if "Consensus Line" in all_df.columns:
            all_df = _stamp_alt_line(all_df)
        else:
            all_df["Alt Line"] = False
            all_df["Consensus Line"] = np.nan
        # Freshly scored offers always start unresolved; reflect fills these in.
        for col in ("Actual", "Close Market Prob", "Market CLV", "Model CLV"):
            all_df[col] = np.nan
        all_df["Payout Over"] = all_df["Boost_Over"]
        all_df["Payout Under"] = all_df["Boost_Under"]
        all_df["Scored At"] = scored_at
        all_df["First Scored At"] = scored_at
        if "Game Market" in all_df:
            all_df["Game Published At"] = pd.Series(published_at, index=all_df.index).where(
                all_df["Game Market"].notna()
            )
        new_df = all_df.reindex(columns=HISTORY_COLS)
        new_df["Uncut Win Prob"] = new_df["Uncut Win Prob"].astype("float32")
        new_df["Board Bet"] = new_df["Bet"]
        # History is the model's record: a row the board named at the side the fit valued
        # higher is stored at the side the model took, as every reader of it scores.
        new_df = realized.on_model_sides(new_df)
    else:
        new_df = pd.DataFrame()

    games = history.filter(items=["League", "Date", "Commence"]).loc[
        history.reindex(columns=["Game Market"])["Game Market"].notna()
    ]
    if not games.empty:
        today = simulation.game_day(pd.to_datetime(published_at, utc=True).tz_localize(None))
        captured = captured_slate_starts(
            GAME_APP_REPLAY_DIR, games["League"].unique(), today + pd.Timedelta(days=1)
        )
        slate_starts = game_replay_starts(games, pd.concat([slate_starts, captured]))
    fresh = recordable_rows(history, new_df, published_at)
    # The upsert lets the stored frame go once its rows are concatenated, which it can do only
    # as the frame's last holder: a third whole copy of a year of history does not fit the
    # production box.
    stored = [history]
    del history
    history = upserted_history(stored.pop(), fresh, slate_starts=slate_starts)

    if "Actual" not in history.columns:
        history["Actual"] = np.nan

    gameDates = pd.to_datetime(history.Date).dt.date
    history = history.loc[
        (datetime.datetime.today().date() - datetime.timedelta(days=HISTORY_RETENTION_DAYS))
        <= gameDates
    ]
    write_history(history, path)


def record_gated_offers(
    boards: dict[str, list[dict]],
    stats: dict,
    scored_at: pd.Timestamp,
    published_at: pd.Timestamp,
) -> None:
    """Keep what the unquoted gate dropped this run (``offer_records.gated_records``).

    Stored as history's own rows are, after the board is out and in ``GATED_OFFERS_PATH``, each
    stamped at the margins of its platform's board in ``boards``. ``Fit Prob`` and ``EV`` are the
    offer's own price, history's ``Offer Fit Prob``: a gated line steers no curve, since in the
    curves' input it would move the published prices. ``Pick`` ranks these offers among
    themselves. An offer a book quoted in one run and not in another is in both files; history's
    row is the bet.
    """
    gated = []
    for platform, records in offer_records.gated_records.items():
        if records:
            stamp_records(records, platform, scored_at, archive, stats, board=boards[platform])
            gated.append(_as_posted(pd.DataFrame(records), platform))
    if gated:
        record_history(gated, pd.DataFrame(), scored_at, published_at, path=GATED_OFFERS_PATH)


def recordable_rows(
    history: pd.DataFrame, new_df: pd.DataFrame, published_at: pd.Timestamp
) -> pd.DataFrame:
    """This run's rows a bettor could still act on when its board was published.

    History is the record of what could be bet. A row whose game starts within
    ``BET_MARGIN`` of ``published_at``, or has started, is left out: its key keeps the
    row of the last run that landed in time, and a key first seen this late is never
    stored. Kickoffs are read over the stored rows of the same game dates beside this
    run's: Sleeper posts no start time and Underdog drops a game's offers once it locks,
    so on a late run only a stored row may still hold one. A row with no kickoff anywhere
    is kept.
    """
    if new_df.empty:
        return new_df
    cols = ["Commence", "Team", *PREDICTION_KEY]
    stored = history.loc[history["Date"].isin(new_df["Date"]), cols]
    kickoff = clv.known_commence_times(pd.concat([stored, new_df[cols]], ignore_index=True))
    kickoff = kickoff.iloc[len(stored) :].set_axis(new_df.index)
    if "Game Market" in new_df:
        game = new_df["Game Market"].notna()
        kickoff.loc[game] = pd.to_datetime(new_df.loc[game, "Commence"], utc=True).dt.tz_localize(
            None
        )
    too_late = kickoff < published_at + BET_MARGIN
    return new_df[~too_late.to_numpy()]


# The columns the upsert decides on. It sorts and dedups these alone and takes the surviving
# rows from the concatenated frame once: each whole copy of a year of history is about a
# gigabyte, and the production box holds two of them, not the four a whole-frame sort and
# dedup make.
_UPSERT_READS = [
    *PREDICTION_KEY,
    "Line",
    "Platform",
    "Game Market",
    "Game ID",
    "Game Option ID",
    "Game Published At",
    "Commence",
    "First Scored At",
    "Close Market Prob",
]


def upserted_history(
    history: pd.DataFrame, new_df: pd.DataFrame, *, slate_starts: pd.Series | None = None
) -> pd.DataFrame:
    """Upsert freshly scored offer rows into ``history``, deduped by (key, Line, Platform).

    A naive ``drop_duplicates(keep="last")`` on the concat would let a fresh
    unclosed row (``Close Market Prob`` always NaN at prophecize-time) evict an
    already-closed row from a prior ``reflect`` run on the same ``(Line,
    Platform)`` key, silently destroying captured CLV data. Sorting on
    "has a closed Close Market Prob" before the stable dedup makes a closed row
    win regardless of old/new; among rows with the same closed-status, concat
    order (old-before-new) plus a stable sort keeps the newer one. This also
    covers prediction-level freshness (Team/Projection/etc.) for the offer-keys
    touched this run, since those columns are just duplicated across every
    offer row for a prediction and ``keep="last"`` prefers the newer row.
    ``First Scored At`` is the one column a re-score never refreshes: whichever
    row the dedup keeps carries the stamp the key was stored with.
    """
    if new_df.empty:
        return history
    if history.empty:
        return new_df

    key = [*PREDICTION_KEY, "Line", "Platform"]
    combined = pd.concat([history, new_df], ignore_index=True)
    del history
    rows = combined.filter(items=_UPSERT_READS)
    rows["_pre_slate"] = False
    if "Game Market" in rows:
        games = rows["Game Market"].notna()
        rows["_game_key"] = rows["Game ID"].where(games)
        rows["_game_option"] = rows["Game Option ID"].where(games)
        key += ["_game_key", "_game_option"]
        board = rows.loc[games]
        starts = game_replay_starts(board, slate_starts).reindex(
            pd.MultiIndex.from_frame(board[["League", "Date"]])
        )
        publish_at = pd.to_datetime(board["Game Published At"], utc=True)
        # Preserve pre-slate forecasts for the fit.
        rows.loc[games, "_pre_slate"] = publish_at.lt(starts.array)
    # Stored rows precede this run's, so a key's first row is its stored one: a re-score keeps
    # the stored stamp (NaN where that row predates the column); only a new key takes this run's.
    combined["First Scored At"] = rows.groupby(key, dropna=False)["First Scored At"].transform(
        "first", skipna=False
    )
    rows["_closed"] = rows["Close Market Prob"].notna()
    kept = (
        rows.sort_values(["_closed", "_pre_slate"], kind="stable")
        .drop_duplicates(subset=key, keep="last")
        .index
    )
    del rows
    return combined.loc[kept]


if __name__ == "__main__":
    main()
