"""Atomic parquet/JSON IO + schema converters for the data hot path.

All writers stage to a temp file of their own beside the target
(``<name>.<random hex>.tmp``) and then ``os.replace()`` it onto the target path,
so the dashboard never reads a torn file when a pipeline writes mid-render, and
two writers of one target never share a temp file.

Writes target parquet only.
"""

from __future__ import annotations

import hashlib
import importlib.resources as pkg_resources
import json
import math
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources.abc import Traversable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sportstradamus import data
from sportstradamus.helpers.frames import concat_rows

# Layout: data/config/ (live configs), data/runtime/ (job state),
# data/training/ (training outputs), data/leagues/{league}/ (per-league files),
# data/models/ (model pickles).
_RUNTIME_DIR = pkg_resources.files(data) / "runtime"
_TRAINING_DIR = pkg_resources.files(data) / "training"
HISTORY_PATH = _RUNTIME_DIR / "history.parquet"
# The offers model.offer_records' unquoted gate kept off the board, in history's columns and
# graded with it. A file of its own, so no count, fit or page that reads history can take one.
# Its Fit Prob and EV are each offer's own price, read off no player-market curve.
GATED_OFFERS_PATH = _RUNTIME_DIR / "gated_offers.parquet"
# Legacy single-file parlay history. Reads fall back to it until the first
# upsert_parlay_hist migrates its rows into PARLAY_HIST_DIR and deletes it.
PARLAY_HIST_PATH = _RUNTIME_DIR / "parlay_hist.parquet"
# One parquet per game date ("YYYY-MM-DD.parquet"). Partitioned so the
# hot-path writers (prophecize upsert, reflect resolution) rewrite only the
# days they touch instead of the whole multi-million-row history each slot.
PARLAY_HIST_DIR = _RUNTIME_DIR / "parlay_hist"
# A sample of each board's stories with the legs their text was written from, one parquet
# per game date: the record a later audit of story text reads (prediction/stories/log.py).
STORY_LOG_DIR = _RUNTIME_DIR / "story_log"
_STORY_LOG_KEY = ["platform", "League", "Date", "Game", "story_id"]
CURRENT_OFFERS_PATH = _RUNTIME_DIR / "current_offers.parquet"
CURRENT_PARLAYS_PATH = _RUNTIME_DIR / "current_parlays.parquet"
CURRENT_GAME_CORR_PATH = _RUNTIME_DIR / "current_game_corr.parquet"
# Per-platform pair payout modifiers prophecize priced with, sparse (1.0 rows
# dropped), keyed Player|Market|Bet like the corr slice so the dashboard joins
# without positions.
CURRENT_PAIR_MODIFIERS_PATH = _RUNTIME_DIR / "current_pair_modifiers.parquet"
PAIR_MODIFIER_COLS = ["Platform", "League", "Date", "Game", "leg_a", "leg_b", "modifier"]
CURRENT_GAME_CONTEXT_PATH = _RUNTIME_DIR / "current_game_context.parquet"
CURRENT_GAME_STORIES_PATH = _RUNTIME_DIR / "current_game_stories.parquet"
# Per-offer deep-dive detail prerender (comps-vs-opponent, volume trend, SHAP "other
# stats"), keyed by (League, Date, Player, Market, Opponent). Written by prophecize.
CURRENT_OFFER_DETAILS_PATH = _RUNTIME_DIR / "current_offer_details.parquet"
# Each simulated player-market's distribution (``Values`` and their ``Mass``), keyed by
# SIM_LEG_KEYS, for the offers of the current snapshot. Written by prophecize; the deep dive
# draws the fit's distribution from it (``blend.fit_curve``).
CURRENT_SIM_LEGS_PATH = _RUNTIME_DIR / "current_sim_legs.parquet"
SIM_LEG_KEYS = ["League", "Date", "Player", "Stat"]
# Each simulated game of the current snapshot, keyed by SIM_GAME_KEYS (``Game`` as the board
# names one: its two teams' codes, sorted, with a slash between): its scores, win chance and
# the distribution of each game line (``simulation.snapshot``). Written by prophecize.
CURRENT_SIM_GAMES_PATH = _RUNTIME_DIR / "current_sim_games.parquet"
CURRENT_GAME_FORECASTS_PATH = _RUNTIME_DIR / "current_game_forecasts.parquet"
SIM_GAME_KEYS = ["League", "Date", "Game"]
# What a board's player offer carries of its script read (``simulation.scripts.offer_reads``):
# the game script that most lifts the bet's side ("" where none does), that side's chance
# inside it, the threshold the script is cut at and, for a win, the team that wins.
SCRIPT_COLS = ["Script", "Script Prob", "Script Mark", "Script Team"]
# Per-offer trajectory of the DFS book's main line, and of the fair line its price
# implies, since the offer went up. Written by prophecize; the dashboard left-joins it
# onto current_offers on the key columns, so producer and reader share one spelling of
# the schema.
CURRENT_LINE_MOVEMENT_PATH = _RUNTIME_DIR / "current_line_movement.parquet"
LINE_MOVEMENT_KEYS = ["League", "Platform", "Market", "Player", "Date"]
LINE_MOVEMENT_COLS = [
    *LINE_MOVEMENT_KEYS,
    "open_line",
    "close_line",
    "move",
    "n_moves",
    "first_seen",
    "last_seen",
    "series",
    "n_price_moves",
    "fair_move",
    "fair_series",
    "changes",
]
CURRENT_META_PATH = _RUNTIME_DIR / "current_meta.json"
MODEL_STATS_PATH = _TRAINING_DIR / "model_stats.parquet"
# Plain-text mirror of model_stats.parquet for filesystem browsing in VSCode.
# Atomically regenerated from the parquet on every training write; never read
# by code (parquet is the authoritative source on disagreement).
MODEL_STATS_CSV_PATH = _TRAINING_DIR / "model_stats.csv"
LIVE_METRICS_PATH = _RUNTIME_DIR / "live_metrics_per_market.parquet"
# Selected-tail scorecard, one row per cell, written by `report tail-scorecard --parquet`;
# a monitor read beside Gate 1 and Gate 2, never a gate (docs/handoffs/train-live-gap.md).
TAIL_SCORECARD_PATH = _TRAINING_DIR / "tail_scorecard.parquet"
# Live half of that read: the recommended cohort's (read - hit) per cell over the
# graduation window, written nightly by reflect.
LIVE_GAP_PATH = _RUNTIME_DIR / "live_gap_per_cell.parquet"
# Offline realized-money replay, one row per scope, written by `report realized-replay --parquet`;
# a report beside the tail scorecard, never a gate (docs/ship_gate.md).
REALIZED_REPLAY_PATH = _TRAINING_DIR / "realized_replay.parquet"
# Precomputed strategy x horizon profit-sim grid (Receipts reads it instead of
# running the Monte-Carlo backtest at page load). Written nightly by reflect.
ENTRY_BOARDS_DIR = _RUNTIME_DIR / "entry_boards"
ENTRY_RESULTS_PATH = _RUNTIME_DIR / "entry_results.parquet"
PROFIT_SIM_SUMMARY_PATH = _RUNTIME_DIR / "profit_sim_summary.parquet"
# Realized hit rate / ROI by bet side at the platform payouts (Receipts reads it to
# answer whether each side makes money). Written nightly by reflect.
REALIZED_BY_SIDE_PATH = _RUNTIME_DIR / "realized_by_side.parquet"
# The money table: what each play's legs returned over the trailing window, per league and
# pick kind (`plays.trailing_record`). Written nightly by reflect.
PLAY_RECORD_PATH = _RUNTIME_DIR / "play_record.parquet"
# The EV fit's weights per league, pick kind and class of sportsbook coverage
# (`live_fit.fit`); prophecize prices every offer's EV with it. Written nightly by reflect.
LIVE_FIT_PATH = _RUNTIME_DIR / "live_fit.parquet"
# What each finished game said of the pair table's correlations against the simulation's, the
# evidence `pair_correlation.mixes` weighs the two on. Written nightly by reflect.
PAIR_MIX_PATH = _RUNTIME_DIR / "pair_mix.parquet"
# Each pillar's accuracy on the EV fit's settled window, against the app's price and on the
# rows every pillar prices, and its calibration bins (``blend.pillar_scores``). Written
# nightly by reflect; Lab Diagnostics draws them.
PILLAR_SCORES_PATH = _RUNTIME_DIR / "pillar_scores.parquet"
PILLAR_CALIBRATION_PATH = _RUNTIME_DIR / "pillar_calibration.parquet"
# Each league's sportsbook weights (`book_consensus.refit`); the scoring run pools a line's
# book quotes with them. Written nightly by reflect.
BOOK_CONSENSUS_PATH = _RUNTIME_DIR / "book_consensus.json"
# Each league's average team total (`Stats.average_team_total`): what a game no book quoted
# reads as, and what the history's O/U ratio is over. Written nightly by reflect.
DEFAULT_TOTALS_PATH = _RUNTIME_DIR / "default_totals.json"
# How far each league's results scatter about its game lines (`game_line_spread.refit`), which
# turns a posted line and its price into an expected score. Written nightly by reflect.
GAME_LINE_SPREAD_PATH = _RUNTIME_DIR / "game_line_spread.json"
# Precomputed reliability (prob bin x alt-line split) grid (Receipts reads it instead
# of re-binning history at page load). Written nightly by reflect.
CALIBRATION_SUMMARY_PATH = _RUNTIME_DIR / "calibration_summary.parquet"
# User-built slips saved from the dashboard ("Lock it in"); graded by nightly, which moves each
# settled slip to the archive below so the sidebar shelf holds only pending ones.
USER_SLIPS_PATH = _RUNTIME_DIR / "user_slips.parquet"
# Every settled (or voided) user slip, appended nightly; Receipts reads it.
USER_SLIPS_SETTLED_PATH = _RUNTIME_DIR / "user_slips_settled.parquet"
# Dashboard-captured correlation modifiers/rakes awaiting fold-in to the
# committed configs (helpers.config merges it at load; the CLI folds it).
MODIFIER_OVERRIDES_PATH = _RUNTIME_DIR / "modifier_overrides.json"
GAME_APP_REPLAY_DIR = _RUNTIME_DIR / "game_app_replay"
GAME_APP_REPLAY_SCORECARD_PATH = _RUNTIME_DIR / "game_app_replay_scorecard.parquet"
# Serve-time feature log: "date=YYYY-MM-DD/{LEAGUE}_{market}.parquet", partitioned by
# game date. Train/serve parity diagnostics model_prob writes as it scores; the dashboard
# never reads it.
FEATURE_LOG_DIR = _RUNTIME_DIR / "feature_log"
# Forward captures of what each run could know at decision time: per-poll Underdog line
# states and pill entry counts and per-run MLB, NHL and NBA starters (the T2a news guard and
# T2b popularity reads), per-run game-window weather forecasts and ESPN injury lists (the
# model build's features). Written only by prophecize; the dashboard never reads them.
UNDERDOG_CAPTURE_DIR = _RUNTIME_DIR / "underdog_capture"
SLEEPER_CAPTURE_DIR = _RUNTIME_DIR / "sleeper_capture"
LINEUP_CAPTURE_DIR = _RUNTIME_DIR / "lineups"
WEATHER_CAPTURE_DIR = _RUNTIME_DIR / "weather"
INJURY_CAPTURE_DIR = _RUNTIME_DIR / "injuries"
# Each upcoming game's simulated games, "{LEAGUE}/{YYYY-MM-DD}/{AWAY}@{HOME}.npz", kept until
# the game's date passes (simulation/store.py). The dashboard never reads them.
SIM_DRAWS_DIR = _RUNTIME_DIR / "sim_draws"
# The simulation's record of itself (docs/simulation.md): each step that failed (the last 90
# days), the settings each weekly refit chose, the finished games replayed on the table then
# serving, and every night's health checks, for Lab Diagnostics to draw.
SIM_FAILURES_PATH = _RUNTIME_DIR / "sim_failures.parquet"
SIM_SCORES_PATH = _RUNTIME_DIR / "sim_scores.parquet"
SIM_FITS_PATH = _RUNTIME_DIR / "sim_fits.parquet"
SIM_REPLAY_DIR = _RUNTIME_DIR / "sim_replay"
SIM_HEALTH_PATH = _RUNTIME_DIR / "sim_health.parquet"

# Root for trained model pickles. model_pickle_path builds the per-cell path
# from this root; prune_model_pickle deletes a withheld cell's.
MODELS_DIR = pkg_resources.files(data) / "models"
# Root of each league's stored data: gamelogs, game starts, weather history.
LEAGUES_DIR = pkg_resources.files(data) / "leagues"

# Serve-time volume denominators stats.volume.load_volume_model_params reads for every other cell
# of the league; a withheld one keeps its pickle (its own offers still serve the book consensus).
VOLUME_STATS: dict[str, tuple[str, ...]] = {
    "NBA": ("MIN",),
    "WNBA": ("MIN",),
    "MLB": ("pitches thrown",),
    "NFL": ("attempts", "carries", "targets"),
    "NHL": ("timeOnIce", "shotsAgainst"),
}

# Tuple-typed columns in parlay_hist that round-trip as homogeneous float lists.
_PARLAY_LIST_COLS = ("Leg Probs", "Corr Pairs", "Boost Pairs", "Markets", "Players")


def market_file_slug(league: str, market: str) -> str:
    """Slugify a ``(league, market)`` pair for on-disk filenames.

    Joins league and market with an underscore and replaces spaces with hyphens,
    e.g. ``("NFL", "rushing tds") -> "NFL_rushing-tds"``. Shared by the model
    pickle, training-data, and test-set path builders so they all agree.

    Args:
        league: League code (e.g. ``"NBA"``).
        market: Market stem, possibly containing spaces.

    Returns:
        The slug string (no directory, no extension).
    """
    return "_".join([league, market]).replace(" ", "-")


def model_pickle_path(league: str, market: str) -> Path:
    """Return the production model-pickle path for a ``(league, market)`` cell.

    Built from :func:`market_file_slug`, e.g.
    ``("NFL", "rushing tds") -> models/NFL_rushing-tds.mdl``. This is the single
    path both the training writer and the prediction loader use, and the one
    ``prune_model_pickle`` deletes for a withheld cell.

    Args:
        league: League code (e.g. ``"NBA"``).
        market: Market stem, possibly containing spaces.

    Returns:
        The ``.mdl`` path under ``data/models/`` (not guaranteed to exist).
    """
    return Path(str(MODELS_DIR / f"{market_file_slug(league, market)}.mdl"))


# resolve_model_version's memo of synthesized legacy ids, keyed by (pickle path, mtime).
_MODEL_VERSION_CACHE: dict[tuple[str, float], str] = {}


def resolve_model_version(filepath: str, filedict: dict) -> str:
    """The stamped ``model_version``, or a stable ``legacy.<sha10>`` for pre-stamp pickles.

    ~53 pickles trained before the train-time stamp carry no ``model_version``;
    for those we synthesize one from a sha1 of the pickle bytes so each legacy
    model still attributes to a distinct, reproducible id. Memoized per
    ``(path, mtime)`` so the file-hash cost is paid once per model per process.
    """
    version = filedict.get("model_version")
    if version is not None:
        return version
    key = (filepath, Path(filepath).stat().st_mtime)
    cached = _MODEL_VERSION_CACHE.get(key)
    if cached is None:
        digest = hashlib.sha1(Path(filepath).read_bytes(), usedforsecurity=False)
        cached = "legacy." + digest.hexdigest()[:10]
        _MODEL_VERSION_CACHE[key] = cached
    return cached


def prune_model_pickle(league: str, market: str) -> bool:
    """Delete a withheld cell's production model pickle.

    Used by ``meditate`` on a cell marked ``shipped="withheld"`` in
    ``stat_meta.json``. Serving already prices such a cell at the book consensus
    (``model.serve.match_offers``), so this only keeps a stale model off disk.
    A volume denominator (``VOLUME_STATS``) is never deleted: the league's other
    cells project their volume from it.

    Args:
        league: League code.
        market: Market stem.

    Returns:
        ``True`` if a pickle existed and was removed; ``False`` if none was
        present or the cell is a volume denominator.
    """
    if market in VOLUME_STATS[league]:
        return False
    path = model_pickle_path(league, market)
    existed = path.exists()
    path.unlink(missing_ok=True)
    return existed


@contextmanager
def atomic_tmp(path) -> Iterator[Path]:
    """Yield a fresh temp path beside ``path``; it replaces ``path`` when the block succeeds.

    Each call names its own temp file, so writers racing on one target (parallel re-quotes
    rewriting a league's ``game_starts.parquet``) never share one: every rename lands a whole
    file and the last wins. If the block raises, the temp file is removed and the error
    propagates. The temp file stays in the target's directory so the rename is atomic, and
    that directory is created first: snapshot dirs (``runtime/``, ``training/``) are
    gitignored and so absent on a fresh checkout or install. Mirrors the mkdir the
    model-pickle writer does in training/artifacts.py.
    """
    path = Path(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    # Not tempfile.mkstemp: its 0600 mode would survive the rename and hide the target
    # from any other user, where a plain write follows the umask.
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_parquet(df: pd.DataFrame, path, compression: str | None = None) -> None:
    with atomic_tmp(path) as tmp:
        df.to_parquet(tmp, engine="pyarrow", index=False, compression=compression)


def write_capture_parquet(
    frame: pd.DataFrame, table_dir: Traversable, polled_at: pd.Timestamp
) -> None:
    """Write one forward-capture table to ``table_dir/date=YYYY-MM-DD/HHMMSS.parquet``.

    ``polled_at`` is the run's ``Scored At``, naive UTC: every row carries it and the file is
    named by its date and clock, so a leg's ``Scored At`` finds the captures of its own run.
    """
    day, clock = polled_at.strftime("%Y-%m-%d"), polled_at.strftime("%H%M%S")
    atomic_write_parquet(frame, table_dir / f"date={day}" / f"{clock}.parquet")


def newest_capture(table_dir: Path, at: pd.Timestamp) -> Path | None:
    """The newest capture ``write_capture_parquet`` left in ``table_dir`` no later than ``at``.

    Returns:
        Its path; None where no capture is that old.
    """
    day, clock = f"date={at:%Y-%m-%d}", f"{at:%H%M%S}.parquet"
    days = sorted(path.name for path in table_dir.glob("date=*"))
    for held in reversed([name for name in days if name <= day]):
        # Only ``.parquet``: a write killed mid-way leaves its ``.tmp`` (``atomic_tmp``) here.
        polls = sorted(path.name for path in (table_dir / held).glob("*.parquet"))
        polls = [name for name in polls if held < day or name <= clock]
        if polls:
            return table_dir / held / polls[-1]
    return None


def atomic_write_json(obj, path) -> None:
    with atomic_tmp(path) as tmp, tmp.open("w") as f:
        json.dump(obj, f, indent=2, default=str)


def atomic_write_csv(df: pd.DataFrame, path) -> None:
    with atomic_tmp(path) as tmp:
        df.to_csv(tmp, index=False)


def read_parquet_safe(path, columns: list[str] | None = None) -> pd.DataFrame:
    """Return parquet contents or an empty DataFrame if the file is absent.

    ``columns`` projects the read at the pyarrow layer (only those column chunks are
    decoded) — for callers that need a handful of scalar columns out of a wide,
    struct-heavy file.
    """
    p = Path(str(path))
    if not p.is_file():
        return pd.DataFrame()
    return pd.read_parquet(p, engine="pyarrow", columns=columns)


def read_parquet_columns(path, columns: list[str]) -> pd.DataFrame:
    """Read ``columns`` of a history day file, blank where the file predates one."""
    held = set(pq.read_schema(path).names)
    return pd.read_parquet(path, columns=[c for c in columns if c in held]).reindex(columns=columns)


def read_json(path, default):
    """Parse the JSON at ``path``, or return ``default`` when the file is absent."""
    p = Path(str(path))
    if not p.is_file():
        return default
    with p.open() as f:
        return json.load(f)


def write_history(df: pd.DataFrame, path: Path | None = None) -> None:
    """Atomically write the prediction history parquet, or the file of its shape at ``path``."""
    atomic_write_parquet(df, HISTORY_PATH if path is None else path)


# What a history file written before a column existed reads as there: every row it holds is a
# player's, and no run recorded its simulation, its fit distribution (shares, mean, median), the
# fit's price and picks, the offer fit's own chance beside the curve's, or a side the board
# named apart from the row's.
_HISTORY_FILL = {
    "Market Level": "player",
    **dict.fromkeys(
        [
            "Sim Prob",
            "Sim Mean",
            "Offer Fit Prob",
            "Model Share",
            "Book Share",
            "Sim Share",
            "Fit Mean",
            "Fit Median",
            "Fit Prob",
            "Fit Prob Low",
            "EV",
            "Pick",
            "Board Bet",
        ],
        np.nan,
    ),
}


def read_history(path: Path | str | None = None) -> pd.DataFrame:
    """Read the prediction history, or the copy at ``path`` (a frozen file, say).

    Columns a file predates are filled as ``_HISTORY_FILL`` says. A caller that writes the
    frame back, as prophecize and the nightly job do, heals the file.
    """
    history = read_parquet_safe(HISTORY_PATH if path is None else path)
    # pyarrow's allocator keeps the decode buffers it has freed, about a gigabyte on a year of
    # history, and the jobs that read this file run close to the production box's memory.
    pa.default_memory_pool().release_unused()
    for column, fill in _HISTORY_FILL.items():
        if column not in history:
            history[column] = fill
    return history


def _seq_to_list(v):
    if isinstance(v, tuple):
        return list(v)
    return v


def _list_to_tuple(v):
    if isinstance(v, list):
        return tuple(v)
    return v


def _parlay_day_path(day) -> Path:
    return Path(str(PARLAY_HIST_DIR)) / f"{day}.parquet"


def _parlay_day_files() -> list[Path]:
    return sorted(Path(str(PARLAY_HIST_DIR)).glob("*.parquet"))


def _write_parlay_day(day_df: pd.DataFrame, day) -> None:
    out = day_df.copy()
    for col in _PARLAY_LIST_COLS:
        if col in out.columns:
            out[col] = out[col].apply(_seq_to_list)
    atomic_write_parquet(out, _parlay_day_path(day))


def write_parlay_hist(df: pd.DataFrame, days: list[str] | None = None) -> None:
    """Write the parlay history as one parquet per game date.

    ``days=None`` is a full rewrite: every date in ``df`` is written, day files
    for dates absent from ``df`` are deleted, and the legacy single-file parquet
    is removed (this is also the migration path). Passing ``days`` writes only
    those dates' partitions — for callers like reflect that mutate a few recent
    days of an otherwise-unchanged frame.
    """
    if days is None:
        days = [] if df.empty else df["Date"].unique()
        keep = {f"{day}.parquet" for day in days}
        for stale in _parlay_day_files():
            if stale.name not in keep:
                stale.unlink()
        Path(str(PARLAY_HIST_PATH)).unlink(missing_ok=True)
    for day in days:
        _write_parlay_day(df.loc[df["Date"] == day], day)


def upsert_parlay_hist(new_df: pd.DataFrame, dedup_subset: list[str]) -> None:
    """Merge freshly built parlays into their day partitions.

    Reads only the day files ``new_df`` touches, keeps the new row on a
    ``dedup_subset`` collision, and rewrites just those partitions. If the
    legacy single-file history still exists it is migrated (partitioned and
    deleted) first, so the first post-deploy run self-migrates. Retention is
    :func:`trim_parlay_hist`'s job — it has to run on days that build no parlays.
    """
    if Path(str(PARLAY_HIST_PATH)).is_file():
        write_parlay_hist(read_parlay_hist())
    for day in new_df["Date"].unique():
        day_new = new_df.loc[new_df["Date"] == day]
        day_old = read_parquet_safe(_parlay_day_path(day))
        if not day_old.empty:
            day_new = concat_rows([day_new, day_old], ignore_index=True)
        _write_parlay_day(day_new.drop_duplicates(subset=dedup_subset, ignore_index=True), day)


def trim_parlay_hist(retention_days: int) -> int:
    """Delete day partitions older than the retention window; returns the count.

    Separate from ``upsert_parlay_hist`` so retention still runs on days that
    build no parlays -- folded into the upsert it silently stops trimming for
    any stretch where the pipeline produces nothing.
    """
    cutoff = pd.Timestamp.today().date() - pd.Timedelta(days=retention_days)
    trimmed = 0
    for day_file in _parlay_day_files():
        if pd.Timestamp(day_file.stem).date() < cutoff:
            day_file.unlink()
            trimmed += 1
    return trimmed


def parlay_hist_mtime() -> float:
    """Latest mtime across the day partitions and the legacy file (0.0 if none).

    Cache-invalidation key for the dashboard: every partition write replaces its
    file atomically with a fresh mtime, so the max moves on any upsert.
    """
    paths = [*_parlay_day_files(), Path(str(PARLAY_HIST_PATH))]
    return max((p.stat().st_mtime for p in paths if p.is_file()), default=0.0)


def read_parlay_hist(
    columns: list[str] | None = None, days: list[str] | None = None
) -> pd.DataFrame:
    """Read the parlay history (all day partitions, plus the legacy file if present).

    ``columns`` projects the read (pyarrow-level) for callers that only need scalar
    columns; the list<->tuple normalization then only touches whichever list columns
    were actually requested, and a column older day files lack reads blank there.
    ``days`` restricts the read to those date partitions, for callers that resolve a
    handful of recent days -- reading the whole history materializes every nested
    ``legs`` list as Python objects and costs GBs.

    A ``days`` read deliberately skips the legacy single file, which is not
    date-partitioned: callers that pass ``days`` migrate it first (see
    ``write_parlay_hist``) so the partitions are the sole source.
    """
    if days is not None:
        paths = [_parlay_day_path(d) for d in days]
    else:
        paths = [*_parlay_day_files(), Path(str(PARLAY_HIST_PATH))]
    frames = [
        read_parquet_columns(p, columns) if columns else pd.read_parquet(p)
        for p in paths
        if p.is_file()
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = concat_rows(frames, ignore_index=True)
    for col in _PARLAY_LIST_COLS:
        if col in df.columns:
            df[col] = df[col].apply(_list_to_tuple)
    return df


def upsert_story_log(rows: pd.DataFrame) -> None:
    """Merge logged stories into their day files; a story a later run retells keeps that text."""
    for day, told in rows.groupby("Date"):
        path = Path(str(STORY_LOG_DIR)) / f"{day}.parquet"
        logged = read_parquet_safe(path)
        stories = told if logged.empty else pd.concat([told, logged], ignore_index=True)
        atomic_write_parquet(
            stories.drop_duplicates(subset=_STORY_LOG_KEY, ignore_index=True), path
        )


def read_story_log(days: list[str] | None = None) -> pd.DataFrame:
    """The logged stories of ``days``, every logged day when omitted."""
    folder = Path(str(STORY_LOG_DIR))
    paths = (
        sorted(folder.glob("*.parquet"))
        if days is None
        else [folder / f"{day}.parquet" for day in days]
    )
    frames = [pd.read_parquet(path) for path in paths if path.is_file()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# A slip's dollars, exact to the cent a stake is cut to; twelve digits hold any bankroll.
_SLIP_MONEY = pd.ArrowDtype(pa.decimal128(12, 2))
_SLIP_MONEY_COLS = ["bankroll", "stake"]


def _slip_money(slips: pd.DataFrame) -> pd.DataFrame:
    """``slips`` with its dollar columns as decimals; a file from before they were holds floats."""
    return slips.astype(dict.fromkeys(slips.columns.intersection(_SLIP_MONEY_COLS), _SLIP_MONEY))


def _write_slips(slips: pd.DataFrame, path: Traversable) -> None:
    atomic_write_parquet(_slip_money(slips), path)


def read_user_slips() -> pd.DataFrame:
    """Return saved user slips, or an empty DataFrame when none are on disk."""
    return _slip_money(read_parquet_safe(USER_SLIPS_PATH))


def upsert_user_slip(row: dict) -> None:
    """Insert a slip or replace the existing one with the same ``slip_id``.

    "Lock it in" on a fresh slip appends; editing a locked slip and re-locking
    replaces its row in place (a re-lock resets the grading columns to pending).
    """
    kept = [
        slip for slip in read_user_slips().to_dict("records") if slip["slip_id"] != row["slip_id"]
    ]
    # From records, so a column takes its type from the slips that hold a value in it. A concat
    # reaches the same types only while pandas ignores an all-missing column, which pandas 3 ends.
    _write_slips(pd.DataFrame([*kept, row]), USER_SLIPS_PATH)


def write_user_slips(df: pd.DataFrame) -> None:
    """Atomically rewrite the whole user-slips table (nightly grading writeback)."""
    _write_slips(df, USER_SLIPS_PATH)


def delete_user_slip(slip_id: str) -> None:
    """Drop one slip by ``slip_id`` (the sidebar "Delete"); no-op if it's gone."""
    existing = read_user_slips()
    if existing.empty or "slip_id" not in existing.columns:
        return
    _write_slips(existing.loc[existing["slip_id"] != slip_id], USER_SLIPS_PATH)


def read_settled_slips() -> pd.DataFrame:
    """Return archived settled slips, or an empty DataFrame before the first one settles."""
    return _slip_money(read_parquet_safe(USER_SLIPS_SETTLED_PATH))


def archive_settled_slips(settled: pd.DataFrame) -> None:
    """Append settled slips to the archive; a ``slip_id`` already there is replaced.

    The replace makes a rerun after a failed clear of the live file idempotent.
    """
    existing = read_settled_slips()
    if not existing.empty:
        existing = existing.loc[~existing["slip_id"].isin(settled["slip_id"])]
    _write_slips(concat_rows([existing, settled], ignore_index=True), USER_SLIPS_SETTLED_PATH)


UPCOMING_EVENTS_PATH = _RUNTIME_DIR / "upcoming_events.json"
# vigil's fetches, held until a tick that gets the archive lock archives them. Only
# vigil writes it, so it never races the broad confer's rewrite of the ledger above.
CLOSE_LINE_CAPTURES_PATH = _RUNTIME_DIR / "close_line_captures.json"
ODDS_USAGE_LEDGER_PATH = _RUNTIME_DIR / "odds_api_usage.jsonl"
# Each due-gated cron stage's last success date (helpers/stages.py), so a weekly or monthly
# stage that missed its night runs on the next one.
STAGE_STAMPS_PATH = _RUNTIME_DIR / "stage_stamps.json"
# The scored records prophecize hands to the entry search, one row per offer with its
# ``Platform``: confer's ledger stage searches them again instead of rescoring the board.
LEDGER_POOL_PATH = _RUNTIME_DIR / "ledger_pool.parquet"


def read_upcoming_events() -> list[dict]:
    """Return the list of upcoming events, or empty list if the file is absent."""
    return read_json(UPCOMING_EVENTS_PATH, [])


def write_upcoming_events(events: list[dict]) -> None:
    """Atomically write the upcoming-events ledger as JSON."""
    atomic_write_json(events, UPCOMING_EVENTS_PATH)


def read_close_line_captures() -> list[dict]:
    """Return vigil's spooled captures, or empty list if the file is absent."""
    return read_json(CLOSE_LINE_CAPTURES_PATH, [])


def write_close_line_captures(captures: list[dict]) -> None:
    """Atomically write vigil's capture spool as JSON."""
    atomic_write_json(captures, CLOSE_LINE_CAPTURES_PATH)


def write_ledger_pool(records: dict[str, list[dict]]) -> None:
    """Atomically write each platform's scored records, tagged with their ``Platform``."""
    rows = [{**rec, "Platform": platform} for platform, recs in records.items() for rec in recs]
    # A day with nothing posted in our leagues still leaves the reader its Platform column.
    pool = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Platform"])
    atomic_write_parquet(pool, LEDGER_POOL_PATH)


def read_ledger_pool() -> dict[str, list[dict]]:
    """Return the pool's records by platform, as ``write_ledger_pool`` got them."""
    pool = pd.read_parquet(LEDGER_POOL_PATH)
    return {
        platform: rows.drop(columns="Platform").to_dict("records")
        for platform, rows in pool.groupby("Platform", sort=False)
    }


LEAGUE_ACTIVITY_PATH = _RUNTIME_DIR / "league_activity.json"


def read_league_activity() -> dict:
    """Return the league-activity snapshot, or empty dict if the file is absent."""
    return read_json(LEAGUE_ACTIVITY_PATH, {})


def write_league_activity(activity: dict) -> None:
    """Atomically write the league-activity snapshot as JSON."""
    atomic_write_json(activity, LEAGUE_ACTIVITY_PATH)


def read_modifier_overrides() -> dict:
    """Return the modifier-overrides overlay, or the empty shape if absent."""
    return read_json(MODIFIER_OVERRIDES_PATH, {"modifiers": {}, "rake": {}})


def write_modifier_overrides(overlay: dict) -> None:
    """Atomically write the modifier-overrides overlay as JSON."""
    atomic_write_json(overlay, MODIFIER_OVERRIDES_PATH)


def gamelog_paths(league: str):
    league = league.lower()
    base = LEAGUES_DIR / league
    return {
        "gamelog": base / "gamelog.parquet",
        "teamlog": base / "teamlog.parquet",
        "players_json": base / "players.json",
        "players_parquet": base / "players.parquet",
    }


def _coerce_object_columns_to_str(df: pd.DataFrame) -> pd.DataFrame:
    """Cast object columns with mixed concrete types to string.

    Pandas tolerates int+str in a single object column (MLB ``batSide`` has
    24k rows where the value is the int ``0`` instead of an L/R/S string).
    PyArrow does not — it raises on conversion. Coercing to string preserves
    every distinguishable value and keeps NaN as null.
    """
    for col in df.select_dtypes(include="object").columns:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        types = {type(v) for v in non_null}
        if len(types) > 1:
            df[col] = df[col].where(df[col].isna(), df[col].astype(str))
    return df


def _json_default(o):
    """Encode numpy scalars and pandas Timestamps the players dict tends to leak."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        v = float(o)
        return None if math.isnan(v) else v
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return str(o)


def _stringify_keys(obj):
    """Recursively cast dict keys to str so JSON can serialise int/numpy keys."""
    if isinstance(obj, dict):
        return {
            (str(int(k)) if isinstance(k, np.integer) else str(k)): _stringify_keys(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_stringify_keys(v) for v in obj]
    return obj


def _restore_int_keys(obj):
    """Restore numeric dict keys after a JSON round-trip.

    JSON only allows string keys; the league code paths use int year and int
    player-id keys. Convert back any key that parses cleanly as an int. Mixed
    keys like ``'2023-24'`` (NBA seasons) are left as strings.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            new_k = k
            if isinstance(k, str):
                stripped = k.lstrip("-")
                if stripped.isdigit():
                    new_k = int(k)
            out[new_k] = _restore_int_keys(v)
        return out
    if isinstance(obj, list):
        return [_restore_int_keys(v) for v in obj]
    return obj


def _write_players(players, paths) -> None:
    """Write ``players`` as parquet (DataFrame) or JSON (dict)."""
    json_path = Path(str(paths["players_json"]))
    parquet_path = Path(str(paths["players_parquet"]))
    if isinstance(players, pd.DataFrame):
        # Preserve the index — NFL's players DataFrame is indexed by player name.
        with atomic_tmp(parquet_path) as tmp:
            players.to_parquet(tmp, engine="pyarrow", compression="zstd")
        json_path.unlink(missing_ok=True)
        return
    payload = _stringify_keys(players if isinstance(players, dict) else {})
    with atomic_tmp(json_path) as tmp, tmp.open("w") as f:
        json.dump(payload, f, default=_json_default)
    parquet_path.unlink(missing_ok=True)


def _read_players(paths):
    parquet_path = Path(str(paths["players_parquet"]))
    if parquet_path.is_file():
        return pd.read_parquet(parquet_path, engine="pyarrow")
    json_path = Path(str(paths["players_json"]))
    if json_path.is_file():
        with json_path.open() as f:
            return _restore_int_keys(json.load(f))
    return None


def read_gamelog(league: str) -> dict:
    """Return ``{"players", "gamelog", "teamlog"}`` for the league.

    Returns empty DataFrames and an empty ``players`` dict when the parquet
    files are absent.
    """
    paths = gamelog_paths(league)
    gp = Path(str(paths["gamelog"]))
    if gp.is_file():
        gamelog = pd.read_parquet(gp, engine="pyarrow")
        teamlog_path = Path(str(paths["teamlog"]))
        teamlog = (
            pd.read_parquet(teamlog_path, engine="pyarrow")
            if teamlog_path.is_file()
            else pd.DataFrame()
        )
        players = _read_players(paths)
        if players is None:
            players = {}
        return {"players": players, "gamelog": gamelog, "teamlog": teamlog}

    return {"players": {}, "gamelog": pd.DataFrame(), "teamlog": pd.DataFrame()}


def write_gamelog(league: str, gamelog: pd.DataFrame, teamlog: pd.DataFrame, players) -> None:
    """Atomic-write per-league gamelog/teamlog parquet + players sidecar."""
    paths = gamelog_paths(league)
    gamelog = _coerce_object_columns_to_str(gamelog.copy())
    atomic_write_parquet(gamelog, paths["gamelog"], compression="zstd")
    if isinstance(teamlog, pd.DataFrame) and not teamlog.empty:
        teamlog = _coerce_object_columns_to_str(teamlog.copy())
        atomic_write_parquet(teamlog, paths["teamlog"], compression="zstd")
    _write_players(players, paths)
