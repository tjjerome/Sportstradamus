"""Shared data loading and state for the Sportstradamus dashboard.

All surfaces import from here to get cached DataFrames and filters.
"""

import importlib.resources as pkg_resources
import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus import data
from sportstradamus.analysis import annotate_offer_outcomes
from sportstradamus.dashboard.components import constellation_shapes
from sportstradamus.dashboard.components.constellation_slate import GameShape, slate_shapes
from sportstradamus.dashboard.components.hero import section
from sportstradamus.dashboard.components.lab_filters import FILTER_AXES
from sportstradamus.helpers.io import (
    CALIBRATION_SUMMARY_PATH,
    CURRENT_GAME_CONTEXT_PATH,
    CURRENT_GAME_CORR_PATH,
    CURRENT_GAME_FORECASTS_PATH,
    CURRENT_GAME_STORIES_PATH,
    CURRENT_LINE_MOVEMENT_PATH,
    CURRENT_META_PATH,
    CURRENT_OFFER_DETAILS_PATH,
    CURRENT_OFFERS_PATH,
    CURRENT_PAIR_MODIFIERS_PATH,
    CURRENT_PARLAYS_PATH,
    CURRENT_SIM_GAMES_PATH,
    CURRENT_SIM_LEGS_PATH,
    ENTRY_RESULTS_PATH,
    GAME_APP_REPLAY_SCORECARD_PATH,
    HISTORY_PATH,
    LINE_MOVEMENT_COLS,
    LINE_MOVEMENT_KEYS,
    LIVE_FIT_PATH,
    MODEL_STATS_PATH,
    PAIR_MODIFIER_COLS,
    PARLAY_HIST_PATH,
    PILLAR_CALIBRATION_PATH,
    PILLAR_SCORES_PATH,
    PLAY_RECORD_PATH,
    PROFIT_SIM_SUMMARY_PATH,
    SIM_FITS_PATH,
    SIM_GAME_KEYS,
    SIM_HEALTH_PATH,
    USER_SLIPS_PATH,
    USER_SLIPS_SETTLED_PATH,
    parlay_hist_mtime,
    read_history,
    read_parlay_hist,
    read_parquet_safe,
    read_settled_slips,
    read_user_slips,
)
from sportstradamus.history_schema import DECISION_COLS, PREDICTION_KEY, PREDICTION_LEVEL_COLS
from sportstradamus.realized import last_scored_lines, settled_offers
from sportstradamus.strategies.slip_engine import modifier_map, rho_map

# Column names that differ across league gamelog parquets.
# Keys: player, date, opp (None if not available), home (None if not available).
GAMELOG_SCHEMA = {
    "NBA": {
        "file": "leagues/nba/gamelog.parquet",
        "player": "PLAYER_NAME",
        "date": "GAME_DATE",
        "opp": "OPP",
        "home": "HOME",
    },
    "WNBA": {
        "file": "leagues/wnba/gamelog.parquet",
        "player": "PLAYER_NAME",
        "date": "GAME_DATE",
        "opp": "OPP",
        "home": "HOME",
    },
    "MLB": {
        "file": "leagues/mlb/gamelog.parquet",
        "player": "playerName",
        "date": "gameDate",
        "opp": "opponent",
        "home": "home",
    },
    "NHL": {
        "file": "leagues/nhl/gamelog.parquet",
        "player": "playerName",
        "date": "gameDate",
        "opp": "opponent",
        "home": "home",
    },
    "NFL": {
        "file": "leagues/nfl/gamelog.parquet",
        "player": "player display name",
        "date": None,
        "opp": None,
        "home": None,
    },
}

# Stats-page time-window menu: label -> lookback days (None = all time).
TIMEFRAME_OPTIONS = {
    "All time": None,
    "Last 7 days": 7,
    "Last 30 days": 30,
    "Last 3 months": 91,
    "Last 6 months": 183,
    "Last year": 365,
}


# Entries per snapshot loader. A loader is keyed on its file's mtime, so a cron rewrite
# makes a new entry and the stale one is evicted as least recently used; no TTL, because a
# timed expiry emptied every cache every ten minutes and made the next click pay for all of
# them. One entry for a loader of one file; more where one loader reads several keys.
_SNAPSHOT_ENTRIES = 1
# The full parlay read and Lab Correlations' projected one.
_PARLAY_ENTRIES = 2
# The nightly files read through _load_nightly_cached (eleven today), with room.
_NIGHTLY_ENTRIES = 16
# The dates one offers snapshot spans: a slate runs about a week ahead.
_SLATE_DATE_ENTRIES = 8

# TTL for static config loaders (stat_meta.json, stat_tooltips.json). No mtime key — these
# files change only on deploy, so a 1-hour TTL is sufficient.
_STATIC_CONFIG_TTL_SECONDS = 3600

# The decision-time history columns the pages' numbers read; the loader drops the others, which
# only research reads, to hold down a frame of about 1 GB. realized.last_scored_lines counts a
# moved prop once by Scored At. A game line settles by its own result at its posted price
# (analysis.annotate_offer_outcomes, realized.settled_offers): without the Game columns it reads
# as a player prop, graded on Actual against Line and paid at the pick'em baseline. Interval
# coverage (analysis.interval_hits) draws a SkewNormal row by its Served Skew.
_PAGE_DECISION_COLS = (
    "Scored At",
    "Game Market",
    "Game Result",
    "Game ID",
    "Game Option ID",
    "Served Skew",
)

# Graded offer frames kept per filter setting: each is a few hundred MB pickled, and a few
# cover flipping between the Receipts and Diagnostics filters.
_OFFER_CACHE_ENTRIES = 4


def _mtime(path) -> float:
    """Return the parquet/JSON file's mtime, or 0.0 if absent.

    Used as a cache key so Streamlit re-reads when cron rewrites a snapshot.
    Passed by value into private ``_load_*_cached`` helpers alongside the
    path itself; mtime alone is not a unique cache key across tests, which
    each point the same path constant at a different tmp file — two
    ``_load_*_cached`` calls a test apart can otherwise collide on a stale
    entry. The function body doesn't always touch either value directly,
    but Streamlit hashes both as the key.
    """
    p = Path(str(path))
    return p.stat().st_mtime if p.is_file() else 0.0


def format_ts(ts: str) -> str:
    """Convert a raw timestamp string to a friendly local-time label.

    Handles UTC ISO strings (with Z suffix), naive local strings, and fallback values.
    Returns a human-readable format like "May 15 at 10:42 PM".
    """
    if not ts or ts in ("no run on record", "no meditate run on record"):
        return ts
    ts_norm = ts.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(ts_norm)
    except ValueError:
        try:
            dt = datetime.strptime(ts_norm, "%Y-%m-%d %H:%M")
        except ValueError:
            return ts
    local_dt = dt.astimezone()
    return local_dt.strftime("%b %-d at %-I:%M %p")


# cache_resource, not cache_data: cache_data unpickled a fresh copy of the whole ~1 GB frame
# on every call, half a second each and a copy per session. Nothing writes to it: every
# reader filters or copies first.
@st.cache_resource(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading prediction history...")
def _load_history_cached(path: Path, mtime: float) -> pd.DataFrame:
    """Cached read of the prediction-history parquet.

    ``path`` + ``mtime`` form the cache key: path alone so two different
    paths (e.g. two tests' tmp fixtures) never share an entry; mtime so a
    fresh cron write invalidates it. ``read_history()`` re-resolves the path
    itself, so ``path`` isn't touched in the body beyond keying the cache.
    """
    # errors="ignore": a parquet may predate a column.
    history = read_history().drop(
        columns=[col for col in DECISION_COLS if col not in _PAGE_DECISION_COLS], errors="ignore"
    )
    if history.empty:
        return history

    # Ensure prediction-level columns exist for backward compatibility
    for col in [*PREDICTION_LEVEL_COLS, "Actual"]:
        if col not in history.columns:
            history[col] = np.nan
    return history


def load_history() -> pd.DataFrame:
    """Load prediction history from parquet (path+mtime-keyed cache).

    Flat one-row-per-(prediction x book offer) schema; prediction-level
    columns are duplicated across every offer row for the same prediction.
    """
    return _load_history_cached(HISTORY_PATH, _mtime(HISTORY_PATH))


@st.cache_data(max_entries=_PARLAY_ENTRIES, show_spinner="Loading parlay history...")
def _load_parlays_cached(path: Path, mtime: float, columns: tuple[str, ...] | None) -> pd.DataFrame:
    parlays = read_parlay_hist(columns=list(columns) if columns else None)
    if parlays.empty:
        return parlays

    if columns is None:
        # Full reads back-fill correlation/Indep columns absent from older runs; a
        # projected read asks for an explicit, known-present column set, so it skips this.
        for col in ["Corr Pairs", "Boost Pairs", "Fit Indep P", "Indep PB"]:
            if col not in parlays.columns:
                parlays[col] = np.nan
    return parlays


def load_parlays(columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Parlay history from parquet, keyed on path+mtime so cron rewrites invalidate the cache.

    ``columns`` projects the read to a scalar subset (Lab Correlations does this — the
    full history carries multi-GB ``list<float>`` struct columns it never plots).
    """
    key = tuple(columns) if columns else None
    return _load_parlays_cached(PARLAY_HIST_PATH, parlay_hist_mtime(), key)


# What a snapshot written before a column existed reads in its place: no prominence, for
# the EV stamp's columns (blend/ev_stamp.py) a leg nobody priced and nobody picked, a
# player's leg with no simulation chance (no team line was written before the level was),
# and no fit distribution: no mean or median, no offer's own fitted chance to tilt one to,
# no pillar shares and nothing to rebuild one from.
_OFFER_DEFAULTS = {
    "Star": 0.0,
    "Game Market": None,
    "Fit Prob": np.nan,
    "EV": np.nan,
    "Pick": False,
    "Main Line": True,
    "Market Level": "player",
    "Sim Prob": np.nan,
    "Script": "",
    "Commence": None,
    **dict.fromkeys(
        [
            "Fit Mean",
            "Fit Median",
            "Offer Fit Prob",
            "Model Share",
            "Book Share",
            "Sim Share",
            "Sim Mean",
            "Model Param",
            "Served Skew",
            "Book Base Mean",
            "Book Param",
            "Book Skew",
            "Book Gate",
            "Payout Over",
            "Payout Under",
        ],
        np.nan,
    ),
}
# The same for the entry snapshots: one written before the fit priced entries has no
# fitted EV, so its readers take their not-priced path, and a story from before the lead
# flag leads nothing.
_PARLAY_DEFAULTS = {"EV": np.nan}
_STORY_DEFAULTS = {"lead": False, "lead_side": "", "ev": np.nan, "sim_joint": np.nan}


def _with_defaults(df: pd.DataFrame, defaults: dict) -> pd.DataFrame:
    """``df`` with each column of ``defaults`` it predates added at its default value."""
    return df.assign(**{col: v for col, v in defaults.items() if col not in df.columns})


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading current offers...")
def _load_current_offers_cached(path: Path, mtime: float) -> pd.DataFrame:
    return _with_defaults(read_parquet_safe(path), _OFFER_DEFAULTS)


def load_current_offers() -> pd.DataFrame:
    """Today's scored offers from the latest ``prophecize`` snapshot.

    A column the snapshot predates reads its ``_OFFER_DEFAULTS`` value, so a dashboard
    restarted on the pull that brought it keeps rendering until the next ``prophecize``
    writes the real values: ``Star`` (player prominence) 0.0, the EV stamp's ``Fit Prob``
    and ``EV`` blank with ``Pick`` False, ``Main Line`` True (every row shown),
    ``Market Level`` "player", ``Sim Prob`` blank,
    ``Script`` "" (no script read), ``Commence`` blank (start unknown), and the fit distribution's ``Fit Mean``, ``Fit Median``,
    ``Offer Fit Prob``, pillar shares, ``Sim Mean`` and rebuild columns blank.
    """
    offers = _load_current_offers_cached(CURRENT_OFFERS_PATH, _mtime(CURRENT_OFFERS_PATH))
    if offers.empty:
        return offers.reindex(columns=offers.columns.union(["Game", "Date", "Platform", "League"]))
    return offers


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading current parlays...")
def _load_current_parlays_cached(path: Path, mtime: float) -> pd.DataFrame:
    return _with_defaults(read_parquet_safe(path), _PARLAY_DEFAULTS)


def load_current_parlays() -> pd.DataFrame:
    """Today's parlay candidates from the latest ``prophecize`` snapshot.

    ``EV`` (the fitted value of a unit staked, the rank key) sits beside ``Model EV`` (the
    model's claim); a snapshot written before the fit priced entries reads ``EV`` blank.
    """
    return _load_current_parlays_cached(CURRENT_PARLAYS_PATH, _mtime(CURRENT_PARLAYS_PATH))


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading correlation slices...")
def _load_current_game_corr_cached(path: Path, mtime: float) -> pd.DataFrame:
    return read_parquet_safe(path)


def load_current_game_corr() -> pd.DataFrame:
    """Per-game leg-pair correlation slices from the latest ``prophecize`` snapshot.

    Columns ``League, Date, Game, leg_a, leg_b, rho`` with leg key ``Player|Market|Bet``;
    joins ``current_offers`` on the league, date and canonical ``Game`` key. Indexed by
    :func:`load_pair_rho`.
    """
    return _load_current_game_corr_cached(CURRENT_GAME_CORR_PATH, _mtime(CURRENT_GAME_CORR_PATH))


# cache_resource, not cache_data: the slip scorer reads this map on every price, and
# cache_data would unpickle a fresh copy of it per call. Nothing writes to it.
@st.cache_resource(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading pair modifiers...")
def _load_pair_modifiers_cached(path: Path, mtime: float) -> dict:
    return modifier_map(read_parquet_safe(path).reindex(columns=PAIR_MODIFIER_COLS))


def load_pair_modifiers() -> dict:
    """Per-platform same-game leg-pair payout modifiers from the latest ``prophecize`` snapshot.

    Indexed ``Platform`` → game → the pair's two ``Player|Market|Bet`` keys → modifier
    (``slip_engine.modifier_map``). Only pairs whose modifier isn't 1.0 are on record, and
    0.0 means the app refuses the pair; a missing snapshot (before the first run that
    writes it) reads as no pairs.
    """
    return _load_pair_modifiers_cached(
        CURRENT_PAIR_MODIFIERS_PATH, _mtime(CURRENT_PAIR_MODIFIERS_PATH)
    )


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading story menu...")
def _load_current_game_stories_cached(path: Path, mtime: float) -> pd.DataFrame:
    return _with_defaults(read_parquet_safe(path), _STORY_DEFAULTS)


def load_current_game_stories() -> pd.DataFrame:
    """Per-(platform, game) story menu from the latest ``prophecize`` snapshot.

    Keys ``platform, League, Game, Date, story_id, objective`` with ``legs`` the preset's
    canonical legs. Per row: ``headline``, ``ev`` (the fitted value of a unit staked),
    ``joint_p`` (the fitted joint chance, ``ev`` over the payout), ``model_ev`` (the
    model's claim), ``kelly_stake`` (0.0), ``bet_size``, ``lead`` and ``lead_side``. A
    snapshot written before a column existed reads ``ev`` blank (not priced),
    ``lead``/``lead_side`` as ``False``/``""`` and ``sim_joint`` blank (no script read:
    ``script``, ``script_joint``, ``script_mark`` and ``script_team`` ride with it). Games
    uses the script context only.
    """
    return _load_current_game_stories_cached(
        CURRENT_GAME_STORIES_PATH, _mtime(CURRENT_GAME_STORIES_PATH)
    )


# One cached read for the parquet files the recurring jobs (``reflect``, ``meditate``) write.
@st.cache_data(max_entries=_NIGHTLY_ENTRIES, show_spinner=False)
def _load_nightly_cached(path: Path, mtime: float) -> pd.DataFrame:
    return read_parquet_safe(path)


def load_entry_results() -> pd.DataFrame:
    return _load_nightly_cached(ENTRY_RESULTS_PATH, _mtime(ENTRY_RESULTS_PATH))


def load_profit_sim_summary() -> pd.DataFrame:
    """Precomputed strategy x horizon profit-sim grid from the latest ``reflect`` run.

    Columns ``Strategy, Horizon, ROI, Sharpe, Max Drawdown, Win%``. Receipts reads
    this instead of running the Monte-Carlo backtest at page load; empty when
    ``reflect`` has not written it yet.
    """
    return _load_nightly_cached(PROFIT_SIM_SUMMARY_PATH, _mtime(PROFIT_SIM_SUMMARY_PATH))


def load_calibration_summary() -> pd.DataFrame:
    """Precomputed reliability grid from the latest ``reflect`` run.

    ``realized.calibration_summary``: one row per (cohort x alt-line split x prob bin),
    columns ``Cohort, Alt Line, Bin, Predicted, Actual, N, ECE, ROI`` with ``Cohort``
    ``"posted"`` or ``"recommended"``. Receipts reads this instead of re-binning history
    at page load; empty when ``reflect`` has not written it yet.
    """
    return _load_nightly_cached(CALIBRATION_SUMMARY_PATH, _mtime(CALIBRATION_SUMMARY_PATH))


def load_play_record() -> pd.DataFrame:
    """Each play's record by league and pick kind, as the nightly job wrote it.

    Columns are ``plays.PLAY_RECORD_COLS``. An empty record (before the job's first run) still
    carries the key columns ``play``, ``league`` and ``kind`` used by the Lab.
    """
    record = _load_nightly_cached(PLAY_RECORD_PATH, _mtime(PLAY_RECORD_PATH))
    return record if not record.empty else pd.DataFrame(columns=["play", "league", "kind"])


def load_live_fit() -> pd.DataFrame:
    """The EV fit's weights by league, pick kind, book class and level, as the job wrote them.

    Columns are ``live_fit.FIT_COLS``; empty before the nightly job's first run.
    """
    return _load_nightly_cached(LIVE_FIT_PATH, _mtime(LIVE_FIT_PATH))


def load_game_replay() -> pd.DataFrame:
    """Shared forecasts and pooled game-line returns from the last reflect run."""
    return _load_nightly_cached(
        GAME_APP_REPLAY_SCORECARD_PATH, _mtime(GAME_APP_REPLAY_SCORECARD_PATH)
    )


def load_pillar_scores() -> pd.DataFrame:
    """Each pillar's accuracy on the EV fit's settled window, beside the app's price.

    Columns are ``pillar_scores.SCORE_COLS``; empty before the nightly job's first run.
    """
    return _load_nightly_cached(PILLAR_SCORES_PATH, _mtime(PILLAR_SCORES_PATH))


def load_pillar_calibration() -> pd.DataFrame:
    """Each pillar's chances in bins, beside how often the sides they named hit.

    Columns are ``pillar_scores.CALIBRATION_COLS``; empty before the nightly job's first run.
    """
    return _load_nightly_cached(PILLAR_CALIBRATION_PATH, _mtime(PILLAR_CALIBRATION_PATH))


def load_sim_health() -> pd.DataFrame:
    """The game simulation's health checks, one row a check, every night ``reflect`` kept.

    Columns are ``simulation.health.COLUMNS``; empty before the first night's check.
    """
    return _load_nightly_cached(SIM_HEALTH_PATH, _mtime(SIM_HEALTH_PATH))


def load_sim_fits() -> pd.DataFrame:
    """The settings each weekly refit of a simulation's table chose, one row a setting.

    Columns are ``time, league, through, git_sha, layout, setting, group, value, at_bound``
    (``simulation.football.league``); empty before the first refit records them.
    """
    return _load_nightly_cached(SIM_FITS_PATH, _mtime(SIM_FITS_PATH))


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading game context...")
def _load_current_game_context_cached(path: Path, mtime: float) -> pd.DataFrame:
    return read_parquet_safe(path)


def load_current_game_context() -> pd.DataFrame:
    """Per-game context (total/spread/shape) from the latest snapshot, one row per
    ``League, Game, Date``.
    """
    return _load_current_game_context_cached(
        CURRENT_GAME_CONTEXT_PATH, _mtime(CURRENT_GAME_CONTEXT_PATH)
    )


# cache_resource, not cache_data: the map holds every game's whole rho dict, and
# cache_data unpickled a fresh copy of it on every call, most of a second per rerun.
# Nothing writes to it.
@st.cache_resource(max_entries=_SNAPSHOT_ENTRIES, show_spinner=False)
def _load_pair_rho_cached(path: Path, mtime: float) -> dict:
    return rho_map(load_current_game_corr())


def load_pair_rho() -> dict:
    """Each game's pair correlations, built once per snapshot and shared across reruns.

    Indexed game → the pair's two ``Player|Market|Bet`` keys → ρ
    (``slip_engine.rho_map``): the pair lookup the slip scorer, the star map's edges and
    the night's shape deal read.
    """
    return _load_pair_rho_cached(CURRENT_GAME_CORR_PATH, _mtime(CURRENT_GAME_CORR_PATH))


@st.cache_data(max_entries=_SLATE_DATE_ENTRIES, show_spinner=False)
def _load_slate_shapes_cached(
    offers_path: Path,
    offers_mtime: float,
    corr_path: Path,
    corr_mtime: float,
    catalog_mtime_ns: int,
    date: str,
) -> dict[tuple[str, str], GameShape]:
    slate = load_current_offers()
    return slate_shapes(slate.loc[slate["Date"].astype(str) == date], load_pair_rho(), date)


def load_slate_shapes(date: str) -> dict[tuple[str, str], GameShape]:
    """Every game on ``date`` dealt its constellation (``constellation_slate.slate_shapes``).

    Dealing classifies each game's correlation web across the whole night, about a second
    of work, so it is cached on both snapshots and on the shape catalog's mtime: a tuning
    edit still re-deals on the next rerun.
    """
    return _load_slate_shapes_cached(
        CURRENT_OFFERS_PATH,
        _mtime(CURRENT_OFFERS_PATH),
        CURRENT_GAME_CORR_PATH,
        _mtime(CURRENT_GAME_CORR_PATH),
        constellation_shapes.CATALOG_PATH.stat().st_mtime_ns,
        date,
    )


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading line movement...")
def _load_current_line_movement_cached(path: Path, mtime: float) -> pd.DataFrame:
    # An absent export reindexes to float keys, which an empty board's string keys refuse.
    movement = read_parquet_safe(path).reindex(columns=LINE_MOVEMENT_COLS)
    return movement.astype(dict.fromkeys(LINE_MOVEMENT_KEYS, object))


def load_current_line_movement() -> pd.DataFrame:
    """Per-offer DFS line trajectories from the latest ``prophecize`` snapshot.

    One row per ``League, Platform, Market, Player, Date`` (``Market`` the raw slug): the
    posted main line's ``open_line``/``close_line``/``move``/``n_moves`` and ``series``, the
    fair line's ``n_price_moves``/``fair_move``/``fair_series`` the Board draws, the
    per-poll ``changes``, and the first/last timestamps (the two series and ``changes`` are
    JSON text). Reindexed to ``LINE_MOVEMENT_COLS``, so an absent export — or a snapshot
    written before a column existed, until the next ``prophecize`` — still reads
    column-stable, the missing columns blank, and the Board's join simply finds nothing.
    """
    return _load_current_line_movement_cached(
        CURRENT_LINE_MOVEMENT_PATH, _mtime(CURRENT_LINE_MOVEMENT_PATH)
    )


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading offer details...")
def _load_current_offer_details_cached(path: Path, mtime: float) -> pd.DataFrame:
    return read_parquet_safe(path)


def load_current_offer_details() -> pd.DataFrame:
    """Prerendered deep-dive detail rows from the latest ``prophecize`` snapshot.

    One row per ``League, Date, Player, Market, Opponent`` with JSON-string
    ``comps_vs_opp`` / ``volume_trend`` / ``other_stats`` columns the deep-dive
    Comps and Other-stats tabs decode. Empty when the sidecar is absent.
    """
    return _load_current_offer_details_cached(
        CURRENT_OFFER_DETAILS_PATH, _mtime(CURRENT_OFFER_DETAILS_PATH)
    )


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading simulated legs...")
def _load_current_sim_legs_cached(path: Path, mtime: float) -> pd.DataFrame:
    return read_parquet_safe(path)


def load_current_sim_legs() -> pd.DataFrame:
    """Each simulated player-market's distribution from the latest ``prophecize`` snapshot.

    One row per ``SIM_LEG_KEYS`` (``League, Date, Player, Stat``) with list columns ``Values``
    and ``Mass``, the simulation's outcomes and their weights, from which the deep dive draws
    the fit's distribution. Empty when the sidecar is absent.
    """
    return _load_current_sim_legs_cached(CURRENT_SIM_LEGS_PATH, _mtime(CURRENT_SIM_LEGS_PATH))


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading simulated games...")
def _load_current_sim_games_cached(path: Path, mtime: float) -> pd.DataFrame:
    games = read_parquet_safe(path)
    # An absent sidecar has no columns, and a page finds its game on the keys.
    return games if games.columns.size else games.reindex(columns=SIM_GAME_KEYS)


def load_current_sim_games() -> pd.DataFrame:
    """Each simulated game's scores and game lines from the latest ``prophecize`` snapshot.

    One row per ``SIM_GAME_KEYS`` (``League, Date, Game``): the teams, the books' team totals
    the games were weighed to, and for the full game and the first segment (``First ...``) the
    mean scores, the home side's win chance, the tie chance, the even-money ``Total`` and each
    line's simulated ``Values`` with their ``Mass`` (``Total``, ``Spread``, the home score less
    the away score, ``Away`` and ``Home``). No rows, on the keys alone, when the sidecar is
    absent.
    """
    return _load_current_sim_games_cached(CURRENT_SIM_GAMES_PATH, _mtime(CURRENT_SIM_GAMES_PATH))


def load_game_forecasts() -> pd.DataFrame:
    """The board's blended game projections and any available segment forecasts."""
    path = CURRENT_GAME_FORECASTS_PATH
    return _load_current_sim_games_cached(path, _mtime(path))


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner=False)
def _load_user_slips_cached(path: Path, mtime: float) -> pd.DataFrame:
    return read_user_slips()


def load_user_slips() -> pd.DataFrame:
    """User-saved slips (dashboard 'Lock it in'); graded nightly. path+mtime-keyed cache."""
    return _load_user_slips_cached(USER_SLIPS_PATH, _mtime(USER_SLIPS_PATH))


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner=False)
def _load_settled_slips_cached(path: Path, mtime: float) -> pd.DataFrame:
    return read_settled_slips()


def load_settled_slips() -> pd.DataFrame:
    """User slips nightly has graded and moved off the shelf. path+mtime-keyed cache."""
    return _load_settled_slips_cached(USER_SLIPS_SETTLED_PATH, _mtime(USER_SLIPS_SETTLED_PATH))


# cache_resource, not cache_data: the Games map's hover cards read the whole season log on
# every rerun, and cache_data unpickled a fresh copy of it each time.
@st.cache_resource(max_entries=len(GAMELOG_SCHEMA), show_spinner=False)
def _load_gamelog_cached(league: str, mtime: float) -> pd.DataFrame:
    schema = GAMELOG_SCHEMA.get(league)
    if schema is None:
        return pd.DataFrame()
    return read_parquet_safe(pkg_resources.files(data) / schema["file"])


def load_gamelog(league: str) -> pd.DataFrame:
    """Load the full season gamelog parquet for a league (mtime-keyed cache).

    Returns an empty DataFrame if the league is unrecognised or the file is
    missing.  Callers are responsible for filtering to the relevant player and
    stat column, and must not modify the frame: every caller shares one copy.
    """
    schema = GAMELOG_SCHEMA.get(league)
    gamelog_path = pkg_resources.files(data) / schema["file"] if schema else None
    return _load_gamelog_cached(league, _mtime(gamelog_path) if gamelog_path else 0.0)


_CORR_MARKET_SUMMARY_COLUMNS = ["market_a", "market_b", "rho_mean", "n_teams", "scope"]


def _corr_market_summary_path(league: str) -> Path:
    league_dir = pkg_resources.files(data) / "leagues" / league.lower()
    return Path(str(league_dir / "corr_market_summary.parquet"))


@st.cache_data(max_entries=len(GAMELOG_SCHEMA), show_spinner=False)
def _load_corr_market_summary_cached(league: str, mtime: float) -> pd.DataFrame:
    df = read_parquet_safe(_corr_market_summary_path(league))
    return df if not df.empty else pd.DataFrame(columns=_CORR_MARKET_SUMMARY_COLUMNS)


def load_corr_market_summary(league: str) -> pd.DataFrame:
    """Market-pair mean-correlation summary for a league (mtime-keyed cache).

    Columns ``market_a, market_b, rho_mean, n_teams, scope`` (scope is
    ``same_team``, ``opposing``, or ``same_player``; regenerated files add
    ``n_teams_distinct``), written by ``training.correlate``'s
    ``_write_corr_outputs``. Returns an empty DataFrame for a league with no
    corr data generated yet — callers caption that rather than crash.
    """
    path = _corr_market_summary_path(league)
    return _load_corr_market_summary_cached(league, _mtime(path))


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES)
def _load_current_meta_cached(path: Path, mtime: float) -> dict:
    try:
        with path.open() as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def load_current_meta() -> dict:
    """Snapshot metadata (timestamp, leagues, platforms, row counts; path+mtime-keyed)."""
    return _load_current_meta_cached(CURRENT_META_PATH, _mtime(CURRENT_META_PATH))


@st.cache_data(max_entries=_SNAPSHOT_ENTRIES, show_spinner="Loading model training stats...")
def _load_model_stats_cached(path: Path, mtime: float) -> pd.DataFrame:
    return read_parquet_safe(path)


def load_model_stats() -> pd.DataFrame:
    """Per-(league, market, metric_row) training diagnostics from ``meditate``."""
    return _load_model_stats_cached(MODEL_STATS_PATH, _mtime(MODEL_STATS_PATH))


# Axes that are always present on a stat_meta.json cell. The rest of FILTER_AXES are
# sparse Optuna search axes that default to "none" when absent.
_ALWAYS_PRESENT_AXES = ("dist", "target_normalization", "posthoc", "shipped")


@st.cache_data(ttl=_STATIC_CONFIG_TTL_SECONDS, show_spinner="Loading stat meta...")
def load_stat_meta() -> pd.DataFrame:
    """One row per ``(league, market)`` cell of ``stat_meta.json``, sparse axes defaulted.

    Columns: ``league, market`` + :data:`~sportstradamus.dashboard.components.lab_filters.FILTER_AXES`
    — ``dist, target_normalization, posthoc, blending, hpo_selection,
    count_dispersion_objective, zinb_mode, shipped``. Feeds the shared Lab
    filter panel (``lab_filters.render_lab_filters``); a committed-config read,
    so no archive/pipeline dependency.
    """
    with open(pkg_resources.files(data) / "config" / "stat_meta.json") as f:
        raw: dict[str, dict[str, dict]] = json.load(f)

    rows = []
    for league, markets in raw.items():
        for market, cell in markets.items():
            row = {"league": league, "market": market}
            for axis in FILTER_AXES:
                row[axis] = cell[axis] if axis in _ALWAYS_PRESENT_AXES else cell.get(axis, "none")
            rows.append(row)

    return pd.DataFrame(rows, columns=["league", "market", *FILTER_AXES])


@st.cache_data(ttl=_STATIC_CONFIG_TTL_SECONDS, show_spinner=False)
def load_stat_tooltips() -> dict[str, dict[str, str]]:
    """Per-league ``{stat: tooltip}`` glosses for the deep-dive Other-stats tab."""
    with open(pkg_resources.files(data) / "config" / "stat_tooltips.json") as f:
        return json.load(f)


def load_resolve_meta() -> dict:
    """Load nightly resolution metadata (last run time, counts, what failed).

    Returns a dict with keys: last_run, history_resolved, parlays_resolved, failed.
    Returns empty dict if file doesn't exist (nightly hasn't run yet).
    """
    meta_path = pkg_resources.files(data) / "runtime" / "resolve_meta.json"
    try:
        with meta_path.open() as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def warn_failed_resolution(meta: dict) -> None:
    """Warn when the nightly run behind ``meta`` failed a grade or settle stage.

    Its timestamp is fresh all the same, so without this the page reads as up to date. A file
    an older run wrote has no ``failed`` key.
    """
    if meta.get("failed"):
        st.warning(f"The nightly run failed to resolve: {', '.join(meta['failed'])}.")


def sport_filtered(df: pd.DataFrame, sport: str | None = None) -> pd.DataFrame:
    """Narrow ``df`` to ``sport``, by default the app-level switch (``st.session_state["sport"]``).

    Matches a ``League`` or lowercase ``league`` column (the training stats frame uses the
    latter). Returns ``df`` unchanged when "All" is selected or neither column is present.
    Empty-result handling stays with the caller — each surface words its own message.
    """
    sport = sport or st.session_state.get("sport", "All")
    if sport == "All":
        return df
    league_col = next((c for c in ("League", "league") if c in df.columns), None)
    if league_col is None:
        return df
    return df.loc[df[league_col] == sport]


def get_filtered_history(
    history: pd.DataFrame,
    leagues: list | None = None,
    platforms: list | None = None,
    markets: list | None = None,
    date_range: tuple | None = None,
    min_model_p: float | None = None,
) -> pd.DataFrame:
    """Annotate offer outcomes, keep each prop at its last scoring and apply sidebar filters.

    Returns a per-offer DataFrame: every history column (the EV stamp's ``Fit Prob``,
    ``EV`` and ``Pick`` among them, blank on rows scored before the stamp) plus ``Result``,
    ``Hit``, and the model's ``Model EV``, ``Market EV`` and ``Kelly`` at the payout.
    """
    df = annotate_offer_outcomes(history)
    if df.empty:
        return df

    # Ahead of the drops: with a pushed last line gone, an older line of the prop would read
    # as its last scoring and count in its place.
    df = df.loc[last_scored_lines(df)]
    df = df.dropna(subset=["Result"])
    df = df.loc[df["Result"] != "Push"]

    if leagues:
        df = df.loc[df["League"].isin(leagues)]
    if platforms:
        df = df.loc[df["Platform"].isin(platforms)]
    if markets:
        df = df.loc[df["Market"].isin(markets)]
    if date_range:
        df["_date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date
        df = df.loc[(df["_date"] >= date_range[0]) & (df["_date"] <= date_range[1])]
    if min_model_p is not None:
        df = df.loc[df["Win Prob"] >= min_model_p]

    return df


def get_prediction_history(
    history: pd.DataFrame,
    leagues: list | None = None,
    date_range: tuple | None = None,
) -> pd.DataFrame:
    """Return one row per prediction (deduped on the identity key) for coverage analysis.

    Filters by league and date range, then collapses the flat one-row-per-offer
    frame down to one row per :data:`~sportstradamus.history_schema.PREDICTION_KEY`.
    """
    # Masks, not a scratch column: ``history`` is the cached frame every session shares.
    df = history
    if leagues:
        df = df.loc[df["League"].isin(leagues)]
    if date_range:
        dates = pd.to_datetime(df["Date"], errors="coerce").dt.date
        df = df.loc[(dates >= date_range[0]) & (dates <= date_range[1])]

    return df.drop_duplicates(subset=PREDICTION_KEY, keep="last")


def _extract_platforms(history):
    """Extract unique platform names from the Platform column."""
    if "Platform" in history.columns:
        return sorted(set(history["Platform"].dropna().unique()))
    return []


def sidebar_filters(
    history: pd.DataFrame,
    key_prefix: str = "",
    *,
    time_window_key: str | None = None,
) -> dict:
    """Render sidebar filters and return filter values.

    When ``time_window_key`` is set, a Time-window selectbox renders under the same
    Filters header and the returned dict's ``cutoff`` is the date that window starts at
    (``None`` for "All time" or when no window is requested).
    """
    with st.sidebar:
        section("Filters")
        if st.button(
            ":material/refresh:",
            key=f"{key_prefix}refresh_data",
            help="Force-reload all parquet snapshots, bypassing the data cache.",
            type="tertiary",
        ):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    cutoff = None
    if time_window_key is not None:
        time_window = st.sidebar.selectbox(
            "Time window",
            list(TIMEFRAME_OPTIONS.keys()),
            index=0,
            key=time_window_key,
            label_visibility="collapsed",
        )
        window_days = TIMEFRAME_OPTIONS[time_window]
        if window_days is not None:
            cutoff = datetime.today().date() - timedelta(days=window_days)

    if not history.empty:
        # One parse per distinct date, not per row of a million-row frame.
        dates = pd.to_datetime(history["Date"].drop_duplicates(), errors="coerce").dropna()
        min_date = dates.min().date()
        max_date = dates.max().date()
    else:
        min_date = datetime.today().date() - timedelta(days=365)
        max_date = datetime.today().date()

    date_range = st.sidebar.date_input(
        "Date range",
        value=(max(min_date, max_date - timedelta(days=90)), max_date),
        min_value=min_date,
        max_value=max_date,
        key=f"{key_prefix}date_range",
        label_visibility="collapsed",
    )
    if len(date_range) == 1:
        date_range = (date_range[0], max_date)

    leagues = sorted(history["League"].dropna().unique()) if not history.empty else []
    selected_leagues = st.sidebar.multiselect(
        "Leagues",
        leagues,
        default=leagues,
        key=f"{key_prefix}leagues",
        label_visibility="collapsed",
    )

    platforms = _extract_platforms(history)
    selected_platforms = st.sidebar.multiselect(
        "Platforms",
        platforms,
        default=platforms,
        key=f"{key_prefix}platforms",
        label_visibility="collapsed",
    )

    return {
        "date_range": date_range,
        "leagues": selected_leagues,
        "platforms": selected_platforms,
        "cutoff": cutoff,
    }


def load_resolved_history_or_stop() -> pd.DataFrame:
    """Load prediction history for a stats page, or ``st.stop()`` the page if absent.

    Shared stats-page preamble: stops with a warning when no history exists,
    otherwise captions the last-resolved timestamp and returns the frame.
    """
    history = load_history()
    if history.empty:
        st.warning("No prediction history found.")
        st.stop()
    meta = load_resolve_meta()
    if meta.get("last_run"):
        st.caption(format_ts(meta["last_run"]))
    warn_failed_resolution(meta)
    return history


# Keyed on the history file and the filters, so a rerun that leaves them alone (a window,
# look-back or tab pick) reads the graded offers back instead of regrading every row.
@st.cache_data(
    max_entries=_OFFER_CACHE_ENTRIES,
    show_spinner="Grading settled offers...",
)
def _posted_offers_cached(
    path: Path,
    mtime: float,
    sport: str,
    leagues: tuple[str, ...],
    platforms: tuple[str, ...],
    date_range: tuple,
) -> pd.DataFrame:
    history = sport_filtered(_load_history_cached(path, mtime), sport)
    graded = get_filtered_history(
        history, leagues=list(leagues), platforms=list(platforms), date_range=date_range
    )
    return settled_offers(graded)


def posted_offers_or_stop(filters: dict) -> pd.DataFrame:
    """Sport- and sidebar-filtered settled offers the platform posted, or ``st.stop()``.

    ``realized.settled_offers`` over :func:`get_filtered_history`: one row per posted
    offer per platform carrying ``Payout``, ``Breakeven``, ``Hit``, ``Unit``,
    ``Recommended`` and ``Quote``. Unposted sides (``Boost == 0``) drop out here, so every
    realized number a page shows reads the universe the nightly ledger prices. A settled game
    line the model never priced is in it with a blank ``Win Prob``.
    """
    offers = _posted_offers_cached(
        HISTORY_PATH,
        _mtime(HISTORY_PATH),
        st.session_state.get("sport", "All"),
        tuple(filters["leagues"]),
        tuple(filters["platforms"]),
        tuple(filters["date_range"]),
    )
    if offers.empty:
        st.info("No posted, settled offers match the current filters.")
        st.stop()
    return offers
