"""Snapshot writers for the prediction pipeline.

`prophecize` writes the current run's scored offers and parlay candidates as
parquet snapshots that the Streamlit dashboard reads. Files land via atomic
rename so the dashboard never sees a torn read mid-run.
"""

from __future__ import annotations

import datetime
from collections.abc import Iterable

import numpy as np
import pandas as pd

from sportstradamus.blend.ev_stamp import EV_STAMP_COLS
from sportstradamus.game_lines import GAME_FIELDS, GAME_QUOTE_COLS
from sportstradamus.helpers.io import (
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
    PAIR_MODIFIER_COLS,
    SCRIPT_COLS,
    SIM_LEG_KEYS,
    atomic_write_json,
    atomic_write_parquet,
    upsert_story_log,
)
from sportstradamus.prediction.stories import STORIES_VERSION
from sportstradamus.prediction.stories.log import story_log_rows

# Display columns kept in current_offers.parquet. The dashboard reads:
# - Offer details: League, Date, Team, Opponent, Home (is Team the host — orders the
#   "{home} vs {away}" matchup label), Game (canonical matchup key),
#   Player, Market, Market Level (what the line is about: player, team, matchup or game),
#   Platform, Bet, Line, Consensus Line (the sportsbook consensus line from
#   archive.get_line, NaN when no sportsbook posts one — the Model-tab consensus marker,
#   distinct from the DFS app Line), Boost
# - Scoring: Win Prob (hit probability), Model EV (edge), Market EV, Projection (the served
#   model's mean), Kelly, Projection STD, Push Prob
# - Context: Avg 5, Avg H2H, Moneyline, O/U, DVPOA, Position (depth-chart label),
#   Star (player prominence in [0, 3], stories/lead.py),
#   Bats / Opp Hand / Lineup (MLB hitters only — batting side, probable starter's
#   throwing hand, and whether the batting slot is posted or the usual one)
# - Correlations: Corr Same, Corr Opp
# - Narrative: Why (precomputed "the case" string, prediction/stories) and SCRIPT_COLS, the
#   script read the details screen shows beside it
# - Stat key: Stat (for history lookups; with League, Date and Player, the key of the offer's
#   leg in current_sim_legs); Model Version (identity of the model that scored the leg)
# - Distribution: the columns blend.fit_curve.curve draws the offer's fit distribution from:
#   Dist, CV, Gate, Model Param and Served Skew (the served model's shape), Model PIT Recal
#   (its recal map), Book Base Mean, Book Param, Book Skew and Book Gate (the books'), and
#   Payout Over and Payout Under (each side's full decimal payout, 0 where the app does not
#   post it), which say whether the offer steers the curve
#
# EV_STAMP_COLS ride whole. The Board reads the fit's EV, win chance and picks, and its
# Projection is the median of the player-market's curve, Fit Median; the curve reads the
# pillars' shares. No page reads the sportsbooks' price at the offer's own line or the fit's
# lower bound yet.
#
# Dropped internal columns: Temperature, Disp Cal, Step, Market Prob, Player position
# (numeric depth slot — the resolved label rides in Position).
_OFFER_KEEP_COLS = [
    "League",
    "Date",
    "Commence",
    "Team",
    "Opponent",
    "Home",
    "Game",
    "Player",
    "Market",
    "Market Level",
    "Platform",
    "Bet",
    "Line",
    "Consensus Line",
    "Boost",
    "Opp Boost",
    "Payout Over",
    "Payout Under",
    "Win Prob",
    "Model EV",
    "Market EV",
    "Projection",
    "Kelly",
    "Projection STD",
    "Push Prob",
    "Avg 5",
    "Avg H2H",
    "Moneyline",
    "O/U",
    "DVPOA",
    "Position",
    "Star",
    "Bats",
    "Opp Hand",
    "Lineup",
    "Corr Same",
    "Corr Opp",
    "Why",
    *SCRIPT_COLS,
    "Stat",
    "Model Version",
    "Dist",
    "CV",
    "Gate",
    "Model Param",
    "Served Skew",
    "Model PIT Recal",
    "Book Base Mean",
    "Book Param",
    "Book Skew",
    "Book Gate",
    *(col for col in GAME_FIELDS.values() if col != "Commence"),
    *GAME_QUOTE_COLS,
    "Game Combinable",
    "Game Validated",
    "Main Line",
    *EV_STAMP_COLS,
]

# A row with no boost, no model edge, and no book edge carries no signal —
# it is a scoring artifact and is dropped before the snapshot is written.
_OFFER_SIGNAL_COLS = ["Boost", "Model EV", "Market EV"]

# Internal correlation cols dropped from current_parlays.parquet — these are
# scoring artifacts not useful for human review. `Fit Indep P` is kept (the value at
# the fitted chances if the legs were independent) so users can compare it with `EV`.
# `Bet ID` is an internal join key (leg-index tuple), not useful for human
# review.
_PARLAY_DROP_COLS = ["Corr Pairs", "Boost Pairs", "Indep PB", "Bet ID"]


def write_current_offers(
    offers: pd.DataFrame,
    parlays: pd.DataFrame,
    leagues: Iterable[str],
    platforms: Iterable[str],
    contest_variant: str = "pooled",
) -> None:
    """Write the current-run snapshot atomically.

    `offers` should be the concatenated per-platform offer frames `find_correlation`
    hands back (with a `Platform` column already attached). `parlays` is the
    deduped post-loop parlay_df. `contest_variant` is the Underdog payout
    variant the parlays were scored under, recorded in meta so the dashboard
    can display which payout schedule the EV column reflects. Empty inputs
    are still written so the dashboard reflects the most recent run.
    """
    offers_out = _normalize_offers(offers)
    parlays_out = _normalize_parlays(parlays)

    atomic_write_parquet(offers_out, CURRENT_OFFERS_PATH)
    atomic_write_parquet(parlays_out, CURRENT_PARLAYS_PATH)
    atomic_write_json(
        {
            "generated_at": datetime.datetime.now(datetime.UTC).replace(tzinfo=None).isoformat()
            + "Z",
            "leagues": sorted(set(leagues)),
            "platforms": sorted(set(platforms)),
            "contest_variant": contest_variant,
            "offer_rows": len(offers_out),
            "parlay_rows": len(parlays_out),
            "stories_version": STORIES_VERSION,
        },
        CURRENT_META_PATH,
    )


def write_current_sim_legs(legs: pd.DataFrame, offers: pd.DataFrame) -> None:
    """Write the simulation's legs of the snapshot's offers atomically.

    ``legs`` is the run's ``simulation.legs``; ``offers`` the frame ``write_current_offers``
    is handed. A leg no offer names on all of ``SIM_LEG_KEYS`` is left out: a platform that
    failed after its stamp leaves legs no board row reads. The dashboard draws an offer's fit
    distribution (``blend.fit_curve.curve``) from its board row and the leg its keys find
    here. Column-stable when empty, so a run that simulated nothing still writes a
    header-only sidecar.
    """
    # A run whose every platform failed hands over a frame without even its columns.
    posted = pd.MultiIndex.from_frame(offers.reindex(columns=SIM_LEG_KEYS))
    kept = legs[pd.MultiIndex.from_frame(legs[SIM_LEG_KEYS]).isin(posted)]
    atomic_write_parquet(kept[[*SIM_LEG_KEYS, "Values", "Mass"]], CURRENT_SIM_LEGS_PATH)


def write_current_sim_games(games: pd.DataFrame) -> None:
    """Write the run's simulated games atomically, one row a game.

    ``games`` is the run's ``simulation.games``, column-stable when the run simulated none, so
    a header-only sidecar still writes. The dashboard reads a game's simulated lines off it.
    """
    atomic_write_parquet(games, CURRENT_SIM_GAMES_PATH)


def write_game_forecasts(games: pd.DataFrame) -> None:
    """Publish the shared full and segment game distributions for the Games page."""
    atomic_write_parquet(games, CURRENT_GAME_FORECASTS_PATH)


def write_current_game_corr(corr_rows: list[dict] | pd.DataFrame) -> None:
    """Write the per-game correlation and pair-modifier snapshots atomically.

    ``corr_rows`` is the collector list filled by ``find_correlation`` (one row
    per game leg pair: ``Platform, League, Date, Game, leg_a, leg_b, rho, modifier``).
    Splits into two files: the rho slice (``League, Date, Game, leg_a, leg_b, rho``),
    deduped on the game + leg-pair key — the same pair recurs across
    platforms and across a player's multiple lines, and correlation is
    platform/line-independent — written to ``CURRENT_GAME_CORR_PATH``; and the
    sparse per-platform pair-payout-modifier slice (``PAIR_MODIFIER_COLS``, 1.0
    rows dropped, deduped per platform since a modifier depends on position/
    stat/direction and never on the line) written to
    ``CURRENT_PAIR_MODIFIERS_PATH``. Both written even when empty so the
    dashboard reflects the latest run.
    """
    pair = ["League", "Date", "Game", "leg_a", "leg_b"]
    df = pd.DataFrame(corr_rows, columns=["Platform", *pair, "rho", "modifier"])

    rho_df = df[[*pair, "rho"]]
    if not rho_df.empty:
        rho_df = rho_df.drop_duplicates(subset=pair, ignore_index=True)
    atomic_write_parquet(rho_df, CURRENT_GAME_CORR_PATH)

    mod_df = df.loc[df["modifier"] != 1.0, PAIR_MODIFIER_COLS]
    if not mod_df.empty:
        mod_df = mod_df.drop_duplicates(subset=["Platform", *pair], ignore_index=True)
    atomic_write_parquet(mod_df, CURRENT_PAIR_MODIFIERS_PATH)


def write_current_game_context(context: pd.DataFrame) -> None:
    """Write the per-game context snapshot atomically.

    ``context`` is the prebuilt ``stories.build_game_context`` frame (one row per
    ``(League, Game, Date)`` — game shape, derived spread, favorite). Written even when
    empty so the dashboard reflects the latest run.
    """
    atomic_write_parquet(context, CURRENT_GAME_CONTEXT_PATH)


def write_line_movement(movement: pd.DataFrame) -> None:
    """Write the per-offer DFS line-movement snapshot atomically.

    ``movement`` is the ``prediction.line_movement.build_line_movement`` frame:
    one row per ``(League, Platform, Market, Player, Date)``. The main line —
    each poll's rung priced nearest even money — carries the open/close, net
    move, change count and JSON sparkline ``series``; the fair line its price
    implies carries ``fair_move``, ``fair_series`` and ``n_price_moves`` (polls
    where only the price moved); and ``changes`` is the JSON list of polls where
    either line changed. Column-stable on an empty slate, so a header-only
    snapshot still writes for the dashboard to read.
    """
    atomic_write_parquet(movement, CURRENT_LINE_MOVEMENT_PATH)


def write_current_game_stories(stories: pd.DataFrame) -> None:
    """Write the per-game story-menu snapshot atomically.

    ``stories`` is the ``stories.build_game_stories`` frame: up to five stories
    per ``(platform, game)``, each with a Bankroll Builder and a Shoot-the-Moon
    parlay (one row per ``objective``). ``legs`` is a list of canonical
    structured legs (``sportstradamus.leg_schema.build_leg`` output, stored as a
    ``list<struct>`` parquet column). ``ev`` is the parlay's fitted value of
    a unit staked, ``joint_p`` that value over the payout, ``model_ev`` the
    model's claim for the same parlay, and ``kelly_stake`` 0.0 (no entry is
    staked, ``stories.menu._row``). ``lead_side`` / ``lead_player``
    name the side and player a led story is seeded on (``""`` when unled),
    ``star`` is the story's max player prominence, and ``lead`` flags the one
    story per platform/game/date the Games and Tonight tabs headline. The last
    five columns are the story's script read (``stories.menu._READ_COLS``),
    blank where its game is not simulated or its presets share one leg.
    ``build_game_stories`` returns a column-stable frame even with no stories, so
    an empty slate still writes a header-only snapshot the dashboard can read.
    """
    atomic_write_parquet(stories, CURRENT_GAME_STORIES_PATH)


def write_story_log(stories: pd.DataFrame, scored_at: pd.Timestamp) -> None:
    """Add this board's logged stories (``stories.log.story_log_rows``) to the story log.

    Each row is stamped with the run's ``scored_at`` and the ``STORIES_VERSION`` that wrote
    its text, so an audit can tell one wording from the next.
    """
    rows = story_log_rows(stories)
    upsert_story_log(rows.assign(stories_version=STORIES_VERSION, scored_at=scored_at))


def write_current_offer_details(details: pd.DataFrame) -> None:
    """Write the per-offer deep-dive detail prerender atomically.

    ``details`` is the ``stories.build_offer_details`` frame: one row per
    ``(League, Date, Player, Market, Opponent)`` with ``comps_vs_opp`` /
    ``volume_trend`` / ``other_stats`` JSON payloads the dashboard renders without
    recomputing. Column-stable even on an empty slate, so a header-only snapshot
    still writes for the dashboard to read.
    """
    atomic_write_parquet(details, CURRENT_OFFER_DETAILS_PATH)


def _normalize_offers(offers: pd.DataFrame) -> pd.DataFrame:
    if offers.empty:
        return pd.DataFrame(columns=_OFFER_KEEP_COLS)
    df = offers.replace([np.inf, -np.inf], np.nan).rename(
        columns={"Boost_Over": "Payout Over", "Boost_Under": "Payout Under"}
    )

    signal_cols = [c for c in _OFFER_SIGNAL_COLS if c in df.columns]
    if signal_cols:
        signal = df[signal_cols].fillna(0)
        forecasts = df["Game Market"].notna() if "Game Market" in df else False
        df = df.loc[(signal != 0).any(axis=1) | forecasts]

    # Ensure Gate is present (zero-inflation probability for ZINB, ZAGamma).
    if "Gate" not in df.columns:
        df["Gate"] = np.nan

    keep = [c for c in _OFFER_KEEP_COLS if c in df.columns]
    # EV orders the board; a leg the fit did not price follows, by the model's own EV.
    return df[keep].sort_values(["EV", "Model EV"], ascending=False, ignore_index=True)


def _normalize_parlays(parlays: pd.DataFrame) -> pd.DataFrame:
    if parlays.empty:
        return pd.DataFrame()
    df = parlays.drop(columns=_PARLAY_DROP_COLS, errors="ignore")
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.sort_values("EV", ascending=False, ignore_index=True)
