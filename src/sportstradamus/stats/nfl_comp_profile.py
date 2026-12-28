"""The NFL comp lookback rule and the FantasyPoints profile frames read through it.

``lookback_windows`` says which weeks a target game may look back over;
``compute_comp_profile`` aggregates the stored snapshots over them for the comp pool and
``compute_fp_asof_features`` for the as-of feature columns. ``StatsNFL`` resolves the
target week and caches the results.
"""

import pandas as pd

from sportstradamus.helpers import remove_accents
from sportstradamus.stats import nfl_fp_loader, nfl_fp_weekly_aggregate

# Phase-1.5 lookback rule:
#   - Post-week-4 (target_week >= 5) of the target's season: comp pool is
#     restricted to current-season weeks 1..target_week-1 (no prior season).
#     ~4 in-season games are more predictive of the next game than last
#     year's full-season number for the same player.
#   - Pre-week-5 (target_week 1..4): not enough current-season sample to
#     stand alone, so the prior season's BACK HALF (weeks 11..18 -- last
#     8 weeks of the regular season) is blended with any current-season
#     games already played. The back-half-only choice trims early-season
#     noise from the prior year on the assumption that late-season form
#     is more representative of the player's current talent level.
# These thresholds encode the operator-confirmed rule; the named constants
# document the policy rather than burying it as a magic literal inside
# build_comp_profile / lookback_windows.
COMP_LOOKBACK_CURRENT_SEASON_ONLY_WEEK = 5
COMP_LOOKBACK_PRIOR_SEASON_FROM_WEEK = 11

# Default NFL regular-season length in weeks; the season-CSV path used 17
# (pre-2021) / 18 (2021+). Phase-1.5 always reads the per-game weekly
# snapshots, so 18 is the right ceiling for the comp lookback window.
NFL_REGULAR_SEASON_WEEKS = 18

# Number of prior NFL seasons retained in the legacy (None-date) fallback
# path. Only used when ``build_comp_profile`` is called without a
# ``target_game_date`` -- the post-Phase-1.5 production path uses the
# back-half rule above instead.
COMP_PRIOR_SEASON_DEPTH = 3


def lookback_windows(target_season: int, target_week: int | None) -> list[tuple[int, int, int]]:
    """Return the ``[(season, start_week, end_week), ...]`` list for the comp lookback.

    Encodes the Phase-1.5 rule. Documented case-by-case so future
    edits to the cutoff land here in one place rather than scattered
    across the aggregation path.

    **Postseason-clean contract** (pinned by
    ``tests/golden/test_nfl_stats.py``):

    * Regular-season targets (``target_week`` in 1..18) MUST NOT pull
      any window past ``NFL_REGULAR_SEASON_WEEKS = 18``. The
      prior-season window caps at 18 explicitly; the current-season
      window caps at ``target_week - 1 <= 17``. Postseason rows are a
      measurably different distribution at team grain (2022 W11-18
      vs W19-22 measured PROE +8.4pp, ``def_two_high_pct`` +7.7pp,
      dropbacks/game +9.2%); blending them into a reg-season prior
      biases the feature in the wrong direction. Full diagnostic +
      cross-sport precedent: Phase 2.1 section of the team-features
      plan doc.
    * Postseason targets (``target_week`` in 19..22) pass through the
      post-cutoff branch and pull ``(target_season, 1, target_week - 1)``,
      which DOES include this season's earlier postseason rows. That
      is the symmetric rule's INCLUDE branch -- a postseason target
      should see postseason priors. The branch is unreachable today
      (no postseason props are priced), but the test pins it so a
      future tightening does not kill it before the operator decides
      to price one.
    """
    if target_week is None:
        # Legacy fallback -- full-season aggregates for prior 3 + current.
        # Cap at NFL_REGULAR_SEASON_WEEKS so optimize_comp_weights' default
        # path inherits the postseason-clean contract above.
        return [
            (s, 1, NFL_REGULAR_SEASON_WEEKS)
            for s in range(
                target_season - COMP_PRIOR_SEASON_DEPTH,
                target_season + 1,
            )
        ]
    if target_week >= COMP_LOOKBACK_CURRENT_SEASON_ONLY_WEEK:
        # Post-cutoff -- current season only. For target_week in 5..18 the
        # ``target_week - 1`` end is <= 17 (reg-season only); for
        # target_week in 19..22 (postseason target) the end >= 18 and
        # postseason rows are intentionally included per the symmetric rule.
        return [(target_season, 1, target_week - 1)]
    # Pre-week-5 -- prior season's back half (clipped at 18 -- the cap is
    # load-bearing, not cosmetic) + current partial (if any).
    windows = [
        (
            target_season - 1,
            COMP_LOOKBACK_PRIOR_SEASON_FROM_WEEK,
            NFL_REGULAR_SEASON_WEEKS,
        )
    ]
    if target_week > 1:
        windows.append((target_season, 1, target_week - 1))
    return windows


def compute_comp_profile(cache_key: tuple[int, int | None], *, snapshot_only: bool) -> pd.DataFrame:
    """Aggregate the per-game snapshots into a comp-profile frame for one cell.

    Applies the Phase-1.5 lookback rule:

    * ``target_week is None`` -> legacy fallback. Load full-season
      aggregates for the prior 3 seasons + current season,
      season-by-season, then rolling-transform + latest-row dedupe.
      Per-season independent aggregation matches the pre-Phase-1.5
      contract for callers (e.g. ``optimize_comp_weights``) that
      haven't been migrated to per-game-date comp profiles yet.
    * ``target_week < 5`` -> pre-cutoff. Prior season's back half
      (weeks ``COMP_LOOKBACK_PRIOR_SEASON_FROM_WEEK..18``) BLENDED
      with the current season's partial weeks through
      ``target_week - 1``. "Blended" here means a player's per-game
      rows from BOTH seasons land in one aggregate row -- the
      aggregator pools raw per-game data across windows before the
      per-player groupby, so a player with 8 prior-back-half games
      + 2 current-season games gets one 10-game aggregate (not
      most-recent-season-wins).
    * ``target_week >= 5`` -> post-cutoff. Current season only,
      weeks ``1..target_week - 1``. Prior seasons drop out because
      ~4 in-season games are more predictive of the next game than
      last year's full-season number for the same player (the comp
      pool also restricts to current-season players who have a
      meaningful in-season sample).
    """
    target_season, target_week = cache_key
    windows = lookback_windows(target_season, target_week)
    if target_week is None:
        return _compute_comp_profile_legacy(windows, snapshot_only=snapshot_only)

    playerProfile = nfl_fp_weekly_aggregate.load_multi_window_one_year(
        windows,
        snapshot_only=snapshot_only,
    )
    if playerProfile.empty:
        return playerProfile
    playerProfile = playerProfile.copy()
    playerProfile["season"] = target_season

    if "Name" in playerProfile.columns:
        playerProfile = playerProfile.assign(player=playerProfile["Name"])
    return playerProfile


def _compute_comp_profile_legacy(
    windows: list[tuple[int, int, int]], *, snapshot_only: bool
) -> pd.DataFrame:
    """Per-season aggregation + rolling-transform path used by the None-date fallback.

    Preserves the pre-Phase-1.5 contract: aggregate each season
    independently, stack, run ``apply_rolling_transforms`` for
    cross-season smoothing, then keep the most-recent row per
    player. Callers that pass a ``target_game_date`` route through
    the pooled aggregator instead.
    """
    per_year_frames: list[pd.DataFrame] = []
    for season, start_week, end_week in windows:
        per_year = nfl_fp_weekly_aggregate.load_window_one_year(
            season,
            start_week,
            end_week,
            snapshot_only=snapshot_only,
        )
        if per_year.empty:
            continue
        per_year = per_year.copy()
        per_year["season"] = season
        per_year_frames.append(per_year)

    if not per_year_frames:
        return pd.DataFrame()

    stacked = pd.concat(per_year_frames)
    stacked = nfl_fp_loader.apply_rolling_transforms(stacked)
    stacked = stacked.sort_values("season", kind="stable")
    playerProfile = stacked.loc[~stacked.index.duplicated(keep="last")]

    if "Name" in playerProfile.columns:
        # The concat-then-sort can leave a NaN ``Name`` cell for any
        # row whose player only appeared in one of the lookback's
        # seasons; remove_accents chokes on NaN. Drop those before
        # re-indexing rather than letting the dispatch fail.
        playerProfile = playerProfile.dropna(subset=["Name"])
        if playerProfile.empty:
            return playerProfile
        playerProfile = playerProfile.assign(player=playerProfile["Name"])
        playerProfile.index = playerProfile["Name"].apply(remove_accents)
    return playerProfile


def compute_fp_asof_features(
    season: int, week: int, *, snapshot_only: bool, player_col: str
) -> pd.DataFrame | None:
    """Load FP season-to-date profile for ``(season, week-1)`` and rename to raw ``{col}_asof``.

    Pre-week-5 routes to the prior season's late weeks via
    ``COMP_LOOKBACK_PRIOR_SEASON_FROM_WEEK..NFL_REGULAR_SEASON_WEEKS``;
    this mirrors the comp-profile blend semantics so the early-season
    asof view sees real signal instead of an empty frame.
    """
    lookback_week = max(week - 1, 0)
    if lookback_week >= 1:
        frame = nfl_fp_weekly_aggregate.load_through_one_year(
            season,
            target_week=lookback_week,
            snapshot_only=snapshot_only,
        )
    else:
        # Early-season: fall back to prior season's late weeks.
        frame = nfl_fp_weekly_aggregate.load_through_one_year(
            season - 1,
            target_week=NFL_REGULAR_SEASON_WEEKS,
            snapshot_only=snapshot_only,
        )
    if frame is None or frame.empty or "Name" not in frame.columns:
        return None
    frame = frame.copy()
    # Drop rows with missing player names (rare aggregation artifacts).
    frame = frame.loc[frame["Name"].notna()]
    if frame.empty:
        return None
    # Join key matches the gamelog ``player display name`` after the
    # ``remove_accents`` pass that ``base_profile`` applies to
    # short_gamelog. Both sides must strip accents for the merge to land.
    frame.index = frame["Name"].astype(str).apply(remove_accents)
    frame.index.name = player_col
    meta = {"Name", "Team", "position"}
    feat_cols = [c for c in frame.columns if c not in meta]
    if not feat_cols:
        return None
    out = frame[feat_cols].copy()
    # Drop duplicate-index rows (player traded mid-season -> two Team rows).
    # Keep the row with the most non-NaN cells so we don't lose signal to
    # the smaller-sample team's snapshot.
    if out.index.has_duplicates:
        non_na_rank = out.notna().sum(axis=1)
        out = out.assign(_rank=non_na_rank).sort_values("_rank", ascending=False)
        out = out[~out.index.duplicated(keep="first")].drop(columns="_rank")
    # Emit raw ``{col}_asof`` (no Player prefix). Downstream
    # ``add_prefix("Player ")`` in get_stats / get_feature_columns
    # prepends the namespace once, producing ``Player {col}_asof``.
    # Prefixing here would double-prefix to ``Player Player {col}_asof``.
    out.columns = [f"{c}_asof" for c in out.columns]
    return out
