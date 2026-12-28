"""Comp features: what a player's comps say about him in a market.

``apply_comp_features`` writes the profile-level columns (``comps mean`` and its spread, band and
trend) while ``Stats.profile_market`` profiles a market; ``nonmlb_comp_features`` and
``mlb_comp_features`` write the matchup-conditional columns of a ``Stats.get_stats`` row
(``Player comps z`` and its siblings, ``Defense comp n``, ``Defense comp distance``). The pools
they read are built per league (``Stats._compute_comps``, :mod:`sportstradamus.stats.comp_pool`).
"""

import numpy as np
import pandas as pd

# Empirical-Bayes prior count for the ``comps mean (EB)`` shrinkage. The
# shrinkage weight is ``K / (K + n_eff)`` where ``n_eff`` is the sum of
# distance-weighted comp memberships (Efron & Morris 1975 JASA). At the
# NFL-weekly granularity Albert (2008) and the comp-research brief
# recommend K in the 8-12 band; 10 is the middle of that band.
_COMP_EB_PRIOR_K: float = 10.0

# Quantile bands for the ``comps p25`` / ``comps p75`` signals. Use the
# distance-weighted comp distribution rather than the raw comp set: a
# closer comp gets more vote, matching how ``comps mean`` is built.
_COMP_QUANTILE_LO: float = 0.25
_COMP_QUANTILE_HI: float = 0.75

# Half-life (days) for recency-weighting comp (comp, opponent) outcomes in the
# matchup-conditional comp lookup. A comp's game decays as
# ``exp(-days_ago / halflife)`` so recent matchups dominate the raw/z estimate.
# Cross-validated 2026-06-20 (held-out OOF): inert -- ``Player comps z recent`` is a
# recency-reweighted convex combination, so H only re-weights within the mean (OOF
# R² spread <= 0.0006 across H in {14..180}, all leagues); kept at 45.
_COMP_RECENCY_HALFLIFE_DAYS: float = 45.0


def _zscore_within_player(df: pd.DataFrame, player_col: str, market: str) -> pd.Series:
    """Z-score each row's ``market`` value against that player's own mean and std.

    Players with zero spread map to NaN before the divide and then fill 0, so a
    player with a flat history contributes a neutral score rather than a divide-by-
    zero. Casts ``df[market]`` to float in place; returns the z-scored series.
    """
    df[market] = df[market].astype(float)
    groups = df.groupby(player_col)[market]
    std = groups.transform("std").replace(0, np.nan)
    return ((df[market] - groups.transform("mean")) / std).fillna(0)


def _vectorized_weighted_quantiles(
    df_sorted: pd.DataFrame, qs: list[float]
) -> dict[float, pd.Series]:
    """Per-player distance-weighted quantile of ``comp_mean``.

    Replaces the per-group ``DataFrame.groupby.apply(_weighted_q)`` recipe
    with a single sort + cumsum + np.interp pass. ``df_sorted`` must hold
    ``['player', 'comp_mean', 'weight']`` already ordered by
    ``('player', 'comp_mean')``. Returns ``{q: Series(indexed by player)}``.
    """
    if df_sorted.empty:
        return {q: pd.Series(dtype=float) for q in qs}

    grouper = df_sorted.groupby("player", sort=False)
    group_sizes = grouper.size()
    players_idx = group_sizes.index
    sizes = group_sizes.to_numpy()
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    ends = starts + sizes

    cum_w = grouper["weight"].cumsum().to_numpy()
    total_w = grouper["weight"].transform("sum").to_numpy()
    cum_norm = np.divide(cum_w, total_w, out=np.zeros_like(cum_w), where=total_w > 0)
    vals = df_sorted["comp_mean"].to_numpy()

    results: dict[float, pd.Series] = {}
    for q in qs:
        out = np.full(len(players_idx), np.nan, dtype=np.float64)
        for i, (s, e) in enumerate(zip(starts, ends, strict=False)):
            if total_w[s] <= 0:
                continue
            out[i] = np.interp(q, cum_norm[s:e], vals[s:e])
        results[q] = pd.Series(out, index=players_idx)
    return results


def apply_comp_features(
    player_profile: pd.DataFrame, pairs: pd.DataFrame, _all_mean: pd.Series, _all_trend: pd.Series
) -> None:
    """Write the comp columns of ``player_profile`` in place, for the market being profiled.

    ``pairs`` is the active comp pool's ``(player, comp, weight)`` table
    (``Stats._comp_pairs``); ``_all_mean`` and ``_all_trend`` are each player's mean and recent
    slope in the market over the short gamelog. Nothing is written while the pool is empty or
    no comp has a mean.
    """
    if not pairs.empty:
        # Per-day dynamic step: bind market-specific ``_all_mean`` to the
        # cached static pairs. The Python tuple-loop that flattens
        # ``Stats.comps`` lives in ``Stats._comp_pairs`` and only runs on
        # comp-pool swap (per training week), not per gameday.
        _cp_df_p = pairs.loc[
            pairs["player"].isin(_all_mean.index), ["player", "comp", "weight"]
        ].copy()
        _cp_df_p["comp_mean"] = _cp_df_p["comp"].map(_all_mean)
        _cp_df_p = _cp_df_p.dropna(subset=["comp_mean"])
        if not _cp_df_p.empty:
            _wsum_p = (_cp_df_p["comp_mean"] * _cp_df_p["weight"]).groupby(_cp_df_p["player"]).sum()
            _wcnt_p = _cp_df_p["weight"].groupby(_cp_df_p["player"]).sum()
            _comp_wmean = (_wsum_p / _wcnt_p).reindex(player_profile.index)
            player_profile["comps mean"] = _comp_wmean

            # Empirical-Bayes shrinkage of the comp mean toward the
            # position baseline. ``_comp_wmean`` is the distance-
            # weighted estimator; ``n_eff`` (weight mass) substitutes
            # for sample size in the K/(K+n) shrinkage factor. The
            # baseline is the population mean of comp means rather
            # than the global market mean -- that's the right anchor
            # because the comp pool already filters on the position's
            # usage band.
            _baseline = float(_cp_df_p["comp_mean"].mean())
            _shrinkage = _wcnt_p / (_wcnt_p + _COMP_EB_PRIOR_K)
            _comp_eb = (_shrinkage * _comp_wmean + (1.0 - _shrinkage) * _baseline).reindex(
                player_profile.index
            )
            player_profile["comps mean (EB)"] = _comp_eb

            # Distance-weighted comp p25 / p75: np.interp(q, cum_w_norm, sorted_vals)
            # vectorized across all players via :func:`_vectorized_weighted_quantiles`.
            _sorted = (
                _cp_df_p[["player", "comp_mean", "weight"]]
                .sort_values(["player", "comp_mean"])
                .reset_index(drop=True)
            )
            _qs = _vectorized_weighted_quantiles(_sorted, [_COMP_QUANTILE_LO, _COMP_QUANTILE_HI])
            player_profile["comps p25"] = _qs[_COMP_QUANTILE_LO].reindex(player_profile.index)
            player_profile["comps p75"] = _qs[_COMP_QUANTILE_HI].reindex(player_profile.index)

            # Wide comp spread flags an unreliable ``comps mean`` anchor.
            _dev = _cp_df_p["comp_mean"] - _cp_df_p["player"].map(_comp_wmean)
            _wvar = (_dev**2 * _cp_df_p["weight"]).groupby(_cp_df_p["player"]).sum() / _wcnt_p
            player_profile["comps std"] = np.sqrt(_wvar).reindex(player_profile.index)

            # Distance-weighted mean of comps' recent market slope -- mirrors
            # comps mean but over the per-player trend (_all_trend) rather
            # than the level (_all_mean).
            _cg = _cp_df_p.assign(comp_trend=_cp_df_p["comp"].map(_all_trend)).dropna(
                subset=["comp_trend"]
            )
            _g_wsum = (_cg["comp_trend"] * _cg["weight"]).groupby(_cg["player"]).sum()
            _g_wcnt = _cg["weight"].groupby(_cg["player"]).sum()
            player_profile["comps trend"] = (_g_wsum / _g_wcnt).reindex(player_profile.index)


def mlb_comp_features(
    stats, defstats, market, opponents, *, is_pitch_market, short_gamelog, log_strings, comps
):
    """MLB per-player comp-z: z-score each comp's outcome vs this opponent."""
    player_col = log_strings["player"]
    opp_col = log_strings["opponent"]
    for player in stats.index:
        compGames = _mlb_comp_games(
            player, market, is_pitch_market, stats, short_gamelog, player_col, comps
        )
        if compGames is None:
            continue
        scores = _zscore_within_player(compGames, player_col, market)
        compGames[market] = scores
        opp_comp_games = compGames.loc[compGames[opp_col] == opponents[player], market]
        stats.loc[player, "Player comps z"] = opp_comp_games.mean()
        defstats.loc[player, "comp n"] = opp_comp_games.count()


def _mlb_comp_ids(pool: dict, pid) -> list:
    """Comp id list for ``pid`` from a discretized ``{"comps": [...]}`` comp pool.

    Falls back to ``[pid]`` (self-comp) when the pool has no entry, matching the
    legacy bare-list ``pool.get(pid, [pid])`` behavior now that MLB affinity pools
    carry the ``{"comps": ..., "distances": ...}`` shape shared with the other
    leagues' KNN comps.
    """
    return pool.get(pid, {"comps": [pid]})["comps"]


def _mlb_comp_games(player, market, is_pitch_market, stats, short_gamelog, player_col, comp_pools):
    """Comp games backing one MLB player's comp-z, or ``None`` to skip the player.

    For hitter markets also writes ``stats["Pitcher comps"]`` (the player's mean
    vs their comparable opposing pitchers) before returning.
    """
    playerGames = short_gamelog.loc[short_gamelog[player_col] == player]
    if playerGames.empty:
        return None
    pid = playerGames["playerId"].mode()[0]
    if is_pitch_market:
        comps = _mlb_comp_ids(comp_pools["pitchers"], pid)
        compGames = short_gamelog.loc[
            short_gamelog["playerId"].isin(comps) & short_gamelog["starting pitcher"]
        ].copy()
        return None if compGames.empty else compGames

    comps = _mlb_comp_ids(comp_pools["hitters"], pid)
    compGames = short_gamelog.loc[
        short_gamelog["playerId"].isin(comps) & short_gamelog["starting batter"]
    ].copy()
    if compGames.empty:
        return None

    pitch_id = short_gamelog.loc[short_gamelog[player_col] == player, "opponent pitcher id"]
    if pitch_id.empty:
        return None

    pitch_id = pitch_id.mode()[0]
    pitchComps = _mlb_comp_ids(comp_pools["pitchers"], pitch_id)
    pitchGames = playerGames.loc[playerGames["opponent pitcher id"].isin(pitchComps)]
    if pitchGames.empty or pitchGames[market].mean() == 0:
        stats.loc[player, "Pitcher comps"] = 0
    else:
        stats.loc[player, "Pitcher comps"] = playerGames[market].mean() / pitchGames[market].mean()
    return compGames


def nonmlb_comp_features(
    stats, defstats, market, opponents, date, *, short_gamelog, log_strings, pairs, positions
):
    """Non-MLB matchup-conditional comp lookup (vectorized).

    The static ``(player, comp, position, dist, weight)`` table is built once per
    comp-pool swap by ``Stats._comp_pairs``; here we attach the per-call opponent
    and merge against the per-day z-scored gamelog to get each comp's outcome vs
    this opponent, z-scored against the comp's own baseline and distance-weighted.
    QW-5 adds a recency-weighted raw-scale mean and a recency-weighted z sibling.
    """
    opp_col = log_strings["opponent"]
    player_col = log_strings["player"]
    date_col = log_strings["date"]
    gl_z = short_gamelog[[player_col, opp_col, market, date_col]].copy()
    gl_z["_mkt_zscore"] = _zscore_within_player(gl_z, player_col, market)
    _days_ago = (pd.Timestamp(date) - pd.to_datetime(gl_z[date_col])).dt.days
    gl_z["_recency_w"] = np.exp(-_days_ago / _COMP_RECENCY_HALFLIFE_DAYS)

    if pairs.empty:
        return
    pos_idx = stats["Player position"].astype(int) - 1
    valid = (pos_idx >= 0) & (pos_idx < len(positions))
    if not valid.any():
        return

    expected_pos = pd.Series(
        np.asarray(positions)[pos_idx[valid].to_numpy()],
        index=stats.index[valid],
        name="expected_pos",
    )
    # Keep only pairs whose position matches the stats-side position assignment.
    # Preserves the original lookup semantics (``comps[stats_position].get(
    # player, ...)``) for players whose ``Player position`` disagrees with the
    # comp-pool assignment.
    cp_df = pairs.merge(
        expected_pos.rename_axis("target_player").reset_index(),
        left_on="player",
        right_on="target_player",
        how="inner",
    )
    cp_df = cp_df[cp_df["position"] == cp_df["expected_pos"]]
    if cp_df.empty:
        return

    cp_df["opp"] = cp_df["player"].map(opponents)
    # Mean distance to comps (player-side uniqueness signal -- not matchup-
    # dependent). Carried on defstats only because cached training matrices know
    # it under the ``Defense `` prefix.
    defstats["comp distance"] = cp_df.groupby("player")["dist"].mean().reindex(defstats.index)
    merged = cp_df.merge(
        gl_z[[player_col, opp_col, market, "_mkt_zscore", "_recency_w"]],
        left_on=["comp", "opp"],
        right_on=[player_col, opp_col],
        how="inner",
        suffixes=("", "_gl"),
    )
    merged["weighted_z"] = merged["_mkt_zscore"] * merged["weight"]
    comp_wsum = merged.groupby("player")["weighted_z"].sum()
    comp_wcount = merged.groupby("player")["weight"].sum()
    stats["Player comps z"] = (comp_wsum / comp_wcount).reindex(stats.index).fillna(0.0)
    # Count of (comp, opponent) game observations backing each ``Player comps z``
    # estimate. Stays on defstats for cached-matrix compatibility.
    defstats["comp n"] = merged.groupby("player").size().reindex(defstats.index)

    # Emitted alongside ``Player comps z`` (which stays distance-only) so
    # the A/B picks the winner rather than silently regressing the shipped feature.
    merged["_rw"] = merged["weight"] * merged["_recency_w"]
    _rw_sum = merged.groupby("player")["_rw"].sum()
    merged["_weighted_raw"] = merged[market] * merged["_rw"]
    stats["Player comps raw"] = (
        (merged.groupby("player")["_weighted_raw"].sum() / _rw_sum).reindex(stats.index).fillna(0.0)
    )
    merged["_weighted_z_recent"] = merged["_mkt_zscore"] * merged["_rw"]
    stats["Player comps z recent"] = (
        (merged.groupby("player")["_weighted_z_recent"].sum() / _rw_sum)
        .reindex(stats.index)
        .fillna(0.0)
    )
