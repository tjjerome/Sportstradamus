"""Volume projections: a volume model's decoded forecast joined onto a league's player profile.

``load_volume_model_params`` is the head every league's ``get_volume_stats`` shares;
``apply_volume_budget`` and ``scale_team_volume_to_budget`` then fit a team's projections to
the total it can share out.
"""

import importlib.resources as pkg_resources
import os.path
import pickle

import numpy as np
import pandas as pd

from sportstradamus import data
from sportstradamus.helpers import predictive_std, set_model_start_values
from sportstradamus.spiderLogger import logger
from sportstradamus.stats.model_dependencies import DEPENDENCY_NAMESPACE, load_model_dependency

# Clip bounds for per-player projection scale ratios in get_volume_stats.
# Floor prevents shrinking a player below 10% of their mean; cap prevents
# inflating beyond 10×. Shared across NBA, WNBA, NHL, and NFL volume models.
_VOLUME_SCALE_RATIO_FLOOR: float = 0.1
_VOLUME_SCALE_RATIO_CAP: float = 10.0


def flatten_offers(offers: dict | list, market: str) -> dict | list:
    """Flatten a nested ``{group: {player: ...}}`` offers mapping to ``{player: ...}``.

    Merges every group's player dict, then re-applies the market-keyed group last
    so its entries win. A non-dict ``offers`` (already flat) is returned unchanged.
    """
    if not isinstance(offers, dict):
        return offers
    flat: dict = {}
    for players in offers.values():
        flat.update(players)
    flat.update(offers.get(market, {}))
    return flat


def apply_volume_budget(
    player_profile: pd.DataFrame,
    market: str,
    index: pd.Index,
    *,
    target: float,
    per_player_cap: float,
) -> None:
    """Redistribute one team's volume projections onto ``target``, in place.

    The precision-weighted adjustment is the minimum-information-loss solution to:
        minimise  sum_i (d_i / sigma_i)^2
        subject to  sum_i (mu_i + d_i) = target
        -> d_i = sigma_i^2 / sum_j(sigma_j^2) * (target - total)
    Players we are most uncertain about absorb the correction; confidently
    projected players are left largely untouched. Each new mean is clipped to
    ``per_player_cap``, and the SD is scaled by the same ratio so every player's
    coefficient of variation survives. A team already projecting zero total volume
    has no shares to redistribute and is left alone.

    Args:
        player_profile: Frame carrying ``"proj {market} mean"`` and
            ``"proj {market} std"``; both are written back for ``index``.
        market: Stat name used to construct the column key (e.g. ``"MIN"``).
        index: The team's player rows.
        target: Total volume the team's projections should sum to.
        per_player_cap: Hard ceiling clipped onto each player's new mean before
            the ratio rescale.
    """
    means = player_profile.loc[index, f"proj {market} mean"]
    stds = player_profile.loc[index, f"proj {market} std"]

    total = means.sum()
    if total <= 0:
        return

    variances = stds**2
    total_var = variances.sum()
    if total_var > 0:
        adjustments = variances / total_var * (target - total)
    else:
        adjustments = means / total * (target - total)

    new_means = (means + adjustments).clip(lower=0, upper=per_player_cap)
    ratio = (
        (new_means / means.replace(0, np.nan))
        .fillna(1.0)
        .clip(lower=_VOLUME_SCALE_RATIO_FLOOR, upper=_VOLUME_SCALE_RATIO_CAP)
    )

    player_profile.loc[index, f"proj {market} mean"] = new_means
    player_profile.loc[index, f"proj {market} std"] = stds * ratio


def scale_team_volume_to_budget(
    player_profile: pd.DataFrame,
    market: str,
    *,
    budget_mean: float,
    typical_rotation: int,
    avg_unmodeled_min: float,
    per_player_floor: float,
    per_player_cap: float,
) -> None:
    """Rescale per-player volume projections to a team minutes budget.

    Shared by the NBA and NHL volume models, which differ only in the per-league
    ``budget_mean`` derivation and the rotation/floor/cap parameters. Rows with
    ``team == 0`` are unassigned players and are skipped.

    Two real-world constraints complicate a simple minutes cap:

    1. Overtime: games sometimes go beyond regulation. With probability p_ot per
       period, each OT adds ot_per_period player-minutes. Modelling this as a
       geometric process gives:
           budget_mean = reg_minutes + ot_per_period * p_ot / (1 - p_ot)

    2. Unmodeled players: incomplete roster coverage (rookies, fringe benchwarmers)
       means some minutes go to players we have no projection for. We reserve:
           unmodeled_reserve = max(0, typical_rotation - N) * avg_unmodeled_min

    Args:
        player_profile: DataFrame with a ``"team"`` column plus the projection
            columns :func:`apply_volume_budget` reads and writes.
        market: Stat name used to construct the column key (e.g. ``"MIN"``).
        budget_mean: Expected total team volume (minutes or TOI) per game,
            including overtime expectation.  Units match ``per_player_cap``.
        typical_rotation: Median number of modeled players per team per game;
            used to size the unmodeled reserve.
        avg_unmodeled_min: Mean volume for players outside the modeled tier;
            units match ``budget_mean``.
        per_player_floor: Minimum per-player volume used to set the lower target
            (``N * per_player_floor``).  Units match ``budget_mean``.
        per_player_cap: Hard ceiling clipped onto each player's new mean before
            ratio rescaling.
    """
    teams = player_profile.loc[player_profile["team"] != 0].groupby("team")
    for _team, team_df in teams:
        modeled = len(team_df)
        unmodeled_reserve = max(0, typical_rotation - modeled) * avg_unmodeled_min
        apply_volume_budget(
            player_profile,
            market,
            team_df.index,
            target=max(budget_mean - unmodeled_reserve, modeled * per_player_floor),
            per_player_cap=per_player_cap,
        )


def load_volume_model_params(stat_data, offers, market, date, position_filter=None) -> bool:
    """Join a volume model's decoded projection into playerProfile.

    Shared head of ``StatsNBA`` / ``StatsMLB`` / ``StatsNHL`` / ``StatsNFL``
    ``get_volume_stats``: flattens ``offers``, profiles the market, loads the
    cached ``models/{league}_{market}.mdl`` pickle, predicts the per-player
    distribution parameters, and writes ``proj {market} mean`` /
    ``proj {market} std`` into ``stat_data.playerProfile``. Returns ``True`` on
    success, ``False`` when the gamelog is empty or the pickle is absent so
    callers with post-join work (NBA/NHL/NFL budget scaling) can abort.

    Seeding and decode both run through the artifact's own
    ``normalized`` / ``target_normalization`` / ``offset_meta`` metadata, so a
    volume projection lands on the stat scale by the same route
    ``model.model_prob`` takes for a market model. The family algebra
    stays in ``decode_model_params`` — this path is family-agnostic, which the
    DPO ``carries`` model requires.

    Args:
        offers: Sportsbook offers dict or list passed through from the caller.
        market: The volume stat market name (e.g. ``"carries"``).
        date: Game date used for profiling and stats lookup.
        position_filter: When not ``None``, restrict predicted rows to players
            whose ``"Player position"`` value is in this collection before the
            join. NFL passes a per-market list of depth-chart position numbers
            (``1`` = QB, ``2`` = WR, ``3`` = RB, ``4`` = TE). The other leagues
            pass ``None`` and skip the filter.
    """
    flat_offers = flatten_offers(offers, market)

    stat_data.profile_market(market, date)
    stat_data.get_depth(flat_offers, date)
    playerStats = stat_data.get_stats(market, flat_offers, date)

    if playerStats.empty:
        logger.warning(f"Gamelog missing - {date}")
        return False

    filedict = _load_volume_model(stat_data, market)
    if filedict is None:
        return False

    expected_columns = filedict["expected_columns"]
    if getattr(stat_data, "snapshot_only_rebuild", False):
        # A cold downstream rebuild can legitimately predate the first
        # external feature snapshot. The upstream volume matrix represents
        # every absent feature as zero when its per-slate records are
        # consolidated, so reproduce that training-time representation at
        # dependency inference instead of failing on the absent columns.
        playerStats = playerStats.reindex(columns=expected_columns, fill_value=0)
    else:
        # Keep serving strict: an unexpected live schema gap must not be
        # silently converted into a historical-snapshot fallback.
        playerStats = playerStats[expected_columns]
    dist = filedict["distribution"]
    target_normalization = filedict.get("target_normalization", "ratio_meanyr")

    categories = ["Home", "Player position"]
    if "Player position" not in playerStats.columns:
        categories.remove("Player position")
    for c in categories:
        playerStats[c] = playerStats[c].astype("category")

    # training/__init__ imports training.cli, which imports this package, so the
    # decode registry can only be reached once sportstradamus.stats is loaded.
    from sportstradamus.training.baselines import decode_model_params, serve_offset_mode

    set_model_start_values(
        filedict["model"],
        dist,
        playerStats,
        normalized=filedict.get("normalized", False),
        offset_mode=serve_offset_mode(dist, target_normalization),
        sn_param=filedict.get("sn_param", "direct"),
    )

    prob_params = filedict["model"].predict(playerStats, pred_type="parameters")
    prob_params.index = playerStats.index

    prob_params.sort_index(inplace=True)
    playerStats.sort_index(inplace=True)
    if position_filter is not None:
        # The normalization decode reads its denominator out of playerStats, so
        # the two frames have to be filtered together, not just prob_params.
        playerStats = playerStats.loc[playerStats["Player position"].isin(position_filter)]
        prob_params = prob_params.loc[playerStats.index]

    decoded = decode_model_params(
        prob_params,
        dist,
        playerStats,
        hist_gate=filedict.get("hist_gate", 0.0),
        offset_meta=filedict.get("offset_meta"),
        target_normalization=target_normalization,
        mean_anchor=filedict.get("mean_anchor"),
    )
    stat_data.playerProfile = stat_data.playerProfile.join(
        pd.DataFrame(
            {
                f"proj {market} mean": decoded.ev,
                f"proj {market} std": predictive_std(dist, decoded),
            },
            index=prob_params.index,
        ),
        lsuffix="_obs",
    )
    stat_data.playerProfile.drop(
        columns=[col for col in stat_data.playerProfile.columns if "_obs" in col], inplace=True
    )
    return True


def _load_volume_model(stat_data, market: str) -> dict | None:
    """Return the cached volume pickle for ``market``, or ``None`` when absent.

    Resolves through ``model_dependency_root`` when a training rebuild pinned
    one — recording the artifact's digest in ``model_dependency_inventory`` —
    and falls back to the packaged ``data/models`` pickle at serve time.
    """
    filename = "_".join([stat_data.league, market]).replace(" ", "-")
    if stat_data._volume_model_cache is None:
        stat_data._volume_model_cache = {}
    if filename in stat_data._volume_model_cache:
        return stat_data._volume_model_cache[filename]

    dependency_root = getattr(stat_data, "model_dependency_root", None)
    if dependency_root is not None:
        dependency = load_model_dependency(
            dependency_root,
            stat_data.league,
            market,
            namespace=getattr(stat_data, "model_dependency_namespace", DEPENDENCY_NAMESPACE),
        )
        stat_data._volume_model_cache[filename] = dependency.payload
        stat_data.model_dependency_inventory[market] = dependency.sha256
        return dependency.payload

    filepath = pkg_resources.files(data) / f"models/{filename}.mdl"
    if not os.path.isfile(filepath):
        logger.warning(f"{filename} missing")
        return None
    with open(filepath, "rb") as infile:
        stat_data._volume_model_cache[filename] = pickle.load(infile)
    return stat_data._volume_model_cache[filename]
