"""Choose a market's distribution family and build its LightGBMLSS distribution object."""

import numpy as np
from lightgbmlss.distributions.Gaussian import Gaussian
from lightgbmlss.distributions.Mixture import Mixture
from lightgbmlss.distributions.NegativeBinomial import NegativeBinomial
from lightgbmlss.distributions.ZINB import ZINB
from lightgbmlss.utils import softmax_fn

from sportstradamus.double_poisson import DoublePoisson
from sportstradamus.helpers import GATE_PUBLISH_THRESHOLD, NONZERO_DENOM_GATE, stat_cv, stat_zi
from sportstradamus.skew_normal import SkewNormal as SkewNormalDist
from sportstradamus.skew_normal_centered import CenteredSkewNormal
from sportstradamus.training import baselines
from sportstradamus.training.config import (
    load_distribution_config,
    save_cv_std_config,
    save_zi_config,
)
from sportstradamus.training.hyperparams import _BoundedResponseFn

# Mean threshold separating SkewNormal (continuous, high-mean) from count
# distributions (NegBin/ZINB).  Stats with global_mean < 2 are integer-like
# enough that a count family fits better than SkewNormal.
_SKEWNORMAL_MEAN_THRESHOLD: float = 2.0
# Families a cell may pin in stat_meta.json `dist` to force its training branch; an unset / "auto"
# cell defers to the data-driven rule (_data_driven_dist). ZAGamma/Gamma are not produced by
# _step_select_distribution, so they are not forceable here. DPO and Mixture are force-only —
# no data-driven rule routes to them (WS-3 §6.6: zero-deflation count cells pin DPO; the
# boom/bust heavy-right-tail continuous cells pin Mixture — 2-component Gaussian).
_FORCEABLE_DISTS: frozenset[str] = frozenset({"SkewNormal", "ZINB", "NegBin", "DPO", "Mixture"})
# Two Gaussian components: the Mixture family exists to add ONE extra mode for the
# boom/bust upper tail; more components overfit the thin right tail the family targets.
_MIXTURE_COMPONENTS: int = 2
# Constrained-mixture guardrails (Hathaway-style scale constraint): component sigma is
# clamped to [floor, ceiling] x the normalized-label std at fit time. The floor removes
# the sigma->0 likelihood spike a Gaussian-mixture MLE is unbounded under (a component
# collapses onto single points); the ceiling stops the near-dead component's unused
# scale head exp-overflowing to inf, which the blend then propagates as NaN. Both sit
# far outside any honest fit.
_MIXTURE_SCALE_STD_FLOOR: float = 0.02
_MIXTURE_SCALE_STD_CEILING: float = 20.0
# Constrained-SkewNormal guardrails (the HPO-objective alignment brief, R1) — same
# Hathaway-style clamp as the Mixture above, but keyed to a ROBUST label scale
# (IQR/1.349): np.std runs up to 47x looser on ratio_meanyr cells whose near-zero MeanYr
# denominators fatten the normalized tail (brief finding 5). Ceiling 10: the corrected
# shape ledger separates converged fits (max 2.46x the outcome SD) from diverged ones
# (min 25x) with an empty band — 4x above the highest honest fit, 2.5x below the mildest
# divergence. Floor 0.02: the Kiefer-Wolfowitz sigma->0 spike is live on shipped NBA FGA
# (SN_Scale min 2.7e-6 vs median 4.53); same constant as the Mixture floor.
_SKEWNORMAL_SCALE_ROBUST_FLOOR: float = 0.02
_SKEWNORMAL_SCALE_ROBUST_CEILING: float = 10.0
# |alpha| clamp for the direct parametrization — parity with the centered branch's
# existing +-0.99 gamma1 tanh bound (implied |alpha| ~ 28.4); gamma1(30) = 0.9907 of the
# attainable 0.99527, so the cap costs <0.5% of the skewness range.
_SKEWNORMAL_ALPHA_BOUND: float = 30.0
# Normal-consistency divisor turning an IQR into a sigma estimate (IQR = 1.349 sigma).
_IQR_TO_SIGMA: float = 1.349
# Minimum coefficient of variation for the SkewNormal branch.  Prevents
# degenerate near-zero CV when all players have nearly identical outcomes.
_SKEWNORMAL_CV_FLOOR: float = 0.05
# Floor on a player's variance-minus-mean in the method-of-moments NegBin shape, so an
# equi- or under-dispersed player yields a large finite r instead of a division by zero.
_EXCESS_VARIANCE_FLOOR: float = 0.01
# Shape parameter cap for the NegBin / ZINB count branch.  Very large R values
# collapse NegBin toward Poisson and destabilize optimization.
_COUNT_BRANCH_R_CAP: int = 50
# Quantile of per-player NegBin R estimates used as the marginal shape prior.
# 95th-percentile trims outlier players without discarding the heavy tail.
_MARGINAL_SHAPE_QUANTILE: float = 0.95
# Floor on the marginal shape prior — avoids a degenerate shape_ceiling of ~0
# when the market has near-zero variance across all players.
_MARGINAL_SHAPE_FLOOR: float = 0.5
# Minimum nonzero-game count for a player to inform a cell's distribution-shape
# estimate. Per-league because season lengths differ; default for unlisted leagues.
_MIN_PLAYER_NONZERO_OBS: dict[str, int] = {"NBA": 60, "NFL": 10, "NHL": 60, "WNBA": 40, "MLB": 60}
_MIN_PLAYER_NONZERO_OBS_DEFAULT: int = 60
# Shape ceiling = marginal_shape * this multiplier.  2× gives the optimizer
# headroom to exceed the prior while preventing runaway over-dispersion.
_SHAPE_CEILING_MULTIPLIER: float = 2.0
# The ``"auto"`` sentinel shared by the loss search axes: it means "use the default for this
# context" (the per-family training loss here; the cell's stat_meta blending in the CLI), so a
# default run reproduces production. The Operation Ship 75 search sweeps nll ↔ crps off these.
LOSS_AUTO: str = "auto"
# Training loss exposed by ``meditate --dist-training-loss`` — crps for the SkewNormal continuous
# branch, nll for the count branch when ``auto``.
DIST_TRAINING_LOSS_CHOICES: tuple[str, ...] = (LOSS_AUTO, "nll", "crps")


def _resolve_loss_fn(family_default: str, override: str) -> str:
    """Shared by the training-loss and blending-loss axes so ``auto`` reproduces production for each context."""
    return family_default if override == LOSS_AUTO else override


def _data_driven_dist(global_mean: float, hist_gate: float) -> str:
    """The distribution the data implies: ``SkewNormal`` at ``global_mean >= _SKEWNORMAL_MEAN_THRESHOLD``,
    else the count branch — ``ZINB`` when the zero rate clears ``GATE_PUBLISH_THRESHOLD``, else ``NegBin``.
    """
    if global_mean >= _SKEWNORMAL_MEAN_THRESHOLD:
        return "SkewNormal"
    return "ZINB" if hist_gate > GATE_PUBLISH_THRESHOLD else "NegBin"


def _resolve_dist(configured: str | None, data_dist: str, league: str, market: str) -> str:
    """The distribution family to train: the configured one (authoritative — ``--dist`` flag or
    stat_meta, where the sweep persists its gate-validated pick), or ``data_dist`` when nothing
    is pinned / ``"auto"``.

    Disagreement with the mean/zero-rate heuristic is expected, not warned — DPO and Mixture are
    force-only, so every such cell would warn weekly. An unrecognized family is a config error:
    fail loud.
    """
    if configured in (None, "auto"):
        return data_dist
    if configured not in _FORCEABLE_DISTS:
        raise ValueError(
            f"{league} {market}: stat_meta dist {configured!r} is not a forceable family; "
            f"use one of {sorted(_FORCEABLE_DISTS)} or 'auto'"
        )
    return configured


def _skewnormal_dist_obj(
    sn_param: str, stabilization: str, dist_training_loss: str, y_train_labels
):
    """The continuous-branch distribution object for the requested parametrization.

    ``"centered"`` boosts (mean, sd, gamma1) heads via :class:`CenteredSkewNormal`,
    whose ``predict_dist`` re-emits direct (loc, scale, alpha) columns — the family
    string and every ``dist == "SkewNormal"`` consumer downstream stay unchanged.

    Both parametrizations clamp the sigma-like head to the robust normalized-label
    scale, and the direct alpha head to ``+-_SKEWNORMAL_ALPHA_BOUND`` — the boosted
    skew-normal likelihood otherwise diverges inside one-sided leaves (monotone in
    alpha, unbounded ridge in the exp sigma response). The wrapped ``param_dict``
    rides the pickle, so the final refit, the warm cron, and inference share the
    bound.
    """
    loss_fn = _resolve_loss_fn("crps", dist_training_loss)
    q75, q25 = np.percentile(y_train_labels, [75, 25])
    label_scale = (q75 - q25) / _IQR_TO_SIGMA
    scale_ceiling = _SKEWNORMAL_SCALE_ROBUST_CEILING * label_scale
    scale_floor = _SKEWNORMAL_SCALE_ROBUST_FLOOR * label_scale
    if sn_param == "centered":
        # Unstabilized centered heads NaN out within ~4 rounds (mapped-alpha hessians
        # explode near the gamma1 bound), so the module-default "None" upgrades to the
        # family's own L2 default; an explicit MAD/L2 from the caller is honored.
        if stabilization == "None":
            stabilization = "L2"
        sn = CenteredSkewNormal(stabilization=stabilization, loss_fn=loss_fn)
        # gamma1 is already tanh-bounded to +-0.99; the mean head stays unconstrained.
        sn.param_dict["sd"] = _BoundedResponseFn(
            sn.param_dict["sd"], scale_ceiling, floor=scale_floor
        )
        return sn
    sn = SkewNormalDist(stabilization=stabilization, loss_fn=loss_fn)
    sn.param_dict["scale"] = _BoundedResponseFn(
        sn.param_dict["scale"], scale_ceiling, floor=scale_floor
    )
    sn.param_dict["alpha"] = _BoundedResponseFn(
        sn.param_dict["alpha"], _SKEWNORMAL_ALPHA_BOUND, floor=-_SKEWNORMAL_ALPHA_BOUND
    )
    return sn


def _continuous_dist_obj(
    dist: str, sn_param: str, stabilization: str, dist_training_loss: str, y_train_labels
):
    """Distribution object for the continuous branch.

    ``y_train_labels`` must already be in the strategy's normalized space — both
    families derive their scale-head clamp from it (robust IQR/1.349 scale for
    SkewNormal, std for the Mixture, whose cells are all additive).
    """
    if dist == "SkewNormal":
        return _skewnormal_dist_obj(sn_param, stabilization, dist_training_loss, y_train_labels)
    # Unstabilized mixture heads run away — same failure mode and fix as the centered
    # SkewNormal: upgrade the module-default "None" to L2, honor an explicit choice.
    if stabilization == "None":
        stabilization = "L2"
    # Component loss must be nll — lightgbmlss Mixture rejects crps components, so a
    # forced crps corner fails loudly in the ctor (DPO precedent), never silently remaps.
    mix = Mixture(
        Gaussian(
            stabilization=stabilization,
            loss_fn=_resolve_loss_fn("nll", dist_training_loss),
        ),
        M=_MIXTURE_COMPONENTS,
    )
    # LightGBMLSS defaults mixture weights to a sampled Gumbel-Softmax response,
    # so an identical row receives different weights when its batch position
    # changes. Replace it before the object reaches either fit or predict: the
    # deterministic categorical probabilities must define both paths.
    mix.param_dict["mix_prob"] = softmax_fn
    label_std = float(np.std(y_train_labels))
    mix.param_dict["scale"] = _BoundedResponseFn(
        mix.param_dict["scale"],
        _MIXTURE_SCALE_STD_CEILING * label_std,
        floor=_MIXTURE_SCALE_STD_FLOOR * label_std,
    )
    return mix


def _step_select_distribution(
    splits: dict,
    stat_data,
    market: str,
    league: str,
    target_normalization: str,
    zinb_mode: str,
    *,
    deterministic: bool,
    isolated: bool = False,
    dist_training_loss: str = LOSS_AUTO,
    stabilization: str = "None",
    dist_override: str = LOSS_AUTO,
    sn_param: str = "direct",
    pinned: dict | None = None,
) -> dict:
    """Choose distribution family + apply target transform + compute shape priors.

    Family selection: ``dist_override`` (the ``meditate --dist`` sweep axis) wins over every
    cell when not ``"auto"``; otherwise the cell's stat_meta ``dist`` is authoritative when set
    (:func:`_resolve_dist` forces that branch); an unset / ``"auto"`` cell falls back to the
    data-driven rule (:func:`_data_driven_dist`): ``global_mean >= _SKEWNORMAL_MEAN_THRESHOLD``
    → SkewNormal, else NegBin escalated to ZINB when ``hist_gate > GATE_PUBLISH_THRESHOLD``. For
    SkewNormal, drops zero rows when ``hist_gate > NONZERO_DENOM_GATE`` and applies the
    strategy's forward transform.

    Mutates ``splits["X_train"]`` and ``splits["y_train_labels"]`` for the
    SkewNormal nonzero path. Also writes ``stat_zi[league][market]`` and
    ``stat_cv[league][market]``; persists to JSON unless ``deterministic`` or
    ``isolated``.

    Args:
        splits: Output of ``_step_build_splits``.
        stat_data: Stats instance (gamelog + log_strings).
        market: Market name.
        league: League slug.
        target_normalization: Continuous-family slug for
            ``baselines.get_target_normalization``, or ``"none"`` for count families.
        deterministic: If True, skip persisting cv/zi to stat_calibration.json.
        isolated: If True, keep the fitted cv/zi in process memory without
            mutating canonical calibration config.
        sn_param: ``"direct"`` or ``"centered"`` — SkewNormal head
            parametrization (see :func:`_skewnormal_dist_obj`); ignored by the
            count families.
        pinned: A model pickle (``meditate --params-from``). Its ``distribution`` must be the
            family this run resolves; its ``cv`` and ``shape_ceiling`` replace the derived ones.

    Returns:
        Dict with: ``dist``, ``dist_obj`` (None on hurdle path until built),
        ``cv``, ``shape_ceiling``, ``marginal_shape``, ``normalize``,
        ``offset_mode``, ``denom_col``, ``target_normalization`` (the strategy object; None
        for count families), ``hist_gate``,
        ``player_stats``, ``global_mean``, ``sn_param``.
    """
    # style: allow-complexity -- selects the distribution family and its training controls across families
    y_train_labels = splits["y_train_labels"]
    X_train = splits["X_train"]

    threshold = _MIN_PLAYER_NONZERO_OBS.get(league, _MIN_PLAYER_NONZERO_OBS_DEFAULT)
    player_stats = (
        stat_data.gamelog.groupby(stat_data.log_strings.get("player"))
        .filter(lambda x: x[market].gt(0).sum() > threshold)
        .groupby(stat_data.log_strings.get("player"))[market]
    )

    zero_mask = y_train_labels == 0
    hist_gate = zero_mask.sum() / len(y_train_labels) if len(y_train_labels) > 0 else 0

    stat_zi[league][market] = hist_gate
    # In deterministic mode the in-memory update still flows downstream (so
    # this run's branch selection sees the gate), but skip persisting to
    # stat_calibration.json — deterministic runs use crippled hyperparameters
    # and must never mutate production config.
    if not deterministic and not isolated:
        save_zi_config(stat_zi)

    player_stats = player_stats.apply(lambda x: x[x != 0]).groupby(level=0)

    global_mean = y_train_labels.mean()
    normalize = False
    offset_mode = False
    denom_col = "MeanYr"
    strategy = None
    dist_obj = None

    configured = (
        dist_override
        if dist_override != LOSS_AUTO
        else load_distribution_config().get(league, {}).get(market)
    )
    dist = _resolve_dist(configured, _data_driven_dist(global_mean, hist_gate), league, market)
    if pinned is not None and pinned["distribution"] != dist:
        raise ValueError(
            f"{league} {market}: --params-from holds a {pinned['distribution']} model but this "
            f"run trains {dist}; a booster from another family is a different model"
        )
    if dist in ("SkewNormal", "Mixture"):
        strategy = baselines.get_target_normalization(target_normalization)
        cv = (
            player_stats.std()
            / player_stats.mean()
            * player_stats.count()
            / player_stats.count().sum()
        ).sum()
        cv = max(cv, _SKEWNORMAL_CV_FLOOR)
        shape_ceiling = None
        # NaN not None: count-branch marginal-shape doesn't apply here, and
        # float(None) raises TypeError in _wide_row's _diag() helper.
        marginal_shape = float("nan")

        denom_col = baselines.resolve_denom_col(
            target_normalization,
            league,
            market,
            X_train.columns,
            zero_inflated=hist_gate > NONZERO_DENOM_GATE,
        )
        normalize = strategy.start_mode_flag == "normalized"
        offset_mode = strategy.start_mode_flag == "offset"
        X_train, y_train_labels = baselines.continuous_fit_target(
            X_train,
            y_train_labels,
            strategy,
            hist_gate=hist_gate,
            global_mean=global_mean,
            denom_col=denom_col,
        )
        dist_obj = _continuous_dist_obj(
            dist, sn_param, stabilization, dist_training_loss, y_train_labels
        )
    else:
        # dist is resolved to a count family: "ZINB"/"NegBin" (forced, or the data-driven
        # zero-rate pick) or the force-only "DPO".
        if dist == "NegBin":
            dist_obj = NegativeBinomial(
                stabilization=stabilization, loss_fn=_resolve_loss_fn("nll", dist_training_loss)
            )
        elif dist == "DPO":
            # nll is the family default; a forced crps corner must fail loudly in the
            # DoublePoisson ctor (no rsample → no crps path), never silently remap.
            dist_obj = DoublePoisson(
                stabilization=stabilization, loss_fn=_resolve_loss_fn("nll", dist_training_loss)
            )
        elif zinb_mode == "joint":
            # Legacy jointly-fit LightGBMLSS ZINB path — byte-identical to pre-P2.B.
            dist_obj = ZINB(
                stabilization=stabilization, loss_fn=_resolve_loss_fn("nll", dist_training_loss)
            )
        # else: hurdle path — dist_obj is not constructed; HurdleZINB is built at fit time.

        per_player_r = player_stats.mean() ** 2 / np.maximum(
            player_stats.var() - player_stats.mean(), _EXCESS_VARIANCE_FLOOR
        )
        per_player_r = np.minimum(per_player_r, _COUNT_BRANCH_R_CAP)

        marginal_shape = max(
            float(np.quantile(per_player_r, _MARGINAL_SHAPE_QUANTILE)),
            _MARGINAL_SHAPE_FLOOR,
        )
        shape_ceiling = marginal_shape * _SHAPE_CEILING_MULTIPLIER

        cv = (
            player_stats.std()
            / player_stats.mean()
            * player_stats.count()
            / player_stats.count().sum()
        ).sum()
        cv = max(cv, 1 / np.sqrt(shape_ceiling))
        if dist == "DPO":
            # cv above keeps the shared count formula (same book-side variance as an
            # NB corner on the same cell), but the NB r-ceiling machinery must not
            # bound or report phi: it is hard-bounded inside DoublePoissonTorch, and
            # serve's _clamp_shape_ceiling expects DPO pickles to persist None.
            shape_ceiling = None
            marginal_shape = float("nan")

    if pinned is not None:
        # Both derive from the gamelog, which is not frozen with the matrix; a refit that
        # re-derived them would not reproduce the run that wrote the pickle.
        cv = pinned["cv"]
        shape_ceiling = pinned["shape_ceiling"]
    stat_cv[league][market] = cv
    if not deterministic and not isolated:
        save_cv_std_config({league: {market: cv}}, {})

    # Reflect SkewNormal nonzero filtering back into splits.
    splits["X_train"] = X_train
    splits["y_train_labels"] = y_train_labels

    return {
        "dist": dist,
        "dist_obj": dist_obj,
        "cv": cv,
        "shape_ceiling": shape_ceiling,
        "marginal_shape": marginal_shape,
        "normalize": normalize,
        "offset_mode": offset_mode,
        "denom_col": denom_col,
        "target_normalization": strategy,
        "hist_gate": hist_gate,
        "player_stats": player_stats,
        "global_mean": global_mean,
        "sn_param": sn_param,
    }
