"""LightGBMLSS hyperparameter search utilities."""

import time

import numpy as np
import torch

from sportstradamus.helpers import get_logger
from sportstradamus.helpers.stages import progress

logger = get_logger(__name__)

# Seconds between the search's PROGRESS lines: often enough for the live view's clock, few
# enough that a five-minute search adds a few dozen lines to the job log.
_PROGRESS_EVERY_S = 2.0


# Saved model pickles store this class by its module and name, so it keeps the underscore that
# three modules import: a rename would stop every existing model loading.
class _BoundedResponseFn:
    """Picklable callable that clamps a response function's output."""

    # Class-level default: instances pickled before the floor existed carry no
    # ``floor`` in their __dict__ and fall back here on unpickle.
    floor = None

    def __init__(self, orig_fn, ceiling, floor=None):
        self.orig_fn = orig_fn
        self.ceiling = float(ceiling)
        self.floor = None if floor is None else float(floor)

    def __call__(self, predt):
        return torch.clamp(self.orig_fn(predt), min=self.floor, max=self.ceiling)


def _suggest_params(trial, hp_dict):
    hyper_params = {}
    for param_name, param_value in hp_dict.items():
        param_type = param_value[0]
        if param_type in ("categorical", "none"):
            hyper_params[param_name] = trial.suggest_categorical(param_name, param_value[1])
        elif param_type == "float":
            c = param_value[1]
            hyper_params[param_name] = trial.suggest_float(
                param_name, low=c["low"], high=c["high"], log=c["log"]
            )
        elif param_type == "int":
            c = param_value[1]
            hyper_params[param_name] = trial.suggest_int(
                param_name, low=c["low"], high=c["high"], log=c["log"]
            )
    if "boosting" not in hyper_params:
        hyper_params["boosting"] = trial.suggest_categorical("boosting", ["gbdt"])
    return hyper_params


def _collect_calibrated_candidates(trials):
    """Every completed Lever-1 trial as a param dict tagged with its raw ``cv_loss`` and ``pit_ks``,
    sorted by CRPS — the candidate set :func:`pick_calibrated_candidate` picks the final HP from.
    """
    completed = sorted(
        (t for t in trials if "pit_ks" in t.user_attrs),
        key=lambda t: t.user_attrs["cv_loss"],
    )
    candidates = []
    for trial in completed:
        params = dict(trial.params)
        params["opt_rounds"] = int(trial.user_attrs["opt_round"])
        params["cv_loss"] = float(trial.user_attrs["cv_loss"])
        params["pit_ks"] = float(trial.user_attrs["pit_ks"])
        candidates.append(params)
    return candidates


def _clamp_seed_params(hp_dict: dict, initial_params: dict) -> dict:
    """Warm-start seed clamped into the current search space.

    A value stored in the pickle can fall outside today's bounds — notably
    ``lambda_l1``/``lambda_l2`` = 0.0 (LightGBM's default, below the ``1e-6`` log-scale
    floor) — which makes Optuna's ``enqueue_trial`` take ``log(0)`` and abort the whole
    study. Clamping each tunable seed into ``[low, high]`` honors the warm start instead.
    """
    seed = {}
    for name, (kind, spec) in hp_dict.items():
        if kind == "none" or name not in initial_params:
            continue
        seed[name] = min(max(initial_params[name], spec["low"]), spec["high"])
    return seed


def materialise_fold_datasets(train_set, valid_set, params):
    """Rebuild cv's two folds as plain Datasets sharing the full frame's bin mappers.

    ``lgb.cv`` slices its folds with ``Dataset.subset``, and building a Booster over a subset
    corrupts the heap on wide frames: LightGBM 4.6 and 4.7 both abort inside ``LGBM_BoosterCreate``
    with a glibc heap message and no traceback, which cost the confirm walk both NFL carries
    nominees (``git show d7b88d41:docs/handoffs/dpo-confirm-crash.md``). ``fpreproc`` is cv's own
    hook for replacing the fold data before that call, so its loop, early stopping and aggregation
    stay untouched, and referencing the full Dataset keeps the binning identical to the subset
    this replaces.
    """
    import lightgbm as lgb  # deferred for the same reason as run_hyper_opt's imports below

    full = train_set.reference
    data, label = full.get_data(), full.get_label()
    init_score = full.get_field("init_score").reshape(full.num_data(), -1, order="F")
    folds = []
    for fold in (train_set, valid_set):
        rows = np.asarray(fold.used_indices, dtype=np.int64)
        built = lgb.Dataset(
            data.take(rows, axis=0), label=label[rows], reference=full, free_raw_data=False
        )
        built.set_init_score(init_score[rows].ravel(order="F"))
        folds.append(built)
    return folds[0], folds[1], params


def run_hyper_opt(
    model,
    hp_dict,
    train_set,
    initial_params=None,
    num_boost_round=999,
    nfold=4,
    early_stopping_rounds=50,
    max_minutes=15,
    n_trials=100,
    silence=True,
    calibration_penalty=None,
    penalty_threshold=None,
):
    """Run Optuna HPO for LightGBMLSS.

    optuna 3.5's ``LightGBMPruningCallback`` hardcodes the cv validation name
    to "cv_agg" while lightgbm >=4.6 reports cv results under "valid", so that
    callback can never match and raises. Running with only early stopping
    sidesteps it; each trial stays bounded and, on a warm start, the seeded
    params are evaluated first, so the selected hyperparameters are unaffected.

    Default (``calibration_penalty is None``) returns the single best-CV-loss param dict and the
    objective is plain CV loss (CRPS, or nll for the count families) — unchanged. When
    ``calibration_penalty`` is given (Lever 1, calibrated HP selection), the objective stays the
    raw CV loss; each trial's served PIT-KS is measured out-of-fold —
    ``calibration_penalty(params, cvbooster=…, folds=…, opt_rounds=…)`` harvests the fold boosters
    ``model.cv`` already trained, so there is no per-trial refit — and reaches the TPE sampler as a
    feasibility constraint (``constraints_func``, Deb's rule: feasible trials model the "below"
    KDE first, infeasible ones rank by violation) instead of a scalarized hinge, so scarce
    feasibility can no longer collapse the search into a pure PIT-KS minimizer. The return is then
    every completed trial's param dict tagged with its raw ``cv_loss``
    and ``pit_ks``, sorted by ``cv_loss``, for :func:`pick_calibrated_candidate`'s final pick.
    """
    # Deferred: lightgbm and optuna are heavy, and only a search needs them.
    import lightgbm as lgb
    import optuna
    from optuna.samplers import TPESampler

    # LightGBM drops the raw frame at construct time unless told otherwise, and
    # materialise_fold_datasets reads it back off the Dataset to rebuild each fold. Set here
    # rather than at the caller so every entry point gets the working configuration.
    train_set.free_raw_data = False

    folds = None
    if calibration_penalty is not None:
        # Explicit contiguous folds (rows are date-ordered, so these are the same date blocks
        # cv's default produces) — lightgbm's kstep chunking silently drops the tail rows when
        # n % nfold != 0, and OOF pooling needs the exact held-out index sets. Row count comes
        # from the raw frame, NOT construct(): an early parameterless construct freezes the
        # Dataset so cv's later per-trial params (categorical_feature by name) force a re-init
        # against the converted array, where name lookup fails.
        chunks = np.array_split(np.arange(len(train_set.data)), nfold)
        folds = [(np.concatenate(chunks[:k] + chunks[k + 1 :]), chunks[k]) for k in range(nfold)]

    def objective(trial):
        hyper_params = _suggest_params(trial, hp_dict)

        early_stopping_callback = lgb.early_stopping(
            stopping_rounds=early_stopping_rounds, verbose=False
        )

        cv_result = model.cv(
            hyper_params,
            train_set,
            num_boost_round=num_boost_round,
            folds=folds,
            nfold=nfold,
            fpreproc=materialise_fold_datasets,
            callbacks=[early_stopping_callback],
            seed=None,
            return_cvbooster=calibration_penalty is not None,
        )

        cv_losses = np.array(cv_result[f"valid {model.dist.loss_fn}-mean"])
        opt_rounds = int(np.argmin(cv_losses)) + 1
        trial.set_user_attr("opt_round", opt_rounds)
        crps = float(np.min(cv_losses))
        if calibration_penalty is not None:
            pit_ks = float(
                calibration_penalty(
                    {**hyper_params, "opt_rounds": opt_rounds},
                    cvbooster=cv_result["cvbooster"],
                    folds=folds,
                    opt_rounds=opt_rounds,
                )
            )
            trial.set_user_attr("cv_loss", crps)
            trial.set_user_attr("pit_ks", pit_ks)
        return crps

    if silence:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    # optuna 5 made the multivariate sampler and constant_liar the defaults; naming the old
    # ones keeps the search the independent TPE every stored model was tuned by.
    if calibration_penalty is not None:
        # ``.get`` with inf: a trial that died before tagging pit_ks reads as infeasible,
        # not a crash. optuna 5 deprecates constraints_func for Trial.set_constraint and
        # removes it in 7; the pin stops short of that. Its wiring is pinned by
        # tests/golden/test_calibration_levers.py.
        sampler = TPESampler(
            multivariate=False,
            constant_liar=False,
            constraints_func=lambda t: (
                t.user_attrs.get("pit_ks", float("inf")) - penalty_threshold,
            ),
        )
    else:
        sampler = TPESampler(multivariate=False, constant_liar=False)

    study = optuna.create_study(
        sampler=sampler,
        direction="minimize",
        study_name="LightGBMLSS Hyper-Parameter Optimization",
    )

    if initial_params is not None:
        seed_params = _clamp_seed_params(hp_dict, initial_params)
        seed_params["boosting"] = "gbdt"
        study.enqueue_trial(seed_params)

    limit_s = 60 * max_minutes
    progress("hyperparameter search", 0, n_trials, limit_s)
    last_report = time.monotonic()

    def report_progress(study, _trial):
        nonlocal last_report
        if time.monotonic() - last_report >= _PROGRESS_EVERY_S:
            last_report = time.monotonic()
            progress("hyperparameter search", len(study.trials), n_trials, limit_s)

    study.optimize(objective, n_trials=n_trials, timeout=limit_s, callbacks=[report_progress])

    logger.info("Hyper-Parameter Optimization finished.")
    logger.info("  Number of finished trials: %d", len(study.trials))

    if calibration_penalty is not None:
        return _collect_calibrated_candidates(study.trials)

    logger.info("  Best trial:")
    opt_param = study.best_trial
    opt_param.params["opt_rounds"] = opt_param.user_attrs["opt_round"]

    logger.info("    Value: %s", opt_param.value)
    logger.info("    Params:")
    for key, value in opt_param.params.items():
        logger.info("    %s: %s", key, value)

    return opt_param.params


# The dev box's physical cores. Torch, which computes LightGBMLSS's gradients, gets the same
# cap: at its default of every logical core it fights LightGBM's threads, and a CV trial ran
# 13 % slower (2026-12-25 bench, identical losses).
LGB_THREADS = 8

# P0.5 deterministic-mode hyperparameters. Replaces the Optuna search when
# --deterministic is set. Deliberately small/fast: the goal is bit-identical
# re-runs for the eval harness, NOT model quality. opt_rounds is read as
# num_boost_round by model.train(...).
DETERMINISTIC_FIXED_PARAMS = {
    "opt_rounds": 30,
    "num_leaves": 31,
    "learning_rate": 0.1,
    "min_child_samples": 50,
    "min_child_weight": 1e-3,
    "lambda_l1": 0.0,
    "lambda_l2": 0.0,
    "path_smooth": 0.0,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
    "max_depth": -1,
    "max_bin": 127,
    "num_threads": LGB_THREADS,  # --deterministic overrides to 1; multi-thread histogram reductions are not bit-reproducible
    "feature_pre_filter": False,
}


def step_select_hyperparams(
    X_train,
    dist: str,
    model,
    opt_params_in: dict | None,
    dtrain,
    *,
    use_hurdle: bool,
    deterministic: bool,
    calibration_penalty=None,
    penalty_threshold=None,
    pinned: dict | None = None,
) -> tuple[dict | list[dict], list[int]]:
    """Pick Optuna-tuned params, warm-start, the deterministic fixed set, or a pinned pickle's.

    When ``calibration_penalty`` is given (Lever 1, calibrated HP selection) the Optuna
    sampler is feasibility-constrained on the out-of-fold PIT-KS and the paths return every
    completed trial (a list) for the caller's :func:`pick_calibrated_candidate` final pick;
    every other case returns the single best param dict as before.

    Args:
        X_train: Training feature matrix (used to size ``min_child_weight`` upper).
        dist: Distribution name (controls monotone constraint on ``MeanYr``).
        model: Built LightGBMLSS for the LSS path; ``None`` for hurdle.
        use_hurdle: True when the hurdle path will fit the model later.
        deterministic: If True, use ``DETERMINISTIC_FIXED_PARAMS`` verbatim.
        calibration_penalty: Per-trial PIT-KS evaluator returned by
            :func:`build_calibration_penalty`; ``None`` for the plain-CRPS path.
        penalty_threshold: Gate-4 PIT-KS threshold paired with
            ``calibration_penalty``; ``None`` when penalty is None.
        opt_params_in: Warm-start params from the existing pickle, if any.
        dtrain: ``lgb.Dataset`` for the LSS Optuna path.
        pinned: A model pickle (``meditate --params-from``) whose params return with no search.

    Returns:
        ``(opt_params, monotone)`` — hyperparam dict (or list of dicts when
        ``calibration_penalty`` is given) and the monotone constraint vector.
    """
    col_list = list(X_train.columns)
    monotone = [0] * len(col_list)
    if dist in ("Gamma", "ZAGamma", "SkewNormal", "Mixture") and "MeanYr" in col_list:
        monotone[col_list.index("MeanYr")] = 1
    if pinned is not None:
        # The pickle's vector is sized to its own columns; LightGBM aborts on a length mismatch.
        return {**pinned["params"], "monotone_constraints": monotone}, monotone

    hp_search_space = {
        "feature_pre_filter": ["none", [False]],
        "num_threads": ["none", [LGB_THREADS]],
        "max_depth": ["none", [-1]],
        "max_bin": ["none", [127]],
        "hist_pool_size": ["none", [9 * 1024]],
        "monotone_constraints": ["none", [monotone]],
        "path_smooth": ["float", {"low": 0, "high": 20, "log": False}],
        "num_leaves": ["int", {"low": 8, "high": 127, "log": False}],
        "lambda_l1": ["float", {"low": 1e-6, "high": 10, "log": True}],
        "lambda_l2": ["float", {"low": 1e-6, "high": 10, "log": True}],
        "min_child_samples": ["int", {"low": 30, "high": 150, "log": False}],
        "min_child_weight": [
            "float",
            {"low": 1e-3, "high": 0.75 * len(X_train) / 1000, "log": True},
        ],
        "learning_rate": ["float", {"low": 0.01, "high": 0.15, "log": True}],
        "feature_fraction": ["float", {"low": 0.4, "high": 1.0, "log": False}],
        "bagging_fraction": ["float", {"low": 0.4, "high": 1.0, "log": False}],
        "bagging_freq": ["none", [1]],
    }

    opt_params = opt_params_in
    if deterministic:
        opt_params = {**DETERMINISTIC_FIXED_PARAMS, "monotone_constraints": monotone}
    elif use_hurdle:
        # Hurdle skips Optuna (LightGBMLSS hyper_opt does not apply to the
        # two-stage architecture). Reuse warm-start params from the pickle
        # if present; otherwise use DETERMINISTIC_FIXED_PARAMS as a sane
        # default but bump rounds to 200 for non-deterministic quality.
        if opt_params is None or opt_params.get("opt_rounds") is None:
            opt_params = {
                **DETERMINISTIC_FIXED_PARAMS,
                "monotone_constraints": monotone,
                "opt_rounds": 200,
            }
        else:
            # Unlike the Optuna paths below, this one hands the pickle's params straight to
            # LightGBM, which aborts the fit unless the constraint vector has exactly one entry
            # per training column. The pickle's vector is sized to the feature set it was trained
            # on, so a warm start after any feature-set change dies; recompute instead of
            # carrying it forward, since it is a pure function of the current column list.
            opt_params = {**opt_params, "monotone_constraints": monotone}
    elif opt_params is None or opt_params.get("opt_rounds") is None:
        opt_params = run_hyper_opt(
            model,
            hp_search_space,
            dtrain,
            num_boost_round=999,
            nfold=4,
            early_stopping_rounds=50,
            max_minutes=60,
            n_trials=300,
            calibration_penalty=calibration_penalty,
            penalty_threshold=penalty_threshold,
        )
    else:
        opt_params = run_hyper_opt(
            model,
            hp_search_space,
            dtrain,
            initial_params=opt_params,
            n_trials=150,
            max_minutes=5,
            calibration_penalty=calibration_penalty,
            penalty_threshold=penalty_threshold,
        )
    return opt_params, monotone
