"""Calibration levers in the training fit, one representative each.

Lever 2 (`count_dispersion_objective: pit_ks`): count-branch dispersion calibration
re-targeted from CRPS to the Gate-4 randomized-PIT KS (`dispersion_pit_ks_loss`).
Lever 1 v3 (`hpo_selection: calibrated`): the Optuna objective is the raw CV loss and the
trial's out-of-fold PIT-KS reaches the TPE sampler as a feasibility constraint; the OOF
param frame comes from the fold boosters `model.cv` already trained
(`predict_cv_oof_params`); the pick is `pick_calibrated_candidate`. Briefs:
/tmp/researcher_calibration_hp.md, /tmp/researcher_lever1_v3.md.

SkewNormal head clamps (research/briefs/researcher_hpo_objective_alignment.md R1): the
boosted skew-normal likelihood diverges, so `step_select_distribution` bounds the sigma-like head
in robust-label-scale units (IQR/1.349) and the direct alpha head at +-30. `torch.clamp` is
the identity inside the band, and the wrapped `param_dict` rides the pickle into serving.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from lightgbmlss.utils import identity_fn

from tests.golden.test_training_cli_normalization import _scaffold_meditate
from tests.golden.test_training_steps import select_distribution


def test_dispersion_pit_ks_loss_negbin_minimized_at_calibrating_scale():
    """The count PIT-KS loss is lower at the ``c`` that restores the true NegBin
    shape than at the over-dispersed blended shape."""
    from sportstradamus.training.dispersion import dispersion_pit_ks_loss

    rng = np.random.default_rng(0)
    n, r_true, mu = 6000, 12.0, 5.0
    p_success = r_true / (r_true + mu)
    y = rng.negative_binomial(r_true, p_success, size=n).astype(float)

    r_blend = np.full(n, r_true / 2.0)  # half the true shape → too over-dispersed
    mean = np.full(n, mu)

    def loss(c):
        return dispersion_pit_ks_loss(
            c,
            dist="NegBin",
            y_val_arr=y,
            val_weighted_mean=mean,
            gate_blend_val=None,
            r_blend_val=r_blend,
        )

    assert 0.0 <= loss(2.0) <= 1.5
    assert loss(2.0) < loss(1.0)


def test_pick_calibrated_candidate_infeasible_uses_one_se_rule():
    """When no trial clears the raw threshold, the pick is the lowest-CRPS trial within one
    KS sampling SE of the best-calibrated trial — never the bare min-pit_ks trial, the
    single most winner's-cursed of ~300 noisy KS draws (Lever-1-v3 brief, R3)."""
    from sportstradamus.training.calibrated_search import pick_calibrated_candidate

    # SE = 0.2606/sqrt(970) ≈ 0.0084: 0.081 sits inside min 0.080 + SE, 0.095 outside.
    candidates = [
        {"name": "sharp_far", "cv_loss": 1.0, "pit_ks": 0.095},
        {"name": "min_ks", "cv_loss": 1.5, "pit_ks": 0.080},
        {"name": "tied_sharper", "cv_loss": 1.2, "pit_ks": 0.081},
    ]
    picked = pick_calibrated_candidate(candidates, threshold=0.05, n_rows=970)
    assert picked["name"] == "tied_sharper"


def test_tpe_constraints_func_stores_pit_ks_violation_in_system_attrs():
    """Pin the optuna experimental ``constraints_func`` wiring (Lever-1-v3 brief, R3): with the
    same constraint shape ``run_hyper_opt`` builds, the study must store each completed trial's
    constraint tuple — pit_ks minus the threshold — under ``trial.system_attrs["constraints"]``
    (``optuna.samplers._base._CONSTRAINTS_KEY``, what TPESampler's Deb feasibility split reads).
    Breaks loudly if an optuna bump changes the experimental API."""
    import optuna
    from optuna.samplers import TPESampler

    tau = 0.05
    pit_by_trial = [0.02, 0.09, 0.05, 0.30]

    def objective(trial):
        trial.set_user_attr("pit_ks", pit_by_trial[trial.number])
        return trial.suggest_float("x", 0.0, 1.0)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        sampler=TPESampler(
            seed=0,
            constraints_func=lambda t: (t.user_attrs.get("pit_ks", float("inf")) - tau,),
        ),
        direction="minimize",
    )
    study.optimize(objective, n_trials=len(pit_by_trial))

    for trial in study.trials:
        stored = trial.system_attrs["constraints"]
        assert list(stored) == [pytest.approx(pit_by_trial[trial.number] - tau)]


def test_predict_cv_oof_params_matches_predict_lss_params_layout():
    """Lever-1-v3 R2 pin: the OOF param frame harvested from ``model.cv``'s fold boosters must
    carry the exact column layout and dtype ``predict_lss_params`` produces — that layout is
    what the calibrated closure's decode consumes — and cover every pooled row exactly once."""
    import lightgbm as lgb
    import pandas as pd
    from lightgbmlss.model import LightGBMLSS

    from sportstradamus.helpers import set_model_start_values
    from sportstradamus.skew_normal import SkewNormal
    from sportstradamus.training.calibrated_search import predict_cv_oof_params
    from sportstradamus.training.hyperparams import materialise_fold_datasets
    from sportstradamus.training.lss_fit import predict_lss_params

    rng = np.random.default_rng(0)
    n = 300
    mean_yr = rng.uniform(8.0, 25.0, size=n)
    X = pd.DataFrame(
        {
            "MeanYr": mean_yr,
            "STDYr": 0.4 * mean_yr,
            "ZeroYr": np.zeros(n),
            "Signal": rng.normal(size=n),
        }
    )
    y = np.clip(1.0 + 0.15 * X["Signal"].to_numpy() + rng.normal(scale=0.25, size=n), 0.2, None)

    model = LightGBMLSS(SkewNormal(stabilization="None", loss_fn="crps"))
    set_model_start_values(model, "SkewNormal", X, normalized=True)
    dtrain = lgb.Dataset(X, label=y)
    dtrain.free_raw_data = False

    params = {"num_leaves": 8, "learning_rate": 0.1, "min_child_samples": 20, "verbose": -1}
    chunks = np.array_split(np.arange(n), 2)
    folds = [(chunks[1], chunks[0]), (chunks[0], chunks[1])]
    cv_result = model.cv(
        dict(params),
        dtrain,
        num_boost_round=10,
        folds=folds,
        fpreproc=materialise_fold_datasets,
        return_cvbooster=True,
    )
    oof = predict_cv_oof_params(
        cv_result["cvbooster"], folds, 10, X, model.start_values, model.dist
    )

    model.train(dict(params), dtrain, num_boost_round=10)
    ref = predict_lss_params(model, "SkewNormal", X, normalized=True)

    assert list(oof.columns) == list(ref.columns) == ["loc", "scale", "alpha"]
    assert list(oof.dtypes) == list(ref.dtypes)
    assert sorted(oof.index) == list(X.index)
    assert np.isfinite(oof.to_numpy()).all()
    assert (oof["scale"].to_numpy() > 0).all()


def test_predict_cv_ensemble_params_averages_raw_margins_and_reemits_direct():
    """Validation-leg pin (the two-frame constraint): the ensemble predictor averages the
    fold boosters' RAW margins before the response functions — not the response-space
    params — and a ``CenteredSkewNormal`` frame re-emits the direct ``(loc, scale, alpha)``
    columns exactly like the OOF path."""
    from types import SimpleNamespace

    import pandas as pd
    from scipy.stats import skewnorm

    from sportstradamus.skew_normal_centered import GAMMA1_MAX, CenteredSkewNormal
    from sportstradamus.training.calibrated_search import predict_cv_ensemble_params

    rng = np.random.default_rng(7)
    n = 40
    dist_obj = CenteredSkewNormal(loss_fn="nll")
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    start_values = rng.normal(scale=0.1, size=(n, dist_obj.n_dist_param))
    raw_a = rng.normal(scale=0.5, size=(n, dist_obj.n_dist_param))
    raw_b = rng.normal(scale=0.5, size=(n, dist_obj.n_dist_param))
    cvbooster = SimpleNamespace(
        boosters=[
            SimpleNamespace(predict=lambda X, raw_score, num_iteration, _r=r: _r)
            for r in (raw_a, raw_b)
        ]
    )

    ens = predict_cv_ensemble_params(cvbooster, 10, X, start_values, dist_obj)

    assert list(ens.columns) == ["loc", "scale", "alpha"]
    assert (ens["scale"].to_numpy() > 0).all()
    # Each row's own moments are the responses of its mean margin plus its start values: the
    # mean as it is, the sd through exp, the skewness through a bounded tanh.
    margin = (raw_a + raw_b) / 2.0 + start_values
    mean, variance, skewness = skewnorm.stats(
        ens["alpha"], loc=ens["loc"], scale=ens["scale"], moments="mvs"
    )
    np.testing.assert_allclose(mean, margin[:, 0], atol=1e-4)
    np.testing.assert_allclose(np.sqrt(variance), np.exp(margin[:, 1]), rtol=1e-4)
    np.testing.assert_allclose(skewness, GAMMA1_MAX * np.tanh(margin[:, 2]), atol=1e-4)


def test_warm_start_seed_below_a_log_floor_is_clamped_into_the_search_space():
    """Warm-start regression: a pickle storing lambda_l1=0.0 (LightGBM's default, below the
    1e-6 log-scale floor) must be clamped up to the floor, not enqueued as-is — seeding 0.0 into
    a log=True distribution makes Optuna take log(0) and abort the whole study. In-bounds seeds
    pass through unchanged and 'none'-type (fixed) params are not seeded."""
    from types import SimpleNamespace

    from sportstradamus.training.hyperparams import run_hyper_opt

    hp_dict = {
        "num_threads": ["none", [8]],
        "lambda_l1": ["float", {"low": 1e-6, "high": 10, "log": True}],
        "num_leaves": ["int", {"low": 8, "high": 127, "log": False}],
    }
    trials = []

    class _Model:
        dist = SimpleNamespace(loss_fn="crps")

        def cv(self, params, train_set, **kwargs):
            trials.append(params)
            return {"valid crps-mean": [0.5, 0.4, 0.45]}

    # The pickle's thread count is outside today's one fixed choice: seeding it would fail the trial.
    warm = {"lambda_l1": 0.0, "num_leaves": 31, "num_threads": 4}
    best = run_hyper_opt(_Model(), hp_dict, SimpleNamespace(), initial_params=warm, n_trials=1)

    (seeded,) = trials
    assert seeded["lambda_l1"] == 1e-6  # sub-floor log param clamped up — no log(0) abort
    assert seeded["num_leaves"] == 31  # in-bounds seed unchanged
    assert seeded["num_threads"] == 8  # 'none'-type fixed params are not seeded
    assert best["opt_rounds"] == 2


def test_the_search_samples_each_parameter_on_its_own(monkeypatch):
    """optuna 5 made the joint (multivariate) TPE the default; every stored model was tuned by
    the independent one, which never hands the sampler a joint search space. Both sampler
    branches of ``run_hyper_opt`` are read: the plain search and the calibration-gated one."""
    from types import SimpleNamespace

    import optuna

    from sportstradamus.training.hyperparams import run_hyper_opt

    studies = []
    create_study = optuna.create_study
    monkeypatch.setattr(
        optuna,
        "create_study",
        lambda **kwargs: studies.append(create_study(**kwargs)) or studies[-1],
    )

    class _Model:
        dist = SimpleNamespace(loss_fn="crps")

        def cv(self, params, train_set, **kwargs):
            return {"valid crps-mean": [0.5, 0.4, 0.45], "cvbooster": None}

    hp_dict = {
        "lambda_l1": ["float", {"low": 1e-6, "high": 10, "log": True}],
        "num_leaves": ["int", {"low": 8, "high": 127, "log": False}],
    }
    for gate in (None, lambda params, **cv_artifacts: 0.01):
        run_hyper_opt(
            _Model(),
            hp_dict,
            SimpleNamespace(data=range(8)),
            n_trials=2,
            calibration_penalty=gate,
            penalty_threshold=0.05,
        )
        study = studies.pop()
        assert study.sampler.infer_relative_search_space(study, study.trials[-1]) == {}


def test_meditate_trains_a_cell_on_its_persisted_knobs_unless_a_flag_overrides(
    monkeypatch, tmp_path
):
    """Durability: a cell's stat_meta training knob (hpo_selection, count_dispersion_objective,
    zinb_mode) is what the production cron applies under the default 'auto' flag, so a tuned ship
    reproduces on retrain instead of losing its ship; an explicit flag forces every cell for a
    one-shot A/B."""
    from sportstradamus.training import cli as training_cli

    cell = {"dist": "ZINB", "shipped": "devel", "target_normalization": "none"}
    tuned = {
        "hpo_selection": "calibrated",
        "count_dispersion_objective": "pit_ks",
        "zinb_mode": "hurdle",
    }
    defaults = {"hpo_selection": "loss", "count_dispersion_objective": "crps", "zinb_mode": "joint"}
    force_defaults = ["--hpo-selection", "loss", "--count-dispersion-objective", "crps"]
    force_defaults += ["--zinb-mode", "joint"]
    for case, knobs, flags, expected in [
        ("persisted", tuned, [], tuned),
        ("unset", {}, [], defaults),
        ("flag-override", tuned, force_defaults, defaults),
    ]:
        train_market = _scaffold_meditate(
            monkeypatch, tmp_path / case, configured_target="none", cell_meta=cell | knobs
        )

        result = CliRunner().invoke(
            training_cli.meditate, ["--league", "NFL", "--market", "passing tds", *flags]
        )

        assert result.exit_code == 0, (case, result.output)
        trained = train_market.call_args.kwargs
        assert {knob: trained[knob] for knob in expected} == expected, case


def test_temperature_fit_counts_a_tie_as_half_an_over():
    """Integer lines tie often. With the true distribution as the model, the half label
    leaves its probabilities nearly alone; counting a tie as an Over win would flatten them
    severalfold to chase an over-rate the model never got wrong."""
    import pandas as pd

    from sportstradamus.training.line_probabilities import step_calibrate_temperature

    rng = np.random.default_rng(0)
    n, r = 2000, 4.0
    mean = rng.uniform(2.0, 8.0, n)
    result = rng.negative_binomial(r, r / (r + mean)).astype(float)
    line = np.round(mean)
    splits = {
        "y_validation": pd.DataFrame({"Result": result}),
        "B_validation": pd.DataFrame({"Line": line}),
    }
    calibrated = {"val_weighted_mean": mean, "r_blend_val": np.full(n, r)}
    temperature, _, _, label = step_calibrate_temperature(
        {"gate_blend_val": None}, calibrated, splits, {}, "NegBin", 1
    )

    tie = result == line
    assert tie.mean() > 0.1
    np.testing.assert_array_equal(label, np.where(tie, 0.5, result > line))

    # The same fit with every tie settled as an Over win: half a count onto each tied result.
    splits["y_validation"] = pd.DataFrame({"Result": np.where(tie, result + 0.5, result)})
    tie_as_over, _, _, settled = step_calibrate_temperature(
        {"gate_blend_val": None}, calibrated, splits, {}, "NegBin", 1
    )
    np.testing.assert_array_equal(settled, result >= line)
    assert temperature < 1.5
    assert tie_as_over > 2.0


# Normalized-space labels whose outlier makes std (1.73) diverge from the robust
# scale (0.61) — pins that the clamp keys to IQR/1.349, not np.std.
_LABELS = np.array([0.2, 0.5, 0.8, 1.0, 1.1, 1.4, 2.0, 6.0])


def _robust_scale(labels: np.ndarray) -> float:
    q75, q25 = np.percentile(labels, [75, 25])
    return (q75 - q25) / 1.349


def _skewnormal_dist_obj(monkeypatch):
    """The distribution object a SkewNormal cell trains with on ``_LABELS``."""
    return select_distribution(monkeypatch, _LABELS, "SkewNormal")["dist_obj"]


def test_direct_scale_and_alpha_heads_bounded(monkeypatch):
    dist = _skewnormal_dist_obj(monkeypatch)
    s = _robust_scale(_LABELS)
    scale_fn = dist.param_dict["scale"]
    assert scale_fn.ceiling == pytest.approx(10.0 * s)
    assert scale_fn.floor == pytest.approx(0.02 * s)
    alpha_fn = dist.param_dict["alpha"]
    assert alpha_fn.ceiling == 30.0
    assert alpha_fn.floor == -30.0
    assert dist.param_dict["loc"] is identity_fn


def test_wrapped_scale_response_clamps_only_outside_band(monkeypatch):
    dist = _skewnormal_dist_obj(monkeypatch)
    scale_fn = dist.param_dict["scale"]
    clamped = scale_fn(torch.tensor([-80.0, 80.0], dtype=torch.float64))
    assert clamped[0].item() == pytest.approx(scale_fn.floor)
    assert clamped[1].item() == pytest.approx(scale_fn.ceiling)
    inside = torch.log(
        torch.tensor([2.0 * scale_fn.floor, 0.5 * scale_fn.ceiling], dtype=torch.float64)
    )
    torch.testing.assert_close(scale_fn(inside), scale_fn.orig_fn(inside))
