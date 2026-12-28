"""The model-book blend weight: its registry, its fitters and the stat_meta knobs that pick them.

``crps_1se`` floors a no-edge cell (a CRPS gain inside the paired 1-SE band is estimation error)
and stays near the CRPS arg-min on a real edge. Fixtures are synthetic and seeded; the
fitter's own bootstrap seed is a module constant, so every value here is deterministic.
"""

import json

import numpy as np
import pytest
from scipy.stats import nbinom

from sportstradamus.training import calibration
from sportstradamus.training.ship_config import load_ship_config


def test_blending_registry_matches_the_sweep_axis_and_defaults_to_nll():
    from sportstradamus.training.model_strategy.specs import BUILTIN_SPEC_DATA

    assert calibration.DEFAULT_BLENDING == "nll"
    assert frozenset({"nll", "crps", "crps_1se"}) == calibration.BLENDING_SLUGS
    swept = {
        slug for spec in BUILTIN_SPEC_DATA for slug in spec["axes"].get("blending_loss_fn", ())
    }
    assert swept == set(calibration.BLENDING_SLUGS)
    with pytest.raises(ValueError, match="Unknown blending slug"):
        calibration.fit_blend_weight("bogus", [1.0], [1.0], [1.0], "NegBin")


def test_fit_blend_weight_routes_crps_1se_forwarding_clusters(monkeypatch):
    seen = {}

    def fake(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return 0.42

    monkeypatch.setattr(calibration, "fit_model_weight_crps_1se", fake)
    w = calibration.fit_blend_weight(
        "crps_1se", [1.0], [1.0], [1.0], "NegBin", model_r=[5.0], cv=0.5, clusters=["a"]
    )
    assert w == 0.42
    assert seen["args"] == ([1.0], [1.0], [1.0], "NegBin")
    assert seen["kwargs"]["clusters"] == ["a"]


def test_other_slugs_tolerate_clusters_kwarg():
    # Pipeline call sites now always pass clusters=; the TNC fitters must not see it.
    n = 50
    rng = np.random.default_rng(5)
    model_ev = rng.uniform(1.0, 6.0, n)
    odds_ev = model_ev + rng.normal(0, 0.4, n)
    result = np.maximum(0, np.round(rng.normal(model_ev, 1.5)))
    for slug in ("nll", "crps"):
        w = calibration.fit_blend_weight(
            slug,
            model_ev,
            odds_ev,
            result,
            "NegBin",
            model_r=np.full(n, 5.0),
            cv=0.5,
            clusters=np.arange(n),
        )
        assert calibration._MODEL_WEIGHT_MIN - 1e-9 <= w <= calibration._MODEL_WEIGHT_MAX + 1e-9


def test_fit_blend_weight_crps_returns_bounded_weight_each_family():
    rng = np.random.default_rng(3)
    n = 400
    model_ev = rng.uniform(1.0, 6.0, n)
    odds_ev = model_ev + rng.normal(0, 0.4, n)
    result = np.maximum(0, np.round(rng.normal(model_ev, 1.5))).astype(float)
    families = (
        {"dist": "NegBin", "model_r": np.full(n, 5.0), "cv": 0.5},
        {"dist": "Gamma", "model_alpha": np.full(n, 4.0), "cv": 0.5},
        {
            "dist": "SkewNormal",
            "model_sigma": np.full(n, 1.5),
            "model_skew_alpha": np.zeros(n),
            "cv": 0.5,
        },
    )
    for fam in families:
        dist = fam.pop("dist")
        w = calibration.fit_blend_weight("crps", model_ev, odds_ev, result, dist, **fam)
        assert calibration._MODEL_WEIGHT_MIN - 1e-9 <= w <= calibration._MODEL_WEIGHT_MAX + 1e-9


@pytest.mark.slow
def test_crps_weight_favors_the_correct_side():
    # Data drawn from the model's NegBin: with the book badly biased the crps-fit weight leans to
    # the model (high w); flip which side is right and the weight drops.
    rng = np.random.default_rng(7)
    n = 1500
    true_mean = rng.uniform(3.0, 9.0, n)
    r = np.full(n, 6.0)
    p = r / (r + true_mean)
    result = nbinom.rvs(r, p, random_state=rng).astype(float)

    w_model_right = calibration.fit_blend_weight(
        "crps", true_mean, true_mean + 4.0, result, "NegBin", model_r=r, cv=0.5
    )
    w_model_wrong = calibration.fit_blend_weight(
        "crps", true_mean + 4.0, true_mean, result, "NegBin", model_r=r, cv=0.5
    )
    assert w_model_right > w_model_wrong


def test_nll_strategy_reproduces_fit_model_weight():
    # The registry's nll entry must equal the legacy fit_model_weight output.
    rng = np.random.default_rng(1)
    n = 300
    model_ev = rng.uniform(0.5, 3.0, n)
    odds_ev = model_ev + rng.normal(0, 0.3, n)
    result = np.maximum(0, np.round(rng.normal(model_ev, 1.0)))
    legacy = calibration.fit_model_weight(
        model_ev, odds_ev, result, "NegBin", model_r=np.full(n, 5.0), cv=0.5
    )
    via_registry = calibration.fit_blend_weight(
        "nll", model_ev, odds_ev, result, "NegBin", model_r=np.full(n, 5.0), cv=0.5
    )
    assert abs(legacy - via_registry) < 1e-9


def _load_one_cell(tmp_path, league, market, cell):
    path = tmp_path / "stat_meta.json"
    path.write_text(json.dumps({league: {market: cell}}))
    return load_ship_config(path=path)


def test_stat_meta_load_rejects_unknown_knob_values(tmp_path):
    for knob, value, league, market, base in [
        ("blending", "bogus", "NFL", "passing-tds", {"dist": "ZINB", "posthoc": "none"}),
        ("book_leg", "rungs", "NHL", "goals", {"dist": "ZINB"}),
        (
            "mean_anchor",
            "plan",
            "NFL",
            "receptions",
            {"dist": "SkewNormal", "target_normalization": "ratio_meanyr"},
        ),
    ]:
        cell = {"shipped": "withheld", "target_normalization": "none", **base, knob: value}
        with pytest.raises(ValueError, match=f"unknown {knob}"):
            _load_one_cell(tmp_path, league, market, cell)


def test_book_pull_must_be_absent_or_a_share_in_the_unit_interval(tmp_path):
    cell = {"shipped": "devel", "dist": "ZINB", "target_normalization": "none"}
    for knob in ({}, {"book_pull": 0}, {"book_pull": 0.35}, {"book_pull": 1.0}):
        assert _load_one_cell(tmp_path, "NBA", "PRA", {**cell, **knob}) == {"NBA": {"PRA": "none"}}
    for pull in (True, False, "0.5", None, float("nan"), -0.1, 1.5):
        with pytest.raises(ValueError, match="invalid book_pull"):
            _load_one_cell(tmp_path, "NBA", "PRA", {**cell, "book_pull": pull})


# 30 clusters x 12 rows mirrors an NFL-sized panel — few enough clusters that a
# cluster-level noise "edge" has a wide paired SE, the regime the 1-SE rule targets.
_N_PLAYERS = 30
_ROWS_PER_PLAYER = 12


def _skewnormal_case(seed, model_noise_sd, edge_sd):
    rng = np.random.default_rng(seed)
    n = _N_PLAYERS * _ROWS_PER_PLAYER
    players = np.repeat(np.arange(_N_PLAYERS), _ROWS_PER_PLAYER)
    book_ev = rng.uniform(15.0, 30.0, n)
    if edge_sd:
        true_mean = book_ev + rng.normal(0.0, edge_sd, n)
        result = rng.normal(true_mean, 5.0)
        model_ev = true_mean + rng.normal(0.0, model_noise_sd, n)
    else:
        model_ev = book_ev + rng.normal(0.0, model_noise_sd, _N_PLAYERS)[players]
        result = rng.normal(book_ev, 5.0)
    kwargs = {"cv": 0.22, "model_sigma": np.full(n, 5.0), "model_skew_alpha": np.zeros(n)}
    return model_ev, book_ev, result, players, kwargs


@pytest.mark.slow
def test_no_edge_cell_floors_while_plain_crps_chases_noise():
    # Model = book + player-level pure noise: any apparent CRPS gain is estimation error.
    model_ev, book_ev, result, players, kwargs = _skewnormal_case(7, 2.5, 0.0)
    w_1se = calibration.fit_model_weight_crps_1se(
        model_ev, book_ev, result, "SkewNormal", clusters=players, **kwargs
    )
    w_crps = calibration.fit_model_weight_crps(model_ev, book_ev, result, "SkewNormal", **kwargs)
    assert w_1se == pytest.approx(calibration._MODEL_WEIGHT_MIN)
    assert w_crps > 0.15


@pytest.mark.slow
def test_real_edge_cell_stays_near_the_crps_argmin():
    # Model tracks a real row-level deviation the book misses: the 1-SE band is tight.
    model_ev, book_ev, result, players, kwargs = _skewnormal_case(3, 4.0, 6.0)
    w_1se = calibration.fit_model_weight_crps_1se(
        model_ev, book_ev, result, "SkewNormal", clusters=players, **kwargs
    )
    w_crps = calibration.fit_model_weight_crps(model_ev, book_ev, result, "SkewNormal", **kwargs)
    assert w_1se >= w_crps - 0.075
    assert w_1se >= 0.6
