"""Pins for the training pipeline's own steps, each read by every cell a ``meditate`` run fits.

The over/under label every fit, metric and ship gate shares; the role×position registry the
two-part strategy searches; the loss- and distribution-resolution seam (a cell's stat_meta
``dist`` is authoritative, the data-driven rule the fallback); the prune that drops columns
LightGBM cannot split on but keeps the seeding columns; the hurdle's warm start and count
ceiling; and the plain squared-error baseline ``train_market`` fits beside every cell
(``plain_mse_ratio`` in model_stats, the dump's ``Plain``).
"""

from __future__ import annotations

import json
import logging
from importlib.resources import files
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from sportstradamus.hurdle import HurdleZINB
from sportstradamus.stats import StatsNBA, StatsNFL, StatsNHL, StatsWNBA
from sportstradamus.training import distribution_selection, plain_baseline
from sportstradamus.training.artifacts import deterministic_dump_suffix
from sportstradamus.training.distribution_selection import LOSS_AUTO, resolve_loss_fn
from sportstradamus.training.hyperparams import step_select_hyperparams
from sportstradamus.training.labels import PUSH, over_label
from sportstradamus.training.lss_fit import LGB_DETERMINISM
from sportstradamus.training.role_specs import (
    RoleSpec,
    league_position_codes,
    position_label,
    role_spec_for,
)
from sportstradamus.training.splits import _SEEDING_REQUIRED_COLUMNS, step_build_splits


def test_tie_is_half_an_over_and_a_missing_side_an_under():
    assert PUSH == 0.5
    np.testing.assert_array_equal(over_label([3, 2, 1], [2, 2, 2]), [1.0, 0.5, 0.0])
    np.testing.assert_array_equal(over_label([np.nan, 3.0], [2.0, np.nan]), [0.0, 0.0])


def test_label_series_are_read_by_position():
    result = pd.Series([3.0, 2.0, 1.0], index=[2, 0, 1])
    line = pd.Series([2.0, 2.0, 0.0], index=[0, 1, 2])
    # Matching on the index instead would give [0.5, 0.0, 1.0].
    np.testing.assert_array_equal(over_label(result, line), [1.0, 0.5, 1.0])


def test_position_labels_mirror_stats_roster():
    """The registry duplicates each league's roster to stay import-light."""
    for league, stats_cls in [
        ("NFL", StatsNFL),
        ("NBA", StatsNBA),
        ("WNBA", StatsWNBA),
        ("NHL", StatsNHL),
    ]:
        positions = stats_cls().positions
        codes = league_position_codes(league)
        assert codes == tuple(range(1, len(positions) + 1))
        assert [position_label(league, code) for code in codes] == list(positions), league


def test_every_continuous_cell_outside_mlb_has_a_well_formed_role_spec():
    stat_meta = json.loads((files("sportstradamus.data") / "config" / "stat_meta.json").read_text())
    for league, cells in stat_meta.items():
        continuous = [m for m, c in cells.items() if c.get("dist") in {"SkewNormal", "Mixture"}]
        for market in continuous:
            spec = role_spec_for(league, market)
            if league == "MLB":
                assert spec is None, f"MLB should be excluded from the role method: {market}"
                continue
            assert isinstance(spec, RoleSpec), f"{league} {market} has no role spec"
            assert spec.all_columns[-1] == "Player position"
            assert spec.role_columns, f"{league} {market} has no role columns"
            assert not spec.efficiency_cols or len(spec.efficiency_cols) == len(
                spec.usage_share_cols
            )


def test_loss_auto_sentinel_yields_the_per_family_default_and_explicit_wins():
    assert resolve_loss_fn("crps", LOSS_AUTO) == "crps"
    assert resolve_loss_fn("nll", LOSS_AUTO) == "nll"
    assert resolve_loss_fn("crps", "nll") == "nll"
    assert resolve_loss_fn("nll", "crps") == "crps"


_SELECT_LEAGUE, _SELECT_MARKET = "NFL", "passing tds"
# Training labels by the family their mean and zero rate imply.
_CONTINUOUS_LABELS = np.tile([4.0, 5.0, 6.0, 5.0], 25)  # mean >= 2
_ZERO_HEAVY_LABELS = np.tile([0.0, 0.0, 1.0, 2.0], 25)  # mean < 2, zeros clear the ZINB gate
_FEW_ZERO_LABELS = np.r_[0.0, np.ones(99)]  # mean < 2, a 1% zero rate short of the gate


class _SelectStats:
    """The ``Stats`` surface ``step_select_distribution`` reads: two players' game logs."""

    log_strings = {"player": "Player"}
    gamelog = pd.DataFrame(
        {"Player": np.repeat(["qb-a", "qb-b"], 12), _SELECT_MARKET: np.tile([1.0, 2.0, 1.0], 8)}
    )


def select_distribution(monkeypatch, labels, configured=None) -> dict:
    """``step_select_distribution`` on ``labels`` for a cell whose stat_meta ``dist`` is ``configured``.

    ``MeanYr`` is 1 on every row, so the ratio transform leaves a continuous cell's labels as given.
    """
    monkeypatch.setattr(distribution_selection, "stat_zi", {_SELECT_LEAGUE: {}})
    monkeypatch.setattr(distribution_selection, "stat_cv", {_SELECT_LEAGUE: {}})
    monkeypatch.setattr(
        distribution_selection,
        "load_distribution_config",
        lambda: {_SELECT_LEAGUE: {_SELECT_MARKET: configured}},
    )
    splits = {
        "X_train": pd.DataFrame({"MeanYr": np.ones(len(labels))}),
        "y_train_labels": np.asarray(labels, dtype=float),
    }
    return distribution_selection.step_select_distribution(
        splits,
        _SelectStats(),
        _SELECT_MARKET,
        _SELECT_LEAGUE,
        "ratio_meanyr",
        "joint",
        deterministic=True,
    )


def test_data_driven_dist_is_the_fallback_for_an_unset_cell(monkeypatch):
    for labels, configured, expected in [
        (_CONTINUOUS_LABELS, None, "SkewNormal"),
        (_ZERO_HEAVY_LABELS, None, "ZINB"),
        (_FEW_ZERO_LABELS, None, "NegBin"),
        (_CONTINUOUS_LABELS, "auto", "SkewNormal"),
    ]:
        assert select_distribution(monkeypatch, labels, configured)["dist"] == expected


def test_resolve_dist_configured_is_authoritative_and_silent(monkeypatch, caplog):
    """A configured family that disagrees with the heuristic is the sweep's validated pick —
    it trains without a warning (DPO/Mixture cells would otherwise warn every weekly run)."""
    with caplog.at_level(logging.WARNING):
        for configured in ("SkewNormal", "DPO"):
            selected = select_distribution(monkeypatch, _ZERO_HEAVY_LABELS, configured)
            assert selected["dist"] == configured
    assert not caplog.records
    with pytest.raises(ValueError, match="not a forceable family"):
        select_distribution(monkeypatch, _ZERO_HEAVY_LABELS, "Gamma")


def test_deterministic_dump_suffix_keys_on_trained_arch_not_raw_zinb_mode():
    # The bug: a --dist NegBin corner on a hurdle-pinned cell (e.g. WNBA TOV) trains plain NegBin
    # and must dump to the non-hurdle path.
    assert deterministic_dump_suffix("NegBin", "hurdle") == ""
    assert deterministic_dump_suffix("ZINB", "hurdle") == "_hurdle"
    assert deterministic_dump_suffix("ZINB", "joint") == ""
    assert deterministic_dump_suffix("SkewNormal", "joint") == ""


def _trained_columns(features: pd.DataFrame) -> list[str]:
    """The columns ``step_build_splits`` trains on from a matrix carrying ``features``."""
    n = len(features)
    matrix = features.assign(
        Date=pd.date_range("2026-01-01", periods=n),
        Player=[f"player-{i}" for i in range(n)],
        Result=np.arange(n, dtype=float),
        Line=np.arange(n, dtype=float) + 0.5,
        Odds=0.55,
        EV=np.arange(n, dtype=float) + 1.0,
    )
    stats = SimpleNamespace(get_stat_columns=lambda _market: list(features.columns))
    return list(step_build_splits(matrix, stats, "PTS")["X_train"].columns)


def test_prune_keeps_the_seeding_columns_even_when_constant():
    """``set_model_start_values`` reads ``MeanYr``/``STDYr``/``ZeroYr`` unconditionally. NBA MIN
    has ``ZeroYr ≡ 0`` (the gamelog excludes DNPs), so pruning it KeyErrored the seed.
    """
    n = 20
    X = pd.DataFrame(
        {
            "MeanYr": np.full(n, 30.0),
            "STDYr": np.full(n, 5.0),
            "ZeroYr": np.zeros(n),
            "Home": np.arange(n) % 2,
            "informative_feature": np.arange(n, dtype=float),
            "unrelated_constant": np.zeros(n),
        }
    )

    keep = _trained_columns(X)

    for col in _SEEDING_REQUIRED_COLUMNS:
        assert col in keep, f"{col} must survive pruning (consumed by set_model_start_values)"
    assert "informative_feature" in keep
    assert "unrelated_constant" not in keep


def test_prune_drops_constant_and_all_nan_columns_but_keeps_categoricals():
    n = 30
    rng = np.random.default_rng(seed=42)
    X = pd.DataFrame(
        {
            "MeanYr": rng.standard_normal(n),
            "STDYr": rng.standard_normal(n),
            "ZeroYr": rng.uniform(0, 0.3, size=n),
            "varying_feature": rng.standard_normal(n),
            "constant_feature": np.full(n, 7.0),
            "all_nan_feature": np.full(n, np.nan),
            "Home": np.zeros(n),
            "Player position": np.ones(n),
        }
    )

    keep = _trained_columns(X)

    assert set(keep) == {"MeanYr", "STDYr", "ZeroYr", "varying_feature", "Home", "Player position"}


def _frame(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({name: [1.0, 2.0, 3.0] for name in columns})


def test_stale_hurdle_warm_start_vector_is_resized_and_other_params_kept():
    """The hurdle branch hands its params straight to LightGBM, which aborts unless
    ``monotone_constraints`` has one entry per column. A pickle's vector is sized to the feature
    set it was trained on, so any feature-set change killed the retrain with a
    ``num_total_features() == monotone_constraints.size()`` check failure.
    """
    X_train = _frame(["MeanYr", "a", "b"])
    warm = {"opt_rounds": 200, "num_leaves": 41, "monotone_constraints": [0] * 419}

    opt_params, monotone = step_select_hyperparams(
        X_train, "ZINB", None, warm, None, use_hurdle=True, deterministic=False
    )

    assert opt_params["monotone_constraints"] == monotone
    assert len(opt_params["monotone_constraints"]) == len(X_train.columns)
    assert opt_params["num_leaves"] == 41
    assert opt_params["opt_rounds"] == 200
    assert warm["monotone_constraints"] == [0] * 419


def test_meanyr_constraint_is_positional_and_count_families_get_none():
    X_train = _frame(["a", "MeanYr", "b"])

    hurdle_params, hurdle_monotone = step_select_hyperparams(
        X_train, "ZINB", None, None, None, use_hurdle=True, deterministic=False
    )
    _, skew_monotone = step_select_hyperparams(
        X_train, "SkewNormal", None, None, None, use_hurdle=True, deterministic=False
    )

    assert hurdle_monotone == [0, 0, 0]
    assert hurdle_params["opt_rounds"] == 200
    assert skew_monotone == [0, 1, 0]


# Rows 0 and 1 run away as the NHL goals refits did; rows 2 and 3 sit far under any ceiling.
_R = np.array([100.0, 100.0, 5.0, 100.0], dtype=np.float32)
_P = np.array([0.83, 0.83, 0.2, 0.01], dtype=np.float32)
_Q = np.array([0.9, 0.95, 0.6, 0.7])
_RUNAWAY = np.array([True, True, False, False])
_HURDLE_X = pd.DataFrame(
    {"MeanYr": [0.2, 0.3, 1.5, 1.0], "STDYr": [0.4, 0.5, 1.2, 1.0], "ZeroYr": [0.85, 0.8, 0.4, 0.5]}
)
# The decode works in the count stage's float32, so its mean and its P(Y = 0) = q hold to that.
_FLOAT32_RTOL = 1e-6


class _Classifier:
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _Q


class _CountStage:
    def predict(self, X: pd.DataFrame, pred_type: str) -> pd.DataFrame:
        return pd.DataFrame({"total_count": _R, "probs": _P})


def _decoded_before_the_cap() -> pd.DataFrame:
    nb0 = (1 - _P) ** _R
    gate = np.clip((_Q - nb0) / (1 - nb0), 0.0, 1.0)
    return pd.DataFrame({"total_count": _R, "probs": _P, "gate": gate}, index=_HURDLE_X.index)


@pytest.mark.slow
def test_runaway_hurdle_count_mean_is_capped_at_the_largest_training_count():
    """Stage 2 fits the positive rows only but predicts every row; on a few low scorers both NHL
    goals refits read r = 100 and p ≈ .83, a count mean near 490 goals. ``predict`` lowers p to
    the ceiling before it derives NB(0) and the gate, so P(Y = 0) stays the classifier's q. The
    stages are stubbed with the dtypes the real ones return.
    """
    y = np.tile([0.0, 0.0, 1.0, 2.0, 4.0], 40)
    f0 = np.random.default_rng(0).normal(size=len(y))
    X_train = pd.DataFrame({"f0": f0, "MeanYr": 1.4, "STDYr": 1.3, "ZeroYr": 0.4})
    hurdle = HurdleZINB().fit(X_train, y, hp={}, rounds=1)
    hurdle.clf, hurdle.nb = _Classifier(), _CountStage()

    params = hurdle.predict(_HURDLE_X)

    r, p, gate = params["total_count"], params["probs"], params["gate"]
    np.testing.assert_allclose((r * p / (1 - p))[_RUNAWAY], y.max(), rtol=_FLOAT32_RTOL)
    np.testing.assert_array_equal(r, _R)
    np.testing.assert_allclose(gate + (1 - gate) * (1 - p) ** r, _Q, rtol=_FLOAT32_RTOL)
    pd.testing.assert_frame_equal(
        params.loc[~_RUNAWAY], _decoded_before_the_cap().loc[~_RUNAWAY], check_exact=True
    )


def test_a_hurdle_pickle_fit_before_the_cap_predicts_as_it_did():
    # Unpickling restores __dict__ without __init__, and a pre-cap fit pickled these three.
    old = HurdleZINB.__new__(HurdleZINB)
    old.__dict__.update(clf=_Classifier(), nb=_CountStage(), _shape_ceiling=100.0)

    pd.testing.assert_frame_equal(
        old.predict(_HURDLE_X), _decoded_before_the_cap(), check_exact=True
    )


_N_ROWS = 3000
# Rows sharing one game date, so the date sort has ties to keep in order.
_ROWS_PER_DATE = 20
# The train part's share, as train_market's temporal split takes it.
_TRAIN_SHARE = 0.7
_QUOTE_CLASSES = ("authentic", "pickem", "derived", "synthetic")


def _plain_cell(classes=_QUOTE_CLASSES):
    """A synthetic cell shaped like ``train_market``'s splits after ``step_predict_splits``.

    The splits are sorted by label and the labels are shuffled against date order, so only a
    date sort finds the newest rows. ``Home`` is a pandas categorical, as the pipeline casts it.
    Returns the splits, every row's date, the served mean (the truth plus more noise than the
    outcome carries) and each test row's quote class in ``X_test`` order.
    """
    rng = np.random.default_rng(7)
    labels = pd.Index(rng.permutation(_N_ROWS) + 100)
    dates = pd.Series(
        pd.Timestamp("2025-10-01")
        + pd.to_timedelta(np.arange(_N_ROWS) // _ROWS_PER_DATE, unit="D"),
        index=labels,
    )
    features = pd.DataFrame(
        {
            "MeanYr": rng.gamma(4.0, 2.0, _N_ROWS),
            "Home": pd.Categorical(rng.integers(0, 2, _N_ROWS)),
            "Noise": rng.normal(size=_N_ROWS),
        },
        index=labels,
    )
    truth = features["MeanYr"] + 2.0 * features["Home"].astype(int)
    outcome = pd.DataFrame({"Result": truth + rng.normal(0.0, 1.0, _N_ROWS)}, index=labels)
    n_train = int(_N_ROWS * _TRAIN_SHARE)
    train, test = labels[:n_train].sort_values(), labels[n_train:].sort_values()
    quote_class = rng.choice(classes, len(test))
    splits = {
        "X": features,
        "X_test": features.loc[test],
        "y_train": outcome.loc[train],
        "y_test": outcome.loc[test],
        # Reversed, so only a read aligned by label lands each class on its own row.
        "quote_authenticity_test": pd.Series(quote_class, index=test).iloc[::-1],
    }
    served = truth.loc[test].to_numpy() + rng.normal(0.0, 2.0, len(test))
    return splits, dates, served, quote_class


class _RecordingRegressor(lgb.LGBMRegressor):
    seen: dict = {}

    def fit(self, X, y, **kwargs):
        _RecordingRegressor.seen.update(
            params=self.get_params(), fit=X.index, stop=kwargs["eval_set"][0][0].index
        )
        return super().fit(X, y, **kwargs)


def test_plain_model_beats_a_noisier_served_mean_and_reads_priced_rows_by_label(monkeypatch):
    # Single-threaded via LGB_DETERMINISM: an OpenMP pool per xdist worker oversubscribes the box.
    monkeypatch.setattr(plain_baseline.lgb, "LGBMRegressor", _RecordingRegressor)
    splits, dates, served, quote_class = _plain_cell()
    before = {key: value.copy() for key, value in splits.items()}

    plain = plain_baseline.fit_plain_baseline(splits, dates, LGB_DETERMINISM)
    diagnostics = plain_baseline.plain_diagnostics(splits, plain, served)

    seen = _RecordingRegressor.seen
    assert {name: seen["params"][name] for name in LGB_DETERMINISM} == LGB_DETERMINISM
    outcome = splits["y_test"]["Result"].to_numpy()
    plain_error = (plain.predictions - outcome) ** 2
    served_error = (served - outcome) ** 2
    priced = np.isin(quote_class, ("authentic", "pickem"))
    assert diagnostics["plain_mse_ratio"] == pytest.approx(plain_error.mean() / served_error.mean())
    assert diagnostics["plain_mse_ratio"] < 1
    assert diagnostics["plain_mse_ratio_priced"] == pytest.approx(
        plain_error[priced].mean() / served_error[priced].mean()
    )
    assert 0 < diagnostics["plain_rounds"] < plain_baseline._MAX_ROUNDS
    np.testing.assert_array_equal(plain.booster.predict(splits["X_test"]), plain.predictions)
    for key, frame in before.items():
        assert frame.equals(splits[key]), f"fit_plain_baseline changed splits[{key!r}]"

    # Early stopping reads the newest rows of the train part, and never a test row.
    train = splits["y_train"].index
    fit_rows, stop_rows = seen["fit"], seen["stop"]
    assert len(fit_rows) == int(len(train) * plain_baseline._FIT_SHARE)
    assert fit_rows.append(stop_rows).sort_values().equals(train)
    assert dates.loc[stop_rows].min() >= dates.loc[fit_rows].max()
    assert not fit_rows.append(stop_rows).isin(splits["X_test"].index).any()


def test_priced_ratio_is_nan_without_a_priced_row():
    for unpriced in (("derived", "synthetic"), None):
        splits, dates, served, _ = _plain_cell(unpriced or _QUOTE_CLASSES)
        if unpriced is None:
            # A legacy matrix carries no QuoteAuthenticity column at all.
            splits["quote_authenticity_test"] = None

        plain = plain_baseline.fit_plain_baseline(splits, dates, LGB_DETERMINISM)
        diagnostics = plain_baseline.plain_diagnostics(splits, plain, served)

        assert np.isnan(diagnostics["plain_mse_ratio_priced"]), unpriced
        assert np.isfinite(diagnostics["plain_mse_ratio"])
