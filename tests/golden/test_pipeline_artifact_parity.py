"""Golden pins for probability orientation and served-shape artifact parity."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import get_odds
from sportstradamus.helpers.distributions import dp_mu_from_mean
from sportstradamus.training import (
    artifacts,
    baselines,
    decode,
    dispersion,
    distribution_selection,
    fit_diagnostics,
    model_fit,
    posthoc,
)
from sportstradamus.training.gate_probability import priced_brier_inputs
from sportstradamus.training.group_conditional_cdf.pipeline_steps_shared import (
    STRUCTURAL_ROW_FIELDS,
)
from sportstradamus.training.model_strategy import (
    MODEL_STRATEGY_MODEL_KEY,
    build_artifact_identity,
    get_strategy,
    validate_strategy_artifacts,
)
from sportstradamus.training.predictive import pred_cdf_pmf
from sportstradamus.training.splits import step_build_splits

SERVED_MEAN = np.array([2.4, 7.8])
SERVED_R = np.array([3.2, 11.0])
SERVED_GATE = np.array([0.12, 0.37])
SERVED_PHI = np.array([0.7, 1.6])
PREBLEND_R = np.array([5.5, 19.0])
INTEGER_LINES = np.array([1.0, 8.0])


def _raw_params() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "total_count": [101.0, 102.0],
            "probs": [0.95, 0.96],
            "gate": [0.91, 0.92],
            "mu": [51.0, 61.0],
            "phi": [0.21, 0.31],
        }
    )


def test_rung_c_validation_pit_randomizes_served_skewnormal_gate(monkeypatch):
    n = 7
    unused = (
        "r_test",
        "r_blend_val",
        "alpha_blend",
        "alpha_blend_val",
        "beta_blend_val",
        "phi_test",
        "phi_blend_val",
        "sn_sigma_blend_test",
        "sn_alpha_blend_test",
        "mix_blend_test",
        "mix_blend_val",
    )
    fused = dict.fromkeys(unused) | {
        "weighted_mean_val": np.full(n, 12.0),
        "sn_sigma_blend_val": np.full(n, 6.0),
        "sn_alpha_blend_val": np.full(n, 1.5),
        "gate_blend_val": np.full(n, 0.2),
    }
    splits = {"y_validation": pd.DataFrame({"Result": [0.0, 0.0, 5.0, 8.0, 12.0, 16.0, 25.0]})}
    fit_inputs = []

    def record(pit):
        fit_inputs.append(pit)
        return None, float("nan")

    monkeypatch.setattr(posthoc, "select_pit_recal", record)

    def calibrate():
        dispersion.step_calibrate_dispersion(
            fused, splits, "SkewNormal", None, posthoc_slug="cdf_recal_isotonic"
        )

    calibrate()
    fused["gate_blend_val"] = None
    calibrate()

    gated, ungated = fit_inputs
    assert gated.shape == (25, n)
    assert ungated.shape == (n,)


def test_staged_skewnormal_gate_is_fused_served_gate():
    frame = pd.DataFrame({"MeanYr": [3.0, 8.0]})
    artifacts.stage_family_shape_columns(
        frame,
        dist="SkewNormal",
        prob_params=_raw_params(),
        weighted_mean=SERVED_MEAN,
        sn_scale_test=np.array([1.2, 2.3]),
        sn_skew_test=np.array([0.4, 0.7]),
        mix_test=None,
        r_test=None,
        gate_blend_test=SERVED_GATE,
        phi_test=None,
        target_normalization="ratio_meanyr",
        global_mean=5.0,
        denom_col="MeanYr",
    )
    np.testing.assert_array_equal(frame["Gate"], SERVED_GATE)


def _stage_count_shape(
    dist: str,
    *,
    r_test: np.ndarray | None,
    gate_blend_test: np.ndarray | None,
    phi_test: np.ndarray | None,
    target_normalization: str = "ratio_meanyr",
) -> pd.DataFrame:
    """Stage one count family's scorecard columns from explicit served parameters."""
    frame = pd.DataFrame({"MeanYr": [3.0, 8.0]})
    artifacts.stage_family_shape_columns(
        frame,
        dist=dist,
        prob_params=_raw_params(),
        weighted_mean=SERVED_MEAN,
        sn_scale_test=None,
        sn_skew_test=None,
        mix_test=None,
        r_test=r_test,
        gate_blend_test=gate_blend_test,
        phi_test=phi_test,
        target_normalization=target_normalization,
        global_mean=5.0,
        denom_col="MeanYr",
    )
    return frame


@pytest.mark.parametrize("anchored", [False, True])
def test_persist_converts_internal_book_over_to_scorecard_under(anchored, monkeypatch, tmp_path):
    # The scorecard's priced-row reader drops an authentic set below its cluster floor (players,
    # or dates with no Player column), so the round-trip below needs a wider book than the two-row shape
    # fixtures above.
    reps = 6
    index = pd.Index(range(11, 11 + 2 * reps))
    book_over = np.tile([0.2, 0.65], reps)
    authenticity = ["authentic"] * (2 * reps - 1) + ["synthetic"]
    sources = ["book_direct", "book_redecoded"] * (reps - 1) + ["book_direct", "neutral_fallback"]
    book_ev = np.tile(SERVED_MEAN, reps)
    served_mean = book_ev + 0.5
    plain_mean = book_ev + 0.25
    preblend_r = np.tile(PREBLEND_R, reps)
    dates = [f"2026-01-{day:02d}" for day in range(1, 2 * reps + 1)]
    # A team-level market has no player column to write.
    players = None if anchored else [f"player-{label}" for label in index]
    splits = {
        "X_test": pd.DataFrame({"MeanYr": np.tile([3.0, 8.0], reps)}, index=index),
        "y_test": pd.DataFrame({"Result": np.tile([1.0, 10.0], reps)}, index=index),
        "B_test": pd.DataFrame(
            {"Line": np.tile(INTEGER_LINES, reps), "Odds": book_over, "EV": book_ev},
            index=index,
        ),
        # Reversed, so only a write aligned by index lands each player, date and source on its
        # own row.
        "players_test": None if players is None else pd.Series(players, index=index).iloc[::-1],
        "dates_test": pd.Series(dates, index=index).iloc[::-1],
        "quote_authenticity_test": pd.Series(authenticity, index=index),
        "quote_source_test": pd.Series(sources, index=index).iloc[::-1],
    }
    model_over = np.tile([0.4, 0.7], reps)
    matrix_hash = "b" * 64
    selected_controls = {
        "dist": "NegBin",
        "dist_training_loss": "nll",
        "count_dispersion_objective": "crps",
        "blending_loss_fn": "crps",
        "posthoc": "none",
    }
    filedict = {
        "distribution": "NegBin",
        "target_normalization": "none",
        "normalized": False,
        "posthoc": "none",
        MODEL_STRATEGY_MODEL_KEY: build_artifact_identity(
            "NegBin",
            "NFL",
            "artifact parity",
            selected_controls,
            matrix_hash=matrix_hash,
        ).as_model_blob(),
    }
    if anchored:
        # Any picklable object stands in for the booster build_filedict stores.
        filedict["mean_anchor"] = "plain booster"
    monkeypatch.setattr(artifacts.pkg_resources, "files", lambda _package: tmp_path)

    artifacts.step_persist_artifacts(
        filedict=filedict,
        splits=splits,
        prob_params=pd.concat([_raw_params()] * reps).set_axis(index),
        decoded={"ev": np.tile([2.0, 7.0], reps), "r": preblend_r},
        weighted_mean=served_mean,
        plain_mean=plain_mean,
        y_proba_filt=np.column_stack([1.0 - model_over, model_over]),
        y_proba_raw=np.column_stack([1.0 - model_over, model_over]),
        dist="NegBin",
        filename="NFL_artifact_parity",
        deterministic=False,
        target_normalization="ratio_meanyr",
        zinb_mode="joint",
        sn_scale_test=None,
        sn_skew_test=None,
        mix_test=None,
        r_test=np.tile(SERVED_R, reps),
        gate_blend_test=None,
        phi_test=None,
        global_mean=5.0,
        denom_col="MeanYr",
        structural_rows=dict.fromkeys(STRUCTURAL_ROW_FIELDS),
    )

    persisted = pd.read_csv(tmp_path / "test_sets" / "NFL_artifact_parity.csv")
    np.testing.assert_allclose(persisted["Odds"], 1.0 - book_over)
    # Pre-blend probe inputs: the book base mean the pool consumed and the model-only shape.
    np.testing.assert_allclose(persisted["Book_EV"], book_ev)
    assert not np.array_equal(persisted["Book_EV"], persisted["EV"])
    np.testing.assert_allclose(persisted["R_model"], preblend_r)
    assert not np.array_equal(persisted["R_model"], persisted["R"])
    # The plain baseline's mean rides beside EV for offline reads.
    np.testing.assert_allclose(persisted["Plain"], plain_mean)
    # Only an anchored cell's dump marks the plain mean as its served mean's source.
    if anchored:
        np.testing.assert_allclose(persisted["MeanAnchor"], plain_mean)
    else:
        assert "MeanAnchor" not in persisted
    assert persisted["QuoteAuthenticity"].tolist() == authenticity
    assert persisted["QuoteSource"].tolist() == sources
    assert persisted["Date"].tolist() == dates
    if players is None:
        assert "Player" not in persisted
    else:
        assert persisted["Player"].tolist() == players
    brier_inputs = priced_brier_inputs(persisted)
    assert brier_inputs is not None
    _, recovered_book_over, _, _ = brier_inputs
    np.testing.assert_allclose(recovered_book_over, book_over[:-1])
    saved_model = pd.read_pickle(tmp_path / "models" / "NFL_artifact_parity.mdl")
    identity = validate_strategy_artifacts(
        get_strategy("NegBin"),
        selected_controls,
        persisted,
        saved_model,
        league="NFL",
        market="artifact parity",
        matrix_hash=matrix_hash,
    )
    assert identity.strategy_slug == "NegBin"
    assert persisted["ModelStrategy"].eq("NegBin").all()
    assert persisted["StructuralStrategy"].eq("none").all()
    assert persisted["StrategyControlsJSON"].eq(identity.controls_json).all()
    assert persisted["StrategyCornerFingerprint"].eq(identity.corner_fingerprint).all()
    assert persisted["StrategyMatrixHash"].eq(matrix_hash).all()


def test_split_metadata_stays_aligned_when_prediction_sorts_test_rows(monkeypatch):
    class _StatData:
        @staticmethod
        def get_stat_columns(_market):
            return ["Home", "Feature"]

    # Descending labels make the held-out metadata order differ from the sorted
    # order enforced by ``step_predict_splits``.
    index = pd.Index(range(300, 200, -1))
    matrix = pd.DataFrame(
        {
            "Date": pd.date_range("2026-01-01", periods=len(index)),
            "Player": [f"player-{i}" for i in index],
            "Result": np.arange(len(index), dtype=float),
            "Home": [i % 2 for i in range(len(index))],
            "Feature": np.arange(len(index), dtype=float),
            "Line": np.arange(len(index), dtype=float) + 0.5,
            "Odds": np.full(len(index), 0.55),
            "EV": np.arange(len(index), dtype=float) + 1.0,
            "QuoteSource": [f"source-{i}" for i in index],
        },
        index=index,
    )
    splits = step_build_splits(matrix, _StatData(), "receiving yards")
    unsorted_test_index = splits["X_test"].index.copy()
    assert not unsorted_test_index.is_monotonic_increasing

    def _predict(_model, _dist, frame, **_kwargs):
        return pd.DataFrame({"location": np.arange(len(frame), dtype=float)}, index=frame.index)

    monkeypatch.setattr(model_fit, "predict_lss_params", _predict)
    model_fit.step_predict_splits(
        object(),
        "SkewNormal",
        splits,
        normalize=False,
        offset_mode=False,
        sn_param="direct",
    )

    # The artifact writer lands each of these on the test rows by label
    # (test_persist_converts_internal_book_over_to_scorecard_under), so by label they must match.
    test_index = splits["X_test"].index
    assert test_index.is_monotonic_increasing
    for key, column in (
        ("players_test", "Player"),
        ("dates_test", "Date"),
        ("quote_source_test", "QuoteSource"),
    ):
        pd.testing.assert_series_equal(
            splits[key].reindex(test_index), matrix.loc[test_index, column]
        )


def test_validation_assignment_is_stable_when_held_out_rows_are_added():
    class _StatData:
        @staticmethod
        def get_stat_columns(_market):
            return ["Home", "Feature"]

    def matrix(rows):
        return pd.DataFrame(
            {
                "Date": pd.date_range("2025-01-01", periods=rows),
                "Player": [f"player-{i}" for i in range(rows)],
                "Result": np.arange(rows, dtype=float),
                "Home": [i % 2 for i in range(rows)],
                "Feature": np.arange(rows, dtype=float),
                "Line": np.arange(rows, dtype=float) + 0.5,
                "Odds": np.full(rows, 0.55),
                "EV": np.arange(rows, dtype=float) + 1.0,
            }
        )

    original = step_build_splits(matrix(100), _StatData(), "receiving yards")
    extended = step_build_splits(matrix(101), _StatData(), "receiving yards")

    original_roles = {
        **dict.fromkeys(original["X_test"].index, "test"),
        **dict.fromkeys(original["X_validation"].index, "validation"),
    }
    extended_roles = {
        **dict.fromkeys(extended["X_test"].index, "test"),
        **dict.fromkeys(extended["X_validation"].index, "validation"),
    }
    shared = original_roles.keys() & extended_roles.keys()
    assert shared
    assert all(original_roles[index] == extended_roles[index] for index in shared)


def test_staged_count_shape_uses_served_parameters_not_raw_heads():
    for dist in ("NegBin", "ZINB", "DPO"):
        gate = SERVED_GATE if dist == "ZINB" else None
        frame = _stage_count_shape(
            dist,
            r_test=SERVED_R if dist in ("NegBin", "ZINB") else None,
            gate_blend_test=gate,
            phi_test=SERVED_PHI if dist == "DPO" else None,
        )

        if dist in ("NegBin", "ZINB"):
            np.testing.assert_array_equal(frame["R"], SERVED_R)
            np.testing.assert_allclose(frame["NB_P"], SERVED_MEAN / (SERVED_R + SERVED_MEAN))
            assert not np.array_equal(frame["R"], _raw_params()["total_count"])
            assert not np.array_equal(frame["NB_P"], _raw_params()["probs"])
            if dist == "ZINB":
                np.testing.assert_array_equal(frame["Gate"], SERVED_GATE)
                assert not np.array_equal(frame["Gate"], _raw_params()["gate"])
            continue

        np.testing.assert_array_equal(frame["DP_PHI"], SERVED_PHI)
        np.testing.assert_allclose(frame["DP_MU"], dp_mu_from_mean(SERVED_MEAN, SERVED_PHI))
        assert not np.array_equal(frame["DP_PHI"], _raw_params()["phi"])
        assert not np.array_equal(frame["DP_MU"], _raw_params()["mu"])


def test_scorecard_mid_cdf_matches_priced_served_distribution():
    for dist in ("NegBin", "ZINB", "DPO"):
        gate = SERVED_GATE if dist == "ZINB" else None
        frame = _stage_count_shape(
            dist,
            r_test=SERVED_R if dist in ("NegBin", "ZINB") else None,
            gate_blend_test=gate,
            phi_test=SERVED_PHI if dist == "DPO" else None,
        )
        cdf, pmf = pred_cdf_pmf(frame, dist, INTEGER_LINES, strategy="ratio_meanyr")
        scorecard_under = cdf - 0.5 * pmf

        if dist in ("NegBin", "ZINB"):
            priced_under = get_odds(
                INTEGER_LINES,
                SERVED_MEAN,
                dist,
                r=SERVED_R,
                gate=gate,
            )
        else:
            priced_under = get_odds(
                INTEGER_LINES,
                SERVED_MEAN,
                dist,
                phi=SERVED_PHI,
            )
        np.testing.assert_allclose(scorecard_under, priced_under, rtol=1e-12, atol=1e-12)


def test_dpo_count_path_target_normalization_is_probability_inert():
    params = _raw_params().loc[:, ["mu", "phi"]]
    features = pd.DataFrame({"MeanYr": [3.0, 8.0]})

    decoded = {}
    for slug in ("none", "ratio_meanyr"):
        strategy = None if slug == "none" else baselines.get_target_normalization(slug)
        decoded[slug] = decode.step_decode_predictions(
            params,
            params.copy(),
            features,
            features.copy(),
            "DPO",
            strategy,
            5.0,
            "MeanYr",
            0.0,
            None,
        )
    for field in ("ev", "ev_validation", "phi", "phi_validation"):
        np.testing.assert_array_equal(decoded["none"][field], decoded["ratio_meanyr"][field])

    staged = {
        slug: _stage_count_shape(
            "DPO",
            r_test=None,
            gate_blend_test=None,
            phi_test=SERVED_PHI,
            target_normalization=slug,
        )
        for slug in ("none", "ratio_meanyr")
    }
    pd.testing.assert_frame_equal(staged["none"], staged["ratio_meanyr"])
    none_cdf, none_pmf = pred_cdf_pmf(staged["none"], "DPO", INTEGER_LINES, strategy="none")
    ratio_cdf, ratio_pmf = pred_cdf_pmf(
        staged["ratio_meanyr"], "DPO", INTEGER_LINES, strategy="ratio_meanyr"
    )
    np.testing.assert_array_equal(none_cdf, ratio_cdf)
    np.testing.assert_array_equal(none_pmf, ratio_pmf)


def test_dpo_distribution_selection_accepts_canonical_none_without_transform(monkeypatch):
    market = "passing tds"
    players = np.repeat(["qb-a", "qb-b"], 12)

    class _StatData:
        log_strings = {"player": "Player"}
        gamelog = pd.DataFrame(
            {
                "Player": players,
                market: np.tile([1.0, 2.0, 1.0], 8),
            }
        )

    monkeypatch.setattr(
        distribution_selection, "save_cv_std_config", lambda *_args, **_kwargs: None
    )
    selected = {}
    for slug in ("none", "ratio_meanyr"):
        splits = {
            "X_train": pd.DataFrame({"MeanYr": [1.0, 2.0, 1.5, 2.5]}),
            "y_train_labels": np.array([0.0, 1.0, 2.0, 1.0]),
        }
        selected[slug] = distribution_selection.step_select_distribution(
            splits,
            _StatData(),
            market,
            "NFL",
            slug,
            "joint",
            deterministic=True,
            dist_override="DPO",
        )
        assert selected[slug]["target_normalization"] is None
        np.testing.assert_array_equal(splits["y_train_labels"], [0.0, 1.0, 2.0, 1.0])

    assert selected["none"]["cv"] == selected["ratio_meanyr"]["cv"]
    assert selected["none"]["shape_ceiling"] == selected["ratio_meanyr"]["shape_ceiling"]


def test_missing_served_count_shape_fails_loudly():
    for dist, r_test, gate_blend_test, phi_test, message in [
        ("NegBin", None, None, None, "served r_test"),
        ("ZINB", None, SERVED_GATE, None, "served r_test"),
        ("ZINB", SERVED_R, None, None, "served gate_blend_test"),
        ("DPO", None, None, None, "served phi_test"),
    ]:
        with pytest.raises(ValueError, match=message):
            _stage_count_shape(
                dist, r_test=r_test, gate_blend_test=gate_blend_test, phi_test=phi_test
            )


TIE_OVER = np.array([0.9, 0.8, 0.3, 0.2, 0.7, 0.4])
TIE_LABEL = np.array([1.0, 1.0, 0.0, 1.0, 0.5, 0.5])


def _evaluate_served(over: np.ndarray, label: np.ndarray) -> tuple[dict, dict, dict]:
    """Skill, mode stats and diagnostics of one served over-probability per row.

    The rows stand for the validation split and the test split at once, each settling as
    ``label`` says.
    """
    index = pd.RangeIndex(len(over))
    proba = np.column_stack([1 - over, over])
    line = np.full(len(over), 2.0)
    # A result on the line is the tie; one a point either side of it settles.
    result = line + 2.0 * (label - 0.5)
    season_mean = np.arange(len(over)) + 1.0
    splits = {
        "X_test": pd.DataFrame({"MeanYr": season_mean, "STDYr": 1.0}, index=index),
        "y_test": pd.DataFrame({"Result": result}, index=index),
        "B_test": pd.DataFrame({"Line": line}, index=index),
        "B_validation": pd.DataFrame({"Odds": 0.5}, index=index),
        "players_validation": pd.Series([f"player-{i}" for i in index], index=index),
    }
    served = {
        "prob_params": pd.DataFrame({"scale": 1.0}, index=index),
        "fused": {
            "model_weight": 0.5,
            "weighted_mean": 0.5 * season_mean + 2.0,
            "gate_blend_test": None,
        },
        "y_proba_raw": proba,
        "y_proba_no_filt": proba,
        "y_proba_filt": proba,
        "val_calibrated": over,
        "y_class_val": label,
    }
    dist_info = {
        "denom_col": "MeanYr",
        "target_normalization": baselines.get_target_normalization("ratio_meanyr"),
        "player_stats": None,
    }
    return fit_diagnostics.step_evaluate_served(
        splits, served, dist_info, league="NBA", market="PTS", dist="SkewNormal", cv=1.0, step=1.0
    )


def test_metrics_count_a_tie_as_half_in_the_means_and_no_row_in_the_hit_or_miss_stats():
    over, label = TIE_OVER, TIE_LABEL
    metrics = _evaluate_served(over, label)[0]["model_metrics"]
    settled = _evaluate_served(over[:4], label[:4])[0]["model_metrics"]

    assert metrics["brier_score"] == pytest.approx(np.mean((over - label) ** 2))
    assert metrics["empirical_over_rate"] == pytest.approx(4 / 6)
    for key in ("log_loss", "nll", "roc_auc", "accuracy", "precision_over", "precision_under"):
        assert metrics[key] == settled[key]
    assert metrics["accuracy"] == 0.75
    assert (metrics["precision_over"], metrics["precision_under"]) == (1.0, 0.5)


def test_a_test_set_that_settled_one_way_still_gets_its_mode_stats():
    over = np.array([0.9, 0.8, 0.7, 0.6])
    stats = _evaluate_served(over, np.ones(len(over)))[1]

    np.testing.assert_allclose(stats["ll"], -np.log(over).mean())


def test_mode_stats_over_share_is_of_the_confident_rows():
    over = np.array([0.9, 0.2, 0.51, 0.49])
    stats = _evaluate_served(over, np.array([1.0, 0.0, 1.0, 0.0]))[1]

    np.testing.assert_array_equal(stats["over_pct"], 0.5)


def test_mode_stats_leave_tie_rows_out():
    stats = _evaluate_served(TIE_OVER, TIE_LABEL)[1]
    settled = _evaluate_served(TIE_OVER[:4], TIE_LABEL[:4])[1]
    for key, values in stats.items():
        np.testing.assert_array_equal(values, settled[key])
