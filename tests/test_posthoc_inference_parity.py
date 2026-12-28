"""The live inference seam must reproduce the training-side post-hoc transform.

``pipeline.train_market`` applies ``posthoc.apply_posthoc`` to the test-set
over-probabilities (what the offline ship gates score); ``model_prob`` applies the same
corrector inside ``_served_over_and_push`` to the live over-probabilities. If they diverge, a
cell ships offline but behaves differently in production. These tests pin them together.
"""

import numpy as np
import pandas as pd

from sportstradamus.model.model_prob import (
    _blend_with_book,
    _served_over_and_push,
    model_over_and_push,
)
from sportstradamus.training import posthoc
from tests.golden.test_book_decode import calibrate_and_serve

_MODEL_R = 3.0
# One line under a spread of means, so the raw over-probabilities cover most of (0, 1).
_MEANS = np.geomspace(0.05, 40.0, 200)


def _offers():
    return pd.DataFrame(
        {"Line": 1.5, "Quote Line": np.nan, "Quote Authenticity": None, "Model R": _MODEL_R},
        index=range(_MEANS.size),
    )


def _raw_over():
    return model_over_and_push(_offers(), "NegBin", 1.0, 1, _MEANS)[0]


def _served_over(slug, blob):
    """The live over-probability with no temperature, so the post-hoc is the only transform."""
    return _served_over_and_push(_offers(), "NegBin", 1.0, 1, _MEANS, None, None, slug, blob)[0]


def _fitted_blob(slug):
    rng = np.random.default_rng(0)
    p = np.clip(rng.uniform(0.05, 0.95, 2000), 1e-4, 1 - 1e-4)
    y = (rng.uniform(size=p.size) < p).astype(float)
    book = np.clip(p + rng.normal(0.0, 0.05, p.size), 0.05, 0.95)
    return posthoc.fit_posthoc(slug, p, y, book=book)


def test_inference_matches_training_for_prob_stage():
    raw_over = _raw_over()
    assert raw_over.min() < 0.02
    assert raw_over.max() > 0.98
    for slug in posthoc.PROB_STAGE:
        blob = _fitted_blob(slug)
        training_side = posthoc.apply_posthoc(slug, blob, raw_over)
        np.testing.assert_array_equal(training_side, _served_over(slug, blob))
        assert not np.allclose(training_side, raw_over)


def test_inference_is_identity_for_legacy_pickle():
    """slug 'none' / blob None (pickles written before posthoc) must pass through."""
    np.testing.assert_array_equal(_served_over("none", None), _raw_over())


def test_inference_ignores_mean_stage_at_prob_seam():
    """A mean-stage corrector adjusts the decoded mean, never the over-prob seam."""
    blob = {"kind": "affine", "a": 1.0, "b": 2.0}
    for slug in posthoc.MEAN_STAGE:
        np.testing.assert_array_equal(_served_over(slug, blob), _raw_over())


def test_mean_stage_seam_matches_across_train_and_serve(monkeypatch):
    """Both paths correct the FUSED mean, so the same blob lands on the same object.

    The training side pools in ``step_fuse_predictions`` and corrects the pool inside
    ``step_calibrate_and_serve``; the live side does both inside ``_blend_with_book``.
    Feeding the training side the pool the live side computed isolates the seam: if
    either moved the corrector back to the model leg, these would diverge by the log
    pool's ``rho^(1-w)`` haircut.
    """
    rng = np.random.default_rng(7)
    model_mean = rng.uniform(0.4, 3.0, 400)
    book_mean = model_mean * rng.uniform(0.3, 0.6, 400)
    result = rng.poisson(model_mean * 1.25).astype(float)

    def _serve(slug, blob):
        offer_df = pd.DataFrame(
            {
                "Projection": model_mean,
                "Market Projection": book_mean,
                "Line": np.full(model_mean.size, 1.5),
                "Model R": np.full(model_mean.size, 3.0),
            }
        )
        return np.asarray(
            _blend_with_book(offer_df, "NegBin", 0.6, 1.0, 0.0, "NBA", "BLK", slug, blob),
            dtype=float,
        )

    pooled = _serve("none", None)
    for slug in sorted(posthoc.MEAN_STAGE):
        fused = {
            "weighted_mean": pooled.copy(),
            "weighted_mean_val": pooled.copy(),
            "gate_blend_test": None,
            "gate_blend_val": None,
        }
        splits = {"y_validation": pd.DataFrame({"Result": result})}
        trained = calibrate_and_serve(monkeypatch, fused, splits, dist="NegBin", posthoc_slug=slug)
        corrected = trained["fused"]["weighted_mean"]
        assert not np.allclose(corrected, pooled)
        np.testing.assert_allclose(_serve(slug, trained["posthoc_blob"]), corrected, rtol=1e-12)
