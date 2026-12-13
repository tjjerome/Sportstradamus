"""The replay's reference anchor: tail_pricing.serve_live anchors a priced rung where
serving anchors an offer, at an authentic test row's own line. Serving's side is pinned in
tests/golden/test_reference_anchor.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sportstradamus.helpers import anchor_to_reference
from sportstradamus.helpers.distributions import REFERENCE_ANCHOR_CLIP
from sportstradamus.helpers.training_quotes import AUTHENTIC
from sportstradamus.scripts.tail_pricing import serve, serve_live

# A step isotonic post-hoc: above 0.52 it serves (all but) 1, below 0.48 (all but) 0.
_SATURATING_ISOTONIC = {"kind": "isotonic", "x": [0.0, 0.48, 0.52, 1.0], "y": [0.0, 0.0, 1.0, 1.0]}
# A SkewNormal cell whose temperature and isotonic post-hoc both bind.
_KNOBS = {
    "distribution": "SkewNormal",
    "weight": 0.7,
    "cv": 0.5,
    "dispersion_cal": 1.2,
    "skew_cal": 0.3,
    "hist_gate": 0.0,
    "step": 1.0,
    "temperature": 4.0,
    "posthoc": "prob_recal_isotonic",
    "posthoc_blob": _SATURATING_ISOTONIC,
    "pit_recal_blob": None,
}
# An authentic and a pick'em test row (own lines 3.5 and 4.5), each priced at three rungs.
_RUNGS = pd.DataFrame(
    {
        "Test Line": [3.5] * 3 + [4.5] * 3,
        "Line": [1.5, 3.5, 5.5, 2.5, 4.5, 6.5],
        "QuoteAuthenticity": [AUTHENTIC] * 3 + ["pickem"] * 3,
        "EV": [5.0] * 3 + [4.0] * 3,
        "Book_EV": [4.6] * 3 + [3.5] * 3,
        "SN_Sigma_model": [2.0] * 3 + [1.8] * 3,
        "SN_Alpha_model": [0.5] * 3 + [-0.3] * 3,
    }
)


def _unanchored(rows: pd.DataFrame, knobs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``serve`` under the serving convention with no reference line: no row is anchored."""
    book = rows["Book_EV"].where(rows["QuoteAuthenticity"].eq(AUTHENTIC), rows["EV"])
    return serve(rows, knobs, np.full(len(rows), knobs["weight"]), book.to_numpy(float))


def test_serve_live_leaves_own_line_rows_unanchored():
    rows = _RUNGS.drop(columns="Test Line")

    for got, want in zip(serve_live(rows, _KNOBS), _unanchored(rows, _KNOBS), strict=True):
        np.testing.assert_array_equal(got, want)


def test_serve_live_anchors_only_an_authentic_rung_off_its_test_line():
    anchored, mean, sd = serve_live(_RUNGS, _KNOBS)
    unanchored, unanchored_mean, unanchored_sd = _unanchored(_RUNGS, _KNOBS)
    authentic = _RUNGS["QuoteAuthenticity"].eq(AUTHENTIC)
    moved = (authentic & _RUNGS["Line"].ne(_RUNGS["Test Line"])).to_numpy()

    # The main rung, served at the isotonic's 1, and every pick'em rung keep their unanchored
    # price; no mean or SD moves.
    assert unanchored[1] > 1 - REFERENCE_ANCHOR_CLIP
    np.testing.assert_array_equal(anchored[~moved], unanchored[~moved])
    np.testing.assert_array_equal(mean, unanchored_mean)
    np.testing.assert_array_equal(sd, unanchored_sd)
    raw_knobs = _KNOBS | {"temperature": None, "posthoc": "none"}
    at_test_line = _RUNGS.assign(Line=_RUNGS["Test Line"])
    expected = anchor_to_reference(
        _unanchored(_RUNGS, raw_knobs)[0],
        _unanchored(at_test_line, raw_knobs)[0],
        _unanchored(at_test_line, _KNOBS)[0],
    )
    np.testing.assert_allclose(anchored[moved], expected[moved], rtol=1e-12)
    assert not np.isclose(anchored[moved], unanchored[moved]).any()
