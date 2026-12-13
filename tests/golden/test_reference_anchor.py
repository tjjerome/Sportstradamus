"""The reference anchor: a line off its reference serves the price there, moved by the model.

Temperature and the probability-stage post-hoc are fit at each row's own line, and at a far
alternate rung they flatten what the model knows. ``anchor_to_reference`` keeps the served
price at the reference line and moves the rest of the ladder by the raw model's logit. An
offer at its quote line keeps its price bit for bit, even a saturated one the anchor would
clip. The replay's side (``tail_pricing.serve_live``) is pinned in
``tests/diagnostics/test_reference_anchor_replay.py``. ``test_feature_log`` pins the serving path end to end
against the replay.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import anchor_to_reference, apply_temperature, get_odds
from sportstradamus.helpers.distributions import REFERENCE_ANCHOR_CLIP
from sportstradamus.helpers.training_quotes import AUTHENTIC

mp = importlib.import_module("sportstradamus.model.model_prob")

# A step isotonic post-hoc: above 0.52 it serves (all but) 1, below 0.48 (all but) 0.
_SATURATING_ISOTONIC = {"kind": "isotonic", "x": [0.0, 0.48, 0.52, 1.0], "y": [0.0, 0.0, 1.0, 1.0]}


def test_the_anchored_ladder_falls_with_the_line_and_keeps_the_models_spread():
    lines = np.arange(0.5, 7.0, 1.0)
    raw = 1 - get_odds(lines, 2.4, "NegBin", r=3.0)
    main = 2
    # A temperature at its cap of 10 all but flattens the ladder it is applied across.
    tempered = apply_temperature(raw, 10.0)

    anchored = anchor_to_reference(raw, raw[main], tempered[main])

    assert (np.diff(anchored) < 0).all()
    assert anchored[main] == pytest.approx(tempered[main])
    assert anchored[0] > tempered[0]
    assert anchored[-1] < tempered[-1]


def test_serving_keeps_a_saturated_price_at_the_quote_line():
    """At its quote line an offer keeps the isotonic's 1; off it, the ladder anchors at 0.99."""
    offers = pd.DataFrame(
        {
            "Line": [1.5, 4.5, 4.5],
            "Quote Line": [1.5, 1.5, np.nan],
            "Quote Authenticity": [AUTHENTIC, AUTHENTIC, None],
            "Model R": 3.0,
        }
    )
    cell = {
        "dist": "NegBin",
        "cv": 1.0,
        "step": 1,
        "base_mean": np.full(3, 4.0),
        "temperature": 3.0,
        "pit_recal_blob": None,
        "posthoc_slug": "prob_recal_isotonic",
        "posthoc_blob": _SATURATING_ISOTONIC,
    }

    served, _ = mp._served_over_and_push(offers, **cell)
    unanchored, _ = mp._served_over_and_push(offers.assign(**{"Quote Line": np.nan}), **cell)

    assert unanchored[0] > 1 - REFERENCE_ANCHOR_CLIP
    np.testing.assert_array_equal(served[[0, 2]], unanchored[[0, 2]])
    raw = 1 - get_odds(offers["Line"].to_numpy(), 4.0, "NegBin", r=3.0)
    expected = anchor_to_reference(raw[1], raw[0], unanchored[0])
    assert served[1] == pytest.approx(expected, rel=1e-12)
    assert served[1] < 1 - REFERENCE_ANCHOR_CLIP
