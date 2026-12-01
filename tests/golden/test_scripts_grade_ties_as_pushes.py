"""The model-weight script grades a tie as a push: dropped from the graded rows, never an Over.

Live grading (``realized.settled_offers``, the paper ledger) and training's labels already
read a result on the line as a push. These pins hold
``scripts/model_calibration/test_model_weight.py`` to the same rule, so a side-by-side with
``model_stats`` neither credits nor charges the model for a tie.
"""

from __future__ import annotations

import numpy as np
import pytest

from sportstradamus.scripts.model_calibration import test_model_weight as tmw


def test_model_weight_accuracy_drops_the_pushed_rows():
    data = {"result": np.array([20.0, 20.0, 10.0, 14.0, 14.0]), "line": np.full(5, 14.0)}
    acc, coverage = tmw._accuracy(np.full(5, 0.2), data)
    # Two clears right, one miss wrong, two pushes ungraded.
    assert acc == pytest.approx(2 / 3)
    assert coverage == pytest.approx(3 / 5)


def test_model_weight_brier_scores_settled_rows_only():
    data = {"result": np.array([20.0, 10.0, 14.0]), "line": np.full(3, 14.0)}
    # P(over) 0.8: (0.8 - 1)^2 and (0.8 - 0)^2; the push is dropped, not scored as 0 or 1.
    assert tmw._brier(np.full(3, 0.2), data) == pytest.approx((0.04 + 0.64) / 2)
