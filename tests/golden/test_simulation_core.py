"""The simulation's shared draws and count-to-rate helpers."""

import numpy as np
import pytest

from sportstradamus.simulation import rates, sampling

GRID = (np.arange(200_000) + 0.5) / 200_000


def test_draw_category_follows_its_weights():
    weights = np.array([0.2, 0.5, 0.3])
    cumulative = np.tile(sampling.cumulative_rows(weights), (GRID.size, 1))

    drawn = sampling.draw_category(cumulative, GRID.astype(np.float32))

    assert np.bincount(drawn, minlength=3) / GRID.size == pytest.approx(weights, abs=1e-4)


def test_cumulative_rows_never_leave_a_uniform_without_a_category():
    cumulative = sampling.cumulative_rows(np.full((1, 3), 1 / 3))

    assert sampling.draw_category(cumulative, np.array([0.9999999], dtype=np.float32)) == 2


def test_quantile_rows_draw_each_value_as_often_as_its_probability():
    pmf = np.array([[0.1, 0.0, 0.6, 0.3], [0.25, 0.25, 0.25, 0.25]])
    rows = sampling.quantile_rows(pmf)

    for cell, expected in enumerate(pmf):
        drawn = sampling.draw_values(rows, np.full(GRID.size, cell), GRID)
        frequency = np.bincount(drawn, minlength=4) / GRID.size
        assert frequency == pytest.approx(expected, abs=1 / sampling.QUANTILE_COLUMNS)


def test_scale_odds_multiplies_the_odds():
    prob = np.array([0.1, 0.5, 0.9])

    scaled = sampling.scale_odds(prob, 3.0)

    assert scaled / (1 - scaled) == pytest.approx(3.0 * prob / (1 - prob))


def test_round_randomly_keeps_the_mean():
    values = np.full(GRID.size, 2.3)

    assert sampling.round_randomly(values, GRID).mean() == pytest.approx(2.3, abs=1e-4)


def test_pulled_reads_the_prior_unseen_and_its_own_rate_once_seen_often():
    toward = np.array([0.2, 0.8])

    assert rates.pulled(np.zeros(2), toward, 10.0) == pytest.approx(toward)
    assert rates.pulled(np.array([9_000.0, 1_000.0]), toward, 10.0) == pytest.approx(
        [0.9, 0.1], abs=1e-3
    )


def test_uncensored_counts_a_cut_short_event_as_lasting_longer():
    # Four events worth 1, 2, at least 2, and 3: Kaplan-Meier leaves a quarter on 1, a quarter
    # on 2 and the rest on 3, where a plain count would put half on 2.
    values = np.array([1, 2, 2, 3])
    cut_short = np.array([False, False, True, False])

    counts = rates.uncensored(np.zeros(4, dtype=int), values, cut_short, (1, 5))

    assert counts[0] == pytest.approx([0, 1, 1, 2, 0])


def test_uncensored_equals_a_plain_count_where_nothing_was_cut_short():
    rng = np.random.default_rng(0)
    cells, values = rng.integers(0, 3, 500), rng.integers(0, 6, 500)

    counts = rates.uncensored(cells, values, np.zeros(500, dtype=bool), (3, 6))

    assert counts == pytest.approx(rates.tally(cells, values, (3, 6)))
