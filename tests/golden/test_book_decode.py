"""The book read: encode/decode round trip, the per-cell book shape, the book pull and the EV guard.

`get_ev` encodes a bookmaker (line, under-prob) to a mean stored in the archive; `get_odds`
decodes a mean back to a probability on the model path's book leg. Encode and decode must be
inverses, and the zero-inflation gate must be applied symmetrically, or a book-only leg shows a
fake edge that buries the genuinely-modeled markets. ``fit_book_shape`` fits a cell's
conditional book shape and ``book_skewnormal_shape`` / ``book_count_dispersion`` read it back;
an unfitted cell keeps the constant-CV convention. ``apply_book_pull`` serves
``pull·p_book + (1 - pull)·p_over`` on authentic rows, in serving and in training.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import skewnorm

from sportstradamus.helpers import apply_book_pull, apply_temperature, config, stat_dist
from sportstradamus.helpers.distributions import (
    get_ev,
    get_odds,
    skewnormal_loc_from_mean,
    skewnormal_params_from_moments,
)
from sportstradamus.helpers.training_quotes import (
    AUTHENTIC,
    DERIVED,
    PICKEM,
    ArchivedBookQuote,
)
from sportstradamus.model.model_prob import _BOOK_EV_MODEL_SD_CAP, _blend_with_book
from sportstradamus.model.offer_records import book_over_prob
from sportstradamus.stats import base as base_mod
from sportstradamus.training import calibration_chain, model_pickle
from sportstradamus.training import config as tcfg
from sportstradamus.training.calibration import fit_book_shape
from sportstradamus.training.model_strategy import BASE_STRUCTURAL_STRATEGY
from tests.golden.test_model_version_attribution import _minimal_filedict_kwargs

# First three SkewNormal cells in the live config: discovered rather than named so a
# strategy sweep that reships a cell under a new family retargets these pins instead
# of rotting them (the deliberately-named ZINB cells below document the opposite call).
_SN_CELLS = [
    (lg, mkt)
    for lg in sorted(stat_dist)
    for mkt in sorted(stat_dist[lg])
    if stat_dist[lg][mkt] == "SkewNormal"
][:3]


def _cell_params(league, market):
    """A cell's ``(dist, cv, gate, step)`` as the book-only decode reads them from config."""
    dist = stat_dist[league][market]
    step = 1.0 if dist in ("NegBin", "ZINB", "Poisson", "DPO") else 0.5
    return dist, config.stat_cv[league].get(market, 1), config.book_gate(league, market, dist), step


def _decode(line, ev, dist, cv, gate):
    step = 1.0 if dist in ("NegBin", "ZINB", "Poisson") else 0.5
    sigma = ev * cv if dist in ("SkewNormal", "Normal") else None
    return get_odds(line, ev, dist, cv=cv, step=step, gate=gate, sigma=sigma)


# (line, cv, dist, gate) chosen so the implied mean stays inside the plausibility
# cap (SN_MAX_MEAN_FACTOR * line) — the regime where the round trip must be exact.
_ROUND_TRIP_CASES = [
    (16.5, 0.544, "SkewNormal", None),
    (8.5, 0.3, "Normal", None),
    (6.5, 0.55, "SkewNormal", None),
    (3.5, 0.555, "SkewNormal", None),
    (24.5, 0.5, "SkewNormal", None),
    (7.5, 0.5, "NegBin", None),
    (10.5, 0.8, "Gamma", None),
    (7.5, 0.5, "ZINB", 0.15),
    (10.5, 0.8, "ZAGamma", 0.2),
]


def test_get_ev_inverts_get_odds():
    """`get_ev` is the numerical inverse of `get_odds` within the plausibility cap."""
    failures = []
    for line, cv, dist, gate in _ROUND_TRIP_CASES:
        for under in (0.3, 0.5, 0.7):
            ev = get_ev(line, under, cv, dist=dist, gate=gate)
            decoded = _decode(line, ev, dist, cv, gate)
            if decoded != pytest.approx(under, abs=5e-3):
                failures.append((line, cv, dist, gate, under, decoded))
    assert failures == []


def test_skewnormal_even_money_book_is_neutral():
    """An even-money SkewNormal book price decodes to ~0.5.

    The archive encodes SkewNormal book EV without a gate (`add_dfs` /
    `moneylines` gate ZINB/ZAGamma only), so the book-fallback decode must not
    apply one either; otherwise the gate mass inflates P(under).
    """
    for (league, market), line in zip(_SN_CELLS, (6.5, 16.5, 3.5), strict=False):
        dist, cv, decode_gate, step = _cell_params(league, market)
        assert dist == "SkewNormal"
        assert not decode_gate
        ev = get_ev(line, 0.5, cv, dist=dist, gate=None)
        p_under = get_odds(line, ev, dist, cv=cv, step=step, sigma=ev * cv, gate=decode_gate)
        assert p_under == pytest.approx(0.5, abs=0.02), (league, market)


def test_zinb_even_money_book_not_overconfident():
    """A high-zero-rate ZINB count at a 0.5 line must not manufacture a wildly
    overconfident Under from the round trip.

    The structural zero rate floors P(under) near the gate so it cannot reach
    exactly 0.5, but it must be far below the ~0.82 the broken round trip
    produced (`get_ev` returned the bare line, `get_odds` re-added the full gate).

    The cells are named rather than discovered, so a sweep that flips one to
    another count family (NBA FTM → NegBin, WNBA FG3M → DPO both did) fails the
    `dist` assertion below. Repoint at a ZINB cell whose zero rate is near 0.45:
    a correct round trip returns ~`max(0.5, zero_rate)`, so above ~0.6 the floor
    alone clears 0.65 and the bar stops testing the double-gate it was written for.
    """
    for league, market in (("WNBA", "FTM"), ("NBA", "OREB")):
        dist, cv, gate, step = _cell_params(league, market)
        assert dist == "ZINB", (league, market)
        ev = get_ev(0.5, 0.5, cv, dist=dist, gate=gate)
        assert get_odds(0.5, ev, dist, cv=cv, step=step, gate=gate) < 0.65, (league, market)


def test_dpo_even_money_book_not_overconfident():
    """An even-money DPO book price must round-trip back to ~0.5.

    WNBA FG3M left the named-ZINB guard above when 47805e38 reshipped it as
    DPO, dropping the cell's round-trip coverage; this pin restores it under
    the new family. DPO is ungated (`book_gate` covers ZINB/ZAGamma only), so
    unlike the ZINB floor there is no structural-zero mass and the decode must
    land on 0.5 itself. Named, not discovered: if the cell is ever re-familied
    again, the `dist` assertion fails loudly and this guard moves with it.
    """
    dist, cv, gate, step = _cell_params("WNBA", "FG3M")
    assert dist == "DPO"
    assert not gate
    for line in (1.5, 2.5):
        ev = get_ev(line, 0.5, cv, dist=dist, gate=gate)
        assert get_odds(line, ev, dist, cv=cv, step=step, gate=gate) == pytest.approx(0.5, abs=0.02)


def test_gamma_even_money_inflates_line_so_normal_pin_matters():
    """Why game lines must pin ``"Normal"``, not ride ``get_ev``'s default.

    A 2026-03 flip of the default to ``"Gamma"`` silently inflated every archived
    NBA total: Gamma at cv=1 is exponential, whose mean is ``median / ln(2) ≈
    1.4427 × median``. This asserts the regression family really does diverge from
    the line at an even-money price (so the Normal pin is load-bearing, not
    cosmetic), while ``"Normal"`` stays on the line.
    """
    for line in (229.5, 44.5, 8.5):
        gamma_ev = get_ev(line, 0.5, 1.0, dist="Gamma")
        assert gamma_ev == pytest.approx(line / math.log(2), rel=0.05)
        assert gamma_ev > line * 1.4
        assert get_ev(line, 0.5, 1.0, dist="Normal") == pytest.approx(line, abs=0.6)


def test_a_fixed_book_shape_round_trips_through_get_odds():
    """Invert and decode share one shape: SkewNormal's sigma, DPO's phi, NegBin's r."""
    ev = get_ev(2.5, 0.62, dist="SkewNormal", sigma=1.4, skew_alpha=-0.4)
    assert get_odds(2.5, ev, "SkewNormal", sigma=1.4, skew_alpha=-0.4) == pytest.approx(
        0.62, abs=1e-7
    )

    ev = get_ev(2.5, 0.62, 0.5, dist="DPO", phi=0.85)
    assert get_odds(2.5, ev, "DPO", cv=0.5, step=1, phi=0.85) == pytest.approx(0.62, abs=1e-6)
    # The passthrough must actually bind — the cv convention implies a different mean.
    assert get_ev(2.5, 0.62, 0.5, dist="DPO") != pytest.approx(ev, rel=1e-3)

    ev = get_ev(4.5, 0.52, 0.53, dist="NegBin", r=14.4)
    assert get_odds(4.5, ev, "NegBin", cv=0.53, step=1, r=14.4) == pytest.approx(0.52, abs=1e-6)
    assert get_ev(4.5, 0.52, 0.53, dist="NegBin") != pytest.approx(ev, rel=1e-3)


def _synth_results(lines, a, b, skew_c, skew_d, n_per_bin, rng):
    """Draw SkewNormal outcomes whose conditional moments follow the planted curves.

    Each line bin draws ``n_per_bin`` samples with mean = line, variance = a·line^b, and
    skewness = skew_c + skew_d·line, so binning the result by line recovers the curves.
    """
    out_lines, out_results = [], []
    for line in lines:
        sigma, alpha = skewnormal_params_from_moments(a * line**b, skew_c + skew_d * line)
        loc = skewnormal_loc_from_mean(line, sigma, alpha)
        draws = skewnorm.rvs(
            float(alpha), loc=float(loc), scale=float(sigma), size=n_per_bin, random_state=rng
        )
        out_results.append(draws)
        out_lines.append(np.full(n_per_bin, line))
    return np.concatenate(out_results), np.concatenate(out_lines)


def test_fit_book_shape_recovers_planted_coeffs():
    a, b, skew_c, skew_d = 1.3, 1.1, 0.9, -0.18
    lines = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5])
    results, line_col = _synth_results(
        lines, a, b, skew_c, skew_d, 6000, np.random.default_rng(12345)
    )

    fit = fit_book_shape("NBA", "AST", results, line_col)

    assert fit["n_bins"] == len(lines)
    assert fit["a"] == pytest.approx(a, rel=0.10)
    assert fit["b"] == pytest.approx(b, abs=0.08)
    assert fit["skew_c"] == pytest.approx(skew_c, abs=0.12)
    assert fit["skew_d"] == pytest.approx(skew_d, abs=0.06)


def test_fit_book_shape_quantile_bins_fit_a_cell_that_quotes_one_line():
    """Deciles of the book's implied mean fit a cell whose single line cannot.

    An unquoted count cell has no rows to take quantiles of, and must not raise.
    """
    a, b = 1.4, 1.0
    means = np.array([0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0])
    rng = np.random.default_rng(20260830)
    out_ev, out_results = [], []
    for mu in means:
        r = mu**2 / (a * mu**b - mu)
        out_results.append(rng.negative_binomial(r, r / (r + mu), 4000).astype(float))
        out_ev.append(np.full(4000, mu))
    results, ev = np.concatenate(out_results), np.concatenate(out_ev)

    # Every row is quoted at 0.5, so line-binning yields one bin — below the bin floor.
    assert fit_book_shape("MLB", "hits", results, np.full(results.size, 0.5)) is None

    fit = fit_book_shape("MLB", "hits", results, ev, quantile_bins=10)

    assert fit["n_bins"] == 10
    assert fit["a"] == pytest.approx(a, rel=0.10)
    assert fit["b"] == pytest.approx(b, abs=0.08)
    empty = np.array([], dtype=float)
    assert fit_book_shape("WNBA", "DREB", empty, empty, quantile_bins=10) is None


def test_save_book_shape_config_round_trips_and_preserves(tmp_path, monkeypatch):
    """One field at a time, so a writer updating ``book_shape`` never clobbers ``cv``/``zi``."""
    coeffs = {"a": 1.3, "b": 1.1, "skew_c": 0.6, "skew_d": -0.1, "n_bins": 9}
    cal_path = tmp_path / "stat_calibration.json"
    cal_path.write_text(json.dumps({"WNBA": {"AST": {"cv": 0.5, "std": 1.0, "zi": 0.1}}}))
    monkeypatch.setattr(tcfg, "_STAT_CAL_PATH", cal_path)

    tcfg.save_book_shape_config({"WNBA": {"AST": coeffs}})

    cell = json.loads(cal_path.read_text())["WNBA"]["AST"]
    assert cell["book_shape"] == coeffs
    assert cell["cv"] == 0.5
    assert cell["zi"] == 0.1


def test_book_skewnormal_shape_fitted_moments_round_trip(monkeypatch):
    coeffs = {"a": 1.3, "b": 1.1, "skew_c": 0.9, "skew_d": -0.18, "n_bins": 9}
    monkeypatch.setitem(config.stat_meta, "TESTLG", {"TESTMK": {"cv": 0.5, "book_shape": coeffs}})
    mean = 4.0

    sigma, alpha = config.book_skewnormal_shape("TESTLG", "TESTMK", mean)

    loc = float(skewnormal_loc_from_mean(mean, sigma, alpha))
    m, v, s = skewnorm.stats(float(alpha), loc=loc, scale=float(sigma), moments="mvs")
    assert float(m) == pytest.approx(mean, abs=1e-6)
    assert float(v) == pytest.approx(coeffs["a"] * mean ** coeffs["b"], abs=2e-3)
    assert float(s) == pytest.approx(coeffs["skew_c"] + coeffs["skew_d"] * mean, abs=2e-3)


def test_book_skewnormal_shape_clamps_infeasible_skew(monkeypatch):
    # A steep negative skew_d drives the linear skew far past the SkewNormal lower bound at
    # high mean (the DREB -1.55 extrapolation); the eval must stay finite and in-band.
    coeffs = {"a": 1.0, "b": 0.5, "skew_c": 0.8, "skew_d": -0.5, "n_bins": 5}
    monkeypatch.setitem(config.stat_meta, "TESTLG", {"TESTMK": {"cv": 0.5, "book_shape": coeffs}})
    mean = 6.0  # raw skew = 0.8 - 0.5*6 = -2.2, far below the -0.9953 bound

    sigma, alpha = config.book_skewnormal_shape("TESTLG", "TESTMK", mean)

    assert np.isfinite(float(alpha))
    loc = float(skewnormal_loc_from_mean(mean, sigma, alpha))
    _, v, s = skewnorm.stats(float(alpha), loc=loc, scale=float(sigma), moments="mvs")
    assert float(v) == pytest.approx(coeffs["a"] * mean ** coeffs["b"], abs=2e-3)
    assert -0.9953 < float(s) < 0.0


def _count_cell(monkeypatch, dist, coeffs):
    monkeypatch.setitem(config.stat_dist, "TESTLG", {"TESTMK": dist})
    monkeypatch.setitem(config.stat_meta, "TESTLG", {"TESTMK": {"cv": 0.5, "book_shape": coeffs}})


def _count_coeffs(a):
    return {"a": a, "b": 1.0, "skew_c": 0.0, "skew_d": 0.0, "n_bins": 10}


def test_book_count_dispersion_returns_the_fitted_negbin_r(monkeypatch):
    """NBA REB recovers a mean 19.4% high on the convention and 0.0% high on the fit."""
    _count_cell(monkeypatch, "NegBin", _count_coeffs(1.5))
    mean, cv = 2.0, 0.5

    phi, r = config.book_count_dispersion("TESTLG", "TESTMK", mean, cv)

    # Fitted var = 3.0 sits between Poisson (2.0) and the convention's 2*(1+0.5*2) = 4.0,
    # so r = mean^2 / (var - mean) = 4, double the convention's r = 1/cv = 2.
    assert phi is None
    assert float(r) == pytest.approx(mean**2 / (3.0 - mean), rel=1e-9)
    assert float(r) > 1.0 / cv


def test_book_count_dispersion_keeps_the_convention_where_the_fit_cannot_serve(monkeypatch):
    """Unfitted, a family with no count dispersion, below Poisson variance, or a raised variance.

    ``var <= mean`` has no NegBin representation — r would be infinite. Every contaminant in
    the estimator inflates variance, so only cuts are trusted.
    """
    _count_cell(monkeypatch, "DPO", None)
    assert config.book_count_dispersion("TESTLG", "TESTMK", 1.5, 0.5) == (None, None)

    _count_cell(monkeypatch, "Gamma", _count_coeffs(0.9))
    assert config.book_count_dispersion("TESTLG", "TESTMK", 1.5, 0.5) == (None, None)

    _count_cell(monkeypatch, "NegBin", _count_coeffs(0.4))
    assert float(config.book_count_dispersion("TESTLG", "TESTMK", 2.0, 0.5)[1]) == pytest.approx(
        2.0, rel=1e-9
    )

    # Fitted var = 1.5 exceeds the convention's 0.5*(1+0.25) = 0.625 — keep the convention.
    _count_cell(monkeypatch, "DPO", _count_coeffs(3.0))
    phi, _ = config.book_count_dispersion("TESTLG", "TESTMK", 0.5, 0.5)
    assert float(phi) == pytest.approx(1.0 / 1.25, rel=1e-9)
    _count_cell(monkeypatch, "NegBin", _count_coeffs(3.0))
    _, r = config.book_count_dispersion("TESTLG", "TESTMK", 0.5, 0.5)
    assert float(r) == pytest.approx(0.25 / (0.625 - 0.5), rel=1e-9)


_OVER_SHAPE = {"a": 1.3, "b": 1.1, "skew_c": 0.6, "skew_d": -0.1, "n_bins": 9}


def test_book_over_prob_reads_the_cells_shape_at_the_book_mean(monkeypatch):
    """Unfitted it is the legacy symmetric read; fitted it reads the shape at the book mean."""
    league, market = "WNBA", "AST"
    cv = config.stat_cv[league][market]
    # Force the unfitted precondition rather than assume it: book_shape is read from the
    # gitignored, meditate-recomputed stat_calibration.json.
    monkeypatch.setitem(config.stat_meta[league][market], "book_shape", None)
    df = pd.DataFrame({"Line": [2.5, 1.5], "Market Projection": [2.2, 1.1]})

    got = book_over_prob(df, "SkewNormal", cv, 0.5, None, league, market)

    expected = [
        1 - get_odds(ln, mp, "SkewNormal", cv=cv, step=0.5, sigma=mp * cv, skew_alpha=0, gate=None)
        for ln, mp in zip(df["Line"], df["Market Projection"], strict=True)
    ]
    assert list(got) == pytest.approx(expected, abs=1e-12)

    monkeypatch.setitem(config.stat_meta[league][market], "book_shape", _OVER_SHAPE)
    got = book_over_prob(df.iloc[:1].copy(), "SkewNormal", cv, 0.5, None, league, market)

    sigma, skew = config.book_skewnormal_shape(league, market, 2.2)
    expected = 1 - get_odds(
        2.5, 2.2, "SkewNormal", cv=cv, step=0.5, sigma=float(sigma), skew_alpha=float(skew)
    )
    assert float(got.iloc[0]) == pytest.approx(expected, abs=1e-12)


def _sn_blend_df():
    return pd.DataFrame(
        {
            "Projection": [2.2, 5.0],
            "Market Projection": [2.0, 4.5],
            "Line": [2.5, 4.5],
            "Model Sigma": [1.3, 2.1],
            "Model Skew": [0.4, -0.2],
        }
    )


def test_blend_with_book_collapses_to_cv(monkeypatch):
    """The WS2 settling experiment found the shaped book loses the served blend OOS.

    So ``_blend_with_book`` keeps the symmetric book leg: its output must be independent of a
    fitted book_shape, even though the book-only ``book_over_prob`` path does read the shape.
    """
    league, market = "WNBA", "AST"
    cv = config.stat_cv[league][market]

    df0 = _sn_blend_df()
    base0 = _blend_with_book(df0, "SkewNormal", 0.6, cv, 0.0, league, market)

    monkeypatch.setitem(config.stat_meta[league][market], "book_shape", _OVER_SHAPE)
    df1 = _sn_blend_df()
    base1 = _blend_with_book(df1, "SkewNormal", 0.6, cv, 0.0, league, market)

    assert list(base0) == pytest.approx(list(base1), abs=1e-12)
    assert list(df0["Model Sigma"]) == pytest.approx(list(df1["Model Sigma"]), abs=1e-12)
    assert list(df0["Model Skew"]) == pytest.approx(list(df1["Model Skew"]), abs=1e-12)


def test_skewnormal_model_gate_does_not_contaminate_book_endpoint():
    book = np.array([8.0, 15.0])
    frame = pd.DataFrame(
        {
            "Projection": [11.0, 18.0],
            "Market Projection": book,
            "Line": [8.5, 15.5],
            "Model Sigma": [4.0, 7.0],
            "Model Skew": [1.0, 1.0],
            "Model Gate": [0.2, 0.3],
        }
    )
    base = _blend_with_book(
        frame,
        "SkewNormal",
        model_weight=0.0,
        cv=0.5,
        hist_gate=0.25,
        league="NFL",
        market="receiving yards",
    )

    np.testing.assert_allclose(base, book)
    np.testing.assert_allclose(frame["Projection"], book)
    np.testing.assert_allclose(frame["Model Gate"], 0.0)


def test_sanitize_only_clamps_runaway_rows():
    """A blown book mean shrinks toward ``model_ev + K*SD``, not the line; the rest pass through.

    The 2026-06-05 FG3M slate: ``get_ev`` had written ~7800 to the ``odds`` table.
    """
    books = np.array([7802.0, 3.0, 0.4, 4.0])
    frame = pd.DataFrame(
        {
            "Projection": [2.7, 1.4, 0.45, 0.3],
            "Market Projection": books,
            "Line": [2.5, 1.5, 0.5, 0.3],
            "Model Sigma": [1.7, 1.2, 0.7, 0.5],
            "Model Skew": 0.0,
        }
    )
    # At model weight 0 the pool returns the book mean it was handed, so the guard shows alone.
    out = _blend_with_book(frame, "SkewNormal", 0.0, 0.5, 0.0, "NBA", "FG3M")
    assert out[0] == pytest.approx(2.7 + _BOOK_EV_MODEL_SD_CAP * 1.7)
    np.testing.assert_allclose(out[1:], books[1:], rtol=1e-12)


def test_corrupt_book_ev_does_not_inflate_blend():
    # The exact failure shape: archive book EV in the thousands. The blended
    # Model EV must stay in the threes-prop support, not the 7x inflation
    # (Champagnie 2.7 -> 7.45) the unguarded pool produced live.
    offer_df = pd.DataFrame(
        {
            "Projection": [2.70, 1.40, 0.90],
            "Market Projection": [7802.0, 7802.0, 4268.0],
            "Line": [2.5, 1.5, 0.5],
            "Model R": [30.0, 30.0, 30.0],
            "Model Gate": [0.10, 0.20, 0.30],
        }
    )
    _blend_with_book(
        offer_df, "ZINB", model_weight=0.85, cv=0.566, hist_gate=0.337, league="NBA", market="FG3M"
    )
    blended = offer_df["Projection"].to_numpy()
    assert np.isfinite(blended).all()
    assert (blended < 4.0).all(), f"corrupt book still inflated the blend: {blended}"


def test_apply_book_pull_keeps_both_ends_exact(monkeypatch):
    """The convex form returns the model at pull 0 and the book at pull 1, bit for bit.

    A row without a book price keeps the model's; ``config.book_pull`` reads a cell's committed
    knob, None where the cell has none.
    """
    p_over = np.array([0.37, 0.5, 1e-9, 1 - 1e-9, 0.81])
    p_book = np.array([0.55, 0.5, 0.9, 0.3, np.nan])
    has_book = np.isfinite(p_book)

    assert np.array_equal(apply_book_pull(p_over, p_book, 0.0), p_over)
    full = apply_book_pull(p_over, p_book, 1.0)
    assert np.array_equal(full[has_book], p_book[has_book])
    assert np.array_equal(full[~has_book], p_over[~has_book])
    half = apply_book_pull(pd.Series(p_over), pd.Series(p_book), 0.5)
    assert isinstance(half, np.ndarray)
    np.testing.assert_allclose(half[has_book], ((p_over + p_book) / 2)[has_book])

    monkeypatch.setitem(
        config.stat_meta, "NBA", {"PRA": {"book_pull": 0.6}, "PTS": {"book_pull": None}}
    )
    assert config.book_pull("NBA", "PRA") == 0.6
    assert config.book_pull("NBA", "PTS") is None
    assert config.book_pull("NBA", "REB") is None


# The model's over-probability before temperature and the book's, with each row's quote class.
_RAW_OVER = np.array([0.62, 0.41, 0.55, 0.30])
_BOOK_OVER = np.array([0.48, 0.52, 0.50, 0.35])
_QUOTES = pd.Series([AUTHENTIC, PICKEM, AUTHENTIC, DERIVED])
_AUTHENTIC = _QUOTES.eq(AUTHENTIC).to_numpy()
_TEMPERATURE = 1.3
_PULL = 0.4
_UNPULLED = apply_temperature(_RAW_OVER, _TEMPERATURE)


def calibrate_and_serve(monkeypatch, fused, splits, *, dist, posthoc_slug="none", book_pull=None):
    """Training's ``step_calibrate_and_serve`` from the fused pool on.

    The model's own stages are stubbed: the decode, the pool (``fused`` stands in for its
    output), the dispersion fit, and the line probabilities with their temperature. The
    mean-stage corrector, the post-hoc and the book pull run for real.
    """
    stubs = {
        "step_decode_predictions": {},
        "step_fuse_predictions": fused,
        "step_calibrate_dispersion": {},
        "step_compute_test_probabilities": np.column_stack((1 - _RAW_OVER, _RAW_OVER)),
        "step_calibrate_temperature": (_TEMPERATURE, None, None, None),
        "build_y_proba_raw": None,
    }
    for name, value in stubs.items():
        monkeypatch.setattr(calibration_chain, name, lambda *args, value=value, **kwargs: value)
    return calibration_chain.step_calibrate_and_serve(
        {
            "X_test": pd.DataFrame(index=range(_RAW_OVER.size)),
            "X_validation": None,
            "B_test": None,
            **splits,
        },
        {"prob_params": None, "prob_params_validation": None},
        {"target_normalization": "none", "global_mean": 0.0, "denom_col": "MeanYr"},
        dist=dist,
        cv=1.0,
        hist_gate=0.0,
        shape_ceiling=None,
        step=1.0,
        blending="nll",
        count_dispersion_objective="crps",
        posthoc_slug=posthoc_slug,
        structural_strategy=BASE_STRUCTURAL_STRATEGY,
        experiment_context=None,
        mean_anchor=None,
        book_pull=book_pull,
    )


def _served_over(monkeypatch, book_pull):
    """Training's dump ``P``: the stages before the pull stubbed, the pull itself real."""
    splits = {"B_test": pd.DataFrame({"Odds": _BOOK_OVER}), "quote_authenticity_test": _QUOTES}
    served = calibrate_and_serve(monkeypatch, {}, splits, dist="SkewNormal", book_pull=book_pull)
    return served["y_proba_filt"][:, 1]


def test_training_pulls_only_authentic_rows_toward_the_book(monkeypatch):
    served = _served_over(monkeypatch, _PULL)
    expected = _PULL * _BOOK_OVER + (1 - _PULL) * _UNPULLED
    np.testing.assert_allclose(served[_AUTHENTIC], expected[_AUTHENTIC])
    assert np.array_equal(served[~_AUTHENTIC], _UNPULLED[~_AUTHENTIC])
    assert np.array_equal(_served_over(monkeypatch, None), _UNPULLED)


def test_the_pickle_carries_the_pull_as_a_float_only_when_set():
    kwargs = _minimal_filedict_kwargs()
    assert "book_pull" not in model_pickle.build_filedict(**kwargs)
    pulled = model_pickle.build_filedict(**kwargs, book_pull=1)["book_pull"]
    assert isinstance(pulled, float)
    assert pulled == 1


class _FakeArchive:
    def __init__(self, ev, line, under):
        self._ev, self._line, self._under = ev, line, under

    def get_training_quote_inputs(self, _league, _market, _date, entities, **kwargs):
        rows = [ArchivedBookQuote("book", self._ev, self._under, self._line, None)]
        return dict.fromkeys(entities, (rows, self._line))


class _Stub:
    league = "WNBA"

    def check_combo_markets(self, *a, **k):
        return np.nan

    resolve_player_market_odds = base_mod.Stats.resolve_player_market_odds


def test_training_book_feature_reads_the_stored_under_prob_else_get_odds(monkeypatch):
    """A real consensus under_prob feeds ``1 - p_under``; with none, the symmetric get_odds."""
    stats = pd.DataFrame({"Avg10": [2.0]}, index=["P"])

    monkeypatch.setattr(base_mod, "archive", _FakeArchive(2.4, 1.5, 0.55))
    quote = _Stub().resolve_player_market_odds(stats, "AST", "2026-05-08", None).iloc[0]
    assert quote["Odds"] == pytest.approx(1 - 0.55)
    assert quote["QuoteAuthenticity"] == "authentic"

    monkeypatch.setattr(base_mod, "archive", _FakeArchive(2.4, 1.5, np.nan))
    quote = _Stub().resolve_player_market_odds(stats, "AST", "2026-05-08", None).iloc[0]
    cv = config.stat_cv["WNBA"].get("AST", 1)
    dist = config.stat_dist.get("WNBA", {}).get("AST", "Gamma")
    assert quote["Odds"] == pytest.approx(1 - get_odds(1.5, 2.4, dist, cv=cv))
    assert quote["QuoteAuthenticity"] == "derived"
    assert quote["Odds_synthetic"]
