"""Serve must decode a pickle the way training encoded it, and fail closed when it cannot.

Target normalization: serve reproduces the training decode *decisions* from the pickle alone.
On 2026-06-24 ``centered_additive_mean10`` SkewNormal cells served ~2x over-projected because
the prediction path decided the seeding mode (``offset_mode``) from a hardcoded
``offset_meta["method"] == "eb_additive"`` string, so the newer ``mean10_additive`` strategy
seeded with the raw mean instead of the centered-residual zero. A second drift let serve pick
``denom_col`` from the gitignored, per-box ``stat_zi`` instead of the value training persisted.
``ratio_projvol`` trains a SkewNormal cell on ``y / projected-volume`` and falls back to
``MeanYr`` per-row where the projection is missing (``fillna(0)``-sentineled in
``stats/base.py``, so a missing projection shows up as ``0`` or ``NaN``).

Fail-closed serving guards in ``model/model_prob.py``: a ``dispersion_cal`` pinned at its
optimizer bound (the 2026-08 WNBA overconfident-unders vector) means the joint ``(c, s)`` fit
diverged, so the unscaled shape serves; a pickle whose strategy identity no longer validates
costs its own cell only. And a withheld cell serves the book consensus, never its model and
never nothing (owner, 2026-10-23): ``match_offers`` hands it no feature matrix and
``score_league`` routes it to ``book_fallback_prob`` even when a missed ``meditate`` prune left
the pickle on disk (two weeks of WNBA PRA, 2026-08). That stale pickle draws a warning, unless
the cell is a volume denominator, which keeps its pickle on purpose.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import io, stat_meta
from sportstradamus.model import serve
from sportstradamus.model.model_prob import serving_dispersion_cal
from sportstradamus.training.baselines import (
    TARGET_NORMALIZATION_SLUGS,
    get_target_normalization,
    resolve_denom_col,
    serve_denom_col,
    serve_offset_mode,
)
from sportstradamus.training.model_strategy import (
    MODEL_STRATEGY_MODEL_KEY,
    build_artifact_identity,
    get_strategy,
    strategy_controls,
)
from sportstradamus.training.ship_config import WITHHELD

_MP = importlib.import_module("sportstradamus.model.model_prob")

# Intended serve seeding per strategy, declared explicitly (NOT derived from the
# registry) so adding a strategy forces a human to state and verify its seeding —
# the missing-entry case is exactly how the mean10 2x bug shipped.
_EXPECTED_SERVE_OFFSET = {
    "ratio_meanyr": False,
    "ratio_projvol": False,
    "centered_additive_eb_meanyr_k10": True,
    "centered_additive_mean10": True,
}


def test_serve_decode_decisions_per_registered_strategy():
    for slug in TARGET_NORMALIZATION_SLUGS:
        assert slug in _EXPECTED_SERVE_OFFSET, (
            f"New target_normalization {slug!r} has no expected serve offset_mode — declare it "
            "here and confirm model_prob seeds it correctly. A missing entry is how "
            "centered_additive_mean10 shipped a 2x serve-decode bug."
        )
        expected = _EXPECTED_SERVE_OFFSET[slug]
        assert serve_offset_mode("SkewNormal", slug) is expected, slug
        # offset_mode is meaningless off the SkewNormal seed — never offset other dists.
        assert serve_offset_mode("ZINB", slug) is False, slug
        # Parity anchor: serve's decision must equal training's start_mode_flag rule.
        assert expected == (get_target_normalization(slug).start_mode_flag == "offset"), slug

        # Training chose MeanYr_nonzero (high zero-rate market); the serving box's runtime
        # stat_zi is stale/empty so the passed hist_gate is 0. Serve must still decode with
        # MeanYr_nonzero by reading the decision training persisted in the pickle.
        offset_meta = get_target_normalization(slug).offset_meta(
            global_mean=5.0, denom_col="MeanYr_nonzero"
        )
        denom = serve_denom_col(offset_meta, hist_gate=0.0, columns=("MeanYr", "MeanYr_nonzero"))
        assert denom == "MeanYr_nonzero", slug


def test_resolve_denom_col_legacy_pickle_falls_back_to_hist_gate():
    # Pre-persist pickle (offset_meta is None): recompute from the runtime hist_gate,
    # byte-identical to the legacy behavior.
    cols = ("MeanYr", "MeanYr_nonzero")
    assert serve_denom_col(None, hist_gate=0.30, columns=cols) == "MeanYr_nonzero"
    assert serve_denom_col(None, hist_gate=0.0, columns=cols) == "MeanYr"
    # No MeanYr_nonzero column ⇒ MeanYr even at a high gate.
    assert serve_denom_col(None, hist_gate=0.30, columns=("MeanYr",)) == "MeanYr"


class _FakeModel:
    is_hurdle = False

    def predict(self, X, pred_type):
        return pd.DataFrame({"loc": np.zeros(len(X))}, index=X.index)


class _FakeStats:
    volume_stats: set = set()


def test_build_prob_params_seeds_from_the_strategy_and_the_pickle(monkeypatch):
    """Call-site pin: ``build_prob_params`` seeds ``set_model_start_values`` with the
    offset_mode the *strategy* dictates. A revert to the old hardcoded
    ``offset_meta["method"] == "eb_additive"`` check seeds ``mean10_additive`` False — the
    regression that shipped the live 2x. ``sn_param`` is read off the pickle filedict: seeding a
    centered pickle in direct space shifts the gamma1 head, and legacy pickles persist no key
    and must seed "direct".
    """
    captured = {}
    monkeypatch.setattr(
        _MP,
        "set_model_start_values",
        lambda model, dist, X, normalized, offset_mode, sn_param: captured.update(
            offset_mode=offset_mode, sn_param=sn_param
        ),
    )

    def build(slug, filedict_extra=None):
        _MP.build_prob_params(
            {"model": _FakeModel(), **(filedict_extra or {})},
            "PTS",
            _FakeStats(),
            pd.DataFrame({"Home": [0, 1]}),
            "SkewNormal",
            False,
            slug,
            "none",
        )

    for slug, expected in [
        ("centered_additive_mean10", True),
        ("centered_additive_eb_meanyr_k10", True),
        ("ratio_meanyr", False),
    ]:
        build(slug)
        assert captured["offset_mode"] is expected, slug
    for filedict_extra, expected in [({}, "direct"), ({"sn_param": "centered"}, "centered")]:
        build("ratio_meanyr", filedict_extra)
        assert captured["sn_param"] == expected


_PROJ_MIN = "Player proj MIN mean"


def _frame() -> pd.DataFrame:
    """Feature frame with a projected-volume column and a MeanYr fallback.

    Row 3 has a ``0`` projection (the ``fillna(0)`` sentinel) and row 4 a
    ``NaN`` projection; both must fall back to ``MeanYr``.
    """
    return pd.DataFrame(
        {
            _PROJ_MIN: [30.0, 24.0, 12.0, 0.0, np.nan],
            "MeanYr": [20.0, 18.0, 10.0, 8.0, 6.0],
        }
    )


def test_projvol_forward_divides_by_projected_volume_else_meanyr():
    strat = get_target_normalization("ratio_projvol")
    X = _frame()
    y = np.array([15.0, 12.0, 6.0, 4.0, 3.0])

    out = strat.forward(y, X, global_mean=10.0, denom_col=_PROJ_MIN)

    # Rows 0-2 divide by the projection; the 0/NaN rows 3-4 fall back to MeanYr, NOT to the
    # 0.5 denom floor (which would give y/0.5 — wildly inflated rates).
    expected_denom = np.array([30.0, 24.0, 12.0, 8.0, 6.0])
    np.testing.assert_allclose(out, y / expected_denom)
    assert out[3] != pytest.approx(4.0 / 0.5)


def test_projvol_decode_is_exact_inverse_of_encode():
    strat = get_target_normalization("ratio_projvol")
    X = _frame()
    loc = np.array([12.0, 9.0, 5.0, 3.0, 2.0])
    scale = np.array([4.0, 3.0, 2.0, 1.5, 1.0])

    round_trip = strat.decode_loc(strat.encode_loc(loc, X, 10.0, _PROJ_MIN), X, 10.0, _PROJ_MIN)
    np.testing.assert_allclose(round_trip, loc)
    round_trip = strat.decode_scale(strat.encode_scale(scale, X, _PROJ_MIN), X, _PROJ_MIN)
    np.testing.assert_allclose(round_trip, scale)


def test_offset_meta_persists_denominator_for_serve_mirror():
    strat = get_target_normalization("ratio_projvol")
    meta = strat.offset_meta(10.0, _PROJ_MIN)
    assert meta["method"] == "projvol_ratio"
    assert meta["denom_col"] == _PROJ_MIN


def test_resolve_denom_col_maps_nfl_efficiency_markets():
    cols = ["Player proj carries mean", "Player proj targets mean", "Player proj attempts mean"]
    assert (
        resolve_denom_col("ratio_projvol", "NFL", "rushing-yards", cols, zero_inflated=False)
        == "Player proj carries mean"
    )
    assert (
        resolve_denom_col("ratio_projvol", "NFL", "receiving yards", cols, zero_inflated=False)
        == "Player proj targets mean"
    )
    assert (
        resolve_denom_col("ratio_projvol", "NFL", "completions", cols, zero_inflated=False)
        == "Player proj attempts mean"
    )


def test_resolve_denom_col_nba_wnba_default_to_minutes():
    cols = [_PROJ_MIN]
    assert resolve_denom_col("ratio_projvol", "NBA", "PTS", cols, zero_inflated=False) == _PROJ_MIN
    assert resolve_denom_col("ratio_projvol", "WNBA", "REB", cols, zero_inflated=False) == _PROJ_MIN


def test_resolve_denom_col_raises_on_volume_or_unmapped_market():
    # A volume market's own matrix has no projected-volume column for itself.
    with pytest.raises(ValueError, match="ratio_projvol"):
        resolve_denom_col("ratio_projvol", "NFL", "carries", ["MeanYr"], zero_inflated=False)
    # An NFL market with no volume mapping at all.
    with pytest.raises(ValueError, match="ratio_projvol"):
        resolve_denom_col("ratio_projvol", "NFL", "interceptions", ["MeanYr"], zero_inflated=False)


def test_resolve_denom_col_non_projvol_unchanged():
    # ratio_meanyr keeps the MeanYr / MeanYr_nonzero behavior.
    cols = ["MeanYr", "MeanYr_nonzero"]
    assert resolve_denom_col("ratio_meanyr", "NBA", "PTS", cols, zero_inflated=False) == "MeanYr"
    assert (
        resolve_denom_col("ratio_meanyr", "NBA", "PTS", cols, zero_inflated=True)
        == "MeanYr_nonzero"
    )
    assert (
        resolve_denom_col("ratio_meanyr", "NBA", "PTS", ["MeanYr"], zero_inflated=True) == "MeanYr"
    )


model_prob_module = importlib.import_module("sportstradamus.model.model_prob")


def test_diverged_dispersion_serves_unscaled(caplog):
    # The skew shift resets with the scale: (c, s) come from the same joint fit.
    for dispersion_cal, skew_cal in [
        (0.1, 0.4),  # hard at the fit floor
        (0.1004, -0.2),  # inside the float-wobble tolerance around the floor
        (9.99, 0.0),  # inside the tolerance around the cap
        (10.0, 1.1),  # hard at the cap
    ]:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="log"):
            result = serving_dispersion_cal(dispersion_cal, skew_cal, "WNBA_PTS")
        assert result == (1.0, 0.0), dispersion_cal
        assert "pinned at its fit bound" in caplog.text
        assert "WNBA_PTS" in caplog.text


def test_healthy_dispersion_passes_through(caplog):
    for dispersion_cal, skew_cal in [
        (0.5, 0.3),  # ordinary joint fit
        (1.0, 0.5),  # skew-only cell: c neutral, s live
        (0.1006, 0.0),  # just above the floor tolerance
        (9.94, 0.0),  # just below the cap tolerance
    ]:
        with caplog.at_level(logging.WARNING, logger="log"):
            result = serving_dispersion_cal(dispersion_cal, skew_cal, "WNBA_PTS")
        assert result == (dispersion_cal, skew_cal)
    assert "pinned at its fit bound" not in caplog.text


def test_stale_strategy_identity_skips_the_cell_not_the_slate(monkeypatch, tmp_path, caplog):
    spec = get_strategy("SkewNormal")
    identity = build_artifact_identity(
        spec.slug,
        "WNBA",
        "PRA",
        strategy_controls(spec)[0],
        matrix_hash="matrix-sha",
    )
    pickle_path = tmp_path / "WNBA_PRA.mdl"
    with open(pickle_path, "wb") as outfile:
        pickle.dump(
            {
                "cv": 1.0,
                "weight": 0.5,
                "step": 0.5,
                "distribution": "SkewNormal",
                "model_version": "test",
                MODEL_STRATEGY_MODEL_KEY: dataclasses.asdict(identity)
                | {"signature": "rotated-away"},
            },
            outfile,
            -1,
        )
    monkeypatch.setattr(model_prob_module, "model_pickle_path", lambda league, market: pickle_path)

    with caplog.at_level(logging.WARNING, logger="log"):
        served = model_prob_module.model_prob(
            [{"Player": "Test Player", "Date": "2026-08-15"}],
            "WNBA",
            "PRA",
            "Underdog",
            None,
            pd.DataFrame(),
        )
    assert served == []
    assert "not served" in caplog.text
    assert "WNBA_PRA" in caplog.text


_DAY = "2026-10-23"
_BOOK_ROW = {"Player": "A", "Model Weight": 0.0}
_MODEL_ROW = {"Player": "A", "Model Weight": 0.6}


@pytest.fixture
def scorers(monkeypatch, tmp_path):
    """Models load from ``tmp_path``; each scorer ``score_league`` reaches is logged in order."""
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(io, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(serve, "archive", SimpleNamespace(add_dfs=lambda *batch: None))
    monkeypatch.setattr(serve.odds_budget, "season_opener", lambda league: None)
    reached = []

    def book_fallback_prob(offers, league, market, platform, stat_data, day):
        reached.append(("book", market))
        return [_BOOK_ROW]

    def model_prob(offers, league, market, platform, stat_data, player_stats):
        reached.append(("model", market))
        return [_MODEL_ROW]

    monkeypatch.setattr(serve, "book_fallback_prob", book_fallback_prob)
    monkeypatch.setattr(serve, "model_prob", model_prob)
    return reached


class _Stats:
    """The ``Stats`` surface ``match_offers`` reads, logging every feature build."""

    def __init__(self):
        self.gamelog = pd.DataFrame(columns=["PRA", "MIN"])
        self.built = []

    def get_depth(self, offers, day):
        pass

    def get_volume_stats(self, offers, day):
        pass

    def get_stats(self, market, offers, day):
        self.built.append(market)
        return pd.DataFrame({"MeanYr": [25.0]}, index=["A"])


def _write_pickle(tmp_path, market):
    with open(tmp_path / "models" / f"WNBA_{market}.mdl", "wb") as outfile:
        pickle.dump({"expected_columns": ["MeanYr"]}, outfile)


def _score(market, stats):
    offers = [{"Player": "A", "Market": market, "Line": 20.5, "Date": _DAY}]
    pbar = SimpleNamespace(update=lambda n: None)
    return serve.score_league("WNBA", {market: offers}, {"WNBA": stats}, "Underdog", pbar)


def test_a_withheld_cell_serves_the_book(monkeypatch, tmp_path, scorers, caplog):
    for market, pickled, warned in [
        ("PRA", True, True),  # a missed meditate prune left the model on disk
        ("PRA", False, False),  # pruned, as meditate does
        ("MIN", True, False),  # a volume denominator keeps its pickle on purpose
    ]:
        monkeypatch.setitem(stat_meta["WNBA"][market], "shipped", WITHHELD)
        pickle_path = tmp_path / "models" / f"WNBA_{market}.mdl"
        pickle_path.unlink(missing_ok=True)
        if pickled:
            _write_pickle(tmp_path, market)
        stats = _Stats()
        scorers.clear()
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="log"):
            served = _score(market, stats)

        assert served == [_BOOK_ROW]
        assert scorers == [("book", market)]
        assert stats.built == []
        warning = f"WNBA_{market} withheld but pickle on disk — serving the book consensus"
        assert (warning in caplog.text) is warned, (market, pickled)


def test_a_shipped_cell_with_a_pickle_serves_its_model(monkeypatch, tmp_path, scorers):
    monkeypatch.setitem(stat_meta["WNBA"]["PRA"], "shipped", "devel")
    _write_pickle(tmp_path, "PRA")
    stats = _Stats()

    assert _score("PRA", stats) == [_MODEL_ROW]
    assert scorers == [("model", "PRA")]
    assert stats.built == ["PRA"]


def test_a_shipped_cell_with_no_pickle_serves_the_book_and_says_so(
    monkeypatch, tmp_path, scorers, caplog
):
    monkeypatch.setitem(stat_meta["WNBA"]["PRA"], "shipped", "devel")
    (tmp_path / "models" / "WNBA_PRA.mdl").unlink(missing_ok=True)

    with caplog.at_level(logging.WARNING, logger="log"):
        served = _score("PRA", _Stats())

    assert served == [_BOOK_ROW]
    assert "WNBA_PRA is shipped but has no model file — serving the book consensus" in caplog.text


def test_a_cell_stat_meta_does_not_name_serves_the_book(monkeypatch, tmp_path, scorers, caplog):
    """Serving is default-deny: a model file alone, with no cell promoting it, is not served."""
    monkeypatch.delitem(stat_meta["WNBA"], "PRA")
    _write_pickle(tmp_path, "PRA")
    stats = _Stats()

    with caplog.at_level(logging.WARNING, logger="log"):
        served = _score("PRA", stats)

    assert served == [_BOOK_ROW]
    assert scorers == [("book", "PRA")]
    assert stats.built == []
    assert "WNBA_PRA not in stat_meta but pickle on disk" in caplog.text


def test_a_warning_from_the_feature_build_reaches_the_run(monkeypatch, tmp_path, scorers):
    """``match_offers`` ignored every warning raised under it, so none ever reached a log."""
    monkeypatch.setitem(stat_meta["WNBA"]["PRA"], "shipped", "devel")
    _write_pickle(tmp_path, "PRA")
    stats = _Stats()
    build = stats.get_stats

    def get_stats(market, offers, day):
        warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=2)
        return build(market, offers, day)

    stats.get_stats = get_stats

    with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        assert _score("PRA", stats) == [_MODEL_ROW]
