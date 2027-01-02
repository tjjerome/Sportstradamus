"""Unit tests for ``training.scorecard`` — the offline ship-gate harness.

Exercises the numeric path (compression ratio, scorecard, the six offline ship gates,
and their outcome-label oracle), one representative per gate family, on synthetic
test-set frames so no trained model, network, or plotting backend is required.
"""

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.helpers.bootstrap import (
    GATE_SEED,
    bootstrap_mean_ci,
    bootstrap_mean_ci_clustered,
)
from sportstradamus.helpers.distributions import dp_cdf_pmf, dp_ppf
from sportstradamus.training import gate_mean, posthoc, scorecard_live
from sportstradamus.training.gate_mean import (
    GATE6_FIRE_ON,
    gate23_segment_match,
    segment_masks,
)
from sportstradamus.training.gate_probability import (
    calibration_inputs,
    gate1_brier_ci,
    gate5_ece_debiased,
    gate5_ece_equal_mass,
    priced_brier_inputs,
)
from sportstradamus.training.gate_rows import compute_gates, gate_row, write_gate_scorecard
from sportstradamus.training.gate_shape import (
    dispersion_diagnostics,
    gate4_iqr_spread,
    gate4_pit_ks_threshold,
    randomized_pit_draws,
    randomized_pit_ks,
)
from sportstradamus.training.gate_thresholds import (
    GATE1_CI_HI_MAX,
    GATE1_NONINF_MARGIN,
    GATE2_STAR_Z_MAX,
    GATE3_BENCH_Z_MAX,
    GATE5_ECE_MAX,
    GATE6_MARGIN,
    apply_thresholds,
    recent_form_fired,
)
from sportstradamus.training.model_strategy import (
    artifact_identity_columns,
    build_artifact_identity,
    get_strategy,
    strategy_controls,
)
from sportstradamus.training.predictive import (
    infer_dist_from_columns,
    pred_cdf_pmf,
    pred_ppf,
)
from sportstradamus.training.scorecard import main, scorecard
from sportstradamus.training.ship_config import TARGET_NORM_NONE
from sportstradamus.training.skewnorm_dispersion import fit_skewnorm_dispersion_c
from sportstradamus.training.supersede import (
    memmel_sharpe_z,
    supersede_verdict,
)
from sportstradamus.training.testset import (
    ACTUAL_COL,
    COMPONENT_SUM_DIST,
    COMPONENT_SUM_QUANTILE_COLUMNS,
    load_test_set,
)


def _compressed_frame(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Build a frame whose predictions are shrunk toward the global mean.

    Actuals span a wide MeanYr range; predictions pull each row halfway to the
    grand mean — the canonical compression pathology.
    """
    rng = np.random.default_rng(seed)
    meanyr = rng.uniform(2, 30, n)
    actual = meanyr + rng.normal(0, 3, n)
    grand = actual.mean()
    pred = grand + 0.5 * (actual - grand)
    return pd.DataFrame({"MeanYr": meanyr, "Result": actual, "EV": pred})


def _game_dates(n: int) -> np.ndarray:
    """``n`` rows dealt round-robin over 100 game dates, written as the dumps write them."""
    return np.resize(pd.date_range("2025-10-01", periods=100).strftime("%Y-%m-%d"), n)


def _priced_frame(n: int = 4000, seed: int = 7) -> pd.DataFrame:
    """A priced frame (P/Odds/Line present) with a calibrated-ish model and a noisy book."""
    rng = np.random.default_rng(seed)
    meanyr = rng.uniform(2, 30, n)
    line = meanyr.copy()
    p_true = rng.uniform(0.05, 0.95, n)
    outcomes = rng.uniform(size=n) < p_true
    result = np.where(outcomes, line + 1.0, line - 1.0)
    return pd.DataFrame(
        {
            "MeanYr": meanyr,
            "Result": result,
            "EV": meanyr,
            "Line": line,
            "P": p_true,  # model tracks the true over-rate
            "Odds": np.full(n, 0.5),  # book under-prob 0.5 (near-random)
            "Date": _game_dates(n),
        }
    )


def test_compression_ratio_below_one_for_shrunk_predictions():
    card = scorecard(_compressed_frame(), "EV", strategy="t", league="NBA", market="PTS")
    assert 0.45 < card.compression_ratio < 0.55
    assert card.top_decile_mae > 0
    assert card.top_decile_bias < 0


def test_brier_skill_score_positive_when_model_beats_book():
    card = scorecard(_priced_frame(seed=0), "EV", strategy="t", league="NBA", market="PTS")
    assert card.brier_skill_score is not None
    assert card.brier_skill_score > 0.1


# Segment masks (shared by scorecard + Gates 2/3).


def test_segment_masks_partition_top_decile_and_bottom_quartile():
    df = pd.DataFrame({"MeanYr": np.arange(100, dtype=float)})
    star_mask, bench_mask = segment_masks(df, n_deciles=10)
    assert star_mask.sum() == 10  # top decile
    assert bench_mask.sum() == 25  # bottom quartile
    assert not (star_mask & bench_mask).any()  # disjoint segments


# Gate 1 — Brier vs book, paired bootstrap CI (the wider of rows and game dates).


def test_gate1_ci_below_zero_when_model_beats_book():
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=4000) < 0.5).astype(float)
    p_model = np.where(y == 1, 0.9, 0.1)  # close to truth
    p_book = np.full_like(y, 0.5)  # near-random
    mean, _lo, hi = gate1_brier_ci(p_model, p_book, y, _game_dates(4000))
    assert mean < 0  # model Brier lower than book
    assert hi < 0  # 95% CI entirely below 0


# Gates 2/3 — segment bias-vs-spread match (denominator = segment sigma).


def test_gate23_segment_match_z_matches_known_bias():
    actual = np.arange(50, 150, dtype=float)
    mask = np.zeros(len(actual), dtype=bool)
    mask[:30] = True
    pred = actual.copy()
    pred[:30] += 2.0  # over-predict the segment by a constant +2.0
    _pred_mean, _true_mean, abs_diff, sigma, z = gate23_segment_match(pred, actual, mask)
    expected_sigma = float(np.std(actual[:30], ddof=1))
    assert abs_diff == pytest.approx(2.0)
    assert sigma == pytest.approx(expected_sigma)
    assert z == pytest.approx(2.0 / expected_sigma)


# Gate 4 — IQR spread (compression).


def test_gate4_iqr_ratio_below_one_for_compressed():
    df = _compressed_frame()
    _, _, ratio = gate4_iqr_spread(df["Result"].to_numpy(), df["EV"].to_numpy())
    assert 0.45 < ratio < 0.55  # predictions shrunk to half-spread


def test_resolve_decode_strategy_substitutes_default_for_none(monkeypatch):
    """Withheld SkewNormal cells trained under the ``--target-strategy``
    default (the ``none`` slug) must decode with ``ratio_meanyr``, not the
    ``WITHHELD`` sentinel the ship-config projection collapses them to —
    otherwise the g4 IQR stays in normalized ratio-units and false-fails.
    """
    from sportstradamus.training import gate_rows

    fake_meta = {
        "NFL": {
            "carries": {
                "dist": "SkewNormal",
                "shipped": "withheld",
                "target_normalization": "none",
            },
            "receptions": {
                "dist": "SkewNormal",
                "shipped": "withheld",
                "target_normalization": "centered_additive_mean10",
            },
            "passing yards": {
                "dist": "SkewNormal",
                "shipped": "devel",
                "target_normalization": "ratio_meanyr",
            },
        }
    }
    monkeypatch.setattr(gate_rows, "_cached_stat_meta", lambda: fake_meta)

    unsigned = pd.DataFrame({"Result": [1.0]})
    assert gate_rows.decode_strategy_for_frame(unsigned, "NFL", "carries") == "ratio_meanyr"
    # A real per-cell slug survives while withheld (not collapsed to WITHHELD).
    assert (
        gate_rows.decode_strategy_for_frame(unsigned, "NFL", "receptions")
        == "centered_additive_mean10"
    )
    assert gate_rows.decode_strategy_for_frame(unsigned, "NFL", "passing yards") == "ratio_meanyr"


# Gate 6 — anti-shrinkage (all cells; the corr anchor, not the normalization, scopes it).


def _cohort_frame(
    n: int = 200, seed: int = 11, *, shrink: float = 0.8, anchored: bool = True
) -> pd.DataFrame:
    """A frame of stable players (recent form ≈ season baseline) whose ``Blended_EV`` is
    ``shrink``× their recent form. ``anchored`` ties ``Result`` to ``Mean10`` so the Gate-6
    ``corr`` anchor passes; set it False to model a MIN-like cell where recent form doesn't
    predict the outcome.
    """
    rng = np.random.default_rng(seed)
    meanyr = rng.uniform(2.0, 20.0, n)
    mean10 = meanyr * (1.0 + rng.uniform(-0.05, 0.05, n))  # all inside the ±0.12 stable band
    result = mean10 + rng.normal(0.0, 0.5, n) if anchored else rng.uniform(2.0, 20.0, n)
    return pd.DataFrame(
        {
            "MeanYr": meanyr,
            "Result": result,
            "Blended_EV": shrink * mean10,
            "Mean10": mean10,
            "Player": [f"P{i % 40}" for i in range(n)],
            "SN_Loc": np.zeros(n),
            "SN_Scale": np.ones(n),
            "SN_Alpha": np.zeros(n),
        }
    )


def test_gate6_flags_overshrunk_ratio_meanyr_cohort(star_matrices):
    """Gate 6 fails a ratio_meanyr SkewNormal cell whose stable stars are predicted well below
    their recent form — the defect the outcome-scored gates miss because the holdout shares it.
    """
    star_matrices("WNBA", "FGA", 0.98)
    row = apply_thresholds(
        gate_row(
            _cohort_frame(shrink=0.8, anchored=True),
            "Blended_EV",
            league="WNBA",
            market="FGA",
            strategy="ratio_meanyr",
            decode_strategy="ratio_meanyr",
        )
    )
    assert row["g6_recent_corr"] >= GATE6_FIRE_ON
    assert row["g6_star_ci_hi"] < row["g6_star_ref"] - GATE6_MARGIN
    assert not row["g6_pass"]
    assert not row["ship"]


def test_gate6_gates_non_ratio_meanyr_normalization(star_matrices):
    """Gate 6 is no longer cohort-scoped: a centered (non-ratio_meanyr) cell whose stable stars
    are over-shrunk is gated and fails — the WNBA-FGA mean-regression the narrow scope missed.
    """
    star_matrices("WNBA", "FGA", 0.98)
    row = apply_thresholds(
        gate_row(
            _cohort_frame(shrink=0.8, anchored=True),
            "Blended_EV",
            league="WNBA",
            market="REB",
            strategy="centered_additive_mean10",
            decode_strategy="centered_additive_mean10",
        )
    )
    assert row["g6_star_ref"] == pytest.approx(0.95, abs=0.005)
    assert row["g6_star_ci_hi"] is not None
    assert row["g6_star_ci_hi"] < row["g6_star_ref"] - GATE6_MARGIN
    assert not row["g6_pass"]
    assert not row["ship"]


def _legs_frame(
    n=200, seed=11, *, ev_over_form=0.8, result_over_form=1.0, anchored=True, noise=0.3
):
    """Stable-star frame: ``Blended_EV = ev_over_form × Mean10`` and ``Result = result_over_form ×
    base + noise``, where ``base`` is ``Mean10`` (anchored — high corr) or an independent uniform
    (unanchored — low corr, the MIN case). Lets the recent-form leg and the CITL-under leg be
    driven independently.
    """
    rng = np.random.default_rng(seed)
    meanyr = rng.uniform(2.0, 20.0, n)
    mean10 = meanyr * (1.0 + rng.uniform(-0.05, 0.05, n))  # inside the ±0.12 stable band
    base = mean10 if anchored else rng.uniform(2.0, 20.0, n)
    return pd.DataFrame(
        {
            "MeanYr": meanyr,
            "Mean10": mean10,
            "Result": result_over_form * base + rng.normal(0.0, noise, n),
            "Blended_EV": ev_over_form * mean10,
            "Player": [f"P{i % 40}" for i in range(n)],
            "SN_Loc": np.zeros(n),
            "SN_Scale": np.ones(n),
            "SN_Alpha": np.zeros(n),
        }
    )


@pytest.fixture
def star_matrices(tmp_path, monkeypatch):
    """Write a market's training matrix, its stable players keeping ``keep`` of their form."""
    monkeypatch.setattr(gate_mean, "MATRIX_DIR", tmp_path)
    gate_mean.star_reference.cache_clear()

    def write(league: str, market: str, keep: float, **legs) -> None:
        frame = _legs_frame(n=4000, result_over_form=keep, **legs)
        frame.assign(Date="2026-11-01").to_parquet(tmp_path / f"{league}_{market}.parquet")

    yield write
    gate_mean.star_reference.cache_clear()


def test_gate6_holds_each_league_to_what_its_own_stars_keep(star_matrices):
    """One serve at 0.93 of form is over-shrunk where stars keep all of it, not where they keep 0.94."""
    star_matrices("NHL", "timeOnIce", 1.0)
    star_matrices(
        "NHL", "goals", 0.7, anchored=False
    )  # recent form does not track it: no yardstick
    star_matrices("NFL", "carries", 0.94)
    frame = _legs_frame(ev_over_form=0.93)

    def recent_form(league):
        return gate_row(frame, "Blended_EV", league=league, market="x", strategy="x")

    nhl, nfl, mlb = (recent_form(league) for league in ("NHL", "NFL", "MLB"))
    assert nhl["g6_star_ref"] == pytest.approx(0.97, abs=0.005)
    assert recent_form_fired(nhl)
    assert nfl["g6_star_ref"] == pytest.approx(0.94, abs=0.005)
    assert not recent_form_fired(nfl)
    # No matrix to measure from: the leg is blank, and the outcome legs still judge the cell.
    assert mlb["g6_star_ref"] is None and mlb["g6_star_ci_hi"] is None
    assert mlb["g6_citl_ci_hi"] is not None


def test_gate6_keeps_a_yardstick_for_a_cell_judged_in_the_deadband(star_matrices):
    """A cell that fired last run is judged down to 0.52, so its league needs a reference there."""
    star_matrices("MLB", "pitches thrown", 1.0, noise=7.7)
    frame = _legs_frame(n=4000, ev_over_form=0.85, noise=7.7)

    row = gate_row(frame, "Blended_EV", league="MLB", market="x", strategy="x", prior_g6_fired=True)

    assert 0.52 < row["g6_recent_corr"] < GATE6_FIRE_ON
    assert recent_form_fired(row)


def test_gate6_passes_ors_three_legs():
    def gate6_passes(**legs):
        return apply_thresholds(_clean_row(**legs))["g6_pass"]

    assert gate6_passes() is True  # all blank ⇒ auto-pass
    assert gate6_passes(g6_star_ci_hi=0.80, g6_star_ref=0.95) is False  # recent-form
    assert gate6_passes(g6_citl_ci_hi=0.90) is False  # CITL-under (< 1 - 0.03)
    assert gate6_passes(g6_citl_ci_hi=0.99) is True
    assert gate6_passes(g6_over_ci_lo=1.10) is False  # over (> 1 + 0.03)
    assert gate6_passes(g6_over_ci_lo=1.00) is True


def test_gate6_fails_ship_through_gate_row():
    # Anchored under-prediction: recent-form AND CITL fire, so g6 fails and ship is False.
    df = _legs_frame(ev_over_form=0.85, anchored=True, n=400)
    row = apply_thresholds(gate_row(df, "Blended_EV", league="NBA", market="x", strategy="x"))
    assert row["g6_citl_ci_hi"] is not None and row["g6_citl_ci_hi"] < 1.0 - GATE6_MARGIN
    assert row["g6_pass"] is False
    assert row["ship"] is False


def test_gate5_ece_debiased_perfect_calibration_near_zero():
    """A perfectly calibrated stream's debiased ECE should be near zero —
    raw ECE minus the matched null bias cancels by construction.
    """
    rng = np.random.default_rng(0)
    p_model = rng.uniform(0.05, 0.95, 400)  # NFL-N regime where raw is biased high
    y = (rng.uniform(size=len(p_model)) < p_model).astype(float)
    raw = gate5_ece_equal_mass(p_model, y)
    debiased = gate5_ece_debiased(p_model, y, n_resamples=100, rng=np.random.default_rng(1729))
    assert raw > 0.04  # raw is non-trivially biased at N=400
    assert abs(debiased) < raw  # debias shrinks magnitude toward 0
    assert abs(debiased) < 0.03  # near-zero after correction


def test_memmel_sharpe_z_positive_when_candidate_genuinely_better():
    """Candidate with shifted mean returns gets z > 1.645 at adequate N."""
    rng = np.random.default_rng(13)
    n = 1500
    b = rng.normal(0.0005, 0.02, n)
    c = b + rng.normal(0.0008, 0.005, n)  # genuine positive shift
    sr_b, sr_c, z = memmel_sharpe_z(b, c)
    assert sr_c > sr_b
    assert z > 1.645


def _paired_returns(
    rng: np.random.Generator, n: int, sharpe_b: float, sharpe_c: float, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    """Two unit-variance series whose sample Sharpe ratios and correlation are exactly these."""
    u, v = rng.standard_normal((2, n))
    u = (u - u.mean()) / u.std()
    v -= v.mean()
    v -= (v @ u) / n * u
    v /= v.std()
    return sharpe_b + u, sharpe_c + rho * u + np.sqrt(1.0 - rho**2) * v


def test_memmel_sharpe_z_matches_the_published_variance():
    """Sharpe 0.5 against 0.8 at correlation 0.5 over 400 periods, by Memmel (2003):
    T * Var = 2(1 - 0.5) + (0.25 + 0.64)/2 - 0.5 * 0.8 * 0.25 = 1.345, z = 0.3 / sqrt(1.345/400).
    """
    b, c = _paired_returns(np.random.default_rng(3), 400, 0.5, 0.8, 0.5)
    sr_b, sr_c, z = memmel_sharpe_z(b, c)
    assert (sr_b, sr_c) == pytest.approx((0.5, 0.8))
    assert z == pytest.approx(0.3 / np.sqrt(1.345 / 400))


def test_memmel_sharpe_z_has_unit_spread_between_near_identical_models():
    """Two models with the same true Sharpe and returns correlated 0.99: z is standard normal."""
    rng = np.random.default_rng(5)
    n, sharpe, rho = 2000, 0.1, 0.99
    zs = []
    for _ in range(400):
        u, v = rng.standard_normal((2, n))
        zs.append(memmel_sharpe_z(sharpe + u, sharpe + rho * u + np.sqrt(1 - rho**2) * v)[2])
    assert np.std(zs) == pytest.approx(1.0, abs=0.1)
    assert np.mean(np.array(zs) > 1.645) == pytest.approx(0.05, abs=0.03)


# gate_row — model + oracle assembly, column set, unpriced handling.


@pytest.mark.slow
def test_gate_row_full_column_set_and_oracle_identities():
    row = gate_row(_priced_frame(), "EV", league="NBA", market="PTS", strategy="t")
    expected = {
        "league",
        "market",
        "strategy",
        "n_rows",
        "g1_brier_diff_mean",
        "g1_brier_diff_ci_lo",
        "g1_brier_diff_ci_hi",
        "g1_brier_diff_mean_oracle",
        "g1_brier_diff_ci_lo_oracle",
        "g1_brier_diff_ci_hi_oracle",
        "g1_clustered_ci_hi",
        "g1_brier_diff_ci_hi_standalone",
        "g1_brier_skill_score",
        "g1_book_thin",
        "g2_star_pred_mean",
        "g2_star_true_mean",
        "g2_star_abs_diff",
        "g2_star_sigma",
        "g2_star_z",
        "g2_star_z_oracle",
        "g2_star_z_raw",
        "g3_bench_pred_mean",
        "g3_bench_true_mean",
        "g3_bench_abs_diff",
        "g3_bench_sigma",
        "g3_bench_z",
        "g3_bench_z_oracle",
        "g3_bench_z_raw",
        "g4_pit_ks",
        "g4_pit_ks_max",
        "g4_tail_pit_ks",
        "g4_iqr_pred",
        "g4_iqr_true",
        "g4_iqr_ratio",
        "g4_iqr_ratio_oracle",
        "central50_coverage",
        "central80_coverage",
        "g5_ece",
        "g5_ece_oracle",
        "g5_ece_null_bias",
        "g5_ece_debiased",
        "g5_ece_debiased_oracle",
        "g6_recent_corr",
        "g6_star_ratio",
        "g6_star_ci_hi",
        "g6_star_ref",
        "g6_citl_ratio",
        "g6_citl_ci_hi",
        "g6_over_ratio",
        "g6_over_ci_lo",
    }
    assert set(row) == expected
    # Oracle identities: segment z = 0, IQR ratio = 1, ECE = 0, Brier diff < 0.
    assert row["g2_star_z_oracle"] == pytest.approx(0.0)
    assert row["g3_bench_z_oracle"] == pytest.approx(0.0)
    assert row["g4_iqr_ratio_oracle"] == pytest.approx(1.0)
    assert row["g5_ece_oracle"] == pytest.approx(0.0)
    assert row["g1_brier_diff_ci_hi_oracle"] < 0  # oracle beats the (imperfect) book


def test_gate_labels_count_a_tie_as_half_an_over():
    df = _priced_frame(n=400)
    tie = np.arange(len(df)) % 5 == 0
    df.loc[tie, "Result"] = df.loc[tie, "Line"]
    expected = np.where(tie, 0.5, df["Result"] > df["Line"])

    np.testing.assert_array_equal(calibration_inputs(df)[1], expected)
    np.testing.assert_array_equal(priced_brier_inputs(df)[2], expected)
    # The oracle predicts the label itself, so a tie costs it nothing: its ECE stays zero
    # and its Brier diff is minus the book's Brier (a 0.5 book is exact on the tied fifth).
    row = gate_row(df, "EV", league="NBA", market="PTS", strategy="t")
    assert row["g5_ece_oracle"] == pytest.approx(0.0)
    assert row["g1_brier_diff_mean_oracle"] == pytest.approx(-0.25 * 0.8)


def _authenticity_frame(n: int, n_players: int, *, seed: int = 21) -> pd.DataFrame:
    """A priced, fully-authentic frame spread over ``n_players`` distinct ``Player`` values."""
    df = _priced_frame(n=n, seed=seed)
    df["QuoteAuthenticity"] = "authentic"
    df["Player"] = [f"P{i % n_players}" for i in range(n)]
    return df


def test_sportsbook_rows_below_cluster_floor_fail_gate1():
    """Below ``calibration.ONE_SE_MIN_CLUSTERS`` distinct players an authentic book is too
    thin to score Gate 1 against, but the cell is not book-less: I6d's w guard fails Gate 1
    rather than auto-passing it, because the blend weight falls to 1.0 on the same floor and
    a blank pass would grant full trust with no book evidence. 12 authentic rows, 2 players.
    """
    df = _authenticity_frame(n=12, n_players=2)

    row = gate_row(df, "EV", league="NBA", market="PTS", strategy="t")
    assert row["g1_brier_diff_ci_hi"] is None
    assert row["g1_book_thin"] is True
    out = apply_thresholds(row)
    assert out["g1_pass"] is False
    assert out["g1_has_edge"] is False
    assert out["ship"] is False


def test_pickem_only_cell_keeps_the_blank_gate1_pass():
    """The same thin shape priced only by pick'em has no sportsbook row at all: book-less,
    not book-thin, so Gate 1 stays blank and auto-passes."""
    df = _authenticity_frame(n=12, n_players=2)
    df["QuoteAuthenticity"] = "pickem"

    row = apply_thresholds(gate_row(df, "EV", league="NBA", market="PTS", strategy="t"))
    assert row["g1_brier_diff_ci_hi"] is None
    assert row["g1_book_thin"] is False
    assert row["g1_pass"] is True


def test_write_gate_scorecard_sorts_and_overwrites(tmp_path):
    rows = [
        gate_row(_compressed_frame(seed=1), "EV", league="NFL", market="yards", strategy="t"),
        gate_row(_compressed_frame(seed=2), "EV", league="NBA", market="PTS", strategy="t"),
    ]
    out = tmp_path / "scorecard.csv"
    df = write_gate_scorecard(rows, out)
    assert out.exists()
    assert list(df["league"]) == ["NBA", "NFL"]  # sorted by (league, market)
    reread = pd.read_csv(out)
    assert "g4_iqr_ratio" in reread.columns
    assert len(reread) == 2
    # Snapshot overwrites (not appends): a one-row rewrite leaves one row.
    write_gate_scorecard([rows[0]], out)
    assert len(pd.read_csv(out)) == 1


# apply_thresholds — strict pass/fail wiring on the starter combo.


def _clean_row(**overrides) -> dict[str, object]:
    """Build a gate_row-shaped dict that clears every strict threshold."""
    row = {
        "league": "NBA",
        "market": "PTS",
        "strategy": "t",
        "n_rows": 2000,
        "g1_brier_diff_mean": -0.05,
        "g1_brier_diff_ci_lo": -0.07,
        "g1_brier_diff_ci_hi": -0.03,
        "g1_brier_diff_mean_oracle": -0.25,
        "g1_brier_diff_ci_lo_oracle": -0.27,
        "g1_brier_diff_ci_hi_oracle": -0.23,
        "g1_brier_skill_score": 0.10,
        "g2_star_pred_mean": 25.0,
        "g2_star_true_mean": 25.2,
        "g2_star_abs_diff": 0.2,
        "g2_star_sigma": 5.0,
        "g2_star_z": 0.04,
        "g2_star_z_oracle": 0.0,
        "g3_bench_pred_mean": 7.0,
        "g3_bench_true_mean": 7.1,
        "g3_bench_abs_diff": 0.1,
        "g3_bench_sigma": 1.5,
        "g3_bench_z": 0.07,
        "g3_bench_z_oracle": 0.0,
        "g4_pit_ks": 0.03,
        "g4_pit_ks_max": 0.05,
        "g4_iqr_pred": 8.0,
        "g4_iqr_true": 12.0,
        "g4_iqr_ratio": 0.67,
        "g4_iqr_ratio_oracle": 1.0,
        "g5_ece": 0.05,
        "g5_ece_oracle": 0.0,
    }
    row.update(overrides)
    return row


def test_apply_thresholds_clean_cell_ships():
    out = apply_thresholds(_clean_row())
    for g in ("g1", "g2", "g3", "g4", "g5"):
        assert out[f"{g}_pass"], f"{g} failed unexpectedly"
    assert out["ship"]


def test_apply_thresholds_each_gate_fails_when_threshold_exceeded():
    fails = {
        "g1": _clean_row(g1_brier_diff_ci_hi=0.01),  # beyond the 0.005 tie margin (mild-worse)
        "g2": _clean_row(g2_star_z=0.51),  # over the 0.5 cap
        "g3": _clean_row(g3_bench_z=0.51),
        "g4": _clean_row(g4_pit_ks=0.06),  # PIT-KS over the 0.05 threshold
        "g5": _clean_row(g5_ece=0.076),  # over the 0.075 cap
    }
    for gate, row in fails.items():
        out = apply_thresholds(row)
        assert not out[f"{gate}_pass"], f"{gate} should have failed"
        assert not out["ship"]


def test_apply_thresholds_g1_non_inferiority_margin():
    """G1 ships on the tie margin; ``g1_has_edge`` flags provable superiority separately."""
    # Clear win (ci_hi < 0): ships and has edge.
    win = apply_thresholds(_clean_row(g1_brier_diff_ci_hi=-0.03))
    assert win["g1_pass"] and win["g1_has_edge"]
    # Tight tie (0 <= ci_hi < margin): at least as good as the book ⇒ ships, but no edge.
    tie = apply_thresholds(_clean_row(g1_brier_diff_ci_hi=0.002))
    assert tie["g1_pass"] and not tie["g1_has_edge"] and tie["ship"]
    # Mild-worse beyond the margin: fails, no edge.
    worse = apply_thresholds(_clean_row(g1_brier_diff_ci_hi=0.01))
    assert not worse["g1_pass"] and not worse["g1_has_edge"] and not worse["ship"]


def test_strict_thresholds_are_pinned():
    """Lock the strict starter combo so an accidental tweak fails CI."""
    assert GATE1_NONINF_MARGIN == 0.005
    assert GATE1_CI_HI_MAX == 0.0
    assert GATE2_STAR_Z_MAX == 0.5
    assert GATE3_BENCH_Z_MAX == 0.5
    # Gate 4's bound is the larger of its effect-size floor and the KS noise term 1.358/√n.
    assert gate4_pit_ks_threshold(1_000_000) == 0.05
    assert gate4_pit_ks_threshold(100) == pytest.approx(0.1358)
    assert GATE5_ECE_MAX == 0.075


def test_load_test_set_drops_nonfinite_and_validates_columns(tmp_path):
    good = pd.DataFrame(
        {"MeanYr": [1.0, 2.0, np.inf], "Result": [1.0, 2.0, 3.0], "EV": [1.0, 2.0, 3.0]}
    )
    p = tmp_path / "NBA_PTS.csv"
    good.to_csv(p, index=False)
    loaded = load_test_set(p, "EV")
    assert len(loaded) == 2

    bad = pd.DataFrame({"MeanYr": [1.0], "Result": [1.0]})
    bp = tmp_path / "NBA_AST.csv"
    bad.to_csv(bp, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_test_set(bp, "EV")


# Supersede gate — S1 + S2 + S3 (research -> devel, supersede an incumbent); the research
# pins live in tests/diagnostics/test_scorecard_research.py.


def _stamp_generic_identity(
    frame: pd.DataFrame,
    slug: str,
    controls: dict[str, str],
    *,
    league: str = "NBA",
    market: str = "PTS",
) -> pd.DataFrame:
    identity = build_artifact_identity(
        slug,
        league,
        market,
        controls,
        matrix_hash="e" * 64,
    )
    stamped = frame.copy()
    for column, value in artifact_identity_columns(identity.as_model_blob()).items():
        stamped[column] = value
    return stamped


def _encode_signed_skew_candidate(frame: pd.DataFrame, normalization: str) -> pd.DataFrame:
    encoded = frame.copy()
    if normalization == "ratio_meanyr":
        encoded["SN_Loc"] /= encoded["MeanYr"]
        encoded["SN_Scale"] /= encoded["MeanYr"]
    elif normalization == "centered_additive_mean10":
        encoded["Mean10"] = encoded["MeanYr"]
        encoded["SN_Loc"] -= encoded["Mean10"]
    else:
        raise ValueError(f"unsupported test normalization {normalization!r}")
    spec = get_strategy("SkewNormal")
    controls = next(
        corner for corner in strategy_controls(spec) if corner["normalization"] == normalization
    )
    return _stamp_generic_identity(encoded, spec.slug, controls)


def _supersede_pair(
    n: int = 800,
    seed: int = 42,
    candidate_calibration_noise: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (baseline, candidate) test-set frames sharing the same events.

    Set-up: outcomes are continuous ``Result ~ Normal(MeanYr, scale)`` (a SkewNormal with
    ``alpha=0``), so the frames carry the per-row distribution params real test-set CSVs do
    and Gate 4's randomized PIT can score predictive shape. The **line** sits at the
    ``1 − p_true`` quantile, making the book's flat over-prob 0.5 wrong by ``p_true − 0.5``.
    The **candidate** predicts the true distribution (calibrated: ``EV = MeanYr``,
    ``P = p_true``, params matching the draw) so it clears all five gates. The **baseline**
    perturbs ``EV`` (bets the wrong side sometimes) and mid-regresses ``P``.
    ``candidate_calibration_noise > 0`` swamps the candidate's ``P`` to invert the win.
    """
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    meanyr = rng.uniform(2, 30, n)
    scale = 4.0
    p_true = rng.uniform(0.20, 0.80, n)
    result = rng.normal(meanyr, scale)
    line = norm.ppf(1.0 - p_true, loc=meanyr, scale=scale)  # ⇒ P(Result > line) = p_true
    odds = np.full(n, 0.5)
    # Baseline bets the wrong side of the line on ~30% of rows (uniformly, not just the
    # low-edge ones) → its Kelly stakes lose there → lower Sharpe than the candidate, which
    # always sides with MeanYr. ``2·line − MeanYr`` reflects MeanYr across the line.
    flip = rng.random(n) < 0.30
    baseline_ev = np.where(flip, 2.0 * line - meanyr, meanyr) + rng.normal(0, 0.5, n)
    baseline_p = 0.5 + 0.4 * (p_true - 0.5)  # mid-regressed prob
    candidate_p = np.clip(p_true + rng.normal(0, candidate_calibration_noise, n), 1e-3, 1.0 - 1e-3)
    dist_cols = {"SN_Loc": meanyr, "SN_Scale": np.full(n, scale), "SN_Alpha": np.zeros(n)}
    event_cols = {
        "Player": [f"P{i % 80}" for i in range(n)],
        "Date": pd.date_range("2020-01-01", periods=n, freq="D"),
    }
    b_df = pd.DataFrame(
        {
            **event_cols,
            "MeanYr": meanyr,
            "Result": result,
            "EV": baseline_ev,
            "Line": line,
            "Odds": odds,
            "P": baseline_p,
            **dist_cols,
        }
    )
    c_df = pd.DataFrame(
        {
            **event_cols,
            "MeanYr": meanyr,
            "Result": result,
            "EV": meanyr.copy(),
            "Line": line,
            "Odds": odds,
            "P": candidate_p,
            **dist_cols,
        }
    )
    return b_df, c_df


@pytest.mark.slow
def test_supersede_verdict_holds_when_baseline_unpriced():
    # Baseline has no Odds column ⇒ S2 and S3 both return None ⇒ HOLD even if
    # the candidate would clear S1 on its own.
    _b, c_df = _supersede_pair(n=200, seed=21)
    b_unpriced = c_df.drop(columns=["Odds"])
    v = supersede_verdict(b_unpriced, c_df, "EV", strategy="cand")
    assert v["s2_pass"] is False
    assert v["s3_pass"] is False
    assert v["ship"] is False


@pytest.mark.slow
def test_compute_gates_signed_identity_ignores_stale_stat_meta_decode(monkeypatch):
    from sportstradamus.training import gate_rows

    _, candidate = _supersede_pair(n=1600, seed=37)
    signed_candidate = _encode_signed_skew_candidate(candidate, "centered_additive_mean10")
    stat_meta_calls = []

    def stale_decode(league, market):
        stat_meta_calls.append((league, market))
        return "ratio_meanyr"

    monkeypatch.setattr(gate_rows, "_resolve_decode_strategy", stale_decode)
    computed = compute_gates(
        signed_candidate,
        league="NBA",
        market="PTS",
        pred_col="EV",
    )
    explicit = apply_thresholds(
        gate_row(
            signed_candidate,
            "EV",
            league="NBA",
            market="PTS",
            strategy="meditate",
            decode_strategy="centered_additive_mean10",
        )
    )

    assert stat_meta_calls == []
    assert computed["g4_pit_ks"] == explicit["g4_pit_ks"]
    assert computed["g4_iqr_ratio"] == explicit["g4_iqr_ratio"]


# --live-window mode (Stage 0 deliverable 0.3)


def _build_live_offer(line, bet, model_p, books_p):
    """Return the offer-level columns for one flat history row (closing trio unfilled)."""
    return {
        "Line": line,
        "Boost": 1.0,
        "Platform": "Underdog",
        "Bet": bet,
        "Win Prob": model_p,
        "Market Prob": books_p,
        "Close Market Prob": float("nan"),
        "Market CLV": float("nan"),
        "Model CLV": float("nan"),
    }


def _build_live_history_fixture(n: int = 60, market: str = "PTS") -> pd.DataFrame:
    rng = np.random.default_rng(13)
    rows = []
    # Anchor to the real now: history_to_eval_frame filters against datetime.now()'s
    # window, so a hardcoded date silently ages out of the window as the calendar advances.
    today = datetime.now()
    for idx in range(n):
        date = (today - timedelta(days=int(rng.integers(0, 25)))).strftime("%Y-%m-%d")
        line = float(rng.uniform(8.0, 30.0))
        bet = "Over" if rng.random() > 0.5 else "Under"
        model_p = float(rng.uniform(0.45, 0.65))
        books_p = float(rng.uniform(0.45, 0.55))
        actual = float(rng.normal(line, line * 0.18))
        rows.append(
            {
                "Player": f"Player_{idx}",
                "League": "NBA",
                "Team": "HOME",
                "Date": date,
                "Market": market,
                "Projection": line + rng.normal(0, 1.5),
                "Market Projection": line,
                "Dist": "SkewNormal",
                "CV": 0.3,
                "Model Param": line,
                "Gate": np.nan,
                "Temperature": 1.0,
                "Disp Cal": 1.0,
                "Step": "test",
                **_build_live_offer(line, bet, model_p, books_p),
                "Actual": actual,
            }
        )
    return pd.DataFrame(rows)


def test_live_window_cli_smoke_with_mock_stats(monkeypatch):
    """Full --live-window run with mocked Stats loading — no real gamelog needed."""
    history = _build_live_history_fixture(n=80, market="PTS")
    monkeypatch.setattr("sportstradamus.training.scorecard.read_history", lambda: history)
    monkeypatch.setattr(
        "sportstradamus.training.scorecard.load_league_stats_lookup",
        lambda league: lambda player, market, date: 20.0,
    )
    runner = CliRunner()
    result = runner.invoke(
        main, ["--live-window", "30", "--league", "NBA", "--market", "PTS", "--no-log"]
    )
    assert result.exit_code == 0, result.output
    assert "NBA_PTS" in result.output
    assert "live_30d" in result.output


def test_live_window_reads_each_leagues_own_player_column(monkeypatch):
    """A league whose gamelog names its player column ``PLAYER_NAME`` still gets its MeanYr."""
    history = _build_live_history_fixture(n=80, market="PTS")
    start = datetime.now() - timedelta(days=60)
    gamelog = pd.DataFrame(
        [
            {
                "PLAYER_NAME": player,
                "GAME_DATE": (start + timedelta(days=day)).strftime("%Y-%m-%d"),
                "PTS": 20.0,
            }
            for player in history["Player"].unique()
            for day in range(3)
        ]
    )

    class FakeStats:
        log_strings = {"player": "PLAYER_NAME", "date": "GAME_DATE"}

        def load(self):
            self.gamelog = gamelog

    monkeypatch.setattr("sportstradamus.training.scorecard.read_history", lambda: history)
    monkeypatch.setattr("sportstradamus.nightly.LEAGUE_CLASSES", {"NBA": FakeStats})
    scorecard_live.load_league_stats_lookup.cache_clear()
    result = CliRunner().invoke(
        main, ["--live-window", "30", "--league", "NBA", "--market", "PTS", "--no-log"]
    )
    scorecard_live.load_league_stats_lookup.cache_clear()
    assert result.exit_code == 0, result.output
    assert "no offers" not in result.output


def test_live_window_scores_no_rows_for_a_league_with_no_gamelog_on_this_box(monkeypatch):
    """``read_gamelog`` hands an absent league an empty frame; its cells score no rows."""

    class FakeStats:
        log_strings = {"player": "PLAYER_NAME", "date": "GAME_DATE"}

        def load(self):
            self.gamelog = pd.DataFrame()

    history = _build_live_history_fixture(n=80, market="PTS")
    monkeypatch.setattr("sportstradamus.training.scorecard.read_history", lambda: history)
    monkeypatch.setattr("sportstradamus.nightly.LEAGUE_CLASSES", {"NBA": FakeStats})
    scorecard_live.load_league_stats_lookup.cache_clear()
    result = CliRunner().invoke(
        main, ["--live-window", "30", "--league", "NBA", "--market", "PTS", "--no-log"]
    )
    scorecard_live.load_league_stats_lookup.cache_clear()
    assert result.exit_code == 0, result.output
    assert "no offers" in result.output


def _skewnormal_frame(
    pred_scale: float, *, true_scale: float = 4.0, n: int = 8000, seed: int = 3
) -> pd.DataFrame:
    """SkewNormal (α=0 ⇒ Normal) frame whose predictive scale may differ from truth.

    Truth ~ Normal(0, ``true_scale``); the per-row predictive is Normal(0,
    ``pred_scale``). ``pred_scale == true_scale`` is calibrated; smaller is
    under-dispersed (intervals too narrow), larger is over-dispersed. No
    ``MeanYr`` column, so the decode leaves ``SN_Scale`` untouched.
    """
    rng = np.random.default_rng(seed)
    actual = rng.normal(0.0, true_scale, n)
    return pd.DataFrame(
        {
            "Result": actual,
            "EV": np.zeros(n),
            "SN_Loc": np.zeros(n),
            "SN_Scale": np.full(n, pred_scale),
            "SN_Alpha": np.zeros(n),
        }
    )


def test_dispersion_diagnostics_flags_underdispersion():
    """Too-narrow predictive (half scale) → central coverage collapses, PIT-KS spikes.

    This is the NFL-receptions pathology: actuals fall *outside* the central
    interval far more than nominal, so coverage drops well below 0.50/0.80.
    """
    df = _skewnormal_frame(pred_scale=2.0)
    pit_ks, _tail, cov50, cov80 = dispersion_diagnostics(
        df, "SkewNormal", df["Result"].to_numpy(), strategy="baseline"
    )
    assert cov50 < 0.35
    assert cov80 < 0.60
    assert pit_ks > 0.15


def test_randomized_pit_ks_collapses_count_lattice():
    """On a calibrated low-count NegBin frame the mid-PIT KS is lattice-inflated while the
    randomized PIT KS is small — the fix that lets one Gate-4 threshold span count and
    continuous families (a continuous-tuned 0.05 would otherwise fail calibrated counts)."""
    from scipy.stats import kstest, nbinom

    rng = np.random.default_rng(7)
    r, nb_p = 1.5, 0.4  # scipy nbinom(r, 1 - nb_p); mean 1.0 — deep in the lattice regime
    y = nbinom.rvs(r, 1.0 - nb_p, size=6000, random_state=rng).astype(float)
    df = pd.DataFrame(
        {
            "Result": y,
            "EV": np.full_like(y, 1.0),
            "R": np.full_like(y, r),
            "NB_P": np.full_like(y, nb_p),
        }
    )
    assert infer_dist_from_columns(df) == "NegBin"
    cdf, pmf = pred_cdf_pmf(df, "NegBin", y, strategy="baseline")
    mid_ks = kstest(cdf - 0.5 * pmf, "uniform").statistic
    rand_ks = randomized_pit_ks(df, "NegBin", y, strategy="baseline")
    assert rand_ks < mid_ks - 0.02  # randomization removes the discreteness inflation
    assert rand_ks < 0.05  # calibrated cell clears the gate on the fixed statistic


def test_randomized_pit_ks_honors_skewnormal_zero_atom():
    """A gated SkewNormal is discrete at zero even though its positive head is continuous.

    This is the exact family served for high-zero NFL yardage cells.  Ignoring ``Gate``
    turns the zero-adjusted sample into a badly non-uniform ordinary PIT; randomizing the
    atom recovers calibration.
    """
    from scipy.stats import skewnorm

    rng = np.random.default_rng(451)
    n = 8000
    loc, scale, alpha, gate = 18.0, 10.0, 2.0, 0.2
    base = skewnorm.rvs(alpha, loc=loc, scale=scale, size=n, random_state=rng)
    y = np.where(rng.random(n) < gate, 0.0, base)
    frame = pd.DataFrame(
        {
            "SN_Loc": np.full(n, loc),
            "SN_Scale": np.full(n, scale),
            "SN_Alpha": np.full(n, alpha),
            "Gate": np.full(n, gate),
        }
    )

    gated_ks = randomized_pit_ks(frame, "SkewNormal", y, strategy="none")
    ungated_ks = randomized_pit_ks(frame.drop(columns="Gate"), "SkewNormal", y, strategy="none")

    assert gated_ks < 0.03
    assert ungated_ks > gated_ks + 0.08
    assert len(randomized_pit_draws(frame, "SkewNormal", y, strategy="none")) == 25


def test_tail_ks_localizes_over_tail_miscalibration():
    """The reported over-tail KS is a sub-supremum of the whole-CDF KS (so always ≤ it):
    it localizes *where* the deviation lives. A self-correcting bulk bump leaves the
    over-tail clean (tail-KS ≈ 0 ≪ global); a deficit confined to the over-tail puts the
    global supremum in the tail (tail-KS ≈ global) — the alt-OVER mispricing that the
    whole-CDF gate nets away."""
    from scipy.stats import norm

    def whole_and_tail_ks(pit):
        # A standard-normal predictive scored on its own quantiles at ``pit`` has that PIT.
        frame = pd.DataFrame({"SN_Loc": 0.0, "SN_Scale": 1.0, "SN_Alpha": 0.0}, index=pit)
        return dispersion_diagnostics(frame, "SkewNormal", norm.ppf(pit), strategy="none")[:2]

    bulk = np.linspace(0.0, 1.0, 1000, endpoint=False)
    bulk[(bulk >= 0.4) & (bulk < 0.6)] = 0.4  # pile the middle fifth; CDF rejoins uniform by u=0.6
    bulk_ks, bulk_tail_ks = whole_and_tail_ks(bulk)
    assert bulk_ks > 0.15
    assert bulk_tail_ks < 0.01  # over-tail is undisturbed

    tail = np.linspace(0.0, 0.88, 1000, endpoint=False)  # no PIT mass above 0.88
    tail_ks, tail_tail_ks = whole_and_tail_ks(tail)
    assert tail_tail_ks == pytest.approx(tail_ks)  # global sup is in the tail
    assert tail_tail_ks > 0.1


def _assert_decodes_to(dumped, strategy, loc, scale):
    """The decoded predictive's quartiles are those of a skew-normal at ``loc`` and ``scale``.

    Each quantile is ``loc + scale * z`` at the row's skew, so the two fix both parameters.
    """
    from scipy.stats import skewnorm

    alpha = dumped["SN_Alpha"].to_numpy()
    for q in (0.25, 0.75):
        np.testing.assert_allclose(
            pred_ppf(dumped, "SkewNormal", q, strategy=strategy),
            skewnorm.ppf(q, alpha, loc=loc, scale=scale),
            rtol=1e-10,
        )


def test_centered_additive_decode_readds_location_offset():
    """centered_additive_mean10 PIT decode must re-add the Mean10 baseline to loc.

    Regression for the Gate-4 decode bug: the scorecard mirror returned the raw
    SN_Loc for centered strategies (correct for the location-free IQR, wrong for
    the location-sensitive PIT), mis-locating the predictive by the ~Mean10 offset
    and inflating pit_ks. Scale is still passed through unchanged for this strategy.
    """
    raw_loc = np.array([0.1, -0.2, 0.0])
    mean10 = np.array([2.4, 3.0, 1.8])  # all above the MeanYr floor; clip is a no-op
    df = pd.DataFrame(
        {
            "SN_Loc": raw_loc,
            "SN_Scale": np.array([1.5, 2.0, 1.0]),
            "SN_Alpha": np.zeros(3),
            "Mean10": mean10,
            "MeanYr": np.array([2.5, 3.1, 1.9]),
        }
    )
    _assert_decodes_to(df, "centered_additive_mean10", mean10 + raw_loc, df["SN_Scale"].to_numpy())


def test_ratio_decode_uses_persisted_denom_col():
    """Gate-4 decode must use the cell's persisted DenomCol, not a hardcoded MeanYr.

    Regression for the Gate-4 denom bug: a zero-inflated SkewNormal cell encodes (and
    serves) against MeanYr_nonzero, but the decode hardcoded MeanYr, mis-scaling its
    dispersion by MeanYr/MeanYr_nonzero into spurious under-dispersion and a false g4
    fail. The pipeline now persists DenomCol; absent it (legacy CSVs) the decode falls
    back to MeanYr, its original scoring.
    """
    raw_loc = np.array([0.4, 0.5, 0.6])
    raw_scale = np.array([0.10, 0.12, 0.14])
    meanyr = np.array([2.0, 3.0, 4.0])
    meanyr_nonzero = np.array([3.0, 4.5, 6.0])  # > MeanYr, as on a zero-inflated cell
    base = {
        "SN_Loc": raw_loc,
        "SN_Scale": raw_scale,
        "SN_Alpha": np.zeros(3),
        "MeanYr": meanyr,
        "MeanYr_nonzero": meanyr_nonzero,
    }

    _assert_decodes_to(
        pd.DataFrame({**base, "DenomCol": "MeanYr_nonzero"}),
        "ratio_meanyr",
        raw_loc * meanyr_nonzero,
        raw_scale * meanyr_nonzero,
    )
    _assert_decodes_to(pd.DataFrame(base), "ratio_meanyr", raw_loc * meanyr, raw_scale * meanyr)


def test_fit_skewnorm_dispersion_c_widens_underdispersed_symmetric():
    """A predictive half as wide as the truth must fit c ~ 2 to recover calibration.

    Symmetric case (skew=0): delta=0, so loc == mean and scaling the scale never
    moves the centre. y ~ Normal(mu, s); we hand the fitter the SAME mean but
    sigma = s/2 (under-dispersed), and the Gate-4-optimal c that makes the PIT
    Uniform is the one that restores the true scale, i.e. c ~ 2.
    """
    rng = np.random.default_rng(0)
    mu, s_true, n = 7.0, 3.0, 4000
    y = rng.normal(mu, s_true, n)
    c = fit_skewnorm_dispersion_c(np.full(n, mu), np.full(n, s_true / 2.0), np.zeros(n), y)
    assert abs(c - 2.0) < 0.25


def test_eb_gate_decode_reconstructs_served_loc_with_dumped_global_mean():
    """``centered_additive_eb_meanyr_k10`` gate decode round-trips through the dumped GlobalMean.

    SN_Loc dumps as ``served_loc − EB_prior(MeanYr, GamesPlayed, global_mean, K)``; the gate
    must add the EB prior back using the *dumped* ``GlobalMean`` (not the hardcoded 0.0 the two
    older normalizations ignore) to recover ``served_loc`` byte-for-byte. Mirrors the
    prediction-side EB decode pinned in ``tests/test_model_prob_skewnormal_decode.py``, on the
    scorecard side — without the GlobalMean read the EB prior shrinks toward 0 and the decode
    silently corrupts every PIT/IQR the gate scores.
    """
    from sportstradamus.training.baselines import get_target_normalization

    rng = np.random.default_rng(17)
    n = 16
    global_mean = 8.4
    served_loc = rng.uniform(3.0, 22.0, n)
    served_scale = rng.uniform(1.0, 5.0, n)
    skew = rng.uniform(-1.0, 2.0, n)
    meanyr = rng.uniform(2.0, 25.0, n)
    games = rng.integers(1, 80, n).astype(float)

    strat = get_target_normalization("centered_additive_eb_meanyr_k10")
    X = pd.DataFrame({"MeanYr": meanyr, "GamesPlayed": games})
    dumped = pd.DataFrame(
        {
            "SN_Loc": strat.encode_loc(served_loc, X, global_mean, "MeanYr"),
            "SN_Scale": strat.encode_scale(served_scale, X, "MeanYr"),
            "SN_Alpha": skew,
            "MeanYr": meanyr,
            "GamesPlayed": games,
            "GlobalMean": global_mean,
        }
    )

    _assert_decodes_to(dumped, "centered_additive_eb_meanyr_k10", served_loc, served_scale)
    # The EB prior was actually added back — decode is not the raw (encoded) loc.
    assert not np.allclose(served_loc, dumped["SN_Loc"].to_numpy())


# §6.1 Rung C — Gate 4 applies the whole-CDF map ``g`` to the PIT before the KS.
# The map is persisted as a constant ``PITRecalKnots`` JSON column on the scored
# test CSV (mirroring ``DenomCol``/``GlobalMean``); a cell without the column
# behaves byte-identically to a pre-Rung-C cell.

_RECAL_LOC, _RECAL_SCALE, _RECAL_ALPHA = 20.0, 5.0, 3.0


def _under_dispersed_skewnorm(n: int = 3000):
    # Served predictive is SkewNormal(loc, scale, alpha); outcomes are drawn 1.7x wider, so
    # the served PIT piles into the tails (the under-dispersion signature Gate 4 fails on).
    from scipy.stats import skewnorm

    rng = np.random.default_rng(0)
    y = skewnorm.rvs(
        _RECAL_ALPHA, loc=_RECAL_LOC, scale=_RECAL_SCALE * 1.7, size=n, random_state=rng
    )
    df = pd.DataFrame(
        {"SN_Loc": _RECAL_LOC, "SN_Scale": _RECAL_SCALE, "SN_Alpha": _RECAL_ALPHA}, index=range(n)
    )
    return df, y


def test_gate_g4_reflects_warped_pit():
    df, y = _under_dispersed_skewnorm()
    raw_ks = randomized_pit_ks(df, "SkewNormal", y, strategy=TARGET_NORM_NONE)
    # g fit on this cell's own served PIT uniformizes it, so the warped Gate-4 KS must drop.
    served_pit = randomized_pit_draws(df, "SkewNormal", y, strategy=TARGET_NORM_NONE)[0]
    blob = posthoc.fit_isotonic_pit(served_pit)
    warped = df.assign(PITRecalKnots=json.dumps(blob))
    warped_ks = randomized_pit_ks(warped, "SkewNormal", y, strategy=TARGET_NORM_NONE)
    assert warped_ks < raw_ks
    assert warped_ks < 0.05


# Double Poisson ("DPO") — DP_MU / DP_PHI param columns (the count analogue of
# NegBin's R / NB_P), gate-free family, through an end-to-end gate_row. The kernel
# itself is pinned in tests/test_double_poisson.py.

# Low-mean / near-unit-precision band — the lattice regime DPO cells live in
# (NBA PF, NHL points per the WS-3 Phase-0 screen).
_DPO_MU_RANGE = (0.5, 4.0)
_DPO_PHI_RANGE = (0.6, 1.8)


def _dpo_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Calibrated DPO frame: ``Result`` drawn from each row's own ``(mu, phi)``
    by inverse-CDF sampling, with a calibrated over-probability ``P`` and a
    coin-flip book so the priced gates all compute.
    """
    rng = np.random.default_rng(seed)
    mu = rng.uniform(*_DPO_MU_RANGE, n)
    phi = rng.uniform(*_DPO_PHI_RANGE, n)
    y = dp_ppf(rng.uniform(size=n), mu, phi)
    line = np.round(mu) + 0.5
    cdf_at_line, _ = dp_cdf_pmf(np.floor(line), mu, phi)
    return pd.DataFrame(
        {
            "MeanYr": mu,
            "Result": y,
            "EV": mu,
            "DP_MU": mu,
            "DP_PHI": phi,
            "Line": line,
            "P": 1.0 - cdf_at_line,
            "Odds": np.full(n, 0.5),
            "Date": _game_dates(n),
        }
    )


def test_gate_row_end_to_end_dpo():
    """gate_row auto-detects DP columns: analytical G4 + coverage populate and the
    calibrated frame clears the shape/bias gates through apply_thresholds."""
    row = apply_thresholds(
        gate_row(_dpo_frame(600, seed=1), "EV", league="NBA", market="PF", strategy="baseline")
    )
    assert row["g4_pit_ks"] < row["g4_pit_ks_max"]
    assert row["g4_iqr_pred"] > 0.0
    # An interval between quantiles of a count covers at least its nominal mass.
    assert 0.5 <= row["central50_coverage"] < row["central80_coverage"]
    assert row["central80_coverage"] >= 0.8
    assert row["g2_pass"] and row["g3_pass"] and row["g4_pass"]
    assert isinstance(row["ship"], bool)


# Component sums — SUM_CDF / SUM_PMF / SUM_Q10 / SUM_Q25 / SUM_Q75 / SUM_Q90
# persisted by the combo assembler in place of a closed-form family. Endpoint
# fidelity is the load-bearing pin: a frame whose endpoints were generated from
# a known family must reproduce that family's Gate-4 numbers exactly.

_SUM_STRATEGY = "ratio_meanyr"
# The gate_row keys a persisted endpoint can move. gate_row rounds to 4 dp, so the
# fidelity test pins the unrounded `dispersion_diagnostics` beside them.
_SUM_FIDELITY_KEYS = (
    "g4_pit_ks",
    "g4_tail_pit_ks",
    "g4_iqr_pred",
    "g4_iqr_true",
    "g4_iqr_ratio",
    "central50_coverage",
    "central80_coverage",
    "g5_ece_debiased",
)


def _as_component_sum(source: pd.DataFrame, dist: str, params: list[str]) -> pd.DataFrame:
    """Re-express a closed-form frame as the endpoints a component sum would persist.

    Generates the six ``SUM_*`` columns from ``source``'s own family and drops the
    family ``params``, so both frames describe one identical predictive by two
    routes: re-derived from parameters, and read back from sampled endpoints.
    """
    actual = source[ACTUAL_COL].to_numpy(dtype=float)
    cdf, pmf = pred_cdf_pmf(source, dist, actual, strategy=_SUM_STRATEGY)
    endpoints = {"SUM_CDF": cdf, "SUM_PMF": pmf}
    for q, column in COMPONENT_SUM_QUANTILE_COLUMNS.items():
        endpoints[column] = pred_ppf(source, dist, q, strategy=_SUM_STRATEGY)
    return source.drop(columns=params).assign(**endpoints)


def _skewnormal_priced_frame(n: int = 900, seed: int = 5) -> pd.DataFrame:
    """Calibrated skewed SkewNormal frame in ``ratio_meanyr`` space, priced end to end.

    ``Result`` is drawn from each row's own decoded predictive and ``P`` is that
    predictive's over-probability, so every gate computes and the decode (both loc
    and scale multiply through ``MeanYr``) is load-bearing rather than an identity.
    """
    from scipy.stats import skewnorm

    rng = np.random.default_rng(seed)
    meanyr = rng.uniform(4.0, 30.0, n)
    raw_loc = rng.uniform(0.80, 1.10, n)
    raw_scale = rng.uniform(0.25, 0.45, n)
    alpha = rng.uniform(-1.5, 2.5, n)
    loc, scale = raw_loc * meanyr, raw_scale * meanyr
    df = pd.DataFrame(
        {
            "MeanYr": meanyr,
            "Result": skewnorm.rvs(alpha, loc=loc, scale=scale, random_state=rng),
            "Blended_EV": skewnorm.mean(alpha, loc=loc, scale=scale),
            "SN_Loc": raw_loc,
            "SN_Scale": raw_scale,
            "SN_Alpha": alpha,
            "DenomCol": "MeanYr",
            "Date": _game_dates(n),
        }
    )
    df["Line"] = np.round(df["Blended_EV"]) + 0.5
    cdf_at_line, _ = pred_cdf_pmf(df, "SkewNormal", df["Line"].to_numpy(), strategy=_SUM_STRATEGY)
    df["P"] = 1.0 - cdf_at_line
    df["Odds"] = 0.5
    return df


@pytest.mark.slow
@pytest.mark.parametrize(
    ("source", "dist", "params", "pred_col", "market"),
    [
        (
            _skewnormal_priced_frame(),
            "SkewNormal",
            ["SN_Loc", "SN_Scale", "SN_Alpha"],
            "Blended_EV",
            "PRA",
        ),
        (_dpo_frame(900, seed=3), "DPO", ["DP_MU", "DP_PHI"], "EV", "PR"),
    ],
    ids=["continuous", "count"],
)
def test_persisted_endpoints_reproduce_the_family_they_were_generated_from(
    source, dist, params, pred_col, market
):
    """Endpoint fidelity: the distribution-free branch must grade a closed-form family
    identically to the family's own parameters. The count case additionally covers the
    ``SUM_PMF > 0`` path, where the seeded randomized PIT spreads each integer's jump.
    """
    endpoints = _as_component_sum(source, dist, params)
    assert infer_dist_from_columns(endpoints) == COMPONENT_SUM_DIST

    cell = {"league": "NBA", "market": market, "strategy": _SUM_STRATEGY}
    closed_form = gate_row(source, pred_col, **cell)
    persisted = gate_row(endpoints, pred_col, **cell)
    for key in _SUM_FIDELITY_KEYS:
        assert persisted[key] == pytest.approx(closed_form[key], abs=1e-9), key

    actual = source[ACTUAL_COL].to_numpy(dtype=float)
    np.testing.assert_array_equal(
        dispersion_diagnostics(endpoints, COMPONENT_SUM_DIST, actual, strategy=_SUM_STRATEGY),
        dispersion_diagnostics(source, dist, actual, strategy=_SUM_STRATEGY),
    )


def test_gate1_ship_bound_resamples_game_dates():
    # Six slates whose rows go over or under together (a shared game-level shock). The
    # model leans Over and the book Under on every row, so a slate's Brier difference
    # moves with its over rate. Resampling the 1,200 rows as independent clears the tie
    # margin; resampling the six dates does not. The oracle and pre-blend bounds resample
    # the same dates.
    rows_per_date = 200
    over_rates = [0.72, 0.66, 0.58, 0.46, 0.38, 0.32]
    over = np.concatenate([np.arange(rows_per_date) < rate * rows_per_date for rate in over_rates])
    n = len(over)
    dates = pd.date_range("2026-09-13", periods=len(over_rates), freq="7D").strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            "MeanYr": np.linspace(5.0, 15.0, n),
            "Result": np.where(over, 12.0, 9.0),
            "EV": np.full(n, 10.5),
            "Line": np.full(n, 10.5),
            "P": np.full(n, 0.55),
            "P_standalone": np.full(n, 0.55),
            "Odds": np.full(n, 0.55),  # the book's Under price, so it prices Over at 0.45
            "Date": np.repeat(dates, rows_per_date),
        }
    )
    y = over.astype(float)
    _, _, iid_hi = bootstrap_mean_ci(
        (0.55 - y) ** 2 - (0.45 - y) ** 2, np.random.default_rng(GATE_SEED)
    )
    assert iid_hi < GATE1_NONINF_MARGIN

    row = apply_thresholds(gate_row(df, "EV", league="NFL", market="yards", strategy="t"))
    assert row["g1_brier_diff_ci_hi"] > GATE1_NONINF_MARGIN
    assert not row["g1_pass"]
    assert row["g1_brier_diff_ci_hi_standalone"] == row["g1_brier_diff_ci_hi"]
    _, oracle_iid_lo, oracle_iid_hi = bootstrap_mean_ci(
        -((0.45 - y) ** 2), np.random.default_rng(GATE_SEED)
    )
    oracle_width = row["g1_brier_diff_ci_hi_oracle"] - row["g1_brier_diff_ci_lo_oracle"]
    assert oracle_width > 2 * (oracle_iid_hi - oracle_iid_lo)


def test_gate1_ship_bound_never_narrower_than_rows():
    # Three slates that mix alike: every date holds the same ten wins and ten losses for
    # the model, so each date's mean difference is the same +.004 and resampling dates
    # can only return it. That collapsed bound would pass the tie margin; the rows'
    # spread says the cell has not shown it, and the row bound holds the gate shut.
    d_win, d_loss = -0.1, 0.108
    per_date = np.repeat([d_win, d_loss], 10)
    y = np.ones(3 * len(per_date))
    p_book = np.full_like(y, 0.5)
    # With y = 1 the book's Brier is .25, so this p_model scores .25 + d: each row's
    # (model - book) difference is exactly its d.
    p_model = 1 - np.sqrt(0.25 + np.tile(per_date, 3))
    dates = np.repeat(["2026-09-13", "2026-09-20", "2026-09-27"], len(per_date))
    d = (p_model - y) ** 2 - (p_book - y) ** 2
    _, _, date_hi = bootstrap_mean_ci_clustered(d, dates, np.random.default_rng(GATE_SEED))
    assert date_hi < GATE1_NONINF_MARGIN

    mean, _lo, hi = gate1_brier_ci(p_model, p_book, y, dates)

    assert mean == pytest.approx(0.004)
    assert hi > GATE1_NONINF_MARGIN
