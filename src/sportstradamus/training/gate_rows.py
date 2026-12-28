"""Measure one cell's six ship gates from its test-set frame.

``gate_row`` runs every gate measurement on a loaded test set and returns the raw row;
``compute_gates`` is the form ``training.report`` merges into ``model_stats.parquet``, with the
thresholds applied. The measurements live in ``gate_probability``, ``gate_mean`` and
``gate_shape``; the pass/fail rules in ``gate_thresholds``.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pandas as pd

from sportstradamus.training.gate_mean import (
    _gate6_legs,
    _gate23_segment_match,
    _raw_segment_z,
    _segment_masks,
    _zero_inflated_mean,
)
from sportstradamus.training.gate_probability import (
    _book_thin,
    _brier_inputs,
    _brier_skill_score,
    _calibration_inputs,
    _ece_debias_offset,
    _gate1_brier_ci,
    _gate1_brier_ci_clustered,
    _gate5_ece_equal_mass,
    _standalone_g1_hi,
)
from sportstradamus.training.gate_shape import (
    _DECODE_FALLBACK_STRATEGY,
    _dispersion_diagnostics,
    _gate4_iqr_spread,
    _gate4_pit_ks_threshold,
)
from sportstradamus.training.gate_thresholds import apply_thresholds
from sportstradamus.training.model_strategy import parse_controls, validate_strategy_frame
from sportstradamus.training.predictive import _infer_dist_from_columns
from sportstradamus.training.ship_config import STAT_META_PATH, TARGET_NORM_NONE, load_stat_meta
from sportstradamus.training.testset import ACTUAL_COL

# Ship gates (see docs/ship_gate.md). The promotion lifecycle is a 2x2:
# (set first baseline | supersede incumbent) x (research->devel offline |
# devel->main live).
#
#   * research -> devel, set baseline: the SIX offline gates computed here —
#     Gate 1 Brier-vs-book paired bootstrap over whole game dates (a slate's rows share
#     game-level shocks; the row bound stays the floor), Gates 2/3 star/bench bias-vs-spread
#     match (denominator = segment σ, NOT σ/sqrt(N) — SE collapses on large-N
#     low-variance bench segments), Gate 4 randomized-PIT KS (the IQR ratio stays a
#     diagnostic), Gate 5 equal-mass ECE, Gate 6 the anti-shrinkage OR of three legs.
#     The per-cell metrics (plus an "oracle" bound) land on the wide
#     ``model_stats.parquet`` row via :func:`compute_gates`; ``apply_thresholds``
#     wires the strict starter pass/fail. Cells with no book Odds, or with no sportsbook
#     (authentic) quote — a pick'em-only cell has none — leave Gate 1 blank; the ship
#     convention is that a blank Gate 1 auto-passes — no book to beat, model wins by
#     default. Sportsbook quotes below the cluster floor also leave it blank, but that cell
#     is book-thin (``g1_book_thin``) and fails Gate 1 (I6d's w guard). Gate 5 (model-only
#     calibration) does NOT use Odds, so it still computes for those cells; Gate 5 blank
#     means "couldn't compute" (no P or no Line), not auto-pass.
#   * research -> devel, supersede: pass all six + a paired Brier CI (current-new,
#     95% CI excludes 0 in the new model's favor) + a paired Sharpe improvement on a
#     backdated Kelly sim (supersede_verdict, diff mode).
#   * devel -> main: the live Gate 2 of training/graduation.py (`ship graduation`).

# The ship gates score the fused ``Blended_EV`` — what the parlay actually drafts — so Gates
# 2/3 see the number that is bet: the training report, the sweep and the confirm walk all
# score this column, and the scorecard CLI / A-B defaults to it so a scorecard reflects the
# shipping decision rather than the raw model's pre-fusion compression. The raw-model-EV view
# stays available via ``--pred-col EV`` and is always reported alongside as
# ``g2_star_z_raw`` / ``g3_bench_z_raw``.
SHIP_PRED_COL = "Blended_EV"


def _round_gate_value(v: float | None) -> float | None:
    """Round to 4 dp; map None / non-finite to a blank CSV cell."""
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), 4)


@functools.lru_cache(maxsize=1)
def _cached_stat_meta() -> dict:
    """Memoize raw stat_meta so a full-audit loop hits disk once."""
    return load_stat_meta(Path(str(STAT_META_PATH)))


def _resolve_decode_strategy(league: str, market_stem: str) -> str:
    """Look up the per-cell training strategy for a SkewNormal decode mirror.

    ``market_stem`` is the file-slug form (e.g. ``fantasy-points-prizepicks``)
    that lives in the test_set CSV name; ``stat_meta.json`` keys are the raw
    market names with spaces, so we reverse the hyphenation done by
    :func:`helpers.io.market_file_slug`.

    Reads the strategy straight from ``stat_meta.json`` rather than the
    ship-config projection: :func:`load_ship_config` collapses every withheld
    cell to the ``WITHHELD`` sentinel, which hides the ``ratio_meanyr``
    transform the cell actually trained under and leaves the g4 IQR decode in
    normalized ratio-units. A ``none`` value means the cell trained under the
    historic ``ratio_meanyr`` fallback (see
    ``ship_config.resolve_flag_target_normalization``).
    """
    market_with_spaces = market_stem.replace("-", " ")
    target_norm = (
        _cached_stat_meta()
        .get(league, {})
        .get(market_with_spaces, {})
        .get("target_normalization", TARGET_NORM_NONE)
    )
    return _DECODE_FALLBACK_STRATEGY if target_norm == TARGET_NORM_NONE else target_norm


def _signed_decode_strategy(df: pd.DataFrame) -> str | None:
    identity, _ = validate_strategy_frame(df)
    if identity is None:
        return None
    return parse_controls(identity.controls_json).get("normalization", TARGET_NORM_NONE)


def _decode_strategy_for_frame(df: pd.DataFrame, league: str = "", market: str = "") -> str | None:
    signed = _signed_decode_strategy(df)
    if signed is not None:
        return signed
    if league and market:
        return _resolve_decode_strategy(league, market.replace(" ", "-"))
    return None


def gate_row(
    df: pd.DataFrame,
    pred_col: str,
    *,
    league: str,
    market: str,
    strategy: str,
    decode_strategy: str | None = None,
    prior_g6_fired: bool | None = None,
) -> dict[str, object]:
    """Compute the offline ship gates for one cell — a model row plus an oracle row.

    The oracle assumes the model predicted the true score exactly (``pred = Result``;
    over-probability = the outcome label, 0.5 at a tie), giving each gate's idealistic
    bound: Gate 1 diff = -book Brier, Gates 2/3 ``z = 0``, Gate 4 ratio ``1.0``, Gate 5
    ``ece = 0``. The σ / IQR_true denominators equal the model row, so the oracle
    columns size each gate's natural threshold. Measurement-only — no pass/fail. Gate
    1 is **blank when ``Odds`` is missing or the priced rows fall below the cluster
    floor**; the ship convention is that a blank Gate 1 **auto-passes** when there is
    no book to beat, but ``g1_book_thin`` flags sportsbook rows below the floor, whose
    blank fails. Gate 5 needs only ``P`` + ``Line`` (not ``Odds``), so it still
    computes for book-unpriced cells; a blank Gate 5 means "couldn't compute" (no P or
    no Line), NOT auto-pass.
    """
    # style: allow-complexity — identity check, then one blank-input branch per gate block
    identity, _ = validate_strategy_frame(df)
    if identity is not None:
        same_league = not league or league == identity.league
        same_market = not market or market.replace(" ", "-") == identity.market.replace(" ", "-")
        if not (same_league and same_market):
            raise ValueError("scorecard cell does not match the generic model-strategy identity")
        league = league or identity.league
        market = market or identity.market
    actual = df[ACTUAL_COL].to_numpy()
    pred = df[pred_col].to_numpy()
    bias_pred = _zero_inflated_mean(df, pred)
    star_mask, bench_mask = _segment_masks(df)

    # Gates 2/3 — model on the fused mean (pred_col is Blended_EV in production); the
    # oracle (pred = actual) zeroes abs_diff / z, sigma unchanged. The raw-EV view rides
    # along as a reported diagnostic so the model-compression signal isn't masked by fusion.
    g2_pred, g2_true, g2_abs, g2_sigma, g2_z = _gate23_segment_match(bias_pred, actual, star_mask)
    _, _, _, _, g2_z_oracle = _gate23_segment_match(actual, actual, star_mask)
    g3_pred, g3_true, g3_abs, g3_sigma, g3_z = _gate23_segment_match(bias_pred, actual, bench_mask)
    _, _, _, _, g3_z_oracle = _gate23_segment_match(actual, actual, bench_mask)
    g2_z_raw, g3_z_raw = _raw_segment_z(df, actual, star_mask, bench_mask)

    # Gate 4 — randomized-PIT KS-uniformity of the predictive CDF (whole-distribution
    # calibration; the worst-case alt-line mispricing), with its per-cell threshold. The
    # IQR-ratio + central-interval coverage ride along as reported diagnostics — coverage
    # names the direction (under/over-dispersion) the KS scalar can't. All route through the
    # per-row distribution params, so they're blank on legacy/synthetic frames that lack
    # them. ``decode_strategy`` is the persisted training normalization (signed CSV
    # controls, or stat_meta for an identity-absent legacy frame); ``strategy`` is only
    # the run label kept for the row.
    g4_dist = _infer_dist_from_columns(df)
    decode_for_g4 = decode_strategy or strategy
    g_pit_ks = g_tail_pit_ks = g_cov50 = g_cov80 = None
    if g4_dist is not None:
        g4_iqr_pred, g4_iqr_true, g4_ratio = _gate4_iqr_spread(
            actual, pred, df=df, dist=g4_dist, strategy=decode_for_g4
        )
        g_pit_ks, g_tail_pit_ks, g_cov50, g_cov80 = _dispersion_diagnostics(
            df, g4_dist, actual, strategy=decode_for_g4
        )
    else:
        g4_iqr_pred, g4_iqr_true, g4_ratio = _gate4_iqr_spread(actual, pred)
    g4_pit_ks_max = _gate4_pit_ks_threshold(len(df))
    _, _, g4_ratio_oracle = _gate4_iqr_spread(actual, actual)

    # Gate 1 — paired Brier vs book (the wider of the row and game-date bootstraps). Needs
    # Odds, plus Date once priced; blank ⇒ "no book to beat, model wins by default" unless the
    # book is thin (the convention is doc'd at the module header and applied at
    # verdict-wiring time). Oracle p_model = y (the label itself, 0.5 at a tie).
    brier_in = _brier_inputs(df)
    if brier_in is None:
        g1_mean = g1_lo = g1_hi = g1_mean_o = g1_lo_o = g1_hi_o = bss = None
        g1_clustered_hi = g1_standalone_hi = None
    else:
        p_model_b, p_book, y_b, priced_index = brier_in
        dates = df.loc[priced_index, "Date"].to_numpy()
        g1_mean, g1_lo, g1_hi = _gate1_brier_ci(p_model_b, p_book, y_b, dates)
        g1_mean_o, g1_lo_o, g1_hi_o = _gate1_brier_ci(y_b, p_book, y_b, dates)
        bss = _brier_skill_score(df)
        g1_clustered_hi = None
        if "Player" in df.columns:
            g1_clustered_hi = _gate1_brier_ci_clustered(
                p_model_b, p_book, y_b, df.loc[priced_index, "Player"].to_numpy()
            )[2]
        g1_standalone_hi = _standalone_g1_hi(df, p_book, y_b, priced_index, dates)

    # Gate 5 — model-only calibration. Needs P + Line (NOT Odds) — Gate 5 checks the
    # model's probabilities against outcomes; the book doesn't enter. Blank only if
    # P or Line is missing entirely; that's "couldn't compute", NOT auto-pass.
    cal_in = _calibration_inputs(df)
    if cal_in is None:
        g5_ece = g5_ece_o = g5_ece_db = g5_ece_db_o = g5_ece_bias = None
    else:
        p_model_c, y_c = cal_in
        g5_ece = _gate5_ece_equal_mass(p_model_c, y_c)
        g5_ece_o = _gate5_ece_equal_mass(y_c, y_c)
        # Roelofs (2022) bias-correction. Per the lifecycle gate audit the
        # raw equal-mass ECE falsely fails ~45% of perfectly calibrated
        # NFL-N≈240 cells; the debiased variant is the one apply_thresholds
        # actually checks. The model-row offset uses the model's own
        # probabilities; the oracle row uses ``p = y``, deterministic off a tie,
        # so its null offset is only the coin-flip noise of its tie rows.
        g5_ece_bias = _ece_debias_offset(p_model_c)
        g5_ece_db = (
            float(g5_ece - g5_ece_bias)
            if np.isfinite(g5_ece) and np.isfinite(g5_ece_bias)
            else g5_ece
        )
        oracle_bias = _ece_debias_offset(y_c)
        g5_ece_db_o = (
            float(g5_ece_o - oracle_bias)
            if np.isfinite(g5_ece_o) and np.isfinite(oracle_bias)
            else g5_ece_o
        )

    g6 = _gate6_legs(df, pred_col, league=league, prior_g6_fired=prior_g6_fired)

    r = _round_gate_value
    return {
        "league": league,
        "market": market,
        "strategy": strategy,
        "n_rows": len(df),
        "g1_brier_diff_mean": r(g1_mean),
        "g1_brier_diff_ci_lo": r(g1_lo),
        "g1_brier_diff_ci_hi": r(g1_hi),
        "g1_brier_diff_mean_oracle": r(g1_mean_o),
        "g1_brier_diff_ci_lo_oracle": r(g1_lo_o),
        "g1_brier_diff_ci_hi_oracle": r(g1_hi_o),
        "g1_clustered_ci_hi": r(g1_clustered_hi),
        "g1_brier_diff_ci_hi_standalone": r(g1_standalone_hi),
        "g1_brier_skill_score": r(bss),
        "g1_book_thin": _book_thin(df),
        "g2_star_pred_mean": r(g2_pred),
        "g2_star_true_mean": r(g2_true),
        "g2_star_abs_diff": r(g2_abs),
        "g2_star_sigma": r(g2_sigma),
        "g2_star_z": r(g2_z),
        "g2_star_z_oracle": r(g2_z_oracle),
        "g2_star_z_raw": r(g2_z_raw),
        "g3_bench_pred_mean": r(g3_pred),
        "g3_bench_true_mean": r(g3_true),
        "g3_bench_abs_diff": r(g3_abs),
        "g3_bench_sigma": r(g3_sigma),
        "g3_bench_z": r(g3_z),
        "g3_bench_z_oracle": r(g3_z_oracle),
        "g3_bench_z_raw": r(g3_z_raw),
        "g4_pit_ks": r(g_pit_ks),
        "g4_pit_ks_max": r(g4_pit_ks_max),
        "g4_tail_pit_ks": r(g_tail_pit_ks),
        "g4_iqr_pred": r(g4_iqr_pred),
        "g4_iqr_true": r(g4_iqr_true),
        "g4_iqr_ratio": r(g4_ratio),
        "g4_iqr_ratio_oracle": r(g4_ratio_oracle),
        "central50_coverage": r(g_cov50),
        "central80_coverage": r(g_cov80),
        "g5_ece": r(g5_ece),
        "g5_ece_oracle": r(g5_ece_o),
        "g5_ece_null_bias": r(g5_ece_bias),
        "g5_ece_debiased": r(g5_ece_db),
        "g5_ece_debiased_oracle": r(g5_ece_db_o),
        **{k: r(v) for k, v in g6.items()},
    }


# Identity columns gate_row attaches that the inline caller already owns on
# the row it's merging into — strip them off in compute_gates so the merge
# can't fight the parent row over (league, market).
_GATE_ROW_IDENTITY_KEYS = ("league", "market", "strategy")


def compute_gates(
    test_set_df: pd.DataFrame,
    *,
    league: str,
    market: str,
    strategy: str = "meditate",
    pred_col: str = SHIP_PRED_COL,
    prior_g6_fired: bool | None = None,
) -> dict[str, object]:
    """Per-cell ship-gate column dict for inline use by ``training.report``.

    Wraps :func:`gate_row` + :func:`apply_thresholds`, strips the identity
    fields the parent row already owns, and renames ``n_rows`` to
    ``n_validation`` so the merge into the wide stats row uses the column
    name the parquet schema documents.

    Args:
        test_set_df: A frame produced by :func:`load_test_set`.
        league: League code (``"NBA"``, ``"NFL"``, ...).
        market: Market name in either slug (``"rushing-tds"``) or
            human-readable (``"rushing tds"``) form. Spaces are converted
            to hyphens before the per-cell training-strategy lookup.
        strategy: Run label written into the row's ``strategy`` field
            before it's stripped. Defaults to ``"meditate"`` so the inline
            caller doesn't have to think about a label that's never read.
        pred_col: Predicted-mean column to evaluate (``"Blended_EV"`` = fused ship gate; ``"EV"`` = raw model).
        prior_g6_fired: Whether the recent-form leg fired on the prior run, seeding the Gate-6
            anchor hysteresis. ``None`` (no prior / cold start) judges at the fire-on threshold.

    Returns:
        Dict carrying every gate measurement, oracle bound, per-gate
        ``g{1..6}_pass`` flag, and the overall ``ship`` verdict. Excludes
        ``league``, ``market``, ``strategy``; renames ``n_rows`` →
        ``n_validation``.
    """
    market_stem = market.replace(" ", "-")
    decode_strategy = _decode_strategy_for_frame(test_set_df, league, market_stem)
    row = apply_thresholds(
        gate_row(
            test_set_df,
            pred_col,
            league=league,
            market=market_stem,
            strategy=strategy,
            decode_strategy=decode_strategy,
            prior_g6_fired=prior_g6_fired,
        )
    )
    gate_only = {k: v for k, v in row.items() if k not in _GATE_ROW_IDENTITY_KEYS}
    if "n_rows" in gate_only:
        gate_only["n_validation"] = gate_only.pop("n_rows")
    return gate_only


def write_gate_scorecard(rows: list[dict[str, object]], out_path: Path) -> pd.DataFrame:
    """Write the per-cell six-gate scorecard snapshot to CSV, one row per cell.

    Overwrites ``out_path`` each call — a *snapshot* of the latest audit (the six
    gate metrics, the oracle bound, and the per-gate ``*_pass`` flags + overall
    ``ship``), distinct from the append-only run log. Rows are sorted by
    ``(league, market)`` for a stable git diff. Caller pre-applies thresholds via
    :func:`apply_thresholds` so the ``ship`` column is always present on rows.
    """
    df = pd.DataFrame(rows).sort_values(["league", "market"]).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    return df
