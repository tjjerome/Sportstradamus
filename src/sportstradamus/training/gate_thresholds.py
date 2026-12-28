"""Pass/fail thresholds for the six ship gates, and a cell's slack against them.

A gate row carries raw measurements. ``apply_thresholds`` turns them into the per-gate verdicts
and the ship decision; ``min_gate_slack`` says how far the worst gate sits from its threshold,
which is what the strategy sweep ranks corners by. See ``docs/ship_gate.md``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

# Strict starter thresholds for the research->devel set-baseline gate (see
# docs/ship_gate.md). The gate row carries the raw measurements; these set
# pass/fail. A cell ships (research -> devel) iff all six pass.
#   G1 ci_hi  < δ    : non-inferiority — 95% CI upper bound below the statistical-tie
#                      margin δ (ensemble Brier at most δ worse than the book: a tight
#                      tie or a win passes; wildly-worse and underpowered-wide-CI fail)
#   G2 star  z < 0.5 : top-mean-decile bias under half the segment's stdev of outcomes
#   G3 bench z < 0.5 : bottom-quartile bias under half the segment's stdev of outcomes
#   G4 pit_ks < max(δ, 1.36/√n): randomized-PIT KS-uniformity of the predictive CDF —
#                      the worst-case alt-line probability mispricing — under the larger of
#                      the δ effect-size floor and the cell's KS sampling-noise floor
#   G5 ece    < 0.075: 10-bin equal-mass ECE under 7.5% (Roelofs-debiased: raw - null bias offset)
#   G6 three legs    : (all cells) stable top-MeanYr pred / recent form, clustered-CI upper bound
#                      at/above the causal real-game floor — catches the mean-regression the
#                      holdout-scored G1-G5 are blind to; corr anchor scopes this leg, anchor-miss
#                      auto-pass — plus the CITL-under and count-bench over legs (_gate6_passes)
# G1 ships on the tie margin (intent: "ensemble at least as good as the book"); the
# stricter ci_hi < 0 (model provably beats the book) is retained as the reported,
# non-decisive ``g1_has_edge`` flag for sizing/prioritization. G2/G3 score the FUSED
# ``Blended_EV`` (what the parlay actually drafts); the raw-``EV`` model-compression view
# rides along as reported ``g2_star_z_raw`` / ``g3_bench_z_raw``.
_GATE1_NONINF_MARGIN: float = 0.005  # ~2% of the ~0.25 book Brier (~1 SE): max ensemble-vs-book Brier degradation called a tie
_GATE1_CI_HI_MAX: float = 0.0  # reported-only g1_has_edge threshold (provable superiority)
_GATE2_STAR_Z_MAX: float = 0.5
_GATE3_BENCH_Z_MAX: float = 0.5
_SHIP_GATES: tuple[str, ...] = ("g1", "g2", "g3", "g4", "g5", "g6")

_GATE5_ECE_MAX: float = 0.075

# Tie band below the floor (~the house vig; the g4 delta=0.05 scale): a stable-star CI within
# this of the floor is a statistical tie, not over-shrinkage.
_GATE6_MARGIN: float = 0.03


def _g1_within_tie_margin(hi: float | None) -> bool:
    """Gate-1 ship test (non-inferiority): the paired-Brier CI upper bound sits below
    the statistical-tie margin :data:`_GATE1_NONINF_MARGIN` — i.e. we are 95%
    confident the fused ensemble's Brier is at most ``δ`` worse than the book's. A
    tight tie or a win passes; a wildly-worse or underpowered (wide-CI) cell fails. A
    blank bound (no ``Odds``, or no sportsbook row) auto-passes — there is no book to
    beat.
    """
    return hi is None or hi < _GATE1_NONINF_MARGIN


def _below_zero_ci_bound(hi: float | None) -> bool:
    """Reported ``g1_has_edge`` flag: the CI upper bound is below 0 (the model
    *provably* beats the book), not merely within the tie margin. Non-decisive — the
    ship gate is :func:`_g1_within_tie_margin`.

    ``hi`` is stored rounded to 4 dp and round() keeps the sign bit, so a
    genuinely-negative bound in (-5e-5, 0) — e.g. receiving-yards' -0.00004 — lands on
    -0.0, where a plain ``-0.0 < 0.0`` is False. A negative-signed zero still beat the
    book, so treat it as below the bound. A blank bound (no ``Odds``, or no sportsbook
    row) is True — no book to beat.
    """
    if hi is None:
        return True
    return hi < _GATE1_CI_HI_MAX or (hi == 0.0 and bool(np.signbit(hi)))


def _gate6_passes(row: Mapping[str, object]) -> bool:
    """Gate-6 ship test: pass iff none of the three one-sided legs fires. Each leg auto-passes when
    blank (not applicable / untestable) — the deliberate blank-is-pass, unlike g2-g5.

    * recent-form: ``star_ci_hi`` (CI UB of ``Σpred/ΣMean10``) at/above ``star_ref − margin``.
    * CITL-under: ``citl_ci_hi`` (UB of ``Σpred/ΣResult``) at/above ``1 − margin``.
    * over: ``over_ci_lo`` (LB of bench ``Σpred/ΣResult``) at/below ``1 + margin``.
    """
    star_hi, star_ref = row.get("g6_star_ci_hi"), row.get("g6_star_ref")
    citl_hi = row.get("g6_citl_ci_hi")
    over_lo = row.get("g6_over_ci_lo")
    recent_ok = star_hi is None or star_ref is None or star_hi >= star_ref - _GATE6_MARGIN
    citl_ok = citl_hi is None or citl_hi >= 1.0 - _GATE6_MARGIN
    over_ok = over_lo is None or over_lo <= 1.0 + _GATE6_MARGIN
    return recent_ok and citl_ok and over_ok


def recent_form_fired(row: Mapping[str, object]) -> bool:
    """Whether the recent-form leg flagged this cell on the row's run. Seeds Gate-6 hysteresis from
    the prior ``model_stats`` row using ``g6_star_ci_hi``/``g6_star_ref`` (columns that predate this
    rework, so the first run after it lands is still seeded — cold-start safe).
    """
    hi, ref = row.get("g6_star_ci_hi"), row.get("g6_star_ref")
    return hi is not None and ref is not None and hi < ref - _GATE6_MARGIN


def apply_thresholds(row: dict[str, object]) -> dict[str, object]:
    """Augment a :func:`gate_row` row with per-gate ``*_pass`` flags + overall ``ship``.

    Gate 1 is a non-inferiority test (:data:`_GATE1_NONINF_MARGIN`); ``g1_has_edge``
    reports the stricter provable-superiority result without gating on it. Blank-cell
    semantics — distinct because the gates fail for different structural reasons:

    * Gate 1 blank on a book-less cell (no ``Odds``, or no sportsbook row):
      **auto-pass** — no book to beat, model wins by default. The only "no book
      data" auto-pass. A book-thin cell (``g1_book_thin``: sportsbook rows below the
      cluster floor) **fails** Gate 1 and ``g1_has_edge`` instead.
    * Gate 2/3/5 blank: **fail** — the cell couldn't compute the gate (e.g. missing
      ``P`` / ``Line``), and we don't credit the model for absence of evidence.
    * Gate 4 blank (no per-row distribution params ⇒ no ``g4_pit_ks``): **fail** — the
      predictive-shape gate is undefined without the persisted distribution, and we don't
      credit the model for absence of evidence.
    """
    out = dict(row)
    book_thin = out.get("g1_book_thin", False)
    g1_pass = not book_thin and _g1_within_tie_margin(out.get("g1_brier_diff_ci_hi"))
    g2 = out.get("g2_star_z")
    g2_pass = g2 is not None and g2 < _GATE2_STAR_Z_MAX
    g3 = out.get("g3_bench_z")
    g3_pass = g3 is not None and g3 < _GATE3_BENCH_Z_MAX
    g4 = out.get("g4_pit_ks")
    g4_max = out.get("g4_pit_ks_max")
    g4_pass = g4 is not None and g4_max is not None and g4 < g4_max
    # Gate 5 reads the Roelofs-debiased ECE (raw - null offset). Falls back
    # to raw ECE if the debiased column is absent (synthetic golden frames).
    g5 = out.get("g5_ece_debiased", out.get("g5_ece"))
    g5_pass = g5 is not None and g5 < _GATE5_ECE_MAX
    # Gate 6 (anti-shrinkage): pass iff none of the three one-sided legs fires; each blank leg is a
    # "not applicable" auto-pass, the opposite of the g2-g5 blank-is-fail convention.
    g6_pass = _gate6_passes(out)
    out["g1_pass"] = g1_pass
    out["g1_has_edge"] = not book_thin and _below_zero_ci_bound(out.get("g1_brier_diff_ci_hi"))
    out["g2_pass"] = g2_pass
    out["g3_pass"] = g3_pass
    out["g4_pass"] = g4_pass
    out["g5_pass"] = g5_pass
    out["g6_pass"] = g6_pass
    out["ship"] = all((g1_pass, g2_pass, g3_pass, g4_pass, g5_pass, g6_pass))
    return out


def _normalized_gate_slack(value: float | None, threshold: float) -> float:
    """Headroom of one upper-bounded gate in units of its own threshold: ``(threshold - value) /
    threshold`` (positive ⇒ passing). A ``None`` value is a hard fail (the gate couldn't compute),
    so it returns ``-inf`` and binds the minimum.
    """
    return -np.inf if value is None else (threshold - value) / threshold


def min_gate_slack(row: dict[str, object]) -> float:
    """Single continuous ship-margin scalar: the minimum per-gate headroom across the six gates,
    each normalized to its own threshold so they compare. ``> 0`` ⇔ every gate passes with room,
    and the value is the binding (tightest) gate's fractional headroom.

    The combination search maximizes this over ``(normalization, loss, calibration-mode)``: it is
    a *ranking* signal only — the authoritative ship decision is :func:`apply_thresholds` on the
    real-HPO scorecard. A blank Gate 1 (no book) or Gate 6 (off-cohort / untestable) auto-passes
    and so does not bind; a book-thin Gate 1 (``g1_book_thin``) and blank Gate 2/3/4/5 are hard
    fails (``-inf``).
    """
    hi = row.get("g1_brier_diff_ci_hi")
    if row.get("g1_book_thin"):
        g1_slack = -np.inf
    elif hi is None:
        g1_slack = np.inf
    else:
        g1_slack = (_GATE1_NONINF_MARGIN - hi) / _GATE1_NONINF_MARGIN
    g4, g4_max = row.get("g4_pit_ks"), row.get("g4_pit_ks_max")
    # Gate 6 auto-pass (blank leg) never binds (+inf). recent-form / CITL are lower-bounded (the
    # value must clear a floor, so headroom is value − floor); over is upper-bounded.
    star_hi, star_ref = row.get("g6_star_ci_hi"), row.get("g6_star_ref")
    citl_hi = row.get("g6_citl_ci_hi")
    over_lo = row.get("g6_over_ci_lo")
    return min(
        g1_slack,
        _normalized_gate_slack(row.get("g2_star_z"), _GATE2_STAR_Z_MAX),
        _normalized_gate_slack(row.get("g3_bench_z"), _GATE3_BENCH_Z_MAX),
        -np.inf if g4 is None or g4_max is None else (g4_max - g4) / g4_max,
        _normalized_gate_slack(row.get("g5_ece_debiased", row.get("g5_ece")), _GATE5_ECE_MAX),
        np.inf
        if star_hi is None or star_ref is None
        else (star_hi - (star_ref - _GATE6_MARGIN)) / (star_ref - _GATE6_MARGIN),
        np.inf if citl_hi is None else (citl_hi - (1.0 - _GATE6_MARGIN)) / (1.0 - _GATE6_MARGIN),
        np.inf if over_lo is None else _normalized_gate_slack(over_lo, 1.0 + _GATE6_MARGIN),
    )
