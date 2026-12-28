"""Score one trained corner through the production ship gates.

``_score_corner`` loads a corner's dump and runs ``gate_row`` and ``apply_thresholds`` on it,
the code production ships on, with no re-fit on the scored rows. ``_run_and_score`` trains the
corner first and records a failed training as a non-shipping row, so one bad corner never
loses a cell's board.
"""

import pathlib
import signal
import subprocess
import time

import pandas as pd

from sportstradamus.training.gate_rows import gate_row
from sportstradamus.training.gate_thresholds import apply_thresholds, min_gate_slack
from sportstradamus.training.model_strategy.identity import (
    InactiveStrategyArtifactError,
    build_artifact_identity,
    validate_strategy_artifacts,
)
from sportstradamus.training.model_strategy.registry import (
    StrategySpec,
    controls_json,
    corner_fingerprint,
    get_strategy,
)
from sportstradamus.training.model_strategy.sweep_cells import _cell_context
from sportstradamus.training.model_strategy.sweep_trials import (
    _MEDITATE_TRIAL_TIMEOUT_S,
    _decode_strategy,
    _dump_paths,
    _run_deterministic_meditate,
)
from sportstradamus.training.testset import load_test_set

_SHIP_PRED_COL = "Blended_EV"

# The six offline ship gates (value + pass); a corner ships iff all pass. Mirrors
# gate_thresholds._SHIP_GATES — apply_thresholds sets `ship` and min_gate_slack folds in all six.
_GATES: tuple[str, ...] = ("g1", "g2", "g3", "g4", "g5", "g6")

# A retrain corner can error mid-sweep — an invalid family/loss combo for the cell's data-driven
# dist (e.g. a SkewNormal `dist_training_loss=crps` corner on a low-mean cell the pipeline trains as
# ZINB), a timeout, or a numerical blow-up. A sweep over hundreds of corners records the bad one
# non-shipping and continues rather than losing the whole board; -inf slack sorts it last and keeps
# it out of every ship/candidate filter.
_FAILED_CORNER_SLACK: float = float("-inf")

# Deterministic trials rank on the holdout-blind cross-fit frame (meditate --holdout-blind), never
# on the rows the ship gate scores. The marker rides every row so the 1161 legacy rows — same gate
# columns, different frame — cannot be mistaken for it: they carry <NA> and are admitted neither to
# the corner cache nor to confirm's nomination lane.
EVAL_SPLIT_CROSSFIT: str = "crossfit_validation"
# The nominee ledger's other half: a canonical run's verdict on the ship holdout, read once per
# cell. A ledger row that predates the column was such a read, so a blank reads as this.
EVAL_SPLIT_TEST: str = "test"


def _score_corner(
    league: str,
    market: str,
    corner: dict[str, str],
    spec: StrategySpec,
    csv_path: pathlib.Path,
    mdl_path: pathlib.Path,
) -> dict[str, object]:
    """Score a trained corner's dump through the honest production gate.

    The dump's distribution is inferred from its columns (SkewNormal vs the count R/NB_P/Gate
    triple), so one gate path scores both families; ``decode_strategy`` is the swept SN
    normalization or the canonical no-transform count value. ``dispersion_cal`` / ``skew_cal`` are read
    from the pickle for context only (a count cell dumps ``skew_cal`` absent → 0.0).

    The paths are the caller's: the sweep's deterministic dump (:func:`_dump_paths`), or the
    confirm walk's blind full-HPO sandbox. Both hold cross-fit validation rows, so one scorer ranks
    both.
    """
    df = load_test_set(csv_path, _SHIP_PRED_COL)
    filedict = pd.read_pickle(mdl_path)
    context = _cell_context(league, market)
    artifact_identity = validate_strategy_artifacts(
        spec,
        corner,
        df,
        filedict,
        league=league,
        market=market,
        matrix_hash=str(context.matrix_sha256),
    )
    decode = _decode_strategy(corner)
    row = apply_thresholds(
        gate_row(
            df,
            _SHIP_PRED_COL,
            league=league,
            market=market,
            strategy=decode,
            decode_strategy=decode,
        )
    )
    return {
        **corner,
        "slack": min_gate_slack(row),
        "ships": bool(row.get("ship")),
        # All six gates (value + pass) so a corner's cost on any gate — g1 Brier non-inferiority,
        # g4 PIT-KS dispersion, g5 ECE, g6 anti-shrinkage — is visible on the board.
        "g1_pass": bool(row.get("g1_pass")),
        "g1_brier_diff_ci_hi": row.get("g1_brier_diff_ci_hi"),
        "g1_brier_diff_ci_hi_standalone": row.get("g1_brier_diff_ci_hi_standalone"),
        "g1_brier_skill": row.get("g1_brier_skill_score"),
        # The corner's fitted blend weight, so a book-lean corner (w at the 0.05 floor) is
        # distinguishable from a model-driven one when reading its gate values.
        "model_weight": filedict.get("weight"),
        "n_authentic_validation": filedict["diagnostics"]["n_authentic_validation"],
        "g2_pass": bool(row.get("g2_pass")),
        "g2_star_z": row.get("g2_star_z"),
        "g3_pass": bool(row.get("g3_pass")),
        "g3_bench_z": row.get("g3_bench_z"),
        "g4_pass": bool(row.get("g4_pass")),
        "g4_pit_ks": row.get("g4_pit_ks"),
        "g4_pit_ks_max": row.get("g4_pit_ks_max"),
        "g5_pass": bool(row.get("g5_pass")),
        "g5_ece_debiased": row.get("g5_ece_debiased"),
        "g6_pass": bool(row.get("g6_pass")),
        "central50_coverage": row.get("central50_coverage"),
        "dispersion_cal": filedict.get("dispersion_cal", 1.0),
        "skew_cal": filedict.get("skew_cal") or 0.0,
        "n": row.get("n_rows"),
        "matrix_hash": context.matrix_sha256,
        "split_fingerprint": artifact_identity.split_fingerprint,
        "eval_split": EVAL_SPLIT_CROSSFIT,
    }


def _failed_gates(row: object) -> list[str]:
    """The scored gates a corner fails (empty when it ships). Accepts a dict or a DataFrame row."""
    return [g for g in _GATES if not row.get(f"{g}_pass", True)]


def _verdict(row: object) -> str:
    """``SHIP`` or ``KILL: g4 g5`` naming the failing gates — the human-scannable corner outcome."""
    if row.get("ships"):
        return "SHIP"
    failed = _failed_gates(row)
    return "KILL: " + " ".join(failed) if failed else "KILL"


def _run_and_score(
    league: str,
    market: str,
    strategy_slug: str,
    corner: dict[str, str],
    timeout_s: int = _MEDITATE_TRIAL_TIMEOUT_S,
) -> dict[str, object]:
    """Train the ``corner`` retrain trial and score it; tag the row with its family.

    Calibration is not re-fit here: the dump already carries the pipeline's cross-fit
    out-of-fold calibration, and :func:`_score_corner` reads it off the dump via the production
    :func:`gate_rows.gate_row` — no test re-fit. The dump is keyed by subdir, so scoring right after
    this trial's train — before the next sequential trial overwrites it — keeps the loss/mode axes
    honest without a per-corner dump path (which is also why the sweep always retrains rather than
    reusing a dump). A corner whose meditate errors or times out is caught and returned as a
    non-shipping row (:data:`_FAILED_CORNER_SLACK`) naming the exception in ``failure``, so one bad
    corner never aborts the board — and, cached under its fingerprint, so a resumed run never
    retrains a reliable crash. Display is the caller's: :class:`SearchProgress` renders the row.

    An interrupt is the one failure that is not the corner's fault. SIGINT reaches the whole process
    group, so a Ctrl-C lands on the child as a signal death while the pool's worker threads keep
    running; recording that as a failed corner would write a row per in-flight cell and cache it, and
    ``--resume`` would then never retrain any of them.
    """
    spec = get_strategy(strategy_slug)
    context = _cell_context(league, market)
    identity = build_artifact_identity(
        spec.slug,
        league,
        market,
        corner,
        matrix_hash=context.matrix_sha256,
    )
    # Spans the archive-lock back-off too (up to _LOCK_RETRY_WAITS_S of sleep), which is what an ETA
    # built from these samples needs to include — that wait is real time the operator waits.
    start = time.monotonic()
    try:
        _run_deterministic_meditate(league, market, corner, spec, timeout_s)
        row = _score_corner(
            league, market, corner, spec, *_dump_paths(league, market, corner, spec)
        )
    except (
        InactiveStrategyArtifactError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode == -signal.SIGINT:
            raise
        row = {
            **corner,
            "slack": _FAILED_CORNER_SLACK,
            "ships": False,
            "eval_split": EVAL_SPLIT_CROSSFIT,
            "failure": type(exc).__name__,
        }
    row.update(
        {
            "elapsed_s": round(time.monotonic() - start, 1),
            "family": spec.family,
            "strategy_slug": identity.strategy_slug,
            "structural_strategy": identity.structural_strategy,
            "strategy_signature": identity.signature,
            "strategy_implementation_version": identity.implementation_version,
            "artifact_schema_version": identity.artifact_schema_version,
            "strategy_status": identity.status,
            "controls_json": controls_json(corner),
            "matrix_hash": context.matrix_sha256,
            "corner_fingerprint": corner_fingerprint(
                spec,
                corner,
                str(context.matrix_sha256),
            ),
        }
    )
    return row
