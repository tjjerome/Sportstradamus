"""The corners a cell's search evaluates before the sampler proposes any.

A corner is one family with its controls pinned. Every cell first scores its declared seed
recipes, its current stat_meta incumbent and one default-controls corner per frontier point,
deduplicated on the matrix-bound fingerprint.
"""

import pathlib

from sportstradamus.training.model_strategy.registry import (
    SWEEP_CAPABILITIES,
    CellContext,
    StrategySpec,
    corner_fingerprint,
    get_strategy,
    incumbent_controls,
    strategies_for_cell,
)
from sportstradamus.training.model_strategy.specs import (
    CONFIRM_EVIDENCE_CORNERS,
    MANDATORY_SWEEP_CORNERS,
)
from sportstradamus.training.model_strategy.tpe_search import cell_axis_choices
from sportstradamus.training.posthoc import PROB_STAGE, STRUCTURAL_STAGE
from sportstradamus.training.ship_config import STAT_META_PATH, load_stat_meta


def _declared_corners(
    declarations: tuple[tuple[str, str, str, dict[str, str]], ...], context: CellContext
) -> list[tuple[StrategySpec, dict[str, str]]]:
    """The seed declarations registered for this exact cell, resolved to their specs."""
    return [
        (get_strategy(slug), dict(controls))
        for league, market, slug, controls in declarations
        if (league, market) == (context.league, context.market)
    ]


def _deduplicated(
    context: CellContext, candidates: list[tuple[StrategySpec, dict[str, str]]]
) -> list[tuple[StrategySpec, dict[str, str]]]:
    """Order-preserving dedup on the matrix-bound corner fingerprint.

    A cell that already ships its seed recipe declares the same corner twice; the fingerprint
    carries the matrix hash, so the same recipe against a rebuilt matrix is a new corner.
    """
    seen: set[str] = set()
    unique = []
    for spec, corner in candidates:
        fingerprint = corner_fingerprint(spec, corner, str(context.matrix_sha256))
        if fingerprint not in seen:
            seen.add(fingerprint)
            unique.append((spec, corner))
    return unique


def _seed_corners(context: CellContext) -> list[tuple[StrategySpec, dict[str, str]]]:
    """The cell's independently proven recipes, then its reconstructed stat_meta incumbent.

    These are the corners confirmation may nominate without a board row behind them: each
    carries full-HPO evidence of its own, or is what the cell serves today. Confirm's seed lane
    reads this directly.
    """
    candidates = _declared_corners(CONFIRM_EVIDENCE_CORNERS, context)
    incumbent = _incumbent_corner(context)
    if incumbent is not None:
        candidates.append(incumbent)
    return _deduplicated(context, candidates)


def _enqueued_corners(context: CellContext) -> list[tuple[StrategySpec, dict[str, str]]]:
    """Every corner the sweep evaluates ahead of the sampler, in enqueue order.

    Mandatory cell corners lead — a recipe whose evidence predates the current matrix has to be
    re-measured on it before a budgeted search can be said to have considered it — then the
    confirm-evidence corners, then the incumbent, then the gate-axis frontier
    (:func:`_frontier_corners`). Enqueuing these beats hoping TPE rediscovers them at ~15% grid
    coverage.
    """
    return _deduplicated(
        context,
        _declared_corners(MANDATORY_SWEEP_CORNERS, context)
        + _seed_corners(context)
        + _frontier_corners(context),
    )


def _frontier_corners(context: CellContext) -> list[tuple[StrategySpec, dict[str, str]]]:
    """One default-controls corner per (normalization, PIT-shaping posthoc) frontier point.

    Gate evidence is axis-structured — normalization moves the mean gates (g2/g3/g6), the
    PIT-shaping posthoc moves Gate 4 — while TPE optimizes one scalar and can leave a whole
    frontier point unsampled while it exploits an adjacent basin (WNBA MIN's board-shipping
    ratio_meanyr+cdf_recal corner was never proposed: the joint's only observation was
    confounded with ``centered``). ``none`` represents the whole PIT-neutral class — Gate 4
    cannot tell a prob-stage recalibrator from ``none`` — and every other control takes the
    family default, so the frontier costs |normalizations| x |shaping posthocs| trains, not a
    grid sweep.
    """
    corners = [
        (spec, controls)
        for spec in strategies_for_cell(context, required_capabilities=SWEEP_CAPABILITIES)
        if not spec.structural and "posthoc" in spec.axes
        for controls in _spec_frontier(context, spec)
    ]
    return _deduplicated(context, corners)


def _spec_frontier(context: CellContext, spec: StrategySpec) -> list[dict[str, str]]:
    """One family's frontier corners: default controls with (normalization, posthoc) pinned.

    Axes come per-cell pruned (:func:`tpe_search.cell_axis_choices`), so a normalization the
    cell cannot train — ``ratio_projvol`` without a volume denominator — never burns an
    enqueued trial on a guaranteed crash.
    """
    axes = cell_axis_choices(context, spec)
    shaping = [p for p in axes["posthoc"] if p != "none" and p not in PROB_STAGE]
    dist = spec.fixed_controls.get("dist") or spec.axes["dist"][0]
    frontier = []
    for norm in axes.get("normalization", (None,)):
        for posthoc in ("none", *shaping):
            overrides = {"dist": dist, "normalization": norm, "posthoc": posthoc}
            persisted = {
                spec.persist[name]: value
                for name, value in overrides.items()
                if value is not None and name in spec.persist
            }
            controls = incumbent_controls(spec, persisted)
            if controls is not None:
                frontier.append(controls)
    return frontier


def _incumbent_corner(context: CellContext) -> tuple[StrategySpec, dict[str, str]] | None:
    """The cell's current stat_meta recipe read back as a registered corner, if it still is one.

    Controls the cell never persisted are filled from the strategy's historical effective
    defaults, so a recipe that predates a control becoming a swept axis still reconstructs.
    Returns ``None`` only when an explicitly persisted value has left the grid — the sampler
    covers that cell instead.
    """
    meta = load_stat_meta(pathlib.Path(str(STAT_META_PATH)))
    cell = meta.get(context.league, {}).get(context.market, {})
    slug = cell.get("posthoc") if cell.get("posthoc") in STRUCTURAL_STAGE else cell.get("dist")
    try:
        spec = get_strategy(str(slug))
    except ValueError:
        return None
    controls = incumbent_controls(spec, cell)
    return None if controls is None else (spec, controls)
