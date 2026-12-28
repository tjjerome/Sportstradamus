"""Search one cell's recipe space under a trial budget and rank what it scored.

``search_cell`` runs one conditional-TPE study per cell: the enqueued corners first, then the
sampler's proposals, then the CDF-stage twins of the leading base recipes. Each scored corner
is flushed to the board as it lands, and the cell's rows come back ranked on discounted slack
with every corner's margin over the serving recipe.
"""

import contextlib
import functools
import math
import subprocess
from datetime import UTC, datetime

import optuna
import pandas as pd

from sportstradamus.training.model_strategy import priced_select
from sportstradamus.training.model_strategy.progress import NORMAL, SearchProgress
from sportstradamus.training.model_strategy.registry import (
    CellContext,
    corner_fingerprint,
    get_strategy,
    parse_controls,
)
from sportstradamus.training.model_strategy.sweep_board import (
    _BOARD_COLUMNS,
    _board_text,
    _cell_timeout_seconds,
    _upsert_cell,
)
from sportstradamus.training.model_strategy.sweep_cells import (
    _REPO_ROOT,
    _cell_context,
    _cell_families,
)
from sportstradamus.training.model_strategy.sweep_corners import (
    _enqueued_corners,
    _incumbent_corner,
)
from sportstradamus.training.model_strategy.sweep_ledger import (
    _confirm_risk,
    _discounted_slack,
    _GateDiscounts,
    _ledger_gate_discounts,
)
from sportstradamus.training.model_strategy.sweep_priced import (
    _echo_best_excluded,
    _objective_value,
    _priced,
    _priced_baseline,
)
from sportstradamus.training.model_strategy.sweep_scoring import (
    _FAILED_CORNER_SLACK,
    _run_and_score,
    _verdict,
)
from sportstradamus.training.model_strategy.sweep_trials import _dump_paths
from sportstradamus.training.model_strategy.tpe_search import (
    MAX_TRIALS_PER_CELL,
    TRAINED_TRIAL_ATTR,
    CellSearchState,
    cell_study,
    enqueue_params,
    reachable_corners,
    suggest_corner,
)

# How far n_trials runs past the reachable grid. A corner from a family the cell has abandoned is
# pruned before it trains, and TPE keeps proposing it because pruned trials are not in its model, so
# without slack a cell that rules out a family early could exhaust its suggestions before its budget.
_PRUNED_SUGGESTION_SLACK = 3

# brief L1': how many top distinct base recipes get their CDF-stage twin scored after the study.
# Two, not one — the top exact-tie group spans more than one base on 44% of cells.
_SHAPING_PROBE_ANCHORS: int = 2


@functools.lru_cache(maxsize=1)
def _code_rev() -> str:
    """Short git SHA of the tree a board run was swept at — attribution stamped onto every row."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _record_scored(
    league: str,
    market: str,
    scored: dict[str, dict[str, object]],
    discounts: _GateDiscounts,
    veto_discounts: _GateDiscounts,
    out: str | None,
) -> None:
    """Flush the cell's corners scored so far to the board, when the run persists one.

    Called after every scored corner. The Optuna journal replays which corners were *proposed* but
    not what they scored, so the board is the only durable record of a trial: without the per-corner
    write, an interrupt anywhere in a multi-hour cell throws away every corner it had trained.
    """
    if out is not None:
        _upsert_cell(_rank_cell_board(league, market, scored, discounts, veto_discounts), out)


def _echo_scored(
    progress: SearchProgress, corner: dict[str, str], row: dict[str, object], *, trained: bool
) -> None:
    """Hand a scored board row to the bar as scalars, so ``progress`` never learns the row shape."""
    progress.scored(
        corner,
        verdict=_verdict(row),
        slack=float(row["slack"]),
        elapsed_s=row.get("elapsed_s"),
        trained=trained,
        failure=_board_text(row, "failure"),
    )


def _scored_incumbent(
    context: CellContext,
    families: tuple[str, ...],
    timeout_s: int,
    progress: SearchProgress,
) -> tuple[dict[str, dict[str, object]], priced_select.Baseline | None]:
    """Score the cell's serving recipe first, and what the cell's corners are priced against.

    The baseline is what the search is measured against, not one of its trials, so it trains
    beyond ``max_trials`` on every sweep. A cached row cannot stand in for it: its dump, which every
    priced corner's contrast reads, is long overwritten. It also closes an old gap: a study resumed
    with the incumbent's params already enqueued never re-measures it, and 25 of 73 live cells once
    carried no incumbent row, so their corners were ranked against the gates, never against what
    the cell serves.

    A families-restricted sweep prices no cross-family incumbent — the corners it trains are not
    comparable to a recipe it is not allowed to train — so those cells keep a ``NaN`` margin, and
    so does a cell whose incumbent fails to train; both rank as tier U.

    The result deliberately does not reach :class:`CellSearchState`: a crashed baseline is one
    observation of ``-inf`` on the incumbent's own family, which would abandon exactly the family
    the cell has the most evidence for.
    """
    incumbent = _incumbent_corner(context)
    if incumbent is None or incumbent[0].slug not in families:
        return {}, None
    spec, corner = incumbent
    progress.starting(corner)
    row = _run_and_score(context.league, context.market, spec.slug, corner, timeout_s)
    baseline = (
        None
        if "failure" in row
        else _priced_baseline(context, _dump_paths(context.league, context.market, corner, spec)[0])
    )
    row = _priced(row, baseline, context, spec, corner)
    _echo_scored(progress, corner, row, trained=True)
    return {corner_fingerprint(spec, corner, str(context.matrix_sha256)): row}, baseline


def _shaping_probes(
    context: CellContext,
    families: tuple[str, ...],
    evaluated: dict[str, dict[str, object]],
    scored: dict[str, dict[str, object]],
    discounts: _GateDiscounts,
    baseline: priced_select.Baseline | None,
    timeout_s: int,
    progress: SearchProgress,
) -> dict[str, dict[str, object]]:
    """The top base recipes' CDF-stage twins, scored after the study — coverage, not search.

    Slack binds on a mean/skill gate on ~97% of top board rows, so the ranking statistic is blind
    to the one corrector that reshapes the predictive PIT: ``cdf_recal_isotonic`` ties ``none``
    on slack while their confirm Gate-4 pass rates differ 80.6% vs 51.7% (brief L1'). The probe
    makes that mechanism's coverage deterministic where TPE sampling cannot be relied on: the top
    :data:`_SHAPING_PROBE_ANCHORS` distinct base recipes (controls less ``posthoc``) each get
    their cdf twin scored, when their spec carries the corrector and the twin is not already
    evaluated. Runs beside :func:`_scored_incumbent`, so like the incumbent it is a retrain
    beyond ``max_trials`` — deterministic coverage never crowds out sampler budget.
    """
    ranked = sorted(
        scored.values(),
        key=lambda row: (-_discounted_slack(row, discounts), str(row["corner_fingerprint"])),
    )
    probes: dict[str, dict[str, object]] = {}
    for slug, fingerprint, probe in _probe_targets(context, families, ranked):
        if fingerprint in evaluated or fingerprint in scored or fingerprint in probes:
            continue
        progress.starting(probe)
        probed = _run_and_score(context.league, context.market, slug, probe, timeout_s)
        probed = _priced(probed, baseline, context, get_strategy(slug), probe)
        _echo_scored(progress, probe, probed, trained=True)
        probes[fingerprint] = probed
    return probes


def _probe_targets(
    context: CellContext, families: tuple[str, ...], ranked: list[dict[str, object]]
) -> list[tuple[str, str, dict[str, str]]]:
    """``(slug, fingerprint, probe corner)`` per anchor base whose CDF twin is worth scoring.

    An anchor is one of the first :data:`_SHAPING_PROBE_ANCHORS` distinct base recipes (controls
    less ``posthoc``) in rank order; it yields a probe when its spec carries the corrector and the
    anchor row is not already the cdf twin itself.
    """
    targets: list[tuple[str, str, dict[str, str]]] = []
    bases: list[tuple] = []
    for row in ranked:
        if float(row["slack"]) == _FAILED_CORNER_SLACK or str(row["family"]) not in families:
            continue
        corner = parse_controls(row["controls_json"])
        base = tuple(sorted((name, value) for name, value in corner.items() if name != "posthoc"))
        if base in bases:
            continue
        if len(bases) == _SHAPING_PROBE_ANCHORS:
            break
        bases.append(base)
        spec = get_strategy(str(row["family"]))
        if (
            spec.structural
            or "cdf_recal_isotonic" not in spec.axes.get("posthoc", ())
            or corner.get("posthoc") == "cdf_recal_isotonic"
        ):
            continue
        probe = {**corner, "posthoc": "cdf_recal_isotonic"}
        targets.append(
            (spec.slug, corner_fingerprint(spec, probe, str(context.matrix_sha256)), probe)
        )
    return targets


def search_cell(
    league: str,
    market: str,
    *,
    max_trials: int = MAX_TRIALS_PER_CELL,
    families: tuple[str, ...] | None = None,
    cached: dict[str, dict[str, object]] | None = None,
    out: str | None = None,
    verbosity: int = NORMAL,
    seed_seconds: float | None = None,
    position: int = 0,
) -> pd.DataFrame:
    """Search one cell's recipe space under a trial budget, and rank its board.

    ``cached`` maps ``corner_fingerprint`` to an already-scored row — preloaded from admissible board
    rows — so a TPE re-suggestion or a resumed run never retrains a corner this matrix already has a
    verdict for.

    With ``out``, the cell's rows are upserted to the board CSV after every scored corner rather than
    once at the end. The Optuna journal replays which corners were *proposed* but not what they
    scored, so the board is the only durable record of a trial: without the per-corner write, an
    interrupt anywhere in a multi-hour cell throws away every corner it had already trained.

    ``seed_seconds`` is this cell's mean corner duration from a prior run; it carries the bar's ETA
    until enough of this run's own corners have landed to estimate from. ``position`` is the terminal
    row this cell's bar draws on, handed out by :class:`BoardProgress` when cells run concurrently.

    The cell's ``stat_meta`` incumbent trains first, beyond ``max_trials``: it prices every other
    row's ``margin_vs_incumbent`` and fixes the cell's PR-1 tier (:func:`_scored_incumbent`). On a
    priced tier TPE minimizes each corner's shrunk priced contrast with the incumbent
    (:mod:`priced_select`), an excluded corner (PR-1.4) is infeasible, and a cached corner that
    passes the gates retrains, because its contrast needs its own dump. A tier-U cell maximizes raw
    slack, as before. The board sorts on discounted slack either way.
    """
    context = _cell_context(league, market)
    families = families if families is not None else _cell_families(league, market)
    # A cached row's priced columns were measured against an earlier run's incumbent dump.
    evaluated = {
        fingerprint: {
            name: value for name, value in row.items() if name not in priced_select.COLUMNS
        }
        for fingerprint, row in (cached or {}).items()
    }
    discounts, veto_discounts = _ledger_gate_discounts(out)
    timeout_s = _cell_timeout_seconds(out, league, market)
    trained: set[str] = set()
    progress = SearchProgress(
        league,
        market,
        min(reachable_corners(context, families), max_trials),
        verbosity=verbosity,
        seed_seconds=seed_seconds,
        reused=len(evaluated),
        position=position,
    )
    with contextlib.closing(progress):
        scored, baseline = _scored_incumbent(context, families, timeout_s, progress)
        if baseline is not None:
            evaluated = {key: row for key, row in evaluated.items() if not row["ships"]}
        state = CellSearchState(context, families, _prior_standings(evaluated))
        evaluated.update(scored)
        study = cell_study(
            league, market, families, "slack" if baseline is None else "priced_shrunk"
        )
        enqueued_fingerprints: set[str] = set()
        for spec, corner in _enqueued_corners(context):
            params = enqueue_params(context, spec, corner)
            if params is not None and spec.slug in families:
                study.enqueue_trial(params, skip_if_exists=True)
                enqueued_fingerprints.add(
                    corner_fingerprint(spec, corner, str(context.matrix_sha256))
                )

        def objective(trial: optuna.Trial) -> float:
            spec, corner = suggest_corner(trial, context, families)
            fingerprint = corner_fingerprint(spec, corner, str(context.matrix_sha256))
            row = evaluated.get(fingerprint)
            # Asked once, before the cache is written: `fingerprint in trained` would answer
            # True again on a re-proposal of a corner this run already trained, and TPE
            # re-proposes about a quarter of the time — enough to walk the bar past its total
            # and double-weight the ETA.
            retrained = row is None
            if retrained:
                if state.abandoned(spec.slug):
                    trial.set_user_attr(TRAINED_TRIAL_ATTR, False)
                    raise optuna.TrialPruned
                progress.starting(corner)
                row = _run_and_score(league, market, spec.slug, corner, timeout_s)
                row = _priced(row, baseline, context, spec, corner)
                evaluated[fingerprint] = row
                trained.add(fingerprint)
                state.observe(
                    spec.slug,
                    float(row["slack"]),
                    sampled=fingerprint not in enqueued_fingerprints,
                )
            trial.set_user_attr(TRAINED_TRIAL_ATTR, retrained)
            _echo_scored(progress, corner, row, trained=retrained)
            scored[fingerprint] = row
            _record_scored(league, market, scored, discounts, veto_discounts, out)
            return _objective_value(row, baseline)

        def stop_when_budget_spent(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            del trial
            if len(trained) >= max_trials:
                study.stop()

        # The budget counts retrains, not trials: a re-proposed, cached, or abandoned-family corner
        # costs no training, so it must not cost budget either. n_trials is a ceiling on
        # *suggestions*, so it carries slack over the reachable grid — a family the cell has ruled
        # out keeps being proposed (TPE does not model pruned trials), and each of those costs a
        # trial and no time.
        study.optimize(
            objective,
            n_trials=_PRUNED_SUGGESTION_SLACK * reachable_corners(context, families),
            callbacks=[state.stop_if_done, stop_when_budget_spent],
        )
        scored.update(
            _shaping_probes(
                context, families, evaluated, scored, discounts, baseline, timeout_s, progress
            )
        )
        _echo_best_excluded(league, market, scored)
        _record_scored(league, market, scored, discounts, veto_discounts, out)
    return _rank_cell_board(league, market, scored, discounts, veto_discounts)


def _prior_standings(evaluated: dict[str, dict[str, object]]) -> list[tuple[str, float]]:
    """``(family, slack)`` per reused row, so a resumed cell keeps the family verdicts it already had."""
    return [(str(row["family"]), float(row["slack"])) for row in evaluated.values()]


def _with_incumbent_margin(rows: list[dict[str, object]], context: CellContext) -> list[dict]:
    """Tag the cell's serving recipe and price every corner as its margin over that recipe.

    Slack measures a corner against the gates and the book, which is the bar a withheld cell has to
    clear outright. It says nothing about the bar a live cell faces — beating what already serves —
    so a supersession ranked on slack is ranked on the wrong quantity. The margin is that comparison
    on one frame under one protocol, and it is ``NaN`` (unknown, not zero) when the cell has no
    baseline row.

    A baseline that does not clear the gates is also unknown, not a huge win. The incumbent is by
    construction a recipe that passed all six at full HPO — that is why it serves — so a negative
    re-measure means the baseline disagrees with the fact that the cell ships today, and the
    measurement is not comparable to the candidates'. Subtracting it anyway inverts the ranking:
    the first supersession pass put NHL points top of the live lane at margin +12.4, sourced
    entirely from an incumbent scoring -12.0, and it held on both S2 and S3 like every other cell
    whose baseline was broken.
    """
    incumbent = _incumbent_corner(context)
    baseline = (
        None
        if incumbent is None
        else corner_fingerprint(incumbent[0], incumbent[1], str(context.matrix_sha256))
    )
    reference = next(
        (
            float(row["discounted_slack"])
            for row in rows
            if row.get("corner_fingerprint") == baseline and float(row["slack"]) >= 0
        ),
        None,
    )
    return [
        {
            **row,
            "is_incumbent": row.get("corner_fingerprint") == baseline,
            "margin_vs_incumbent": (
                math.nan if reference is None else float(row["discounted_slack"]) - reference
            ),
        }
        for row in rows
    ]


def _rank_cell_board(
    league: str,
    market: str,
    scored: dict[str, dict[str, object]],
    discounts: _GateDiscounts | None = None,
    veto_discounts: _GateDiscounts | None = None,
) -> pd.DataFrame:
    """One cell's scored corners as board rows, best empirically discounted slack first.

    ``discounted_slack`` re-prices each row's raw slack under the ledger's blind-minus-board gate
    shifts and is the sort key; ``veto_slack`` prices the same rows under the milder median shifts
    — the bar confirm's nomination veto reads; ``confirm_risk`` flags the corner shapes that
    measured worst on confirm. All fall back to the raw ranking / stay blank on a thin ledger.
    ``margin_vs_incumbent`` prices each corner against the cell's serving recipe — the value
    confirm's live lane ranks on.
    """
    discounts = discounts or {}
    context = _cell_context(league, market)
    board = pd.DataFrame(
        _with_incumbent_margin(
            [
                {
                    "league": league,
                    "market": market,
                    **row,
                    "discounted_slack": _discounted_slack(row, discounts),
                    "veto_slack": _discounted_slack(row, veto_discounts or {}),
                    "confirm_risk": _confirm_risk(row, context, discounts),
                }
                for row in scored.values()
            ],
            context,
        )
    )
    # brief L5: a stable sort with a fingerprint tie-break makes an exact-tie ordering a fact
    # about the board, not about dict insertion — the repro test's "coin flip" slot loss.
    ranked = board.sort_values(
        ["discounted_slack", "corner_fingerprint"],
        ascending=[False, True],
        kind="stable",
        ignore_index=True,
    )
    ranked["swept_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    ranked["code_rev"] = _code_rev()
    return ranked.reindex(columns=_BOARD_COLUMNS)
