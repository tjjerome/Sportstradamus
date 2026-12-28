"""Price board slack by how full-HPO confirm runs actually landed (the nominee ledger).

The confirm walk appends each nominee's blind full-HPO gate row to the ledger. Full-HPO runs
land below their board scores, so the per-gate blind-minus-board shifts measured there
discount a corner's slack: a conservative quantile for ranking, the median for the
nomination veto. The same ledger gives the rollup its ship odds per slack band.
"""

import pathlib
import re

import click
import numpy as np
import pandas as pd
import tabulate

from sportstradamus.training.gate_thresholds import min_gate_slack
from sportstradamus.training.model_strategy.registry import (
    CellContext,
    distribution_class,
    get_strategy,
)
from sportstradamus.training.model_strategy.sweep_board import _board_float, _read_board
from sportstradamus.training.model_strategy.sweep_cells import _DIST_CLASSES, _REPO_ROOT
from sportstradamus.training.model_strategy.sweep_scoring import (
    _FAILED_CORNER_SLACK,
    EVAL_SPLIT_CROSSFIT,
)

# Where the confirm walk appends each nominee's blind full-HPO gate row and each cell's one
# test-half verdict (``eval_split`` tells them apart); the board reads the blind rows back to price
# how full-HPO runs land relative to board scores.
NOMINEE_LEDGER_PATH: pathlib.Path = _REPO_ROOT / "research" / "confirm_nominee_gates.csv"

# The gate scalars with a board-side counterpart to discount. g6's legs are CI bounds against
# per-row references, so it has no discountable scalar and is left alone.
_DISCOUNTED_GATES: tuple[str, ...] = (
    "g4_pit_ks",
    "g2_star_z",
    "g3_bench_z",
    "g5_ece_debiased",
    "g1_brier_diff_ci_hi",
)

# The dispersion calibrator floors at 0.1, so a ledger row on the floor (float wobble included) is
# a diverged SkewNormal fit, not a calibration measurement — it never informs the discounts.
_DIVERGED_DISPERSION_CAL: float = 0.1005

# Below this many usable ledger observations the per-gate quantiles and the rollup's ship-rate
# cells are noise, so the discounts and the calibrated-expectations table stay inert.
_MIN_LEDGER_ROWS: int = 8

# brief R2: 8 pairs from one cell measure that cell's draw variance, not the board→blind shift;
# the discounts also need pairs from at least this many distinct cells before they price anything.
_MIN_LEDGER_CELLS: int = 3

# brief R3: the ranking discount prices corners at the q75 shift (conservative — LOCO-validated
# against the deleted per-(family, n) OLS), while the veto bar prices at the median so a cell whose
# corners only fail under the conservative price still walks.
_RANK_DISCOUNT_QUANTILE: float = 0.75
_VETO_DISCOUNT_QUANTILE: float = 0.50

_GateDiscounts = dict[str, float]

# A board nominee's ledger `source` label carries the slack it was nominated at.
_BOARD_SLACK_PATTERN = re.compile(r"board slack ([+-]\d+\.\d+)")

# Rollup P(ship) bands on board slack: confirm odds measured non-monotone — the mid band shipped
# ~10/17 while the top band shipped 1/9 — so banded rates, not the raw rank, carry the expectation.
_SLACK_BAND_EDGES: tuple[float, float] = (0.05, 0.15)
_SLACK_BAND_LABELS: tuple[str, ...] = ("<0.05", "0.05-0.15", ">=0.15")


def _crossfit_ledger(ledger: pd.DataFrame) -> pd.DataFrame:
    """The ledger's blind rows, scored on the cross-fit validation half the board also scores.

    A row with no ``eval_split`` predates the column and was a test-half confirm, so it is never
    one of them.
    """
    if "eval_split" not in ledger.columns:
        return ledger.iloc[:0]
    return ledger[ledger["eval_split"].eq(EVAL_SPLIT_CROSSFIT)]


def _ledger_gate_discounts(out: str | None) -> tuple[_GateDiscounts, _GateDiscounts]:
    """Per-gate blind-minus-board shifts from the nominee ledger, priced at two quantiles.

    Full-HPO runs land systematically worse than the deterministic board on the same corner (the
    37 test-half confirms measured g4_pit_ks +0.0115, g2_star_z +0.034), so raw board slack
    oversells its nominees. Only the walk's blind rows price that: they score the same cross-fit
    validation half the board does, so a pair measures the HPO shift and never a change of half.
    The test-half verdicts, legacy rows included, are left out, so the discounts stay inert until
    the floors below fill with blind pairs. Non-diverged blind rows are paired with their
    board-side gate values — the ledger's own ``board_*`` echo columns when it has them, else an
    identity join against the board CSV at ``out`` — and each gate's
    shift distribution is summarized twice: the :data:`_RANK_DISCOUNT_QUANTILE` scalars price
    ``discounted_slack`` (the ordering), the :data:`_VETO_DISCOUNT_QUANTILE` scalars price
    ``veto_slack`` (the nomination bar). A flat per-gate quantile beat the deleted per-(family, n)
    OLS 2.6x on leave-one-cell-out error — the ledger is too thin to support conditional structure
    (brief R1). ``({}, {})`` (inert) when the ledger is absent, unpairable, or thinner than
    :data:`_MIN_LEDGER_ROWS` pairs drawn from :data:`_MIN_LEDGER_CELLS` distinct cells.
    """
    inert: tuple[_GateDiscounts, _GateDiscounts] = ({}, {})
    if not NOMINEE_LEDGER_PATH.exists():
        return inert
    ledger = _crossfit_ledger(pd.read_csv(NOMINEE_LEDGER_PATH))
    diverged = pd.to_numeric(ledger["dispersion_cal"], errors="coerce") <= _DIVERGED_DISPERSION_CAL
    ledger = ledger[~diverged]
    # A pair measures the board→blind gap under the scoring code that produced it. A registry
    # change (new axis value, stage reorder) rotates strategy signatures, and pairs recorded under
    # the old code would price corners the new code scores differently — so stale-signature rows
    # are dropped, the same admissibility rule resume and nomination already apply. The existing
    # _MIN_LEDGER_ROWS floor then holds discounts inert until enough current-code pairs accrue.
    current_signatures: dict[str, str | None] = {}
    for slug in ledger["strategy_slug"].dropna().astype(str).unique():
        try:
            current_signatures[slug] = get_strategy(slug).canonical_signature
        except ValueError:
            current_signatures[slug] = None
    ledger = ledger[
        ledger["strategy_signature"].astype(str)
        == ledger["strategy_slug"].astype(str).map(current_signatures)
    ]
    echo_columns = [f"board_{gate}" for gate in _DISCOUNTED_GATES]
    if set(echo_columns) <= set(ledger.columns):
        paired, board_columns = ledger, echo_columns
    else:
        if out is None or not pathlib.Path(out).exists():
            return inert
        paired = ledger.merge(
            _read_board(pathlib.Path(out)),
            left_on=["league", "market", "strategy_slug", "strategy_controls_json"],
            right_on=["league", "market", "strategy_slug", "controls_json"],
            suffixes=("", "_board"),
        )
        board_columns = [f"{gate}_board" for gate in _DISCOUNTED_GATES]
    blind_values = paired[list(_DISCOUNTED_GATES)].apply(pd.to_numeric, errors="coerce")
    board_values = (
        paired[board_columns]
        .set_axis(list(_DISCOUNTED_GATES), axis="columns")
        .apply(pd.to_numeric, errors="coerce")
    )
    shifts = blind_values - board_values
    shifts = shifts[shifts.notna().any(axis="columns")]
    cells = paired.loc[shifts.index, ["league", "market"]].drop_duplicates()
    if len(shifts) < _MIN_LEDGER_ROWS or len(cells) < _MIN_LEDGER_CELLS:
        return inert
    return tuple(
        {gate: float(value) for gate, value in shifts.quantile(q).items() if pd.notna(value)}
        for q in (_RANK_DISCOUNT_QUANTILE, _VETO_DISCOUNT_QUANTILE)
    )


def _discounted_slack(row: dict[str, object], discounts: _GateDiscounts) -> float:
    """``slack`` recomputed with each gate scalar adjusted by its measured blind-minus-board shift.

    Equal to ``slack`` when the discounts are inert, and a failed corner stays ``-inf``. Capped at
    the raw ``slack``: the board row carries no g6 legs, so an uncapped recompute would float a
    g6-bound row above its honest rank.
    """
    slack = float(row["slack"])
    if not discounts or slack == _FAILED_CORNER_SLACK:
        return slack
    adjusted: dict[str, object] = {"g4_pit_ks_max": _board_float(row, "g4_pit_ks_max")}
    for gate in _DISCOUNTED_GATES:
        value = _board_float(row, gate)
        adjusted[gate] = None if value is None else value + discounts.get(gate, 0.0)
    return min(min_gate_slack(adjusted), slack)


def _confirm_risk(row: dict[str, object], context: CellContext, discounts: _GateDiscounts) -> str:
    """``"high"`` when the corner matches a shape the ledger shows failing confirm, else ``""``.

    Two measured shapes: a continuous-class family on an integer-lattice target (the diverged
    ``dispersion_cal``-floor confirms), and g4 headroom inside the measured PIT-KS inflation.
    """
    if distribution_class(str(row["family"])) == "continuous" and context.target_is_integer:
        return "high"
    g4, g4_max = _board_float(row, "g4_pit_ks"), _board_float(row, "g4_pit_ks_max")
    if g4 is None or g4_max is None:
        return ""
    return "high" if g4 + discounts.get("g4_pit_ks", 0.0) >= g4_max else ""


def _swept_class(*names: object) -> str | None:
    """The distribution class of the first name that is a swept family, else ``None``."""
    for name in names:
        try:
            return distribution_class(str(name))
        except ValueError:
            continue
    return None


def _ledger_board_slack(ledger: pd.DataFrame) -> pd.Series:
    """Each ledger row's board-side slack: the ``board_slack`` echo when the ledger has one, else
    parsed off the ``source`` label (seed/incumbent rows have none).
    """
    if "board_slack" in ledger.columns:
        return pd.to_numeric(ledger["board_slack"], errors="coerce")
    labels = ledger["source"].astype(str)
    return labels.str.extract(_BOARD_SLACK_PATTERN, expand=False).astype(float)


def _print_ledger_expectations() -> None:
    """Calibrated blind odds: P(ship) per board-slack band × family class, from the ledger.

    Raw board rank is anti-predictive at the top (slack >= +0.19 shipped 1/9 on test-half
    confirms), so the rollup shows what nominees of each shape actually did at full HPO. It reads
    the blind rows only: every nominee has one, on the half the board scores, while a test-half
    verdict exists only for the nominee a walk chose. Silent when the ledger is absent or has
    fewer than :data:`_MIN_LEDGER_ROWS` usable rows.
    """
    if not NOMINEE_LEDGER_PATH.exists():
        return
    ledger = _crossfit_ledger(pd.read_csv(NOMINEE_LEDGER_PATH))
    families = (
        ledger["distribution"] if "distribution" in ledger.columns else ledger["strategy_slug"]
    )
    nominees = pd.DataFrame(
        {
            "band": pd.cut(
                _ledger_board_slack(ledger),
                bins=[-np.inf, *_SLACK_BAND_EDGES, np.inf],
                labels=_SLACK_BAND_LABELS,
                right=False,
            ),
            "family_class": [
                _swept_class(family, slug)
                for family, slug in zip(families, ledger["strategy_slug"], strict=True)
            ],
            "shipped": ledger["ship"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}),
        }
    ).dropna()
    if len(nominees) < _MIN_LEDGER_ROWS:
        return
    nominees["band"] = nominees["band"].astype(str)
    rates = nominees.groupby(["band", "family_class"])["shipped"].agg(["mean", "count"])
    table = []
    for band in _SLACK_BAND_LABELS:
        cells = [band]
        for family_class in _DIST_CLASSES:
            if (band, family_class) in rates.index:
                rate, n = rates.loc[(band, family_class)]
                cells.append(f"{rate:.0%} ({int(n)})")
            else:
                cells.append("-")
        table.append(cells)
    click.echo(
        f"\nblind full-HPO P(ship) by board slack × family class ({len(nominees)} ledger nominees):"
    )
    click.echo(tabulate.tabulate(table, headers=["board slack", *_DIST_CLASSES], tablefmt="github"))
