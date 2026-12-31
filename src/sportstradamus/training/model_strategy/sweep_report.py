"""What the sweep prints when a cell or the board finishes.

The cell summary names the verdict and the exact stat_meta.json edit that ships the winning
corner; the board rollup tallies the shipping cells and prints the ledger's ship odds.
"""

import click
import pandas as pd
import tabulate

from sportstradamus.training.model_strategy.progress import (
    NORMAL,
    QUIET,
    VERBOSE,
    compress_corner,
    line_width,
    wrapped,
)
from sportstradamus.training.model_strategy.registry import (
    get_strategy,
    parse_controls,
    strategy_persistence_edits,
)
from sportstradamus.training.model_strategy.sweep_board import AXIS_COLUMNS
from sportstradamus.training.model_strategy.sweep_cells import cell_context
from sportstradamus.training.model_strategy.sweep_ledger import print_ledger_expectations
from sportstradamus.training.model_strategy.sweep_scoring import corner_verdict, failed_gates

# Cell-summary layout. The four fixed columns plus the github borders cost this much, and what is
# left goes to the corner label; below the floor the label stops being identifiable at all.
_SUMMARY_FIXED_CHARS: int = 55
_MIN_CORNER_CHARS: int = 24
# A cell scores ~30 corners and the tail is uniformly deep-negative, so the screen shows the leading
# ones and the board CSV keeps the rest. `-v` prints them all.
_SUMMARY_ROWS: int = 12


def _stat_meta_edit(row: object) -> str:
    """The exact stat_meta.json fields to persist a winning corner, resolved for its family.

    Reads the family's ``persist`` map so the operator doesn't have to translate board columns to
    field names: SkewNormal → ``target_normalization=…, dist_training_loss=…, sn_param=…,
    blending=…``; a count family → ``dist=…, [zinb_mode=…,] count_dispersion_objective=…,
    blending=…`` (the persisted ``dist`` pins the winning family, e.g. flipping a cell
    ZINB→NegBin).
    """
    spec = get_strategy(row["strategy_slug"])
    edits = strategy_persistence_edits(
        cell_context(row["league"], row["market"]), spec, parse_controls(row["controls_json"])
    )
    return ", ".join(f"{field}={value}" for field, value in edits.items())


def _axis_order(controls: dict[str, str]) -> dict[str, str]:
    """``controls`` in canonical axis order — family first, then its own axes.

    ``controls_json`` sorts its keys so the canonical form is stable to hash, which leaves a corner
    parsed back out of it alphabetical: `blending_loss_fn` ahead of `dist`. A positional label has to
    read the same everywhere, and a live corner comes off ``suggest_corner`` in this order already.
    """
    known = {axis: controls[axis] for axis in AXIS_COLUMNS if axis in controls}
    return known | {axis: value for axis, value in controls.items() if axis not in known}


def print_cell_summary(board: pd.DataFrame, *, verbosity: int = NORMAL) -> None:
    """One cell's verdict + the exact stat_meta.json edit to ship it, over a narrow per-corner table.

    The board CSV keeps every column and every corner; the screen shows the verdict, what to change in
    stat_meta.json (for a shipping cell), and the leading corners by discounted slack. The raw
    ``controls_json`` column stays off the screen: it restates axis columns the board already
    carries and by itself runs the table past 250 characters.
    """
    best = board.iloc[0]
    ships = bool(best["ships"])
    click.echo(
        click.style(f"\n{best['league']} {best['market']} — ", bold=True)
        + click.style(corner_verdict(best), fg="green" if ships else "red", bold=True)
        + click.style(f" (best slack {float(best['slack']):+.3f})", bold=True)
    )
    if ships:
        click.echo(wrapped(f"→ stat_meta.json: {_stat_meta_edit(best)}", "  ", "    "))
    if verbosity <= QUIET:
        return
    shown = board if verbosity >= VERBOSE else board.head(_SUMMARY_ROWS)
    budget = max(_MIN_CORNER_CHARS, line_width() - _SUMMARY_FIXED_CHARS)
    table = [
        [
            compress_corner(_axis_order(parse_controls(r["controls_json"])), budget),
            f"{float(r['slack']):+.3f}",
            f"{float(r['discounted_slack']):+.3f}",
            r["confirm_risk"] or "-",
            " ".join(failed_gates(r)) or "-",
        ]
        for _, r in shown.iterrows()
    ]
    click.echo(
        tabulate.tabulate(
            table,
            headers=["corner", "slack", "disc slack", "risk", "failed gates"],
            tablefmt="github",
            # Without this tabulate re-parses the slack strings as numbers and drops the leading
            # `+`, so a positive and a negative slack stop being distinguishable at a glance.
            disable_numparse=True,
            colalign=("left", "right", "right", "left", "left"),
        )
    )
    if len(shown) < len(board):
        click.echo(f"  +{len(board) - len(shown)} more corners on the board")


def print_board_rollup(board: pd.DataFrame) -> None:
    """Board-wide tally + a scannable 'what to edit' table: one row per shipping cell naming the
    exact stat_meta.json fields to set. This is the takeaway — no cross-referencing the board CSV.
    """
    cells = list(board.groupby(["league", "market"], sort=False))
    shipping = [(lg, mkt, sub) for (lg, mkt), sub in cells if bool(sub["ships"].any())]
    click.echo(f"\n{len(cells)} cells swept · {len(shipping)} with a shipping corner")
    print_ledger_expectations()
    if not shipping:
        return
    click.echo("\nTo ship a cell, set these fields in its data/config/stat_meta.json entry:")
    # A stanza, not a table: the edit line is the thing you copy, so it must never be truncated to
    # fit a column, and at ~145 characters it is what pushed the old rollup table past 250 wide.
    for lg, mkt, sub in shipping:
        best = sub.sort_values("discounted_slack", ascending=False).iloc[0]
        risk = f"  risk {best['confirm_risk']}" if best["confirm_risk"] else ""
        click.echo(
            click.style(f"\n  {lg} {mkt}", bold=True)
            + f"  {best['family']}  slack {float(best['slack']):+.3f}"
            + f"  disc {float(best['discounted_slack']):+.3f}{risk}"
        )
        click.echo(wrapped(_stat_meta_edit(best), "    ", "    "))


def warn_unsweepable(
    missing: list[tuple[str, str]], no_families: list[tuple[str, str]], dist_class: str
) -> int:
    """Warn once per cell the board cannot sweep, and return how many were skipped."""
    for lg, mkt in missing:
        click.secho(
            f"  skip {lg} {mkt}: no cached training matrix — train it first "
            "(the deterministic sweep won't rebuild it)",
            fg="yellow",
        )
    for lg, mkt in no_families:
        click.secho(
            f"  skip {lg} {mkt}: no applicable family under --dist-class {dist_class}", fg="yellow"
        )
    return len(missing) + len(no_families)
