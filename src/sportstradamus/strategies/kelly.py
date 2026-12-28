"""Fractional-Kelly stake sizing, for one bet or a portfolio of them.

- :func:`fractional_kelly_stake` -- one bet, fractional Kelly with shrinkage. The dashboard's
  slip engine sizes a slip with it, and ``bet kelly`` re-sizes a ``bet pickem`` recommendations
  YAML.
- :func:`joint_kelly_portfolio` -- several bets at once via cvxpy SCS.

``effective_p = p_book + (win_prob - p_book) * shrinkage``, where ``p_book`` is the book's
implied ``1 / payout`` (see :func:`anchored_win_prob`) -- shrinkage at ``1.0`` is a no-op and
``0.0`` returns the book's own line, which is exactly zero edge. The sizing functions take the
shrinkage, so the caller decides how far its ``win_prob`` is trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal, InvalidOperation

import click
import cvxpy
import tabulate
import yaml

# Quarter-Kelly hedge against win-probability estimate variance (edge-suite §5.1).
DEFAULT_KELLY_FRACTION: float = 0.25

# 0.5 %-per-entry hard cap from edge-suite §5.1; bounds tail-risk on a
# misestimated edge regardless of what fractional Kelly recommends.
MAX_FRACTION_OF_BANKROLL: float = 0.005

# At this shrinkage the model contributes nothing and the win probability is the
# book's own implied line — exactly zero edge, so the bet is skipped, not staked.
SHRINKAGE_FLOOR: float = 0.0

# A cell with no measured skill (below the blend-fit cluster floor) stakes near zero
# until a measurement exists: serving still runs those cells at model_weight 1.0, so a
# full-trust default would stake the unmeasured cells hardest.
NO_EVIDENCE_SHRINKAGE: float = 0.01

# Smallest representable stake; sub-cent rounds flow into bankroll, not bets.
_STAKE_QUANTUM: Decimal = Decimal("0.01")


@dataclass(frozen=True)
class KellyCandidate:
    """One bet considered by :func:`joint_kelly_portfolio`."""

    bet_id: str
    win_prob: float
    payout_multiplier: Decimal
    model_shrinkage: float = 1.0


def kelly_edge(win_prob: float, payout_multiplier: float, model_shrinkage: float = 1.0) -> float:
    """Shrinkage-adjusted raw Kelly fraction ``f* = (bp - q) / b``.

    ``model_shrinkage`` blends ``win_prob`` toward the book's implied
    probability ``1 / payout_multiplier`` — i.e. ``p = s * win_prob + (1 - s) * p_book``.
    Anchoring on the book rather than on 0.5 is what makes zero trust mean zero
    edge: a coin-flip anchor scores every payout above 2x as +EV no matter how
    little the model is trusted, manufacturing edge on long multi-leg entries.

    Returns ``-1.0`` (not clamped to 0) when ``payout_multiplier <= 1`` —
    callers decide their own reject threshold, same as a negative edge.
    """
    b = payout_multiplier - 1.0
    if b <= 0.0:
        return -1.0
    p = anchored_win_prob(win_prob, payout_multiplier, model_shrinkage)
    return (b * p - (1.0 - p)) / b


def anchored_win_prob(win_prob: float, payout_multiplier: float, model_shrinkage: float) -> float:
    """``win_prob`` blended toward the book's implied line by ``model_shrinkage``.

    ``s = 1`` trusts the model outright, ``s = 0`` returns the book's ``1 / payout``.
    Both the scalar edge and the portfolio solver price off this one definition —
    they drifted apart once already, leaving the solver on a 0.5 anchor that scored
    no-evidence legs as +EV at every payout above 2x.
    """
    p_book = 1.0 / payout_multiplier
    return p_book + (win_prob - p_book) * _clip01(model_shrinkage)


def fractional_kelly_stake(
    bankroll: Decimal,
    win_prob: float,
    payout_multiplier: Decimal,
    fraction: float = DEFAULT_KELLY_FRACTION,
    model_shrinkage: float = 1.0,
    max_fraction_of_bankroll: float = MAX_FRACTION_OF_BANKROLL,
) -> Decimal:
    """Fractional-Kelly stake for one bet, capped per bet at ``max_fraction_of_bankroll``.

    Args:
        bankroll: Total bankroll in dollars.
        win_prob: Estimated probability of winning, in ``[0, 1]``.
        payout_multiplier: Total payout per dollar staked on a win
            (e.g. ``Decimal("3")`` for a 3× return). Net odds
            ``b = payout_multiplier - 1``.
        fraction: Kelly fraction multiplier (default quarter-Kelly).
        model_shrinkage: ``[0, 1]`` weight on the model edge; ``1.0``
            means full trust, ``0.0`` collapses to no-information.
        max_fraction_of_bankroll: Hard cap as a fraction of bankroll;
            see :data:`MAX_FRACTION_OF_BANKROLL` for the source.

    Returns:
        Stake as a :class:`~decimal.Decimal` quantized to the cent.
        Returns ``Decimal("0")`` for −EV bets or shrinkage at/below
        :data:`SHRINKAGE_FLOOR`.
    """
    if model_shrinkage <= SHRINKAGE_FLOOR:
        return Decimal("0")

    bankroll = Decimal(bankroll)
    payout_multiplier = Decimal(payout_multiplier)

    raw_kelly = kelly_edge(float(win_prob), float(payout_multiplier), model_shrinkage)
    if raw_kelly <= 0.0:
        return Decimal("0")

    target_fraction = min(raw_kelly * float(fraction), float(max_fraction_of_bankroll))
    stake = bankroll * Decimal(repr(target_fraction))
    return _quantize_stake(stake)


def joint_kelly_portfolio(
    bankroll: Decimal,
    candidates: list[KellyCandidate],
    fraction: float = DEFAULT_KELLY_FRACTION,
) -> dict[str, Decimal]:
    """Stake independent bets by maximising expected log-bankroll within a Kelly-fraction budget.

    Solves with cvxpy's SCS solver. The bets are assumed independent, so callers
    should de-overlap legs before calling.

    Args:
        bankroll: Total bankroll in dollars.
        candidates: Bets to consider. ``model_shrinkage`` per candidate
            is applied to that candidate's ``win_prob`` only.
        fraction: Kelly fraction multiplier; total allocation is bounded
            by ``fraction * bankroll`` and each leg additionally by the
            single-bet hard cap :data:`MAX_FRACTION_OF_BANKROLL`.

    Returns:
        Mapping of ``bet_id`` to staked dollars. Bets that solve to
        below the cent quantum are dropped from the dict.
    """
    if not candidates:
        return {}

    bankroll = Decimal(bankroll)
    sized_p, sized_b, bet_ids = _size_candidates(candidates)

    if not bet_ids:
        return {}

    f = cvxpy.Variable(len(bet_ids), nonneg=True)
    log_terms = []
    for i, (p, b) in enumerate(zip(sized_p, sized_b, strict=True)):
        log_terms.append(p * cvxpy.log(1.0 + b * f[i]) + (1.0 - p) * cvxpy.log(1.0 - f[i]))
    objective = cvxpy.Maximize(sum(log_terms))
    constraints = [
        cvxpy.sum(f) <= float(fraction),
        f <= float(MAX_FRACTION_OF_BANKROLL),
    ]
    cvxpy.Problem(objective, constraints).solve(solver=cvxpy.SCS)

    if f.value is None:
        return {}

    out: dict[str, Decimal] = {}
    for bet_id, frac_i in zip(bet_ids, f.value, strict=True):
        stake = _quantize_stake(bankroll * Decimal(repr(float(max(frac_i, 0.0)))))
        if stake > Decimal("0"):
            out[bet_id] = stake
    return out


def _size_candidates(
    candidates: list[KellyCandidate],
) -> tuple[list[float], list[float], list[str]]:
    """Shrinkage-adjust and EV-filter candidates into parallel (p, b, bet_id) lists."""
    sized_p: list[float] = []
    sized_b: list[float] = []
    bet_ids: list[str] = []
    for c in candidates:
        s = _clip01(c.model_shrinkage)
        payout = float(c.payout_multiplier)
        if s <= SHRINKAGE_FLOOR or payout <= 1.0:
            continue
        p = anchored_win_prob(float(c.win_prob), payout, s)
        b = payout - 1.0
        if b * p - (1.0 - p) <= 0.0:
            continue
        sized_p.append(p)
        sized_b.append(b)
        bet_ids.append(c.bet_id)
    return sized_p, sized_b, bet_ids


def _dollars(_ctx: click.Context, _param: click.Parameter, value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation:
        amount = Decimal("NaN")
    if not amount.is_finite():
        raise click.BadParameter("pass a dollar amount, e.g. 1000 or 1000.50")
    return amount


@click.command()
@click.option("--bankroll", type=str, required=True, callback=_dollars, help="Bankroll in dollars.")
@click.option(
    "--from",
    "yaml_path",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="Path to a recommendations YAML produced by bet pickem.",
)
@click.option(
    "--fraction",
    type=float,
    default=DEFAULT_KELLY_FRACTION,
    show_default=True,
    help="Kelly fraction multiplier.",
)
def kelly(bankroll: Decimal, yaml_path: str, fraction: float) -> None:
    """Re-size stakes from a recommendations YAML and print a table."""
    with open(yaml_path) as fh:
        doc = yaml.safe_load(fh)

    entries = doc.get("entries", []) if isinstance(doc, dict) else []
    rows = []
    for entry in entries:
        stake = fractional_kelly_stake(
            bankroll=bankroll,
            win_prob=float(entry.get("joint_prob", 0.0)),
            payout_multiplier=Decimal(str(entry.get("payout_multiplier", 0))),
            fraction=fraction,
        )
        rows.append(
            [
                entry.get("id", ""),
                entry.get("contest_variant", ""),
                entry.get("entry_size", ""),
                f"{float(entry.get('joint_prob', 0.0)):.3f}",
                f"{float(entry.get('payout_multiplier', 0.0)):.2f}",
                f"{float(entry.get('ev', 0.0)):+.3f}",
                f"{stake:.2f}",
            ]
        )
    click.echo(
        tabulate.tabulate(
            rows,
            headers=["id", "variant", "size", "p", "payout", "ev", "stake"],
            tablefmt="github",
        )
    )


def _clip01(x: float) -> float:
    return max(SHRINKAGE_FLOOR, min(1.0, float(x)))


def _quantize_stake(stake: Decimal) -> Decimal:
    if stake <= Decimal("0"):
        return Decimal("0")
    return stake.quantize(_STAKE_QUANTUM, rounding=ROUND_DOWN)


if __name__ == "__main__":
    kelly()
