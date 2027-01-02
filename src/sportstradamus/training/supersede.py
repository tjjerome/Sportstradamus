"""Supersede verdict: does a candidate model beat the cell's incumbent?

A candidate replaces an incumbent only if it passes the six ship gates (S1), its paired Brier
difference on the shared test events excludes zero in its favor (S2), and its Sharpe ratio on
a backdated Kelly simulation is better by Memmel's paired test (S3). See ``docs/ship_gate.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sportstradamus.helpers.bootstrap import bootstrap_mean_ci
from sportstradamus.strategies.profit_sim import extract_sim_returns, simulate_kelly_all
from sportstradamus.training.gate_probability import PROBA_CLIP, calibration_inputs
from sportstradamus.training.gate_rows import decode_strategy_for_frame, gate_row
from sportstradamus.training.gate_thresholds import apply_thresholds
from sportstradamus.training.labels import over_label
from sportstradamus.training.testset import ACTUAL_COL

# Synthetic base date for the supersede S3 Kelly sim. The sim needs monotonic
# per-event dates; using a fixed epoch keeps the date series deterministic and
# independent of wall-clock time. Any fixed date works — only ordering matters.
_SUPERSEDE_S3_BASE_DATE: pd.Timestamp = pd.Timestamp("2026-01-01")

# Supersede gate (S2/S3) constants — see docs/ship_gate.md "research -> devel,
# supersede an incumbent: S1 + S2 + S3".
# Distinct from GATE_SEED so S2's bootstrap doesn't correlate with Gate 1's
# resampling on the same events.
_SUPERSEDE_S2_SEED: int = 2027
# Book implied-probability floor/ceiling for the S3 Kelly sim — a book quote at
# 0.01 implies a 100x payout that swamps a noisy model probability; clip to the
# range a real prop bet actually quotes at.
_SUPERSEDE_BOOK_P_FLOOR: float = 0.05
_SUPERSEDE_BOOK_P_CEILING: float = 0.95
# Initial bankroll for the paired Sharpe sim — units arbitrary; the gate compares
# Sharpe ratios via Memmel inference, so absolute dollars are immaterial.
_SUPERSEDE_S3_INITIAL_BANKROLL: float = 1000.0

# S3 Memmel (2003) paired Sharpe z critical value. Per the lifecycle gate audit
# the bare ``sharpe_c > sharpe_b`` rule has ~50 % Type-I rate; switching to a
# one-sided z > 1.645 test at α = 0.05 restores nominal coverage. Reference:
# Memmel (2003), "Performance Hypothesis Testing with the Sharpe Ratio".
_SUPERSEDE_S3_Z_MIN: float = 1.645
_SUPERSEDE_EVENT_KEY_COLUMNS: tuple[str, ...] = ("Player", "Date", "Line", ACTUAL_COL)


def _supersede_event_keys(frame: pd.DataFrame) -> pd.MultiIndex | None:
    players = frame["Player"].astype("string")
    dates = pd.to_datetime(frame["Date"], errors="coerce", utc=True)
    lines = pd.to_numeric(frame["Line"], errors="coerce")
    results = pd.to_numeric(frame[ACTUAL_COL], errors="coerce")
    if (
        players.isna().any()
        or players.str.len().eq(0).any()
        or dates.isna().any()
        or not np.isfinite(lines.to_numpy(dtype=float)).all()
        or not np.isfinite(results.to_numpy(dtype=float)).all()
    ):
        return None
    return pd.MultiIndex.from_arrays(
        [players.astype(str), dates, lines.astype(float), results.astype(float)],
        names=_SUPERSEDE_EVENT_KEY_COLUMNS,
    )


def _align_supersede_events(
    baseline: pd.DataFrame, candidate: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Return exact shared events in deterministic order, or ``None`` when identity is unsafe.

    CSV row numbers are serialization details, not event identity. Pair on the
    player, normalized event date, quoted line, and realized result instead. The
    result belongs in the key so two rows whose outcomes disagree can never be
    compared as the same event. A duplicate key in either side is ambiguous once
    the original matrix index has been discarded, so fail closed rather than
    manufacture an ordinal pairing that depends on row order.
    """
    required = set(_SUPERSEDE_EVENT_KEY_COLUMNS)
    if not required.issubset(baseline.columns) or not required.issubset(candidate.columns):
        return None

    baseline_keys = _supersede_event_keys(baseline)
    candidate_keys = _supersede_event_keys(candidate)
    if baseline_keys is None or candidate_keys is None:
        return None
    shared = baseline_keys.unique().intersection(candidate_keys.unique()).sort_values()
    if shared.empty:
        return None

    baseline_mask = baseline_keys.isin(shared)
    candidate_mask = candidate_keys.isin(shared)
    baseline_shared_keys = baseline_keys[baseline_mask]
    candidate_shared_keys = candidate_keys[candidate_mask]
    if baseline_shared_keys.duplicated().any() or candidate_shared_keys.duplicated().any():
        return None

    baseline_aligned = baseline.loc[baseline_mask].copy()
    candidate_aligned = candidate.loc[candidate_mask].copy()
    baseline_aligned.index = baseline_shared_keys
    candidate_aligned.index = candidate_shared_keys
    return (
        baseline_aligned.reindex(shared).reset_index(drop=True),
        candidate_aligned.reindex(shared).reset_index(drop=True),
    )


def supersede_paired_brier_ci(
    b_df: pd.DataFrame, c_df: pd.DataFrame
) -> tuple[int, float, float, float] | None:
    """S2 — paired Brier CI on exact shared events from two test sets.

    ``d_i = brier_baseline_i - brier_candidate_i`` per shared event. Positive ``d``
    ⇒ candidate has lower Brier; the gate fires when the 95% percentile CI of
    ``mean(d)`` strictly excludes 0 from below (``ci_lo > 0``). Returns
    ``(n_shared, mean, ci_lo, ci_hi)`` or ``None`` if either frame lacks the
    requisite columns or the intersection is empty.
    """
    if "P" not in b_df.columns or "P" not in c_df.columns:
        return None
    aligned = _align_supersede_events(b_df, c_df)
    if aligned is None:
        return None
    b_aligned, c_aligned = aligned
    p_b = pd.to_numeric(b_aligned["P"], errors="coerce").to_numpy(dtype=float)
    p_c = pd.to_numeric(c_aligned["P"], errors="coerce").to_numpy(dtype=float)
    usable = np.isfinite(p_b) & np.isfinite(p_c)
    if not usable.any():
        return None
    b_aligned = b_aligned.loc[usable]
    c_aligned = c_aligned.loc[usable]
    p_b = np.clip(p_b[usable], PROBA_CLIP, 1.0 - PROBA_CLIP)
    p_c = np.clip(p_c[usable], PROBA_CLIP, 1.0 - PROBA_CLIP)
    y = over_label(c_aligned["Result"], c_aligned["Line"])
    brier_b = (p_b - y) ** 2
    brier_c = (p_c - y) ** 2
    d = brier_b - brier_c
    rng = np.random.default_rng(_SUPERSEDE_S2_SEED)
    mean, lo, hi = bootstrap_mean_ci(d, rng)
    return len(b_aligned), mean, lo, hi


def bet_frame_from_test_set(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """Adapt a test-set frame to the per-bet schema ``simulate_kelly_all`` expects.

    For each event the model picks the **EV side** (``over`` if ``pred >= Line`` else
    ``under``). The bet's ``Model P`` is the model's probability on that side;
    ``Boost`` is the decimal-odds payout ``1 / clip(book_p)`` and
    ``Platform="Sleeper"`` makes
    :func:`sportstradamus.strategies.profit_sim.compute_payout` return the net
    ``boost - 1``; the sim's Kelly branch rebuilds decimal odds as ``net + 1`` (so
    the fraction is unchanged) and settles winners at net, giving each event a
    well-defined Kelly stake and return. Synthetic monotonic dates make each event
    its own "day" so the resulting return series has per-event resolution.
    A tie pushes and returns the stake, so tie rows are left out and ``Hit`` stays binary.
    Returns an empty frame when ``Odds`` / ``P`` / ``Line`` are absent.
    """
    if calibration_inputs(df) is None or "Odds" not in df.columns:
        return pd.DataFrame()
    sub = (
        df[["P", "Odds", "Line", ACTUAL_COL, pred_col]].replace([np.inf, -np.inf], np.nan).dropna()
    )
    sub = sub[sub[ACTUAL_COL] != sub["Line"]]
    if sub.empty:
        return pd.DataFrame()
    p_model_over = np.clip(sub["P"].to_numpy(dtype=float), PROBA_CLIP, 1.0 - PROBA_CLIP)
    p_book_over = np.clip(
        1.0 - sub["Odds"].to_numpy(dtype=float),
        _SUPERSEDE_BOOK_P_FLOOR,
        _SUPERSEDE_BOOK_P_CEILING,
    )
    pred = sub[pred_col].to_numpy(dtype=float)
    line = sub["Line"].to_numpy(dtype=float)
    result = sub[ACTUAL_COL].to_numpy(dtype=float)

    bet_over = pred >= line
    p_model = np.where(bet_over, p_model_over, 1.0 - p_model_over)
    p_book = np.where(bet_over, p_book_over, 1.0 - p_book_over)
    payout_decimal = 1.0 / p_book
    hit_over = result > line
    hit = np.where(bet_over, hit_over, ~hit_over)

    n = len(sub)
    dates = [(_SUPERSEDE_S3_BASE_DATE + pd.Timedelta(days=int(i))).date() for i in range(n)]
    return pd.DataFrame(
        {
            "Player": [f"E{i}" for i in range(n)],
            "Market": "supersede",
            "Platform": "Sleeper",
            "Boost": payout_decimal,
            "Win Prob": p_model,
            "Model EV": p_model,
            "Kelly": p_model * payout_decimal,
            "Market EV": 1.0,
            "Hit": hit,
            "_date": dates,
        }
    )


def memmel_sharpe_z(b_returns: np.ndarray, c_returns: np.ndarray) -> tuple[float, float, float]:
    """Memmel (2003) closed-form test for the difference of paired Sharpe ratios.

    Given paired return series with means μ_b, μ_c, stdevs σ_b, σ_c, and
    Pearson correlation ρ, the z-statistic for ``SR_c - SR_b`` is::

        Var(SR_c - SR_b) ≈ (1 / T) * (
            2 * (1 - ρ)
            + 0.5 * (SR_b² + SR_c²)
            - SR_b * SR_c * ρ²
        )
        z = (SR_c - SR_b) / sqrt(Var)

    The last term is Memmel's correction of a misprint in Jobson and Korkie (1981). The test
    assumes serially independent, jointly normal returns; under a true null z is standard normal.

    Replaces the bare ``sharpe_c > sharpe_b`` rule, which the lifecycle gate
    audit measured at ~50 % Type-I rate. Returns ``(SR_b, SR_c, z)``.
    Degenerate inputs (zero variance, length < 2, non-finite variance) return
    ``z = 0`` rather than raising — the caller treats those as "no
    information, hold".

    References: Memmel, C. (2003), "Performance Hypothesis Testing with the
    Sharpe Ratio", Finance Letters 1:21–23; Jobson, J. D. and Korkie, B. M. (1981),
    "Performance Hypothesis Testing with the Sharpe and Treynor Measures", Journal of
    Finance 36:889–908.
    """
    b = np.asarray(b_returns, dtype=float)
    c = np.asarray(c_returns, dtype=float)
    n = min(len(b), len(c))
    if n < 2:
        return 0.0, 0.0, 0.0
    b = b[:n]
    c = c[:n]
    sd_b = float(np.std(b, ddof=0))
    sd_c = float(np.std(c, ddof=0))
    sr_b = float(np.mean(b)) / sd_b if sd_b > 0 else 0.0
    sr_c = float(np.mean(c)) / sd_c if sd_c > 0 else 0.0
    if sd_b == 0.0 or sd_c == 0.0:
        return sr_b, sr_c, 0.0
    rho = float(np.corrcoef(b, c)[0, 1])
    if not np.isfinite(rho):
        rho = 0.0
    var = (1.0 / n) * (2.0 * (1.0 - rho) + 0.5 * (sr_b**2 + sr_c**2) - sr_b * sr_c * rho**2)
    if not np.isfinite(var) or var <= 0.0:
        return sr_b, sr_c, 0.0
    z = (sr_c - sr_b) / float(np.sqrt(var))
    if not np.isfinite(z):
        return sr_b, sr_c, 0.0
    return sr_b, sr_c, float(z)


def supersede_paired_sharpe(
    b_df: pd.DataFrame, c_df: pd.DataFrame, pred_col: str
) -> tuple[float, float, float] | None:
    """S3 — paired Sharpe + Memmel z from a Kelly-all sim on shared events.

    Returns ``(sharpe_baseline, sharpe_candidate, memmel_z)`` or ``None``
    when either frame can't be adapted to a bet frame (no ``Odds`` column
    or empty intersection). The verdict layer ships on ``z > 1.645``; the
    raw Sharpe pair is preserved for the headline + scorecard row.
    """
    aligned = _align_supersede_events(b_df, c_df)
    if aligned is None:
        return None
    b_aligned, c_aligned = aligned
    needed = {"P", "Odds", "Line", ACTUAL_COL, pred_col}
    if not needed.issubset(b_aligned.columns) or not needed.issubset(c_aligned.columns):
        return None
    b_numeric = b_aligned[list(needed)].apply(pd.to_numeric, errors="coerce")
    c_numeric = c_aligned[list(needed)].apply(pd.to_numeric, errors="coerce")
    usable = np.isfinite(b_numeric.to_numpy(dtype=float)).all(axis=1) & np.isfinite(
        c_numeric.to_numpy(dtype=float)
    ).all(axis=1)
    if not usable.any():
        return None
    b_bets = bet_frame_from_test_set(b_aligned.loc[usable], pred_col)
    c_bets = bet_frame_from_test_set(c_aligned.loc[usable], pred_col)
    if b_bets.empty or c_bets.empty:
        return None
    b_sim = simulate_kelly_all(
        b_bets, prob_col="Win Prob", initial_bankroll=_SUPERSEDE_S3_INITIAL_BANKROLL
    )
    c_sim = simulate_kelly_all(
        c_bets, prob_col="Win Prob", initial_bankroll=_SUPERSEDE_S3_INITIAL_BANKROLL
    )
    b_returns = extract_sim_returns(b_sim, _SUPERSEDE_S3_INITIAL_BANKROLL)
    c_returns = extract_sim_returns(c_sim, _SUPERSEDE_S3_INITIAL_BANKROLL)
    sr_b, sr_c, z = memmel_sharpe_z(b_returns, c_returns)
    return float(sr_b), float(sr_c), float(z)


def supersede_verdict(
    b_df: pd.DataFrame,
    c_df: pd.DataFrame,
    pred_col: str,
    *,
    league: str = "",
    market: str = "",
    strategy: str = "candidate",
) -> dict[str, object]:
    """Run S1 + S2 + S3 on a row-aligned baseline / candidate pair.

    Returns a dict with all gate measurements plus ``ship`` (the AND of all
    three). Missing inputs propagate as ``None``/``False`` for the affected
    gates; the ``ship`` verdict is conservative — a ``None``-flagged gate
    fails. See `docs/ship_gate.md`'s "research -> devel, supersede an incumbent"
    table for the rules.
    """
    out: dict[str, object] = {}
    decode_strategy = decode_strategy_for_frame(c_df, league, market)
    c_row = apply_thresholds(
        gate_row(
            c_df,
            pred_col,
            league=league,
            market=market,
            strategy=strategy,
            decode_strategy=decode_strategy,
        )
    )
    out["s1_pass"] = bool(c_row.get("ship", False))

    s2 = supersede_paired_brier_ci(b_df, c_df)
    if s2 is None:
        out.update(s2_n=None, s2_mean=None, s2_ci_lo=None, s2_ci_hi=None, s2_pass=False)
    else:
        n, mean, lo, hi = s2
        out.update(s2_n=n, s2_mean=mean, s2_ci_lo=lo, s2_ci_hi=hi, s2_pass=lo > 0)

    s3 = supersede_paired_sharpe(b_df, c_df, pred_col)
    if s3 is None:
        out.update(
            s3_sharpe_baseline=None,
            s3_sharpe_candidate=None,
            s3_memmel_z=None,
            s3_pass=False,
        )
    else:
        sb, sc, z = s3
        out.update(
            s3_sharpe_baseline=sb,
            s3_sharpe_candidate=sc,
            s3_memmel_z=z,
            s3_pass=z > _SUPERSEDE_S3_Z_MIN,
        )

    out["ship"] = bool(out["s1_pass"] and out["s2_pass"] and out["s3_pass"])
    return out


def supersede_headline(v: dict[str, object]) -> str:
    """One-line stdout headline for a supersede verdict."""

    def f(key: str, fmt: str = "+.4f") -> str:
        x = v.get(key)
        return "nan" if x is None else format(float(x), fmt)

    parts = [
        f"S1={'PASS' if v.get('s1_pass') else 'FAIL'}",
        f"S2 d_mean {f('s2_mean')} [{f('s2_ci_lo')}, {f('s2_ci_hi')}] "
        f"n={v.get('s2_n', 'nan')} → {'PASS' if v.get('s2_pass') else 'FAIL'}",
        f"S3 sharpe base→cand {f('s3_sharpe_baseline', '.3f')} → "
        f"{f('s3_sharpe_candidate', '.3f')} (z {f('s3_memmel_z', '+.2f')}) "
        f"→ {'PASS' if v.get('s3_pass') else 'FAIL'}",
        f"[{'SUPERSEDE' if v.get('ship') else 'HOLD'}]",
    ]
    return "  ".join(parts)
