#!/usr/bin/env python3
"""Per-cell ship-gate scorecard CLI for trained LightGBMLSS models.

Audits the test-set CSV ``meditate`` dumps (``data/test_sets/{LEAGUE}_{market}.csv``) with
the six offline gates (``training.gate_rows``, see ``docs/ship_gate.md``) that
``training.report.report()`` merges into the wide ``model_stats.parquet`` row, plus the
compression diagnostics defined here, so the meditate path and this standalone A/B-test
harness share one implementation.

The Click CLI exercises the numerics against arbitrary test sets in three modes: ``single``
(audit one or more cells; optional scorecard CSV output goes to a sandbox path, never
``data/training/``), ``diff`` (baseline vs candidate, prints the supersede S1/S2/S3 verdict),
``--live-window`` (score the last N days of settled history). The CLI never writes
``model_stats.parquet`` — that file is owned by :func:`training.report.report`.

Usage
-----
  poetry run python3 -m sportstradamus.training.scorecard --league NBA
  poetry run python3 -m sportstradamus.training.scorecard \
      --league NBA --market PTS --strategy ratio_baseline --scatter
  poetry run python3 -m sportstradamus.training.scorecard \
      --baseline data/test_sets/NBA_PTS.csv --candidate /tmp/NBA_PTS_centered.csv
"""

from __future__ import annotations

import functools
import importlib.resources as pkg_resources
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import click
import numpy as np
import pandas as pd
import tabulate

from sportstradamus import data
from sportstradamus.helpers.io import read_history
from sportstradamus.helpers.provenance import git_sha
from sportstradamus.training.gate_mean import _corr, _segment_masks
from sportstradamus.training.gate_probability import _brier_skill_score
from sportstradamus.training.gate_rows import (
    DEFAULT_PRED_COL,
    _decode_strategy_for_frame,
    gate_row,
    write_gate_scorecard,
)
from sportstradamus.training.gate_thresholds import _SHIP_GATES, apply_thresholds
from sportstradamus.training.markets import ALL_MARKETS
from sportstradamus.training.model_strategy import validate_strategy_frame
from sportstradamus.training.supersede import _supersede_headline, supersede_verdict
from sportstradamus.training.testset import ACTUAL_COL, DECILE_COL, N_DECILES, load_test_set

# Breadth target — at least this fraction of each league's markets should clear the
# six gates (docs/ship_gate.md "Top priority"). Drives the per-league rollup.
BREADTH_TARGET_FRAC: float = 0.75

# Research artifacts live outside the package data dir — the run log is an append-only
# experiment journal, not shipped data. Climb scripts -> sportstradamus -> src -> repo
# root and write the log to <repo_root>/research/compression_eval/.
_REPO_ROOT = Path(__file__).resolve().parents[3]
RUN_LOG_PATH = _REPO_ROOT / "research" / "compression_eval" / "compression_eval_log.csv"
SCATTER_DIR = Path("/tmp")

# Sandbox default for the CLI's --scorecard-out flag. ``training.report.report()`` is
# the only writer for the production ``model_stats.parquet``; the CLI's full-audit mode
# still writes a CSV snapshot for ad-hoc inspection, but it lands in /tmp by default so
# A/B-test runs never clobber the per-cell view ``meditate`` produces.
_SCORECARD_SANDBOX_DEFAULT = Path("/tmp/scorecard.csv")

# --live-window mode constants (Stage 0 deliverable 0.3).
# Look-back window for MeanYr computation from the per-league gamelog. Matches
# the deprecated stats path that used ~365 days as the season-to-date baseline.
_MEANYR_LOOKBACK_DAYS = 365
# CSV-shaped column set the existing scorecard() path consumes — preserved
# verbatim so live-mode reuses the offline harness unchanged.
_LIVE_EVAL_COLUMNS = ("MeanYr", "Result", "EV", "P", "Odds", "Line")

# Lookup callable signature used by the live-window adapter. Production
# implementation closes over Stats.gamelog; tests inject a deterministic mock.
MeanYrLookup = Callable[[str, str, pd.Timestamp], float]


@dataclass(frozen=True)
class Scorecard:
    """One experiment's compression summary, written as a run-log row."""

    timestamp: str
    git_sha: str
    strategy: str
    league: str
    market: str
    pred_col: str
    n_rows: int
    global_mae: float
    top_decile_mae: float
    top_decile_bias: float
    compression_ratio: float
    top_decile_compression_ratio: float
    pred_meanyr_corr: float
    result_meanyr_corr: float
    # Appended last so existing compression_eval_log.csv files (written before
    # this field existed) keep appending without breaking pandas concat reads.
    brier_skill_score: float | None
    # Bottom-mean-QUARTILE signed bias + that quartile's empirical (actual) mean,
    # and the top-mean-decile empirical mean. Together they make the calibration
    # ship gate (Universal decision threshold condition 4 / Gate 1) computable
    # directly from the logged scorecard: the bottom quartile drives the relative
    # + absolute low-volume check, the top-decile mean sizes the top-end absolute
    # backstop (top_decile_bias already carries the top-end bias). Appended last
    # for the same CSV-append back-compat reason.
    bottom_quartile_bias: float
    bottom_quartile_mean: float
    top_decile_mean: float
    # Bottom-quartile MAE — the bench-side companion to top_decile_mae. Track 2
    # (supersede) requires both segment MAEs to improve >= 5%, so the bench MAE must
    # be on the scorecard. Appended last for the same CSV-append back-compat reason.
    bottom_quartile_mae: float


def decile_table(df: pd.DataFrame, pred_col: str, n_deciles: int = N_DECILES) -> pd.DataFrame:
    """Build the per-player-mean decile MAE/bias table.

    Args:
        df: Frame from :func:`load_test_set`.
        pred_col: Prediction column name.
        n_deciles: Number of equal-frequency ``MeanYr`` buckets.

    Returns:
        One row per decile with mean ``MeanYr``, count, MAE, signed bias
        (``pred - actual``), and mean predicted vs. actual.
    """
    work = df.copy()
    work["decile"] = pd.qcut(work[DECILE_COL].rank(method="first"), n_deciles, labels=False)
    err = work[pred_col] - work[ACTUAL_COL]
    work["abs_err"] = err.abs()
    work["bias"] = err
    grouped = work.groupby("decile")
    return pd.DataFrame(
        {
            "meanyr": grouped[DECILE_COL].mean(),
            "n": grouped.size(),
            "mae": grouped["abs_err"].mean(),
            "bias": grouped["bias"].mean(),
            "pred_mean": grouped[pred_col].mean(),
            "actual_mean": grouped[ACTUAL_COL].mean(),
        }
    ).reset_index()


def _compression_ratio(actual: np.ndarray, pred: np.ndarray) -> float:
    """Return ``std(pred) / std(actual)``; 1.0 = no compression, <1 = compressed."""
    a_std = float(np.std(actual))
    if a_std == 0.0:
        return float("nan")
    return float(np.std(pred)) / a_std


def scorecard(
    df: pd.DataFrame,
    pred_col: str,
    *,
    strategy: str,
    league: str,
    market: str,
    n_deciles: int = N_DECILES,
) -> Scorecard:
    """Compute the headline compression metrics for one test set.

    The ``*_meanyr_corr`` fields mirror ``training/report.py``'s
    ``ev_meanyr_corr`` / ``result_meanyr_corr`` definition
    (``corr(MeanYr, value - MeanYr)``) so the harness and the training report
    speak the same language.

    Args:
        df: Frame from :func:`load_test_set` (columns: ``MeanYr``, ``Result``,
            ``pred_col``, and optionally ``P``, ``Odds``, ``Line``).
        pred_col: Predicted-mean column to evaluate (``EV`` or ``Blended_EV``).
        strategy: Label written to the run log (e.g. ``"ratio_baseline"``).
        league: League tag written to the run log (e.g. ``"NBA"``).
        market: Market tag written to the run log (e.g. ``"PTS"``).
        n_deciles: Number of equal-frequency ``MeanYr`` buckets.

    Returns:
        A :class:`Scorecard` with global and per-decile compression metrics,
        including ``bottom_quartile_bias`` / ``bottom_quartile_mean`` and
        ``top_decile_mean`` for the calibration ship gate.
    """
    meanyr = df[DECILE_COL].to_numpy()
    actual = df[ACTUAL_COL].to_numpy()
    pred = df[pred_col].to_numpy()

    table = decile_table(df, pred_col, n_deciles)
    top = table.iloc[-1]
    star_mask, bq_mask = _segment_masks(df, n_deciles)
    bottom_quartile_bias = float(np.mean(pred[bq_mask] - actual[bq_mask]))
    bottom_quartile_mean = float(np.mean(actual[bq_mask]))
    bottom_quartile_mae = float(np.mean(np.abs(pred[bq_mask] - actual[bq_mask])))
    brier_skill = _brier_skill_score(df)

    return Scorecard(
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        git_sha=git_sha(),
        strategy=strategy,
        league=league,
        market=market,
        pred_col=pred_col,
        n_rows=len(df),
        global_mae=float(np.abs(pred - actual).mean()),
        top_decile_mae=float(top["mae"]),
        top_decile_bias=float(top["bias"]),
        compression_ratio=_compression_ratio(actual, pred),
        top_decile_compression_ratio=_compression_ratio(actual[star_mask], pred[star_mask]),
        pred_meanyr_corr=_corr(meanyr, pred - meanyr),
        result_meanyr_corr=_corr(meanyr, actual - meanyr),
        brier_skill_score=brier_skill,
        bottom_quartile_bias=bottom_quartile_bias,
        bottom_quartile_mean=bottom_quartile_mean,
        top_decile_mean=float(top["actual_mean"]),
        bottom_quartile_mae=bottom_quartile_mae,
    )


# Scatter plot output settings. DPI and figure size are presentation choices,
# not model parameters; named here so they are easy to find and adjust.
_SCATTER_DPI: int = 110
_SCATTER_FIG_INCHES: tuple[int, int] = (7, 7)


def _print_breadth_rollup(scorecard_df: pd.DataFrame) -> None:
    """Print per-league SHIP counts against the breadth target."""
    for league in sorted(scorecard_df["league"].unique()):
        sub = scorecard_df[scorecard_df["league"] == league]
        n_pass = int(sub["ship"].sum())
        n_markets = len(ALL_MARKETS.get(league, {}))
        target = int(np.ceil(BREADTH_TARGET_FRAC * n_markets)) if n_markets else 0
        flag = "OK" if n_pass >= target else "SHORT"
        click.echo(
            f"  {league}: {n_pass}/{n_markets} markets ship "
            f"(target >={target} for {BREADTH_TARGET_FRAC:.0%}; {len(sub)} evaluated) [{flag}]"
        )


def _print_ship_summary(rows: list[dict[str, object]]) -> None:
    """Bottom-line SHIP/KILL verdict per cell, so a sweep's result reads without
    scrolling back through the per-cell decile tables. ANSI-styled cells misalign
    inside a tabulate table, so the table stays plain text and only the tally is colored.
    """
    summary = []
    for row in rows:
        ships = bool(row["ship"])
        failed = [g for g in _SHIP_GATES if not row.get(f"{g}_pass", True)]
        summary.append(
            [
                f"{row['league']}_{row['market']}",
                "SHIP" if ships else "KILL",
                "-" if ships else " ".join(failed),
            ]
        )
    click.echo("\nSHIP SUMMARY")
    click.echo(
        tabulate.tabulate(summary, headers=["cell", "verdict", "failed gates"], tablefmt="github")
    )
    n_ship = sum(bool(row["ship"]) for row in rows)
    click.secho(f"{n_ship}/{len(rows)} cells ship", fg="green" if n_ship == len(rows) else "red")


def _gate_headline(row: dict[str, object]) -> str:
    """One-line per-cell gate summary for stdout, with SHIP / KILL verdict.

    Cells with no book ``Odds`` get a ``(no Odds; G1 auto-pass)`` note, book-thin cells
    (``g1_book_thin``) a ``(book-thin ...; G1 fails)`` one. When the row has been
    augmented by :func:`apply_thresholds`, the line ends with ``[SHIP]`` or
    ``[KILL: g3 g4 ...]`` naming the failing gates.
    """

    def f(key: str, fmt: str = "+.4f") -> str:
        v = row.get(key)
        return "nan" if v is None else format(float(v), fmt)

    head = (
        f"G1 brier_diff {f('g1_brier_diff_mean')} "
        f"[{f('g1_brier_diff_ci_lo')}, {f('g1_brier_diff_ci_hi')}]  "
        f"G2 star_z {f('g2_star_z', '.2f')}  G3 bench_z {f('g3_bench_z', '.2f')}  "
        f"G4 iqr_ratio {f('g4_iqr_ratio', '.3f')}  "
        f"G5 ece_db {f('g5_ece_debiased', '.4f')} (raw {f('g5_ece', '.4f')})"
    )
    if row.get("g6_star_ci_hi") is not None:
        head += f"  G6 star_hi {f('g6_star_ci_hi', '.3f')} / ref {f('g6_star_ref', '.3f')}"
    if row.get("g1_book_thin"):
        head += "  (book-thin: sportsbook rows below the cluster floor; G1 fails)"
    elif row.get("g1_brier_diff_mean") is None:
        head += "  (no Odds; G1 auto-pass)"
    if "ship" in row:
        if row["ship"]:
            head += "  [SHIP]"
        else:
            failed = [g for g in _SHIP_GATES if not row.get(f"{g}_pass", True)]
            head += f"  [KILL: {' '.join(failed)}]"
    return head


def append_run_log(card: Scorecard, log_path: Path) -> None:
    """Append a scorecard row to the cross-session run log CSV.

    The :class:`Scorecard` schema only grows (new fields are appended last), so a
    log first written under an older, shorter header keeps that stale header while
    later rows carry the extra trailing columns — a ragged file ``pd.read_csv``
    rejects. When the on-disk header no longer matches the current columns,
    re-header the whole file (back-filling new columns as NaN for historical rows)
    before appending; otherwise take the plain append fast path.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([asdict(card)])
    if not log_path.exists():
        row.to_csv(log_path, index=False)
        return
    with log_path.open() as fh:
        on_disk_header = fh.readline().rstrip("\r\n")
    if on_disk_header == ",".join(row.columns):
        row.to_csv(log_path, mode="a", header=False, index=False)
        return
    migrated = pd.read_csv(log_path).reindex(columns=row.columns)
    pd.concat([migrated, row], ignore_index=True).to_csv(log_path, index=False)


def write_scatter(df: pd.DataFrame, pred_col: str, out_path: Path, title: str) -> None:
    """Write a predicted-vs-actual scatter colored by MeanYr decile.

    matplotlib is imported lazily so the numeric path (and its unit tests) does
    not require a display backend or the optional plotting dependency.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    work = df.copy()
    work["decile"] = pd.qcut(work[DECILE_COL].rank(method="first"), N_DECILES, labels=False)
    fig, ax = plt.subplots(figsize=_SCATTER_FIG_INCHES)
    sc = ax.scatter(
        work[ACTUAL_COL], work[pred_col], c=work["decile"], cmap="viridis", s=8, alpha=0.4
    )
    lim = [0, float(max(work[ACTUAL_COL].max(), work[pred_col].max()))]
    ax.plot(lim, lim, "r--", linewidth=1, label="y = x (perfect)")
    ax.set_xlabel("Actual")
    ax.set_ylabel(f"Predicted ({pred_col})")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.colorbar(sc, ax=ax, label="MeanYr decile")
    fig.tight_layout()
    fig.savefig(out_path, dpi=_SCATTER_DPI)
    plt.close(fig)


def _print_table(table: pd.DataFrame) -> None:
    click.echo(
        f"{'decile':>6} {'meanyr':>8} {'n':>6} {'mae':>8} {'bias':>8} {'pred':>8} {'actual':>8}"
    )
    for _, r in table.iterrows():
        click.echo(
            f"{int(r['decile']):>6} {r['meanyr']:>8.2f} {int(r['n']):>6} "
            f"{r['mae']:>8.3f} {r['bias']:>+8.3f} {r['pred_mean']:>8.2f} "
            f"{r['actual_mean']:>8.2f}"
        )


def _resolve_test_sets(test_sets_dir: Path, league: str | None, market: str | None) -> list[Path]:
    """Resolve the CSV files to evaluate from --league/--market filters."""
    paths = sorted(test_sets_dir.glob("*.csv"))
    if league:
        paths = [p for p in paths if p.stem.startswith(f"{league}_")]
    if market:
        paths = [p for p in paths if p.stem == f"{league}_{market}".replace(" ", "-")]
    return paths


def _history_to_eval_frame(
    history: pd.DataFrame,
    league: str,
    market: str,
    window_days: int,
    meanyr_lookup: MeanYrLookup,
) -> pd.DataFrame:
    """Project history.parquet rows into the offline scorecard()-shaped frame.

    Filters to ``(league, market)`` settled offers within ``window_days`` and
    constructs the CSV-shaped columns the existing harness expects:
    ``MeanYr`` from the injected lookup; ``Result`` from ``Actual``; ``EV``
    from prediction-level ``Model EV`` (raw-stat units); ``P`` normalized to
    model OVER-probability and ``Odds`` normalized to book UNDER-probability
    so the existing :func:`_brier_skill_score` semantics hold unchanged.
    """
    if history.empty:
        return pd.DataFrame(columns=list(_LIVE_EVAL_COLUMNS))
    dated = history.copy()
    cutoff = pd.Timestamp(datetime.now(UTC).date()) - pd.Timedelta(days=window_days)
    dated["_date"] = pd.to_datetime(dated["Date"], errors="coerce")
    mask = (
        (dated["League"] == league)
        & (dated["Market"] == market)
        & dated["Actual"].notna()
        & dated["_date"].notna()
        & (dated["_date"] >= cutoff)
    )
    subset = dated.loc[mask].copy()
    if subset.empty:
        return pd.DataFrame(columns=list(_LIVE_EVAL_COLUMNS))

    over_mask = subset["Bet"].eq("Over").to_numpy()
    model_p = subset["Win Prob"].to_numpy()
    books_p = subset["Market Prob"].to_numpy()
    out = pd.DataFrame(
        {
            "MeanYr": [
                meanyr_lookup(player, market, date)
                for player, date in zip(subset["Player"], subset["_date"], strict=False)
            ],
            "Result": subset["Actual"].astype(float).to_numpy(),
            "EV": subset["Projection"].astype(float).to_numpy(),
            "P": np.where(over_mask, model_p, 1.0 - model_p),
            "Odds": np.where(over_mask, 1.0 - books_p, books_p),
            "Line": subset["Line"].astype(float).to_numpy(),
        }
    )
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out.reset_index(drop=True)


def _make_meanyr_lookup_from_gamelog(gamelog: pd.DataFrame, date_col: str) -> MeanYrLookup:
    """Closure that returns the player's prior-365-day mean of the market column.

    ``date_col`` is the gamelog's date-column name (varies per league via
    ``Stats.log_strings["date"]``). The closure returns NaN when the player is
    absent, the market column is missing, or the look-back window is empty.
    """
    if gamelog is None or gamelog.empty:
        return lambda player, market, date: float("nan")
    gl = gamelog.copy()
    gl[date_col] = pd.to_datetime(gl[date_col], errors="coerce")

    def lookup(player: str, market: str, date: pd.Timestamp) -> float:
        if market not in gl.columns:
            return float("nan")
        window_start = date - pd.Timedelta(days=_MEANYR_LOOKBACK_DAYS)
        prior = gl[
            (gl.get("playerName", gl.get("player display name", "")) == player)
            & (gl[date_col] < date)
            & (gl[date_col] >= window_start)
        ]
        if prior.empty:
            return float("nan")
        return float(prior[market].mean())

    return lookup


@functools.cache
def _load_league_stats_lookup(league: str) -> MeanYrLookup:
    """Load the league's Stats class once and return a MeanYr lookup callable.

    Caches across calls within a process so multi-league --live-window runs pay
    the gamelog load cost once per league. Returns a NaN-only lookup when the
    league or gamelog is unavailable so the live-window mode degrades gracefully.
    """
    from sportstradamus.nightly import LEAGUE_CLASSES

    stats_cls = LEAGUE_CLASSES.get(league)
    if stats_cls is None:
        return lambda player, market, date: float("nan")
    obj = stats_cls()
    try:
        obj.load()
    except Exception:
        return lambda player, market, date: float("nan")
    gamelog = getattr(obj, "gamelog", pd.DataFrame())
    date_col = getattr(obj, "log_strings", {}).get("date", "gameDate")
    return _make_meanyr_lookup_from_gamelog(gamelog, date_col)


def _print_live_scorecard(card: Scorecard, stem: str, pred_col: str) -> None:
    """Print the live-window scorecard summary in the same shape as offline mode."""
    click.echo(f"\n=== {stem}  ({pred_col}, n={card.n_rows}) ===")
    click.echo(
        f"strategy={card.strategy}  "
        f"global_mae={card.global_mae:.3f}  "
        f"top_decile_mae={card.top_decile_mae:.3f}  "
        f"top_decile_bias={card.top_decile_bias:+.3f}  "
        f"bottom_quartile_bias={card.bottom_quartile_bias:+.3f}  "
        f"compression_ratio={card.compression_ratio:.3f} "
        f"(top {card.top_decile_compression_ratio:.3f})"
    )
    click.echo(
        f"result_meanyr_corr={card.result_meanyr_corr:+.3f}  "
        f"pred_meanyr_corr={card.pred_meanyr_corr:+.3f}"
    )
    if card.brier_skill_score is not None:
        click.echo(f"brier_skill_score={card.brier_skill_score:+.3f}")


def _resolve_live_cells(
    history: pd.DataFrame, league: str | None, market: str | None
) -> list[tuple[str, str]]:
    """Return distinct ``(league, market)`` pairs present in history matching filters."""
    if history.empty:
        return []
    settled = history[history["Actual"].notna()]
    if settled.empty:
        return []
    if league:
        settled = settled[settled["League"] == league]
    if market:
        settled = settled[settled["Market"] == market]
    return sorted({(row.League, row.Market) for row in settled.itertuples(index=False)})


def _resolve_diff_cell(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    league: str | None,
    market: str | None,
) -> tuple[str, str]:
    baseline_identity, _ = validate_strategy_frame(baseline)
    candidate_identity, _ = validate_strategy_frame(candidate)
    if (baseline_identity is None) != (candidate_identity is None):
        raise click.UsageError("Diff mode cannot mix legacy and generic strategy identities.")
    if baseline_identity is None:
        return league or "", (market or "").replace(" ", "-")

    baseline_cell = (
        baseline_identity.league,
        baseline_identity.market.replace(" ", "-"),
    )
    candidate_cell = (
        candidate_identity.league,
        candidate_identity.market.replace(" ", "-"),
    )
    if baseline_cell != candidate_cell:
        raise click.UsageError("Diff mode requires baseline and candidate from the same cell.")
    requested_cell = (league or baseline_cell[0], (market or baseline_cell[1]).replace(" ", "-"))
    if requested_cell != baseline_cell:
        raise click.UsageError("Diff mode cell does not match the generic strategy identity.")
    return requested_cell


@click.command()
@click.option("--league", default=None, help="Filter test sets by league (e.g. NBA).")
@click.option("--market", default=None, help="Single market stem (requires --league).")
@click.option(
    "--pred-col",
    type=click.Choice(["EV", "Blended_EV"]),
    default=DEFAULT_PRED_COL,
    help="Predicted-mean column to evaluate. Blended_EV = fused ship gate (default); EV = raw model.",
)
@click.option("--strategy", default="unlabeled", help="Strategy label for the run log.")
@click.option("--deciles", default=N_DECILES, show_default=True, help="Number of buckets.")
@click.option("--scatter/--no-scatter", default=False, help="Write a scatter PNG to /tmp.")
@click.option(
    "--test-sets-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override the test_sets directory (defaults to the package data dir).",
)
@click.option(
    "--baseline",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Diff mode: baseline test-set CSV.",
)
@click.option(
    "--candidate",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Diff mode: candidate test-set CSV (compared against --baseline).",
)
@click.option("--no-log", is_flag=True, default=False, help="Skip appending to the run log.")
@click.option(
    "--scorecard/--no-scorecard",
    "write_scorecard",
    default=True,
    help="On a full audit, write the per-cell six-gate scorecard CSV (model + oracle).",
)
@click.option(
    "--scorecard-out",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Gate scorecard CSV path. Defaults to /tmp/scorecard.csv on a full audit "
        "(no --league/--market filter); a filtered run only writes when this flag "
        "is given explicitly. The production model_stats.parquet is owned by "
        "training.report.report() and is never touched by this CLI."
    ),
)
@click.option(
    "--live-window",
    type=int,
    default=None,
    help=(
        "Score the last N days of settled offers from history.parquet instead "
        "of test_sets CSVs. Reuses the offline decile-bias path; strategy label "
        "becomes `live_{N}d` unless --strategy is given."
    ),
)
def main(
    league: str | None,
    market: str | None,
    pred_col: str,
    strategy: str,
    deciles: int,
    scatter: bool,
    test_sets_dir: Path | None,
    baseline: Path | None,
    candidate: Path | None,
    no_log: bool,
    write_scorecard: bool,
    scorecard_out: Path | None,
    live_window: int | None,
) -> None:
    """Score compression on dumped test sets, diff two strategies, or score live data."""
    # style: allow-complexity — scorecard entrypoint: a 3-mode dispatcher
    # (live-window / baseline-candidate / test-set sweep), each a guarded
    # sequential block. The residual CC is mode selection plus click UsageError
    # input validation, not nested logic.
    log_path = Path(str(RUN_LOG_PATH))

    if live_window is not None:
        if baseline or candidate:
            raise click.UsageError("--live-window cannot combine with --baseline/--candidate.")
        if test_sets_dir is not None:
            raise click.UsageError("--live-window does not use --test-sets-dir.")
        live_strategy = strategy if strategy != "unlabeled" else f"live_{live_window}d"
        history = read_history()
        if history.empty:
            raise click.UsageError("history.parquet is empty; nothing to score.")
        cells = _resolve_live_cells(history, league, market)
        if not cells:
            raise click.UsageError("No settled offers match the --league/--market filters.")
        for cell_league, cell_market in cells:
            lookup = _load_league_stats_lookup(cell_league)
            frame = _history_to_eval_frame(history, cell_league, cell_market, live_window, lookup)
            if frame.empty:
                click.echo(f"{cell_league}_{cell_market}: no offers in last {live_window}d.")
                continue
            # history.parquet carries only the raw model mean (Model EV -> EV); the fused
            # Blended_EV lives in the dumped test-set CSVs, so live monitoring scores EV.
            card = scorecard(
                frame,
                "EV",
                strategy=live_strategy,
                league=cell_league,
                market=cell_market,
                n_deciles=deciles,
            )
            _print_live_scorecard(card, f"{cell_league}_{cell_market}", "EV")
            if not no_log:
                append_run_log(card, log_path)
        return

    if baseline or candidate:
        if not (baseline and candidate):
            raise click.UsageError("--baseline and --candidate must be given together.")
        if bool(league) != bool(market):
            raise click.UsageError(
                "Diff mode requires --league and --market together when identifying a cell."
            )
        b_df = load_test_set(baseline, pred_col)
        c_df = load_test_set(candidate, pred_col)
        diff_league, diff_market = _resolve_diff_cell(b_df, c_df, league, market)
        baseline_decode = _decode_strategy_for_frame(b_df, diff_league, diff_market)
        candidate_decode = _decode_strategy_for_frame(c_df, diff_league, diff_market)
        b_row = apply_thresholds(
            gate_row(
                b_df,
                pred_col,
                league=diff_league,
                market=diff_market,
                strategy="baseline",
                decode_strategy=baseline_decode,
            )
        )
        c_row = apply_thresholds(
            gate_row(
                c_df,
                pred_col,
                league=diff_league,
                market=diff_market,
                strategy=strategy,
                decode_strategy=candidate_decode,
            )
        )
        click.echo(f"baseline : {baseline.name}")
        _print_table(decile_table(b_df, pred_col, deciles))
        click.echo(_gate_headline(b_row))
        click.echo(f"\ncandidate: {candidate.name}")
        _print_table(decile_table(c_df, pred_col, deciles))
        click.echo(_gate_headline(c_row))
        verdict = supersede_verdict(
            b_df,
            c_df,
            pred_col,
            league=diff_league,
            market=diff_market,
            strategy=strategy,
        )
        click.echo(f"\nsupersede: {_supersede_headline(verdict)}")
        return

    resolved_dir = test_sets_dir or Path(str(pkg_resources.files(data) / "test_sets"))
    if not resolved_dir.exists():
        raise click.UsageError(f"No test_sets directory at {resolved_dir}. Run `meditate` first.")
    paths = _resolve_test_sets(resolved_dir, league, market)
    if not paths:
        raise click.UsageError("No matching test-set CSVs found.")

    rows: list[dict[str, object]] = []
    for path in paths:
        stem = path.stem
        lg, _, mkt = stem.partition("_")
        df = load_test_set(path, pred_col)
        card = scorecard(df, pred_col, strategy=strategy, league=lg, market=mkt, n_deciles=deciles)
        decode_strategy = _decode_strategy_for_frame(df, lg, mkt)
        row = apply_thresholds(
            gate_row(
                df,
                pred_col,
                league=lg,
                market=mkt,
                strategy=strategy,
                decode_strategy=decode_strategy,
            )
        )
        rows.append(row)
        click.echo(f"\n=== {stem}  ({pred_col}, n={card.n_rows}) ===")
        _print_table(decile_table(df, pred_col, deciles))
        click.echo(
            f"compression_ratio={card.compression_ratio:.3f} "
            f"(top {card.top_decile_compression_ratio:.3f})  "
            f"result_meanyr_corr={card.result_meanyr_corr:+.3f}  "
            f"pred_meanyr_corr={card.pred_meanyr_corr:+.3f}"
        )
        click.echo(_gate_headline(row))
        if scatter:
            out = SCATTER_DIR / f"compression_{stem}_{pred_col}.png"
            write_scatter(df, pred_col, out, f"{stem} — {strategy}")
            click.echo(f"scatter: {out}")
        if not no_log:
            append_run_log(card, log_path)

    if rows:
        _print_ship_summary(rows)

    # Gate scorecard snapshot. Only a FULL audit (no league/market filter) auto-writes
    # the sandbox scorecard, so a filtered run can't clobber it down to a subset; a
    # filtered run still writes when --scorecard-out is given explicitly. The
    # production model_stats.parquet is owned by training.report.report() and is
    # never written from this CLI path.
    if write_scorecard and rows:
        if scorecard_out is not None:
            sc_path: Path | None = scorecard_out
        elif league is None and market is None:
            sc_path = _SCORECARD_SANDBOX_DEFAULT
        else:
            sc_path = None
        if sc_path is not None:
            sc_df = write_gate_scorecard(rows, sc_path)
            click.echo(f"\nGate scorecard ({len(sc_df)} cells): {sc_path}")
            _print_breadth_rollup(sc_df)


if __name__ == "__main__":
    main()
