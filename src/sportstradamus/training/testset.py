"""The test-set dump ``meditate`` writes per cell: its columns and its loader.

``data/test_sets/{LEAGUE}_{market}.csv`` holds one row per held-out prop with the model's
prediction, the family parameters it was drawn from and the realized outcome. Every ship gate
reads a frame loaded here, so the column contract (the decile key, the outcome column, the
component-sum quantiles, the two-part structural columns) has one home.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from sportstradamus.scripts.tail_pricing import served_over
from sportstradamus.training.baselines import get_target_normalization
from sportstradamus.training.group_conditional_cdf import deserialize_two_part_calibration
from sportstradamus.training.model_strategy import (
    STRATEGY_IDENTITY_CSV_COLUMNS,
    validate_strategy_frame,
)
from sportstradamus.training.structural_strategies import TWO_PART_STRATEGY

_STRUCTURAL_ADAPTER_STRATEGY_COL = "StructuralAdapterStrategy"
_STRUCTURAL_CALIBRATION_COL = "StructuralCalibration"
_STRUCTURAL_ROLE_COL = "StructuralRole"
_STRUCTURAL_POSITION_COL = "StructuralPosition"
_STRUCTURAL_F0_COL = "StructuralF0"
_STRUCTURAL_ROUTE_COL = "StructuralRoute"
_STRUCTURAL_FALLBACK_COL = "StructuralFallback"
_TWO_PART_CONTRACT_COLUMNS: frozenset[str] = frozenset(
    {
        _STRUCTURAL_ADAPTER_STRATEGY_COL,
        _STRUCTURAL_CALIBRATION_COL,
        _STRUCTURAL_ROLE_COL,
        _STRUCTURAL_POSITION_COL,
        _STRUCTURAL_F0_COL,
        "SN_Loc",
        "SN_Scale",
        "SN_Alpha",
        "P",
        "P_PrePool",
        "Line",
    }
)

# Default number of player-mean buckets. Deciles are the report's recommended
# slicing granularity for surfacing the compression cluster.
N_DECILES = 10

# Decile key. MeanYr is the player's season-to-date mean and is the only
# per-player signal every dumped test-set CSV carries.
DECILE_COL = "MeanYr"
ACTUAL_COL = "Result"

# A predictive with no closed-form family (a weighted sum of component predictives, a game
# simulation's draws) has no per-row family params for `infer_dist_from_columns` to key on, so
# Gate 4 would silently fall back to the point-IQR estimator. Instead its producer persists the
# CDF endpoints it sampled, and the gate reads them. The four quantiles are the complete set the gate asks for
# (`iqr_pred_analytical` at 0.25/0.75, `dispersion_diagnostics` at 0.10/0.25/0.75/0.90);
# `SUM_CDF` / `SUM_PMF` are evaluated at the row's own realized outcome and nowhere else.
COMPONENT_SUM_DIST = "ComponentSum"
COMPONENT_SUM_QUANTILE_COLUMNS: dict[float, str] = {
    0.10: "SUM_Q10",
    0.25: "SUM_Q25",
    0.75: "SUM_Q75",
    0.90: "SUM_Q90",
}
COMPONENT_SUM_COLUMNS: frozenset[str] = frozenset(
    {"SUM_CDF", "SUM_PMF", *COMPONENT_SUM_QUANTILE_COLUMNS.values()}
)


def load_test_set(path: Path, pred_col: str) -> pd.DataFrame:
    """Load a dumped test-set CSV, keeping only the columns the harness needs.

    Args:
        path: Path to a ``{LEAGUE}_{market}.csv`` produced by ``meditate``.
        pred_col: Predicted-mean column to evaluate (``EV`` or ``Blended_EV``).

    Returns:
        Frame with ``MeanYr``, ``Result``, the prediction column, optional
        priced columns (``P`` as ``tail_pricing.served_over`` reads it, ``Odds``,
        ``Line``), and any per-row
        distribution parameters present (``SN_Loc`` / ``SN_Scale`` /
        ``SN_Alpha`` for SkewNormal, ``MIX_Loc1`` / ``MIX_Loc2`` /
        ``MIX_Scale1`` / ``MIX_Scale2`` / ``MIX_W1`` for the 2-component
        Gaussian mixture, ``R`` / ``NB_P`` for NegBin/ZINB,
        ``DP_MU`` / ``DP_PHI`` for DPO, ``Alpha`` for Gamma/ZAGamma,
        ``Gate`` for the zero-inflated variants, :data:`COMPONENT_SUM_COLUMNS`
        for a family-free component sum).
        Rows with non-finite values in any required column are dropped.

    Raises:
        ValueError: If a required column is missing from the CSV.
    """
    df = pd.read_csv(path)
    if "P" in df:
        df["P"] = served_over(df, path)
    required = {DECILE_COL, ACTUAL_COL, pred_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing required columns: {sorted(missing)}")
    # Opportunistically keep brier-skill inputs when present; older CSVs without
    # them stay loadable and just skip Gates 1 and 5 downstream.
    # Keep both mean columns regardless of pred_col: g2/g3 ship-score the fused
    # ``Blended_EV`` while reporting the raw-``EV`` compression view, and the Gamma PIT
    # reads ``EV`` as a distribution parameter.
    optional = {
        "P",
        "P_PrePool",
        "P_standalone",
        "Odds",
        "Line",
        "Player",
        "Date",
        "QuoteAuthenticity",
        "QuoteSource",
        "EV",
        "Blended_EV",
        # The sportsbook's mean, the baseline a withheld cell's recipes are priced against.
        "Book_EV",
    } & set(df.columns)
    # Per-row distribution params (Operation Ship 75 Step 0.2 G4 audit).
    # ``training.artifacts.step_persist_artifacts`` dumps these; older CSVs
    # predating that dump simply leave them out and the
    # gate falls back to the point-IQR estimator via `infer_dist_from_columns`
    # returning None.
    decode_denom_cols: set[str] = set()
    if "DenomCol" in df.columns:
        denom_values = df["DenomCol"].dropna().astype(str).unique()
        if len(denom_values) != 1:
            raise ValueError(f"{path.name} must persist exactly one DenomCol value")
        denom_col = str(denom_values[0])
        if denom_col not in df.columns:
            raise ValueError(f"{path.name} DenomCol references missing column {denom_col!r}")
        decode_denom_cols = {"DenomCol", denom_col}

    decode_strategy_cols: set[str] = set()
    if "TargetNormalization" in df.columns:
        strategy_values = df["TargetNormalization"].dropna().astype(str).unique()
        if len(strategy_values) != 1:
            raise ValueError(f"{path.name} must persist exactly one TargetNormalization value")
        get_target_normalization(str(strategy_values[0]))
        decode_strategy_cols.add("TargetNormalization")

    dist_params = (
        (
            {
                "SN_Loc",
                "SN_Scale",
                "SN_Alpha",
                "MIX_Loc1",
                "MIX_Loc2",
                "MIX_Scale1",
                "MIX_Scale2",
                "MIX_W1",
                "Mean10",  # centered_additive_mean10 SkewNormal decode re-adds this baseline to loc
                "GamesPlayed",  # centered_additive_eb decode re-adds an EB prior over (MeanYr, GamesPlayed)
                "GlobalMean",  # …shrunk toward this persisted global mean
                "R",
                "NB_P",
                "DP_MU",
                "DP_PHI",
                "Alpha",
                "Gate",
                "PITRecalKnots",  # §6.1 Rung C whole-CDF map g; Gate 4 warps the PIT through it
                _STRUCTURAL_ADAPTER_STRATEGY_COL,
                _STRUCTURAL_CALIBRATION_COL,
                _STRUCTURAL_ROLE_COL,
                _STRUCTURAL_POSITION_COL,
                _STRUCTURAL_F0_COL,
                _STRUCTURAL_ROUTE_COL,
                _STRUCTURAL_FALLBACK_COL,
                *COMPONENT_SUM_COLUMNS,
                *STRATEGY_IDENTITY_CSV_COLUMNS,
            }
            & set(df.columns)
        )
        | decode_denom_cols
        | decode_strategy_cols
    )
    out = df[sorted(required | optional | dist_params)].copy()
    # Filter non-finite rows on required columns only — missing P/Odds/Line rows
    # are filtered locally inside brier_skill_vs_book so older CSVs that lack
    # those columns still pass the harness.
    required_view = out[list(required)].replace([np.inf, -np.inf], np.nan)
    out = out[required_view.notna().all(axis=1)]
    validate_strategy_frame(out)
    two_part_contract(out)
    return out


def two_part_contract(
    df: pd.DataFrame,
) -> tuple[dict[str, Mapping[str, object]], pd.Series, np.ndarray, np.ndarray, np.ndarray] | None:
    """Validate and decode the two-part row contract when it is present.

    The calibration payload is validated per row rather than as one cell-level constant:
    ordinary full-HPO training writes one fit to every row, while a cross-fit run writes each
    row the fit that never saw it. Both are the same contract at the row level.
    """
    # style: allow-complexity — flat row-contract validator; each branch is one
    # distinct contract rule, so splitting would only scatter the checks.
    identity, _ = validate_strategy_frame(df)
    if identity is None or (identity.structural_strategy != TWO_PART_STRATEGY):
        return None

    missing = _TWO_PART_CONTRACT_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"two-part scorecard contract missing columns: {sorted(missing)}")
    calibration = df[_STRUCTURAL_CALIBRATION_COL]
    if calibration.isna().any():
        raise ValueError("StructuralCalibration must carry a nonmissing JSON value on every row")
    payloads = calibration.astype(str)
    blobs = {payload: deserialize_two_part_calibration(payload) for payload in payloads.unique()}

    roles = df[_STRUCTURAL_ROLE_COL].to_numpy()
    if (
        not all(isinstance(value, str) for value in roles)
        or not np.isin(roles, ("low", "high")).all()
    ):
        raise ValueError("StructuralRole must contain only nonmissing low/high strings")

    raw_positions = pd.to_numeric(df[_STRUCTURAL_POSITION_COL], errors="coerce").to_numpy(
        dtype=float
    )
    positions = raw_positions.astype(int, casting="unsafe", copy=False)
    if not np.isfinite(raw_positions).all() or not np.array_equal(raw_positions, positions):
        raise ValueError("StructuralPosition must contain integer league roster codes")

    f0 = pd.to_numeric(df[_STRUCTURAL_F0_COL], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(f0).all() or np.any((f0 < 0.0) | (f0 > 1.0)):
        raise ValueError("StructuralF0 must contain finite probabilities in [0, 1]")

    for column in ("SN_Loc", "SN_Scale", "SN_Alpha", "P", "P_PrePool", "Line"):
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"two-part {column} must be finite on every row")
        if column == "SN_Scale" and np.any(values <= 0.0):
            raise ValueError("two-part SN_Scale must be strictly positive")
        if column in {"P", "P_PrePool"} and np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(f"two-part {column} must lie in [0, 1]")
    if "Gate" in df.columns:
        gate = pd.to_numeric(df["Gate"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(gate).all() or np.any((gate < 0.0) | (gate >= 1.0)):
            raise ValueError("two-part Gate must be finite and lie in [0, 1)")
    return blobs, payloads, f0, roles.astype(str), positions
