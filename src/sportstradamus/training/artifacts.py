"""Persist a fit's artifacts: the model pickle, the scored test set and the player metadata."""

import importlib.resources as pkg_resources
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sportstradamus import data
from sportstradamus.helpers import skewnormal_loc_from_mean
from sportstradamus.helpers.distributions import _dp_mu_from_mean
from sportstradamus.training import baselines
from sportstradamus.training.group_conditional_cdf._pipeline_steps_shared import (
    _aligned_rows,
    _persist_structural_columns,
)
from sportstradamus.training.model_strategy import (
    BASE_STRUCTURAL_STRATEGY,
    MODEL_STRATEGY_MODEL_KEY,
    artifact_identity_columns,
    artifact_namespace,
    get_strategy,
)
from sportstradamus.training.prior_models import keep_prior_model

# Deterministic-mode model pickles live OUTSIDE the installed package tree so
# the research harness can iterate on them without polluting the production
# model dir (`src/sportstradamus/data/models/`). Resolved off __file__ so the
# path is stable regardless of cwd. parents[3] of
# src/sportstradamus/training/artifacts.py is the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DETERMINISTIC_MODEL_ROOT = _REPO_ROOT / "research" / "models" / "deterministic"


def _persist_player_metadata(X_test: pd.DataFrame, splits: dict) -> None:
    # The offline scorecard's Gate 1 takes the wider of the row and game-date (Date) bootstraps
    # as its decisive bound and reports a player-clustered (Player) bound that never decides.
    # Guard is real — some leagues (e.g. team-level markets) omit "Player" entirely.
    if splits.get("players_test") is not None:
        X_test["Player"] = splits["players_test"]
    X_test["Date"] = splits["dates_test"]


def _deterministic_dump_suffix(dist: str, zinb_mode: str) -> str:
    """Deterministic dump subdir suffix, keyed on the *trained* architecture.

    The hurdle two-stage model engages only when ``dist == "ZINB" and zinb_mode == "hurdle"``
    (see ``use_hurdle`` in :func:`train_market`). A cell pins ``zinb_mode`` in stat_meta
    independent of its trained dist, so a ``--dist NegBin`` override on a hurdle-pinned cell
    trains plain NegBin and must dump to the non-hurdle path — keying on the raw flag would
    strand the sweep scorer on a stale ``_hurdle`` subdir.
    """
    return "_hurdle" if dist == "ZINB" and zinb_mode == "hurdle" else ""


def _deterministic_dump_subdir(
    dist: str,
    zinb_mode: str,
    target_normalization: str,
    structural_strategy: str = BASE_STRUCTURAL_STRATEGY,
) -> str:
    """Research artifact namespace, preserving the legacy default exactly."""
    subdir = f"{target_normalization}{_deterministic_dump_suffix(dist, zinb_mode)}"
    strategy_slug = structural_strategy if structural_strategy != BASE_STRUCTURAL_STRATEGY else dist
    return artifact_namespace(subdir, get_strategy(strategy_slug))


def _stage_family_shape_columns(
    X_test: pd.DataFrame,
    *,
    dist: str,
    prob_params: pd.DataFrame,
    weighted_mean: np.ndarray,
    sn_scale_test: np.ndarray | None,
    sn_skew_test: np.ndarray | None,
    mix_test: dict | None,
    r_test: np.ndarray | None,
    gate_blend_test: np.ndarray | float | None,
    phi_test: np.ndarray | None,
    target_normalization: str,
    global_mean: float,
    denom_col: str,
    hist_gate: float,
) -> None:
    """Stage the family's served shape columns onto the test-set frame.

    Gate 4 must score the SERVED predictive (blended params × dispersion c), the
    same distribution inference prices. Continuous families re-encode the served
    params to the model's normalized space, while count families persist their
    post-fusion, post-dispersion natural parameters directly. The scorecard's
    decode therefore recovers the priced distribution byte-for-byte. Encode is
    the exact inverse of decode only when both use this cell's denom_col, which
    the scorecard recovers from the persisted DenomCol.
    """
    # style: allow-complexity -- assembles per-family (SkewNormal/Mixture/ZINB) shape columns for scoring
    if dist == "SkewNormal":
        # Derive scipy loc via skewnormal_loc_from_mean — the single authoritative
        # formula shared with the betting path and the scorecard fit.
        strat = baselines.get_target_normalization(target_normalization)
        served_loc = skewnormal_loc_from_mean(weighted_mean, sn_scale_test, sn_skew_test)
        X_test["SN_Loc"] = strat.encode_loc(served_loc, X_test, global_mean, denom_col)
        X_test["SN_Scale"] = strat.encode_scale(sn_scale_test, X_test, denom_col)
        X_test["SN_Alpha"] = sn_skew_test
        # Zero-inflated cells encode against MeanYr_nonzero, not MeanYr; persist the
        # choice so the scorecard's Gate-4 decode reads the same denominator the
        # betting path serves with (else its dispersion is mis-scaled and g4 fails).
        X_test["DenomCol"] = denom_col
        # The EB-prior normalizations decode loc by re-adding an empirical-Bayes prior that
        # shrinks toward global_mean; persist it so the scorecard's `_decode_sn_loc_scale`
        # recovers the served loc instead of shrinking toward 0. Ratio/Mean10 decodes ignore it.
        X_test["GlobalMean"] = global_mean
        if gate_blend_test is not None:
            X_test["Gate"] = gate_blend_test
    elif dist == "Mixture":
        # Same served-predictive contract as the SkewNormal branch; the mixture
        # weight needs no encode — it is scale-free.
        strat = baselines.get_target_normalization(target_normalization)
        X_test["MIX_Loc1"] = strat.encode_loc(mix_test["loc1"], X_test, global_mean, denom_col)
        X_test["MIX_Scale1"] = strat.encode_scale(mix_test["scale1"], X_test, denom_col)
        X_test["MIX_Loc2"] = strat.encode_loc(mix_test["loc2"], X_test, global_mean, denom_col)
        X_test["MIX_Scale2"] = strat.encode_scale(mix_test["scale2"], X_test, denom_col)
        X_test["MIX_W1"] = mix_test["w1"]
        X_test["DenomCol"] = denom_col
        X_test["GlobalMean"] = global_mean
    elif dist in ("NegBin", "ZINB"):
        if r_test is None:
            raise ValueError(f"{dist} artifact persistence requires served r_test")
        X_test["R"] = r_test
        X_test["NB_P"] = weighted_mean / (r_test + weighted_mean)
        if dist == "ZINB":
            if gate_blend_test is None:
                raise ValueError("ZINB artifact persistence requires served gate_blend_test")
            X_test["Gate"] = gate_blend_test
    elif dist == "DPO":
        if phi_test is None:
            raise ValueError("DPO artifact persistence requires served phi_test")
        # DP_MU is the natural parameter, not the mean. Invert the served mean
        # after fusion while holding the served, dispersion-calibrated phi fixed.
        X_test["DP_MU"] = _dp_mu_from_mean(weighted_mean, phi_test)
        X_test["DP_PHI"] = phi_test
    elif dist in ("Gamma", "ZAGamma"):
        if dist == "ZAGamma":
            X_test["Gate"] = prob_params["gate"]
        X_test["Alpha"] = prob_params["concentration"]


def _step_persist_artifacts(
    *,
    filedict: dict,
    splits: dict,
    prob_params: pd.DataFrame,
    decoded: dict,
    weighted_mean: np.ndarray,
    plain_mean: np.ndarray,
    y_proba_filt: np.ndarray,
    y_proba_raw: np.ndarray,
    dist: str,
    hist_gate: float,
    filename: str,
    deterministic: bool,
    target_normalization: str,
    zinb_mode: str,
    sn_scale_test: np.ndarray | None,
    sn_skew_test: np.ndarray | None,
    mix_test: dict | None,
    r_test: np.ndarray | None,
    gate_blend_test: np.ndarray | float | None,
    phi_test: np.ndarray | None,
    global_mean: float,
    denom_col: str,
    structural_rows: dict[str, pd.Series | None],
    structural_strategy: str = BASE_STRUCTURAL_STRATEGY,
    artifact_output: Path | None = None,
) -> None:
    """Write the scorecard-shaped test-set CSV and the model pickle.

    ``B_test["Odds"]`` enters in the training-layer book-over convention and is
    converted here to the scorecard's book-under convention. Family shape args
    are the served post-fusion, post-dispersion values, not raw model outputs.

    Deterministic mode redirects the model pickle to
    ``research/models/deterministic/{strategy}{_hurdle?}/`` at the repo root so
    the research harness can iterate without overwriting the production model
    dir. The test-set CSV still lives under the package ``data/test_sets/``.
    """
    # style: allow-complexity -- a flat run of independent guards: per-family probe columns,
    # optional audit columns, and the sandbox / deterministic / canonical output roots.
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    B_test = splits["B_test"]
    ev = decoded["ev"]

    X_test["Result"] = y_test["Result"]
    X_test["Line"] = B_test["Line"].values
    X_test["Blended_EV"] = weighted_mean
    # Internal B_* frames use book OVER probability for validation/blending;
    # scorecard-shaped CSV artifacts define Odds as book UNDER probability.
    X_test["Odds"] = 1.0 - B_test["Odds"].values
    # EV is the model's own base mean, pre-blend and pre-correction; the mean-stage
    # corrector acts on the pool, so Blended_EV above carries it and the outcome gates
    # (1/2/3/6) read that. The served shape columns below retain their separately
    # calibrated dispersion, which the mean-stage corrector intentionally leaves alone.
    X_test["EV"] = ev
    # training/plain_baseline.py's squared-error mean, for offline reads beside EV. An
    # anchored cell also serves it as its mean (before the count floor and the gate), and its
    # dump says so with MeanAnchor.
    X_test["Plain"] = plain_mean
    if "mean_anchor" in filedict:
        X_test["MeanAnchor"] = plain_mean
    # Pre-blend probe inputs: with the book base mean and the model-only shape in absolute
    # EV space, an offline pass re-runs fused_loc at any weight instead of inverting the
    # served pool. _stage_family_shape_columns stays the served-shape contract.
    X_test["Book_EV"] = B_test["EV"].values
    if dist == "SkewNormal":
        X_test["SN_Sigma_model"] = decoded["sn_sigma_test"]
        X_test["SN_Alpha_model"] = decoded["sn_alpha_test"]
    elif dist in ("NegBin", "ZINB"):
        X_test["R_model"] = decoded["r"]
        if dist == "ZINB":
            X_test["Gate_model"] = decoded["gate_test"]
    elif dist == "DPO":
        X_test["DP_PHI_model"] = decoded["phi"]
    _stage_family_shape_columns(
        X_test,
        dist=dist,
        prob_params=prob_params,
        weighted_mean=weighted_mean,
        sn_scale_test=sn_scale_test,
        sn_skew_test=sn_skew_test,
        mix_test=mix_test,
        r_test=r_test,
        gate_blend_test=gate_blend_test,
        phi_test=phi_test,
        target_normalization=target_normalization,
        global_mean=global_mean,
        denom_col=denom_col,
        hist_gate=hist_gate,
    )

    if structural_rows["pit_recal_by_row"] is not None:
        # §6.1 Rung C map. One constant JSON payload from a whole-fit run, one payload per
        # cross-fit fold otherwise, so the CSV-only scorecard can apply g to the PIT before
        # the Gate-4 KS (mirrors DenomCol/GlobalMean). Absent column => no warp =>
        # byte-identical to a pre-Rung-C cell.
        X_test["PITRecalKnots"] = _aligned_rows(
            structural_rows, "pit_recal_by_row", X_test.index
        ).to_numpy()

    X_test["P"] = y_proba_filt[:, 1]
    if structural_rows["prepool_over"] is not None:
        prepool = _aligned_rows(structural_rows, "prepool_over", X_test.index).to_numpy(dtype=float)
        if not np.isfinite(prepool).all():
            raise ValueError("pre-pool probability must be finite and row-aligned")
        X_test["P_PrePool"] = prepool
    # Pre-blend (model-only) over-probability — lets the offline scorecard report a
    # standalone Gate-1 CI alongside the fused one, attributing the pass to model vs book.
    X_test["P_standalone"] = y_proba_raw[:, 1]
    for split_key, column in (
        ("quote_authenticity_test", "QuoteAuthenticity"),
        ("quote_source_test", "QuoteSource"),
    ):
        provenance = splits.get(split_key)
        if provenance is not None:
            aligned = pd.Series(provenance).reindex(X_test.index)
            if aligned.isna().any():
                raise ValueError(f"test {column} does not align to persisted rows")
            X_test[column] = aligned.to_numpy()
    _persist_player_metadata(X_test, splits)
    for column, value in artifact_identity_columns(filedict[MODEL_STRATEGY_MODEL_KEY]).items():
        X_test[column] = value
    _persist_structural_columns(
        X_test, structural_strategy=structural_strategy, rows=structural_rows
    )

    # Under --deterministic, redirect to a `deterministic/` subdir so the
    # scorecard harness can score artifacts without overwriting production.
    # The training-data parquet stays suppressed (input is unchanged under
    # input-freeze); the whole-suite report() runs at the CLI's league
    # boundary and skips deterministic runs there for the same reason.
    # Test-set CSVs remain inside the package data tree; only the model
    # pickle moves to the repo-root research dir so the package install
    # never carries the research artifacts.
    if artifact_output is not None:
        csv_filepath = artifact_output / "test_sets" / f"{filename}.csv"
        mdl_filepath = artifact_output / f"{filename}.mdl"
    elif deterministic:
        strategy_subdir = _deterministic_dump_subdir(
            dist,
            zinb_mode,
            target_normalization,
            structural_strategy,
        )
        csv_subdir = f"deterministic/{strategy_subdir}/"
        mdl_dir = _DETERMINISTIC_MODEL_ROOT / strategy_subdir
    else:
        csv_subdir = ""
        mdl_dir = Path(str(pkg_resources.files(data) / "models"))
    if artifact_output is None:
        csv_filepath = pkg_resources.files(data) / f"test_sets/{csv_subdir}{filename}.csv"
        mdl_filepath = mdl_dir / f"{filename}.mdl"
    # Before either write, so a failure to keep the outgoing model leaves the old test set and
    # the old model a matched pair.
    keep_prior_model(mdl_filepath, Path(str(csv_filepath)))
    Path(str(csv_filepath.parent)).mkdir(parents=True, exist_ok=True)
    X_test.to_csv(csv_filepath)

    mdl_filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(mdl_filepath, "wb") as outfile:
        pickle.dump(filedict, outfile, -1)
