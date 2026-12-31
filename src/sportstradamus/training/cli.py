"""CLI entry point: meditate command orchestrates per-league, per-market training."""

import faulthandler
import importlib.resources as pkg_resources
import json
import os
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import click
import numpy as np
import pandas as pd
import tabulate
import torch
from tqdm import tqdm

from sportstradamus import data, simulation
from sportstradamus.collectors.baseballsavant.cli import savant_fetch
from sportstradamus.helpers import LazyArchive, book_weights, get_logger, odds_budget
from sportstradamus.helpers.cli_options import LOG_LEVEL_OPTION
from sportstradamus.helpers.config import MEAN_ANCHOR_VALUES, REFIT_VALUES
from sportstradamus.helpers.io import MODEL_STATS_PATH, market_file_slug, prune_model_pickle
from sportstradamus.helpers.locks import (
    ORCHESTRATED_ENV_VAR,
    TRAINING_ARTIFACTS_LOCK_FILE,
    hold_for_process,
)
from sportstradamus.helpers.stages import Stages, note, plan
from sportstradamus.prediction import pair_correlation
from sportstradamus.stats import StatsMLB, StatsNBA, StatsNFL, StatsNHL, StatsWNBA, pair_links
from sportstradamus.training import (
    baselines,
    calibration,
    game_line_model,
    pair_fit,
    simulation_lines,
    supervisor,
)
from sportstradamus.training.calibration import fit_book_weights
from sportstradamus.training.correlate import correlate
from sportstradamus.training.distribution_selection import (
    DIST_TRAINING_LOSS_CHOICES,
    FORCEABLE_DISTS,
    LOSS_AUTO,
)
from sportstradamus.training.gate_thresholds import SHIP_GATES
from sportstradamus.training.hyperparams import LGB_THREADS
from sportstradamus.training.line_probabilities import TEMPERATURE_BOUNDS
from sportstradamus.training.markets import ALL_MARKETS, select_markets
from sportstradamus.training.pipeline import train_market
from sportstradamus.training.posthoc import POSTHOC_SLUGS, STRUCTURAL_STAGE
from sportstradamus.training.prior_models import retire_test_set
from sportstradamus.training.report import report
from sportstradamus.training.ship_config import (
    CONTINUOUS_DISTS,
    STAT_META_PATH,
    TARGET_NORM_NONE,
    WITHHELD,
    ShipConfig,
    load_ship_config,
    load_stat_meta,
    resolve_cell_target_normalization,
    resolve_flag_target_normalization,
)

# A native extension can abort the interpreter outright — LightGBM's cv corrupted the heap and
# took both NFL carries confirm nominees with it — leaving no traceback in a log that captures
# stderr, which reads as a swallowed exception. The fault stack is the only evidence there is.
faulthandler.enable()

# Reproducibility seed for non-deterministic training runs. Not used under
# --deterministic (which pins RNGs via seed_everything with a fixed value).
_RNG_SEED: int = 69
# The bounded temperature search stops within its 1e-5 tolerance of a bound, never on it.
_TEMPERATURE_CAP: float = TEMPERATURE_BOUNDS[1] - 1e-3


def _na_fmt(value, spec: str) -> str:
    """Format a nullable model_stats number for the warning table (pd.NA breaks ``format``)."""
    return format(value, spec) if pd.notna(value) else "-"


def _warning_flags(row) -> list[str]:
    """Failed gates (an unwritten gate counts as failed), then ``T=<x> (cap)`` at the cap."""
    flags = [g for g in SHIP_GATES if not (pd.notna(v := getattr(row, f"{g}_pass")) and bool(v))]
    if row.temperature >= _TEMPERATURE_CAP:
        flags.append(f"T={row.temperature:.1f} (cap)")
    return flags


def warn_ship_gate(
    active_markets: dict[str, list[str]],
    ship_config: ShipConfig,
    loaded_leagues: set[str],
    log,
) -> None:
    """Warn about every served cell whose latest offline gates fail; the human decides the cull.

    A cell whose temperature sits at its cap is listed too, though it may pass every gate: the
    validation Brier wanted its over-probabilities flatter still, and the cap flattens its
    alternate lines toward 0.5 (NFL attempts, 2026-11-22), which only a posted-rung read shows.

    ``report()`` writes each cell's fresh gates during training, so this post-loop pass surfaces
    every served cell (``ship_config`` value other than ``WITHHELD``, leagues actually loaded this
    run) whose ``model_stats`` row came back ``ship == False``. It never prunes — the cell keeps
    serving its fresh pickle until the operator demotes it by flipping ``shipped`` to
    ``"withheld"``. From the next board its quoted offers serve the book consensus and its
    unquoted props leave the board; the next meditate prunes the pickle, or
    ``sportstradamus ship config --branch devel --prune`` prunes it now. An empty ``ship_config``
    (``--deterministic`` or the integration smoke test) serves nothing, so this no-ops.
    """
    if not MODEL_STATS_PATH.is_file():
        return
    stats = pd.read_parquet(
        MODEL_STATS_PATH,
        columns=[
            "league",
            "market",
            "ship",
            "g4_pit_ks",
            "g4_pit_ks_max",
            "brier_skill_score",
            "temperature",
            *(f"{g}_pass" for g in SHIP_GATES),
        ],
    )
    failed = stats["ship"].eq(False).fillna(False).astype(bool)
    at_cap = stats["temperature"].ge(_TEMPERATURE_CAP)
    flagged = {(r.league, r.market): r for r in stats[failed | at_cap].itertuples(index=False)}
    rows = []
    for lg, markets in active_markets.items():
        if lg not in loaded_leagues:
            continue
        for market in markets:
            if ship_config.get(lg, {}).get(market, WITHHELD) == WITHHELD:
                continue
            row = flagged.get((lg, market))
            if row is None:
                continue
            rows.append(
                [
                    f"{lg} {market}",
                    " ".join(_warning_flags(row)),
                    f"{_na_fmt(row.g4_pit_ks, '.3f')} ({_na_fmt(row.g4_pit_ks_max, '.3f')})",
                    _na_fmt(row.brier_skill_score, "+.4f"),
                ]
            )
            log.warning("ship-gate warn", extra={"league": lg, "market": market})
    if not rows:
        return
    note(
        "SHIP-GATE WARNINGS (served cells failing fresh gates or at the temperature cap"
        " — still serving)"
    )
    note(
        tabulate.tabulate(
            rows,
            headers=["cell", "failed gates / flags", "g4_pit_ks (max)", "bss"],
            tablefmt="github",
        )
    )
    note(
        'To cull: set "shipped": "withheld" in stat_meta.json (quoted offers then serve the book '
        "consensus, unquoted props leave the board; the next meditate prunes the pickle, or "
        "sportstradamus ship config --branch devel --prune prunes it now)."
    )


def _resolve_cell_knob(stat_meta_full, lg, market, key, default, flag_value):
    """Per-cell training knob from stat_meta, overridden run-wide by an explicit (non-``auto``) flag.

    Shared by the blending-loss and HP-selection axes: ``flag_value == LOSS_AUTO`` honors each
    cell's persisted ``key`` (so the production cron reproduces a cell's shipped config); an
    explicit slug forces every cell for a one-shot A/B.
    """
    cell_value = stat_meta_full.get(lg, {}).get(market, {}).get(key, default)
    return cell_value if flag_value == LOSS_AUTO else flag_value


def _validate_mode_flags(
    *,
    deterministic: bool,
    holdout_blind: bool,
    full_rebuild: bool,
    matrix_only: bool,
    matrix_output: Path | None,
    frozen_matrix_dir: Path | None,
    artifact_output: Path | None,
    dependency_namespace: str | None,
    dependency_root: Path | None,
    bypass_withholding: bool,
    params_from: Path | None,
    league: str,
    market: str | None,
) -> None:
    """Reject flag combinations that name two different run modes at once."""
    # style: allow-complexity — a flat list of independent boundary checks, no nesting;
    # splitting it would only scatter the mode contract across several helpers.
    if full_rebuild and deterministic:
        raise click.UsageError("--full-rebuild and --deterministic are different modes")
    # A holdout-blind canonical run would ship a model whose gates never saw half their
    # evaluation data; an --artifact-output sandbox writes nothing canonical, so full HPO
    # may run blind there.
    if holdout_blind and not deterministic and artifact_output is None:
        raise click.UsageError(
            "--holdout-blind is a search mode; pass --deterministic or --artifact-output"
        )
    if params_from is not None and deterministic:
        raise click.UsageError("--params-from and --deterministic are different modes")
    # A pickle holds one cell's params; any other cell would train a different model on them.
    if params_from is not None and (league == "All" or market is None or "," in market):
        raise click.UsageError(
            "--params-from pins one cell; pass --league and exactly one --market"
        )
    if full_rebuild and (not matrix_only or matrix_output is None):
        raise click.UsageError("--full-rebuild requires --matrix-only and --matrix-output")
    if frozen_matrix_dir is not None and (full_rebuild or deterministic or matrix_only):
        raise click.UsageError(
            "--frozen-matrix-dir pins each cell's training matrix for a full-HPO run; it is "
            "incompatible with --full-rebuild, --deterministic, and --matrix-only"
        )
    if artifact_output is not None and frozen_matrix_dir is None:
        raise click.UsageError("--artifact-output requires --frozen-matrix-dir")
    if artifact_output is not None and (dependency_namespace is None or not bypass_withholding):
        raise click.UsageError(
            "--artifact-output requires --dependency-namespace and --bypass-withholding"
        )
    if dependency_namespace is not None and artifact_output is None and not full_rebuild:
        raise click.UsageError(
            "--dependency-namespace requires --artifact-output or --full-rebuild"
        )
    if full_rebuild and dependency_namespace is not None and dependency_root is None:
        raise click.UsageError(
            "--dependency-namespace on a full rebuild requires --dependency-root"
        )


def _lock_production_artifacts(
    league: str,
    market: str | None,
    *,
    deterministic: bool,
    matrix_only: bool,
    artifact_output: Path | None,
) -> None:
    """Claim the production artifact set for this run, or refuse to start.

    A confirm/supersede walk snapshots and restores that set cell by cell, on the
    assumption that only its own retrain writes it in between; a second writer breaks
    that and tears a model pickle away from its test-set CSV. The three sandbox modes
    write elsewhere, and an orchestrated run is the lock holder's own work.
    """
    if deterministic or matrix_only or artifact_output or os.environ.get(ORCHESTRATED_ENV_VAR):
        return
    try:
        hold_for_process(
            TRAINING_ARTIFACTS_LOCK_FILE,
            timeout_s=0,
            label=f"meditate league={league} market={market or 'all'}",
            contention_hint=(
                "Wait for it to finish, or use a sandbox mode "
                "(--deterministic / --artifact-output)."
            ),
        )
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc


def _load_league(lg: str, struct, *, full_rebuild: bool, refresh: bool) -> None:
    """Load a league's cached game logs, then, on a refreshing run, its new games and links."""
    click.echo(f"[{lg}] loading cached gamelogs...")
    struct.load()
    if full_rebuild:
        struct.adopt_feed_opener()
    if refresh:
        click.echo(f"[{lg}] updating from league API...")
        struct.update()
        # The pair refit reads the play-by-play links, and on the dev box nothing else
        # keeps their store; reflect keeps production's.
        pair_links.update({lg: struct})


def _fit_league_book_weights(lg: str, stat_data, archive) -> None:
    """Fit the book weights of a league's markets no training cell covers; save every league's.

    ``train_market`` fits each cell's own.
    """
    weighted_markets = ["Moneyline", "Totals"]
    if lg == "MLB":
        weighted_markets += ["1st 1 innings", "pitcher win", "triples"]
    for weighted_market in weighted_markets:
        book_weights.setdefault(lg, {}).setdefault(weighted_market, {})
        book_weights[lg][weighted_market] = fit_book_weights(
            lg, weighted_market, stat_data, archive, book_weights
        )
    with open(pkg_resources.files(data) / "config" / "book_weights.json", "w") as outfile:
        json.dump(book_weights, outfile, indent=4)


def _correlate_league(lg: str, stat_data, *, force: bool, matrix_only: bool) -> None:
    """Refresh what a league's comps read (MLB's affinity CSVs), then its correlations."""
    stat_data.update_player_comps()
    if not matrix_only:
        correlate(lg, stat_data, force=force)


def _withhold_cell(
    lg: str, market: str, stat_data, archive, league_start_date, **matrix_kwargs
) -> None:
    """Refresh a withheld cell's training matrix, then retire its test set and prune its pickle.

    The warm matrix lets a later promotion (board sweep / confirm walk) train without a cold
    multi-season rebuild; only the fit is skipped. ``matrix_kwargs`` go to ``train_market``.
    """
    train_market(
        lg, market, stat_data, archive, league_start_date, matrix_only=True, **matrix_kwargs
    )
    # Before the prune: the outgoing pickle stamps the kept test set.
    retired = retire_test_set(lg, market)
    pruned = prune_model_pickle(lg, market)
    click.echo(
        f"[{lg}] {market}: withheld — matrix refreshed, "
        f"{'pruned pickle' if pruned else 'no pickle pruned'}, "
        f"{'test set moved to prior/' if retired else 'no test set moved'}, "
        "skipped training"
    )


def _admit_leagues(league: str) -> dict:
    """Each league this run covers and its Stats: the one named, or every live league."""
    structs = {}
    for lg_name, cls in (
        ("NBA", StatsNBA),
        ("NFL", StatsNFL),
        ("WNBA", StatsWNBA),
        ("MLB", StatsMLB),
        ("NHL", StatsNHL),
    ):
        if league not in ("All", lg_name):
            continue
        struct = cls()
        if league == "All" and not odds_budget.league_is_live(lg_name, struct.season_start):
            continue
        structs[lg_name] = struct
    return structs


def _refit_stages(stat_structs: dict) -> list[tuple[str, Callable, object, list[str]]]:
    """The whole-league refits that follow training: ``(stage, fn, its Stats, needs)``, in order.

    Once every league has trained: a refit that fails costs no league its models. NFL's engine
    refreshes drive efficiencies before the score model reads them.
    """
    leagues = stat_structs.keys()
    stages = [
        (f"pair fit {lg}", pair_fit.refit, stat_structs[lg], [f"update {lg}"])
        for lg in sorted(leagues & pair_correlation.tables().keys())
    ]
    for lg in sorted(leagues & simulation.LEAGUES.keys()):
        stages.append(
            (f"sim refit {lg}", simulation.LEAGUES[lg].refit, stat_structs[lg], [f"update {lg}"])
        )
        if lg in simulation_lines.PRIOR:
            stages.append(
                (
                    f"game simulation fit {lg}",
                    simulation_lines.refit,
                    stat_structs[lg],
                    [f"sim refit {lg}"],
                )
            )
    stages += [
        (f"game score fit {lg}", game_line_model.refit, stat_structs[lg], [f"update {lg}"])
        for lg in sorted(leagues)
    ]
    return stages


def _plan_run(stat_structs, active_markets, *, refresh: bool, reports: bool, refits) -> None:
    """Announce every stage the training run will reach, for the live view's totals and ETA."""
    for lg in stat_structs:
        plan(f"update {lg}")
    for lg, markets in active_markets.items():
        if lg not in stat_structs:
            continue
        prep = ["book weights", "correlate"] if refresh else []
        for name in [*prep, "trim gamelog"]:
            plan(f"{name} {lg}")
        for market in markets:
            plan(f"train {lg} {market}")
        if reports:
            plan(f"report {lg}")
    if reports:
        plan("ship gate warnings")
    for name, *_ in refits:
        plan(name)


@click.command()
@click.option(
    "--sync/--no-sync",
    default=False,
    help=(
        "Pull production's data first (scripts/sync_from_prod.sh) and push the results after "
        "(scripts/sync_to_prod.sh, one league's share under --league). A failed pull trains "
        "nothing; a run with failed stages asks before pushing; a crash never pushes."
    ),
)
@click.option(
    "--plain",
    is_flag=True,
    hidden=True,
    help="Print the job log's raw lines instead of the live view (the view's own child run).",
)
@click.option(
    "--force/--no-force",
    default=False,
    help=(
        "Skip markets with fresh data (default). "
        "Pass --force to rebuild the prior correlation CSV cache and build "
        "markets whose models are already up to date."
    ),
)
@click.option(
    "--league",
    type=click.Choice(["All", "NFL", "NBA", "MLB", "NHL", "WNBA"]),
    default="All",
    help="League to train; All trains every league in season.",
)
@click.option(
    "--rebuild-correlations/--no-rebuild-correlations",
    default=False,
    help="Rebuild only the per-league correlation matrices and exit; skip the per-market training loop",
)
@LOG_LEVEL_OPTION
@click.option(
    "--deterministic/--no-deterministic",
    default=False,
    hidden=True,
    help=(
        "DEBUG/EVAL ONLY: pin all RNGs, use fixed fast hyperparameters, and "
        "freeze input to the cached parquet so runs are bit-identical for the "
        "compression eval harness. NEVER publish a model trained with this "
        "flag — it is deliberately low quality."
    ),
)
@click.option(
    "--holdout-blind/--no-holdout-blind",
    default=False,
    hidden=True,
    help=(
        "SEARCH ONLY: drop the held-out rows from the run entirely and score on "
        "player-disjoint cross-fit folds of validation, so a recipe search never sees "
        "the frame its ship gate is scored on. Requires --deterministic, or --artifact-output "
        "for a full-HPO sandbox run."
    ),
)
@click.option(
    "--target-normalization",
    type=click.Choice([LOSS_AUTO, *sorted(baselines.TARGET_NORMALIZATION_SLUGS)]),
    default=LOSS_AUTO,
    show_default=True,
    hidden=True,
    help=(
        "Target-normalization transform for SkewNormal markets. 'auto' (default) "
        "honors each cell's stat_meta target_normalization; an explicit slug "
        "overrides every selected cell, in a real run or under --deterministic — "
        "an Operation Ship 75 search axis and how to confirm a candidate "
        "normalization before persisting it to stat_meta.json."
    ),
)
@click.option(
    "--posthoc",
    type=click.Choice([LOSS_AUTO, *sorted(POSTHOC_SLUGS)]),
    default=LOSS_AUTO,
    show_default=True,
    hidden=True,
    help=(
        "Per-cell calibration-method selector (single-valued, mutually exclusive). 'auto' "
        "(default) honors each cell's stat_meta posthoc; an explicit slug overrides every "
        "selected cell, in a real run or under --deterministic. A light corrector slug "
        "adjusts the decoded mean or over-probability after the distribution is formed; a "
        "structural slug (role-position two-part / affine group-conditional CDF) selects "
        "that method's own calibration stage instead."
    ),
)
@click.option(
    "--zinb-mode",
    type=click.Choice([LOSS_AUTO, "joint", "hurdle"]),
    default=LOSS_AUTO,
    show_default=True,
    hidden=True,
    help=(
        "Model architecture for ZINB markets. 'auto' (default) honors each "
        "cell's stat_meta zinb_mode (else 'joint'); an explicit slug overrides "
        "every cell. 'joint' is the legacy jointly-fit LightGBMLSS ZINB. "
        "'hurdle' uses the two-stage HurdleZINB (calibrated zero classifier + "
        "NegBin on positives + derived-pi gate; see "
        "docs/archive/nba_overconfidence_investigation.md §2)."
    ),
)
@click.option(
    "--dist-training-loss",
    type=click.Choice(list(DIST_TRAINING_LOSS_CHOICES)),
    default=LOSS_AUTO,
    show_default=True,
    hidden=True,
    help=(
        "Training loss for the LightGBMLSS distribution. 'auto' (default) honors each "
        "cell's persisted stat_meta dist_training_loss, falling back to the per-family "
        "production loss — crps for SkewNormal, nll for the count branch. "
        "'nll'/'crps' override every family; an Operation Ship 75 search axis."
    ),
)
@click.option(
    "--dist",
    type=click.Choice([LOSS_AUTO, *sorted(FORCEABLE_DISTS)]),
    default=LOSS_AUTO,
    show_default=True,
    hidden=True,
    help=(
        "Training distribution family. 'auto' (default) honors each cell's stat_meta dist "
        "(else the data-driven mean>=2 / zero-rate pick); an explicit family (DPO / NegBin / "
        "ZINB / SkewNormal / Mixture) overrides every cell — a WS-3 family sweep axis."
    ),
)
@click.option(
    "--blending-loss-fn",
    type=click.Choice([LOSS_AUTO, *sorted(calibration.BLENDING_SLUGS)]),
    default=LOSS_AUTO,
    show_default=True,
    hidden=True,
    help=(
        "Loss minimized when fitting the model↔book blend weight. 'auto' (default) honors each "
        "cell's stat_meta blending; an explicit slug overrides every cell. An Operation Ship 75 "
        "search axis — choices grow with calibration.BLENDING_SLUGS as new blend objectives ship."
    ),
)
@click.option(
    "--market",
    default=None,
    help=(
        "Comma-separated market stem(s) to train (e.g. 'FTM,STL'). "
        "When omitted, all markets for the active league are trained. "
        "A stem absent from every active league is an error."
    ),
)
@click.option(
    "--branch",
    type=click.Choice(["devel", "main"]),
    default="devel",
    show_default=True,
    help=(
        "Which release branch's ship policy to honor. 'devel' (default, "
        "matches the production server) trains every cell with "
        "shipped in {devel, main}. 'main' only trains cells with "
        "shipped=main. See data/config/stat_meta.json."
    ),
)
@click.option(
    "--bypass-withholding/--no-bypass-withholding",
    default=False,
    hidden=True,
    help=(
        "One-shot escape from the ship gate: train EVERY market in the "
        "registry regardless of shipped status. Withheld SkewNormal cells "
        "fall back to --target-normalization; non-SkewNormal cells fall back to "
        "TARGET_NORM_NONE (count-branch ignores the slug). Lets internal "
        "projection markets (NFL attempts/carries/targets) train so their "
        "pickles feed proj_* features into downstream training matrices."
    ),
)
@click.option(
    "--stabilization",
    type=click.Choice(["None", "MAD", "L2"]),
    default="None",
    show_default=True,
    hidden=True,
    help=(
        "Per-distribution-parameter gradient stabilization for LightGBMLSS. 'None' (default) "
        "is current production. 'MAD'/'L2' damp the scale-head's large/outlier gradients (the "
        "only in-API per-parameter sigma knob); an Operation Ship 75 calibration search axis."
    ),
)
@click.option(
    "--hpo-selection",
    type=click.Choice([LOSS_AUTO, "loss", "calibrated"]),
    default=LOSS_AUTO,
    show_default=True,
    hidden=True,
    help=(
        "Optuna trial-selection rule for SkewNormal and LSS count/Gamma cells (hurdle-ZINB has no "
        "Optuna search). 'auto' (default) honors each cell's stat_meta hpo_selection (else 'loss'); "
        "an explicit slug overrides every cell. 'loss' picks the lowest CV loss; 'calibrated' "
        "re-ranks the top trials by validation PIT-KS and picks the sharpest that clears the Gate-4 "
        "threshold. The confirm walk retries a nominee failing ship on Gate 4 alone once under "
        "'calibrated' and persists the knob to stat_meta when the retry ships; a Ship 75 axis."
    ),
)
@click.option(
    "--count-dispersion-objective",
    type=click.Choice([LOSS_AUTO, "crps", "pit_ks"]),
    default=LOSS_AUTO,
    show_default=True,
    hidden=True,
    help=(
        "Objective the count branch (NegBin/ZINB/Gamma) minimizes when fitting the dispersion "
        "scale. 'auto' (default) honors each cell's stat_meta count_dispersion_objective (else "
        "'crps', current production); an explicit 'crps'/'pit_ks' overrides every cell. 'pit_ks' "
        "targets the served Gate-4 randomized-PIT KS directly, mirroring the SkewNormal branch; a "
        "Ship 75 axis."
    ),
)
@click.option(
    "--sn-param",
    type=click.Choice([LOSS_AUTO, "direct", "centered"]),
    default=LOSS_AUTO,
    show_default=True,
    hidden=True,
    help=(
        "SkewNormal parametrization. 'auto' (default) honors each cell's stat_meta sn_param "
        "(else 'direct', current production); 'centered' boosts (mean, sd, gamma1) heads and "
        "re-emits direct params at predict — zero serving delta; a WS-3 family sweep axis."
    ),
)
@click.option(
    "--mean-anchor",
    type=click.Choice(sorted(MEAN_ANCHOR_VALUES)),
    default=None,
    hidden=True,
    help=(
        "Sandbox override of every cell's stat_meta mean_anchor: 'plain' re-centres the served "
        "mean on the plain squared-error model fit beside it, keeping the shape; 'none' keeps "
        "the distributional model's own mean."
    ),
)
@click.option(
    "--refit",
    type=click.Choice(sorted(REFIT_VALUES)),
    default=None,
    hidden=True,
    help=(
        "Sandbox override of every cell's stat_meta refit: 'all' serves booster(s) refit on "
        "every matrix row, carrying the 70 % fit's layers and gates; 'none' serves the 70 % fit."
    ),
)
@click.option(
    "--matrix-only/--no-matrix-only",
    default=False,
    help=(
        "Assemble and persist each cell's training matrix (and comps), then stop before "
        "distribution selection and model training. Warms data/training_data/ without training; "
        "withheld cells are included (their matrices refresh on every run)."
    ),
)
@click.option(
    "--full-rebuild/--no-full-rebuild",
    default=False,
    hidden=True,
    help=(
        "Rebuild from locally cached raw inputs without reading/appending the canonical matrix. "
        "Requires --matrix-only and --matrix-output."
    ),
)
@click.option(
    "--matrix-output",
    type=click.Path(path_type=Path, file_okay=False),
    hidden=True,
    help="Quarantine directory for full-rebuild parquet and manifest outputs.",
)
@click.option(
    "--dependency-root",
    type=click.Path(path_type=Path, file_okay=False),
    hidden=True,
    help="Root containing a versioned model-dependency namespace.",
)
@click.option(
    "--frozen-matrix-dir",
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    hidden=True,
    help="Directory of lineage-validated matrices to train without rebuilding or rewriting them.",
)
@click.option(
    "--artifact-output",
    type=click.Path(path_type=Path, file_okay=False),
    hidden=True,
    help="Isolated directory for model and test-set artifacts from frozen-matrix training.",
)
@click.option(
    "--dependency-namespace",
    hidden=True,
    help=(
        "Dependency identity namespace stamped onto isolated model artifacts, or selected "
        "from --dependency-root during a full rebuild."
    ),
)
@click.option(
    "--params-from",
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    hidden=True,
    help=(
        "CONFIRM ONLY: refit with the LightGBM params, cv and shape ceiling of this model pickle "
        "(.mdl) instead of searching, so a canonical run ships the booster a holdout-blind "
        "--artifact-output run ranked. Requires --league and one --market; not --deterministic."
    ),
)
def meditate(
    sync,
    plain,
    force,
    league,
    rebuild_correlations,
    log_level,
    deterministic,
    holdout_blind,
    target_normalization,
    posthoc,
    zinb_mode,
    dist_training_loss,
    dist,
    blending_loss_fn,
    market,
    branch,
    bypass_withholding,
    stabilization,
    hpo_selection,
    count_dispersion_objective,
    sn_param,
    mean_anchor,
    refit,
    matrix_only,
    full_rebuild,
    matrix_output,
    dependency_root,
    frozen_matrix_dir,
    artifact_output,
    dependency_namespace,
    params_from,
):
    """Train or retrain LightGBMLSS models for each configured market."""
    # style: allow-complexity — meditate entrypoint: a flat training pipeline
    # (per-league load/update, book-weight fit, then the per-league/per-market
    # train loop with ship-config resolution). The residual CC is sequential
    # stages plus per-league/-cell guards, not nested logic.
    # style: allow-length — the CLI orchestrator: one parameter line per option, then the
    # per-cell knob resolution that forwards them.
    # Set here, not at import: a job that only imports this module keeps its own warnings.
    warnings.simplefilter("ignore", UserWarning)
    np.seterr(divide="ignore", invalid="ignore")
    _validate_mode_flags(
        deterministic=deterministic,
        holdout_blind=holdout_blind,
        full_rebuild=full_rebuild,
        matrix_only=matrix_only,
        matrix_output=matrix_output,
        frozen_matrix_dir=frozen_matrix_dir,
        artifact_output=artifact_output,
        dependency_namespace=dependency_namespace,
        dependency_root=dependency_root,
        bypass_withholding=bypass_withholding,
        params_from=params_from,
        league=league,
        market=market,
    )
    if sync or (not plain and sys.stdout.isatty()):
        raise SystemExit(
            supervisor.supervise(
                click.get_current_context(), league=league, market=market, sync=sync
            )
        )
    torch.set_num_threads(LGB_THREADS)
    _lock_production_artifacts(
        league,
        market,
        deterministic=deterministic,
        matrix_only=matrix_only,
        artifact_output=artifact_output,
    )
    # --deterministic implies --force: the input-freeze (new_M = empty) otherwise
    # short-circuits train_market when a prior model pickle exists, which is precisely
    # when the eval harness needs a fresh deterministic rebuild.
    force = force or deterministic
    if full_rebuild:
        os.environ["SPORTSTRADAMUS_ARCHIVE_READ_ONLY"] = "1"
    log = get_logger("meditate")
    log.setLevel(log_level)
    log.info(
        "meditate invoked",
        extra={
            "force": force,
            "league": league,
            "rebuild_correlations": rebuild_correlations,
            "deterministic": deterministic,
            "target_normalization": target_normalization,
            "zinb_mode": zinb_mode,
            "market": market,
            "branch": branch,
            "bypass_withholding": bypass_withholding,
            "posthoc": posthoc,
        },
    )
    click.echo(
        f"meditate starting: league={league} force={force} "
        f"rebuild_correlations={rebuild_correlations} "
        f"deterministic={deterministic}"
    )
    if not deterministic:
        np.random.seed(_RNG_SEED)

    # Per-cell ship config (data/config/stat_meta.json) governs which markets
    # train with which strategy and which are withheld (matrix kept warm,
    # training skipped, pickle pruned, test set moved to test_sets/prior/).
    # Validated here so a bad entry fails before the expensive gamelog loads
    # below. Deterministic A/B runs ignore it: they target an explicit
    # --market with an explicit --target-normalization and must never mutate
    # production pickles. See docs/archive/gbdt_mean_regression_plan.md "Ship
    # mechanism — per-cell strategy".
    ship_config = {} if deterministic else load_ship_config(branch=branch)
    # Raw stat_meta carries the per-cell ``posthoc`` slug (the calibration-method
    # selector, read in the market loop) and the ``dist`` field that
    # ``load_ship_config`` collapses out (used by --bypass-withholding to pick a
    # branch-appropriate normalization).
    stat_meta_full = load_stat_meta(STAT_META_PATH)

    active_markets = dict(ALL_MARKETS)
    if league != "All":
        active_markets = {league: ALL_MARKETS[league]}
    active_markets = select_markets(active_markets, market)
    # The pair model refits on every matrix of a league; a pass over some markets refreshed
    # only those.
    whole_league = market is None
    # A structural calibration method reshapes the target/CDF during training, so it
    # cannot run on the matrix-only or correlation-rebuild paths that stop before the fit.
    structural_cells = {
        (lg, cell_market)
        for lg, markets in active_markets.items()
        for cell_market in markets
        if _resolve_cell_knob(stat_meta_full, lg, cell_market, "posthoc", "none", posthoc)
        in STRUCTURAL_STAGE
    }
    if structural_cells and (rebuild_correlations or matrix_only):
        raise click.UsageError(
            "a structural calibration method requires model training; "
            "--rebuild-correlations and --matrix-only are not valid"
        )

    # Only a production run refreshes its data; the sandbox modes read what is cached or pinned.
    refresh = not deterministic and not full_rebuild and frozen_matrix_dir is None
    stages = Stages("meditate")
    # Savant's dated MLB snapshot rides the whole pass, which a full prod sync carries.
    if (
        refresh
        and whole_league
        and "MLB" in active_markets
        and not (matrix_only or rebuild_correlations)
    ):
        stages.run("savant fetch", savant_fetch.main, ["run"], standalone_mode=False, optional=True)

    stat_structs = _admit_leagues(league)
    reports = not deterministic and not matrix_only and artifact_output is None
    trained = {lg: struct for lg, struct in stat_structs.items() if lg in active_markets}
    training = not rebuild_correlations
    refits = _refit_stages(trained) if reports and whole_league and training else []
    _plan_run(
        stat_structs,
        active_markets if training else {},
        refresh=refresh,
        reports=reports and training,
        refits=refits,
    )
    for lg_name, struct in stat_structs.items():
        stages.run(
            f"update {lg_name}",
            _load_league,
            lg_name,
            struct,
            full_rebuild=full_rebuild,
            refresh=refresh,
        )

    if rebuild_correlations:
        for lg in active_markets:
            stat_data = stat_structs.get(lg)
            if stat_data is None:
                continue
            loaded = f"update {lg}"
            stages.run(
                f"correlate {lg}",
                _correlate_league,
                lg,
                stat_data,
                force=force,
                matrix_only=False,
                needs=[loaded],
            )
            if lg in pair_correlation.tables():
                stages.run(f"pair fit {lg}", pair_fit.refit, stat_data, needs=[loaded])
        stages.finish()
        return

    # LazyArchive defers the DuckDB connection until first attribute access. A --deterministic run
    # trains from the cached matrix and never touches the archive (_step_init_market skips the
    # archive-hitting book-weight fit), so it takes no write-lock and can run alongside other archive
    # jobs; a real run hits fit_book_weights immediately and connects exactly as before.
    archive = LazyArchive()

    for lg, markets in active_markets.items():
        stat_data = stat_structs.get(lg)
        if stat_data is None:
            continue
        loaded = f"update {lg}"

        # --deterministic freezes the training matrix to the cached parquet
        # (new_M empty), so book weights, player comps, and correlation matrices
        # are never consumed by the train — skip the whole per-league setup
        # (including correlate's per-run rebuild). Only trim_gamelog, which
        # yields league_start_date, is still needed.
        if refresh:
            stages.run(
                f"book weights {lg}",
                _fit_league_book_weights,
                lg,
                stat_data,
                archive,
                needs=[loaded],
            )
            stages.run(
                f"correlate {lg}",
                _correlate_league,
                lg,
                stat_data,
                force=force,
                matrix_only=matrix_only,
                needs=[loaded],
            )

        trimmed = f"trim gamelog {lg}"
        league_start_date = stages.run(trimmed, stat_data.trim_gamelog, needs=[loaded])
        # Each cell is an optional stage: the cells left past the job's time limit wait for
        # the next run, while the report and the refits still run.
        cell_needs = [loaded, trimmed]

        market_bar = tqdm(markets, unit="market")
        for cell_market in market_bar:
            market_bar.set_description(f"[{lg}] {cell_market}")
            cell = f"train {lg} {cell_market}"
            cell_meta = stat_meta_full.get(lg, {}).get(cell_market, {})
            cell_dist = cell_meta.get("dist") if dist == LOSS_AUTO else dist
            cell_target_norm = resolve_cell_target_normalization(
                lg, cell_market, target_normalization, ship_config
            )
            if cell_target_norm == WITHHELD:
                if bypass_withholding:
                    # Continuous families need a transform; count families carry
                    # canonical ``none`` because they never run normalization.
                    cell_target_norm = (
                        resolve_flag_target_normalization(target_normalization)
                        if cell_dist in CONTINUOUS_DISTS
                        else TARGET_NORM_NONE
                    )
                    click.echo(
                        f"[{lg}] {cell_market}: BYPASS withhold "
                        f"(dist={cell_dist!r}, strategy={cell_target_norm!r})"
                    )
                else:
                    stages.run(
                        cell,
                        _withhold_cell,
                        lg,
                        cell_market,
                        stat_data,
                        archive,
                        league_start_date,
                        needs=cell_needs,
                        optional=True,
                        force=force,
                        full_rebuild=full_rebuild,
                        matrix_output=matrix_output,
                        dependency_root=dependency_root,
                        dependency_namespace=dependency_namespace,
                    )
                    continue
            if cell_dist is not None and cell_dist not in CONTINUOUS_DISTS:
                cell_target_norm = TARGET_NORM_NONE
            cell_posthoc = _resolve_cell_knob(
                stat_meta_full, lg, cell_market, "posthoc", "none", posthoc
            )
            # Each search-axis flag (blending, hpo_selection, count_dispersion_objective):
            # 'auto' leaves each cell on its configured stat_meta knob; an explicit slug overrides.
            cell_blending = _resolve_cell_knob(
                stat_meta_full,
                lg,
                cell_market,
                "blending",
                calibration.DEFAULT_BLENDING,
                blending_loss_fn,
            )
            cell_hpo_selection = _resolve_cell_knob(
                stat_meta_full, lg, cell_market, "hpo_selection", "loss", hpo_selection
            )
            cell_count_dispersion = _resolve_cell_knob(
                stat_meta_full,
                lg,
                cell_market,
                "count_dispersion_objective",
                "crps",
                count_dispersion_objective,
            )
            cell_zinb_mode = _resolve_cell_knob(
                stat_meta_full, lg, cell_market, "zinb_mode", "joint", zinb_mode
            )
            cell_sn_param = _resolve_cell_knob(
                stat_meta_full, lg, cell_market, "sn_param", "direct", sn_param
            )
            cell_dist_training_loss = _resolve_cell_knob(
                stat_meta_full, lg, cell_market, "dist_training_loss", LOSS_AUTO, dist_training_loss
            )
            train_kwargs = {
                "force": force,
                "deterministic": deterministic,
                "target_normalization": cell_target_norm,
                "posthoc_slug": cell_posthoc,
                "blending": cell_blending,
                "zinb_mode": cell_zinb_mode,
                "dist_training_loss": cell_dist_training_loss,
                "dist": dist,
                "stabilization": stabilization,
                "hpo_selection": cell_hpo_selection,
                "count_dispersion_objective": cell_count_dispersion,
                "sn_param": cell_sn_param,
                "mean_anchor": mean_anchor,
                "refit": refit,
                "matrix_only": matrix_only,
                "full_rebuild": full_rebuild,
                "matrix_output": matrix_output,
                "dependency_root": dependency_root,
                "matrix_input": (
                    frozen_matrix_dir / f"{market_file_slug(lg, cell_market)}.parquet"
                    if frozen_matrix_dir is not None
                    else None
                ),
                "artifact_output": artifact_output,
                "dependency_namespace": dependency_namespace,
                "holdout_blind": holdout_blind,
                "params_from": params_from,
            }
            stages.run(
                cell,
                train_market,
                lg,
                cell_market,
                stat_data,
                archive,
                league_start_date,
                needs=cell_needs,
                optional=True,
                **train_kwargs,
            )

        if reports:
            stages.run(f"report {lg}", report, needs=[loaded])

    if reports:
        updated = {lg for lg in stat_structs if f"update {lg}" not in stages.failed}
        stages.run("ship gate warnings", warn_ship_gate, active_markets, ship_config, updated, log)
    for name, refit_fn, struct, needs in refits:
        stages.run(name, refit_fn, struct, needs=needs)
    stages.finish()
