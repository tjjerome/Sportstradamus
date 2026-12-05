"""The simulation's recurring jobs: meditate's weekly table, and reflect's nightly store, fill and pre-warm."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus import nightly
from sportstradamus.prediction import pair_correlation
from sportstradamus.training import cli as training_cli
from sportstradamus.training.ship_config import TARGET_NORM_NONE
from tests.golden.test_training_cli_normalization import _scaffold_meditate

SERVED_CELL = {"dist": "DPO", "shipped": "devel", "target_normalization": TARGET_NORM_NONE}


@pytest.mark.parametrize(
    ("flags", "refits"),
    [
        ([], 1),
        # One market's pass is no weekly run; a sandbox run writes no production file.
        (["--market", "passing tds"], 0),
        (["--deterministic"], 0),
    ],
    ids=["whole-league", "one-market", "deterministic"],
)
def test_meditate_refits_a_leagues_simulation_table_once_its_whole_pass_is_done(
    flags, refits, monkeypatch, tmp_path
):
    _scaffold_meditate(
        monkeypatch, tmp_path, configured_target=TARGET_NORM_NONE, cell_meta=SERVED_CELL
    )
    monkeypatch.setattr(training_cli, "ALL_MARKETS", {"NFL": ["passing tds"]})
    monkeypatch.setattr(pair_correlation, "tables", dict)
    refit = MagicMock()
    # The NHL has a simulation too, and this pass does not train it.
    simulated = {code: SimpleNamespace(refit=refit) for code in ("NFL", "NHL")}
    monkeypatch.setattr(training_cli.simulation, "LEAGUES", simulated)

    result = CliRunner().invoke(training_cli.meditate, ["--league", "NFL", *flags])

    assert result.exit_code == 0, result.output
    assert [call.args for call in refit.call_args_list] == [(training_cli.StatsNFL(),)] * refits


@pytest.mark.parametrize(
    ("flags", "ran"),
    [
        ([], ["store", "fit", "links", "prewarm"]),
        (["--skip-update"], ["fit", "prewarm"]),
    ],
    ids=["nightly", "skip-update"],
)
def test_reflect_stores_the_nights_games_before_the_fit_and_pre_warms_last(flags, ran, monkeypatch):
    history, stats = pd.DataFrame({"League": ["NFL"]}), {"NFL": "the league's stats"}
    for step in (
        "_resolve_parlays",
        "_resolve_user_slips",
        "_resolve_ledger",
        "_write_resolve_meta",
        "_atomic_write_parquet",
        "_warn_calibration_divergence",
        "_precompute_realized_by_side",
        "_precompute_live_gap",
        "_precompute_profit_sim",
        "_precompute_calibration",
        "_precompute_play_record",
        "_refit_book_consensus",
        "_precompute_pillar_scores",
    ):
        monkeypatch.setattr(nightly, step, MagicMock(return_value=0))
    monkeypatch.setattr(nightly, "_load_league_stats", lambda league, skip_update: stats)
    monkeypatch.setattr(nightly, "_resolve_and_clv_history", lambda stats: (history, 0))
    monkeypatch.setattr(nightly, "_compute_live_metrics", lambda history: pd.DataFrame())
    monkeypatch.setattr(nightly, "fold_overlay", lambda: {"pairs": 0, "rakes": 0})
    monkeypatch.setattr(nightly, "Archive", lambda: "the archive")
    steps = MagicMock()
    monkeypatch.setattr(nightly.simulation, "update", steps.store)
    monkeypatch.setattr(nightly, "_precompute_live_fit", steps.fit)
    monkeypatch.setattr(nightly.pair_links, "update", steps.links)
    monkeypatch.setattr(nightly.simulation, "prewarm", steps.prewarm)

    result = CliRunner().invoke(nightly.run, flags)

    assert result.exit_code == 0, result.output
    assert [step[0] for step in steps.mock_calls] == ran
    steps.fit.assert_called_once_with(history, stats)
    warmed, archive, now = steps.prewarm.call_args.args
    assert warmed is stats and archive == "the archive"
    # The pre-warm reads the games as of now, on the scoring runs' clock: naive UTC.
    assert abs(now - pd.Timestamp.now(tz="UTC").tz_localize(None)) < pd.Timedelta(minutes=1)
