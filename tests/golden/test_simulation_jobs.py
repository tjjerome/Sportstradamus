"""The simulation's recurring jobs: its weekly table, and reflect's nightly store, fill and pre-warm."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus import nightly, simulation
from sportstradamus.prediction import pair_correlation
from sportstradamus.simulation import failures
from sportstradamus.simulation.football import league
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
    score_refit = MagicMock()
    simulation_refit = MagicMock()
    monkeypatch.setattr(training_cli.simulation_lines, "refit", simulation_refit)
    monkeypatch.setattr(training_cli.game_line_model, "refit", score_refit)
    refit = MagicMock()
    # The NHL has a simulation too, and this pass does not train it.
    simulated = {code: SimpleNamespace(refit=refit) for code in ("NFL", "NHL")}
    monkeypatch.setattr(training_cli.simulation, "LEAGUES", simulated)

    result = CliRunner().invoke(training_cli.meditate, ["--league", "NFL", *flags])

    assert result.exit_code == 0, result.output
    for fit in (refit, score_refit, simulation_refit):
        assert [call.args for call in fit.call_args_list] == [(training_cli.StatsNFL(),)] * refits


@pytest.fixture
def sim_failures(tmp_path, monkeypatch):
    """The record of failed steps, kept on ``tmp_path``."""
    path = tmp_path / "sim_failures.parquet"
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", path)
    return path


def test_each_league_due_a_refit_gets_one_and_one_failing_costs_no_other(
    sim_failures, monkeypatch, caplog
):
    reasons = {"NFL": "no table yet", "NHL": "its layout is None", "NBA": None, "MLB": "no table"}
    leagues = {
        code: SimpleNamespace(
            due=MagicMock(return_value=reason), refit=MagicMock(side_effect=RuntimeError(code))
        )
        for code, reason in reasons.items()
    }
    monkeypatch.setattr(simulation, "LEAGUES", leagues)
    # MLB's Stats did not load, and the WNBA has no simulation.
    stats = {code: f"{code}'s stats" for code in ("NFL", "NHL", "NBA", "WNBA")}
    now = pd.Timestamp("2026-11-25 08:00")

    with caplog.at_level(logging.INFO, logger="log"):
        simulation.refit_due(stats, now)

    for code in ("NFL", "NHL", "NBA"):
        leagues[code].due.assert_called_once_with(stats[code], now)
    assert [leagues[code].refit.call_args_list for code in ("NFL", "NHL")] == [
        [call(stats["NFL"])],
        [call(stats["NHL"])],
    ]
    leagues["NBA"].refit.assert_not_called()
    leagues["MLB"].due.assert_not_called()
    assert "[NHL] simulation table due: its layout is None" in caplog.text
    recorded = pd.read_parquet(sim_failures).sort_values("league")
    assert recorded[["league", "step", "kind"]].to_numpy().tolist() == [
        ["NFL", "refit_if_due", "RuntimeError"],
        ["NHL", "refit_if_due", "RuntimeError"],
    ]


def test_the_nfl_says_when_its_table_is_due(sim_failures, tmp_path, monkeypatch):
    monkeypatch.setattr(league, "TABLE_PATH", tmp_path / "sim_tables.json")
    refit = MagicMock()
    monkeypatch.setattr(simulation.LEAGUES["NFL"], "refit", refit)

    simulation.refit_due({"NFL": "the league's stats"}, pd.Timestamp("2026-11-25 08:00"))

    refit.assert_called_once_with("the league's stats")
    assert not sim_failures.exists()


@pytest.mark.parametrize(
    ("flags", "ran"),
    [
        ([], ["store", "fit", "links", "replay", "refit", "prewarm", "health"]),
        (["--skip-update"], ["fit", "replay", "prewarm", "health"]),
    ],
    ids=["nightly", "skip-update"],
)
def test_reflect_stores_the_nights_games_then_replays_refits_pre_warms_and_says_health(
    flags, ran, monkeypatch
):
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
        "write_entry_results",
        "_precompute_profit_sim",
        "_precompute_calibration",
        "_precompute_play_record",
        "_refit_book_consensus",
        "_precompute_game_app_replay",
        "_precompute_pillar_scores",
        "run_upkeep",
    ):
        monkeypatch.setattr(nightly, step, MagicMock(return_value=0))
    monkeypatch.setattr(nightly, "_load_league_stats", lambda stages, league, skip_update: stats)
    monkeypatch.setattr(nightly, "_grade_history", lambda stats: (history, 0))
    monkeypatch.setattr(nightly, "_close_history", lambda history: history)
    monkeypatch.setattr(nightly, "_compute_live_metrics", lambda history: pd.DataFrame())
    monkeypatch.setattr(nightly, "fold_overlay", lambda: {"pairs": 0, "rakes": 0})
    monkeypatch.setattr(nightly, "Archive", lambda: "the archive")
    steps = MagicMock()
    monkeypatch.setattr(nightly.simulation, "update", steps.store)
    monkeypatch.setattr(nightly, "_precompute_live_fit", steps.fit)
    monkeypatch.setattr(nightly.pair_links, "update", steps.links)
    monkeypatch.setattr(nightly.monitor, "replay_finished", steps.replay)
    monkeypatch.setattr(nightly.simulation, "refit_due", steps.refit)
    monkeypatch.setattr(nightly.simulation, "prewarm", steps.prewarm)
    steps.health.return_value = "Simulation health: NFL ok"
    monkeypatch.setattr(nightly.health, "check", steps.health)

    result = CliRunner().invoke(nightly.run, flags)

    assert result.exit_code == 0, result.output
    assert [step[0] for step in steps.mock_calls] == ran
    steps.fit.assert_called_once_with(history, stats)
    warmed, archive, now = steps.prewarm.call_args.args
    assert warmed is stats and archive == "the archive"
    # The pre-warm reads the games as of now, on the scoring runs' clock: naive UTC.
    assert abs(now - pd.Timestamp.now(tz="UTC").tz_localize(None)) < pd.Timedelta(minutes=1)
    # The replay grades each finished game on the table that served it, so it runs on the
    # same clock ahead of any refit; the health check reads what both left.
    steps.replay.assert_called_once_with(stats, history, "the archive", now)
    assert steps.refit.call_args_list == ([] if flags else [call(stats, now)])
    steps.health.assert_called_once_with(stats, now)
