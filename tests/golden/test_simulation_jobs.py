"""The simulation's table refits: meditate's weekly one and the one each league is due at night."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus import simulation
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
