"""Meditate's stages: one failing step costs no later market or league."""

from unittest.mock import MagicMock

from click.testing import CliRunner

from sportstradamus.prediction import pair_correlation
from sportstradamus.training import cli as training_cli
from sportstradamus.training.ship_config import TARGET_NORM_NONE
from tests.golden.test_training_cli_normalization import _scaffold_meditate

SERVED_CELL = {"dist": "DPO", "shipped": "devel", "target_normalization": TARGET_NORM_NONE}


def _meditate_cells(monkeypatch, tmp_path, cells: dict[str, list[str]]) -> MagicMock:
    """Meditate with every collaborator stubbed and ``cells`` the served markets; the
    ``train_market`` stub."""
    train_market = _scaffold_meditate(
        monkeypatch, tmp_path, configured_target=TARGET_NORM_NONE, cell_meta=SERVED_CELL
    )
    monkeypatch.setattr(training_cli, "ALL_MARKETS", cells)
    monkeypatch.setattr(training_cli.odds_budget, "league_is_live", lambda lg, _start: lg in cells)
    monkeypatch.setattr(
        training_cli,
        "load_ship_config",
        lambda *, branch: {
            lg: dict.fromkeys(names, TARGET_NORM_NONE) for lg, names in cells.items()
        },
    )
    monkeypatch.setattr(
        training_cli,
        "load_stat_meta",
        lambda _path: {lg: dict.fromkeys(names, SERVED_CELL) for lg, names in cells.items()},
    )
    monkeypatch.setattr(pair_correlation, "tables", dict)
    return train_market


def test_a_failing_market_costs_no_later_market(monkeypatch, tmp_path):
    train_market = _meditate_cells(monkeypatch, tmp_path, {"NFL": ["passing tds", "passing yards"]})
    train_market.side_effect = [RuntimeError("boom"), None]

    result = CliRunner().invoke(training_cli.meditate, ["--league", "NFL"])

    assert result.exit_code == 1, result.output
    assert [c.args[1] for c in train_market.call_args_list] == ["passing tds", "passing yards"]
    assert "STAGE\tfail\ttrain NFL passing tds" in result.output
    training_cli.report.assert_called_once()


def test_a_league_whose_update_failed_is_skipped_and_the_next_still_trains(monkeypatch, tmp_path):
    train_market = _meditate_cells(monkeypatch, tmp_path, {"NBA": ["PTS"], "NFL": ["passing tds"]})
    nba = MagicMock()
    nba.update.side_effect = RuntimeError("NBA API down")
    monkeypatch.setattr(training_cli, "StatsNBA", lambda: nba)

    result = CliRunner().invoke(training_cli.meditate, [])

    assert result.exit_code == 1, result.output
    assert [c.args[:2] for c in train_market.call_args_list] == [("NFL", "passing tds")]
    assert "STAGE\tfail\tupdate NBA" in result.output
    assert "STAGE\tskip\ttrain NBA PTS" in result.output
    training_cli.report.assert_called_once()
